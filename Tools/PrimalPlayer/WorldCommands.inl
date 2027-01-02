    // Keep the last visible world's CPU snapshot until the replacement has
    // returned a frame. A failed submit can leave the pipeline unsafe to reuse.
    std::optional<world::Session> switchCheckpoint;
    const auto releaseWorldScene = [&](const std::string& sceneId,
                                       const WorldPlayback::Preparation* next = nullptr,
                                       RuntimeScene* target = nullptr) {
        player_stage::event("release", sceneId.c_str());
        const auto idleDevice = headless ? 0u : PlayerWaitForSceneIdle();
        if (!headless && !idleDevice) {
            worldError = "cannot confirm device idle for scene release";
            player_stage::event("release_end", sceneId.c_str(), false);
            return false;
        }
        if (neural_observer) neural_observer->NewScene();
        worldPlayer.accepting=false;
        worldPlayer.cancelPrefetch();
        if (!headless) {
            if (camera_id!=kInvalidEntityId) RemoveCamera(camera_id);
            camera_id=kInvalidEntityId;
        }
#if defined(PRIMAL_PLAYER_WINDOW)
        if (has_content_ui) { PlayerContentUIClose(); has_content_ui=false; }
#if !TARGET_OS_IPHONE
        if (!headless) PlayerAudioStopAll();
#endif
#endif
        for (auto handle : script_handles) ScriptDestroyForEntity(handle);
        script_handles.clear();
        GameplayClear();
        ScriptEndPlaySession();
        WorldDiscardPendingState();
        NavigationClear();
        for (auto [entity, emitter] : g_pfx_emitters) PfxEmitterRemove(emitter);
        for (const auto& joint : g_scene_joints) PhysicsJointRemove(joint.first);
        g_pfx_emitters.clear(); g_scene_joints.clear(); g_audio_voices_info.clear();
        std::set<uint64_t> meshes(mesh_entities.begin(),mesh_entities.end());
        bool defaultCamera=camera.entity_id!=kInvalidEntityId;
        for (const auto& e : scene.entities) {
            if (e.engine_entity==kInvalidEntityId) continue;
            if (e.engine_entity==camera.entity_id) defaultCamera=false;
            if (e.has_character) PhysicsCharacterRemoveEntity(e.engine_entity);
            if (e.has_rigidbody) RemoveEntityRigidBody(e.engine_entity);
            if (e.has_collider) RemoveEntityCollider(e.engine_entity);
            if (meshes.contains(e.engine_entity)) PipelineUnregisterMeshEntity(e.engine_entity);
            else DestroyEntity(e.engine_entity);
        }
        if (defaultCamera) DestroyEntity(camera.entity_id);
        camera=ChosenCamera{};
        mesh_entities.clear();
        // Only a validated target may inherit a shared import. Its material
        // bindings and layer numbers are still rebuilt for the new scene.
        const auto shared = [&](const std::string& path, const ImportedAsset& asset) {
            if (!next || !asset.source) return false;
            auto it = next->sources.find(path);
            return it != next->sources.end() && it->second == *asset.source;
        };
        if (next && target) {
            std::erase_if(scene.geometry_assets, [&](const auto& item) {
                return shared(item.first, item.second) && target->geometry_assets.insert(item).second;
            });
        }
        ReleaseSceneGeometry(scene, idleDevice);
        std::erase_if(texture_cache, [&](const auto& item) {
            const auto& [path, texture] = item;
            if (static_cast<uint32_t>(texture.id) == kInvalidEntityId) return true;
            if (shared(path, texture)) return false;
            PipelineReleaseCookedTexture(texture.id);
            return true;
        });
        PhysicsShutdown();
        worldPlayer.requests.clear();
        worldPlayer.accepting=true;
        player_stage::event("release_end", sceneId.c_str());
        return true;
    };
    const auto replaceWorld = [&](world::Session& state, RuntimeScene next, PrefabInstances dynamic) {
        player_stage::event("replace", state.active.c_str());
        const auto id=state.active;
        auto stored=state.scenes.find(id);
        const auto* snapshot=stored==state.scenes.end() ? nullptr : &stored->second;
        scene=std::move(next);
        scene_path=worldPlayer.package.scenes.at(id);
        if (!headless) PipelineSetSceneAssetContext(std::filesystem::path(scene_path).parent_path().string().c_str(), scene.scene_name.c_str());
        worldPlayer.instances=std::move(dynamic);
        worldPlayer.localStep=snapshot ? snapshot->steps : 0;
        previous_seq_frame=snapshot ? snapshot->sequenceFrame : -1;
        if (!injectWorldScene(snapshot)) return false;
        if (!activateCamera()) return false;
        startSceneAudio();
#if defined(PRIMAL_PLAYER_WINDOW)
        has_content_ui=windowed && !scene.ui_catalog.empty();
        if (has_content_ui && !PlayerContentUIOpen(host_view,ResolveAssetPath(scene.ui_catalog,scene_path).c_str())) {
            worldError="cannot open scene UI catalog"; return false;
        }
        if (has_content_ui) PlayerContentUIStep(worldPlayer.localStep);
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE && !defined(PRIMAL_SCAN_LIDAR)
        drag_light_entity=kInvalidEntityId;
#endif
#endif
        if (!headless && !PipelinePublishPlayerWorld()) {
            worldError="could not publish the replacement world";
            return false;
        }
        visualBudget=prism::player::VisualWorkBudget(scene.visual_budget);
        measureVisualWork=!headless && scene.visual_budget.targetWorkUs;
        previousWorkUs=0;
        logic_clock.Reset();
        last_frame_time=next_presentation=Clock::now();
        return true;
    };

    // Requests originate in Lua callbacks or the native menu. Commit between full
    // simulation steps; queued operations from a retired world never run in its successor.
    const auto commitWorldRequests = [&] {
        // Keep pending switches cancellable by begin_play. Requests created
        // by those callbacks belong to the next step.
        auto& queue = worldPlayer.requests;
        const auto last = player_stage::next_request;
        while (!queue.empty() && queue.front().timingId <= last) {
            const auto& ticket = queue.front().ticket;
            if (ticket && !ticket->done && !ticket->cancelled) break;
            auto req = std::move(queue.front());
            queue.pop_front();
            player_stage::request = req.timingId;
            player_stage::event("request_dequeued", req.key.c_str());
            worldError.clear();
            bool retired = false;
            if (req.op=="spawn") {
                // A begin_play hook can replace a previously queued scene switch.
                // Restore the original requests if the instance fails to attach.
                auto queuedBefore=worldPlayer.requests;
                if (SpawnPrefab(scene,worldPlayer.package.prefabs.at(req.key),req.instance,texture_cache,
                                mesh_entities,script_handles,headless,worldError))
                    worldPlayer.instances.live.push_back(req.instance);
                else worldPlayer.requests=std::move(queuedBefore);
            } else if (req.op=="destroy") {
                if (DestroyPrefab(scene,req.key,mesh_entities,script_handles,worldError))
                    std::erase_if(worldPlayer.instances.live,[&](const auto& p){return p.id==req.key;});
            } else if (req.op=="save") {
                if (worldPlayer.capture(scene,previous_seq_frame,worldError)) worldPlayer.save(req.key,worldError);
            } else if (req.op=="switch" && req.key==worldPlayer.session.active) {
                player_stage::event("request_end", req.key.c_str());
                player_stage::request = 0;
                continue;
            } else {
                world::Session next;
                bool ready=true;
                if (req.op=="load" || req.op=="previous") {
                    ready=worldPlayer.load(req.key,next,worldError,req.op=="previous")
                        && worldPlayer.validateSuspended(next,worldError);
                }
                else { next.project=worldPlayer.package.project; next.active=req.op=="new" ? worldPlayer.package.entry : req.key; }
                if (ready) ready=worldPlayer.capture(scene,previous_seq_frame,worldError);
                if (ready && req.op=="switch") { next.scenes=worldPlayer.session.scenes; next.step=worldPlayer.session.step; }
                RuntimeScene targetScene; PrefabInstances dynamic;
                if (ready) {
                    auto saved=next.scenes.find(next.active);
                    ready=worldPlayer.prepare(next.active,saved==next.scenes.end() ? nullptr : &saved->second,targetScene,dynamic,worldError,req.ticket);
                }
                if (ready && releaseWorldScene(worldPlayer.session.active, req.ticket.get(), &targetScene)) {
                    auto original=std::move(worldPlayer.session);
                    retired = true;
                    worldPlayer.session=std::move(next);
                    if (replaceWorld(worldPlayer.session,std::move(targetScene),std::move(dynamic))) {
                        if (!headless && !switchCheckpoint) switchCheckpoint=std::move(original);
                        ++player_stage::generation;
                        player_stage::event("world_active", worldPlayer.session.active.c_str());
                        player_stage::request = 0;
                        worldPlayer.lastError.clear();
                        worldStatus(scene.scene_name);
                        PRIMAL_LOG_STREAM(Info,"World") << "active=" << worldPlayer.session.active << " local=" << worldPlayer.localStep
                            << " session=" << worldPlayer.session.step << std::endl;
                        return true;
                    }
                    auto cause=worldError;
                    if (!releaseWorldScene(worldPlayer.session.active)) {
                        if (!switchCheckpoint) switchCheckpoint=std::move(original);
                        PRIMAL_LOG_STREAM(Error,"World") << worldError << std::endl;
                        run_failed = true;
                    } else {
                        worldPlayer.session=std::move(original);
                        RuntimeScene recovered; PrefabInstances oldInstances;
                        auto& old=worldPlayer.session;
                        if (!worldPlayer.prepare(old.active,&old.scenes.at(old.active),recovered,oldInstances,worldError)
                            || !replaceWorld(old,std::move(recovered),std::move(oldInstances))) {
                            PRIMAL_LOG_STREAM(Error,"World") << "cannot recover previous scene: " << worldError << std::endl;
                            if (!switchCheckpoint) switchCheckpoint=std::move(old);
                            run_failed=true;
                        } else {
                            ++player_stage::generation;
                            player_stage::event("world_recovered", old.active.c_str());
                        }
                        worldError=std::move(cause);
                    }
                }
            }
            worldPlayer.lastError=worldError;
            if (!worldError.empty()) worldStatus(req.op+" "+req.key+": "+worldError);
            player_stage::event("request_end", req.key.c_str(), worldError.empty());
            player_stage::request = 0;
            // Even a recovered scene has a new instance. End this batch and step loop.
            if (retired) return true;
        }
        return false;
    };
