// Included in the Player's scene assembly translation unit. Template assets
// use the same component decoder and injection routine as authored scenes.
static bool BuildPrefab(RuntimeScene& part, const RuntimeScene& active,
                        const std::string& path, const PrefabInstance& instance, std::string& error)
{
    const auto colon = instance.id.rfind(':');
    if (colon == std::string::npos || colon == 0 || instance.id.size() == colon + 1 ||
        !std::all_of(instance.offset.begin(), instance.offset.end(), [](float n){return std::isfinite(n);})) {
        error = "invalid prefab instance identity or position";
        return false;
    }
    if (!LoadRuntimeScene(path, part) || part.entities.empty()) {
        error = "cannot load prefab template " + path;
        return false;
    }
    if (!part.sequence.empty() || !part.ui_catalog.empty() || !part.audio_mix.empty()) {
        error = "prefab contains scene-level sequence, UI or audio mix";
        return false;
    }
    const std::string serial = instance.id.substr(colon + 1);
    const std::string sceneId = instance.id.substr(0, colon);
    std::unordered_set<std::string> sources;
    std::unordered_map<std::string, std::string> aliases;
    std::vector<std::string> names;
    std::unordered_set<std::string> occupiedNames, occupiedIds;
    for (const auto& e : active.entities) {
        occupiedNames.insert(e.name);
        occupiedIds.insert(e.identity);
    }
    for (size_t index = 0; index < part.entities.size(); ++index) {
        const auto& e = part.entities[index];
        if (e.identity.empty() || !sources.insert(e.identity).second ||
            occupiedIds.contains(instance.id + "/" + e.identity)) {
            error = "missing or duplicate prefab entity identity: " + e.identity;
            return false;
        }
        // Gameplay predicate ABI reserves 31 bytes for each named target.
        std::string alias = "@" + serial + "." + e.name;
        if (alias.size() > 31 || occupiedNames.contains(alias) || e.name.empty())
            alias = "@" + serial + "#" + std::to_string(index);
        if (alias.size() > 31 || !occupiedNames.insert(alias).second) {
            error = "prefab gameplay name collision: " + alias;
            return false;
        }
        // Source GUIDs identify entities even if authors reuse display names.
        // A duplicate is ambiguous only for components that bind by name.
        auto [name, unique] = aliases.emplace(e.name, alias);
        if (!unique) name->second.clear();
        names.push_back(std::move(alias));
    }

    auto asset = [&](std::string& raw) {
        if (raw.empty()) return true;
        const auto file = (std::filesystem::path(path).parent_path() / raw).lexically_normal();
        std::error_code ec;
        if (!std::filesystem::is_regular_file(file, ec)) {
            error = "missing prefab dependency: " + file.string();
            return false;
        }
        raw = std::filesystem::absolute(file, ec).string();
        if (ec) error = "cannot resolve prefab dependency: " + file.string();
        return !ec;
    };
    auto bind_predicate = [&](PlayerGameplayPredicate& p) {
        for (auto reference : {p.entity_a, p.entity_b}) {
            if (!*reference || std::strcmp(reference, "self") == 0) continue;
            const auto it = aliases.find(reference);
            if (it == aliases.end()) continue;
            if (it->second.empty()) {
                error = std::string("ambiguous prefab gameplay target: ") + reference;
                return false;
            }
            std::memcpy(reference, it->second.c_str(), it->second.size() + 1);
        }
        return true;
    };
    for (size_t index = 0; index < part.entities.size(); ++index) {
        auto& e = part.entities[index];
        if (!asset(e.mesh_path) || !asset(e.script_path) || !asset(e.audio_path) || !asset(e.pfx_path))
            return false;
        for (auto& texture : e.tex_paths) if (!asset(texture)) return false;
        if (e.transform_parent.empty()) {
            for (size_t axis = 0; axis < 3; ++axis) e.pos[axis] += instance.offset[axis];
        } else {
            if (!sources.contains(e.transform_parent)) {
                error = "unknown parent in prefab: " + e.transform_parent;
                return false;
            }
            e.transform_parent = instance.id + "/" + e.transform_parent;
        }
        if ((e.reference_scene.empty() || e.reference_scene == instance.prefab) &&
            sources.contains(e.reference_entity)) {
            e.reference_scene = sceneId;
            e.reference_entity = instance.id + "/" + e.reference_entity;
        }
        for (auto& guard : e.sm_guards) if (!bind_predicate(guard.second)) return false;
        for (auto& trigger : e.sm_triggers) if (!bind_predicate(trigger.first)) return false;
        for (auto& task : e.sm_tasks) for (auto& condition : task.conds)
            if (!bind_predicate(condition.pred)) return false;
        e.name = std::move(names[index]);
        e.identity = instance.id + "/" + e.identity;
        e.prefab_instance = instance.id;
    }
    for (auto& joint : part.joints) {
        const auto a = aliases.find(joint.entity_a), b = aliases.find(joint.entity_b);
        if (a == aliases.end() || b == aliases.end()) { error = "unknown prefab joint endpoint"; return false; }
        if (a->second.empty() || b->second.empty()) { error = "ambiguous prefab joint endpoint"; return false; }
        joint.entity_a = a->second;
        joint.entity_b = b->second;
        joint.prefab_instance = instance.id;
    }
    return true;
}

static void AppendPrefabDefinitions(RuntimeScene& active, RuntimeScene& part)
{
    for (auto index : part.pending_materials)
        active.pending_materials.push_back(active.entities.size() + index);
    active.entities.insert(active.entities.end(), std::make_move_iterator(part.entities.begin()),
                           std::make_move_iterator(part.entities.end()));
    active.joints.insert(active.joints.end(), std::make_move_iterator(part.joints.begin()),
                         std::make_move_iterator(part.joints.end()));
}

static bool ExpandPrefab(RuntimeScene& active, const std::string& path,
                         const PrefabInstance& instance, std::string& error)
{
    RuntimeScene part;
    if (!BuildPrefab(part, active, path, instance, error)) return false;
    AppendPrefabDefinitions(active, part);
    return true;
}

static void StartPrefabAudio(RuntimeEntity& e, bool headless)
{
#if defined(PRIMAL_PLAYER_WINDOW)
    if (headless || !e.audio_autoplay || e.audio_path.empty()) return;
    if (!PlayerAudioPlaySpatial(e.audio_path.c_str(), e.audio_volume, 0.f, e.audio_loop)) return;
    e.prefab_voice = PlayerAudioVoiceCount() - 1;
    if (e.audio_spatial) {
        AudioVoiceInfo info;
        info.voice_index = e.prefab_voice;
        info.entity = e.engine_entity;
        info.x = e.pos[0]; info.y = e.pos[1]; info.z = e.pos[2];
        info.volume = e.audio_volume;
        info.group = e.audio_group;
        g_audio_voices_info.push_back(std::move(info));
    }
#else
    (void)e; (void)headless;
#endif
}

static bool DestroyPrefab(RuntimeScene& active, const std::string& id,
                          std::vector<std::uint64_t>& meshes, std::vector<std::uint64_t>& scripts,
                          std::string& error)
{
    if (id.empty() || std::none_of(active.entities.begin(), active.entities.end(),
            [&](const auto& e){return e.prefab_instance == id;})) {
        error = "unknown prefab instance " + id;
        return false;
    }
    std::erase_if(active.joints, [&](const auto& joint) {
        if (joint.prefab_instance != id) return false;
        if (joint.joint_handle) {
            PhysicsJointRemove(joint.joint_handle);
            std::erase_if(g_scene_joints, [&](const auto& j){return j.first == joint.joint_handle;});
        }
        return true;
    });
    std::unordered_set<std::size_t> pending(active.pending_materials.begin(), active.pending_materials.end());
    active.pending_materials.clear();
    std::size_t kept = 0;
    for (size_t i = 0; i < active.entities.size(); ++i) {
        const auto& e = active.entities[i];
        if (e.prefab_instance != id) {
            if (pending.contains(i)) active.pending_materials.push_back(kept);
            ++kept;
            continue;
        }
        const auto owner = e.engine_entity;
        if (owner == kInvalidEntityId) continue;
        if (static_cast<std::uint32_t>(e.script_handle) != kInvalidEntityId) {
            ScriptDestroyForEntity(e.script_handle);
            std::erase(scripts, e.script_handle);
        }
        GameplayRemoveEntity(owner);
        NavigationRemoveEntity(owner);
        std::erase_if(g_pfx_emitters, [&](const auto& bound) {
            if (bound.first != owner) return false;
            PfxEmitterRemove(bound.second);
            return true;
        });
#if defined(PRIMAL_PLAYER_WINDOW) && !(defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE)
        if (e.prefab_voice >= 0) PlayerAudioStopVoice(e.prefab_voice);
        std::erase_if(g_audio_voices_info, [&](const auto& voice){return voice.entity == owner;});
#endif
        if (e.has_character) PhysicsCharacterRemoveEntity(owner);
        if (e.has_rigidbody) RemoveEntityRigidBody(owner);
        if (e.has_collider) RemoveEntityCollider(owner);
        if (std::erase(meshes, owner)) PipelineUnregisterMeshEntity(owner); // removes ECS entity too
        else DestroyEntity(owner);
    }
    std::erase_if(active.entities, [&](const auto& e){return e.prefab_instance == id;});
    return true;
}

static bool SpawnPrefab(RuntimeScene& active, const std::string& path, const PrefabInstance& instance,
                        ImportedAssets& textures,
                        std::vector<std::uint64_t>& meshes, std::vector<std::uint64_t>& scripts,
                        bool headless, std::string& error)
{
    RuntimeScene part;
    if (!BuildPrefab(part, active, path, instance, error)) return false;
    part.visual_budget = active.visual_budget;
    ChosenCamera unused;
    active.mounting_prefab = &part;
    const bool attached = InjectScene(part, path, textures, unused, meshes, scripts, headless, true, &active, true);
    active.mounting_prefab = nullptr;
    if (!attached) {
        std::string ignored;
        DestroyPrefab(part, instance.id, meshes, scripts, ignored);
        error = "failed to attach components of prefab " + instance.prefab;
        return false;
    }
    for (auto& e : part.entities) StartPrefabAudio(e, headless);
    AppendPrefabDefinitions(active, part);
    return true;
}
