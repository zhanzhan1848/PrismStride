// Included after the scene decoder and component assembly routines. World packages
// use exactly the same scene data and tick path as the original single-scene host.
namespace world = prism::player::world;

class WorldPlayback {
public:
    world::Package package;
    world::Session session;
    PrefabInstances instances;
    uint64_t localStep{};
    std::filesystem::path slotDirectory;
    std::string lastError, lastSavedSlot;
    // Only the currently attached ticket can be consumed. The worker has no
    // handles to either world's native objects or to the player's timing state.
    struct Preparation {
        std::string id, error;
        std::optional<world::Snapshot> saved;
        RuntimeScene scene;
        PrefabInstances dynamic;
        std::map<std::string,FileStamp> sources;
        std::atomic_bool cancelled{}, done{};
        std::uintmax_t bytes{}, limit{UINTMAX_MAX};

        bool add(const std::string& path) {
            if (cancelled) return false;
            if (sources.contains(path)) return true;
            auto stamp=FileStamp::read(path);
            if (!stamp) { error="missing prefetch input: "+path; return false; }
            if (stamp->bytes>limit-bytes) { error="world prefetch exceeds byte budget"; return false; }
            bytes+=stamp->bytes;
            sources.emplace(path,*stamp);
            return true;
        }
        bool current() const {
            return std::all_of(sources.begin(),sources.end(),[](const auto& p) {
                return FileStamp::read(p.first)==p.second;
            });
        }
    };

    std::string manifest;
    std::optional<FileStamp> manifestVersion;
    bool loadPackage(const std::string& path,std::string& error) {
        manifest=path;
        manifestVersion=FileStamp::read(path);
        return package.read(path,error);
    }
    void cancelPrefetch() {
        if (!prefetch) return;
        prefetch->cancelled=true;
        prefetch.reset();
    }
    ~WorldPlayback() {
        if (!worker.joinable()) return;
        cancelPrefetch();
        {
            std::lock_guard lock(workMutex);
            stopping=true;
        }
        wake.notify_one();
        worker.join();
    }
    struct Request {
        std::string op, key;
        PrefabInstance instance;
        std::uint64_t timingId{};
        std::shared_ptr<Preparation> ticket;
    };
    std::deque<Request> requests;
    bool accepting{true};

    std::string sceneKey(const std::string& key) const {
        if (package.scenes.contains(key)) return key;
        std::string match;
        for (const auto& [id,path] : package.scenes) {
            std::ifstream file(path);
            std::string line;
            while (std::getline(file,line)) {
                std::istringstream row(line);
                std::string word, name;
                if (!(row >> word) || word != "scene") continue;
                if (row >> std::quoted(name) && name == key) {
                    if (!match.empty()) return {};
                    match = id;
                }
                break;
            }
        }
        return match;
    }

    bool request(const RuntimeScene& scene, const char* operation, const char* value,
                 const float* offset, std::string& result) {
        const std::string op(operation), key(value ? value : "");
        if (op == "error") { result=lastError; return true; }
        if (op == "resolve" || op == "reference") {
            const RuntimeScene* regions[]{&scene, scene.mounting_prefab};
            auto find = [&](auto matches) -> const RuntimeEntity* {
                for (auto* region : regions) if (region) {
                    for (const auto& entity : region->entities)
                        if (entity.engine_entity != kInvalidEntityId && matches(entity)) return &entity;
                }
                return nullptr;
            };
            std::string sceneId, entityId;
            if (op == "reference") {
                if (auto* owner=find([&](const auto& e){return std::to_string(e.engine_entity)==key;})) {
                    sceneId=owner->reference_scene; entityId=owner->reference_entity;
                }
            } else {
                auto split=key.find('/');
                if (split!=key.npos) { sceneId=key.substr(0,split); entityId=key.substr(split+1); }
            }
            if (sceneId!=session.active) { result="scene not resident"; return false; }
            if (auto* entity=find([&](const auto& e){return e.identity==entityId;})) {
                result=std::to_string(entity->engine_entity); return true;
            }
            result="unknown entity reference"; return false;
        }
        if (!accepting) { result="world is changing scenes"; return false; }
        Request req; req.op=op; req.key=key;
        // Sample the worker receipt before accepting the switch. A later
        // cache hit alone cannot tell whether the request had to wait.
        const bool ready = op=="switch" && prefetch && prefetch->done;
        const auto requestedAt=player_stage::enabled() ? player_stage::hostNow() : 0;
        if (op=="switch" || op=="prefetch" || op=="cancel") {
            req.key=sceneKey(key);
            if (req.key.empty()) { result="unknown or ambiguous scene: "+key; return false; }
            if (op=="prefetch") return startPrefetch(req.key,result);
            if (op=="cancel") {
                if (prefetch && prefetch->id==req.key) cancelPrefetch();
                std::erase_if(requests,[&](const Request& r){ return r.op=="switch" && r.key==req.key; });
                player_stage::event("prefetch_cancel",req.key.c_str());
                return true;
            }
            if (prefetch && prefetch->id==req.key) req.ticket=prefetch;
        } else if (op=="save" || op=="load" || op=="previous") {
            if (!world::safeKey(key)) { result="invalid save slot"; return false; }
        } else if (op=="spawn") {
            if (!package.prefabs.contains(key)) {
                auto alias=package.prefabNames.find(key);
                if (alias==package.prefabNames.end() || alias->second.empty()) { result="unknown or ambiguous prefab: "+key; return false; }
                req.key=alias->second;
            }
            req.instance.id=instances.reserveId(session.active);
            if (req.instance.id.empty()) { result="instance identity exhausted"; return false; }
            req.instance.prefab=req.key;
            if (offset) std::copy_n(offset,3,req.instance.offset.begin());
            result=req.instance.id;
        } else if (op=="destroy") {
            bool live=std::any_of(instances.live.begin(),instances.live.end(),[&](const auto& p){return p.id==key;});
            for (const auto& prior : requests) {
                if (prior.op=="spawn" && prior.instance.id==key) live=true;
                if (prior.op=="destroy" && prior.key==key) live=false;
            }
            if (!live) { result="unknown prefab instance"; return false; }
        } else if (op!="new") { result="unknown world operation"; return false; }
        if (op=="switch") {
            std::erase_if(requests,[](const Request& pending) { return pending.op=="switch"; });
        }
        req.timingId = ++player_stage::next_request;
        if (player_stage::enabled()) {
            const auto previous = player_stage::request;
            player_stage::request = req.timingId;
            player_stage::event(op == "switch" || op == "new" ? "request_scene" : "request", req.key.c_str(),
                                true, requestedAt, req.ticket ? int(ready) : -1);
            player_stage::request = previous;
        }
        requests.push_back(std::move(req)); return true;
    }

    bool prepare(const std::string& id, const world::Snapshot* saved, RuntimeScene& out,
                 PrefabInstances& dynamic, std::string& error,
                 const std::shared_ptr<Preparation>& ticket={}) {
        player_stage::Scope timing("prepare", id);
        if (!ticket) return timing.ok=decode(package,id,saved,out,dynamic,error);
        // The active world is the sole writer of its own snapshot. Retiring
        // the world detaches its ticket, including on activation rollback.
        if (ticket!=prefetch || ticket->id!=id || !ticket->done) {
            error="world prefetch cancelled";
            return false;
        }
        prefetch.reset();
        error=ticket->error;
        if (error.empty() && !ticket->current()) error="prefetched world inputs changed";
        if (!error.empty()) {
            player_stage::event("prefetch_rejected",id.c_str(),false);
            return false;
        }
        out=std::move(ticket->scene);
        dynamic=std::move(ticket->dynamic);
        player_stage::event("prefetch_hit",id.c_str());
        return timing.ok=true;
    }

    static bool decode(const world::Package& package, const std::string& id, const world::Snapshot* saved,
                       RuntimeScene& out, PrefabInstances& dynamic, std::string& error, Preparation* job=nullptr) {
        const auto path=package.scenes.find(id);
        if (path!=package.scenes.end() && job && !job->add(path->second)) return false;
        if (path==package.scenes.end() || !LoadRuntimeScene(path->second,out,job ? &job->cancelled : nullptr)) {
            error="cannot load scene "+id; return false;
        }
        if (saved) {
            if (!dynamic.parse(saved->instances,error)) return false;
            for (const auto& inst : dynamic.live) {
                auto prefab=package.prefabs.find(inst.prefab);
                if (prefab==package.prefabs.end() || !inst.id.starts_with(id+":")) {
                    error="invalid prefab in saved scene "+id; return false;
                }
                if (job && !job->add(prefab->second)) return false;
                if (!ExpandPrefab(out,prefab->second,inst,error)) return false;
            }
        }
        const auto check=[&](const std::string& raw) {
            return raw.empty() || job->add(ResolveAssetPath(raw,path->second));
        };
        if (job) {
            if (!check(out.ui_catalog) || !check(out.ui_doc) || !check(out.diffuse_sky) || !check(out.display_sky)) return false;
            for (const auto& rig : out.sequence.rigs) if (!check(rig.profile_path)) return false;
        }
        std::map<std::string,const RuntimeEntity*> ids;
        for (auto& e : out.entities) {
            if (job && job->cancelled) return false;
            if (e.identity.empty() || !ids.emplace(e.identity,&e).second) {
                error="missing or duplicate identity in "+id+": "+e.name; return false;
            }
            if (saved) {
                auto pose=saved->poses.find(e.identity);
                if (pose==saved->poses.end()) { error="missing saved entity: "+e.identity; return false; }
                auto v=pose->second.data();
                std::copy_n(v,3,e.pos); std::copy_n(v+3,3,e.rot); std::copy_n(v+6,3,e.scl);
            }
            // Prepare required assets before dismantling the old scene.
            for (const auto* dependency : {&e.mesh_path,&e.script_path,&e.pfx_path,&e.audio_path}) {
                if (dependency->empty()) continue;
                const auto file=ResolveAssetPath(*dependency,path->second);
                if (job) {
                    if (!job->add(file)) return false;
                    continue;
                }
                std::error_code ec;
                if (!std::filesystem::is_regular_file(file,ec)) {
                    error="missing dependency for "+e.name+": "+*dependency; return false;
                }
            }
            if (job) {
                if (!check(e.anim_skeleton_path) || !check(e.anim_clip_path)) return false;
                for (const auto& tex : e.tex_paths) if (!check(tex)) return false;
                for (const auto& [_,textures] : e.material_textures)
                    for (const auto& tex : textures) if (!check(tex)) return false;
            }
        }
        if (saved && ids.size()!=saved->poses.size()) { error="saved entity set differs from package"; return false; }
        std::map<std::string,std::set<std::string>> referenced;
        for (const auto& e : out.entities) {
            const RuntimeEntity* child=&e;
            std::set<std::string> seen;
            while (!child->transform_parent.empty()) {
                auto parent=ids.find(child->transform_parent);
                if (parent==ids.end() || !seen.insert(child->identity).second) { error="invalid parent for "+e.name; return false; }
                child=parent->second;
            }
            if (e.reference_scene.empty()) continue;
            if (e.reference_scene==id && ids.contains(e.reference_entity)) continue;
            auto other=package.scenes.find(e.reference_scene);
            if (other!=package.scenes.end() && !referenced.contains(other->first)) {
                RuntimeScene target;
                if (job && !job->add(other->second)) return false;
                if (!LoadRuntimeScene(other->second,target,job ? &job->cancelled : nullptr)) { error="cannot inspect referenced scene "+other->first; return false; }
                auto& targets=referenced[other->first];
                for (const auto& item : target.entities) targets.insert(item.identity);
            }
            if (!referenced[e.reference_scene].contains(e.reference_entity)) { error="missing reference from "+e.identity+" to "+e.reference_scene+"/"+e.reference_entity; return false; }
        }
        return true;
    }

    bool validateSuspended(const world::Session& candidate, std::string& error) {
        for (const auto& [id, snapshot] : candidate.scenes) {
            RuntimeScene source; PrefabInstances dynamic;
            if (!prepare(id,&snapshot,source,dynamic,error)) return false;
            std::vector<const char*> ids;
            for (const auto& e : source.entities) ids.push_back(e.identity.c_str());
            if (!WorldValidateState(ids.data(),static_cast<uint32_t>(ids.size()),snapshot.native.data(),
                                    static_cast<uint32_t>(snapshot.native.size()))) {
                error="invalid saved scene "+id+": "+WorldStateLastError();
                return false;
            }
        }
        return true;
    }
    static void keys(const RuntimeScene& scene, std::vector<uint32_t>& handles, std::vector<const char*>& ids) {
        for (const auto& e : scene.entities) { handles.push_back(e.engine_entity); ids.push_back(e.identity.c_str()); }
    }
    bool capture(const RuntimeScene& scene, int sequence, std::string& error) {
        world::Snapshot result;
        result.steps=localStep; result.sequenceFrame=sequence;
        result.instances=instances.serialize();
        for (const auto& e : scene.entities) {
            if (!world::canCapturePhysics((e.has_rigidbody && e.rb_mode!=0) || !scene.joints.empty(), e.has_character)) {
                error="persistent solver state is unsupported for "+e.name; return false;
            }
            auto& trs=result.poses[e.identity];
            if (!GetEntityLocalTransform(e.engine_entity,trs.data())) { error="cannot capture local transform: "+e.identity; return false; }
        }
        std::vector<uint32_t> handles; std::vector<const char*> ids; keys(scene,handles,ids);
        int n=WorldCaptureState(handles.data(),ids.data(),static_cast<uint32_t>(ids.size()),nullptr,0);
        if (n<=0 || size_t(n)>world::MaxSlotBytes) { error=WorldStateLastError(); return false; }
        result.native.resize(n);
        if (WorldCaptureState(handles.data(),ids.data(),static_cast<uint32_t>(ids.size()),result.native.data(),n)!=n) {
            error=WorldStateLastError(); return false;
        }
        session.scenes[session.active]=std::move(result); return true;
    }
    bool restore(const RuntimeScene& scene,const world::Snapshot& saved,std::string& error) {
        std::vector<uint32_t> handles; std::vector<const char*> ids; keys(scene,handles,ids);
        if (!WorldRestoreState(handles.data(),ids.data(),static_cast<uint32_t>(ids.size()),saved.native.data(),static_cast<uint32_t>(saved.native.size()))) {
            error=WorldStateLastError(); return false;
        }
        // Existing scripts can initialize a transform while they reinstall subscriptions.
        for (const auto& e : scene.entities) {
            auto v=saved.poses.at(e.identity).data();
            SetEntityLocalTransform(e.engine_entity,v,v+3,v+6);
        }
        return true;
    }
    bool saveReady() const {
        return pendingSave.valid() && pendingSave.wait_for(std::chrono::seconds(0))==std::future_status::ready;
    }
    bool waitSave(std::string& error) {
        if (!pendingSave.valid()) return true;
        auto outcome=pendingSave.get();
        if (outcome.empty()) {
            knownSlots[lastSavedSlot]=pendingRevision;
            recoveredSlots.erase(lastSavedSlot);
            return true;
        }
        error=std::move(outcome); return false;
    }
    bool save(const std::string& slot,std::string& error) {
        if (!waitSave(error)) return false;
        auto file=slotDirectory/(slot+".sav");
        auto rev=knownSlots.find(slot);
        if (rev==knownSlots.end()) {
            std::string existing;
            world::SlotRevision current;
            if (!world::slotBytes(file,existing,current,error)) return false;
            rev=knownSlots.emplace(slot,current).first;
        }
        lastSavedSlot=slot;
        auto bytes=world::encode(session);
        pendingRevision={true,world::checksum(bytes)};
        pendingSave=std::async(std::launch::async,
            [file, bytes=std::move(bytes), expected=rev->second, manifest=package,
             retainPrevious=recoveredSlots.contains(slot)] {
                std::string message;
                if (world::writeSlot(file,manifest,bytes,expected,message,retainPrevious))
                    PRIMAL_LOG_STREAM(Info,"World") << "saved " << file.string() << std::endl;
                return message;
            });
        return true;
    }
    bool load(const std::string& slot,world::Session& candidate,std::string& error,bool previous=false) {
        if (!waitSave(error)) return false;
        world::SlotRevision observed;
        if (!world::readSlot(slotDirectory/(slot+".sav"),package,candidate,error,previous,&observed)) return false;
        knownSlots[slot]=observed;
        if (previous) recoveredSlots.insert(slot);
        else recoveredSlots.erase(slot);
        return true;
    }
private:
    std::shared_ptr<Preparation> prefetch, queued;
    std::mutex workMutex;
    std::condition_variable wake;
    bool stopping{};
    std::thread worker;

    bool startPrefetch(const std::string& id, std::string& error) {
        if (id==session.active || (prefetch && prefetch->id==id)) return true;
        auto job=std::make_shared<Preparation>();
        job->id=id;
        if (const char* v=std::getenv("PRIMAL_WORLD_PREFETCH_BYTES")) {
            const auto end=v+std::strlen(v);
            auto parsed=std::from_chars(v,end,job->limit);
            if (parsed.ec!=std::errc{} || parsed.ptr!=end) {
                error="invalid world prefetch byte budget"; return false;
            }
        }
        // The inactive snapshot is immutable until release. Only poses and
        // instance definitions participate in the CPU decode, never Lua state.
        if (auto saved=session.scenes.find(id); saved!=session.scenes.end()) {
            job->saved.emplace();
            job->saved->poses=saved->second.poses;
            job->saved->instances=saved->second.instances;
        }
        if (!worker.joinable()) worker=std::thread(&WorldPlayback::runPrefetch,this);
        cancelPrefetch();
        prefetch=job;
        {
            std::lock_guard lock(workMutex);
            queued=std::move(job);
        }
        wake.notify_one();
        player_stage::event("prefetch",id.c_str());
        return true;
    }

    void runPrefetch() {
        for (;;) {
            std::shared_ptr<Preparation> job;
            {
                std::unique_lock lock(workMutex);
                wake.wait(lock,[&]{return stopping || queued;});
                if (stopping) return;
                job=std::move(queued);
            }
            if (job->cancelled) continue;
            if (!job->add(manifest) || job->sources.at(manifest)!=manifestVersion) {
                if (job->error.empty()) job->error="world manifest changed";
            } else if (!decode(package,job->id,job->saved ? &*job->saved : nullptr,
                               job->scene,job->dynamic,job->error,job.get()) && job->error.empty()) {
                job->error="world prefetch failed";
            }
            job->done=true;
        }
    }
    std::map<std::string,world::SlotRevision> knownSlots;
    std::set<std::string> recoveredSlots;
    world::SlotRevision pendingRevision;
    std::future<std::string> pendingSave;
};
