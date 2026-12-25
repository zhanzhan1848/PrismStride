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
    struct Request {
        std::string op, key;
        PrefabInstance instance;
        std::uint64_t timingId{};
    };
    std::vector<Request> requests;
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
        if (op=="switch") {
            req.key=sceneKey(key);
            if (req.key.empty()) { result="unknown or ambiguous scene: "+key; return false; }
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
        if (player_stage::enabled()) {
            req.timingId = ++player_stage::next_request;
            const auto previous = player_stage::request;
            player_stage::request = req.timingId;
            player_stage::event(op == "switch" || op == "new" ? "request_scene" : "request", req.key.c_str());
            player_stage::request = previous;
        }
        requests.push_back(std::move(req)); return true;
    }

    bool prepare(const std::string& id, const world::Snapshot* saved, RuntimeScene& out,
                 PrefabInstances& dynamic, std::string& error) const {
        player_stage::Scope timing("prepare", id);
        const auto path=package.scenes.find(id);
        if (path==package.scenes.end() || !LoadRuntimeScene(path->second,out)) {
            error="cannot load scene "+id; return false;
        }
        if (saved) {
            if (!dynamic.parse(saved->instances,error)) return false;
            for (const auto& inst : dynamic.live) {
                auto prefab=package.prefabs.find(inst.prefab);
                if (prefab==package.prefabs.end() || !inst.id.starts_with(id+":")) {
                    error="invalid prefab in saved scene "+id; return false;
                }
                if (!ExpandPrefab(out,prefab->second,inst,error)) return false;
            }
        }
        std::map<std::string,const RuntimeEntity*> ids;
        for (auto& e : out.entities) {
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
                std::error_code ec;
                if (!std::filesystem::is_regular_file(ResolveAssetPath(*dependency,path->second),ec)) {
                    error="missing dependency for "+e.name+": "+*dependency; return false;
                }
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
                if (!LoadRuntimeScene(other->second,target)) { error="cannot inspect referenced scene "+other->first; return false; }
                auto& targets=referenced[other->first];
                for (const auto& item : target.entities) targets.insert(item.identity);
            }
            if (!referenced[e.reference_scene].contains(e.reference_entity)) { error="missing reference from "+e.identity+" to "+e.reference_scene+"/"+e.reference_entity; return false; }
        }
        timing.ok = true;
        return true;
    }

    bool validateSuspended(const world::Session& candidate, std::string& error) const {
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
    std::map<std::string,world::SlotRevision> knownSlots;
    std::set<std::string> recoveredSlots;
    world::SlotRevision pendingRevision;
    std::future<std::string> pendingSave;
};
