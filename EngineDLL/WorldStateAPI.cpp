#include "WorldStateAPI.h"
#include "Components/AnimationPlayer.h"
#include "Components/Script.h"
#include "Components/ScriptFilesystem.h"
#include "Components/ScriptEventBus.h"
#include "Components/ScriptState.h"
#include "Gameplay/GameplayRuntime.h"
#include "Navigation/NavigationRuntime.h"
#include "Scripting/LuaBackend.h"
#include "Simulation/SimulationAPI.h"
#include "../Tools/PrimalPlayer/WorldSession.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <vector>

EDITOR_INTERFACE u32 PhysicsCharacterGetEntityState(u32 entity, float* state);
EDITOR_INTERFACE u32 GetEntityLocalTransform(u32 entity, float* trs);
EDITOR_INTERFACE void SetEntityLocalTransform(u32 entity, const float* position, const float* rotation, const float* scale);

namespace {
using namespace prism;
namespace world = prism::player::world;

struct PlayWorld {
    world::Package package;
    world::Session session;
    world::SlotRevision revision;
    std::filesystem::path slot;
    bool checkpoint{};
};

namespace gp = gameplay::runtime;
namespace nav = navigation::runtime;
using script::StateValue;
using Fields = script::ScriptState::fields;
struct Event {
    std::string name, bytes, type_owner;
    StateValue lua_value;
};
constexpr u32 kWorldVersion = 2;
constexpr u32 kWorldMagic = 0x53575250; // PRWS in little endian
constexpr size_t kMaxBytes = 64 * 1024 * 1024;
constexpr u32 kMaxItems = 131072;

thread_local std::string last_error;

bool reject(const std::string& message)
{
    last_error = message;
    return false;
}

// Length-prefixed UTF-8 strings and little-endian IEEE floating point preserve
// binary event payloads and exact timer bits. No process-local handles are encoded.
class Archive {
public:
    Archive() = default;
    Archive(const void* input, size_t length)
        : reading(true), data(static_cast<const u8*>(input)), size(length) {}

    bool bytes(void* value, size_t n) {
        if (reading) {
            if (n > size - position) return false;
            if (n) std::memcpy(value, data + position, n);
            position += n;
        } else {
            if (n > kMaxBytes - output.size()) return false;
            const auto* first = static_cast<const u8*>(value);
            if (n) output.insert(output.end(), first, first + n);
        }
        return true;
    }
    template<class T> bool integer(T& v) {
        static_assert(std::is_unsigned_v<T>);
        u8 b[sizeof(T)]{};
        if (!reading)
            for (size_t i = 0; i < sizeof(T); ++i) b[i] = static_cast<u8>(v >> (8*i));
        if (!bytes(b, sizeof(b))) return false;
        if (reading) {
            v = 0;
            for (size_t i = 0; i < sizeof(T); ++i) v |= static_cast<T>(b[i]) << (8*i);
        }
        return true;
    }
    template<class T> bool real(T& v) {
        using Bits = std::conditional_t<sizeof(T) == 4, u32, u64>;
        auto bits = std::bit_cast<Bits>(v);
        if (!integer(bits)) return false;
        // Engine builds with -ffast-math. Inspect exponent bits directly so
        // NaN/Inf from damaged input cannot enter the simulation.
        constexpr Bits exponent = sizeof(T) == 4 ? static_cast<Bits>(0x7f800000u) :
                                                   static_cast<Bits>(0x7ff0000000000000ull);
        if ((bits & exponent) == exponent) return false;
        v = std::bit_cast<T>(bits);
        return true;
    }
    bool flag(bool& v) {
        u8 b = v ? 1 : 0;
        if (!integer(b) || b > 1) return false;
        v = b != 0;
        return true;
    }
    bool str(std::string& s) {
        if (s.size() > kMaxBytes) return false;
        u32 length = static_cast<u32>(s.size());
        if (!integer(length) || length > kMaxBytes || (reading && length > size - position)) return false;
        if (reading) s.resize(length);
        return bytes(s.data(), length);
    }
    template<class T, class F> bool list(std::vector<T>& values, F element) {
        u32 n = static_cast<u32>(values.size());
        if (!integer(n) || n > kMaxItems || (reading && n > size - position)) return false;
        if (reading) {
            for (u32 i = 0; i < n; ++i) {
                T item{};
                if (!element(item)) return false;
                values.push_back(std::move(item));
            }
        } else for (auto& item : values) if (!element(item)) return false;
        return true;
    }
    template<class T, class F> bool fields(std::unordered_map<std::string,T>& values, F element) {
        std::vector<std::string> keys;
        if (!reading) {
            for (const auto& entry : values) keys.push_back(entry.first);
            std::sort(keys.begin(), keys.end());
        }
        if (!list(keys, [&](std::string& k) { return str(k); })) return false;
        for (const auto& k : keys) {
            if (reading && !values.try_emplace(k).second) return false;
            if (!element(values.at(k))) return false;
        }
        return true;
    }

    bool reading{};
    const u8* data{};
    size_t size{}, position{};
    std::vector<u8> output;
};

bool state_value(Archive& ar, StateValue& v, unsigned depth)
{
    if (depth > 32) return false;
    u8 tag = static_cast<u8>(v.tag);
    if (!ar.integer(tag)) return false;
    v.tag = static_cast<StateValue::Tag>(tag);
    switch (v.tag) {
        case StateValue::Tag::Nil: return true;
        case StateValue::Tag::Bool: return ar.flag(v.b);
        case StateValue::Tag::Number: return ar.real(v.n);
        case StateValue::Tag::String: return ar.str(v.s);
        case StateValue::Tag::Table:
            return ar.fields(v.t, [&](StateValue& child) { return state_value(ar, child, depth+1); });
    }
    return false;
}

bool state_fields(Archive& ar, Fields& fields) {
    return ar.fields(fields, [&](StateValue& value) { return state_value(ar, value, 0); });
}

bool rules(Archive& ar, std::vector<gp::rule_progress>& rows) {
    return ar.list(rows, [&](auto& r) {
        return ar.str(r.key) && ar.real(r.elapsed) && ar.integer(r.flags) &&
            ar.fields(r.counts, [&](u32& count) { return ar.integer(count); });
    });
}

struct NavigationState {
    u64 source{};
    navigation::move_task task;
};

bool navigation_task(Archive& ar, NavigationState& n) {
    auto& t = n.task;
    u8 state = static_cast<u8>(t.state);
    u32 failure = static_cast<u32>(t.failure);
    const auto vec3 = [&](math::v3& v) {
        float x = v.x, y = v.y, z = v.z;
        if (!ar.real(x) || !ar.real(y) || !ar.real(z)) return false;
        v = {x, y, z};
        return true;
    };
    if (!ar.integer(n.source) || !ar.integer(state) || state > u8(navigation::move_state::failed) ||
        !ar.integer(failure) || failure > u32(navigation::nav_error::internal) ||
        !vec3(t.target) || !ar.real(t.speed) || t.speed < 0 ||
        !ar.real(t.arrival_radius) || t.arrival_radius < 0 || !ar.flag(t.arrived_event_fired) ||
        !ar.integer(t.next_waypoint) || !ar.list(t.path, vec3)) return false;
    t.state = static_cast<navigation::move_state>(state);
    t.failure = static_cast<navigation::nav_error>(failure);
    return t.state != navigation::move_state::moving ||
           (!t.path.empty() && t.next_waypoint < t.path.size() && t.speed > 0);
}

bool animation_state(Archive& ar, animation_player::player_snapshot& a) {
    if (!ar.integer(a.clip_index) || !ar.real(a.speed) || !ar.real(a.time) ||
        !ar.integer(a.playing) || a.playing > 1 ||
        !ar.integer(a.loop) || a.loop > 1 ||
        !ar.integer(a.step_index))
        return false;
    return ar.list(a.ik_goals, [&](animation_player::ik_goal_snapshot& g) {
        return ar.integer(g.chain_index) &&
            ar.real(g.target[0]) && ar.real(g.target[1]) && ar.real(g.target[2]) &&
            ar.real(g.pole[0]) && ar.real(g.pole[1]) && ar.real(g.pole[2]) &&
            ar.real(g.weight) && g.weight >= 0.f && g.weight <= 1.f &&
            ar.integer(g.active) && g.active <= 1;
    });
}

struct EntityState {
    std::string stable, script_type_owner;
    gp::entity_progress gameplay;
    Fields properties, type_fields;
    std::optional<NavigationState> navigation;
    std::optional<animation_player::player_snapshot> animation;
};

bool entity_state(Archive& ar, EntityState& e, u32 version) {
    bool has_nav = e.navigation.has_value();
    if (!ar.str(e.stable) || e.stable.empty() || !ar.str(e.script_type_owner) ||
        !rules(ar, e.gameplay.machines) || !rules(ar, e.gameplay.triggers) ||
        !rules(ar, e.gameplay.tasks) || !state_fields(ar, e.properties) ||
        !state_fields(ar, e.type_fields) || !ar.flag(has_nav)) return false;
    if (has_nav) {
        if (ar.reading) e.navigation.emplace();
        if (!navigation_task(ar, *e.navigation)) return false;
    }
    if (version >= 2) {
        bool has_anim = e.animation.has_value();
        if (!ar.flag(has_anim)) return false;
        if (has_anim) {
            if (ar.reading) e.animation.emplace();
            if (!animation_state(ar, *e.animation)) return false;
        }
    }
    return true;
}

struct SceneState {
    u32 gameplay_frame{};
    script::world_clock clock{};
    Fields shared;
    std::vector<EntityState> entities;
    std::vector<Event> events;
};

bool scene_state(Archive& ar, SceneState& s) {
    u32 magic = kWorldMagic, version = kWorldVersion;
    if (!ar.integer(magic) || magic != kWorldMagic || !ar.integer(version) || (version != 1 && version != kWorldVersion))
        return reject("unsupported native world state format/version");
    if (!ar.integer(s.gameplay_frame) || !ar.integer(s.clock.frame) || !ar.real(s.clock.elapsed) ||
        !ar.real(s.clock.dt) || s.clock.elapsed < 0 || s.clock.dt < 0 || !state_fields(ar, s.shared) ||
        !ar.list(s.entities, [&](auto& e) { return entity_state(ar, e, version); }) ||
        !ar.list(s.events, [&](Event& e) {
            return ar.str(e.name) && !e.name.empty() && e.name.find('\0') == std::string::npos &&
                   ar.str(e.type_owner) && (e.type_owner.empty() ? ar.str(e.bytes) : state_value(ar, e.lua_value, 0));
        }))
        return reject("invalid or oversized native world state");
    return true;
}

using IdentityMap = std::map<std::string,u32>;

bool identities(const u32* handles, const char* const* ids, u32 count, IdentityMap& by_id) {
    if ((count && (!handles || !ids)) || count > kMaxItems) return reject("invalid world identity list");
    std::set<u32> used;
    for (u32 i = 0; i < count; ++i) {
        if (!ids[i] || !ids[i][0] || handles[i] == u32_invalid_id ||
            !by_id.emplace(ids[i], handles[i]).second || !used.insert(handles[i]).second)
            return reject("invalid or duplicate native/stable entity identity");
    }
    return true;
}
}

EDITOR_INTERFACE int WorldCaptureState(const u32* handles, const char* const* ids, u32 count,
                                       void* destination, u32 capacity)
{
    last_error.clear();
    IdentityMap by_id;
    if (!identities(handles, ids, count, by_id)) return -1;
    SceneState scene;
    if (script::filesystem().has_pending_reads() || !script::capture_world_clock(scene.clock)) {
        reject("wait for pending script callbacks/reloads before saving");
        return -1;
    }
    scene.gameplay_frame = gp::frame_count();
    scene.shared = script::state().world_fields();
    std::map<u64,std::string> type_owners;
    for (const auto& [stable, handle] : by_id) {
        auto& e = scene.entities.emplace_back();
        e.stable = stable;
        e.gameplay = gp::capture_progress(handle);
        e.properties = script::state().entity_fields(handle);
        const auto type = lua_backend::LuaBackend::instance().type_for_entity(handle);
        if (type != u64_invalid_id) {
            const auto [it, inserted] = type_owners.emplace(type, stable);
            e.script_type_owner = it->second;
            if (inserted) e.type_fields = script::state().type_fields(type);
        }
        if (auto* task = nav::find_task(handle)) {
            if (task->state == navigation::move_state::moving && task->generation != nav::generation()) {
                reject("wait for stale navigation task to settle: " + stable);
                return -1;
            }
            e.navigation = NavigationState{nav::asset_hash(), *task};
        }
        animation_player::player_snapshot anim_snap{};
        if (animation_player::capture_snapshot(handle, anim_snap)) {
            e.animation = std::move(anim_snap);
        }
    }
    auto& backend = lua_backend::LuaBackend::instance();
    if (!script::script_event_bus::instance().visit_pending_events([&](const auto& queued) {
        auto& event = scene.events.emplace_back();
        event.name = queued.event_name;
        if (queued.portable_bytes) {
            if (queued.payload_size > kMaxBytes) return reject("oversized event: " + event.name);
            event.bytes.assign(static_cast<const char*>(queued.payload), queued.payload_size);
        } else {
            u64 type{};
            std::string reason;
            if (!backend.capture_event(queued.payload, queued.payload_size, queued.deleter, type,
                                       event.lua_value, reason))
                return reject(event.name + ": " + reason);
            auto owner = type_owners.find(type);
            if (owner == type_owners.end()) return reject("no live owner for Lua event " + event.name);
            event.type_owner = owner->second;
        }
        return true;
    })) {
        if (last_error.empty()) reject("wait for nonportable pending script events before saving");
        return -1;
    }
    Archive ar;
    if (!scene_state(ar, scene)) return -1;
    if (!destination && !capacity) return static_cast<int>(ar.output.size());
    if (!destination || ar.output.size() > capacity) {
        reject("native world state destination too small");
        return -1;
    }
    std::memcpy(destination, ar.output.data(), ar.output.size());
    return static_cast<int>(ar.output.size());
}

EDITOR_INTERFACE int WorldValidateState(const char* const* ids, u32 count, const void* bytes, u32 size)
{
    last_error.clear();
    if (!bytes || !size || size > kMaxBytes || (count && !ids) || count > kMaxItems)
        return reject("invalid suspended native world state");
    std::set<std::string> entities;
    for (u32 i=0; i<count; ++i)
        if (!ids[i] || !ids[i][0] || !entities.emplace(ids[i]).second)
            return reject("invalid suspended scene identities");
    Archive ar(bytes,size);
    SceneState scene;
    if (!scene_state(ar,scene)) return 0;
    if (ar.position!=size || scene.entities.size()!=entities.size())
        return reject("suspended native state length or entity count mismatch");

    std::set<std::string> typeOwners;
    auto current=entities.begin();
    for (const auto& e : scene.entities) {
        if (e.stable != *current++) return reject("unresolved suspended entity: " + e.stable);
        if (e.stable == e.script_type_owner) typeOwners.insert(e.stable);
        if (!e.script_type_owner.empty() && !typeOwners.contains(e.script_type_owner))
            return reject("invalid suspended script owner: " + e.stable);
        if ((!e.type_fields.empty() && e.script_type_owner!=e.stable) || e.gameplay.machines.size()>1)
            return reject("invalid suspended entity schema: " + e.stable);
        auto valid=[](const auto& rows,u32 maxFlags) {
            return std::all_of(rows.begin(),rows.end(),[&](const auto& r) {
                return !r.key.empty() && r.flags<=maxFlags && r.elapsed>=0;
            });
        };
        if (!valid(e.gameplay.machines,0) || !valid(e.gameplay.triggers,3) || !valid(e.gameplay.tasks,2))
            return reject("invalid suspended gameplay rule: " + e.stable);
    }
    for (const auto& event : scene.events) {
        if (event.type_owner.empty()) continue;
        if (!typeOwners.contains(event.type_owner))
            return reject("unresolved suspended event owner: " + event.name);
        if (!lua_backend::LuaBackend::validate_event(event.lua_value))
            return reject("invalid suspended Lua event: " + event.name);
    }
    return 1;
}

EDITOR_INTERFACE int WorldRestoreState(const u32* handles, const char* const* ids, u32 count,
                                       const void* bytes, u32 size)
{
    last_error.clear();
    IdentityMap by_id;
    if (!bytes || !size || size > kMaxBytes) return reject("invalid native world state length");
    if (!identities(handles, ids, count, by_id)) return 0;
    Archive ar(bytes, size);
    SceneState scene;
    if (!scene_state(ar, scene)) return 0;
    if (ar.position != size || scene.entities.size() != by_id.size())
        return reject("native state length or entity count mismatch");
    auto it = by_id.begin();
    std::map<u64,std::string> type_owners;
    for (const auto& e : scene.entities) {
        if (it->first != e.stable) return reject("unresolved persistent entity: " + e.stable);
        const auto handle = it++->second;
        const auto type = lua_backend::LuaBackend::instance().type_for_entity(handle);
        const auto owner = type == u64_invalid_id ? "" : type_owners.emplace(type, e.stable).first->second;
        if (e.script_type_owner != owner || (!e.type_fields.empty() && owner != e.stable))
            return reject("script type identity mismatch: " + e.stable);
        if (!gp::restore_progress(handle, e.gameplay, false))
            return reject("gameplay rule schema mismatch: " + e.stable);
        if (e.navigation && (!nav::has_asset() || e.navigation->source != nav::asset_hash()))
            return reject("navigation asset mismatch: " + e.stable);
        if (e.animation && !animation_player::exists(game_entity::entity_id{ handle }))
            return reject("missing animation player component: " + e.stable);
    }
    auto& backend = lua_backend::LuaBackend::instance();
    for (const auto& e : scene.events) if (!e.type_owner.empty()) {
        auto it = by_id.find(e.type_owner);
        if (it == by_id.end() || !backend.restore_event(backend.type_for_entity(it->second), e.name, e.lua_value, false))
            return reject("invalid saved Lua event: " + e.name);
    }
    gp::restore_frame(scene.gameplay_frame);
    script::restore_world_clock(scene.clock);
    script::state().restore_world_fields(std::move(scene.shared));
    for (auto& e : scene.entities) {
        auto handle = by_id.at(e.stable);
        gp::restore_progress(handle, e.gameplay, true);
        script::state().restore_entity_fields(handle, std::move(e.properties));
        if (e.script_type_owner == e.stable)
            script::state().restore_type_fields(lua_backend::LuaBackend::instance().type_for_entity(handle),
                                               std::move(e.type_fields));
        if (e.navigation) nav::restore_task(handle, std::move(e.navigation->task));
        else nav::remove_entity(handle);
        if (e.animation) animation_player::restore_snapshot(handle, *e.animation);
    }
    auto& bus = script::script_event_bus::instance();
    bus.discard_pending_events();
    for (const auto& e : scene.events) {
        if (e.type_owner.empty()) bus.emit_portable_bytes(e.name, e.bytes);
        else backend.restore_event(backend.type_for_entity(by_id.at(e.type_owner)), e.name, e.lua_value, true);
    }
    return backend.finish_world_restore(last_error) ? 1 : 0;
}

EDITOR_INTERFACE const char* WorldStateLastError() { return last_error.c_str(); }

EDITOR_INTERFACE void WorldDiscardPendingState() {
    script::script_event_bus::instance().discard_pending_events();
    script::state().clear_world_fields();
}

EDITOR_INTERFACE void WorldSetRestoringScripts(int active) {
    lua_backend::LuaBackend::instance().restoring_world = active != 0;
}

EDITOR_INTERFACE void* WorldPlayOpen(const char* project, const char* const* scenes, u32 count,
                                     const char* slot, int load)
{
    last_error.clear();
    if (!project || !world::safeKey(project) || !count || !scenes || !slot || !*slot) {
        reject("missing Play project, scenes or slot");
        return nullptr;
    }
    auto play = std::make_unique<PlayWorld>();
    for (u32 i = 0; i < count; ++i) {
        if (!scenes[i] || !world::safeKey(scenes[i]) ||
            !play->package.scenes.try_emplace(scenes[i]).second) {
            reject("invalid or duplicate Play scene");
            return nullptr;
        }
    }
    play->slot = std::filesystem::u8path(slot);
    play->package.project = project;
    if (load) {
        if (!world::readSlot(play->slot, play->package, play->session, last_error, false, &play->revision))
            return nullptr;
        for (const auto& [id, snapshot] : play->session.scenes) {
            std::vector<const char*> ids;
            for (const auto& pose : snapshot.poses) ids.push_back(pose.first.c_str());
            if (!WorldValidateState(ids.data(), static_cast<u32>(ids.size()), snapshot.native.data(),
                                    static_cast<u32>(snapshot.native.size()))) return nullptr;
        }
    } else {
        play->session.project = project;
        play->session.active = scenes[0];
        // An unavailable save location must not prevent Play. writeSlot rechecks
        // the observed revision under the file lock before it replaces anything.
        std::string bytes, error;
        world::slotBytes(play->slot, bytes, play->revision, error);
    }
    return play.release();
}

EDITOR_INTERFACE void WorldPlayClose(void* session)
{
    delete static_cast<PlayWorld*>(session);
}

EDITOR_INTERFACE const char* WorldPlayActive(void* session)
{
    return session ? static_cast<PlayWorld*>(session)->session.active.c_str() : nullptr;
}

EDITOR_INTERFACE int WorldPlayCapture(void* session, const char* scene, const u32* handles,
                                      const char* const* ids, u32 count, uint64_t steps,
                                      const char* instances, int checkpoint)
{
    last_error.clear();
    auto* play = static_cast<PlayWorld*>(session);
    if (!play) return reject("missing Play session");
    play->checkpoint = false;
    if (!scene || !play->package.scenes.contains(scene) || !count || !handles || !ids || !instances)
        return reject("missing Play scene or player");

    float motor[8]{};
    const bool supported = simulation::can_rebuild_play_world(game_entity::entity_id{handles[0]}) &&
                           PhysicsCharacterGetEntityState(handles[0], motor);
    if (!world::canCapturePhysics(!supported, true, motor, checkpoint != 0)) {
        if (!supported) return reject("persistent solver state is unsupported in this Play scene");
        return reject(!motor[3] ? "player must be grounded" : "player must be stationary");
    }

    world::Snapshot snapshot;
    snapshot.steps = steps;
    snapshot.instances = instances;
    const int n = WorldCaptureState(handles, ids, count, nullptr, 0);
    if (n <= 0) return 0;
    snapshot.native.resize(n);
    if (WorldCaptureState(handles, ids, count, snapshot.native.data(), n) != n) return 0;
    for (u32 i = 0; i < count; ++i) {
        if (!GetEntityLocalTransform(handles[i], snapshot.poses[ids[i]].data()))
            return reject(std::string("cannot capture local transform: ") + ids[i]);
    }

    auto& state = play->session;
    state.active = scene;
    state.scenes[state.active] = std::move(snapshot);
    state.step = 0;
    for (const auto& entry : state.scenes) state.step += entry.second.steps;
    play->checkpoint = checkpoint != 0;
    return 1;
}

EDITOR_INTERFACE int WorldPlaySave(void* session)
{
    auto* play = static_cast<PlayWorld*>(session);
    if (!play || !play->checkpoint) return reject("capture a stationary checkpoint before saving");
    last_error.clear();
    const auto bytes = world::encode(play->session);
    if (!world::writeSlot(play->slot, play->package, bytes, play->revision, last_error)) return 0;
    play->revision = {true, world::checksum(bytes)};
    play->checkpoint = false;
    return 1;
}

EDITOR_INTERFACE const char* WorldPlaySnapshot(void* session, const char* scene, const char* playerStableId,
                                              float* playerTrs9, uint64_t* steps)
{
    last_error.clear();
    auto* play = static_cast<PlayWorld*>(session);
    if (!play || !scene || !play->package.scenes.contains(scene) || !playerStableId || !playerTrs9 || !steps) {
        reject("invalid Play snapshot request");
        return nullptr;
    }
    const auto saved = play->session.scenes.find(scene);
    if (saved == play->session.scenes.end()) return nullptr;
    const auto& snapshot = saved->second;
    const auto pose = snapshot.poses.find(playerStableId);
    if (pose == snapshot.poses.end()) {
        reject("unresolved saved player identity");
        return nullptr;
    }
    std::copy_n(pose->second.data(), 9, playerTrs9);
    *steps = snapshot.steps;
    return snapshot.instances.c_str();
}

EDITOR_INTERFACE int WorldPlayRestore(void* session, const char* scene, const u32* handles,
                                      const char* const* ids, u32 count, int mana)
{
    last_error.clear();
    auto* play = static_cast<PlayWorld*>(session);
    if (!play || !scene || !play->package.scenes.contains(scene) || !count || !handles || !ids)
        return reject("missing Play scene or player");
    if (!simulation::can_rebuild_play_world(game_entity::entity_id{handles[0]}))
        return reject("persistent solver state is unsupported in this Play scene");
    auto& state = play->session;
    const auto saved = state.scenes.find(scene);
    if (saved != state.scenes.end()) {
        const auto& snapshot = saved->second;
        if (!WorldRestoreState(handles, ids, count, snapshot.native.data(),
                               static_cast<u32>(snapshot.native.size()))) return 0;
        // The host already rebuilt the player at the entry point or stored feet.
        for (u32 i = 1; i < count; ++i) {
            const float* trs = snapshot.poses.at(ids[i]).data();
            SetEntityLocalTransform(handles[i], trs, trs + 3, trs + 6);
        }
    } else if (mana < 0) {
        return reject("missing saved Play scene");
    }

    if (mana >= 0)
        script::state().set({"entities", std::to_string(handles[0]), "mana"},
                            StateValue::make_number(mana), handles[0]);
    state.active = scene;
    play->checkpoint = false;
    return 1;
}
