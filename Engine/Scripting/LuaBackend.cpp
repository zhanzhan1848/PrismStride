#include "Components/ScriptEventBus.h"
#include "LuaBackend.h"
#include "Components/Script.h"
#include "Components/ScriptExternal.h"
#include "Components/ScriptState.h"
#include "Components/ScriptFilesystem.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <array>
#include <algorithm>
#include <charconv>
#include <cmath>
#include <unordered_set>
#include <stdexcept>

extern "C" {
#include "lua.h"
#include "lauxlib.h"
#include "lualib.h"
}

namespace prism::lua_backend {

// === Adapter callbacks (forward decls; definitions below) ===
static void my_begin_play(void* user_data);
static void my_update(void* user_data, float dt);
static void my_fixed_update(void* user_data, float dt);
static void my_late_update(void* user_data, float dt);
static void my_destroy(void* user_data);
static void my_reflect(void* user_data, property_visitor_c visitor);
// === Phase 2b.3: reload hooks ===
static void my_on_reload(void* user_data, void* old_state);
static void* lua_capture_state_for_reload(void* user_data);
static void lua_delete_captured_state(void* state);
static void* lua_recreate_instance_user_data_for_reload(
    void* type_user_data, u64 entity_id, u64 script_id);

// Phase 2b.1/2b.3: instance table factory (used by create_instance + my_begin_play).
static int make_instance_table(LuaScriptType* type);

// Phase 2b.2 forward decls (bus trampolines + Lua C functions; defined below).
static void lua_event_trampoline(void* user_data, const void* payload, u64 size);
static void lua_payload_deleter(void* raw);
static int lua_bus_on(lua_State* L);
static int lua_bus_off(lua_State* L);
static int lua_bus_emit(lua_State* L);
static void register_bus_table(lua_State* L);
static void release_sub_record(LuaSubRecord* rec);

// Phase 2b.6: post(fn) global — immediate post_to_main_thread binding.
static void lua_post_trampoline(lua_State* L, int ref);
static int  lua_post(lua_State* L);
static int  lua_post_delayed(lua_State* L);
static int  lua_post_delayed_wall(lua_State* L);
static void register_post_functions(lua_State* L);
static void register_sandbox_globals(lua_State* L);
static void register_state_table(lua_State* L);
static void register_file_table(lua_State* L);
static void register_engine_table(lua_State* L);

LuaBackend& LuaBackend::instance() {
    static LuaBackend inst;
    return inst;
}

// DLL 层安装的额外 Lua 全局注册器（self 表等）。默认空。
static LuaBackend::lua_globals_registrar g_extra_globals_registrar = nullptr;
void LuaBackend::set_extra_globals_registrar(lua_globals_registrar fn) {
    g_extra_globals_registrar = fn;
}

u64 LuaBackend::type_for_entity(u64 id) const {
    if (id >= u32_invalid_id) return u64_invalid_id;
    const auto component = script::get_component_for_entity(game_entity::entity_id{static_cast<u32>(id)});
    auto found = instances_.find(static_cast<u64>(component.get_id()));
    return found != instances_.end() && found->second->entity_id == id
        ? found->second->type->type_id : u64_invalid_id;
}

void LuaBackend::initialize() {
    initialized_ = true;
}

void LuaBackend::shutdown() {
    if (!initialized_) return;
    initialized_ = false;

    // Phase 2b.9: shut down ScriptFilesystem BEFORE closing lua_State*s.
    // Pending async callbacks hold luaL_ref integers; if L is closed first,
    // the refs dangle and the worker thread can corrupt heap.
    prism::script::filesystem().shutdown();

    // Phase 2b.2: clear bus state. Any remaining subscriptions are leaks
    // (my_destroy should have cleaned them; this is a safety net for tests
    // that don't remove_for_entity before shutdown).
    for (auto& kv : inst_subs_) {
        for (auto* rec : kv.second) {
            release_sub_record(rec);
        }
    }
    inst_subs_.clear();
    sub_to_rec_.clear();
    current_instance_ = nullptr;

    for (auto& t : types_) {
        if (t.lua_state) {
            lua_State* L = (lua_State*)t.lua_state;
            lua_close(L);
            t.lua_state = nullptr;
        }
    }
    types_.clear();
    // instances_ cleared by unique_ptr destructors. Lua tables already
    // unref'd in my_destroy; clearing the map drops the LuaScriptInstance
    // structs themselves.
    instances_.clear();
}

u64 LuaBackend::register_type(const char* type_name, const char* lua_file_path) {
    if (!initialized_) {
        std::fprintf(stderr, "LuaBackend::register_type called before initialize()\n");
        return u64_invalid_id;
    }

    // 1. Create Lua state + apply sandbox whitelist (replaces luaL_openlibs).
    lua_State* L = luaL_newstate();
    if (!L) {
        std::fprintf(stderr, "luaL_newstate failed for %s\n", type_name);
        return u64_invalid_id;
    }
    register_sandbox_globals(L);

    // 2. Load + execute the Lua file. The file should return a table.
    int rc = luaL_dofile(L, lua_file_path);
    if (rc != LUA_OK) {
        const char* err = lua_tostring(L, -1);
        std::fprintf(stderr, "Lua load error in %s: %s\n", lua_file_path,
                     err ? err : "(unknown)");
        lua_close(L);
        return u64_invalid_id;
    }

    // 3. The file's return value (table) is on top of stack. Verify it's a table.
    if (lua_type(L, -1) != LUA_TTABLE) {
        std::fprintf(stderr, "Lua script %s did not return a table\n", lua_file_path);
        lua_pop(L, 1);
        lua_close(L);
        return u64_invalid_id;
    }

    // 4. Store the table in the registry, get a ref handle.
    int ref = luaL_ref(L, LUA_REGISTRYINDEX);  // pops the table

    // 5. Build LuaScriptType entry. Push to types_ BEFORE registering so we
    //    can hand the engine a stable pointer to the slot. types_ does not
    //    grow after startup registration (spec §9.1), so &types_.back() is
    //    safe for the engine's lifetime of this type_id.
    LuaScriptType type{};
    type.type_name = type_name;
    type.file_path = lua_file_path;  // === Phase 2b.3 === for reload_type
    type.lua_state = L;
    type.script_table_ref = ref;
    type.type_id = u64_invalid_id;  // filled below

    types_.push_back(type);
    LuaScriptType* raw_type = &types_.back();

    // Phase 2b.2: expose the `bus` global on this type's lua_State before
    // any script hook (begin_play) can fire. register_bus_table must run
    // before script_register_external, which may dispatch begin_play.
    register_bus_table(L);
    register_post_functions(L);

    // Phase 2b.8: expose the `state` global for cross-instance shared state.
    // Must run after register_sandbox_globals (called earlier above) so the
    // sandbox whitelist does not nil out the `state` global.
    register_state_table(L);

    // Phase 2b.9: expose the `file` global for sandboxed filesystem access.
    // Runs after state so script reload semantics are unaffected.
    register_file_table(L);

    // Phase 2b.9: expose `engine.is_main_thread()` / `engine.current_thread_id()`.
    register_engine_table(L);

    // DLL 层额外全局（self 实体绑定表）——后端自身不接触 game_entity。
    if (g_extra_globals_registrar) g_extra_globals_registrar(L);

    // 6. Register with engine via Phase 1 C ABI. Type-level user_data is the
    //    LuaScriptType* (preserved for future type-level queries; not used
    //    by current adapters because instance_user_data is always non-NULL
    //    for Lua instances — effective_user_data() never falls back).
    script_external_callbacks cbs{};
    cbs.begin_play    = &my_begin_play;
    cbs.update        = &my_update;
    cbs.fixed_update  = &my_fixed_update;
    cbs.late_update   = &my_late_update;
    cbs.destroy       = &my_destroy;
    cbs.on_reload     = &my_on_reload;
    cbs.reflect       = &my_reflect;
    // === Phase 2b.3 ===
    cbs.capture_state_for_reload               = &lua_capture_state_for_reload;
    cbs.delete_captured_state                  = &lua_delete_captured_state;
    cbs.recreate_instance_user_data_for_reload = &lua_recreate_instance_user_data_for_reload;

    u64 type_id = script_register_external(type_name,
                                           /*user_data=*/(void*)raw_type, &cbs);
    if (type_id == u64_invalid_id) {
        std::fprintf(stderr, "script_register_external failed for %s\n", type_name);
        types_.pop_back();  // roll back the push
        luaL_unref(L, LUA_REGISTRYINDEX, ref);
        lua_close(L);
        return u64_invalid_id;
    }

    raw_type->type_id = type_id;

    // Phase 2b.8: register this type with ScriptState so state.types.<T>.* works.
    prism::script::state().register_type(type_id, type_name);

    return type_id;
}

u64 LuaBackend::create_instance(u64 type_id, u64 entity_id,
                                const char** param_keys,
                                const char** param_values,
                                u32 param_count) {
    LuaScriptType* type = find_type(type_id);
    if (!type) {
        std::fprintf(stderr, "create_instance: type_id %llu not found\n",
                     (unsigned long long)type_id);
        return u64_invalid_id;
    }

    lua_State* L = (lua_State*)type->lua_state;
    if (!L) {
        std::fprintf(stderr, "create_instance: lua_state null for type %llu\n",
                     (unsigned long long)type_id);
        return u64_invalid_id;
    }

    // === Phase 2b.1: per-instance table ===
    // Shallow-copy the root script table into a new instance table. The
    // instance table holds this instance's fields (e.g. update_count) so
    // multiple instances of the same type don't share state.
    int inst_ref = make_instance_table(type);
    if (inst_ref == LUA_NOREF) {
        std::fprintf(stderr, "create_instance: failed to make instance table\n");
        return u64_invalid_id;
    }

    // === Allocate LuaScriptInstance (heap, pointer-stable) ===
    auto inst = std::make_unique<LuaScriptInstance>();
    inst->type = type;
    inst->instance_table_ref = inst_ref;
    inst->entity_id = entity_id;
    inst->script_id = u64_invalid_id;  // filled after engine returns it

    LuaScriptInstance* raw = inst.get();

    // Phase 2b.8: Expose entity_id to Lua (per-instance global) so scripts
    // can self-reference in state.entities[entity_id]. Set BEFORE
    // script_create_external because begin_play fires synchronously inside it.
    // Subsequent hook dispatches re-set this global via LuaWriterIdScope
    // (instances of the same type share one L; without re-set, the global
    // would carry the wrong eid for non-begin_play hooks).
    lua_pushnumber(L, (double)entity_id);
    lua_setglobal(L, "entity_id");

    // S1: expose the `params` table (string values) BEFORE script_create_
    // external — begin_play reads params synchronously. Per-instance global
    // on the shared L: re-set on every create, and hook dispatches of other
    // instances that touch params would see stale values only if a script
    // reads params outside begin_play — documented contract: copy what you
    // need in begin_play.
    lua_newtable(L);
    for (u32 i = 0; i < param_count; ++i) {
        if (!param_keys[i]) continue;
        lua_pushstring(L, param_values && param_values[i] ? param_values[i] : "");
        lua_setfield(L, -2, param_keys[i]);
    }
    lua_setglobal(L, "params");

    // === Register with engine. Pass raw as instance_user_data so every
    // callback dispatch receives the per-instance pointer. ===
    u64 script_id = script_create_external(type_id, entity_id, /*instance_user_data=*/(void*)raw);
    if (script_id == u64_invalid_id) {
        std::fprintf(stderr, "create_instance: script_create_external failed\n");
        luaL_unref(L, LUA_REGISTRYINDEX, inst_ref);
        return u64_invalid_id;
    }

    inst->script_id = script_id;
    instances_[script_id] = std::move(inst);
    return script_id;
}

LuaScriptType* LuaBackend::find_type(u64 type_id) {
    for (auto& t : types_) {
        if (t.type_id == type_id) return &t;
    }
    return nullptr;
}

LuaScriptInstance* LuaBackend::find_instance(u64 script_id) {
    auto it = instances_.find(script_id);
    return it == instances_.end() ? nullptr : it->second.get();
}

// === Phase 2b.3: reload_type ===
// Re-read the .lua source file. The script_table_ref in LuaScriptType is
// replaced; existing instances keep their cached instance tables (shallow
// copies of the old script — they are independent). New create_instance
// calls use the new script_table_ref. Decoupled from per-entity
// script::reload(eid) — caller triggers that separately for each entity
// they want migrated.
u64 LuaBackend::reload_type(u64 type_id) {
    LuaScriptType* type = find_type(type_id);
    if (!type) {
        std::fprintf(stderr, "reload_type: type_id %llu not found\n",
                     (unsigned long long)type_id);
        return u64_invalid_id;
    }
    lua_State* L = (lua_State*)type->lua_state;
    if (!L) {
        std::fprintf(stderr, "reload_type: null lua_State\n");
        return u64_invalid_id;
    }
    if (type->file_path.empty()) {
        std::fprintf(stderr, "reload_type: empty file_path\n");
        return u64_invalid_id;
    }

    // Re-run luaL_dofile. File may have changed on disk since register_type.
    int rc = luaL_dofile(L, type->file_path.c_str());
    if (rc != LUA_OK) {
        const char* err = lua_tostring(L, -1);
        std::fprintf(stderr, "reload_type: luaL_dofile failed: %s\n",
                     err ? err : "(unknown)");
        lua_pop(L, 1);
        return u64_invalid_id;
    }

    // Stack: returned script table (or other value if file didn't return one)
    if (!lua_istable(L, -1)) {
        std::fprintf(stderr, "reload_type: script did not return a table\n");
        lua_pop(L, 1);
        return u64_invalid_id;
    }

    // Establish new ref BEFORE unreffing old — luaL_ref may reuse freed ref
    // IDs, so unref-then-ref could leak the old table.
    int new_ref = luaL_ref(L, LUA_REGISTRYINDEX);  // pops table
    luaL_unref(L, LUA_REGISTRYINDEX, type->script_table_ref);
    type->script_table_ref = new_ref;

    return type_id;
}

void LuaBackend::erase_instance(u64 script_id) {
    instances_.erase(script_id);
}

LuaScriptInstance* LuaBackend::recreate_instance_for_reload(
    LuaScriptType* type, u64 entity_id, u64 script_id
) {
    if (!type || script_id == u64_invalid_id) return nullptr;

    // Defensive idempotent erase — no-op if my_destroy already erased.
    // Guards against double-insertion if a future engine change reorders.
    instances_.erase(script_id);

    auto fresh = std::make_unique<LuaScriptInstance>();
    fresh->type = type;
    fresh->instance_table_ref = LUA_NOREF;  // begin_play will fill this
    fresh->entity_id = entity_id;
    fresh->script_id = script_id;

    auto* raw = fresh.get();
    instances_[script_id] = std::move(fresh);
    return raw;
}

void LuaBackend::invoke_reflect_for_test(LuaScriptInstance* inst,
                                         property_visitor_c visitor) {
    my_reflect(inst, visitor);
}

// === Phase 2b.2: Event Bus trampolines + Lua C functions ===

// Payload format for Lua-emitted events. 16 bytes; opaque to engine.
//
// Single-state contract: `lua_state` must be the SAME lua_State* that owns
// both the emitter's table_ref AND the subscriber's lua_fn_ref. Phase 2b.2
// only exercises same-type subscriptions (each type has its own L), so the
// trampoline early-returns on state mismatch instead of attempting a
// cross-state registry lookup (which would silently corrupt one of the L's).
struct LuaEventPayload {
    void* lua_state;       // lua_State* — which L owns the table ref
    int table_ref;         // LUA_REGISTRYINDEX ref to event table
    int _pad;              // explicit alignment (avoid compiler-dependent padding)
};
// 契约按布局表达而非字面量 16：LP64 下 8+4+4=16，wasm32 下 4+4+4=12。
// 全部消费点（下方 emit/校验两处）都以 sizeof 相对比较，结构对引擎
// 不透明、不过序列化 ABI，两平台各自自洽即可。
static_assert(sizeof(LuaEventPayload) == sizeof(void*) + 8,
              "LuaEventPayload layout drifted — 1 pointer + 2 int contract");

// True while a posted Lua callback is executing on the main drain thread.
// The engine asserts on re-entrant post from inside drain (Script.cpp:761);
// this flag lets the Lua bindings silent-skip re-entrant posts instead of crash.
static thread_local bool in_lua_post_callback_ = false;

thread_local u64 current_writer_entity_id_ = u64_invalid_id;

// RAII guard: sets current_writer_entity_id_ for the duration of a hook
// AND mirrors it as the `entity_id` Lua global. The Lua global must be
// re-set per dispatch because instances of the same type share one L
// (the global from a prior create_instance would otherwise leak).
struct LuaWriterIdScope {
    u64 saved;
    lua_State* L;
    LuaWriterIdScope(lua_State* L_, u64 eid) : saved(current_writer_entity_id_), L(L_) {
        current_writer_entity_id_ = eid;
        lua_pushnumber(L, (double)eid);
        lua_setglobal(L, "entity_id");
    }
    ~LuaWriterIdScope() { current_writer_entity_id_ = saved; }
};

// Engine deleter for Lua-emitted events. Called after drain dispatch.
// Releases the Lua table ref + frees the payload buffer.
static void lua_payload_deleter(void* raw) {
    auto* p = static_cast<LuaEventPayload*>(raw);
    if (p->lua_state && p->table_ref != LUA_NOREF) {
        luaL_unref((lua_State*)p->lua_state, LUA_REGISTRYINDEX, p->table_ref);
    }
    delete p;
}

// Trampoline: called by engine when a string-keyed event fires for a
// subscription whose user_data is LuaSubRecord*.
static void lua_event_trampoline(void* user_data, const void* payload, u64 size) {
    auto* rec = static_cast<LuaSubRecord*>(user_data);
    if (!rec || !rec->lua_state) return;
    lua_State* L = (lua_State*)rec->lua_state;

    // gameplay S1：drain 期派发的 handler 以订阅归属实体的身份执行——
    // state.entities 写权限与 entity_id 全局都按此归属（此前沿用上一次
    // hook dispatch 的过期 scope，属未定义行为路径）。
    LuaWriterIdScope writer_scope{ L, rec->entity_id };

    // gameplay S1（加法语义）：C++ 侧发射的裸字节载荷不是 LuaEventPayload
    //——按字节串交给 handler（跨 lua_State 均可达，不受 same-state 契约
    // 约束——那是 Lua 表载荷的归属规则）。历史行为是静默丢弃；引入
    // gameplay 解释器前引擎无 C++ 发射方，本分支不改变既有可观测行为。
    if (prism::script::script_event_bus::instance().dispatch_deleter() != &lua_payload_deleter || size != sizeof(LuaEventPayload)) {
        lua_rawgeti(L, LUA_REGISTRYINDEX, rec->lua_fn_ref);
        if (!lua_isfunction(L, -1)) {
            std::fprintf(stderr, "lua_event_trampoline: fn ref not a function\n");
            lua_pop(L, 1);
            return;
        }
        lua_pushlstring(L, (const char*)payload, (size_t)size);
        if (lua_pcall(L, 1, 0, 0) != LUA_OK) {
            const char* err = lua_tostring(L, -1);
            std::fprintf(stderr, "Lua event handler error: %s\n", err ? err : "(unknown)");
            lua_pop(L, 1);
        }
        return;
    }

    auto* p = static_cast<const LuaEventPayload*>(payload);
    // Same-state contract: see LuaEventPayload comment above.
    if (p->lua_state != rec->lua_state) {
        std::fprintf(stderr,
            "lua_event_trampoline: cross-state event dropped (sub L=%p emit L=%p)\n",
            rec->lua_state, p->lua_state);
        return;
    }

    // Push handler function
    lua_rawgeti(L, LUA_REGISTRYINDEX, rec->lua_fn_ref);
    if (!lua_isfunction(L, -1)) {
        std::fprintf(stderr, "lua_event_trampoline: fn ref not a function\n");
        lua_pop(L, 1);
        return;
    }

    // Push event table (dereference table_ref)
    lua_rawgeti(L, LUA_REGISTRYINDEX, p->table_ref);
    // pcall(handler, payload)
    if (lua_pcall(L, 1, 0, 0) != LUA_OK) {
        const char* err = lua_tostring(L, -1);
        std::fprintf(stderr, "Lua event handler error: %s\n", err ? err : "(unknown)");
        lua_pop(L, 1);
    }
}

// The queue owns the callable by value. On execution, release its Lua registry
// reference here. If Play stops first, lua_close releases the reference and
// discarding the queued callable requires no access to that VM.
static void lua_post_trampoline(lua_State* L, int ref) {
    lua_rawgeti(L, LUA_REGISTRYINDEX, ref);
    if (!lua_isfunction(L, -1)) {
        std::fprintf(stderr, "Lua post: ref %d is not a function\n", ref);
        lua_pop(L, 1);
    } else {
        in_lua_post_callback_ = true;
        int rc = lua_pcall(L, 0, 0, 0);
        in_lua_post_callback_ = false;
        if (rc != LUA_OK) {
            const char* err = lua_tostring(L, -1);
            std::fprintf(stderr, "Lua error in posted callback: %s\n", err ? err : "(unknown)");
            lua_pop(L, 1);
        }
    }
    luaL_unref(L, LUA_REGISTRYINDEX, ref);
}

// Release a LuaSubRecord: unsubscribe from engine, unref the Lua handler
// using the L that OWNS the ref (not the caller's L — Lua refs are per-state),
// erase from sub_to_rec_, and free the record. Does NOT touch inst_subs_;
// caller handles that (lua_bus_off removes from the vector, my_destroy /
// shutdown clear the whole map entry).
//
// Engine unsubscribe is skipped when script::is_initialized() is false —
// happens if LuaBackend::shutdown() runs after script::shutdown() (engine
// bus already destroyed; the subscription id is meaningless). Lua-side
// cleanup MUST still run to avoid leaking the luaL_ref.
static void release_sub_record(LuaSubRecord* rec) {
    if (!rec) return;
    if (prism::script::is_initialized()) {
        script_event_unsubscribe(rec->sub_id);
    }
    if (rec->lua_state) {
        luaL_unref((lua_State*)rec->lua_state, LUA_REGISTRYINDEX, rec->lua_fn_ref);
    }
    LuaBackend::instance().sub_to_rec_.erase(rec->sub_id);
    delete rec;
}

// bus.on(name, fn) → lightuserdata(sub_id)
static int lua_bus_on(lua_State* L) {
    auto& backend = LuaBackend::instance();
    if (!backend.current_instance_) {
        return luaL_error(L, "bus.on called outside script hook");
    }
    const char* name = luaL_checkstring(L, 1);
    luaL_checktype(L, 2, LUA_TFUNCTION);

    // Ref the Lua function
    lua_pushvalue(L, 2);
    int fn_ref = luaL_ref(L, LUA_REGISTRYINDEX);

    auto* rec = new LuaSubRecord{ fn_ref, (void*)L, 0,
                                   backend.current_instance_->entity_id };
    u64 sub_id = script_event_subscribe(name, (void*)rec, &lua_event_trampoline);
    if (sub_id == 0) {
        luaL_unref(L, LUA_REGISTRYINDEX, fn_ref);
        delete rec;
        return luaL_error(L, "script_event_subscribe failed");
    }
    rec->sub_id = sub_id;
    backend.inst_subs_[backend.current_instance_].push_back(rec);
    backend.sub_to_rec_[sub_id] = rec;

    lua_pushlightuserdata(L, (void*)sub_id);
    return 1;
}

// bus.off(sub_id) → nil
static int lua_bus_off(lua_State* L) {
    if (!lua_islightuserdata(L, 1)) {
        return luaL_error(L, "bus.off expects lightuserdata (sub_id)");
    }
    u64 sub_id = (u64)lua_touserdata(L, 1);
    if (sub_id == 0) return 0;

    auto& backend = LuaBackend::instance();
    auto it = backend.sub_to_rec_.find(sub_id);
    if (it == backend.sub_to_rec_.end()) {
        // Unknown id (e.g., already cleaned via my_destroy). Engine-side
        // unsubscribe is also a no-op for unknown ids.
        script_event_unsubscribe(sub_id);
        return 0;
    }
    LuaSubRecord* rec = it->second;
    // Remove from inst_subs_ vector before releasing (release_sub_record
    // frees rec, so we can't deref it afterward).
    for (auto& kv : backend.inst_subs_) {
        auto& vec = kv.second;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (vec[i] == rec) {
                vec.erase(vec.begin() + i);
                break;
            }
        }
    }
    release_sub_record(rec);
    return 0;
}

// bus.emit(name, table) → nil
static int lua_bus_emit(lua_State* L) {
    // Reconnecting a legacy begin_play callback must not publish a second
    // copy of an event already captured at the last committed logic step.
    if (LuaBackend::instance().restoring_world) return 0;
    const char* name = luaL_checkstring(L, 1);
    const auto kind = lua_type(L, 2);
    luaL_argcheck(L, kind == LUA_TTABLE || kind == LUA_TSTRING || kind == LUA_TNUMBER ||
                  kind == LUA_TBOOLEAN, 2, "expected table, string, number or boolean");

    // Keep normal dispatch by reference. Save slots encode a value copy.
    lua_pushvalue(L, 2);
    int table_ref = luaL_ref(L, LUA_REGISTRYINDEX);

    auto* payload = new LuaEventPayload{ (void*)L, table_ref, 0 };
    script_event_emit(name, (void*)payload, sizeof(LuaEventPayload), &lua_payload_deleter);
    return 0;
}

namespace {
// A keyed value tree is encoded with exact Lua integer/string tags, including
// binary strings and integer array indices. Reject pointer, closure and shared
// table identity rather than silently changing the behavior after restoration.
bool encode_event_value(lua_State* L, int idx, script::StateValue& result, unsigned depth,
                        std::unordered_set<const void*>& tables, size_t& budget)
{
    using V = script::StateValue;
    idx = lua_absindex(L, idx);
    if (depth > 32 || !budget || !lua_checkstack(L, 4)) return false;
    --budget;
    switch (lua_type(L, idx)) {
        case LUA_TBOOLEAN: result = V::make_bool(lua_toboolean(L, idx)); return true;
        case LUA_TNUMBER:
            if (lua_isinteger(L, idx)) {
                result = V::make_string("i" + std::to_string(lua_tointeger(L, idx)));
            } else {
                auto n = lua_tonumber(L, idx);
                if (!std::isfinite(n)) return false;
                result = V::make_number(n);
            }
            return true;
        case LUA_TSTRING: {
            size_t n{};
            auto* s = lua_tolstring(L, idx, &n);
            result = V::make_string("s" + std::string(s, n));
            return true;
        }
        case LUA_TTABLE:
            if (lua_getmetatable(L, idx)) { lua_pop(L, 1); return false; }
            if (!tables.insert(lua_topointer(L, idx)).second) return false;
            result = V::make_table();
            lua_pushnil(L);
            while (lua_next(L, idx)) {
                std::string key;
                if (lua_isinteger(L, -2)) key = "i" + std::to_string(lua_tointeger(L, -2));
                else if (lua_type(L, -2) == LUA_TSTRING) {
                    size_t n{};
                    const char* s = lua_tolstring(L, -2, &n);
                    key = "s" + std::string(s, n);
                } else return false;
                if (!encode_event_value(L, -1, result.t[key], depth + 1, tables, budget)) return false;
                lua_pop(L, 1);
            }
            return true;
        default: return false;
    }
}

// With no VM this decodes just the tag grammar. Suspended scenes use the same
// checks as a live restore without loading scripts or allocating Lua tables.
bool decode_event_atom(lua_State* L, const std::string& value) {
    if (value.empty()) return false;
    if (value.front() == 's') {
        if (L) lua_pushlstring(L, value.data() + 1, value.size() - 1);
        return true;
    }
    if (value.front() != 'i') return false;
    lua_Integer n{};
    const char* end = value.data() + value.size();
    auto [ptr, err] = std::from_chars(value.data()+1, end, n);
    if (err != std::errc{} || ptr != end || value != "i" + std::to_string(n)) return false;
    if (L) lua_pushinteger(L, n);
    return true;
}

bool decode_event_value(lua_State* L, const script::StateValue& v) {
    using Tag = script::StateValue::Tag;
    if (L && !lua_checkstack(L, 4)) return false;
    switch (v.tag) {
        case Tag::String: return decode_event_atom(L, v.s);
        case Tag::Bool: if (L) lua_pushboolean(L, v.b); return true;
        case Tag::Number: if (L) lua_pushnumber(L, v.n); return true;
        case Tag::Table:
            if (L) lua_newtable(L);
            for (const auto& [k, child] : v.t) {
                if (!decode_event_atom(L, k) || !decode_event_value(L, child)) return false;
                if (L) lua_rawset(L, -3);
            }
            return true;
        default: return false;
    }
}
}

bool LuaBackend::validate_event(const script::StateValue& value) {
    return decode_event_value(nullptr,value);
}

bool LuaBackend::capture_event(const void* bytes, u64 size, void(*deleter)(void*),
                               u64& type_id, script::StateValue& value, std::string& error) {
    if (deleter != &lua_payload_deleter || size != sizeof(LuaEventPayload) || !bytes) {
        error = "pending native event has no portable codec";
        return false;
    }
    auto* p = static_cast<const LuaEventPayload*>(bytes);
    for (const auto& type : types_) {
        if (type.lua_state != p->lua_state) continue;
        auto* L = static_cast<lua_State*>(p->lua_state);
        int top = lua_gettop(L);
        lua_rawgeti(L, LUA_REGISTRYINDEX, p->table_ref);
        std::unordered_set<const void*> tables;
        size_t budget = 131072;
        bool valid = encode_event_value(L, -1, value, 0, tables, budget);
        lua_settop(L, top);
        type_id = type.type_id;
        if (!valid) error = "unsupported Lua event payload (expected finite scalars or plain, unshared tables with string/integer keys)";
        return valid;
    }
    error = "pending event belongs to an unavailable Lua type";
    return false;
}

bool LuaBackend::restore_event(u64 type_id, const std::string& name, const script::StateValue& value, bool apply) {
    auto* type = find_type(type_id);
    if (!type) return false;
    if (!apply) return validate_event(value);
    auto* L = static_cast<lua_State*>(type->lua_state);
    int top = lua_gettop(L);
    if (!decode_event_value(L, value)) { lua_settop(L, top); return false; }
    auto* p = new LuaEventPayload{L, luaL_ref(L, LUA_REGISTRYINDEX), 0};
    script_event_emit(name.c_str(), p, sizeof(*p), &lua_payload_deleter);
    return true;
}

// Register the `bus` global table on the given lua_State.
// Called once per type during register_type (each type has its own L).
static void register_bus_table(lua_State* L) {
    lua_newtable(L);                                          // bus = {}
    lua_pushcfunction(L, lua_bus_on);  lua_setfield(L, -2, "on");
    lua_pushcfunction(L, lua_bus_off); lua_setfield(L, -2, "off");
    lua_pushcfunction(L, lua_bus_emit);lua_setfield(L, -2, "emit");
    lua_setglobal(L, "bus");
}

// === Phase 2b.7: sandbox whitelist ===
// Opens only safe Lua stdlib (math/string/table/coroutine/utf8 + curated
// base + curated os). Does NOT open io/package/debug. Nils out 4 dangerous
// base globals (load, loadfile, dofile, collectgarbage) and 7 dangerous
// os fields (execute, exit, getenv, remove, rename, setlocale, tmpname).
// Called once per type from register_type (each type has its own L).
static void register_sandbox_globals(lua_State* L) {
    // 1. Fully open safe libraries (no dangerous functions in these).
    luaL_requiref(L, LUA_MATHLIBNAME, luaopen_math,      1);
    luaL_requiref(L, LUA_STRLIBNAME,  luaopen_string,    1);
    luaL_requiref(L, LUA_TABLIBNAME,  luaopen_table,     1);
    luaL_requiref(L, LUA_COLIBNAME,   luaopen_coroutine, 1);
    luaL_requiref(L, LUA_UTF8LIBNAME, luaopen_utf8,      1);

    // 2. Open base, then nil out dangerous globals.
    luaL_requiref(L, LUA_GNAME, luaopen_base, 1);
    lua_pushnil(L); lua_setglobal(L, "load");
    lua_pushnil(L); lua_setglobal(L, "loadfile");
    lua_pushnil(L); lua_setglobal(L, "dofile");
    lua_pushnil(L); lua_setglobal(L, "collectgarbage");

    // 3. Open os, then nil out dangerous fields.
    luaL_requiref(L, LUA_OSLIBNAME, luaopen_os, 1);
    lua_getglobal(L, "os");
    lua_pushnil(L); lua_setfield(L, -2, "execute");
    lua_pushnil(L); lua_setfield(L, -2, "exit");
    lua_pushnil(L); lua_setfield(L, -2, "getenv");
    lua_pushnil(L); lua_setfield(L, -2, "remove");
    lua_pushnil(L); lua_setfield(L, -2, "rename");
    lua_pushnil(L); lua_setfield(L, -2, "setlocale");
    lua_pushnil(L); lua_setfield(L, -2, "tmpname");
    lua_pop(L, 1);  // pop os table

    // 4. Do NOT open: io, package, debug.
    // (No luaL_requiref call for LUA_IOLIBNAME / LUA_LOADLIBNAME / LUA_DBLIBNAME.)
}

// === Phase 2b.6: post(fn) global ===

// Lua C function: post(fn) — enqueues fn on the engine's immediate
// post_to_main_thread queue. fn fires on the next frame_tick drain.
// Silently skips if called from inside a posted callback (re-entrant post
// would trigger the engine's assert in Script.cpp:761).
static int lua_post(lua_State* L) {
    if (LuaBackend::instance().restoring_world) return 0;
    if (in_lua_post_callback_) {
        std::fprintf(stderr, "Lua post: cannot post from inside a posted callback (engine asserts)\n");
        return 0;  // silent skip — protects against engine assert
    }
    luaL_argcheck(L, lua_isfunction(L, 1), 1, "expected function");
    int ref = luaL_ref(L, LUA_REGISTRYINDEX);  // pops fn
    prism::script::post_to_main_thread([L, ref]() { lua_post_trampoline(L, ref); });
    return 0;
}

// Lua C function: post_delayed(seconds, fn) — enqueues fn on the engine's
// frame-delayed queue. fn fires when frame_elapsed_time_ reaches the delay
// threshold. Silently skips if called from inside a posted callback.
static int lua_post_delayed(lua_State* L) {
    if (LuaBackend::instance().restoring_world) return 0;
    if (in_lua_post_callback_) {
        std::fprintf(stderr, "Lua post_delayed: cannot post from inside a posted callback (engine asserts)\n");
        return 0;
    }
    luaL_argcheck(L, lua_isnumber(L, 1), 1, "expected seconds (number)");
    luaL_argcheck(L, lua_isfunction(L, 2), 2, "expected function");
    float seconds = (float)lua_tonumber(L, 1);
    // Stack: [seconds, fn].  luaL_ref pops top (fn); then we pop seconds.
    int ref = luaL_ref(L, LUA_REGISTRYINDEX);
    lua_pop(L, 1);
    prism::script::post_to_main_thread_delayed(seconds, [L, ref]() { lua_post_trampoline(L, ref); });
    return 0;
}

// Lua C function: post_delayed_wall(seconds, fn) — enqueues fn on the engine's
// wall-clock (steady_clock) queue. fn fires when real time elapses past the
// delay threshold, independent of frame dt accumulation. Silently skips if
// called from inside a posted callback.
static int lua_post_delayed_wall(lua_State* L) {
    if (LuaBackend::instance().restoring_world) return 0;
    if (in_lua_post_callback_) {
        std::fprintf(stderr, "Lua post_delayed_wall: cannot post from inside a posted callback (engine asserts)\n");
        return 0;
    }
    luaL_argcheck(L, lua_isnumber(L, 1), 1, "expected seconds (number)");
    luaL_argcheck(L, lua_isfunction(L, 2), 2, "expected function");
    float seconds = (float)lua_tonumber(L, 1);
    int ref = luaL_ref(L, LUA_REGISTRYINDEX);
    lua_pop(L, 1);
    prism::script::post_to_main_thread_delayed_wall(seconds, [L, ref]() { lua_post_trampoline(L, ref); });
    return 0;
}

// Register the `post` global on the given lua_State.
// Called once per type during register_type (each type has its own L).
static void register_post_functions(lua_State* L) {
    lua_pushcfunction(L, lua_post);
    lua_setglobal(L, "post");
    lua_pushcfunction(L, lua_post_delayed);
    lua_setglobal(L, "post_delayed");
    lua_pushcfunction(L, lua_post_delayed_wall);
    lua_setglobal(L, "post_delayed_wall");
}

// === Phase 2b.8: state global ===
struct StateProxy {
    static constexpr size_t MAX_DEPTH = 8;
    lua_State* L;
    uint8_t    depth;
    std::array<std::string, MAX_DEPTH> segs;
};

static const char* kStateProxyMetatableName = "PrimalStateProxy";

static void state_push_value(lua_State* L, const prism::script::StateValue& v) {
    using namespace prism::script;
    switch (v.tag) {
        case StateValue::Tag::Nil:    lua_pushnil(L); break;
        case StateValue::Tag::Bool:   lua_pushboolean(L, v.b ? 1 : 0); break;
        case StateValue::Tag::Number: lua_pushnumber(L, v.n); break;
        case StateValue::Tag::String: lua_pushstring(L, v.s.c_str()); break;
        case StateValue::Tag::Table: {
            lua_newtable(L);
            for (const auto& kv : v.t) {
                lua_pushstring(L, kv.first.c_str());
                state_push_value(L, kv.second);
                lua_rawset(L, -3);
            }
            break;
        }
    }
}

static prism::script::StateValue state_to_value(lua_State* L, int idx, int depth,
                                                  std::vector<const void*>& visited) {
    using namespace prism::script;
    // depth here is table-nesting depth within a single value (table-in-table),
    // unrelated to StateProxy::MAX_DEPTH which limits proxy path segment traversal.
    if (depth > 32) throw std::runtime_error("state table exceeds max depth (32)");
    int t = lua_type(L, idx);
    switch (t) {
        case LUA_TNIL:     return StateValue::make_nil();
        case LUA_TBOOLEAN: return StateValue::make_bool(lua_toboolean(L, idx) != 0);
        case LUA_TNUMBER:  return StateValue::make_number(lua_tonumber(L, idx));
        case LUA_TSTRING:  return StateValue::make_string(lua_tostring(L, idx));
        case LUA_TTABLE: {
            const void* p = lua_topointer(L, idx);
            for (auto vp : visited) {
                if (vp == p) throw std::runtime_error("state table has circular reference");
            }
            visited.push_back(p);
            StateValue out = StateValue::make_table();
            lua_pushnil(L);
            while (lua_next(L, idx)) {
                lua_pushvalue(L, -2);
                const char* k = lua_tostring(L, -1);
                if (!k) {
                    lua_pop(L, 3);
                    throw std::runtime_error("state table key cannot be converted to string");
                }
                std::string key(k);  // copy BEFORE pop: lua_tostring ptr is invalid after the value leaves the stack
                lua_pop(L, 1);
                out.t[key] = state_to_value(L, -1, depth + 1, visited);
                lua_pop(L, 1);
            }
            visited.pop_back();
            return out;
        }
        default:
            throw std::runtime_error(std::string("state value type '") +
                                     lua_typename(L, t) + "' not allowed");
    }
}

static prism::script::StateValue state_to_value_top(lua_State* L) {
    std::vector<const void*> visited;
    return state_to_value(L, -1, 0, visited);
}

static int state_proxy_gc(lua_State* L) {
    auto* p = static_cast<StateProxy*>(luaL_checkudata(L, 1, kStateProxyMetatableName));
    p->~StateProxy();
    return 0;
}


static int state_proxy_index(lua_State* L) {
    auto* p = static_cast<StateProxy*>(luaL_checkudata(L, 1, kStateProxyMetatableName));
    if (p->depth >= StateProxy::MAX_DEPTH) {
        return luaL_error(L, "state path exceeds max depth (%d)", StateProxy::MAX_DEPTH);
    }
    int keyt = lua_type(L, 2);
    std::string seg;
    if (keyt == LUA_TSTRING) {
        seg = lua_tostring(L, 2);
    } else if (keyt == LUA_TNUMBER) {
        lua_pushvalue(L, 2);
        seg = lua_tostring(L, -1);
        lua_pop(L, 1);
    } else {
        return luaL_error(L, "state key must be string or number (got %s)", lua_typename(L, keyt));
    }

    // Root proxy: always return a child proxy for namespace keys so that
    // state.game.counter = 42 can reach state_proxy_newindex on the game
    // proxy. Without this, an empty game_store_ would cause state.game to
    // resolve to Nil, making subsequent __newindex impossible.
    bool is_root_namespace = (p->depth == 0);

    // Entity/type bucket level: state.entities[<id>] or state.types[<Name>].
    // The underlying bucket may not exist yet (lazy creation on first write).
    // Return a sub-proxy so subsequent __newindex creates it via set().
    bool is_bucket_level = (p->depth == 1 &&
        (p->segs[0] == "entities" || p->segs[0] == "types"));

    std::vector<std::string> path(p->segs.begin(), p->segs.begin() + p->depth);
    path.push_back(seg);

    prism::script::StateValue v;
    try { v = prism::script::state().get(path); }
    catch (const std::exception& e) { return luaL_error(L, "%s", e.what()); }

    if (v.tag == prism::script::StateValue::Tag::Table ||
        is_root_namespace || is_bucket_level) {
        void* ud = lua_newuserdata(L, sizeof(StateProxy));
        auto* child = new (ud) StateProxy{};
        child->L = L;
        child->depth = (uint8_t)(p->depth + 1);
        for (size_t i = 0; i < p->depth; ++i) child->segs[i] = p->segs[i];
        child->segs[child->depth - 1] = seg;
        luaL_setmetatable(L, kStateProxyMetatableName);
        return 1;
    }
    state_push_value(L, v);
    return 1;
}

static int state_proxy_newindex(lua_State* L) {
    auto* p = static_cast<StateProxy*>(luaL_checkudata(L, 1, kStateProxyMetatableName));
    if (p->depth >= StateProxy::MAX_DEPTH) {
        return luaL_error(L, "state path exceeds max depth (%d)", StateProxy::MAX_DEPTH);
    }
    int keyt = lua_type(L, 2);
    std::string seg;
    if (keyt == LUA_TSTRING) {
        seg = lua_tostring(L, 2);
    } else if (keyt == LUA_TNUMBER) {
        lua_pushvalue(L, 2);
        seg = lua_tostring(L, -1);
        lua_pop(L, 1);
    } else {
        return luaL_error(L, "state key must be string or number (got %s)", lua_typename(L, keyt));
    }
    std::vector<std::string> path(p->segs.begin(), p->segs.begin() + p->depth);
    path.push_back(seg);

    prism::script::StateValue v;
    try { v = state_to_value_top(L); }
    catch (const std::exception& e) { return luaL_error(L, "%s", e.what()); }

    try { prism::script::state().set(path, v, current_writer_entity_id_); }
    catch (const std::exception& e) { return luaL_error(L, "%s", e.what()); }

    return 0;
}

static void register_state_table(lua_State* L) {
    if (luaL_newmetatable(L, kStateProxyMetatableName)) {
        lua_pushcfunction(L, state_proxy_index);     lua_setfield(L, -2, "__index");
        lua_pushcfunction(L, state_proxy_newindex);  lua_setfield(L, -2, "__newindex");
        lua_pushcfunction(L, state_proxy_gc);        lua_setfield(L, -2, "__gc");
        lua_pop(L, 1);
    }

    void* ud = lua_newuserdata(L, sizeof(StateProxy));
    auto* root = new (ud) StateProxy{};
    root->L = L;
    root->depth = 0;
    luaL_setmetatable(L, kStateProxyMetatableName);
    lua_setglobal(L, "state");
}

// === Phase 2b.9: file global ===

namespace {
constexpr size_t kLuaDefaultMaxBytes = 64 * 1024 * 1024;
constexpr size_t kLuaAbsoluteMaxBytes = 256 * 1024 * 1024;

static int l_file_read(lua_State* L) {
    const char* vpath = luaL_checkstring(L, 1);
    size_t max_bytes = static_cast<size_t>(luaL_optinteger(L, 2, kLuaDefaultMaxBytes));
    if (max_bytes > kLuaAbsoluteMaxBytes) max_bytes = kLuaAbsoluteMaxBytes;
    auto result = prism::script::filesystem().read(vpath, max_bytes);
    if (result) {
        lua_pushlstring(L, result->data(), result->size());
    } else {
        lua_pushnil(L);
    }
    return 1;
}

static int l_file_write(lua_State* L) {
    const char* vpath = luaL_checkstring(L, 1);
    size_t len = 0;
    const char* data = luaL_checklstring(L, 2, &len);
    bool ok = prism::script::filesystem().write(vpath, std::string_view(data, len));
    lua_pushboolean(L, ok ? 1 : 0);
    return 1;
}

static int l_file_append(lua_State* L) {
    const char* vpath = luaL_checkstring(L, 1);
    size_t len = 0;
    const char* data = luaL_checklstring(L, 2, &len);
    bool ok = prism::script::filesystem().append(vpath, std::string_view(data, len));
    lua_pushboolean(L, ok ? 1 : 0);
    return 1;
}

static int l_file_exists(lua_State* L) {
    const char* vpath = luaL_checkstring(L, 1);
    bool ok = prism::script::filesystem().exists(vpath);
    lua_pushboolean(L, ok ? 1 : 0);
    return 1;
}

static int l_file_size(lua_State* L) {
    const char* vpath = luaL_checkstring(L, 1);
    auto result = prism::script::filesystem().size(vpath);
    if (result) {
        lua_pushinteger(L, static_cast<lua_Integer>(*result));
    } else {
        lua_pushnil(L);
    }
    return 1;
}

static int l_file_list(lua_State* L) {
    const char* vpath = luaL_checkstring(L, 1);
    auto entries = prism::script::filesystem().list(vpath);
    if (entries.empty()) {
        // Could be illegal path OR empty directory — return nil for illegal,
        // empty table for empty dir. Use resolve() to distinguish.
        auto resolved = prism::script::filesystem().resolve(vpath);
        if (!resolved) {
            lua_pushnil(L);
            return 1;
        }
    }
    lua_newtable(L);
    int i = 1;
    for (const auto& e : entries) {
        lua_pushinteger(L, i++);
        lua_pushstring(L, e.c_str());
        lua_settable(L, -3);
    }
    return 1;
}

static int l_file_remove(lua_State* L) {
    const char* vpath = luaL_checkstring(L, 1);
    bool ok = prism::script::filesystem().remove(vpath);
    lua_pushboolean(L, ok ? 1 : 0);
    return 1;
}

static int l_file_read_async(lua_State* L) {
    if (LuaBackend::instance().restoring_world) { lua_pushnil(L); return 1; }
    const char* vpath = luaL_checkstring(L, 1);
    luaL_checktype(L, 2, LUA_TFUNCTION);
    size_t max_bytes = static_cast<size_t>(
        luaL_optinteger(L, 3, static_cast<lua_Integer>(kLuaDefaultMaxBytes)));
    if (max_bytes > kLuaAbsoluteMaxBytes) max_bytes = kLuaAbsoluteMaxBytes;

    // luaL_ref pops the function; integer ref is safe to pass across threads.
    lua_pushvalue(L, 2);
    int ref = luaL_ref(L, LUA_REGISTRYINDEX);

    prism::script::filesystem().read_async(vpath, max_bytes,
        [L, ref](bool ok, std::string content) {
            // Runs on main thread (post_to_main_thread contract).
            lua_rawgeti(L, LUA_REGISTRYINDEX, ref);
            lua_pushboolean(L, ok ? 1 : 0);
            lua_pushlstring(L, content.data(), content.size());
            if (lua_pcall(L, 2, 0, 0) != LUA_OK) {
                const char* err = lua_tostring(L, -1);
                std::fprintf(stderr,
                    "Lua file.read_async callback error: %s\n",
                    err ? err : "(unknown)");
                lua_pop(L, 1);
            }
            luaL_unref(L, LUA_REGISTRYINDEX, ref);
        });

    lua_pushnil(L);  // read_async returns nil; result via callback
    return 1;
}
}  // anonymous namespace

static void register_file_table(lua_State* L) {
    lua_newtable(L);                                                          // file = {}
    lua_pushcfunction(L, l_file_read);      lua_setfield(L, -2, "read");
    lua_pushcfunction(L, l_file_write);     lua_setfield(L, -2, "write");
    lua_pushcfunction(L, l_file_append);    lua_setfield(L, -2, "append");
    lua_pushcfunction(L, l_file_exists);    lua_setfield(L, -2, "exists");
    lua_pushcfunction(L, l_file_size);      lua_setfield(L, -2, "size");
    lua_pushcfunction(L, l_file_list);      lua_setfield(L, -2, "list");
    lua_pushcfunction(L, l_file_remove);    lua_setfield(L, -2, "remove");
    lua_pushcfunction(L, l_file_read_async);lua_setfield(L, -2, "read_async");

    lua_pushinteger(L, static_cast<lua_Integer>(kLuaAbsoluteMaxBytes));
    lua_setfield(L, -2, "MAX_READ_BYTES");
    lua_pushinteger(L, static_cast<lua_Integer>(kLuaDefaultMaxBytes));
    lua_setfield(L, -2, "DEFAULT_MAX_BYTES");

    lua_setglobal(L, "file");
}

// === Phase 2b.9: engine helpers global ===
// Separate from state.engine (which exposes read-only value getters). This
// table exposes function helpers: is_main_thread(), current_thread_id().
static int l_engine_is_main_thread(lua_State* L) {
    lua_pushboolean(L, prism::script::is_main_thread() ? 1 : 0);
    return 1;
}

static int l_engine_current_thread_id(lua_State* L) {
    auto hash = std::hash<std::thread::id>{}(std::this_thread::get_id());
    lua_pushinteger(L, static_cast<lua_Integer>(hash));
    return 1;
}

static void register_engine_table(lua_State* L) {
    lua_newtable(L);
    lua_pushcfunction(L, l_engine_is_main_thread);    lua_setfield(L, -2, "is_main_thread");
    lua_pushcfunction(L, l_engine_current_thread_id); lua_setfield(L, -2, "current_thread_id");
    lua_setglobal(L, "engine");
}

// === Adapter callbacks ===

// Shallow-copy the root script table into a new instance table, ref it in
// the Lua registry, and return the ref. Used by create_instance (normal path)
// and my_begin_play (reload path, where instance_table_ref == LUA_NOREF).
// Returns LUA_NOREF on failure. Stack-neutral.
static int make_instance_table(LuaScriptType* type) {
    if (!type || !type->lua_state) return LUA_NOREF;
    lua_State* L = (lua_State*)type->lua_state;

    lua_rawgeti(L, LUA_REGISTRYINDEX, type->script_table_ref);
    if (!lua_istable(L, -1)) {
        std::fprintf(stderr, "make_instance_table: root script table missing\n");
        lua_pop(L, 1);
        return LUA_NOREF;
    }

    lua_newtable(L);  // instance table
    int root_idx = lua_absindex(L, -2);

    lua_pushnil(L);
    while (lua_next(L, root_idx) != 0) {
        lua_pushvalue(L, -2);  // copy key
        lua_pushvalue(L, -2);  // copy value
        lua_settable(L, -5);
        lua_pop(L, 1);  // drop value
    }
    lua_remove(L, -2);  // drop root, leave instance

    return luaL_ref(L, LUA_REGISTRYINDEX);  // pops instance table
}

// Invoke a no-arg Lua hook on the instance table: function self:hook_name().
// Silently skips missing hooks (Phase 2a §6.3). Stack-safe on every return path.
static bool invoke_lua_hook(LuaScriptInstance* inst, const char* hook_name, std::string* error = nullptr) {
    if (!inst || !inst->type || !inst->type->lua_state) return false;
    lua_State* L = (lua_State*)inst->type->lua_state;

    // Stack: (empty)
    lua_rawgeti(L, LUA_REGISTRYINDEX, inst->instance_table_ref);
    // Stack: instance_table
    if (!lua_istable(L, -1)) {
        std::fprintf(stderr, "Lua %s: instance table missing\n", hook_name);
        lua_pop(L, 1);
        return false;
    }

    lua_getfield(L, -1, hook_name);
    // Stack: instance_table hook_fn
    if (!lua_isfunction(L, -1)) {
        // Hook not defined — silently skip.
        lua_pop(L, 2);
        return true;
    }

    lua_pushvalue(L, -2);  // self (instance table)
    // Stack: instance_table hook_fn self

    int rc = lua_pcall(L, 1, 0, 0);
    // Stack: instance_table [err?]
    if (rc != LUA_OK) {
        const char* err = lua_tostring(L, -1);
        if (error) *error = std::string(hook_name) + " (" + inst->type->file_path + "): " + (err ? err : "unknown Lua error");
        std::fprintf(stderr, "Lua error in %s: %s\n", hook_name,
                     err ? err : "(unknown)");
        lua_pop(L, 1);
    }
    lua_pop(L, 1);  // instance_table
    return rc == LUA_OK;
}

// Invoke a one-arg Lua hook (self, dt) on the instance table:
//   function self:hook_name(dt)
// Silently skips missing hooks (Phase 2a §6.3). Stack-safe on every return path.
// Used by my_update, my_fixed_update, my_late_update — DO NOT inline copies.
static void invoke_lua_hook_dt(LuaScriptInstance* inst, const char* hook_name, float dt) {
    if (!inst || !inst->type || !inst->type->lua_state) return;
    lua_State* L = (lua_State*)inst->type->lua_state;

    // Stack: (empty)
    lua_rawgeti(L, LUA_REGISTRYINDEX, inst->instance_table_ref);
    // Stack: instance_table
    if (!lua_istable(L, -1)) {
        std::fprintf(stderr, "Lua %s: instance table missing\n", hook_name);
        lua_pop(L, 1);
        return;
    }

    lua_getfield(L, -1, hook_name);
    // Stack: instance_table hook_fn
    if (!lua_isfunction(L, -1)) {
        // Hook not defined — silently skip.
        lua_pop(L, 2);
        return;
    }

    lua_pushvalue(L, -2);    // self (instance table)
    lua_pushnumber(L, dt);   // dt
    // Stack: instance_table hook_fn self dt

    int rc = lua_pcall(L, 2, 0, 0);
    // Stack: instance_table [err?]
    if (rc != LUA_OK) {
        const char* err = lua_tostring(L, -1);
        std::fprintf(stderr, "Lua error in %s: %s\n", hook_name,
                     err ? err : "(unknown)");
        lua_pop(L, 1);
    }
    lua_pop(L, 1);  // instance_table
    // Stack: (empty)
}

static void my_begin_play(void* user_data) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst || !inst->type) return;

    // Phase 2b.3: Reload path — recreate sets instance_table_ref = LUA_NOREF.
    // Lazily populate the instance table here (shallow-copy of root script
    // table). Normal path (create_instance) already set this before begin_play.
    if (inst->instance_table_ref == LUA_NOREF) {
        inst->instance_table_ref = make_instance_table(inst->type);
        if (inst->instance_table_ref == LUA_NOREF) return;  // error already logged
    }

    auto& backend = LuaBackend::instance();
    auto* prev = backend.current_instance_;
    backend.current_instance_ = inst;
    {
        lua_State* L = (lua_State*)inst->type->lua_state;
        LuaWriterIdScope scope(L, inst->entity_id);
        if (backend.restoring_world) {
            lua_rawgeti(L, LUA_REGISTRYINDEX, inst->instance_table_ref);
            lua_getfield(L, -1, "on_restore");
            inst->pending_restore = lua_isfunction(L, -1);
            inst->restore_order = backend.next_restore_order++;
            lua_pop(L, 2);
            if (inst->pending_restore) {
                // Each type shares one VM: later instances overwrite global params.
                lua_getglobal(L, "params");
                inst->restore_params_ref = luaL_ref(L, LUA_REGISTRYINDEX);
            }
        }
        if (!inst->pending_restore) invoke_lua_hook(inst, "begin_play");
    }
    backend.current_instance_ = prev;
}

bool LuaBackend::finish_world_restore(std::string& error) {
    // Register listeners in the same script creation order as a fresh load.
    std::vector<LuaScriptInstance*> pending;
    for (auto& entry : instances_)
        if (entry.second->pending_restore) pending.push_back(entry.second.get());
    std::sort(pending.begin(), pending.end(), [](auto* a, auto* b) {
        return a->restore_order < b->restore_order;
    });
    auto* previous = current_instance_;
    const bool old_mode = restoring_world;
    restoring_world = true;
    for (auto* inst : pending) {
        inst->pending_restore = false;
        current_instance_ = inst;
        auto* L = static_cast<lua_State*>(inst->type->lua_state);
        LuaWriterIdScope scope(L, inst->entity_id);
        lua_rawgeti(L, LUA_REGISTRYINDEX, inst->restore_params_ref);
        lua_setglobal(L, "params");
        luaL_unref(L, LUA_REGISTRYINDEX, inst->restore_params_ref);
        inst->restore_params_ref = LUA_NOREF;
        if (!invoke_lua_hook(inst, "on_restore", &error)) break;
    }
    current_instance_ = previous;
    restoring_world = old_mode;
    return error.empty();
}

static void my_update(void* user_data, float dt) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst || !inst->type || !inst->type->lua_state) return;

    auto& backend = LuaBackend::instance();
    auto* prev = backend.current_instance_;
    backend.current_instance_ = inst;

    {
        lua_State* L = (lua_State*)inst->type->lua_state;
        LuaWriterIdScope scope(L, inst->entity_id);
        invoke_lua_hook_dt(inst, "update", dt);
    }

    backend.current_instance_ = prev;
}

static void my_fixed_update(void* user_data, float dt) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst || !inst->type || !inst->type->lua_state) return;

    auto& backend = LuaBackend::instance();
    auto* prev = backend.current_instance_;
    backend.current_instance_ = inst;

    {
        lua_State* L = (lua_State*)inst->type->lua_state;
        LuaWriterIdScope scope(L, inst->entity_id);
        invoke_lua_hook_dt(inst, "fixed_update", dt);
    }

    backend.current_instance_ = prev;
}

static void my_late_update(void* user_data, float dt) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst || !inst->type || !inst->type->lua_state) return;

    auto& backend = LuaBackend::instance();
    auto* prev = backend.current_instance_;
    backend.current_instance_ = inst;

    {
        lua_State* L = (lua_State*)inst->type->lua_state;
        LuaWriterIdScope scope(L, inst->entity_id);
        invoke_lua_hook_dt(inst, "late_update", dt);
    }

    backend.current_instance_ = prev;
}

static void my_destroy(void* user_data) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst) return;

    auto& backend = LuaBackend::instance();

    // Set current_instance_ so destroy hook can call bus.* if needed.
    auto* prev = backend.current_instance_;
    backend.current_instance_ = inst;

    // 1. Call Lua destroy hook first (script may want to read its fields
    //    before we release the table ref).
    // Phase 2b.3: In reload path, capture_state_for_reload already fired the
    // Lua destroy hook and set instance_table_ref = LUA_NOREF. Skip to avoid
    // double-fire + suppress the "instance table missing" warning noise.
    if (inst->instance_table_ref != LUA_NOREF) {
        lua_State* L = (lua_State*)inst->type->lua_state;
        LuaWriterIdScope scope(L, inst->entity_id);
        invoke_lua_hook(inst, "destroy");
    }

    // Phase 2b.8: Clear this entity's per-entity state from ScriptState.
    prism::script::state().clear_entity(inst->entity_id);

    backend.current_instance_ = prev;

    // Phase 2b.2: cleanup all subscriptions owned by this instance.
    // Destroy hook may have bus.off'd some; whatever remains is a leak we
    // must untie so the engine doesn't dispatch into a dead lua_State.
    auto it = backend.inst_subs_.find(inst);
    if (it != backend.inst_subs_.end()) {
        auto recs = std::move(it->second);  // copy out so release_sub_record
        backend.inst_subs_.erase(it);        // can mutate maps safely
        for (auto* rec : recs) {
            release_sub_record(rec);
        }
    }

    // 2. Release the instance table registry ref.
    if (inst->type && inst->type->lua_state &&
        inst->instance_table_ref != LUA_NOREF) {
        lua_State* L = (lua_State*)inst->type->lua_state;
        luaL_unref(L, LUA_REGISTRYINDEX, inst->instance_table_ref);
        inst->instance_table_ref = LUA_NOREF;
    }

    if (inst->restore_params_ref != LUA_NOREF && inst->type && inst->type->lua_state) {
        luaL_unref(static_cast<lua_State*>(inst->type->lua_state), LUA_REGISTRYINDEX, inst->restore_params_ref);
        inst->restore_params_ref = LUA_NOREF;
    }

    // 3. Drop the LuaScriptInstance from the map. The `inst` pointer is now
    //    dangling — do not touch it after this call.
    backend.erase_instance(inst->script_id);
}

// === Phase 2b.3: capture_state_for_reload ===
// Transfer ownership of instance_table_ref from LuaScriptInstance to a
// heap-allocated LuaReloadState. Sets instance->instance_table_ref = LUA_NOREF
// as a sentinel so my_destroy's luaL_unref is a no-op in the reload path.
static void* lua_capture_state_for_reload(void* user_data) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst || !inst->type) return nullptr;

    // Phase 2b.3 fix: Fire the Lua destroy hook BEFORE transferring table
    // ownership. Engine's process_deferred_reloads_impl calls capture_state,
    // then later calls my_destroy which would normally invoke the Lua destroy
    // hook — but by then instance_table_ref has been moved to LUA_NOREF.
    // Calling it here preserves "destroy fires once per instance lifetime".
    {
        lua_State* L = (lua_State*)inst->type->lua_state;
        LuaWriterIdScope scope(L, inst->entity_id);
        invoke_lua_hook(inst, "destroy");
    }

    auto* state = new LuaReloadState{};
    state->lua_state = inst->type->lua_state;
    state->captured_table_ref = inst->instance_table_ref;  // transfer ownership
    inst->instance_table_ref = LUA_NOREF;  // sentinel
    return state;
}

// === Phase 2b.3: delete_captured_state ===
// Called by engine after on_reload consumes the state (or on abort).
// Finally frees the old instance table's Lua ref + the C++ struct.
static void lua_delete_captured_state(void* state) {
    auto* s = static_cast<LuaReloadState*>(state);
    if (!s) return;
    if (s->lua_state && s->captured_table_ref != LUA_NOREF) {
        luaL_unref((lua_State*)s->lua_state, LUA_REGISTRYINDEX, s->captured_table_ref);
    }
    delete s;
}

// === Phase 2b.3: recreate_instance_user_data_for_reload ===
// Called AFTER my_destroy erased the old map entry. Delegates to
// LuaBackend::recreate_instance_for_reload which allocates a fresh
// LuaScriptInstance and re-inserts into instances_ under the same script_id
// (engine reuses script_id, doesn't re-assign).
static void* lua_recreate_instance_user_data_for_reload(
    void* type_user_data, u64 entity_id, u64 script_id
) {
    auto* type = static_cast<LuaScriptType*>(type_user_data);
    if (!type) return nullptr;
    return LuaBackend::instance().recreate_instance_for_reload(type, entity_id, script_id);
}

// === Phase 2b.3: my_on_reload ===
// Engine's external_script::on_reload dispatches here. We resolve the
// Lua-side on_reload function from the script table and call it with
// (self_instance_table, captured_old_state_table_or_nil).
static void my_on_reload(void* user_data, void* old_state) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst || !inst->type) return;

    lua_State* L = (lua_State*)inst->type->lua_state;
    if (!L) return;

    // Phase 2b.3 fix: Set current_instance_ so on_reload hook can call
    // bus.on()/bus.off() consistently with other hooks.
    auto& backend = LuaBackend::instance();
    auto* prev = backend.current_instance_;
    backend.current_instance_ = inst;

    // Push script table, look up on_reload
    lua_rawgeti(L, LUA_REGISTRYINDEX, inst->type->script_table_ref);
    if (!lua_istable(L, -1)) {
        lua_pop(L, 1);
        backend.current_instance_ = prev;
        return;
    }
    lua_getfield(L, -1, "on_reload");
    if (!lua_isfunction(L, -1)) {
        lua_pop(L, 2);  // pop nil + script table
        backend.current_instance_ = prev;
        return;
    }

    // Push self (instance table)
    lua_rawgeti(L, LUA_REGISTRYINDEX, inst->instance_table_ref);

    // Push old_state (captured table) or nil
    if (old_state) {
        auto* state = static_cast<LuaReloadState*>(old_state);
        lua_rawgeti(L, LUA_REGISTRYINDEX, state->captured_table_ref);
    } else {
        lua_pushnil(L);
    }

    // pcall(on_reload, self, old_state)
    {
        LuaWriterIdScope scope(L, inst->entity_id);
        if (lua_pcall(L, 2, 0, 0) != LUA_OK) {
            const char* err = lua_tostring(L, -1);
            std::fprintf(stderr, "lua on_reload: %s\n", err ? err : "(non-string error)");
            lua_pop(L, 1);
        }
    }

    lua_pop(L, 1);  // pop script table

    backend.current_instance_ = prev;
}

// Lua-side visitor: visitor:property(name, type_str).
// Looks up the C visitor stashed in the Lua table, maps type_str to a
// SCRIPT_PROPERTY_TYPE_* constant, and forwards to cv->property().
static int lua_visitor_property(lua_State* L) {
    luaL_checktype(L, 1, LUA_TTABLE);  // self (visitor table)
    const char* name = luaL_checkstring(L, 2);
    const char* type_str = luaL_checkstring(L, 3);

    lua_getfield(L, 1, "_c_visitor");
    property_visitor_c* cv = (property_visitor_c*)lua_touserdata(L, -1);
    lua_pop(L, 1);
    if (!cv || !cv->property) return 0;

    int ptype;
    if      (std::strcmp(type_str, "boolean") == 0)    ptype = SCRIPT_PROPERTY_TYPE_BOOLEAN;
    else if (std::strcmp(type_str, "int32") == 0)      ptype = SCRIPT_PROPERTY_TYPE_INT32;
    else if (std::strcmp(type_str, "float32") == 0)    ptype = SCRIPT_PROPERTY_TYPE_FLOAT32;
    else if (std::strcmp(type_str, "float3") == 0)     ptype = SCRIPT_PROPERTY_TYPE_FLOAT3;
    else if (std::strcmp(type_str, "float4") == 0)     ptype = SCRIPT_PROPERTY_TYPE_FLOAT4;
    else if (std::strcmp(type_str, "quaternion") == 0) ptype = SCRIPT_PROPERTY_TYPE_QUATERNION;
    else if (std::strcmp(type_str, "string") == 0)     ptype = SCRIPT_PROPERTY_TYPE_STRING;
    else if (std::strcmp(type_str, "asset_ref") == 0)  ptype = SCRIPT_PROPERTY_TYPE_ASSET_REF;
    else if (std::strcmp(type_str, "enum") == 0)       ptype = SCRIPT_PROPERTY_TYPE_ENUM;
    else                                                ptype = SCRIPT_PROPERTY_TYPE_CUSTOM;

    cv->property(cv->state, name, ptype, /*offset=*/0);
    return 0;
}

// Build the Lua visitor table and dispatch reflect(instance, visitor).
static void my_reflect(void* user_data, property_visitor_c visitor) {
    auto* inst = static_cast<LuaScriptInstance*>(user_data);
    if (!inst || !inst->type || !inst->type->lua_state) return;
    lua_State* L = (lua_State*)inst->type->lua_state;

    // Build visitor table.
    lua_newtable(L);
    int visitor_idx = lua_absindex(L, -1);

    lua_pushlightuserdata(L, &visitor);
    lua_setfield(L, visitor_idx, "_c_visitor");

    lua_pushcfunction(L, &lua_visitor_property);
    lua_setfield(L, visitor_idx, "property");

    // Fetch instance table.
    lua_rawgeti(L, LUA_REGISTRYINDEX, inst->instance_table_ref);
    if (!lua_istable(L, -1)) {
        std::fprintf(stderr, "Lua reflect: instance table missing\n");
        lua_pop(L, 2);
        return;
    }
    int instance_idx = lua_absindex(L, -1);

    lua_getfield(L, instance_idx, "reflect");
    if (!lua_isfunction(L, -1)) {
        lua_pop(L, 3);
        return;
    }

    lua_pushvalue(L, instance_idx);
    lua_pushvalue(L, visitor_idx);
    int rc = lua_pcall(L, 2, 0, 0);
    if (rc != LUA_OK) {
        const char* err = lua_tostring(L, -1);
        std::fprintf(stderr, "Lua error in reflect: %s\n", err ? err : "(unknown)");
        lua_pop(L, 1);
    }

    lua_pop(L, 2);  // visitor + instance
}

} // namespace prism::lua_backend
