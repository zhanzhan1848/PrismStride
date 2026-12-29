#pragma once

#include "../../EngineDLL/WorldScriptHost.h"
#include "LuaBackend.h"
#include <cmath>
#include <charconv>
#include <string_view>
#include <string>
extern "C" {
#include "lua.h"
#include "lauxlib.h"
}

namespace prism::scripting {

struct WorldBridge {
    WorldScriptRequest request{};
    void* context{};
};
inline WorldBridge world_bridge;

// Each closure carries its operation name, never a pointer to a scene. Old
// Lua states cannot retain a callable reference to a retired Player world.
inline int lua_world_request(lua_State* L)
{
    const std::string op = lua_tostring(L, lua_upvalueindex(1));
    if (prism::lua_backend::LuaBackend::instance().restoring_world &&
        op != "resolve" && op != "reference" && op != "error") {
        lua_pushnil(L);
        lua_pushliteral(L, "world mutations unavailable during restore");
        return 2;
    }
    std::string key;
    auto identifier = [&](int index) {
        size_t size = 0;
        const char* bytes = luaL_checklstring(L, index, &size);
        if (!size || std::string_view(bytes, size).find('\0') != std::string_view::npos)
            luaL_argerror(L, index, "expected a nonempty identifier");
        return std::string(bytes, size);
    };
    if (op == "reference" || op == "error" || op == "new") {
        if (lua_gettop(L) != 0) return luaL_error(L, "world operation expects no arguments");
        lua_getglobal(L, "entity_id");
        key = std::to_string(static_cast<unsigned long long>(lua_tointeger(L, -1)));
        lua_pop(L, 1);
    } else {
        key = identifier(1);
    }
    float position[3]{};
    if (op == "spawn") {
        if (lua_gettop(L) != 1 && lua_gettop(L) != 4)
            return luaL_error(L, "world.spawn expects a prefab or a prefab and three coordinates");
        if (lua_gettop(L) == 4) {
            for (int axis = 0; axis < 3; ++axis) {
                position[axis] = static_cast<float>(luaL_checknumber(L, axis + 2));
                if (!std::isfinite(position[axis]))
                    return luaL_argerror(L, axis + 2, "expected a finite coordinate");
            }
        }
    } else if (op == "resolve") {
        if (lua_gettop(L) != 2) return luaL_error(L, "world.resolve expects scene and entity identities");
        key.push_back('/');
        key += identifier(2);
    } else if (op != "reference" && op != "error" && op != "new" && lua_gettop(L) != 1) {
        return luaL_error(L, "world operation expects one identifier");
    }
    char result[512]{};
    if (!world_bridge.request || !world_bridge.request(world_bridge.context, op.c_str(),
                                                        key.c_str(), position, result, sizeof(result))) {
        lua_pushnil(L);
        lua_pushstring(L, result[0] ? result : "world session unavailable");
        return 2;
    }
    if (op == "resolve" || op == "reference") {
        unsigned entity{};
        const auto end = result + std::char_traits<char>::length(result);
        auto parsed = std::from_chars(result, end, entity);
        if (parsed.ec != std::errc{} || parsed.ptr != end) return luaL_error(L, "invalid entity handle from world");
        lua_pushinteger(L, entity);
    } else if (op == "spawn" || op == "error") lua_pushstring(L, result);
    else lua_pushboolean(L, true);
    return 1;
}

inline void register_world_table(lua_State* L)
{
    lua_newtable(L);
    for (const char* name : {"switch", "prefetch", "cancel", "save", "load", "resolve", "reference", "new", "error", "previous", "spawn", "destroy"}) {
        lua_pushstring(L, name);
        lua_pushcclosure(L, lua_world_request, 1);
        lua_setfield(L, -2, name);
    }
    lua_setglobal(L, "world");
}
}
