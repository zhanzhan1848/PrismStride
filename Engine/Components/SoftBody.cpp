#include "SoftBody.h"
#include "Entity.h"
#include "Simulation/SimulationAPI.h"

namespace prism::softbody {

namespace {
    utl::vector<u8>  exists_flags;
    utl::vector<u64> soft_ids;
    utl::vector<u64> asset_ids;
    utl::vector<u32> modes;

    void ensure_size(id::id_type eindex)
    {
        if (exists_flags.size() > eindex) return;
        const auto n = eindex + 1;
        exists_flags.resize(n, 0);
        soft_ids.resize(n, 0);
        asset_ids.resize(n, 0);
        modes.resize(n, 1);
    }
} // anonymous namespace

component create(init_info info, game_entity::entity entity)
{
    assert(entity.is_valid());
    const id::id_type eindex{ id::index(entity.get_id()) };
    ensure_size(eindex);

    soft_ids[eindex] = info.soft_id;
    asset_ids[eindex] = info.asset_id;
    modes[eindex] = info.mode == 0 ? 1u : info.mode;
    exists_flags[eindex] = 1;

    return component{ softbody_component_id{ entity.get_id() } };
}

void remove(component c)
{
    assert(c.is_valid());
    const id::id_type eindex{ id::index(c.get_id()) };
    if (eindex >= exists_flags.size() || !exists_flags[eindex]) return;

    // WASM builds exclude Engine/Simulation/*.cpp (no Jolt). SoftBody ECS still
    // ships for entity bit parity; skip soft_remove there — soft_id is cleared below.
#if !defined(__EMSCRIPTEN__)
    if (soft_ids[eindex] != 0)
        simulation::soft_remove(simulation::soft_id{ soft_ids[eindex] });
#endif
    // Cooked assets are reference-owned by the creator (EngineDLL asset table /
    // editor synchronizer). Do not release here — caller owns asset lifetime.

    soft_ids[eindex] = 0;
    asset_ids[eindex] = 0;
    modes[eindex] = 1;
    exists_flags[eindex] = 0;
}

u64 soft_id(component c)
{
    assert(c.is_valid());
    return soft_ids[id::index(c.get_id())];
}

u64 asset_id(component c)
{
    assert(c.is_valid());
    return asset_ids[id::index(c.get_id())];
}

u32 mode(component c)
{
    assert(c.is_valid());
    return modes[id::index(c.get_id())];
}

void set_soft_id(component c, u64 id)
{
    assert(c.is_valid());
    soft_ids[id::index(c.get_id())] = id;
}

void set_asset_id(component c, u64 id)
{
    assert(c.is_valid());
    asset_ids[id::index(c.get_id())] = id;
}

void set_mode(component c, u32 mode)
{
    assert(c.is_valid());
    modes[id::index(c.get_id())] = mode;
}

u64 component::soft_id() const { return softbody::soft_id(*this); }
u64 component::asset_id() const { return softbody::asset_id(*this); }
u32 component::mode() const { return softbody::mode(*this); }
void component::set_soft_id(u64 id) { softbody::set_soft_id(*this, id); }
void component::set_asset_id(u64 id) { softbody::set_asset_id(*this, id); }
void component::set_mode(u32 mode) { softbody::set_mode(*this, mode); }

} // namespace prism::softbody
