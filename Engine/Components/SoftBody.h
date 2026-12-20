#pragma once

#include "ComponentsCommon.h"
#include "EngineAPI/GameEntity.h"
#include "EngineAPI/SoftBodyComponent.h"

namespace prism::softbody {

// Soft-body ECS component (SB3). Stores runtime soft_id / cooked asset handle.
// Creation of the soft instance is via SoftBodyRuntime / PhysicsSoftCreateV1;
// this component binds that handle to an entity for destroy and queries.

struct init_info
{
    u64 soft_id{ 0 };
    u64 asset_id{ 0 };
    u32 mode{ 1 }; // bit0 cloth
};

softbody::component create(init_info info, game_entity::entity entity);
void remove(component c);

u64 soft_id(component c);
u64 asset_id(component c);
u32 mode(component c);

void set_soft_id(component c, u64 id);
void set_asset_id(component c, u64 id);
void set_mode(component c, u32 mode);

} // namespace prism::softbody
