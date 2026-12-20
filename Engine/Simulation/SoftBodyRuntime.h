#pragma once

// SoftBodyRuntime.h — internal hooks between PhysicsWorld and soft-body registry.
// Public consumers use SimulationAPI.h only.

#include "SimulationAPI.h"

namespace JPH {
class PhysicsSystem;
}

namespace prism::simulation::soft_internal {

void on_world_init(JPH::PhysicsSystem* system);
void on_world_shutdown();
void on_fixed_step_begin(f32 fixed_dt);
void on_fixed_step_end();

} // namespace prism::simulation::soft_internal
