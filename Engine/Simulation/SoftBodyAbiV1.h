#pragma once

// SoftBodyAbiV1.h — frozen SB3 C ABI POD layouts (additive; sizes/offsets locked).
// Shared by EngineDLL/PhysicsAPI.cpp, native ABI tests, and C# SoftBodyNative mirrors.
// Units: meters, seconds; right-handed Y-up. No STL / bool / SIMD types.

#include "CommonHeaders.h"

#include <cstddef>

namespace prism::simulation::soft_abi_v1 {

struct SoftBodyCapsV1
{
    u32 abi_version;
    u32 format_version;
    u32 backend;           // 0=none, 1=jolt_cpu_xpbd
    u32 modes;             // bit0 cloth
    u32 contact_support;   // bit0 rigid-soft
    u32 max_instances;
    u32 max_vertices;
    u32 max_constraints;
    u32 flags;             // bit0 compile_enabled
    u32 reserved;
};
static_assert(sizeof(SoftBodyCapsV1) == 40, "SoftBodyCapsV1 ABI size lock");

struct SoftBodyStateV1
{
    u64 soft_id;
    u64 reset_epoch;
    u64 completed_step;
    u32 vertex_count;
    u32 triangle_count;
    f32 aabb_min[3];
    f32 aabb_max[3];
    u32 flags;
    u32 reserved;
};
static_assert(sizeof(SoftBodyStateV1) == 64, "SoftBodyStateV1 ABI size lock");

struct SoftBodyDescV1
{
    u32 size;              // must be sizeof(SoftBodyDescV1)
    u32 version;           // 1
    u64 asset;             // handle from PhysicsSoftLoad*
    u32 mode;              // bit0 cloth
    u32 flags;
    f32 position_m[3];
    f32 rotation_xyzw[4];
    f32 damping_per_s;
    f32 friction;
    f32 vertex_radius_m;
    f32 gravity_factor;
    u32 iterations;
};
static_assert(sizeof(SoftBodyDescV1) == 72, "SoftBodyDescV1 ABI size lock");
static_assert(offsetof(SoftBodyDescV1, asset) == 8, "SoftBodyDescV1.asset offset");
static_assert(offsetof(SoftBodyDescV1, iterations) == 68, "SoftBodyDescV1.iterations offset");

// In-process cloth grid cook input for PhysicsSoftLoadClothGridV1 (tests / tools).
struct SoftBodyClothGridV1
{
    u32 size;              // must be sizeof(SoftBodyClothGridV1)
    u32 version;           // 1
    u32 nx;
    u32 ny;
    f32 width_m;
    f32 height_m;
    f32 area_density_kg_m2;
    u32 rest_plane;        // 0=XY hanging, 1=XZ net
    f32 origin_m[3];
    f32 uniform_scale;
    u32 fix_flags;         // bit0 = fix top row (rest_plane==0) / far edge (XZ)
    u32 reserved;
};
static_assert(sizeof(SoftBodyClothGridV1) == 56, "SoftBodyClothGridV1 ABI size lock");

} // namespace prism::simulation::soft_abi_v1
