#pragma once

// SoftBodyDeformFrame.h — SB2 CPU DeformationFrame (no Graphics/RHI).
// 32B vertex pack + expand/normals/tangents/AABB + replay round-trip (R01).

#include "CommonHeaders.h"
#include "SimulationAPI.h"

#include <vector>

namespace prism::simulation {

#pragma pack(push, 1)
struct soft_packed_vertex32 {
    f32 px, py, pz;           // 0–11
    u8  r, g, b, tangent_sign; // 12–15; sign 0→−1, 255→+1
    s8  nx, ny, nz, n_pad;    // 16–19 snorm8
    s8  tx, ty, tz, t_pad;    // 20–23 snorm8
    f32 u, v;                 // 24–31
};
#pragma pack(pop)
static_assert(sizeof(soft_packed_vertex32) == 32, "R01 32B vertex layout");

struct soft_deform_frame {
    u64 soft_id{ 0 };
    u64 step{ 0 };
    u64 reset_epoch{ 0 };
    u32 vertex_count{ 0 };
    u32 triangle_count{ 0 };
    math::v3 aabb_min_m{};
    math::v3 aabb_max_m{};
    // Display positions (model or world — caller defines space).
    std::vector<f32> positions_xyz;
    std::vector<f32> normals_xyz;
    std::vector<f32> tangents_xyz; // xyz; handedness in packed sign
    std::vector<f32> uvs;          // 2 * vertex_count
    std::vector<u32> triangles;    // 3 * triangle_count
    std::vector<soft_packed_vertex32> packed;
};

enum class soft_deform_error : u32 {
    ok = 0,
    invalid_argument,
    degenerate,
    buffer_too_small,
    bad_magic,
    truncated,
};

// Build frame from display positions + topology + UVs. Recomputes normals
// (area-weighted), tangents (UV gradient), AABB, and 32B pack.
soft_deform_error soft_deform_build(
    const f32* positions_xyz, u32 vertex_count,
    const u32* triangles, u32 triangle_count,
    const f32* uvs_or_null, // if null, generate grid UV from first triangle AABB
    soft_deform_frame& out);

// Expand sim positions through a display←sim index map (UV seams / weld groups).
// display_to_sim[i] = sim vertex index for display vertex i.
soft_deform_error soft_deform_expand_from_sim(
    const f32* sim_positions_xyz, u32 sim_vertex_count,
    const u32* display_to_sim, u32 display_vertex_count,
    const u32* display_triangles, u32 triangle_count,
    const f32* display_uvs,
    soft_deform_frame& out);

// Pack/unpack helpers (also invoked by soft_deform_build).
void soft_deform_pack(soft_deform_frame& frame);
soft_deform_error soft_deform_unpack(soft_deform_frame& frame);

// Replay blob: magic "SDF1" + header + packed verts + indices.
soft_deform_error soft_deform_encode_replay(const soft_deform_frame& frame,
                                           std::vector<u8>& out_bytes);
soft_deform_error soft_deform_decode_replay(const u8* bytes, u32 size,
                                           soft_deform_frame& out);

#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
// Capture a live soft instance into a DeformationFrame (world positions + topology).
// Requires cooked triangle/UV sources supplied by caller (runtime does not store UVs).
soft_deform_error soft_deform_capture_cloth(
    soft_id id,
    const u32* triangles, u32 triangle_count,
    const f32* uvs_or_null,
    soft_deform_frame& out);
#endif

} // namespace prism::simulation
