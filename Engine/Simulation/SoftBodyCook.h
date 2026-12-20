#pragma once

// SoftBodyCook.h — pure geometry / mass cook for cloth grids (no Jolt types).
// SB1 K01: validate F1/F2 counts and reject bad inputs with source indices.

#include "CommonHeaders.h"

#include <vector>

namespace prism::simulation {

enum class soft_cook_error : u32 {
    ok = 0,
    invalid_argument,
    zero_area,
    bad_index,
    zero_density,
    mass_underflow,
    non_finite,
    all_fixed,
    illegal_scale,
    // SB5 V01: closed-shell manifold / volume gates (pre-create reject).
    open_shell,
    reversed_winding,
    zero_volume,
};

struct soft_cook_issue {
    soft_cook_error code{ soft_cook_error::ok };
    u32             source_vertex{ ~0u };
    u32             source_face{ ~0u };
};

struct soft_cloth_cook_desc {
    u32 nx{ 0 };
    u32 ny{ 0 };
    f32 width_m{ 0.f };
    f32 height_m{ 0.f };
    f32 area_density_kg_m2{ 0.3f };
    // Rest pose: flat xyz triples, length 3*nx*ny. If empty, generated from plane.
    // plane: 0=XY (hanging sheet), 1=XZ (net)
    u32 rest_plane{ 0 };
    f32 origin_x{ 0.f };
    f32 origin_y{ 0.f };
    f32 origin_z{ 0.f };
    // Uniform positive scale baked into rest positions once. <=0 rejects.
    f32 uniform_scale{ 1.f };
    // Fixed vertex indices (inv_mass=0). Empty allowed for free sheets.
    const u32* fixed_vertices{ nullptr };
    u32        fixed_count{ 0 };
};

struct soft_cooked_cloth {
    u32 vertex_count{ 0 };
    u32 triangle_count{ 0 };
    f32 rest_mass_kg{ 0.f };
    std::vector<f32> positions_xyz_m;   // 3 * vertex_count
    std::vector<u32> triangles;         // 3 * triangle_count
    std::vector<f32> inv_mass;          // vertex_count
    std::vector<f32> mass_kg;           // vertex_count (pre-fix)
};

// Cook a regular diagonal-split cloth. On failure, out is cleared and issue set.
soft_cook_error soft_cook_cloth(const soft_cloth_cook_desc& desc,
                                soft_cooked_cloth& out,
                                soft_cook_issue* issue = nullptr);

// SB5 V01 lite: closed triangular shell must be a manifold (each undirected edge
// has exactly two opposite-winding faces), consistently oriented, and have
// strictly positive signed volume. On failure issue.source_face may name a
// witness triangle when known. out_signed_volume_m3 is written on ok / zero_volume.
soft_cook_error soft_validate_closed_shell(
    const f32* positions_xyz, u32 vertex_count,
    const u32* triangles, u32 triangle_count,
    f32* out_signed_volume_m3,
    soft_cook_issue* issue = nullptr);

} // namespace prism::simulation
