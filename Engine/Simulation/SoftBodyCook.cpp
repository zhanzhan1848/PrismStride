#include "SoftBodyCook.h"

#include <cmath>
#include <cstring>

namespace prism::simulation {
namespace {

bool finite3(f32 x, f32 y, f32 z)
{
    return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

soft_cook_error fail(soft_cook_error code, soft_cook_issue* issue, u32 vert, u32 face)
{
    if (issue) {
        issue->code = code;
        issue->source_vertex = vert;
        issue->source_face = face;
    }
    return code;
}

void fill_rest_grid(const soft_cloth_cook_desc& desc, std::vector<f32>& positions)
{
    const f32 sx = desc.width_m / f32(desc.nx - 1);
    const f32 sy = desc.height_m / f32(desc.ny - 1);
    positions.resize(size_t(desc.nx) * size_t(desc.ny) * 3u);
    for (u32 j = 0; j < desc.ny; ++j) {
        for (u32 i = 0; i < desc.nx; ++i) {
            const size_t idx = (size_t(j) * desc.nx + i) * 3u;
            if (desc.rest_plane == 1) {
                // XZ net
                positions[idx + 0] = desc.origin_x + f32(i) * sx;
                positions[idx + 1] = desc.origin_y;
                positions[idx + 2] = desc.origin_z + f32(j) * sy;
            } else {
                // XY hanging sheet
                positions[idx + 0] = desc.origin_x + f32(i) * sx;
                positions[idx + 1] = desc.origin_y + f32(j) * sy;
                positions[idx + 2] = desc.origin_z;
            }
        }
    }
}

void fill_diagonal_triangles(u32 nx, u32 ny, std::vector<u32>& tris)
{
    tris.clear();
    tris.reserve(size_t(nx - 1) * size_t(ny - 1) * 6u);
    for (u32 y = 0; y + 1 < ny; ++y) {
        for (u32 x = 0; x + 1 < nx; ++x) {
            const u32 i00 = y * nx + x;
            const u32 i10 = i00 + 1;
            const u32 i01 = i00 + nx;
            const u32 i11 = i01 + 1;
            tris.push_back(i00); tris.push_back(i10); tris.push_back(i11);
            tris.push_back(i00); tris.push_back(i11); tris.push_back(i01);
        }
    }
}

} // namespace

soft_cook_error soft_cook_cloth(const soft_cloth_cook_desc& desc,
                                soft_cooked_cloth& out,
                                soft_cook_issue* issue)
{
    out = soft_cooked_cloth{};
    if (issue) {
        *issue = soft_cook_issue{};
    }

    if (desc.nx < 2 || desc.ny < 2) {
        return fail(soft_cook_error::invalid_argument, issue, ~0u, ~0u);
    }
    if (!(desc.width_m > 0.f) || !(desc.height_m > 0.f)) {
        return fail(soft_cook_error::zero_area, issue, ~0u, ~0u);
    }
    if (!(desc.area_density_kg_m2 > 0.f)) {
        return fail(soft_cook_error::zero_density, issue, ~0u, ~0u);
    }
    if (!(desc.uniform_scale > 0.f) || !std::isfinite(desc.uniform_scale)) {
        return fail(soft_cook_error::illegal_scale, issue, ~0u, ~0u);
    }

    std::vector<f32> positions;
    fill_rest_grid(desc, positions);

    const f32 scale = desc.uniform_scale;
    for (size_t i = 0; i < positions.size(); i += 3) {
        positions[i + 0] = (positions[i + 0] - desc.origin_x) * scale + desc.origin_x;
        positions[i + 1] = (positions[i + 1] - desc.origin_y) * scale + desc.origin_y;
        positions[i + 2] = (positions[i + 2] - desc.origin_z) * scale + desc.origin_z;
        if (!finite3(positions[i], positions[i + 1], positions[i + 2])) {
            return fail(soft_cook_error::non_finite, issue, u32(i / 3), ~0u);
        }
    }

    std::vector<u32> tris;
    fill_diagonal_triangles(desc.nx, desc.ny, tris);
    const u32 vc = desc.nx * desc.ny;
    const u32 tc = u32(tris.size() / 3);

    for (u32 f = 0; f < tc; ++f) {
        const u32 i0 = tris[f * 3 + 0];
        const u32 i1 = tris[f * 3 + 1];
        const u32 i2 = tris[f * 3 + 2];
        if (i0 >= vc || i1 >= vc || i2 >= vc) {
            return fail(soft_cook_error::bad_index, issue, ~0u, f);
        }
        const f32* p0 = &positions[size_t(i0) * 3];
        const f32* p1 = &positions[size_t(i1) * 3];
        const f32* p2 = &positions[size_t(i2) * 3];
        const f32 ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
        const f32 bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
        const f32 cx = ay * bz - az * by;
        const f32 cy = az * bx - ax * bz;
        const f32 cz = ax * by - ay * bx;
        const f32 area = 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
        if (!(area > 0.f)) {
            return fail(soft_cook_error::zero_area, issue, i0, f);
        }
    }

    std::vector<f32> mass(vc, 0.f);
    for (u32 f = 0; f < tc; ++f) {
        const u32 i0 = tris[f * 3 + 0];
        const u32 i1 = tris[f * 3 + 1];
        const u32 i2 = tris[f * 3 + 2];
        const f32* p0 = &positions[size_t(i0) * 3];
        const f32* p1 = &positions[size_t(i1) * 3];
        const f32* p2 = &positions[size_t(i2) * 3];
        const f32 ax = p1[0] - p0[0], ay = p1[1] - p0[1], az = p1[2] - p0[2];
        const f32 bx = p2[0] - p0[0], by = p2[1] - p0[1], bz = p2[2] - p0[2];
        const f32 cx = ay * bz - az * by;
        const f32 cy = az * bx - ax * bz;
        const f32 cz = ax * by - ay * bx;
        const f32 area = 0.5f * std::sqrt(cx * cx + cy * cy + cz * cz);
        const f32 share = desc.area_density_kg_m2 * area / 3.f;
        mass[i0] += share;
        mass[i1] += share;
        mass[i2] += share;
    }

    std::vector<bool> fixed(vc, false);
    for (u32 i = 0; i < desc.fixed_count; ++i) {
        const u32 v = desc.fixed_vertices[i];
        if (v >= vc) {
            return fail(soft_cook_error::bad_index, issue, v, ~0u);
        }
        fixed[v] = true;
    }

    bool any_free = false;
    std::vector<f32> inv_mass(vc, 0.f);
    f32 total_mass = 0.f;
    for (u32 i = 0; i < vc; ++i) {
        total_mass += mass[i];
        if (fixed[i]) {
            inv_mass[i] = 0.f;
            continue;
        }
        if (!(mass[i] > 0.f) || !std::isfinite(mass[i])) {
            return fail(soft_cook_error::mass_underflow, issue, i, ~0u);
        }
        inv_mass[i] = 1.f / mass[i];
        any_free = true;
    }
    if (desc.fixed_count > 0 && !any_free) {
        return fail(soft_cook_error::all_fixed, issue, ~0u, ~0u);
    }

    out.vertex_count = vc;
    out.triangle_count = tc;
    out.rest_mass_kg = total_mass;
    out.positions_xyz_m = std::move(positions);
    out.triangles = std::move(tris);
    out.inv_mass = std::move(inv_mass);
    out.mass_kg = std::move(mass);
    return soft_cook_error::ok;
}

soft_cook_error soft_validate_closed_shell(
    const f32* positions_xyz, u32 vertex_count,
    const u32* triangles, u32 triangle_count,
    f32* out_signed_volume_m3,
    soft_cook_issue* issue)
{
    if (out_signed_volume_m3) *out_signed_volume_m3 = 0.f;
    if (issue) *issue = soft_cook_issue{};

    if (!positions_xyz || !triangles || vertex_count < 4 || triangle_count < 4) {
        return fail(soft_cook_error::invalid_argument, issue, ~0u, ~0u);
    }

    // Undirected edge key → (count, oriented endpoints for winding check).
    struct EdgeRec {
        u32 count{ 0 };
        u32 a{ 0 }, b{ 0 }; // first directed occurrence a→b
        u32 face0{ ~0u };
    };
    // Map undirected edge (min<<32|max) via pair hash in flat vector of buckets.
    struct KeyVal { u64 key{ 0 }; EdgeRec rec{}; };
    std::vector<KeyVal> edges;
    edges.reserve(size_t(triangle_count) * 3u);

    auto find_or_add = [&](u32 u, u32 v) -> EdgeRec& {
        const u32 lo = u < v ? u : v;
        const u32 hi = u < v ? v : u;
        const u64 key = (u64(lo) << 32) | u64(hi);
        for (auto& kv : edges) {
            if (kv.key == key) return kv.rec;
        }
        edges.push_back(KeyVal{ key, EdgeRec{} });
        return edges.back().rec;
    };

    f32 six_vol = 0.f;
    for (u32 f = 0; f < triangle_count; ++f) {
        const u32 i0 = triangles[f * 3 + 0];
        const u32 i1 = triangles[f * 3 + 1];
        const u32 i2 = triangles[f * 3 + 2];
        if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count) {
            return fail(soft_cook_error::bad_index, issue, ~0u, f);
        }
        if (i0 == i1 || i1 == i2 || i2 == i0) {
            return fail(soft_cook_error::invalid_argument, issue, ~0u, f);
        }
        const f32* p0 = positions_xyz + i0 * 3;
        const f32* p1 = positions_xyz + i1 * 3;
        const f32* p2 = positions_xyz + i2 * 3;
        if (!finite3(p0[0], p0[1], p0[2]) || !finite3(p1[0], p1[1], p1[2]) ||
            !finite3(p2[0], p2[1], p2[2])) {
            return fail(soft_cook_error::non_finite, issue, i0, f);
        }
        // Signed volume contribution of tetrahedron (0,p0,p1,p2): scalar triple / 6.
        six_vol += p0[0] * (p1[1] * p2[2] - p1[2] * p2[1])
                 - p0[1] * (p1[0] * p2[2] - p1[2] * p2[0])
                 + p0[2] * (p1[0] * p2[1] - p1[1] * p2[0]);

        const u32 e[3][2] = { { i0, i1 }, { i1, i2 }, { i2, i0 } };
        for (int k = 0; k < 3; ++k) {
            EdgeRec& rec = find_or_add(e[k][0], e[k][1]);
            if (rec.count == 0) {
                rec.a = e[k][0];
                rec.b = e[k][1];
                rec.face0 = f;
            } else if (rec.count == 1) {
                // Second face must use opposite winding on the same undirected edge.
                if (!(e[k][0] == rec.b && e[k][1] == rec.a)) {
                    return fail(soft_cook_error::reversed_winding, issue, ~0u, f);
                }
            }
            ++rec.count;
            if (rec.count > 2) {
                return fail(soft_cook_error::open_shell, issue, ~0u, f);
            }
        }
    }

    for (const auto& kv : edges) {
        if (kv.rec.count != 2) {
            return fail(soft_cook_error::open_shell, issue, ~0u, kv.rec.face0);
        }
    }

    const f32 vol = six_vol / 6.f;
    if (out_signed_volume_m3) *out_signed_volume_m3 = vol;
    if (!(vol > 0.f)) {
        // Negative volume ⇒ globally reversed winding; zero ⇒ degenerate.
        if (vol < 0.f) {
            return fail(soft_cook_error::reversed_winding, issue, ~0u, ~0u);
        }
        return fail(soft_cook_error::zero_volume, issue, ~0u, ~0u);
    }
    return soft_cook_error::ok;
}

} // namespace prism::simulation
