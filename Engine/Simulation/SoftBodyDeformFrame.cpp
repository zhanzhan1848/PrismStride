#include "SoftBodyDeformFrame.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace prism::simulation {
namespace {

constexpr u32 k_magic = 0x31464453u; // 'SDF1' LE
constexpr u32 k_version = 1u;

s8 snorm8(f32 v)
{
    v = std::clamp(v, -1.f, 1.f);
    return s8(std::lround(v * 127.f));
}

f32 unsnorm8(s8 v)
{
    return f32(v) / 127.f;
}

math::v3 cross(const math::v3& a, const math::v3& b)
{
    return math::v3{
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

f32 length3(const math::v3& v)
{
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

math::v3 normalize3(const math::v3& v)
{
    const f32 len = length3(v);
    if (len <= 1e-12f) return math::v3{ 0.f, 1.f, 0.f };
    return math::v3{ v.x / len, v.y / len, v.z / len };
}

f32 dot3(const math::v3& a, const math::v3& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

} // namespace

void soft_deform_pack(soft_deform_frame& frame)
{
    frame.packed.resize(frame.vertex_count);
    for (u32 i = 0; i < frame.vertex_count; ++i) {
        soft_packed_vertex32& p = frame.packed[i];
        p.px = frame.positions_xyz[i * 3 + 0];
        p.py = frame.positions_xyz[i * 3 + 1];
        p.pz = frame.positions_xyz[i * 3 + 2];
        p.r = 255; p.g = 255; p.b = 255;
        const f32* n = &frame.normals_xyz[i * 3];
        const f32* t = &frame.tangents_xyz[i * 3];
        p.nx = snorm8(n[0]); p.ny = snorm8(n[1]); p.nz = snorm8(n[2]); p.n_pad = 0;
        p.tx = snorm8(t[0]); p.ty = snorm8(t[1]); p.tz = snorm8(t[2]); p.t_pad = 0;
        // Handedness: assume right-handed bitangent = n×t; store +1.
        p.tangent_sign = 255;
        p.u = frame.uvs[i * 2 + 0];
        p.v = frame.uvs[i * 2 + 1];
    }
}

soft_deform_error soft_deform_unpack(soft_deform_frame& frame)
{
    if (frame.packed.size() != frame.vertex_count) return soft_deform_error::invalid_argument;
    frame.positions_xyz.resize(frame.vertex_count * 3u);
    frame.normals_xyz.resize(frame.vertex_count * 3u);
    frame.tangents_xyz.resize(frame.vertex_count * 3u);
    frame.uvs.resize(frame.vertex_count * 2u);
    for (u32 i = 0; i < frame.vertex_count; ++i) {
        const soft_packed_vertex32& p = frame.packed[i];
        frame.positions_xyz[i * 3 + 0] = p.px;
        frame.positions_xyz[i * 3 + 1] = p.py;
        frame.positions_xyz[i * 3 + 2] = p.pz;
        frame.normals_xyz[i * 3 + 0] = unsnorm8(p.nx);
        frame.normals_xyz[i * 3 + 1] = unsnorm8(p.ny);
        frame.normals_xyz[i * 3 + 2] = unsnorm8(p.nz);
        frame.tangents_xyz[i * 3 + 0] = unsnorm8(p.tx);
        frame.tangents_xyz[i * 3 + 1] = unsnorm8(p.ty);
        frame.tangents_xyz[i * 3 + 2] = unsnorm8(p.tz);
        frame.uvs[i * 2 + 0] = p.u;
        frame.uvs[i * 2 + 1] = p.v;
    }
    return soft_deform_error::ok;
}

soft_deform_error soft_deform_build(
    const f32* positions_xyz, u32 vertex_count,
    const u32* triangles, u32 triangle_count,
    const f32* uvs_or_null,
    soft_deform_frame& out)
{
    out = soft_deform_frame{};
    if (!positions_xyz || !triangles || vertex_count == 0 || triangle_count == 0)
        return soft_deform_error::invalid_argument;

    out.vertex_count = vertex_count;
    out.triangle_count = triangle_count;
    out.positions_xyz.assign(positions_xyz, positions_xyz + vertex_count * 3u);
    out.triangles.assign(triangles, triangles + triangle_count * 3u);
    out.normals_xyz.assign(vertex_count * 3u, 0.f);
    out.tangents_xyz.assign(vertex_count * 3u, 0.f);
    out.uvs.resize(vertex_count * 2u);

    if (uvs_or_null) {
        std::memcpy(out.uvs.data(), uvs_or_null, sizeof(f32) * vertex_count * 2u);
    } else {
        // Generate UV from XY extents.
        f32 xmin = 1e30f, xmax = -1e30f, ymin = 1e30f, ymax = -1e30f;
        for (u32 i = 0; i < vertex_count; ++i) {
            xmin = std::min(xmin, positions_xyz[i * 3 + 0]);
            xmax = std::max(xmax, positions_xyz[i * 3 + 0]);
            ymin = std::min(ymin, positions_xyz[i * 3 + 1]);
            ymax = std::max(ymax, positions_xyz[i * 3 + 1]);
        }
        const f32 dx = std::max(1e-6f, xmax - xmin);
        const f32 dy = std::max(1e-6f, ymax - ymin);
        for (u32 i = 0; i < vertex_count; ++i) {
            out.uvs[i * 2 + 0] = (positions_xyz[i * 3 + 0] - xmin) / dx;
            out.uvs[i * 2 + 1] = (positions_xyz[i * 3 + 1] - ymin) / dy;
        }
    }

    math::v3 bmin{ 1e30f, 1e30f, 1e30f };
    math::v3 bmax{ -1e30f, -1e30f, -1e30f };
    for (u32 i = 0; i < vertex_count; ++i) {
        const f32 x = positions_xyz[i * 3 + 0];
        const f32 y = positions_xyz[i * 3 + 1];
        const f32 z = positions_xyz[i * 3 + 2];
        bmin.x = std::min(bmin.x, x); bmin.y = std::min(bmin.y, y); bmin.z = std::min(bmin.z, z);
        bmax.x = std::max(bmax.x, x); bmax.y = std::max(bmax.y, y); bmax.z = std::max(bmax.z, z);
    }
    out.aabb_min_m = bmin;
    out.aabb_max_m = bmax;

    // Area-weighted normals + UV-gradient tangents accumulated per vertex.
    for (u32 t = 0; t < triangle_count; ++t) {
        const u32 i0 = triangles[t * 3 + 0];
        const u32 i1 = triangles[t * 3 + 1];
        const u32 i2 = triangles[t * 3 + 2];
        if (i0 >= vertex_count || i1 >= vertex_count || i2 >= vertex_count)
            return soft_deform_error::invalid_argument;

        math::v3 p0{ positions_xyz[i0 * 3], positions_xyz[i0 * 3 + 1], positions_xyz[i0 * 3 + 2] };
        math::v3 p1{ positions_xyz[i1 * 3], positions_xyz[i1 * 3 + 1], positions_xyz[i1 * 3 + 2] };
        math::v3 p2{ positions_xyz[i2 * 3], positions_xyz[i2 * 3 + 1], positions_xyz[i2 * 3 + 2] };
        const math::v3 e1{ p1.x - p0.x, p1.y - p0.y, p1.z - p0.z };
        const math::v3 e2{ p2.x - p0.x, p2.y - p0.y, p2.z - p0.z };
        const math::v3 fn = cross(e1, e2);
        const f32 twice_area = length3(fn);
        if (twice_area <= 1e-12f) continue;

        auto add_n = [&](u32 idx) {
            out.normals_xyz[idx * 3 + 0] += fn.x;
            out.normals_xyz[idx * 3 + 1] += fn.y;
            out.normals_xyz[idx * 3 + 2] += fn.z;
        };
        add_n(i0); add_n(i1); add_n(i2);

        const f32 u0 = out.uvs[i0 * 2], v0 = out.uvs[i0 * 2 + 1];
        const f32 u1 = out.uvs[i1 * 2], v1 = out.uvs[i1 * 2 + 1];
        const f32 u2 = out.uvs[i2 * 2], v2 = out.uvs[i2 * 2 + 1];
        const f32 du1 = u1 - u0, dv1 = v1 - v0;
        const f32 du2 = u2 - u0, dv2 = v2 - v0;
        const f32 det = du1 * dv2 - du2 * dv1;
        math::v3 tangent{};
        if (std::fabs(det) > 1e-12f) {
            const f32 r = 1.f / det;
            tangent = math::v3{
                (e1.x * dv2 - e2.x * dv1) * r,
                (e1.y * dv2 - e2.y * dv1) * r,
                (e1.z * dv2 - e2.z * dv1) * r
            };
        } else {
            tangent = normalize3(e1);
        }
        auto add_t = [&](u32 idx) {
            out.tangents_xyz[idx * 3 + 0] += tangent.x;
            out.tangents_xyz[idx * 3 + 1] += tangent.y;
            out.tangents_xyz[idx * 3 + 2] += tangent.z;
        };
        add_t(i0); add_t(i1); add_t(i2);
    }

    for (u32 i = 0; i < vertex_count; ++i) {
        math::v3 n{ out.normals_xyz[i * 3], out.normals_xyz[i * 3 + 1], out.normals_xyz[i * 3 + 2] };
        n = normalize3(n);
        out.normals_xyz[i * 3 + 0] = n.x;
        out.normals_xyz[i * 3 + 1] = n.y;
        out.normals_xyz[i * 3 + 2] = n.z;

        math::v3 t{ out.tangents_xyz[i * 3], out.tangents_xyz[i * 3 + 1], out.tangents_xyz[i * 3 + 2] };
        // Gram-Schmidt against normal.
        const f32 ndt = dot3(n, t);
        t = math::v3{ t.x - n.x * ndt, t.y - n.y * ndt, t.z - n.z * ndt };
        t = normalize3(t);
        out.tangents_xyz[i * 3 + 0] = t.x;
        out.tangents_xyz[i * 3 + 1] = t.y;
        out.tangents_xyz[i * 3 + 2] = t.z;
    }

    soft_deform_pack(out);
    return soft_deform_error::ok;
}

#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
soft_deform_error soft_deform_capture_cloth(
    soft_id id,
    const u32* triangles, u32 triangle_count,
    const f32* uvs_or_null,
    soft_deform_frame& out)
{
    out = soft_deform_frame{};
    u32 n = 0;
    if (soft_copy_positions(id, nullptr, 0, &n) != soft_result::ok || n == 0)
        return soft_deform_error::invalid_argument;
    std::vector<f32> xyz(n * 3u);
    if (soft_copy_positions(id, xyz.data(), n, &n) != soft_result::ok)
        return soft_deform_error::invalid_argument;

    soft_state st{};
    if (soft_get_state(id, st) != soft_result::ok)
        return soft_deform_error::invalid_argument;

    const soft_deform_error rc = soft_deform_build(
        xyz.data(), n, triangles, triangle_count, uvs_or_null, out);
    if (rc != soft_deform_error::ok) return rc;
    out.soft_id = id.value;
    out.step = st.completed_step;
    out.reset_epoch = st.reset_epoch;
    return soft_deform_error::ok;
}
#endif

soft_deform_error soft_deform_expand_from_sim(
    const f32* sim_positions_xyz, u32 sim_vertex_count,
    const u32* display_to_sim, u32 display_vertex_count,
    const u32* display_triangles, u32 triangle_count,
    const f32* display_uvs,
    soft_deform_frame& out)
{
    if (!sim_positions_xyz || !display_to_sim || !display_triangles || !display_uvs)
        return soft_deform_error::invalid_argument;
    if (sim_vertex_count == 0 || display_vertex_count == 0 || triangle_count == 0)
        return soft_deform_error::invalid_argument;

    std::vector<f32> display_pos(display_vertex_count * 3u);
    for (u32 i = 0; i < display_vertex_count; ++i) {
        const u32 s = display_to_sim[i];
        if (s >= sim_vertex_count) return soft_deform_error::invalid_argument;
        display_pos[i * 3 + 0] = sim_positions_xyz[s * 3 + 0];
        display_pos[i * 3 + 1] = sim_positions_xyz[s * 3 + 1];
        display_pos[i * 3 + 2] = sim_positions_xyz[s * 3 + 2];
    }
    return soft_deform_build(display_pos.data(), display_vertex_count,
                             display_triangles, triangle_count, display_uvs, out);
}

soft_deform_error soft_deform_encode_replay(const soft_deform_frame& frame,
                                           std::vector<u8>& out_bytes)
{
    if (frame.vertex_count == 0 || frame.packed.size() != frame.vertex_count)
        return soft_deform_error::invalid_argument;
    if (frame.triangles.size() != frame.triangle_count * 3u)
        return soft_deform_error::invalid_argument;

    constexpr u32 k_header = 56; // magic4 ver4 soft8 step8 vc4 tc4 aabb24
    const u32 vert_bytes = frame.vertex_count * 32u;
    const u32 idx_bytes = frame.triangle_count * 3u * 4u;
    out_bytes.resize(k_header + vert_bytes + idx_bytes);
    u8* p = out_bytes.data();
    auto wr_u32 = [&](u32 v) { std::memcpy(p, &v, 4); p += 4; };
    auto wr_u64 = [&](u64 v) { std::memcpy(p, &v, 8); p += 8; };
    auto wr_f32 = [&](f32 v) { std::memcpy(p, &v, 4); p += 4; };

    wr_u32(k_magic);
    wr_u32(k_version);
    wr_u64(frame.soft_id);
    wr_u64(frame.step);
    wr_u32(frame.vertex_count);
    wr_u32(frame.triangle_count);
    wr_f32(frame.aabb_min_m.x); wr_f32(frame.aabb_min_m.y); wr_f32(frame.aabb_min_m.z);
    wr_f32(frame.aabb_max_m.x); wr_f32(frame.aabb_max_m.y); wr_f32(frame.aabb_max_m.z);
    std::memcpy(p, frame.packed.data(), vert_bytes);
    p += vert_bytes;
    std::memcpy(p, frame.triangles.data(), idx_bytes);
    return soft_deform_error::ok;
}

soft_deform_error soft_deform_decode_replay(const u8* bytes, u32 size,
                                           soft_deform_frame& out)
{
    out = soft_deform_frame{};
    constexpr u32 k_header = 56;
    if (!bytes || size < k_header) return soft_deform_error::truncated;

    const u8* p = bytes;
    auto rd_u32 = [&]() { u32 v; std::memcpy(&v, p, 4); p += 4; return v; };
    auto rd_u64 = [&]() { u64 v; std::memcpy(&v, p, 8); p += 8; return v; };
    auto rd_f32 = [&]() { f32 v; std::memcpy(&v, p, 4); p += 4; return v; };

    if (rd_u32() != k_magic) return soft_deform_error::bad_magic;
    if (rd_u32() != k_version) return soft_deform_error::bad_magic;
    out.soft_id = rd_u64();
    out.step = rd_u64();
    out.vertex_count = rd_u32();
    out.triangle_count = rd_u32();
    out.aabb_min_m = math::v3{ rd_f32(), rd_f32(), rd_f32() };
    out.aabb_max_m = math::v3{ rd_f32(), rd_f32(), rd_f32() };

    const u32 vert_bytes = out.vertex_count * 32u;
    const u32 idx_bytes = out.triangle_count * 3u * 4u;
    if (size < k_header + vert_bytes + idx_bytes) return soft_deform_error::truncated;

    out.packed.resize(out.vertex_count);
    std::memcpy(out.packed.data(), p, vert_bytes);
    p += vert_bytes;
    out.triangles.resize(out.triangle_count * 3u);
    std::memcpy(out.triangles.data(), p, idx_bytes);

    return soft_deform_unpack(out);
}

} // namespace prism::simulation
