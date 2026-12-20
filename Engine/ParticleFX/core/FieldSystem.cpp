// FieldSystem.cpp — 见 FieldSystem.h。

#include "FieldSystem.h"
#include "Common/CoreLogStream.h"

#ifndef DISABLE_PARTICLE_FX

#include "ParticleFX/interop/CacheFileIO.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>

namespace {

inline f32 lerp_m(f32 a, f32 b, f32 t) { return a + (b - a) * t; }

} // namespace

#include <cstring>

namespace prism::pfx {

volume_grid::~volume_grid() { shutdown(); }

bool volume_grid::init_scalar(u32 nx, u32 ny, u32 nz, math::v3 origin, f32 cell, f32 fill) {
    if (nx == 0 || ny == 0 || nz == 0 || !std::isfinite(cell) || cell <= 0.f ||
        !std::isfinite(origin.x) || !std::isfinite(origin.y) || !std::isfinite(origin.z) ||
        !std::isfinite(fill)) return false;
    const size_t max_size = std::vector<f32>().max_size();
    if ((size_t)nx > max_size / ny || (size_t)nx * ny > max_size / nz) return false;
    std::vector<f32> data((size_t)nx * ny * nz, fill);
    _kind = kind::scalar;
    _dims[0] = nx;
    _dims[1] = ny;
    _dims[2] = nz;
    _origin = origin;
    _cell = cell;
    _data.swap(data);
    return true;
}

bool volume_grid::init_vector(u32 nx, u32 ny, u32 nz, math::v3 origin, f32 cell, math::v3 fill) {
    if (!std::isfinite(fill.x) || !std::isfinite(fill.y) || !std::isfinite(fill.z)) return false;
    const size_t max_size = std::vector<f32>().max_size();
    if (nx == 0 || ny == 0 || nz == 0 || (size_t)nx > max_size / ny ||
        (size_t)nx * ny > (max_size / 3) / nz) return false;
    if (!init_scalar(nx, ny, nz, origin, cell, 0.f)) return false;
    _kind = kind::vector3;
    const size_t voxel_count = (size_t)nx * ny * nz;
    std::vector<f32> data(voxel_count * 3, 0.f);
    for (size_t i = 0; i < voxel_count; ++i) {
        data[i * 3] = fill.x;
        data[i * 3 + 1] = fill.y;
        data[i * 3 + 2] = fill.z;
    }
    _data.swap(data);
    return true;
}

void volume_grid::shutdown() {
    _data.clear();
    _dims[0] = _dims[1] = _dims[2] = 0;
    _cell = 1.f;
}

void volume_grid::world_to_grid(math::v3 world, f32& gx, f32& gy, f32& gz) const {
    gx = (world.x - _origin.x) / _cell;
    gy = (world.y - _origin.y) / _cell;
    gz = (world.z - _origin.z) / _cell;
}

f32 volume_grid::sample_scalar(math::v3 world) const {
    f32 gx, gy, gz;
    world_to_grid(world, gx, gy, gz);
    const f32 x0 = std::floor(gx), y0 = std::floor(gy), z0 = std::floor(gz);
    const f32 tx = gx - x0, ty = gy - y0, tz = gz - z0;
    const s32 ix = (s32)x0, iy = (s32)y0, iz = (s32)z0;
    const u32 nx = _dims[0], ny = _dims[1], nz = _dims[2];

    // 界外：SDF 外推值（signed 场的语义）
    if (ix < 0 || iy < 0 || iz < 0 || ix + 1 >= (s32)nx || iy + 1 >= (s32)ny || iz + 1 >= (s32)nz) {
        return _outside;
    }

    const f32 c[2][2][2] = {
        { { _data[index((u32)ix, (u32)iy, (u32)iz)],
            _data[index((u32)ix, (u32)iy, (u32)iz + 1)] },
          { _data[index((u32)ix, (u32)iy + 1, (u32)iz)],
            _data[index((u32)ix, (u32)iy + 1, (u32)iz + 1)] } },
        { { _data[index((u32)ix + 1, (u32)iy, (u32)iz)],
            _data[index((u32)ix + 1, (u32)iy, (u32)iz + 1)] },
          { _data[index((u32)ix + 1, (u32)iy + 1, (u32)iz)],
            _data[index((u32)ix + 1, (u32)iy + 1, (u32)iz + 1)] } },
    };
    const f32 c00 = lerp_m(c[0][0][0], c[1][0][0], tx);
    const f32 c01 = lerp_m(c[0][0][1], c[1][0][1], tx);
    const f32 c10 = lerp_m(c[0][1][0], c[1][1][0], tx);
    const f32 c11 = lerp_m(c[0][1][1], c[1][1][1], tx);
    const f32 c0 = lerp_m(c00, c10, ty);
    const f32 c1 = lerp_m(c01, c11, ty);
    return lerp_m(c0, c1, tz);
}

math::v3 volume_grid::sample_vector(math::v3 world) const {
    if (_kind != kind::vector3) return math::v3{ 0.f, 0.f, 0.f };
    // 标量路径的三通道版（同一插值权重）
    f32 gx, gy, gz;
    world_to_grid(world, gx, gy, gz);
    const f32 x0 = std::floor(gx), y0 = std::floor(gy), z0 = std::floor(gz);
    const s32 ix = (s32)x0, iy = (s32)y0, iz = (s32)z0;
    const u32 nx = _dims[0], ny = _dims[1], nz = _dims[2];
    if (ix < 0 || iy < 0 || iz < 0 || ix + 1 >= (s32)nx || iy + 1 >= (s32)ny || iz + 1 >= (s32)nz) {
        return math::v3{ 0.f, 0.f, 0.f };
    }

    const f32 tx = gx - x0, ty = gy - y0, tz = gz - z0;
    math::v3 out{ 0.f, 0.f, 0.f };
    const u32 stride_z = _dims[0], stride_y = _dims[0] * _dims[1];
    f32 w[2][2][2];
    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c)
                w[a][b][c] = (a ? tx : 1.f - tx) * (b ? ty : 1.f - ty) * (c ? tz : 1.f - tz);

    for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b)
            for (int c = 0; c < 2; ++c) {
                const size_t base = ((size_t)(iz + c) * stride_y + (size_t)(iy + b) * stride_z + (size_t)(ix + a)) * 3;
                const f32 wt = w[a][b][c];
                out.x += _data[base] * wt;
                out.y += _data[base + 1] * wt;
                out.z += _data[base + 2] * wt;
            }
    return out;
}

bool volume_grid::voxel(u32 x, u32 y, u32 z, math::v3& value) const {
    if (!is_initialized() || x >= _dims[0] || y >= _dims[1] || z >= _dims[2]) return false;
    const size_t voxel_index = index(x, y, z);
    if (_kind == kind::scalar) {
        value = math::v3{ _data[voxel_index], 0.f, 0.f };
    } else {
        const size_t base = voxel_index * 3;
        value = math::v3{ _data[base], _data[base + 1], _data[base + 2] };
    }
    return true;
}

math::v3 volume_grid::sample_gradient(math::v3 world) const {
    const f32 e = _cell;
    const f32 px = sample_scalar(world + math::v3{ e, 0.f, 0.f });
    const f32 mx = sample_scalar(world - math::v3{ e, 0.f, 0.f });
    const f32 py = sample_scalar(world + math::v3{ 0.f, e, 0.f });
    const f32 my = sample_scalar(world - math::v3{ 0.f, e, 0.f });
    const f32 pz = sample_scalar(world + math::v3{ 0.f, 0.f, e });
    const f32 mz = sample_scalar(world - math::v3{ 0.f, 0.f, e });
    return math::v3{ (px - mx) / (2.f * e), (py - my) / (2.f * e), (pz - mz) / (2.f * e) };
}

void volume_grid::set_scalar(u32 ix, u32 iy, u32 iz, f32 v) {
    if (ix >= _dims[0] || iy >= _dims[1] || iz >= _dims[2]) return;
    _data[index(ix, iy, iz)] = v;
}

void volume_grid::set_vector(u32 ix, u32 iy, u32 iz, math::v3 v) {
    if (ix >= _dims[0] || iy >= _dims[1] || iz >= _dims[2]) return;
    const size_t base = index(ix, iy, iz) * 3;
    _data[base] = v.x;
    _data[base + 1] = v.y;
    _data[base + 2] = v.z;
}

// ---- .pgrid ------------------------------------------------------------------
// 布局（小端）："PGRD" | u32 version(1) | u32 kind | u32 nx,ny,nz | f32 ox,oy,oz
//             | f32 cell | f32 outside | f32 data[...]

bool volume_grid::write_pgrid(const char* path, std::string& err) const {
    if (!path || !path[0] || !is_initialized()) {
        err = "grid not initialized";
        return false;
    }
    for (f32 value : _data) {
        if (!std::isfinite(value)) { err = "pgrid contains non-finite value"; return false; }
    }
    const std::string temporary = cache_file::temporary_path(path);
    FILE* f = cache_file::open(temporary.c_str(), true);
    if (!f) {
        err = std::string("cannot write '") + temporary + "'";
        return false;
    }
    u32 header[5] = { 0x44524750u,   // "PGRD" 小端
                      1u, (u32)_kind, _dims[0], _dims[1] };
    bool ok = std::fwrite(header, sizeof(u32), 5, f) == 5;
    u32 nz = _dims[2];
    ok = std::fwrite(&nz, sizeof(u32), 1, f) == 1 && ok;
    f32 origin[3] = { _origin.x, _origin.y, _origin.z };
    ok = std::fwrite(origin, sizeof(f32), 3, f) == 3 && ok;
    ok = std::fwrite(&_cell, sizeof(f32), 1, f) == 1 && ok;
    ok = std::fwrite(&_outside, sizeof(f32), 1, f) == 1 && ok;
    ok = std::fwrite(_data.data(), sizeof(f32), _data.size(), f) == _data.size() && ok;
    if (std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        cache_file::remove_incomplete(temporary); err = "failed writing pgrid temporary file"; return false;
    }
    if (!cache_file::replace_file(temporary, path)) {
        cache_file::remove_incomplete(temporary); err = "failed replacing pgrid output"; return false;
    }
    err.clear();
    return true;
}

bool volume_grid::read_pgrid(const char* path, std::string& err) {
    if (!path || !path[0]) { err = "empty pgrid path"; return false; }
    FILE* f = cache_file::open(path, false);
    if (!f) {
        err = std::string("cannot open '") + path + "'";
        return false;
    }
    u32 header[5] = {};
    if (std::fread(header, sizeof(u32), 5, f) != 5 || header[0] != 0x44524750u) {
        std::fclose(f);
        err = "bad pgrid magic";
        return false;
    }
    if (header[1] != 1u) {
        std::fclose(f);
        err = "unsupported pgrid version";
        return false;
    }
    const u32 file_kind = header[2];
    const u32 nx = header[3];
    const u32 ny = header[4];
    u32 nz = 0;
    if (std::fread(&nz, sizeof(u32), 1, f) != 1) {
        std::fclose(f);
        err = "truncated pgrid header";
        return false;
    }
    f32 origin[3], cell, outside;
    if (std::fread(origin, sizeof(f32), 3, f) != 3 || std::fread(&cell, sizeof(f32), 1, f) != 1 ||
        std::fread(&outside, sizeof(f32), 1, f) != 1) {
        std::fclose(f);
        err = "truncated pgrid header";
        return false;
    }

    const bool is_scalar = file_kind == (u32)kind::scalar;
    const bool is_vector = file_kind == (u32)kind::vector3;
    if (!is_scalar && !is_vector) { std::fclose(f); err = "unsupported pgrid kind"; return false; }
    if (nx == 0 || ny == 0 || nz == 0 || !std::isfinite(cell) || cell <= 0.f ||
        !std::isfinite(outside) || !std::isfinite(origin[0]) || !std::isfinite(origin[1]) ||
        !std::isfinite(origin[2])) {
        std::fclose(f); err = "invalid pgrid dimensions or metadata"; return false;
    }
    size_t voxel_count = nx;
    if (voxel_count > std::numeric_limits<size_t>::max() / ny) {
        std::fclose(f); err = "pgrid dimensions overflow"; return false;
    }
    voxel_count *= ny;
    if (voxel_count > std::numeric_limits<size_t>::max() / nz) {
        std::fclose(f); err = "pgrid dimensions overflow"; return false;
    }
    voxel_count *= nz;
    const size_t channel_count = is_vector ? 3 : 1;
    if (voxel_count > std::vector<f32>().max_size() / channel_count) {
        std::fclose(f); err = "pgrid dimensions exceed supported size"; return false;
    }
    const size_t value_count = voxel_count * channel_count;
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f); err = "cannot determine pgrid size"; return false;
    }
    const long file_size = std::ftell(f);
    const size_t expected_size = 44 + value_count * sizeof(f32);
    if (file_size < 0 || (uint64_t)file_size != (uint64_t)expected_size ||
        std::fseek(f, 0, SEEK_SET) != 0) {
        std::fclose(f); err = "pgrid size does not match its header"; return false;
    }
    // Header was read already. Return to the payload after the 40-byte header.
    if (std::fseek(f, 44, SEEK_SET) != 0) {
        std::fclose(f); err = "cannot seek to pgrid payload"; return false;
    }
    std::vector<f32> data(value_count);
    if (std::fread(data.data(), sizeof(f32), value_count, f) != value_count) {
        std::fclose(f); err = "truncated pgrid data"; return false;
    }
    std::fclose(f);
    for (f32 value : data) {
        if (!std::isfinite(value)) { err = "pgrid contains non-finite value"; return false; }
    }
    _kind = is_scalar ? kind::scalar : kind::vector3;
    _dims[0] = nx; _dims[1] = ny; _dims[2] = nz;
    _origin = math::v3{ origin[0], origin[1], origin[2] };
    _cell = cell; _outside = outside;
    _data.swap(data);
    err.clear();
    return true;
}

} // namespace prism::pfx

#endif // !DISABLE_PARTICLE_FX
