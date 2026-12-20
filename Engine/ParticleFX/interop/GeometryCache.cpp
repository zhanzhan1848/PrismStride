// GeometryCache.cpp — see GeometryCache.h.

#include "GeometryCache.h"

#ifndef DISABLE_PARTICLE_FX

#include "ParticleFX/interop/CacheFileIO.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>

namespace prism::pfx::interop {

namespace {

bool checked_product(size_t a, size_t b, size_t& result) {
    if (b != 0 && a > std::numeric_limits<size_t>::max() / b) return false;
    result = a * b;
    return true;
}

bool finite_positions(const f32* xyz, size_t count) {
    if (!xyz) return false;
    for (size_t i = 0; i < count; ++i)
        if (!std::isfinite(xyz[i])) return false;
    return true;
}

} // namespace

bool geometry_cache::load(const char* path, std::string& err) {
    return load(path, err, {});
}

bool geometry_cache::load(const char* path, std::string& err, const geometry_cache_limits& limits) {
    if (!path || !path[0]) { err = "empty pcache path"; return false; }
    FILE* f = cache_file::open(path, false);
    if (!f) { err = std::string("cannot open '") + path + "'"; return false; }

    char magic[4] = {};
    u32 frame_count = 0, point_count = 0;
    bool ok = std::fread(magic, 1, 4, f) == 4 && std::memcmp(magic, "PCH1", 4) == 0 &&
              std::fread(&frame_count, sizeof(u32), 1, f) == 1 &&
              std::fread(&point_count, sizeof(u32), 1, f) == 1;
    if (!ok || frame_count == 0 || point_count == 0 ||
        point_count > (u32)std::numeric_limits<s32>::max()) {
        std::fclose(f); err = "bad/truncated pcache header"; return false;
    }

    if (frame_count > limits.max_frames || point_count > limits.max_points) {
        std::fclose(f);
        err = "pcache exceeds playback capacity (" + std::to_string(limits.max_frames) +
              " frames, " + std::to_string(limits.max_points) + " points per frame)";
        return false;
    }
    size_t point_values = 0, value_count = 0, frame_bytes = 0, data_bytes = 0;
    if (!checked_product((size_t)point_count, 3, point_values) ||
        !checked_product((size_t)frame_count, point_values, value_count) ||
        !checked_product((size_t)frame_count, sizeof(u32), frame_bytes) ||
        !checked_product(value_count, sizeof(f32), data_bytes)) {
        std::fclose(f); err = "pcache dimensions overflow"; return false;
    }
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f); err = "cannot determine pcache size"; return false;
    }
    const long file_size = std::ftell(f);
    if (frame_bytes > std::numeric_limits<size_t>::max() - 12 ||
        data_bytes > std::numeric_limits<size_t>::max() - 12 - frame_bytes) {
        std::fclose(f); err = "pcache size overflows"; return false;
    }
    const size_t expected_size = 12 + frame_bytes + data_bytes;
    if (expected_size > limits.max_bytes) {
        std::fclose(f); err = "pcache exceeds the byte limit for playback"; return false;
    }
    if (file_size < 0 || (uint64_t)file_size != (uint64_t)expected_size ||
        std::fseek(f, 12, SEEK_SET) != 0) {
        std::fclose(f); err = "pcache size does not match its header"; return false;
    }
    std::vector<u32> frame_ids(frame_count);
    std::vector<f32> data(value_count);
    if (std::fread(frame_ids.data(), sizeof(u32), frame_count, f) != frame_count) {
        std::fclose(f); err = "truncated pcache frame table"; return false;
    }
    for (size_t i = 1; i < frame_ids.size(); ++i) {
        if (frame_ids[i] <= frame_ids[i - 1]) {
            std::fclose(f); err = "pcache frame IDs are not strictly increasing"; return false;
        }
    }
    if (std::fread(data.data(), sizeof(f32), value_count, f) != value_count) {
        std::fclose(f); err = "truncated pcache data"; return false;
    }
    if (std::fgetc(f) != EOF) {
        std::fclose(f); err = "pcache has trailing bytes"; return false;
    }
    std::fclose(f);
    for (f32 value : data) {
        if (!std::isfinite(value)) { err = "pcache contains non-finite position"; return false; }
    }

    _frame_ids.swap(frame_ids);
    _data.swap(data);
    _point_count = point_count;
    err.clear();
    return true;
}

bool geometry_cache::save(const char* path, std::string& err) const {
    if (!path || !path[0]) { err = "empty pcache path"; return false; }
    if (_frame_ids.empty() || _point_count == 0) { err = "no frames to save"; return false; }
    for (f32 value : _data) {
        if (!std::isfinite(value)) { err = "pcache contains non-finite position"; return false; }
    }

    const std::string temporary = cache_file::temporary_path(path);
    FILE* f = cache_file::open(temporary.c_str(), true);
    if (!f) { err = std::string("cannot write '") + temporary + "'"; return false; }
    const u32 frame_count = (u32)_frame_ids.size();
    bool ok = std::fwrite("PCH1", 1, 4, f) == 4 &&
              std::fwrite(&frame_count, sizeof(u32), 1, f) == 1 &&
              std::fwrite(&_point_count, sizeof(u32), 1, f) == 1 &&
              std::fwrite(_frame_ids.data(), sizeof(u32), frame_count, f) == frame_count &&
              std::fwrite(_data.data(), sizeof(f32), _data.size(), f) == _data.size();
    if (std::fflush(f) != 0) ok = false;
    if (std::fclose(f) != 0) ok = false;
    if (!ok) {
        cache_file::remove_incomplete(temporary); err = "failed writing pcache temporary file"; return false;
    }
    if (!cache_file::replace_file(temporary, path)) {
        cache_file::remove_incomplete(temporary); err = "failed replacing pcache output"; return false;
    }
    err.clear();
    return true;
}

u32 geometry_cache::add_frame(const f32* xyz, u32 count) {
    if (!_frame_ids.empty() && _frame_ids.back() == std::numeric_limits<u32>::max()) return u32_invalid_id;
    const u32 frame_id = _frame_ids.empty() ? 0u : _frame_ids.back() + 1u;
    return add_frame_at(frame_id, xyz, count) == u32_invalid_id ? u32_invalid_id
                                                                 : (u32)_frame_ids.size() - 1;
}

u32 geometry_cache::add_frame_at(u32 frame_id, const f32* xyz, u32 count) {
    if (!xyz || count == 0 || (!_frame_ids.empty() && count != _point_count) ||
        (!_frame_ids.empty() && frame_id <= _frame_ids.back()) ||
        (!_frame_ids.empty() && _frame_ids.back() == std::numeric_limits<u32>::max()) ||
        !finite_positions(xyz, (size_t)count * 3)) return u32_invalid_id;
    _frame_ids.push_back(frame_id);
    _data.insert(_data.end(), xyz, xyz + (size_t)count * 3);
    _point_count = count;
    return (u32)_frame_ids.size() - 1;
}

bool geometry_cache::frame_id_at(u32 ordinal, u32& frame_id) const {
    if (ordinal >= _frame_ids.size()) return false;
    frame_id = _frame_ids[ordinal];
    return true;
}

bool geometry_cache::sample_frame(u32 frame_id, math::v3* out_points, u32 cap, std::string& err) const {
    size_t ordinal = 0;
    while (ordinal < _frame_ids.size() && _frame_ids[ordinal] < frame_id) ++ordinal;
    if (ordinal == _frame_ids.size() || _frame_ids[ordinal] != frame_id) {
        err = "pcache frame ID is missing";
        return false;
    }
    if (!out_points || cap < _point_count) { err = "pcache output capacity is too small"; return false; }
    const f32* src = _data.data() + ordinal * _point_count * 3;
    for (u32 i = 0; i < _point_count; ++i)
        out_points[i] = math::v3{ src[i * 3], src[i * 3 + 1], src[i * 3 + 2] };
    err.clear();
    return true;
}

s32 geometry_cache::sample(f32 time, f32 fps, bool loop, math::v3* out_points, u32 cap) const {
    if (_frame_ids.empty() || !std::isfinite(time) || !std::isfinite(fps) || fps <= 0.f) return 0;
    const double frame_f = (double)time * fps;
    if (!std::isfinite(frame_f)) return 0;
    const s64 count = (s64)_frame_ids.size();
    s64 idx = 0;
    if (loop) {
        const double wrapped = std::fmod(std::floor(frame_f), (double)count);
        idx = (s64)(wrapped < 0.0 ? wrapped + count : wrapped);
    } else if (frame_f >= (double)(count - 1)) idx = count - 1;
    else if (frame_f > 0.0) idx = (s64)std::floor(frame_f);
    if (!out_points || cap < _point_count) return -(s32)_point_count;
    const f32* src = _data.data() + (size_t)idx * _point_count * 3;
    for (u32 i = 0; i < _point_count; ++i)
        out_points[i] = math::v3{ src[i * 3], src[i * 3 + 1], src[i * 3 + 2] };
    return (s32)_point_count;
}

} // namespace prism::pfx::interop

#endif // !DISABLE_PARTICLE_FX
