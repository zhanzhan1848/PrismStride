#pragma once

// Local derived data for material-free static meshes built for Play.
// Jolt's native tree contains unchecked offsets. Only read this process owner's
// explicit cache directory, never a project, package or scene-provided path.
#include "SimulationAPI.h"
#include <Jolt/Jolt.h>
#include <Jolt/Core/HashCombine.h>
#include <Jolt/Core/StreamWrapper.h>
#include <Jolt/Physics/Collision/Shape/MeshShape.h>
#include <bit>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace prism::simulation::play_mesh_cache {
namespace fs = std::filesystem;
using JPH::uint64; // JPH_VERSION_ID uses the unqualified Jolt type.

#if defined(JPH_PLATFORM_MACOS) && defined(JPH_CPU_ARM)
constexpr auto platform = "macOS-arm64";
#elif defined(JPH_PLATFORM_MACOS) && defined(JPH_CPU_X86)
constexpr auto platform = "macOS-x64";
#elif defined(JPH_PLATFORM_WINDOWS) && defined(JPH_CPU_X86)
constexpr auto platform = "Windows-x64";
#else
constexpr auto platform = "";
#endif

// Increment the format when the collision selection/units/packing change.
// The source digest covers the ordered geometry and world transforms in metres.
struct header {
    char magic[8] = {'P','L','A','Y','M','S','H','1'};
    u64 jolt = JPH_VERSION_ID;
    u64 target = JPH::HashString(platform);
    u64 source{};
    u64 payload{};
};
static_assert(sizeof(header) == 40);
constexpr size_t max_bytes = 512ull * 1024 * 1024;

inline fs::path path_for(play_mesh_source input, bool partition)
{
    if (!input.trusted_directory || !*platform || JPH_CPU_ARCH_BITS != 64 ||
        std::endian::native != std::endian::little) return {};
    fs::path dir(input.trusted_directory);
    if (!dir.is_absolute()) return {};
    // Each independently reusable partition needs its own immutable key.
    // Version 1 represents mirrored-winding-corrected world metres, Y up.
    if (partition) return dir / "cells-v1" / (std::to_string(input.key) + ".jolt");
    const auto slot = (input.key ^ (input.key >> 32)) % 4;
    return dir / ("play-" + std::to_string(slot) + ".jolt");
}

inline JPH::ShapeRefC load(play_mesh_source input, bool partition = false)
{
    const auto path = path_for(input, partition);
    if (path.empty()) return {};
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto length = file.tellg();
    if (length < std::streamoff(sizeof(header) + 13 + 64) ||
        length > std::streamoff(sizeof(header) + max_bytes)) return {};
    file.seekg(0);
    header h, expected;
    if (!file.read(reinterpret_cast<char*>(&h), sizeof(h)) ||
        std::memcmp(h.magic, expected.magic, sizeof(h.magic)) || h.jolt != expected.jolt ||
        h.target != expected.target || h.source != input.key) return {};

    std::string data(size_t(length) - sizeof(h), '\0');
    if (!file.read(data.data(), data.size()) ||
        JPH::HashBytes(data.data(), static_cast<u32>(data.size())) != h.payload) return {};
    // Check Jolt's subtype before factory dispatch and its byte count before
    // allocation. A MeshShape stores subtype, user data, then the packed tree.
    static_assert(sizeof(JPH::EShapeSubType) == 1);
    u32 tree_bytes;
    std::memcpy(&tree_bytes, data.data() + 9, sizeof(tree_bytes));
    if (data[0] != static_cast<char>(JPH::EShapeSubType::Mesh) || tree_bytes != data.size() - 13) return {};
    std::istringstream stream(std::move(data), std::ios::binary);
    JPH::StreamInWrapper in(stream);
    auto result = JPH::Shape::sRestoreFromBinaryState(in);
    if (!result.IsValid() || stream.rdbuf()->in_avail() != 0) return {};
    return result.Get();
}

// Stream out the tree while the cold build still owns its input triangles.
// Do not allocate a second copy of the packed tree just to hash it.
struct payload_writer final : JPH::StreamOut {
    explicit payload_writer(std::ofstream& stream) : file(stream) {}
    std::ofstream& file;
    size_t remaining = max_bytes;
    u64 digest = 0xcbf29ce484222325ull;
    bool IsFailed() const override { return file.fail(); }
    void WriteBytes(const void* bytes, size_t count) override
    {
        if (count > remaining) {
            file.setstate(std::ios::failbit);
            return;
        }
        remaining -= count;
        digest = JPH::HashBytes(bytes, static_cast<u32>(count), digest);
        file.write(static_cast<const char*>(bytes), count);
    }
};

inline bool save(play_mesh_source input, const JPH::Shape& shape, bool partition = false)
{
    const auto path = path_for(input, partition);
    if (path.empty() || shape.GetSubType() != JPH::EShapeSubType::Mesh ||
        !static_cast<const JPH::MeshShape&>(shape).GetMaterialList().empty()) return false;
    std::error_code error;
    fs::create_directories(path.parent_path(), error);
    if (error) return false;
    // Physics world creation is serialized on the host. Other processes
    // publishing the same slot must not write into our temporary file.
#ifdef _WIN32
    const auto pid = _getpid();
#else
    const auto pid = getpid();
#endif
    auto temp = path;
    temp += ".tmp." + std::to_string(pid);
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    if (!file) return false;
    header h;
    file.seekp(sizeof(h));
    payload_writer out(file);
    shape.SaveBinaryState(out);
    h.source = input.key;
    h.payload = out.digest;
    file.seekp(0);
    file.write(reinterpret_cast<const char*>(&h), sizeof(h));
    file.close();
    if (file) fs::rename(temp, path, error);
    if (file && !error) return true;
    fs::remove(temp, error);
    return false;
}
} // namespace prism::simulation::play_mesh_cache
