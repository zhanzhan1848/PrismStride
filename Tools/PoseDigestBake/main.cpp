#include "Animation/AnimationAssets.h"
#include "Animation/PoseDigests.h"
#include "Common/CoreLogStream.h"
#include "Content/CookedMeshAdapter.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"

#include <bit>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <span>
#include <string>
#include <vector>

namespace {
namespace fs = std::filesystem;
namespace rhi = prism::graphics::rhi;
namespace anim = prism::animation;

bool read_file(const fs::path& path, std::vector<u8>& bytes) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamoff size = input.tellg();
    if (size <= 0 || size > UINT32_MAX) return false;
    bytes.resize(static_cast<size_t>(size));
    return bool(input.seekg(0).read(reinterpret_cast<char*>(bytes.data()), size));
}

// The content loader validates the whole container, including all lower LODs
// and optional sections. Copy only the base mesh streams used by the BLAS.
bool read_bind_mesh(const fs::path& path, rhi::RHIMeshAsset& mesh, std::string& error) {
    std::vector<u8> data;
    {
        std::vector<u8> source;
        if (!read_file(path, source)) {
            error = "cannot read cooked mesh";
            return false;
        }
        if (!prism::content::normalize_cooked_mesh_scene(source.data(), source.size(), data, &error))
            return false;
    }

    // Same wire layout as ContentToEngine::create_rhi_single_submesh.
    // Variable length names mean even the first stream can be unaligned.
    std::span<const u8> bytes(data);
    const auto consume = [&](size_t count, void* out = nullptr) {
        if (count > bytes.size()) return false;
        if (out && count) std::memcpy(out, bytes.data(), count);
        bytes = bytes.subspan(count);
        return true;
    };
    const auto word = [&](u32& v) { return consume(sizeof(v), &v); };
    u32 lodCount{}, meshCount{}, nameBytes{}, stride{};
    error = "expected one triangle mesh at LOD 0";
    if (!word(lodCount) || !lodCount || !consume(sizeof(float)) || !word(meshCount) ||
        meshCount != 1 || !consume(sizeof(u32)) || !word(nameBytes) || !consume(nameBytes) ||
        !word(mesh.lod_id) || (mesh.lod_id != 0 && mesh.lod_id != UINT32_MAX) ||
        !consume(sizeof(u32)) || !word(stride) || !consume(sizeof(u32)) ||
        !word(mesh.num_vertices) || !word(mesh.index_size) || !word(mesh.num_indices) ||
        !consume(sizeof(float)) || mesh.num_indices % 3 != 0) return false;

    const auto stream = [&](auto& buffer, size_t count) {
        if (count > bytes.size()) return false;
        buffer.resize(count);
        return consume(count, buffer.data());
    };
    if (!stream(mesh.position_buffer, size_t(mesh.num_vertices) * 3 * sizeof(float)) ||
        !stream(mesh.element_buffer, size_t(mesh.num_vertices) * stride) ||
        !stream(mesh.index_buffer, size_t(mesh.num_indices) * mesh.index_size)) return false;
    for (size_t i = 0; i < mesh.index_buffer.size(); i += mesh.index_size) {
        u32 index{};
        std::memcpy(&index, mesh.index_buffer.data() + i, mesh.index_size);
        if (index >= mesh.num_vertices) {
            error = "vertex index out of bounds";
            return false;
        }
    }
    return true;
}

bool publish(const fs::path& target, std::span<const u8> bytes) {
    auto temp = target;
    temp += ".tmp";
    // Exclusive create protects concurrent bakes and pre-existing files.
#ifdef _WIN32
    auto* file = _wfopen(temp.c_str(), L"wbx");
#else
    auto* file = std::fopen(temp.c_str(), "wbx");
#endif
    if (!file) return false;
    const bool complete = std::fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size();
    std::error_code ec;
    if (std::fclose(file) == 0 && complete) {
        fs::rename(temp, target, ec);
        if (!ec) return true;
    }
    fs::remove(temp, ec);
    return false;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        PRIMAL_LOG_STREAM(Error, "Asset") << "Usage: PoseDigestBake avatar.mesh avatar.skel avatar.anims";
        return 2;
    }
    const auto fail = [](const char* path, const std::string& reason) {
        PRIMAL_LOG_STREAM(Error, "Asset") << "PoseDigestBake " << path << " " << reason;
        return 1;
    };

    fs::path target(argv[2]);
    target += ".poses";
    for (int i = 1; i < argc; ++i) {
        std::error_code ec;
        if (fs::equivalent(target, argv[i], ec))
            return fail(argv[i], "output would overwrite an input");
    }

    rhi::RHIMeshAsset mesh{};
    std::string error;
    if (!read_bind_mesh(argv[1], mesh, error)) return fail(argv[1], error);
    std::vector<float> positions(size_t(mesh.num_vertices) * 3);
    std::memcpy(positions.data(), mesh.position_buffer.data(), mesh.position_buffer.size());
    for (float v : positions)
        if ((std::bit_cast<u32>(v) & 0x7f800000u) == 0x7f800000u)
            return fail(argv[1], "non-finite vertex position");

    std::vector<u8> skeletonBytes, clipBytes;
    anim::skeleton_data skeleton{};
    std::vector<anim::clip_data> clips;
    anim::parse_error parse{};
    if (!read_file(argv[2], skeletonBytes)) return fail(argv[2], "cannot read skeleton");
    if (!anim::parse_skeleton(skeletonBytes.data(), skeletonBytes.size(), skeleton, parse))
        return fail(argv[2], parse.message);
    if (skeleton.skin.size() != mesh.num_vertices || skeleton.joints.empty())
        return fail(argv[2], "missing joints or skin does not match LOD 0");
    if (!read_file(argv[3], clipBytes)) return fail(argv[3], "cannot read animations");
    if (!anim::parse_animations(clipBytes.data(), clipBytes.size(), clips, parse))
        return fail(argv[3], parse.message);
    for (const auto& clip : clips)
        for (const auto& track : clip.tracks)
            if (track.joint >= skeleton.joints.size() || track.times.empty())
                return fail(argv[3], "empty track or invalid skeleton reference");

    std::vector<u8> output;
    if (!anim::bake_pose_digests(skeleton, clips, positions, rhi::ComputeGeometryDigest(mesh),
                                 skeletonBytes, output) || output.empty())
        return fail(argv[3], "pose digest bake failed");

    if (!publish(target, output)) return fail(argv[2], "cannot publish .poses sidecar");
    PRIMAL_LOG_STREAM(Info, "Asset") << "PoseDigestBake " << target.string()
        << " vertices=" << mesh.num_vertices << " clips=" << clips.size() << " bytes=" << output.size();
    return 0;
}
