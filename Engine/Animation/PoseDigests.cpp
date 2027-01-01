#include "PoseDigests.h"
#include "AnimationRuntime.h"
#include "Graphics/RHI/Core/CardSurfaceIdentity.h"
#include <algorithm>
#include <bit>
#include <cfenv>
#include <fstream>
#include <map>
#include <string>

namespace prism::animation {
namespace {
using graphics::rhi::card_surface_identity::Hash;

// Native format, regenerated per target. Never reuse arithmetic from a
// different skinning implementation, architecture, compiler or FP mode.
struct Header {
    u32 magic, version, vertices, joints, count, reserved;
    u64 build, geometry, skeleton, checksum;
};
static_assert(sizeof(Header) == 56);
constexpr u32 Magic = 0x31444750; // PGD1
constexpr u32 Version = 1;
constexpr size_t MaxRows = 1536;
constexpr size_t MaxBytes = 8 * 1024 * 1024;
constexpr size_t MaxJoints = 1024;
constexpr auto KeyBytes(size_t joints) { return joints * 16 * sizeof(f32); }

u64 build_tag() {
#ifdef PRIMAL_SKIN_BUILD
    constexpr char id[] = PRIMAL_SKIN_BUILD
#if defined(__aarch64__) || defined(_M_ARM64)
        "-arm64"
#elif defined(__x86_64__) || defined(_M_X64)
        "-x64"
#else
        "-other"
#endif
#ifdef __FAST_MATH__
        "-fast"
#endif
        ;
    return Hash(id, sizeof(id));
#else
    // Non-CMake builds can still run without consuming a native bake.
    return 0;
#endif
}

bool supported() {
    return std::endian::native == std::endian::little && build_tag() &&
           std::fegetround() == FE_TONEAREST;
}

bool finite(f32 x) {
    return (std::bit_cast<u32>(x) & 0x7f800000u) != 0x7f800000u;
}
} // namespace

std::shared_ptr<const PoseDigestTable> PoseDigestTable::load(const char* path,
    std::span<const u8> skeletonBytes, const skeleton_data& skeleton) {
    if (!path || !supported()) return {};
    std::ifstream file(std::string(path) + ".poses", std::ios::binary | std::ios::ate);
    if (!file) return {};
    const std::streamoff size = file.tellg();
    if (size < std::streamoff(sizeof(Header)) || size > std::streamoff(MaxBytes)) return {};
    std::vector<u8> data(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(data.data()), size)) return {};
    return decode(data, skeletonBytes, skeleton);
}

std::shared_ptr<const PoseDigestTable> PoseDigestTable::decode(std::span<const u8> file,
    std::span<const u8> skeletonBytes, const skeleton_data& skeleton) {
    if (!supported() || file.size() < sizeof(Header) || file.size() > MaxBytes || skeletonBytes.empty())
        return {};
    Header h;
    std::memcpy(&h, file.data(), sizeof(h));
    if (h.magic != Magic || h.version != Version || h.build != build_tag() || h.reserved ||
        !h.vertices || h.vertices != skeleton.vertex_count || h.vertices != skeleton.skin.size() ||
        !h.joints || h.joints > MaxJoints || h.joints != skeleton.joints.size() ||
        !h.count || h.count > MaxRows || !h.geometry) return {};
    const size_t key = KeyBytes(h.joints), stride = key + sizeof(u64);
    const auto rows = file.subspan(sizeof(h));
    if (rows.size() != h.count * stride ||
        Hash(rows.data(), rows.size(), Hash(&h, offsetof(Header, checksum))) != h.checksum ||
        Hash(skeletonBytes.data(), skeletonBytes.size()) != h.skeleton) return {};
    for (size_t i = 1; i < h.count; ++i)
        if (std::memcmp(rows.data() + (i-1)*stride, rows.data() + i*stride, key) >= 0) return {};
    auto result = std::make_shared<PoseDigestTable>();
    result->geometry_ = h.geometry;
    result->keyBytes_ = static_cast<u32>(key);
    result->count_ = h.count;
    result->rows_.assign(rows.begin(), rows.end());
    return result;
}

bool bake_pose_digests(const skeleton_data& sk, std::span<const clip_data> clips,
    std::span<const float> positions, u64 geometry, std::span<const u8> skBytes,
    std::vector<u8>& output) {
    output.clear();
    if (!supported() || !geometry || skBytes.empty() || clips.empty() || sk.joints.empty() ||
        sk.joints.size() > MaxJoints || !sk.vertex_count || sk.skin.size() != sk.vertex_count ||
        positions.size() != 3ull * sk.vertex_count) return false;

    const size_t key = KeyBytes(sk.joints.size()), stride = key + sizeof(u64);
    const size_t limit = std::min(MaxRows, (MaxBytes - sizeof(Header)) / stride);
    const auto less = [key](const auto& a, const auto& b) {
        return std::memcmp(a.data(), b.data(), key) < 0;
    };
    std::map<std::vector<f32>, u64, decltype(less)> entries(less);
    std::vector<f32> matrices(key / sizeof(f32));
    constexpr u32 Block = 8192;
    std::vector<f32> scratch(Block * 3);
    const auto sample = [&](const clip_data& clip, f32 time) {
        evaluate_skinning_matrices(sk, clip, wrap_time(clip, time), matrices.data());
        if (!std::all_of(matrices.begin(), matrices.end(), finite)) return false;
        auto [entry, inserted] = entries.emplace(matrices, geometry);
        if (!inserted) return true;
        for (u32 first = 0; first < sk.vertex_count; ) {
            const u32 n = std::min(Block, sk.vertex_count - first);
            const size_t bytes = size_t(n) * 3 * sizeof(f32);
            std::memcpy(scratch.data(), positions.data() + size_t(first)*3, bytes);
            skin_vertices_cpu(sk, sk.skin.data() + first, scratch.data(), n, matrices.data(), scratch.data(), nullptr);
            entry->second = Hash(scratch.data(), bytes, entry->second);
            first += n;
        }
        return true;
    };
    for (const auto& clip : clips)
        if (!finite(clip.duration) || clip.duration < 0) return false;

    // Preserve the first sweep (one loop plus 100 ms) before sharing any
    // remaining rows round-robin. Resume each clip's unwrapped player clock:
    // resetting it or multiplying by the tick index changes the matrix bits.
    std::vector<f32> times(clips.size(), 0.f);
    for (const f32 loops : {1.f, 2.f}) {
        for (size_t tick = 0; tick < MaxRows && entries.size() < limit; ++tick) {
            bool any = false;
            for (size_t i = 0; i < clips.size(); ++i) {
                const auto& clip = clips[i];
                if (times[i] > loops * clip.duration + .1f) continue;
                any = true;
                if (!sample(clip, times[i])) return false;
                times[i] += 1.f / 60.f;
                if (entries.size() == limit) break;
            }
            if (!any) break;
        }
    }
    if (entries.empty()) return false;
    Header h{Magic, Version, sk.vertex_count, static_cast<u32>(sk.joints.size()),
        static_cast<u32>(entries.size()), 0, build_tag(), geometry, Hash(skBytes.data(), skBytes.size()), 0};
    output.resize(sizeof(h) + stride * entries.size());
    auto* dst = output.data() + sizeof(h);
    for (const auto& [values, digest] : entries) {
        std::memcpy(dst, values.data(), key);
        std::memcpy(dst + key, &digest, sizeof(digest));
        dst += stride;
    }
    h.checksum = Hash(output.data() + sizeof(h), output.size() - sizeof(h), Hash(&h, offsetof(Header, checksum)));
    std::memcpy(output.data(), &h, sizeof(h));
    return true;
}
} // namespace prism::animation
