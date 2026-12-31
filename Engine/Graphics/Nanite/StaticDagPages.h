#pragma once

#include "StaticDagFile.h"
#include "../Scene/RenderSceneSnapshot.h"
#include <fstream>
#include "DagResidentLayout.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <string_view>

namespace prism::graphics::nanite {

// PDG1 is validated per immutable asset. A page owns the complete local
// hierarchy's indices, so a nonresident owner can always draw its original
// meshlets. Never move a skinned vertex range or a shadow/SDF source row.
struct StaticDagPages {
    struct Page {
        std::filesystem::path file;
        std::streamoff offset;
        u32 owner, base, first, count, indices, bytes;
        size_t indexHash, triangleHash;
        u32 previousIndex{}, previousByte{};
        id::id_type entity{}, geometry{};
    };
    struct Cut {
        std::vector<u32> owners;
        std::vector<DagUploadPatch> patches;
        std::unique_ptr<u32[]> indices;
        std::unique_ptr<u8[]> triangles;
        u32 indexCount{}, byteCount{};
    };
    u64 bytes, totalIndices{}, totalBytes{};
    u32 firstIndex{}, firstByte{};
    std::vector<Page> pages;
    std::vector<u32> active;
    DagResidentLayout layout;
    std::future<Cut> pending;
    std::array<float, 6> anchor{};
    bool valid{};

    explicit StaticDagPages(u64 budget) : bytes(budget) {}
    static size_t Hash(const void* data, size_t n) {
        return std::hash<std::string_view>{}({static_cast<const char*>(data), n});
    }
    void Add(const StaticDagFile& src, u32 owner, u32 base, u32 first, const InstanceData& instance) {
        pages.push_back({src.payload, src.payloadOffset, owner, base, first, u32(src.clusters.size()),
            u32(src.vertices.size()), u32(src.triangles.size()),
            Hash(src.vertices.data(), src.vertices.size()*4), Hash(src.triangles.data(), src.triangles.size())});
        pages.back().entity=instance.entity_id;
        pages.back().geometry=instance.geometry_id;
        totalIndices += src.vertices.size();
        totalBytes += src.triangles.size();
    }

    // No graphics handles or scene references on the worker. In particular
    // a late completion cannot write into a bank used for a different view.
    static Cut Read(std::vector<Page> sources, Cut cut) {
        cut.indices = std::make_unique_for_overwrite<u32[]>(cut.indexCount);
        cut.triangles = std::make_unique_for_overwrite<u8[]>(cut.byteCount);
        auto* v = cut.indices.get();
        auto* t = cut.triangles.get();
        for (const auto& p : sources) {
            // A replacement or truncated sidecar must never publish over
            // validated ranges. Compare both blocks before rebasing.
            std::ifstream file(p.file, std::ios::binary);
            if (!file.seekg(p.offset) || !file.read(reinterpret_cast<char*>(v), 4ull*p.indices) ||
                !file.read(reinterpret_cast<char*>(t), p.bytes) || Hash(v, 4ull*p.indices) != p.indexHash ||
                Hash(t, p.bytes) != p.triangleHash) return {};
            for (u32 i=0; i<p.indices; ++i) v[i] += p.base;
            v += p.indices;
            t += p.bytes;
        }
        return cut;
    }
};
} // namespace prism::graphics::nanite
