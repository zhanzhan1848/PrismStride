#pragma once
#include "ClusterDagTypes.h"
#include "CommonHeaders.h"
#include "RHITypes.h"
// IWYU：本头直接使用 utl::vector——此前依赖其他 TU 的传递包含，
// EngineDLL/RenderPipelineAPI.cpp 的包含顺序触发编译失败。
#include "Utilities/Vector.h"
#include <memory>
#include "CardSurfaceIdentity.h"

namespace prism::graphics::ray_geometry { struct MeshBLAS; }

namespace prism::graphics::rhi
{
    struct RHIMeshlet
    {
        u32 vertex_offset;
        u32 triangle_offset;
        u32 vertex_count;
        u32 triangle_count;
        f32 cone_apex[3];
        f32 cone_axis[3];
        f32 cone_cutoff;
        f32 center[3];
        f32 radius;
        u32 padding;
    };

    struct RHISDFData
    {
        u32 resolution[3];
        f32 bounds_min[3];
        f32 bounds_max[3];
        utl::vector<u16> data;
        utl::vector<u8> voxels;
        utl::vector<u16> vector_field;

        // T4.3: 1 = data 是有符号距离（pack_float<16>(dist + max_dim,
        // 0, 2*max_dim)，fast winding number 判内）；0 = 旧 unsigned
        // dist = u16/65535 * max_dim。由 blob elements_type 的
        // sdf_signed_flag (0x40) 位驱动；上传走 R16_UNorm，shader 按
        // scale/offset 解码（DDGI detail-SDF 精化）。
        u8 signed_encoding{ 0 };
    };

    // T4.2 离线 card bake：一张烘焙卡片（mesh 局部空间）。只携带
    // SurfaceCacheCard 的消费字段（center/extent/axis_direction/resolution）；
    // atlas 摆放（atlas_offset_*）仍是运行时 RebuildCardAllocation 的决定。
    struct RHICardBakeCard
    {
        f32 center[3];
        u32 axis_direction;   // 低字节 = axis (0=X,1=Y,2=Z)，次字节 = dir (0/1)——SurfaceCacheCard ABI
        f32 extent[3];        // 半尺寸
        u32 resolution;       // 烘焙时紧致投影 × 64 texels/unit，钳 [16,256]；运行时按页重取整
    };
    static_assert(sizeof(RHICardBakeCard) == 32, "RHICardBakeCard wire size drift (blob 'CDBK' section, 32 B/card)");

    // 暴露体素面 surfel（未来探针播种用，当前无运行时消费者）。
    struct RHICardBakeSurfel
    {
        f32 pos[3];           // 暴露面中心（mesh 局部空间）
        f32 area;             // 面积（单位²）
        f32 normal[3];        // 单位外法线
        u32 pad;
    };
    static_assert(sizeof(RHICardBakeSurfel) == 32, "RHICardBakeSurfel wire size drift (blob 'CDBK' section, 32 B/surfel)");

    struct RHICardBakeData
    {
        utl::vector<RHICardBakeCard> cards;
        utl::vector<RHICardBakeSurfel> surfels;

        // [SC per-mesh 计划 P0 身份契约]（Docs/2026-09-30-sc-per-mesh-surface-
        // bake-and-lookup-plan.md §3.1）：MeshAssetID+GeometryVersion /
        // CardID+LayoutVersion 的落地指纹。geometry_digest = 顶点数+索引数+
        // 位置/索引字节逐字节 FNV-1a64；layout_digest = 卡片数组逐字节
        // FNV-1a64。静态表面页 sidecar（"SCS1"）以双摘要键控——任一不匹配
        // 即拒绝旧页（运行时 SurfaceStaticPages 消费；离线
        // ContentTools/common/CardSurfaceBake.h 同约定生成）。
        u64 geometry_digest{ 0 };
        u64 layout_digest{ 0 };

        // 空 cards = 该 mesh 无烘焙数据（旧 blob / 退化网格），运行时走 AABB fallback。
        [[nodiscard]] bool HasCards() const { return !cards.empty(); }
    };

    struct RHIMeshAsset
    {
        u32 lod_id;
        u32 material_idx;
        f32 lod_threshold;
        bool has_tangent_frame{false};

        void SetCookedElementsType(u32 type) {
            // The upper nibble describes UVs, cards, signed SDF and the
            // packed tangent basis. It is not part of the vertex layout.
            elements_type = type & ~0x1f0u;
            has_tangent_frame = (type & 0x80u) != 0;
        }
        
        // Immutable runtime BLAS, shared across instances and asset snapshots.
        std::shared_ptr<const ray_geometry::MeshBLAS> triangle_blas;

        // Raw buffers
        utl::vector<u8> position_buffer;
        utl::vector<u8> element_buffer;
        utl::vector<u8> index_buffer;
        u32 index_size; // 2 or 4
        u32 num_vertices;
        u32 num_indices;
        u32 elements_type;

        // Meshlets
        utl::vector<RHIMeshlet> meshlets;
        utl::vector<u32> meshlet_vertices;
        utl::vector<u8> meshlet_triangles;

        // SDF
        RHISDFData sdf;

        // A9 Lightmap UV sidecar (A9 地基段): raw f32 (u, v) pairs, 8 bytes
        // per vertex, uv_count = size / 8. Carried from the blob's UVLM
        // section (elements_type lightmap_uv_flag); empty for meshes without
        // lightmap UVs. No GPU consumer yet — future lightmap sampling binds
        // this as its own vertex-pulling buffer (per-backend, zero impact on
        // the existing 20B element format).
        utl::vector<u8> lightmap_uv_buffer;

        // T4.2 离线 card bake（blob "CDBK" 尾段，elements_type 0x20 旗标）。
        // 空 = 无烘焙数据，SurfaceCache CardGenerator 走 AABB fallback。
        RHICardBakeData card_bake;
        RHIClusterDagData cluster_dag;

        // File-backed geometry can omit all three raw arrays. The digest
        // still covers the original position, index and element bytes.
        std::shared_ptr<const DagVertexPages> vertex_pages;
    };

    // Legacy CPU readers own a temporary mesh copy. Never cache these arrays
    // on the shared asset or publish a partial read to an existing consumer.
    [[nodiscard]] inline bool MaterializeVertexBuffers(RHIMeshAsset& asset)
    {
        const auto& pages = asset.vertex_pages;
        if (!pages) return true;
        if (asset.num_vertices != pages->VertexCount()) return false;
        utl::vector<u8> indices;
        if (pages->IndexCount()) {
            if (asset.num_indices != pages->IndexCount() || asset.index_size != pages->IndexStride()) return false;
            indices.resize(size_t(asset.num_indices) * asset.index_size);
            if (!pages->ReadIndices(indices.data(), indices.size())) return false;
        }
        utl::vector<u8> positions(size_t(asset.num_vertices) * 12);
        utl::vector<u8> elements(size_t(asset.num_vertices) * pages->ElementStride());
        if (!pages->ReadRange(0, asset.num_vertices, positions.data(), elements.data())) return false;
        if (pages->IndexCount()) asset.index_buffer = std::move(indices);
        asset.position_buffer = std::move(positions);
        asset.element_buffer = std::move(elements);
        asset.vertex_pages.reset();
        return true;
    }

    // [SC per-mesh 计划 P0 身份契约] 计算 geometry/layout 双摘要并写入
    // asset.card_bake。解析路径有二（ContentToEngine::parse_mesh_to_asset 与
    // SceneDataAdapter 的自解析注册），摘要必须单一事实源——离线
    // CardSurfaceBake 同约定生成：FNV-1a64(顶点数 | 索引数 | 位置字节 |
    // 索引字节) 与 FNV-1a64(卡片数组字节)。
    inline u64 ComputeGeometryDigest(const RHIMeshAsset& asset, const u8* positions,
                                     size_t positionBytes, const u8* elements, size_t elementBytes,
                                     const u8* indices, size_t indexBytes)
    {
        using card_surface_identity::Hash;
        u64 h=Hash(&asset.num_vertices,sizeof(u32));
        h=Hash(&asset.num_indices,sizeof(u32),h);
        h=Hash(positions,positionBytes,h);
        h=Hash(indices,indexBytes,h);
        return Hash(elements,elementBytes,h);
    }
    inline u64 ComputeGeometryDigest(const RHIMeshAsset& asset, const u8* positions,
                                     size_t positionBytes, const u8* elements, size_t elementBytes)
    {
        return ComputeGeometryDigest(asset, positions, positionBytes, elements, elementBytes,
                                     asset.index_buffer.data(), asset.index_buffer.size());
    }
    // A page-hinted file owns its source data past the parser mapping. Keep the
    // same digest as the eager path without allocating a registered CPU mirror.
    // Unsupported strides and legacy cooks keep the original contiguous buffers.
    inline void SetGeometrySource(RHIMeshAsset& mesh, const std::shared_ptr<const DagPageFile>& file,
                           const void* mapping, const u8* positions, size_t positionBytes,
                           const u8* elements, size_t elementBytes, u32 stride,
                           const u8* indices, size_t indexBytes, bool deferDigest = false) {
        if (mesh.cluster_dag.page_source && file && positionBytes == u64(mesh.num_vertices) * 12 &&
            elementBytes == u64(mesh.num_vertices) * stride && indexBytes == u64(mesh.num_indices) * mesh.index_size) {
            const auto* base = static_cast<const u8*>(mapping);
            mesh.vertex_pages = DagVertexPages::Create(file, positions - base, elements - base,
                                                           mesh.num_vertices, stride, indices - base,
                                                           mesh.num_indices, mesh.index_size);
            if (mesh.vertex_pages) {
                if (!deferDigest)
                    mesh.card_bake.geometry_digest = ComputeGeometryDigest(
                        mesh, positions, positionBytes, elements, elementBytes, indices, indexBytes);
                return;
            }
        }
        mesh.index_buffer.resize(indexBytes);
        if (indexBytes) std::memcpy(mesh.index_buffer.data(), indices, indexBytes);
        mesh.position_buffer.resize(positionBytes);
        if (positionBytes) std::memcpy(mesh.position_buffer.data(), positions, positionBytes);
        mesh.element_buffer.resize(elementBytes);
        if (elementBytes) std::memcpy(mesh.element_buffer.data(), elements, elementBytes);
    }

    inline u64 ComputeGeometryDigest(const RHIMeshAsset& asset)
    {
        if (asset.vertex_pages) return asset.card_bake.geometry_digest;
        return ComputeGeometryDigest(asset, asset.position_buffer.data(), asset.position_buffer.size(),
                                     asset.element_buffer.data(), asset.element_buffer.size());
    }
    inline void ComputeCardBakeDigests(RHIMeshAsset& asset)
    {
        asset.card_bake.geometry_digest=ComputeGeometryDigest(asset);
        asset.card_bake.layout_digest=asset.card_bake.cards.empty()?0ull:
            card_surface_identity::Hash(asset.card_bake.cards.data(),
                asset.card_bake.cards.size()*sizeof(RHICardBakeCard));
    }
}
