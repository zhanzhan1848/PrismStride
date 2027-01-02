// 文件说明: ContentTools 模型格式 ↔ 引擎解析端到端回归测试。
// 按 ContentTools/Geometry.cpp pack_mesh_data（新管线 SceneBlobWriter::Serialize
// 与其逐字节一致）的布局手工构造 blob，走 content::create_resource 真实解析路径，
// 校验注册资产字段。重点锁两份契约：
//   1. meshlet wire 结构 60 字节（RHIMeshlet 为 64B，读侧逐字段转换）；
//   2. 子网格段完整跳过（header + 3 buffers + MSHL + SDF），多子网格定位精准。
// 写端改动（pack_mesh_data / Serialize / pack_geometry.py）若破坏此契约，本测试先于
// 运行时崩溃报错。
#include "TestFramework.h"
#include "Content/ContentToEngine.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Utilities/GeometryBVHStore.h"
#include "Common/CommonHeaders.h"
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

using namespace prism;
using Engine::Test::TestResult;

namespace {

// Byte-exact mirror of ContentTools mesh::meshlet (ContentTools/Geometry.h) as
// written by pack_mesh_data and SceneBlobWriter::Serialize. Keep in sync with
// meshlet_wire in Engine/Content/ContentToEngine.cpp.
struct MeshletWire {
    u32 vertex_offset, triangle_offset, vertex_count, triangle_count;
    f32 cone_apex[3], cone_axis[3], cone_cutoff, center[3], radius;
};
static_assert(sizeof(MeshletWire) == 60, "ContentTools mesh::meshlet wire size");

std::vector<u8> g_buf;
void w32(u32 v) { g_buf.insert(g_buf.end(), (u8*)&v, (u8*)&v + 4); }
void wf(f32 v) { w32(*(u32*)&v); }
void wbytes(const void* p, size_t n) {
    const u8* b = (const u8*)p;
    g_buf.insert(g_buf.end(), b, b + n);
}

// Serialize one submesh in the exact pack_mesh_data field order
// (Geometry.cpp:661-745). SDF grid resolution is 2 (res³ = 8).
void WriteSubmesh(const char* name, u32 num_vertices, u32 num_indices,
                  u32 elem_size, u32 elements_type, u32 meshlet_count,
                  u32 lod = 0, f32 threshold = 0.5f) {
    w32((u32)strlen(name)); wbytes(name, strlen(name));
    w32(lod);                                   // lod_id
    w32(7);                                     // material_idx
    w32(elem_size);                             // elements_size
    w32(elements_type);                         // elements_type
    w32(num_vertices);
    w32(num_vertices < (1 << 16) ? 2u : 4u);    // index_size
    w32(num_indices);
    wf(threshold);                              // lod_threshold
    std::vector<f32> pos(num_vertices * 3);
    for (u32 i = 0; i < pos.size(); ++i) pos[i] = (f32)i * 0.25f;
    wbytes(pos.data(), pos.size() * 4);         // position buffer (12B/vertex)
    std::vector<u8> elems(elem_size * num_vertices, 0xAB);
    wbytes(elems.data(), elems.size());         // element buffer
    std::vector<u16> idx(num_indices);
    for (u32 i = 0; i < num_indices; ++i) idx[i] = (u16)(i % num_vertices);
    wbytes(idx.data(), idx.size() * 2);         // index buffer (u16)

    w32(0x4C48534D);                            // "MSHL"
    w32(meshlet_count);
    for (u32 m = 0; m < meshlet_count; ++m) {
        MeshletWire ml{};
        ml.vertex_offset = m * 3 + 11;
        ml.triangle_offset = m * 5 + 22;
        ml.vertex_count = 3 + m;
        ml.triangle_count = 1 + m;
        ml.cone_apex[0] = 1.5f * (m + 1);
        ml.cone_axis[1] = -0.5f;
        ml.cone_cutoff = 0.75f;
        ml.center[2] = 2.25f;
        ml.radius = 3.5f + m;
        wbytes(&ml, sizeof(ml));
    }
    u32 mv = meshlet_count * 3;
    w32(mv);
    std::vector<u32> mvv(mv);
    for (u32 i = 0; i < mv; ++i) mvv[i] = i * 7;
    wbytes(mvv.data(), mv * 4);
    u32 mt = meshlet_count * 3;
    w32(mt);
    std::vector<u8> mtt(mt, 3);
    wbytes(mtt.data(), mt);

    w32(0x20464453);                            // "SDF "
    u32 res[3] = {2, 2, 2}; wbytes(res, 12);
    f32 bmin[3] = {-1, -1, -1}, bmax[3] = {1, 1, 1};
    wbytes(bmin, 12); wbytes(bmax, 12);
    w32(8);  std::vector<u16> sdf(8, 1234);  wbytes(sdf.data(), 16);
    w32(8);  std::vector<u8>  vox(8, 255);   wbytes(vox.data(), 8);
    w32(32); std::vector<u16> vf(32, 777);   wbytes(vf.data(), 64);
}

// Geometry wrapper expected by create_resource:
// [lod_count][per-LOD: threshold, submesh_count, size_of_submeshes][submeshes...]
void WriteLevel(f32 threshold, const std::vector<std::vector<u8>>& submeshes) {
    size_t total = 0;
    for (const auto& s : submeshes) total += s.size();
    wf(threshold);
    w32((u32)submeshes.size());             // submesh_count
    w32((u32)total);                        // size_of_submeshes
    for (const auto& s : submeshes) wbytes(s.data(), s.size());
}

std::vector<u8> WrapGeometry(const std::vector<std::vector<u8>>& submeshes) {
    g_buf.clear();
    w32(1);                                 // lod_count
    WriteLevel(0.5f, submeshes);
    return g_buf;
}

std::vector<u8> MakeSubmesh(const char* name, u32 v, u32 i, u32 es, u32 et, u32 ml) {
    g_buf.clear();
    WriteSubmesh(name, v, i, es, et, ml);
    return g_buf;
}

// A9: same as MakeSubmesh plus the trailing lightmap UV sidecar section
// ("UVLM"). `et` must carry the 0x10 sidecar flag for the section to exist.
// Full-coverage invariant: uv_count == vertex count.
std::vector<u8> MakeSubmeshWithLightmapUVs(const char* name, u32 v, u32 i,
                                           u32 es, u32 et, u32 ml) {
    g_buf.clear();
    WriteSubmesh(name, v, i, es, et, ml);
    w32(0x4D4C5655);                            // "UVLM"
    w32(v);                                     // uv_count
    std::vector<f32> uvs((size_t)v * 2);
    for (u32 k = 0; k < v; ++k) {
        uvs[(size_t)k * 2 + 0] = 0.25f * (f32)k;
        uvs[(size_t)k * 2 + 1] = 0.75f - 0.25f * (f32)k;
    }
    wbytes(uvs.data(), uvs.size() * 4);
    return g_buf;
}

} // namespace

class TestContentMeshFormatRoundTrip {
public:
    // Multi-submesh single-LOD: exercises skip_mesh_in_blob (hierarchy sizing
    // + walk) and parse_mesh_to_asset on both submeshes, including the second
    // meshlet of mesh A (proves the 60-byte stride stays in sync).
    TestResult MultiSubmesh_Hierarchy_Parse() {
        const std::vector<std::vector<u8>> base = {
            MakeSubmesh("meshA", 8, 24, 20, 3 /*static_normal_texture*/, 2),
            MakeSubmesh("meshB", 4, 12, 8, 1 /*static_normal*/, 1),
        };
        std::vector<u8> blob = WrapGeometry(base);

        id::id_type geom = content::create_resource(blob.data(), content::asset_type::mesh);
        if (!id::is_valid(geom)) return TestResult::Failed;

        id::id_type subs[2] = {id::invalid_id, id::invalid_id};
        content::get_submesh_gpu_ids(geom, 2, subs);
        if (!id::is_valid(subs[0]) || !id::is_valid(subs[1])) return TestResult::Failed;

        graphics::rhi::RHIMeshAsset a{};
        if (!content::get_rhi_mesh_asset(subs[1], a)) return TestResult::Failed;
        if (a.num_vertices != 4 || a.num_indices != 12) return TestResult::Failed;
        if (a.index_size != 2 || a.elements_type != 1) return TestResult::Failed;
        if (a.material_idx != 7) return TestResult::Failed;
        if (a.meshlets.size() != 1) return TestResult::Failed;
        if (a.meshlets[0].vertex_offset != 11 || a.meshlets[0].triangle_offset != 22) return TestResult::Failed;
        if (a.meshlets[0].vertex_count != 3 || a.meshlets[0].triangle_count != 1) return TestResult::Failed;
        if (a.meshlets[0].radius != 3.5f || a.meshlets[0].cone_cutoff != 0.75f) return TestResult::Failed;
        if (a.meshlets[0].padding != 0) return TestResult::Failed;
        if (a.meshlet_vertices.size() != 3 || a.meshlet_vertices[2] != 14) return TestResult::Failed;
        if (a.meshlet_triangles.size() != 3) return TestResult::Failed;
        if (a.sdf.resolution[0] != 2 || a.sdf.resolution[2] != 2) return TestResult::Failed;
        if (a.sdf.data.size() != 8 || a.sdf.data[0] != 1234) return TestResult::Failed;
        if (a.sdf.voxels.size() != 8 || a.sdf.voxels[0] != 255) return TestResult::Failed;
        if (a.sdf.vector_field.size() != 32 || a.sdf.vector_field[0] != 777) return TestResult::Failed;
        if (a.position_buffer.size() != 48 || a.element_buffer.size() != 32) return TestResult::Failed;
        if (*(f32*)a.position_buffer.data() != 0.0f) return TestResult::Failed;

        // First submesh: 2 meshlets — the second one only lands correctly if
        // the reader consumed meshlet #1 with the 60-byte wire stride.
        graphics::rhi::RHIMeshAsset b{};
        if (!content::get_rhi_mesh_asset(subs[0], b) || b.meshlets.size() != 2) return TestResult::Failed;
        if (b.meshlets[1].vertex_offset != 14 || b.meshlets[1].radius != 4.5f) return TestResult::Failed;

        // The snapshot used by culling, card capture and BLAS assembly contains
        // geometry views; each view must resolve to its own backing mesh.
        // Keep a second hierarchy alive before creating borrowed views, so its
        // public handle occupies a slot independent of these two backing meshes.
        g_buf.clear();
        WriteSubmesh("coarse", 3, 3, 8, 1, 1, 1, 12.f);
        const auto coarse = g_buf;
        g_buf.clear();
        w32(2);
        WriteLevel(0.5f, base);
        WriteLevel(12.f, {coarse});
        const auto other = content::create_resource(g_buf.data(), content::asset_type::mesh);
        if (!id::is_valid(other)) return TestResult::Failed;
        const auto views = content::get_base_mesh_parts(geom);
        if (views.size() != 2u || (views[0] == subs[0] && views[1] == subs[1])) {
            std::cerr << "Expected independent primitive handles, got " << views.size() << std::endl;
            return TestResult::Failed;
        }
        for (u32 part = 0; part < 2; ++part) {
            graphics::InstanceData instance{};
            instance.geometry_id = views[part];
            const auto meshId = instance.ResolveRHIMeshId();
            if (meshId != subs[part]) {
                std::cerr << "Wrong RHI mesh for primitive " << part << std::endl;
                return TestResult::Failed;
            }
            const auto acceleration = content::get_rhi_mesh_blas(meshId);
            graphics::rhi::RHIMeshAsset copy{};
            if (!content::get_rhi_mesh_asset(meshId, copy) || copy.triangle_blas != acceleration)
                return TestResult::Failed;
            if (!acceleration || acceleration->triangles.size() != (part == 0 ? 8u : 4u)) {
                std::cerr << "Primitive " << part << " has " << (acceleration ? acceleration->triangles.size() : 0)
                          << " BLAS triangles" << std::endl;
                return TestResult::Failed;
            }
        }

        // Both levels belong to the second hierarchy. Its coarse primitive
        // has a separate backing mesh and must never enter the base draw.
        const auto levels = content::get_mesh_levels(other);
        if (levels.size() != 2 || levels[0].distance != 0.5f || levels[1].distance != 12.f ||
            levels[0].parts.size() != 2 || levels[1].parts.size() != 1 ||
            levels[0].parts[0] != other || content::get_base_mesh_parts(other) != levels[0].parts)
            return TestResult::Failed;
        id::id_type meshes[3]{};
        content::get_submesh_gpu_ids(other, 3, meshes);
        const auto farPart = levels[1].parts[0];
        const auto nearMesh = content::acquire_rhi_mesh_asset(meshes[0]);
        const auto farMesh = content::acquire_rhi_mesh_asset(meshes[2]);
        if (content::get_rhi_mesh_id(levels[0].parts[0]) != meshes[0] ||
            content::get_rhi_mesh_id(levels[0].parts[1]) != meshes[1] ||
            content::get_rhi_mesh_id(farPart) != meshes[2] ||
            !nearMesh || nearMesh->lod_id != 0 || nearMesh->num_vertices != 8 ||
            !farMesh || farMesh->lod_id != 1 || farMesh->num_vertices != 3)
            return TestResult::Failed;
        // The two lazy loads above seeded the cache. Two separate hierarchies
        // now share the same pair of digests but have four distinct slots.
        const auto third = content::create_resource(blob.data(), content::asset_type::mesh);
        if (!id::is_valid(third)) return TestResult::Failed;
        std::vector<id::id_type> batch(7);
        batch[0] = meshes[0];
        batch[1] = meshes[1];
        content::get_submesh_gpu_ids(third, 2, batch.data() + 2);
        batch[4] = batch[0];
        batch[5] = id::invalid_id;
        batch[6] = subs[1];
        const auto pinned = content::get_rhi_mesh_blas(subs[1]);
        const auto cache = graphics::ray_geometry::GeometryCacheDirectory();
        if (graphics::ray_geometry::LoadCachedMeshBLAS(cache, 0) ||
            graphics::ray_geometry::LoadCachedMeshBLAS(cache / "missing-cache", pinned->geometry_digest))
            return TestResult::Failed;
        // The coarse LOD need not have been built. A cache miss must stay lazy.
        const auto farDigest = graphics::rhi::ComputeGeometryDigest(*farMesh);
        const auto cachedFar = graphics::ray_geometry::LoadCachedMeshBLAS(cache, farDigest);
        batch.push_back(meshes[2]);
        content::preload_rhi_mesh_blas(batch);
        graphics::rhi::RHIMeshAsset farCopy{};
        if (!content::get_rhi_mesh_asset(meshes[2], farCopy) || (!cachedFar && farCopy.triangle_blas))
            return TestResult::Failed;
        for (u32 i = 0; i < 4; ++i) {
            graphics::rhi::RHIMeshAsset copy{};
            if (!content::get_rhi_mesh_asset(batch[i], copy)) return TestResult::Failed;
            const auto loaded = content::get_rhi_mesh_blas(batch[i]);
            if (!loaded || loaded->geometry_digest != content::get_rhi_mesh_blas(subs[i%2])->geometry_digest)
                return TestResult::Failed;
            // A read-only or disabled cache is legal. When the file exists
            // the copied asset must already have held it before the lazy call.
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
            if (graphics::ray_geometry::LoadCachedMeshBLAS(
                    graphics::ray_geometry::GeometryCacheDirectory(), loaded->geometry_digest) &&
                copy.triangle_blas != loaded) return TestResult::Failed;
#endif
        }
        if (content::get_rhi_mesh_blas(subs[1]) != pinned) return TestResult::Failed;
        content::destroy_resource(third, content::asset_type::mesh);
        content::destroy_resource(other, content::asset_type::mesh);
        if (id::is_valid(content::get_rhi_mesh_id(levels[0].parts[1])) ||
            id::is_valid(content::get_rhi_mesh_id(farPart)) ||
            content::get_rhi_mesh_id(views[1]) != subs[1]) return TestResult::Failed;
        content::destroy_resource(geom, content::asset_type::mesh);
        return TestResult::Passed;
    }

    // Single submesh: exercises create_rhi_single_submesh (fake-pointer path).
    TestResult SingleSubmesh_Parse() {
        std::vector<u8> blob = WrapGeometry({MakeSubmesh("single", 6, 18, 20, 3, 1)});
        id::id_type geom = content::create_resource(blob.data(), content::asset_type::mesh);
        if (!id::is_valid(geom)) return TestResult::Failed;

        id::id_type sub[1] = {id::invalid_id};
        content::get_submesh_gpu_ids(geom, 1, sub);
        graphics::rhi::RHIMeshAsset a{};
        if (!content::get_rhi_mesh_asset(sub[0], a)) return TestResult::Failed;
        if (a.num_vertices != 6 || a.meshlets.size() != 1) return TestResult::Failed;
        if (a.meshlets[0].cone_apex[0] != 1.5f) return TestResult::Failed;

        const auto held = content::acquire_rhi_mesh_asset(sub[0]);
        if (!held || held != content::acquire_rhi_mesh_asset(sub[0])) return TestResult::Failed;
        a.num_vertices = 99;
        a.position_buffer.clear();
        if (held->num_vertices != 6 || held->position_buffer.empty()) return TestResult::Failed;

        content::destroy_resource(geom, content::asset_type::mesh);
        if (content::acquire_rhi_mesh_asset(sub[0])) return TestResult::Failed;
        if (held->num_vertices != 6 || held->position_buffer.empty()) return TestResult::Failed;

        // A new registration may reuse the slot while the old reader is alive.
        const auto replacement = content::create_resource(blob.data(), content::asset_type::mesh);
        if (!id::is_valid(replacement)) return TestResult::Failed;
        id::id_type replacementSub = id::invalid_id;
        content::get_submesh_gpu_ids(replacement, 1, &replacementSub);
        const auto replacementAsset = content::acquire_rhi_mesh_asset(replacementSub);
        const bool valid = replacementAsset && replacementAsset != held &&
                           replacementAsset->num_vertices == 6 && held->num_vertices == 6;
        content::destroy_resource(replacement, content::asset_type::mesh);
        return valid ? TestResult::Passed : TestResult::Failed;
    }

    // A9: lightmap UV sidecar — header flag routes parse_mesh_to_asset and
    // skip_mesh_in_blob through the UVLM section; in-memory elements_type is
    // masked back to canonical and the sidecar buffer round-trips. The
    // flagged submesh comes FIRST so a desynced body walk corrupts the
    // second submesh's parse (proves skip stays in sync).
    TestResult LightmapUVSidecar_Parse() {
        std::vector<u8> blob = WrapGeometry({
            MakeSubmeshWithLightmapUVs("lmMesh", 6, 18, 20, 3 | 0x10, 1),
            MakeSubmesh("plainMesh", 4, 12, 20, 3, 1),
        });

        id::id_type geom = content::create_resource(blob.data(), content::asset_type::mesh);
        if (!id::is_valid(geom)) return TestResult::Failed;

        id::id_type subs[2] = {id::invalid_id, id::invalid_id};
        content::get_submesh_gpu_ids(geom, 2, subs);
        if (!id::is_valid(subs[0]) || !id::is_valid(subs[1])) return TestResult::Failed;

        graphics::rhi::RHIMeshAsset a{};
        if (!content::get_rhi_mesh_asset(subs[0], a)) return TestResult::Failed;
        if (a.elements_type != 3) return TestResult::Failed;  // flag stripped
        if (a.num_vertices != 6) return TestResult::Failed;
        if (a.lightmap_uv_buffer.size() != (size_t)6 * 8) return TestResult::Failed;
        const f32* uvs = (const f32*)a.lightmap_uv_buffer.data();
        if (std::abs(uvs[0] - 0.00f) > 1e-6f || std::abs(uvs[1] - 0.75f) > 1e-6f) return TestResult::Failed;
        if (std::abs(uvs[10] - 1.25f) > 1e-5f || std::abs(uvs[11] + 0.5f) > 1e-5f) return TestResult::Failed;

        // Second (unflagged) submesh: no sidecar, walk stays in sync.
        graphics::rhi::RHIMeshAsset b{};
        if (!content::get_rhi_mesh_asset(subs[1], b)) return TestResult::Failed;
        if (b.elements_type != 3 || !b.lightmap_uv_buffer.empty()) return TestResult::Failed;
        if (b.num_vertices != 4) return TestResult::Failed;

        content::destroy_resource(geom, content::asset_type::mesh);
        return TestResult::Passed;
    }
};

int main() {
    TestContentMeshFormatRoundTrip test;
    int result = 0;

    if (test.MultiSubmesh_Hierarchy_Parse() == TestResult::Failed) {
        std::cerr << "MultiSubmesh_Hierarchy_Parse Failed" << std::endl;
        result = 1;
    } else {
        std::cout << "PASS MultiSubmesh_Hierarchy_Parse" << std::endl;
    }
    if (test.SingleSubmesh_Parse() == TestResult::Failed) {
        std::cerr << "SingleSubmesh_Parse Failed" << std::endl;
        result = 1;
    } else {
        std::cout << "PASS SingleSubmesh_Parse" << std::endl;
    }
    if (test.LightmapUVSidecar_Parse() == TestResult::Failed) {
        std::cerr << "LightmapUVSidecar_Parse Failed" << std::endl;
        result = 1;
    } else {
        std::cout << "PASS LightmapUVSidecar_Parse" << std::endl;
    }

    // create_resource registers meshes in the Content-layer static free_list
    // registry; drain before exit or the static destructor asserts !_size.
    prism::content::shutdown();
    return result;
}
