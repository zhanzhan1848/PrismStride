#include "SceneBlobReader.h"

#include <cstring>

namespace prism::tools::pipeline {
namespace {

// Bounds-checked blob reader. Every read advances the cursor and verifies
// the new cursor stays within `end`. On any overrun, returns false and
// leaves cursor unchanged.
struct cursor {
    const u8*& p;
    const u8*  e;

    bool read_u32(u32& out) {
        if (p + 4 > e) return false;
        out = (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
        p += 4;
        return true;
    }
    bool read_f32(f32& out) {
        if (p + 4 > e) return false;
        u32 bits = (u32)p[0] | ((u32)p[1] << 8) | ((u32)p[2] << 16) | ((u32)p[3] << 24);
        std::memcpy(&out, &bits, sizeof(out));
        p += 4;
        return true;
    }
    bool read_bytes(const u8*& out, size_t n) {
        if (p + n > e) return false;
        out = p;
        p += n;
        return true;
    }
    bool expect_magic(u32 expected) {
        u32 v;
        if (!read_u32(v)) return false;
        return v == expected;
    }
};

// Skip the scene wrapper that pack_data writes before the first mesh:
//   u32 scene_name_size + scene_name bytes
//   u32 material_count + per-material (u32 name_size + name, u32 diffuse_size + diffuse, u32 normal_size + normal)
//   u32 lod_group_count
// Caller then walks each lod_group via skip_lod_group_header.
// On success, sets *out_lod_group_count. Returns false on truncation.
bool skip_scene_header(cursor& c, u32* out_lod_group_count,
                       utl::vector<ErrorReport>& errors) {
    u32 scene_name_size;
    if (!c.read_u32(scene_name_size)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_scene_name",
            "blob_read: truncated at scene_name_size", "blob_read"});
        return false;
    }
    if (scene_name_size > 4096) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_scene_name_size",
            "blob_read: scene_name_size unreasonably large", "blob_read"});
        return false;
    }
    {
        const u8* skip;
        if (!c.read_bytes(skip, scene_name_size)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_scene_name_bytes",
                "blob_read: truncated at scene_name bytes", "blob_read"});
            return false;
        }
    }

    u32 material_count;
    if (!c.read_u32(material_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_material_count",
            "blob_read: truncated at material_count", "blob_read"});
        return false;
    }
    if (material_count > 100000) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_material_count",
            "blob_read: material_count unreasonably large", "blob_read"});
        return false;
    }
    for (u32 i = 0; i < material_count; ++i) {
        // Each material: name + diffuse_texture + normal_texture (3 length-prefixed strings).
        for (u32 s = 0; s < 3; ++s) {
            u32 str_size;
            if (!c.read_u32(str_size)) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_material_string",
                    "blob_read: truncated in material string", "blob_read"});
                return false;
            }
            if (str_size > 65536) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_material_string",
                    "blob_read: material string length unreasonably large", "blob_read"});
                return false;
            }
            const u8* skip;
            if (!c.read_bytes(skip, str_size)) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_material_string_bytes",
                    "blob_read: truncated material string bytes", "blob_read"});
                return false;
            }
        }
    }

    if (!c.read_u32(*out_lod_group_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_lod_group_count",
            "blob_read: truncated at lod_group_count", "blob_read"});
        return false;
    }
    if (*out_lod_group_count > 100000) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_lod_group_count",
            "blob_read: lod_group_count unreasonably large", "blob_read"});
        return false;
    }
    return true;
}

// Phase 2 (M12.2) variant: parses the scene wrapper AND extracts scene_name +
// materials + lod_group_count. Mirrors skip_scene_header byte-for-byte but
// populates `out`. Used by PackedMeshDecoder::DecodeScene to rebuild
// ProcessableScene.{name, materials} before iterating meshes.
//
// On success the cursor sits exactly where skip_scene_header would leave it:
// right past the lod_group_count u32, at the first lod_group's name_size.
bool read_scene_header(cursor& c, SceneHeader& out, utl::vector<ErrorReport>& errors) {
    out = SceneHeader{};

    u32 scene_name_size;
    if (!c.read_u32(scene_name_size)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_scene_name",
            "blob_read: truncated at scene_name_size", "blob_read"});
        return false;
    }
    if (scene_name_size > 4096) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_scene_name_size",
            "blob_read: scene_name_size unreasonably large", "blob_read"});
        return false;
    }
    {
        const u8* name_bytes;
        if (!c.read_bytes(name_bytes, scene_name_size)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_scene_name_bytes",
                "blob_read: truncated at scene_name bytes", "blob_read"});
            return false;
        }
        out.scene_name.assign(reinterpret_cast<const char*>(name_bytes), scene_name_size);
    }

    u32 material_count;
    if (!c.read_u32(material_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_material_count",
            "blob_read: truncated at material_count", "blob_read"});
        return false;
    }
    if (material_count > 100000) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_material_count",
            "blob_read: material_count unreasonably large", "blob_read"});
        return false;
    }
    out.materials.reserve(material_count);
    for (u32 i = 0; i < material_count; ++i) {
        material mat{};
        const char* field_names[3] = {"name", "diffuse_texture", "normal_texture"};
        std::string* field_dst[3] = {&mat.name, &mat.diffuse_texture, &mat.normal_texture};
        for (u32 s = 0; s < 3; ++s) {
            u32 str_size;
            if (!c.read_u32(str_size)) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_material_string",
                    "blob_read: truncated in material " + std::string(field_names[s]), "blob_read"});
                return false;
            }
            if (str_size > 65536) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_material_string",
                    "blob_read: material " + std::string(field_names[s]) + " length unreasonably large",
                    "blob_read"});
                return false;
            }
            const u8* str_bytes;
            if (!c.read_bytes(str_bytes, str_size)) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_material_string_bytes",
                    "blob_read: truncated material " + std::string(field_names[s]) + " bytes", "blob_read"});
                return false;
            }
            field_dst[s]->assign(reinterpret_cast<const char*>(str_bytes), str_size);
        }
        out.materials.emplace_back(std::move(mat));
    }

    if (!c.read_u32(out.lod_group_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_lod_group_count",
            "blob_read: truncated at lod_group_count", "blob_read"});
        return false;
    }
    if (out.lod_group_count > 100000) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_lod_group_count",
            "blob_read: lod_group_count unreasonably large", "blob_read"});
        return false;
    }
    return true;
}

// Skip a lod_group wrapper: u32 lod_name_size + name + u32 mesh_count.
// Optionally captures the lod_name into `*out_name` when non-null.
// Returns the mesh_count (caller iterates that many meshes). On error,
// returns u32_invalid_id.
u32 skip_lod_group_header(cursor& c, std::string* out_name,
                           utl::vector<ErrorReport>& errors) {
    u32 lod_name_size;
    if (!c.read_u32(lod_name_size)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_lod_name",
            "blob_read: truncated at lod_name_size", "blob_read"});
        return u32_invalid_id;
    }
    if (lod_name_size > 4096) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_lod_name_size",
            "blob_read: lod_name_size unreasonably large", "blob_read"});
        return u32_invalid_id;
    }
    {
        const u8* name_bytes;
        if (!c.read_bytes(name_bytes, lod_name_size)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_lod_name_bytes",
                "blob_read: truncated at lod_name bytes", "blob_read"});
            return u32_invalid_id;
        }
        if (out_name) {
            out_name->assign(reinterpret_cast<const char*>(name_bytes), lod_name_size);
        }
    }
    u32 mesh_count;
    if (!c.read_u32(mesh_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_mesh_count",
            "blob_read: truncated at mesh_count", "blob_read"});
        return u32_invalid_id;
    }
    return mesh_count;
}

}  // namespace

bool ReadNextPackedMesh(const u8*& cursor_in, const u8* end, PackedMeshView& out,
                        utl::vector<ErrorReport>& errors) {
    cursor c{cursor_in, end};

    // Header
    u32 name_size;
    if (!c.read_u32(name_size)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_header",
            "blob_read: truncated at name_size", "blob_read"});
        return false;
    }
    if (name_size > 1024) {  // sanity check
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_name_size",
            "blob_read: name_size unreasonably large", "blob_read"});
        return false;
    }
    const u8* name_bytes;
    if (!c.read_bytes(name_bytes, name_size)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_name",
            "blob_read: truncated at name bytes", "blob_read"});
        return false;
    }
    out.name.assign(reinterpret_cast<const char*>(name_bytes), name_size);

    if (!c.read_u32(out.lod_id) ||
        !c.read_u32(out.material_idx) ||
        !c.read_u32(out.elements_size) ||
        !c.read_u32((u32&)out.elements_type) ||
        !c.read_u32(out.num_vertices) ||
        !c.read_u32(out.index_size) ||
        !c.read_u32(out.num_indices) ||
        !c.read_f32(out.lod_threshold)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_meta",
            "blob_read: truncated at header meta fields", "blob_read"});
        return false;
    }

    // A9: the blob header may carry lightmap_uv_flag; the in-memory view
    // keeps the canonical type and the flag drives the section read below.
    // T4.2: card_bake_flag (0x20) handled the same way — the "CDBK" section
    // is consumed (count recorded) below.
    // T4.3: sdf_signed_flag (0x40) is pure metadata — recorded, no section.
    const bool has_lightmap_uvs =
        (out.elements_type & elements::elements_type::lightmap_uv_flag) != 0;
    const bool has_card_bake =
        (out.elements_type & elements::elements_type::card_bake_flag) != 0;
    out.sdf_signed =
        (out.elements_type & elements::elements_type::sdf_signed_flag) != 0;
    out.has_tangent_frame =
        (out.elements_type & elements::elements_type::tangent_frame_flag) != 0;
    const bool has_cluster_dag =
        (out.elements_type & elements::elements_type::cluster_dag_flag) != 0;
    out.elements_type = (elements::elements_type::type)
        (out.elements_type & ~(elements::elements_type::lightmap_uv_flag |
                               elements::elements_type::card_bake_flag |
                               elements::elements_type::sdf_signed_flag |
                               elements::elements_type::tangent_frame_flag |
                               elements::elements_type::cluster_dag_flag));

    // Buffers
    if (!c.read_bytes(out.position_buffer, (size_t)12 * out.num_vertices)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_position",
            "blob_read: truncated at position_buffer", "blob_read"});
        return false;
    }
    if (!c.read_bytes(out.element_buffer, (size_t)out.elements_size * out.num_vertices)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_element",
            "blob_read: truncated at element_buffer", "blob_read"});
        return false;
    }
    if (!c.read_bytes(out.index_buffer, (size_t)out.index_size * out.num_indices)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_index",
            "blob_read: truncated at index_buffer", "blob_read"});
        return false;
    }

    // MSHL magic + meshlets
    if (!c.expect_magic(0x4C48534Du)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.missing_mshl",
            "blob_read: missing or misplaced MSHL magic", "blob_read"});
        return false;
    }
    if (!c.read_u32(out.meshlet_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_meshlet_count",
            "blob_read: truncated at meshlet_count", "blob_read"});
        return false;
    }
    if (out.meshlet_count > 0) {
        if (!c.read_bytes((const u8*&)out.meshlets,
                          (size_t)out.meshlet_count * sizeof(mesh::meshlet))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_meshlets",
                "blob_read: truncated at meshlet array", "blob_read"});
            return false;
        }
    }
    if (!c.read_u32(out.meshlet_vertex_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_meshlet_vert_count",
            "blob_read: truncated at meshlet_vertex_count", "blob_read"});
        return false;
    }
    if (out.meshlet_vertex_count > 0) {
        if (!c.read_bytes((const u8*&)out.meshlet_vertices,
                          (size_t)out.meshlet_vertex_count * sizeof(u32))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_meshlet_verts",
                "blob_read: truncated at meshlet_vertices array", "blob_read"});
            return false;
        }
    }
    if (!c.read_u32(out.meshlet_triangle_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_meshlet_tri_count",
            "blob_read: truncated at meshlet_triangle_count", "blob_read"});
        return false;
    }
    if (out.meshlet_triangle_count > 0) {
        if (!c.read_bytes((const u8*&)out.meshlet_triangles,
                          (size_t)out.meshlet_triangle_count * sizeof(u8))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_meshlet_tris",
                "blob_read: truncated at meshlet_triangles array", "blob_read"});
            return false;
        }
    }

    // SDF magic + fields. We skip past SDF data without exposing it in the
    // view (Phase 1 validation doesn't need it).
    if (!c.expect_magic(0x20464453u)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.missing_sdf",
            "blob_read: missing or misplaced SDF magic", "blob_read"});
        return false;
    }
    // Skip SDF header: resolution[3] (12B) + bounds_min[3] (12B) + bounds_max[3] (12B)
    {
        const u8* sdf_header;
        if (!c.read_bytes(sdf_header, sizeof(u32) * 3 + sizeof(f32) * 6)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_sdf_header",
                "blob_read: truncated at SDF header", "blob_read"});
            return false;
        }
    }
    u32 sdf_data_count;
    if (!c.read_u32(sdf_data_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_sdf_data_count",
            "blob_read: truncated at sdf_data_count", "blob_read"});
        return false;
    }
    if (sdf_data_count > 0) {
        const u8* skip;
        if (!c.read_bytes(skip, (size_t)sdf_data_count * sizeof(u16))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_sdf_data",
                "blob_read: truncated at SDF data", "blob_read"});
            return false;
        }
    }
    u32 sdf_voxels_count;
    if (!c.read_u32(sdf_voxels_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_sdf_voxels_count",
            "blob_read: truncated at sdf_voxels_count", "blob_read"});
        return false;
    }
    if (sdf_voxels_count > 0) {
        const u8* skip;
        if (!c.read_bytes(skip, (size_t)sdf_voxels_count * sizeof(u8))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_sdf_voxels",
                "blob_read: truncated at SDF voxels", "blob_read"});
            return false;
        }
    }
    u32 sdf_vector_count;
    if (!c.read_u32(sdf_vector_count)) {
        errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_sdf_vector_count",
            "blob_read: truncated at sdf_vector_count", "blob_read"});
        return false;
    }
    if (sdf_vector_count > 0) {
        const u8* skip;
        if (!c.read_bytes(skip, (size_t)sdf_vector_count * sizeof(u16))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_sdf_vector",
                "blob_read: truncated at SDF vector_field", "blob_read"});
            return false;
        }
    }

    // A9 Lightmap UV sidecar: presence is flagged in the header
    // (lightmap_uv_flag), so this read is deterministic — no peeking. Old
    // blobs never set the flag and end at the SDF section.
    out.lightmap_uv_count = 0;
    out.lightmap_uvs = nullptr;
    if (has_lightmap_uvs) {
        constexpr u32 magic_uvlm = 0x4D4C5655u;  // "UVLM"
        if (!c.expect_magic(magic_uvlm)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.missing_uvlm",
                "blob_read: lightmap_uv_flag set but UVLM magic missing", "blob_read"});
            return false;
        }
        u32 uv_count;
        if (!c.read_u32(uv_count) || uv_count != out.num_vertices) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_uvlm_count",
                "blob_read: UVLM uv_count missing or != num_vertices", "blob_read"});
            return false;
        }
        const u8* uv_bytes;
        if (!c.read_bytes(uv_bytes, (size_t)uv_count * sizeof(f32) * 2)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_uvlm",
                "blob_read: truncated at UVLM uv pairs", "blob_read"});
            return false;
        }
        out.lightmap_uv_count = uv_count;
        out.lightmap_uvs = reinterpret_cast<const f32*>(uv_bytes);
    }

    // T4.2 card bake: presence is flagged in the header. Cards and
    // surfels stay zero-copy pointers into the buffer. v2 ("CDB2")
    // prepends a version u32; legacy "CDBK" sections parse as v1.
    out.card_bake_card_count = 0;
    out.card_bake_cards = nullptr;
    out.card_bake_surfel_count = 0;
    out.card_bake_surfels = nullptr;
    out.card_bake_version = 0;
    if (has_card_bake) {
        // Manually read the magic: expect_magic consumes on failure, so a
        // chained fallback probe would swallow the v2 version field.
        u32 magic_read = 0;
        if (!c.read_u32(magic_read) ||
            (magic_read != card_bake::kCardBakeMagicV1 &&
             magic_read != card_bake::kCardBakeMagicV2)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.missing_cdbk",
                "blob_read: card_bake_flag set but CDBK/CDB2 magic missing", "blob_read"});
            return false;
        }
        out.card_bake_version = 1;
        if (magic_read == card_bake::kCardBakeMagicV2) {
            u32 version;
            if (!c.read_u32(version)) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_cdbk_version",
                    "blob_read: truncated at CDB2 version", "blob_read"});
                return false;
            }
            out.card_bake_version = version;
        }
        u32 card_count;
        const u8* card_bytes;
        if (!c.read_u32(card_count) ||
            card_count > 4096 ||
            !c.read_bytes(card_bytes, (size_t)card_count * sizeof(card_bake::card))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_cdbk_cards",
                "blob_read: truncated at CDBK cards", "blob_read"});
            return false;
        }
        out.card_bake_card_count = card_count;
        out.card_bake_cards = reinterpret_cast<const card_bake::card*>(card_bytes);
        u32 surfel_count;
        const u8* surfel_bytes;
        if (!c.read_u32(surfel_count) ||
            surfel_count > (1u << 20) ||
            !c.read_bytes(surfel_bytes, (size_t)surfel_count * sizeof(card_bake::surfel))) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_cdbk_surfels",
                "blob_read: truncated at CDBK surfels", "blob_read"});
            return false;
        }
        out.card_bake_surfel_count = surfel_count;
        out.card_bake_surfels = reinterpret_cast<const card_bake::surfel*>(surfel_bytes);
    }

    // Offline ClusterGroup DAG + 4-way BVH ("CDAG" v1).
    out.cluster_dag_version         = 0;
    out.cluster_dag_flags           = 0;
    out.cluster_dag_max_depth       = 0;
    out.cluster_dag_geometry_digest = 0;
    for (int k = 0; k < 3; ++k) {
        out.cluster_dag_aabb_min[k] = 0.f;
        out.cluster_dag_aabb_max[k] = 0.f;
    }
    for (u32 b = 0; b < cluster_dag::kTriBucketCount; ++b) {
        out.cluster_dag_tri_buckets[b] = 0u;
    }
    out.cluster_dag_node_count     = 0;
    out.cluster_dag_nodes          = nullptr;
    out.cluster_dag_group_count    = 0;
    out.cluster_dag_groups         = nullptr;
    out.cluster_dag_cluster_count  = 0;
    out.cluster_dag_clusters       = nullptr;
    out.cluster_dag_vertex_count   = 0;
    out.cluster_dag_vertices       = nullptr;
    out.cluster_dag_triangle_bytes = 0;
    out.cluster_dag_triangles      = nullptr;
    if (has_cluster_dag) {
        if (!c.expect_magic(cluster_dag::kClusterDagMagic)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.missing_cdag",
                "blob_read: cluster_dag_flag set but CDAG magic missing", "blob_read"});
            return false;
        }
        u32 version = 0, section_bytes = 0;
        if (!c.read_u32(version) || !c.read_u32(section_bytes)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_cdag_header",
                "blob_read: truncated at CDAG version/size", "blob_read"});
            return false;
        }
        const u8* payload_start = c.p;
        if (section_bytes > static_cast<size_t>(end - payload_start)) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_cdag_payload",
                "blob_read: CDAG section_byte_size exceeds remaining buffer", "blob_read"});
            return false;
        }
        const u8* payload_end = payload_start + section_bytes;

        if (version != cluster_dag::kClusterDagVersion) {
            out.cluster_dag_version = version;
            c.p = payload_end;
        } else {
            u32 flags = 0, max_depth = 0;
            u32 node_count = 0, group_count = 0, cluster_count = 0;
            u32 vert_count = 0, tri_bytes = 0;
            const u8* digest_ptr = nullptr;
            const u8* aabb_ptr   = nullptr;
            const u8* bucket_ptr = nullptr;
            if (!c.read_u32(flags) || !c.read_u32(max_depth) ||
                !c.read_u32(node_count) || !c.read_u32(group_count) ||
                !c.read_u32(cluster_count) || !c.read_u32(vert_count) ||
                !c.read_u32(tri_bytes) ||
                !c.read_bytes(digest_ptr, sizeof(u64)) ||
                !c.read_bytes(aabb_ptr, sizeof(f32) * 6) ||
                !c.read_bytes(bucket_ptr, sizeof(u32) * cluster_dag::kTriBucketCount)) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.truncated_cdag_counts",
                    "blob_read: truncated at CDAG counts/meta", "blob_read"});
                return false;
            }
            const u8* nodes_ptr = nullptr;
            const u8* groups_ptr = nullptr;
            const u8* clusters_ptr = nullptr;
            const u8* verts_ptr = nullptr;
            const u8* tris_ptr = nullptr;
            if ((node_count > 0 && !c.read_bytes(nodes_ptr, (size_t)node_count * sizeof(cluster_dag::PackedHierarchyNode))) ||
                (group_count > 0 && !c.read_bytes(groups_ptr, (size_t)group_count * sizeof(cluster_dag::ClusterGroupWire))) ||
                (cluster_count > 0 && !c.read_bytes(clusters_ptr, (size_t)cluster_count * sizeof(cluster_dag::DagClusterWire))) ||
                (vert_count > 0 && !c.read_bytes(verts_ptr, (size_t)vert_count * sizeof(u32))) ||
                (tri_bytes > 0 && !c.read_bytes(tris_ptr, (size_t)tri_bytes * sizeof(u8))) ||
                c.p != payload_end) {
                errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_cdag_body",
                    "blob_read: CDAG array lengths mismatch section_byte_size", "blob_read"});
                return false;
            }

            out.cluster_dag_version = version;
            out.cluster_dag_flags   = flags;
            out.cluster_dag_max_depth = max_depth;
            std::memcpy(&out.cluster_dag_geometry_digest, digest_ptr, sizeof(u64));
            std::memcpy(out.cluster_dag_aabb_min, aabb_ptr, sizeof(f32) * 3);
            std::memcpy(out.cluster_dag_aabb_max, aabb_ptr + sizeof(f32) * 3, sizeof(f32) * 3);
            std::memcpy(out.cluster_dag_tri_buckets, bucket_ptr,
                        sizeof(u32) * cluster_dag::kTriBucketCount);
            out.cluster_dag_node_count     = node_count;
            out.cluster_dag_nodes          = reinterpret_cast<const cluster_dag::PackedHierarchyNode*>(nodes_ptr);
            out.cluster_dag_group_count    = group_count;
            out.cluster_dag_groups         = reinterpret_cast<const cluster_dag::ClusterGroupWire*>(groups_ptr);
            out.cluster_dag_cluster_count  = cluster_count;
            out.cluster_dag_clusters       = reinterpret_cast<const cluster_dag::DagClusterWire*>(clusters_ptr);
            out.cluster_dag_vertex_count   = vert_count;
            out.cluster_dag_vertices       = reinterpret_cast<const u32*>(verts_ptr);
            out.cluster_dag_triangle_bytes = tri_bytes;
            out.cluster_dag_triangles      = tris_ptr;
        }
    }

    cursor_in = c.p;
    return true;
}

u32 WalkSceneBlob(const scene_data& data,
                  const std::function<void(u32, const PackedMeshView&)>& visitor,
                  utl::vector<ErrorReport>& errors) {
    if (!data.buffer || data.buffer_size == 0) {
        errors.emplace_back(ErrorReport{Severity::Warning, "blob_read.empty_buffer",
            "blob_read: scene_data.buffer is empty", "blob_read"});
        return 0;
    }

    const u8* p   = data.buffer;
    const u8* end = data.buffer + data.buffer_size;
    u32 visited    = 0;

    cursor c{p, end};
    u32 lod_group_count = 0;
    if (!skip_scene_header(c, &lod_group_count, errors)) return 0;

    for (u32 lg = 0; lg < lod_group_count; ++lg) {
        const u32 mesh_count = skip_lod_group_header(c, nullptr, errors);
        if (mesh_count == u32_invalid_id) return visited;
        if (mesh_count > 1000000) {
            errors.emplace_back(ErrorReport{Severity::Error, "blob_read.bad_mesh_count",
                "blob_read: mesh_count unreasonably large", "blob_read"});
            return visited;
        }
        for (u32 m = 0; m < mesh_count; ++m) {
            PackedMeshView view;
            if (!ReadNextPackedMesh(c.p, end, view, errors)) return visited;
            visitor(visited, view);
            ++visited;
        }
    }

    return visited;
}

// ---- Phase 2 (M12.2): ReadSceneHeader ---------------------------------------

bool ReadSceneHeader(const u8*& cursor_in, const u8* end, SceneHeader& out,
                     utl::vector<ErrorReport>& errors) {
    cursor c{cursor_in, end};
    if (!read_scene_header(c, out, errors)) return false;
    // Cursor sits at the first lod_group's name_size u32 — ready for the
    // caller to iterate skip_lod_group_header + ReadNextPackedMesh.
    cursor_in = c.p;
    return true;
}

bool ReadSceneHeader(const scene_data& data, SceneHeader& out,
                     utl::vector<ErrorReport>& errors) {
    if (!data.buffer || data.buffer_size == 0) {
        errors.emplace_back(ErrorReport{Severity::Warning, "blob_read.empty_buffer",
            "blob_read: scene_data.buffer is empty", "blob_read"});
        return false;
    }
    const u8* p = data.buffer;
    const u8* end = data.buffer + data.buffer_size;
    return ReadSceneHeader(p, end, out, errors);
}

}  // namespace prism::tools::pipeline
