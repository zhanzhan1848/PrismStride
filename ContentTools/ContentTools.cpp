#include "ToolsCommon.h"
#include "Geometry.h"
#include "SkeletalTypes.h"
#include "GltfImporter.h"
#include "FbxImporter.h"
#include "../Engine/Utilities/Utilities.h"
#include "pipeline/Validator.h"
#include "pipeline/SceneBlobReader.h"
#include "pipeline/SceneBlobWriter.h"
#include "pipeline/PackedMeshDecoder.h"
#include "pipeline/AssetPipeline.h"
#include "common/ProcessableMesh.h"
#include "common/PipelineTypes.h"
#include "AIAssetPipelineParams.h"
#include "common/ErrorReport.h"
#include "../Engine/Utilities/IOStream.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cassert>

#include <cstring>
#include <iostream>
#include <string>
#include <utility>

// R8（Windows 首编）：strcasecmp/strncasecmp 是 POSIX（<strings.h>），MSVC 无此
// 符号（C3861）。映射到 MSVC CRT 等价物 _stricmp/_strnicmp（<string.h>，上面
// <cstring> 已含）。macOS/Linux 分支零改动（原符号直接可用）。
#if defined(_WIN32)
#define strcasecmp _stricmp
#define strncasecmp _strnicmp
#endif

// Phase 2 M12: ProcessAIAsset pipeline C ABI.
//
// ai_asset_pipeline_params is a POD wrapper consumed by the Editor via
// P/Invoke. Phase 1 ran validation-only (legacy import → blob round-trip).
// Phase 2 wires the module flags into pipeline::Run when ANY opt-in flag is
// on (repair / remesh / subdivide / uvatlas / derive / collision). Default
// path (no opt-in flags) preserves byte-identical legacy output.

namespace prism::tools {

// Forward-declared legacy importers (defined in FbxImporter.cpp /
// ObjImporter.cpp / GltfImporter.cpp). Same signature: (file, scene_data*,
// progress callback). Declared at file scope so the C ABI below can name them.
extern "C" void ImportFbx(const char* file, scene_data* data, void(*callback)(s32, s32));
extern "C" void ImportObjAPI(const char* file, scene_data* data, void(*callback)(s32, s32));
extern "C" void ImportGltfAPI(const char* file, scene_data* data, void(*callback)(s32, s32));

extern void ShutDownTextureTools();

// Detect file extension. Returns "fbx" / "obj" / "gltf" / "glb" / "" (unknown).
static std::string get_extension(const char* path) {
    if (!path) return "";
    std::string p{path};
    const size_t dot = p.find_last_of('.');
    if (dot == std::string::npos) return "";
    std::string ext = p.substr(dot + 1);
    for (char& c : ext) {
        if (c >= 'A' && c <= 'Z') c = c - 'A' + 'a';
    }
    return ext;
}

}  // namespace prism::tools


// Avalonia editor pipeline helpers (preserved from HEAD): model.json sidecar
// writer + path derivation used by CookMeshWithSettings / WriteModelSidecar.
namespace {

using namespace prism::tools;

void append_json_escaped(prism::utl::vector<char>& out, const std::string& s)
{
    out.emplace_back('"');
    for (char c : s)
    {
        switch (c)
        {
        case '"':  out.emplace_back('\\'); out.emplace_back('"'); break;
        case '\\': out.emplace_back('\\'); out.emplace_back('\\'); break;
        case '\b': out.emplace_back('\\'); out.emplace_back('b'); break;
        case '\f': out.emplace_back('\\'); out.emplace_back('f'); break;
        case '\n': out.emplace_back('\\'); out.emplace_back('n'); break;
        case '\r': out.emplace_back('\\'); out.emplace_back('r'); break;
        case '\t': out.emplace_back('\\'); out.emplace_back('t'); break;
        default:
            if (static_cast<unsigned char>(c) < 0x20)
            {
                char buf[8];
                int n = std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                for (int k = 0; k < n; ++k) out.emplace_back(buf[k]);
            }
            else
            {
                out.emplace_back(c);
            }
            break;
        }
    }
    out.emplace_back('"');
}

u32 write_model_sidecar(const u8* buffer, u32 buffer_size, const char* sidecar_path,
    const char* source_file, const char* mesh_file)
{
    if (!buffer || buffer_size == 0 || !sidecar_path) return 0;

    prism::utl::vector<submesh_meta> metas;
    prism::utl::vector<material_meta> materials;
    if (!extract_submesh_metadata(buffer, buffer_size, metas, &materials)) return 0;

    prism::utl::vector<char> json;
    json.reserve(256 + metas.size() * 96 + materials.size() * 96);

    const char* header =
        "{\n"
        "  \"version\": 1,\n"
        "  \"source\": ";
    for (const char* p = header; *p; ++p) json.emplace_back(*p);
    append_json_escaped(json, source_file ? source_file : "");
    json.emplace_back(',');
    json.emplace_back('\n');
    json.emplace_back(' ');
    json.emplace_back(' ');
    const char* mesh_field = "\"mesh\": ";
    for (const char* p = mesh_field; *p; ++p) json.emplace_back(*p);
    append_json_escaped(json, mesh_file ? mesh_file : "");
    json.emplace_back(',');
    json.emplace_back('\n');
    json.emplace_back(' ');
    json.emplace_back(' ');
    const char* materials_field = "\"materials\": [";
    for (const char* p = materials_field; *p; ++p) json.emplace_back(*p);
    json.emplace_back('\n');

    for (size_t i = 0; i < materials.size(); ++i)
    {
        const material_meta& mat = materials[i];
        json.emplace_back(' ');
        json.emplace_back(' ');
        json.emplace_back(' ');
        json.emplace_back(' ');
        const char* mat_hdr = "{\"name\": ";
        for (const char* p = mat_hdr; *p; ++p) json.emplace_back(*p);
        append_json_escaped(json, mat.name);

        const char* mat_diff = ", \"diffuse\": ";
        for (const char* p = mat_diff; *p; ++p) json.emplace_back(*p);
        append_json_escaped(json, mat.diffuse_texture);

        const char* mat_norm = ", \"normal\": ";
        for (const char* p = mat_norm; *p; ++p) json.emplace_back(*p);
        append_json_escaped(json, mat.normal_texture);

        const char* mat_orm = ", \"orm\": ";
        for (const char* p = mat_orm; *p; ++p) json.emplace_back(*p);
        append_json_escaped(json, mat.surface.orm_texture);

        json.emplace_back('}');
        if (i + 1 < materials.size())
        {
            json.emplace_back(',');
        }
        json.emplace_back('\n');
    }

    json.emplace_back(' ');
    json.emplace_back(' ');
    const char* materials_footer = "],\n";
    for (const char* p = materials_footer; *p; ++p) json.emplace_back(*p);

    json.emplace_back(' ');
    json.emplace_back(' ');
    const char* sub_field = "\"submeshes\": [";
    for (const char* p = sub_field; *p; ++p) json.emplace_back(*p);
    json.emplace_back('\n');

    for (size_t i = 0; i < metas.size(); ++i)
    {
        const submesh_meta& m = metas[i];
        json.emplace_back(' ');
        json.emplace_back(' ');
        json.emplace_back(' ');
        json.emplace_back(' ');
        const char* item_hdr = "{\"name\": ";
        for (const char* p = item_hdr; *p; ++p) json.emplace_back(*p);
        append_json_escaped(json, m.name);

        const char* rest =
            ", \"lod_id\": ";
        for (const char* p = rest; *p; ++p) json.emplace_back(*p);

        char num[32];
        int n;

        n = std::snprintf(num, sizeof(num), "%u", m.lod_id);
        for (int k = 0; k < n; ++k) json.emplace_back(num[k]);

        const char* rest2 = ", \"lod_index\": ";
        for (const char* p = rest2; *p; ++p) json.emplace_back(*p);
        n = std::snprintf(num, sizeof(num), "%u", m.lod_index);
        for (int k = 0; k < n; ++k) json.emplace_back(num[k]);

        const char* rest3 = ", \"mesh_index\": ";
        for (const char* p = rest3; *p; ++p) json.emplace_back(*p);
        n = std::snprintf(num, sizeof(num), "%u", m.mesh_index);
        for (int k = 0; k < n; ++k) json.emplace_back(num[k]);

        const char* rest4 = ", \"material_index\": ";
        for (const char* p = rest4; *p; ++p) json.emplace_back(*p);
        n = std::snprintf(num, sizeof(num), "%u", m.material_idx);
        for (int k = 0; k < n; ++k) json.emplace_back(num[k]);

        const char* rest5 = ", \"vertex_count\": ";
        for (const char* p = rest5; *p; ++p) json.emplace_back(*p);
        n = std::snprintf(num, sizeof(num), "%u", m.num_vertices);
        for (int k = 0; k < n; ++k) json.emplace_back(num[k]);

        const char* rest6 = ", \"index_count\": ";
        for (const char* p = rest6; *p; ++p) json.emplace_back(*p);
        n = std::snprintf(num, sizeof(num), "%u", m.num_indices);
        for (int k = 0; k < n; ++k) json.emplace_back(num[k]);

        json.emplace_back('}');
        if (i + 1 < metas.size())
        {
            json.emplace_back(',');
        }
        json.emplace_back('\n');
    }

    json.emplace_back(' ');
    json.emplace_back(' ');
    const char* footer = "]\n}\n";
    for (const char* p = footer; *p; ++p) json.emplace_back(*p);

    FILE* f = std::fopen(sidecar_path, "wb");
    if (!f) return 0;
    size_t w = std::fwrite(json.data(), 1, json.size(), f);
    std::fclose(f);

    return (w == json.size()) ? 1u : 0u;
}

void derive_sidecar_path(const char* mesh_path, char* out, size_t out_size)
{
    assert(mesh_path && out && out_size > 0);
    const char* dot = std::strrchr(mesh_path, '.');
    size_t base = dot ? static_cast<size_t>(dot - mesh_path) : std::strlen(mesh_path);
    const char* suffix = ".model.json";
    const size_t slen = std::strlen(suffix);
    if (base + slen + 1 > out_size)
    {
        out[0] = '\0';
        return;
    }
    std::memcpy(out, mesh_path, base);
    std::memcpy(out + base, suffix, slen);
    out[base + slen] = '\0';
}

} // namespace sidecar-helpers

namespace {

using namespace prism;
using namespace prism::tools;
using namespace prism::tools::pipeline;

// Match Geometry.cpp::pack_data's allocator (CoTaskMemAlloc on MSVC, malloc
// elsewhere). Editor frees via Marshal.FreeCoTaskMem (Win) / free (other).
// Must match exactly so the Editor's free pairs with our alloc.
void free_scene_buffer(scene_data* sd) {
    if (!sd || !sd->buffer) return;
#if defined(_MSC_VER)
    CoTaskMemFree(sd->buffer);
#else
    std::free(sd->buffer);
#endif
    sd->buffer = nullptr;
    sd->buffer_size = 0;
}

u8* alloc_scene_buffer(size_t bytes) {
#if defined(_MSC_VER)
    return (u8*)CoTaskMemAlloc(bytes);
#else
    return (u8*)std::malloc(bytes);
#endif
}

// free_scene_buffer_ptr: free a raw pointer that alloc_scene_buffer returned.
// Kept separate from free_scene_buffer(scene_data*) so the alloc/swap path
// can free a half-built buffer without the scene_data* wrapper.
void free_scene_buffer_ptr(u8* buf) {
    if (!buf) return;
#if defined(_MSC_VER)
    CoTaskMemFree(buf);
#else
    std::free(buf);
#endif
}

// The POD uses 0 as the universal "use module default" sentinel — when
// caller leaves a field at 0, this function leaves the corresponding
// cfg.* field at its pipeline::Config default. Non-zero caller values
// override. Saves the C# editor from mirroring every pipeline default.
void ConfigurePipelineFromPOD(const ai_asset_pipeline_params& p, Config& cfg) {
    cfg.enable_repair    = p.enable_repair != 0;
    cfg.enable_remesh    = p.enable_remesh != 0;
    cfg.enable_subdivide = p.enable_subdivide != 0;
    cfg.enable_uvatlas   = p.enable_uvatlas != 0;
    cfg.enable_collision = p.enable_collision != 0;
    cfg.enable_derive    = p.enable_derive != 0;
    cfg.auto_derive_after_subdivide = p.auto_derive_after_subdivide != 0;

    cfg.enable_lod     = p.enable_lod != 0;
    cfg.enable_meshlet = p.enable_meshlet != 0;

    cfg.subdivide_params.scheme =
        (p.subdivide_scheme == 1) ? subdivide::Scheme::CatmullClark
                                  : subdivide::Scheme::Loop;
    if (p.subdivide_levels > 0) {
        cfg.subdivide_params.levels = p.subdivide_levels;
    }

    // Caller 0 for derive_normal_mode casts to Faceted (hard-edge mode,
    // duplicates verts) — NOT AreaWeighted which is Config's actual default.
    // Caller who wants AreaWeighted must send 2. Documented in POD struct.
    cfg.derive_params.normal_mode =
        (derive::NormalMode)p.derive_normal_mode;
    cfg.derive_params.tangent_mode =
        (derive::TangentMode)p.derive_tangent_mode;
    if (p.derive_faceted_angle_deg > 0.f) {
        cfg.derive_params.faceted_angle_degrees = p.derive_faceted_angle_deg;
    }

    if (p.target_edge_length > 0.f) {
        cfg.remesh_params.target_edge_length = p.target_edge_length;
    }
    if (p.remesh_iterations > 0) {
        cfg.remesh_params.iterations = p.remesh_iterations;
    }
    if (p.remesh_mode <= static_cast<u8>(remesh::Mode::Decimate)) {
        cfg.remesh_params.mode = static_cast<remesh::Mode>(p.remesh_mode);
    }
    if (p.remesh_auto_subdiv > 0) {
        cfg.remesh_params.auto_subdiv = p.remesh_auto_subdiv;
    }
    if (p.remesh_adaptive_approx_error > 0.f) {
        cfg.remesh_params.adaptive_approx_error = p.remesh_adaptive_approx_error;
    }
    if (p.remesh_ratio > 0.f) {
        cfg.remesh_params.ratio = p.remesh_ratio;
    }
    if (p.remesh_use_projection) {
        cfg.remesh_params.use_projection = true;
    }

    if (p.repair_ops != 0) {
        cfg.repair_params.ops = p.repair_ops;
    }
    if (p.repair_stitch_distance > 0.f) {
        cfg.repair_params.stitch_distance = p.repair_stitch_distance;
    }
    // ABI trap: repair::Params::max_hole_size=0 means "unlimited" per
    // repair.h. Our POD's 0-sentinel collides with that. Callers get the
    // Config default (30) by sending 0; send a positive value to cap;
    // "unlimited" is no longer reachable through the ABI (caller should
    // set a very large value). Documented in POD struct.
    if (p.repair_max_hole_size > 0) {
        cfg.repair_params.max_hole_size = p.repair_max_hole_size;
    }
    if (p.repair_orient_outward) {
        cfg.repair_params.orient_outward = true;
    }

    if (p.uvatlas_target_purpose <= static_cast<u8>(UVSetPurpose::Detail)) {
        cfg.uvatlas_params.target_purpose =
            static_cast<UVSetPurpose>(p.uvatlas_target_purpose);
    }
    if (p.uvatlas_max_chart_count > 0) {
        cfg.uvatlas_params.max_chart_count = p.uvatlas_max_chart_count;
    }
    if (p.uvatlas_gutter > 0.f) {
        cfg.uvatlas_params.gutter = p.uvatlas_gutter;
    }
    if (p.uvatlas_stretch_optimization) {
        cfg.uvatlas_params.stretch_optimization = true;
    }
    if (p.uvatlas_strict_unique_pack) {
        cfg.uvatlas_params.strict_unique_pack = true;
    }
    if (p.uvatlas_resolution_hint > 0) {
        cfg.uvatlas_params.resolution_hint = p.uvatlas_resolution_hint;
    }
    if (p.uvatlas_texels_per_unit > 0.f) {
        cfg.uvatlas_params.texels_per_unit = p.uvatlas_texels_per_unit;
    }
    if (p.uvatlas_use_input_uvs_as_hint) {
        cfg.uvatlas_params.use_input_uvs_as_hint = true;
    }

    if (p.lod_ratio > 0.f) {
        cfg.lod_params.ratio = p.lod_ratio;
    }
    if (p.lod_target_error > 0.f) {
        cfg.lod_params.target_error = p.lod_target_error;
    }
    if (p.lod_max_levels > 0) {
        cfg.lod_params.max_levels = p.lod_max_levels;
    }
    if (p.lod_lock_borders) {
        cfg.lod_params.lock_borders = true;
    }
    if (p.lod_optimize_vcache) {
        cfg.lod_params.optimize_vcache = true;
    }
    if (p.min_vertices_for_lod > 0) {
        cfg.min_vertices_for_lod = p.min_vertices_for_lod;
    }

    if (p.meshlet_max_vertices > 0) {
        cfg.meshlet_params.max_vertices = p.meshlet_max_vertices;
    }
    if (p.meshlet_max_triangles > 0) {
        cfg.meshlet_params.max_triangles = p.meshlet_max_triangles;
    }
    if (p.meshlet_cone_weight > 0.f) {
        cfg.meshlet_params.cone_weight = p.meshlet_cone_weight;
    }
    if (p.meshlet_optimize_vcache) {
        cfg.meshlet_params.optimize_vcache = true;
    }
    if (p.meshlet_compute_bounds) {
        cfg.meshlet_params.compute_bounds = true;
    }

    if (p.collision_max_hulls > 0) {
        cfg.collision_params.max_hulls = p.collision_max_hulls;
    }
    if (p.collision_voxel_resolution > 0) {
        cfg.collision_params.voxel_resolution = p.collision_voxel_resolution;
    }
    if (p.collision_auto_resolution) {
        cfg.collision_params.auto_resolution = true;
    }
    if (p.collision_max_concavity > 0.f) {
        cfg.collision_params.max_concavity = p.collision_max_concavity;
    }
    if (p.collision_max_vertices_per_hull > 0) {
        cfg.collision_params.max_vertices_per_hull = p.collision_max_vertices_per_hull;
    }
    if (p.collision_pca) {
        cfg.collision_params.pca = true;
    }
    if (p.collision_plane_downsampling > 0) {
        cfg.collision_params.plane_downsampling = p.collision_plane_downsampling;
    }
    if (p.collision_convexhull_downsampling > 0) {
        cfg.collision_params.convexhull_downsampling = p.collision_convexhull_downsampling;
    }

    cfg.enable_sdf = p.enable_sdf != 0;
    cfg.enable_card_bake = p.enable_card_bake != 0;
    if (p.sdf_grid_resolution > 0) {
        cfg.sdf_params.resolution = p.sdf_grid_resolution;
    }
}

// True when any opt-in module flag is set (excludes lod/meshlet defaults).
// Phase 2 contract: byte-identical legacy output when this is false.
bool any_opt_in_module_on(const ai_asset_pipeline_params& p) {
    return p.enable_repair || p.enable_remesh || p.enable_subdivide ||
           p.enable_uvatlas || p.enable_derive || p.enable_collision ||
           p.enable_sdf || p.enable_card_bake;
}

// Re-run pipeline::Run on the imported blob, replacing `p->out_data` with
// a freshly encoded buffer. Returns true on success. On failure, leaves
// `p->out_data` unchanged and emits warnings via cerr (caller still validates
// the original buffer).
bool run_pipeline_and_reencode(ai_asset_pipeline_params* p) {
    // Step 1: decode the legacy blob into ProcessableScene IR.
    ProcessableScene scene;
    prism::utl::vector<ErrorReport> decode_errs;
    if (!DecodeScene(*p->out_data, scene, decode_errs)) {
        std::cerr << "ProcessAIAsset: DecodeScene failed; falling back to legacy buffer\n";
        for (const auto& e : decode_errs) {
            std::cerr << "  " << (e.severity == Severity::Error ? "ERROR" : "WARN")
                      << " " << e.code << ": " << e.message << "\n";
        }
        return false;
    }

    // Step 2: configure + run pipeline.
    Config cfg;
    ConfigurePipelineFromPOD(*p, cfg);
    Result result;
    // scene is moved-in; pipeline mutates it in place.
    Run(std::move(scene), cfg, result);

    // Step 3: re-encode. AssetPipeline places one PackedMesh per (lod, mesh).
    // Re-serialize into a single lod_group containing all of them.
    const size_t new_size = GetSceneSize(result.scene.name,
                                         result.scene.materials,
                                         result.packed);
    if (new_size == 0) {
        std::cerr << "ProcessAIAsset: GetSceneSize returned 0\n";
        return false;
    }
    u8* new_buffer = alloc_scene_buffer(new_size);
    if (!new_buffer) {
        std::cerr << "ProcessAIAsset: alloc failed for " << new_size << " bytes\n";
        return false;
    }
    prism::utl::blob_stream_writer blob{new_buffer, new_size};
    SerializeScene(result.scene.name, result.scene.materials,
                   result.packed, blob);
    if (blob.position() != new_buffer + new_size) {
        std::cerr << "ProcessAIAsset: SerializeScene wrote "
                  << (blob.position() - new_buffer) << " bytes, expected "
                  << new_size << "\n";
        free_scene_buffer_ptr(new_buffer);
        return false;
    }

    // Step 4: swap. Free the OLD buffer (Editor handed us ownership via
    // p->out_data, legacy import allocated via pack_data).
    free_scene_buffer(p->out_data);
    p->out_data->buffer = new_buffer;
    p->out_data->buffer_size = (u32)new_size;
    return true;
}

}  // namespace

EDITOR_INTERFACE void ProcessSceneData(ai_asset_pipeline_params* p);

EDITOR_INTERFACE void ProcessAIAsset(ai_asset_pipeline_params* p)
{
    using namespace prism::tools;
    assert(p && p->input_path && p->out_data);

    // Step 1: legacy import — fills p->out_data with the canonical
    // scene_data.buffer layout (the byte format 4 downstream readers depend
    // on). Phase 1 keeps this as the parsing source of truth.
    const std::string ext = get_extension(p->input_path);
    if (ext == "fbx") {
        ImportFbx(p->input_path, p->out_data, nullptr);
    } else if (ext == "obj") {
        ImportObjAPI(p->input_path, p->out_data, nullptr);
    } else if (ext == "gltf" || ext == "glb") {
        ImportGltfAPI(p->input_path, p->out_data, nullptr);
    } else {
        std::cerr << "ProcessAIAsset: unsupported extension '" << ext << "'\n";
        return;
    }

    if (!p->out_data->buffer || p->out_data->buffer_size == 0) return;

    ProcessSceneData(p);
}

// Process an already serialized scene_data blob. This is used to repair old
// .model/.bin assets whose source FBX is unavailable.
EDITOR_INTERFACE void ProcessSceneData(ai_asset_pipeline_params* p)
{
    using namespace prism::tools;
    assert(p && p->out_data && p->out_data->buffer && p->out_data->buffer_size > 0);

    // If any opt-in module is on, decode →
    // pipeline::Run → re-encode. Default path (no opt-in flags) keeps the
    // legacy byte-identical buffer.
    if (any_opt_in_module_on(*p)) {
        run_pipeline_and_reencode(p);
        // On failure: legacy buffer is preserved; we still validate below.
    }

    // Validate the produced blob round-trips through the new
    // pipeline's SceneBlobReader.
    prism::utl::vector<ErrorReport> errs;
    pipeline::ValidationReport report;
    pipeline::ValidateSceneBlob(*p->out_data, report, errs);

    p->mesh_count          = report.mesh_count;
    p->meshlet_count       = report.meshlet_count;
    p->validation_errors   = report.total_errors;
    p->validation_warnings = report.total_warnings;
}

EDITOR_INTERFACE void ShutDownContentTools()
{
	using namespace prism::tools;
	ShutDownTextureTools();
}

EDITOR_INTERFACE u32 CookMeshWithSettings(const char* input, const char* output,
	f32 smoothing_angle,
	u8 calculate_normals, u8 calculate_tangents,
	u8 reverse_handedness, u8 import_embedded_textures,
	u8 import_animations, u8 coalesce_meshes)
{
	using namespace prism::tools;

	if (!input || !output) return 0;

	const char* ext = strrchr(input, '.');
	if (!ext) return 0;

	scene_data data{};
	data.settings.smoothing_angle = smoothing_angle;
	data.settings.calculate_normals = calculate_normals;
	data.settings.calculate_tangents = calculate_tangents;
	data.settings.reverse_handedness = reverse_handedness;
	data.settings.import_embedded_textures = import_embedded_textures;
	data.settings.import_animations = import_animations;
	data.settings.coalesce_meshes = coalesce_meshes;

	if (strcasecmp(ext, ".fbx") == 0)
	{
		ImportFbx(input, &data, nullptr);
	}
	else if (strcasecmp(ext, ".obj") == 0)
	{
		ImportObjAPI(input, &data, nullptr);
	}
	else if (strcasecmp(ext, ".gltf") == 0 || strcasecmp(ext, ".glb") == 0)
	{
		ImportGltfAPI(input, &data, nullptr);
	}
	else
	{
		return 0;
	}

	if (!data.buffer || data.buffer_size == 0) return 0;

	FILE* f = std::fopen(output, "wb");
	if (!f)
	{
		std::free(data.buffer);
		return 0;
	}

	size_t written = std::fwrite(data.buffer, 1, data.buffer_size, f);
	std::fclose(f);

	if (written == data.buffer_size)
	{
		char sidecar_path[1024];
		derive_sidecar_path(output, sidecar_path, sizeof(sidecar_path));
		if (sidecar_path[0] != '\0')
		{
			write_model_sidecar(data.buffer, data.buffer_size, sidecar_path, input, output);
		}
	}

	std::free(data.buffer);

	return (written == data.buffer_size) ? 1u : 0u;
}

EDITOR_INTERFACE u32 CookMesh(const char* input, const char* output)
{
	return CookMeshWithSettings(input, output,
		178.0f, 1, 1, 0, 0, 0, 1);
}

// CookMeshWithPipeline: Phase 2 M13 entry point. C# editor's import dialog
// calls this with a fully-populated ai_asset_pipeline_params (built from
// GeometryImportSettings). It runs ProcessAIAsset (FBX/OBJ parse + optional
// pipeline re-encode), then writes the result blob to `output` and writes
// the .model.json sidecar. Returns 1 on success, 0 on failure.
//
// With all pipeline flags zero this produces a byte-identical legacy output.
EDITOR_INTERFACE u32 CookMeshWithPipeline(const char* input, const char* output,
                                          ai_asset_pipeline_params* params)
{
	using namespace prism::tools;

	if (!input || !output || !params) return 0;

	scene_data data{};
	data.settings.smoothing_angle          = params->legacy_smoothing_angle;
	data.settings.calculate_normals        = params->legacy_calculate_normals;
	data.settings.calculate_tangents       = params->legacy_calculate_tangents;
	data.settings.reverse_handedness       = params->legacy_reverse_handedness;
	data.settings.import_embedded_textures = params->legacy_import_embedded_textures;
	data.settings.import_animations        = params->legacy_import_animations;
	data.settings.coalesce_meshes          = params->legacy_coalesce_meshes;

	params->input_path = input;
	params->out_data   = &data;

	ProcessAIAsset(params);

	if (!data.buffer || data.buffer_size == 0) return 0;

	FILE* f = std::fopen(output, "wb");
	if (!f)
	{
		std::free(data.buffer);
		return 0;
	}

	size_t written = std::fwrite(data.buffer, 1, data.buffer_size, f);
	std::fclose(f);

	if (written == data.buffer_size)
	{
		char sidecar_path[1024];
		derive_sidecar_path(output, sidecar_path, sizeof(sidecar_path));
		if (sidecar_path[0] != '\0')
		{
			write_model_sidecar(data.buffer, data.buffer_size, sidecar_path, input, output);
		}
	}

	std::free(data.buffer);

	return (written == data.buffer_size) ? 1u : 0u;
}

EDITOR_INTERFACE u32 WriteModelSidecar(const char* cooked_mesh_path, const char* sidecar_path)
{
	using namespace prism::tools;

	if (!cooked_mesh_path || !sidecar_path) return 0;

	FILE* f = std::fopen(cooked_mesh_path, "rb");
	if (!f) return 0;
	std::fseek(f, 0, SEEK_END);
	long size = std::ftell(f);
	std::fseek(f, 0, SEEK_SET);
	if (size <= 0)
	{
		std::fclose(f);
		return 0;
	}

	prism::utl::vector<u8> buffer;
	buffer.resize(static_cast<u32>(size));
	size_t r = std::fread(buffer.data(), 1, buffer.size(), f);
	std::fclose(f);
	if (r != buffer.size()) return 0;

	return write_model_sidecar(buffer.data(), buffer.size(), sidecar_path, "", cooked_mesh_path);
}

// -----------------------------------------------------------------------------
// character-animation S1（2026-12-07）：角色 cook 入口。一次导入产出四件套
// <prefix>.mesh / .model.json / .skel / .anims（契约见
// Docs/reports/production/character-animation/S1/scope-and-contracts.md）。
// 任何骨骼化导入失败：写 <prefix>.skel.report.json（结构化错误码 + 定位）并
// 返回 0，绝不静默按静态网格产出。
// -----------------------------------------------------------------------------
EDITOR_INTERFACE u32 CookCharacter(const char* input, const char* output_prefix)
{
	using namespace prism::tools;

	if (!input || !output_prefix) return 0;

	const char* ext = strrchr(input, '.');
	if (!ext) return 0;

	skeletal_import_result result{};
	if (strcasecmp(ext, ".fbx") == 0)
	{
		ImportFbxSkeletal(input, &result, nullptr);
	}
	else if (strcasecmp(ext, ".gltf") == 0 || strcasecmp(ext, ".glb") == 0)
	{
		ImportGltfSkeletal(input, &result, nullptr);
	}
	else
	{
		return 0;
	}

	// 报告路径（成功与失败都写，供编辑器导入报告面板读取）
	char report_path[1024];
	snprintf(report_path, sizeof(report_path), "%s.skel.report.json", output_prefix);

	if (result.error.code != 0)
	{
		FILE* rf = std::fopen(report_path, "wb");
		if (rf)
		{
			std::fprintf(rf,
				"{\"ok\": false, \"errorCode\": %u, \"location\": \"%s\", \"message\": \"%s\"}\n",
				result.error.code, result.error.location, result.error.message);
			std::fclose(rf);
		}
		skeletal_import_result_clear(result);
		return 0;
	}

	// mesh blob + sidecar
	{
		FILE* f = std::fopen((std::string(output_prefix) + ".mesh").c_str(), "wb");
		if (!f)
		{
			skeletal_import_result_clear(result);
			return 0;
		}
		const size_t written = std::fwrite(result.mesh_blob, 1, result.mesh_blob_size, f);
		std::fclose(f);
		if (written != result.mesh_blob_size)
		{
			skeletal_import_result_clear(result);
			return 0;
		}
		char sidecar_path[1024];
		derive_sidecar_path((std::string(output_prefix) + ".mesh").c_str(),
			sidecar_path, sizeof(sidecar_path));
		if (sidecar_path[0] != '\0')
		{
			write_model_sidecar(result.mesh_blob, result.mesh_blob_size,
				sidecar_path, input, (std::string(output_prefix) + ".mesh").c_str());
		}
	}
	// .skel / .anims
	{
		FILE* f = std::fopen((std::string(output_prefix) + ".skel").c_str(), "wb");
		if (f)
		{
			std::fwrite(result.skeleton_blob, 1, result.skeleton_blob_size, f);
			std::fclose(f);
		}
	}
	{
		FILE* f = std::fopen((std::string(output_prefix) + ".anims").c_str(), "wb");
		if (f)
		{
			std::fwrite(result.animations_blob, 1, result.animations_blob_size, f);
			std::fclose(f);
		}
	}

	// 报告：从 blob 头部提取关节摘要（格式自解析，契约 §3/§4）
	u32 joint_count{ 0 };
	u32 skin_vertex_count{ 0 };
	u32 clip_count{ 0 };
	{
		const u8* skel{ result.skeleton_blob };
		if (result.skeleton_blob_size >= 16)
		{
			u32 pos{ 8 };	// magic|version 已跳过
			memcpy(&joint_count, skel + pos, 4); pos += 4;
			u32 name_table_size{ 0 };
			memcpy(&name_table_size, skel + pos, 4); pos += 4;
			pos += name_table_size;
			// 跳过关节记录段（每条：name_off|parent|trans3|rot4|scale3|ibm16
			// = 4+4+12+16+12+64 = 112B）——此前漏跳，skinVertices 从关节记录
			// 中间读出恒为垃圾/0（2026-12-09 修复；bar 夹具未暴露因 e2e 断言
			// 不走报告该字段）。
			pos += joint_count * 112u;
			if (result.skeleton_blob_size > pos + 8)
			{
				pos += 4;	// skin_count（=1）
				pos += 4;	// mesh_name_offset
				memcpy(&skin_vertex_count, skel + pos, 4);
			}
		}
		if (result.animations_blob_size >= 12)
		{
			memcpy(&clip_count, result.animations_blob + 8, 4);
		}
	}
	{
		FILE* rf = std::fopen(report_path, "wb");
		if (rf)
		{
			std::fprintf(rf,
				"{\"ok\": true, \"joints\": %u, \"skinVertices\": %u, \"clips\": %u, "
				"\"meshBytes\": %u, \"skelBytes\": %u, \"animsBytes\": %u}\n",
				joint_count, skin_vertex_count, clip_count,
				result.mesh_blob_size, result.skeleton_blob_size, result.animations_blob_size);
			std::fclose(rf);
		}
	}

	skeletal_import_result_clear(result);
	return 1u;
}
