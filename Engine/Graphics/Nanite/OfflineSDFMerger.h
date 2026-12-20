#pragma once

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include <string>

namespace prism::graphics::nanite {

// Loads per-mesh offline SDF data from a pipeline model file, merges all
// mesh-level SDFs into a single high-resolution global SDF volume (384³),
// and uploads it as an R16F Texture3D for SDF visualization and GI tracing.
//
// Two encodings exist for the per-mesh u16 data (ContentTools/common/SDF.cpp):
//   - signed (Sponza_pipeline_signed_v5+): fast-winding-number inside bake,
//     packed as pack_float<16>(signedDist + max_dim, 0, 2*max_dim) —
//     negative inside, positive outside. The merge min()s signed distances,
//     but negatives deeper than 8 global voxels flip positive (hollow-
//     architecture sign repair — see SampleMeshSDF): building-scale shells
//     geometrically enclose room air, and an unclamped min() poisons every
//     cavity probe. The result is a signed Mesh DF with a thin negative
//     skin under every surface: relaxed tracers can no longer overstep
//     thin walls (overshoot lands negative and still registers a hit)
//     while open-air probes sample positive distances.
//   - unsigned (legacy Sponza_pipeline.model, pre 2026-08-14 bakes):
//     packed as pack_float<16>(dist, 0, max_dim). Merge takes the min
//     positive distance.
// The disk cache records the encoding in its header (PGSDFC02) so a stale
// cache can never feed the wrong field semantics to the tracers.
class OfflineSDFMerger {
public:
    static constexpr u32 GLOBAL_RES = 384;

    struct MeshSDF {
        std::string source_name;    // CPU diagnostic identity; not a GPU/asset layout
        u32  resolution[3];
        f32  bounds_min[3];
        f32  bounds_max[3];
        f32  max_dim;               // scale factor used during baking
        utl::vector<u16> data;      // distance, packed as u16 (encoding per signed_encoding_)
        utl::vector<u8>  voxels;    // 255 = near surface / inside
    };

    OfflineSDFMerger() = default;
    ~OfflineSDFMerger();

    // Parse the pipeline model file and extract all LOD0 mesh SDF data.
    // signed_encoding selects the u16 decode (see class comment). Returns
    // the number of meshes with SDF data loaded.
    u32 LoadFromPipelineModel(const char* filePath, bool signed_encoding = true);

    // 2026-09-10 M3-A1: rewrite every LOD0 SDF section of a pipeline model
    // with a sign-aware 6-direction distance propagation applied to its
    // stored field. The v5-era bake clamped air beyond the 3³ closest-point
    // search to max_dim — the stored field was skin+clamp, not a distance
    // field (tracers tunnelled through thin slabs / escaped through walls).
    // Copies all other bytes verbatim; section sizes are unchanged. Returns
    // the number of sections rebaked.
    static u32 RebakePerMeshSDF(const char* inPath, const char* outPath);

    // Encoding this merger instance decodes/bakes with (set by LoadFromPipelineModel).
    bool IsSignedEncoding() const { return signed_encoding_; }

    // Merge all per-mesh SDFs into a single 384³ global volume and upload
    // to GPU as an R16F Texture3D. Must be called after LoadFromPipelineModel.
    // When cachePath is non-null the merged volume is written there so later
    // runs can skip the multi-minute merge via LoadFromCache.
    bool BuildAndUpload(rhi::RHIDeviceBase* device, const char* cachePath = nullptr);

    // Load a previously cached merged volume (written by BuildAndUpload) and
    // upload it — no pipeline model parse, no merge. Returns false when the
    // cache is missing/stale (caller should fall back to the slow path).
    bool LoadFromCache(rhi::RHIDeviceBase* device, const char* cachePath);
    // Opt-in experimental RG16F: R retains scalar marching field, G is
    // mesh-supported hit evidence (65504 means unknown). Separate cache magic.
    void EnableHitEvidence() { hit_evidence_ = true; }
    // Default-off encoding experiment. Separate scalar cache magic; cannot
    // combine with hit-evidence caches. Grid bounds stay unchanged.
    void EnableGeometryDistanceDecode() { geometry_decode_ = true; }
    // Read-only replay of current merge candidates at the eight cached
    // texels around triangle-audited hit points. Requires loaded mesh SDFs;
    // does not upload, rebuild or modify either model or cache.
    bool AuditCachePoints(const char* raysCsv, const char* cachePath, const char* outputCsv) const;
    // Exact integer voxels (CSV id,gx,gy,gz), no interpolation/filtering.
    // Read-only scalar cache/model replay plus all participating candidates.
    bool AuditCacheVoxels(const char* voxelsCsv, const char* cachePath, const char* outputCsv) const;
    // CPU-only fixed-origin ray experiment: cached scalar marching lower
    // bound versus independently replayed, mesh-supported hit evidence.
    bool AuditTraceEvidence(const char* raysCsv, const char* cachePath, const char* outputCsv) const;

    // --- Accessors (valid after BuildAndUpload) ---
    rhi::ResourceHandle GetTexture() const { return global_sdf_texture_; }
    const math::v3&     GetOrigin()  const { return origin_; }
    const math::v3&     GetExtent()  const { return extent_; }
    f32                  GetVoxelSize() const { return voxel_size_; }
    u32                  GetResolution() const { return GLOBAL_RES; }
    bool                 IsValid() const { return global_sdf_texture_ != rhi::handles::INVALID_RESOURCE; }

private:
    utl::vector<MeshSDF> mesh_sdfs_;
    bool signed_encoding_{true};
    bool hit_evidence_{false};
    bool geometry_decode_{false};
    math::v3 origin_{0, 0, 0};
    math::v3 extent_{0, 0, 0};
    f32      voxel_size_{0};
    rhi::ResourceHandle global_sdf_texture_{rhi::handles::INVALID_RESOURCE};
    rhi::RHIDeviceBase* device_{nullptr};

    // Trilinear sample of a mesh SDF at a local-space position.
    // Returns signed distance (negative inside, positive outside).
    f32 SampleMeshSDF(const MeshSDF& sdf, f32 lx, f32 ly, f32 lz) const;

    // Shared upload path for merged volumes (BuildAndUpload/LoadFromCache).
    // data layout: z-major res³ u16 half-floats, matching the staging copy.
    bool UploadGlobal(rhi::RHIDeviceBase* device, const u16* data);
};

} // namespace prism::graphics::nanite
