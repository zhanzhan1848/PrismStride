#pragma once

// AssetPipeline: Phase 1 orchestration layer.
//
// Module order (fixed in Phase 1, DAG in Phase 2):
//   repair -> remesh -> subdivide -> derive -> uvatlas -> lod -> meshlet
//   -> (sdf) -> SceneBlobWriter.
// Each module is gated by an enable flag in pipeline::Config. The default
// config matches Phase 1's primary use case: lod + meshlet on, others off.
//
// derive_attributes is auto-cascaded after subdivide when
// `auto_derive_after_subdivide` is true (the default) and subdivide ran.
// This exists because subdivide emits zeroed normals/tangents on new verts
// (Subdivide.h:8-13); the cascade gives callers "subdivide just works"
// behavior without forcing them to remember the derive step. Set
// `auto_derive_after_subdivide=false` to opt out, or `enable_derive=true`
// to run derive standalone (independent of subdivide).
//
// collision (VHACD) runs in parallel with the blob-writing path — its
// output stays in Result.hulls and never enters scene_data.buffer (Phase 1
// has no engine-side consumer).

#include "common/ProcessableMesh.h"
#include "common/PipelineTypes.h"
#include "common/ErrorReport.h"
#include "common/SDF.h"
#include "modules/repair/Repair.h"
#include "modules/remesh/Remesh.h"
#include "modules/subdivide/Subdivide.h"
#include "modules/derive_attributes/DeriveAttributes.h"
#include "modules/uvatlas/UvAtlas.h"
#include "modules/lod/Lod.h"
#include "modules/meshlet/Meshlet.h"
#include "modules/cluster_dag/ClusterDag.h"
#include "modules/collision/Collision.h"

namespace prism::tools::pipeline {

// Per-mesh enable flags + per-module params. Defaults match the Phase 1
// "AssetPipeline default": only lod + meshlet on. Repair/remesh/subdivide/
// uvatlas are off because they're geometry-quality knobs the caller must
// opt into per asset.
struct Config {
    bool                    enable_repair{false};
    // remesh defaults ON: uses split-only long-edge bisection (no collapse),
    // which breaks giant triangles (walls, floors) into smaller pieces without
    // losing any existing detail. Smart-skip (max_edge / bbox_diag < 0.2)
    // skips meshes that are already well-tessellated.
    bool                    enable_remesh{true};
    bool                    enable_subdivide{false};
    bool                    enable_derive{false};  // standalone derive (independent of subdivide cascade)
    bool                    auto_derive_after_subdivide{true};  // auto-cascade derive after subdivide runs
    bool                    enable_uvatlas{false};
    bool                    enable_lod{true};
    bool                    enable_meshlet{true};
    bool                    enable_collision{false};
    bool                    enable_sdf{false};  // Phase 1: off (legacy SDF consumer is ImportFbx only)
    // T4.2 offline card bake: bake 6-direction SurfaceCache cards from the
    // SDF shell occupancy into the trailing "CDBK" section. Independent of
    // enable_sdf — when set, generate_sdf runs for the occupancy grid but
    // the (heavy) SDF payload is NOT persisted into pm.sdf; only the tiny
    // card section ships.
    bool                    enable_card_bake{false};
    // Offline ClusterGroup DAG + 4-way BVH ("CDAG" trailing section, LOD 0 only).
    // Default false so existing cooks remain byte-identical.
    bool                    enable_cluster_dag{false};
    bool                    merge_dag_materials{false};

    // Minimum vertex count for LOD generation per mesh. Meshes with fewer
    // vertices are too simple to benefit from LOD (simplifying a 50-vertex
    // vase produces a degenerate blob). Default 1000: balances coverage of
    // meaningful meshes with avoiding degenerate LOD output on small meshes
    // (especially after remesh changes geometry density).
    u32                     min_vertices_for_lod{500};

    repair::Params          repair_params;
    remesh::Params          remesh_params;
    subdivide::Params       subdivide_params;
    derive::Params          derive_params;
    uvatlas::Params         uvatlas_params;
    lod::Params             lod_params;
    meshlet::Params         meshlet_params;
    cluster_dag::Params     cluster_dag_params;
    collision::Params       collision_params;
    sdf::Params             sdf_params;
};

// All outputs from a single Run. `packed` parallels `scene.lods[*].meshes[*]`
// 1:1 in flattened form (lod_index encoded into PackedMesh.lod_id).
struct Result {
    ProcessableScene               scene;       // post-processing IR (mutated in-place)
    utl::vector<PackedMesh>        packed;      // per-mesh serialized form
    utl::vector<collision::Hull>   hulls;       // standalone, NOT in scene_data.buffer
    utl::vector<ErrorReport>       warnings;    // non-fatal (severity == Warning or Info)
    utl::vector<ErrorReport>       errors;      // fatal    (severity == Error)
};

// Run the pipeline. Mutates `in` in-place (modules are in-place by design).
// On any Error-severity report, downstream modules for that mesh are skipped
// but Run itself does not throw — caller decides per-error policy.
//
// SDF generation (enable_sdf) reuses the legacy Geometry.cpp code path
// via SDF.h's generate_sdf; grid resolution comes from cfg.sdf_params
// (default 32). It requires building a temporary mesh struct
// from ProcessableMesh; the cost is O(num_vertices) per mesh.
void Run(ProcessableScene&& in, const Config& cfg, Result& out);

}  // namespace prism::tools::pipeline
