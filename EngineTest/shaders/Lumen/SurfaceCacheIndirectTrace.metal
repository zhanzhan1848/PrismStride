#include <metal_stdlib>
using namespace metal;
#include "../CommonTypes.metal"
#include "../CommonFunction.metal"
#include "SurfaceCacheData.metal"
#include "SDFTraceCommon.metal"

struct IndirectTraceParams {
    SurfaceCacheParams sc_params;
    uint tile_size;
    uint rays_per_probe;
    uint frame_index;
    float near_distance;
    float max_ray_distance;
    // C3.5 slice 2: stride amortization (C++ IndirectTraceParamsGPU
    // refresh_stride/refresh_phase — lands in the old padding slots, 288B
    // total). refresh_stride 0/1 = trace every tile every frame; otherwise
    // only tiles with probe_idx % stride == phase march this frame.
    uint refresh_stride;
    uint refresh_phase;
    float4 sdf_origins[3];
    float4 sdf_voxel_sizes[3];
    float4 sdf_extents[3];
    // Match the 16-byte array stride and final count vector in IndirectTraceParamsGPU.
    uint4 sdf_resolutions[3];
    uint4 sdf_cascade_count;
};
static_assert(sizeof(IndirectTraceParams) == 288, "IndirectTraceParamsGPU layout");

struct ProbeRayHit {
    float3 hit_position;
    float  hit_distance;
    uint   hit_type;   // 0=near, 1=far, 2=sky
    float  _pad;
};

// Apple Silicon: else-if cascade selection = 1 texture3D read per step (not 3)
// 2026-09-11 Metal sync (C3.5 slice 1 parity): drop the ×sdf_extents
// multiplier — the GlobalSDF voxelization stores RAW METERS (the runtime
// voxelization imageStores min_dist unscaled; SDFTraceCommon.metal's
// sampleSDFCascade reads .r directly as meters too). The old ×extent made
// every d value dimensionally meaningless and the march instant-hit.
static float sampleSDF(float3 pos,
    texture3d<float, access::sample> sdf0,
    texture3d<float, access::sample> sdf1,
    texture3d<float, access::sample> sdf2,
    constant IndirectTraceParams& params)
{
    // Cascades start at the minimum corner. Match the Vulkan nearest texel
    // lookup, including the last voxel when a coordinate is exactly one.
    constexpr sampler s(coord::normalized, filter::nearest, address::clamp_to_edge);

    if (params.sdf_cascade_count.x > 0) {
        float3 uvw = (pos - params.sdf_origins[0].xyz) / params.sdf_extents[0].xyz;
        if (uvw.x >= 0 && uvw.x <= 1 && uvw.y >= 0 && uvw.y <= 1 && uvw.z >= 0 && uvw.z <= 1)
            return sdf0.sample(s, uvw).r;
    }
    if (params.sdf_cascade_count.x > 1) {
        float3 uvw = (pos - params.sdf_origins[1].xyz) / params.sdf_extents[1].xyz;
        if (uvw.x >= 0 && uvw.x <= 1 && uvw.y >= 0 && uvw.y <= 1 && uvw.z >= 0 && uvw.z <= 1)
            return sdf1.sample(s, uvw).r;
    }
    if (params.sdf_cascade_count.x > 2) {
        float3 uvw = (pos - params.sdf_origins[2].xyz) / params.sdf_extents[2].xyz;
        if (uvw.x >= 0 && uvw.x <= 1 && uvw.y >= 0 && uvw.y <= 1 && uvw.z >= 0 && uvw.z <= 1)
            return sdf2.sample(s, uvw).r;
    }
    return 1e6;
}

kernel void surfaceCacheIndirectTrace(
    uint2 global_id [[thread_position_in_grid]],
    texture2d<float, access::read>  depth_atlas  [[texture(0)]],
    texture2d<float, access::read>  normal_atlas [[texture(1)]],
    texture3d<float, access::sample> sdf0        [[texture(2)]],
    texture3d<float, access::sample> sdf1        [[texture(3)]],
    texture3d<float, access::sample> sdf2        [[texture(4)]],
    // T3.2 (D7): cascade-0 conservative min-mip chain (DispatchMipChain).
    // Missing slots rebind sdf0 itself → width comparison self-gates the
    // cone hit test off (PRIMAL_SDF_CONE_HIT=0 kill switch is CPU-side).
    texture3d<float, access::read>  sdf0_mip0    [[texture(5)]],
    texture3d<float, access::read>  sdf0_mip1    [[texture(6)]],
    texture3d<float, access::read>  sdf0_mip2    [[texture(7)]],
    device GlobalShaderData&        gd           [[buffer(0)]],
    constant IndirectTraceParams&   params       [[buffer(1)]],
    constant SurfaceCacheCard*      cards        [[buffer(2)]],
    device ProbeRayHit*             ray_hits     [[buffer(3)]],
    device const uint*             owners       [[buffer(4)]])
{
    uint probe_x = global_id.x;
    uint probe_y = global_id.y;
    if (params.tile_size == 0) return;
    uint tiles_x = params.sc_params.atlas_size / params.tile_size;
    uint probe_idx = probe_y * tiles_x + probe_x;
    // C3.5 slice 2: stride amortization — non-refreshed tiles exit before the
    // march. Over `refresh_stride` frames every tile is traced exactly once.
    if (params.refresh_stride > 1u &&
        (probe_idx % params.refresh_stride) != params.refresh_phase) return;

    uint2 tile_origin = uint2(probe_x * params.tile_size + params.tile_size/2,
                               probe_y * params.tile_size + params.tile_size/2);
    if (tile_origin.x >= params.sc_params.atlas_size || tile_origin.y >= params.sc_params.atlas_size) return;

    // Invalidate every slot owned by this refreshed tile before any early-out.
    uint rays = params.rays_per_probe;
    for (uint r = 0; r < rays; ++r) {
        uint hit_idx = probe_idx * rays + r;
        ray_hits[hit_idx].hit_position = float3(0.0f);
        ray_hits[hit_idx].hit_distance = 0.0f;
        ray_hits[hit_idx].hit_type = 4u;
        ray_hits[hit_idx]._pad = 0.0f;
    }

    float depth = depth_atlas.read(tile_origin).r;
    if (!isfinite(depth) || depth <= 0.0) return;

    float2 enc_n = normal_atlas.read(tile_origin).rg;
    float3 probe_normal = octDecode(enc_n);

    // Find owning card for correct world position
    uint card_idx = owners[probe_idx];
    if (card_idx >= params.sc_params.max_cards) return;
    float3 probe_pos = cardTexelToWorld(tile_origin, depth, cards[card_idx]);
    if (!all(isfinite(probe_pos)) || !all(isfinite(probe_normal))) return;

    // 2026-09-11 Metal sync (C3.5 slice 1 parity): real march parameters.
    // The stub used 4 steps with hitThreshold = cascade extent × 0.5 (21 m)
    // — every ray "hit" instantly and far hits resolved to the Phase-A 0.02
    // placeholder. DDGI-style band from the finest cascade voxel, 32 steps,
    // and a normal offset so tiles starting ON a surface don't self-hit.
    float voxel0 = params.sdf_extents[0].x / max(float(params.sdf_resolutions[0].x), 1.0f);
    float hitThreshold = max(voxel0 * 1.25f, 0.30f);
    float minStep = voxel0 * 0.25f;
    constexpr uint kMaxSDFSteps = 32;
    // Origin clearance must EXCEED hitThreshold — a start point inside the
    // hit band registers an instant t=0 self-hit (the tile reads its own
    // texel, and the "transport" degenerates into self-feedback).
    float3 ray_origin = probe_pos + probe_normal * (hitThreshold + 0.05f);
    for (uint r = 0; r < rays; ++r) {
        float3 ray_dir = scTileRayDirection(probe_idx, r, params.frame_index, probe_normal);

        float t = 0.0;
        bool hit = false;
        bool clearedOriginSkin = false;
        float3 hit_pos = float3(0.0);

        for (uint step = 0; step < kMaxSDFSteps; ++step) {
            float3 p = ray_origin + ray_dir * t;
            float d = sampleSDF(p, sdf0, sdf1, sdf2, params);

            // Match Vulkan: signed offline SDF may keep the normal-offset
            // start inside a zero-valued skin. Do not turn that into a t=0
            // same-tile bounce; clear the skin before accepting a hit.
            if (d < hitThreshold) {
                if (!clearedOriginSkin) {
                    t += max(abs(d), max(minStep, 0.05f));
                    if (t > params.max_ray_distance) break;
                    continue;
                }
                hit = true;
                hit_pos = p;
                break;
            }
            clearedOriginSkin = true;
            if (t > params.max_ray_distance) break;

            // Relaxed advancement: overstep when far, conservative when close
            float advance;
            if (d > hitThreshold * 4.0f) {
                advance = d * 1.2f;
            } else {
                advance = max(d, minStep);
            }
            t += advance;
        }

        uint hit_idx = probe_idx * rays + r;
        // T3.2 (D7) → T3.3 consumer: when the march exhausts (previously
        // classified sky), test the min-mip chain with the ray's widening
        // cone footprint — geometry in the cone → cone-occluded (no sky).
        // Type contract (D): 0=near, 1=far, 2=sky, 3=cone-occluded, ≥4=INVALID.
        bool coneOccluded = false;
        if (!hit && clearedOriginSkin) {
            const float3 org = params.sdf_origins[0].xyz;
            const float3 ext = params.sdf_extents[0].xyz;
            // Ray-AABB slab: clamp the sample t into the cascade volume — the
            // exhausted-ray endpoint is usually OUTSIDE it, and the unclamped
            // read hits the 1e10 sentinel so the test would never fire.
            const float3 invD = select(float3(1e8f), 1.0f / ray_dir,
                                       abs(ray_dir) > float3(1e-8f));
            // D (plan §三.D): measure from ray_origin (the march's origin) —
            // the old probe_pos origin offset every distance by the normal
            // offset and mis-placed the sample point.
            const float3 t0s = (org - ray_origin) * invD;
            const float3 t1s = (org + ext - ray_origin) * invD;
            const float3 tsm = min(t0s, t1s);
            const float3 tbg = max(t0s, t1s);
            const float tEnter = max(max(tsm.x, tsm.y), max(tsm.z, 0.0f));
            const float tExit = min(min(tbg.x, tbg.y), tbg.z);
            const float sampleT = min(min(t, params.max_ray_distance), tExit);
            if (tExit > tEnter && sampleT > tEnter) {
                const float3 samplePos = ray_origin + ray_dir * sampleT;
                const uint baseRes = sdf0.get_width();
                const uint m0Res = sdf0_mip0.get_width();
                if (baseRes > 0u && m0Res > 0u && m0Res < baseRes) {
                    // cosine-lobe per-ray half-angle ≈ sqrt(4π/N)
                    const float rayAngle = sqrt(12.566371f / float(max(rays, 1u)));
                    const float footprint = sampleT * rayAngle;
                    if (footprint > 0.0f) {
                        const float voxel0 = ext.x / float(baseRes);
                        const float2 lf = coneMipFrac(footprint, voxel0, 3u);
                        texture3d<float, access::read> mipTex =
                            lf.x < 0.5f ? sdf0_mip0 : (lf.x < 1.5f ? sdf0_mip1 : sdf0_mip2);
                        if (mipTex.get_width() > 0u && mipTex.get_width() < baseRes) {
                            const float mipD = sampleSDFCascadeMip(mipTex, samplePos, org, ext);
                            // D: min-mip proves an occluder in the wide
                            // footprint, not a surface position — record the
                            // dedicated cone-occluded type, never a stitched
                            // precise hit_pos (the old probe_pos+t blend).
                            if (mipD < footprint * 0.5f) {
                                coneOccluded = true;
                            }
                        }
                    }
                }
            }
        }
        ray_hits[hit_idx].hit_distance = t;
        if (hit && t < params.near_distance) {
            ray_hits[hit_idx].hit_type = 0;
            ray_hits[hit_idx].hit_position = hit_pos;
        } else if (hit) {
            ray_hits[hit_idx].hit_type = 1;
            ray_hits[hit_idx].hit_position = hit_pos;
        } else if (coneOccluded || !clearedOriginSkin) {
            ray_hits[hit_idx].hit_type = 3;
            ray_hits[hit_idx].hit_position = float3(0.0);   // no position evidence
        } else {
            ray_hits[hit_idx].hit_type = 2;
            ray_hits[hit_idx].hit_position = float3(0.0);
        }
    }
}
