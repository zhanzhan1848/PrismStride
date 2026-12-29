/**
 * @file ScreenProbeSpatialFilter.metal
 * @brief Screen Probe GI - Bilateral spatial filter on probe SH coefficients
 *
 * Cross-pattern 5-probe bilateral blur: center + 4 cardinal neighbors.
 * Smooths probe grid boundaries while preserving edges at depth discontinuities.
 *
 * Buffer strategy:
 *   Reads from inputSH (independent temporal scratch)
 *   Writes to outputSH (current frame history slot)
 *   Gather subsequently reads from outputSH
 *
 * Measured mode additionally validates normal agreement and scene visibility.
 *
 * Dispatch: (totalProbes + 63) / 64, 1, 1
 * ThreadGroupSize: (64, 1, 1)
 */

#include <metal_stdlib>
#include "GeometryFirstHit.metal"
using namespace metal;

struct SpatialConstants {
    uint  totalProbes;
    uint  gridW;
    float sigma;       // bilateral spatial sigma (world-space)
    uint flags;       // bit0 measured, bit1 current geometry ready
    uint4 geometryCounts;
};

static_assert(sizeof(SpatialConstants)==32, "Metal spatial constants ABI");

static bool measuredSpatialConnection(uint center, uint neighbor, float3 p, float3 q,
    constant SpatialConstants& params, device const float4* normals,
    device const GeometryNode* top, device const GeometryNode* bottom,
    device const GeometryTriangle* triangles, device const GeometryInstance* instances) {
    if ((params.flags & 2u)==0u) return false;
    float3 n=normals[center].xyz, m=normals[neighbor].xyz;
    if (!all(isfinite(n)) || !all(isfinite(m)) || dot(n,n)<0.25f || dot(m,m)<0.25f) return false;
    n=normalize(n); m=normalize(m);
    if (dot(n,m)<0.5f) return false;
    const float3 a=p+n*0.01f, b=q+m*0.01f, delta=b-a;
    const float dist=length(delta);
    if (!isfinite(dist) || dist<=0.002f) return false;
    // Raw segment result: a nonzero near distance is intentional here. Only
    // proven miss permits interpolation; hits and incomplete queries reject.
    return geometryAnyHitFast(a,delta/dist,0.001f,dist-0.001f,
        top,bottom,triangles,instances,params.geometryCounts)==0;
}

kernel void screen_probe_spatial_filter(
    // Input SH coefficients (4 float4 per probe, interleaved)
    device const float4* inputSH      [[buffer(0)]],

    // Output filtered SH (4 float4 per probe, interleaved)
    device float4*       outputSH     [[buffer(1)]],

    // Probe positions for bilateral weighting
    device const float4* probePos     [[buffer(2)]],

    // Constants
    constant SpatialConstants& params [[buffer(3)]],

    device const float4* probeNormals [[buffer(4)]],
    device const GeometryNode* geometryTop [[buffer(5)]],
    device const GeometryNode* geometryBottom [[buffer(6)]],
    device const GeometryTriangle* geometryTriangles [[buffer(7)]],
    device const GeometryInstance* geometryInstances [[buffer(8)]],
    uint global_id [[thread_position_in_grid]])
{
    if (global_id >= params.totalProbes) return;
    const bool measured=(params.flags & 1u)!=0u;

    uint gx = global_id % params.gridW;
    uint gy = global_id / params.gridW;

    // Read center probe position
    float4 centerPosData = probePos[global_id];

    // If center probe is inactive, output zeros
    if (centerPosData.w <= 0.0f || (measured && !all(isfinite(centerPosData)))) {
        uint base = global_id * 4;
        outputSH[base + 0] = float4(0.0f);
        outputSH[base + 1] = float4(0.0f);
        outputSH[base + 2] = float4(0.0f);
        outputSH[base + 3] = float4(0.0f);
        return;
    }

    // Read center SH
    uint centerBase = global_id * 4;
    float3 centerSH[4];
    for (int b = 0; b < 4; b++) {
        centerSH[b] = inputSH[centerBase + b].rgb;
    }

    bool finiteCenter=true;
    if (measured) for (uint b=0;b<4;++b) finiteCenter &= all(isfinite(inputSH[centerBase+b]));
    // Check if center SH is valid
    if (inputSH[centerBase + 0].w <= 0.0f || !finiteCenter) {
        // Invalid center: output zeros
        outputSH[centerBase + 0] = float4(0.0f);
        outputSH[centerBase + 1] = float4(0.0f);
        outputSH[centerBase + 2] = float4(0.0f);
        outputSH[centerBase + 3] = float4(0.0f);
        return;
    }

    float3 centerPos = centerPosData.xyz;
    float invTwoSigmaSq = 1.0f / (2.0f * params.sigma * params.sigma);

    // Cardinal neighbor offsets (cross pattern)
    int2 offsets[4] = {
        int2(-1, 0),  // left
        int2( 1, 0),  // right
        int2( 0,-1),  // up
        int2( 0, 1),  // down
    };

    // Accumulate filtered SH + confidence
    // Center-weighted: center weight = 2.0 (strong self-preservation, light neighbor influence)
    float3 filteredSH[4] = { centerSH[0] * 2.0f, centerSH[1] * 2.0f, centerSH[2] * 2.0f, centerSH[3] * 2.0f };
    float totalWeight = 2.0f;  // center weight = 2.0
    float centerConf = inputSH[centerBase + 0].w;
    float filteredConf = centerConf * 2.0f;  // center weight = 2.0

    for (int n = 0; n < 4; n++) {
        int nx = int(gx) + offsets[n].x;
        int ny = int(gy) + offsets[n].y;

        // Bounds check
        if (nx < 0 || nx >= int(params.gridW) || ny < 0) continue;
        if (uint(ny) * params.gridW + uint(nx) >= params.totalProbes) continue;

        uint nidx = uint(ny) * params.gridW + uint(nx);

        // Check neighbor active
        float4 neighborPosData = probePos[nidx];
        if (neighborPosData.w <= 0.0f || (measured && !all(isfinite(neighborPosData)))) continue;

        // Check neighbor SH valid
        uint neighborBase = nidx * 4;
        if (inputSH[neighborBase + 0].w <= 0.0f) continue;

        if (measured) {
            bool finiteNeighbor=true;
            for (uint b=0;b<4;++b) finiteNeighbor &= all(isfinite(inputSH[neighborBase+b]));
            if (!finiteNeighbor || !measuredSpatialConnection(global_id,nidx,centerPos,neighborPosData.xyz,
                params,probeNormals,geometryTop,geometryBottom,geometryTriangles,geometryInstances)) continue;
        }

        // Bilateral weight based on world-space distance
        float dist2 = distance_squared(centerPos, neighborPosData.xyz);
        float w = exp(-dist2 * invTwoSigmaSq);

        // Read and accumulate neighbor SH
        for (int b = 0; b < 4; b++) {
            filteredSH[b] += inputSH[neighborBase + b].rgb * w;
        }
        // Accumulate confidence from neighbor
        filteredConf += inputSH[neighborBase + 0].w * w;
        totalWeight += w;
    }

    // Normalize and write output
    float invWeight = 1.0f / totalWeight;
    uint outBase = global_id * 4;
    outputSH[outBase + 0] = float4(filteredSH[0] * invWeight, filteredConf * invWeight);
    outputSH[outBase + 1] = float4(filteredSH[1] * invWeight, 1.0f);
    outputSH[outBase + 2] = float4(filteredSH[2] * invWeight, 1.0f);
    outputSH[outBase + 3] = float4(filteredSH[3] * invWeight, 1.0f);
}

// ============================================================================
// Exact 2-pass symmetric edge deduplication for Mode 7 measured visibility:
// Pass 1 (screen_probe_spatial_edges): traces AT MOST 2 BVH rays (Right & Down)
//   per probe — cutting BVH Any-Hit ray count and critical path by 50%.
// Pass 2 (screen_probe_spatial_apply): 0 BVH rays — reads symmetric edge bits.
// ============================================================================
static bool isProbeValidEdgePass(uint idx,
                                 device const float4* probePos,
                                 device const float4* inputSH,
                                 thread float4& posData) {
    posData = probePos[idx];
    if (posData.w <= 0.0f || !all(isfinite(posData))) return false;
    uint b = idx * 4u;
    float4 s0 = inputSH[b + 0u];
    if (s0.w <= 0.0f || !all(isfinite(s0))) return false;
    if (!all(isfinite(inputSH[b + 1u])) || !all(isfinite(inputSH[b + 2u])) ||
        !all(isfinite(inputSH[b + 3u]))) return false;
    return true;
}

kernel void screen_probe_spatial_edges(
    device const float4* inputSH      [[buffer(0)]],
    device uint*         edgeMask     [[buffer(1)]],
    device const float4* probePos     [[buffer(2)]],
    constant SpatialConstants& params [[buffer(3)]],
    device const float4* probeNormals [[buffer(4)]],
    device const GeometryNode* geometryTop [[buffer(5)]],
    device const GeometryNode* geometryBottom [[buffer(6)]],
    device const GeometryTriangle* geometryTriangles [[buffer(7)]],
    device const GeometryInstance* geometryInstances [[buffer(8)]],
    uint global_id [[thread_position_in_grid]])
{
    if (global_id >= params.totalProbes || params.gridW == 0u) return;

    float4 cPos;
    if (!isProbeValidEdgePass(global_id, probePos, inputSH, cPos)) {
        edgeMask[global_id] = 0u;
        return;
    }

    uint gridW = params.gridW;
    uint gx = global_id % gridW;
    uint mask = 4u; // bit 2 = center probe valid

    if (gx + 1u < gridW && (global_id + 1u) < params.totalProbes) {
        float4 rPos;
        if (isProbeValidEdgePass(global_id + 1u, probePos, inputSH, rPos) &&
            measuredSpatialConnection(global_id, global_id + 1u, cPos.xyz, rPos.xyz,
                params, probeNormals, geometryTop, geometryBottom, geometryTriangles, geometryInstances)) {
            mask |= 1u; // bit 0 = right edge connected
        }
    }
    if (global_id + gridW < params.totalProbes) {
        float4 dPos;
        if (isProbeValidEdgePass(global_id + gridW, probePos, inputSH, dPos) &&
            measuredSpatialConnection(global_id, global_id + gridW, cPos.xyz, dPos.xyz,
                params, probeNormals, geometryTop, geometryBottom, geometryTriangles, geometryInstances)) {
            mask |= 2u; // bit 1 = down edge connected
        }
    }
    edgeMask[global_id] = mask;
}

kernel void screen_probe_spatial_apply(
    device const float4* inputSH      [[buffer(0)]],
    device float4*       outputSH     [[buffer(1)]],
    device const float4* probePos     [[buffer(2)]],
    constant SpatialConstants& params [[buffer(3)]],
    device const uint*   edgeMask     [[buffer(4)]],
    device const GeometryNode* geometryTop [[buffer(5)]],
    device const GeometryNode* geometryBottom [[buffer(6)]],
    device const GeometryTriangle* geometryTriangles [[buffer(7)]],
    device const GeometryInstance* geometryInstances [[buffer(8)]],
    uint global_id [[thread_position_in_grid]])
{
    (void)geometryTop; (void)geometryBottom; (void)geometryTriangles; (void)geometryInstances;
    if (global_id >= params.totalProbes || params.gridW == 0u) return;

    uint myMask = edgeMask[global_id];
    uint centerBase = global_id * 4u;
    if ((myMask & 4u) == 0u) {
        outputSH[centerBase + 0u] = float4(0.0f);
        outputSH[centerBase + 1u] = float4(0.0f);
        outputSH[centerBase + 2u] = float4(0.0f);
        outputSH[centerBase + 3u] = float4(0.0f);
        return;
    }

    uint gridW = params.gridW;
    uint gx = global_id % gridW;
    uint gy = global_id / gridW;

    float3 centerPos = probePos[global_id].xyz;
    float invTwoSigmaSq = 1.0f / (2.0f * params.sigma * params.sigma);

    float4 c0 = inputSH[centerBase + 0u];
    float3 filteredSH[4] = {
        c0.rgb * 2.0f,
        inputSH[centerBase + 1u].rgb * 2.0f,
        inputSH[centerBase + 2u].rgb * 2.0f,
        inputSH[centerBase + 3u].rgb * 2.0f
    };
    float filteredConf = c0.w * 2.0f;
    float totalWeight = 2.0f;

    // Left neighbor: its Right bit (bit 0)
    if (gx > 0u && (edgeMask[global_id - 1u] & 1u) != 0u) {
        uint nidx = global_id - 1u;
        float w = exp(-distance_squared(centerPos, probePos[nidx].xyz) * invTwoSigmaSq);
        uint nb = nidx * 4u;
        float4 s0 = inputSH[nb + 0u];
        filteredSH[0] += s0.rgb * w;
        filteredSH[1] += inputSH[nb + 1u].rgb * w;
        filteredSH[2] += inputSH[nb + 2u].rgb * w;
        filteredSH[3] += inputSH[nb + 3u].rgb * w;
        filteredConf += s0.w * w;
        totalWeight += w;
    }
    // Right neighbor: our Right bit (bit 0)
    if ((myMask & 1u) != 0u) {
        uint nidx = global_id + 1u;
        float w = exp(-distance_squared(centerPos, probePos[nidx].xyz) * invTwoSigmaSq);
        uint nb = nidx * 4u;
        float4 s0 = inputSH[nb + 0u];
        filteredSH[0] += s0.rgb * w;
        filteredSH[1] += inputSH[nb + 1u].rgb * w;
        filteredSH[2] += inputSH[nb + 2u].rgb * w;
        filteredSH[3] += inputSH[nb + 3u].rgb * w;
        filteredConf += s0.w * w;
        totalWeight += w;
    }
    // Up neighbor: its Down bit (bit 1)
    if (gy > 0u && (edgeMask[global_id - gridW] & 2u) != 0u) {
        uint nidx = global_id - gridW;
        float w = exp(-distance_squared(centerPos, probePos[nidx].xyz) * invTwoSigmaSq);
        uint nb = nidx * 4u;
        float4 s0 = inputSH[nb + 0u];
        filteredSH[0] += s0.rgb * w;
        filteredSH[1] += inputSH[nb + 1u].rgb * w;
        filteredSH[2] += inputSH[nb + 2u].rgb * w;
        filteredSH[3] += inputSH[nb + 3u].rgb * w;
        filteredConf += s0.w * w;
        totalWeight += w;
    }
    // Down neighbor: our Down bit (bit 1)
    if ((myMask & 2u) != 0u) {
        uint nidx = global_id + gridW;
        float w = exp(-distance_squared(centerPos, probePos[nidx].xyz) * invTwoSigmaSq);
        uint nb = nidx * 4u;
        float4 s0 = inputSH[nb + 0u];
        filteredSH[0] += s0.rgb * w;
        filteredSH[1] += inputSH[nb + 1u].rgb * w;
        filteredSH[2] += inputSH[nb + 2u].rgb * w;
        filteredSH[3] += inputSH[nb + 3u].rgb * w;
        filteredConf += s0.w * w;
        totalWeight += w;
    }

    float invWeight = 1.0f / totalWeight;
    outputSH[centerBase + 0u] = float4(filteredSH[0] * invWeight, filteredConf * invWeight);
    outputSH[centerBase + 1u] = float4(filteredSH[1] * invWeight, 1.0f);
    outputSH[centerBase + 2u] = float4(filteredSH[2] * invWeight, 1.0f);
    outputSH[centerBase + 3u] = float4(filteredSH[3] * invWeight, 1.0f);
}
