#include <metal_stdlib>
using namespace metal;

struct SSRTraceParams {
    float4x4 invProj;
    float4x4 proj;
    float4 screenSize;
    float4 halfScreenSize;
    float maxDistance;
    float thickness;
    float nearPlane;
    float farPlane;
    uint hzbMipLevels;
    uint frameIndex;
    uint2 padding;
};

// The shared SSR pass supplies a -Z-forward projection. March in positive
// distance from the camera and project back with the same change of basis.
static float linearDepth(float d, constant SSRTraceParams& p)
{
    float4 v = p.invProj[2] * d + p.invProj[3];
    return -v.z / v.w;
}

static float3 viewPosition(float2 uv, float depth, constant SSRTraceParams& p)
{
    float4 v = p.invProj * float4(uv * float2(2, -2) + float2(-1, 1), depth, 1);
    return float3(v.xy, -v.z) / v.w;
}

static float3 viewNormal(depth2d<float> depth, uint2 pixel, constant SSRTraceParams& p)
{
    uint2 c = clamp(pixel, uint2(1), uint2(p.screenSize.xy) - 2u);
    float2 dx = float2(p.screenSize.z, 0), dy = float2(0, p.screenSize.w);
    float2 uv = (float2(c) + 0.5f) * p.screenSize.zw;
    float3 left  = viewPosition(uv - dx, depth.read(c - uint2(1, 0)), p);
    float3 right = viewPosition(uv + dx, depth.read(c + uint2(1, 0)), p);
    float3 up    = viewPosition(uv - dy, depth.read(c - uint2(0, 1)), p);
    float3 down  = viewPosition(uv + dy, depth.read(c + uint2(0, 1)), p);
    float3 n = normalize(cross(down - up, right - left));
    return n.z > 0 ? -n : n;
}

static float3 hitColor(depth2d<float> depth, texture2d<float> hdr,
                       float2 uv, constant SSRTraceParams& p)
{
    // Do not interpolate radiance across a silhouette.
    uint2 hi = uint2(p.screenSize.xy) - 1u;
    uint2 a = uint2(max(uv * p.screenSize.xy - 0.5f, 0.0f));
    uint2 b = min(a + 1u, hi);
    float d0 = linearDepth(depth.read(a), p);
    float d1 = linearDepth(depth.read(uint2(b.x, a.y)), p);
    float d2 = linearDepth(depth.read(uint2(a.x, b.y)), p);
    float d3 = linearDepth(depth.read(b), p);
    if (max(max(d0, d1), max(d2, d3)) - min(min(d0, d1), min(d2, d3)) > p.thickness)
        return float3(0);
    constexpr sampler bilinear(coord::normalized, address::clamp_to_edge, filter::linear);
    return hdr.sample(bilinear, uv).rgb;
}

static float4 traceReflection(depth2d<float> depth, texture2d<float, access::read> hzb,
                              texture2d<float> hdr, uint2 pixel, constant SSRTraceParams& p)
{
    float d = depth.read(pixel);
    if (d >= 0.9999f || linearDepth(d, p) < p.nearPlane ||
        linearDepth(d, p) > p.farPlane * 0.999f) return float4(0);
    float2 uv = (float2(pixel) + 0.5f) * p.screenSize.zw;
    float3 position = viewPosition(uv, d, p);
    float3 normal = viewNormal(depth, pixel, p);
    float3 ray = reflect(normalize(position), normal);
    float ndv = dot(ray, normal);
    if (ndv <= 0.0f) return float4(0);
    float3 origin = position + normal * (0.05f / max(ndv, 0.3f));
    const uint steps = 128;
    float stride = p.maxDistance / float(steps);
    float t = 0;
    uint last = p.hzbMipLevels - 1u;
    uint mip = min(1u, last);
    for (uint i = 0; i < steps; ++i) {
        t += stride;
        float3 point = origin + ray * t;
        if (point.z < p.nearPlane) break;
        float4 clip = p.proj * float4(point.xy, -point.z, 1);
        float2 hit = (clip.xy / clip.w) * float2(0.5f, -0.5f) + 0.5f;
        if (any(hit < 0.0f) || any(hit >= 1.0f)) break;
        if (all(abs(hit - uv) * p.screenSize.xy < 4.0f)) continue;
        uint2 size(hzb.get_width(mip), hzb.get_height(mip));
        float sceneZ = linearDepth(hzb.read(uint2(hit * float2(size)), mip).r, p);
        if (point.z <= sceneZ) {
            mip = min(mip + 1u, last);
        } else if (mip > 0u) {
            --mip;
            t -= stride; // Recheck this point at the finer level.
        } else if (point.z <= sceneZ + p.thickness) {
            float3 other = viewNormal(depth, uint2(hit * p.screenSize.xy), p);
            if (dot(other, -ray) <= 0.0f) break;
            float2 edge = min(hit, 1.0f - hit);
            float strength = (1.0f - smoothstep(0.6f * p.maxDistance, p.maxDistance, t)) *
                             smoothstep(0.0f, 0.1f, min(edge.x, edge.y)) *
                             smoothstep(0.2f, 0.5f, ndv);
            return float4(hitColor(depth, hdr, hit, p) * strength, strength);
        }
    }
    return float4(0);
}

kernel void ssr_trace(depth2d<float> depth [[texture(0)]],
                      texture2d<float, access::read> hzb [[texture(1)]],
                      texture2d<float> hdr [[texture(2)]],
                      texture2d<float, access::read> orm [[texture(3)]],
                      texture2d<float, access::write> output [[texture(4)]],
                      constant SSRTraceParams& p [[buffer(5)]],
                      uint2 pixel [[thread_position_in_grid]])
{
    if (any(pixel >= uint2(p.halfScreenSize.xy))) return;
    uint2 full = pixel * 2u;
    float4 reflection = orm.read(full).g > 0.98f ? float4(0) : traceReflection(depth, hzb, hdr, full, p);
    output.write(reflection, pixel);
}
