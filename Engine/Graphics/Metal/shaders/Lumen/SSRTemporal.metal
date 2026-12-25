#include <metal_stdlib>
using namespace metal;

struct SSRTemporalParams {
    float feedback;
    uint halfWidth;
    uint halfHeight;
    uint fullWidth;
    uint fullHeight;
    uint pad0;
    uint pad1;
    uint pad2;
};

static float3 rgbToYCoCg(float3 c)
{
    return float3(dot(c, float3(0.25, 0.5, 0.25)),
                  0.5 * (c.r - c.b),
                  dot(c, float3(-0.25, 0.5, -0.25)));
}

static float3 ycocgToRgb(float3 c)
{
    return float3(c.x + c.y - c.z, c.x + c.z, c.x - c.y - c.z);
}

kernel void ssr_temporal(texture2d<float, access::read> trace [[texture(0)]],
                         texture2d<float, access::sample> history [[texture(1)]],
                         texture2d<float, access::sample> velocity [[texture(2)]],
                         texture2d<float, access::write> output [[texture(3)]],
                         constant SSRTemporalParams& params [[buffer(4)]],
                         uint2 pixel [[thread_position_in_grid]])
{
    if (pixel.x >= params.halfWidth || pixel.y >= params.halfHeight) return;
    float4 current = trace.read(pixel);
    if (params.feedback <= 0.0f) {
        output.write(current, pixel);
        return;
    }

    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 halfUV = (float2(pixel) + 0.5f) / float2(params.halfWidth, params.halfHeight);
    float2 fullUV = (float2(pixel * 2u) + 1.0f) / float2(params.fullWidth, params.fullHeight);
    float2 prevUV = halfUV - velocity.sample(linearSampler, fullUV).rg;
    if (any(prevUV < 0.0f) || any(prevUV > 1.0f)) {
        output.write(current, pixel);
        return;
    }

    float4 previous = history.sample(linearSampler, prevUV);
    float3 sum = rgbToYCoCg(current.rgb);
    float3 sumSquared = sum * sum;
    float count = 1.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) continue;
            int2 p = int2(pixel) + int2(dx, dy);
            if (any(p < 0) || p.x >= int(params.halfWidth) || p.y >= int(params.halfHeight)) continue;
            float3 value = rgbToYCoCg(trace.read(uint2(p)).rgb);
            sum += value;
            sumSquared += value * value;
            count += 1.0f;
        }
    }
    float3 mean = sum / count;
    float3 sigma = sqrt(abs(sumSquared / count - mean * mean));
    float3 radius = 2.0f * sigma + max(abs(mean) * 0.1f, float3(0.01f));
    float3 clipped = ycocgToRgb(clamp(rgbToYCoCg(previous.rgb), mean - radius, mean + radius));
    float feedback = params.feedback * mix(0.5f, 1.0f, current.a);
    output.write(float4(mix(current.rgb, clipped, feedback), mix(current.a, previous.a, feedback)), pixel);
}
