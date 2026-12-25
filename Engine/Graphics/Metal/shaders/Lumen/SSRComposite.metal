#include <metal_stdlib>
using namespace metal;

struct SSRCompositeParams {
    uint screenWidth;
    uint screenHeight;
    uint halfWidth;
    uint halfHeight;
    float maxRoughness;
    float reflectionStrength;
    float pad0;
    float pad1;
};

kernel void ssr_composite(texture2d<float, access::sample> temporal [[texture(0)]],
                          texture2d<float, access::read> orm [[texture(1)]],
                          texture2d<float, access::write> output [[texture(2)]],
                          constant SSRCompositeParams& params [[buffer(3)]],
                          uint2 pixel [[thread_position_in_grid]])
{
    if (pixel.x >= params.screenWidth || pixel.y >= params.screenHeight) return;
    constexpr sampler linearSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(pixel) + 0.5f) / float2(params.screenWidth, params.screenHeight);
    float4 reflection = temporal.sample(linearSampler, uv);
    float roughness = orm.read(pixel).g;
    float roughFade = 1.0f - smoothstep(params.maxRoughness * 0.5f, params.maxRoughness, roughness);
    float strength = reflection.a * roughFade * params.reflectionStrength;
    output.write(float4(reflection.rgb * strength, strength), pixel);
}
