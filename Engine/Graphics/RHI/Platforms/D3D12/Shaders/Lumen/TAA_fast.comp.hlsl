// Vulkan reference: Lumen/TAA.comp (taa_main).
static const uint3 gl_WorkGroupSize = uint3(8u, 8u, 1u);

cbuffer TAAGlobals : register(b4, space0)
{
    float4 globals_screenSize : packoffset(c0);
    float globals_invHistoryValid : packoffset(c1);
    uint globals_depthValid : packoffset(c1.y);
    uint globals_pad1 : packoffset(c1.z);
    uint globals_pad2 : packoffset(c1.w);
    row_major float4x4 globals_currInvViewProj : packoffset(c2);
    row_major float4x4 globals_prevViewProj : packoffset(c6);
};

Texture2D<float4> prevDepthTex : register(t6, space0);
Texture2D<float4> currentColorTex : register(t0, space0);
Texture2D<float4> velocityTex : register(t2, space0);
Texture2D<float4> currDepthTex : register(t5, space0);
Texture2D<float4> historyColorTex : register(t1, space0);
RWTexture2D<float4> outputTex : register(u3, space0);

static uint3 gl_WorkGroupID;
static uint3 gl_LocalInvocationID;
static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_WorkGroupID : SV_GroupID;
    uint3 gl_LocalInvocationID : SV_GroupThreadID;
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

groupshared float3 s_currColor[10][10];
groupshared float s_prevDepth[10][10];

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

float3 sampleBilinear(Texture2D<float4> tex, float2 uv, int2 dims)
{
    float2 coord = (uv * float2(dims)) - 0.5f.xx;
    int2 base = int2(int(floor(coord.x)), int(floor(coord.y)));
    float2 frac_ = frac(coord);
    int2 maxCoord = int2(dims.x - 1, dims.y - 1);
    int2 c00 = clamp(base, int2(0, 0), maxCoord);
    int2 c10 = clamp(base + int2(1, 0), int2(0, 0), maxCoord);
    int2 c01 = clamp(base + int2(0, 1), int2(0, 0), maxCoord);
    int2 c11 = clamp(base + int2(1, 1), int2(0, 0), maxCoord);
    float3 h00 = tex.Load(int3(c00, 0)).xyz;
    float3 h10 = tex.Load(int3(c10, 0)).xyz;
    float3 h01 = tex.Load(int3(c01, 0)).xyz;
    float3 h11 = tex.Load(int3(c11, 0)).xyz;
    float fx = clamp(frac_.x, 0.0f, 1.0f);
    float fy = clamp(frac_.y, 0.0f, 1.0f);
    return ((((h00 * (1.0f - fx)) * (1.0f - fy)) + ((h10 * fx) * (1.0f - fy))) + ((h01 * (1.0f - fx)) * fy)) + ((h11 * fx) * fy);
}

float3 rgbToYCoCg(float3 c)
{
    float y = ((0.25f * c.x) + (0.5f * c.y)) + (0.25f * c.z);
    float co = (0.5f * c.x) - (0.5f * c.z);
    float cg = (((-0.25f) * c.x) + (0.5f * c.y)) - (0.25f * c.z);
    return float3(y, co, cg);
}

float3 clipToAABB(float3 aabbMin, float3 aabbMax, float3 p)
{
    float3 center = (aabbMin + aabbMax) * 0.5f;
    float3 extents = (aabbMax - aabbMin) * 0.5f;
    float3 v = p - center;
    float3 unit = v / max(extents, 9.9999997473787516355514526367188e-05f.xxx);
    float3 absUnit = abs(unit);
    float maxComp = max(absUnit.x, max(absUnit.y, absUnit.z));
    if (maxComp <= 1.0f)
    {
        return p;
    }
    return center + (v / maxComp.xxx);
}

float3 yCoCgToRGB(float3 c)
{
    float y = c.x;
    float co = c.y;
    float cg = c.z;
    float tmp = y - cg;
    return float3(tmp + co, y + cg, tmp - co);
}

void comp_main()
{
    uint2 gid = gl_GlobalInvocationID.xy;
    int2 dims = int2(globals_screenSize.xy);
    uint2 lid = gl_LocalInvocationID.xy;
    uint tid = (lid.y * 8u) + lid.x;
    int2 tileOrigin = int2(gl_WorkGroupID.xy * uint2(8u, 8u)) - int2(1, 1);
    int2 _313;
    if (globals_depthValid > 0u)
    {
        uint _318_dummy_parameter;
        _313 = int2(spvTextureSize(prevDepthTex, uint(0), _318_dummy_parameter));
    }
    else
    {
        _313 = int2(0, 0);
    }
    int2 prevDims = _313;
    bool cachePrevDepth = (globals_depthValid > 0u) && all(bool2(prevDims.x == dims.x, prevDims.y == dims.y));
    int2 maxDim = max((dims - int2(1, 1)), int2(0, 0));
    for (uint idx = tid; idx < 100u; idx += 64u)
    {
        int ty = int(idx / 10u);
        int tx = int(idx % 10u);
        int2 fp = tileOrigin + int2(tx, ty);
        int2 cfp = clamp(fp, int2(0, 0), maxDim);
        s_currColor[ty][tx] = currentColorTex.Load(int3(cfp, 0)).xyz;
        if (cachePrevDepth)
        {
            s_prevDepth[ty][tx] = prevDepthTex.Load(int3(cfp, 0)).x;
        }
    }
    GroupMemoryBarrierWithGroupSync();
    bool _402 = gid.x >= uint(dims.x);
    bool _412;
    if (!_402)
    {
        _412 = gid.y >= uint(dims.y);
    }
    else
    {
        _412 = _402;
    }
    if (_412)
    {
        return;
    }
    int2 pixel = int2(gid);
    int cx = int(lid.x) + 1;
    int cy = int(lid.y) + 1;
    float3 currColor = s_currColor[cy][cx];
    float2 velocity = velocityTex.Load(int3(pixel, 0)).xy;
    float2 currUV = (float2(pixel) + 0.5f.xx) * globals_screenSize.zw;
    float2 historyUV = currUV - (float2(velocity.x, -velocity.y) * 0.5f);
    bool disoccluded = false;
    if (globals_depthValid > 0u)
    {
        float currDepth = currDepthTex.Load(int3(pixel, 0)).x;
        float3 ndc = float3((currUV.x * 2.0f) - 1.0f, 1.0f - (currUV.y * 2.0f), currDepth);
        float4 worldH = mul(float4(ndc, 1.0f), globals_currInvViewProj);
        float3 world = worldH.xyz / max(worldH.w, 9.9999999747524270787835121154785e-07f).xxx;
        float4 prevClip = mul(float4(world, 1.0f), globals_prevViewProj);
        float invPrevW = 1.0f / prevClip.w;
        float2 prevNDC = prevClip.xy * invPrevW;
        float expectedPrevDepth = prevClip.z * invPrevW;
        historyUV = float2((prevNDC.x * 0.5f) + 0.5f, 0.5f - (prevNDC.y * 0.5f));
        int2 prevPixel = int2(historyUV * float2(prevDims));
        float closestPrev = 1.0f;
        int2 prevRel = prevPixel - tileOrigin;
        bool _556;
        if (cachePrevDepth)
        {
            _556 = prevRel.x >= 1;
        }
        else
        {
            _556 = cachePrevDepth;
        }
        bool _563;
        if (_556)
        {
            _563 = prevRel.x <= 8;
        }
        else
        {
            _563 = _556;
        }
        bool _569;
        if (_563)
        {
            _569 = prevRel.y >= 1;
        }
        else
        {
            _569 = _563;
        }
        bool _575;
        if (_569)
        {
            _575 = prevRel.y <= 8;
        }
        else
        {
            _575 = _569;
        }
        if (_575)
        {
            for (int dy = -1; dy <= 1; dy++)
            {
                for (int dx = -1; dx <= 1; dx++)
                {
                    closestPrev = min(closestPrev, s_prevDepth[prevRel.y + dy][prevRel.x + dx]);
                }
            }
        }
        else
        {
            for (int dy_1 = -1; dy_1 <= 1; dy_1++)
            {
                for (int dx_1 = -1; dx_1 <= 1; dx_1++)
                {
                    int2 sp = clamp(prevPixel + int2(dx_1, dy_1), int2(0, 0), prevDims - int2(1, 1));
                    closestPrev = min(closestPrev, prevDepthTex.Load(int3(sp, 0)).x);
                }
            }
        }
        disoccluded = expectedPrevDepth > (closestPrev + max(closestPrev * 0.100000001490116119384765625f, 0.00200000009499490261077880859375f));
    }
    float3 historyColor = currColor;
    bool _662 = globals_invHistoryValid < 0.5f;
    bool _668;
    if (_662)
    {
        _668 = historyUV.x >= 0.0f;
    }
    else
    {
        _668 = _662;
    }
    bool _674;
    if (_668)
    {
        _674 = historyUV.x <= 1.0f;
    }
    else
    {
        _674 = _668;
    }
    bool _680;
    if (_674)
    {
        _680 = historyUV.y >= 0.0f;
    }
    else
    {
        _680 = _674;
    }
    bool _686;
    if (_680)
    {
        _686 = historyUV.y <= 1.0f;
    }
    else
    {
        _686 = _680;
    }
    if (_686)
    {
        uint _692_dummy_parameter;
        int2 histDims = int2(spvTextureSize(historyColorTex, uint(0), _692_dummy_parameter));
        float2 param = historyUV;
        int2 param_1 = histDims;
        historyColor = sampleBilinear(historyColorTex, param, param_1);
    }
    float3 neighborMin = currColor;
    float3 neighborMax = currColor;
    for (int dy_2 = -1; dy_2 <= 1; dy_2++)
    {
        int py = pixel.y + dy_2;
        bool _716 = py < 0;
        bool _724;
        if (!_716)
        {
            _724 = py >= dims.y;
        }
        else
        {
            _724 = _716;
        }
        if (_724)
        {
            continue;
        }
        int sy = cy + dy_2;
        for (int dx_2 = -1; dx_2 <= 1; dx_2++)
        {
            if ((dx_2 == 0) && (dy_2 == 0))
            {
                continue;
            }
            int px = pixel.x + dx_2;
            bool _754 = px < 0;
            bool _762;
            if (!_754)
            {
                _762 = px >= dims.x;
            }
            else
            {
                _762 = _754;
            }
            if (_762)
            {
                continue;
            }
            float3 ncolor = s_currColor[sy][cx + dx_2];
            neighborMin = min(neighborMin, ncolor);
            neighborMax = max(neighborMax, ncolor);
        }
    }
    float3 param_2 = neighborMin;
    float3 aabbMinYC = rgbToYCoCg(param_2);
    float3 param_3 = neighborMax;
    float3 aabbMaxYC = rgbToYCoCg(param_3);
    float3 aabbCenter = (aabbMinYC + aabbMaxYC) * 0.5f;
    float3 aabbExtents = ((aabbMaxYC - aabbMinYC) * 0.5f) * 1.25f;
    aabbMinYC = aabbCenter - aabbExtents;
    aabbMaxYC = aabbCenter + aabbExtents;
    float3 param_4 = historyColor;
    float3 param_5 = aabbMinYC;
    float3 param_6 = aabbMaxYC;
    float3 param_7 = rgbToYCoCg(param_4);
    float3 historyYC = clipToAABB(param_5, param_6, param_7);
    float3 param_8 = historyYC;
    float3 historyClipped = yCoCgToRGB(param_8);
    float alpha = 0.100000001490116119384765625f;
    if ((globals_invHistoryValid > 0.5f) || disoccluded)
    {
        alpha = 1.0f;
    }
    float3 result = lerp(historyClipped, currColor, alpha.xxx);
    outputTex[pixel] = float4(result, 1.0f);
}

[numthreads(8, 8, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_WorkGroupID = stage_input.gl_WorkGroupID;
    gl_LocalInvocationID = stage_input.gl_LocalInvocationID;
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}
