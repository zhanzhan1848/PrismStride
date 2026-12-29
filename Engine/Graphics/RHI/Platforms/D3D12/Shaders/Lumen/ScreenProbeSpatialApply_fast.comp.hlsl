// Vulkan reference: Lumen/ScreenProbeSpatialFilter.comp (screen_probe_spatial_apply).
static const uint3 gl_WorkGroupSize = uint3(64u, 1u, 1u);

struct GeometryNode
{
    float4 lo;
    float4 hi;
    uint4 links;
};

struct GeometryTriangle
{
    float4 a;
    float4 e1;
    float4 e2;
};

struct GeometryInstance
{
    float4 inverse0;
    float4 inverse1;
    float4 inverse2;
    uint4 identity;
};

cbuffer SpatialConstantsBlock : register(b3, space0)
{
    uint params_totalProbes : packoffset(c0);
    uint params_gridW : packoffset(c0.y);
    float params_sigma : packoffset(c0.z);
    uint params_pad : packoffset(c0.w);
};

ByteAddressBuffer edgeMask : register(t4, space0);
RWByteAddressBuffer outputSH : register(u1, space0);
ByteAddressBuffer probePos : register(t2, space0);
ByteAddressBuffer inputSH : register(t0, space0);
ByteAddressBuffer geometryTop : register(t5, space0);
ByteAddressBuffer geometryBottom : register(t6, space0);
ByteAddressBuffer geometryTriangles : register(t7, space0);
ByteAddressBuffer geometryInstances : register(t8, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

void comp_main()
{
    uint global_id = gl_GlobalInvocationID.x;
    bool _27 = global_id >= params_totalProbes;
    bool _35;
    if (!_27)
    {
        _35 = params_gridW == 0u;
    }
    else
    {
        _35 = _27;
    }
    if (_35)
    {
        return;
    }
    uint myMask = edgeMask.Load(global_id * 4 + 0);
    uint centerBase = global_id * 4u;
    if ((myMask & 4u) == 0u)
    {
        outputSH.Store4((centerBase + 0u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((centerBase + 1u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((centerBase + 2u) * 16 + 0, asuint(0.0f.xxxx));
        outputSH.Store4((centerBase + 3u) * 16 + 0, asuint(0.0f.xxxx));
        return;
    }
    uint gridW = params_gridW;
    uint gx = global_id % gridW;
    uint gy = global_id / gridW;
    float3 centerPos = asfloat(probePos.Load4(global_id * 16 + 0)).xyz;
    float invTwoSigmaSq = 1.0f / ((2.0f * params_sigma) * params_sigma);
    float4 c0 = asfloat(inputSH.Load4((centerBase + 0u) * 16 + 0));
    float3 _149[4] = { c0.xyz * 2.0f, asfloat(inputSH.Load4((centerBase + 1u) * 16 + 0)).xyz * 2.0f, asfloat(inputSH.Load4((centerBase + 2u) * 16 + 0)).xyz * 2.0f, asfloat(inputSH.Load4((centerBase + 3u) * 16 + 0)).xyz * 2.0f };
    float3 filteredSH[4] = _149;
    float filteredConf = c0.w * 2.0f;
    float totalWeight = 2.0f;
    bool _156 = gx > 0u;
    bool _165;
    if (_156)
    {
        _165 = (edgeMask.Load((global_id - 1u) * 4 + 0) & 1u) != 0u;
    }
    else
    {
        _165 = _156;
    }
    if (_165)
    {
        uint nidx = global_id - 1u;
        float3 delta = centerPos - asfloat(probePos.Load4(nidx * 16 + 0)).xyz;
        float w = exp((-dot(delta, delta)) * invTwoSigmaSq);
        uint nb = nidx * 4u;
        float4 s0 = asfloat(inputSH.Load4((nb + 0u) * 16 + 0));
        filteredSH[0] += (s0.xyz * w);
        filteredSH[1] += (asfloat(inputSH.Load4((nb + 1u) * 16 + 0)).xyz * w);
        filteredSH[2] += (asfloat(inputSH.Load4((nb + 2u) * 16 + 0)).xyz * w);
        filteredSH[3] += (asfloat(inputSH.Load4((nb + 3u) * 16 + 0)).xyz * w);
        filteredConf += (s0.w * w);
        totalWeight += w;
    }
    if ((myMask & 1u) != 0u)
    {
        uint nidx_1 = global_id + 1u;
        float3 delta_1 = centerPos - asfloat(probePos.Load4(nidx_1 * 16 + 0)).xyz;
        float w_1 = exp((-dot(delta_1, delta_1)) * invTwoSigmaSq);
        uint nb_1 = nidx_1 * 4u;
        float4 s0_1 = asfloat(inputSH.Load4((nb_1 + 0u) * 16 + 0));
        filteredSH[0] += (s0_1.xyz * w_1);
        filteredSH[1] += (asfloat(inputSH.Load4((nb_1 + 1u) * 16 + 0)).xyz * w_1);
        filteredSH[2] += (asfloat(inputSH.Load4((nb_1 + 2u) * 16 + 0)).xyz * w_1);
        filteredSH[3] += (asfloat(inputSH.Load4((nb_1 + 3u) * 16 + 0)).xyz * w_1);
        filteredConf += (s0_1.w * w_1);
        totalWeight += w_1;
    }
    bool _327 = gy > 0u;
    bool _337;
    if (_327)
    {
        _337 = (edgeMask.Load((global_id - gridW) * 4 + 0) & 2u) != 0u;
    }
    else
    {
        _337 = _327;
    }
    if (_337)
    {
        uint nidx_2 = global_id - gridW;
        float3 delta_2 = centerPos - asfloat(probePos.Load4(nidx_2 * 16 + 0)).xyz;
        float w_2 = exp((-dot(delta_2, delta_2)) * invTwoSigmaSq);
        uint nb_2 = nidx_2 * 4u;
        float4 s0_2 = asfloat(inputSH.Load4((nb_2 + 0u) * 16 + 0));
        filteredSH[0] += (s0_2.xyz * w_2);
        filteredSH[1] += (asfloat(inputSH.Load4((nb_2 + 1u) * 16 + 0)).xyz * w_2);
        filteredSH[2] += (asfloat(inputSH.Load4((nb_2 + 2u) * 16 + 0)).xyz * w_2);
        filteredSH[3] += (asfloat(inputSH.Load4((nb_2 + 3u) * 16 + 0)).xyz * w_2);
        filteredConf += (s0_2.w * w_2);
        totalWeight += w_2;
    }
    if ((myMask & 2u) != 0u)
    {
        uint nidx_3 = global_id + gridW;
        float3 delta_3 = centerPos - asfloat(probePos.Load4(nidx_3 * 16 + 0)).xyz;
        float w_3 = exp((-dot(delta_3, delta_3)) * invTwoSigmaSq);
        uint nb_3 = nidx_3 * 4u;
        float4 s0_3 = asfloat(inputSH.Load4((nb_3 + 0u) * 16 + 0));
        filteredSH[0] += (s0_3.xyz * w_3);
        filteredSH[1] += (asfloat(inputSH.Load4((nb_3 + 1u) * 16 + 0)).xyz * w_3);
        filteredSH[2] += (asfloat(inputSH.Load4((nb_3 + 2u) * 16 + 0)).xyz * w_3);
        filteredSH[3] += (asfloat(inputSH.Load4((nb_3 + 3u) * 16 + 0)).xyz * w_3);
        filteredConf += (s0_3.w * w_3);
        totalWeight += w_3;
    }
    float invWeight = 1.0f / totalWeight;
    outputSH.Store4((centerBase + 0u) * 16 + 0, asuint(float4(filteredSH[0] * invWeight, filteredConf * invWeight)));
    outputSH.Store4((centerBase + 1u) * 16 + 0, asuint(float4(filteredSH[1] * invWeight, 1.0f)));
    outputSH.Store4((centerBase + 2u) * 16 + 0, asuint(float4(filteredSH[2] * invWeight, 1.0f)));
    outputSH.Store4((centerBase + 3u) * 16 + 0, asuint(float4(filteredSH[3] * invWeight, 1.0f)));
}

[numthreads(64, 1, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}
