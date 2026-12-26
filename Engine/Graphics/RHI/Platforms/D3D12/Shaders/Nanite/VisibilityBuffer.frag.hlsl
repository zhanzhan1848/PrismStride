// Vulkan reference: Nanite/VisibilityBuffer.frag (visibility_fragment_shader).
// R32_UINT: 24-bit cluster-map index and one-based local triangle. Zero is clear.
struct VSOut
{
    float4 position;
    float depth;
    uint cluster_id;
    uint primitive_id;
};

static VSOut IN;

struct StageInput
{
    float4 VSOut_position : TEXCOORD0;
    float VSOut_depth : TEXCOORD1;
    nointerpolation uint VSOut_cluster_id : TEXCOORD2;
    nointerpolation uint VSOut_primitive_id : TEXCOORD3;
};

struct StageOutput
{
    uint out_visibility : SV_Target0;
};

StageOutput main(StageInput input)
{
    StageOutput output = (StageOutput)0;
    IN.position = input.VSOut_position;
    IN.depth = input.VSOut_depth;
    IN.cluster_id = input.VSOut_cluster_id;
    IN.primitive_id = input.VSOut_primitive_id;
    output.out_visibility = (IN.cluster_id << 8u) | (IN.primitive_id + 1u);
    return output;
}
