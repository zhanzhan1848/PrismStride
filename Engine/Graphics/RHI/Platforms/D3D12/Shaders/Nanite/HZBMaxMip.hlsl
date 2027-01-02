Texture2D<float4> _11 : register(t0, space0);
RWTexture2D<float> _13 : register(u1, space0);

static uint3 gl_GlobalInvocationID;
struct SPIRV_Cross_Input
{
    uint3 gl_GlobalInvocationID : SV_DispatchThreadID;
};

uint2 spvTextureSize(Texture2D<float4> Tex, uint Level, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(Level, ret.x, ret.y, Param);
    return ret;
}

uint2 spvImageSize(RWTexture2D<float> Tex, out uint Param)
{
    uint2 ret;
    Tex.GetDimensions(ret.x, ret.y);
    Param = 0u;
    return ret;
}

void comp_main()
{
    bool _39 = false;
    float _42 = 0.0f;
    bool _45 = false;
    uint _48_dummy_parameter;
    uint2 _48 = spvImageSize(_13, _48_dummy_parameter);
    if (!(gl_GlobalInvocationID.x >= _48.x))
    {
        _39 = gl_GlobalInvocationID.y >= _48.y;
    }
    else
    {
        _39 = true;
    }
    if (_39)
    {
        return;
    }
    uint _62_dummy_parameter;
    uint2 _62 = spvTextureSize(_11, uint(0), _62_dummy_parameter);
    uint2 _64 = gl_GlobalInvocationID.xy * uint2(2u, 2u);
    uint2 _76 = uint2((_62.x > 0u) ? (_62.x - 1u) : 0u, (_62.y > 0u) ? (_62.y - 1u) : 0u);
    _42 = max(max(_11.Load(int3(min(_64, _76), 0)).x, _11.Load(int3(min((_64 + uint2(1u, 0u)), _76), 0)).x), max(_11.Load(int3(min((_64 + uint2(0u, 1u)), _76), 0)).x, _11.Load(int3(min((_64 + uint2(1u, 1u)), _76), 0)).x));
    bool _98 = _62.x > (_48.x * 2u);
    bool _102 = _62.y > (_48.y * 2u);
    if (_98)
    {
        _42 = max(_42, max(_11.Load(int3(min((_64 + uint2(2u, 0u)), _76), 0)).x, _11.Load(int3(min((_64 + uint2(2u, 1u)), _76), 0)).x));
    }
    if (_102)
    {
        _42 = max(_42, max(_11.Load(int3(min((_64 + uint2(0u, 2u)), _76), 0)).x, _11.Load(int3(min((_64 + uint2(1u, 2u)), _76), 0)).x));
    }
    if (_98)
    {
        _45 = _102;
    }
    else
    {
        _45 = false;
    }
    if (_45)
    {
        _42 = max(_42, _11.Load(int3(min((_64 + uint2(2u, 2u)), _76), 0)).x);
    }
    _13[gl_GlobalInvocationID.xy] = float4(_42, 0.0f, 0.0f, 0.0f).x;
}

[numthreads(16, 16, 1)]
void main(SPIRV_Cross_Input stage_input)
{
    gl_GlobalInvocationID = stage_input.gl_GlobalInvocationID;
    comp_main();
}
