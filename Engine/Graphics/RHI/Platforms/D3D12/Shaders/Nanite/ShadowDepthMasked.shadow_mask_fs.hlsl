// SMAT v1 masked shadow depth fragment shader for D3D12 (HLSL 2021).
// Mirrors Engine/Graphics/Vulkan/shaders/Nanite/build_world_surface.py shadow_mask_fs.

#include "WorldSurfaceMaterial.hlsli"

ByteAddressBuffer material_data : register(t9, space0);

struct StageInput {
    float2 uv                       : TEXCOORD0;
    nointerpolation uint materialId : TEXCOORD1;
    float4 positionCS               : SV_Position;
};

void main(StageInput input) {
    uint id = input.materialId;
    uint rec = smatRecord(material_data, id);
    if (rec != 0u) {
        float2 scale = float2(
            asfloat(material_data.Load((id * 12u + 9u) * 4u)),
            asfloat(material_data.Load((id * 12u + 10u) * 4u)));
        if (!smatCovered(material_data, rec, input.uv * scale)) discard;
    }
}
