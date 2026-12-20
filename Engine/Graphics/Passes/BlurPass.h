#pragma once

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include "Graphics/RHI/Core/RHIDescriptorSetLayout.h"
#include "Graphics/RHI/Core/RHIDescriptorSet.h"
#include "Graphics/RHI/Core/RHIPipelineLayout.h"
#include "Graphics/RHI/Core/RHIMath.h"

#include <cstddef>
#include <vector>

namespace prism::graphics {

class BlurPass {
public:
    BlurPass();
    ~BlurPass();

    bool Initialize(rhi::RHIDeviceBase* device,
                    rhi::DataFormat storageFormat = rhi::DataFormat::RGBA16_Float);
    void Shutdown();

    // Vulkan temp and output views must match the storage format used at initialization.
    // Performs two passes: Horizontal (Input -> Temp) and Vertical (Temp -> Output)
    void Execute(rhi::RHICommandBuffer* cmdBuffer,
                 rhi::ResourceHandle input,
                 rhi::ResourceHandle output,
                 rhi::ResourceHandle temp,
                 u32 width, u32 height, u32 layers,
                 u32 frameIndex,
                 int radius = 5, float sigma = 2.0f);

private:
    struct BlurParams {
        u32 textureWidth;
        u32 textureHeight;
        s32 blurRadius;
        float sigma;
        u32 arrayLayer;
        u32 direction; // 0: Horizontal, 1: Vertical
        u32 padding[2];
    };
    // Keep the CPU block byte-for-byte compatible with the Vulkan 2D kernel's
    // std140 block.  In particular, direction is at byte 20; the legacy
    // WGSL module has a different 16-byte block and is kept for its array path.
    static_assert(sizeof(BlurParams) == 32, "BlurParams must remain a 32-byte UBO");
    static_assert(offsetof(BlurParams, direction) == 20, "BlurParams.direction offset changed");

    rhi::RHIDeviceBase* device_ = nullptr;
    rhi::ShaderHandle computeShader_ = rhi::handles::INVALID_SHADER;
    rhi::ShaderHandle computeShader2D_ = rhi::handles::INVALID_SHADER;
    rhi::PipelineLayoutHandle pipelineLayout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    rhi::PipelineHandle pipeline_ = rhi::handles::INVALID_PIPELINE;
    // T8.13: 2D-texture variant of the blur kernel — the VSM moments blur
    // passes plain 2D textures; binding them to the texture2d_array kernel
    // trips Metal validation (MTLTextureType2D vs 2DArray) and drops the blur.
    rhi::PipelineHandle pipeline2D_ = rhi::handles::INVALID_PIPELINE;
    rhi::DescriptorSetLayoutHandle descriptorSetLayout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    
    // Resource Management
    // We use a ring buffer of descriptor sets to handle dynamic texture bindings.
    // Each Execute consumes 2 sets (H + V pass); 16/frame is ample headroom.
    // NOTE: Vulkan's per-layout descriptor pool caps at 256 sets — the old
    // 128×3 = 384 pre-allocation exhausted it (256 vkAllocateDescriptorSets
    // failures) the first time BlurPass ran on Vulkan (VSM shadows).
    static constexpr u32 MAX_SETS_PER_FRAME = 16; // Enough for many layers
    rhi::DescriptorSetHandle setPool_[rhi::MAX_FRAMES_IN_FLIGHT][MAX_SETS_PER_FRAME];
    u32 currentSetIndex_[rhi::MAX_FRAMES_IN_FLIGHT] = {0};
    
    // Dynamic Parameter Buffer
    rhi::ResourceHandle paramBuffer_[rhi::MAX_FRAMES_IN_FLIGHT];
    void* paramBufferMapped_[rhi::MAX_FRAMES_IN_FLIGHT];
    u32 paramBufferOffset_[rhi::MAX_FRAMES_IN_FLIGHT] = {0};
    static constexpr u32 MAX_PARAM_BUFFER_SIZE = 1024 * 1024; // 1MB
    
    rhi::DescriptorSetHandle GetDescriptorSet(u32 frameIndex, 
                                            rhi::ResourceHandle input, 
                                            rhi::ResourceHandle output, 
                                            u32 paramOffset);
};

} // namespace prism::graphics
