#include "Graphics/Passes/BlurPass.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include <fstream>
#include <iostream>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

BlurPass::BlurPass() {
    // r9: Initialize() may fail before the per-frame resources are created
    // (e.g. shader file missing on a fresh D3D12 tree); Shutdown() must then
    // see INVALID handles instead of uninitialized garbage. Garbage handles
    // that reach device_->Destroy*() poison free_list slots (double remove
    // re-runs ~T() over 0xCC-stamped memory, clobbered vptr -> AV).
    for (u32 i = 0; i < rhi::MAX_FRAMES_IN_FLIGHT; ++i) {
        paramBuffer_[i] = rhi::handles::INVALID_RESOURCE;
        paramBufferMapped_[i] = nullptr;
        for (u32 j = 0; j < MAX_SETS_PER_FRAME; ++j) {
            setPool_[i][j] = rhi::handles::INVALID_DESCRIPTOR_SET;
        }
    }
}

BlurPass::~BlurPass() {
    Shutdown();
}

bool BlurPass::Initialize(rhi::RHIDeviceBase* device, rhi::DataFormat storageFormat) {
    device_ = device;
    if (!device_) return false;

    // 1. Load Shader
    auto platform = device_->GetPlatform();
    const char* shaderName = "BlurPass";
    if (platform == rhi::RHIPlatform::Vulkan) {
        // The SPIR-V storage image type must match the bound image view.
        if (storageFormat == rhi::DataFormat::RG32_Float) shaderName = "BlurPassRG32F";
        else if (storageFormat != rhi::DataFormat::RGBA16_Float) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "BlurPass: Unsupported Vulkan storage format "
                                               << static_cast<u32>(storageFormat) << std::endl;
            return false;
        }
    }
    std::string shaderPath = utils::ShaderRegistry::GetShaderPath(platform, shaderName);
    std::ifstream file(shaderPath, std::ios::ate | std::ios::binary);
    if (!file.is_open()) {
        // Portable fallback: $PRIMAL_SHADER_ROOT -> cwd ancestors -> exe
        // ancestors (ShaderRegistry). No hardcoded machine-specific paths —
        // on failure we report and bail so Shutdown() stays clean.
        shaderPath = utils::ShaderRegistry::ResolveShaderPath(shaderPath);
        file.open(shaderPath, std::ios::ate | std::ios::binary);
    }

    if (!file.is_open()) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "BlurPass: Failed to open shader file: " << shaderPath << std::endl;
        return false;
    }
    
    size_t fileSize = (size_t)file.tellg();
    // Binary formats must be handed to CreateShader at their exact encoded
    // size: SPIR-V (Vulkan) is 4-byte-aligned and rejects a trailing null
    // byte; DXBC (.cso, D3D12) must match the container's encoded size —
    // fileSize+1 fails CreateComputePipelineState with 0x80070057 ("Encoded
    // Compute Shader size doesn't match specified size", r9-win BlurPass).
    // Metal/Dawn source text keeps the null terminator for runtime compile.
    // Sniff the leading magic so the branch follows the actual file content
    // (03 02 23 07 = SPIR-V little-endian, "DXBC" = D3D12 container).
    char magic[4] = {};
    if (fileSize >= 4) {
        file.seekg(0);
        file.read(magic, sizeof(magic));
        file.clear();
    }
    const bool isBinarySpirV = fileSize >= 4 &&
        magic[0] == '\x03' && magic[1] == '\x02' && magic[2] == '\x23' && magic[3] == '\x07';
    const bool isBinaryDxbc = fileSize >= 4 &&
        magic[0] == 'D' && magic[1] == 'X' && magic[2] == 'B' && magic[3] == 'C';
    const bool isBinaryShader = isBinarySpirV || isBinaryDxbc;
    size_t codeSize = isBinaryShader ? fileSize : fileSize + 1;
    utl::vector<char> buffer(codeSize);
    file.seekg(0);
    file.read(buffer.data(), fileSize);
    if (!isBinaryShader) buffer[fileSize] = '\0';
    file.close();

    computeShader_ = device_->CreateShader(buffer.data(), codeSize, rhi::ShaderStage::Compute, "blurCS");
    if (computeShader_ == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "BlurPass: Failed to create compute shader" << std::endl;
        return false;
    }
    // Metal uses separate entry points for 2D and array textures.
    // Both Vulkan modules use 2D views and export blurCS.
    if (platform == rhi::RHIPlatform::Metal) {
        computeShader2D_ = device_->CreateShader(buffer.data(), codeSize, rhi::ShaderStage::Compute, "blurCS2D");
        if (computeShader2D_ == rhi::handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "BlurPass: Failed to create 2D compute shader" << std::endl;
            return false;
        }
    }
    
    // 2. Create DescriptorSetLayout
    utl::vector<rhi::DescriptorSetLayoutBinding> bindings;
    // Binding 0: Input Texture (Read)
    {
        rhi::DescriptorSetLayoutBinding b;
        b.binding = 0;
        b.descriptorType = rhi::DescriptorType::SampledImage;
        b.descriptorCount = 1;
        b.stageFlags = rhi::ShaderStage::Compute;
        bindings.push_back(b);
    }
    // Binding 1: Output Texture (Write)
    {
        rhi::DescriptorSetLayoutBinding b;
        b.binding = 1;
        b.descriptorType = rhi::DescriptorType::StorageImage;
        b.descriptorCount = 1;
        b.stageFlags = rhi::ShaderStage::Compute;
        bindings.push_back(b);
    }
    // Binding 2: Params (Uniform Buffer)
    {
        rhi::DescriptorSetLayoutBinding b;
        b.binding = 2;
        b.descriptorType = rhi::DescriptorType::UniformBuffer;
        b.descriptorCount = 1;
        b.stageFlags = rhi::ShaderStage::Compute;
        bindings.push_back(b);
    }
    
    rhi::DescriptorSetLayoutDesc dslDesc;
    dslDesc.bindings = bindings.data();
    dslDesc.bindingCount = (u32)bindings.size();
    
    descriptorSetLayout_ = device_->CreateDescriptorSetLayout(dslDesc);

    if (descriptorSetLayout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        return false;
    }
    
    // 3. Create PipelineLayout
    rhi::PipelineLayoutDesc plDesc;
    plDesc.setLayouts = &descriptorSetLayout_;
    plDesc.setLayoutCount = 1;
    pipelineLayout_ = device_->CreatePipelineLayout(plDesc);
    
    // 4. Create Pipeline
    rhi::ComputePipelineDesc pDesc;
    pDesc.computeShader = computeShader_;
    pDesc.layout = pipelineLayout_;
    pDesc.threadGroupSize = {8, 8, 1}; // Matches dispatch logic (width+7)/8
    pipeline_ = device_->CreateComputePipeline(pDesc);

    if (pipeline_ == rhi::handles::INVALID_PIPELINE) {
        return false;
    }

    // T8.13: 2D variant pipeline (same layout — the 2D kernel's bindings
    // match the array kernel's slots). Metal-only, see the shader note above;
    // Execute() falls back to pipeline_ where pipeline2D_ is invalid.
    if (platform == rhi::RHIPlatform::Metal) {
        pDesc.computeShader = computeShader2D_;
        pipeline2D_ = device_->CreateComputePipeline(pDesc);
    }
    
    // 5. Create Param Buffers
    rhi::BufferDesc bufferDesc{
        MAX_PARAM_BUFFER_SIZE,
        rhi::BufferType::Constant,
        rhi::GPUMemoryUsage::Dynamic,
        rhi::GPUMemoryUsage::Dynamic,
        0
    };
    
    for (u32 i = 0; i < rhi::MAX_FRAMES_IN_FLIGHT; ++i) {
        paramBuffer_[i] = device_->CreateBuffer(bufferDesc);
        paramBufferMapped_[i] = device_->MapBuffer(paramBuffer_[i]);
        
        // Init Descriptor Pool
        for (u32 j = 0; j < MAX_SETS_PER_FRAME; ++j) {
            rhi::DescriptorSetDesc dsDesc;
            dsDesc.layout = descriptorSetLayout_;
            setPool_[i][j] = device_->CreateDescriptorSet(dsDesc);
            // std::cout << "BlurPass: DescriptorSet created [" << i << "][" << j << "]: " << (u64)setPool_[i][j] << std::endl;
        }
    }
    
    return true;
}

void BlurPass::Shutdown() {
    if (!device_) return;
    
    for (u32 i = 0; i < rhi::MAX_FRAMES_IN_FLIGHT; ++i) {
        if (paramBuffer_[i] != rhi::handles::INVALID_RESOURCE) {
            device_->UnmapBuffer(paramBuffer_[i]);
            device_->DestroyBuffer(paramBuffer_[i]);
        }
        for (u32 j = 0; j < MAX_SETS_PER_FRAME; ++j) {
            if (setPool_[i][j] != rhi::handles::INVALID_RESOURCE) {
                device_->DestroyDescriptorSet(setPool_[i][j]);
            }
        }
    }
    
    if (pipeline_ != rhi::handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(pipeline_);
        if (pipeline2D_ != rhi::handles::INVALID_PIPELINE) device_->DestroyPipeline(pipeline2D_);
    }
    if (pipelineLayout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(pipelineLayout_);
    }
    if (descriptorSetLayout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(descriptorSetLayout_);
    }
    if (computeShader_ != rhi::handles::INVALID_SHADER) {
        device_->DestroyShader(computeShader_);
    }
    
    device_ = nullptr;
}

rhi::DescriptorSetHandle BlurPass::GetDescriptorSet(u32 frameIndex, 
                                                   rhi::ResourceHandle input, 
                                                   rhi::ResourceHandle output, 
                                                   u32 paramOffset) {
    u32 index = currentSetIndex_[frameIndex]++;
    if (index >= MAX_SETS_PER_FRAME) {
        // Simple wrap around strategy
        index = 0;
        currentSetIndex_[frameIndex] = 1;
    }
    
    rhi::DescriptorSetHandle set = setPool_[frameIndex][index];
    
    // Update Descriptor Set
    utl::vector<rhi::WriteDescriptorSet> writes;
    
    // Input
    rhi::DescriptorImageInfo inputInfo;
    inputInfo.imageView = input;
    inputInfo.imageLayout = rhi::ResourceState::ShaderResource;
    
    rhi::WriteDescriptorSet inputWrite;
    inputWrite.dstSet = set;
    inputWrite.dstBinding = 0;
    inputWrite.descriptorCount = 1;
    inputWrite.descriptorType = rhi::DescriptorType::SampledImage;
    inputWrite.imageInfo = &inputInfo;
    writes.push_back(inputWrite);
    
    // Output
    rhi::DescriptorImageInfo outputInfo;
    outputInfo.imageView = output;
    outputInfo.imageLayout = rhi::ResourceState::UnorderedAccess;
    
    rhi::WriteDescriptorSet outputWrite;
    outputWrite.dstSet = set;
    outputWrite.dstBinding = 1;
    outputWrite.descriptorCount = 1;
    outputWrite.descriptorType = rhi::DescriptorType::StorageImage;
    outputWrite.imageInfo = &outputInfo;
    writes.push_back(outputWrite);
    
    // Params
    rhi::DescriptorBufferInfo bufferInfo;
    bufferInfo.buffer = paramBuffer_[frameIndex];
    bufferInfo.offset = paramOffset;
    bufferInfo.range = sizeof(BlurParams);
    
    rhi::WriteDescriptorSet paramWrite;
    paramWrite.dstSet = set;
    paramWrite.dstBinding = 2;
    paramWrite.descriptorCount = 1;
    paramWrite.descriptorType = rhi::DescriptorType::UniformBuffer;
    paramWrite.bufferInfo = &bufferInfo;
    writes.push_back(paramWrite);
    
    device_->UpdateDescriptorSets((u32)writes.size(), writes.data());
    
    return set;
}

void BlurPass::Execute(rhi::RHICommandBuffer* cmdBuffer,
                       rhi::ResourceHandle input,
                       rhi::ResourceHandle output,
                       rhi::ResourceHandle temp,
                       u32 width, u32 height, u32 layers,
                       u32 frameIndex,
                       int radius, float sigma) {
    
    // Guard: if Initialize failed (invalid pipeline / unmapped params), no-op
    // rather than crash writing an unmapped param buffer.
    if (pipeline_ == rhi::handles::INVALID_PIPELINE ||
        !paramBufferMapped_[frameIndex] || !cmdBuffer) return;
    // TEMP usage 审计：blurCS2D 写 output 需 UnorderedAccess；0x01 纹理会
    // 触发 validation assert（开）/ 设备丢失（关）。句柄供反查创建点。
    // Metal：blurCS2D 以 storage 写 output——output 纹理若创建时缺
    // UnorderedAccess（usage 仅 ShaderResource），写入会触发 validation
    // assert（开）/ GPU 页 fault 设备丢失（关）。跳过并告警一次。
    if (device_->GetPlatform() == rhi::RHIPlatform::Metal) {
        static bool writeWarned = false;
        const u32 usageBits = device_->QueryTextureUsage(output);
        if (!(usageBits & 2u)) {
            if (!writeWarned) {
                writeWarned = true;
                PRIMAL_LOG_STREAM(Error, "Engine") << "[BlurPass] output texture (handle=" << output
                          << ") lacks ShaderWrite usage — blur skipped, usageBits=" << usageBits << std::endl;
            }
            return;
        }
        static int usageDbg = 0;
        if (usageDbg < 30) {
            ++usageDbg;
            PRIMAL_LOG_STREAM(Error, "Engine") << "[BLUR_USE] output=" << output
                      << " outUsage=" << usageBits
                      << " temp=" << temp << " tempUsage=" << device_->QueryTextureUsage(temp)
                      << " w=" << width << " frameIdx=" << frameIndex << std::endl;
        }
    }

    static u32 lastFrameIndex = -1;
    if (lastFrameIndex != frameIndex) {
        paramBufferOffset_[frameIndex] = 0;
        currentSetIndex_[frameIndex] = 0;
        lastFrameIndex = frameIndex;
    }

    // Barrier: Prepare Temp for writing (ShaderResource -> UnorderedAccess)
    // Assuming Temp was ShaderResource from previous frame or Undefined
    rhi::ResourceBarrier tempBarrier;
    tempBarrier.resource = temp;
    tempBarrier.beforeState = rhi::ResourceState::ShaderResource; // Or Undefined if first use
    tempBarrier.afterState = rhi::ResourceState::UnorderedAccess;
    tempBarrier.subresource = rhi::RHI_ALL_SUBRESOURCES;
    cmdBuffer->InsertBarrier(&tempBarrier, 1);
    cmdBuffer->BindComputePipeline(
        (layers == 1 && pipeline2D_ != rhi::handles::INVALID_PIPELINE) ? pipeline2D_ : pipeline_);
    
    
    // Pass 1: Horizontal (Input -> Temp)
    {
        u32 offset = paramBufferOffset_[frameIndex];
        offset = (offset + 255) & ~255; // Alignment
        
        if (offset + sizeof(BlurParams) > MAX_PARAM_BUFFER_SIZE) {
            PRIMAL_LOG_STREAM(Error, "Engine") << "BlurPass: Param buffer full!" << std::endl;
            return;
        }
        
        BlurParams* params = (BlurParams*)((u8*)paramBufferMapped_[frameIndex] + offset);
        params->textureWidth = width;
        params->textureHeight = height;
        params->blurRadius = radius;
        params->sigma = sigma;
        params->arrayLayer = 0; 
        params->direction = 0; // Horizontal
        
        paramBufferOffset_[frameIndex] = offset + sizeof(BlurParams);
        
        rhi::DescriptorSetHandle set = GetDescriptorSet(frameIndex, input, temp, offset);
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, pipelineLayout_, 0, 1, &set, 0, nullptr);
        {   static int d1 = 0; if (d1 < 12) { ++d1;
            PRIMAL_LOG_STREAM(Error, "Engine") << "[BLUR_P1] in=" << input << "("
                << device_->QueryTextureUsage(input) << ") out/temp=" << temp << "("
                << device_->QueryTextureUsage(temp) << ") set=" << set << std::endl; } }
        
        u32 groupX = (width + 8 - 1) / 8;
        u32 groupY = (height + 8 - 1) / 8;
        cmdBuffer->Dispatch(groupX, groupY, layers);
    }
    
    // Barrier: Wait for Temp write to finish AND Prepare Output for writing
    utl::vector<rhi::ResourceBarrier> barriers;
    
    // Temp: UAV -> SRV
    rhi::ResourceBarrier tempReadBarrier;
    tempReadBarrier.resource = temp;
    tempReadBarrier.beforeState = rhi::ResourceState::UnorderedAccess;
    tempReadBarrier.afterState = rhi::ResourceState::ShaderResource;
    tempReadBarrier.subresource = rhi::RHI_ALL_SUBRESOURCES;
    barriers.push_back(tempReadBarrier);

    // Output: SRV -> UAV
    // Note: Output might be same as Input, which was SRV in Pass 1
    rhi::ResourceBarrier outWriteBarrier;
    outWriteBarrier.resource = output;
    outWriteBarrier.beforeState = rhi::ResourceState::ShaderResource;
    outWriteBarrier.afterState = rhi::ResourceState::UnorderedAccess;
    outWriteBarrier.subresource = rhi::RHI_ALL_SUBRESOURCES;
    barriers.push_back(outWriteBarrier);

    cmdBuffer->InsertBarrier(barriers.data(), (u32)barriers.size());
    
    // Pass 2: Vertical (Temp -> Output)
    {
        u32 offset = paramBufferOffset_[frameIndex];
        offset = (offset + 255) & ~255;
        
        if (offset + sizeof(BlurParams) > MAX_PARAM_BUFFER_SIZE) {
            return;
        }
        
        BlurParams* params = (BlurParams*)((u8*)paramBufferMapped_[frameIndex] + offset);
        params->textureWidth = width;
        params->textureHeight = height;
        params->blurRadius = radius;
        params->sigma = sigma;
        params->arrayLayer = 0;
        params->direction = 1; // Vertical
        
        paramBufferOffset_[frameIndex] = offset + sizeof(BlurParams);
        
        rhi::DescriptorSetHandle set = GetDescriptorSet(frameIndex, temp, output, offset);
        cmdBuffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, pipelineLayout_, 0, 1, &set, 0, nullptr);
        {   static int d2 = 0; if (d2 < 12) { ++d2;
            PRIMAL_LOG_STREAM(Error, "Engine") << "[BLUR_P2] in/temp=" << temp << "("
                << device_->QueryTextureUsage(temp) << ") out=" << output << "("
                << device_->QueryTextureUsage(output) << ") set=" << set << std::endl; } }
        
        u32 groupX = (width + 8 - 1) / 8;
        u32 groupY = (height + 8 - 1) / 8;
        cmdBuffer->Dispatch(groupX, groupY, layers);
    }
    
    // Barrier: Wait for Output write to finish
    rhi::ResourceBarrier outBarrier;
    outBarrier.resource = output;
    outBarrier.beforeState = rhi::ResourceState::UnorderedAccess;
    outBarrier.afterState = rhi::ResourceState::ShaderResource;
    outBarrier.subresource = rhi::RHI_ALL_SUBRESOURCES;
    cmdBuffer->InsertBarrier(&outBarrier, 1);
}

} // namespace prism::graphics
