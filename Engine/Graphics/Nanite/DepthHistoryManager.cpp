#include "DepthHistoryManager.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHICommand.h"
#include "../Dawn/ShaderLoader.h"
#include "Graphics/Utils/ComputeViewAccess.h"
#include "../Utils/ShaderRegistry.h"
#include <iostream>
#include <fstream>
#include <vector>
#include "Engine/Common/CoreLogStream.h"
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
// iOS：dev 绝对路径不可用——真机缺文件；模拟器读 ~/Desktop（TCC 保护目录）
// 令 open() 无限阻塞（2026-11-27 实测）。指向必然不存在的相对路径使候选
// 快速失败，模块按既定路径软降级；桌面指向不变。
#include <TargetConditionals.h>
#define PRIMAL_DEV_ROOT "primal_dev_root_unavailable/"
#else
#define PRIMAL_DEV_ROOT "/Users/zhanyuanwei/Desktop/GameEngine_VulkanCPP/"
#endif

namespace prism::graphics::nanite {

DepthHistoryManager::~DepthHistoryManager() {
    Shutdown();
}

bool DepthHistoryManager::Initialize(rhi::RHIDeviceBase* device, const Config& config) {
    if (initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Already initialized" << std::endl;
        return false;
    }

    if (!device) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Invalid device pointer" << std::endl;
        return false;
    }

    device_ = device;
    config_ = config;

    if (config_.buffer_count < 2 || config_.buffer_count > depth_buffers_.size()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Invalid buffer count: " << config_.buffer_count
                  << " (must be 2-" << depth_buffers_.size() << ")" << std::endl;
        return false;
    }

    if (!CreateDepthResources()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to create depth resources" << std::endl;
        return false;
    }

    if (!CreateCopyPipeline()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to create depth copy pipeline" << std::endl;
        return false;
    }

    initialized_ = true;
    return true;
}

void DepthHistoryManager::ReleaseTextures() {
    for (auto& buffer : depth_buffers_) {
        if (buffer.texture != rhi::handles::INVALID_RESOURCE) device_->DestroyTexture(buffer.texture);
        buffer = {};
    }
    current_write_index_ = 0;
}

bool DepthHistoryManager::Resize(u32 width, u32 height) {
    std::lock_guard<std::mutex> lock(mutex_);
    ReleaseTextures();
    config_.width = width;
    config_.height = height;
    return CreateDepthResources();
}

void DepthHistoryManager::Shutdown() {
    if (!device_) return;

    std::lock_guard<std::mutex> lock(mutex_);

    ReleaseTextures();

    if (depth_copy_pipeline_ != rhi::handles::INVALID_PIPELINE)
        device_->DestroyPipeline(depth_copy_pipeline_);
    if (depth_copy_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT)
        device_->DestroyPipelineLayout(depth_copy_layout_);
    if (depth_copy_ds_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        device_->DestroyDescriptorSetLayout(depth_copy_ds_layout_);
    for (u32 s = 0; s < kCopySetSlots; ++s) {
        if (depth_copy_ds_[s] != rhi::handles::INVALID_DESCRIPTOR_SET)
            device_->DestroyDescriptorSet(depth_copy_ds_[s]);
        depth_copy_ds_[s] = rhi::handles::INVALID_DESCRIPTOR_SET;
    }
    if (depth_copy_cb_ != rhi::handles::INVALID_RESOURCE)
        device_->DestroyBuffer(depth_copy_cb_);

    depth_copy_pipeline_ = rhi::handles::INVALID_PIPELINE;
    depth_copy_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    depth_copy_ds_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    depth_copy_cb_ = rhi::handles::INVALID_RESOURCE;

    initialized_ = false;
    device_ = nullptr;
}

bool DepthHistoryManager::CreateDepthResources() {
//    std::cout << "[DepthHistoryManager] Creating depth resources..." << std::endl;

    // Create depth textures for each buffer
    for (size_t i = 0; i < config_.buffer_count; ++i) {
        rhi::TextureDesc depthDesc{};
        depthDesc.size = { config_.width, config_.height, 1 };
        depthDesc.format = config_.format;
        depthDesc.type = rhi::TextureType::Texture2D;
        depthDesc.mipLevels = 1; // Single mip level for depth history
        depthDesc.usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopyDest | rhi::TextureUsage::UnorderedAccess;

        depth_buffers_[i].texture = device_->CreateTexture(depthDesc);
        if (depth_buffers_[i].texture == rhi::handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to create depth texture " << i << std::endl;
            return false;
        }

        depth_buffers_[i].frame_index = 0xFFFFFFFF;
        depth_buffers_[i].is_valid = false;

//        std::cout << "  Created depth buffer " << i << std::endl;
    }

    return true;
}

bool DepthHistoryManager::StoreCurrentFrameDepth(rhi::ResourceHandle depth_texture,
                                                rhi::RHICommandBuffer* cmd_buffer,
                                                u32 frame_index) {
    if (!initialized_ || !cmd_buffer) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Not initialized or invalid command buffer" << std::endl;
        return false;
    }

    if (depth_texture == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Invalid source depth texture" << std::endl;
        return false;
    }

    std::lock_guard<std::mutex> lock(mutex_);

    // Determine which buffer to write to (round-robin through buffers)
    u32 write_index = frame_index % config_.buffer_count;

    // Copy current depth to history buffer
    if (!CopyDepthTexture(depth_texture, depth_buffers_[write_index].texture, cmd_buffer, write_index)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to copy depth texture to buffer " << write_index << std::endl;
        return false;
    }

    // Update buffer metadata
    depth_buffers_[write_index].frame_index = frame_index;
    depth_buffers_[write_index].is_valid = true;
    current_write_index_ = write_index;

//    std::cout << "[DepthHistoryManager] Stored frame " << frame_index
//              << " depth in buffer " << write_index << std::endl;

    return true;
}

DepthHistoryManager::DepthBuffer DepthHistoryManager::GetPreviousFrameDepth(u32 frame_index) const {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Not initialized" << std::endl;
        return {};
    }

    // Calculate which buffer contains the previous frame
    // If current frame is N, we want frame N-1
    u32 prev_frame_index = (frame_index == 0) ? 0 : frame_index - 1;
    u32 prev_buffer_index = prev_frame_index % config_.buffer_count;

    const auto& buffer = depth_buffers_[prev_buffer_index];

    // Validate that this buffer actually contains the previous frame
    if (buffer.frame_index != prev_frame_index || !buffer.is_valid) {
//        std::cout << "[DepthHistoryManager] Previous frame depth not available (frame "
//                  << prev_frame_index << " in buffer " << prev_buffer_index << ")" << std::endl;
        return {}; // Return invalid buffer
    }

//    std::cout << "[DepthHistoryManager] Retrieved previous frame " << prev_frame_index
//              << " from buffer " << prev_buffer_index << std::endl;

    return buffer;
}

DepthHistoryManager::DepthBuffer DepthHistoryManager::GetCurrentFrameDepth(u32 frame_index) const {
    std::lock_guard<std::mutex> lock(mutex_);

    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Not initialized" << std::endl;
        return {};
    }

    u32 current_buffer_index = frame_index % config_.buffer_count;
    return depth_buffers_[current_buffer_index];
}

bool DepthHistoryManager::IsPreviousFrameDepthAvailable(u32 frame_index) const {
    auto prev_depth = GetPreviousFrameDepth(frame_index);
    return prev_depth.is_valid && prev_depth.texture != rhi::handles::INVALID_RESOURCE;
}

bool DepthHistoryManager::CopyDepthTexture(rhi::ResourceHandle source,
                                          rhi::ResourceHandle destination,
                                          rhi::RHICommandBuffer* cmd_buffer,
                                          u32 frame_slot) {
    if (!device_ || !cmd_buffer) return false;
    if (source == rhi::handles::INVALID_RESOURCE || destination == rhi::handles::INVALID_RESOURCE) return false;
    if (depth_copy_pipeline_ == rhi::handles::INVALID_PIPELINE) return false;

    // Update descriptor set: source = SampledImage, destination = StorageImage
    const rhi::DescriptorSetHandle copySet = depth_copy_ds_[frame_slot % kCopySetSlots];
    rhi::DescriptorImageInfo srcInfo{ rhi::handles::INVALID_SAMPLER, source, rhi::ResourceState::ShaderResource };
    rhi::DescriptorImageInfo dstInfo{ rhi::handles::INVALID_SAMPLER, destination, rhi::ResourceState::UnorderedAccess };

    rhi::WriteDescriptorSet writes[2];
    writes[0] = { copySet, 0, 0, 1, rhi::DescriptorType::SampledImage, &srcInfo, nullptr };
    writes[1] = { copySet, 1, 0, 1, rhi::DescriptorType::StorageImage, &dstInfo, nullptr };

    device_->UpdateDescriptorSets(2, writes);

    // Vulkan: explicit layout transitions. The source may sit in DepthStencil
    // (left by the last RG pass) or ShaderResource (post-resolve barrier), and
    // the history texture must be GENERAL for the r32f imageStore. Unknown-as-old
    // accepts either source state — same pattern as HZBSystem's HZB copy. Metal
    // has no image layouts and needs none of this.
    if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
        device_->GetPlatform() == rhi::RHIPlatform::D3D12) {
        rhi::ResourceBarrier barriers[2]{};
        barriers[0].resource = source;
        barriers[0].beforeState = rhi::ResourceState::Unknown;
        barriers[0].afterState = rhi::ResourceState::ShaderResource;
        barriers[0].subresource = 0xFFFFFFFF;
        barriers[0].queueFamily = 0xFFFFFFFF;
        barriers[1].resource = destination;
        barriers[1].beforeState = rhi::ResourceState::Unknown;
        barriers[1].afterState = rhi::ResourceState::UnorderedAccess;
        barriers[1].subresource = 0;
        barriers[1].queueFamily = 0xFFFFFFFF;
        cmd_buffer->InsertBarrier(barriers, 2);
    }

    u32 groupsX = (config_.width + 15) / 16;
    u32 groupsY = (config_.height + 15) / 16;

    cmd_buffer->BindComputePipeline(depth_copy_pipeline_);
    rhi::DescriptorSetHandle dsHandle = copySet;
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, depth_copy_layout_, 0, 1, &dsHandle, 0, nullptr);
    cmd_buffer->Dispatch(groupsX, groupsY, 1);
    cmd_buffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead
    );

    // Vulkan: the copy left the history texture in GENERAL (UnorderedAccess).
    // Downstream consumers (TAAPass's prevDepth binding) sample it as
    // SHADER_READ_ONLY — transition back so the recorded descriptor layout
    // matches the actual one next frame. Metal has no layouts.
    if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
        device_->GetPlatform() == rhi::RHIPlatform::D3D12) {
        rhi::ResourceBarrier srBarrier{};
        srBarrier.resource = destination;
        srBarrier.beforeState = rhi::ResourceState::UnorderedAccess;
        srBarrier.afterState = rhi::ResourceState::ShaderResource;
        srBarrier.subresource = 0;
        srBarrier.queueFamily = 0xFFFFFFFF;
        cmd_buffer->InsertBarrier(&srBarrier, 1);
    }

    return true;
}

bool DepthHistoryManager::CreateCopyPipeline() {
    // Descriptor layout: texture(0) = SampledImage (D32 depth), texture(1) = StorageImage (R32 history)
    rhi::DescriptorSetLayoutBinding bindings[] = {
        { 0, rhi::DescriptorType::SampledImage, 1, rhi::ShaderStage::Compute, nullptr },
        { 1, rhi::DescriptorType::StorageImage, 1, rhi::ShaderStage::Compute, nullptr }
    };
    const bool isVulkan = device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                           device_->GetPlatform() == rhi::RHIPlatform::D3D12;
    if (isVulkan) {
        // SPIR-V storage image is declared r32f (HZBCopy.wgsl) — annotate the
        // layout like HZBSystem's copy-stage layout.
        bindings[1].format = rhi::DataFormat::R32_Float;
    }

    rhi::DescriptorSetLayoutDesc layoutDesc{ 2, bindings };
    utils::ExactComputeReads(device_->GetPlatform(), bindings, layoutDesc.bindingCount, {0});
    depth_copy_ds_layout_ = device_->CreateDescriptorSetLayout(layoutDesc);
    if (depth_copy_ds_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;

    rhi::PipelineLayoutDesc pipelineLayoutDesc{ 1, &depth_copy_ds_layout_, 0, nullptr };
    depth_copy_layout_ = device_->CreatePipelineLayout(pipelineLayoutDesc);
    if (depth_copy_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) return false;

    // Load HZBGeneration shader (contains copy_depth_to_hzb_mip0 entry point)
    rhi::ShaderHandle shader = rhi::handles::INVALID_SHADER;
    if (isVulkan) {
        // Vulkan: reuse Nanite/HZBCopy.spv (naga product of
        // Dawn/shaders/Nanite/HZBCopy.wgsl) — a 1:1 port of HZBGeneration.metal's
        // copy_depth_to_hzb_mip0: texel-fetch source depth, clamp NaN/Inf to 1.0,
        // store to R32F. Its 16x16 workgroup matches the dispatch below.
        // Same load pattern as HZBSystem: CWD-relative first, worktree root second.
        // D3D12 与 Vulkan 同形：按设备平台解析（spv / .cso 镜像）。
        const std::string relPath =
            utils::ShaderRegistry::GetNaniteShaderPath(device_->GetPlatform(), "HZBCopy");
        const std::string candidates[2] = {
            relPath,
            utils::ShaderRegistry::ResolveShaderPath(relPath),
        };
        std::vector<u8> bytecode;
        for (const auto& path : candidates) {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file.is_open()) continue;
            std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);
            bytecode.resize(static_cast<size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytecode.data()), size)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to read SPIR-V: " << path << std::endl;
                return false;
            }
            break;
        }
        if (bytecode.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to load HZBCopy SPIR-V\n"
                      << "  tried: " << candidates[0] << "\n"
                      << "  tried: " << candidates[1] << std::endl;
            return false;
        }
        shader = device_->CreateShader(
            bytecode.data(), bytecode.size(), rhi::ShaderStage::Compute, "copy_depth_to_hzb_mip0");
    } else {
#ifdef __EMSCRIPTEN__
        std::string code = prism::graphics::dawn::LoadWGSL("HZBGeneration");
        if (code.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to load HZBGeneration.wgsl from MEMFS" << std::endl;
            return false;
        }
#else
        // Metal: HZBGeneration.metal contains the copy_depth_to_hzb_mip0 entry point
        const std::string relPath = "Engine/Graphics/Metal/shaders/HZBGeneration.metal";
        std::string shaderPath = utils::ShaderRegistry::ResolveShaderPath(relPath);
        std::ifstream file(shaderPath);
        if (!file.is_open()) {
            shaderPath = PRIMAL_DEV_ROOT "Engine/Graphics/Metal/shaders/HZBGeneration.metal";
            file.open(shaderPath);
        }
        if (!file.is_open()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to open shader: " << shaderPath << std::endl;
            return false;
        }
        std::string code((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        file.close();
#endif

        shader = device_->CreateShader(code.data(), code.size(), rhi::ShaderStage::Compute, "copy_depth_to_hzb_mip0");
    }
    if (shader == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DepthHistoryManager] Failed to create depth copy shader" << std::endl;
        return false;
    }

    rhi::ComputePipelineDesc computeDesc{};
    computeDesc.computeShader = shader;
    computeDesc.layout = depth_copy_layout_;
    // CopyDepthTexture dispatches ceil(size / 16). Metal uses this descriptor
    // for threadsPerThreadgroup; leaving the default 1x1 only copies 1/256.
    // Vulkan/D3D12 obtain the local size from their frozen shader binaries.
    if (device_->GetPlatform() == rhi::RHIPlatform::Metal)
        computeDesc.threadGroupSize = {16, 16, 1};
    depth_copy_pipeline_ = device_->CreateComputePipeline(computeDesc);
    if (depth_copy_pipeline_ == rhi::handles::INVALID_PIPELINE) return false;

    // P0.1 (03047):按帧槽创建三个 copy set(此前单 set 每帧 update 与在飞帧冲突)
    for (u32 s = 0; s < kCopySetSlots; ++s) {
        rhi::DescriptorSetDesc dsDesc{ depth_copy_ds_layout_ };
        depth_copy_ds_[s] = device_->CreateDescriptorSet(dsDesc);
        if (depth_copy_ds_[s] == rhi::handles::INVALID_DESCRIPTOR_SET) return false;
    }

    return true;
}

} // namespace prism::graphics::nanite
