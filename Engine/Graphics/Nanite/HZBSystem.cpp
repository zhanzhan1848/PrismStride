#include "HZBSystem.h"
#include "NaniteComputeAccess.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHICommand.h"
#include "../RHI/Core/RHIMath.h"
#include "../Dawn/ShaderLoader.h"
#include "../Utils/ShaderRegistry.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <sstream>
#include "Engine/Common/CoreLogStream.h"
namespace prism::graphics::nanite {

HZBSystem::~HZBSystem() {
    Shutdown();
}

bool HZBSystem::Initialize(rhi::RHIDeviceBase* device, const Config& config) {
    if (initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Already initialized" << std::endl;
        return false;
    }

    if (!device || !config.max_width || !config.max_height || !config.min_mip_size)
        return false;
    history_valid_ = false;
    max_history_valid_ = false;
    device_ = device;
    config_ = config;
    const char* maxHzbEnv = std::getenv("PRIMAL_MAX_HZB");
    max_hzb_enabled_ = !(maxHzbEnv && maxHzbEnv[0] == '0');

    // P0.1:池槽位必须初始化为 INVALID(-1)而非 0——0 是全局 UBO set 的
    // 合法句柄,零初始化会让懒创建检查失效、把采样描述符写进 UBO set。
    for (u32 f = 0; f < kMipPoolFrames; ++f) {
        copy_set_pool_[f] = rhi::handles::INVALID_DESCRIPTOR_SET;
        for (u32 m = 0; m < kMipPoolPerFrame; ++m) {
            mip_set_pool_[f][m] = rhi::handles::INVALID_DESCRIPTOR_SET;
        }
        for (u32 m = 0; m < kMaxMipPoolPerFrame; ++m) {
            max_mip_set_pool_[f][m] = rhi::handles::INVALID_DESCRIPTOR_SET;
        }
    }

//    std::cout << "[HZBSystem] Initializing..." << std::endl;
//    std::cout << "  Max Resolution: " << config_.max_width << "x" << config_.max_height << std::endl;
//    std::cout << "  Min Mip Size: " << config_.min_mip_size << "x" << config_.min_mip_size << std::endl;
//    std::cout << "  GPU Generation: " << (config_.generate_on_gpu ? "Enabled" : "Disabled") << std::endl;

    if (!CreateHZBResources() || !CreateHZBSampler() ||
        (config_.generate_on_gpu && !CreateHZBComputePipeline())) {
        // CPU generation is a placeholder and cannot initialize a GPU texture.
        Shutdown();
        return false;
    }

    initialized_ = true;
//    std::cout << "[HZBSystem] Initialized successfully" << std::endl;
//    std::cout << "  Mip Levels: " << mip_levels_ << std::endl;

    return true;
}

void HZBSystem::Shutdown() {
    history_valid_ = false;
    max_history_valid_ = false;
    if (!device_) return;

    // Pipeline shutdown drains submitted work before releasing these owners.
    // Partial initialization is also safe here: every slot starts invalid.
    auto release = [this](auto& handle, auto invalid, auto destroy) {
        if (handle != invalid) {
            (device_->*destroy)(handle);
            handle = invalid;
        }
    };
    using Device = rhi::RHIDeviceBase;
    for (auto& set : copy_set_pool_)
        release(set, rhi::handles::INVALID_DESCRIPTOR_SET, &Device::DestroyDescriptorSet);
    for (auto& frame : mip_set_pool_)
        for (auto& set : frame)
            release(set, rhi::handles::INVALID_DESCRIPTOR_SET, &Device::DestroyDescriptorSet);
    for (auto& frame : max_mip_set_pool_)
        for (auto& set : frame)
            release(set, rhi::handles::INVALID_DESCRIPTOR_SET, &Device::DestroyDescriptorSet);
    mip_views_.Reset(*device_);
    max_mip_views_.Reset(*device_);
    release(hzb_texture_, rhi::handles::INVALID_RESOURCE, &Device::DestroyTexture);
    release(max_hzb_texture_, rhi::handles::INVALID_RESOURCE, &Device::DestroyTexture);
    release(hzb_sampler_, rhi::handles::INVALID_SAMPLER, &Device::DestroySampler);
    release(hzb_copy_pipeline_, rhi::handles::INVALID_PIPELINE, &Device::DestroyPipeline);
    release(hzb_downsample_pipeline_, rhi::handles::INVALID_PIPELINE, &Device::DestroyPipeline);
    release(hzb_max_downsample_pipeline_, rhi::handles::INVALID_PIPELINE, &Device::DestroyPipeline);
    release(copy_shader_, rhi::handles::INVALID_SHADER, &Device::DestroyShader);
    release(mip_shader_, rhi::handles::INVALID_SHADER, &Device::DestroyShader);
    release(max_mip_shader_, rhi::handles::INVALID_SHADER, &Device::DestroyShader);
    release(hzb_copy_pipeline_layout_, rhi::handles::INVALID_PIPELINE_LAYOUT, &Device::DestroyPipelineLayout);
    release(hzb_pipeline_layout_, rhi::handles::INVALID_PIPELINE_LAYOUT, &Device::DestroyPipelineLayout);
    release(hzb_copy_descriptor_layout_, rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT, &Device::DestroyDescriptorSetLayout);
    release(hzb_descriptor_layout_, rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT, &Device::DestroyDescriptorSetLayout);

    last_result_ = {};
    last_depth_texture_ = rhi::handles::INVALID_RESOURCE;
    mip_levels_ = 0;
    max_mip_levels_ = 0;
    max_hzb_width_ = 0;
    max_hzb_height_ = 0;
    initialized_ = false;
    device_ = nullptr;
}

bool HZBSystem::CreateHZBResources() {
//    std::cout << "[HZBSystem] Creating HZB resources..." << std::endl;

    // Calculate number of mip levels
    u32 max_dim = std::max(config_.max_width, config_.max_height);
    mip_levels_ = 0;
    while (max_dim > config_.min_mip_size) {
        max_dim /= 2;
        mip_levels_++;
    }

    mip_levels_ = std::max(1u, mip_levels_);
    if (mip_levels_ > HZBMipViews::kCapacity || !CreateHZBTexture()) {
        return false;
    }

    // Stage B1: Conservative MAX-HZB pyramid (half-res mip 0 down to <= 4 px)
    // kept separate from MIN-HZB so ScreenProbeTraceHZB / SSGI / SSR keep
    // reading exact nearest-depth MIN mips.
    if (max_hzb_enabled_) {
        max_hzb_width_ = std::max(1u, config_.max_width >> 1);
        max_hzb_height_ = std::max(1u, config_.max_height >> 1);
        u32 dim = std::max(max_hzb_width_, max_hzb_height_);
        max_mip_levels_ = 1u;
        while (dim > 2u && max_mip_levels_ < HZBMipViews::kCapacity) {
            dim >>= 1;
            ++max_mip_levels_;
        }
        rhi::TextureDesc maxDesc{};
        maxDesc.size = { max_hzb_width_, max_hzb_height_, 1 };
        maxDesc.format = rhi::DataFormat::R32_Float;
        maxDesc.type = rhi::TextureType::Texture2D;
        maxDesc.mipLevels = max_mip_levels_;
        maxDesc.name = "Nanite.MaxHZB";
        maxDesc.usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::CopySource;
        max_hzb_texture_ = device_->CreateTexture(maxDesc);
        if (max_hzb_texture_ == rhi::handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Warn, "Render") << "[HZBSystem] Failed to create conservative MAX-HZB texture; falling back to MIN-HZB" << std::endl;
            max_mip_levels_ = 0;
            max_hzb_enabled_ = false;
        }
    }

//    std::cout << "[HZBSystem] HZB resources created successfully" << std::endl;
    return true;
}

bool HZBSystem::CreateHZBTexture() {
    rhi::TextureDesc hzbDesc{};
    hzbDesc.size = { config_.max_width, config_.max_height, 1 };
    hzbDesc.format = rhi::DataFormat::R32_Float;  // Color format for compute shader write access
    hzbDesc.type = rhi::TextureType::Texture2D;
    hzbDesc.mipLevels = mip_levels_;
    hzbDesc.name = "Nanite.MinHZB";
    hzbDesc.usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::CopySource;

    hzb_texture_ = device_->CreateTexture(hzbDesc);
    if (hzb_texture_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB texture" << std::endl;
        return false;
    }

//    std::cout << "[HZBSystem] HZB texture created: " << config_.max_width << "x" << config_.max_height
//              << " with " << mip_levels_ << " mip levels" << std::endl;

    return true;
}

bool HZBSystem::CreateHZBSampler() {
    rhi::SamplerDesc samplerDesc{};
    samplerDesc.minFilter = rhi::FilterMode::Linear;
    samplerDesc.magFilter = rhi::FilterMode::Linear;
    samplerDesc.mipFilter = rhi::FilterMode::Linear;
    samplerDesc.addressU = rhi::TextureAddressMode::Clamp;
    samplerDesc.addressV = rhi::TextureAddressMode::Clamp;
    samplerDesc.addressW = rhi::TextureAddressMode::Clamp;
    samplerDesc.maxLod = static_cast<float>(mip_levels_);
    // WebGPU: comparisonFunc defaults to Always which produces a comparison
    // sampler. Filtering bindings (SampledImage) require Never.
    samplerDesc.comparisonFunc = rhi::ComparisonFunc::Never;

    hzb_sampler_ = device_->CreateSampler(samplerDesc);
    if (hzb_sampler_ == rhi::handles::INVALID_SAMPLER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB sampler" << std::endl;
        return false;
    }

    return true;
}

bool HZBSystem::CreateHZBComputePipeline() {
//    std::cout << "[HZBSystem] ========== Creating HZB Compute Pipeline ==========" << std::endl;

    const rhi::RHIPlatform platform = device_->GetPlatform();
    const bool isDawn = (platform == rhi::RHIPlatform::Dawn);
    const bool isVulkan = (platform == rhi::RHIPlatform::Vulkan);
    // Dawn + Vulkan share the same DSL/descriptor semantics (separate depth/color
    // sampled image types). Metal uses a single SampledImage for both.
    // D3D12 与 Vulkan 同形（flat 绑定 + spirv-cross HLSL 同一契约）。
    const bool isCrossPlatform = isDawn || isVulkan ||
        (platform == rhi::RHIPlatform::D3D12);

    if (isCrossPlatform) {
        // ---- Dawn/Vulkan path: split copy + mip into separate layouts ----
        // Copy stage binds texture_depth_2d (SampledDepthImage); mip stage binds
        // texture_2d<f32> (SampledImage). WGSL/SPIR-V both require separate
        // layouts because the binding 0 type differs between stages.

        // Mip-stage layout (also used by existing hzb_descriptor_layout_).
        rhi::DescriptorSetLayoutBinding mipBindings[] = {
            { 0, rhi::DescriptorType::SampledImage, 1, rhi::ShaderStage::Compute, nullptr },
            { 1, rhi::DescriptorType::StorageImage, 1, rhi::ShaderStage::Compute, nullptr }
        };
        mipBindings[0].unfilterableFloat = true; // source is R32Float (UnfilterableFloat in WebGPU)
        if (ExactNaniteComputeViews(platform))
            mipBindings[0].flags = rhi::DescriptorBindingFlags::ExactAccess; // t0, output is u1
        mipBindings[1].format = rhi::DataFormat::R32_Float;  // HZBMip: texture_storage_2d<r32float, write>
        rhi::DescriptorSetLayoutDesc mipLayoutDesc{ 2, mipBindings };
        hzb_descriptor_layout_ = device_->CreateDescriptorSetLayout(mipLayoutDesc);
        if (hzb_descriptor_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB mip descriptor layout" << std::endl;
            return false;
        }

        rhi::PipelineLayoutDesc mipPLDesc{ 1, &hzb_descriptor_layout_, 0, nullptr };
        hzb_pipeline_layout_ = device_->CreatePipelineLayout(mipPLDesc);
        if (hzb_pipeline_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB mip pipeline layout" << std::endl;
            return false;
        }

        // Copy-stage layout — SampledDepthImage at binding 0, R32Float StorageImage at 1.
        rhi::DescriptorSetLayoutBinding copyBindings[] = {
            { 0, rhi::DescriptorType::SampledDepthImage, 1, rhi::ShaderStage::Compute, nullptr },
            { 1, rhi::DescriptorType::StorageImage,      1, rhi::ShaderStage::Compute, nullptr }
        };
        if (ExactNaniteComputeViews(platform))
            copyBindings[0].flags = rhi::DescriptorBindingFlags::ExactAccess; // t0, output is u1
        copyBindings[1].format = rhi::DataFormat::R32_Float;  // HZBCopy: texture_storage_2d<r32float, write>
        rhi::DescriptorSetLayoutDesc copyLayoutDesc{ 2, copyBindings };
        hzb_copy_descriptor_layout_ = device_->CreateDescriptorSetLayout(copyLayoutDesc);
        if (hzb_copy_descriptor_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB copy descriptor layout" << std::endl;
            return false;
        }

        rhi::PipelineLayoutDesc copyPLDesc{ 1, &hzb_copy_descriptor_layout_, 0, nullptr };
        hzb_copy_pipeline_layout_ = device_->CreatePipelineLayout(copyPLDesc);
        if (hzb_copy_pipeline_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB copy pipeline layout" << std::endl;
            return false;
        }

        // Shader loader: Dawn loads WGSL text (null-terminated for WGPU_STRLEN);
        // Vulkan loads SPIR-V binary (no null terminator, multiple of 4 bytes).
        auto loadShader = [platform](const char* name) -> std::vector<u8> {
#ifdef __EMSCRIPTEN__
            std::string fullName = std::string("Nanite/") + name;
            std::string src = dawn::LoadWGSL(fullName.c_str());
            if (src.empty()) return {};
            std::vector<u8> bytecode(src.begin(), src.end());
            bytecode.push_back(0);
            return bytecode;
#else
            // T4.6.5 part 35.3: try CWD-relative first, then worktree source root.
            const std::string relPath = utils::ShaderRegistry::GetNaniteShaderPath(platform, name);
            std::vector<std::string> candidates;
            candidates.push_back(relPath);
            candidates.push_back(utils::ShaderRegistry::ResolveShaderPath(relPath));

            std::ifstream file;
            std::string openedPath;
            for (const auto& candidate : candidates) {
                file.open(candidate, std::ios::binary | std::ios::ate);
                if (file.is_open()) {
                    openedPath = candidate;
                    break;
                }
            }
            if (!file.is_open()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to open shader: " << name
                          << "\n  tried: " << candidates[0]
                          << "\n  tried: " << candidates[1] << std::endl;
                return {};
            }
            std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);
            // Dawn/WGSL needs a null terminator (WGPU_STRLEN). Vulkan/SPIR-V takes
            // exact byte count (VulkanShader rejects if size % 4 != 0).
            // D3D12/DXIL 同样取精确字节（DXBC 容器）。
            size_t pad = (platform == rhi::RHIPlatform::Vulkan ||
                          platform == rhi::RHIPlatform::D3D12) ? 0 : 1;
            std::vector<u8> bytecode(static_cast<size_t>(size) + pad, 0);
            if (!file.read(reinterpret_cast<char*>(bytecode.data()), size)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to read shader: " << openedPath << std::endl;
                return {};
            }
            return bytecode;
#endif
        };

        std::vector<u8> copySrc = loadShader("HZBCopy");
        if (copySrc.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to load HZBCopy shader" << std::endl;
            return false;
        }
        std::vector<u8> mipSrc = loadShader("HZBMip");
        if (mipSrc.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to load HZBMip shader" << std::endl;
            return false;
        }
        PRIMAL_LOG_STREAM(Info, "Render") << "[HZB] Loaded shaders: HZBCopy=" << copySrc.size()
                  << " HZBMip=" << mipSrc.size() << std::endl;

        copy_shader_ = device_->CreateShader(
            copySrc.data(), copySrc.size(), rhi::ShaderStage::Compute, "copy_depth_to_hzb_mip0");
        PRIMAL_LOG_STREAM(Info, "Render") << "[HZB] copy_shader_ handle: " << copy_shader_ << std::endl;
        if (copy_shader_ == rhi::handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to compile HZB copy shader" << std::endl;
            return false;
        }

        mip_shader_ = device_->CreateShader(
            mipSrc.data(), mipSrc.size(), rhi::ShaderStage::Compute, "generate_hzb_mip_level");
        PRIMAL_LOG_STREAM(Info, "Render") << "[HZB] mip_shader_ handle: " << mip_shader_ << std::endl;
        if (mip_shader_ == rhi::handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to compile HZB mip shader" << std::endl;
            return false;
        }

        rhi::ComputePipelineDesc copyPipeDesc{};
        copyPipeDesc.layout = hzb_copy_pipeline_layout_;
        copyPipeDesc.threadGroupSize = {16, 16, 1};
        copyPipeDesc.computeShader = copy_shader_;
        PRIMAL_LOG_STREAM(Info, "Render") << "[HZB] Creating copy pipeline (shader=" << copy_shader_
                  << ", layout=" << hzb_copy_pipeline_layout_ << ")" << std::endl;
        hzb_copy_pipeline_ = device_->CreateComputePipeline(copyPipeDesc);
        PRIMAL_LOG_STREAM(Info, "Render") << "[HZB] Copy pipeline result: " << hzb_copy_pipeline_ << std::endl;
        if (hzb_copy_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB copy pipeline" << std::endl;
            return false;
        }

        rhi::ComputePipelineDesc mipPipeDesc{};
        mipPipeDesc.layout = hzb_pipeline_layout_;
        mipPipeDesc.threadGroupSize = {16, 16, 1};
        mipPipeDesc.computeShader = mip_shader_;
        hzb_downsample_pipeline_ = device_->CreateComputePipeline(mipPipeDesc);
        if (hzb_downsample_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB mip pipeline" << std::endl;
            return false;
        }

        // Stage B1: Optional conservative MAX-HZB downsample pipeline.
        // If unavailable (e.g., isolated mock fixture), degrade cleanly to MIN-HZB.
        if (max_hzb_enabled_ && max_hzb_texture_ != rhi::handles::INVALID_RESOURCE) {
            std::vector<u8> maxMipSrc = loadShader("HZBMaxMip");
            if (!maxMipSrc.empty()) {
                max_mip_shader_ = device_->CreateShader(
                    maxMipSrc.data(), maxMipSrc.size(), rhi::ShaderStage::Compute, "generate_hzb_max_mip_level");
                if (max_mip_shader_ != rhi::handles::INVALID_SHADER) {
                    rhi::ComputePipelineDesc maxPipeDesc{};
                    maxPipeDesc.layout = hzb_pipeline_layout_;
                    maxPipeDesc.threadGroupSize = {16, 16, 1};
                    maxPipeDesc.computeShader = max_mip_shader_;
                    hzb_max_downsample_pipeline_ = device_->CreateComputePipeline(maxPipeDesc);
                }
            }
            if (hzb_max_downsample_pipeline_ == rhi::handles::INVALID_PIPELINE) {
                PRIMAL_LOG_STREAM(Warn, "Render") << "[HZBSystem] Conservative MAX-HZB shader unavailable; falling back to MIN-HZB" << std::endl;
                max_hzb_enabled_ = false;
            }
        }

        return true;
    }

    // ---- Metal path (unchanged) ----

    rhi::DescriptorSetLayoutBinding hzbBindings[] = {
        { 0, rhi::DescriptorType::SampledImage, 1, rhi::ShaderStage::Compute, nullptr },
        { 1, rhi::DescriptorType::StorageImage, 1, rhi::ShaderStage::Compute, nullptr }
    };

    rhi::DescriptorSetLayoutDesc layoutDesc{
        .bindingCount = 2,
        .bindings = hzbBindings
    };

    hzb_descriptor_layout_ = device_->CreateDescriptorSetLayout(layoutDesc);
    if (hzb_descriptor_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ Failed to create HZB descriptor layout" << std::endl;
        return false;
    }
//    std::cout << "[HZBSystem] ✅ HZB descriptor layout created" << std::endl;

    // Create pipeline layout
    rhi::PipelineLayoutDesc pipelineLayoutDesc{
        .setLayoutCount = 1,
        .setLayouts = &hzb_descriptor_layout_,
        .pushConstantRangeCount = 0,
        .pushConstantRanges = nullptr
    };

    hzb_pipeline_layout_ = device_->CreatePipelineLayout(pipelineLayoutDesc);
    if (hzb_pipeline_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to create HZB pipeline layout" << std::endl;
        return false;
    }

    // Load HZB generation Metal shader
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
    // Preserve the iOS fallback without probing the developer checkout.
    const std::string shaderPath = "primal_dev_root_unavailable/Engine/Graphics/Metal/shaders/HZBGeneration.metal";
#else
    const auto shaderPath = utils::ShaderRegistry::ResolveShaderPath(
        "Engine/Graphics/Metal/shaders/HZBGeneration.metal");
#endif
//    std::cout << "[HZBSystem] Loading shader from: " << shaderPath << std::endl;

    std::ifstream shaderFile(shaderPath);
    if (!shaderFile.is_open()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ Failed to open shader file: " << shaderPath << std::endl;
        return false;
    }
//    std::cout << "[HZBSystem] ✅ Shader file opened successfully" << std::endl;

    std::string shaderCode((std::istreambuf_iterator<char>(shaderFile)),
                          std::istreambuf_iterator<char>());
    shaderFile.close();

//    std::cout << "[HZBSystem] Shader code size: " << shaderCode.size() << " bytes" << std::endl;

    copy_shader_ = device_->CreateShader(
        shaderCode.data(),
        shaderCode.size(),
        rhi::ShaderStage::Compute,
        "copy_depth_to_hzb_mip0"
    );
    if (copy_shader_ == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ Failed to create HZB base copy shader" << std::endl;
        return false;
    }

    mip_shader_ = device_->CreateShader(
        shaderCode.data(),
        shaderCode.size(),
        rhi::ShaderStage::Compute,
        "generate_hzb_mip_level_basic"
    );
    if (mip_shader_ == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ Failed to create HZB downsample shader" << std::endl;
        return false;
    }

    rhi::ComputePipelineDesc pipelineDesc{};
    pipelineDesc.layout = hzb_pipeline_layout_;
    pipelineDesc.threadGroupSize = {16, 16, 1}; // Match HZB_THREAD_GROUP_SIZE in shader

    pipelineDesc.computeShader = copy_shader_;
    hzb_copy_pipeline_ = device_->CreateComputePipeline(pipelineDesc);
    if (hzb_copy_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ Failed to create HZB copy pipeline" << std::endl;
        return false;
    }

    pipelineDesc.computeShader = mip_shader_;
    hzb_downsample_pipeline_ = device_->CreateComputePipeline(pipelineDesc);
    if (hzb_downsample_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ Failed to create HZB downsample pipeline" << std::endl;
        return false;
    }

    if (max_hzb_enabled_ && max_hzb_texture_ != rhi::handles::INVALID_RESOURCE) {
        max_mip_shader_ = device_->CreateShader(
            shaderCode.data(),
            shaderCode.size(),
            rhi::ShaderStage::Compute,
            "generate_hzb_max_mip_level"
        );
        if (max_mip_shader_ != rhi::handles::INVALID_SHADER) {
            pipelineDesc.computeShader = max_mip_shader_;
            hzb_max_downsample_pipeline_ = device_->CreateComputePipeline(pipelineDesc);
        }
        if (hzb_max_downsample_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Warn, "Render") << "[HZBSystem] Metal conservative MAX-HZB pipeline unavailable; falling back to MIN-HZB" << std::endl;
            max_hzb_enabled_ = false;
        }
    }

//    std::cout << "[HZBSystem] ✅ HZB compute pipeline created successfully" << std::endl;
//    std::cout << "[HZBSystem] ========== HZB Compute Pipeline Creation Complete ==========" << std::endl;
    return true;
}

bool HZBSystem::CanCull(const OcclusionSource& source) const {
    // Even an expanded rectangle cannot reveal a subpixel gap that the
    // preceding sample missed. Compare the actual raster offsets as well.
    return HasValidHistory() && occlusion_source_ && source.geometry == occlusion_source_->geometry &&
           source.jitter.x == occlusion_source_->jitter.x && source.jitter.y == occlusion_source_->jitter.y &&
           std::memcmp(&source.view_projection, &occlusion_source_->view_projection, sizeof(math::m4x4)) == 0;
}

HZBSystem::BuildResult HZBSystem::BuildHZB(rhi::ResourceHandle depth_texture,
                                          rhi::RHICommandBuffer* cmd_buffer,
                                          u32 frame_slot,
                                          std::optional<OcclusionSource> source, u32 build_in_frame) {
    history_valid_ = false;
    max_history_valid_ = false;
    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Not initialized" << std::endl;
        return {};
    }

    auto start_time = std::chrono::high_resolution_clock::now();

    BuildResult result;
    result.hzb_texture = hzb_texture_;
    result.mip_levels = mip_levels_;

//    std::cout << "[HZBSystem] BuildHZB called: generate_on_gpu=" << config_.generate_on_gpu
//              << ", cmd_buffer=" << (cmd_buffer ? "valid" : "null") << std::endl;

    if (config_.generate_on_gpu && cmd_buffer &&
        depth_texture != rhi::handles::INVALID_RESOURCE) {
        const u32 pool_slot = (frame_slot % 3u) + (build_in_frame % kMipPoolBuildsPerFrame) * 3u;
        history_valid_ = GenerateHZBOnGPU(cmd_buffer, depth_texture, pool_slot);
    }
    if (!history_valid_) {
        // No CPU implementation writes this texture. Do not publish a handle.
        last_result_ = {};
        return {};
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    result.build_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();

    occlusion_source_ = source;
    last_result_ = result;

//    std::cout << "[HZBSystem] HZB built in " << result.build_time_ms << " ms" << std::endl;

    return result;
}

bool HZBSystem::GenerateHZBOnGPU(rhi::RHICommandBuffer* cmd_buffer, rhi::ResourceHandle depth_texture,
                                 u32 frame_slot) {
//    std::cout << "[HZBSystem] ========== GPU HZB Generation Start ==========" << std::endl;

    if (hzb_copy_pipeline_ == rhi::handles::INVALID_PIPELINE ||
        hzb_downsample_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ HZB compute pipelines not available" << std::endl;
        return false;
    }
//    std::cout << "[HZBSystem] ✅ HZB compute pipelines are valid" << std::endl;

    if (depth_texture == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ Invalid depth texture" << std::endl;
        return false;
    }
//    std::cout << "[HZBSystem] ✅ Depth texture is valid: " << depth_texture << std::endl;

    if (hzb_texture_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] ❌ HZB texture is invalid" << std::endl;
        return false;
    }
//    std::cout << "[HZBSystem] ✅ HZB texture is valid: " << hzb_texture_ << std::endl;

    // Mip zero copies one texel per thread. A stale extent after resizing
    // would leave old depth in the pyramid or sample outside the source.
    u32 width{}, height{};
    if (device_->GetTextureSize(depth_texture, width, height) &&
        (width != config_.max_width || height != config_.max_height)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] depth " << width << "x" << height
            << " does not match pyramid " << config_.max_width << "x" << config_.max_height;
        return false;
    }
    if (!mip_views_.Ensure(*device_, hzb_texture_, mip_levels_)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[HZBSystem] Failed to acquire HZB mip views" << std::endl;
        return false;
    }

    const bool separateCopyLayout = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                         device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                         device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    // Vulkan requires explicit per-mip layout transitions (UNDEFINED → GENERAL for
    // StorageImage write, GENERAL → SHADER_READ_ONLY for next iteration's source).
    // Dawn's InsertBarrier is a no-op (WebGPU tracks internally). Metal's path
    // reuses the single descriptor layout and doesn't reach this branch.
    // D3D12 与 Vulkan 同形：per-mip 显式屏障交由 D3D12 状态跟踪器翻译。
    const bool explicitBarriers = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                           device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    auto emitImageBarrier = [&](rhi::ResourceHandle tex, u32 mip,
                                 rhi::ResourceState before, rhi::ResourceState after) {
        if (!explicitBarriers) return;
        rhi::ResourceBarrier b{};
        b.resource = tex;
        b.beforeState = before;
        b.afterState = after;
        b.subresource = mip;
        b.queueFamily = 0xFFFFFFFF;
        cmd_buffer->InsertBarrier(&b, 1);
    };

    // Acquire the whole slot before recording the first command. Bindings in
    // other slots remain immutable until their frame fence has completed.
    const u32 slot = frame_slot % kMipPoolFrames;
    auto ensureSet = [this](rhi::DescriptorSetHandle& set, rhi::DescriptorSetLayoutHandle layout) {
        if (set == rhi::handles::INVALID_DESCRIPTOR_SET) {
            rhi::DescriptorSetDesc desc{};
            desc.layout = layout;
            set = device_->CreateDescriptorSet(desc);
        }
        return set != rhi::handles::INVALID_DESCRIPTOR_SET;
    };
    if (!ensureSet(copy_set_pool_[slot], separateCopyLayout ? hzb_copy_descriptor_layout_ : hzb_descriptor_layout_))
        return false;
    for (u32 mip = 0; mip + 1 < mip_levels_; ++mip)
        if (!ensureSet(mip_set_pool_[slot][mip], hzb_descriptor_layout_)) return false;

    const auto copyDescriptorSet = copy_set_pool_[slot];
    const auto hzbMip0View = mip_views_[0];

    rhi::DescriptorImageInfo baseSourceInfo{};
    baseSourceInfo.imageView = depth_texture;
    baseSourceInfo.imageLayout = rhi::ResourceState::ShaderResource;
    baseSourceInfo.sampler = rhi::handles::INVALID_SAMPLER;
    rhi::DescriptorImageInfo baseTargetInfo{};
    baseTargetInfo.imageView = hzbMip0View;
    baseTargetInfo.imageLayout = rhi::ResourceState::UnorderedAccess;
    baseTargetInfo.sampler = rhi::handles::INVALID_SAMPLER;
    rhi::WriteDescriptorSet baseWrites[2]{};
    baseWrites[0].dstSet = copyDescriptorSet;
    baseWrites[0].dstBinding = 0;
    baseWrites[0].descriptorCount = 1;
    // Dawn copy stage binds texture_depth_2d (SampledDepthImage). Metal treats
    // both depth and color textures uniformly via SampledImage.
    baseWrites[0].descriptorType = separateCopyLayout ? rhi::DescriptorType::SampledDepthImage
                                          : rhi::DescriptorType::SampledImage;
    baseWrites[0].imageInfo = &baseSourceInfo;
    baseWrites[1].dstSet = copyDescriptorSet;
    baseWrites[1].dstBinding = 1;
    baseWrites[1].descriptorCount = 1;
    baseWrites[1].descriptorType = rhi::DescriptorType::StorageImage;
    baseWrites[1].imageInfo = &baseTargetInfo;
    device_->UpdateDescriptorSets(2, baseWrites);

    const rhi::DescriptorSetHandle copyDescriptorSets[] = { copyDescriptorSet };

    // T4.6.5 part 28: source depth may be in DepthStencil (Stage3 left) OR
    // ShaderResource (ResolveVisibilityBuffer's barrier left — Resolve auto-
    // fires at end of Execute() before HZBBuild pass). Using Unknown (UNDEFINED)
    // accepts either actual layout; MoltenVK preserves content in practice.
    // Hardcoding DepthStencil trips VUID-VkImageMemoryBarrier-oldLayout-01197
    // when Resolve already transitioned to ShaderResource.
    emitImageBarrier(depth_texture, 0xFFFFFFFFu,
                     rhi::ResourceState::Unknown, rhi::ResourceState::ShaderResource);
    emitImageBarrier(hzb_texture_, 0,
                     rhi::ResourceState::Unknown, rhi::ResourceState::UnorderedAccess);

    cmd_buffer->BindComputePipeline(hzb_copy_pipeline_);
    cmd_buffer->BindDescriptorSets(
        rhi::PipelineBindPoint::Compute,
        separateCopyLayout ? hzb_copy_pipeline_layout_ : hzb_pipeline_layout_,
        0, 1, copyDescriptorSets,
        0, nullptr
    );
    // 🔇 DISABLED: Verbose HZB output
    // std::cout << "[HZBSystem] 🚀 Copying source depth to HZB mip 0" << std::endl;
    u32 threadGroupsX = (config_.max_width + 15) / 16;
    u32 threadGroupsY = (config_.max_height + 15) / 16;
    cmd_buffer->Dispatch(threadGroupsX, threadGroupsY, 1);
    cmd_buffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::ShaderRead
    );

    // Vulkan: HZBCopy wrote mip 0 in GENERAL. First HZBMip iteration samples mip 0
    // via SampledImage → needs ShaderResource (SHADER_READ_ONLY_OPTIMAL).
    emitImageBarrier(hzb_texture_, 0,
                     rhi::ResourceState::UnorderedAccess, rhi::ResourceState::ShaderResource);

    for (u32 mip_level = 0; mip_level + 1 < mip_levels_; ++mip_level) {
        const auto sourceView = mip_views_[mip_level];
        const auto targetView = mip_views_[mip_level + 1];
        const auto iterDescriptorSet = mip_set_pool_[slot][mip_level];

        rhi::DescriptorImageInfo sourceInfo{};
        sourceInfo.imageView = sourceView;
        sourceInfo.imageLayout = rhi::ResourceState::ShaderResource;
        sourceInfo.sampler = rhi::handles::INVALID_SAMPLER;
        rhi::DescriptorImageInfo targetInfo{};
        targetInfo.imageView = targetView;
        targetInfo.imageLayout = rhi::ResourceState::UnorderedAccess;
        targetInfo.sampler = rhi::handles::INVALID_SAMPLER;
        rhi::WriteDescriptorSet mipWrites[2]{};
        mipWrites[0].dstSet = iterDescriptorSet;
        mipWrites[0].dstBinding = 0;
        mipWrites[0].descriptorCount = 1;
        mipWrites[0].descriptorType = rhi::DescriptorType::SampledImage;
        mipWrites[0].imageInfo = &sourceInfo;
        mipWrites[1].dstSet = iterDescriptorSet;
        mipWrites[1].dstBinding = 1;
        mipWrites[1].descriptorCount = 1;
        mipWrites[1].descriptorType = rhi::DescriptorType::StorageImage;
        mipWrites[1].imageInfo = &targetInfo;
        device_->UpdateDescriptorSets(2, mipWrites);

        cmd_buffer->BindComputePipeline(hzb_downsample_pipeline_);
        const rhi::DescriptorSetHandle mipDescriptorSets[] = { iterDescriptorSet };
        cmd_buffer->BindDescriptorSets(
            rhi::PipelineBindPoint::Compute,
            hzb_pipeline_layout_,
            0, 1, mipDescriptorSets,
            0, nullptr
        );

        u32 target_width = std::max(config_.max_width >> (mip_level + 1), 1u);
        u32 target_height = std::max(config_.max_height >> (mip_level + 1), 1u);
        threadGroupsX = (target_width + 15) / 16;
        threadGroupsY = (target_height + 15) / 16;

        // Vulkan: target mip (level+1) is still UNDEFINED; StorageImage write needs GENERAL.
        emitImageBarrier(hzb_texture_, mip_level + 1,
                         rhi::ResourceState::Unknown, rhi::ResourceState::UnorderedAccess);

        // 🔇 DISABLED: Verbose HZB output
        // std::cout << "[HZBSystem] 🚀 Generating mip " << (mip_level + 1) << " from mip " << mip_level
        //           << " (" << target_width << "x" << target_height << ")" << std::endl;
        // std::cout << "[HZBSystem] Dispatch: " << threadGroupsX << "x" << threadGroupsY << "x1 thread groups" << std::endl;

        cmd_buffer->Dispatch(threadGroupsX, threadGroupsY, 1);
        cmd_buffer->MemoryBarrier(
            rhi::PipelineStage::ComputeShader,
            rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::ShaderWrite,
            rhi::AccessFlag::ShaderRead
        );

        // Vulkan: target mip (level+1) becomes the source for the next iteration's
        // SampledImage read → transition UA → ShaderResource.
        emitImageBarrier(hzb_texture_, mip_level + 1,
                         rhi::ResourceState::UnorderedAccess, rhi::ResourceState::ShaderResource);

    }

    // HZB build complete — leave all mips in ShaderResource (SHADER_READ_ONLY_OPTIMAL).
    // Downstream passes (SSGI/DDGI/GIGather/culling) read HZB as SampledImage.
    // Previous code transitioned back to GENERAL to satisfy a VUID-04152 check,
    // but this caused per-mip layout tracking conflicts with InsertBarrier.
    // The descriptors that were GENERAL are no longer bound after build completes.

    // Stage B1: Build conservative MAX-HZB pyramid (half-res mip 0 from
    // hzb_texture_ mip 0, then successive conservative MAX downsamples).
    if (max_hzb_enabled_ &&
        max_hzb_texture_ != rhi::handles::INVALID_RESOURCE &&
        hzb_max_downsample_pipeline_ != rhi::handles::INVALID_PIPELINE &&
        max_mip_levels_ > 0 &&
        max_mip_views_.Ensure(*device_, max_hzb_texture_, max_mip_levels_)) {
        bool setsOk = true;
        for (u32 m = 0; m < max_mip_levels_; ++m) {
            if (!ensureSet(max_mip_set_pool_[slot][m], hzb_descriptor_layout_)) {
                setsOk = false;
                break;
            }
        }
        if (setsOk) {
            for (u32 m = 0; m < max_mip_levels_; ++m) {
                const auto sourceView = (m == 0) ? mip_views_[0] : max_mip_views_[m - 1];
                const auto targetView = max_mip_views_[m];
                const auto iterSet = max_mip_set_pool_[slot][m];

                rhi::DescriptorImageInfo sourceInfo{};
                sourceInfo.imageView = sourceView;
                sourceInfo.imageLayout = rhi::ResourceState::ShaderResource;
                sourceInfo.sampler = rhi::handles::INVALID_SAMPLER;
                rhi::DescriptorImageInfo targetInfo{};
                targetInfo.imageView = targetView;
                targetInfo.imageLayout = rhi::ResourceState::UnorderedAccess;
                targetInfo.sampler = rhi::handles::INVALID_SAMPLER;

                rhi::WriteDescriptorSet maxWrites[2]{};
                maxWrites[0].dstSet = iterSet;
                maxWrites[0].dstBinding = 0;
                maxWrites[0].descriptorCount = 1;
                maxWrites[0].descriptorType = rhi::DescriptorType::SampledImage;
                maxWrites[0].imageInfo = &sourceInfo;
                maxWrites[1].dstSet = iterSet;
                maxWrites[1].dstBinding = 1;
                maxWrites[1].descriptorCount = 1;
                maxWrites[1].descriptorType = rhi::DescriptorType::StorageImage;
                maxWrites[1].imageInfo = &targetInfo;
                device_->UpdateDescriptorSets(2, maxWrites);

                emitImageBarrier(max_hzb_texture_, m,
                                 rhi::ResourceState::Unknown, rhi::ResourceState::UnorderedAccess);

                cmd_buffer->BindComputePipeline(hzb_max_downsample_pipeline_);
                const rhi::DescriptorSetHandle maxSets[] = { iterSet };
                cmd_buffer->BindDescriptorSets(
                    rhi::PipelineBindPoint::Compute,
                    hzb_pipeline_layout_,
                    0, 1, maxSets,
                    0, nullptr
                );

                const u32 targetW = std::max(max_hzb_width_ >> m, 1u);
                const u32 targetH = std::max(max_hzb_height_ >> m, 1u);
                cmd_buffer->Dispatch((targetW + 15u) / 16u, (targetH + 15u) / 16u, 1u);
                cmd_buffer->MemoryBarrier(
                    rhi::PipelineStage::ComputeShader,
                    rhi::PipelineStage::ComputeShader,
                    rhi::AccessFlag::ShaderWrite,
                    rhi::AccessFlag::ShaderRead
                );

                emitImageBarrier(max_hzb_texture_, m,
                                 rhi::ResourceState::UnorderedAccess, rhi::ResourceState::ShaderResource);
            }
            max_history_valid_ = true;
        }
    }

    return true;
}

bool HZBSystem::Resize(u32 width, u32 height) {
    if (!initialized_ || !width || !height) return false;
    const auto previous = hzb_texture_, previousMax = max_hzb_texture_;
    const auto config = config_;
    const auto levels = mip_levels_, maxLevels = max_mip_levels_;
    const auto maxWidth = max_hzb_width_, maxHeight = max_hzb_height_;
    const bool needMax = HasMaxHZB();
    config_.max_width = width;
    config_.max_height = height;
    hzb_texture_ = max_hzb_texture_ = rhi::handles::INVALID_RESOURCE;
    if (!CreateHZBResources() || (needMax && !HasMaxHZB())) {
        if (hzb_texture_ != rhi::handles::INVALID_RESOURCE) device_->DestroyTexture(hzb_texture_);
        hzb_texture_ = previous;
        max_hzb_texture_ = previousMax;
        config_ = config;
        mip_levels_ = levels;
        max_mip_levels_ = maxLevels;
        max_hzb_width_ = maxWidth;
        max_hzb_height_ = maxHeight;
        max_hzb_enabled_ = needMax;
        return false;
    }
    mip_views_.Reset(*device_);
    max_mip_views_.Reset(*device_);
    device_->DestroyTexture(previous);
    if (previousMax != rhi::handles::INVALID_RESOURCE) device_->DestroyTexture(previousMax);
    InvalidateHistory();
    occlusion_source_.reset();
    last_result_ = {};
    return true;
}

bool HZBSystem::UpdateConfig(const Config& new_config) {
//    std::cout << "[HZBSystem] Updating configuration..." << std::endl;

    if (!initialized_ || !new_config.max_width || !new_config.max_height || !new_config.min_mip_size)
        return false;
    if (new_config.max_width != config_.max_width ||
        new_config.max_height != config_.max_height ||
        new_config.min_mip_size != config_.min_mip_size ||
        new_config.generate_on_gpu != config_.generate_on_gpu) {

        auto* device = device_;
        if (!device->WaitIdleConfirmed()) return false;
        Shutdown();
        return Initialize(device, new_config);
    }

    config_ = new_config;
    return true;
}

math::v2 HZBSystem::GetMipDimensions(u32 mip_level) const {
    if (mip_level >= mip_levels_) {
        return math::v2{static_cast<float>(config_.min_mip_size), static_cast<float>(config_.min_mip_size)};
    }

    u32 width = config_.max_width >> mip_level;
    u32 height = config_.max_height >> mip_level;

    // Clamp to minimum size
    width = std::max(width, config_.min_mip_size);
    height = std::max(height, config_.min_mip_size);

    return math::v2{static_cast<float>(width), static_cast<float>(height)};
}

// HZB Occlusion Culling Implementation

bool HZBOcclusionCulling::TestBoundingBox(const math::v3& bbox_min, const math::v3& bbox_max,
                                         const math::m4x4& view_projection,
                                         const HZBSystem& hzb_system) {
    if (!hzb_system.IsReady()) {
        return true; // Conservative: assume visible if HZB not ready
    }

    // Calculate bbox center
    math::v3 bbox_center = (bbox_min + bbox_max) * 0.5f;

    // Transform center to clip space
    math::v4 temp_vec = {bbox_center.x, bbox_center.y, bbox_center.z, 1.0f};
    math::v4 clip_center = view_projection * temp_vec;

    if (clip_center.w <= 0.0f) {
        return true; // Behind camera
    }

    // TODO: Implement proper HZB depth testing
    // For now, be conservative and return true
    return true;
}

bool HZBOcclusionCulling::TestSphere(const math::v3& sphere_center, float sphere_radius,
                                    const math::m4x4& view_projection,
                                    const HZBSystem& hzb_system) {
    if (!hzb_system.IsReady()) {
        return true; // Conservative: assume visible if HZB not ready
    }

    // Convert sphere to bounding box for testing
    math::v3 radius_vec = {sphere_radius, sphere_radius, sphere_radius};
    math::v3 bbox_min = sphere_center - radius_vec;
    math::v3 bbox_max = sphere_center + radius_vec;

    return TestBoundingBox(bbox_min, bbox_max, view_projection, hzb_system);
}

HZBOcclusionResult HZBOcclusionCulling::TestBatch(const std::vector<std::pair<math::v3, math::v3>>& bounding_boxes,
                                                 const math::m4x4& view_projection,
                                                 const HZBSystem& hzb_system,
                                                 std::vector<bool>& out_visibility) {
    HZBOcclusionResult result{};
    result.total_objects_tested = static_cast<u32>(bounding_boxes.size());

    auto start_time = std::chrono::high_resolution_clock::now();

    out_visibility.resize(bounding_boxes.size());

    for (size_t i = 0; i < bounding_boxes.size(); ++i) {
        bool visible = TestBoundingBox(bounding_boxes[i].first, bounding_boxes[i].second, view_projection, hzb_system);
        out_visibility[i] = visible;

        if (visible) {
            result.objects_visible++;
        } else {
            result.objects_occluded++;
        }
    }

    auto end_time = std::chrono::high_resolution_clock::now();
    result.culling_time_ms = std::chrono::duration<float, std::milli>(end_time - start_time).count();

//    std::cout << "[HZBOcclusion] Tested " << result.total_objects_tested
//              << " objects: " << result.objects_visible << " visible, "
//              << result.objects_occluded << " occluded ("
//              << result.culling_time_ms << " ms)" << std::endl;

    return result;
}

} // namespace prism::graphics::nanite
