#include "Graphics/Lumen/PassResourceRelease.h"
#include "LumenSSAOPass.h"
#include "Graphics/RenderGraph/P0GraphAudit.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Graphics/RenderGraph/RenderGraphPass.h"
#include "Graphics/RenderGraph/RenderGraphResource.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/Utils/ComputeViewAccess.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>
#include <string>   // 新 libc++（emcc 7）不再传递给出 vector/string

#include "Engine/Common/CoreLogStream.h"

namespace primal::graphics::lumen {

using namespace rhi;
using namespace rendergraph;

namespace {

// ============================================================================
// Descriptor update helper
// ============================================================================

struct DescriptorData {
    uint32_t binding;
    DescriptorType type;
    ResourceHandle resource;
    uint32_t count = 1;
};

static void UpdateDescriptorSet(RHIDeviceBase* device, DescriptorSetHandle set,
                                const DescriptorData* params, uint32_t count) {
    std::vector<WriteDescriptorSet> writes(count);
    std::vector<DescriptorImageInfo> imageInfos(count);
    std::vector<DescriptorBufferInfo> bufferInfos(count);

    for (uint32_t i = 0; i < count; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = params[i].binding;
        writes[i].descriptorCount = params[i].count;
        writes[i].descriptorType = params[i].type;

        if (params[i].type == DescriptorType::UniformBuffer ||
            params[i].type == DescriptorType::StorageBuffer) {
            bufferInfos[i].buffer = params[i].resource;
            bufferInfos[i].offset = 0;
            bufferInfos[i].range = ~0ull;
            writes[i].bufferInfo = &bufferInfos[i];
        } else if (params[i].type == DescriptorType::SampledImage ||
                   params[i].type == DescriptorType::SampledDepthImage ||
                   params[i].type == DescriptorType::StorageImage ||
                   params[i].type == DescriptorType::CombinedImageSampler ||
                   params[i].type == DescriptorType::Sampler) {
            if (params[i].type == DescriptorType::Sampler) {
                imageInfos[i].sampler = static_cast<SamplerHandle>(params[i].resource);
            } else {
                imageInfos[i].imageView = params[i].resource;
                imageInfos[i].imageLayout = ResourceState::ShaderResource;
            }
            writes[i].imageInfo = &imageInfos[i];
        }
    }
    device->UpdateDescriptorSets(count, writes.data());
}

// ============================================================================
// Shader source loader with #include resolution
// ============================================================================

static const std::string SHADER_BASE_DIR =
    utils::ShaderRegistry::ResolveShaderPath("Engine/Graphics/Metal/shaders/") + "/";
static const std::string LUMEN_SHADER_DIR = SHADER_BASE_DIR + "Lumen/";

static std::string ReadFileToString(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return {};
    std::stringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

static std::string ResolveIncludes(const std::string& source, const std::string& baseDir,
                                   std::set<std::string>& included) {
    std::istringstream in(source);
    std::ostringstream out;
    std::string line;

    while (std::getline(in, line)) {
        std::string trimmed = line;
        size_t firstNonSpace = trimmed.find_first_not_of(" \t");
        if (firstNonSpace != std::string::npos) trimmed = trimmed.substr(firstNonSpace);

        if (trimmed.find("#include \"") == 0) {
            size_t start = trimmed.find('"') + 1;
            size_t end = trimmed.find('"', start);
            if (start != std::string::npos && end != std::string::npos) {
                std::string includeFile = trimmed.substr(start, end - start);

                std::string fullPath = baseDir + includeFile;
                if (std::ifstream(fullPath).good() == false) {
                    fullPath = SHADER_BASE_DIR + includeFile;
                }

                if (included.find(fullPath) == included.end()) {
                    included.insert(fullPath);
                    std::string includedContent = ReadFileToString(fullPath);
                    if (!includedContent.empty()) {
                        std::string resolved = ResolveIncludes(includedContent,
                            fullPath.substr(0, fullPath.find_last_of('/') + 1), included);
                        out << resolved << "\n";
                    } else {
                        out << line << "\n";
                    }
                }
                continue;
            }
        }
        out << line << "\n";
    }
    return out.str();
}

static std::vector<u8> LoadShaderBytecode(rhi::RHIDeviceBase* device, const char* shaderName) {
    // T4.6.5 part 33 / Phase 1 Vulkan Lumen port: platform-aware loader.
    //   Metal:  reads .metal source + #include resolution (unchanged).
    //   Vulkan: reads precompiled .comp.spv binary from
    //           Engine/Graphics/Vulkan/shaders/Lumen/<name>.comp.spv
    //           (hand-written GLSL, compiled by build_spv.sh — see
    //           Docs/2026-08-09-vulkan-lumen-gi-port-design.md §Phase 1).
    //   Dawn:   falls through to Metal path (WGSL variant handled elsewhere).
    const auto platform = device ? device->GetPlatform() : rhi::RHIPlatform::Metal;

    if (platform == rhi::RHIPlatform::Vulkan || platform == rhi::RHIPlatform::D3D12) {
        // D3D12: 同相对路径的 .cso 镜像（spirv-cross 入口恒 "main"）。
        const std::string suffix =
            (platform == rhi::RHIPlatform::D3D12) ? ".comp.cso" : ".comp.spv";
        const std::string relPath =
            utils::ShaderRegistry::GetShaderBaseDir(platform) + "Lumen/" + shaderName + suffix;
        // CWD-relative first (works when shaders bundled next to test binary),
        // then worktree source root (matches GPUDrivenDrawPipeline.cpp:85-88).
        const std::vector<std::string> candidates = {
            relPath,
            utils::ShaderRegistry::ResolveShaderPath(relPath),
        };
        for (const auto& path : candidates) {
            std::ifstream file(path, std::ios::binary | std::ios::ate);
            if (!file.is_open()) continue;
            std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);
            std::vector<u8> bytecode(static_cast<size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytecode.data()), size)) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[LumenSSAO] Failed to read SPIR-V: " << path << std::endl;
                return {};
            }
            return bytecode;
        }
        PRIMAL_LOG_STREAM(Error, "Render") << "[LumenSSAO] Failed to load SPIR-V shader: " << shaderName
                  << "\n  tried: " << candidates[0]
                  << "\n  tried: " << candidates[1] << std::endl;
        return {};
    }

    // Metal path (unchanged)
    std::string shaderPath = LUMEN_SHADER_DIR + shaderName + ".metal";

    std::string source = ReadFileToString(shaderPath);
    if (source.empty()) {
        shaderPath = std::string("Engine/Graphics/Metal/shaders/Lumen/") + shaderName + ".metal";
        source = ReadFileToString(shaderPath);
    }

    if (source.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[LumenSSAO] Failed to load shader: " << shaderName << std::endl;
        return {};
    }

    std::set<std::string> included;
    std::string resolved = ResolveIncludes(source, LUMEN_SHADER_DIR, included);

    return std::vector<u8>(resolved.begin(), resolved.end());
}

bool Enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

std::atomic<bool> legacyFallback{false};

ResourceHandle ResolveTexture(RenderGraphContext& context, RGResourceHandle handle) {
    auto* resource = context.graph->GetResource(handle);
    return resource ? resource->GetPhysicalHandle() : handles::INVALID_RESOURCE;
}

TextureDesc SSAOTextureDesc(u32 width, u32 height) {
    TextureDesc desc{};
    desc.size = {width, height, 1};
    desc.format = DataFormat::R16_Float;
    desc.usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess | TextureUsage::CopySource;
    return desc;
}

void FinishSSAOTexture(RenderGraphContext& context, ResourceHandle texture) {
    ResourceBarrier barrier{};
    barrier.resource = texture;
    barrier.beforeState = ResourceState::UnorderedAccess;
    barrier.afterState = ResourceState::ShaderResource;
    barrier.subresource = RHI_ALL_SUBRESOURCES;
    barrier.queueFamily = 0xFFFFFFFF;
    context.cmdBuffer->InsertBarrier(&barrier, 1);
    if (auto* record = p0rg::Match(context.graph)) record->ssaoBarriers.push_back(barrier);
}

struct LumenSSAOData {
    RGResourceHandle ssao_trace;
    RGResourceHandle ssao_output;
};

} // anonymous namespace

// ============================================================================
// LumenSSAOPass Implementation
// ============================================================================

LumenSSAOPass::~LumenSSAOPass() {
    Shutdown();
}

bool LumenSSAOPass::Initialize(RHIDeviceBase* device, u32 render_width, u32 render_height,
                               const SSAOParams& params) {
    if (initialized_) return true;

    // Phase 1 Vulkan Lumen port: SSAO now active on Vulkan. The two original
    // blockers are resolved — (1) SPIR-V ports exist (SSAOTrace.comp.spv /
    // SSAOFilter.comp.spv via build_spv.sh), (2) CreateDescriptorSetLayouts()
    // has a Vulkan flat-binding branch. See
    // Docs/2026-08-09-vulkan-lumen-gi-port-design.md §Phase 1.

    device_ = device;
    render_width_ = render_width;
    render_height_ = render_height;
    params_ = params;
    // T8.13 60FPS: env overrides for the GTAO slice budget (SSAO_DIRS /
    // SSAO_SAMPLES). 4×2 ≈ 3.2ms GPU; 2×1 ≈ 0.8ms — the cheapest lever
    // toward the 16.7ms/60FPS budget after SSGI suppression.
    if (const char* e = std::getenv("SSAO_DIRS")) {
        params_.direction_count = std::max(1u, (u32)atoi(e));
    }
    if (const char* e = std::getenv("SSAO_SAMPLES")) {
        params_.sample_count = std::max(1u, (u32)atoi(e));
    }
    if (const char* e = std::getenv("PRIMAL_SSAO_FILTER_RADIUS")) {
        const long v = std::atol(e);
        if (v >= 1 && v <= 2) params_.filter_kernel_radius = static_cast<u32>(v);
    }
    if (const char* e = std::getenv("PRIMAL_SSAO_ADAPTIVE_RADIUS")) {
        if (std::strcmp(e, "0") == 0) {
            params_.filter_adaptive_threshold = 0.0f;
        } else {
            const float v = std::strtof(e, nullptr);
            if (v > 0.0f) params_.filter_adaptive_threshold = v;
        }
    }

    u32 half_w = render_width / 2;
    u32 half_h = render_height / 2;

    CreateDescriptorSetLayouts();
    CreatePipelines();
    CreateConstantBuffers();
    transient_requested_ = Enabled("PRIMAL_P3_SSAO_TRANSIENT");
    audit_enabled_ = Enabled("PRIMAL_P3_RG_AUDIT");
    if (half_w && half_h) {
        filter_texture_ = device_->CreateTexture(SSAOTextureDesc(render_width_, render_height_));
        if (filter_texture_ != handles::INVALID_RESOURCE)
            device_->PrimeTextureLayout(filter_texture_);
        if (!transient_requested_ || legacyFallback.load()) CreateLegacyTrace();
    }

    initialized_ = true;

    PRIMAL_LOG_STREAM(Info, "Render") << "[LumenSSAO] Initialized (" << render_width << "x" << render_height
              << ", half-res: " << half_w << "x" << half_h << ")" << std::endl;
    return true;
}

void LumenSSAOPass::Shutdown() {
    if (!initialized_ || !device_) return;
    initialized_ = false;
    filter_recorded_ = filter_submitted_ = false;
    ReleasePassHandles<&RHIDeviceBase::DestroyDescriptorSet, handles::INVALID_DESCRIPTOR_SET>(
        *device_, trace_ds_, filter_ds_);
    ReleasePassHandles<&RHIDeviceBase::DestroyPipeline, handles::INVALID_PIPELINE>(
        *device_, trace_pipeline_, filter_pipeline_);
    ReleasePassHandles<&RHIDeviceBase::DestroyPipelineLayout, handles::INVALID_PIPELINE_LAYOUT>(
        *device_, trace_layout_, filter_layout_);
    ReleasePassHandles<&RHIDeviceBase::DestroyDescriptorSetLayout, handles::INVALID_DESCRIPTOR_SET_LAYOUT>(
        *device_, trace_set_layout_, filter_set_layout_);
    ReleasePassHandles<&RHIDeviceBase::DestroyTexture, handles::INVALID_RESOURCE>(
        *device_, trace_texture_, filter_texture_);
    ReleasePassHandles<&RHIDeviceBase::DestroyBuffer, handles::INVALID_RESOURCE>(
        *device_, global_cb_, trace_params_cb_, filter_params_cb_);
    for (auto shader : owned_shaders_) device_->DestroyShader(shader);
    owned_shaders_.clear();
    device_ = nullptr;
}

// ============================================================================
// Private helper methods
// ============================================================================

void LumenSSAOPass::CreateDescriptorSetLayouts() {
    // D3D12 与 Vulkan 同形：flat 绑定 0..4（depth 为 SampledDepthImage 独立类型）。
    const bool isVk = device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                      device_->GetPlatform() == rhi::RHIPlatform::D3D12;

    // --- Trace: textures + storage + UBOs ---
    // Vulkan: flat bindings 0..4 (depth as SampledDepthImage — separate type
    //   from color SampledImage, per HZBSystem.cpp:143-155).
    // Metal: overlapping texture/buffer namespaces (unchanged).
    if (isVk) {
        DescriptorSetLayoutBinding traceBindings[] = {
            {0, DescriptorType::SampledImage,     1, ShaderStage::Compute, nullptr},   // normal
            {1, DescriptorType::SampledDepthImage,1, ShaderStage::Compute, nullptr},   // depth
            {2, DescriptorType::StorageImage,     1, ShaderStage::Compute, nullptr},   // output
            {3, DescriptorType::UniformBuffer,    1, ShaderStage::Compute, nullptr},   // GlobalShaderData
            {4, DescriptorType::UniformBuffer,    1, ShaderStage::Compute, nullptr},   // SSAOTraceParams
        };
        utils::ExactComputeReads(device_->GetPlatform(), traceBindings, 5, {0, 1});
        trace_set_layout_ = device_->CreateDescriptorSetLayout({5, traceBindings});
    } else {
        DescriptorSetLayoutBinding traceBindings[] = {
            {0, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr},   // normal
            {1, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr},   // depth
            {2, DescriptorType::StorageImage,  1, ShaderStage::Compute, nullptr},   // output
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},   // GlobalShaderData
            {1, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},   // SSAOTraceParams
        };
        trace_set_layout_ = device_->CreateDescriptorSetLayout({5, traceBindings});
    }

    // --- Filter: 3 sampled + 1 storage + 2 UBO ---
    if (isVk) {
        DescriptorSetLayoutBinding filterBindings[] = {
            {0, DescriptorType::SampledImage,     1, ShaderStage::Compute, nullptr},   // ssao half-res
            {1, DescriptorType::SampledImage,     1, ShaderStage::Compute, nullptr},   // normal
            {2, DescriptorType::SampledDepthImage,1, ShaderStage::Compute, nullptr},   // depth
            {3, DescriptorType::StorageImage,     1, ShaderStage::Compute, nullptr},   // output
            {4, DescriptorType::UniformBuffer,    1, ShaderStage::Compute, nullptr},   // GlobalShaderData
            {5, DescriptorType::UniformBuffer,    1, ShaderStage::Compute, nullptr},   // FilterParams
        };
        utils::ExactComputeReads(device_->GetPlatform(), filterBindings, 6, {1, 2});
        filter_set_layout_ = device_->CreateDescriptorSetLayout({6, filterBindings});
    } else {
        DescriptorSetLayoutBinding filterBindings[] = {
            {0, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr},   // ssao half-res
            {1, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr},   // normal
            {2, DescriptorType::SampledImage,  1, ShaderStage::Compute, nullptr},   // depth
            {3, DescriptorType::StorageImage,  1, ShaderStage::Compute, nullptr},   // output
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},   // GlobalShaderData
            {1, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},   // FilterParams
        };
        filter_set_layout_ = device_->CreateDescriptorSetLayout({6, filterBindings});
    }
}

void LumenSSAOPass::CreatePipelines() {
    auto CompileShader = [&](const char* name, const char* entry) -> ShaderHandle {
        auto code = LoadShaderBytecode(device_, name);
        if (code.empty()) return handles::INVALID_SHADER;
        const auto shader = device_->CreateShader(code.data(), code.size(), ShaderStage::Compute, entry);
        if (shader != handles::INVALID_SHADER) owned_shaders_.push_back(shader);
        return shader;
    };

    const bool ssaoFast = [&]() {
        if (!device_ || (device_->GetPlatform() != rhi::RHIPlatform::Vulkan &&
                         device_->GetPlatform() != rhi::RHIPlatform::D3D12)) return false;
        const char* e = std::getenv("PRIMAL_SSAO_FAST");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    auto CompileMetalToggle = [&](const char* name, const char* entry) -> ShaderHandle {
        auto code = LoadShaderBytecode(device_, name);
        if (code.empty()) return handles::INVALID_SHADER;
        if (device_->GetPlatform() == rhi::RHIPlatform::Metal) {
            const char* e = std::getenv("PRIMAL_SSAO_FAST");
            if (e && std::strcmp(e, "0") == 0) {
                static const char kDisable[] = "#define PRIMAL_SSAO_FAST 0\n";
                code.insert(code.begin(), kDisable, kDisable + sizeof(kDisable) - 1);
            }
        }
        const auto shader = device_->CreateShader(code.data(), code.size(), ShaderStage::Compute, entry);
        if (shader != handles::INVALID_SHADER) owned_shaders_.push_back(shader);
        return shader;
    };
    auto traceShader = (device_->GetPlatform() == rhi::RHIPlatform::Metal)
        ? CompileMetalToggle("SSAOTrace", "ssao_trace")
        : CompileShader(ssaoFast ? "SSAOTrace_fast" : "SSAOTrace", "ssao_trace");
    auto filterShader = CompileShader(ssaoFast ? "SSAOFilter_fast" : "SSAOFilter", "ssao_filter");
    if (ssaoFast && (traceShader == handles::INVALID_SHADER || filterShader == handles::INVALID_SHADER)) {
        traceShader = CompileShader("SSAOTrace", "ssao_trace");
        filterShader = CompileShader("SSAOFilter", "ssao_filter");
    }

    if (traceShader == handles::INVALID_SHADER ||
        filterShader == handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[LumenSSAO] Shader compilation failed" << std::endl;
        return;
    }

    // Create pipeline layouts
    {
        PipelineLayoutDesc plDesc;
        plDesc.setLayoutCount = 1;
        plDesc.setLayouts = &trace_set_layout_;
        trace_layout_ = device_->CreatePipelineLayout(plDesc);
    }
    {
        PipelineLayoutDesc plDesc;
        plDesc.setLayoutCount = 1;
        plDesc.setLayouts = &filter_set_layout_;
        filter_layout_ = device_->CreatePipelineLayout(plDesc);
    }

    // Create compute pipelines
    {
        ComputePipelineDesc pipeDesc{};
        pipeDesc.computeShader = traceShader;
        pipeDesc.layout = trace_layout_;
        pipeDesc.threadGroupSize = {8, 8, 1};
        trace_pipeline_ = device_->CreateComputePipeline(pipeDesc);
    }
    {
        ComputePipelineDesc pipeDesc{};
        pipeDesc.computeShader = filterShader;
        pipeDesc.layout = filter_layout_;
        pipeDesc.threadGroupSize = {8, 8, 1};
        filter_pipeline_ = device_->CreateComputePipeline(pipeDesc);
    }

    // Create triple-buffered descriptor sets
    for (int i = 0; i < 3; i++) {
        {
            DescriptorSetDesc dsDesc{trace_set_layout_};
            trace_ds_[i] = device_->CreateDescriptorSet(dsDesc);
        }
        {
            DescriptorSetDesc dsDesc{filter_set_layout_};
            filter_ds_[i] = device_->CreateDescriptorSet(dsDesc);
        }
    }
}

void LumenSSAOPass::CreateConstantBuffers() {
    auto CreateCBs = [&](ResourceHandle (&cbs)[3], u64 size) {
        for (int i = 0; i < 3; i++) {
            BufferDesc desc{};
            desc.size = size;
            desc.type = BufferType::Constant;
            desc.usage = GPUMemoryUsage::Dynamic;
            desc.memoryUsage = GPUMemoryUsage::Dynamic;
            cbs[i] = device_->CreateBuffer(desc);
        }
    };

    CreateCBs(global_cb_, 512);           // GlobalShaderData
    CreateCBs(trace_params_cb_, 64);      // SSAOTraceParams
    CreateCBs(filter_params_cb_, 32);     // SSAOFilterParams
}

void LumenSSAOPass::CreateLegacyTrace() {
    if (trace_texture_ != handles::INVALID_RESOURCE) return;
    trace_texture_ = device_->CreateTexture(SSAOTextureDesc(render_width_ / 2, render_height_ / 2));
    if (!transient_requested_ && trace_texture_ != handles::INVALID_RESOURCE)
        device_->PrimeTextureLayout(trace_texture_);
}

bool LumenSSAOPass::Resize(RenderGraph& graph, u32 width, u32 height) {
    if (render_width_ == width && render_height_ == height) return true;
    if (!initialized_ || !transient_requested_ || !graph.CanRetireTrackedTexture()) return false;

    auto replacement = handles::INVALID_RESOURCE;
    if (width >= 2 && height >= 2) {
        replacement = device_->CreateTexture(SSAOTextureDesc(width, height));
        if (replacement == handles::INVALID_RESOURCE) return false;
    }
    graph.RetireTrackedTexture(filter_texture_);
    graph.RetireTrackedTexture(trace_texture_);
    filter_texture_ = replacement;
    trace_texture_ = handles::INVALID_RESOURCE;
    filter_submitted_ = filter_recorded_ = false;
    render_width_ = width;
    render_height_ = height;
    if (audit_enabled_) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[P3SSAO] event=resize width=" << width
            << " height=" << height << " filter=" << replacement << std::endl;
    }
    return true;
}

void LumenSSAOPass::RequestLegacyFallback() {
    legacyFallback.store(true);
}

LumenSSAOOutput LumenSSAOPass::AddPass(
    RenderGraph& graph,
    RGResourceHandle gbuffer_normal,
    RGResourceHandle gbuffer_depth,
    const SSAOCameraData& camera_data,
    u32 current_frame_index)
{
    const u32 half_w = render_width_ / 2;
    const u32 half_h = render_height_ / 2;
    if (!initialized_ || !half_w || !half_h) return {};

    const bool transient = transient_requested_ && !legacyFallback.load();
    if (!transient) CreateLegacyTrace();

    const auto filter = transient_requested_
        ? graph.ImportTexture("LumenSSAO_Filter", filter_texture_, SSAOTextureDesc(render_width_, render_height_))
        : graph.ImportResource("LumenSSAO_Filter", filter_texture_);
    if (transient_requested_) graph.GetResource(filter)->AddFlag(RGResourceFlags::SubmissionTracked);
    const u32 frameIdx = current_frame_index % 3;
    const bool flatBindings = device_->GetPlatform() == RHIPlatform::Vulkan ||
                              device_->GetPlatform() == RHIPlatform::D3D12;
    constexpr u32 TG = 8;
    if (audit_enabled_) {
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[P3SSAO] requested=" << transient_requested_ << " effective=" << transient
            << " heap_requested=" << Enabled("PRIMAL_P3_HEAP_ALIAS")
            << " heap_effective=0 heap_reason=not_admitted frame=" << camera_data.frame_index
            << " slot=" << frameIdx << " width=" << render_width_ << " height=" << render_height_
            << " reason=" << (transient ? "enabled" : transient_requested_ ? "fallback" : "disabled")
            << std::endl;
    }

    const auto fail = [transient, frame = camera_data.frame_index, frameIdx](
                          RenderGraphContext& context, const char* reason) {
        if (transient) RequestLegacyFallback();
        PRIMAL_LOG_STREAM(Error, "Render") << "[P3SSAO] failed frame=" << frame
            << " slot=" << frameIdx << " reason=" << reason << std::endl;
        context.Fail();
    };

    const auto recordTrace = [=, this](const LumenSSAOData& data, RenderGraphContext& context) {
        auto* cmd = context.cmdBuffer;
        const auto traceTex = ResolveTexture(context, data.ssao_trace);
        const auto normalTex = ResolveTexture(context, gbuffer_normal);
        const auto depthTex = ResolveTexture(context, gbuffer_depth);
        if (!cmd || traceTex == handles::INVALID_RESOURCE || normalTex == handles::INVALID_RESOURCE ||
            depthTex == handles::INVALID_RESOURCE || trace_pipeline_ == handles::INVALID_PIPELINE ||
            trace_layout_ == handles::INVALID_PIPELINE_LAYOUT ||
            trace_ds_[frameIdx] == handles::INVALID_DESCRIPTOR_SET ||
            global_cb_[frameIdx] == handles::INVALID_RESOURCE ||
            trace_params_cb_[frameIdx] == handles::INVALID_RESOURCE) {
            return fail(context, "trace_resources");
        }

        struct GlobalShaderData {
            math::m4x4 View;
            math::m4x4 Projection;
            math::m4x4 InvProjection;
            math::m4x4 ViewProjection;
            math::m4x4 PreviousViewProjection;
            math::m4x4 InvViewProjection;
            math::v4   CameraPositionAndViewWidth;
            math::v4   CameraDirectionAndViewHeight;
            u32        NumDirectionalLights;
            float      DeltaTime;
            float      FrameCount;
            float      padding;
        };

        auto* mapped = static_cast<GlobalShaderData*>(device_->MapBuffer(global_cb_[frameIdx]));
        if (!mapped) return fail(context, "global_constants");
        {
            mapped->View = camera_data.view_matrix;
            mapped->Projection = camera_data.proj_matrix;
            mapped->InvProjection = rhi::math::Inverse(camera_data.proj_matrix);
            mapped->ViewProjection = camera_data.view_matrix * camera_data.proj_matrix;
            mapped->PreviousViewProjection = camera_data.prev_view_matrix * camera_data.prev_proj_matrix;
            mapped->InvViewProjection = rhi::math::Inverse(mapped->ViewProjection);

            math::m4x4 invView = rhi::math::Inverse(camera_data.view_matrix);
            mapped->CameraPositionAndViewWidth = {
                math::elem(invView, 3, 0), math::elem(invView, 3, 1),
                math::elem(invView, 3, 2), (float)render_width_
            };

            auto& vm = camera_data.view_matrix;
            mapped->CameraDirectionAndViewHeight = {
                -math::elem(vm, 2, 0), -math::elem(vm, 2, 1),
                -math::elem(vm, 2, 2), (float)render_height_
            };

            mapped->NumDirectionalLights = 0;
            mapped->DeltaTime = camera_data.delta_time;
            mapped->FrameCount = (float)camera_data.frame_index;
            device_->UnmapBuffer(global_cb_[frameIdx]);
            if (auto* r = p0rg::Match(context.graph)) r->mapMask |= 1u;
        }

        struct SSAOTraceParamsData {
            float radius;
            float power;
            u32   direction_count;
            u32   sample_count;
            u32   frame_index;
            u32   output_width;
            u32   output_height;
            float near_plane;
            float far_plane;
        };
        auto* traceParams = static_cast<SSAOTraceParamsData*>(device_->MapBuffer(trace_params_cb_[frameIdx]));
        if (!traceParams) return fail(context, "trace_constants");
        {
            traceParams->radius = params_.radius;
            traceParams->power = params_.power;
            traceParams->direction_count = params_.direction_count;
            traceParams->sample_count = params_.sample_count;
            traceParams->frame_index = camera_data.frame_index;
            traceParams->output_width = half_w;
            traceParams->output_height = half_h;
            traceParams->near_plane = 0.1f;
            traceParams->far_plane = 1000.0f;
            device_->UnmapBuffer(trace_params_cb_[frameIdx]);
            if (auto* r = p0rg::Match(context.graph)) {
                r->mapMask |= 2u;
                r->directions = params_.direction_count;
                r->samples = params_.sample_count;
            }
        }

        DescriptorData traceDesc[] = {
            {0, DescriptorType::SampledImage,  normalTex},
            {1, flatBindings ? DescriptorType::SampledDepthImage : DescriptorType::SampledImage, depthTex},
            {2, DescriptorType::StorageImage,  traceTex},
            {flatBindings ? 3u : 0u, DescriptorType::UniformBuffer, global_cb_[frameIdx]},
            {flatBindings ? 4u : 1u, DescriptorType::UniformBuffer, trace_params_cb_[frameIdx]},
        };
        UpdateDescriptorSet(device_, trace_ds_[frameIdx], traceDesc, 5);

        cmd->BindComputePipeline(trace_pipeline_);
        const DescriptorSetHandle sets[] = { trace_ds_[frameIdx] };
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, trace_layout_, 0, 1, sets, 0, nullptr);

        u32 gx = (half_w + TG - 1) / TG;
        u32 gy = (half_h + TG - 1) / TG;
        cmd->Dispatch(gx, gy, 1);
        if (auto* r = p0rg::Match(context.graph))
            r->bindings.push_back({"trace", r->pass, frameIdx, traceDesc[2].binding, sets[0],
                traceDesc[2].resource, gx, gy, handles::INVALID_RESOURCE, traceDesc[0].resource,
                traceDesc[1].resource, traceDesc[3].resource, traceDesc[4].resource});
        if (audit_enabled_) {
            PRIMAL_LOG_STREAM(Info, "Render") << "[P3SSAOBinding] stage=trace frame="
                << camera_data.frame_index << " slot=" << frameIdx << " logical=" << data.ssao_trace.index
                << " binding=2 object=" << traceTex << " groups_x=" << gx << " groups_y=" << gy << std::endl;
        }
    };

    const auto recordFilter = [=, this](const LumenSSAOData& data, RenderGraphContext& context) {
        auto* cmd = context.cmdBuffer;
        const auto traceTex = ResolveTexture(context, data.ssao_trace);
        const auto filterTex = ResolveTexture(context, data.ssao_output);
        const auto normalTex = ResolveTexture(context, gbuffer_normal);
        const auto depthTex = ResolveTexture(context, gbuffer_depth);
        if (!cmd || traceTex == handles::INVALID_RESOURCE || filterTex == handles::INVALID_RESOURCE ||
            normalTex == handles::INVALID_RESOURCE || depthTex == handles::INVALID_RESOURCE ||
            filter_pipeline_ == handles::INVALID_PIPELINE || filter_layout_ == handles::INVALID_PIPELINE_LAYOUT ||
            filter_ds_[frameIdx] == handles::INVALID_DESCRIPTOR_SET ||
            filter_params_cb_[frameIdx] == handles::INVALID_RESOURCE) {
            return fail(context, "filter_resources");
        }
        if (transient) {
            const auto* producer = context.graph->GetResource(data.ssao_trace)->GetProducer();
            if (!producer || producer->IsCulled()) return fail(context, "trace_producer_missing");
        }

        struct FilterParamsData {
            float sigma_depth;
            float sigma_normal;
            u32   kernel_radius;
            u32   full_width;
            u32   full_height;
            u32   half_width;
            u32   half_height;
            float adaptive_threshold;
        };
        static_assert(sizeof(FilterParamsData) == 32);
        auto* filterParams = static_cast<FilterParamsData*>(device_->MapBuffer(filter_params_cb_[frameIdx]));
        if (!filterParams) return fail(context, "filter_constants");
        {
            filterParams->sigma_depth = params_.filter_sigma_depth;
            filterParams->sigma_normal = params_.filter_sigma_normal;
            filterParams->kernel_radius = params_.filter_kernel_radius;
            filterParams->full_width = render_width_;
            filterParams->full_height = render_height_;
            filterParams->half_width = half_w;
            filterParams->half_height = half_h;
            filterParams->adaptive_threshold = params_.filter_adaptive_threshold;
            device_->UnmapBuffer(filter_params_cb_[frameIdx]);
            if (auto* r = p0rg::Match(context.graph)) {
                r->mapMask |= 4u;
                r->kernel = params_.filter_kernel_radius;
            }
        }

        DescriptorData filterDesc[] = {
            {0, DescriptorType::SampledImage,  traceTex},
            {1, DescriptorType::SampledImage,  normalTex},
            {2, flatBindings ? DescriptorType::SampledDepthImage : DescriptorType::SampledImage, depthTex},
            {3, DescriptorType::StorageImage,  filterTex},
            {flatBindings ? 4u : 0u, DescriptorType::UniformBuffer, global_cb_[frameIdx]},
            {flatBindings ? 5u : 1u, DescriptorType::UniformBuffer, filter_params_cb_[frameIdx]},
        };
        UpdateDescriptorSet(device_, filter_ds_[frameIdx], filterDesc, 6);

        cmd->BindComputePipeline(filter_pipeline_);
        const DescriptorSetHandle filterSets[] = { filter_ds_[frameIdx] };
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, filter_layout_, 0, 1, filterSets, 0, nullptr);

        u32 gx = (render_width_ + TG - 1) / TG;
        u32 gy = (render_height_ + TG - 1) / TG;
        cmd->Dispatch(gx, gy, 1);
        if (auto* r = p0rg::Match(context.graph))
            r->bindings.push_back({"filter", r->pass, frameIdx, filterDesc[3].binding, filterSets[0],
                filterDesc[3].resource, gx, gy, filterDesc[0].resource, filterDesc[1].resource,
                filterDesc[2].resource, filterDesc[4].resource, filterDesc[5].resource});
        if (audit_enabled_) {
            PRIMAL_LOG_STREAM(Info, "Render") << "[P3SSAOBinding] stage=filter frame="
                << camera_data.frame_index << " slot=" << frameIdx << " logical=" << data.ssao_trace.index
                << " binding=0 object=" << traceTex << " output_binding=3 output=" << filterTex
                << " groups_x=" << gx << " groups_y=" << gy << std::endl;
        }
        // Deferred and Fusion also consume this persistent image outside the graph.
        FinishSSAOTexture(context, filterTex);
        filter_recorded_ = transient_requested_;
    };

    const auto readGBuffer = [=](RenderGraphBuilder& builder) {
        builder.Read(gbuffer_normal, ResourceState::ShaderResource);
        builder.Read(gbuffer_depth, ResourceState::ShaderResource);
    };
    if (transient) {
        const auto trace = graph.AddPass<LumenSSAOData>("LumenSSAO_Trace",
            RGPassType::Compute, RGPassCategory::Lighting,
            [&](LumenSSAOData& data, RenderGraphBuilder& builder) {
                readGBuffer(builder);
                data.ssao_trace = builder.CreateTexture("LumenSSAO_Trace",
                    SSAOTextureDesc(half_w, half_h), ResourceState::UnorderedAccess);
                graph.GetResource(data.ssao_trace)->AddFlag(RGResourceFlags::SubmissionTracked);
            }, recordTrace).ssao_trace;

        graph.AddPass<LumenSSAOData>("LumenSSAO_Filter", RGPassType::Compute, RGPassCategory::Lighting,
            [=](LumenSSAOData& data, RenderGraphBuilder& builder) {
                readGBuffer(builder);
                data.ssao_trace = builder.Read(trace, ResourceState::ShaderResource);
                data.ssao_output = builder.Write(filter, ResourceState::UnorderedAccess);
            }, recordFilter);
    } else {
        const auto trace = graph.ImportResource("LumenSSAO_Trace", trace_texture_);
        graph.AddPass<LumenSSAOData>("LumenSSAO", RGPassType::Compute, RGPassCategory::Lighting,
            [=](LumenSSAOData& data, RenderGraphBuilder& builder) {
                readGBuffer(builder);
                data.ssao_trace = builder.Write(trace, ResourceState::UnorderedAccess);
                data.ssao_output = builder.Write(filter, ResourceState::UnorderedAccess);
            },
            [=](const LumenSSAOData& data, RenderGraphContext& context) {
                recordTrace(data, context);
                if (context.HasFailed()) return;
                FinishSSAOTexture(context, ResolveTexture(context, data.ssao_trace));
                recordFilter(data, context);
            });
    }
    return {filter};
}

} // namespace primal::graphics::lumen
