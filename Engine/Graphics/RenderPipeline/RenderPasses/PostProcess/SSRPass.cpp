#include "SSRPass.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/Utils/ComputeViewAccess.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include "Graphics/Dawn/ShaderLoader.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <optional>
#include <cstdlib>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::PostProcess {

using namespace rhi;

static constexpr u32 MAX_FRAMES = 3;
static constexpr u32 MAX_SETS = 4;

// === Trace pipeline ===
static PipelineHandle s_TracePipeline = handles::INVALID_PIPELINE;
static ShaderHandle s_Shaders[3] = {handles::INVALID_SHADER, handles::INVALID_SHADER, handles::INVALID_SHADER};
static PipelineLayoutHandle s_TraceLayout = handles::INVALID_PIPELINE_LAYOUT;
static DescriptorSetLayoutHandle s_TraceDSL = handles::INVALID_RESOURCE;
static DescriptorSetHandle s_TraceSets[MAX_FRAMES][MAX_SETS] = {
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET},
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET},
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET}};
static u32 s_TraceSetIdx[MAX_FRAMES] = {};
static ResourceHandle s_TraceParamsBuf[MAX_FRAMES] = {handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
static void* s_TraceParamsMapped[MAX_FRAMES] = {};

// === Temporal pipeline ===
static PipelineHandle s_TemporalPipeline = handles::INVALID_PIPELINE;
static PipelineLayoutHandle s_TemporalLayout = handles::INVALID_PIPELINE_LAYOUT;
static DescriptorSetLayoutHandle s_TemporalDSL = handles::INVALID_RESOURCE;
static DescriptorSetHandle s_TemporalSets[MAX_FRAMES][MAX_SETS] = {
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET},
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET},
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET}};
static u32 s_TemporalSetIdx[MAX_FRAMES] = {};
static ResourceHandle s_TemporalParamsBuf[MAX_FRAMES] = {handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
static void* s_TemporalParamsMapped[MAX_FRAMES] = {};

// === Upsample (was Composite) pipeline ===
static PipelineHandle s_UpsamplePipeline = handles::INVALID_PIPELINE;
static PipelineLayoutHandle s_UpsampleLayout = handles::INVALID_PIPELINE_LAYOUT;
static DescriptorSetLayoutHandle s_UpsampleDSL = handles::INVALID_RESOURCE;
static DescriptorSetHandle s_UpsampleSets[MAX_FRAMES][MAX_SETS] = {
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET},
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET},
    {handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET}};
static u32 s_UpsampleSetIdx[MAX_FRAMES] = {};
static ResourceHandle s_UpsampleParamsBuf[MAX_FRAMES] = {handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
static void* s_UpsampleParamsMapped[MAX_FRAMES] = {};

// === Persistent textures ===
static ResourceHandle s_TraceTexture = handles::INVALID_RESOURCE;       // half-res RGBA16F
static ResourceHandle s_TemporalTexture = handles::INVALID_RESOURCE;    // half-res RGBA16F (this frame's output)
static std::optional<u32> s_LastHistoryFrame;
static u64 s_ResourceGeneration = 0;
static u32 s_PreviousWidth = 0, s_PreviousHeight = 0;
static bool s_ensureFailedPermanently = false;
static ResourceHandle s_TemporalHistory[MAX_FRAMES] = {                 // half-res triple-buffered history
    handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE
};

// ============================================================================
// Shader loading — platform-branched.
//   Vulkan: load precompiled .spv bytecode (Vulkan has no runtime GLSL compile).
//   Metal/Dawn: load source text for runtime compilation.
// ============================================================================

// Load a shader as either binary SPIR-V (Vulkan) or source text (Metal/Dawn).
// For Vulkan/D3D12, returns the raw bytecode and *outIsBinary=true.
// For Metal/Dawn, returns the source text and *outIsBinary=false.
// R13: D3D12 与 Vulkan 同形——DXIL 镜像 EngineTest/shaders/d3d12/Lumen/
// <name>.comp.cso（ShaderRegistry 平台感知解析）；此前 D3D12 落到 Metal 文本
// 分支，MSL 源被当 DXIL 消费。
static std::vector<u8> LoadShaderBytes(RHIPlatform platform, const char* shaderName,
                                       const char* lumenDir, bool* outIsBinary) {
    *outIsBinary = (platform == RHIPlatform::Vulkan || platform == RHIPlatform::D3D12);

    if (platform == RHIPlatform::Vulkan || platform == RHIPlatform::D3D12) {
        // Lumen SSR shaders live in Engine/Graphics/Vulkan/shaders/Lumen/SSR*.comp.spv
        std::string relPath = std::string(lumenDir) + shaderName + ".comp.spv";
        const std::vector<std::string> candidates = {
            relPath,
            "Engine/Graphics/Vulkan/shaders/Lumen/" + std::string(shaderName) + ".comp.spv",
        };
        for (const auto& path : candidates) {
            const auto openPath = utils::ShaderRegistry::ResolveShaderPath(platform, path);
            std::ifstream file(openPath, std::ios::binary | std::ios::ate);
            if (!file.is_open()) continue;
            std::streamsize size = file.tellg();
            file.seekg(0, std::ios::beg);
            std::vector<u8> bytecode(static_cast<size_t>(size));
            if (!file.read(reinterpret_cast<char*>(bytecode.data()), size)) continue;
            return bytecode;
        }
        PRIMAL_LOG_STREAM(Error, "Render") << "[SSR] Failed to load SPIR-V: " << shaderName
                  << " (tried " << relPath << ")" << std::endl;
        return {};
    }

    // Metal / Dawn: source text. Pack into vector<u8> for uniform handling.
    std::string path;
    std::string src;
#ifdef __EMSCRIPTEN__
    // Dawn/WGSL on web: use the Dawn shader loader.
    path = std::string(shaderName);
    src = dawn::LoadWGSL(shaderName);
#else
    // The Forward renderer still uses the old root-level Metal shaders.
    path = utils::ShaderRegistry::ResolveShaderPath(platform == RHIPlatform::Metal
        ? utils::ShaderRegistry::GetLumenShaderPath(platform, shaderName)
        : utils::ShaderRegistry::GetShaderPath(platform, shaderName));
    std::ifstream file(path);
    if (!file.is_open()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[SSR] Shader empty: " << shaderName << " (path=" << path << ")" << std::endl;
        return {};
    }
    std::stringstream buffer;
    buffer << file.rdbuf();
    src = buffer.str();
#endif
    return std::vector<u8>(src.begin(), src.end());
}

static bool EnsurePipelines(RHIDeviceBase& device) {
    const auto ready = [] {
        return s_TracePipeline != handles::INVALID_PIPELINE &&
               s_TemporalPipeline != handles::INVALID_PIPELINE &&
               s_UpsamplePipeline != handles::INVALID_PIPELINE;
    };
    if (ready()) return true;

    // [卡顿修复] 着色器缺失/入口不匹配是一次性代码问题——失败后每帧重试
    // 编译 MSL 是可感知的 CPU 卡顿源。置粘性失败位：每会话只尝试一次
    //（代码变更 + 重启即恢复）。
    if (s_ensureFailedPermanently) return false;
    ++s_ResourceGeneration;

    auto platform = device.GetPlatform();
    const char* lumenDir = (platform == RHIPlatform::Metal)
                           ? "Engine/Graphics/Metal/shaders/Lumen/"
                           : "Engine/Graphics/Dawn/shaders/";

    auto loadShader = [&](const char* name, const char* entry) -> ShaderHandle {
        bool isBinary = false;
        auto bytes = LoadShaderBytes(platform, name, lumenDir, &isBinary);
        if (bytes.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[SSR] Shader empty: " << name << std::endl;
            return handles::INVALID_SHADER;
        }
        ShaderHandle h = device.CreateShader(bytes.data(), bytes.size(),
                                             ShaderStage::Compute, entry);
        PRIMAL_LOG_STREAM(Info, "Render") << "[SSR] LoadShader " << name << " -> handle=" << static_cast<u64>(h)
                  << " (size=" << bytes.size() << " binary=" << isBinary << ")" << std::endl;
        return h;
    };

    const char* traceEntry = "ssr_trace";
#ifdef __EMSCRIPTEN__
    if (std::getenv("PRIMAL_DAWN_FORWARD_SHOWCASE")) traceEntry = "ssr_trace_showcase";
#endif
    ShaderHandle traceCS    = loadShader("SSRTrace", traceEntry);
    ShaderHandle temporalCS = loadShader("SSRTemporal", "ssr_temporal");
    ShaderHandle upsampleCS = loadShader("SSRComposite", "ssr_composite");

    if (traceCS == handles::INVALID_SHADER || temporalCS == handles::INVALID_SHADER ||
        upsampleCS == handles::INVALID_SHADER) {
        for (auto shader : {traceCS, temporalCS, upsampleCS})
            if (shader != handles::INVALID_SHADER) device.DestroyShader(shader);
        PRIMAL_LOG_STREAM(Error, "Render") << "[SSR] Shader compilation failed — aborting pipeline creation (will not retry this session)" << std::endl;
        s_ensureFailedPermanently = true;
        return false;
    }
    s_Shaders[0] = traceCS;
    s_Shaders[1] = temporalCS;
    s_Shaders[2] = upsampleCS;

    auto createPipeline = [&](ShaderHandle cs, DescriptorSetLayoutHandle dsl) -> std::pair<PipelineHandle, PipelineLayoutHandle> {
        PipelineLayoutDesc plDesc;
        plDesc.setLayoutCount = 1;
        plDesc.setLayouts = &dsl;
        auto layout = device.CreatePipelineLayout(plDesc);

        ComputePipelineDesc pipeDesc;
        pipeDesc.computeShader = cs;
        pipeDesc.layout = layout;
        pipeDesc.threadGroupSize = {8, 8, 1};
        auto pipeline = device.CreateComputePipeline(pipeDesc);
        return {pipeline, layout};
    };

    // Trace DSL: depth + hzb + color + orm + output + uniform
    //   (matches SSRTrace.comp: 0=depth, 1=hzb, 2=color, 3=orm, 4=output, 5=params)
    {
        DescriptorSetLayoutBinding bindings[6]{};
        bindings[0] = {0, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute};
        bindings[1] = {1, DescriptorType::SampledImage,      1, ShaderStage::Compute};
        bindings[1].unfilterableFloat = true; // HZB is R32Float in WebGPU.
        bindings[2] = {2, DescriptorType::SampledImage,      1, ShaderStage::Compute};
        bindings[3] = {3, DescriptorType::SampledImage,      1, ShaderStage::Compute};  // ORM
        bindings[4] = {4, DescriptorType::StorageImage,      1, ShaderStage::Compute};
        bindings[5] = {5, DescriptorType::UniformBuffer,     1, ShaderStage::Compute};
        bindings[5].minBindingSize = 192;

        DescriptorSetLayoutDesc dslDesc;
        dslDesc.bindingCount = 6;
        dslDesc.bindings = bindings;
        utils::ExactComputeReads(platform, bindings, dslDesc.bindingCount, {0, 2, 3});
        s_TraceDSL = device.CreateDescriptorSetLayout(dslDesc);
        auto [p, l] = createPipeline(traceCS, s_TraceDSL);
        s_TracePipeline = p; s_TraceLayout = l;
        if (p == handles::INVALID_PIPELINE) {
            device.DestroyShader(s_Shaders[0]);
            s_Shaders[0] = handles::INVALID_SHADER;
        }
    }

    // Temporal DSL: spatial + history + velocity + output + uniform
    //   (matches SSRTemporal.comp: 0=trace, 1=history, 2=velocity, 3=output, 4=params)
    {
        DescriptorSetLayoutBinding bindings[5]{};
        bindings[0] = {0, DescriptorType::SampledImage,  1, ShaderStage::Compute};
        bindings[1] = {1, DescriptorType::SampledImage,  1, ShaderStage::Compute};
        bindings[2] = {2, DescriptorType::SampledImage,  1, ShaderStage::Compute};
        bindings[3] = {3, DescriptorType::StorageImage,  1, ShaderStage::Compute};
        bindings[4] = {4, DescriptorType::UniformBuffer, 1, ShaderStage::Compute};
        bindings[4].minBindingSize = 32;

        DescriptorSetLayoutDesc dslDesc;
        dslDesc.bindingCount = 5;
        dslDesc.bindings = bindings;
        utils::ExactComputeReads(platform, bindings, dslDesc.bindingCount, {2});
        s_TemporalDSL = device.CreateDescriptorSetLayout(dslDesc);
        auto [p, l] = createPipeline(temporalCS, s_TemporalDSL);
        s_TemporalPipeline = p; s_TemporalLayout = l;
        if (p == handles::INVALID_PIPELINE) {
            device.DestroyShader(s_Shaders[1]);
            s_Shaders[1] = handles::INVALID_SHADER;
        }
    }

    // Upsample DSL: ssr_halfres + orm + output + uniform
    //   (matches SSRComposite.comp: 0=ssr, 1=orm, 2=output, 3=params)
    {
        DescriptorSetLayoutBinding bindings[4]{};
        bindings[0] = {0, DescriptorType::SampledImage,  1, ShaderStage::Compute};
        bindings[1] = {1, DescriptorType::SampledImage,  1, ShaderStage::Compute};  // ORM
        bindings[2] = {2, DescriptorType::StorageImage,  1, ShaderStage::Compute};
        bindings[3] = {3, DescriptorType::UniformBuffer, 1, ShaderStage::Compute};
        bindings[3].minBindingSize = 32;

        DescriptorSetLayoutDesc dslDesc;
        dslDesc.bindingCount = 4;
        dslDesc.bindings = bindings;
        utils::ExactComputeReads(platform, bindings, dslDesc.bindingCount, {1});
        s_UpsampleDSL = device.CreateDescriptorSetLayout(dslDesc);
        auto [p, l] = createPipeline(upsampleCS, s_UpsampleDSL);
        s_UpsamplePipeline = p; s_UpsampleLayout = l;
        if (p == handles::INVALID_PIPELINE) {
            device.DestroyShader(s_Shaders[2]);
            s_Shaders[2] = handles::INVALID_SHADER;
        }
    }

    if (!ready()) {
        s_ensureFailedPermanently = true;
        PRIMAL_LOG_STREAM(Error, "Render") << "[SSR] Incomplete compute pipelines, reflection unavailable";
        return false;
    }

    auto createBufs = [&](ResourceHandle (&bufs)[MAX_FRAMES], void* (&mapped)[MAX_FRAMES], u64 size) {
        for (u32 i = 0; i < MAX_FRAMES; ++i) {
            BufferDesc desc{};
            desc.size = size;
            desc.type = BufferType::Constant;
            desc.usage = GPUMemoryUsage::Dynamic;
            desc.memoryUsage = GPUMemoryUsage::Dynamic;
            bufs[i] = device.CreateBuffer(desc);
            mapped[i] = device.MapBuffer(bufs[i], 0, size);
        }
    };

    createBufs(s_TraceParamsBuf,    s_TraceParamsMapped,    192);
    createBufs(s_TemporalParamsBuf, s_TemporalParamsMapped, 32);
    createBufs(s_UpsampleParamsBuf, s_UpsampleParamsMapped, 32);

    auto createSets = [&](DescriptorSetHandle (&pool)[MAX_FRAMES][MAX_SETS], DescriptorSetLayoutHandle dsl) {
        for (u32 i = 0; i < MAX_FRAMES; ++i)
            for (u32 j = 0; j < MAX_SETS; ++j) {
                DescriptorSetDesc dsDesc;
                dsDesc.layout = dsl;
                pool[i][j] = device.CreateDescriptorSet(dsDesc);
            }
    };

    createSets(s_TraceSets,    s_TraceDSL);
    createSets(s_TemporalSets, s_TemporalDSL);
    createSets(s_UpsampleSets, s_UpsampleDSL);

    PRIMAL_LOG_STREAM(Info, "Render") << "[SSR] Pipelines created — trace=" << static_cast<u64>(s_TracePipeline)
              << " temporal=" << static_cast<u64>(s_TemporalPipeline)
              << " upsample=" << static_cast<u64>(s_UpsamplePipeline) << std::endl;

    return true;
}

static bool CreatePersistentTextures(RHIDeviceBase& device, u32 width, u32 height) {
    if (s_PreviousWidth != width || s_PreviousHeight != height) {
        auto release = [&](ResourceHandle& texture) {
            if (texture != handles::INVALID_RESOURCE) device.DestroyTexture(texture);
            texture = handles::INVALID_RESOURCE;
        };
        release(s_TraceTexture);
        release(s_TemporalTexture);
        for (auto& texture : s_TemporalHistory) release(texture);
        s_LastHistoryFrame.reset();
        s_PreviousWidth = width;
        s_PreviousHeight = height;
    }
    u32 halfW = width / 2;
    u32 halfH = height / 2;

    auto createHalfTex = [&](const char* name) -> ResourceHandle {
        ++s_ResourceGeneration;
        TextureDesc desc{};
        desc.name = name;
        desc.size = {halfW, halfH, 1};
        desc.format = DataFormat::RGBA16_Float;
        desc.type = TextureType::Texture2D;
        desc.mipLevels = 1;
        desc.usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess |
                     TextureUsage::CopySource | TextureUsage::CopyDest;
        return device.CreateTexture(desc);
    };

    if (s_TraceTexture == handles::INVALID_RESOURCE) s_TraceTexture = createHalfTex("SSR trace");
    if (s_TemporalTexture == handles::INVALID_RESOURCE) s_TemporalTexture = createHalfTex("SSR temporal");
    for (auto& texture : s_TemporalHistory) {
        if (texture == handles::INVALID_RESOURCE) texture = createHalfTex("SSR history");
        if (texture == handles::INVALID_RESOURCE) return false;
    }
    return s_TraceTexture != handles::INVALID_RESOURCE && s_TemporalTexture != handles::INVALID_RESOURCE;
}

const SSRPassData& AddSSRPass(RenderGraph& graph,
    RGResourceHandle hdrTexture,
    RGResourceHandle depthTexture,
    RGResourceHandle hzbTexture,
    RGResourceHandle velocityTexture,
    RGResourceHandle gbufferOrmTexture,
    u32 width, u32 height, u32 frameIndex,
    const math::m4x4& proj, const math::m4x4& invProj,
    const SSRConfig& ssrCfg, u32 hzbMipLevels, bool cameraCut) {

    u32 fi = frameIndex % MAX_FRAMES;
    s_TraceSetIdx[fi] = 0;
    s_TemporalSetIdx[fi] = 0;
    s_UpsampleSetIdx[fi] = 0;

    static bool s_firstAddCall = true;
    if (s_firstAddCall) {
        s_firstAddCall = false;
        PRIMAL_LOG_STREAM(Info, "Render") << "[SSR] AddSSRPass first call — frame=" << frameIndex
                  << " w=" << width << " h=" << height
                  << " hzbMips=" << hzbMipLevels
                  << " hdrValid=" << (hdrTexture != kInvalidRGResourceHandle)
                  << " depthValid=" << (depthTexture != kInvalidRGResourceHandle)
                  << " hzbValid=" << (hzbTexture != kInvalidRGResourceHandle)
                  << " velValid=" << (velocityTexture != kInvalidRGResourceHandle)
                  << " ormValid=" << (gbufferOrmTexture != kInvalidRGResourceHandle) << std::endl;
    }

    auto& device = graph.GetDevice();
    if (width < 3 || height < 3 || !hzbMipLevels || !EnsurePipelines(device) ||
        !CreatePersistentTextures(device, width, height)) {
        // Do not advertise an unwritten reflection texture to FusionComposite.
        static const SSRPassData unavailable{};
        return unavailable;
    }

    u32 halfW = width / 2;
    u32 halfH = height / 2;

    // Triple-buffered history indexing: read from previous frame's slot.
    u32 histIdx = (fi + MAX_FRAMES - 1) % MAX_FRAMES;

    return graph.AddPass<SSRPassData>("SSRPass", RGPassType::Compute, RGPassCategory::PostProcess,
        [&](SSRPassData& data, RenderGraphBuilder& builder) {
            builder.Read(hdrTexture, ResourceState::ShaderResource);
            builder.Read(depthTexture, ResourceState::ShaderResource);
            builder.Read(hzbTexture, ResourceState::ShaderResource);
            builder.Read(velocityTexture, ResourceState::ShaderResource);
            builder.Read(gbufferOrmTexture, ResourceState::ShaderResource);

            TextureDesc outDesc;
            outDesc.size = {width, height, 1};
            outDesc.format = DataFormat::RGBA16_Float;
            outDesc.type = TextureType::Texture2D;
            outDesc.mipLevels = 1;
            outDesc.usage = TextureUsage::UnorderedAccess | TextureUsage::ShaderResource;
            data.outputColor = builder.CreateTexture("SSR_Reflection", outDesc, ResourceState::UnorderedAccess);
        },
        [hdrTexture, depthTexture, hzbTexture, velocityTexture, gbufferOrmTexture,
         width, height, halfW, halfH, fi, histIdx,
         hzbMipLevels, proj, invProj, frameIndex, ssrCfg, cameraCut]
         (const SSRPassData& data, RenderGraphContext& context) {
            static u32 s_execCount = 0;
            bool logThisFrame = (s_execCount < 3u);
            ++s_execCount;

            if (logThisFrame) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[SSR] Execute frame=" << frameIndex
                          << " tracePipe=" << static_cast<u64>(s_TracePipeline)
                          << " temporalPipe=" << static_cast<u64>(s_TemporalPipeline)
                          << " upsamplePipe=" << static_cast<u64>(s_UpsamplePipeline) << std::endl;
            }

            auto& device = context.graph->GetDevice();
            auto* cmd = context.cmdBuffer;
            constexpr u32 TG = 8;

            auto resolveTex = [&](RGResourceHandle h) -> ResourceHandle {
                auto* r = context.graph->GetResource(h);
                return r ? r->GetPhysicalHandle() : handles::INVALID_RESOURCE;
            };

            ResourceHandle hdrHandle      = resolveTex(hdrTexture);
            ResourceHandle depthHandle    = resolveTex(depthTexture);
            ResourceHandle hzbHandle      = resolveTex(hzbTexture);
            ResourceHandle velocityHandle = resolveTex(velocityTexture);
            ResourceHandle ormHandle      = resolveTex(gbufferOrmTexture);
            auto* outRes = context.graph->GetResource(data.outputColor);
            ResourceHandle outPhys = outRes ? outRes->GetPhysicalHandle() : handles::INVALID_RESOURCE;

            if (logThisFrame) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[SSR] Resolved — hdr=" << static_cast<u64>(hdrHandle)
                          << " depth=" << static_cast<u64>(depthHandle)
                          << " hzb=" << static_cast<u64>(hzbHandle)
                          << " vel=" << static_cast<u64>(velocityHandle)
                          << " orm=" << static_cast<u64>(ormHandle)
                          << " out=" << static_cast<u64>(outPhys)
                          << " traceTex=" << static_cast<u64>(s_TraceTexture)
                          << " temporalTex=" << static_cast<u64>(s_TemporalTexture)
                          << " histSlot=" << static_cast<u64>(s_TemporalHistory[histIdx]) << std::endl;
            }

            if (hdrHandle == handles::INVALID_RESOURCE || depthHandle == handles::INVALID_RESOURCE ||
                hzbHandle == handles::INVALID_RESOURCE || velocityHandle == handles::INVALID_RESOURCE ||
                ormHandle == handles::INVALID_RESOURCE || outPhys == handles::INVALID_RESOURCE) {
                if (logThisFrame) PRIMAL_LOG_STREAM(Error, "Render") << "[SSR] Execute abort: invalid resource handle" << std::endl;
                context.Fail();
                return;
            }

            // These persistent images are private to SSR. The graph only
            // transitions its declared inputs and output.
            const bool hasHistory = !cameraCut && s_LastHistoryFrame && frameIndex != 0 &&
                                    *s_LastHistoryFrame == frameIndex - 1;
            const ResourceHandle history = hasHistory ? s_TemporalHistory[histIdx] : s_TraceTexture;
            ResourceBarrier initial[3]{};
            initial[0].resource = s_TraceTexture;
            initial[0].afterState = ResourceState::UnorderedAccess;
            initial[1].resource = s_TemporalTexture;
            initial[1].afterState = ResourceState::UnorderedAccess;
            initial[2].resource = history;
            initial[2].afterState = ResourceState::ShaderResource;
            cmd->InsertBarrier(initial, hasHistory ? 3 : 2);

            // ============================================================
            // Sub-pass 1: Trace (half-res)
            //   bindings: 0=depth, 1=hzb, 2=color, 3=orm, 4=output, 5=params
            // ============================================================
            {
                struct TraceParamsCPU {
                    math::m4x4 invProj;
                    math::m4x4 proj;
                    math::v4    screenSize;
                    math::v4    halfScreenSize;
                    f32         maxDistance;
                    f32         thickness;
                    f32         nearPlane;
                    f32         farPlane;
                    u32         hzbMipLevels;
                    u32         frameIndex;
                    f32         dielectricLimit;
                    u32         _pad1;
                };
                static_assert(offsetof(TraceParamsCPU, dielectricLimit) == 184);
                static_assert(sizeof(TraceParamsCPU) == 192,
                              "TraceParamsCPU must be 192 bytes (16-byte aligned for uniform)");

                if (s_TraceParamsMapped[fi]) {
                    auto* p = static_cast<TraceParamsCPU*>(s_TraceParamsMapped[fi]);
                    p->invProj = invProj;
                    p->proj = proj;
                    // All SSR kernels unproject into -Z-forward view space. For
                    // +Z cameras reflect the view basis on both sides of the
                    // round trip. Clip-space depth stays in [0,1].
                    if (math::elem(invProj, 3, 2) > 0.0f) {
                        for (u32 i = 0; i < 4; ++i) {
                            math::set_elem(p->proj, 2, i, -math::elem(proj, 2, i));
                            math::set_elem(p->invProj, i, 2, -math::elem(invProj, i, 2));
                        }
                    }
                    p->screenSize = {(f32)width, (f32)height, 1.0f / width, 1.0f / height};
                    p->halfScreenSize = {(f32)halfW, (f32)halfH, 1.0f / halfW, 1.0f / halfH};
                    p->maxDistance = ssrCfg.max_trace_distance;
                    p->thickness = ssrCfg.thickness;
                    const auto z = math::column(p->invProj, 2);
                    const auto w = math::column(p->invProj, 3);
                    p->nearPlane = -w.z / w.w;
                    p->farPlane = -(z.z + w.z) / (z.w + w.w);
                    p->hzbMipLevels = hzbMipLevels;
                    p->frameIndex = frameIndex;
                    p->dielectricLimit = ssrCfg.dielectric_max_roughness;
                    p->_pad1 = 0;
                    device.SetBufferDirtySize(s_TraceParamsBuf[fi], sizeof(TraceParamsCPU));
                }

                u32 idx = s_TraceSetIdx[fi]++;
                if (idx >= MAX_SETS) { idx = 0; s_TraceSetIdx[fi] = 1; }
                DescriptorSetHandle ds = s_TraceSets[fi][idx];

                DescriptorImageInfo depthInfo; depthInfo.imageView = depthHandle;
                DescriptorImageInfo hzbInfo; hzbInfo.imageView = hzbHandle;
                DescriptorImageInfo hdrInfo; hdrInfo.imageView = hdrHandle;
                DescriptorImageInfo ormInfo; ormInfo.imageView = ormHandle;
                DescriptorImageInfo outInfo; outInfo.imageView = s_TraceTexture;
                DescriptorBufferInfo bufInfo; bufInfo.buffer = s_TraceParamsBuf[fi]; bufInfo.offset = 0;
                bufInfo.range = sizeof(TraceParamsCPU);

                WriteDescriptorSet writes[6] = {};
                writes[0].dstSet = ds; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
                writes[0].descriptorType = DescriptorType::SampledDepthImage; writes[0].imageInfo = &depthInfo;
                writes[1].dstSet = ds; writes[1].dstBinding = 1; writes[1].descriptorCount = 1;
                writes[1].descriptorType = DescriptorType::SampledImage; writes[1].imageInfo = &hzbInfo;
                writes[2].dstSet = ds; writes[2].dstBinding = 2; writes[2].descriptorCount = 1;
                writes[2].descriptorType = DescriptorType::SampledImage; writes[2].imageInfo = &hdrInfo;
                writes[3].dstSet = ds; writes[3].dstBinding = 3; writes[3].descriptorCount = 1;
                writes[3].descriptorType = DescriptorType::SampledImage; writes[3].imageInfo = &ormInfo;
                writes[4].dstSet = ds; writes[4].dstBinding = 4; writes[4].descriptorCount = 1;
                writes[4].descriptorType = DescriptorType::StorageImage; writes[4].imageInfo = &outInfo;
                writes[5].dstSet = ds; writes[5].dstBinding = 5; writes[5].descriptorCount = 1;
                writes[5].descriptorType = DescriptorType::UniformBuffer; writes[5].bufferInfo = &bufInfo;

                device.UpdateDescriptorSets(6, writes);

                cmd->BindComputePipeline(s_TracePipeline);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, s_TraceLayout, 0, 1, &ds, 0, nullptr);
                cmd->Dispatch((halfW + TG - 1) / TG, (halfH + TG - 1) / TG, 1);
            }

            // Barrier: trace → SRV
            {
                ResourceBarrier b{};
                b.resource = s_TraceTexture;
                b.beforeState = ResourceState::UnorderedAccess;
                b.afterState = ResourceState::ShaderResource;
                b.subresource = 0xFFFFFFFF;
                cmd->InsertBarrier(&b, 1);
            }

            // ============================================================
            // Sub-pass 2: Temporal (half-res)
            //   bindings: 0=spatial(trace), 1=history, 2=velocity, 3=output, 4=params
            // ============================================================
            {
                struct TemporalParamsCPU {
                    f32 feedback;
                    u32 halfWidth;
                    u32 halfHeight;
                    u32 fullWidth;
                    u32 fullHeight;
                    u32 _pad0;
                    u32 _pad1;
                    u32 _pad2;
                };

                if (s_TemporalParamsMapped[fi]) {
                    auto* p = static_cast<TemporalParamsCPU*>(s_TemporalParamsMapped[fi]);
                    p->feedback = hasHistory ? ssrCfg.temporal_feedback : 0.0f;
                    p->halfWidth = halfW;
                    p->halfHeight = halfH;
                    p->fullWidth = width;
                    p->fullHeight = height;
                    p->_pad0 = 0; p->_pad1 = 0; p->_pad2 = 0;
                    device.SetBufferDirtySize(s_TemporalParamsBuf[fi], sizeof(TemporalParamsCPU));
                }

                u32 idx = s_TemporalSetIdx[fi]++;
                if (idx >= MAX_SETS) { idx = 0; s_TemporalSetIdx[fi] = 1; }
                DescriptorSetHandle ds = s_TemporalSets[fi][idx];

                DescriptorImageInfo traceInfo; traceInfo.imageView = s_TraceTexture;
                DescriptorImageInfo histInfo; histInfo.imageView = history;
                DescriptorImageInfo velInfo; velInfo.imageView = velocityHandle;
                DescriptorImageInfo outInfo; outInfo.imageView = s_TemporalTexture;
                DescriptorBufferInfo bufInfo; bufInfo.buffer = s_TemporalParamsBuf[fi]; bufInfo.offset = 0;
                bufInfo.range = sizeof(TemporalParamsCPU);

                WriteDescriptorSet writes[5] = {};
                writes[0].dstSet = ds; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
                writes[0].descriptorType = DescriptorType::SampledImage; writes[0].imageInfo = &traceInfo;
                writes[1].dstSet = ds; writes[1].dstBinding = 1; writes[1].descriptorCount = 1;
                writes[1].descriptorType = DescriptorType::SampledImage; writes[1].imageInfo = &histInfo;
                writes[2].dstSet = ds; writes[2].dstBinding = 2; writes[2].descriptorCount = 1;
                writes[2].descriptorType = DescriptorType::SampledImage; writes[2].imageInfo = &velInfo;
                writes[3].dstSet = ds; writes[3].dstBinding = 3; writes[3].descriptorCount = 1;
                writes[3].descriptorType = DescriptorType::StorageImage; writes[3].imageInfo = &outInfo;
                writes[4].dstSet = ds; writes[4].dstBinding = 4; writes[4].descriptorCount = 1;
                writes[4].descriptorType = DescriptorType::UniformBuffer; writes[4].bufferInfo = &bufInfo;

                device.UpdateDescriptorSets(5, writes);

                cmd->BindComputePipeline(s_TemporalPipeline);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, s_TemporalLayout, 0, 1, &ds, 0, nullptr);
                cmd->Dispatch((halfW + TG - 1) / TG, (halfH + TG - 1) / TG, 1);
            }

            // Barrier: temporal → SRV
            {
                ResourceBarrier b{};
                b.resource = s_TemporalTexture;
                b.beforeState = ResourceState::UnorderedAccess;
                b.afterState = ResourceState::ShaderResource;
                b.subresource = 0xFFFFFFFF;
                cmd->InsertBarrier(&b, 1);
            }

            // ============================================================
            // Sub-pass 3: Upsample (full-res) — write reflection color into RG output
            //   bindings: 0=ssr_halfres, 1=orm, 2=output, 3=params
            // ============================================================
            {
                struct UpsampleParamsCPU {
                    u32 screenWidth;
                    u32 screenHeight;
                    u32 halfWidth;
                    u32 halfHeight;
                    f32 maxRoughness;
                    f32 reflectionStrength;
                    f32 dielectricLimit;
                    f32 _pad1;
                };

                static_assert(sizeof(UpsampleParamsCPU) == 32);
                static_assert(offsetof(UpsampleParamsCPU, dielectricLimit) == 24);
                if (s_UpsampleParamsMapped[fi]) {
                    auto* p = static_cast<UpsampleParamsCPU*>(s_UpsampleParamsMapped[fi]);
                    p->screenWidth = width;
                    p->screenHeight = height;
                    p->halfWidth = halfW;
                    p->halfHeight = halfH;
                    p->maxRoughness = ssrCfg.max_roughness;
                    p->reflectionStrength = ssrCfg.reflection_strength;
                    p->dielectricLimit = ssrCfg.dielectric_max_roughness;
                    p->_pad1 = 0;
                    device.SetBufferDirtySize(s_UpsampleParamsBuf[fi], sizeof(UpsampleParamsCPU));
                }

                u32 idx = s_UpsampleSetIdx[fi]++;
                if (idx >= MAX_SETS) { idx = 0; s_UpsampleSetIdx[fi] = 1; }
                DescriptorSetHandle ds = s_UpsampleSets[fi][idx];

                DescriptorImageInfo ssrInfo; ssrInfo.imageView = s_TemporalTexture;
                DescriptorImageInfo ormInfo; ormInfo.imageView = ormHandle;
                DescriptorImageInfo outInfo; outInfo.imageView = outPhys;
                DescriptorBufferInfo bufInfo; bufInfo.buffer = s_UpsampleParamsBuf[fi]; bufInfo.offset = 0;
                bufInfo.range = sizeof(UpsampleParamsCPU);

                WriteDescriptorSet writes[4] = {};
                writes[0].dstSet = ds; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
                writes[0].descriptorType = DescriptorType::SampledImage; writes[0].imageInfo = &ssrInfo;
                writes[1].dstSet = ds; writes[1].dstBinding = 1; writes[1].descriptorCount = 1;
                writes[1].descriptorType = DescriptorType::SampledImage; writes[1].imageInfo = &ormInfo;
                writes[2].dstSet = ds; writes[2].dstBinding = 2; writes[2].descriptorCount = 1;
                writes[2].descriptorType = DescriptorType::StorageImage; writes[2].imageInfo = &outInfo;
                writes[3].dstSet = ds; writes[3].dstBinding = 3; writes[3].descriptorCount = 1;
                writes[3].descriptorType = DescriptorType::UniformBuffer; writes[3].bufferInfo = &bufInfo;

                device.UpdateDescriptorSets(4, writes);

                cmd->BindComputePipeline(s_UpsamplePipeline);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, s_UpsampleLayout, 0, 1, &ds, 0, nullptr);
                cmd->Dispatch((width + TG - 1) / TG, (height + TG - 1) / TG, 1);
            }

            // ============================================================
            // Update history: copy temporal output → history slot for next frame
            // ============================================================
            TextureBlitRegion blitRegion{};
            blitRegion.srcSubresource = {0, 0, 1};
            blitRegion.srcOffsets[0] = {0, 0, 0};
            blitRegion.srcOffsets[1] = {(s32)halfW, (s32)halfH, 1};
            blitRegion.dstSubresource = {0, 0, 1};
            blitRegion.dstOffsets[0] = {0, 0, 0};
            blitRegion.dstOffsets[1] = {(s32)halfW, (s32)halfH, 1};
            cmd->BlitTexture(s_TemporalTexture, s_TemporalHistory[fi], &blitRegion, 1, FilterMode::Nearest);
            s_LastHistoryFrame = frameIndex;

            // Barrier: SSR output → SRV (for downstream FusionComposite)
            {
                ResourceBarrier b{};
                b.resource = outPhys;
                b.beforeState = ResourceState::UnorderedAccess;
                b.afterState = ResourceState::ShaderResource;
                b.subresource = 0xFFFFFFFF;
                cmd->InsertBarrier(&b, 1);
            }

            if (logThisFrame) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[SSR] Execute complete frame=" << frameIndex
                          << " dispatched trace+temporal+upsample+blit" << std::endl;
            }
        }
    );
}

SSRHistory CaptureSSRHistory() {
    return {s_ResourceGeneration, s_LastHistoryFrame};
}

bool RestoreSSRHistory(const SSRHistory& history) {
    if (history.resourceGeneration != s_ResourceGeneration) return false;
    s_LastHistoryFrame = history.lastFrame;
    return true;
}

void ShutdownSSRPass(RHIDeviceBase& device) {
    ++s_ResourceGeneration;
    auto release = [&](PipelineHandle& pipeline, PipelineLayoutHandle& layout,
                       DescriptorSetLayoutHandle& dsl,
                       DescriptorSetHandle (&sets)[MAX_FRAMES][MAX_SETS],
                       ResourceHandle (&buffers)[MAX_FRAMES], void* (&mapped)[MAX_FRAMES],
                       u32 (&indices)[MAX_FRAMES]) {
        for (u32 i = 0; i < MAX_FRAMES; ++i) {
            for (auto& set : sets[i]) {
                if (set != handles::INVALID_DESCRIPTOR_SET) device.DestroyDescriptorSet(set);
                set = handles::INVALID_DESCRIPTOR_SET;
            }
            if (buffers[i] != handles::INVALID_RESOURCE) {
                if (mapped[i]) device.UnmapBuffer(buffers[i]);
                device.DestroyBuffer(buffers[i]);
            }
            buffers[i] = handles::INVALID_RESOURCE;
            mapped[i] = nullptr;
            indices[i] = 0;
        }
        if (pipeline != handles::INVALID_PIPELINE) device.DestroyPipeline(pipeline);
        if (layout != handles::INVALID_PIPELINE_LAYOUT) device.DestroyPipelineLayout(layout);
        if (dsl != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device.DestroyDescriptorSetLayout(dsl);
        pipeline = handles::INVALID_PIPELINE;
        layout = handles::INVALID_PIPELINE_LAYOUT;
        dsl = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    };
    release(s_TracePipeline, s_TraceLayout, s_TraceDSL, s_TraceSets, s_TraceParamsBuf, s_TraceParamsMapped, s_TraceSetIdx);
    release(s_TemporalPipeline, s_TemporalLayout, s_TemporalDSL, s_TemporalSets, s_TemporalParamsBuf, s_TemporalParamsMapped, s_TemporalSetIdx);
    release(s_UpsamplePipeline, s_UpsampleLayout, s_UpsampleDSL, s_UpsampleSets, s_UpsampleParamsBuf, s_UpsampleParamsMapped, s_UpsampleSetIdx);
    for (auto& shader : s_Shaders) {
        if (shader != handles::INVALID_SHADER) device.DestroyShader(shader);
        shader = handles::INVALID_SHADER;
    }
    auto releaseTexture = [&](ResourceHandle& texture) {
        if (texture != handles::INVALID_RESOURCE) device.DestroyTexture(texture);
        texture = handles::INVALID_RESOURCE;
    };
    releaseTexture(s_TraceTexture);
    releaseTexture(s_TemporalTexture);
    for (auto& texture : s_TemporalHistory) releaseTexture(texture);
    s_LastHistoryFrame.reset();
    s_PreviousWidth = s_PreviousHeight = 0;
    s_ensureFailedPermanently = false;
}

} // namespace prism::graphics::PostProcess
