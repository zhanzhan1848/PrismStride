#include "DeferredLightingModule.h"
#include "WorldLightAudit.h"
#include "Graphics/RenderGraph/P0GraphAudit.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "Engine/Common/CoreLogStream.h"
#include "Graphics/Nanite/GPUDrivenDrawPipeline.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Graphics/Lumen/SSAO/LumenSSAOPass.h"
#include <cstring>

namespace primal::graphics {

using namespace rhi;
using namespace rhi::math;

// SceneData struct — MUST match Metal DeferredLighting.metal SceneData layout exactly.
// 2026-09-05：对齐引擎 shader 新布局（字段重排 + time/ambientLight，416B）。
// 旧 384B 布局下 viewPos/jitter/shadowMatrix 全部错位读取——直射、阴影、
// 高光整体漂移（Metal validation: "argument has a length(416)" 抓到）。
struct SceneData {
    math::m4x4 model;           // offset 0
    math::v4 lightPos;          // offset 64
    math::v4 lightColor;        // offset 80
    math::v4 reflectionPlane;   // offset 96 (cascadeSplits)
    math::v4 reflectionPlane2;  // offset 112
    math::v4 reflectionPlane3;  // offset 128
    math::m4x4 previousModel;   // offset 144
    math::v2 jitter;            // offset 208
    math::v2 previousJitter;    // offset 216
    float time;                 // offset 224
    float _timePad;             // offset 228
    math::v4 viewPos;           // offset 240
    math::m4x4 shadowMatrix0;   // offset 256
    math::m4x4 shadowMatrix1;   // offset 320
    math::m4x4 shadowMatrix2;   // offset 384 (P4.2: 级联 2)
    math::m4x4 shadowMatrix3;   // offset 448 (P4.2: 级联 3)
    // offset 512: x = shadow mode (0 = pre-filtered R8, 1 = VSM moments),
    // y = cascade 0 split distance (world units from camera), zw unused.
    math::v4 shadowParams{0.0f, 0.0f, 0.0f, 0.0f};
    // offset 528: rgb = scene ambient color, a = intensity. 0 = 无环境抬升
    // （与旧行为一致；接 ForwardSceneRenderer::ambient_light_ 待接线）。
    math::v4 ambientLight{0.0f, 0.0f, 0.0f, 0.0f};
};
static_assert(offsetof(SceneData, viewPos) == 240);
static_assert(offsetof(SceneData, shadowParams) == 512);
static_assert(offsetof(SceneData, ambientLight) == 528);
static_assert(sizeof(SceneData) == 544, "SceneData must match DeferredLighting.frag (P4.2: 4 级联 544B)");

// ViewData struct
struct ViewData {
    math::m4x4 viewProjection;
    math::m4x4 invViewProjection;
};

// Descriptor update helper
struct DescData {
    u32 binding;
    DescriptorType type;
    ResourceHandle resource;
    u32 count = 1;
    u64 range = ~0ull;
};

template<std::size_t N>
static void UpdateDesc(RHIDeviceBase* device, DescriptorSetHandle set, const DescData (&params)[N], u32 count = N) {
    WriteDescriptorSet writes[N];
    DescriptorImageInfo imageInfos[N];
    DescriptorBufferInfo bufferInfos[N];

    for (u32 i = 0; i < count; ++i) {
        writes[i].dstSet = set;
        writes[i].dstBinding = params[i].binding;
        writes[i].descriptorCount = params[i].count;
        writes[i].descriptorType = params[i].type;

        if (params[i].type == DescriptorType::UniformBuffer || params[i].type == DescriptorType::StorageBuffer) {
            bufferInfos[i].buffer = params[i].resource;
            bufferInfos[i].offset = 0;
            bufferInfos[i].range = params[i].range;
            writes[i].bufferInfo = &bufferInfos[i];
        } else if (params[i].type == DescriptorType::SampledImage ||
                   params[i].type == DescriptorType::SampledDepthImage ||
                   params[i].type == DescriptorType::StorageImage) {
            imageInfos[i].imageView = params[i].resource;
            imageInfos[i].imageLayout = (params[i].type == DescriptorType::StorageImage)
                ? ResourceState::UnorderedAccess : ResourceState::ShaderResource;
            writes[i].imageInfo = &imageInfos[i];
        } else if (params[i].type == DescriptorType::Sampler) {
            imageInfos[i].sampler = static_cast<SamplerHandle>(params[i].resource);
            writes[i].imageInfo = &imageInfos[i];
        }
    }
    device->UpdateDescriptorSets(count, writes);
}

void DeferredLightingModule::SelectTemporal(bool request, u64 completed, bool rejectSecond) {
    // Only a successful submission owns a ticket. A rapid return can reuse
    // storage on the same queue, but must never restore stale confidence.
    if (!request) {
        adaptive_active_ = allocation_failed_ = di_valid_for_draw_ = false;
        ResetLightHistory();
        if (HasLightHistory() && completed >= last_temporal_ticket_) ReleaseLightHistory();
        return;
    }
    if (!HasLightHistory() && !allocation_failed_) {
        allocation_failed_ = !AllocateLightHistory(device_, render_width_, render_height_, rejectSecond);
        if (allocation_failed_)
            PRIMAL_LOG_STREAM(Warn, "Render") << "[P8BAllocation] history unavailable, keeping exact";
    }
    adaptive_active_ = HasLightHistory();
}

bool DeferredLightingModule::AllocateLightHistory(RHIDeviceBase* device, u32 width, u32 height, bool rejectSecond) {
    // One receiver word plus eight 24-bit reservoirs, in seven std430 planes.
    BufferDesc desc{};
    desc.name = "DeferredLightReservoirs";
    desc.size = u64(width) * height * 7 * sizeof(u32);
    if (desc.size > 128ull * 1024 * 1024) return false;
    desc.type = BufferType::Structured;
    desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
    desc.usage = desc.memoryUsage = GPUMemoryUsage::Static;
    for (auto& buffer : di_history_) {
        buffer = rejectSecond && &buffer == &di_history_[1] ? handles::INVALID_RESOURCE : device->CreateBuffer(desc);
        if (buffer == handles::INVALID_RESOURCE) {
            if (di_history_[0] != handles::INVALID_RESOURCE) device->DestroyBuffer(di_history_[0]);
            di_history_[0] = handles::INVALID_RESOURCE;
            return false;
        }
    }
    di_history_bytes_ = desc.size;
    const char* audit = std::getenv("PRIMAL_VK_DI_AUDIT");
    di_audit_ = audit && std::strcmp(audit, "1") == 0;
    return true;
}

bool DeferredLightingModule::Initialize(RHIDeviceBase* device,
                                         ShaderHandle vertex_shader, ShaderHandle pixel_shader,
                                         u32 render_width, u32 render_height, bool world_lights, bool shadow_atlas,
                                         bool screen_sun_cache, bool screen_sun_audit,
                                         ShaderHandle shadowed_point_shader,
                                         std::array<ShaderHandle, 2> stable_neighbors) {
    world_lights_ = world_lights;
    shadow_atlas_ = shadow_atlas;
    screen_sun_cache_ = screen_sun_cache && world_lights && shadow_atlas && device->GetPlatform() == RHIPlatform::Vulkan;
    screen_sun_audit_ = screen_sun_audit && screen_sun_cache_;
    device_ = device;
    vertex_shader_ = vertex_shader;
    pixel_shader_ = pixel_shader;
    render_width_ = render_width;
    render_height_ = render_height;

    // Descriptor set layout: matches fragmentLighting_gpuDriven shader signature
    // buffer(0)=ViewData, buffer(1)=SceneData, texture(2-6,9), sampler(8).
    // T4.6.5 part 37: bindings 10/11/12 are IBL resources (Tier 5 visual
    // fidelity). 10=irradianceMap (cube), 11=prefilterMap (cube),
    // 12=brdfLUT (2D). Descriptor type is SampledImage (combined with
    // sampler at binding 8 in the shader via samplerCube(...)/sampler2D(...)).
    // VSM: 13/14 = blurred RG32 shadow moments per cascade (Chebyshev
    // sampling in the shader; fall back to the 1x1 white texture on PCSS).
    DescriptorSetLayoutBinding bindings[] = {
        {0, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel | ShaderStage::Vertex, nullptr},
        {1, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel, nullptr},
        {2, DescriptorType::SampledImage,  1, ShaderStage::Pixel, nullptr},
        {3, DescriptorType::SampledImage,  1, ShaderStage::Pixel, nullptr},
        {4, DescriptorType::SampledImage,  1, ShaderStage::Pixel, nullptr},
        {5, DescriptorType::SampledImage,  1, ShaderStage::Pixel, nullptr},
        {6, DescriptorType::SampledImage,  1, ShaderStage::Pixel, nullptr},
        {7, DescriptorType::SampledImage,  1, ShaderStage::Pixel, nullptr},  // SSAO
        {8, DescriptorType::Sampler,       1, ShaderStage::Pixel, nullptr},
        {9, DescriptorType::SampledImage,  1, ShaderStage::Pixel, nullptr},
        {10, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},
        {11, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},
        {12, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},
        {13, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},
        {14, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},
        {15, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},  // P4.2 moments2
        {16, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},  // P4.2 moments3
        {17, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr},  // P4.1 translucent
        // sun-audit P2 第二步: DDGI 探针深度可见性（PRIMAL_PROBE_OCC 变体
        // 访问；其余变体不访问——绑定常驻有效：18=dummy SSBO、19=零参数）。
        {18, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr},  // 探针深度 SSBO
        {19, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel, nullptr},  // 探针参数
    };
    std::vector<DescriptorSetLayoutBinding> layoutBindings(std::begin(bindings), std::end(bindings));
    const bool isMetalWorld = device->GetPlatform() == RHIPlatform::Metal;
    if (world_lights_) {
        if (isMetalWorld) {
            // Metal has separate buffer (max 31) and texture (max 128) namespaces:
            // buffers 2..9 = worldLights, geometry[0..3], hitSurfaces, hitGeometry, worldGrid;
            // buffer 12 = metalMeta; texture 18 = displaySky.
            for (u32 binding = 2; binding <= 9; ++binding) {
                DescriptorSetLayoutBinding item{binding, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr};
                item.readonly = binding != 9 || !WorldLightAudit::Enabled(device);
                layoutBindings.push_back(item);
            }
            layoutBindings.push_back({12, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel, nullptr});
            layoutBindings.push_back({18, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr});
        } else {
            layoutBindings.push_back({35, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr});
            layoutBindings.push_back({36, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            if (HasLightHistory() || adaptive_shader_ != handles::INVALID_SHADER) {
                layoutBindings.push_back({37, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
                layoutBindings.push_back({38, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            }
            // Graphics-only storage bindings map to SRVs on D3D12.
            if (WorldLightAudit::SeparateUAV(device))
                layoutBindings.push_back({WorldLightAudit::AuditUAV, DescriptorType::StorageBuffer, 1,
                                          ShaderStage::Pixel | ShaderStage::Compute, nullptr});
            layoutBindings.push_back({33, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            layoutBindings.push_back({34, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            for (u32 binding = 20; binding < 25; ++binding) {
                DescriptorSetLayoutBinding item{binding, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr};
                item.readonly = true;
                layoutBindings.push_back(item);
            }
        }
    }
    if (shadow_atlas_) {
        if (isMetalWorld) {
            layoutBindings.push_back({10, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            layoutBindings.push_back({11, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            layoutBindings.push_back({19, DescriptorType::SampledDepthImage, 1, ShaderStage::Pixel, nullptr});
            for (u32 b = 20; b < 24; ++b)
                layoutBindings.push_back({b, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr});
        } else {
            if (screen_sun_cache_)
                layoutBindings.push_back({37, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            if (screen_sun_audit_)
                layoutBindings.push_back({38, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            else if (screen_sun_cache_) {
                layoutBindings.push_back({38, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel | ShaderStage::Compute, nullptr});
                layoutBindings.push_back({39, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr});
                layoutBindings.push_back({40, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr});
            }
            layoutBindings.push_back({25, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            layoutBindings.push_back({26, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr});
            layoutBindings.push_back({27, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr});
            for (u32 b=28; b<32; ++b)
                layoutBindings.push_back({b, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr});
        }
    }
    if (screen_sun_cache_ && !screen_sun_audit_) {
        for (auto& b : layoutBindings) {
            if (b.binding <= 38) b.stageFlags = b.stageFlags | ShaderStage::Compute;
        }
    }
    set_layout_ = device->CreateDescriptorSetLayout({static_cast<u32>(layoutBindings.size()), layoutBindings.data()});
    layout_ = device->CreatePipelineLayout({1, &set_layout_});

    // sun-audit P2 第二步: 探针参数 UBO（三缓冲）+ 1-float dummy SSBO
    //（探针不可用时占位——shader 以 counts=0 早退，不产生越界访问）。
    {
        BufferDesc ppDesc{};
        ppDesc.size = 32;  // 2 × vec4
        ppDesc.type = BufferType::Constant;
        ppDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        for (int i = 0; i < 3; ++i) probe_param_cb_[i] = device->CreateBuffer(ppDesc);

        BufferDesc dummyDesc{};
        dummyDesc.size = 4;
        dummyDesc.type = BufferType::Structured;
        dummyDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        dummyDesc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        dummyDesc.structured.elementCount = 1;
        dummyDesc.structured.elementStride = sizeof(float);
        probe_depth_dummy_ = device->CreateBuffer(dummyDesc);
    }

    // Triple-buffered output textures (RGBA16_Float for HDR)
    // T4.6.5 part 24.3 (B5 fix): CopySource required because the output is
    // blitted FROM into ColorHistoryManager each frame
    // (ColorHistoryManager::CopyColorTexture at line 225). Without
    // TRANSFER_SRC_BIT, vkCmdBlitImage triggers
    // VUID-vkCmdBlitImage-srcImage-00219.
    TextureDesc outputDesc{};
    outputDesc.size = {render_width, render_height, 1};
    outputDesc.format = DataFormat::RGBA16_Float;
    outputDesc.usage = TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource;
    if (screen_sun_cache_ && !screen_sun_audit_)
        outputDesc.usage = outputDesc.usage | TextureUsage::UnorderedAccess;
    outputDesc.memoryUsage = GPUMemoryUsage::Static;
    for (int i = 0; i < 3; ++i) {
        output_textures_[i] = device->CreateTexture(outputDesc);
        // MRT2 EnvironmentSpecular 附件：Vulkan/D3D12 同形（deferred frag 的
        // location 1 输出走同一 20-binding flat set；Metal 原生 MRT 同形）。
        if (device->GetPlatform() == RHIPlatform::Vulkan ||
            device->GetPlatform() == RHIPlatform::Metal ||
            device->GetPlatform() == RHIPlatform::D3D12)
            environment_textures_[i] = device->CreateTexture(outputDesc);
        if ((device->GetPlatform() == RHIPlatform::Vulkan ||
            device->GetPlatform() == RHIPlatform::Metal ||
             device->GetPlatform() == RHIPlatform::D3D12) &&
            environment_textures_[i] == handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[DeferredLighting] Environment attachment allocation failed" << std::endl;
            Shutdown();
            return false;
        }
    }

    // Triple-buffered constant buffers
    // T4.6.5 part 24.4 (B1 fix): type=Constant required so VulkanBuffer
    // translates to VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT. Without it, the
    // default BufferType falls through the switch in BufferDescToVkUsage
    // and the buffer only gets TRANSFER_SRC|DST_BIT — vkUpdateDescriptorSets
    // rejects it for UNIFORM_BUFFER descriptor (VUID-...-00330).
    for (int i = 0; i < 3; ++i) {
        BufferDesc viewCbDesc{};
        viewCbDesc.size = sizeof(ViewData);
        viewCbDesc.type = BufferType::Constant;
        viewCbDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        view_cb_[i] = device->CreateBuffer(viewCbDesc);

        BufferDesc sceneCbDesc{};
        sceneCbDesc.size = sizeof(SceneData);
        sceneCbDesc.type = BufferType::Constant;
        sceneCbDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        scene_cb_[i] = device->CreateBuffer(sceneCbDesc);

        descriptor_sets_[i] = device->CreateDescriptorSet({set_layout_});
    }

    // Sampler
    {
        SamplerDesc desc{};
        desc.minFilter = FilterMode::Linear;
        desc.magFilter = FilterMode::Linear;
        desc.mipFilter = FilterMode::Linear;
        desc.addressU = TextureAddressMode::Clamp;
        desc.addressV = TextureAddressMode::Clamp;
        desc.addressW = TextureAddressMode::Clamp;
        desc.comparisonFunc = ComparisonFunc::Never; // Ordinary texture sampling; Vulkan must disable comparison.
        sampler_ = device->CreateSampler(desc);
    }

    // T4.6.5 part 24.4 (B2 fix): 1x1 white fallback texture.
    // T4.6.5 part 24.9 (B7 fix): on Vulkan, initialize the texture with a
    // 4-byte staging copy + barrier to ShaderResource. Without this, the
    // texture stays in UNDEFINED layout and descriptor writes (which hardcode
    // SHADER_READ_ONLY_OPTIMAL) trigger VUID-vkCmdDraw-None-09600 when the
    // bound descriptor is read at the deferred lighting draw.
    TextureDesc fallbackDesc{};
    fallbackDesc.size = {1, 1, 1};
    fallbackDesc.format = DataFormat::RGBA8_UNorm;
    fallbackDesc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
    fallbackDesc.memoryUsage = GPUMemoryUsage::Static;
    fallback_tex_ = device->CreateTexture(fallbackDesc);

    if (fallback_tex_ != handles::INVALID_RESOURCE &&
        (device->GetPlatform() == RHIPlatform::Vulkan ||
         device->GetPlatform() == RHIPlatform::D3D12)) {
        u8 white_pixel[4] = { 255, 255, 255, 255 };
        BufferDesc staging{};
        staging.size = 4;
        staging.memoryUsage = GPUMemoryUsage::Dynamic;
        ResourceHandle stagingHandle = device->CreateBuffer(staging);
        if (stagingHandle != handles::INVALID_RESOURCE) {
            void* mapped = device->MapBuffer(stagingHandle);
            if (mapped) {
                std::memcpy(mapped, white_pixel, 4);
                device->UnmapBuffer(stagingHandle);
            }
            SyncHandle fence = device->CreateSync();
            auto cmdHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
            auto* cmd = GetCommandBuffer(cmdHandle);
            if (cmd && cmd->Begin()) {
                BufferTextureCopyRegion region{};
                region.bufferOffset = 0;
                region.imageSubresource.baseArrayLayer = 0;
                region.imageSubresource.layerCount = 1;
                region.imageOffset = {0, 0, 0};
                region.imageExtent = {1, 1, 1};
                cmd->CopyBufferToTexture(stagingHandle, fallback_tex_, &region, 1);

                ResourceBarrier toSRV;
                toSRV.resource = fallback_tex_;
                toSRV.beforeState = ResourceState::CopyDest;
                toSRV.afterState = ResourceState::ShaderResource;
                toSRV.subresource = RHI_ALL_SUBRESOURCES;
                toSRV.queueFamily = 0xFFFFFFFF;
                cmd->InsertBarrier(&toSRV, 1);

                cmd->End();
                QueueSubmitInfo submitInfo{};
                submitInfo.cmdBuffer = cmdHandle;
                submitInfo.signalFence = fence;
                device->Submit(submitInfo);
                device->WaitForSync(fence, UINT32_MAX);
            }
            device->DestroySync(fence);
            device->DestroyCommandBuffer(cmdHandle);
            device->DestroyBuffer(stagingHandle);
        }
    }

    // R7-WIN(07752): 1x1x6 占位 cube —— IBL 不可用时 bindings 10/11 必须绑
    // cube 视图(shader OpTypeImage Dim=Cube)。旧实现把 2D fallback_tex_
    // 绑进 cube 槽,在 Windows(无 sunset.hdr → IBL 失败)必现
    // VUID-vkCmdDraw-viewType-07752;Mac IBL 成功绑真 cube,本纹理不参与
    // 绑定,输出不变。内容任意:无 IBL 时 ambientLight.w=0,shader 的 IBL
    // 分支不采样;Vulkan/D3D12 上仍按 fallback_tex_ 同款 staging+barrier
    // 把 6 面移出 UNDEFINED(09600 预防)。
    {
        TextureDesc cubeDesc{};
        cubeDesc.size = {1, 1, 1};
        cubeDesc.format = DataFormat::RGBA8_UNorm;
        cubeDesc.type = TextureType::TextureCube;   // Vulkan 端强制 arrayLayers=6 + CUBE view
        cubeDesc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        cubeDesc.memoryUsage = GPUMemoryUsage::Static;
        fallback_cube_tex_ = device->CreateTexture(cubeDesc);

        if (fallback_cube_tex_ != handles::INVALID_RESOURCE &&
            (device->GetPlatform() == RHIPlatform::Vulkan ||
             device->GetPlatform() == RHIPlatform::D3D12)) {
            // Each face reads the same white texel at a placement-aligned offset.
            const u8 white[4]{255, 255, 255, 255};
            BufferDesc staging{};
            staging.size = sizeof(white);
            staging.memoryUsage = GPUMemoryUsage::Dynamic;
            ResourceHandle stagingHandle = device->CreateBuffer(staging);
            if (stagingHandle != handles::INVALID_RESOURCE) {
                void* mapped = device->MapBuffer(stagingHandle);
                if (mapped) {
                    std::memcpy(mapped, white, sizeof(white));
                    device->UnmapBuffer(stagingHandle);
                }
                SyncHandle fence = device->CreateSync();
                auto cmdHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
                auto* cmd = GetCommandBuffer(cmdHandle);
                if (cmd && cmd->Begin()) {
                    // 逐面 6 段拷贝(而非单段 layerCount=6):D3D12 的
                    // CopyBufferToTexture 按 baseArrayLayer 只拷单个
                    // subresource,忽略 layerCount——单段写法会留 5 面
                    // 未初始化;逐面写法在 Vulkan/D3D12 语义均正确。
                    BufferTextureCopyRegion regions[6]{};   // {} 值初始化(mipLevel 等归零)
                    for (u32 f = 0; f < 6; ++f) {
                        regions[f].imageSubresource.baseArrayLayer = f;
                        regions[f].imageSubresource.layerCount = 1;
                        regions[f].imageOffset = {0, 0, 0};
                        regions[f].imageExtent = {1, 1, 1};
                    }
                    cmd->CopyBufferToTexture(stagingHandle, fallback_cube_tex_, regions, 6);

                    ResourceBarrier toSRV;
                    toSRV.resource = fallback_cube_tex_;
                    toSRV.beforeState = ResourceState::CopyDest;
                    toSRV.afterState = ResourceState::ShaderResource;
                    toSRV.subresource = RHI_ALL_SUBRESOURCES;
                    toSRV.queueFamily = 0xFFFFFFFF;
                    cmd->InsertBarrier(&toSRV, 1);

                    cmd->End();
                    QueueSubmitInfo submitInfo{};
                    submitInfo.cmdBuffer = cmdHandle;
                    submitInfo.signalFence = fence;
                    device->Submit(submitInfo);
                    device->WaitForSync(fence, UINT32_MAX);
                }
                device->DestroySync(fence);
                device->DestroyCommandBuffer(cmdHandle);
                device->DestroyBuffer(stagingHandle);
            }
        }
    }

    // Graphics pipeline
    if (vertex_shader != handles::INVALID_SHADER && pixel_shader != handles::INVALID_SHADER) {
        GraphicsPipelineDesc pd{};
        pd.layout = layout_;
        pd.vertexShader = vertex_shader;
        pd.pixelShader = pixel_shader;
        pd.renderTargetFormats[0] = DataFormat::RGBA16_Float;
        pd.renderTargetCount = 1;
        if (device->GetPlatform() == RHIPlatform::Vulkan ||
            device->GetPlatform() == RHIPlatform::Metal ||
            device->GetPlatform() == RHIPlatform::D3D12) {
            pd.renderTargetFormats[1] = DataFormat::RGBA16_Float;
            pd.renderTargetCount = 2;
        }
        pd.depthStencilFormat = DataFormat::Unknown;
        pd.enableDepthTest = false;
        pd.enableDepthWrite = false;
        pd.cullMode = CullMode::None;
        pd.vertexAttributes.clear();
        pd.vertexBindings.clear();
        pipeline_ = device->CreateGraphicsPipeline(pd);
        if (adaptive_shader_ != handles::INVALID_SHADER) {
            pd.pixelShader = adaptive_shader_;
            adaptive_pipeline_ = device->CreateGraphicsPipeline(pd);
        }
        // Keep the traversal stack out of the unshadowed sampling loop.
        // Both pipelines use the same descriptor layout and reservoir history.
        if (shadowed_point_shader != handles::INVALID_SHADER) {
            pd.pixelShader = shadowed_point_shader;
            di_shadowed_pipeline_ = device->CreateGraphicsPipeline(pd);
        }
        // Stable and moving lights share the descriptor layout and all eight
        // history strata. Specialize outside the fragment loop.
        for (size_t i = 0; i < stable_neighbors.size(); ++i) {
            if (stable_neighbors[i] == handles::INVALID_SHADER) continue;
            pd.pixelShader = stable_neighbors[i];
            di_stable_[i] = device->CreateGraphicsPipeline(pd);
        }
        di_slot_.fill(pipeline_);
    }

    return pipeline_ != handles::INVALID_PIPELINE;
}

static constexpr u32 kMaxScreenSunMisses = 65536u;
static constexpr u64 kScreenSunMissHeaderBytes = 8 * sizeof(u32);

void DeferredLightingModule::SetScreenSunFastShaders(ShaderHandle fast_pixel_shader, ShaderHandle miss_compute_shader) {
    if (!device_ || !screen_sun_cache_ || screen_sun_audit_ ||
        layout_ == handles::INVALID_PIPELINE_LAYOUT ||
        vertex_shader_ == handles::INVALID_SHADER ||
        fast_pixel_shader == handles::INVALID_SHADER || miss_compute_shader == handles::INVALID_SHADER) {
        return;
    }
    GraphicsPipelineDesc pd{};
    pd.layout = layout_;
    pd.vertexShader = vertex_shader_;
    pd.pixelShader = fast_pixel_shader;
    pd.topology = PrimitiveTopology::TriangleList;
    pd.renderTargetFormats[0] = DataFormat::RGBA16_Float;
    pd.renderTargetFormats[1] = DataFormat::RGBA16_Float;
    pd.renderTargetCount = 2;
    pd.depthStencilFormat = DataFormat::Unknown;
    pd.enableDepthTest = false;
    pd.enableDepthWrite = false;
    pd.cullMode = CullMode::None;
    pd.vertexAttributes.clear();
    pd.vertexBindings.clear();
    const auto fastPipe = device_->CreateGraphicsPipeline(pd);

    ComputePipelineDesc cd{};
    cd.layout = layout_;
    cd.computeShader = miss_compute_shader;
    cd.threadGroupSize = {64, 1, 1};
    const auto missPipe = device_->CreateComputePipeline(cd);
    if (fastPipe == handles::INVALID_PIPELINE || missPipe == handles::INVALID_PIPELINE) {
        if (fastPipe != handles::INVALID_PIPELINE) device_->DestroyPipeline(fastPipe);
        if (missPipe != handles::INVALID_PIPELINE) device_->DestroyPipeline(missPipe);
        return;
    }
    std::array<ResourceHandle, 3> missBuffers{handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    BufferDesc missDesc{};
    missDesc.name = "DeferredSunScreenMissList";
    missDesc.size = kScreenSunMissHeaderBytes + u64(kMaxScreenSunMisses) * sizeof(u32);
    missDesc.type = BufferType::Structured;
    missDesc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage) | static_cast<u32>(BufferUsageFlags::Indirect);
    missDesc.usage = missDesc.memoryUsage = GPUMemoryUsage::Dynamic;
    bool ok = true;
    for (auto& buf : missBuffers) {
        buf = device_->CreateBuffer(missDesc);
        if (buf == handles::INVALID_RESOURCE) { ok = false; break; }
    }
    if (!ok) {
        for (auto& buf : missBuffers) {
            if (buf != handles::INVALID_RESOURCE) device_->DestroyBuffer(buf);
        }
        device_->DestroyPipeline(fastPipe);
        device_->DestroyPipeline(missPipe);
        return;
    }
    screen_sun_fast_pipeline_ = fastPipe;
    screen_sun_miss_pipeline_ = missPipe;
    screen_sun_miss_buffers_ = missBuffers;
}

void DeferredLightingModule::ReleaseLightHistory() {
    for (auto& buffer : di_history_) {
        if (buffer != handles::INVALID_RESOURCE) device_->DestroyBuffer(buffer);
        buffer = handles::INVALID_RESOURCE;
    }
    di_history_bytes_ = last_temporal_ticket_ = 0;
    ResetLightHistory();
}

void DeferredLightingModule::Shutdown() {
    ReleaseLightHistory();
    if (CanSwitchLights()) device_->DestroyPipeline(adaptive_pipeline_);
    adaptive_pipeline_ = handles::INVALID_PIPELINE;
    if (adaptive_shader_ != handles::INVALID_SHADER) device_->DestroyShader(adaptive_shader_);
    adaptive_shader_ = handles::INVALID_SHADER;
    adaptive_active_ = allocation_failed_ = di_valid_for_draw_ = false;
    if (di_shadowed_pipeline_ != handles::INVALID_PIPELINE)
        device_->DestroyPipeline(di_shadowed_pipeline_);
    di_shadowed_pipeline_ = handles::INVALID_PIPELINE;
    for (auto& pipeline : di_stable_) {
        if (pipeline != handles::INVALID_PIPELINE) device_->DestroyPipeline(pipeline);
        pipeline = handles::INVALID_PIPELINE;
    }
    di_slot_.fill(handles::INVALID_PIPELINE);
    if (device_ && screen_sun_fast_pipeline_ != handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(screen_sun_fast_pipeline_);
    }
    screen_sun_fast_pipeline_ = handles::INVALID_PIPELINE;
    if (device_ && screen_sun_miss_pipeline_ != handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(screen_sun_miss_pipeline_);
    }
    screen_sun_miss_pipeline_ = handles::INVALID_PIPELINE;
    for (auto& buffer : screen_sun_miss_buffers_) {
        if (device_ && buffer != handles::INVALID_RESOURCE) device_->DestroyBuffer(buffer);
        buffer = handles::INVALID_RESOURCE;
    }
    screen_sun_fast_used_ = {};
    for (auto& buffer : screen_sun_audit_buffers_) {
        if (device_ && buffer != handles::INVALID_RESOURCE) device_->DestroyBuffer(buffer);
        buffer = handles::INVALID_RESOURCE;
    }
    for (auto& phase : screen_sun_phases_) {
        if (device_ && phase.buffer != handles::INVALID_RESOURCE) device_->DestroyBuffer(phase.buffer);
        phase = {};
    }
    screen_sun_bindings_ = {};
    last_screen_sun_camera_valid_ = false;
    for (auto& environment : environment_textures_) {
        if (device_ && environment != handles::INVALID_RESOURCE)
            device_->DestroyTexture(environment);
        environment = handles::INVALID_RESOURCE;
    }
    // Resources are owned by the device; nothing else to clean up
}

bool DeferredLightingModule::ScreenSunKey::Matches(const ScreenSunKey& other) const {
    return sun_entity == other.sun_entity && sun_generation == other.sun_generation &&
           std::memcmp(matrices.data(), other.matrices.data(), sizeof(matrices)) == 0 &&
           std::memcmp(receiver.data(), other.receiver.data(), sizeof(receiver)) == 0;
}

static bool ClearScreenBuffer(RHIDeviceBase& device, ResourceHandle buffer, u64 bytes) {
    static constexpr std::array<u32, 16384> zeros{};
    for (u64 offset = 0; offset < bytes; offset += sizeof(zeros)) {
        if (!device.UpdateBufferData(buffer, zeros.data(), std::min<u64>(sizeof(zeros), bytes - offset), offset))
            return false;
    }
    return true;
}

// CPU header followed by a native-row-order u32 per pixel. Leave untouched words
// zero so a skipped draw or partial viewport cannot masquerade as a complete capture.
static constexpr u64 screenAuditHeaderBytes = 8 * sizeof(u32);
static constexpr char screenAuditPass[] = "DeferredLighting.SunScreenAudit";
ResourceHandle DeferredLightingModule::PrepareScreenSunAudit(const DeferredLightingInputs& inputs, RHICommandBuffer& cmd) {
    const auto& frame = inputs.world_lights;
    const u32 slot = inputs.current_buffer_index % 3;
    const u64 pixels = u64(render_width_) * render_height_;
    if (frame.table == handles::INVALID_RESOURCE || frame.slot != slot || pixels <= 1 ||
        pixels > ((128ull << 20) - screenAuditHeaderBytes) / 4) return handles::INVALID_RESOURCE;
    const u64 bytes = screenAuditHeaderBytes + pixels * 4;
    auto& buffer = screen_sun_audit_buffers_[slot];
    if (buffer == handles::INVALID_RESOURCE) {
        BufferDesc desc{};
        desc.name = "DeferredSunScreenAudit";
        desc.size = bytes;
        desc.type = BufferType::Structured;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage) | static_cast<u32>(BufferUsageFlags::TransferSrc);
        desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
        buffer = device_->CreateBuffer(desc);
    }
    if (buffer == handles::INVALID_RESOURCE || !ClearScreenBuffer(*device_, buffer, bytes)) return handles::INVALID_RESOURCE;
    const u32 header[]{0x31535357u, 1u, render_width_, render_height_, inputs.raster_frame, lumencompare::ordinal,
                       static_cast<u32>(frame.sun_cache_generation), screen_sun_bindings_[slot].generation};
    static_assert(sizeof(header) == screenAuditHeaderBytes);
    if (!device_->UpdateBufferData(buffer, header, sizeof(header))) return handles::INVALID_RESOURCE;
    cmd.MemoryBarrier(PipelineStage::Host, PipelineStage::FragmentShader, AccessFlag::HostWrite,
                      AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    return buffer;
}

void DeferredLightingModule::PrepareScreenSun(const DeferredLightingInputs& inputs, RHICommandBuffer& cmd) {
    const u32 slot = inputs.current_buffer_index % 3;
    const auto& frame = inputs.world_lights;
    screen_sun_bindings_[slot] = {};
    screen_sun_fast_used_[slot] = false;
    if (frame.table == handles::INVALID_RESOURCE || frame.slot != slot) {
        last_screen_sun_camera_valid_ = false;
        return;
    }

    // A successfully uploaded world table certifies this descriptor slot's previous
    // submission (host fence or synchronous Render). Other slots can still be in flight.
    const u32 slotBit = 1u << slot;
    for (auto& phase : screen_sun_phases_) phase.pending_slots &= ~slotBit;
    if (!frame.sun_cache_generation || !inputs.gpu_draw_pipeline) {
        last_screen_sun_camera_valid_ = false;
        return;
    }
    math::v2 jitter{};
    if (!inputs.gpu_draw_pipeline->GetLastRasterJitterNDC(inputs.raster_frame, jitter)) {
        last_screen_sun_camera_valid_ = false;
        return;
    }
    // The actual TAA offset is tracked per phase. A changed unjittered camera
    // cannot reuse the immediately preceding view, so keep moving draws off the table.
    const std::array<math::m4x4, 2> cameraMatrices{inputs.view_matrix, inputs.proj_matrix};
    const std::array<float, 3> cameraPosition{inputs.camera_position.x, inputs.camera_position.y, inputs.camera_position.z};
    const bool stationary = last_screen_sun_camera_valid_ &&
        std::memcmp(cameraMatrices.data(), last_screen_sun_camera_matrices_.data(), sizeof(cameraMatrices)) == 0 &&
        std::memcmp(cameraPosition.data(), last_screen_sun_camera_position_.data(), sizeof(cameraPosition)) == 0;
    last_screen_sun_camera_matrices_ = cameraMatrices;
    last_screen_sun_camera_position_ = cameraPosition;
    last_screen_sun_camera_valid_ = true;
    if (!stationary) return;
    const auto normal = inputs.gpu_draw_pipeline->GetGBufferNormal();
    const auto depth = inputs.gpu_draw_pipeline->GetGBufferDepthSampleable();
    u32 width{}, height{}, depthWidth{}, depthHeight{};
    if (device_->GetTextureFormat(normal) != DataFormat::BGRA8_UNorm ||
        device_->GetTextureFormat(depth) != DataFormat::D32_Float ||
        !device_->GetTextureSize(normal, width, height) || width != render_width_ || height != render_height_ ||
        !device_->GetTextureSize(depth, depthWidth, depthHeight) || depthWidth != width || depthHeight != height) return;
    const u64 pixels = u64(width) * height;
    if (pixels <= 1 || pixels > (128ull << 20) / 8) return;
    const u64 bytes = pixels * 8;

    const bool zeroJitter = jitter.x == 0.f && jitter.y == 0.f;
    const u32 phaseIndex = zeroJitter ? 0u : static_cast<u32>(inputs.raster_frame % screen_sun_phases_.size());
    auto& phase = screen_sun_phases_[phaseIndex];
    const ScreenSunKey key{{inputs.view_matrix, inputs.proj_matrix, inputs.shadow_matrix0, inputs.shadow_matrix1,
                            inputs.shadow_matrix2, inputs.shadow_matrix3},
                           {inputs.camera_position.x, inputs.camera_position.y, inputs.camera_position.z,
                            jitter.x, jitter.y, frame.sun_bias}, frame.sun_entity, frame.sun_cache_generation};
    if (phase.buffer == handles::INVALID_RESOURCE) {
        BufferDesc desc{};
        desc.name = "DeferredSunScreenPhase";
        desc.size = bytes;
        desc.type = BufferType::Structured;
        desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
        phase.buffer = device_->CreateBuffer(desc);
        if (phase.buffer == handles::INVALID_RESOURCE) return;
    }
    if (phase.generation == 0 || !phase.key.Matches(key)) {
        if (phase.generation == 0 || phase.generation == 127) {
            // Generation zero always misses. Never recycle a seven-bit tag until all
            // previous slot users retired and the entire allocation was cleared.
            if (phase.pending_slots != 0) return;
            phase.generation = 0;
            if (!ClearScreenBuffer(*device_, phase.buffer, bytes)) return;
        }
        phase.key = key;
        phase.populated = false;
        ++phase.generation;
    }
    const bool hasDebugEnv = std::getenv("PRIMAL_GBUFFER_ALBEDO_DEBUG") != nullptr ||
                             std::getenv("PRIMAL_SHADOW_VIS_DEBUG") != nullptr ||
                             std::getenv("PRIMAL_LIGHTING_DEBUG") != nullptr ||
                             std::getenv("PRIMAL_MATERIAL_ABLATION") != nullptr;
    if (screen_sun_fast_pipeline_ != handles::INVALID_PIPELINE &&
        screen_sun_miss_pipeline_ != handles::INVALID_PIPELINE &&
        !screen_sun_audit_ && frame.sun_only && phase.populated && !hasDebugEnv &&
        screen_sun_miss_buffers_[slot] != handles::INVALID_RESOURCE) {
        // {groupsX=0, groupsY=1, groupsZ=1, missCount=0, width, height, maxMisses, 0}
        const u32 missHeader[8]{0u, 1u, 1u, 0u, render_width_, render_height_, kMaxScreenSunMisses, 0u};
        if (device_->UpdateBufferData(screen_sun_miss_buffers_[slot], missHeader, sizeof(missHeader), 0)) {
            screen_sun_fast_used_[slot] = true;
        }
    }
    cmd.MemoryBarrier(PipelineStage::Host | PipelineStage::FragmentShader | PipelineStage::ComputeShader,
                      PipelineStage::FragmentShader,
                      AccessFlag::HostWrite | AccessFlag::ShaderWrite,
                      AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    screen_sun_bindings_[slot] = {phase.buffer, phase.generation, phaseIndex};
    phase.pending_slots |= slotBit;
}

ResourceHandle DeferredLightingModule::GetOutputTexture(u32 buffer_index) const {
    return (buffer_index < 3) ? output_textures_[buffer_index] : handles::INVALID_RESOURCE;
}

// R55：deferred 绘制独立 cmd 重放（R53b shadow_map_reborn 的 graphics
// 对照）——viewport/管线/描述符/Draw(3) 原样重放到调用方 cmd（render
// pass 包装由调用方负责）。RT0 状态由调用方的 loadOp Clear 进入。
void DeferredLightingModule::DebugStandaloneDraw(rhi::RHICommandBuffer* cmd,
                                                 u32 buffer_index) {
    if (!cmd || pipeline_ == handles::INVALID_PIPELINE
        || descriptor_sets_[buffer_index % 3] == handles::INVALID_DESCRIPTOR_SET)
        return;
    cmd->SetViewport({{0, 0}, {static_cast<float>(render_width_),
                                static_cast<float>(render_height_)}, 0, 1});
    cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
    cmd->BindGraphicsPipeline(di_slot_[buffer_index % 3]);
    const DescriptorSetHandle sets[] = { descriptor_sets_[buffer_index % 3] };
    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, sets, 0, nullptr);
    cmd->Draw(3, 0, 1, 0);
}

// R60：scene_cb shadowParams.z 直写（独立 cmd 重放的诊断档注入——每帧
// env 写路径之外的一性次设置）。
void DeferredLightingModule::DebugSetDiagnosticZ(u32 buffer_index, float z) {
    if (buffer_index >= 3) return;
    if (void* p = device_->MapBuffer(scene_cb_[buffer_index])) {
        static_cast<SceneData*>(p)->shadowParams.z = z;
        device_->UnmapBuffer(scene_cb_[buffer_index]);
    }
}

void DeferredLightingModule::SetIBLResources(rhi::ResourceHandle irradiance,
                                             rhi::ResourceHandle prefilter,
                                             rhi::ResourceHandle brdfLUT) {
    ibl_irradiance_ = irradiance;
    ibl_prefilter_ = prefilter;
    ibl_brdf_lut_ = brdfLUT;
}

ResourceHandle DeferredLightingModule::UpdateLightingBindings(const DeferredLightingInputs& inputs, u32 cbIdx,
                                                              ScreenSunBinding& screen,
                                                              ResourceHandle auditResource) {
    // Upload ViewData
    {
        math::m4x4 vp = inputs.proj_matrix * inputs.view_matrix;
        ViewData localView{};
        auto* vd = screen_sun_cache_ ? &localView : static_cast<ViewData*>(device_->MapBuffer(view_cb_[cbIdx]));
        if (vd) {
            vd->viewProjection = vp;
            vd->invViewProjection = Inverse(vp);
            // TEMP-DIAG: deferred 的 vp/invVP 真值
            if (std::getenv("PRIMAL_DUMP_MATRIX")) {
                std::fprintf(stderr, "[DEF_VP] %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f\n",
                             math::elem(vp, 0, 0), math::elem(vp, 0, 1), math::elem(vp, 0, 2), math::elem(vp, 0, 3),
                             math::elem(vp, 1, 0), math::elem(vp, 1, 1), math::elem(vp, 1, 2), math::elem(vp, 1, 3),
                             math::elem(vp, 2, 0), math::elem(vp, 2, 1), math::elem(vp, 2, 2), math::elem(vp, 2, 3),
                             math::elem(vp, 3, 0), math::elem(vp, 3, 1), math::elem(vp, 3, 2), math::elem(vp, 3, 3));
                const math::m4x4& iv = vd->invViewProjection;
                std::fprintf(stderr, "[DEF_INVP] %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f\n",
                             math::elem(iv, 0, 0), math::elem(iv, 0, 1), math::elem(iv, 0, 2), math::elem(iv, 0, 3),
                             math::elem(iv, 1, 0), math::elem(iv, 1, 1), math::elem(iv, 1, 2), math::elem(iv, 1, 3),
                             math::elem(iv, 2, 0), math::elem(iv, 2, 1), math::elem(iv, 2, 2), math::elem(iv, 2, 3),
                             math::elem(iv, 3, 0), math::elem(iv, 3, 1), math::elem(iv, 3, 2), math::elem(iv, 3, 3));
            }
            if (screen_sun_cache_) {
                if (!device_->UpdateBufferData(view_cb_[cbIdx], vd, sizeof(*vd))) { screen = {}; screen_sun_fast_used_[cbIdx] = false; }
            } else device_->UnmapBuffer(view_cb_[cbIdx]);
        }
    }

    // Upload SceneData
    {
        SceneData localScene{};
        auto* sd = screen_sun_cache_ ? &localScene : static_cast<SceneData*>(device_->MapBuffer(scene_cb_[cbIdx]));
        if (sd) {
            memset(sd, 0, sizeof(SceneData));
            sd->jitter = {0.f, 0.f};
            const bool rasterValid = world_lights_ && inputs.gpu_draw_pipeline &&
                inputs.gpu_draw_pipeline->GetLastRasterJitterNDC(inputs.raster_frame, sd->jitter);
            sd->_timePad = float(screen.generation);
            sd->lightPos = inputs.light_pos;
            sd->lightColor = inputs.light_color;
            sd->reflectionPlane = inputs.cascade_splits;
            // The Vulkan sampling variant uses this otherwise unused word for
            // independent draws per raster frame, without reuploading the grid.
            if (world_lights_ && device_->GetPlatform() == RHIPlatform::Vulkan)
                sd->reflectionPlane2.x = float(inputs.raster_frame & 0x00ffffffu);
            if (UseLightHistory()) {
                const bool valid = rasterValid && !inputs.camera_cut && di_last_epoch_ != 0 &&
                    di_last_epoch_ == inputs.di_light_epoch && di_last_frame_ + 1 == inputs.raster_frame;
                di_valid_for_draw_ = valid;
                sd->reflectionPlane2.y = valid ? 1.f : 0.f;
                sd->reflectionPlane2.z = di_audit_ ? 1.f : 0.f;
                const auto& points = inputs.world_lights.di_points;
                sd->reflectionPlane2.w = float(points.uniform_step);
                sd->reflectionPlane3 = {float(render_width_), float(render_height_),
                                        points.common_power, points.unshadowed ? 1.f : 0.f};
                // The fullscreen shader has no object transform. Its first
                // two model columns carry this frame's open visibility box.
                const auto& box = inputs.world_lights.di_empty_box;
                std::memcpy(&sd->model, &box, sizeof(box));
                sd->previousModel = di_last_vp_;
                sd->previousJitter = di_last_jitter_;
                di_last_vp_ = inputs.proj_matrix * inputs.view_matrix;
                di_last_jitter_ = sd->jitter;
                di_last_frame_ = inputs.raster_frame;
                di_last_epoch_ = rasterValid ? inputs.di_light_epoch : 0;
            }
            sd->viewPos = math::v4{inputs.camera_position.x, inputs.camera_position.y, inputs.camera_position.z, 1.0f};
            sd->shadowMatrix0 = inputs.shadow_matrix0;
            sd->shadowMatrix1 = inputs.shadow_matrix1;
            sd->shadowMatrix2 = inputs.shadow_matrix2;   // P4.2
            sd->shadowMatrix3 = inputs.shadow_matrix3;   // P4.2
            // PRIMAL_SHADOW_VIS_DEBUG=1: vis-only visualization (0.5).
            // PRIMAL_GBUFFER_ALBEDO_DEBUG=1: raw albedo (0.25).
            // Both keep the PCSS branch semantics; see the frag.
            const bool albedoDebug = std::getenv("PRIMAL_GBUFFER_ALBEDO_DEBUG") != nullptr;
            const bool visDebug = std::getenv("PRIMAL_SHADOW_VIS_DEBUG") != nullptr;
            static bool visDebugLogged = false;
            if ((visDebug || albedoDebug) && !visDebugLogged) {
                visDebugLogged = true;
                std::fprintf(stderr, "[VIS_DEBUG] shadowParams.x=%s active\n",
                             albedoDebug ? "0.25 (albedo)" : "0.5 (vis)");
            }
            float translucency = 0.0f;
            if (const char* tl = std::getenv("PRIMAL_TONE_TRANSLUCENCY"))
                translucency = static_cast<float>(std::atof(tl));
            sd->shadowParams = math::v4{
                albedoDebug ? 0.25f
                    : (visDebug ? 0.5f : (inputs.vsm_enabled ? 1.0f : 0.0f)),
                inputs.cascade_splits.x,
                0.0f, translucency};
            // The spare ambient field carries environment validity without
            // changing the shared SceneData layout. No IBL => no fallback energy.
            if (world_lights_) sd->ambientLight.x = float(inputs.world_lights.sky_display_mode);
            sd->ambientLight.w = (ibl_irradiance_ != handles::INVALID_RESOURCE && ibl_irradiance_ != 0 &&
                                  ibl_prefilter_ != handles::INVALID_RESOURCE && ibl_prefilter_ != 0 &&
                                  ibl_brdf_lut_ != handles::INVALID_RESOURCE && ibl_brdf_lut_ != 0) ? (inputs.measured_environment_visibility ? 2.0f : 1.0f) : 0.0f;
            // Raw Vulkan diagnostics keep the selected shadow method.
            // R48：放开 D3D12——deferred_out 恒零判别（shadow_vis 已
            // 复活而 deferred 未跟随，R27 因果断链）；z=4 输出 albedo
            // 采样、z=3 输出 shadowVisibility——采样链 vs vis 采样
            // 一轮拆分。仅诊断组 env 门控，canonical 组不受影响。
            if (const char* debug = std::getenv("PRIMAL_LIGHTING_DEBUG");
                debug && (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                          device_->GetPlatform() == rhi::RHIPlatform::D3D12 ||
                          device_->GetPlatform() == rhi::RHIPlatform::Metal)) {
                if (std::strcmp(debug, "normal") == 0) sd->shadowParams.z = 1.0f;
                if (std::strcmp(debug, "ndotl") == 0) sd->shadowParams.z = 2.0f;
                if (std::strcmp(debug, "shadow") == 0) sd->shadowParams.z = 3.0f;
                if (std::strcmp(debug, "albedo") == 0) sd->shadowParams.z = 4.0f;
                // R49：Load 对照档（texelFetch 无采样器，与 z=4/z=3 的
                // Sample 同纹理对照——采样器死 vs SRV 死一刀切）。
                if (std::strcmp(debug, "albedo_load") == 0) sd->shadowParams.z = 6.0f;
                if (std::strcmp(debug, "shadow_load") == 0) sd->shadowParams.z = 7.0f;
                // R50：零依赖档（z=8 常数 / z=9 屏幕梯度）——fragment
                // 是否产生过=(A) draw 层死 vs (B) SRV/采样器投递死。
                if (std::strcmp(debug, "const") == 0) sd->shadowParams.z = 8.0f;
                if (std::strcmp(debug, "gradient") == 0) sd->shadowParams.z = 9.0f;
                if (world_lights_ && std::strcmp(debug, "world_irradiance") == 0)
                    sd->shadowParams.z = 14.0f;
                if (world_lights_ && std::strcmp(debug, "world_emission") == 0) sd->shadowParams.z = 15.0f;
            }
            // sun-audit P2 材质消融（z+10 编码，与 PRIMAL_LIGHTING_DEBUG
            // 互斥，后写覆盖）：gray_albedo/flat_normal/fixed_roughness。
            static const float s_materialAblation = [] {
                const char* e = std::getenv("PRIMAL_MATERIAL_ABLATION");
                if (!e) return 0.0f;
                if (std::strcmp(e, "gray_albedo") == 0) return 11.0f;
                if (std::strcmp(e, "flat_normal") == 0) return 12.0f;
                if (std::strcmp(e, "fixed_roughness") == 0) return 13.0f;
                return 0.0f;
            }();
            if (s_materialAblation > 0.0f) sd->shadowParams.z = s_materialAblation;
            if (screen_sun_cache_) {
                if (!device_->UpdateBufferData(scene_cb_[cbIdx], sd, sizeof(*sd))) { screen = {}; screen_sun_fast_used_[cbIdx] = false; }
            } else device_->UnmapBuffer(scene_cb_[cbIdx]);
            // TEMP-DIAG: SceneData 上传字节真值（PRIMAL_DUMP_MATRIX=1）
            if (std::getenv("PRIMAL_DUMP_MATRIX")) {
                auto* chk = static_cast<const SceneData*>(0);
                (void)chk;
                const math::m4x4& mm = inputs.shadow_matrix0;
                std::fprintf(stderr, "[SCENE_MAT0] %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f\n",
                             math::elem(mm, 0, 0), math::elem(mm, 0, 1), math::elem(mm, 0, 2), math::elem(mm, 0, 3),
                             math::elem(mm, 1, 0), math::elem(mm, 1, 1), math::elem(mm, 1, 2), math::elem(mm, 1, 3),
                             math::elem(mm, 2, 0), math::elem(mm, 2, 1), math::elem(mm, 2, 2), math::elem(mm, 2, 3),
                             math::elem(mm, 3, 0), math::elem(mm, 3, 1), math::elem(mm, 3, 2), math::elem(mm, 3, 3));
                std::fprintf(stderr, "[SCENE_MISC] viewPos=(%.2f,%.2f,%.2f) shadowParams.x=%.1f\n",
                             inputs.camera_position.x, inputs.camera_position.y,
                             inputs.camera_position.z, inputs.vsm_enabled ? 1.0f : 0.0f);
            }
        }
    }

    // Bind resources
    auto depthSampleable = inputs.gpu_draw_pipeline->GetGBufferDepthSampleable();
    // T4.6.5 part 24.4 (B2 fix): use fallback_tex_ for invalid bindings
    // so descriptor has a valid imageView. SSAO/shadow_visibility may
    // be INVALID when those features aren't enabled.
    // 2026-09-22 加固：0 句柄同样视为无效（ShadowMapOutputs 曾以
    // 零初始化句柄上流，见 ShadowMapModule.h 同日修复注释）。
    auto validOrFallback = [](ResourceHandle h, ResourceHandle fb) {
        return (h != handles::INVALID_RESOURCE && h != rhi::ResourceHandle(0))
                   ? h : fb;
    };

    ResourceHandle albedoTex = validOrFallback(inputs.gpu_draw_pipeline->GetGBufferAlbedo(), fallback_tex_);
    ResourceHandle normalTex = validOrFallback(inputs.gpu_draw_pipeline->GetGBufferNormal(), fallback_tex_);
    ResourceHandle ormTex = validOrFallback(inputs.gpu_draw_pipeline->GetGBufferORM(), fallback_tex_);
    ResourceHandle depthTex = validOrFallback(depthSampleable, fallback_tex_);
    ResourceHandle shadowVisTex = validOrFallback(inputs.shadow_visibility_tex, fallback_tex_);
    // SSAO filter output — binding 7. When SSAO pass is absent, fall back
    // to white (1.0 = unoccluded) so ambient is unchanged.
    ResourceHandle ssaoTex = fallback_tex_;
    if (inputs.ssao_pass && inputs.ssao_pass->IsInitialized()) {
        ResourceHandle ft = inputs.ssao_pass->GetFilterTexture();
        if (ft != handles::INVALID_RESOURCE) ssaoTex = ft;
    }
    // R7-WIN(07752): IBL 不可用时 10/11 两枚 cube 槽必须绑 cube 视图
    // (占位 cube 创建失败时退回旧 2D 行为,不引入空 imageView)。
    // 12(brdfLUT 2D 槽)仍用 2D 白图。IBL 有效时三个槽都绑真资源,
    // Mac 正常路径不经过本 fallback。
    const ResourceHandle iblCubeFallback =
        (fallback_cube_tex_ != handles::INVALID_RESOURCE &&
         fallback_cube_tex_ != rhi::ResourceHandle(0))
            ? fallback_cube_tex_ : fallback_tex_;

    DescData params[] = {
        {0, DescriptorType::UniformBuffer, view_cb_[cbIdx]},
        {1, DescriptorType::UniformBuffer, scene_cb_[cbIdx]},
        {2, DescriptorType::SampledImage, albedoTex},
        {3, DescriptorType::SampledImage, normalTex},
        {4, DescriptorType::SampledImage, ormTex},
        {5, DescriptorType::SampledImage, depthTex},
        {6, DescriptorType::SampledImage, shadowVisTex},
        {7, DescriptorType::SampledImage, ssaoTex},
        {8, DescriptorType::Sampler, static_cast<ResourceHandle>(sampler_)},
        {9, DescriptorType::SampledImage, world_lights_ ? inputs.world_lights.surface_emission : fallback_tex_},
        // T4.6.5 part 37: IBL bindings 10/11/12. Fall back when IBL
        // isn't configured — 10/11 是 cube 槽,占位必须是 cube 视图
        // (R7-WIN 07752,旧 2D 白图 fallback 触发 viewType 验证错误);
        // 12 是 2D 槽,保持 1x1 白图(white = no ambient tint added)。
        {10, DescriptorType::SampledImage,
         inputs.world_lights.sky_samples ? inputs.world_lights.diffuse_sky : validOrFallback(ibl_irradiance_, iblCubeFallback)},
        {11, DescriptorType::SampledImage,
         validOrFallback(ibl_prefilter_, iblCubeFallback)},
        {12, DescriptorType::SampledImage,
         validOrFallback(ibl_brdf_lut_, fallback_tex_)},
        // VSM shadow moments (13/14). White fallback keeps Chebyshev
        // math valid (moments (1,1) → unoccluded) when VSM is off.
        {13, DescriptorType::SampledImage,
         validOrFallback(inputs.shadow_moments_tex[0], fallback_tex_)},
        {14, DescriptorType::SampledImage,
         validOrFallback(inputs.shadow_moments_tex[1], fallback_tex_)},
        {15, DescriptorType::SampledImage,
         validOrFallback(inputs.shadow_moments_tex[2], fallback_tex_)},
        {16, DescriptorType::SampledImage,
         validOrFallback(inputs.shadow_moments_tex[3], fallback_tex_)},
        {17, DescriptorType::SampledImage,
         validOrFallback(inputs.shadow_translucent_tex, fallback_tex_)},  // P4.1
        // sun-audit P2 第二步: 探针深度 SSBO + 参数（PRIMAL_PROBE_OCC
        // 变体访问；其余变体不访问——无效时 dummy + counts=0 早退）。
        {18, DescriptorType::StorageBuffer,
         inputs.probe_depth_buf != handles::INVALID_RESOURCE
             ? inputs.probe_depth_buf : probe_depth_dummy_},
        {19, DescriptorType::UniformBuffer, probe_param_cb_[cbIdx]},
    };
    UpdateDesc(device_, descriptor_sets_[cbIdx], params);
    if (world_lights_) {
        const auto& frame = inputs.world_lights;
        if (device_->GetPlatform() == RHIPlatform::Metal) {
            DescData world[10]{
                {2, DescriptorType::StorageBuffer, frame.table, 1, frame.TableBindingBytes()},
                {3, DescriptorType::StorageBuffer, frame.geometry[0], 1, frame.geometry_bytes[0]},
                {4, DescriptorType::StorageBuffer, frame.geometry[1], 1, frame.geometry_bytes[1]},
                {5, DescriptorType::StorageBuffer, frame.geometry[2], 1, frame.geometry_bytes[2]},
                {6, DescriptorType::StorageBuffer, frame.geometry[3], 1, frame.geometry_bytes[3]},
                {7, DescriptorType::StorageBuffer, frame.surface_table, 1, frame.surface_table_bytes},
                {8, DescriptorType::StorageBuffer, frame.surface_geometry, 1, frame.surface_geometry_bytes},
                {9, DescriptorType::StorageBuffer, frame.candidates, 1, frame.candidate_bytes},
                {12, DescriptorType::UniformBuffer, frame.metal_meta, 1, sizeof(WorldLightMetalMeta)},
                {18, DescriptorType::SampledImage, validOrFallback(frame.display_sky, iblCubeFallback)},
            };
            UpdateDesc(device_, descriptor_sets_[cbIdx], world);
            if (shadow_atlas_) {
                DescData atlas[7]{
                    {10, DescriptorType::StorageBuffer, frame.shadow_views, 1, frame.shadow_view_bytes},
                    {11, DescriptorType::StorageBuffer, frame.sun_info, 1, frame.sun_info_bytes},
                    {19, DescriptorType::SampledDepthImage, frame.shadow_atlas},
                    {20, DescriptorType::SampledImage, frame.sun_depth[0]},
                    {21, DescriptorType::SampledImage, frame.sun_depth[1]},
                    {22, DescriptorType::SampledImage, frame.sun_depth[2]},
                    {23, DescriptorType::SampledImage, frame.sun_depth[3]},
                };
                UpdateDesc(device_, descriptor_sets_[cbIdx], atlas);
            }
        } else {
            DescData world[11]{{20, DescriptorType::StorageBuffer, frame.table, 1, frame.TableBindingBytes()}};
            for (u32 i = 0; i < 4; ++i)
                world[1 + i] = {21 + i, DescriptorType::StorageBuffer, frame.geometry[i], 1, frame.geometry_bytes[i]};
            world[5] = {33,DescriptorType::StorageBuffer,frame.surface_table,1,frame.surface_table_bytes};
            world[6] = {34,DescriptorType::StorageBuffer,frame.surface_geometry,1,frame.surface_geometry_bytes};
            world[7] = {35,DescriptorType::SampledImage,validOrFallback(frame.display_sky,iblCubeFallback)};
            world[8] = {36,DescriptorType::StorageBuffer,frame.candidates,1,frame.candidate_bytes};
            u32 count = 9;
            if (UseLightHistory()) {
                const u32 write = inputs.raster_frame & 1u;
                world[count++] = {37, DescriptorType::StorageBuffer, di_history_[1 - write], 1, di_history_bytes_};
                world[count++] = {38, DescriptorType::StorageBuffer, di_history_[write], 1, di_history_bytes_};
            } else if (adaptive_shader_ != handles::INVALID_SHADER) {
                // Rebind only the acquired slot. The exact shader reads neither.
                world[count++] = {37, DescriptorType::StorageBuffer, probe_depth_dummy_, 1, 4};
                world[count++] = {38, DescriptorType::StorageBuffer, probe_depth_dummy_, 1, 4};
            }
            UpdateDesc(device_, descriptor_sets_[cbIdx], world, count);
            WorldLightAudit::BindUAV(device_, descriptor_sets_[cbIdx], frame, 0);
            if (shadow_atlas_) {
                DescData atlas[7]{{25, DescriptorType::StorageBuffer, frame.shadow_views, 1, frame.shadow_view_bytes},
                                 {26, DescriptorType::SampledImage, frame.shadow_atlas},
                                 {27, DescriptorType::StorageBuffer, frame.sun_info, 1, frame.sun_info_bytes}};
                for (u32 c=0; c<4; ++c) atlas[3+c] = {28+c, DescriptorType::SampledImage, frame.sun_depth[c]};
                UpdateDesc(device_, descriptor_sets_[cbIdx], atlas);
                if (screen_sun_cache_) {
                    const DescData cache{37, DescriptorType::StorageBuffer,
                        screen.generation ? screen.buffer : frame.table, 1,
                        screen.generation ? u64(render_width_) * render_height_ * 8 : 8};
                    UpdateDesc(device_, descriptor_sets_[cbIdx], {cache});
                }
                if (screen_sun_audit_) {
                    const bool active = auditResource != handles::INVALID_RESOURCE;
                    const DescData audit{38, DescriptorType::StorageBuffer, active ? auditResource : frame.table, 1,
                        active ? screenAuditHeaderBytes + u64(render_width_) * render_height_ * 4 : 4};
                    UpdateDesc(device_, descriptor_sets_[cbIdx], {audit});
                } else if (screen_sun_cache_) {
                    const ResourceHandle missBuf = screen_sun_miss_buffers_[cbIdx];
                    const bool hasMiss = missBuf != handles::INVALID_RESOURCE;
                    const DescData miss[3]{
                        {38, DescriptorType::StorageBuffer, hasMiss ? missBuf : frame.table, 1,
                         hasMiss ? (kScreenSunMissHeaderBytes + u64(kMaxScreenSunMisses) * sizeof(u32)) : 4},
                        {39, DescriptorType::StorageImage, output_textures_[cbIdx]},
                        {40, DescriptorType::StorageImage, environment_textures_[cbIdx] != handles::INVALID_RESOURCE
                             ? environment_textures_[cbIdx] : output_textures_[cbIdx]},
                    };
                    UpdateDesc(device_, descriptor_sets_[cbIdx], miss);
                }
            }
        }
        const auto& points = frame.di_points;
        const bool shadowed = points.common_power > 0.f && !points.unshadowed;
        const auto stable = di_stable_[shadowed ? 1 : 0];
        const bool reduced = points.reused_table && points.uniform_step && stable != handles::INVALID_PIPELINE;
        const bool specialized = shadowed && di_shadowed_pipeline_ != handles::INVALID_PIPELINE;
        di_slot_[cbIdx] = adaptive_active_ ? adaptive_pipeline_ :
                          reduced ? stable : specialized ? di_shadowed_pipeline_ : pipeline_;
        if (di_audit_ || (lumencompare::enabled && lumencompare::Selected("Deferred.WorldLights")))
            PRIMAL_LOG_STREAM(Info, "Render") << "[Deferred.WorldLights] slot=" << cbIdx
                << " table=" << frame.table << " bytes=" << frame.table_bytes
                << " set=" << descriptor_sets_[cbIdx]
                << " pipeline=" << di_slot_[cbIdx]
                << " shadowed_points=" << int(shadowed && (specialized || reduced))
                << " reduced_proposals=" << int(reduced)
                << " uniform_step=" << frame.di_points.uniform_step
                << " reused_table=" << int(frame.di_points.reused_table);

    }

    // 探针参数上传（origin/spacing/counts；句柄无效时 counts=0）
    if (probe_param_cb_[cbIdx] != handles::INVALID_RESOURCE) {
        struct ProbeParamsGPU {
            math::v4 origin_spacing;
            math::v4 counts;
        };
        static_assert(sizeof(ProbeParamsGPU) == 32, "ProbeParams must be 32B");
        const bool probeValid = inputs.probe_depth_buf != handles::INVALID_RESOURCE &&
                                inputs.probe_counts.w > 0.5f;
        const ProbeParamsGPU pp{
            inputs.probe_origin_spacing,
            probeValid ? inputs.probe_counts : math::v4{0.0f, 0.0f, 0.0f, 0.0f}};
        device_->UpdateBufferData(probe_param_cb_[cbIdx], &pp, sizeof(pp), 0);
    }

    // R25（deferred_out 全黑探针，D3D12+env 双门控默认关）：
    // PRIMAL_D3D12_DEFERRED_PROBE=1 时前 2 次执行打印绑定面与常量
    // 内容的运行时真值。r24b 六阶段 dump 中 G-buffer 有内容而
    // deferred_out 精确为 0，静态审计（PSO/根签名/槽位偏移/culling）
    // 全部自洽——该探针把"绑定句柄是否被 fallback 顶替""SceneData/
    // ViewData 是否真实写入"两条 CPU 可见链在下轮 CI 落到日志面。
    if (device_->GetPlatform() == RHIPlatform::D3D12) {
        static const bool s_defProbe = [] {
            const char* e = std::getenv("PRIMAL_D3D12_DEFERRED_PROBE");
            return e && e[0] == '1' && e[1] == '\0';
        }();
        static int s_defProbeCount = 0;
        if (s_defProbe && s_defProbeCount < 2) {
            ++s_defProbeCount;
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[D3D12_DEFERRED_PROBE] exec#" << (s_defProbeCount - 1)
                << " cbIdx=" << cbIdx
                << " pipeline=" << pipeline_
                << " set=" << descriptor_sets_[cbIdx]
                << " envTex=" << environment_textures_[cbIdx]
                << " binds: albedo=" << albedoTex
                << " normal=" << normalTex
                << " orm=" << ormTex
                << " depth=" << depthTex
                << "(sampleable=" << depthSampleable << ")"
                << " shadowVis=" << shadowVisTex
                << " ssao=" << ssaoTex
                << " fallbackTex=" << fallback_tex_
                << " iblIrr=" << ibl_irradiance_
                << " iblPre=" << ibl_prefilter_
                << " iblLut=" << ibl_brdf_lut_ << std::endl;
            // SceneData/ViewData 写后回读（UPLOAD 持久映射，CPU 侧真值）
            if (const auto* sd = static_cast<const SceneData*>(
                    device_->MapBuffer(scene_cb_[cbIdx]))) {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[D3D12_DEFERRED_PROBE] scene_cb: lightPos=("
                    << sd->lightPos.x << "," << sd->lightPos.y << "," << sd->lightPos.z
                    << ") lightColor=(" << sd->lightColor.x << "," << sd->lightColor.y
                    << "," << sd->lightColor.z << ") shadowParams=("
                    << sd->shadowParams.x << "," << sd->shadowParams.y << ","
                    << sd->shadowParams.z << "," << sd->shadowParams.w
                    << ") ambientW=" << sd->ambientLight.w
                    << " viewPos=(" << sd->viewPos.x << "," << sd->viewPos.y
                    << "," << sd->viewPos.z << ") shadowMat0_00="
                    << math::elem(sd->shadowMatrix0, 0, 0) << std::endl;
                device_->UnmapBuffer(scene_cb_[cbIdx]);
            }
            if (const auto* vd = static_cast<const ViewData*>(
                    device_->MapBuffer(view_cb_[cbIdx]))) {
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[D3D12_DEFERRED_PROBE] view_cb: vp00="
                    << math::elem(vd->viewProjection, 0, 0)
                    << " vp23=" << math::elem(vd->viewProjection, 2, 3)
                    << " invVP33=" << math::elem(vd->invViewProjection, 3, 3)
                    << std::endl;
                device_->UnmapBuffer(view_cb_[cbIdx]);
            }
        }
    }

    return ssaoTex;
}

DeferredLightingOutputs DeferredLightingModule::AddPasses(rendergraph::RenderGraph& graph,
                                                           const DeferredLightingInputs& inputs) {
    DeferredLightingOutputs outputs{};

    u32 cbIdx = inputs.current_buffer_index % 3;
    auto currentTex = output_textures_[cbIdx];
    if (pipeline_ == handles::INVALID_PIPELINE || currentTex == handles::INVALID_RESOURCE)
        return outputs;
    // R51：哨兵 Clear 判别（D3D12-only）——提升到 declare lambda 外
    // （该 lambda 不捕 this）。dump 出哨兵色 (0.25,0.5,0.75) = render pass
    // 层活（clear 落地）而 fragment 零；仍全零 = render pass 本身没发生。
    const bool clearSentinel =
        device_->GetPlatform() == RHIPlatform::D3D12 &&
        [] {
            const char* e = std::getenv("PRIMAL_D3D12_DEFERRED_CLEAR_SENTINEL");
            return e && e[0] == '1' && e[1] == '\0';
        }();

    // ImportTexture（非 ImportResource）：携带 desc、注册为 Texture 类型，
    // 下游按类型守卫解析 desc 才不会回退空 desc（同 FusionOutput 修复）。
    TextureDesc deferredOutDesc{};
    deferredOutDesc.size = {render_width_, render_height_, 1};
    deferredOutDesc.format = DataFormat::RGBA16_Float;
    deferredOutDesc.type = TextureType::Texture2D;
    deferredOutDesc.usage = TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource;
    if (screen_sun_cache_ && !screen_sun_audit_)
        deferredOutDesc.usage = deferredOutDesc.usage | TextureUsage::UnorderedAccess;
    deferredOutDesc.memoryUsage = GPUMemoryUsage::Static;
    auto deferredRG = graph.ImportTexture("DeferredOutput", currentTex, deferredOutDesc);
    outputs.deferred_output_rg = deferredRG;
    outputs.deferred_output_tex = currentTex;
    rendergraph::RGResourceHandle environmentRG{};
    if (environment_textures_[cbIdx] != handles::INVALID_RESOURCE) {
        environmentRG = graph.ImportTexture("EnvironmentSpecular", environment_textures_[cbIdx], deferredOutDesc);
        outputs.environment_specular_rg = environmentRG;
        outputs.environment_specular_tex = environment_textures_[cbIdx];
    }

    struct PassData {
        rendergraph::RGResourceHandle output;
        rendergraph::RGResourceHandle environment;
    };

    auto auditBuffer = screen_sun_audit_ && lumencompare::enabled && lumencompare::Selected(screenAuditPass)
        ? std::make_shared<ResourceHandle>(handles::INVALID_RESOURCE) : nullptr;
    const bool fastSplit = screen_sun_cache_ && !screen_sun_audit_ &&
                           screen_sun_fast_pipeline_ != handles::INVALID_PIPELINE &&
                           screen_sun_miss_pipeline_ != handles::INVALID_PIPELINE &&
                           screen_sun_miss_buffers_[cbIdx] != handles::INVALID_RESOURCE;
    if (UseLightHistory()) {
        // Same graphics queue. Make last frame's writes visible and finish
        // reading the buffer about to be reused before entering the render pass.
        struct PrepareDI {};
        graph.AddPass<PrepareDI>("PrepareDeferredLightHistory", rendergraph::RGPassType::Compute,
            rendergraph::RGPassCategory::Lighting,
            [](PrepareDI&, rendergraph::RenderGraphBuilder& builder) { builder.SideEffect(); },
            [](const PrepareDI&, rendergraph::RenderGraphContext& context) {
                context.cmdBuffer->MemoryBarrier(PipelineStage::FragmentShader, PipelineStage::FragmentShader,
                    AccessFlag::ShaderRead | AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            });
    }
    const bool auditLights = world_lights_ && WorldLightAudit::Capturing(device_);
    if (auditLights || inputs.world_lights.audit_uav != handles::INVALID_RESOURCE) {
        // Vulkan host -> fragment barriers must precede BeginRenderPass.
        struct PrepareAudit {};
        graph.AddPass<PrepareAudit>("PrepareWorldLightAudit", rendergraph::RGPassType::Compute,
            rendergraph::RGPassCategory::Lighting,
            [](PrepareAudit&, rendergraph::RenderGraphBuilder& builder) { builder.SideEffect(); },
            [frame = inputs.world_lights](const PrepareAudit&, rendergraph::RenderGraphContext& context) {
                WorldLightAudit::BeginWrites(context.cmdBuffer, frame);
                context.cmdBuffer->MemoryBarrier(PipelineStage::Host | PipelineStage::AllCommands,
                    PipelineStage::FragmentShader, AccessFlag::HostWrite | AccessFlag::MemoryWrite,
                    AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            });
    }
    if (screen_sun_cache_) {
        // Actual raster jitter is published during GBuffer execution. Record the
        // cross-draw buffer barrier here, outside the deferred render pass.
        struct CachePass {};
        graph.AddPass<CachePass>("PrepareDeferredSunScreen", rendergraph::RGPassType::Compute,
            rendergraph::RGPassCategory::Lighting,
            [normal = inputs.gbuffer_normal_rg](CachePass&, rendergraph::RenderGraphBuilder& builder) {
                builder.SideEffect();
                if (normal.IsValid()) builder.Read(normal, ResourceState::ShaderResource);
            },
            [this, inputs, cbIdx, auditBuffer, fastSplit](const CachePass&, rendergraph::RenderGraphContext& context) {
                PrepareScreenSun(inputs, *context.cmdBuffer);
                if (auditBuffer) *auditBuffer = PrepareScreenSunAudit(inputs, *context.cmdBuffer);
                if (fastSplit && !(world_lights_ && inputs.world_lights.table == handles::INVALID_RESOURCE)) {
                    ScreenSunBinding screen = screen_sun_bindings_[cbIdx];
                    last_bound_ssao_[cbIdx] = UpdateLightingBindings(inputs, cbIdx, screen, handles::INVALID_RESOURCE);
                }
            });
    }
    auto declareReads = [emissionRG = inputs.world_lights.surface_emission_rg,
                         sunRG = inputs.world_lights.sun_depth_rg,
                         atlasRG = inputs.world_lights.shadow_atlas_rg,
                         visRG = inputs.shadow_visibility_rg,
                         transRG = inputs.shadow_translucent_rg,
                         shadowMoments = inputs.shadow_moments_rg,
                         albedoRG = inputs.gbuffer_albedo_rg,
                         normalRG = inputs.gbuffer_normal_rg,
                         ormRG = inputs.gbuffer_orm_rg,
                         depthRG = inputs.gbuffer_depth_rg,
                         ssaoRG = inputs.ssao_rg](rendergraph::RenderGraphBuilder& builder) {
        if (emissionRG.IsValid()) builder.Read(emissionRG, ResourceState::ShaderResource);
        if (atlasRG.IsValid()) builder.Read(atlasRG, ResourceState::ShaderResource);
        for (auto rg : sunRG) if (rg.IsValid()) builder.Read(rg, ResourceState::ShaderResource);
        if (visRG.IsValid()) builder.Read(visRG, ResourceState::ShaderResource);
        if (transRG.IsValid()) builder.Read(transRG, ResourceState::ShaderResource);
        for (const auto moments : shadowMoments) {
            if (moments.IsValid()) builder.Read(moments, ResourceState::ShaderResource);
        }
        if (albedoRG.IsValid()) builder.Read(albedoRG, ResourceState::ShaderResource);
        if (normalRG.IsValid()) builder.Read(normalRG, ResourceState::ShaderResource);
        if (ormRG.IsValid()) builder.Read(ormRG, ResourceState::ShaderResource);
        if (depthRG.IsValid()) builder.Read(depthRG, ResourceState::ShaderResource);
        if (ssaoRG.IsValid()) builder.Read(ssaoRG, ResourceState::ShaderResource);
    };
    if (fastSplit) {
        graph.AddPass<PassData>("DeferredLighting.SunScreenFast",
            rendergraph::RGPassType::Graphics,
            rendergraph::RGPassCategory::Lighting,
            [deferredRG, environmentRG, clearSentinel, declareReads](PassData& data, rendergraph::RenderGraphBuilder& builder) {
                builder.SideEffect();
                data.output = builder.Write(deferredRG, ResourceState::RenderTarget);
                if (environmentRG.IsValid())
                    data.environment = builder.Write(environmentRG, ResourceState::RenderTarget);
                declareReads(builder);
                rendergraph::RGRenderPassDesc rpDesc;
                rpDesc.colors.push_back({
                    .texture = data.output,
                    .loadOp = clearSentinel ? LoadAction::Clear : LoadAction::DontCare,
                    .storeOp = StoreAction::Store,
                    .clearColor = { clearSentinel ? math::v4{0.25f, 0.5f, 0.75f, 1.0f} : math::v4{0, 0, 0, 1} }
                });
                if (environmentRG.IsValid())
                    rpDesc.colors.push_back({.texture = data.environment, .loadOp = LoadAction::DontCare,
                        .storeOp = StoreAction::Store, .clearColor = {math::v4{0, 0, 0, 0}}});
                builder.DeclareRenderPass(rpDesc);
            },
            [this, inputs, cbIdx](const PassData&, rendergraph::RenderGraphContext& context) {
                if (world_lights_ && inputs.world_lights.table == handles::INVALID_RESOURCE) return;
                auto cmd = context.cmdBuffer;
                cmd->SetViewport({{0, 0}, {static_cast<float>(render_width_), static_cast<float>(render_height_)}, 0, 1});
                cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
                const DescriptorSetHandle sets[] = { descriptor_sets_[cbIdx] };
                if (screen_sun_fast_used_[cbIdx]) {
                    cmd->BindGraphicsPipeline(screen_sun_fast_pipeline_);
                    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, sets, 0, nullptr);
                    cmd->Draw(3, 0, 1, 0);
                } else {
                    cmd->BindGraphicsPipeline(pipeline_);
                    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, sets, 0, nullptr);
                    cmd->Draw(3, 0, 1, 0);
                    if (screen_sun_cache_ && screen_sun_bindings_[cbIdx].generation != 0) {
                        const u32 phaseIdx = screen_sun_bindings_[cbIdx].phase_index;
                        if (phaseIdx < screen_sun_phases_.size()) {
                            screen_sun_phases_[phaseIdx].populated = true;
                        }
                    }
                }
            });
        graph.AddPass<PassData>("DeferredLighting",
            rendergraph::RGPassType::Compute,
            rendergraph::RGPassCategory::Lighting,
            [deferredRG, environmentRG, declareReads](PassData& data, rendergraph::RenderGraphBuilder& builder) {
                builder.SideEffect();
                data.output = builder.Write(deferredRG, ResourceState::UnorderedAccess);
                if (environmentRG.IsValid())
                    data.environment = builder.Write(environmentRG, ResourceState::UnorderedAccess);
                declareReads(builder);
            },
            [this, inputs, cbIdx](const PassData&, rendergraph::RenderGraphContext& context) {
                if (world_lights_ && inputs.world_lights.table == handles::INVALID_RESOURCE) return;
                const DescriptorSetHandle sets[] = { descriptor_sets_[cbIdx] };
                if (screen_sun_fast_used_[cbIdx]) {
                    auto cmd = context.cmdBuffer;
                    cmd->MemoryBarrier(
                        PipelineStage::FragmentShader,
                        PipelineStage::DrawIndirect | PipelineStage::ComputeShader,
                        AccessFlag::ShaderWrite,
                        AccessFlag::IndirectCommandRead | AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
                    cmd->BindComputePipeline(screen_sun_miss_pipeline_);
                    cmd->BindDescriptorSets(PipelineBindPoint::Compute, layout_, 0, 1, sets, 0, nullptr);
                    cmd->DispatchIndirect(screen_sun_miss_buffers_[cbIdx], 0);
                }
                if (auto* r = p0rg::Match(context.graph))
                    r->bindings.push_back({"deferred", r->pass, cbIdx, 7u, sets[0], last_bound_ssao_[cbIdx]});
            });
    } else {
        graph.AddPass<PassData>("DeferredLighting",
            rendergraph::RGPassType::Graphics,
            rendergraph::RGPassCategory::Lighting,
            [deferredRG, environmentRG, clearSentinel, declareReads](PassData& data, rendergraph::RenderGraphBuilder& builder) {
                builder.SideEffect();
                data.output = builder.Write(deferredRG, ResourceState::RenderTarget);
                if (environmentRG.IsValid())
                    data.environment = builder.Write(environmentRG, ResourceState::RenderTarget);
                declareReads(builder);

                rendergraph::RGRenderPassDesc rpDesc;
                rpDesc.colors.push_back({
                    .texture = data.output,
                    .loadOp = clearSentinel ? LoadAction::Clear : LoadAction::DontCare,
                    .storeOp = StoreAction::Store,
                    .clearColor = { clearSentinel ? math::v4{0.25f, 0.5f, 0.75f, 1.0f} : math::v4{0, 0, 0, 1} }
                });
                if (environmentRG.IsValid())
                    rpDesc.colors.push_back({.texture = data.environment, .loadOp = LoadAction::DontCare,
                        .storeOp = StoreAction::Store, .clearColor = {math::v4{0, 0, 0, 0}}});
                builder.DeclareRenderPass(rpDesc);
            },
            [this, inputs, cbIdx, auditBuffer](const PassData&, rendergraph::RenderGraphContext& context) {
                auto cmd = context.cmdBuffer;
                if (world_lights_ && inputs.world_lights.table == handles::INVALID_RESOURCE) return;
                ScreenSunBinding screen = screen_sun_cache_ ? screen_sun_bindings_[cbIdx] : ScreenSunBinding{};
                const ResourceHandle ssaoTex = UpdateLightingBindings(inputs, cbIdx, screen,
                                                                      auditBuffer ? *auditBuffer : handles::INVALID_RESOURCE);

                cmd->SetViewport({{0, 0}, {static_cast<float>(render_width_), static_cast<float>(render_height_)}, 0, 1});
                cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
                cmd->BindGraphicsPipeline(di_slot_[cbIdx]);
                const DescriptorSetHandle sets[] = { descriptor_sets_[cbIdx] };
                cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, sets, 0, nullptr);
                cmd->Draw(3, 0, 1, 0);
                if (auto* r = p0rg::Match(context.graph))
                    r->bindings.push_back({"deferred", r->pass, cbIdx, 7u, sets[0], ssaoTex});
            });
    }
    if (auditLights) {
        struct ReadAudit {};
        graph.AddPass<ReadAudit>(WorldLightAudit::Pass, rendergraph::RGPassType::Copy, rendergraph::RGPassCategory::Copy,
            [deferredRG](ReadAudit&, rendergraph::RenderGraphBuilder& builder) {
                builder.SideEffect();
                builder.Read(deferredRG, ResourceState::ShaderResource);
            },
            [this, frame = inputs.world_lights](const ReadAudit&, rendergraph::RenderGraphContext& context) {
                WorldLightAudit::Capture(device_, context.cmdBuffer, frame, 0);
            });
    }
    if (auditBuffer) {
        struct ReadSunAudit {};
        graph.AddPass<ReadSunAudit>(screenAuditPass, rendergraph::RGPassType::Copy, rendergraph::RGPassCategory::Copy,
            [](ReadSunAudit&, rendergraph::RenderGraphBuilder& builder) { builder.SideEffect(); },
            [this, auditBuffer](const ReadSunAudit&, rendergraph::RenderGraphContext& context) {
                const u64 bytes = screenAuditHeaderBytes + u64(render_width_) * render_height_ * 4;
                // BufferSlice records the shader-write -> transfer-read and transfer-write
                // -> host-read barriers. Drain waits for the actual graphics queue fence.
                lumencompare::BufferSlice(device_, context.cmdBuffer, screenAuditPass, "SunVisibility", *auditBuffer, 0, bytes);
            });
    }

    return outputs;
}

} // namespace primal::graphics
