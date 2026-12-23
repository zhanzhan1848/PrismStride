#include "WorldBounceReference.h"
#include "WorldLightAudit.h"
#include "FusionCompositeModule.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/Utils/ComputeViewAccess.h"
#include "Engine/Common/CoreLogStream.h"
#include <algorithm>
#include <array>
#include <charconv>
#include <cstring>

namespace primal::graphics {
using namespace rhi;
using namespace rendergraph;
namespace {
constexpr DescriptorType types[]{
    DescriptorType::SampledDepthImage, DescriptorType::SampledImage, DescriptorType::SampledImage,
    DescriptorType::SampledImage, DescriptorType::SampledImage, DescriptorType::StorageImage,
    DescriptorType::UniformBuffer, DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
    DescriptorType::StorageBuffer, DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
    DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
    DescriptorType::SampledImage, DescriptorType::Sampler, DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
    DescriptorType::StorageBuffer, DescriptorType::StorageBuffer, DescriptorType::StorageBuffer, DescriptorType::StorageBuffer
};
struct alignas(16) BounceView {
    math::m4x4 inverse_view_projection;
    math::v4 jitter;
    u32 counts[4];
    math::m4x4 forward[16];
    math::v4 poses[16];
    WorldLightEmptyBox point_box;
    u32 rc[4];       // stage, slot capacity, sequence, update budget
    u32 revision[4]; // generation, previous bank valid, reserved
};
static_assert(offsetof(BounceView, rc) == 1408 && sizeof(BounceView) == 1440);

u32 CacheOption(const char* name, u32 fallback) {
    const char* value = std::getenv(name);
    if (!value) return fallback;
    u32 n{};
    const char* end = value + std::strlen(value);
    const auto result = std::from_chars(value, end, n);
    return result.ec == std::errc{} && result.ptr == end ? n : 0;
}
}

WorldBounceReference::Order WorldBounceReference::RequestedOrder() {
    const char* depth = std::getenv("PRIMAL_WORLD_BOUNCE_DEPTH");
    if (depth && !std::strcmp(depth, "2")) return Order::Combined;
    if (depth && !std::strcmp(depth, "second")) return Order::Second;
    if (depth && !std::strcmp(depth, "third") && CacheRequested()) return Order::Third;
    return Order::One;
}

bool WorldBounceReference::CacheRequested() {
    return CacheOption("PRIMAL_WORLD_BOUNCE_CACHE", 0) == 1;
}

u64 WorldBounceReference::WorkBytes() const {
    const u64 tiles = u64(output_desc_.size.x) * output_desc_.size.y;
    if (!capacity_) return tiles * sizeof(u32) * (audit_rays_ ? 3u : 1u);
    // Masks and rays, counters, 64 requests/tile, two slot banks, compact update list.
    return (3 * tiles + 16 + 64 * tiles * 16 + 2 * capacity_ * 16 + tiles) * sizeof(u32);
}

void WorldBounceReference::Invalidate() {
    for (auto& phase : phases_) phase.valid = false;
    ++generation_;
    published_ = pending_ = false;
}

void WorldBounceReference::ResolveRecording(bool completed) {
    if (!pending_) return;
    // The consumer also wrote receiver history. Discard it on an uncertain receipt.
    if (!completed) { Invalidate(); return; }
    published_ = true;
    pending_ = false;
    ++sequence_;
}

bool WorldBounceReference::Initialize(RHIDeviceBase& device, ShaderHandle shader, u32 width, u32 height, u32 samples,
                                      u32 spacing, ShaderHandle reconstructShader, Order order, bool synchronousOwner) {
    if (shader == handles::INVALID_SHADER) {
        if (reconstructShader != handles::INVALID_SHADER) device.DestroyShader(reconstructShader);
        return false;
    }
    device_ = &device;
    shader_ = shader;
    reconstruct_shader_ = reconstructShader;
    samples_ = samples;
    const char* reuse = std::getenv("PRIMAL_WORLD_BOUNCE_REUSE");
    if (!reuse) reuse = std::getenv("PRIMAL_VK_WORLD_BOUNCE_REUSE");
    reuse_ = samples != 2048 && reuse && std::strcmp(reuse,"1") == 0;
    fine_field_ = reuse_ && spacing > 16;
    const char* audit = std::getenv("PRIMAL_WORLD_BOUNCE_AUDIT");
    audit_rays_ = audit && std::strcmp(audit, "1") == 0;
    output_desc_.size = {(width+spacing-1)/spacing,(height+spacing-1)/spacing,1};
    capacity_ = updates_ = generation_ = 0;
    sequence_ = 1;
    if (order != Order::One && CacheRequested()) {
        const u32 tiles = output_desc_.size.x * output_desc_.size.y;
        const u32 capacity = CacheOption("PRIMAL_WORLD_BOUNCE_CAPACITY", 8192);
        const u32 updates = CacheOption("PRIMAL_WORLD_BOUNCE_UPDATES", std::min(128u, tiles));
        if (synchronousOwner && fine_field_ && samples == 256 && spacing == 64 && tiles <= 510 &&
            capacity && capacity <= 8192 && !(capacity & (capacity - 1)) && updates && updates <= tiles) {
            capacity_ = capacity;
            updates_ = updates;
        } else {
            order = Order::One;
            PRIMAL_LOG_STREAM(Warn,"Render") << "[WorldBounceReference] unsupported cache configuration, using one bounce";
        }
    }
    // Histories never cross orders. Bits 11 and 12 select extension and
    // tail-only output respectively, leaving receiver phase flags untouched.
    depth_flags_ = order == Order::Combined ? 0x800u : order == Order::Second ? 0x1800u :
                   order == Order::Third ? 0x2000u : 0u;
    Invalidate();
    const bool isMetal = device.GetPlatform() == RHIPlatform::Metal;
    if (isMetal) {
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute, nullptr},
            {1, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
            {2, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
            {3, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
            {4, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
            {5, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr},
            {6, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
            {0, DescriptorType::Sampler, 1, ShaderStage::Compute, nullptr},
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {4, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {5, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {6, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {7, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {8, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {9, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {10, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {11, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {12, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {13, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {14, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
        };
        for (auto& b : bindings) {
            if (b.descriptorType == DescriptorType::StorageBuffer && b.binding != 10 && b.binding != 11)
                b.readonly = b.binding != 12 || !WorldLightAudit::Enabled(&device);
        }
        set_layout_ = device.CreateDescriptorSetLayout({u32(std::size(bindings)), bindings});
    } else {
        DescriptorSetLayoutBinding bindings[std::size(types) + 1]{};
        for (u32 i=0; i<std::size(types); ++i) {
            bindings[i] = {i,types[i],1,ShaderStage::Compute,nullptr};
            bindings[i].readonly = types[i] == DescriptorType::StorageBuffer && (i < 18 || i >= 20);
        }
        utils::ExactComputeReads(device.GetPlatform(), bindings, u32(std::size(types)),
                                 {0, 1, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 20, 21});
        u32 count = u32(std::size(types));
        if (WorldLightAudit::SeparateUAV(&device))
            bindings[count++] = {WorldLightAudit::AuditUAV, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
        set_layout_ = device.CreateDescriptorSetLayout({count, bindings});
    }
    if (set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        PipelineLayoutDesc layout{1, &set_layout_};
        const PushConstantRange row{ShaderStage::Compute, 0, sizeof(u32)};
        if (device.GetPlatform() == RHIPlatform::D3D12) {
            layout.pushConstantRangeCount = 1;
            layout.pushConstantRanges = &row;
        }
        layout_ = device.CreatePipelineLayout(layout);
    }
    if (layout_ != handles::INVALID_PIPELINE_LAYOUT) {
        ComputePipelineDesc desc{};
        desc.computeShader = shader;
        desc.layout = layout_;
        desc.threadGroupSize = {64,1,1};
        pipeline_ = device.CreateComputePipeline(desc);
    }
    if (!IsEnabled()) {Shutdown(device); return false;}
    output_desc_.type = TextureType::Texture2D;
    output_desc_.format = DataFormat::RGBA16_Float;
    output_desc_.usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess | TextureUsage::CopySource;
    output_desc_.name = "WorldBounceIrradiance";
    if (spacing > 16) {
        DescriptorSetLayoutBinding reconstructBindings[]{
            {0,DescriptorType::SampledDepthImage,1,ShaderStage::Compute,nullptr},
            {1,DescriptorType::SampledImage,1,ShaderStage::Compute,nullptr},
            {2,DescriptorType::SampledImage,1,ShaderStage::Compute,nullptr},
            {3,DescriptorType::StorageImage,1,ShaderStage::Compute,nullptr},
            {4,DescriptorType::UniformBuffer,1,ShaderStage::Compute,nullptr},
            {5,DescriptorType::StorageBuffer,1,ShaderStage::Compute,nullptr}
        };
        reconstructBindings[5].readonly = true;
        utils::ExactComputeReads(device.GetPlatform(), reconstructBindings, 6, {0, 1});
        reconstruct_set_layout_ = device.CreateDescriptorSetLayout({6,reconstructBindings});
        reconstruct_layout_ = device.CreatePipelineLayout({1,&reconstruct_set_layout_});
        ComputePipelineDesc desc{};
        desc.computeShader = reconstruct_shader_;
        desc.layout = reconstruct_layout_;
        desc.threadGroupSize = {8,8,1};
        if (reconstruct_shader_ != handles::INVALID_SHADER && reconstruct_layout_ != handles::INVALID_PIPELINE_LAYOUT)
            reconstruct_pipeline_ = device.CreateComputePipeline(desc);
        if (reconstruct_pipeline_ == handles::INVALID_PIPELINE) {Shutdown(device); return false;}
        reconstruct_desc_ = output_desc_;
        reconstruct_desc_.size = {(width+3)/4,(height+3)/4,1};
        reconstruct_desc_.name = "WorldBounceReconstructed";
    }
    BufferDesc uniform{};
    uniform.type = BufferType::Constant;
    uniform.size = sizeof(BounceView);
    uniform.usage = uniform.memoryUsage = GPUMemoryUsage::Dynamic;
    uniform.bindFlags = u32(BufferUsageFlags::Uniform);
    BufferDesc history{};
    history.type = BufferType::Structured;
    history.name = "WorldBounceReceiverHistory";
    // One exact GBuffer/world receiver record and one RGBA16F irradiance per receiver and Halton phase.
    history.size = reuse_ ? u64(output_desc_.size.x) * output_desc_.size.y * (fine_field_ ? 64u : 1u) * 16u * 32u : 32u;
    history.usage = history.memoryUsage = GPUMemoryUsage::Static;
    history.bindFlags = u32(BufferUsageFlags::Storage);
    cache_buffer_ = device.CreateBuffer(history);
    if (cache_buffer_ == handles::INVALID_RESOURCE) {Shutdown(device); return false;}
    auto work = history;
    work.name = "WorldBounceWork";
    work.size = WorkBytes();
    work.bindFlags = u32(BufferUsageFlags::Storage | BufferUsageFlags::TransferSrc);
    if (capacity_) {
        radiance_work_ = device.CreateBuffer(work);
        bool ready = radiance_work_ != handles::INVALID_RESOURCE;
        for (auto& stage : cache_stages_) {
            if (!ready) break;
            stage.uniform = device.CreateBuffer(uniform);
            stage.set = device.CreateDescriptorSet({set_layout_});
            ready = stage.uniform != handles::INVALID_RESOURCE && stage.set != handles::INVALID_DESCRIPTOR_SET;
        }
        if (!ready) {
            ReleaseRadianceCache(device);
            capacity_ = updates_ = depth_flags_ = 0;
            order = Order::One;
            work.size = WorkBytes();
            PRIMAL_LOG_STREAM(Warn,"Render") << "[WorldBounceReference] cache allocation failed, using one bounce";
        }
    }
    for (auto& slot : slots_) {
        if (spacing > 16) {
            slot.reconstructed = device.CreateTexture(reconstruct_desc_);
            slot.reconstruct_set = device.CreateDescriptorSet({reconstruct_set_layout_});
            if (slot.reconstructed == handles::INVALID_RESOURCE || slot.reconstruct_set == handles::INVALID_DESCRIPTOR_SET) {
                Shutdown(device); return false;
            }
        }
        if (!capacity_) slot.work = device.CreateBuffer(work);
        slot.set = device.CreateDescriptorSet({set_layout_});
        slot.texture = device.CreateTexture(output_desc_);
        slot.uniform = device.CreateBuffer(uniform);
        if (slot.set == handles::INVALID_DESCRIPTOR_SET || slot.texture == handles::INVALID_RESOURCE ||
            slot.uniform == handles::INVALID_RESOURCE || (!capacity_ && slot.work == handles::INVALID_RESOURCE)) {
            Shutdown(device); return false;
        }
    }
    PRIMAL_LOG_STREAM(Info,"Render") << "[WorldBounceReference] grid=" << output_desc_.size.x << "x"
        << output_desc_.size.y << " cosine_samples=" << samples_ << " material=owner_card direct=world_snapshot"
        << " order=" << (order == Order::One ? "one" : order == Order::Combined ? "one+two" :
                         order == Order::Third ? "three" : "two")
        << " cache_capacity=" << capacity_ << " cache_updates=" << updates_ << " work_bytes=" << work.size;
    return true;
}

void WorldBounceReference::ReleaseRadianceCache(RHIDeviceBase& device) {
    for (auto& stage : cache_stages_) {
        if (stage.set != handles::INVALID_DESCRIPTOR_SET) device.DestroyDescriptorSet(stage.set);
        if (stage.uniform != handles::INVALID_RESOURCE) device.DestroyBuffer(stage.uniform);
        stage = {};
    }
    if (radiance_work_ != handles::INVALID_RESOURCE) device.DestroyBuffer(radiance_work_);
    radiance_work_ = handles::INVALID_RESOURCE;
}

void WorldBounceReference::Shutdown(RHIDeviceBase& device) {
    ReleaseRadianceCache(device);
    if (cache_buffer_ != handles::INVALID_RESOURCE) device.DestroyBuffer(cache_buffer_);
    cache_buffer_ = handles::INVALID_RESOURCE;
    for (auto& slot : slots_) {
        if (slot.reconstruct_set != handles::INVALID_DESCRIPTOR_SET) device.DestroyDescriptorSet(slot.reconstruct_set);
        if (slot.reconstructed != handles::INVALID_RESOURCE) device.DestroyTexture(slot.reconstructed);
        if (slot.set != handles::INVALID_DESCRIPTOR_SET) device.DestroyDescriptorSet(slot.set);
        if (slot.texture != handles::INVALID_RESOURCE) device.DestroyTexture(slot.texture);
        if (slot.uniform != handles::INVALID_RESOURCE) device.DestroyBuffer(slot.uniform);
        if (slot.work != handles::INVALID_RESOURCE) device.DestroyBuffer(slot.work);
        slot = {};
    }
    if (reconstruct_pipeline_ != handles::INVALID_PIPELINE) device.DestroyPipeline(reconstruct_pipeline_);
    if (reconstruct_layout_ != handles::INVALID_PIPELINE_LAYOUT) device.DestroyPipelineLayout(reconstruct_layout_);
    if (reconstruct_set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device.DestroyDescriptorSetLayout(reconstruct_set_layout_);
    if (reconstruct_shader_ != handles::INVALID_SHADER) device.DestroyShader(reconstruct_shader_);
    reconstruct_pipeline_ = handles::INVALID_PIPELINE;
    reconstruct_layout_ = handles::INVALID_PIPELINE_LAYOUT;
    reconstruct_set_layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    reconstruct_shader_ = handles::INVALID_SHADER;
    if (pipeline_ != handles::INVALID_PIPELINE) device.DestroyPipeline(pipeline_);
    if (layout_ != handles::INVALID_PIPELINE_LAYOUT) device.DestroyPipelineLayout(layout_);
    if (set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device.DestroyDescriptorSetLayout(set_layout_);
    if (shader_ != handles::INVALID_SHADER) device.DestroyShader(shader_);
    pipeline_ = handles::INVALID_PIPELINE;
    layout_ = handles::INVALID_PIPELINE_LAYOUT;
    set_layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    shader_ = handles::INVALID_SHADER;
    device_ = nullptr;
}

void WorldBounceReference::AddPass(RenderGraph& graph, FusionInputs& fusion,
        const WorldLightBinding& lights, const lumen::SurfaceCacheView& cache,
        ResourceHandle normalAtlas, ResourceHandle depth, ResourceHandle normal, RGResourceHandle depthRG,
        RGResourceHandle normalRG, RGResourceHandle cacheRG, const std::function<bool(math::v2&)>& jitterProvider) {
    if (!IsEnabled() || fusion.environment_only) return;
    // The fixed-depth reference replaces all approximate diffuse
    // contributions, preserving irradiance units without double counting.
    fusion.ssgi_rg = {}; fusion.ssgi_tex = fusion.black_texture;
    fusion.spgi_rg = {}; fusion.spgi_tex = fusion.black_texture; fusion.spgi_pass = nullptr;
    fusion.ddgi_rg = {}; fusion.ddgi_tex = fusion.black_texture;
    fusion.pixel_gi_spgi_only = false;
    if (!cacheRG.IsValid() || lights.table == handles::INVALID_RESOURCE ||
        !cache.card_count || !cache.lookup_count || !depthRG.IsValid() || !normalRG.IsValid()) return;
    Slot slot = slots_[lights.slot];
    if (capacity_) slot.work = radiance_work_;
    const ResourceHandle images[]{depth,normal,cache.depth_atlas,cache.albedo_atlas,normalAtlas,slot.texture};
    const ResourceHandle buffers[]{slot.uniform,cache.card_data,cache.card_lookup,lights.table,
        lights.geometry[0],lights.geometry[1],lights.geometry[2],lights.geometry[3]};
    for (auto image : images) if (image == handles::INVALID_RESOURCE) return;
    for (auto buffer : buffers) if (buffer == handles::INVALID_RESOURCE) return;
    DescriptorBufferInfo surface[2]{{lights.surface_table,0,lights.surface_table_bytes},
                                    {lights.surface_geometry,0,lights.surface_geometry_bytes}};
    const u64 sizes[]{sizeof(BounceView),u64(cache.card_count)*64,u64(cache.lookup_count)*48,lights.TableBindingBytes(),
        lights.geometry_bytes[0],lights.geometry_bytes[1],lights.geometry_bytes[2],lights.geometry_bytes[3]};
    const u64 cacheBytes = reuse_ ? u64(output_desc_.size.x) * output_desc_.size.y * (fine_field_ ? 64u : 1u) * 16u * 32u : 32u;
    DescriptorBufferInfo sun{lights.sun_info,0,lights.sun_info_bytes};
    DescriptorBufferInfo candidates{lights.candidates,0,lights.candidate_bytes};
    DescriptorBufferInfo history{cache_buffer_,0,cacheBytes};
    DescriptorBufferInfo work{slot.work,0,WorkBytes()};
    DescriptorImageInfo ii[std::size(images)]{};
    DescriptorImageInfo skyImage{}, skySampler{};
    skyImage.imageView = lights.diffuse_sky;
    skyImage.imageLayout = ResourceState::ShaderResource;
    skySampler.sampler = lights.sky_sampler;
    DescriptorBufferInfo bi[std::size(buffers)]{};
    for (u32 b = 0; b < std::size(buffers); ++b) bi[b] = {buffers[b], 0, sizes[b]};
    for (u32 i = 0; i < std::size(images); ++i) {
        ii[i].imageView = images[i];
        ii[i].imageLayout = (i == 5) ? ResourceState::UnorderedAccess : ResourceState::ShaderResource;
    }
    const bool metal = device_->GetPlatform() == RHIPlatform::Metal;
    auto updateSets = [&](auto& writes) {
        auto bind = [&](DescriptorSetHandle set, ResourceHandle uniform) {
            bi[0] = {uniform, 0, sizeof(BounceView)};
            for (auto& write : writes) write.dstSet = set;
            device_->UpdateDescriptorSets(u32(std::size(writes)), writes);
            if (!metal) WorldLightAudit::BindUAV(device_, set, lights, 2);
        };
        if (capacity_) for (const auto& stage : cache_stages_) bind(stage.set, stage.uniform);
        bind(slot.set, slot.uniform); // Reconstruct shares the consumer view in bi[0].
    };
    if (metal) {
        DescriptorBufferInfo metaInfo{lights.metal_meta, 0, sizeof(WorldLightMetalMeta)};
        WriteDescriptorSet mwrites[23]{};
        auto setImg = [&](u32 idx, u32 binding, DescriptorType type, const DescriptorImageInfo* info) {
            mwrites[idx] = {slot.set, binding, 0, 1, type, info, nullptr};
        };
        auto setBuf = [&](u32 idx, u32 binding, DescriptorType type, const DescriptorBufferInfo* info) {
            mwrites[idx] = {slot.set, binding, 0, 1, type, nullptr, info};
        };
        setImg(0, 0, DescriptorType::SampledDepthImage, &ii[0]);
        setImg(1, 1, DescriptorType::SampledImage, &ii[1]);
        setImg(2, 2, DescriptorType::SampledImage, &ii[2]);
        setImg(3, 3, DescriptorType::SampledImage, &ii[3]);
        setImg(4, 4, DescriptorType::SampledImage, &ii[4]);
        setImg(5, 5, DescriptorType::StorageImage, &ii[5]);
        setImg(6, 6, DescriptorType::SampledImage, &skyImage);
        setImg(7, 0, DescriptorType::Sampler, &skySampler);
        setBuf(8, 0, DescriptorType::UniformBuffer, &bi[0]);
        for (u32 b = 1; b < std::size(buffers); ++b)
            setBuf(8 + b, b, DescriptorType::StorageBuffer, &bi[b]);
        setBuf(16, 8, DescriptorType::StorageBuffer, &surface[0]);
        setBuf(17, 9, DescriptorType::StorageBuffer, &surface[1]);
        setBuf(18, 10, DescriptorType::StorageBuffer, &history);
        setBuf(19, 11, DescriptorType::StorageBuffer, &work);
        setBuf(20, 12, DescriptorType::StorageBuffer, &candidates);
        setBuf(21, 13, DescriptorType::StorageBuffer, &sun);
        setBuf(22, 14, DescriptorType::UniformBuffer, &metaInfo);
        updateSets(mwrites);
    } else {
        WriteDescriptorSet writes[std::size(types)]{};
        for (u32 i=0; i<std::size(writes); ++i) {
            writes[i].dstSet = slot.set; writes[i].dstBinding = i; writes[i].descriptorCount = 1;
            writes[i].descriptorType = types[i];
            if (i < std::size(images)) {
                writes[i].imageInfo = &ii[i];
            } else if (i == 20) {
                writes[i].bufferInfo = &candidates;
            } else if (i == 21) {
                writes[i].bufferInfo = &sun;
            } else if (i == 19) {
                writes[i].bufferInfo = &work;
            } else if (i == 18) {
                writes[i].bufferInfo = &history;
            } else if (i >= 16) {
                writes[i].bufferInfo = &surface[i-16];
            } else if (i >= std::size(images) + std::size(buffers)) {
                writes[i].imageInfo = i == 14 ? &skyImage : &skySampler;
            } else {
                const auto b = i-std::size(images);
                writes[i].bufferInfo = &bi[b];
            }
        }
        updateSets(writes);
    }
    const auto out = graph.ImportTexture(output_desc_.name,slot.texture,output_desc_);
    const auto albedoRG = graph.ImportResource("SC_SurfaceValidity",cache.albedo_atlas);
    const auto sourceDepth = graph.ImportResource("WorldBounceCardDepth",cache.depth_atlas);
    const auto sourceNormal = graph.ImportResource("WorldBounceCardNormal",normalAtlas);
    struct Pass {};
    graph.AddPass<Pass>("WorldBounceReference",RGPassType::Compute,RGPassCategory::Lighting,
        [=](Pass&, RenderGraphBuilder& builder) {
            for (auto input : {depthRG,normalRG,cacheRG,albedoRG,sourceDepth,sourceNormal})
                builder.Read(input,ResourceState::ShaderResource);
            builder.Write(out,ResourceState::UnorderedAccess);
        },
        [this,slot,inv=fusion.inv_view_projection,frame=fusion.frame_index,cache,lights,jitterProvider](const Pass&,RenderGraphContext& ctx) {
            math::v2 jitter{};
            const bool valid = jitterProvider(jitter);
            BounceView view{inv,{jitter.x,jitter.y,0,0},{cache.card_count,cache.lookup_count,valid ? samples_ : 0u,0}};
            view.point_box = lights.di_empty_box;
            // Independent receiver observers can restrict extra integration to the
            // exact requested capture ordinals. Production consumes jitter.xy only.
            if (lumencompare::ordinal) view.jitter.z = lumencompare::enabled ? float(lumencompare::ordinal) : -1.f;
            const bool trusted = reuse_ && valid && lights.scene_epoch && cache.material_capture_revision &&
                lights.immutable_material != handles::INVALID_RESOURCE;
            const bool useCache = capacity_ && trusted && *cache.material_capture_revision &&
                lights.diffuse_sky != handles::INVALID_RESOURCE;
            if (useCache) {
                const CacheRevision revision{lights.scene_epoch, *cache.material_capture_revision,
                                             lights.immutable_material, lights.diffuse_sky};
                if (published_ && revision != revision_) Invalidate();
                revision_ = revision;
                view.rc[1] = capacity_;
                view.rc[2] = sequence_;
                view.rc[3] = updates_;
                view.revision[0] = generation_;
                view.revision[1] = published_;
                pending_ = true;
            } else if (capacity_) {
                // No trustworthy world key. Never mix cached E2 into the E1 fallback.
                Invalidate();
            }
            if (trusted && (!capacity_ || useCache)) {
                if (!fine_field_ && (!have_camera_ || std::memcmp(&previous_camera_,&inv,sizeof(inv)) != 0)) {
                    Invalidate();
                    previous_camera_ = inv;
                    have_camera_ = true;
                }
                const u32 index = frame % 16;
                auto& phase = phases_[index];
                const u64 captureRevision = *cache.material_capture_revision;
                const bool same = phase.valid && phase.scene_epoch == lights.scene_epoch &&
                    phase.capture_revision == captureRevision && phase.material == lights.immutable_material &&
                    phase.sky == lights.diffuse_sky &&
                    std::memcmp(&phase.inverse_view_projection,&inv,sizeof(inv)) == 0 &&
                    phase.jitter.x == jitter.x && phase.jitter.y == jitter.y;
                phase = {inv,jitter,lights.scene_epoch,captureRevision,lights.immutable_material,lights.diffuse_sky,true};
                view.counts[3] = (index + 1u) | (same ? 0x100u : 0u) | (fine_field_ ? 0x200u : 0u);
                if (fine_field_) {
                    for (u32 i = 0; i < 16; ++i) {
                        const auto& h = phases_[i];
                        if (!h.valid || h.scene_epoch != lights.scene_epoch ||
                            h.capture_revision != captureRevision ||
                            h.material != lights.immutable_material || h.sky != lights.diffuse_sky) continue;
                        view.forward[i] = rhi::math::Inverse(h.inverse_view_projection);
                        view.poses[i] = {h.jitter.x, h.jitter.y, 1.0f, 0.0f};
                    }
                }
            }
            if (!capacity_ || useCache) view.counts[3] |= depth_flags_;
            if (audit_rays_) view.counts[3] |= 0x400u;
            auto* cmd = ctx.cmdBuffer;
            const auto grid = output_desc_.size;
            const bool d3d = device_->GetPlatform() == RHIPlatform::D3D12;
            auto dispatch = [&](u32 stage, ResourceHandle uniform, DescriptorSetHandle set) {
                view.rc[0] = stage;
                if (!device_->UpdateBufferData(uniform, &view, sizeof(view), 0)) return false;
                // Only explicit E2 integration or a cache solve needs Pascal watchdog segmentation.
                const bool split = d3d && (stage == 4 || (!capacity_ && depth_flags_));
                const u32 rows = split ? 1u : grid.y;
                for (u32 y = 0; y < grid.y; y += rows) {
                    if (y && (!cmd->End() || !cmd->Submit() || !cmd->WaitForCompletion() || !cmd->Begin()))
                        return false;
                    if (d3d) {
                        // Each submission decays buffer states and resets root bindings.
                        WorldLightAudit::BeginWrites(cmd, lights);
                        cmd->RequireBufferState(slot.work, ResourceState::UnorderedAccess);
                        cmd->RequireBufferState(cache_buffer_, ResourceState::UnorderedAccess);
                    }
                    cmd->MemoryBarrier(PipelineStage::Host | PipelineStage::AllCommands, PipelineStage::ComputeShader,
                                       AccessFlag::HostWrite | AccessFlag::MemoryWrite,
                                       AccessFlag::UniformRead | AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
                    cmd->BindComputePipeline(pipeline_);
                    cmd->BindDescriptorSets(PipelineBindPoint::Compute,layout_,0,1,&set,0,nullptr);
                    if (d3d) cmd->PushConstants(layout_, ShaderStage::Compute, 0, sizeof(y), &y);
                    cmd->Dispatch(grid.x, rows, 1);
                }
                return true;
            };
            // Prepare, allocate, compact and solve, then consume the newly written bank.
            if (useCache) {
                for (u32 i = 0; i < std::size(cache_stages_); ++i) {
                    const auto& stage = cache_stages_[i];
                    if (!dispatch(i + 1, stage.uniform, stage.set)) {
                        Invalidate();
                        ctx.Fail();
                        return;
                    }
                }
            }
            if (!dispatch(0, slot.uniform, slot.set)) {
                Invalidate();
                ctx.Fail();
                return;
            }
            WorldLightAudit::Capture(device_, cmd, lights, 2);
            // Keep the existing 0/1/2 work mask intact. The optional tail holds
            // interleaved first- and second-segment trace counts per grid tile.
            const u64 gridBytes = u64(output_desc_.size.x) * output_desc_.size.y * sizeof(u32);
            lumencompare::BufferSlice(device_,cmd,"WorldBounce.Work","receivers",slot.work,0,gridBytes);
            if (audit_rays_)
                lumencompare::BufferSlice(device_,cmd,"WorldBounce.Work","rays",slot.work,gridBytes,2 * gridBytes);
            if (useCache && audit_rays_)
                lumencompare::BufferSlice(device_,cmd,"WorldBounce.Work","cache",slot.work,3 * gridBytes,16 * sizeof(u32));
        });
    fusion.ddgi_rg = out;
    fusion.ddgi_tex = slot.texture;
    if (reconstruct_pipeline_ != handles::INVALID_PIPELINE) {
        DescriptorImageInfo inputs[4]{};
        const ResourceHandle handles[]{depth,normal,slot.texture,slot.reconstructed};
        const DescriptorType kinds[]{DescriptorType::SampledDepthImage,DescriptorType::SampledImage,
                                    DescriptorType::SampledImage,DescriptorType::StorageImage,
                                    DescriptorType::UniformBuffer,DescriptorType::StorageBuffer};
        WriteDescriptorSet bindings[6]{};
        for (u32 i=0; i<6; ++i) {
            bindings[i].dstSet = slot.reconstruct_set;
            bindings[i].dstBinding = i;
            bindings[i].descriptorCount = 1;
            bindings[i].descriptorType = kinds[i];
            if (i < 4) {
                inputs[i].imageView = handles[i];
                inputs[i].imageLayout = i == 3 ? ResourceState::UnorderedAccess : ResourceState::ShaderResource;
                bindings[i].imageInfo = &inputs[i];
            } else bindings[i].bufferInfo = i == 4 ? &bi[0] : &history;
        }
        device_->UpdateDescriptorSets(6,bindings);
        const auto filtered = graph.ImportTexture(reconstruct_desc_.name,slot.reconstructed,reconstruct_desc_);
        graph.AddPass<Pass>("WorldBounceReconstruct",RGPassType::Compute,RGPassCategory::Lighting,
            [=](Pass&,RenderGraphBuilder& builder) {
                for (auto src : {depthRG,normalRG,out}) builder.Read(src,ResourceState::ShaderResource);
                builder.Write(filtered,ResourceState::UnorderedAccess);
            }, [this,slot](const Pass&,RenderGraphContext& context) {
                auto* cmd = context.cmdBuffer;
                if (device_->GetPlatform() == RHIPlatform::D3D12) {
                    ResourceBarrier cacheSrv{};
                    cacheSrv.resource = cache_buffer_;
                    cacheSrv.beforeState = ResourceState::Unknown;
                    cacheSrv.afterState = ResourceState::ShaderResource;
                    cmd->InsertBarrier(&cacheSrv, 1);
                }
                cmd->MemoryBarrier(PipelineStage::ComputeShader,PipelineStage::ComputeShader,
                                   AccessFlag::ShaderWrite,AccessFlag::ShaderRead);
                cmd->BindComputePipeline(reconstruct_pipeline_);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute,reconstruct_layout_,0,1,&slot.reconstruct_set,0,nullptr);
                cmd->Dispatch((reconstruct_desc_.size.x+7)/8,(reconstruct_desc_.size.y+7)/8,1);
            });
        fusion.ddgi_rg = filtered;
        fusion.ddgi_tex = slot.reconstructed;
    }
}
}
