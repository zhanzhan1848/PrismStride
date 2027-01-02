#include "StaticOccluderDepth.h"
#include "GPUDrivenDrawPipeline.h"
#include "ShadowSegments.h"
#include "../RHI/Core/RHICommand.h"
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "../RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif
#include "../Utils/ShaderRegistry.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

namespace prism::graphics::nanite {
using namespace rhi;

namespace {
struct alignas(16) Camera {
    rhi::math::m4x4 view, projection;
    rhi::math::v2 jitter;
    u32 padding[2]{};
};
static_assert(sizeof(Camera) == 144 && offsetof(Camera, jitter) == 128);

std::array<ResourceHandle, 5> Geometry(const GPUDrivenDrawPipeline& draw) {
    return {draw.GetGlobalInstanceDataBuffer(), draw.GetGlobalMeshletBuffer(),
            draw.GetGlobalMeshletVerticesBuffer(), draw.GetGlobalMeshletTrianglesBuffer(), draw.GetGlobalVertexBuffer()};
}

ResourceHandle UploadBuffer(RHIDeviceBase& device, u64 bytes, BufferType type, const char* name) {
    BufferDesc desc{};
    desc.name = name;
    desc.size = bytes;
    desc.type = type;
    desc.usage = desc.memoryUsage = GPUMemoryUsage::Dynamic;
    desc.bindFlags = u32(type == BufferType::Constant ? BufferUsageFlags::Uniform : BufferUsageFlags::Storage);
    return device.CreateBuffer(desc);
}
} // namespace

bool StaticOccluderDepth::InitPipeline() {
    const auto rel = utils::ShaderRegistry::GetNaniteShaderPath(RHIPlatform::Vulkan, "StaticOccluderDepth");
    const char* root = std::getenv("PRIMAL_SHADER_ROOT");
    const auto path = root && *root ? (std::filesystem::path(root) / rel).string()
                                   : utils::ShaderRegistry::ResolveShaderPath(rel);
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const std::streamsize size = input.tellg();
    if (size <= 0 || size % sizeof(u32)) return false;
    std::vector<u32> code(size / sizeof(u32));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char*>(code.data()), size)) return false;

    DescriptorSetLayoutBinding bindings[7]{};
    for (u32 i = 0; i < 7; ++i) {
        bindings[i].binding = i < 2 ? i : i + 1;
        bindings[i].descriptorType = i == 0 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = ShaderStage::Vertex;
    }
    bindings_ = device_->CreateDescriptorSetLayout({7, bindings});
    if (bindings_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    layout_ = device_->CreatePipelineLayout({1, &bindings_, 0, nullptr});
    if (layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;
    const auto vs = device_->CreateShader(code.data(), size, ShaderStage::Vertex, "static_occluder_vertex");
    if (vs == handles::INVALID_SHADER) return false;
    GraphicsPipelineDesc pso{};
    pso.layout = layout_;
    pso.vertexShader = vs;
    pso.pixelShader = handles::INVALID_SHADER;
    pso.renderTargetCount = 0;
    pso.depthStencilFormat = DataFormat::D32_Float;
    pso.enableDepthTest = true;
    pso.enableDepthWrite = true;
    pso.depthFunc = ComparisonFunc::Less;
    pso.cullMode = CullMode::None;
    pso.vertexAttributes.clear();
    pso.vertexBindings.clear();
    pipeline_ = device_->CreateGraphicsPipeline(pso);
    device_->DestroyShader(vs);
    return pipeline_ != handles::INVALID_PIPELINE;
}

bool StaticOccluderDepth::EnsureImages(Frame& frame, u32 width, u32 height) {
    const auto& prior = frame.pyramid.GetConfig();
    if (frame.depth != handles::INVALID_RESOURCE && prior.max_width == width && prior.max_height == height)
        return true;

    // This physical slot has retired. Other slots may still reference their
    // own depth, mip views and descriptor sets at the previous resolution.
    frame.pyramid.Shutdown();
    if (frame.depth != handles::INVALID_RESOURCE) device_->DestroyTexture(frame.depth);
    frame.depth = handles::INVALID_RESOURCE;
    if (!frame.pyramid.Initialize(device_, {width, height, 1, false, true},
                                  HZBSystem::Reduction::Farthest)) return false;
    TextureDesc depth{};
    depth.name = "StaticOccluderDepth";
    depth.type = TextureType::Texture2D;
    depth.size = {width, height, 1};
    depth.format = DataFormat::D32_Float;
    depth.usage = TextureUsage::DepthStencil | TextureUsage::ShaderResource | TextureUsage::CopySource;
    frame.depth = device_->CreateTexture(depth);
    return frame.depth != handles::INVALID_RESOURCE;
}

bool StaticOccluderDepth::Prepare(RHIDeviceBase* device, u32 width, u32 height, u32 slot,
                                   const rhi::math::m4x4& view, const rhi::math::m4x4& projection,
                                   rhi::math::v2 jitter, std::span<const u32> segments, bool reuseResources) {
    if (slot >= frames_.size()) return false;
    auto& frame = frames_[slot];
    frame.count = 0;
    frame.raster_command = nullptr;
    const auto& draw = GPUDrivenDrawPipeline::Get();
    if (!device || device->GetPlatform() != RHIPlatform::Vulkan || (device_ && device_ != device) ||
        !width || !height || segments.empty() || segments.size() > (1u << 25) || !draw.CanRecordSlot(slot)) return false;
    const auto buffers = Geometry(draw);
    if (std::find(buffers.begin(), buffers.end(), handles::INVALID_RESOURCE) != buffers.end()) return false;

    device_ = device;
    if (pipeline_ == handles::INVALID_PIPELINE && !InitPipeline()) {
        Shutdown();
        return false;
    }
    if (!EnsureImages(frame, width, height)) return false;
    if (frame.set == handles::INVALID_DESCRIPTOR_SET)
        frame.set = device_->CreateDescriptorSet({bindings_});
    if (frame.camera == handles::INVALID_RESOURCE)
        frame.camera = UploadBuffer(*device_, sizeof(Camera), BufferType::Constant, "StaticOccluderCamera");
    if (frame.set == handles::INVALID_DESCRIPTOR_SET || frame.camera == handles::INVALID_RESOURCE) return false;
    if (segments.size() > frame.capacity) {
        const auto capacity = std::bit_ceil(static_cast<u32>(segments.size()));
        const auto next = UploadBuffer(*device_, capacity * sizeof(u32), BufferType::Structured, "StaticOccluderIDs");
        if (next == handles::INVALID_RESOURCE) return false;
        if (frame.ids != handles::INVALID_RESOURCE) device_->DestroyBuffer(frame.ids);
        frame.ids = next;
        frame.uploaded.clear();
        frame.capacity = capacity;
    }
    const Camera camera{view, projection, jitter};
    void* mapped = device_->MapBuffer(frame.camera);
    if (!mapped) return false;
    std::memcpy(mapped, &camera, sizeof(camera));
    device_->UnmapBuffer(frame.camera);
    // This slot has retired. Avoid a host write only for an exact match;
    // the old bytes must still belong to this same segment buffer.
    const bool remember = reuseResources && segments.size() <= 65536;
    const bool sameSegments = remember && frame.uploaded.size() == segments.size() &&
        std::equal(segments.begin(), segments.end(), frame.uploaded.begin());
    if (!sameSegments) {
        mapped = device_->MapBuffer(frame.ids);
        if (!mapped) return false;
        std::memcpy(mapped, segments.data(), segments.size_bytes());
        device_->UnmapBuffer(frame.ids);
        if (remember) frame.uploaded.assign(segments.begin(), segments.end());
        else frame.uploaded.clear();
    }

    // The shader reads segments[instance_index], bounded by Draw's count.
    // Binding the allocation once allows the visible subset to vary in place.
    // All Vulkan buffer handles include their allocation generation.
    frame.reuseResources = reuseResources;
    if (!reuseResources || frame.boundIds != frame.ids || frame.geometry != buffers) {
        const u64 range = reuseResources ? frame.capacity * sizeof(u32) : segments.size_bytes();
        DescriptorBufferInfo infos[7]{{frame.camera, 0, sizeof(camera)}, {frame.ids, 0, range}};
        for (u32 i = 0; i < buffers.size(); ++i) infos[i + 2] = {buffers[i], 0, ~0ULL};
        WriteDescriptorSet writes[7]{};
        for (u32 i = 0; i < 7; ++i) {
            writes[i].dstSet = frame.set;
            writes[i].dstBinding = i < 2 ? i : i + 1;
            writes[i].descriptorCount = 1;
            writes[i].descriptorType = i == 0 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer;
            writes[i].bufferInfo = &infos[i];
        }
        device_->UpdateDescriptorSets(7, writes);
        frame.boundIds = reuseResources ? frame.ids : handles::INVALID_RESOURCE;
    }
    frame.count = static_cast<u32>(segments.size() / 2);
    frame.geometry = buffers;
    mip_count_ = frame.pyramid.GetMipLevels();
    return true;
}

bool StaticOccluderDepth::Raster(RHICommandBuffer* cmd, u32 slot) {
    if (!cmd || slot >= frames_.size()) return false;
    auto& frame = frames_[slot];
    if (!frame.count || frame.raster_command || frame.geometry != Geometry(GPUDrivenDrawPipeline::Get())) return false;
    const auto& config = frame.pyramid.GetConfig();
    cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::VertexShader, AccessFlag::HostWrite,
                       AccessFlag::ShaderRead | AccessFlag::UniformRead);
    RenderPassDesc pass{};
    pass.depthAttachment.texture = frame.depth;
    pass.depthAttachment.format = DataFormat::D32_Float;
    pass.depthAttachment.loadOp = LoadAction::Clear;
    pass.depthAttachment.storeOp = StoreAction::Store;
    pass.depthAttachment.clearValue.depth = 1.f;
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    if (frame.reuseResources) {
        // Prepare already restricted this path to Vulkan. BeginRenderPass
        // supplies dynamic viewport and scissor once from this exact extent.
        pass.viewport = {{0, 0}, {float(config.max_width), float(config.max_height)}, 0, 1};
        pass.scissor = {{0, 0}, {config.max_width, config.max_height}};
        if (!static_cast<VulkanCommandBuffer*>(cmd)->BeginReusableDepthPass(pass)) return false;
    } else
#endif
    {
        cmd->BeginRenderPass(pass);
        cmd->SetViewport({{0, 0}, {float(config.max_width), float(config.max_height)}, 0, 1});
        cmd->SetScissor({{0, 0}, {config.max_width, config.max_height}});
    }
    cmd->BindGraphicsPipeline(pipeline_);
    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, &frame.set, 0, nullptr);
    cmd->Draw(shadow_segments::kVertices, 0, frame.count, 0);
    cmd->EndRenderPass();
    frame.raster_command = cmd;
    return true;
}

bool StaticOccluderDepth::Reduce(RHICommandBuffer* cmd, u32 slot) {
    if (!cmd || slot >= frames_.size()) return false;
    auto& frame = frames_[slot];
    if (frame.raster_command != cmd) return false;
    frame.raster_command = nullptr;
    return frame.pyramid.BuildHZB(frame.depth, cmd, slot).hzb_texture != handles::INVALID_RESOURCE;
}

ResourceHandle StaticOccluderDepth::Texture(u32 slot) const {
    return slot < frames_.size() && frames_[slot].count
        ? frames_[slot].pyramid.GetHZBTexture() : handles::INVALID_RESOURCE;
}

void StaticOccluderDepth::Shutdown() {
    if (!device_) return;
    for (auto& frame : frames_) {
        if (frame.set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(frame.set);
        frame.set = handles::INVALID_DESCRIPTOR_SET;
        frame.pyramid.Shutdown();
        if (frame.depth != handles::INVALID_RESOURCE) device_->DestroyTexture(frame.depth);
        if (frame.camera != handles::INVALID_RESOURCE) device_->DestroyBuffer(frame.camera);
        if (frame.ids != handles::INVALID_RESOURCE) device_->DestroyBuffer(frame.ids);
        frame.depth = frame.camera = frame.ids = handles::INVALID_RESOURCE;
        frame.count = frame.capacity = 0;
        frame.boundIds = handles::INVALID_RESOURCE;
        frame.uploaded.clear();
        frame.reuseResources = false;
        frame.raster_command = nullptr;
    }
    if (pipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(pipeline_);
    if (layout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(layout_);
    if (bindings_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(bindings_);
    pipeline_ = handles::INVALID_PIPELINE;
    layout_ = handles::INVALID_PIPELINE_LAYOUT;
    bindings_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    device_ = nullptr;
    mip_count_ = 0;
}
} // namespace prism::graphics::nanite
