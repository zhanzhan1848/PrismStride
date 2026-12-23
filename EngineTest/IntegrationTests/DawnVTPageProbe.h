#pragma once
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include <array>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace primal::tests::dawn_sponza {
using namespace graphics::rhi;

// P6 constrained consumer. Four 32x32 leaves compete for one streamable slot.
// A separate root entry covers the whole virtual image, including leaf (0,0).
class DawnVTPageProbe {
    static constexpr u32 Tile = 32, Side = 2 * Tile, Root = 4;
    struct Entry { u32 slot, generation; }; // generation zero means absent
    using Table = std::array<Entry, Root + 1>;
    static constexpr char Source[] = R"(
@group(0) @binding(0) var atlas: texture_2d<f32>;
@group(0) @binding(1) var<storage, read> pages: array<vec2<u32>>;
struct Vertex { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(@builtin(vertex_index) i: u32) -> Vertex {
    let uv = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return Vertex(vec4f(uv * vec2f(2, -2) + vec2f(-1, 1), 0, 1), uv);
}
@fragment fn fs(v: Vertex) -> @location(0) vec4f {
    let tile = textureDimensions(atlas, 0).y;
    let p = vec2u(v.uv * f32(2u * tile));
    var entry = pages[p.x / tile + 2u * (p.y / tile)];
    var local = p % vec2u(tile);
    if (entry.y == 0u) {
        entry = pages[4];
        local = p / 2u;
    }
    let texel = textureLoad(atlas, vec2i(local + vec2u(entry.x * tile, 0)), 0);
    // Include the observed publication generation in the blue byte.
    return texel + vec4f(0, 0, f32(entry.y) / 255.0, 0);
})";

public:
    static bool Requested() {
        const char* flag = std::getenv("PRIMAL_P6_VT");
        return flag && !std::strcmp(flag, "1");
    }

    DawnVTPageProbe() = default;
    DawnVTPageProbe(const DawnVTPageProbe&) = delete;
    DawnVTPageProbe& operator=(const DawnVTPageProbe&) = delete;
    ~DawnVTPageProbe() {
        if (!device_) return;
        if (set_ != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(set_);
        if (pipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(pipeline_);
        if (layout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(layout_);
        if (bindings_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(bindings_);
        if (atlas_ != handles::INVALID_RESOURCE) device_->DestroyTexture(atlas_);
        if (table_ != handles::INVALID_RESOURCE) device_->DestroyBuffer(table_);
    }

    bool Verify(DawnDevice& device, std::ostringstream& report) {
        WGPULimits limits = WGPU_LIMITS_INIT;
        if (wgpuDeviceGetLimits(device.GetNativeDevice(), &limits) != WGPUStatus_Success ||
            limits.maxStorageBufferBindingSize < sizeof(Table) || limits.maxTextureDimension2D < Side ||
            !limits.maxSampledTexturesPerShaderStage || !limits.maxStorageBuffersPerShaderStage ||
            !Initialize(device)) return false;

        TextureDesc td{};
        td.type = TextureType::Texture2D;
        td.size = {Side, Side, 1};
        td.format = DataFormat::BGRA8_UNorm;
        td.usage = TextureUsage::RenderTarget | TextureUsage::CopySource;
        auto target = device.CreateTexture(td);
        BufferDesc bd{};
        bd.size = Side * Side * 4;
        bd.memoryUsage = GPUMemoryUsage::Readback;
        auto staging = device.CreateBuffer(bd);
        bool ok = target != handles::INVALID_RESOURCE && staging != handles::INVALID_RESOURCE;

        // Each withdrawal is rendered and read back before writing the next
        // occupant. WriteTexture precedes page-table publication on the same queue.
        constexpr u32 Withdraw = ~0u;
        constexpr u32 route[] = {Root, 0, Withdraw, 3, Withdraw, 0};
        Table table{};
        u32 uploads = 0, faults = 0, fallbacks = 0;
        std::ostringstream rows;
        for (u32 page : route) {
            if (!ok) break;
            if (page == Withdraw) {
                for (u32 leaf = 0; leaf < Root; ++leaf) table[leaf] = {};
            } else {
                const u32 slot = page == Root ? 0 : 1;
                std::array<u32, Tile * Tile> pixels;
                for (u32 y = 0; y < Tile; ++y) for (u32 x = 0; x < Tile; ++x)
                    pixels[y * Tile + x] = Color(page, x, y);
                device.UpdateTextureData(atlas_, pixels.data(), slot * Tile, 0, 0, Tile, Tile, 1, Tile * 4);
                table[page] = {slot, ++uploads};
            }
            ok = device.UpdateBufferData(table_, table.data(), sizeof(table));
            if (!ok) break;
            auto handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
            auto* cmd = device.GetCommandBuffer(handle);
            ok = cmd && cmd->Begin();
            if (ok) {
                Record(*cmd, target, Side, Side);
                BufferTextureCopyRegion region{};
                region.imageSubresource.layerCount = 1;
                region.imageExtent = {Side, Side, 1};
                cmd->CopyTextureToBuffer(target, staging, &region, 1);
                QueueSubmitInfo submit{};
                submit.cmdBuffer = handle;
                ok = cmd->End() && device.Submit(submit) && cmd->WaitForCompletion();
            }
            device.DestroyCommandBuffer(handle);
            auto* data = ok ? static_cast<const u8*>(device.MapBuffer(staging, 0, bd.size)) : nullptr;
            if (!data) { ok = false; break; }

            // Independent route oracle. Check every BGRA byte, including the
            // fallback quadrant's virtual UV and the generation seen by the GPU.
            u32 checksum = 2166136261u;
            for (u32 y = 0; y < Side; ++y) for (u32 x = 0; x < Side; ++x) {
                const bool leaf = x / Tile + 2 * (y / Tile) == page;
                const u32 ref = leaf ? Color(page, x % Tile, y % Tile) : Color(Root, x / 2, y / 2);
                const u32 gen = leaf ? uploads : 1;
                const auto* bgra = data + 4 * (y * Side + x);
                if (bgra[0] != ((ref >> 16) & 255u) + gen || bgra[1] != ((ref >> 8) & 255u) ||
                    bgra[2] != (ref & 255u) || bgra[3] != 255) ++faults;
                checksum = (checksum ^ (u32(bgra[2]) | (u32(bgra[1]) << 8) |
                                        ((u32(bgra[0]) - gen) << 16))) * 16777619u;
            }
            device.UnmapBuffer(staging);
            const bool rootOnly = page >= Root;
            fallbacks += rootOnly ? 4 : 3;
            if (page != Root) rows << ',';
            rows << "{\"leaf\":" << (rootOnly ? -1 : int(page)) << ",\"generation\":" << (rootOnly ? 1 : uploads)
                 << ",\"uploads\":" << (page != Withdraw) << ",\"checksum\":" << checksum << '}';
        }
        if (target != handles::INVALID_RESOURCE) device.DestroyTexture(target);
        if (staging != handles::INVALID_RESOURCE) device.DestroyBuffer(staging);
        ok = ok && !faults && !device.IsDeviceLost() && !device.IsSoftwareAdapter() && !device.GetValidationErrorCount();
        report << "{\"passed\":" << (ok ? "true" : "false")
               << ",\"limits\":{\"maxStorageBuffersPerShaderStage\":" << limits.maxStorageBuffersPerShaderStage
               << ",\"maxStorageBufferBindingSize\":" << limits.maxStorageBufferBindingSize
               << ",\"maxSampledTexturesPerShaderStage\":" << limits.maxSampledTexturesPerShaderStage
               << ",\"maxTextureArrayLayers\":" << limits.maxTextureArrayLayers
               << ",\"maxTextureDimension2D\":" << limits.maxTextureDimension2D
               << "},\"p6\":{\"slots\":2,\"atlasCount\":1,\"tableBytes\":" << sizeof(Table)
               << ",\"pageBytes\":" << Tile * Tile * 4 << ",\"uploadBudget\":1,\"uploads\":" << uploads
               << ",\"fallbackPages\":" << fallbacks << ",\"pixelErrors\":" << faults
               << ",\"validationErrors\":" << device.GetValidationErrorCount() << ",\"frames\":[" << rows.str() << "]}}";
        return ok;
    }

    void Record(DawnCommandBuffer& cmd, ResourceHandle target, u32 width, u32 height) {
        RenderPassDesc pass{};
        pass.colorAttachments.resize(1);
        pass.colorAttachments[0] = {target, DataFormat::BGRA8_UNorm, LoadAction::Clear, StoreAction::Store, {{0,0,0,1}}};
        pass.viewport = {{0,0},{float(width),float(height)},0,1};
        pass.scissor = {{0,0},{width,height}};
        cmd.BeginRenderPass(pass);
        cmd.BindGraphicsPipeline(pipeline_);
        cmd.BindDescriptorSets(PipelineBindPoint::Graphics, layout_, 0, 1, &set_, 0, nullptr);
        cmd.Draw(3,0,1,0);
        cmd.EndRenderPass();
    }

private:
    static u32 Color(u32 page, u32 x, u32 y) {
        return (32u + 6u*x) | ((40u + 6u*y) << 8) | ((40u + 44u*page) << 16) | 0xff000000u;
    }

    bool Initialize(DawnDevice& device) {
        device_ = &device;
        TextureDesc td{};
        td.type = TextureType::Texture2D;
        td.size = {Side, Tile, 1};
        td.format = DataFormat::RGBA8_UNorm;
        td.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        atlas_ = device.CreateTexture(td);
        BufferDesc bd{};
        bd.size = sizeof(Table);
        bd.type = BufferType::Raw;
        bd.memoryUsage = GPUMemoryUsage::Static;
        bd.bindFlags = u32(BufferUsageFlags::Storage | BufferUsageFlags::TransferDst);
        table_ = device.CreateBuffer(bd);
        if (atlas_ == handles::INVALID_RESOURCE || table_ == handles::INVALID_RESOURCE) return false;

        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel}};
        bindings[1].readonly = true;
        bindings_ = device.CreateDescriptorSetLayout({2, bindings});
        if (bindings_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
        layout_ = device.CreatePipelineLayout({1, &bindings_});
        if (layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;
        GraphicsPipelineDesc gp{};
        gp.vertexShader = device.CreateShader(Source, sizeof(Source)-1, ShaderStage::Vertex, "vs");
        gp.pixelShader = device.CreateShader(Source, sizeof(Source)-1, ShaderStage::Pixel, "fs");
        gp.layout = layout_;
        gp.renderTargetCount = 1;
        gp.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        gp.enableDepthTest = gp.enableDepthWrite = false;
        gp.cullMode = CullMode::None;
        if (gp.vertexShader != handles::INVALID_SHADER && gp.pixelShader != handles::INVALID_SHADER)
            pipeline_ = device.CreateGraphicsPipeline(gp);
        if (gp.vertexShader != handles::INVALID_SHADER) device.DestroyShader(gp.vertexShader);
        if (gp.pixelShader != handles::INVALID_SHADER) device.DestroyShader(gp.pixelShader);
        if (pipeline_ == handles::INVALID_PIPELINE) return false;
        set_ = device.CreateDescriptorSet({bindings_});
        if (set_ == handles::INVALID_DESCRIPTOR_SET) return false;
        DescriptorImageInfo image{};
        image.imageView = atlas_;
        DescriptorBufferInfo buffer{table_, 0, sizeof(Table)};
        WriteDescriptorSet writes[] = {
            {set_, 0, 0, 1, DescriptorType::SampledImage, &image, nullptr},
            {set_, 1, 0, 1, DescriptorType::StorageBuffer, nullptr, &buffer}};
        device.UpdateDescriptorSets(2, writes);
        return true;
    }

    DawnDevice* device_ = nullptr;
    ResourceHandle atlas_ = handles::INVALID_RESOURCE, table_ = handles::INVALID_RESOURCE;
    DescriptorSetLayoutHandle bindings_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle layout_ = handles::INVALID_PIPELINE_LAYOUT;
    PipelineHandle pipeline_ = handles::INVALID_PIPELINE;
    DescriptorSetHandle set_ = handles::INVALID_DESCRIPTOR_SET;
};
} // namespace primal::tests::dawn_sponza
