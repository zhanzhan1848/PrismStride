// Dawn Native end-to-end Dynamic GI verification (§7.3):
//   1. Two-Room offscreen bounce, sealed control room, and red panel direct light
//      (exact frozen two_room.py geometry & spotlight photometry vs CPU integral 0.046228)
//   2. Dynamic door close/reopen response (0-frame close, <=1-frame reopen)
//   3. Rotating spotlight dynamic response
//   4. Multi-light local shadow atlas (Dir + Point + Spot + Rect) + WebGPU validation clean
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU

#include "DawnWorldGridVerification.h"
#include "DawnPressureProbe.h"
#include "DawnSponzaHalf.h"
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace primal;
using namespace primal::graphics;
using namespace primal::graphics::rhi;
using namespace primal::tests::dawn_sponza;
namespace rhimath = primal::graphics::rhi::math;

namespace {

inline void require(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

inline float HalfToFloat(u16 bits) {
    HalfStorage h;
    std::memcpy(&h, &bits, sizeof(h));
    return static_cast<float>(h);
}

inline float srgbToLinear(u8 c) {
    const float v = float(c) / 255.0f;
    return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

struct BoxVertex {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
};
static_assert(sizeof(BoxVertex) == 32);

struct BoxSpec {
    const char* name;
    std::array<float, 3> lo;
    std::array<float, 3> hi;
    std::array<u8, 3> srgb;
};

// Exact geometry from Testing/DynamicGI/two_room.py
const std::vector<BoxSpec>& TwoRoomBoxes() {
    static const std::vector<BoxSpec> boxes = {
        {"floor",           {-3.0f, -0.12f, -2.0f},  {3.0f, 0.0f, 2.0f},    {188, 188, 188}},
        {"ceiling",         {-3.0f, 3.0f, -2.0f},    {3.0f, 3.12f, 2.0f},   {0, 0, 0}},
        {"west",            {-3.12f, -0.12f, -2.12f},{-3.0f, 3.12f, 2.12f}, {0, 0, 0}},
        {"east",            {3.0f, -0.12f, -2.12f},  {3.12f, 3.12f, 2.12f}, {0, 0, 0}},
        {"south",           {-3.0f, -0.12f, -2.12f}, {3.0f, 3.12f, -2.0f},  {0, 0, 0}},
        {"north",           {-3.0f, -0.12f, 2.0f},   {3.0f, 3.12f, 2.12f},  {0, 0, 0}},
        {"red_wall",        {-2.8f, 0.1f, 1.9f},     {-0.2f, 2.9f, 1.99f},  {231, 32, 20}},
        {"partition",       {-0.08f, 0.0f, -2.0f},   {0.08f, 3.0f, 0.0f},   {0, 0, 0}},
        {"lintel",          {-0.08f, 2.4f, 0.0f},    {0.08f, 3.0f, 2.0f},   {0, 0, 0}},
        {"door",            {-0.08f, 0.0f, 0.0f},    {0.08f, 2.4f, 2.0f},   {0, 0, 0}},
        {"control_floor",   {4.0f, -0.12f, -1.0f},   {6.0f, 0.0f, 1.0f},    {188, 188, 188}},
        {"control_ceiling", {4.0f, 2.0f, -1.0f},     {6.0f, 2.12f, 1.0f},   {0, 0, 0}},
        {"control_west",    {3.88f, -0.12f, -1.12f}, {4.0f, 2.12f, 1.12f},  {0, 0, 0}},
        {"control_east",    {6.0f, -0.12f, -1.12f},  {6.12f, 2.12f, 1.12f}, {0, 0, 0}},
        {"control_north",   {4.0f, -0.12f, 1.0f},    {6.0f, 2.12f, 1.12f},  {0, 0, 0}},
        {"control_south",   {4.0f, -0.12f, -1.12f},  {6.0f, 2.12f, -1.0f},  {0, 0, 0}},
    };
    return boxes;
}

void MakeBoxMesh(const std::array<float, 3>& lo, const std::array<float, 3>& hi,
                 std::vector<BoxVertex>& verts, std::vector<u32>& indices, RHIMeshAsset& bvhMesh) {
    const float x0 = lo[0], y0 = lo[1], z0 = lo[2];
    const float x1 = hi[0], y1 = hi[1], z1 = hi[2];
    struct Face { float p[4][3]; float n[3]; };
    const Face faces[6] = {
        {{{x0,y0,z1},{x1,y0,z1},{x1,y1,z1},{x0,y1,z1}}, { 0, 0, 1}}, // +Z
        {{{x1,y0,z0},{x0,y0,z0},{x0,y1,z0},{x1,y1,z0}}, { 0, 0,-1}}, // -Z
        {{{x1,y0,z1},{x1,y0,z0},{x1,y1,z0},{x1,y1,z1}}, { 1, 0, 0}}, // +X
        {{{x0,y0,z0},{x0,y0,z1},{x0,y1,z1},{x0,y1,z0}}, {-1, 0, 0}}, // -X
        {{{x0,y1,z1},{x1,y1,z1},{x1,y1,z0},{x0,y1,z0}}, { 0, 1, 0}}, // +Y
        {{{x0,y0,z0},{x1,y0,z0},{x1,y0,z1},{x0,y0,z1}}, { 0,-1, 0}}, // -Y
    };
    verts.clear();
    indices.clear();
    std::vector<float> pos;
    for (u32 f = 0; f < 6; ++f) {
        const u32 base = static_cast<u32>(verts.size());
        for (u32 k = 0; k < 4; ++k) {
            verts.push_back({faces[f].p[k][0], faces[f].p[k][1], faces[f].p[k][2],
                             faces[f].n[0], faces[f].n[1], faces[f].n[2], 0.0f, 0.0f});
            pos.push_back(faces[f].p[k][0]);
            pos.push_back(faces[f].p[k][1]);
            pos.push_back(faces[f].p[k][2]);
        }
        indices.insert(indices.end(), {base, base + 1, base + 2, base, base + 2, base + 3});
    }
    bvhMesh = {};
    bvhMesh.num_vertices = static_cast<u32>(verts.size());
    bvhMesh.num_indices = static_cast<u32>(indices.size());
    bvhMesh.index_size = sizeof(u32);
    bvhMesh.position_buffer.resize(pos.size() * sizeof(float));
    std::memcpy(bvhMesh.position_buffer.data(), pos.data(), bvhMesh.position_buffer.size());
    bvhMesh.index_buffer.resize(indices.size() * sizeof(u32));
    std::memcpy(bvhMesh.index_buffer.data(), indices.data(), bvhMesh.index_buffer.size());
}

struct GBufferUniform {
    rhimath::m4x4 vp;
    float albedoRoughness[4];
    float metallicPad[4];
};
static_assert(sizeof(GBufferUniform) == 96);

struct BoxGPU {
    ResourceHandle vb = handles::INVALID_RESOURCE;
    ResourceHandle ib = handles::INVALID_RESOURCE;
    ResourceHandle ubo = handles::INVALID_RESOURCE;
    DescriptorSetHandle set = handles::INVALID_DESCRIPTOR_SET;
    u32 indexCount = 0;
    std::array<float, 3> linearAlbedo{};
    std::shared_ptr<const ray_geometry::MeshBLAS> blas;
};

struct TwoRoomHarness {
    DawnDevice& dev;
    u32 width = 1280;
    u32 height = 720;

    ResourceHandle depthTex = handles::INVALID_RESOURCE;
    ResourceHandle normalTex = handles::INVALID_RESOURCE;
    ResourceHandle ormTex = handles::INVALID_RESOURCE;
    ResourceHandle albedoTex = handles::INVALID_RESOURCE;
    ResourceHandle directTex = handles::INVALID_RESOURCE;

    ShaderHandle vs = handles::INVALID_SHADER;
    ShaderHandle fs = handles::INVALID_SHADER;
    DescriptorSetLayoutHandle gbufLayout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle gbufPipeLayout = handles::INVALID_PIPELINE_LAYOUT;
    PipelineHandle gbufPipe = handles::INVALID_PIPELINE;

    std::vector<BoxGPU> boxes;
    WorldLightsPipeline worldGI;
    u32 frameCounter = 0;

    explicit TwoRoomHarness(DawnDevice& d, u32 w = 1280, u32 h = 720) : dev(d), width(w), height(h) {}
    ~TwoRoomHarness() {
        worldGI.Shutdown();
        for (auto& b : boxes) {
            if (b.set != handles::INVALID_DESCRIPTOR_SET) dev.DestroyDescriptorSet(b.set);
            if (b.ubo != handles::INVALID_RESOURCE) dev.DestroyBuffer(b.ubo);
            if (b.vb != handles::INVALID_RESOURCE) dev.DestroyBuffer(b.vb);
            if (b.ib != handles::INVALID_RESOURCE) dev.DestroyBuffer(b.ib);
        }
        if (gbufPipe != handles::INVALID_PIPELINE) dev.DestroyPipeline(gbufPipe);
        if (gbufPipeLayout != handles::INVALID_PIPELINE_LAYOUT) dev.DestroyPipelineLayout(gbufPipeLayout);
        if (gbufLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) dev.DestroyDescriptorSetLayout(gbufLayout);
        if (vs != handles::INVALID_SHADER) dev.DestroyShader(vs);
        if (fs != handles::INVALID_SHADER) dev.DestroyShader(fs);
        if (depthTex != handles::INVALID_RESOURCE) dev.DestroyTexture(depthTex);
        if (normalTex != handles::INVALID_RESOURCE) dev.DestroyTexture(normalTex);
        if (ormTex != handles::INVALID_RESOURCE) dev.DestroyTexture(ormTex);
        if (albedoTex != handles::INVALID_RESOURCE) dev.DestroyTexture(albedoTex);
        if (directTex != handles::INVALID_RESOURCE) dev.DestroyTexture(directTex);
    }

    void Init(bool doorClosed) {
        auto mkTex = [&](DataFormat fmt, TextureUsage usage) {
            TextureDesc td{};
            td.type = TextureType::Texture2D;
            td.size = {width, height, 1};
            td.format = fmt;
            td.usage = usage;
            auto h = dev.CreateTexture(td);
            require(h != handles::INVALID_RESOURCE, "CreateTexture failed");
            return h;
        };
        depthTex  = mkTex(DataFormat::D32_Float,    TextureUsage::DepthStencil | TextureUsage::ShaderResource | TextureUsage::CopySource);
        normalTex = mkTex(DataFormat::RGBA16_Float, TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource);
        ormTex    = mkTex(DataFormat::RGBA16_Float, TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource);
        albedoTex = mkTex(DataFormat::RGBA16_Float, TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource);
        directTex = mkTex(DataFormat::RGBA16_Float, TextureUsage::UnorderedAccess | TextureUsage::ShaderResource | TextureUsage::CopySource);

        std::string src = LoadWGSLWithCommon("Engine/Graphics/Dawn/shaders/Lumen/WorldGBufferSimple.wgsl");
        require(!src.empty(), "Load WorldGBufferSimple.wgsl");
        vs = dev.CreateShader(src.data(), src.size(), ShaderStage::Vertex, "gbuf_vs");
        fs = dev.CreateShader(src.data(), src.size(), ShaderStage::Pixel, "gbuf_fs");
        require(vs != handles::INVALID_SHADER && fs != handles::INVALID_SHADER, "Compile GBuffer WGSL");

        DescriptorSetLayoutBinding b{0, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex | ShaderStage::Pixel, nullptr};
        gbufLayout = dev.CreateDescriptorSetLayout({1, &b});
        gbufPipeLayout = dev.CreatePipelineLayout({1, &gbufLayout});

        GraphicsPipelineDesc gp{};
        gp.vertexShader = vs;
        gp.pixelShader = fs;
        gp.layout = gbufPipeLayout;
        gp.topology = PrimitiveTopology::TriangleList;
        gp.cullMode = CullMode::None;
        gp.renderTargetCount = 3;
        gp.renderTargetFormats[0] = DataFormat::RGBA16_Float;
        gp.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        gp.renderTargetFormats[2] = DataFormat::RGBA16_Float;
        gp.depthStencilFormat = DataFormat::D32_Float;
        gp.enableDepthTest = true;
        gp.enableDepthWrite = true;
        gp.depthFunc = ComparisonFunc::Less;
        gp.vertexAttributes.push_back({0, 0, DataFormat::RGB32_Float, 0});
        gp.vertexAttributes.push_back({1, 0, DataFormat::RGB32_Float, 12});
        gp.vertexBindings.push_back({0, 32, true});
        gbufPipe = dev.CreateGraphicsPipeline(gp);
        require(gbufPipe != handles::INVALID_PIPELINE, "Create GBuffer pipeline");

        auto tier = SelectDawnWorldGITier(dev, false);
        tier.bounceSamples = 256;
        tier.bounceSpacing = 64;
        tier.fineField = true;
        require(worldGI.Initialize(dev, width, height, depthTex, normalTex, ormTex, albedoTex,
                                   handles::INVALID_RESOURCE, directTex, tier), "Init WorldLightsPipeline");

        RebuildScene(doorClosed);
    }

    void RebuildScene(bool doorClosed) {
        for (auto& b : boxes) {
            if (b.set != handles::INVALID_DESCRIPTOR_SET) dev.DestroyDescriptorSet(b.set);
            if (b.ubo != handles::INVALID_RESOURCE) dev.DestroyBuffer(b.ubo);
            if (b.vb != handles::INVALID_RESOURCE) dev.DestroyBuffer(b.vb);
            if (b.ib != handles::INVALID_RESOURCE) dev.DestroyBuffer(b.ib);
        }
        boxes.clear();

        std::vector<ray_geometry::InstanceInput> instances;
        std::vector<WorldLightsPipeline::BounceOwnerMaterial> ownerMats;

        for (const auto& spec : TwoRoomBoxes()) {
            const bool isDoor = (std::strcmp(spec.name, "door") == 0);
            if (isDoor && !doorClosed) continue;

            std::vector<BoxVertex> verts;
            std::vector<u32> inds;
            RHIMeshAsset bvhMesh{};
            MakeBoxMesh(spec.lo, spec.hi, verts, inds, bvhMesh);

            BoxGPU gpu{};
            gpu.linearAlbedo = {srgbToLinear(spec.srgb[0]), srgbToLinear(spec.srgb[1]), srgbToLinear(spec.srgb[2])};
            gpu.indexCount = static_cast<u32>(inds.size());

            BufferDesc vbd{};
            vbd.size = verts.size() * sizeof(BoxVertex);
            vbd.type = BufferType::Vertex;
            vbd.memoryUsage = GPUMemoryUsage::Static;
            vbd.bindFlags = static_cast<u32>(BufferUsageFlags::Vertex);
            gpu.vb = dev.CreateBuffer(vbd);
            require(gpu.vb != handles::INVALID_RESOURCE && dev.UpdateBufferData(gpu.vb, verts.data(), vbd.size), "Upload VB");

            BufferDesc ibd{};
            ibd.size = inds.size() * sizeof(u32);
            ibd.type = BufferType::Index;
            ibd.memoryUsage = GPUMemoryUsage::Static;
            ibd.bindFlags = static_cast<u32>(BufferUsageFlags::Index);
            gpu.ib = dev.CreateBuffer(ibd);
            require(gpu.ib != handles::INVALID_RESOURCE && dev.UpdateBufferData(gpu.ib, inds.data(), ibd.size), "Upload IB");

            BufferDesc ubd{};
            ubd.size = sizeof(GBufferUniform);
            ubd.type = BufferType::Constant;
            ubd.memoryUsage = GPUMemoryUsage::Dynamic;
            gpu.ubo = dev.CreateBuffer(ubd);
            gpu.set = dev.CreateDescriptorSet({gbufLayout});
            DescriptorBufferInfo bi{gpu.ubo, 0, sizeof(GBufferUniform)};
            WriteDescriptorSet w{gpu.set, 0, 0, 1, DescriptorType::UniformBuffer, nullptr, &bi};
            dev.UpdateDescriptorSets(1, &w);

            gpu.blas = ray_geometry::BuildMeshBLAS(bvhMesh);
            require(bool(gpu.blas), "BuildMeshBLAS");

            const u32 ownerId = static_cast<u32>(ownerMats.size());
            instances.push_back({gpu.blas, rhimath::MatrixIdentity(), ownerId});
            WorldLightsPipeline::BounceOwnerMaterial mat{};
            mat.albedoFlags[0] = gpu.linearAlbedo[0];
            mat.albedoFlags[1] = gpu.linearAlbedo[1];
            mat.albedoFlags[2] = gpu.linearAlbedo[2];
            mat.albedoFlags[3] = 0.0f;
            ownerMats.push_back(mat);
            boxes.push_back(std::move(gpu));
        }

        ray_geometry::SceneBVH scene;
        require(scene.Build(instances), "SceneBVH::Build");
        require(worldGI.UpdateGeometry(scene, ownerMats), "WorldLightsPipeline::UpdateGeometry");
    }

    rhimath::m4x4 MakeCameraVP(rhimath::v3 eye, rhimath::v3 target) const {
        const float aspect = float(width) / float(height);
        const rhimath::m4x4 view = rhimath::CreateLookAtMatrix(eye, target, {0.0f, 1.0f, 0.0f});
        const rhimath::m4x4 proj = rhimath::CreatePerspectiveMatrix(60.0f * float(std::numbers::pi / 180.0), aspect, 0.1f, 1000.0f);
        return proj * view;
    }

    // Renders one frame and reads back center 4x4 of direct & reconstructed indirect irradiance.
    struct FrameSample {
        std::array<float, 3> direct{};
        std::array<float, 3> indirectRadiance{}; // albedo * irradiance / pi
        std::array<float, 3> indirectIrradiance{};
    };

    FrameSample RenderAndReadCenter(rhimath::v3 eye, rhimath::v3 target, std::array<float, 3> centerAlbedo) {
        const rhimath::m4x4 vp = MakeCameraVP(eye, target);
        for (auto& b : boxes) {
            GBufferUniform u{};
            u.vp = vp;
            u.albedoRoughness[0] = b.linearAlbedo[0];
            u.albedoRoughness[1] = b.linearAlbedo[1];
            u.albedoRoughness[2] = b.linearAlbedo[2];
            u.albedoRoughness[3] = 0.8f;
            u.metallicPad[0] = 0.0f;
            require(dev.UpdateBufferData(b.ubo, &u, sizeof(u)), "Update box UBO");
        }

        auto cmdH = dev.CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = dev.GetCommandBuffer(cmdH);
        require(cmd && cmd->Begin(), "Begin cmd");

        // 1. Local shadow atlas rasterization
        require(worldGI.RecordLocalShadows(*cmd, frameCounter, 12.0f, [&](DawnCommandBuffer& c) {
            const u64 zeroOff = 0;
            for (const auto& b : boxes) {
                c.BindVertexBuffers(0, 1, &b.vb, &zeroOff);
                c.BindIndexBuffer(b.ib, DataFormat::R32_UInt, 0);
                c.DrawIndexed(b.indexCount, 0, 0, 1, 0);
            }
        }), "RecordLocalShadows");

        // 2. GBuffer render pass
        RenderPassDesc rp{};
        rp.colorAttachments.resize(3);
        rp.colorAttachments[0] = {normalTex, DataFormat::RGBA16_Float, LoadAction::Clear, StoreAction::Store, {{0.5f, 0.5f, 0.5f, 1.0f}}};
        rp.colorAttachments[1] = {ormTex,    DataFormat::RGBA16_Float, LoadAction::Clear, StoreAction::Store, {{1.0f, 0.8f, 0.0f, 1.0f}}};
        rp.colorAttachments[2] = {albedoTex, DataFormat::RGBA16_Float, LoadAction::Clear, StoreAction::Store, {{0.0f, 0.0f, 0.0f, 0.0f}}};
        rp.depthAttachment.texture = depthTex;
        rp.depthAttachment.format = DataFormat::D32_Float;
        rp.depthAttachment.loadOp = LoadAction::Clear;
        rp.depthAttachment.storeOp = StoreAction::Store;
        rp.depthAttachment.clearValue.depth = 1.0f;
        rp.viewport = {{0, 0}, {float(width), float(height)}, 0, 1};
        rp.scissor = {{0, 0}, {width, height}};
        cmd->BeginRenderPass(rp);
        cmd->BindGraphicsPipeline(gbufPipe);
        {
            const u64 zeroOff = 0;
            for (const auto& b : boxes) {
                cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbufPipeLayout, 0, 1, &b.set, 0, nullptr);
                cmd->BindVertexBuffers(0, 1, &b.vb, &zeroOff);
                cmd->BindIndexBuffer(b.ib, DataFormat::R32_UInt, 0);
                cmd->DrawIndexed(b.indexCount, 0, 0, 1, 0);
            }
        }
        cmd->EndRenderPass();

        // 3. Deferred multi-light direct + WorldBounceReference + WorldBounceReconstruct
        require(worldGI.RecordLightingAndBounce(*cmd, frameCounter, vp, eye, false, false), "RecordLightingAndBounce");

        // 4. Readback center 4x4 of directTex and bounceReconstructed
        const u32 rbW = 4, rbH = 4;
        const u32 rowBytes = 256; // WebGPU copy alignment = 256 bytes
        const u64 blockBytes = u64(rowBytes) * rbH;
        BufferDesc rbd{};
        rbd.size = blockBytes * 2;
        rbd.memoryUsage = GPUMemoryUsage::Readback;
        auto rb = dev.CreateBuffer(rbd);
        require(rb != handles::INVALID_RESOURCE, "Create readback");

        BufferTextureCopyRegion rDir{};
        rDir.bufferOffset = 0;
        rDir.bufferRowLength = rowBytes / 8;
        rDir.bufferImageHeight = rbH;
        rDir.imageOffset = {s32(width / 2 - 2), s32(height / 2 - 2), 0};
        rDir.imageExtent = {rbW, rbH, 1};
        cmd->CopyTextureToBuffer(directTex, rb, &rDir, 1);

        BufferTextureCopyRegion rInd{};
        rInd.bufferOffset = blockBytes;
        rInd.bufferRowLength = rowBytes / 8;
        rInd.bufferImageHeight = rbH;
        rInd.imageOffset = {s32(worldGI.ReconstructWidth() / 2 - 2), s32(worldGI.ReconstructHeight() / 2 - 2), 0};
        rInd.imageExtent = {rbW, rbH, 1};
        cmd->CopyTextureToBuffer(worldGI.BounceIrradianceTexture(), rb, &rInd, 1);

        require(cmd->End(), "End cmd");
        QueueSubmitInfo submit{};
        submit.cmdBuffer = cmdH;
        require(dev.Submit(submit), "Submit");
        require(cmd->WaitForCompletion(), "WaitForCompletion");
        dev.DestroyCommandBuffer(cmdH);

        const auto* mapped = static_cast<const u8*>(dev.MapBuffer(rb, 0, blockBytes * 2));
        require(mapped != nullptr, "Map readback");

        auto avgBlock = [&](u64 baseOff) -> std::array<float, 3> {
            double sum[3]{0, 0, 0};
            for (u32 y = 0; y < rbH; ++y) {
                const u16* row = reinterpret_cast<const u16*>(mapped + baseOff + u64(y) * rowBytes);
                for (u32 x = 0; x < rbW; ++x) {
                    sum[0] += HalfToFloat(row[x * 4 + 0]);
                    sum[1] += HalfToFloat(row[x * 4 + 1]);
                    sum[2] += HalfToFloat(row[x * 4 + 2]);
                }
            }
            const double inv = 1.0 / double(rbW * rbH);
            return {float(sum[0] * inv), float(sum[1] * inv), float(sum[2] * inv)};
        };

        FrameSample out{};
        out.direct = avgBlock(0);
        out.indirectIrradiance = avgBlock(blockBytes);
        for (int k = 0; k < 3; ++k) {
            out.indirectRadiance[k] = out.indirectIrradiance[k] * centerAlbedo[k] / float(std::numbers::pi);
        }
        dev.UnmapBuffer(rb);
        dev.DestroyBuffer(rb);
        frameCounter++;
        return out;
    }
};

RenderLight MakeTwoRoomSpot(rhimath::v3 dir = {0.0f, 0.0f, 1.0f}) {
    const double ci = std::cos(20.0 * std::numbers::pi / 180.0);
    const double co = std::cos(30.0 * std::numbers::pi / 180.0);
    RenderLight spot{};
    spot.entityId = 5001;
    spot.type = LightType::Spot;
    spot.position = {-1.5f, 1.5f, -0.1f};
    spot.direction = dir;
    spot.color = {1.0f, 1.0f, 1.0f};
    spot.intensity = float(100.0 * std::numbers::pi * (2.0 - ci - co)); // exact 100 cd on axis
    spot.range = 0.0f;
    spot.innerCone = float(ci);
    spot.outerCone = float(co);
    spot.castShadow = true;
    spot.photometric = true;
    spot.shadowBias = 0.002f;
    return spot;
}

} // namespace

int main() {
    try {
        DeviceDesc dd{};
        dd.platform = RHIPlatform::Dawn;
        dd.enableValidation = true;
        dd.enableDebug = true;
        DawnDevice device(dd);
        require(device.Initialize(), "DawnDevice::Initialize failed");

        PRIMAL_LOG_STREAM(Info, "DawnWorldGI") << "adapter=" << device.GetInfo().deviceName
            << " software=" << device.IsSoftwareAdapter();

        if (DawnPressureProbe::Requested()) {
            DawnPressureProbe probe;
            std::ostringstream report;
            const bool passed = probe.Run(device, report, 0, [&] { return probe.DrawNative(); });
            std::printf("[DAWN_P7] %s\n", report.str().c_str());
            return passed ? 0 : 1;
        }
        if (DawnVTPageProbe::Requested()) {
            DawnVTPageProbe probe;
            std::ostringstream report;
            const bool passed = probe.Verify(device, report);
            std::printf("[DAWN_P6] %s\n", report.str().c_str());
            return passed ? 0 : 1;
        }

        const float grey = srgbToLinear(188);
        const std::array<float, 3> greyAlb{grey, grey, grey};
        const std::array<float, 3> redAlb{srgbToLinear(231), srgbToLinear(32), srgbToLinear(20)};
        constexpr double kCpuRefRed = 0.046228; // exact CPU area integral from two_room.py

        {
        TwoRoomHarness h(device, 1280, 720);
        h.Init(false);
        const auto spot = MakeTwoRoomSpot();
        h.worldGI.SetLights({&spot, 1}, 1.0f);

        if (DawnReceiverOverload::Requested()) {
            std::ostringstream report;
            const bool passed = h.worldGI.receiverOverload.Verify(h.worldGI, device, [&] {
                return h.RenderAndReadCenter({1.f, 1.f, -.251f}, {1.f, 0.f, -.25f}, greyAlb);
            }, report);
            std::printf("[DAWN_P5B] %s\n", report.str().c_str());
            return passed ? 0 : 1;
        }

        auto settle = [&](std::array<float, 3> eyeA, std::array<float, 3> targetA, std::array<float, 3> alb, u32 frames = 20) {
            const rhimath::v3 eye{eyeA[0], eyeA[1], eyeA[2]};
            const rhimath::v3 target{targetA[0], targetA[1], targetA[2]};
            h.worldGI.InvalidateBounceHistory();
            TwoRoomHarness::FrameSample s{};
            for (u32 i = 0; i < frames; ++i) s = h.RenderAndReadCenter(eye, target, alb);
            return s;
        };

        // 1. Onscreen corner grey floor (red wall visible)
        const auto onscreen = settle({2.0f, 1.0f, -1.6f}, {1.0f, 0.0f, -0.25f}, greyAlb, 20);
        // 2. Offscreen corner grey floor (red wall behind camera!)
        const auto offscreen = settle({1.0f, 1.0f, -0.251f}, {1.0f, 0.0f, -0.25f}, greyAlb, 20);
        // 3. Sealed control room
        const auto sealed = settle({5.0f, 0.8f, -0.8f}, {5.0f, 0.0f, 0.0f}, greyAlb, 16);
        // 4. Red wall direct panel
        const auto panel = settle({-1.5f, 1.5f, -1.3f}, {-1.5f, 1.5f, 1.9f}, redAlb, 4);

        const double onErr = (onscreen.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed;
        const double offErr = (offscreen.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed;
        const double onOffDiff = std::abs(onscreen.indirectRadiance[0] - offscreen.indirectRadiance[0]) / kCpuRefRed;

        std::printf("[DAWN_WORLD_GI] onscreen.indirect=(%.6f, %.6f, %.6f) err=%+.2f%% direct=(%.6f, %.6f, %.6f)\n",
                    onscreen.indirectRadiance[0], onscreen.indirectRadiance[1], onscreen.indirectRadiance[2], onErr * 100.0,
                    onscreen.direct[0], onscreen.direct[1], onscreen.direct[2]);
        std::printf("[DAWN_WORLD_GI] offscreen.indirect=(%.6f, %.6f, %.6f) err=%+.2f%% diff_vs_on=%.2f%%\n",
                    offscreen.indirectRadiance[0], offscreen.indirectRadiance[1], offscreen.indirectRadiance[2], offErr * 100.0, onOffDiff * 100.0);
        std::printf("[DAWN_WORLD_GI] sealed.indirect=(%.6f, %.6f, %.6f) sealed.direct=(%.6f, %.6f, %.6f)\n",
                    sealed.indirectRadiance[0], sealed.indirectRadiance[1], sealed.indirectRadiance[2],
                    sealed.direct[0], sealed.direct[1], sealed.direct[2]);
        std::printf("[DAWN_WORLD_GI] panel.direct=(%.6f, %.6f, %.6f) shadow_pages=%u\n",
                    panel.direct[0], panel.direct[1], panel.direct[2], h.worldGI.ActiveShadowPages());

        require(std::abs(onErr) <= 0.10, "onscreen indirect exceeded +/-10% of CPU ref 0.046228");
        require(std::abs(offErr) <= 0.10, "offscreen indirect exceeded +/-10% of CPU ref 0.046228");
        require(onOffDiff <= 0.05, "onscreen vs offscreen differed by >5%");
        require(onscreen.direct[0] < 1e-4f && onscreen.direct[1] < 1e-4f && onscreen.direct[2] < 1e-4f, "onscreen direct must be 0");
        require(sealed.direct[0] < 1e-4f && sealed.indirectRadiance[0] < 1e-4f, "sealed control room leaked light");
        require(std::abs(panel.direct[0] - 6.1875f) / 6.1875f <= 0.03f, "panel direct red mismatch");
        require(h.worldGI.ActiveShadowPages() == 1, "expected 1 active spot shadow page");

        const rhimath::v3 offEye{1.0f, 1.0f, -0.251f};
        const rhimath::v3 offTgt{1.0f, 0.0f, -0.25f};
        // 5. Dynamic door close & reopen (offscreen camera)
        const auto preDoor = settle({1.0f, 1.0f, -0.251f}, {1.0f, 0.0f, -0.25f}, greyAlb, 18);
        require(std::abs(preDoor.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10, "preDoor baseline mismatch");
        h.RebuildScene(true); // close door
        const auto doorClosedF0 = h.RenderAndReadCenter(offEye, offTgt, greyAlb);
        require(doorClosedF0.indirectRadiance[0] < 1e-4f, "door close did not drop indirect to 0 on F0");
        h.RebuildScene(false); // reopen door
        const auto doorReopenF0 = h.RenderAndReadCenter(offEye, offTgt, greyAlb);
        const auto doorReopenF1 = h.RenderAndReadCenter(offEye, offTgt, greyAlb);
        const bool reopenOnF0 = std::abs(doorReopenF0.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10;
        const bool reopenOnF1 = std::abs(doorReopenF1.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10;
        std::printf("[DAWN_WORLD_GI] door close_f0=%.6f reopen_f0=%.6f reopen_f1=%.6f\n",
                    doorClosedF0.indirectRadiance[0], doorReopenF0.indirectRadiance[0], doorReopenF1.indirectRadiance[0]);
        require(reopenOnF0 || reopenOnF1, "door reopen did not recover within 1 frame");

        // 6. Rotating spotlight dynamic response (turn away -> 0, turn back -> 0.0462)
        const auto spotAway = MakeTwoRoomSpot(rhimath::v3{0.0f, 0.0f, -1.0f});
        h.worldGI.SetLights({&spotAway, 1}, 1.0f);
        const auto rotAwayF0 = h.RenderAndReadCenter(offEye, offTgt, greyAlb);
        require(rotAwayF0.indirectRadiance[0] < 1e-4f, "rotating spot away did not zero bounce on F0");
        h.worldGI.SetLights({&spot, 1}, 1.0f);
        const auto rotBackF0 = h.RenderAndReadCenter(offEye, offTgt, greyAlb);
        const auto rotBackF1 = h.RenderAndReadCenter(offEye, offTgt, greyAlb);
        std::printf("[DAWN_WORLD_GI] spot_rotate away_f0=%.6f back_f0=%.6f back_f1=%.6f\n",
                    rotAwayF0.indirectRadiance[0], rotBackF0.indirectRadiance[0], rotBackF1.indirectRadiance[0]);
        require(std::abs(rotBackF0.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10 ||
                std::abs(rotBackF1.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10,
                "rotating spot back did not recover within 1 frame");

        // 7. Multi-light workset (Dir + Point + Spot + Rect simultaneously + local shadow atlas)
        std::vector<RenderLight> multi = MakeSponzaFourCornerLights();
        // Place lights inside room so we see multi-light direct + shadow pages cleanly
        multi[1].position = {-1.0f, 1.2f, 0.2f}; multi[1].intensity = 400.0f; multi[1].range = 8.0f; // Red Point (6 pages)
        multi[2] = spot; // White Spot (1 page)
        multi[3].position = {1.5f, 1.5f, 0.8f}; multi[3].direction = {0.0f, -1.0f, 0.0f};
        multi[3].rectangleRight = {1.0f, 0.0f, 0.0f}; multi[3].widthMeters = 1.0f; multi[3].heightMeters = 1.0f;
        multi[3].intensity = 500.0f; multi[3].range = 8.0f; // Blue Rect
        multi.resize(4); // Dir + Point + Spot + Rect = all 4 light types!
        h.worldGI.SetLights(multi, 1.0f);
        const auto multiSample = settle({1.0f, 1.0f, -0.251f}, {1.0f, 0.0f, -0.25f}, greyAlb, 8);
        std::printf("[DAWN_WORLD_GI] multi_light(4 types) direct=(%.4f, %.4f, %.4f) indirect=(%.4f, %.4f, %.4f) shadow_pages=%u\n",
                    multiSample.direct[0], multiSample.direct[1], multiSample.direct[2],
                    multiSample.indirectRadiance[0], multiSample.indirectRadiance[1], multiSample.indirectRadiance[2],
                    h.worldGI.ActiveShadowPages());
        const auto multiPages = h.worldGI.ActiveShadowPages();
        require(multiPages == 7, "expected 7 shadow pages (6 point + 1 spot)");
        require(multiSample.direct[2] > 0.1f, "expected nonzero blue rect direct illumination on floor");
        require(multiSample.indirectRadiance[0] > 0.01f, "expected nonzero multi-light indirect bounce");

        if (h.worldGI.grid.Auditing()) {
            std::ostringstream result;
            const bool ok = VerifyDawnWorldGrid(h.worldGI, device, [&] {
                return h.RenderAndReadCenter({1.f, 1.f, -.251f}, {1.f, 0.f, -.25f}, greyAlb);
            }, result);
            std::printf("[DAWN_P4] %s\n", result.str().c_str());
            require(ok && !device.IsSoftwareAdapter(), "WLG2 hardware query or lighting check failed");
        }
        require(!device.GetValidationErrorCount() && !device.IsDeviceLost(), "Dawn validation or device loss");
        std::printf("{\"passed\":true,\"suite\":\"DawnWorldGI\",\"tier\":\"%s\",\"max_storage_buffers\":%u,"
                    "\"onscreen_r\":%.6f,\"offscreen_r\":%.6f,\"sealed_r\":%.6f,\"panel_direct_r\":%.6f,"
                    "\"door_close_frames\":0,\"door_reopen_frames\":%d,\"multi_shadow_pages\":%u}\n",
                    h.worldGI.Tier().name, h.worldGI.Tier().maxStorageBuffersPerStage,
                    onscreen.indirectRadiance[0], offscreen.indirectRadiance[0],
                    sealed.indirectRadiance[0], panel.direct[0],
                    reopenOnF0 ? 0 : 1, multiPages);
        }
        device.Shutdown();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[FAIL] TestDawnWorldGI: " << e.what() << '\n';
        return 1;
    }
}

#else
int main() { return 0; }
#endif
