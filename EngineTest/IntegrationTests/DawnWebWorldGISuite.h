#pragma once
// Browser WebGPU (§7.4) real-hardware Dynamic GI verification & live interactive viewer.
// Runs in wasm.html?mode=12 using the exact same WorldLightsPipeline + WGSL shaders
// (<= 8 storage buffers/stage) as Dawn Native (§7.3):
//   - Two-Room onscreen & offscreen bounce vs CPU integral 0.046228
//   - Sealed control room leak check (must be 0)
//   - Dynamic door close/reopen response
//   - Rotating spotlight dynamic response
//   - 4-type multi-light workset (Dir + Point + Spot + Rect) + local shadow atlas
//   - Live interactive canvas rendering with real frame-time telemetry

#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU && defined(__EMSCRIPTEN__)

#include "DawnWorldGridVerification.h"
#include "DawnPressureProbe.h"
#include "DawnSponzaHalf.h"
#include "DawnSponzaFusion.h"
#include "DawnSponzaPostProcess.h"
#include "Engine/Platform/Platform.h"
#include <emscripten.h>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>

namespace primal::tests::dawn_web_gi {

using namespace primal::graphics;
using namespace primal::graphics::rhi;
using namespace primal::tests::dawn_sponza;
namespace rhimath = primal::graphics::rhi::math;

inline float HalfToFloat(u16 bits) {
    const u32 sign = u32(bits & 0x8000u) << 16u;
    const u32 exp  = (bits >> 10u) & 0x1fu;
    const u32 frac = bits & 0x03ffu;
    u32 outBits = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            outBits = sign;
        } else {
            u32 f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0u) { f <<= 1u; --e; }
            f &= 0x03ffu;
            outBits = sign | (u32(e + 127) << 23u) | (f << 13u);
        }
    } else if (exp == 31u) {
        outBits = sign | 0x7f800000u | (frac << 13u);
    } else {
        outBits = sign | ((exp + 112u) << 23u) | (frac << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &outBits, sizeof(out));
    return out;
}

inline float SrgbToLinear(u8 c) {
    const float v = float(c) / 255.0f;
    return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
}

struct BoxVertex {
    float px, py, pz;
    float nx, ny, nz;
    float u, v;
};

struct BoxSpec {
    const char* name;
    std::array<float, 3> lo;
    std::array<float, 3> hi;
    std::array<u8, 3> srgb;
};

inline const std::vector<BoxSpec>& TwoRoomBoxes() {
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

inline void MakeBoxMesh(const std::array<float, 3>& lo, const std::array<float, 3>& hi,
                        std::vector<BoxVertex>& verts, std::vector<u32>& indices, RHIMeshAsset& bvhMesh) {
    const float x0 = lo[0], y0 = lo[1], z0 = lo[2];
    const float x1 = hi[0], y1 = hi[1], z1 = hi[2];
    struct Face { float p[4][3]; float n[3]; };
    const Face faces[6] = {
        {{{x0,y0,z1},{x1,y0,z1},{x1,y1,z1},{x0,y1,z1}}, { 0, 0, 1}},
        {{{x1,y0,z0},{x0,y0,z0},{x0,y1,z0},{x1,y1,z0}}, { 0, 0,-1}},
        {{{x1,y0,z1},{x1,y0,z0},{x1,y1,z0},{x1,y1,z1}}, { 1, 0, 0}},
        {{{x0,y0,z0},{x0,y0,z1},{x0,y1,z1},{x0,y1,z0}}, {-1, 0, 0}},
        {{{x0,y1,z1},{x1,y1,z1},{x1,y1,z0},{x0,y1,z0}}, { 0, 1, 0}},
        {{{x0,y0,z0},{x1,y0,z0},{x1,y0,z1},{x0,y0,z1}}, { 0,-1, 0}},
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

inline RenderLight MakeTwoRoomSpot(rhimath::v3 dir = {0.0f, 0.0f, 1.0f}) {
    const double ci = std::cos(20.0 * std::numbers::pi / 180.0);
    const double co = std::cos(30.0 * std::numbers::pi / 180.0);
    RenderLight spot{};
    spot.entityId = 5001;
    spot.type = LightType::Spot;
    spot.position = {-1.5f, 1.5f, -0.1f};
    spot.direction = dir;
    spot.color = {1.0f, 1.0f, 1.0f};
    spot.intensity = float(100.0 * std::numbers::pi * (2.0 - ci - co));
    spot.range = 0.0f;
    spot.innerCone = float(ci);
    spot.outerCone = float(co);
    spot.castShadow = true;
    spot.photometric = true;
    spot.shadowBias = 0.002f;
    return spot;
}

class DawnWebWorldGISuite {
public:
    struct GBufferUniform {
        rhimath::m4x4 vp;
        float albedoRoughness[4];
        float metallicPad[4];
    };
    struct BoxGPU {
        ResourceHandle vb = handles::INVALID_RESOURCE;
        ResourceHandle ib = handles::INVALID_RESOURCE;
        ResourceHandle ubo = handles::INVALID_RESOURCE;
        DescriptorSetHandle set = handles::INVALID_DESCRIPTOR_SET;
        u32 indexCount = 0;
        std::array<float, 3> linearAlbedo{};
        std::shared_ptr<const ray_geometry::MeshBLAS> blas;
    };
    struct FrameSample {
        std::array<float, 3> direct{};
        std::array<float, 3> indirectRadiance{};
    };

    bool Initialize() {
        const auto initStart = std::chrono::steady_clock::now();
        width_ = 1280;
        height_ = 720;
        if (const char* wEnv = std::getenv("PRIMAL_WEBGPU_WIDTH"); wEnv && *wEnv) {
            const int v = std::atoi(wEnv);
            if (v > 0) width_ = static_cast<u32>(v);
        }
        if (const char* hEnv = std::getenv("PRIMAL_WEBGPU_HEIGHT"); hEnv && *hEnv) {
            const int v = std::atoi(hEnv);
            if (v > 0) height_ = static_cast<u32>(v);
        }
        platform::window_init_info wi{};
        wi.width = width_;
        wi.height = height_;
        window_ = platform::create_window(&wi);

        DeviceDesc dd{};
        dd.platform = RHIPlatform::Dawn;
        dd.enableDebug = true;
        dd.enableValidation = true;
        dd.maxFramesInFlight = 3;
        device_ = new DawnDevice(dd);
        if (!device_->Initialize()) return false;

        SwapChainDesc sc{};
        sc.window = window_.handle();
        sc.width = width_;
        sc.height = height_;
        sc.format = DataFormat::BGRA8_UNorm;
        sc.bufferCount = 3;
        swapchain_ = device_->CreateSwapChain(sc);
        if (!swapchain_) return false;
        pressureMode_ = DawnPressureProbe::Requested();
        if (pressureMode_) {
            const int seconds = EM_ASM_INT({
                return Number(new URLSearchParams(location.search).get("p7_seconds") || 600);
            });
            std::ostringstream report;
            const bool passed = pressure_.Run(*device_, report, seconds, [&] {
                const auto previous = liveFrame_;
                RenderLiveFrame();
                return liveFrame_ != previous;
            });
            if (!report.str().empty()) PublishReport(report.str());
            return passed;
        }
        vtMode_ = DawnVTPageProbe::Requested();
        if (vtMode_) {
            std::ostringstream report;
            const bool passed = vtProbe_.Verify(*device_, report);
            if (!report.str().empty()) PublishReport(report.str());
            return passed;
        }

        auto mkTex = [&](DataFormat fmt, TextureUsage usage) {
            TextureDesc td{};
            td.type = TextureType::Texture2D;
            td.size = {width_, height_, 1};
            td.format = fmt;
            td.usage = usage;
            return device_->CreateTexture(td);
        };
        depthTex_  = mkTex(DataFormat::D32_Float,    TextureUsage::DepthStencil | TextureUsage::ShaderResource | TextureUsage::CopySource);
        normalTex_ = mkTex(DataFormat::RGBA16_Float, TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource);
        ormTex_    = mkTex(DataFormat::RGBA16_Float, TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource);
        albedoTex_ = mkTex(DataFormat::RGBA16_Float, TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource);
        directTex_ = mkTex(DataFormat::RGBA16_Float, TextureUsage::UnorderedAccess | TextureUsage::ShaderResource | TextureUsage::CopySource);
        hdrTex_    = mkTex(DataFormat::RGBA16_Float, TextureUsage::UnorderedAccess | TextureUsage::ShaderResource | TextureUsage::RenderTarget | TextureUsage::CopySource);

        TextureDesc d1{};
        d1.type = TextureType::Texture2D;
        d1.size = {1, 1, 1};
        d1.format = DataFormat::RGBA16_Float;
        d1.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        blackTex_ = device_->CreateTexture(d1);
        const u16 zeroH[4]{0, 0, 0, 0};
        device_->UpdateTextureData(blackTex_, zeroH, 0, 0, 0, 1, 1, 1, 8);

        std::string src = LoadWGSLWithCommon("Engine/Graphics/Dawn/shaders/Lumen/WorldGBufferSimple.wgsl");
        if (src.empty()) return false;
        vs_ = device_->CreateShader(src.data(), src.size(), ShaderStage::Vertex, "gbuf_vs");
        fs_ = device_->CreateShader(src.data(), src.size(), ShaderStage::Pixel, "gbuf_fs");
        if (vs_ == handles::INVALID_SHADER || fs_ == handles::INVALID_SHADER) return false;

        DescriptorSetLayoutBinding b{0, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex | ShaderStage::Pixel, nullptr};
        gbufLayout_ = device_->CreateDescriptorSetLayout({1, &b});
        gbufPipeLayout_ = device_->CreatePipelineLayout({1, &gbufLayout_});
        GraphicsPipelineDesc gp{};
        gp.vertexShader = vs_;
        gp.pixelShader = fs_;
        gp.layout = gbufPipeLayout_;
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
        gbufPipe_ = device_->CreateGraphicsPipeline(gp);
        if (gbufPipe_ == handles::INVALID_PIPELINE) return false;

        tier_ = SelectDawnWorldGITier(*device_, true);
        if (!worldGI_.Initialize(*device_, width_, height_, depthTex_, normalTex_, ormTex_, albedoTex_,
                                 handles::INVALID_RESOURCE, directTex_, tier_)) return false;
        if (!fusion_.Initialize(*device_, width_, height_, hdrTex_)) return false;
        if (!postProcess_.Initialize(*device_, width_, height_)) return false;

        tone_.exposure = 0.8f;
        tone_.autoAdapt = 0.0f;
        tone_.key = 0.45f;
        tone_.contrast = 1.0f;
        tone_.saturation = 1.0f;
        tone_.vignette = 0.0f;
        tone_.bloomIntensity = 0.0f;

        RebuildScene(false);
        initCompileMs_ = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - initStart).count();
        RunVerificationAndPublish();
        // Leave scene in onscreen multi-light view for live interactive frames & visual screenshot
        RebuildScene(false);
        auto multi = MakeMultiLightWorkset();
        worldGI_.SetLights(multi, 1.0f);
        liveStart_ = std::chrono::steady_clock::now();
        return true;
    }

    void RenderLiveFrame() {
        if (!device_ || !swapchain_) return;
        const auto t0 = std::chrono::steady_clock::now();
        device_->BeginFrame();
        u32 imgIdx = 0;
        if (!swapchain_->AcquireNextImage(&imgIdx)) {
            device_->EndFrame();
            return;
        }
        ResourceHandle back = swapchain_->GetBackBuffer(imgIdx);
        if (vtMode_ || pressureMode_) {
            auto handle = device_->CreateCommandBuffer(CommandQueueType::Graphics);
            auto* cmd = device_->GetCommandBuffer(handle);
            cmd->Begin();
            (pressureMode_ ? pressure_.Current() : vtProbe_).Record(*cmd, back, width_, height_);
            FinishLiveFrame(cmd, handle, imgIdx, t0);
            return;
        }
        const rhimath::v3 eye{2.0f, 1.2f, -1.6f};
        const rhimath::v3 target{-0.6f, 1.0f, 1.2f};
        const rhimath::m4x4 vp = MakeCameraVP(eye, target);
        UploadBoxUniforms(vp);

        auto cmdH = device_->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = device_->GetCommandBuffer(cmdH);
        cmd->Begin();
        worldGI_.RecordLocalShadows(*cmd, frameCounter_, 12.0f, [&](DawnCommandBuffer& c) { DrawBoxes(c, false); });
        RecordGBuffer(*cmd);
        worldGI_.RecordLightingAndBounce(*cmd, frameCounter_, vp, eye, false, false);

        auto fin = Fusion::EmptyInputs();
        fin[Fusion::DDGI] = worldGI_.BounceIrradianceTexture();
        fin[Fusion::SPGI] = worldGI_.BounceIrradianceTexture();
        fin[Fusion::Albedo] = albedoTex_;
        fin[Fusion::Direct] = directTex_;
        fin[Fusion::ORM] = ormTex_;
        fin[Fusion::Specular] = blackTex_;
        fin[Fusion::Environment] = blackTex_;
        fin[Fusion::Visibility] = blackTex_;
        Fusion::Params fp{};
        fp.environment[0] = 0.0f; fp.environment[1] = 0.0f; fp.environment[3] = 0.0f;
        fusion_.Record(*cmd, liveFrame_, fin, fp);
        AdaptParameters adapt{};
        postProcess_.Record(*cmd, hdrTex_, back, liveFrame_, tone_, adapt);
        FinishLiveFrame(cmd, cmdH, imgIdx, t0);
    }

private:
    void FinishLiveFrame(DawnCommandBuffer* cmd, CommandBufferHandle cmdH, u32 imgIdx,
                         std::chrono::steady_clock::time_point t0) {
        cmd->End();

        QueueSubmitInfo submit{};
        submit.cmdBuffer = cmdH;
        device_->Submit(submit);
        swapchain_->Present(imgIdx);
        device_->DestroyCommandBuffer(cmdH);
        device_->EndFrame();

        const auto t1 = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        liveFrame_++;
        frameCounter_++;
        if (liveFrame_ > kWebGPULiveWarmupFrames) {
            liveMsSum_ += ms;
            liveMsCount_++;
        }
        if (liveFrame_ >= kWebGPULivePublishIntervalFrames &&
            (liveFrame_ % kWebGPULivePublishIntervalFrames) == 0u) {
            const double avgMs = liveMsCount_ ? (liveMsSum_ / double(liveMsCount_)) : ms;
            EM_ASM({
                var o = {};
                o.frames = $0;
                o.avgFrameMs = $1;
                o.fps = ($1 > 0) ? (1000.0 / $1) : 0;
                window.__PRIMAL_WEBGPU_LIVE = o;
            }, liveFrame_, avgMs);
        }
    }

    std::vector<RenderLight> MakeMultiLightWorkset() const {
        std::vector<RenderLight> multi = MakeSponzaFourCornerLights();
        multi[1].position = {-1.0f, 1.2f, 0.2f}; multi[1].intensity = 400.0f; multi[1].range = 8.0f;
        multi[2] = MakeTwoRoomSpot();
        multi[3].position = {1.5f, 1.5f, 0.8f}; multi[3].direction = {0.0f, -1.0f, 0.0f};
        multi[3].rectangleRight = {1.0f, 0.0f, 0.0f}; multi[3].widthMeters = 1.0f; multi[3].heightMeters = 1.0f;
        multi[3].intensity = 500.0f; multi[3].range = 8.0f;
        multi.resize(4);
        return multi;
    }

    rhimath::m4x4 MakeCameraVP(rhimath::v3 eye, rhimath::v3 target) const {
        const float aspect = float(width_) / float(height_);
        return rhimath::CreatePerspectiveMatrix(60.0f * float(std::numbers::pi / 180.0), aspect, 0.1f, 1000.0f) *
               rhimath::CreateLookAtMatrix(eye, target, {0.0f, 1.0f, 0.0f});
    }

    void UploadBoxUniforms(const rhimath::m4x4& vp) {
        for (auto& b : boxes_) {
            GBufferUniform u{};
            u.vp = vp;
            u.albedoRoughness[0] = b.linearAlbedo[0];
            u.albedoRoughness[1] = b.linearAlbedo[1];
            u.albedoRoughness[2] = b.linearAlbedo[2];
            u.albedoRoughness[3] = 0.8f;
            device_->UpdateBufferData(b.ubo, &u, sizeof(u));
        }
    }

    void DrawBoxes(DawnCommandBuffer& c, bool bindDesc) {
        const u64 zeroOff = 0;
        for (const auto& b : boxes_) {
            if (bindDesc) c.BindDescriptorSets(PipelineBindPoint::Graphics, gbufPipeLayout_, 0, 1, &b.set, 0, nullptr);
            c.BindVertexBuffers(0, 1, &b.vb, &zeroOff);
            c.BindIndexBuffer(b.ib, DataFormat::R32_UInt, 0);
            c.DrawIndexed(b.indexCount, 0, 0, 1, 0);
        }
    }

    void RecordGBuffer(DawnCommandBuffer& cmd) {
        RenderPassDesc rp{};
        rp.colorAttachments.resize(3);
        rp.colorAttachments[0] = {normalTex_, DataFormat::RGBA16_Float, LoadAction::Clear, StoreAction::Store, {{0.5f, 0.5f, 0.5f, 1.0f}}};
        rp.colorAttachments[1] = {ormTex_,    DataFormat::RGBA16_Float, LoadAction::Clear, StoreAction::Store, {{1.0f, 0.8f, 0.0f, 1.0f}}};
        rp.colorAttachments[2] = {albedoTex_, DataFormat::RGBA16_Float, LoadAction::Clear, StoreAction::Store, {{0.0f, 0.0f, 0.0f, 0.0f}}};
        rp.depthAttachment.texture = depthTex_;
        rp.depthAttachment.format = DataFormat::D32_Float;
        rp.depthAttachment.loadOp = LoadAction::Clear;
        rp.depthAttachment.storeOp = StoreAction::Store;
        rp.depthAttachment.clearValue.depth = 1.0f;
        rp.viewport = {{0, 0}, {float(width_), float(height_)}, 0, 1};
        rp.scissor = {{0, 0}, {width_, height_}};
        cmd.BeginRenderPass(rp);
        cmd.BindGraphicsPipeline(gbufPipe_);
        DrawBoxes(cmd, true);
        cmd.EndRenderPass();
    }

    void RebuildScene(bool doorClosed) {
        for (auto& b : boxes_) {
            if (b.set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(b.set);
            if (b.ubo != handles::INVALID_RESOURCE) device_->DestroyBuffer(b.ubo);
            if (b.vb != handles::INVALID_RESOURCE) device_->DestroyBuffer(b.vb);
            if (b.ib != handles::INVALID_RESOURCE) device_->DestroyBuffer(b.ib);
        }
        boxes_.clear();
        std::vector<ray_geometry::InstanceInput> instances;
        std::vector<WorldLightsPipeline::BounceOwnerMaterial> ownerMats;
        for (const auto& spec : TwoRoomBoxes()) {
            if (std::strcmp(spec.name, "door") == 0 && !doorClosed) continue;
            std::vector<BoxVertex> verts;
            std::vector<u32> inds;
            RHIMeshAsset bvhMesh{};
            MakeBoxMesh(spec.lo, spec.hi, verts, inds, bvhMesh);

            BoxGPU gpu{};
            gpu.linearAlbedo = {SrgbToLinear(spec.srgb[0]), SrgbToLinear(spec.srgb[1]), SrgbToLinear(spec.srgb[2])};
            gpu.indexCount = static_cast<u32>(inds.size());

            BufferDesc vbd{}; vbd.size = verts.size() * sizeof(BoxVertex); vbd.type = BufferType::Vertex;
            vbd.memoryUsage = GPUMemoryUsage::Static; vbd.bindFlags = u32(BufferUsageFlags::Vertex);
            gpu.vb = device_->CreateBuffer(vbd);
            device_->UpdateBufferData(gpu.vb, verts.data(), vbd.size);

            BufferDesc ibd{}; ibd.size = inds.size() * sizeof(u32); ibd.type = BufferType::Index;
            ibd.memoryUsage = GPUMemoryUsage::Static; ibd.bindFlags = u32(BufferUsageFlags::Index);
            gpu.ib = device_->CreateBuffer(ibd);
            device_->UpdateBufferData(gpu.ib, inds.data(), ibd.size);

            BufferDesc ubd{}; ubd.size = sizeof(GBufferUniform); ubd.type = BufferType::Constant;
            ubd.memoryUsage = GPUMemoryUsage::Dynamic;
            gpu.ubo = device_->CreateBuffer(ubd);
            gpu.set = device_->CreateDescriptorSet({gbufLayout_});
            DescriptorBufferInfo bi{gpu.ubo, 0, sizeof(GBufferUniform)};
            WriteDescriptorSet w{gpu.set, 0, 0, 1, DescriptorType::UniformBuffer, nullptr, &bi};
            device_->UpdateDescriptorSets(1, &w);

            gpu.blas = ray_geometry::BuildMeshBLAS(bvhMesh);
            const u32 ownerId = static_cast<u32>(ownerMats.size());
            instances.push_back({gpu.blas, rhimath::MatrixIdentity(), ownerId});
            WorldLightsPipeline::BounceOwnerMaterial mat{};
            mat.albedoFlags[0] = gpu.linearAlbedo[0];
            mat.albedoFlags[1] = gpu.linearAlbedo[1];
            mat.albedoFlags[2] = gpu.linearAlbedo[2];
            ownerMats.push_back(mat);
            boxes_.push_back(std::move(gpu));
        }
        ray_geometry::SceneBVH scene;
        scene.Build(instances);
        worldGI_.UpdateGeometry(scene, ownerMats);
    }

    void WarmupPipelines(rhimath::v3 eye, rhimath::v3 target, double& stage1Ms, double& bounceWarmupMs) {
        const rhimath::m4x4 vp = MakeCameraVP(eye, target);
        UploadBoxUniforms(vp);

        // Stage 1: warm up local shadow raster, GBuffer raster, and deferred lighting
        // compute pipeline without running the heavy multi-sample bounce pass yet.
        const auto s1Start = std::chrono::steady_clock::now();
        bool stage1Ok = false;
        {
            auto cmdH = device_->CreateCommandBuffer(CommandQueueType::Graphics);
            auto* cmd = device_->GetCommandBuffer(cmdH);
            cmd->Begin();
            worldGI_.RecordLocalShadows(*cmd, frameCounter_, 12.0f, [&](DawnCommandBuffer& c) { DrawBoxes(c, false); });
            RecordGBuffer(*cmd);
            worldGI_.RecordLightingAndBounce(*cmd, frameCounter_, vp, eye, false, false,
                                             {0.5f, -0.7f, 0.3f}, {1.0f, 0.96f, 0.90f}, false);
            cmd->End();
            QueueSubmitInfo submit{}; submit.cmdBuffer = cmdH;
            device_->Submit(submit);
            stage1Ok = cmd->WaitForCompletionWithTimeout(kDawnWarmupQueueWaitTimeoutMs);
            device_->DestroyCommandBuffer(cmdH);
            frameCounter_++;
        }
        stage1Ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - s1Start).count();

        // Stage 2: warm up WorldBounceReference & WorldBounceReconstruct compute PSOs
        // with a minimal 1x1x1, 1-sample dispatch so cold driver compilation completes
        // before the first full MeasureFrame submission.
        const auto s2Start = std::chrono::steady_clock::now();
        bool bounceOk = false;
        if (!device_->IsDeviceLost()) {
            auto cmdH = device_->CreateCommandBuffer(CommandQueueType::Graphics);
            auto* cmd = device_->GetCommandBuffer(cmdH);
            cmd->Begin();
            worldGI_.RecordBounceWarmup(*cmd, frameCounter_, vp);
            cmd->End();
            QueueSubmitInfo submit{}; submit.cmdBuffer = cmdH;
            device_->Submit(submit);
            bounceOk = cmd->WaitForCompletionWithTimeout(kDawnWarmupQueueWaitTimeoutMs);
            device_->DestroyCommandBuffer(cmdH);
            frameCounter_++;
        }
        bounceWarmupMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - s2Start).count();

        worldGI_.InvalidateBounceHistory();
        std::printf("[WEBGPU_WORLD_GI_TIMING] tier=%s phase=warmup init_compile_ms=%.2f warmup_stage1_ms=%.2f warmup_bounce_ms=%.2f warmup_total_ms=%.2f stage1_ok=%d bounce_ok=%d\n",
                    tier_.name, initCompileMs_, stage1Ms, bounceWarmupMs, stage1Ms + bounceWarmupMs,
                    stage1Ok ? 1 : 0, bounceOk ? 1 : 0);
    }

    FrameSample MeasureFrame(rhimath::v3 eye, rhimath::v3 target, std::array<float, 3> centerAlbedo) {
        const auto frameStart = std::chrono::steady_clock::now();
        const rhimath::m4x4 vp = MakeCameraVP(eye, target);
        UploadBoxUniforms(vp);

        auto cmdH = device_->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = device_->GetCommandBuffer(cmdH);
        cmd->Begin();
        worldGI_.RecordLocalShadows(*cmd, frameCounter_, 12.0f, [&](DawnCommandBuffer& c) { DrawBoxes(c, false); });
        RecordGBuffer(*cmd);
        const bool recorded = worldGI_.RecordLightingAndBounce(*cmd, frameCounter_, vp, eye, false, false);

        const u32 rbW = 4, rbH = 4, rowBytes = 256;
        const u64 blockBytes = u64(rowBytes) * rbH;
        BufferDesc rbd{}; rbd.size = blockBytes * 2; rbd.memoryUsage = GPUMemoryUsage::Readback;
        auto rb = device_->CreateBuffer(rbd);

        BufferTextureCopyRegion rDir{};
        rDir.bufferOffset = 0; rDir.bufferRowLength = rowBytes / 8; rDir.bufferImageHeight = rbH;
        rDir.imageOffset = {s32(width_ / 2 - 2), s32(height_ / 2 - 2), 0}; rDir.imageExtent = {rbW, rbH, 1};
        cmd->CopyTextureToBuffer(directTex_, rb, &rDir, 1);

        BufferTextureCopyRegion rInd{};
        rInd.bufferOffset = blockBytes; rInd.bufferRowLength = rowBytes / 8; rInd.bufferImageHeight = rbH;
        rInd.imageOffset = {s32(worldGI_.ReconstructWidth() / 2 - 2), s32(worldGI_.ReconstructHeight() / 2 - 2), 0};
        rInd.imageExtent = {rbW, rbH, 1};
        cmd->CopyTextureToBuffer(worldGI_.BounceIrradianceTexture(), rb, &rInd, 1);

        cmd->End();
        QueueSubmitInfo submit{}; submit.cmdBuffer = cmdH;
        device_->Submit(submit);
        const bool completed = cmd->WaitForCompletion();
        device_->DestroyCommandBuffer(cmdH);

        const double frameMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - frameStart).count();
        if (!firstFrameRecorded_) {
            firstFrameRecorded_ = true;
            firstFrameMs_ = frameMs;
            std::printf("[WEBGPU_WORLD_GI_TIMING] tier=%s phase=first_frame first_frame_ms=%.2f completed=%d\n",
                        tier_.name, firstFrameMs_, completed ? 1 : 0);
        } else {
            steadyFrameMsSum_ += frameMs;
            if (frameMs > steadyFrameMsMax_) steadyFrameMsMax_ = frameMs;
            steadyFrameCount_++;
        }

        if (!recorded || !completed || device_->IsDeviceLost()) {
            device_->DestroyBuffer(rb);
            return {};
        }

        const auto* mapped = static_cast<const u8*>(device_->MapBuffer(rb, 0, blockBytes * 2));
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
            return {float(sum[0] / 16.0), float(sum[1] / 16.0), float(sum[2] / 16.0)};
        };
        FrameSample out{};
        if (mapped) {
            out.direct = avgBlock(0);
            auto irr = avgBlock(blockBytes);
            for (int k = 0; k < 3; ++k) out.indirectRadiance[k] = irr[k] * centerAlbedo[k] / float(std::numbers::pi);
            device_->UnmapBuffer(rb);
        }
        device_->DestroyBuffer(rb);
        frameCounter_++;
        return out;
    }

    void RunVerificationAndPublish() {
        const float grey = SrgbToLinear(188);
        const std::array<float, 3> greyAlb{grey, grey, grey};
        const std::array<float, 3> redAlb{SrgbToLinear(231), SrgbToLinear(32), SrgbToLinear(20)};
        constexpr double kCpuRefRed = 0.046228;

        const auto spot = MakeTwoRoomSpot();
        worldGI_.SetLights({&spot, 1}, 1.0f);

        firstFrameRecorded_ = false;
        firstFrameMs_ = 0.0;
        steadyFrameMsSum_ = 0.0;
        steadyFrameMsMax_ = 0.0;
        steadyFrameCount_ = 0;
        double warmupStage1Ms = 0.0;
        double warmupBounceMs = 0.0;
        WarmupPipelines({2.0f, 1.0f, -1.6f}, {1.0f, 0.0f, -0.25f}, warmupStage1Ms, warmupBounceMs);

        if (DawnReceiverOverload::Requested()) {
            std::ostringstream report;
            worldGI_.receiverOverload.Verify(worldGI_, *device_, [&] {
                return MeasureFrame({1.f, 1.f, -.251f}, {1.f, 0.f, -.25f}, greyAlb);
            }, report);
            PublishReport(report.str());
            return;
        }

        auto settle = [&](rhimath::v3 eye, rhimath::v3 target, std::array<float, 3> alb, u32 n) {
            worldGI_.InvalidateBounceHistory();
            FrameSample s{};
            for (u32 i = 0; i < n; ++i) {
                if (device_->IsDeviceLost()) break;
                s = MeasureFrame(eye, target, alb);
            }
            return s;
        };

        const auto onscreen = settle({2.0f, 1.0f, -1.6f}, {1.0f, 0.0f, -0.25f}, greyAlb, 18);
        const auto offscreen = settle({1.0f, 1.0f, -0.251f}, {1.0f, 0.0f, -0.25f}, greyAlb, 18);
        const auto sealed = settle({5.0f, 0.8f, -0.8f}, {5.0f, 0.0f, 0.0f}, greyAlb, 8);
        const auto panel = settle({-1.5f, 1.5f, -1.3f}, {-1.5f, 1.5f, 1.9f}, redAlb, 2);

        const rhimath::v3 offEye{1.0f, 1.0f, -0.251f};
        const rhimath::v3 offTgt{1.0f, 0.0f, -0.25f};
        settle(offEye, offTgt, greyAlb, 18);
        RebuildScene(true);
        const auto doorClosedF0 = MeasureFrame(offEye, offTgt, greyAlb);
        RebuildScene(false);
        const auto doorReopenF0 = MeasureFrame(offEye, offTgt, greyAlb);
        const auto doorReopenF1 = MeasureFrame(offEye, offTgt, greyAlb);

        const auto spotAway = MakeTwoRoomSpot({0.0f, 0.0f, -1.0f});
        worldGI_.SetLights({&spotAway, 1}, 1.0f);
        const auto rotAwayF0 = MeasureFrame(offEye, offTgt, greyAlb);
        worldGI_.SetLights({&spot, 1}, 1.0f);
        const auto rotBackF0 = MeasureFrame(offEye, offTgt, greyAlb);
        const auto rotBackF1 = MeasureFrame(offEye, offTgt, greyAlb);

        auto multi = MakeMultiLightWorkset();
        worldGI_.SetLights(multi, 1.0f);
        const auto multiSample = settle(offEye, offTgt, greyAlb, 6);

        const double onErr = (onscreen.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed * 100.0;
        const double offErr = (offscreen.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed * 100.0;
        const bool passOn = std::abs(onErr) <= 10.0 && onscreen.direct[0] < 1e-4f;
        const bool passOff = std::abs(offErr) <= 10.0;
        const bool passSealed = sealed.direct[0] < 1e-4f && sealed.indirectRadiance[0] < 1e-4f;
        const bool passDoor = doorClosedF0.indirectRadiance[0] < 1e-4f &&
            (std::abs(doorReopenF0.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10 ||
             std::abs(doorReopenF1.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10);
        const bool passRot = rotAwayF0.indirectRadiance[0] < 1e-4f &&
            (std::abs(rotBackF0.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10 ||
             std::abs(rotBackF1.indirectRadiance[0] - kCpuRefRed) / kCpuRefRed <= 0.10);
        const bool passMulti = worldGI_.ActiveShadowPages() == 7 && multiSample.direct[2] > 0.1f && multiSample.indirectRadiance[0] > 0.01f;
        const bool allPass = passOn && passOff && passSealed && passDoor && passRot && passMulti;

        const double warmupTotalMs = warmupStage1Ms + warmupBounceMs;
        const double steadyAvgMs = steadyFrameCount_ ? (steadyFrameMsSum_ / double(steadyFrameCount_)) : 0.0;
        std::printf("[WEBGPU_WORLD_GI_TIMING] tier=%s phase=summary init_compile_ms=%.2f warmup_stage1_ms=%.2f warmup_bounce_ms=%.2f warmup_total_ms=%.2f first_frame_ms=%.2f steady_frame_avg_ms=%.2f steady_frame_max_ms=%.2f steady_frames=%u\n",
                    tier_.name, initCompileMs_, warmupStage1Ms, warmupBounceMs, warmupTotalMs,
                    firstFrameMs_, steadyAvgMs, steadyFrameMsMax_, steadyFrameCount_);

        std::ostringstream json;
        json << "{"
             << "\"passed\":" << (allPass ? "true" : "false") << ","
             << "\"tier\":\"" << tier_.name << "\","
             << "\"timings\":{"
               << "\"initCompileMs\":" << initCompileMs_ << ","
               << "\"warmupStage1Ms\":" << warmupStage1Ms << ","
               << "\"warmupBounceMs\":" << warmupBounceMs << ","
               << "\"warmupTotalMs\":" << warmupTotalMs << ","
               << "\"firstFrameMs\":" << firstFrameMs_ << ","
               << "\"steadyFrameAvgMs\":" << steadyAvgMs << ","
               << "\"steadyFrameMaxMs\":" << steadyFrameMsMax_ << ","
               << "\"steadyFrameCount\":" << steadyFrameCount_
             << "},"
             << "\"limits\":{"
               << "\"maxStorageBuffersPerShaderStage\":" << tier_.maxStorageBuffersPerStage << ","
               << "\"maxStorageTexturesPerShaderStage\":" << tier_.maxStorageTexturesPerStage << ","
               << "\"maxStorageBufferBindingSize\":" << tier_.maxStorageBufferBindingSize << ","
               << "\"maxTextureDimension2D\":" << tier_.maxTextureDimension2D
             << "},"
             << "\"capabilityFallback\":" << (tier_.storageTextures8SlotFallback ? "true" : "false") << ","
             << "\"storageTextures8SlotSupported\":" << (tier_.storageTextures8SlotSupported ? "true" : "false") << ","
             << "\"config\":{"
               << "\"shadowPageSide\":" << tier_.shadowPageSide << ","
               << "\"rectSamples\":" << (tier_.rectSampleSide * tier_.rectSampleSide) << ","
               << "\"bounceSamples\":" << tier_.bounceSamples << ","
               << "\"bounceSpacing\":" << tier_.bounceSpacing
             << "},"
             << "\"cpuRefRed\":" << kCpuRefRed << ","
             << "\"onscreenR\":" << onscreen.indirectRadiance[0] << ","
             << "\"onscreenErrPct\":" << onErr << ","
             << "\"offscreenR\":" << offscreen.indirectRadiance[0] << ","
             << "\"offscreenErrPct\":" << offErr << ","
             << "\"sealedR\":" << sealed.indirectRadiance[0] << ","
             << "\"panelDirectR\":" << panel.direct[0] << ","
             << "\"doorCloseF0\":" << doorClosedF0.indirectRadiance[0] << ","
             << "\"doorReopenF0\":" << doorReopenF0.indirectRadiance[0] << ","
             << "\"doorReopenF1\":" << doorReopenF1.indirectRadiance[0] << ","
             << "\"rotAwayF0\":" << rotAwayF0.indirectRadiance[0] << ","
             << "\"rotBackF0\":" << rotBackF0.indirectRadiance[0] << ","
             << "\"rotBackF1\":" << rotBackF1.indirectRadiance[0] << ","
             << "\"multiDirectB\":" << multiSample.direct[2] << ","
             << "\"multiIndirectR\":" << multiSample.indirectRadiance[0] << ","
             << "\"multiShadowPages\":" << worldGI_.ActiveShadowPages();
        if (worldGI_.grid.Auditing()) {
            json << ",\"p4\":";
            VerifyDawnWorldGrid(worldGI_, *device_, [&] {
                return MeasureFrame(offEye, offTgt, greyAlb);
            }, json);
        }
        json << "}";
        PublishReport(json.str());
    }

    static void PublishReport(const std::string& payload) {
        std::printf("[WEBGPU_WORLD_GI_REPORT] %s\n", payload.c_str());
        EM_ASM({
            window.__PRIMAL_WEBGPU_GI_REPORT = JSON.parse(UTF8ToString($0));
        }, payload.c_str());
    }

    bool pressureMode_ = false;
    DawnPressureProbe pressure_;
    bool vtMode_ = false;
    DawnVTPageProbe vtProbe_;
    platform::window window_;
    DawnDevice* device_ = nullptr;
    RHISwapChain* swapchain_ = nullptr;
    u32 width_ = 1280, height_ = 720;
    ResourceHandle depthTex_ = handles::INVALID_RESOURCE;
    ResourceHandle normalTex_ = handles::INVALID_RESOURCE;
    ResourceHandle ormTex_ = handles::INVALID_RESOURCE;
    ResourceHandle albedoTex_ = handles::INVALID_RESOURCE;
    ResourceHandle directTex_ = handles::INVALID_RESOURCE;
    ResourceHandle hdrTex_ = handles::INVALID_RESOURCE;
    ResourceHandle blackTex_ = handles::INVALID_RESOURCE;
    ShaderHandle vs_ = handles::INVALID_SHADER;
    ShaderHandle fs_ = handles::INVALID_SHADER;
    DescriptorSetLayoutHandle gbufLayout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    PipelineLayoutHandle gbufPipeLayout_ = handles::INVALID_PIPELINE_LAYOUT;
    PipelineHandle gbufPipe_ = handles::INVALID_PIPELINE;
    std::vector<BoxGPU> boxes_;
    DawnWorldGITier tier_{};
    WorldLightsPipeline worldGI_;
    Fusion fusion_;
    PostProcess postProcess_;
    ToneParameters tone_{};
    u32 frameCounter_ = 0;
    u32 liveFrame_ = 0;
    double liveMsSum_ = 0.0;
    u32 liveMsCount_ = 0;
    double initCompileMs_ = 0.0;
    bool firstFrameRecorded_ = false;
    double firstFrameMs_ = 0.0;
    double steadyFrameMsSum_ = 0.0;
    double steadyFrameMsMax_ = 0.0;
    u32 steadyFrameCount_ = 0;
    std::chrono::steady_clock::time_point liveStart_;
};

} // namespace primal::tests::dawn_web_gi

#endif // ENABLE_WEBGPU && __EMSCRIPTEN__
