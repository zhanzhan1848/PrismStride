#pragma once
// Frozen V5 multi-light world-space lighting, local shadow atlas, and 1-bounce
// dynamic GI pipeline for Dawn Native (§7.3) and Browser WebGPU Mode 11 (§7.4).
// Every shader strictly obeys the WebGPU 1.0 floor of <= 8 storage buffers/stage.

#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU

#include "Engine/Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include "Engine/Graphics/RHI/Platforms/Dawn/DawnCommandBuffer.h"
#include "Engine/Graphics/RHI/Core/RHIMath.h"
#include "Engine/Graphics/RenderView.h"
#include "Engine/Graphics/RHI/Utils/ShadowUtils.h"
#include "Engine/Graphics/Scene/WorldLightSnapshot.h"
#include "Engine/Graphics/Utilities/GeometryBVHStore.h"
#include "Engine/Common/CoreLogStream.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <numbers>
#include <sstream>
#include <string>
#include <vector>
#include <type_traits>
#include <cstddef>

namespace prism::tests::dawn_sponza {

using namespace prism::graphics;
using namespace prism::graphics::rhi;
namespace rhimath = prism::graphics::rhi::math;

// Shared browser WebGPU verification & live telemetry cadence (aligned between mode 11 & mode 12).
inline constexpr u32 kWebGPULiveWarmupFrames = 5u;
inline constexpr u32 kWebGPUReportSteadyFrames = 30u;
inline constexpr u32 kWebGPULivePublishIntervalFrames = 30u;

struct DawnWorldGITier {
    const char* name = "High";
    u32 maxStorageBuffersPerStage = 8;
    u32 maxStorageTexturesPerStage = 8;
    u64 maxStorageBufferBindingSize = 128ull * 1024ull * 1024ull;
    u32 maxTextureDimension2D = 8192;
    u32 shadowPageSide = 256;    // 4x4 atlas = 1024x1024 (High) or 512x512 (Balanced/Constrained)
    u32 shadowPageBudget = 16;   // up to 16 local shadow pages
    u32 rectSampleSide = 8;      // 8x8 = 64 area samples (High), 4x4 = 16 (Balanced/Constrained)
    u32 bounceSamples = 256;     // frozen V5 default 256 spp
    u32 bounceSpacing = 64;      // frozen V5 64px tile -> 8px fine-field
    bool fineField = true;
    bool dynamicReconstruction = false; // Play has moving emitters even when the camera is still.
    bool storageTextures8SlotSupported = true;
    bool storageTextures8SlotFallback = false;
};

inline DawnWorldGITier SelectDawnWorldGITier(DawnDevice& device, bool interactiveBrowser = false) {
    DawnWorldGITier tier{};
    WGPULimits limits = WGPU_LIMITS_INIT;
    if (wgpuDeviceGetLimits(device.GetNativeDevice(), &limits) == WGPUStatus_Success) {
        tier.maxStorageBuffersPerStage = limits.maxStorageBuffersPerShaderStage;
        tier.maxStorageTexturesPerStage = limits.maxStorageTexturesPerShaderStage;
        tier.maxStorageBufferBindingSize = limits.maxStorageBufferBindingSize;
        tier.maxTextureDimension2D = limits.maxTextureDimension2D;
    }
    tier.storageTextures8SlotSupported =
        device.Supports8StorageTexturesPerStage() && tier.maxStorageTexturesPerStage >= 8;
    tier.storageTextures8SlotFallback = !tier.storageTextures8SlotSupported;
    const char* forcedTier = std::getenv("PRIMAL_DAWN_GI_TIER");
    if (forcedTier && std::strcmp(forcedTier, "constrained") == 0) {
        tier.name = "Constrained";
        tier.shadowPageSide = 128;
        tier.shadowPageBudget = 8;
        tier.rectSampleSide = 4;
        tier.bounceSamples = 64;
        tier.bounceSpacing = 64;
    } else if ((forcedTier && std::strcmp(forcedTier, "balanced") == 0) ||
               (interactiveBrowser && !(forcedTier && std::strcmp(forcedTier, "high") == 0))) {
        tier.name = "Balanced";
        tier.shadowPageSide = 128;
        tier.shadowPageBudget = 16;
        tier.rectSampleSide = 4;
        tier.bounceSamples = 128;
        tier.bounceSpacing = 64;
    } else if (tier.maxStorageBuffersPerStage <= 8 && tier.maxTextureDimension2D < 4096) {
        tier.name = "Constrained";
        tier.shadowPageSide = 128;
        tier.shadowPageBudget = 8;
        tier.rectSampleSide = 4;
        tier.bounceSamples = 64;
        tier.bounceSpacing = 64;
    }
    if (const char* s = std::getenv("PRIMAL_WORLD_BOUNCE_SAMPLES"); s && *s) {
        const u32 v = static_cast<u32>(std::atoi(s));
        // P0 tiers use 64/128/256/512; diagnostic runs may use lower spp (8/16/32).
        if (v == 8 || v == 16 || v == 32 || v == 64 || v == 128 || v == 256 || v == 512) {
            tier.bounceSamples = v;
        }
    }
    if (const char* sp = std::getenv("PRIMAL_WORLD_BOUNCE_SPACING"); sp && *sp) {
        const u32 v = static_cast<u32>(std::atoi(sp));
        if (v == 16 || v == 32 || v == 48 || v == 64) tier.bounceSpacing = v;
    }
    if (const char* pg = std::getenv("PRIMAL_LIGHT_SHADOW_PAGES"); pg && *pg) {
        tier.shadowPageBudget = std::min<u32>(16u, static_cast<u32>(std::max(0, std::atoi(pg))));
    }
    return tier;
}

inline std::string LoadWGSLWithCommon(const std::string& entryPath,
                                      const std::string& rootPrefix = "Engine/Graphics/Dawn/shaders/") {
    auto readAll = [](const std::string& p) -> std::string {
        std::ifstream f(p, std::ios::binary);
        if (!f.is_open()) return {};
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    };
    std::string src = readAll(entryPath);
    if (src.empty()) src = readAll("/" + entryPath);
    if (src.empty()) return {};
    const std::string needle = "// #include \"Lumen/WorldLightsCommon.wgsl\"";
    auto pos = src.find(needle);
    if (pos != std::string::npos) {
        std::string common = readAll(rootPrefix + "Lumen/WorldLightsCommon.wgsl");
        if (common.empty()) common = readAll("/" + rootPrefix + "Lumen/WorldLightsCommon.wgsl");
        if (common.empty()) return {};
        src.replace(pos, needle.size(), common);
    }
    return src;
}

// Parses the shared PRIMAL_TEST_LIGHT_FILE format (identical to Vulkan & Metal Sponza hosts):
//   dir   dx dy dz r g b intensity castShadow [photometric]
//   point px py pz r g b intensity range castShadow [photometric]
//   spot  px py pz dx dy dz r g b intensity range innerDeg outerDeg castShadow [photometric]
//   rect  px py pz dx dy dz rx ry rz width height r g b intensity range castShadow [nits] [twoSided]
inline std::vector<RenderLight> LoadWorldLightFile(const std::string& path) {
    std::vector<RenderLight> out;
    std::ifstream in(path);
    if (!in.is_open()) return out;
    std::string line;
    u32 nextId = 1001;
    while (std::getline(in, line)) {
        auto hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream ss(line);
        std::string kind;
        if (!(ss >> kind)) continue;
        RenderLight l{};
        l.entityId = nextId++;
        l.photometric = true;
        l.shadowBias = 0.002f;
        if (kind == "dir" || kind == "directional") {
            l.type = LightType::Directional;
            int shadow = 1, photo = 1;
            float dx, dy, dz, r, g, b;
            if (!(ss >> dx >> dy >> dz >> r >> g >> b >> l.intensity)) continue;
            l.direction = {dx, dy, dz};
            l.color = {r, g, b};
            if (ss >> shadow) l.castShadow = (shadow != 0);
            if (ss >> photo) l.photometric = (photo != 0);
            out.push_back(l);
        } else if (kind == "point") {
            l.type = LightType::Point;
            int shadow = 1, photo = 1;
            float px, py, pz, r, g, b;
            if (!(ss >> px >> py >> pz >> r >> g >> b >> l.intensity >> l.range)) continue;
            l.position = {px, py, pz};
            l.color = {r, g, b};
            if (ss >> shadow) l.castShadow = (shadow != 0);
            if (ss >> photo) l.photometric = (photo != 0);
            out.push_back(l);
        } else if (kind == "spot") {
            l.type = LightType::Spot;
            float innerDeg = 20.f, outerDeg = 35.f;
            int shadow = 1, photo = 1;
            float px, py, pz, dx, dy, dz, r, g, b;
            if (!(ss >> px >> py >> pz >> dx >> dy >> dz >> r >> g >> b >> l.intensity >> l.range
                     >> innerDeg >> outerDeg)) continue;
            l.position = {px, py, pz};
            l.direction = {dx, dy, dz};
            l.color = {r, g, b};
            l.innerCone = std::cos(innerDeg * float(std::numbers::pi / 180.0));
            l.outerCone = std::cos(outerDeg * float(std::numbers::pi / 180.0));
            if (ss >> shadow) l.castShadow = (shadow != 0);
            if (ss >> photo) l.photometric = (photo != 0);
            out.push_back(l);
        } else if (kind == "rect" || kind == "area") {
            l.type = LightType::Area;
            int shadow = 1, nits = 0, twoSided = 0;
            float px, py, pz, dx, dy, dz, rx, ry, rz, r, g, b;
            if (!(ss >> px >> py >> pz >> dx >> dy >> dz >> rx >> ry >> rz
                     >> l.widthMeters >> l.heightMeters >> r >> g >> b >> l.intensity >> l.range)) continue;
            l.position = {px, py, pz};
            l.direction = {dx, dy, dz};
            l.rectangleRight = {rx, ry, rz};
            l.color = {r, g, b};
            if (ss >> shadow) l.castShadow = (shadow != 0);
            if (ss >> nits) l.luminanceNits = (nits != 0);
            if (ss >> twoSided) l.twoSided = (twoSided != 0);
            out.push_back(l);
        }
    }
    return out;
}

// Built-in 4-corner Sponza daylight multi-light preset (identical to lights_4corners_daylight.txt)
inline std::vector<RenderLight> MakeSponzaFourCornerLights() {
    std::vector<RenderLight> lights;
    // 0: Daylight sun
    RenderLight sun{};
    sun.entityId = 1001;
    sun.type = LightType::Directional;
    sun.direction = {0.5f, -0.7f, 0.3f};
    sun.color = {1.0f, 0.96f, 0.90f};
    sun.intensity = 150.0f;
    sun.castShadow = true;
    sun.photometric = true;
    sun.shadowBias = 0.002f;
    lights.push_back(sun);

    // 1: NW Red Point light
    RenderLight nw{};
    nw.entityId = 1002;
    nw.type = LightType::Point;
    nw.position = {-9.5f, 2.2f, -3.5f};
    nw.color = {1.0f, 0.10f, 0.08f};
    nw.intensity = 5200.0f;
    nw.range = 10.0f;
    nw.castShadow = true;
    nw.photometric = true;
    nw.shadowBias = 0.002f;
    lights.push_back(nw);

    // 2: NE Green Spot light
    RenderLight ne{};
    ne.entityId = 1003;
    ne.type = LightType::Spot;
    ne.position = {9.5f, 3.0f, -3.5f};
    ne.direction = {-0.35f, -0.88f, 0.32f};
    ne.color = {0.10f, 1.0f, 0.22f};
    ne.intensity = 6500.0f;
    ne.range = 12.0f;
    ne.innerCone = std::cos(24.0f * float(std::numbers::pi / 180.0));
    ne.outerCone = std::cos(44.0f * float(std::numbers::pi / 180.0));
    ne.castShadow = true;
    ne.photometric = true;
    ne.shadowBias = 0.002f;
    lights.push_back(ne);

    // 3: SW Blue Area/Rect light
    RenderLight sw{};
    sw.entityId = 1004;
    sw.type = LightType::Area;
    sw.position = {-9.5f, 2.3f, 3.5f};
    sw.direction = {0.70f, -0.35f, -0.62f};
    sw.rectangleRight = {0.65f, 0.0f, 0.76f};
    sw.widthMeters = 1.6f;
    sw.heightMeters = 1.2f;
    sw.color = {0.10f, 0.35f, 1.0f};
    sw.intensity = 4200.0f;
    sw.range = 11.0f;
    sw.castShadow = true;
    sw.photometric = true;
    sw.luminanceNits = false;
    sw.twoSided = false;
    sw.shadowBias = 0.002f;
    lights.push_back(sw);

    // 4: SE Magenta Point light
    RenderLight se{};
    se.entityId = 1005;
    se.type = LightType::Point;
    se.position = {9.5f, 2.2f, 3.5f};
    se.color = {1.0f, 0.12f, 0.88f};
    se.intensity = 5200.0f;
    se.range = 10.0f;
    se.castShadow = true;
    se.photometric = true;
    se.shadowBias = 0.002f;
    lights.push_back(se);

    return lights;
}

class WorldLightsPipeline {
public:
    struct alignas(16) DeferredParams {
        rhimath::m4x4 inverseVP;
        float camera[4]{};
        float sunHint[4]{};   // xyz dir, w skyEnabled
        float sunColor[4]{};  // rgb color, w useCSMForSun0
        u32 atlasMeta[4]{};   // pageSide, cols=4, flags, pad
    };
    static_assert(sizeof(DeferredParams) == 128);

    struct alignas(16) ShadowPageGPU {
        rhimath::m4x4 vp;
        u32 owner[4]{}; // snapshot index, entityId, face, type
    };
    static_assert(sizeof(ShadowPageGPU) == 80);

    struct alignas(16) BounceOwnerMaterial {
        float albedoFlags[4]{};  // linear rgb, flags
        float emissiveMeta[4]{}; // linear emissive rgb, hasCardRange
        u32 cardRange[4]{};      // firstCard, endCard, 0, 0

        static BounceOwnerMaterial Diffuse(u32 rgb) {
            BounceOwnerMaterial m{};
            for (u32 k = 0; k < 3; ++k) m.albedoFlags[k] = float((rgb >> (8*k)) & 255u) / 255.f;
            return m;
        }
    };
    static_assert(sizeof(BounceOwnerMaterial) == 48);

    struct alignas(16) BounceView {
        rhimath::m4x4 inverseVP;
        float jitter[4]{}; // xy: raster jitter, z: first bounce tile row
        u32 counts[4]{}; // cards, owners, sampleCount, phaseFlags
        rhimath::m4x4 forward[16]{};
        float poses[16][4]{};
    };
    static_assert(sizeof(BounceView) == 96 + 16 * 80);

    WorldLightsPipeline() = default;
    WorldLightsPipeline(const WorldLightsPipeline&) = delete;
    WorldLightsPipeline& operator=(const WorldLightsPipeline&) = delete;
    ~WorldLightsPipeline() { Shutdown(); }

    bool Initialize(DawnDevice& device, u32 width, u32 height,
                    ResourceHandle depthTex, ResourceHandle normalTex,
                    ResourceHandle ormTex, ResourceHandle albedoTex,
                    ResourceHandle csmShadowTex, ResourceHandle directOutTex,
                    const DawnWorldGITier& tier,
                    ResourceHandle cardDepthTex = handles::INVALID_RESOURCE,
                    ResourceHandle cardAlbedoTex = handles::INVALID_RESOURCE,
                    ResourceHandle cardNormalTex = handles::INVALID_RESOURCE,
                    ResourceHandle cardsBuffer = handles::INVALID_RESOURCE,
                    u32 cardCount = 0) {
        if (device_ || !width || !height) return false;
        device_ = &device;
        width_ = width;
        height_ = height;
        tier_ = tier;
        gbuf_[0] = depthTex;
        gbuf_[1] = normalTex;
        gbuf_[2] = ormTex;
        gbuf_[3] = albedoTex;
        gbuf_[4] = csmShadowTex;
        directOut_ = directOutTex;
        cardCount_ = cardCount;

        // 1x1 dummy textures for optional CSM/Card bindings
        {
            TextureDesc td{};
            td.type = TextureType::Texture2D;
            td.size = {1, 1, 1};
            td.format = DataFormat::RGBA8_UNorm;
            td.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
            dummyWhite_ = device.CreateTexture(td);
            if (dummyWhite_ == handles::INVALID_RESOURCE) return false;
            const u8 white[4]{255, 255, 255, 255};
            device.UpdateTextureData(dummyWhite_, white, 0, 0, 0, 1, 1, 1, 4);

            td.format = DataFormat::RGBA16_Float;
            dummyCard_ = device.CreateTexture(td);
            if (dummyCard_ == handles::INVALID_RESOURCE) return false;
            const u16 zeroHalf[4]{0, 0, 0, 0};
            device.UpdateTextureData(dummyCard_, zeroHalf, 0, 0, 0, 1, 1, 1, 8);
        }
        if (gbuf_[4] == handles::INVALID_RESOURCE) gbuf_[4] = dummyWhite_;
        cardTex_[0] = (cardDepthTex != handles::INVALID_RESOURCE) ? cardDepthTex : dummyCard_;
        cardTex_[1] = (cardAlbedoTex != handles::INVALID_RESOURCE) ? cardAlbedoTex : dummyCard_;
        cardTex_[2] = (cardNormalTex != handles::INVALID_RESOURCE) ? cardNormalTex : dummyCard_;

        // Local Shadow Atlas (4x4 pages * pageSide)
        {
            const u32 atlasSide = tier_.shadowPageSide * 4u;
            TextureDesc td{};
            td.type = TextureType::Texture2D;
            td.size = {atlasSide, atlasSide, 1};
            td.format = DataFormat::D32_Float;
            td.usage = TextureUsage::DepthStencil | TextureUsage::ShaderResource | TextureUsage::CopySource;
            shadowAtlas_ = device.CreateTexture(td);
            if (shadowAtlas_ == handles::INVALID_RESOURCE) return false;

            // Shadow depth rasterizer (reuses SponzaShadowDepth.wgsl)
            std::string shadowSrc = LoadWGSLWithCommon("EngineTest/shaders/DawnWGSL/SponzaShadowDepth.wgsl");
            if (!shadowSrc.empty()) {
                shadowVs_ = device.CreateShader(shadowSrc.data(), shadowSrc.size(), ShaderStage::Vertex, "shadow_depth");
                if (shadowVs_ != handles::INVALID_SHADER) {
                    DescriptorSetLayoutBinding db{0, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex, nullptr};
                    shadowSetLayout_ = device.CreateDescriptorSetLayout({1, &db});
                    shadowPipeLayout_ = device.CreatePipelineLayout({1, &shadowSetLayout_});
                    GraphicsPipelineDesc gp{};
                    gp.vertexShader = shadowVs_;
                    gp.layout = shadowPipeLayout_;
                    gp.renderTargetCount = 0;
                    gp.depthStencilFormat = DataFormat::D32_Float;
                    gp.enableDepthTest = gp.enableDepthWrite = true;
                    gp.depthFunc = ComparisonFunc::Less;
                    gp.cullMode = CullMode::None;
                    gp.vertexAttributes.push_back({0, 0, DataFormat::RGB32_Float, 0});
                    gp.vertexBindings.push_back({0, 32, true});
                    shadowPipeline_ = device.CreateGraphicsPipeline(gp);
                    for (u32 p = 0; p < 16; ++p) {
                        BufferDesc bd{};
                        bd.size = 64;
                        bd.type = BufferType::Constant;
                        bd.memoryUsage = GPUMemoryUsage::Dynamic;
                        shadowPageVPBufs_[p] = device.CreateBuffer(bd);
                        shadowPageSets_[p] = device.CreateDescriptorSet({shadowSetLayout_});
                        DescriptorBufferInfo bi{shadowPageVPBufs_[p], 0, 64};
                        WriteDescriptorSet w{shadowPageSets_[p], 0, 0, 1, DescriptorType::UniformBuffer, nullptr, &bi};
                        device.UpdateDescriptorSets(1, &w);
                    }
                }
            }
        }

        // Linear clamp sampler
        {
            SamplerDesc sd{};
            sd.comparisonFunc = ComparisonFunc::Never;
            sd.minFilter = sd.magFilter = sd.mipFilter = FilterMode::Linear;
            sd.addressU = sd.addressV = sd.addressW = TextureAddressMode::Clamp;
            sampler_ = device.CreateSampler(sd);
            if (sampler_ == handles::INVALID_SAMPLER) return false;
        }

        // Shared Group 1 layout: worldLights + 4 BVH storage buffers (5 storage buffers total)
        {
            DescriptorSetLayoutBinding b[5]{};
            for (u32 i = 0; i < 5; ++i) {
                b[i] = {i, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
                b[i].readonly = true;
            }
            group1Layout_ = device.CreateDescriptorSetLayout({5, b});
            if (group1Layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
        }

        // Deferred multi-light compute pipeline (Group 0: 1 storage buffer + Group 1: 5 = 6 total)
        {
            std::string src = LoadWGSLWithCommon("Engine/Graphics/Dawn/shaders/Lumen/WorldDeferredLighting.wgsl");
            if (src.empty()) return false;
            deferredShader_ = device.CreateShader(src.data(), src.size(), ShaderStage::Compute, "world_deferred_direct");
            if (deferredShader_ == handles::INVALID_SHADER) return false;
            DescriptorSetLayoutBinding b[10]{};
            b[0] = {0, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute, nullptr};
            b[1] = {1, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            b[2] = {2, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            b[3] = {3, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            b[4] = {4, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            b[5] = {5, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute, nullptr};
            b[6] = {6, DescriptorType::Sampler, 1, ShaderStage::Compute, nullptr};
            b[7] = {7, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr};
            b[7].format = DataFormat::RGBA16_Float;
            b[8] = {8, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr};
            b[9] = {9, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
            b[9].readonly = true;
            deferredLayout0_ = device.CreateDescriptorSetLayout({10, b});
            DescriptorSetLayoutHandle layouts[] = {deferredLayout0_, group1Layout_};
            deferredPipeLayout_ = device.CreatePipelineLayout({2, layouts});
            ComputePipelineDesc cp{};
            cp.computeShader = deferredShader_;
            cp.layout = deferredPipeLayout_;
            cp.threadGroupSize = {8, 8, 1};
            deferredPipeline_ = device.CreateComputePipeline(cp);
            if (deferredPipeline_ == handles::INVALID_PIPELINE) return false;
        }

        // WorldBounceReference (Group 0: 3 storage buffers + Group 1: 5 = 8 total!)
        // and WorldBounceReconstruct (Group 0: 1 storage buffer = 1 total!)
        {
            std::string refSrc = LoadWGSLWithCommon("Engine/Graphics/Dawn/shaders/Lumen/WorldBounceReference.wgsl");
            std::string recSrc = LoadWGSLWithCommon("Engine/Graphics/Dawn/shaders/Lumen/WorldBounceReconstruct.wgsl");
            if (refSrc.empty() || recSrc.empty()) return false;
            bounceRefShader_ = device.CreateShader(refSrc.data(), refSrc.size(), ShaderStage::Compute, "world_bounce_reference");
            bounceRecShader_ = device.CreateShader(recSrc.data(), recSrc.size(), ShaderStage::Compute, "world_bounce_reconstruct");
            if (bounceRefShader_ == handles::INVALID_SHADER || bounceRecShader_ == handles::INVALID_SHADER) return false;

            DescriptorSetLayoutBinding bRef[10]{};
            bRef[0] = {0, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute, nullptr};
            bRef[1] = {1, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            bRef[2] = {2, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            bRef[2].unfilterableFloat = true; // cardDepth is R32Float (unfilterable in WebGPU)
            bRef[3] = {3, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            bRef[4] = {4, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            bRef[5] = {5, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr};
            bRef[5].format = DataFormat::RGBA16_Float;
            bRef[6] = {6, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr};
            bRef[7] = {7, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr}; bRef[7].readonly = true;
            bRef[8] = {8, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr}; bRef[8].readonly = true;
            bRef[9] = {9, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr}; bRef[9].readonly = false;
            bounceRefLayout0_ = device.CreateDescriptorSetLayout({10, bRef});
            DescriptorSetLayoutHandle refLayouts[] = {bounceRefLayout0_, group1Layout_};
            bounceRefPipeLayout_ = device.CreatePipelineLayout({2, refLayouts});
            ComputePipelineDesc cpRef{};
            cpRef.computeShader = bounceRefShader_;
            cpRef.layout = bounceRefPipeLayout_;
            cpRef.threadGroupSize = {64, 1, 1};
            bounceRefPipeline_ = device.CreateComputePipeline(cpRef);
            if (bounceRefPipeline_ == handles::INVALID_PIPELINE) return false;

            DescriptorSetLayoutBinding bRec[6]{};
            bRec[0] = {0, DescriptorType::SampledDepthImage, 1, ShaderStage::Compute, nullptr};
            bRec[1] = {1, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            bRec[2] = {2, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
            bRec[3] = {3, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr};
            bRec[3].format = DataFormat::RGBA16_Float;
            bRec[4] = {4, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr};
            bRec[5] = {5, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr}; bRec[5].readonly = true;
            bounceRecLayout0_ = device.CreateDescriptorSetLayout({6, bRec});
            bounceRecPipeLayout_ = device.CreatePipelineLayout({1, &bounceRecLayout0_});
            ComputePipelineDesc cpRec{};
            cpRec.computeShader = bounceRecShader_;
            cpRec.layout = bounceRecPipeLayout_;
            cpRec.threadGroupSize = {8, 8, 1};
            bounceRecPipeline_ = device.CreateComputePipeline(cpRec);
            if (bounceRecPipeline_ == handles::INVALID_PIPELINE) return false;

            gridW_ = std::max(1u, (width_ + tier_.bounceSpacing - 1u) / tier_.bounceSpacing);
            gridH_ = std::max(1u, (height_ + tier_.bounceSpacing - 1u) / tier_.bounceSpacing);
            recW_ = std::max(1u, (width_ + 3u) / 4u);
            recH_ = std::max(1u, (height_ + 3u) / 4u);

            TextureDesc td{};
            td.type = TextureType::Texture2D;
            td.format = DataFormat::RGBA16_Float;
            td.usage = TextureUsage::ShaderResource | TextureUsage::UnorderedAccess | TextureUsage::CopySource;
            td.size = {gridW_, gridH_, 1};
            bounceCoarse_ = device.CreateTexture(td);
            td.size = {recW_, recH_, 1};
            bounceReconstructed_ = device.CreateTexture(td);
            if (bounceCoarse_ == handles::INVALID_RESOURCE || bounceReconstructed_ == handles::INVALID_RESOURCE) return false;

            const u64 histElems = u64(gridW_) * gridH_ * (tier_.fineField ? 64u : 1u) * 16u;
            historyBytes_ = std::max<u64>(histElems * 32u, 64u);
            BufferDesc hd{};
            hd.size = historyBytes_;
            hd.type = BufferType::Raw;
            hd.memoryUsage = GPUMemoryUsage::Static;
            hd.bindFlags = static_cast<u32>(BufferUsageFlags::Storage | BufferUsageFlags::TransferDst);
            bounceHistory_ = device.CreateBuffer(hd);
            if (bounceHistory_ == handles::INVALID_RESOURCE) return false;
        }

        // Borrowed or dummy cards buffer
        if (cardsBuffer != handles::INVALID_RESOURCE && cardCount > 0) {
            cardsBuf_ = cardsBuffer;
            cardsBytes_ = u64(cardCount) * 64u;
            ownsCardsBuf_ = false;
        } else {
            BufferDesc cd{};
            cd.size = 64;
            cd.type = BufferType::Raw;
            cd.memoryUsage = GPUMemoryUsage::Static;
            cd.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
            cardsBuf_ = device.CreateBuffer(cd);
            ownsCardsBuf_ = true;
            cardsBytes_ = 64;
            const u8 zeros[64]{};
            device.UpdateBufferData(cardsBuf_, zeros, 64);
        }

        // Per-slot uniform/storage buffers & descriptor sets (3 frames in flight)
        for (u32 s = 0; s < 3; ++s) {
            BufferDesc bd{};
            bd.type = BufferType::Constant;
            bd.memoryUsage = GPUMemoryUsage::Dynamic;
            bd.size = sizeof(DeferredParams);
            slots_[s].deferredUbo = device.CreateBuffer(bd);
            bd.size = sizeof(BounceView);
            slots_[s].bounceUbo = device.CreateBuffer(bd);

            BufferDesc sd{};
            sd.type = BufferType::Raw;
            sd.memoryUsage = GPUMemoryUsage::Static;
            sd.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
            // Up to 256 world lights: 16 + 256 * 112 = 28688 bytes
            sd.size = 16u + 256u * sizeof(WorldLightRecord);
            slots_[s].lightsBuf = device.CreateBuffer(sd);
            sd.size = 16u * sizeof(ShadowPageGPU);
            slots_[s].shadowPagesBuf = device.CreateBuffer(sd);

            slots_[s].deferredSet0 = device.CreateDescriptorSet({deferredLayout0_});
            slots_[s].bounceRefSet0 = device.CreateDescriptorSet({bounceRefLayout0_});
            slots_[s].bounceRecSet0 = device.CreateDescriptorSet({bounceRecLayout0_});
            slots_[s].group1Set = device.CreateDescriptorSet({group1Layout_});

            if (slots_[s].deferredUbo == handles::INVALID_RESOURCE ||
                slots_[s].bounceUbo == handles::INVALID_RESOURCE ||
                slots_[s].lightsBuf == handles::INVALID_RESOURCE ||
                slots_[s].shadowPagesBuf == handles::INVALID_RESOURCE) return false;
        }

        InvalidateBounceHistory();
        ready_ = true;
        PRIMAL_LOG_STREAM(Info, "DawnWorldGI")
            << "tier=" << tier_.name
            << " maxStorageBuffers=" << tier_.maxStorageBuffersPerStage
            << " shadowPageSide=" << tier_.shadowPageSide
            << " rectSamples=" << (tier_.rectSampleSide * tier_.rectSampleSide)
            << " bounce=" << gridW_ << "x" << gridH_ << " (" << tier_.bounceSamples << "spp, spacing=" << tier_.bounceSpacing << ")";
        return true;
    }

    // Upload BVH + per-instance diffuse/emissive materials via queue (can be called again when a door moves!)
    bool UpdateGeometry(const ray_geometry::SceneBVH& scene,
                        std::span<const BounceOwnerMaterial> ownerMaterials) {
        if (!ready_ || scene.top.empty() || scene.bottom.empty() || scene.triangles.empty() || scene.instances.empty())
            return false;
        auto uploadOrRecreate = [&](ResourceHandle& handle, u64& cap, const void* data, u64 bytes) -> bool {
            const u64 need = std::max<u64>((bytes + 15u) & ~u64(15u), 64u);
            if (handle == handles::INVALID_RESOURCE || need > cap) {
                if (handle != handles::INVALID_RESOURCE) device_->DestroyBuffer(handle);
                BufferDesc bd{};
                bd.size = need;
                bd.type = BufferType::Raw;
                bd.memoryUsage = GPUMemoryUsage::Static;
                bd.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
                handle = device_->CreateBuffer(bd);
                cap = need;
            }
            if (handle == handles::INVALID_RESOURCE) return false;
            return device_->UpdateBufferData(handle, data, bytes);
        };
        if (!uploadOrRecreate(bvh_[0], bvhCap_[0], scene.top.data(), scene.top.size() * sizeof(ray_geometry::Node))) return false;
        if (!uploadOrRecreate(bvh_[1], bvhCap_[1], scene.bottom.data(), scene.bottom.size() * sizeof(ray_geometry::Node))) return false;
        if (!uploadOrRecreate(bvh_[2], bvhCap_[2], scene.triangles.data(), scene.triangles.size() * sizeof(ray_geometry::Triangle))) return false;
        if (!uploadOrRecreate(bvh_[3], bvhCap_[3], scene.instances.data(), scene.instances.size() * sizeof(ray_geometry::Instance))) return false;
        bvhBytes_[0] = scene.top.size() * sizeof(ray_geometry::Node);
        bvhBytes_[1] = scene.bottom.size() * sizeof(ray_geometry::Node);
        bvhBytes_[2] = scene.triangles.size() * sizeof(ray_geometry::Triangle);
        bvhBytes_[3] = scene.instances.size() * sizeof(ray_geometry::Instance);

        BounceOwnerMaterial fallbackMat{};
        fallbackMat.albedoFlags[0] = fallbackMat.albedoFlags[1] = fallbackMat.albedoFlags[2] = 0.8f;
        const void* matPtr = ownerMaterials.empty() ? &fallbackMat : ownerMaterials.data();
        const u64 matCount = ownerMaterials.empty() ? 1u : ownerMaterials.size();
        if (!uploadOrRecreate(ownersBuf_, ownersCap_, matPtr, matCount * sizeof(BounceOwnerMaterial))) return false;
        ownersBytes_ = matCount * sizeof(BounceOwnerMaterial);
        ownerCount_ = static_cast<u32>(matCount);
        geometryReady_ = true;
        geometryVersion_++;
        InvalidateBounceHistory();
        return true;
    }

    // Also allow binding externally-owned BVH buffers (e.g. from MeasuredGeometry in TestDawnSponza)
    bool BindExternalGeometry(const std::array<ResourceHandle, 4>& bvhHandles,
                              const std::array<u64, 4>& bvhSizes,
                              std::span<const BounceOwnerMaterial> ownerMaterials) {
        if (!ready_) return false;
        for (u32 i = 0; i < 4; ++i) {
            if (bvhHandles[i] == handles::INVALID_RESOURCE || bvhSizes[i] == 0) return false;
        }
        externalBvh_ = true;
        bvh_ = bvhHandles;
        bvhBytes_ = bvhSizes;
        BounceOwnerMaterial fallbackMat{};
        fallbackMat.albedoFlags[0] = fallbackMat.albedoFlags[1] = fallbackMat.albedoFlags[2] = 0.5f;
        const void* matPtr = ownerMaterials.empty() ? &fallbackMat : ownerMaterials.data();
        const u64 matCount = ownerMaterials.empty() ? 1u : ownerMaterials.size();
        const u64 need = std::max<u64>(matCount * sizeof(BounceOwnerMaterial), 64u);
        if (ownersBuf_ == handles::INVALID_RESOURCE || need > ownersCap_) {
            if (ownersBuf_ != handles::INVALID_RESOURCE) device_->DestroyBuffer(ownersBuf_);
            BufferDesc bd{};
            bd.size = need;
            bd.type = BufferType::Raw;
            bd.memoryUsage = GPUMemoryUsage::Static;
            bd.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
            ownersBuf_ = device_->CreateBuffer(bd);
            ownersCap_ = need;
        }
        if (ownersBuf_ == handles::INVALID_RESOURCE || !device_->UpdateBufferData(ownersBuf_, matPtr, matCount * sizeof(BounceOwnerMaterial)))
            return false;
        ownersBytes_ = matCount * sizeof(BounceOwnerMaterial);
        ownerCount_ = static_cast<u32>(matCount);
        geometryReady_ = true;
        geometryVersion_++;
        InvalidateBounceHistory();
        return true;
    }

    bool UpdateOwnerMaterial(u32 owner, const BounceOwnerMaterial& material) {
        return ready_ && owner < ownerCount_ &&
               device_->UpdateBufferData(ownersBuf_, &material, sizeof(material), owner * sizeof(material));
    }

    void SetLights(std::span<const RenderLight> lights, float legacyScale = 50.0f) {
        auto packed = PackWorldLights(lights, legacyScale);
        if (packed.size() > 256) packed.resize(256);
        // Play uses the mesh owner as the emitter ID. Exclude just that
        // shell for rays to its centre, keeping other orbs as occluders.
        if (tier_.dynamicReconstruction) for (auto& light : packed)
            if (light.cone_bias.z != 0.f && light.identity[0] < ownerCount_)
                light.cone_bias.w = float(light.identity[0] + 1u);
        const bool changed = (packed.size() != packedLights_.size()) ||
            (!packed.empty() && std::memcmp(packed.data(), packedLights_.data(), packed.size() * sizeof(WorldLightRecord)) != 0);
        packedLights_ = std::move(packed);
        if (changed) {
            lightsVersion_++;
            InvalidateBounceHistory();
        }
    }

    void InvalidateBounceHistory() {
        bounceEpoch_++;
        bouncePhaseCount_ = 0;
        for (u32 i = 0; i < 16; ++i) {
            historyValid_[i] = false;
            historyPoses_[i] = {0, 0, 0, 0};
        }
    }

    // Rasterize local shadow pages for shadow-casting Point/Spot lights into shadowAtlas_.
    template <typename DrawFn>
    bool RecordLocalShadows(DawnCommandBuffer& cmd, u32 /*frame*/, float sceneRadius, DrawFn&& drawFn) {
        activePages_.clear();
        if (!ready_ || shadowPipeline_ == handles::INVALID_PIPELINE || tier_.shadowPageBudget == 0) return true;

        for (u32 i = 0; i < packedLights_.size(); ++i) {
            const auto& l = packedLights_[i];
            if (!l.identity[2] || l.color_intensity.w <= 0.0f) continue;
            if (l.identity[1] != 1u && l.identity[1] != 2u) continue;
            const u32 count = (l.identity[1] == 1u) ? 6u : 1u;
            if (activePages_.size() + count > tier_.shadowPageBudget) continue;
            const prism::math::v3 pos{l.position_range.x, l.position_range.y, l.position_range.z};
            const float farPlane = (l.position_range.w > 0.1f) ? l.position_range.w : std::max(sceneRadius, 12.0f);
            prism::utl::vector<RenderView> views;
            if (count == 6) {
                utils::CreatePointShadowViews(pos, farPlane, tier_.shadowPageSide, views);
            } else {
                const prism::math::v3 dir{l.direction_outer.x, l.direction_outer.y, l.direction_outer.z};
                if (rhimath::Dot(dir, dir) < 1e-12f) continue;
                views.resize(1);
                utils::CreateSpotShadowView(pos, rhimath::Normalize(dir), l.direction_outer.w, farPlane, tier_.shadowPageSide, views[0]);
            }
            for (u32 f = 0; f < count; ++f) {
                ShadowPageGPU pg{};
                pg.vp = views[f].GetProjectionMatrix() * views[f].GetViewMatrix();
                pg.owner[0] = i;
                pg.owner[1] = l.identity[0];
                pg.owner[2] = f;
                pg.owner[3] = l.identity[1];
                activePages_.push_back(pg);
            }
        }
        if (activePages_.empty()) return true;

        const u32 side = tier_.shadowPageSide;
        for (u32 p = 0; p < activePages_.size(); ++p) {
            if (!device_->UpdateBufferData(shadowPageVPBufs_[p], &activePages_[p].vp, 64)) return false;
            const u32 cx = (p % 4u) * side;
            const u32 cy = (p / 4u) * side;
            RenderPassDesc rp{};
            rp.depthAttachment.texture = shadowAtlas_;
            rp.depthAttachment.format = DataFormat::D32_Float;
            rp.depthAttachment.loadOp = (p == 0) ? LoadAction::Clear : LoadAction::Load;
            rp.depthAttachment.storeOp = StoreAction::Store;
            rp.depthAttachment.clearValue.depth = 1.0f;
            rp.viewport = {{float(cx), float(cy)}, {float(side), float(side)}, 0.0f, 1.0f};
            rp.scissor = {{s32(cx), s32(cy)}, {side, side}};
            cmd.BeginRenderPass(rp);
            cmd.BindGraphicsPipeline(shadowPipeline_);
            cmd.BindDescriptorSets(PipelineBindPoint::Graphics, shadowPipeLayout_, 0, 1, &shadowPageSets_[p], 0, nullptr);
            drawFn(cmd);
            cmd.EndRenderPass();
        }
        return true;
    }

    // Record Deferred multi-light direct + WorldBounceReference + WorldBounceReconstruct
    // Complete each band before overwriting the slot's bounce uniform.
    // The ordinary renderer records a single dispatch and never waits here.
    template<class CompleteRows = std::nullptr_t>
    bool RecordLightingAndBounce(DawnCommandBuffer& cmd, u32 frame,
                                 const rhimath::m4x4& viewProj, const rhimath::v3& cameraPos,
                                 bool skyEnabled, bool useCSMForSun0,
                                 const rhimath::v3& sunDir = {0.5f, -0.7f, 0.3f},
                                 const rhimath::v3& sunColor = {1.0f, 0.96f, 0.90f},
                                 bool runBounce = true,
                                 std::array<float, 2> jitter = {0.0f, 0.0f},
                                 u32 batchRows = 0, CompleteRows completeRows = nullptr) {
        constexpr bool segmented = !std::is_same_v<CompleteRows, std::nullptr_t>;
        if (!ready_ || !geometryReady_ || (segmented ? (!runBounce || !batchRows || !gridH_) : batchRows != 0u)) return false;
        auto& slot = slots_[frame % 3];

        // 1. Pack & upload WorldLightsBuffer (16B header + N*112B records, padded >= 128B)
        const u32 count = static_cast<u32>(packedLights_.size());
        const u32 pages = static_cast<u32>(activePages_.size());
        const u32 header[4] = {
            kWorldLightRecordVersion,
            count,
            geometryReady_ ? 1u : 0u,
            (pages & 0xffffu) | ((tier_.rectSampleSide & 0xffffu) << 16u)
        };
        const u64 uploadBytes = std::max<u64>(16u + u64(count) * sizeof(WorldLightRecord), 128u);
        std::vector<u8> tableBytes(uploadBytes, 0);
        std::memcpy(tableBytes.data(), header, 16);
        if (count > 0) {
            std::memcpy(tableBytes.data() + 16, packedLights_.data(), u64(count) * sizeof(WorldLightRecord));
        }
        if (!device_->UpdateBufferData(slot.lightsBuf, tableBytes.data(), uploadBytes)) return false;

        // Upload shadow pages metadata buffer
        std::vector<ShadowPageGPU> pageUpload(16);
        for (size_t i = 0; i < activePages_.size() && i < 16; ++i) pageUpload[i] = activePages_[i];
        if (!device_->UpdateBufferData(slot.shadowPagesBuf, pageUpload.data(), 16 * sizeof(ShadowPageGPU))) return false;

        // Update Group 1 descriptor set (shared worldLights + 4 BVH buffers)
        {
            DescriptorBufferInfo bi[5] = {
                {slot.lightsBuf, 0, uploadBytes},
                {bvh_[0], 0, bvhBytes_[0]},
                {bvh_[1], 0, bvhBytes_[1]},
                {bvh_[2], 0, bvhBytes_[2]},
                {bvh_[3], 0, bvhBytes_[3]},
            };
            WriteDescriptorSet w[5]{};
            for (u32 i = 0; i < 5; ++i) {
                w[i] = {slot.group1Set, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &bi[i]};
            }
            device_->UpdateDescriptorSets(5, w);
        }

        // 2. Dispatch WorldDeferredLighting
        const rhimath::m4x4 invVP = rhimath::Inverse(viewProj);
        {
            DeferredParams dp{};
            // Direct lighting reconstructs from jittered depth without an
            // explicit jitter field. The bounce shader subtracts jitter itself.
            dp.inverseVP = invVP;
            if (jitter[0] != 0 || jitter[1] != 0) {
                auto unjitter = rhimath::MatrixIdentity();
                prism::math::set_elem(unjitter, 3, 0, -jitter[0]);
                prism::math::set_elem(unjitter, 3, 1, -jitter[1]);
                dp.inverseVP = invVP * unjitter;
            }
            dp.camera[0] = cameraPos.x; dp.camera[1] = cameraPos.y; dp.camera[2] = cameraPos.z;
            dp.sunHint[0] = sunDir.x; dp.sunHint[1] = sunDir.y; dp.sunHint[2] = sunDir.z;
            dp.sunHint[3] = skyEnabled ? 1.0f : 0.0f;
            dp.sunColor[0] = sunColor.x; dp.sunColor[1] = sunColor.y; dp.sunColor[2] = sunColor.z;
            dp.sunColor[3] = useCSMForSun0 ? 1.0f : 0.0f;
            dp.atlasMeta[0] = tier_.shadowPageSide;
            dp.atlasMeta[1] = 4u;
            if (!device_->UpdateBufferData(slot.deferredUbo, &dp, sizeof(dp))) return false;

            DescriptorImageInfo ii[8]{};
            ii[0] = {handles::INVALID_SAMPLER, gbuf_[0], ResourceState::ShaderResource};
            ii[1] = {handles::INVALID_SAMPLER, gbuf_[1], ResourceState::ShaderResource};
            ii[2] = {handles::INVALID_SAMPLER, gbuf_[2], ResourceState::ShaderResource};
            ii[3] = {handles::INVALID_SAMPLER, gbuf_[3], ResourceState::ShaderResource};
            ii[4] = {handles::INVALID_SAMPLER, gbuf_[4], ResourceState::ShaderResource};
            ii[5] = {handles::INVALID_SAMPLER, shadowAtlas_, ResourceState::ShaderResource};
            ii[6] = {sampler_, handles::INVALID_RESOURCE, ResourceState::ShaderResource};
            ii[7] = {handles::INVALID_SAMPLER, directOut_, ResourceState::UnorderedAccess};
            DescriptorBufferInfo uboInfo{slot.deferredUbo, 0, sizeof(DeferredParams)};
            DescriptorBufferInfo pageInfo{slot.shadowPagesBuf, 0, 16 * sizeof(ShadowPageGPU)};
            WriteDescriptorSet w[10]{};
            w[0] = {slot.deferredSet0, 0, 0, 1, DescriptorType::SampledDepthImage, &ii[0], nullptr};
            w[1] = {slot.deferredSet0, 1, 0, 1, DescriptorType::SampledImage, &ii[1], nullptr};
            w[2] = {slot.deferredSet0, 2, 0, 1, DescriptorType::SampledImage, &ii[2], nullptr};
            w[3] = {slot.deferredSet0, 3, 0, 1, DescriptorType::SampledImage, &ii[3], nullptr};
            w[4] = {slot.deferredSet0, 4, 0, 1, DescriptorType::SampledImage, &ii[4], nullptr};
            w[5] = {slot.deferredSet0, 5, 0, 1, DescriptorType::SampledDepthImage, &ii[5], nullptr};
            w[6] = {slot.deferredSet0, 6, 0, 1, DescriptorType::Sampler, &ii[6], nullptr};
            w[7] = {slot.deferredSet0, 7, 0, 1, DescriptorType::StorageImage, &ii[7], nullptr};
            w[8] = {slot.deferredSet0, 8, 0, 1, DescriptorType::UniformBuffer, nullptr, &uboInfo};
            w[9] = {slot.deferredSet0, 9, 0, 1, DescriptorType::StorageBuffer, nullptr, &pageInfo};
            device_->UpdateDescriptorSets(10, w);

            cmd.MemoryBarrier(PipelineStage::AllCommands, PipelineStage::ComputeShader,
                              AccessFlag::MemoryWrite, AccessFlag::ShaderRead);
            cmd.BindComputePipeline(deferredPipeline_);
            DescriptorSetHandle sets[] = {slot.deferredSet0, slot.group1Set};
            cmd.BindDescriptorSets(PipelineBindPoint::Compute, deferredPipeLayout_, 0, 2, sets, 0, nullptr);
            [[maybe_unused]] u32 beforeDispatch = 0;
            if constexpr (segmented) beforeDispatch = cmd.GetStats().computeDispatchCount;
            cmd.Dispatch((width_ + 7u) / 8u, (height_ + 7u) / 8u, 1u);
            if constexpr (segmented) {
                if (cmd.GetStats().computeDispatchCount != beforeDispatch + 1u) return false;
            }
            cmd.MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::AllCommands,
                              AccessFlag::ShaderWrite, AccessFlag::MemoryRead);
        }

        // 3. Dispatch WorldBounceReference + WorldBounceReconstruct
        if (runBounce) {
            const u32 phaseIdx = bouncePhaseCount_ % 16u;
            // Unchanged receiver depth cannot certify a moving blocker.
            const bool reuseHistory = !tier_.dynamicReconstruction && bouncePhaseCount_ >= 16u;
            historyForward_[phaseIdx] = viewProj;
            historyPoses_[phaseIdx] = {jitter[0], jitter[1], 1.0f, 0.0f};
            historyValid_[phaseIdx] = true;

            BounceView bv{};
            bv.inverseVP = invVP;
            bv.jitter[0] = jitter[0];
            bv.jitter[1] = jitter[1];
            bv.counts[0] = cardCount_;
            bv.counts[1] = ownerCount_;
            bv.counts[2] = tier_.bounceSamples;
            bv.counts[3] = (phaseIdx + 1u) | (reuseHistory ? 0x100u : 0u) | (tier_.fineField ? 0x200u : 0u)
                         | (tier_.dynamicReconstruction ? 0x400u : 0u);
            for (u32 h = 0; h < 16; ++h) {
                bv.forward[h] = historyForward_[h];
                bv.poses[h][0] = historyPoses_[h][0];
                bv.poses[h][1] = historyPoses_[h][1];
                bv.poses[h][2] = historyValid_[h] ? 1.0f : 0.0f;
                bv.poses[h][3] = 0.0f;
            }

            DescriptorImageInfo refImgs[6] = {
                {handles::INVALID_SAMPLER, gbuf_[0], ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, gbuf_[1], ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, cardTex_[0], ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, cardTex_[1], ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, cardTex_[2], ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, bounceCoarse_, ResourceState::UnorderedAccess},
            };
            DescriptorBufferInfo refBufs[4] = {
                {slot.bounceUbo, 0, sizeof(BounceView)},
                {ownersBuf_, 0, ownersBytes_},
                {cardsBuf_, 0, cardsBytes_},
                {bounceHistory_, 0, historyBytes_},
            };
            WriteDescriptorSet wRef[10]{};
            wRef[0] = {slot.bounceRefSet0, 0, 0, 1, DescriptorType::SampledDepthImage, &refImgs[0], nullptr};
            for (u32 i = 1; i <= 4; ++i)
                wRef[i] = {slot.bounceRefSet0, i, 0, 1, DescriptorType::SampledImage, &refImgs[i], nullptr};
            wRef[5] = {slot.bounceRefSet0, 5, 0, 1, DescriptorType::StorageImage, &refImgs[5], nullptr};
            wRef[6] = {slot.bounceRefSet0, 6, 0, 1, DescriptorType::UniformBuffer, nullptr, &refBufs[0]};
            for (u32 i = 7; i <= 9; ++i)
                wRef[i] = {slot.bounceRefSet0, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &refBufs[i - 6]};
            device_->UpdateDescriptorSets(10, wRef);

            cmd.MemoryBarrier(PipelineStage::AllCommands, PipelineStage::ComputeShader,
                              AccessFlag::MemoryWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            DescriptorSetHandle refSets[] = {slot.bounceRefSet0, slot.group1Set};
            for (u32 first = 0; first < gridH_;) {
                const u32 rows = segmented ? std::min(batchRows, gridH_ - first) : gridH_;
                bv.jitter[2] = static_cast<float>(first);
                if (!device_->UpdateBufferData(slot.bounceUbo, &bv, sizeof(bv))) return false;
                cmd.BindComputePipeline(bounceRefPipeline_);
                cmd.BindDescriptorSets(PipelineBindPoint::Compute, bounceRefPipeLayout_, 0, 2, refSets, 0, nullptr);
                [[maybe_unused]] u32 beforeDispatch = 0;
                if constexpr (segmented) beforeDispatch = cmd.GetStats().computeDispatchCount;
                cmd.Dispatch(gridW_, rows, 1u);
                if constexpr (segmented) {
                    if (cmd.GetStats().computeDispatchCount != beforeDispatch + 1u) return false;
                }
                cmd.MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                                  AccessFlag::ShaderWrite, AccessFlag::ShaderRead);
                if constexpr (segmented) {
                    if (!completeRows(gridW_, first, rows)) return false;
                }
                first += rows;
            }
            // Reconstruct once using the whole coarse grid. The decoder uses
            // jitter.xy only. Its single phase update is independent of bands.
            DescriptorImageInfo recImgs[4] = {
                {handles::INVALID_SAMPLER, gbuf_[0], ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, gbuf_[1], ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, bounceCoarse_, ResourceState::ShaderResource},
                {handles::INVALID_SAMPLER, bounceReconstructed_, ResourceState::UnorderedAccess},
            };
            DescriptorBufferInfo recBufs[2] = {
                {slot.bounceUbo, 0, sizeof(BounceView)},
                {bounceHistory_, 0, historyBytes_},
            };
            WriteDescriptorSet wRec[6]{};
            wRec[0] = {slot.bounceRecSet0, 0, 0, 1, DescriptorType::SampledDepthImage, &recImgs[0], nullptr};
            wRec[1] = {slot.bounceRecSet0, 1, 0, 1, DescriptorType::SampledImage, &recImgs[1], nullptr};
            wRec[2] = {slot.bounceRecSet0, 2, 0, 1, DescriptorType::SampledImage, &recImgs[2], nullptr};
            wRec[3] = {slot.bounceRecSet0, 3, 0, 1, DescriptorType::StorageImage, &recImgs[3], nullptr};
            wRec[4] = {slot.bounceRecSet0, 4, 0, 1, DescriptorType::UniformBuffer, nullptr, &recBufs[0]};
            wRec[5] = {slot.bounceRecSet0, 5, 0, 1, DescriptorType::StorageBuffer, nullptr, &recBufs[1]};
            device_->UpdateDescriptorSets(6, wRec);

            cmd.BindComputePipeline(bounceRecPipeline_);
            cmd.BindDescriptorSets(PipelineBindPoint::Compute, bounceRecPipeLayout_, 0, 1, &slot.bounceRecSet0, 0, nullptr);
            [[maybe_unused]] u32 beforeDispatch = 0;
            if constexpr (segmented) beforeDispatch = cmd.GetStats().computeDispatchCount;
            cmd.Dispatch((recW_ + 7u) / 8u, (recH_ + 7u) / 8u, 1u);
            if constexpr (segmented) {
                if (cmd.GetStats().computeDispatchCount != beforeDispatch + 1u) return false;
            }
            cmd.MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::AllCommands,
                              AccessFlag::ShaderWrite, AccessFlag::MemoryRead);

            bouncePhaseCount_++;
        }
        return true;
    }

    // Lightweight 1x1x1, 1-sample warmup submission for bounceRefPipeline_ and
    // bounceRecPipeline_ so cold shader/PSO compilation completes before steady
    // MeasureFrame timing without altering tier_.bounceSamples or bounce history.
    bool RecordBounceWarmup(DawnCommandBuffer& cmd, u32 frame, const rhimath::m4x4& viewProj) {
        if (!ready_ || !geometryReady_) return false;
        auto& slot = slots_[frame % 3];

        const u32 count = static_cast<u32>(packedLights_.size());
        const u32 pages = static_cast<u32>(activePages_.size());
        const u32 header[4] = {
            kWorldLightRecordVersion,
            count,
            geometryReady_ ? 1u : 0u,
            (pages & 0xffffu) | ((tier_.rectSampleSide & 0xffffu) << 16u)
        };
        const u64 uploadBytes = std::max<u64>(16u + u64(count) * sizeof(WorldLightRecord), 128u);
        std::vector<u8> tableBytes(uploadBytes, 0);
        std::memcpy(tableBytes.data(), header, 16);
        if (count > 0) {
            std::memcpy(tableBytes.data() + 16, packedLights_.data(), u64(count) * sizeof(WorldLightRecord));
        }
        if (!device_->UpdateBufferData(slot.lightsBuf, tableBytes.data(), uploadBytes)) return false;

        {
            DescriptorBufferInfo bi[5] = {
                {slot.lightsBuf, 0, uploadBytes},
                {bvh_[0], 0, bvhBytes_[0]},
                {bvh_[1], 0, bvhBytes_[1]},
                {bvh_[2], 0, bvhBytes_[2]},
                {bvh_[3], 0, bvhBytes_[3]},
            };
            WriteDescriptorSet w[5]{};
            for (u32 i = 0; i < 5; ++i) {
                w[i] = {slot.group1Set, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &bi[i]};
            }
            device_->UpdateDescriptorSets(5, w);
        }

        BounceView bv{};
        bv.inverseVP = rhimath::Inverse(viewProj);
        bv.counts[0] = cardCount_;
        bv.counts[1] = ownerCount_;
        bv.counts[2] = 1u; // minimal 1-sample warmup; never alters tier_.bounceSamples
        bv.counts[3] = 1u | (tier_.fineField ? 0x200u : 0u);
        if (!device_->UpdateBufferData(slot.bounceUbo, &bv, sizeof(bv))) return false;

        DescriptorImageInfo refImgs[6] = {
            {handles::INVALID_SAMPLER, gbuf_[0], ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, gbuf_[1], ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, cardTex_[0], ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, cardTex_[1], ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, cardTex_[2], ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, bounceCoarse_, ResourceState::UnorderedAccess},
        };
        DescriptorBufferInfo refBufs[4] = {
            {slot.bounceUbo, 0, sizeof(BounceView)},
            {ownersBuf_, 0, ownersBytes_},
            {cardsBuf_, 0, cardsBytes_},
            {bounceHistory_, 0, historyBytes_},
        };
        WriteDescriptorSet wRef[10]{};
        wRef[0] = {slot.bounceRefSet0, 0, 0, 1, DescriptorType::SampledDepthImage, &refImgs[0], nullptr};
        for (u32 i = 1; i <= 4; ++i)
            wRef[i] = {slot.bounceRefSet0, i, 0, 1, DescriptorType::SampledImage, &refImgs[i], nullptr};
        wRef[5] = {slot.bounceRefSet0, 5, 0, 1, DescriptorType::StorageImage, &refImgs[5], nullptr};
        wRef[6] = {slot.bounceRefSet0, 6, 0, 1, DescriptorType::UniformBuffer, nullptr, &refBufs[0]};
        for (u32 i = 7; i <= 9; ++i)
            wRef[i] = {slot.bounceRefSet0, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &refBufs[i - 6]};
        device_->UpdateDescriptorSets(10, wRef);

        cmd.MemoryBarrier(PipelineStage::AllCommands, PipelineStage::ComputeShader,
                          AccessFlag::MemoryWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        cmd.BindComputePipeline(bounceRefPipeline_);
        DescriptorSetHandle refSets[] = {slot.bounceRefSet0, slot.group1Set};
        cmd.BindDescriptorSets(PipelineBindPoint::Compute, bounceRefPipeLayout_, 0, 2, refSets, 0, nullptr);
        cmd.Dispatch(1u, 1u, 1u);
        cmd.MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                          AccessFlag::ShaderWrite, AccessFlag::ShaderRead);

        DescriptorImageInfo recImgs[4] = {
            {handles::INVALID_SAMPLER, gbuf_[0], ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, gbuf_[1], ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, bounceCoarse_, ResourceState::ShaderResource},
            {handles::INVALID_SAMPLER, bounceReconstructed_, ResourceState::UnorderedAccess},
        };
        DescriptorBufferInfo recBufs[2] = {
            {slot.bounceUbo, 0, sizeof(BounceView)},
            {bounceHistory_, 0, historyBytes_},
        };
        WriteDescriptorSet wRec[6]{};
        wRec[0] = {slot.bounceRecSet0, 0, 0, 1, DescriptorType::SampledDepthImage, &recImgs[0], nullptr};
        wRec[1] = {slot.bounceRecSet0, 1, 0, 1, DescriptorType::SampledImage, &recImgs[1], nullptr};
        wRec[2] = {slot.bounceRecSet0, 2, 0, 1, DescriptorType::SampledImage, &recImgs[2], nullptr};
        wRec[3] = {slot.bounceRecSet0, 3, 0, 1, DescriptorType::StorageImage, &recImgs[3], nullptr};
        wRec[4] = {slot.bounceRecSet0, 4, 0, 1, DescriptorType::UniformBuffer, nullptr, &recBufs[0]};
        wRec[5] = {slot.bounceRecSet0, 5, 0, 1, DescriptorType::StorageBuffer, nullptr, &recBufs[1]};
        device_->UpdateDescriptorSets(6, wRec);

        cmd.BindComputePipeline(bounceRecPipeline_);
        cmd.BindDescriptorSets(PipelineBindPoint::Compute, bounceRecPipeLayout_, 0, 1, &slot.bounceRecSet0, 0, nullptr);
        cmd.Dispatch(1u, 1u, 1u);
        cmd.MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::AllCommands,
                          AccessFlag::ShaderWrite, AccessFlag::MemoryRead);
        return true;
    }

    ResourceHandle BounceIrradianceTexture() const { return bounceReconstructed_; }
    ResourceHandle CoarseBounceTexture() const { return bounceCoarse_; }
    ResourceHandle LocalShadowAtlasTexture() const { return shadowAtlas_; }
    u32 ActiveShadowPages() const { return static_cast<u32>(activePages_.size()); }
    u32 LightCount() const { return static_cast<u32>(packedLights_.size()); }
    u64 LightsVersion() const { return lightsVersion_; }
    u64 GeometryVersion() const { return geometryVersion_; }
    const DawnWorldGITier& Tier() const { return tier_; }
    u32 ReconstructWidth() const { return recW_; }
    u32 ReconstructHeight() const { return recH_; }
    bool Ready() const { return ready_; }

    void Shutdown() {
        if (!device_) return;
        for (auto& s : slots_) {
            if (s.deferredSet0 != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(s.deferredSet0);
            if (s.bounceRefSet0 != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(s.bounceRefSet0);
            if (s.bounceRecSet0 != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(s.bounceRecSet0);
            if (s.group1Set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(s.group1Set);
            if (s.deferredUbo != handles::INVALID_RESOURCE) device_->DestroyBuffer(s.deferredUbo);
            if (s.bounceUbo != handles::INVALID_RESOURCE) device_->DestroyBuffer(s.bounceUbo);
            if (s.lightsBuf != handles::INVALID_RESOURCE) device_->DestroyBuffer(s.lightsBuf);
            if (s.shadowPagesBuf != handles::INVALID_RESOURCE) device_->DestroyBuffer(s.shadowPagesBuf);
            s = {};
        }
        for (u32 p = 0; p < 16; ++p) {
            if (shadowPageSets_[p] != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(shadowPageSets_[p]);
            if (shadowPageVPBufs_[p] != handles::INVALID_RESOURCE) device_->DestroyBuffer(shadowPageVPBufs_[p]);
            shadowPageSets_[p] = handles::INVALID_DESCRIPTOR_SET;
            shadowPageVPBufs_[p] = handles::INVALID_RESOURCE;
        }
        if (!externalBvh_) {
            for (auto& h : bvh_) {
                if (h != handles::INVALID_RESOURCE) device_->DestroyBuffer(h);
                h = handles::INVALID_RESOURCE;
            }
        }
        if (ownersBuf_ != handles::INVALID_RESOURCE) device_->DestroyBuffer(ownersBuf_);
        if (ownsCardsBuf_ && cardsBuf_ != handles::INVALID_RESOURCE) device_->DestroyBuffer(cardsBuf_);
        if (bounceHistory_ != handles::INVALID_RESOURCE) device_->DestroyBuffer(bounceHistory_);
        if (bounceCoarse_ != handles::INVALID_RESOURCE) device_->DestroyTexture(bounceCoarse_);
        if (bounceReconstructed_ != handles::INVALID_RESOURCE) device_->DestroyTexture(bounceReconstructed_);
        if (shadowAtlas_ != handles::INVALID_RESOURCE) device_->DestroyTexture(shadowAtlas_);
        if (dummyWhite_ != handles::INVALID_RESOURCE) device_->DestroyTexture(dummyWhite_);
        if (dummyCard_ != handles::INVALID_RESOURCE) device_->DestroyTexture(dummyCard_);
        if (sampler_ != handles::INVALID_SAMPLER) device_->DestroySampler(sampler_);
        if (deferredPipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(deferredPipeline_);
        if (bounceRefPipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(bounceRefPipeline_);
        if (bounceRecPipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(bounceRecPipeline_);
        if (shadowPipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(shadowPipeline_);
        if (deferredPipeLayout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(deferredPipeLayout_);
        if (bounceRefPipeLayout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(bounceRefPipeLayout_);
        if (bounceRecPipeLayout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(bounceRecPipeLayout_);
        if (shadowPipeLayout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(shadowPipeLayout_);
        if (deferredLayout0_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(deferredLayout0_);
        if (bounceRefLayout0_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(bounceRefLayout0_);
        if (bounceRecLayout0_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(bounceRecLayout0_);
        if (group1Layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(group1Layout_);
        if (shadowSetLayout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(shadowSetLayout_);
        if (deferredShader_ != handles::INVALID_SHADER) device_->DestroyShader(deferredShader_);
        if (bounceRefShader_ != handles::INVALID_SHADER) device_->DestroyShader(bounceRefShader_);
        if (bounceRecShader_ != handles::INVALID_SHADER) device_->DestroyShader(bounceRecShader_);
        if (shadowVs_ != handles::INVALID_SHADER) device_->DestroyShader(shadowVs_);
        device_ = nullptr;
        ready_ = false;
    }

private:
    struct FrameSlot {
        ResourceHandle deferredUbo = handles::INVALID_RESOURCE;
        ResourceHandle bounceUbo = handles::INVALID_RESOURCE;
        ResourceHandle lightsBuf = handles::INVALID_RESOURCE;
        ResourceHandle shadowPagesBuf = handles::INVALID_RESOURCE;
        DescriptorSetHandle deferredSet0 = handles::INVALID_DESCRIPTOR_SET;
        DescriptorSetHandle bounceRefSet0 = handles::INVALID_DESCRIPTOR_SET;
        DescriptorSetHandle bounceRecSet0 = handles::INVALID_DESCRIPTOR_SET;
        DescriptorSetHandle group1Set = handles::INVALID_DESCRIPTOR_SET;
    };

    DawnDevice* device_ = nullptr;
    bool ready_ = false;
    bool geometryReady_ = false;
    bool externalBvh_ = false;
    bool ownsCardsBuf_ = false;
    u32 width_ = 0, height_ = 0;
    u32 gridW_ = 0, gridH_ = 0, recW_ = 0, recH_ = 0;
    u32 cardCount_ = 0, ownerCount_ = 0;
    DawnWorldGITier tier_{};

    std::array<ResourceHandle, 5> gbuf_{};
    std::array<ResourceHandle, 3> cardTex_{};
    ResourceHandle directOut_ = handles::INVALID_RESOURCE;
    ResourceHandle dummyWhite_ = handles::INVALID_RESOURCE;
    ResourceHandle dummyCard_ = handles::INVALID_RESOURCE;
    ResourceHandle shadowAtlas_ = handles::INVALID_RESOURCE;
    ResourceHandle bounceCoarse_ = handles::INVALID_RESOURCE;
    ResourceHandle bounceReconstructed_ = handles::INVALID_RESOURCE;
    ResourceHandle bounceHistory_ = handles::INVALID_RESOURCE;
    u64 historyBytes_ = 0;

    std::array<ResourceHandle, 4> bvh_{handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    std::array<u64, 4> bvhBytes_{};
    std::array<u64, 4> bvhCap_{};
    ResourceHandle ownersBuf_ = handles::INVALID_RESOURCE;
    u64 ownersBytes_ = 0, ownersCap_ = 0;
    ResourceHandle cardsBuf_ = handles::INVALID_RESOURCE;
    u64 cardsBytes_ = 0;

    SamplerHandle sampler_ = handles::INVALID_SAMPLER;
    ShaderHandle deferredShader_ = handles::INVALID_SHADER;
    ShaderHandle bounceRefShader_ = handles::INVALID_SHADER;
    ShaderHandle bounceRecShader_ = handles::INVALID_SHADER;
    ShaderHandle shadowVs_ = handles::INVALID_SHADER;

    DescriptorSetLayoutHandle group1Layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    DescriptorSetLayoutHandle deferredLayout0_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    DescriptorSetLayoutHandle bounceRefLayout0_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    DescriptorSetLayoutHandle bounceRecLayout0_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    DescriptorSetLayoutHandle shadowSetLayout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;

    PipelineLayoutHandle deferredPipeLayout_ = handles::INVALID_PIPELINE_LAYOUT;
    PipelineLayoutHandle bounceRefPipeLayout_ = handles::INVALID_PIPELINE_LAYOUT;
    PipelineLayoutHandle bounceRecPipeLayout_ = handles::INVALID_PIPELINE_LAYOUT;
    PipelineLayoutHandle shadowPipeLayout_ = handles::INVALID_PIPELINE_LAYOUT;

    PipelineHandle deferredPipeline_ = handles::INVALID_PIPELINE;
    PipelineHandle bounceRefPipeline_ = handles::INVALID_PIPELINE;
    PipelineHandle bounceRecPipeline_ = handles::INVALID_PIPELINE;
    PipelineHandle shadowPipeline_ = handles::INVALID_PIPELINE;

    std::array<FrameSlot, 3> slots_{};
    std::array<ResourceHandle, 16> shadowPageVPBufs_{};
    std::array<DescriptorSetHandle, 16> shadowPageSets_{};

    std::vector<WorldLightRecord> packedLights_;
    std::vector<ShadowPageGPU> activePages_;
    u64 lightsVersion_ = 0;
    u64 geometryVersion_ = 0;
    u64 bounceEpoch_ = 0;
    u32 bouncePhaseCount_ = 0;
    std::array<rhimath::m4x4, 16> historyForward_{};
    std::array<std::array<float, 4>, 16> historyPoses_{};
    std::array<bool, 16> historyValid_{};
};

} // namespace prism::tests::dawn_sponza

#endif // ENABLE_WEBGPU
