#include "ForwardSceneRenderer.h"
#include "ParticleFX/core/PfxSystem.h"
#include "ParticleFX/render/Bridges.h"
#include "../../VirtualTexture/VirtualTextureSystem.h"
#include "Graphics/RHI/Core/RHIMath.h"
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
#include "Graphics/RHI/Platforms/Dawn/DawnDevice.h"
#include "Graphics/Dawn/ShaderLoader.h"
#endif
#include "Graphics/RHI/Core/RHIShaderCommon.h"  // T4.6.5 part 6: GlobalShaderData + ForwardLightBuffer
#if defined(__APPLE__)
// Metal 平台头仅 macOS 编译（Windows/Linux 下 MTL 符号不存在；此前守卫只排除了
// Emscripten，导致 MSVC 把 Metal 头拉进编译单元）
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#include "Graphics/RHI/Platforms/Metal/MetalTexture.h"
#include "Graphics/RHI/Platforms/Metal/MetalPipeline.h"
#endif
#include <chrono>
#include <limits>
#include "Graphics/RenderScene.h"
#include "Graphics/Fluid/OceanMesh.h"
#include "Graphics/Fluid/LiquidMesh.h"
#include "Graphics/RenderPipeline/StreamingMesh.h"
#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Graphics/RenderGraph/RenderGraphPass.h"
#include "Graphics/RenderGraph/RenderGraphResource.h"
#include "Graphics/RenderMesh.h"
#include "Graphics/MaterialInstance.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Utils/IBLPrecomputer.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include "Graphics/Scene/LightSyncSystem.h"
#include "Graphics/Scene/WorldLightSnapshot.h"
#include "Graphics/DebugDraw/DebugDrawQueue.h"
#include "Content/ContentToEngine.h"
#include "Components/Entity.h"
#include "Components/Transform.h"
#include "Components/Geometry.h"
#include "Graphics/Material/ShaderTechnique.h"
#include "Graphics/Material/InstanceData.h"
#include "Graphics/MaterialGraph/MaterialGraph.h"
#include "Graphics/MaterialGraph/MaterialGraphSerializer.h"
#include "Graphics/ShaderIR/ShaderCompiler.h"
#include "Graphics/ShaderIR/MaterialGraphToIR.h"
#include "Graphics/ShaderIR/MetalEmitter.h"

#include <fstream>
#include <sstream>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <set>
#include <unordered_map>
#include <array>
#include <filesystem>

// For texture loading
#include "stb_image.h"
#include <zlib.h>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics {

using namespace rhi;
using namespace rhi::math;
using namespace rendergraph;

namespace {

// GPU buffer structs — must match shader layout
struct ViewData {
    math::m4x4 viewProjection;
    math::m4x4 invViewProjection;
    math::m4x4 previousViewProjection;
};

struct SceneData {
    math::m4x4 model;
    math::v4 lightPos;
    math::v4 lightColor;
    math::v4 reflectionPlane;
    math::v4 reflectionPlane2;
    math::v4 reflectionPlane3;
    math::m4x4 previousModel;
    math::v2 jitter;
    math::v2 previousJitter;
    float  time;
    float  _timePad;
    math::v4 viewPos;
    math::m4x4 shadowMatrix0;
    math::m4x4 shadowMatrix1;
    math::m4x4 shadowMatrix2;   // P4.2: 级联 2（对齐 DeferredLighting.metal 544B）
    math::m4x4 shadowMatrix3;   // P4.2: 级联 3
    math::v4 shadowParams;
    math::v4 ambientLight;
};
static_assert(sizeof(SceneData) == 544, "SceneData must match DeferredLighting.metal P4.2 544B layout");

// RG pass data structs
struct ShadowPassData { RGResourceHandle shadowMap; };
struct MainPassData { RGResourceHandle albedo, normal, orm, velocity, depth; };
struct LightingPassData {
    RGResourceHandle output, albedo, normal, orm, depth, shadowMap0, shadowMap1;
};
struct CubemapPassData { RGResourceHandle output, depth; };
struct BlitData { RGResourceHandle input, output; };

// Descriptor update helper
struct DescData {
    u32 binding;
    DescriptorType type;
    ResourceHandle resource;
    u32 count = 1;
};

static void UpdateDesc(RHIDeviceBase* device, DescriptorSetHandle set,
                       const DescData* params, u32 count) {
    std::vector<WriteDescriptorSet> writes(count);
    std::vector<DescriptorImageInfo> imageInfos(count);
    std::vector<DescriptorBufferInfo> bufferInfos(count);

    for (u32 i = 0; i < count; ++i) {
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
        } else if (params[i].type == DescriptorType::Sampler) {
            imageInfos[i].sampler = static_cast<SamplerHandle>(params[i].resource);
            writes[i].imageInfo = &imageInfos[i];
        } else {
            imageInfos[i].imageView = params[i].resource;
            imageInfos[i].imageLayout = ResourceState::ShaderResource;
            writes[i].imageInfo = &imageInfos[i];
        }
    }
    device->UpdateDescriptorSets(count, writes.data());
}

static const std::string SHADER_DIR =
    "Engine/Graphics/Metal/shaders/Forward/";

static const std::string RHI_SHADER_DIR =
    "Engine/Graphics/RHI/Shaders/";

static const std::string VULKAN_SHADER_DIR =
    "Engine/Graphics/Vulkan/shaders/Forward/";

static const std::string VULKAN_COMPUTE_SHADER_DIR =
    "Engine/Graphics/Vulkan/shaders/";

static std::string ReadFileToString(const std::string& path) {
    std::ifstream file(path);
    if (!file.is_open()) return {};
    std::stringstream ss;
    ss << file.rdbuf();
    return ss.str();
}

// Binary file reader for precompiled SPIR-V. Returns empty vector on failure.
static std::vector<u8> ReadFileToBytes(const std::string& path) {
    std::ifstream file(path, std::ios::ate | std::ios::binary);
    if (!file.is_open()) return {};
    const std::streamsize size = file.tellg();
    if (size <= 0) return {};
    file.seekg(0, std::ios::beg);
    std::vector<u8> bytes(static_cast<size_t>(size));
    file.read(reinterpret_cast<char*>(bytes.data()), size);
    return bytes;
}

static std::string ResolveInclude(const std::string& name) {
    // Search Forward/ then RHI/Shaders/
    for (const auto& dir : {SHADER_DIR, RHI_SHADER_DIR}) {
        auto content = ReadFileToString(utils::ShaderRegistry::ResolveShaderPath(dir + name));
        if (!content.empty()) return content;
    }
    return {};
}

static std::string InlineIncludes(const std::string& source, int depth,
                                   std::set<std::string>& included) {
    if (depth > 8) return source;

    const std::string prefix = "#include \"";
    const std::string suffix = "\"";
    std::string result;
    size_t pos = 0;

    while (pos < source.size()) {
        size_t includePos = source.find(prefix, pos);
        if (includePos == std::string::npos) {
            result += source.substr(pos);
            break;
        }
        size_t nameStart = includePos + prefix.size();
        size_t nameEnd = source.find(suffix, nameStart);
        if (nameEnd == std::string::npos) {
            result += source.substr(pos);
            break;
        }
        std::string includeName = source.substr(nameStart, nameEnd - nameStart);
        result += source.substr(pos, includePos - pos);

        if (included.count(includeName)) {
            // Already included — skip (#pragma once equivalent)
        } else {
            std::string includeContent = ResolveInclude(includeName);
            if (!includeContent.empty()) {
                included.insert(includeName);
                result += InlineIncludes(includeContent, depth + 1, included);
            } else {
                result += prefix + includeName + suffix;
            }
        }

        pos = nameEnd + suffix.size();
    }
    return result;
}

// T4.6.5: LoadShaderSource is platform-aware.
//   Metal: text-mode .metal with #include inlining. Entry-point name passed
//          through to CreateShader as-is.
//   Vulkan: binary .spv with stage suffix (e.g. "Skybox.vert.spv",
//           "Skybox.frag.spv"). Single entry point per file named "main".
//
// Note: full Vulkan activation is blocked beyond just file existence — the
// existing SPIR-V ports use different stage models (e.g. DeferredLighting.spv
// is a GLCompute shader, but the Metal path loads vertexMain/fragmentLighting_v3
// as vertex+fragment). Removing the T4.6.3 skip requires aligning stage models,
// not just adding more .spv files. See plan T4.6.5 for the full blocker list.
static std::vector<u8> LoadShaderSource(const char* filename, RHIPlatform platform,
                                        ShaderStage stage) {
    if (platform == RHIPlatform::Vulkan || platform == RHIPlatform::D3D12) {
        // Convention: <Name>.<stage>.spv with entry point "main"
        // Compute path: existing DeferredLighting.spv lives in the parent
        // shaders/ dir (not Forward/), with no stage suffix (single .spv file).
        // Caller passes "DeferredLighting" + ShaderStage::Compute to hit that path.
        // R13: D3D12 与 Vulkan 同形——同一相对路径经 ShaderRegistry 平台感知
        // 解析换成 DXIL 镜像（EngineTest/shaders/d3d12/Forward/<Name>.<stage>.cso，
        // spirv-cross 入口恒 "main"，D3D12Shader 忽略 entry 名）。此前 D3D12 落
        // 到 Metal 文本分支，MSL 源被当 DXIL 消费——CI 首轮 26 处 DXBC/DXIL
        // magic mismatch 的来源。
        if (stage == ShaderStage::Compute) {
            std::string relPath = VULKAN_COMPUTE_SHADER_DIR + filename + ".spv";
            std::string path = utils::ShaderRegistry::ResolveShaderPath(platform, relPath);
            auto bytes = ReadFileToBytes(path);
            if (bytes.empty()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load compute SPIR-V: " << path << std::endl;
                return {};
            }
            return bytes;
        }
        const char* stageSuffix = (stage == ShaderStage::Vertex) ? ".vert" : ".frag";
        std::string relPath = VULKAN_SHADER_DIR + filename + stageSuffix + ".spv";
        std::string path = utils::ShaderRegistry::ResolveShaderPath(platform, relPath);
        auto bytes = ReadFileToBytes(path);
        if (bytes.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load SPIR-V: " << path << std::endl;
            return {};
        }
        return bytes;
    }

    std::string path = utils::ShaderRegistry::ResolveShaderPath(SHADER_DIR + filename + std::string(".metal"));
    std::string source = ReadFileToString(path);
    if (source.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load shader: " << filename << std::endl;
        return {};
    }
    std::set<std::string> included;
    source = InlineIncludes(source, 0, included);

    return std::vector<u8>(source.begin(), source.end());
}

static void TransitionForSampling(RHICommandBuffer* cmd, ResourceHandle texture, ResourceState previous) {
    ResourceBarrier barrier{};
    barrier.resource = texture;
    barrier.beforeState = previous;
    barrier.afterState = ResourceState::ShaderResource;
    cmd->InsertBarrier(&barrier, 1);
}

// TEMP DIAG (2026-11-27 iOS): one-shot synchronous depth-texture readback.
// Copies a D32 texture into a Readback buffer on a DEDICATED command buffer
// (submitted between the previous frame's completion and the current frame's
// submission, so it races no in-frame encoder), then writes the raw float32
// texels to outPath for host-side visualization. Triggered only by
// PRIMAL_IOS_SHADOW_DUMP=1 from ForwardSceneRenderer::Render.
static void DumpDepthTextureImmediate(RHIDeviceBase* device, ResourceHandle tex,
                                      u32 w, u32 h, const std::string& outPath) {
    const u64 byteSize = u64(w) * h * 4;
    BufferDesc bd{};
    bd.size = byteSize;
    bd.memoryUsage = GPUMemoryUsage::Readback;
    ResourceHandle readback = device->CreateBuffer(bd);
    if (readback == handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ShadowDump] readback buffer alloc failed" << std::endl;
        return;
    }

    SyncHandle fence = device->CreateSync();
    auto cmdHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = GetCommandBuffer(cmdHandle);
    cmd->Begin();

    ResourceBarrier toSrc{};
    toSrc.resource = tex;
    toSrc.beforeState = ResourceState::DepthStencil;
    toSrc.afterState = ResourceState::CopySource;
    cmd->InsertBarrier(&toSrc, 1);

    BufferTextureCopyRegion region{};
    region.imageSubresource.layerCount = 1;
    region.bufferRowLength = w;
    region.bufferImageHeight = h;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {w, h, 1};
    cmd->CopyTextureToBuffer(tex, readback, &region, 1);

    ResourceBarrier back{};
    back.resource = tex;
    back.beforeState = ResourceState::CopySource;
    back.afterState = ResourceState::DepthStencil;
    cmd->InsertBarrier(&back, 1);
    cmd->End();

    QueueSubmitInfo submitInfo{};
    submitInfo.cmdBuffer = cmdHandle;
    submitInfo.signalFence = fence;
    device->Submit(submitInfo);
    device->WaitForSync(fence, UINT32_MAX);

    void* mapped = device->MapBuffer(readback);
    if (mapped) {
        std::ofstream f(outPath, std::ios::binary);
        if (f && f.write((const char*)mapped, byteSize)) {
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[ShadowDump] wrote " << outPath << " (" << byteSize << " B)" << std::endl;
        } else {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ShadowDump] file write failed: " << outPath << std::endl;
        }
        device->UnmapBuffer(readback);
    } else {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ShadowDump] MapBuffer failed" << std::endl;
    }

    device->DestroySync(fence);
    device->DestroyCommandBuffer(cmdHandle);
    device->DestroyBuffer(readback);
}

static void WriteTextureImmediate(RHIDeviceBase* device, ResourceHandle texture,
                                   const void* data, u64 size, u32 w, u32 h, u32 layer) {
#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU
    // Dawn path: wgpuQueueWriteTexture handles 256-byte row padding internally.
    // The generic staging-buffer + CopyBufferToTexture path below requires
    // bufferRowLength to be a multiple of 256, but every caller passes 0
    // (= "tightly packed"). For 1x1 RGBA8 fallbacks (4 bytes/row) WebGPU
    // rejects the copy outright — "byte size of each row (4) > bytesPerRow (0)".
    auto* dawnDev = dynamic_cast<DawnDevice*>(device);
    if (dawnDev) {
        // Derive row pitch from size & height. Layer is the cube face index;
        // the staging data is a single face so size = rowPitch * h.
        u32 rowPitch = (h > 0) ? static_cast<u32>(size / h) : static_cast<u32>(size);
        dawnDev->UpdateTextureData(texture, data,
                                   0, 0, layer, w, h, 1, rowPitch, 0);
        return;
    }
#endif

    BufferDesc stagingDesc{};
    stagingDesc.size = size;
    stagingDesc.usage = GPUMemoryUsage::Dynamic;
    stagingDesc.memoryUsage = GPUMemoryUsage::Dynamic;
    ResourceHandle staging = device->CreateBuffer(stagingDesc);
    if (staging == handles::INVALID_RESOURCE) return;

    void* mapped = device->MapBuffer(staging);
    if (mapped) {
        memcpy(mapped, data, size);
        device->UnmapBuffer(staging);
    }

    SyncHandle fence = device->CreateSync();
    auto cmdHandle = device->CreateCommandBuffer(CommandQueueType::Graphics);
    auto* cmd = GetCommandBuffer(cmdHandle);
    cmd->Begin();

    BufferTextureCopyRegion region{};
    region.bufferOffset = 0;
    region.imageSubresource.baseArrayLayer = layer;
    region.imageSubresource.layerCount = 1;
    region.imageOffset = {0, 0, 0};
    region.imageExtent = {w, h, 1};
    cmd->CopyBufferToTexture(staging, texture, &region, 1);
    TransitionForSampling(cmd, texture, ResourceState::CopyDest);
    cmd->End();

    QueueSubmitInfo submitInfo{};
    submitInfo.cmdBuffer = cmdHandle;
    submitInfo.signalFence = fence;
    device->Submit(submitInfo);
    device->WaitForSync(fence, UINT32_MAX);

    device->DestroySync(fence);
    device->DestroyCommandBuffer(cmdHandle);
    device->DestroyBuffer(staging);
}

// Texture loading — uses RHI device directly (avoids content system dependency)
ResourceHandle LoadTextureFromFile(RHIDeviceBase* dev, const std::string& path, bool isSRGB) {
    int width, height, channels;
    unsigned char* data = stbi_load(path.c_str(), &width, &height, &channels, 4);
    if (!data) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] stbi_load failed: " << path << std::endl;
        return handles::INVALID_RESOURCE;
    }

    DataFormat format = isSRGB ? DataFormat::RGBA8_sRGB : DataFormat::RGBA8_UNorm;
    TextureDesc desc{};
    desc.size = {(u32)width, (u32)height, 1};
    desc.format = format;
    desc.type = TextureType::Texture2D;
    desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
    desc.memoryUsage = GPUMemoryUsage::Static;

    ResourceHandle tex = dev->CreateTexture(desc);
    if (tex == handles::INVALID_RESOURCE) {
        stbi_image_free(data);
        return handles::INVALID_RESOURCE;
    }

    u64 dataSize = (u64)width * height * 4;
    WriteTextureImmediate(dev, tex, data, dataSize, width, height, 0);
    stbi_image_free(data);
    return tex;
}

// Resolves a texture reference from the cooked .mesh material header
// against candidate roots. References are stored as recorded at import
// time (bare filenames or source-relative paths). extraSubdir is the
// per-asset texture folder the editor importer copies referenced files
// into ("<stem>_textures/" next to the .mesh); the fbx_textures /
// models/Sponza probes keep the EngineTest asset layout working.
std::string ResolveTexturePath(const std::string& baseDir, const std::string& filename,
                               const std::string& extraSubdir = {}) {
    if (filename.empty()) return "";
    std::string cleanName = filename;
    std::replace(cleanName.begin(), cleanName.end(), '\\', '/');

    std::vector<std::string> basePaths = {
        baseDir,
        baseDir + "fbx_textures/",
        baseDir + "models/Sponza/",
    };
    if (!extraSubdir.empty()) {
        basePaths.insert(basePaths.begin() + 1, baseDir + extraSubdir);
    }
    for (const auto& base : basePaths) {
        std::string fullPath = base + cleanName;
        std::ifstream f(fullPath.c_str());
        if (f.good()) return fullPath;
    }
    return baseDir + cleanName;
}

// f32 → f16 for RGBA16_Float texture upload (HDR equirect).
static inline u16 f32_to_f16(f32 f) {
    u32 x;
    std::memcpy(&x, &f, sizeof(x));
    const u32 sign = (x >> 16) & 0x8000;
    const int e = static_cast<int>((x >> 23) & 0xFF) - 127 + 15;
    const u32 m = x & 0x7FFFFF;
    if (e <= 0) return static_cast<u16>(sign);
    if (e >= 31) return static_cast<u16>(sign | 0x7C00);
    return static_cast<u16>(sign | (e << 10) | (m >> 13));
}

// Parse a cooked .texture (TEXR container, Apple layout — same encoding as
// ContentToEngine.cpp create_texture_resource) and return mip 0 as RGBA16
// (f16) pixels for equirect upload. Bytes-per-pixel is derived from
// row_pitch/width (4 = RGBA8, 8 = RGBA16, 16 = RGBA32F); the container's
// format field is unreliable for editor-imported HDR files.
static bool LoadTexrEquirect(const std::string& path, u32& out_w, u32& out_h,
                             DataFormat& out_format, std::vector<u8>& out_pixels) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return false;
    std::vector<u8> data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (data.size() < 64 || data[0] != 'T' || data[1] != 'E' || data[2] != 'X' || data[3] != 'R') return false;

    u64 off = 8;
    u32 srcLen = 0;
    std::memcpy(&srcLen, data.data() + off, 4); off += 4 + srcLen;
    off += 7 * 4;
    if (off + 28 > data.size()) return false;

    u32 w = 0, h = 0, arraySz = 0, flags = 0, mips = 0, format = 0;
    std::memcpy(&w, data.data() + off, 4);
    std::memcpy(&h, data.data() + off + 4, 4);
    std::memcpy(&arraySz, data.data() + off + 8, 4);
    std::memcpy(&flags, data.data() + off + 12, 4);
    std::memcpy(&mips, data.data() + off + 16, 4);
    std::memcpy(&format, data.data() + off + 20, 4);
    off += 24;
    u32 compLen = 0;
    std::memcpy(&compLen, data.data() + off, 4); off += 4;
    if (arraySz == 0 || mips == 0 || compLen == 0 || off + compLen > data.size()) return false;

    uLongf decSize = (data.size() * 8 + 1) << 4; // generous upper bound
    std::vector<u8> dec(decSize);
    if (uncompress(dec.data(), &decSize, data.data() + off, compLen) != Z_OK) return false;
    dec.resize(decSize);

    // Walk slices to mip 0 / face 0: per slice {u64 skip, u32 row_pitch,
    // u32 slice_pitch, bytes[slice_pitch]}.
    u64 pos = 0;
    auto read_u32 = [&](u32& v) { if (pos + 4 > dec.size()) return false; std::memcpy(&v, dec.data() + pos, 4); pos += 4; return true; };
    for (u32 a = 0; a < arraySz; ++a) {
        for (u32 m = 0; m < mips; ++m) {
            u32 rp = 0, sp = 0;
            if (pos + 16 > dec.size()) return false;
            pos += 8; // unknown u64 header per slice
            if (!read_u32(rp) || !read_u32(sp)) return false;
            if (pos + sp > dec.size()) return false;
            if (a == 0 && m == 0) {
                if (w == 0 || h == 0 || rp == 0 || sp == 0) return false;
                out_w = w; out_h = h;
                const u64 blocksX = (w + 3) / 4, blocksY = (h + 3) / 4;
                if (rp == blocksX * 16 && sp == blocksX * blocksY * 16) {
                    // ASTC_4x4 — upload block data as-is, hardware decodes.
                    // sRGB variant: importer output is sRGB-encoded LDR;
                    // sampling decodes to linear so sky + IBL bake agree.
                    out_format = DataFormat::ASTC_4x4_sRGB;
                    out_pixels.assign(dec.data() + pos, dec.data() + pos + sp);
                    return true;
                }
                // Uncompressed rows may be padded by the cooker.  Derive the
                // texel size from the row pitch, but address source pixels by
                // row so that padding never leaks into the next scanline.
                const u64 bpp = rp / w;
                if (bpp != 4 && bpp != 8 && bpp != 16) return false;
                if (sp < rp * h) return false;
                out_format = DataFormat::RGBA16_Float;
                out_pixels.resize((size_t)w * h * 8);
                const u8* src = dec.data() + pos;
                for (u32 y = 0; y < h; ++y) {
                    const u8* srcRow = src + static_cast<size_t>(y) * rp;
                    for (u32 x = 0; x < w; ++x) {
                        const size_t px = static_cast<size_t>(y) * w + x;
                        const u8* srcPixel = srcRow + static_cast<size_t>(x) * bpp;
                        u8* dstPixel = out_pixels.data() + px * 8;
                        if (bpp == 4) {
                            for (int c = 0; c < 4; ++c) {
                                const u16 half = f32_to_f16(srcPixel[c] / 255.0f);
                                std::memcpy(dstPixel + c * 2, &half, sizeof(half));
                            }
                        } else if (bpp == 8) {
                            std::memcpy(dstPixel, srcPixel, 8);
                        } else {
                            for (int c = 0; c < 4; ++c) {
                                f32 v;
                                std::memcpy(&v, srcPixel + c * 4, sizeof(v));
                                const u16 half = f32_to_f16(v);
                                std::memcpy(dstPixel + c * 2, &half, sizeof(half));
                            }
                        }
                    }
                }
                return true;
            }
            pos += sp;
        }
    }
    return false;
}

} // anonymous namespace

// ============================================================================
// ForwardSceneRenderer Implementation
// ============================================================================

ForwardSceneRenderer::ForwardSceneRenderer() = default;
ForwardSceneRenderer::~ForwardSceneRenderer() { Shutdown(); }

bool ForwardSceneRenderer::Initialize(RHIDeviceBase* device, u32 render_width, u32 render_height,
                                       DataFormat backbuffer_format, bool world_lights) {
    if (initialized_) return true;

    // T4.6.5 complete: all 11 ForwardSceneRenderer shaders ported to SPIR-V
    // (parts 1-14), runtime wiring done (parts 15.1-15.4: instance buffer,
    // shadow VP, SoA streaming all wired via Vulkan descriptor writes),
    // Initialize() skip lifted (part 15.5), Editor render smoke passing
    // (part 15.6). Runs end-to-end on Vulkan via StandardRenderPipeline.
    if (device && device->GetPlatform() == RHIPlatform::Vulkan) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[ForwardSceneRenderer] Initializing on Vulkan (T4.6.5 parts 1-15 complete)"
                  << std::endl;
    }

    device_ = device;
    render_width_ = render_width;
    render_height_ = render_height;
    blit_target_format_ = backbuffer_format;
    forward_multilight_ = device_->GetPlatform() == RHIPlatform::D3D12 ||
                          (world_lights && (device_->GetPlatform() == RHIPlatform::Vulkan || device_->GetPlatform() == RHIPlatform::Metal));

    CreateSamplers();
    CreateDescriptorLayouts();
    CreateShaders();
    CreatePipelines();
    CreatePersistentResources();

    // Create triple-buffered CBs
    for (int i = 0; i < 3; i++) {
        BufferDesc desc{};
        desc.type = BufferType::Constant;
        desc.usage = GPUMemoryUsage::Dynamic;
        desc.memoryUsage = GPUMemoryUsage::Dynamic;

        desc.size = sizeof(ViewData);
        view_cb_[i] = device_->CreateBuffer(desc);

        desc.size = sizeof(SceneData);
        scene_cb_[i] = device_->CreateBuffer(desc);

        desc.size = sizeof(rhi::ForwardLightBuffer);
        light_cb_[i] = device_->CreateBuffer(desc);
    }

    // Each frame slot owns both cascade views and their Vulkan descriptors.
    {
        BufferDesc desc{};
        desc.type = BufferType::Constant;
        desc.usage = GPUMemoryUsage::Dynamic;
        desc.memoryUsage = GPUMemoryUsage::Dynamic;
        desc.size = sizeof(ViewData);
        for (auto& frame : shadow_cascades_) {
            for (auto& cascade : frame) {
                cascade.view = device_->CreateBuffer(desc);
                // 2026-11-27: Metal 也走描述符集。真机实测 slot-0 顶点别名覆盖
                // 会被 global_ds_ 的 buffer(0)（相机 VP）压过（ShadowDump 读回
                // 证实 shadow map 内容=相机视角深度），影子写/读矩阵不一致。
                DescriptorSetDesc setDesc{};
                setDesc.layout = global_set_layout_;
                cascade.set = device_->CreateDescriptorSet(setDesc);
            }
        }
    }

    // Create triple-buffered descriptor sets
    for (int i = 0; i < 3; i++) {
        DescriptorSetDesc desc{};
        desc.layout = global_set_layout_;
        global_ds_[i] = device_->CreateDescriptorSet(desc);

        if (device_->GetPlatform() != RHIPlatform::D3D12) {
            desc.layout = lighting_set_layout_;
            lighting_ds_[i] = device_->CreateDescriptorSet(desc);
        }

        // T4.6.5 part 4 Path B: Vulkan-only compute descriptor sets.
        if (device_->GetPlatform() == RHIPlatform::Vulkan) {
            desc.layout = lighting_compute_set_layout_;
            lighting_compute_ds_[i] = device_->CreateDescriptorSet(desc);
        }

        desc.layout = skybox_set_layout_;
        skybox_ds_[i] = device_->CreateDescriptorSet(desc);

        desc.layout = blit_set_layout_;
        blit_ds_[i] = device_->CreateDescriptorSet(desc);
    }

    // Streaming mesh default material DS — created after white_texture_ and
    // flat_normal_texture_ exist (CreatePersistentResources runs below).
    // All streaming meshes share this default (white albedo, flat normal);
    // per-mesh Material on StreamingMeshRecord is deferred (v1).
    streaming_material_ds_ = CreateStreamingMaterial(white_texture_);

    // These optional modules currently ship native shaders only.
    if (device_->GetPlatform() != RHIPlatform::Dawn) {
#ifndef DISABLE_PARTICLE_SYSTEM
        particle_pass_.initialize(device);
#ifndef DISABLE_PARTICLE_FX
        particle_fx_light_pass_.initialize(device);
        particle_fx_mesh_pass_.initialize(device);
#endif
#endif
        line_renderer_.Initialize(device_);
    }

    initialized_ = true;
    if (forward_multilight_ && !SetBuiltinPipeline(BuiltinScenePipeline::Forward)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to initialize forward viewport lighting\n";
    }
    PRIMAL_LOG_STREAM(Info, "Render") << "[ForwardSceneRenderer] Initialized (" << render_width << "x" << render_height << ")" << std::endl;
    return true;
}

void ForwardSceneRenderer::Shutdown() {
    if (!initialized_) return;
    initialized_ = false;
    ocean_mesh_ = nullptr;
    liquid_mesh_ = nullptr;

    // 先卸载场景(mesh/content 资产释放;此前 Shutdown 不调 UnloadScene,
    // 直连使用方Shutdown 即泄漏 rhi_mesh_assets 条目 — 退出时 free_list assert)
    if (scene_loaded_) UnloadScene();
    else ReserveTransientMeshes(id::invalid_id, 0);

    // Geometry line renderer
    line_renderer_.Shutdown();

#ifndef DISABLE_PARTICLE_SYSTEM
    particle_pass_.shutdown();
#ifndef DISABLE_PARTICLE_FX
    particle_fx_light_pass_.shutdown();
    particle_fx_mesh_pass_.shutdown();
#endif
#endif

    // Compiled graph-material variants reference the fallback textures and
    // default sampler below, so release them first.
    PurgeGraphMaterials();
    if (material_graph_vs_ != handles::INVALID_SHADER) { device_->DestroyShader(material_graph_vs_); material_graph_vs_ = handles::INVALID_SHADER; }
    if (graph_material_layout_ != handles::INVALID_PIPELINE_LAYOUT) { device_->DestroyPipelineLayout(graph_material_layout_); graph_material_layout_ = handles::INVALID_PIPELINE_LAYOUT; }
    if (graph_material_set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT) { device_->DestroyDescriptorSetLayout(graph_material_set_layout_); graph_material_set_layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT; }
    vt_mode_ = false;

    if (streaming_shadow_vs_ != handles::INVALID_SHADER) {
        device_->DestroyShader(streaming_shadow_vs_);
        streaming_shadow_vs_ = handles::INVALID_SHADER;
    }
    if (streaming_material_ds_ != handles::INVALID_DESCRIPTOR_SET) {
        device_->DestroyDescriptorSet(streaming_material_ds_);
        streaming_material_ds_ = handles::INVALID_DESCRIPTOR_SET;
    }
    // Destroy pipelines
    for (auto* p : {&gbuffer_pipeline_, &gbuffer_vt_pipeline_, &shadow_pipeline_, &lighting_pipeline_,
                    &skybox_pipeline_, &blit_pipeline_, &alphaclip_pipeline_, &unlit_pipeline_,
                    &foliage_pipeline_, &water_pipeline_, &transparent_pipeline_,
                    &forward_water_pipeline_, &forward_liquid_pipeline_,
                    &forward_transparent_pipeline_,
                    &streaming_pipeline_, &streaming_shadow_pipeline_}) {
        if (*p != handles::INVALID_PIPELINE) { device_->DestroyPipeline(*p); *p = handles::INVALID_PIPELINE; }
    }
    for (auto& frame : shadow_cascades_) {
        for (auto& cascade : frame) {
            if (cascade.set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(cascade.set);
            if (cascade.view != handles::INVALID_RESOURCE) device_->DestroyBuffer(cascade.view);
            cascade = {};
        }
    }
    auto releasePreset = [this](PresetResources& preset) {
        if (preset.pipeline != handles::INVALID_PIPELINE) device_->DestroyPipeline(preset.pipeline);
        if (preset.fragment != handles::INVALID_SHADER) device_->DestroyShader(preset.fragment);
        preset = {};
    };
    for (auto& preset : presets_) releasePreset(preset);
    releasePreset(multi_light_);
    for (auto& set : multi_light_sets_) {
        if (set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(set);
        set = handles::INVALID_DESCRIPTOR_SET;
    }
    active_preset_ = BuiltinScenePipeline::Forward;
    // Destroy layouts
    for (auto* l : {&multi_light_layout_, &gbuffer_layout_, &gbuffer_vt_layout_, &shadow_layout_, &lighting_layout_, &lighting_compute_layout_,
                    &skybox_layout_, &blit_layout_}) {
        if (*l != handles::INVALID_PIPELINE_LAYOUT) { device_->DestroyPipelineLayout(*l); *l = handles::INVALID_PIPELINE_LAYOUT; }
    }
    // Destroy descriptor set layouts
    for (auto* d : {&multi_light_set_layout_, &global_set_layout_, &material_set_layout_, &lighting_set_layout_, &lighting_compute_set_layout_,
                    &skybox_set_layout_, &blit_set_layout_}) {
        if (*d != handles::INVALID_DESCRIPTOR_SET_LAYOUT) { device_->DestroyDescriptorSetLayout(*d); *d = handles::INVALID_DESCRIPTOR_SET_LAYOUT; }
    }
    for (auto& slot : frame_instances_) {
        if (slot.buffer != handles::INVALID_RESOURCE) device_->DestroyBuffer(slot.buffer);
        slot = {};
    }
    // Destroy textures
    for (auto& sm : shadow_map_) {
        if (sm != handles::INVALID_RESOURCE) { device_->DestroyTexture(sm); sm = handles::INVALID_RESOURCE; }
    }
    for (int i = 0; i < 3; i++) {
        for (auto* t : {&gbuffer_albedo_[i], &gbuffer_normal_[i], &gbuffer_orm_[i],
                        &gbuffer_velocity_[i], &gbuffer_depth_[i], &lighting_output_[i]}) {
            if (*t != handles::INVALID_RESOURCE) { device_->DestroyTexture(*t); *t = handles::INVALID_RESOURCE; }
        }
        if (view_cb_[i] != handles::INVALID_RESOURCE) { device_->DestroyBuffer(view_cb_[i]); view_cb_[i] = handles::INVALID_RESOURCE; }
        if (scene_cb_[i] != handles::INVALID_RESOURCE) { device_->DestroyBuffer(scene_cb_[i]); scene_cb_[i] = handles::INVALID_RESOURCE; }
        // T4.6.5 part 6 Path B: Vulkan-only UBOs.
        if (lighting_global_ubos_[i] != handles::INVALID_RESOURCE) {
            device_->UnmapBuffer(lighting_global_ubos_[i]);
            device_->DestroyBuffer(lighting_global_ubos_[i]);
            lighting_global_ubos_[i] = handles::INVALID_RESOURCE;
            lighting_global_mapped_[i] = nullptr;
        }
        if (lighting_light_ubos_[i] != handles::INVALID_RESOURCE) {
            device_->UnmapBuffer(lighting_light_ubos_[i]);
            device_->DestroyBuffer(lighting_light_ubos_[i]);
            lighting_light_ubos_[i] = handles::INVALID_RESOURCE;
            lighting_light_mapped_[i] = nullptr;
        }
        if (light_cb_[i] != handles::INVALID_RESOURCE) { device_->DestroyBuffer(light_cb_[i]); light_cb_[i] = handles::INVALID_RESOURCE; }
    }
    // Destroy fallback textures
    if (white_texture_ != handles::INVALID_RESOURCE) { device_->DestroyTexture(white_texture_); white_texture_ = handles::INVALID_RESOURCE; }
    if (flat_normal_texture_ != handles::INVALID_RESOURCE) { device_->DestroyTexture(flat_normal_texture_); flat_normal_texture_ = handles::INVALID_RESOURCE; }
    if (black_cube_texture_ != handles::INVALID_RESOURCE) { device_->DestroyTexture(black_cube_texture_); black_cube_texture_ = handles::INVALID_RESOURCE; }
    // Destroy environment/IBL maps (owned when created via SetEnvironmentMap)
    for (auto* t : {&diffuse_irradiance_, &diffuse_cube_, &env_cube_, &irradiance_map_, &prefiltered_map_, &brdf_lut_}) {
        if (*t != handles::INVALID_RESOURCE) { device_->DestroyTexture(*t); *t = handles::INVALID_RESOURCE; }
    }
    env_map_path_.clear();
    diffuse_map_path_.clear();
    if (ibl_precomputer_) { ibl_precomputer_->Shutdown(); ibl_precomputer_.reset(); }
    // Destroy samplers
    if (default_sampler_ != handles::INVALID_SAMPLER) { device_->DestroySampler(default_sampler_); default_sampler_ = handles::INVALID_SAMPLER; }
    if (brdf_sampler_ != handles::INVALID_SAMPLER) { device_->DestroySampler(brdf_sampler_); brdf_sampler_ = handles::INVALID_SAMPLER; }

    device_ = nullptr;
}

// ============================================================================
// Initialization sub-methods
// ============================================================================

void ForwardSceneRenderer::CreateSamplers() {
    SamplerDesc linearWrap{
        .minFilter = FilterMode::Linear, .magFilter = FilterMode::Linear, .mipFilter = FilterMode::Linear,
        .addressU = TextureAddressMode::Wrap, .addressV = TextureAddressMode::Wrap, .addressW = TextureAddressMode::Wrap,
        .comparisonFunc = ComparisonFunc::Never,
    };
    default_sampler_ = device_->CreateSampler(linearWrap);

    SamplerDesc linearClamp{
        .minFilter = FilterMode::Linear, .magFilter = FilterMode::Linear,
        .addressU = TextureAddressMode::Clamp, .addressV = TextureAddressMode::Clamp,
        .comparisonFunc = ComparisonFunc::Never,
    };
    brdf_sampler_ = device_->CreateSampler(linearClamp);
}

void ForwardSceneRenderer::CreateDescriptorLayouts() {
    // Global set (ViewData + SceneData)
    {
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex | ShaderStage::Pixel},
            {1, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex | ShaderStage::Pixel},
        };
        // T4.6.5 part 13: Vulkan DepthOnly.vert declares instanceData SSBO at
        // set 0 binding 2 for skeletal/PCG instancing. Add StorageBuffer binding
        // on Vulkan only — Metal path uses [[buffer(N)]] auto-binding and
        // doesn't need a descriptor slot. Declaring an extra binding that
        // other shaders (GBuffer.vert) don't use is valid in Vulkan (just
        // unused).
        //
        // T4.6.5 part 15: Vulkan StreamingGBuffer.vert declares three more SoA
        // SSBOs at set 0 bindings 3/4/5 (positions, elements, indices) for
        // manual indexed drawing indirection. Metal path uses BindVertexBuffers
        // (20,3,...) + per-vertex [[buffer(N)]] semantics; Vulkan cannot express
        // `attributes[indices[gl_VertexIndex]]` via vkCmdBindVertexBuffers alone,
        // so we expose the SoA buffers as SSBOs and replicate the indirection
        // in GLSL. RenderStreamingMeshes still calls BindVertexBuffers(20,3,...)
        // on Vulkan (no-op until C++ wires up the SoA descriptor set writes);
        // the streaming_pipeline_ creation succeeds and an early-out in
        // RenderStreamingMeshes skips draws when streaming_material_ds_ is the
        // default white-fallback DS.
        if (device_->GetPlatform() == RHIPlatform::Vulkan ||
            device_->GetPlatform() == RHIPlatform::D3D12) {
            // D3D12 与 Vulkan 同形：spirv-cross 产出的 HLSL 保持同一组 flat
            // SSBO 绑定（set0 b2-b5），仅字节来源（.cso）不同。
            DescriptorSetLayoutBinding vkBindings[] = {
                bindings[0],
                bindings[1],
                {2, DescriptorType::StorageBuffer, 1, ShaderStage::Vertex},
                {3, DescriptorType::StorageBuffer, 1, ShaderStage::Vertex},
                {4, DescriptorType::StorageBuffer, 1, ShaderStage::Vertex},
                {5, DescriptorType::StorageBuffer, 1, ShaderStage::Vertex},
            };
            global_set_layout_ = device_->CreateDescriptorSetLayout({6, vkBindings});
        } else {
            global_set_layout_ = device_->CreateDescriptorSetLayout({2, bindings});
        }
    }
    // Material set (albedo + normal + ORM + sampler)
    {
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {1, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {2, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {3, DescriptorType::Sampler, 1, ShaderStage::Pixel},
        };
        material_set_layout_ = device_->CreateDescriptorSetLayout({4, bindings});
    }
    // VT M2.14: VT 材质 set — 页表 + 3 层 atlas + 采样器 + 参数 UBO + feedback
    // (GBufferVT.frag set 1 布局;GBufferVT.metal texture(0..3)/sampler(4)/buffer(5,6))
    {
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::SampledImage,  1, ShaderStage::Pixel},
            {1, DescriptorType::SampledImage,  1, ShaderStage::Pixel},
            {2, DescriptorType::SampledImage,  1, ShaderStage::Pixel},
            {3, DescriptorType::SampledImage,  1, ShaderStage::Pixel},
            {4, DescriptorType::Sampler,       1, ShaderStage::Pixel},
            {5, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel},
            {6, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel, nullptr, DescriptorBindingFlags::WritableStorage},
        };
        material_set_vt_layout_ = device_->CreateDescriptorSetLayout({7, bindings});
    }
    // Lighting set (13 bindings). On Dawn the depth texture (binding 5) AND
    // shadow maps (bindings 6/7) must be SampledDepthImage so WGSL can declare
    // them as `texture_depth_2d` — WebGPU rejects binding a depth-format
    // texture to a regular Float-sampled slot. Irradiance/prefilter (8/9) are
    // cube maps: isCube=true so Dawn creates a CubeView dimension.
    if (device_->GetPlatform() != RHIPlatform::D3D12) {
        const auto depthType = device_->GetPlatform() == RHIPlatform::Dawn
            ? DescriptorType::SampledDepthImage : DescriptorType::SampledImage;
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel},
            {1, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel},
            {2, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {3, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {4, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {5, depthType,                   1, ShaderStage::Pixel},
            {6, depthType,                   1, ShaderStage::Pixel},
            {7, depthType,                   1, ShaderStage::Pixel},
            {8, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr, DescriptorBindingFlags::None, DataFormat::RGBA16_Float, false, false, true},
            {9, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr, DescriptorBindingFlags::None, DataFormat::RGBA16_Float, false, false, true},
            {10, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {11, DescriptorType::Sampler, 1, ShaderStage::Pixel},
            {12, DescriptorType::Sampler, 1, ShaderStage::Pixel},
            {13, DescriptorType::StorageBuffer, 1, ShaderStage::Pixel},
            // iOS 真机（2026-11-27）：fragmentLighting_v3 声明 shadowMoments0/1
            // 于 texture 13/14——缺失绑定时 Metal 校验断言终止进程（模拟器
            // GPU 捕获实测）。VSM 路径未启用时不采样，占位绑定即可。
            {13, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {14, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
        };
        lighting_set_layout_ = device_->CreateDescriptorSetLayout({device_->GetPlatform() == RHIPlatform::Metal ? 16u : (device_->GetPlatform() == RHIPlatform::Dawn ? 13u : 14u), bindings});
    }
    // T4.6.5 part 4 Path B: Vulkan-only compute lighting set (matches existing
    // Engine/Graphics/Vulkan/shaders/DeferredLighting.spv bindings).
    // Metal path keeps the 13-binding lighting_set_layout_ above.
    if (device_->GetPlatform() == RHIPlatform::Vulkan) {
        DescriptorSetLayoutBinding bindings[] = {
            {0,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {1,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {2,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {3,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {4,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {5,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {6,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {7,  DescriptorType::SampledImage,   1, ShaderStage::Compute},
            {8,  DescriptorType::Sampler,        1, ShaderStage::Compute},
            {9,  DescriptorType::UniformBuffer,  1, ShaderStage::Compute},
            {10, DescriptorType::UniformBuffer,  1, ShaderStage::Compute},
            {11, DescriptorType::StorageImage,   1, ShaderStage::Compute},
        };
        lighting_compute_set_layout_ = device_->CreateDescriptorSetLayout({12, bindings});
    }
    // Skybox set — binding 2 is a texture_cube, needs isCube=true on Dawn.
    {
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex},
            {1, DescriptorType::UniformBuffer, 1, ShaderStage::Vertex},
            {2, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr, DescriptorBindingFlags::None, DataFormat::RGBA16_Float, false, false, true},
            {3, DescriptorType::Sampler, 1, ShaderStage::Pixel},
        };
        skybox_set_layout_ = device_->CreateDescriptorSetLayout({4, bindings});
    }
    // Blit set
    {
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {1, DescriptorType::Sampler, 1, ShaderStage::Pixel},
            {2, DescriptorType::SampledImage, 1, ShaderStage::Pixel}, // albedo
            {3, DescriptorType::SampledImage, 1, ShaderStage::Pixel}, // world normals
            {4, DescriptorType::SampledImage, 1, ShaderStage::Pixel}, // depth
            {5, DescriptorType::SampledImage, 1, ShaderStage::Pixel}, // ORM
            {6, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel}, // view and inverse VP
        };
        blit_set_layout_ = device_->CreateDescriptorSetLayout({device_->GetPlatform() == RHIPlatform::Metal ? 7u : 2u, bindings});
    }
}

static std::string LoadSceneWGSL(const char* module) {
#ifdef __EMSCRIPTEN__
    return dawn::LoadWGSL(module);
#else
    return ReadFileToString(utils::ShaderRegistry::ResolveShaderPath(std::string("Engine/Graphics/Dawn/shaders/") + module + ".wgsl"));
#endif
}

void ForwardSceneRenderer::CreateShaders() {
    if (device_->GetPlatform() == RHIPlatform::Dawn) {
        auto loadWgsl = [this](const char* name, const char* entry, ShaderStage stage) -> ShaderHandle {
            std::string src = LoadSceneWGSL(name);
            if (src.empty()) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Dawn: failed to load WGSL: "
                          << name << "/" << entry << std::endl;
                return handles::INVALID_SHADER;
            }
            auto handle = device_->CreateShader(src.data(), src.size(), stage, entry);
            if (handle == handles::INVALID_SHADER) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Dawn: failed to compile WGSL: "
                          << name << "/" << entry << std::endl;
            }
            return handle;
        };

        gbuffer_vs_  = loadWgsl("ForwardScene/GBuffer",          "vertexMain",         ShaderStage::Vertex);
        gbuffer_ps_  = loadWgsl("ForwardScene/GBuffer",          "fragmentMain",       ShaderStage::Pixel);
        shadow_vs_   = loadWgsl("ForwardScene/DepthOnly",        "shadow_mapping_vs",  ShaderStage::Vertex);
        lighting_vs_ = loadWgsl("ForwardScene/DeferredLighting", "vertexMain",         ShaderStage::Vertex);
        lighting_ps_ = loadWgsl("ForwardScene/DeferredLighting", "fragmentLighting_v3", ShaderStage::Pixel);
        blit_vs_     = loadWgsl("ForwardScene/Blit",             "vertexMain",         ShaderStage::Vertex);
        blit_ps_     = loadWgsl("ForwardScene/Blit",             "fragmentBlit",       ShaderStage::Pixel);
        skybox_vs_   = loadWgsl("ForwardScene/Skybox",           "vertexSkybox",       ShaderStage::Vertex);
        forward_water_vs_ = loadWgsl("ForwardScene/OceanWater", "vertexMain", ShaderStage::Vertex);
        forward_water_ps_ = loadWgsl("ForwardScene/OceanWater", "fragmentMain", ShaderStage::Pixel);
        skybox_ps_   = loadWgsl("ForwardScene/Skybox",           "fragmentSkybox",     ShaderStage::Pixel);
        return;
    }
    const RHIPlatform platform = device_->GetPlatform();
    auto load = [this, platform](const char* file, const char* entry, ShaderStage stage) -> ShaderHandle {
        auto src = LoadShaderSource(file, platform, stage);
        if (src.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load shader: " << file << "/" << entry << std::endl;
            return handles::INVALID_SHADER;
        }
        // Vulkan SPIR-V files use "main" entry point by convention; Metal uses
        // named entries. Exception: DeferredLighting.spv is a Dawn WGSL→SPIR-V
        // product (naga) that keeps its original WGSL entry "deferred_lighting_cs".
        const char* useEntry = entry;
        if (platform == RHIPlatform::Vulkan) {
            const bool isLightingCompute =
                (std::strcmp(file, "DeferredLighting") == 0) &&
                (stage == ShaderStage::Compute);
            useEntry = isLightingCompute ? "deferred_lighting_cs" : "main";
        }
        auto handle = device_->CreateShader(src.data(), src.size(), stage, useEntry);
        if (handle == handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to compile shader: " << file << "/" << entry << std::endl;
        }
        return handle;
    };

    gbuffer_vs_ = load("GBuffer", "vertexMain", ShaderStage::Vertex);
    gbuffer_ps_ = load("GBuffer", "fragmentMain", ShaderStage::Pixel);
    // VT M2.14: 变体缺失不阻塞(shader 文件未部署时保持 INVALID,走原管线)
    gbuffer_vt_ps_ = load("GBufferVT", "fragmentMain", ShaderStage::Pixel);
    shadow_vs_ = load("DepthOnly", "shadow_mapping_vs", ShaderStage::Vertex);

    // T4.6.5 part 5 Path B: Vulkan loads single compute shader for lighting
    // (existing Engine/Graphics/Vulkan/shaders/DeferredLighting.spv). The
    // Metal vert/frag path stays untouched.
    if (platform == RHIPlatform::Vulkan) {
        // entry name "deferred_lighting_cs" is rewritten inside `load` for this
        // specific file/stage combination (see load lambda above).
        lighting_cs_ = load("DeferredLighting", "deferred_lighting_cs", ShaderStage::Compute);
    } else if (platform != RHIPlatform::D3D12) {
        lighting_vs_ = load("DeferredLighting", "vertexMain", ShaderStage::Vertex);
        lighting_ps_ = load("DeferredLighting", "fragmentLighting_v3", ShaderStage::Pixel);
    }
    // T4.6.5 part 3: Vulkan uses dedicated Blit shaders (Path A); Metal still
    // uses the multi-entry DeferredLighting.metal fragmentBlit. R13: D3D12 与
    // Vulkan 同走 Blit.vert/frag 镜像（Metal fragmentBlit 多入口形态在 DXIL
    // 单入口镜像里不存在）。
    if (platform == RHIPlatform::Vulkan || platform == RHIPlatform::D3D12) {
        blit_vs_ = load("Blit", "main", ShaderStage::Vertex);
        // The editor's multi-light pass writes linear HDR. StandardRenderPipeline
        // already tone maps its own output and uses the ordinary Blit variant.
        blit_ps_ = load(forward_multilight_ ? "SceneBlit" : "Blit", "main", ShaderStage::Pixel);
    } else {
        blit_vs_ = load("DeferredLighting", "vertexMain", ShaderStage::Vertex);
        blit_ps_ = load("DeferredLighting", "fragmentBlit", ShaderStage::Pixel);
    }

    skybox_vs_ = load("Skybox", "vertexSkybox", ShaderStage::Vertex);
    skybox_ps_ = load("Skybox", "fragmentSkybox", ShaderStage::Pixel);

    // Technique-specific shaders
    // AlphaClip changes only the pixel shader on the two SSBO backends.
    // Share GBuffer's integer instance flag and D3D12 draw-base offset.
    alphaclip_vs_ = platform == RHIPlatform::Metal
        ? load("GBufferAlphaClip", "vertexMain", ShaderStage::Vertex) : gbuffer_vs_;
    alphaclip_ps_ = load("GBufferAlphaClip", "fragmentMain", ShaderStage::Pixel);
    unlit_vs_ = load("GBufferUnlit", "vertexMain", ShaderStage::Vertex);
    unlit_ps_ = load("GBufferUnlit", "fragmentMain", ShaderStage::Pixel);
    foliage_vs_ = load("GBufferFoliage", "vertexMain", ShaderStage::Vertex);
    foliage_ps_ = load("GBufferFoliage", "fragmentMain", ShaderStage::Pixel);
    water_vs_ = load("GBufferWater", "vertexMain", ShaderStage::Vertex);
    water_ps_ = load("GBufferWater", "fragmentMain", ShaderStage::Pixel);
    transparent_vs_ = load("GBufferTransparent", "vertexMain", ShaderStage::Vertex);
    transparent_ps_ = load("GBufferTransparent", "fragmentMain", ShaderStage::Pixel);

    // Forward pass shaders for Water/Transparent (inline PBR, rendered after deferred lighting).
    // T4.6.5 part 14: Metal funnels 4 entry points into one ForwardTransparency.metal; Vulkan
    // splits them into 4 SPIR-V files with a single `main` entry each.
    // R28：D3D12 镜像与 Vulkan 同源同形（build_d3d12_shaders.py 的
    // Forward/ForwardWater|ForwardTransparent 四件），此前落入 Metal 命名分支
    // 去 load("ForwardTransparency")——水/透明两 VS 共用一个 cso 名且镜像树里
    // 根本没有该产物（init 期 4 条 fail-soft 加载失败）。
    if (platform == RHIPlatform::Vulkan || platform == RHIPlatform::D3D12) {
        forward_water_vs_ = load("ForwardWater", "main", ShaderStage::Vertex);
        forward_water_ps_ = load("ForwardWater", "main", ShaderStage::Pixel);
        forward_transparent_vs_ = load("ForwardTransparent", "main", ShaderStage::Vertex);
        forward_transparent_ps_ = load("ForwardTransparent", "main", ShaderStage::Pixel);
    } else {
        forward_water_vs_ = load("ForwardTransparency", "forwardWaterVS", ShaderStage::Vertex);
        forward_water_ps_ = load("ForwardTransparency", "forwardWaterFS", ShaderStage::Pixel);
        forward_transparent_vs_ = load("ForwardTransparency", "forwardTransparentVS", ShaderStage::Vertex);
        forward_transparent_ps_ = load("ForwardTransparency", "forwardTransparentFS", ShaderStage::Pixel);
    }

    // Streaming mesh shaders (Phase 9.3b Task 12) — SoA vertex pulling
    if (device_->GetPlatform() == RHIPlatform::Metal)
        streaming_shadow_vs_ = load("StreamingGBuffer", "streamingShadowMain", ShaderStage::Vertex);
    streaming_vs_ = load("StreamingGBuffer", "streamingVertexMain", ShaderStage::Vertex);
    streaming_ps_ = load("StreamingGBuffer", "streamingFragmentMain", ShaderStage::Pixel);

    // Companion VS for material-graph generated fragments. Pairs with any
    // emitter-produced pixel shader with the matching VertexOut contract.
    // Metal-only for now: MaterialGraphVertex.metal is the runtime-compile
    // source; no Vulkan .vert/.spv variant exists, and loading it there would
    // just log a failure every run (graph materials are an editor/Metal path).
    if (platform == RHIPlatform::Metal) {
        material_graph_vs_ = load("MaterialGraphVertex", "vertexMainMaterialGraph", ShaderStage::Vertex);
    }
}

// Configure vertex layout for geometry-rendering pipelines. Matches GBuffer.metal
// VertexInput struct: position at offset 0 (12B), ColorTSign 12 (4B),
// Normal 16 (4B), Tangent 20 (4B), UV 24 (8B). Stride 32B, bound at slot 20
// by RenderMesh::Draw(cmd, count, 0, 20). Without this, Metal sees no vertex
// attributes and the vertex shader reads garbage → spheres don't transform →
// no depth writes → black viewport.
static void ConfigureGeometryVertexLayout(GraphicsPipelineDesc& desc) {
    desc.vertexAttributes.push_back({0, 20, DataFormat::RGB32_Float, 0});
    desc.vertexAttributes.push_back({1, 20, DataFormat::R32_UInt,    12});
    desc.vertexAttributes.push_back({2, 20, DataFormat::RG16_UInt,   16});
    desc.vertexAttributes.push_back({3, 20, DataFormat::RG16_UInt,   20});
    desc.vertexAttributes.push_back({4, 20, DataFormat::RG32_Float,  24});
    desc.vertexBindings.push_back({20, 32, true});
}

static void PopulateDawnVertexInput(RHIPlatform platform, GraphicsPipelineDesc& desc) {
    // Helper: WebGPU cannot expose bound vertex buffers as storage, so we use
    // standard @location(N) attributes (5 vertex inputs at slot 0, stride 32B)
    // and instance-rate attributes for ForwardInstanceData at slot 1 (96B stride).
    // Metal keeps the legacy slot-20/3 vertex-pulling pattern.
    if (platform == RHIPlatform::Dawn) {
        // Vertex attributes (slot 0, 32B stride):
        //   position(0-11) | color_t_sign(12-15) | packed_normal(16-19)
        //   | packed_tangent(20-23) | uv(24-31)
        // Instance attributes (slot 1, 96B stride = sizeof(ForwardInstanceData)):
        //   transform mat4x4 (4 rows) | baseColor vec4 | roughness/metallic/alphaCutoff/pad
        utl::vector<rhi::VertexInputAttribute> attrs(11);
        attrs[0]  = {0,  0, rhi::DataFormat::RGB32_Float, 0};   // position
        attrs[1]  = {1,  0, rhi::DataFormat::R32_UInt,    12};  // color_t_sign
        attrs[2]  = {2,  0, rhi::DataFormat::R32_UInt,    16};  // packed_normal
        attrs[3]  = {3,  0, rhi::DataFormat::R32_UInt,    20};  // packed_tangent
        attrs[4]  = {4,  0, rhi::DataFormat::RG32_Float,  24};  // uv
        attrs[5]  = {5,  1, rhi::DataFormat::RGBA32_Float, 0};  // transform row 0
        attrs[6]  = {6,  1, rhi::DataFormat::RGBA32_Float, 16}; // transform row 1
        attrs[7]  = {7,  1, rhi::DataFormat::RGBA32_Float, 32}; // transform row 2
        attrs[8]  = {8,  1, rhi::DataFormat::RGBA32_Float, 48}; // transform row 3
        attrs[9]  = {9,  1, rhi::DataFormat::RGBA32_Float, 64}; // baseColor
        attrs[10] = {10, 1, rhi::DataFormat::RGBA32_Float, 80}; // roughness/metallic/alphaCutoff/pad
        desc.vertexAttributes = attrs;
        utl::vector<rhi::VertexInputBinding> binds(2);
        binds[0] = {0, 32, true};   // perVertex
        binds[1] = {1, 96, false};  // perInstance
        desc.vertexBindings = binds;
    }
}

bool ForwardSceneRenderer::PrepareVTPipeline() {
    if (gbuffer_vt_pipeline_ != handles::INVALID_PIPELINE) return true;
    if (gbuffer_vs_ == handles::INVALID_SHADER || gbuffer_vt_ps_ == handles::INVALID_SHADER ||
        global_set_layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT ||
        material_set_vt_layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    if (gbuffer_vt_layout_ == handles::INVALID_PIPELINE_LAYOUT) {
        PushConstantRange modelPush{ShaderStage::Vertex, 0, sizeof(PCGPushConsts)};
        DescriptorSetLayoutHandle sets[] = {global_set_layout_, material_set_vt_layout_};
        gbuffer_vt_layout_ = device_->CreatePipelineLayout({2, sets, 1, &modelPush});
        if (gbuffer_vt_layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;
    }
    GraphicsPipelineDesc desc{};
    desc.layout = gbuffer_vt_layout_;
    desc.vertexShader = gbuffer_vs_;
    desc.pixelShader = gbuffer_vt_ps_;
    desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
    desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
    desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
    desc.renderTargetFormats[3] = DataFormat::RG16_Float;
    desc.renderTargetCount = 4;
    desc.depthStencilFormat = DataFormat::D32_Float;
    desc.enableDepthTest = true;
    desc.enableDepthWrite = true;
    desc.depthFunc = ComparisonFunc::Less;
    desc.cullMode = CullMode::None;
    PopulateDawnVertexInput(device_->GetPlatform(), desc);
    if (device_->GetPlatform() == RHIPlatform::Vulkan ||
        device_->GetPlatform() == RHIPlatform::D3D12) {
        utl::vector<VertexInputAttribute> attrs(5);
        attrs[0] = {0, 0, DataFormat::RGB32_Float, 0};   // position
        attrs[1] = {1, 0, DataFormat::R32_UInt,     12};  // colorTSign
        attrs[2] = {2, 0, DataFormat::RG16_UInt,    16};  // normal
        attrs[3] = {3, 0, DataFormat::RG16_UInt,    20};  // tangent
        attrs[4] = {4, 0, DataFormat::RG32_Float,   24};  // uv
        desc.vertexAttributes = attrs;
        utl::vector<VertexInputBinding> binds(1);
        binds[0] = {0, 32, true};
        desc.vertexBindings = binds;
    }
    gbuffer_vt_pipeline_ = device_->CreateGraphicsPipeline(desc);
    return gbuffer_vt_pipeline_ != handles::INVALID_PIPELINE;
}

bool ForwardSceneRenderer::PrepareLightingPipeline() {
    if (lighting_pipeline_ != handles::INVALID_PIPELINE) return true;
    if (lighting_vs_ == handles::INVALID_SHADER || lighting_ps_ == handles::INVALID_SHADER ||
        lighting_set_layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    if (lighting_layout_ == handles::INVALID_PIPELINE_LAYOUT) {
        lighting_layout_ = device_->CreatePipelineLayout({1, &lighting_set_layout_});
        if (lighting_layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;
    }
    GraphicsPipelineDesc desc{};
    desc.layout = lighting_layout_;
    desc.vertexShader = lighting_vs_;
    desc.pixelShader = lighting_ps_;
    desc.renderTargetFormats[0] = DataFormat::RGBA16_Float;
    desc.renderTargetCount = 1;
    desc.depthStencilFormat = DataFormat::Unknown;
    desc.enableDepthTest = false;
    desc.enableDepthWrite = false;
    desc.cullMode = CullMode::None;
    desc.vertexAttributes.clear();
    desc.vertexBindings.clear();
    lighting_pipeline_ = device_->CreateGraphicsPipeline(desc);
    return lighting_pipeline_ != handles::INVALID_PIPELINE;
}

void ForwardSceneRenderer::CreatePipelines() {
    // A deferred graph can use the scene registry without drawing through FSR.
    // D3D12 creates these variants at the first VT LoadScene or Forward Render.
    const bool prepareOptional = device_->GetPlatform() != RHIPlatform::D3D12;

    // Offset 0 is 4-byte aligned as Vulkan requires (VUID-VkPushConstantRange-
    // offset-00295); Metal ignores the offset parameter (reserved buffer index).
    PushConstantRange modelPush{ShaderStage::Vertex, 0, sizeof(PCGPushConsts)};

    // T4.6.5 part 14: every GBuffer-style vert shader (GBuffer, AlphaClip, Unlit,
    // Foliage, Water, Transparent, ForwardWater, ForwardTransparent) declares
    // the same 5-location vertex input matching the engine VertexInput layout
    // (32-byte stride). Apply the declaration on Vulkan only — Metal relies on
    // [[buffer(N)]] auto-binding from the shader. StreamingGBuffer uses SoA
    // SSBOs (no vertex attributes); Skybox/Blit are procedural (cleared).
    auto applyGBufferVertexInput = [this](GraphicsPipelineDesc& desc) {
        // D3D12 与 Vulkan 同形：spirv-cross HLSL 顶点输入走 TEXCOORDN 语义表，
        // 需要同一份显式 location 声明；Metal 才依赖 [[buffer(N)]] 自动绑定。
        if (device_->GetPlatform() != RHIPlatform::Vulkan &&
            device_->GetPlatform() != RHIPlatform::D3D12) return;
        utl::vector<VertexInputAttribute> attrs(5);
        attrs[0] = {0, 0, DataFormat::RGB32_Float, 0};
        attrs[1] = {1, 0, DataFormat::R32_UInt,     12};
        attrs[2] = {2, 0, DataFormat::RG16_UInt,    16};
        attrs[3] = {3, 0, DataFormat::RG16_UInt,    20};
        attrs[4] = {4, 0, DataFormat::RG32_Float,   24};
        desc.vertexAttributes = attrs;
        utl::vector<VertexInputBinding> binds(1);
        binds[0] = {0, 32, true};
        desc.vertexBindings = binds;
    };

    // GBuffer
    {
        DescriptorSetLayoutHandle sets[] = {global_set_layout_, material_set_layout_};
        gbuffer_layout_ = device_->CreatePipelineLayout({2, sets, 1, &modelPush});

        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = gbuffer_vs_;
        desc.pixelShader = gbuffer_ps_;
        desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[3] = DataFormat::RG16_Float;
        desc.renderTargetCount = 4;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        PopulateDawnVertexInput(device_->GetPlatform(), desc);

        // T4.6.5 part 12: Vulkan needs explicit vertex input declaration.
        // Mirror ForwardRenderer bypassProd pattern (cpp:347-356): single
        // binding stride=32, 5 attributes. Use RG16_UInt for normal/tangent
        // to match GBuffer.vert's `uvec2` declaration (ForwardRenderer uses
        // R32_UInt because ForwardPBR_Lite reads them as u32; GBuffer.vert
        // declares uvec2 so we use the 2-component RG16_UInt format).
        if (device_->GetPlatform() == RHIPlatform::Vulkan ||
            device_->GetPlatform() == RHIPlatform::D3D12) {
            utl::vector<VertexInputAttribute> attrs(5);
            attrs[0] = {0, 0, DataFormat::RGB32_Float, 0};   // position
            attrs[1] = {1, 0, DataFormat::R32_UInt,     12};  // colorTSign
            attrs[2] = {2, 0, DataFormat::RG16_UInt,    16};  // normal (packed_ushort2)
            attrs[3] = {3, 0, DataFormat::RG16_UInt,    20};  // tangent (packed_ushort2)
            attrs[4] = {4, 0, DataFormat::RG32_Float,   24};  // uv
            desc.vertexAttributes = attrs;
            utl::vector<VertexInputBinding> binds(1);
            binds[0] = {0, 32, true};
            desc.vertexBindings = binds;
        }
        gbuffer_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    if (prepareOptional) PrepareVTPipeline();

    // Material-graph variants: same GBuffer render state, but the material
    // set carries kMaxGraphTextures images (bindings 0..7) + sampler at 8 —
    // the binding convention MetalEmitter's world mode emits.
    {
        std::vector<DescriptorSetLayoutBinding> graphBindings;
        graphBindings.reserve(kMaxGraphTextures + 1);
        for (u32 i = 0; i < kMaxGraphTextures; ++i) {
            graphBindings.push_back({i, DescriptorType::SampledImage, 1, ShaderStage::Pixel});
        }
        graphBindings.push_back({kMaxGraphTextures, DescriptorType::Sampler, 1, ShaderStage::Pixel});
        graph_material_set_layout_ =
            device_->CreateDescriptorSetLayout({(u32)graphBindings.size(), graphBindings.data()});

        DescriptorSetLayoutHandle graphSets[] = {global_set_layout_, graph_material_set_layout_};
        // offset 必须 4 对齐（VUID-VkPushConstantRange-offset-00295）；shader 块从 0 开始，
        // Metal 端忽略 offset 参数，两端统一 0。
        PushConstantRange modelPush{ShaderStage::Vertex, 0, sizeof(PCGPushConsts)};
        graph_material_layout_ = device_->CreatePipelineLayout({2, graphSets, 1, &modelPush});
    }

    // Shadow
    {
        DescriptorSetLayoutHandle sets[] = {global_set_layout_, material_set_layout_};
        shadow_layout_ = device_->CreatePipelineLayout({2, sets, 1, &modelPush});

        GraphicsPipelineDesc desc{};
        desc.layout = shadow_layout_;
        desc.vertexShader = shadow_vs_;
        desc.renderTargetCount = 0;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        PopulateDawnVertexInput(device_->GetPlatform(), desc);
        // T4.6.5 part 13: DepthOnly.vert reads only `in_position` at location 0.
        // Same 32-byte stride as GBuffer, but only the position attribute is
        // declared (shader doesn't read normal/uv/etc).
        if (device_->GetPlatform() == RHIPlatform::Vulkan || device_->GetPlatform() == RHIPlatform::D3D12) {
            utl::vector<VertexInputAttribute> attrs(1);
            attrs[0] = {0, 0, DataFormat::RGB32_Float, 0};
            desc.vertexAttributes = attrs;
            utl::vector<VertexInputBinding> binds(1);
            binds[0] = {0, 32, true};
            desc.vertexBindings = binds;
        }
        shadow_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Lighting
    if (device_->GetPlatform() == RHIPlatform::Vulkan) {
        // T4.6.5 part 5 Path B: Vulkan uses compute dispatch. Existing .spv
        // declares workgroup_size 8x8x1; threadGroupSize here is informational
        // (actual dispatch happens at bind site with explicit group counts).
        lighting_compute_layout_ = device_->CreatePipelineLayout({1, &lighting_compute_set_layout_});

        ComputePipelineDesc desc{};
        desc.layout = lighting_compute_layout_;
        desc.computeShader = lighting_cs_;
        desc.threadGroupSize = {8, 8, 1};
        lighting_pipeline_ = device_->CreateComputePipeline(desc);
    } else if (prepareOptional) {
        PrepareLightingPipeline();
    }
    // Skybox
    {
        skybox_layout_ = device_->CreatePipelineLayout({1, &skybox_set_layout_});

        GraphicsPipelineDesc desc{};
        desc.layout = skybox_layout_;
        desc.vertexShader = skybox_vs_;
        desc.pixelShader = skybox_ps_;
        desc.renderTargetFormats[0] = DataFormat::RGBA16_Float;
        desc.renderTargetCount = 1;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = false;
        desc.depthFunc = ComparisonFunc::LessEqual;
        desc.cullMode = CullMode::None;
        skybox_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Blit
    {
        blit_layout_ = device_->CreatePipelineLayout({1, &blit_set_layout_});

        blit_pipeline_ = CreateFullscreenPipeline(blit_ps_, blit_layout_, blit_target_format_);
    }
    // Forward Water — single RT (lighting_output_), blend over deferred result, depth test against GBuffer
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = forward_water_vs_;
        desc.pixelShader = forward_water_ps_;
        desc.renderTargetFormats[0] = DataFormat::RGBA16_Float;
        desc.renderTargetCount = 1;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = false;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        desc.enableBlend = true;
        desc.srcColorBlendFactor = BlendFactor::SrcAlpha;
        desc.dstColorBlendFactor = BlendFactor::InvSrcAlpha;
        desc.colorBlendOp = BlendOp::Add;
        desc.srcAlphaBlendFactor = BlendFactor::One;
        desc.dstAlphaBlendFactor = BlendFactor::InvSrcAlpha;
        desc.alphaBlendOp = BlendOp::Add;
        if (device_->GetPlatform() == RHIPlatform::Dawn) {
            PopulateDawnVertexInput(device_->GetPlatform(), desc);
            desc.vertexAttributes.resize(5);
            desc.vertexBindings.resize(1);
        } else {
            applyGBufferVertexInput(desc);
        }
        forward_water_pipeline_ = device_->CreateGraphicsPipeline(desc);
        GraphicsPipelineDesc liquidDesc = desc;
        liquidDesc.enableDepthWrite = true;
        liquidDesc.enableBlend = false;
        liquidDesc.cullMode = CullMode::None;
        forward_liquid_pipeline_ = device_->CreateGraphicsPipeline(liquidDesc);
    }
    // The remaining material techniques use native shaders.
    if (device_->GetPlatform() == RHIPlatform::Dawn) return;
    // AlphaClip technique — shares gbuffer layout, different shader
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = alphaclip_vs_;
        desc.pixelShader = alphaclip_ps_;
        desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[3] = DataFormat::RG16_Float;
        desc.renderTargetCount = 4;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        applyGBufferVertexInput(desc);
        alphaclip_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Unlit technique — shares gbuffer layout, different shader
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = unlit_vs_;
        desc.pixelShader = unlit_ps_;
        desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[3] = DataFormat::RG16_Float;
        desc.renderTargetCount = 4;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        applyGBufferVertexInput(desc);
        unlit_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Foliage technique — two-sided, wind animation, alpha discard
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = foliage_vs_;
        desc.pixelShader = foliage_ps_;
        desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[3] = DataFormat::RG16_Float;
        desc.renderTargetCount = 4;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        applyGBufferVertexInput(desc);
        foliage_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Water technique — alpha blend, no depth write
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = water_vs_;
        desc.pixelShader = water_ps_;
        desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[3] = DataFormat::RG16_Float;
        desc.renderTargetCount = 4;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = false;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        desc.enableBlend = true;
        desc.srcColorBlendFactor = BlendFactor::SrcAlpha;
        desc.dstColorBlendFactor = BlendFactor::InvSrcAlpha;
        desc.colorBlendOp = BlendOp::Add;
        desc.srcAlphaBlendFactor = BlendFactor::One;
        desc.dstAlphaBlendFactor = BlendFactor::InvSrcAlpha;
        desc.alphaBlendOp = BlendOp::Add;
        applyGBufferVertexInput(desc);
        water_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Transparent technique — alpha blend, no depth write
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = transparent_vs_;
        desc.pixelShader = transparent_ps_;
        desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[3] = DataFormat::RG16_Float;
        desc.renderTargetCount = 4;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = false;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        desc.enableBlend = true;
        desc.srcColorBlendFactor = BlendFactor::SrcAlpha;
        desc.dstColorBlendFactor = BlendFactor::InvSrcAlpha;
        desc.colorBlendOp = BlendOp::Add;
        desc.srcAlphaBlendFactor = BlendFactor::One;
        desc.dstAlphaBlendFactor = BlendFactor::InvSrcAlpha;
        desc.alphaBlendOp = BlendOp::Add;
        applyGBufferVertexInput(desc);
        transparent_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Forward Transparent — same configuration
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = forward_transparent_vs_;
        desc.pixelShader = forward_transparent_ps_;
        desc.renderTargetFormats[0] = DataFormat::RGBA16_Float;
        desc.renderTargetCount = 1;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = false;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        desc.enableBlend = true;
        desc.srcColorBlendFactor = BlendFactor::SrcAlpha;
        desc.dstColorBlendFactor = BlendFactor::InvSrcAlpha;
        desc.colorBlendOp = BlendOp::Add;
        desc.srcAlphaBlendFactor = BlendFactor::One;
        desc.dstAlphaBlendFactor = BlendFactor::InvSrcAlpha;
        desc.alphaBlendOp = BlendOp::Add;
        applyGBufferVertexInput(desc);
        forward_transparent_pipeline_ = device_->CreateGraphicsPipeline(desc);
    }
    // Streaming mesh pipeline — same layout/RTs/depth as GBuffer, different VS/PS
    // (Phase 9.3b Task 12). Reads SoA buffers at slots 20/21 instead of AoS.
    {
        GraphicsPipelineDesc desc{};
        desc.layout = gbuffer_layout_;
        desc.vertexShader = streaming_vs_;
        desc.pixelShader = streaming_ps_;
        desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
        desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
        desc.renderTargetFormats[3] = DataFormat::RG16_Float;
        desc.renderTargetCount = 4;
        desc.depthStencilFormat = DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = ComparisonFunc::Less;
        desc.cullMode = CullMode::None;
        // T4.6.5 part 14: StreamingGBuffer.vert pulls vertices from SoA SSBOs
        // (positions/elements/indices) at set 0 bindings 3/4/5 using
        // gl_VertexIndex — no vertex attributes or bindings needed.
        if (device_->GetPlatform() == RHIPlatform::Vulkan) {
            desc.vertexAttributes.clear();
            desc.vertexBindings.clear();
        }
        streaming_pipeline_ = device_->CreateGraphicsPipeline(desc);
        if (streaming_shadow_vs_ != handles::INVALID_SHADER) {
            desc.layout = shadow_layout_;
            desc.vertexShader = streaming_shadow_vs_;
            desc.pixelShader = handles::INVALID_SHADER;
            desc.renderTargetCount = 0;
            streaming_shadow_pipeline_ = device_->CreateGraphicsPipeline(desc);
        }
    }
}

void ForwardSceneRenderer::CreatePersistentResources() {
    // Fallback textures
    {
        TextureDesc desc{};
        desc.size = {1, 1, 1};
        desc.format = DataFormat::RGBA8_UNorm;
        desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        white_texture_ = device_->CreateTexture(desc);
        u32 white = 0xFFFFFFFF;
        WriteTextureImmediate(device_, white_texture_, &white, 4, 1, 1, 0);

        flat_normal_texture_ = device_->CreateTexture(desc);
        u32 normal = 0xFFFF8080;
        WriteTextureImmediate(device_, flat_normal_texture_, &normal, 4, 1, 1, 0);
    }

    // Cube fallback for IBL slots — shader expects texturecube<float> at bindings 8/9.
    // Scene ambient is passed separately in SceneData, so this stays black.
    {
        TextureDesc desc{};
        desc.size = {1, 1, 1};
        desc.format = DataFormat::RGBA16_Float;
        desc.type = TextureType::TextureCube;
        desc.arraySize = 1;
        desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        desc.name = "FwdBlackCubeFallback";
        black_cube_texture_ = device_->CreateTexture(desc);
        u64 zero = 0; // RGBA16F all-zero = (0,0,0,0)
        for (u32 face = 0; face < 6; face++) {
            WriteTextureImmediate(device_, black_cube_texture_, &zero, 8, 1, 1, face);
        }

    }

    // Shadow maps (shared, not triple-buffered)
    const bool arrayShadows = device_->GetPlatform() == RHIPlatform::Vulkan;
    for (int i = 0; i < (arrayShadows ? 1 : 2); ++i) {
        TextureDesc desc{};
        desc.type = arrayShadows ? TextureType::Texture2DArray : TextureType::Texture2D;
        desc.arraySize = arrayShadows ? 2 : 1;
        desc.size = {2048, 2048, 1};
        desc.format = DataFormat::D32_Float;
        desc.usage = TextureUsage::DepthStencil | TextureUsage::ShaderResource;
        desc.memoryUsage = GPUMemoryUsage::Static;
        shadow_map_[i] = device_->CreateTexture(desc);
    }

    // Triple-buffered GBuffer + lighting textures
    // T4.6.5 part 4 Path B: lighting_output_ gains UnorderedAccess usage on
    // Vulkan so the compute DeferredLighting.spv can write HDR output via
    // OpImageStore.
    const RHIPlatform platform = device_->GetPlatform();
    const bool lightingNeedsUAV = (platform == RHIPlatform::Vulkan);
    for (int i = 0; i < 3; i++) {
        auto makeTex = [&](DataFormat fmt, const char* name, bool uav) -> ResourceHandle {
            TextureDesc desc{};
            desc.size = {render_width_, render_height_, 1};
            desc.format = fmt;
            desc.type = TextureType::Texture2D;
            // T4.6.5 part 16.3: D32 depth can't take RenderTarget on Vulkan
            // (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT illegal on D32_SFLOAT).
            // Use DepthStencil which maps to depth-attachment usage. Metal
            // accepts the redundant bit silently; Vulkan validation rejects it.
            const bool isDepth = (fmt == DataFormat::D32_Float);
            TextureUsage baseUsage = isDepth ? TextureUsage::DepthStencil
                                             : TextureUsage::RenderTarget;
            TextureUsage usage = baseUsage | TextureUsage::ShaderResource;
            if (uav) usage = usage | TextureUsage::UnorderedAccess;
            desc.usage = usage;
            desc.memoryUsage = GPUMemoryUsage::Static;
            desc.name = name;
            return device_->CreateTexture(desc);
        };
        gbuffer_albedo_[i] = makeTex(DataFormat::BGRA8_UNorm, "FwdAlbedo", false);
        gbuffer_normal_[i] = makeTex(DataFormat::RGBA16_Float, "FwdNormal", false);
        gbuffer_orm_[i] = makeTex(DataFormat::BGRA8_UNorm, "FwdORM", false);
        gbuffer_velocity_[i] = makeTex(DataFormat::RG16_Float, "FwdVelocity", false);
        gbuffer_depth_[i] = makeTex(DataFormat::D32_Float, "FwdDepth", false);
        lighting_output_[i] = makeTex(DataFormat::RGBA16_Float, "FwdLighting", lightingNeedsUAV);

        // T4.6.5 part 6 Path B: Vulkan-only UBOs for compute lighting.
        // Mirror ForwardRenderer.cpp:54-85 pattern (triple-buffered, mapped).
        if (lightingNeedsUAV) {
            BufferDesc globalDesc{};
            globalDesc.size = sizeof(rhi::GlobalShaderData);
            globalDesc.type = BufferType::Constant;
            globalDesc.memoryUsage = GPUMemoryUsage::Dynamic;
            globalDesc.usage = GPUMemoryUsage::Dynamic;
            globalDesc.bindFlags = static_cast<u32>(ResourceUsage::ConstantBuffer);
            lighting_global_ubos_[i] = device_->CreateBuffer(globalDesc);
            lighting_global_mapped_[i] = device_->MapBuffer(lighting_global_ubos_[i], 0,
                                                            sizeof(rhi::GlobalShaderData));

            BufferDesc lightDesc{};
            lightDesc.size = sizeof(rhi::ForwardLightBuffer);
            lightDesc.type = BufferType::Constant;
            lightDesc.memoryUsage = GPUMemoryUsage::Dynamic;
            lightDesc.usage = GPUMemoryUsage::Dynamic;
            lightDesc.bindFlags = static_cast<u32>(ResourceUsage::ConstantBuffer);
            lighting_light_ubos_[i] = device_->CreateBuffer(lightDesc);
            lighting_light_mapped_[i] = device_->MapBuffer(lighting_light_ubos_[i], 0,
                                                           sizeof(rhi::ForwardLightBuffer));
        }
    }
}

// ============================================================================
// Scene Loading
// ============================================================================

bool ForwardSceneRenderer::LoadScene(const std::string& model_path) {
    if (scene_loaded_) UnloadScene();

    std::ifstream file(model_path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to open file: " << model_path << std::endl;
        return false;
    }
    std::streamsize file_size = file.tellg();
    file.seekg(0, std::ios::beg);
    std::vector<char> buffer(file_size);
    if (!file.read(buffer.data(), file_size)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to read file: " << model_path << std::endl;
        return false;
    }
    mesh_infos_ = scene_adapter_.LoadRenderItemData(device_, buffer.data(), (u32)buffer.size());
    if (mesh_infos_.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load scene: " << model_path << std::endl;
        return false;
    }

    if (vt_mode_ && device_->GetPlatform() == RHIPlatform::D3D12 && !PrepareVTPipeline()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] VT pipeline unavailable, using regular materials";
    } else if (vt_mode_) {
        BufferDesc params{};
        params.size = u64(mesh_infos_.size()) * rhi::constants::MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT;
        params.type = BufferType::Constant;
        params.memoryUsage = GPUMemoryUsage::Dynamic;
        params.name = "FSR_VTMaterialParams";
        vt_material_params_buf_ = device_->CreateBuffer(params);
    }
    // Create per-mesh material descriptor sets with loaded textures.
    // Textures resolve against the cooked mesh's own directory — this raw-
    // file path (stb decode) serves EngineTest-style assets, where textures
    // live next to the model (fbx_textures probe). Editor project imports
    // bind differently: their default material graph references cooked
    // .texture assets under "<stem>_textures/", consumed at placement time
    // via PipelineImportCookedTexture instead of this loader.
    std::string assetBaseDir = model_path;
    const size_t lastSlash = assetBaseDir.find_last_of("/\\");
    assetBaseDir = (lastSlash == std::string::npos)
        ? std::string("./")
        : assetBaseDir.substr(0, lastSlash + 1);
    std::string modelStem = model_path;
    const size_t lastSegment = model_path.find_last_of("/\\");
    if (lastSegment != std::string::npos) modelStem = model_path.substr(lastSegment + 1);
    const size_t lastDot = modelStem.find_last_of('.');
    if (lastDot != std::string::npos) modelStem = modelStem.substr(0, lastDot);
    const std::string textureSubdir = modelStem + "_textures/";
    std::unordered_map<std::string, ResourceHandle> textureCache;

    albedo_flags_.assign(mesh_infos_.size(), 0);
    for (auto& meshInfo : mesh_infos_) {
        if (!meshInfo.mesh) continue;
        DescriptorSetDesc desc{};
        desc.layout = material_set_layout_;
        auto matSet = device_->CreateDescriptorSet(desc);

        ResourceHandle albedo = white_texture_;
        ResourceHandle normal = flat_normal_texture_;
        ResourceHandle orm = white_texture_;

        // Load albedo texture
        if (!meshInfo.diffuseTexturePath.empty()) {
            std::string fullPath = ResolveTexturePath(assetBaseDir, meshInfo.diffuseTexturePath, textureSubdir);
            if (!fullPath.empty()) {
                auto it = textureCache.find(fullPath);
                if (it != textureCache.end()) {
                    albedo = it->second;
                } else {
                    albedo = LoadTextureFromFile(device_, fullPath, true);
                    if (albedo != handles::INVALID_RESOURCE) {
                        textureCache[fullPath] = albedo;
                    } else {
                        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load albedo: "
                                  << fullPath << std::endl;
                        albedo = white_texture_;
                    }
                }
            }
        }

        // Infer normal path from diffuse if not present
        if (meshInfo.normalTexturePath.empty() && !meshInfo.diffuseTexturePath.empty()) {
            const std::string& diff = meshInfo.diffuseTexturePath;
            std::string inferred;
            if (diff.find("_diffuse.") != std::string::npos) {
                inferred = diff;
                inferred.replace(diff.find("_diffuse."), 9, "_normal.");
            } else if (diff.find("_Albedo.") != std::string::npos) {
                inferred = diff;
                inferred.replace(diff.find("_Albedo."), 8, "_Normal.");
            } else if (diff.find("_Diff.") != std::string::npos) {
                inferred = diff;
                inferred.replace(diff.find("_Diff."), 5, "_Normal.");
            }
            if (!inferred.empty()) {
                std::string fullPath = ResolveTexturePath(assetBaseDir, inferred, textureSubdir);
                std::ifstream testFile(fullPath);
                if (testFile.good()) meshInfo.normalTexturePath = inferred;
            }
        }

        // Load normal texture
        if (!meshInfo.normalTexturePath.empty()) {
            std::string fullPath = ResolveTexturePath(assetBaseDir, meshInfo.normalTexturePath, textureSubdir);
            if (!fullPath.empty()) {
                auto it = textureCache.find(fullPath);
                if (it != textureCache.end()) {
                    normal = it->second;
                } else {
                    normal = LoadTextureFromFile(device_, fullPath, false);
                    if (normal != handles::INVALID_RESOURCE) {
                        textureCache[fullPath] = normal;
                    } else {
                        normal = flat_normal_texture_;
                    }
                }
            }
        }

        // Store loaded textures for reference
        material_textures_.push_back(albedo);
        material_textures_.push_back(normal);
        material_textures_.push_back(orm);

        UpdateMaterialSet(matSet, albedo, normal, orm);
        material_ds_.push_back(matSet);
        // VT M2 mesh 路径:.vtex 齐备时额外建 VT 材质(draw 点据此选管线;
        // 常规 set 保留 — shadow 等 pass 仍用其布局)
        if (vt_mode_) {
            TryCreateVTMaterial(meshInfo, u32(material_ds_.size()) - 1, assetBaseDir);
        }
    }

    PRIMAL_LOG_STREAM(Info, "Render") << "[ForwardSceneRenderer] Loaded scene: " << model_path
              << " (" << mesh_infos_.size() << " meshes, " << textureCache.size()
              << " textures)" << std::endl;

    // Build mesh_id_to_index_ map for ECS bridge
    mesh_id_to_index_.clear();
    for (u32 i = 0; i < mesh_infos_.size(); i++) {
        if (mesh_infos_[i].mesh && mesh_infos_[i].mesh->GetEntityId() != id::invalid_id) {
            mesh_id_to_index_[mesh_infos_[i].mesh->GetEntityId()] = i;
        }
    }

    scene_loaded_ = true;
    return true;
}

void ForwardSceneRenderer::UnloadScene() {
    ReserveTransientMeshes(id::invalid_id, 0);
    // VT mesh 路径资源
    for (const auto& sets : vt_material_ds_)
        for (auto ds : sets) device_->DestroyDescriptorSet(ds);
    vt_material_ds_.clear();
    material_is_vt_.clear();
    auto& vtSystem = vt::virtual_texture_system::instance();
    if (vtSystem.is_initialized()) {
        for (const auto& entry : vt_registered_) vtSystem.release_texture(entry.second);
    }
    vt_registered_.clear();
    if (vt_material_params_buf_ != handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(vt_material_params_buf_);
        vt_material_params_buf_ = handles::INVALID_RESOURCE;
    }
    for (auto& ds : material_ds_) {
        if (ds != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(ds);
    }
    material_ds_.clear();
    for (auto& mi : mesh_infos_) {
        if (mi.mesh) mi.mesh->Destroy(device_);
        // 释放 content 侧注册的 RHIMeshAsset(SceneDataAdapter 注册,
        // 不释放则 rhi_mesh_assets free_list 在进程退出时 assert)
        if (mi.ownsMeshContentResource &&
            mi.meshEntityId != prism::id::invalid_id) {
            // meshEntityId 是 register_mesh_asset 返回的 geometry_hierarchies
            // 包装 id(内含 single_mesh_marker 假指针)— 走 destroy_resource
            content::destroy_resource(mi.meshEntityId, content::asset_type::mesh,
                                      content::GraphicsAPI::RHI);
        }
    }
    mesh_infos_.clear();
    free_registered_mesh_slots_.clear();
    material_textures_.clear();
    albedo_flags_.clear();
    scene_loaded_ = false;
}

void ForwardSceneRenderer::UpdateAsyncTextures(u32 frame_index) {
    // TODO: Port async texture loading from TestParticleSponza when needed
    // For now, meshes use default white/normal textures
}

void ForwardSceneRenderer::SetIBLMaps(ResourceHandle irradiance, ResourceHandle prefiltered,
                                       ResourceHandle brdf_lut) {
    irradiance_map_ = irradiance;
    prefiltered_map_ = prefiltered;
    brdf_lut_ = brdf_lut;
    ibl_ready_ = (irradiance != handles::INVALID_RESOURCE &&
                  prefiltered != handles::INVALID_RESOURCE &&
                  brdf_lut != handles::INVALID_RESOURCE);
}

void ForwardSceneRenderer::SetAmbientLight(math::v3 color, float intensity) {
    ambient_light_ = {
        std::max(color.x, 0.0f),
        std::max(color.y, 0.0f),
        std::max(color.z, 0.0f),
        std::max(intensity, 0.0f),
    };
}

void ForwardSceneRenderer::ClearEnvironmentMap() {
    if (!device_ || (env_cube_ == handles::INVALID_RESOURCE && diffuse_cube_ == handles::INVALID_RESOURCE)) return;
    device_->WaitIdle();
    for (auto* texture : {&diffuse_irradiance_, &diffuse_cube_, &env_cube_, &irradiance_map_, &prefiltered_map_, &brdf_lut_}) {
        if (*texture != handles::INVALID_RESOURCE) {
            device_->DestroyTexture(*texture);
            *texture = handles::INVALID_RESOURCE;
        }
    }
    ibl_ready_ = false;
    env_map_path_.clear();
    diffuse_map_path_.clear();
    skybox_enabled_ = false;
}

ResourceHandle ForwardSceneRenderer::LoadEnvironmentCube(const std::string& hdr_path) {
    // Decode equirect pixels — .hdr via stb (f32→f16), .texture (TEXR) via
    // container parse (ASTC blocks uploaded as-is, RGBA converted to f16).
    int w = 0, h = 0;
    DataFormat equirectFormat = DataFormat::RGBA16_Float;
    std::vector<u8> pixels;
    // V5 baked the original HDR rows into faces a quarter of the source
    // width. Only the reference asset opts in, including during scene changes.
    const char* reference = std::getenv("PRIMAL_HDR_NO_VERTICAL_FLIP_PATH");
    const bool referenceSky = reference && *reference && std::filesystem::path(reference).lexically_normal()
        == std::filesystem::path(hdr_path).lexically_normal();
    std::string ext = std::filesystem::path(hdr_path).extension().string();
    for (auto& c : ext) c = (char)std::tolower((unsigned char)c);

    if (ext == ".texture") {
        u32 tw = 0, th = 0;
        if (!LoadTexrEquirect(hdr_path, tw, th, equirectFormat, pixels)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load TEXR: " << hdr_path << std::endl;
            return handles::INVALID_RESOURCE;
        }
        w = (int)tw; h = (int)th;
        PRIMAL_LOG_STREAM(Info, "Render") << "[ForwardSceneRenderer] TEXR equirect: " << w << "x" << h << std::endl;
    } else {
        stbi_set_flip_vertically_on_load_thread(referenceSky ? 0 : 1);
        int comp = 0;
        float* hdr = stbi_loadf(hdr_path.c_str(), &w, &h, &comp, 4);
        stbi_set_flip_vertically_on_load_thread(0);
        if (!hdr || w <= 0 || h <= 0) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Failed to load HDR: " << hdr_path << std::endl;
            if (hdr) stbi_image_free(hdr);
            return handles::INVALID_RESOURCE;
        }
        pixels.resize((size_t)w * h * 8);
        for (size_t i = 0; i < (size_t)w * h * 4; ++i) {
            u16 v = f32_to_f16(hdr[i]);
            std::memcpy(pixels.data() + i * 2, &v, 2);
        }
        stbi_image_free(hdr);
    }

    // Upload equirect
    TextureDesc eqDesc{};
    eqDesc.size = {(u32)w, (u32)h, 1};
    eqDesc.format = equirectFormat;
    eqDesc.type = TextureType::Texture2D;
    eqDesc.mipLevels = 1;
    eqDesc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
    ResourceHandle equirect = device_->CreateTexture(eqDesc);
    if (equirect == handles::INVALID_RESOURCE) {
        return handles::INVALID_RESOURCE;
    }
    WriteTextureImmediate(device_, equirect, pixels.data(),
                          (u64)pixels.size(), (u32)w, (u32)h, 0);

    // Bake: equirect → cube → IBL triple
    const u32 faceSize = referenceSky ? static_cast<u32>(w) / 4 : 256u;
    ResourceHandle newCube = ibl_precomputer_->ComputeEnvironmentCube(equirect, faceSize);
    device_->DestroyTexture(equirect);
    if (newCube == handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Equirect→cube bake failed" << std::endl;
        return handles::INVALID_RESOURCE;
    }
    return newCube;
}

bool ForwardSceneRenderer::SetEnvironmentMaps(const std::string& path, const std::string& diffusePath) {
    if (!device_) return false;
    const std::string overridePath = diffusePath == path ? "" : diffusePath;
    const bool changedMain = path != env_map_path_;
    const bool changedDiffuse = overridePath != diffuse_map_path_;
    if (!changedMain && !changedDiffuse) return true;
    if (!ibl_precomputer_) {
        ibl_precomputer_ = std::make_unique<rhi::IBLPrecomputer>(device_);
        if (!ibl_precomputer_->Initialize()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] IBLPrecomputer init failed" << std::endl;
            ibl_precomputer_.reset();
            return false;
        }
    }

    auto cube = env_cube_, irr = irradiance_map_, pre = prefiltered_map_, lut = brdf_lut_, diffuse = diffuse_cube_;
    auto diffuseIrradiance = diffuse_irradiance_;
    if (changedDiffuse) {
        diffuse = overridePath.empty() ? handles::INVALID_RESOURCE : LoadEnvironmentCube(overridePath);
        diffuseIrradiance = handles::INVALID_RESOURCE;
        if (!overridePath.empty()) {
            if (diffuse == handles::INVALID_RESOURCE) return false;
            diffuseIrradiance = ibl_precomputer_->ComputeIrradianceMap(diffuse,32);
            if (diffuseIrradiance == handles::INVALID_RESOURCE) {
                device_->DestroyTexture(diffuse);
                return false;
            }
        }
    }
    if (changedMain) {
        cube = path.empty() ? handles::INVALID_RESOURCE : LoadEnvironmentCube(path);
        irr = pre = lut = handles::INVALID_RESOURCE;
        if (cube != handles::INVALID_RESOURCE) {
            irr = ibl_precomputer_->ComputeIrradianceMap(cube,32);
            pre = ibl_precomputer_->ComputePrefilteredEnvironmentMap(cube,128);
            lut = ibl_precomputer_->ComputeBRDFIntegrationMap(512);
        }
        if (!path.empty() && (irr==handles::INVALID_RESOURCE || pre==handles::INVALID_RESOURCE || lut==handles::INVALID_RESOURCE)) {
            for (auto handle : {cube,irr,pre,lut})
                if (handle != handles::INVALID_RESOURCE) device_->DestroyTexture(handle);
            if (changedDiffuse && diffuse != handles::INVALID_RESOURCE) {
                device_->DestroyTexture(diffuseIrradiance);
                device_->DestroyTexture(diffuse);
            }
            return false;
        }
    }
    device_->WaitIdle();
    if (changedMain) {
        for (auto handle : {env_cube_,irradiance_map_,prefiltered_map_,brdf_lut_})
            if (handle != handles::INVALID_RESOURCE) device_->DestroyTexture(handle);
        env_cube_=cube; SetIBLMaps(irr,pre,lut); env_map_path_=path;
    }
    if (changedDiffuse) {
        if (diffuse_cube_ != handles::INVALID_RESOURCE) device_->DestroyTexture(diffuse_cube_);
        if (diffuse_irradiance_ != handles::INVALID_RESOURCE) device_->DestroyTexture(diffuse_irradiance_);
        diffuse_irradiance_ = diffuseIrradiance;
        diffuse_cube_=diffuse; diffuse_map_path_=overridePath;
    }
    PRIMAL_LOG_STREAM(Info,"Render") << "[EnvironmentMaps] display=" << path << " diffuse=" <<
        (overridePath.empty() ? path : overridePath) << " prefilter=" << pre << " lut=" << lut;
    return true;
}

void ForwardSceneRenderer::SetLightDirection(math::v3 dir) { light_dir_ = dir; }
void ForwardSceneRenderer::SetLightColor(math::v4 color) { light_color_ = color; }
ParticlePass* ForwardSceneRenderer::GetParticlePass() { return &particle_pass_; }

SceneDataMeshInfo* ForwardSceneRenderer::GetMeshInfoMutable(u32 index) {
    if (index >= mesh_infos_.size()) return nullptr;
    return &mesh_infos_[index];
}

void ForwardSceneRenderer::GetMeshTextureHandles(u32 index, rhi::ResourceHandle& albedo,
                                                 rhi::ResourceHandle& normal, rhi::ResourceHandle& orm) const {
    albedo = normal = orm = rhi::handles::INVALID_RESOURCE;
    if (index >= mesh_infos_.size()) return;
    const u32 base = index * 3;
    if (base + 2 < material_textures_.size()) {
        albedo = material_textures_[base + 0];
        normal = material_textures_[base + 1];
        orm = material_textures_[base + 2];
    }
}

const SceneDataMeshInfo* ForwardSceneRenderer::GetMeshInfo(u32 index) const {
    if (index >= mesh_infos_.size()) return nullptr;
    return &mesh_infos_[index];
}

u32 ForwardSceneRenderer::GetMeshInfoCount() const {
    return static_cast<u32>(mesh_infos_.size());
}

void ForwardSceneRenderer::SetRenderScene(const RenderScene* scene) {
    render_scene_ = scene;
}

void ForwardSceneRenderer::SetGeometryEntities(const std::vector<id::id_type>& entity_ids) {
    geometry_entity_ids_ = entity_ids;
}

void ForwardSceneRenderer::ClearGeometryEntities() {
    geometry_entity_ids_.clear();
}

// ============================================================================
// VT M2 mesh 路径
// ============================================================================
void ForwardSceneRenderer::EnableVirtualTextures(const std::string& vtexAssetsDir) {
    vt_mode_ = !vtexAssetsDir.empty();
    vt_assets_dir_ = vtexAssetsDir;
    if (!vt_mode_ || !device_) return;
    auto& sys = graphics::vt::virtual_texture_system::instance();
    if (!sys.is_initialized()) {
        graphics::vt::vt_config cfg;
        // 每像素 3 层请求:3 × 宽 × 高(GBufferVT.frag 的 feedback 索引约定)
        cfg.feedback_slots = 3u * render_width_ * render_height_;
        sys.initialize(device_, cfg);
    }
}

void ForwardSceneRenderer::AttachVTFeedback(RHICommandBuffer* cb, u32 frame_index,
                                            QueueSubmitInfo& si) {
    if (!vt_mode_ || !cb) return;
    auto& sys = graphics::vt::virtual_texture_system::instance();
    if (!sys.is_initialized()) return;
    sys.record_feedback_copy(cb, frame_index, si);
}

bool ForwardSceneRenderer::TryCreateVTMaterial(const SceneDataMeshInfo& meshInfo, u32 meshIdx,
                                               const std::string& assetBaseDir) {
    if (!vt_mode_ || vt_material_params_buf_ == handles::INVALID_RESOURCE || gbuffer_vt_pipeline_ == handles::INVALID_PIPELINE ||
        material_set_vt_layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        return false;
    }
    auto& sys = graphics::vt::virtual_texture_system::instance();
    if (!sys.is_initialized()) return false;

    // 三槽 .vtex 候选:纹理路径同 stem 换扩展名,vtex 目录优先、原目录次之
    auto findVtex = [&](const std::string& texPath) -> std::string {
        if (texPath.empty()) return std::string();
        std::string stem = texPath;
        auto dot = stem.rfind('.');
        if (dot != std::string::npos) stem = stem.substr(0, dot);
        stem += ".vtex";
        for (const std::string& dir : {vt_assets_dir_, assetBaseDir}) {
            if (dir.empty()) continue;
            std::string p = dir.back() == '/' || dir.back() == '\\' ? dir + stem : dir + "/" + stem;
            std::ifstream f(p);
            if (f.good()) return p;
        }
        return std::string();
    };
    std::string paths[3] = {
        findVtex(meshInfo.diffuseTexturePath),
        findVtex(meshInfo.normalTexturePath),
        findVtex(meshInfo.ormTexturePath.empty()
                     ? (meshInfo.roughnessTexturePath.empty() ? meshInfo.metallicTexturePath
                                                              : meshInfo.roughnessTexturePath)
                     : meshInfo.ormTexturePath)};
    // 严格模式:albedo 必需;normal/orm 缺失时复用 albedo 的 VT(占位)
    if (paths[0].empty()) return false;

    auto registerVtex = [&](const std::string& path) -> u32 {
        auto it = vt_registered_.find(path);
        if (it != vt_registered_.end()) return it->second;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) return ~0u;
        auto sz = f.tellg();
        f.seekg(0);
        std::vector<u8> blob(size_t(sz), 0u);
        f.read(reinterpret_cast<char*>(blob.data()), sz);
        u32 id = sys.register_texture(blob.data(), blob.size());
        if (id != ~0u) vt_registered_[path] = id;
        return id;
    };
    u32 ids[3];
    ids[0] = registerVtex(paths[0]);
    if (ids[0] == ~0u) return false;
    ids[1] = paths[1].empty() ? ids[0] : (registerVtex(paths[1]) == ~0u ? ids[0] : registerVtex(paths[1]));
    ids[2] = paths[2].empty() ? ids[0] : (registerVtex(paths[2]) == ~0u ? ids[0] : registerVtex(paths[2]));
    // 注:registerVtex 幂等(缓存),两次调用不会重复注册

    // Each feedback slot owns an immutable material descriptor set.
    DescriptorSetDesc desc{};
    desc.layout = material_set_vt_layout_;
    DescriptorImageInfo ptInfo{};
    ptInfo.imageView = sys.page_table_texture();
    ptInfo.imageLayout = ResourceState::ShaderResource;
    DescriptorImageInfo atlasInfo[3]{};
    for (int i = 0; i < 3; ++i) {
        atlasInfo[i].imageView = sys.atlas_texture(0);
        atlasInfo[i].imageLayout = ResourceState::ShaderResource;
    }
    DescriptorImageInfo sampInfo{};
    sampInfo.sampler = static_cast<ResourceHandle>(default_sampler_);
    const u64 paramsOffset = u64(meshIdx) * rhi::constants::MIN_UNIFORM_BUFFER_OFFSET_ALIGNMENT;
    DescriptorBufferInfo pInfo{vt_material_params_buf_, paramsOffset, 80};
    DescriptorBufferInfo fInfo{};

    WriteDescriptorSet w[7]{};
    for (u32 i = 0; i < 7; ++i) {
        w[i].dstBinding = i; w[i].dstArrayElement = 0;
        w[i].descriptorCount = 1;
    }
    w[0].descriptorType = DescriptorType::SampledImage;   w[0].imageInfo = &ptInfo;
    w[1].descriptorType = DescriptorType::SampledImage;   w[1].imageInfo = &atlasInfo[0];
    w[2].descriptorType = DescriptorType::SampledImage;   w[2].imageInfo = &atlasInfo[1];
    w[3].descriptorType = DescriptorType::SampledImage;   w[3].imageInfo = &atlasInfo[2];
    w[4].descriptorType = DescriptorType::Sampler;        w[4].imageInfo = &sampInfo;
    w[5].descriptorType = DescriptorType::UniformBuffer;  w[5].bufferInfo = &pInfo;
    w[6].descriptorType = DescriptorType::StorageBuffer;  w[6].bufferInfo = &fInfo;

    // 参数块(5 × vec4;与 GBufferVT.frag/VTMaterialParams 一致)
    struct P5 { float p[5][4]; } p{};
    for (int i = 0; i < 3; ++i) {
        p.p[i][0] = float(sys.vt_pt_origin_x(ids[i]));
        p.p[i][1] = float(sys.vt_pt_origin_y(ids[i]));
        p.p[i][2] = float(sys.vt_pages_top(ids[i]));
        p.p[i][3] = float(sys.vt_avg_color(ids[i]));
    }
    p.p[3][0] = 128.0f;
    p.p[3][1] = 1.0f / 2048.0f;
    p.p[3][2] = 1.0f; p.p[3][3] = 0.0f;
    p.p[4][0] = float(ids[0]);
    p.p[4][1] = float(ids[1]);
    p.p[4][2] = float(ids[2]);
    p.p[4][3] = static_cast<float>(render_width_);
    if (!device_->UpdateBufferData(vt_material_params_buf_, &p, sizeof(p), paramsOffset)) {
        return false;
    }

    std::vector<DescriptorSetHandle> sets;
    sets.reserve(sys.feedback_slot_count());
    for (u32 slot = 0; slot < sys.feedback_slot_count(); ++slot) {
        const auto ds = device_->CreateDescriptorSet(desc);
        if (ds == handles::INVALID_DESCRIPTOR_SET) {
            for (auto created : sets) device_->DestroyDescriptorSet(created);
            return false;
        }
        fInfo = {sys.feedback_slot_buffer(slot), 0, 0};
        for (auto& write : w) write.dstSet = ds;
        device_->UpdateDescriptorSets(7, w);
        sets.push_back(ds);
    }
    if (meshIdx >= vt_material_ds_.size()) {
        vt_material_ds_.resize(meshIdx + 1);
        material_is_vt_.resize(meshIdx + 1, false);
    }
    vt_material_ds_[meshIdx] = std::move(sets);
    material_is_vt_[meshIdx] = true;
    return true;
}

rhi::PipelineHandle ForwardSceneRenderer::GetTechniquePipeline(ShaderTechnique technique) const {
    switch (technique) {
        case ShaderTechnique::AlphaClip:   return alphaclip_pipeline_;
        case ShaderTechnique::Foliage:     return foliage_pipeline_;
        case ShaderTechnique::Water:       return water_pipeline_;
        case ShaderTechnique::Transparent: return transparent_pipeline_;
        case ShaderTechnique::Unlit:       return unlit_pipeline_;
        default:                           return gbuffer_pipeline_;
    }
}

rhi::PipelineHandle ForwardSceneRenderer::GetForwardTechniquePipeline(ShaderTechnique technique) const {
    switch (technique) {
        case ShaderTechnique::Water:       return forward_water_pipeline_;
        case ShaderTechnique::Transparent: return forward_transparent_pipeline_;
        default:                           return forward_water_pipeline_;
    }
}

ForwardSceneRenderer::StaticEntityResult
ForwardSceneRenderer::CreateStaticEntities() {
    StaticEntityResult result;
    result.entity_ids.reserve(mesh_infos_.size());
    result.mesh_slot_indices.reserve(mesh_infos_.size());

    for (u32 i = 0; i < mesh_infos_.size(); i++) {
        if (!mesh_infos_[i].mesh) continue;

        transform::init_info tf{};
        tf.position[0] = 0.f; tf.position[1] = 0.f; tf.position[2] = 0.f;
        tf.rotation[0] = 0.f; tf.rotation[1] = 0.f;
        tf.rotation[2] = 0.f; tf.rotation[3] = 1.f;
        tf.scale[0] = 1.f; tf.scale[1] = 1.f; tf.scale[2] = 1.f;

        game_entity::entity_info entity_info{};
        entity_info.transform = &tf;

        game_entity::entity entity = game_entity::create(entity_info);
        result.entity_ids.push_back(entity.get_id());
        result.mesh_slot_indices.push_back(i);
    }

    PRIMAL_LOG_STREAM(Info, "Render") << "[ForwardSceneRenderer] Created " << result.entity_ids.size()
              << " static ECS entities" << std::endl;
    return result;
}

void ForwardSceneRenderer::DestroyStaticEntities() {
    // Entity cleanup handled by caller via StandardRenderPipeline
}

void ForwardSceneRenderer::WriteMaterialTextures(rhi::DescriptorSetHandle matSet, id::id_type albedo_texture_id,
        id::id_type normal_texture_id, id::id_type orm_texture_id,
        ResourceHandle& albedo, ResourceHandle& normal, ResourceHandle& orm) {
    // Get texture handles from content system
    albedo = white_texture_;
    normal = flat_normal_texture_;
    orm = white_texture_;

    if (albedo_texture_id != id::invalid_id) {
        auto h = content::get_rhi_texture_handle(albedo_texture_id);
        if (h != handles::INVALID_RESOURCE) albedo = h;
    }
    if (normal_texture_id != id::invalid_id) {
        auto h = content::get_rhi_texture_handle(normal_texture_id);
        if (h != handles::INVALID_RESOURCE) normal = h;
    }
    if (orm_texture_id != id::invalid_id) {
        auto h = content::get_rhi_texture_handle(orm_texture_id);
        if (h != handles::INVALID_RESOURCE) orm = h;
    }

    UpdateMaterialSet(matSet, albedo, normal, orm);
}

void ForwardSceneRenderer::UpdateMaterialSet(DescriptorSetHandle matSet, ResourceHandle albedo,
                                             ResourceHandle normal, ResourceHandle orm) {
    DescData params[] = {
        {0, DescriptorType::SampledImage, albedo},
        {1, DescriptorType::SampledImage, normal},
        {2, DescriptorType::SampledImage, orm},
        {3, DescriptorType::Sampler, static_cast<ResourceHandle>(default_sampler_)},
    };
    UpdateDesc(device_, matSet, params, 4);
}

u32 ForwardSceneRenderer::FindMeshSlot(id::id_type eid) const {
    const auto found = mesh_id_to_index_.find(eid);
    return found == mesh_id_to_index_.end() ? u32_invalid_id : found->second;
}

void ForwardSceneRenderer::ReplaceMeshTexturesAtSlot(u32 slot, const id::id_type ids[3], u32 gpuMaterialId) {
    const auto offset = slot * 3;
    WriteMaterialTextures(material_ds_[slot], ids[0], ids[1], ids[2],
                          material_textures_[offset], material_textures_[offset + 1], material_textures_[offset + 2]);
    albedo_flags_[slot] = content::get_texture_flags(ids[0]);
    mesh_infos_[slot].gpuMaterialId = gpuMaterialId;
}

void ForwardSceneRenderer::ReserveTransientMeshes(id::id_type geometry, u32 count) {
    for (auto* mesh : reserved_meshes_) {
        mesh->Destroy(device_);
        delete mesh;
    }
    reserved_meshes_.clear();
    reserved_asset_.reset();
    reserved_geometry_ = id::invalid_id;
    if (!count || geometry == id::invalid_id || !initialized_) return;

    // The Player hints at most eight casts. Only allocate never-submitted
    // buffers here. Once adopted they follow the normal entity lifetime.
    auto asset = content::acquire_rhi_mesh_asset(content::get_rhi_mesh_id(geometry));
    if (!asset) return;
    for (u32 i = 0; i < count && i < 8; ++i) {
        auto* mesh = RenderMesh::FromMeshAsset(device_, *asset, id::invalid_id);
        if (!mesh) break;
        reserved_meshes_.push_back(mesh);
    }
    if (!reserved_meshes_.empty()) {
        reserved_geometry_ = geometry;
        reserved_asset_ = std::move(asset);
    }
}

u32 ForwardSceneRenderer::RegisterMeshResource(id::id_type geometry_content_id,
                                                id::id_type albedo_texture_id,
                                                id::id_type normal_texture_id,
                                                id::id_type orm_texture_id,
                                                id::id_type entity_id) {
    // Create RenderMesh from content system asset. Caller may pass a
    // distinct entity_id (StandardRenderPipeline::RegisterMeshEntity does
    // this) so multiple ECS entities can share the same geometry asset
    // without colliding in mesh_id_to_index_ (keyed by mesh.GetEntityId).
    const id::id_type mesh_entity_id = (entity_id != id::invalid_id) ? entity_id : geometry_content_id;
    RenderMesh* mesh = nullptr;
    if (!reserved_meshes_.empty() && geometry_content_id == reserved_geometry_ && entity_id != id::invalid_id &&
        albedo_texture_id == id::invalid_id && normal_texture_id == id::invalid_id && orm_texture_id == id::invalid_id &&
        content::acquire_rhi_mesh_asset(content::get_rhi_mesh_id(geometry_content_id)) == reserved_asset_) {
        mesh = reserved_meshes_.back();
        reserved_meshes_.pop_back();
        mesh->SetEntityId(entity_id);
        if (reserved_meshes_.empty()) reserved_asset_.reset();
    } else {
        mesh = RenderMesh::CreateFromAsset(device_, geometry_content_id, mesh_entity_id);
    }
    if (!mesh) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] RegisterMeshResource: CreateFromAsset failed for id "
                  << geometry_content_id << std::endl;
        return (u32)-1;
    }

    // Create SceneDataMeshInfo
    SceneDataMeshInfo info{};
    info.mesh = mesh;
    // meshEntityId is a content-system geometry ID, not the ECS entity ID.
    // Editor-registered scene entities borrow this asset from the content
    // system; the asset system releases it after the pipeline is gone.
    info.meshEntityId = geometry_content_id;
    info.ownsMeshContentResource = false;
    info.name = "Imported_" + std::to_string(mesh_entity_id);

    DescriptorSetDesc desc{};
    desc.layout = material_set_layout_;
    auto matSet = device_->CreateDescriptorSet(desc);
    ResourceHandle albedo, normal, orm;
    WriteMaterialTextures(matSet, albedo_texture_id, normal_texture_id, orm_texture_id, albedo, normal, orm);

    u32 slot;
    if (free_registered_mesh_slots_.empty()) {
        slot = static_cast<u32>(mesh_infos_.size());
        mesh_infos_.push_back(info);
        material_ds_.push_back(matSet);
        albedo_flags_.push_back(0);
        material_textures_.push_back(albedo);
        material_textures_.push_back(normal);
        material_textures_.push_back(orm);
    } else {
        slot = free_registered_mesh_slots_.back();
        free_registered_mesh_slots_.pop_back();
        mesh_infos_[slot] = info;
        material_ds_[slot] = matSet;
        material_textures_[slot * 3] = albedo;
        material_textures_[slot * 3 + 1] = normal;
        material_textures_[slot * 3 + 2] = orm;
    }
    albedo_flags_[slot] = content::get_texture_flags(albedo_texture_id);
    mesh_id_to_index_[mesh_entity_id] = slot;

    scene_loaded_ = true;
    return slot;
}

void ForwardSceneRenderer::UnregisterMeshResource(u32 slot_index) {
    if (slot_index >= mesh_infos_.size()) return;

    auto* mesh = mesh_infos_[slot_index].mesh;
    if (mesh) {
        mesh_id_to_index_.erase(mesh->GetEntityId());
        mesh->Destroy(device_);
        delete mesh;
        mesh_infos_[slot_index].mesh = nullptr;
        free_registered_mesh_slots_.push_back(slot_index);
    }

    if (slot_index < material_ds_.size() && material_ds_[slot_index] != handles::INVALID_DESCRIPTOR_SET) {
        device_->DestroyDescriptorSet(material_ds_[slot_index]);
        material_ds_[slot_index] = handles::INVALID_DESCRIPTOR_SET;
    }
}

// ============================================================================
// Material-graph compiled variants (editor world-material path)
// ============================================================================

u64 ForwardSceneRenderer::SetEntityGraphMaterial(id::id_type entity_id, const char* utf8_json) {
    if (!utf8_json || !*utf8_json || !device_ ||
        material_graph_vs_ == handles::INVALID_SHADER ||
        graph_material_layout_ == handles::INVALID_PIPELINE_LAYOUT) {
        return kInvalidGraphVariant;
    }
    const u64 hash = std::hash<std::string>{}(std::string(utf8_json));

    // Same content as the entity's current binding — nothing to do.
    auto existingBinding = entity_graph_variant_.find(entity_id);
    if (existingBinding != entity_graph_variant_.end() && existingBinding->second == hash &&
        graph_variants_.count(hash)) {
        return hash;
    }
    if (existingBinding != entity_graph_variant_.end()) {
        ReleaseGraphVariant(existingBinding->second);
        existingBinding->second = hash;
    } else {
        entity_graph_variant_.emplace(entity_id, hash);
    }

    auto vit = graph_variants_.find(hash);
    if (vit != graph_variants_.end()) {
        ++vit->second.refcount;
        return hash;
    }

    GraphVariant variant;

    // Translate → emit (world/GBuffer mode). texture_slots gives slot i →
    // asset_path exactly as the emitted texN arguments expect.
    material_graph::MaterialGraph graph;
    if (!material_graph::MaterialGraphSerializer::DeserializeIntoGraph(std::string(utf8_json), graph)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] GraphMaterial: JSON deserialize failed for entity "
                  << entity_id << std::endl;
        entity_graph_variant_.erase(entity_id);
        return kInvalidGraphVariant;
    }
    shader_ir::MaterialGraphToIR translator;
    auto ir = translator.Translate(graph);
    shader_ir::MetalEmitter emitter;
    auto emitted = emitter.Emit(ir.function, /*preview_mode=*/false);
    if (!ir.success || !emitted.success || ir.texture_slots.size() > kMaxGraphTextures) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] GraphMaterial: compile failed for entity "
                  << entity_id << " (textures=" << ir.texture_slots.size()
                  << ", translated=" << (ir.success ? 1 : 0)
                  << ", emitted=" << (emitted.success ? 1 : 0) << ")" << std::endl;
        entity_graph_variant_.erase(entity_id);
        return kInvalidGraphVariant;
    }

    variant.pixelShader = device_->CreateShader(emitted.source.data(), emitted.source.size(),
                                                ShaderStage::Pixel, "fragmentMain");
    if (variant.pixelShader == handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] GraphMaterial: pixel shader creation failed for entity "
                  << entity_id << std::endl;
        entity_graph_variant_.erase(entity_id);
        return kInvalidGraphVariant;
    }
    // Diagnostics: PRIMAL_DUMP_GRAPH_MSL=<path> writes the emitted fragment
    // source next to the registration log.
    if (const char* dump = std::getenv("PRIMAL_DUMP_GRAPH_MSL")) {
        std::ofstream df(dump, std::ios::binary);
        if (df) { df.write(emitted.source.data(), (std::streamsize)emitted.source.size()); }
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] GraphMaterial MSL dumped to " << dump << std::endl;
    }

    // Import the graph's textures on THIS pipeline's device (same rationale
    // as PipelineImportCookedTexture / MaterialPreviewRenderer: editor-owned
    // devices are not registered in the legacy global device manager).
    // Slots that fail to import fall back to the white texture instead of
    // dropping the whole compiled path.
    variant.texture_ids.resize(ir.texture_slots.size(), id::invalid_id);
    utl::vector<ResourceHandle> slot_handles(kMaxGraphTextures, white_texture_);
    for (u32 i = 0; i < ir.texture_slots.size(); ++i) {
        const std::string& path = ir.texture_slots[i];
        if (path.empty()) continue;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file) continue;
        const auto size = file.tellg();
        if (size <= 0) continue;
        file.seekg(0, std::ios::beg);
        std::vector<u8> bytes((size_t)size);
        if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) continue;
        const auto tex_id = content::create_resource(bytes.data(), content::asset_type::texture,
                                                     content::GraphicsAPI::RHI, device_);
        if (tex_id == id::invalid_id || content::get_rhi_texture_handle(tex_id) == handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] GraphMaterial: texture import failed '" << path << "'" << std::endl;
            continue;
        }
        variant.texture_ids[i] = tex_id;
        slot_handles[i] = content::get_rhi_texture_handle(tex_id);
    }

    DescriptorSetDesc dsDesc{};
    dsDesc.layout = graph_material_set_layout_;
    variant.materialSet = device_->CreateDescriptorSet(dsDesc);
    DescData params[kMaxGraphTextures + 1];
    for (u32 i = 0; i < kMaxGraphTextures; ++i) {
        params[i] = {i, DescriptorType::SampledImage, slot_handles[i]};
    }
    params[kMaxGraphTextures] = {kMaxGraphTextures, DescriptorType::Sampler,
                                 static_cast<ResourceHandle>(default_sampler_)};
    UpdateDesc(device_, variant.materialSet, params, kMaxGraphTextures + 1);

    GraphicsPipelineDesc desc{};
    desc.layout = graph_material_layout_;
    desc.vertexShader = material_graph_vs_;
    desc.pixelShader = variant.pixelShader;
    desc.renderTargetFormats[0] = DataFormat::BGRA8_UNorm;
    desc.renderTargetFormats[1] = DataFormat::RGBA16_Float;
    desc.renderTargetFormats[2] = DataFormat::BGRA8_UNorm;
    desc.renderTargetFormats[3] = DataFormat::RG16_Float;
    desc.renderTargetCount = 4;
    desc.depthStencilFormat = DataFormat::D32_Float;
    desc.enableDepthTest = true;
    desc.enableDepthWrite = true;
    desc.depthFunc = ComparisonFunc::Less;
    desc.cullMode = CullMode::None;
    ConfigureGeometryVertexLayout(desc);
    variant.pipeline = device_->CreateGraphicsPipeline(desc);

    variant.refcount = 1;
    graph_variants_.emplace(hash, std::move(variant));
    PRIMAL_LOG_STREAM(Info, "Render") << "[ForwardSceneRenderer] GraphMaterial registered for entity " << entity_id
              << " (hash=" << std::hex << hash << std::dec
              << ", textures=" << ir.texture_slots.size() << ")" << std::endl;
    return hash;
}

void ForwardSceneRenderer::ReleaseGraphVariant(u64 variant_hash) {
    auto vit = graph_variants_.find(variant_hash);
    if (vit == graph_variants_.end()) return;
    if (--vit->second.refcount > 0) return;

    GraphVariant& v = vit->second;
    if (v.materialSet != handles::INVALID_DESCRIPTOR_SET) { device_->DestroyDescriptorSet(v.materialSet); }
    if (v.pipeline != handles::INVALID_PIPELINE) { device_->DestroyPipeline(v.pipeline); }
    if (v.pixelShader != handles::INVALID_SHADER) { device_->DestroyShader(v.pixelShader); }
    for (auto tex_id : v.texture_ids) {
        if (tex_id != id::invalid_id) content::destroy_resource(tex_id, content::asset_type::texture);
    }
    graph_variants_.erase(vit);
}

void ForwardSceneRenderer::ClearEntityGraphMaterial(id::id_type entity_id) {
    auto it = entity_graph_variant_.find(entity_id);
    if (it == entity_graph_variant_.end()) return;
    ReleaseGraphVariant(it->second);
    entity_graph_variant_.erase(it);
}

void ForwardSceneRenderer::PurgeGraphMaterials() {
    for (auto& [_, v] : graph_variants_) {
        if (v.materialSet != handles::INVALID_DESCRIPTOR_SET && device_) { device_->DestroyDescriptorSet(v.materialSet); }
        if (v.pipeline != handles::INVALID_PIPELINE && device_) { device_->DestroyPipeline(v.pipeline); }
        if (v.pixelShader != handles::INVALID_SHADER && device_) { device_->DestroyShader(v.pixelShader); }
        for (auto tex_id : v.texture_ids) {
            if (tex_id != id::invalid_id) content::destroy_resource(tex_id, content::asset_type::texture);
        }
    }
    graph_variants_.clear();
    entity_graph_variant_.clear();
}

void ForwardSceneRenderer::RenderDynamicInstances(RHICommandBuffer* cmd,
                                                    const math::m4x4& vp_matrix,
                                                    u32 frame_index,
                                                    bool shadow_pass,
                                                    bool forward_pass) {
    if (!render_scene_ || mesh_id_to_index_.empty()) return;

    // Frustum cull only for shadow passes — GBuffer uses all proxies (GPU clips invisible triangles)
    utl::vector<const RenderProxy*> visible;
    if (shadow_pass) {
        rhi::Frustum frustum;
        frustum.FromMatrix(vp_matrix);
        visible = render_scene_->Cull(frustum);
        if (visible.empty() && !render_scene_->GetProxies().empty()) {
            static bool warned = false;
            if (!warned) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Shadow cull: 0/" << render_scene_->GetProxies().size()
                          << " proxies visible. AABB issue?" << std::endl;
                auto& proxies = render_scene_->GetProxies();
                if (!proxies.empty()) {
                    auto& p = proxies[0];
                    PRIMAL_LOG_STREAM(Error, "Render") << "  Proxy 0 AABB: min=(" << p.worldAABB.min.x << "," << p.worldAABB.min.y << "," << p.worldAABB.min.z
                              << ") max=(" << p.worldAABB.max.x << "," << p.worldAABB.max.y << "," << p.worldAABB.max.z
                              << ") valid=" << p.worldAABB.IsValid() << std::endl;
                }
                warned = true;
            }
        }
    } else {
        for (auto& p : render_scene_->GetProxies()) {
            visible.push_back(&p);
        }
    }
    if (visible.empty()) return;

    // Debug: first frame shadow pass stats
    static bool shadowDebug = true;
    if (shadowDebug && shadow_pass) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[ShadowPass] visible=" << visible.size()
                  << " total_proxies=" << (render_scene_ ? render_scene_->GetProxies().size() : 0)
                  << " mesh_map=" << mesh_id_to_index_.size() << std::endl;
        shadowDebug = false;
    }

    // Group visible proxies by technique then by mesh_infos_ index
    u32 mesh_count = static_cast<u32>(mesh_infos_.size());
    std::array<std::unordered_map<u32, std::vector<graphics::ForwardInstanceData>>, TechniqueCount> technique_groups;
    // Compiled material-graph proxies (editor world-material path). Only the
    // opaque GBuffer pass consumes them; shadow and forward-blended passes
    // fall through to the fixed technique path.
    std::unordered_map<u64, std::unordered_map<u32, std::vector<graphics::ForwardInstanceData>>> graph_groups;
    for (auto* proxy : visible) {
        auto it = mesh_id_to_index_.find(proxy->meshId);
        if (it == mesh_id_to_index_.end()) continue;
        u32 meshIdx = it->second;
        if (meshIdx >= mesh_count || !mesh_infos_[meshIdx].mesh) continue;

        if (!shadow_pass && !forward_pass &&
            proxy->graphVariant != kInvalidGraphVariant &&
            proxy->graphVariant != 0 &&
            static_cast<u32>(proxy->technique) == 0 /* opaque */ &&
            graph_variants_.count(proxy->graphVariant)) {
            graphics::ForwardInstanceData inst{};
            inst.transform = proxy->transform;
            memcpy(inst.base_color, proxy->base_color, sizeof(f32) * 4);
            inst.roughness    = proxy->roughness;
            inst.metallic     = proxy->metallic;
            inst.alpha_cutoff = proxy->alpha_cutoff;
            inst.transmission = proxy->transmission;
            graph_groups[proxy->graphVariant][meshIdx].push_back(inst);
            continue;
        }

        u32 t = static_cast<u32>(proxy->technique);
        if (t >= TechniqueCount) t = 0;
        graphics::ForwardInstanceData inst{};
        inst.transform = proxy->transform;
        memcpy(inst.base_color, proxy->base_color, sizeof(f32) * 4);
        inst.roughness    = proxy->roughness;
        inst.metallic     = proxy->metallic;
        inst.alpha_cutoff = proxy->alpha_cutoff;
        inst.transmission = proxy->transmission;
        // Only an explicit base-color tag can reinterpret alpha. A normal
        // RGBA texture stays opaque, and graph/blended materials keep their own policy.
        if (!shadow_pass && !forward_pass && proxy->technique == ShaderTechnique::Opaque) {
            const u32 flags = albedo_flags_[meshIdx];
            if (flags & content::texture_flags::inverse_emission_mask)
                inst.base_color[3] = -1.f;
            else if ((flags & content::texture_flags::alpha_clip) && alphaclip_pipeline_ != handles::INVALID_PIPELINE)
                t = static_cast<u32>(ShaderTechnique::AlphaClip);
            else
                inst.base_color[3] = std::max(0.f, inst.base_color[3]);
        }
        technique_groups[t][meshIdx].push_back(inst);
    }

    // Check if any groups exist
    bool has_any = !graph_groups.empty();
    if (!has_any) {
        for (u32 t = 0; t < TechniqueCount && !has_any; ++t) {
            if (!technique_groups[t].empty()) { has_any = true; break; }
        }
    }
    if (!has_any) return;

    // Compute total instance count and ensure buffer capacity
    u32 total = 0;
    for (u32 t = 0; t < TechniqueCount; ++t)
        for (auto& [_, transforms] : technique_groups[t])
            total += (u32)transforms.size();
    for (auto& [_, meshMap] : graph_groups)
        for (auto& [_, transforms] : meshMap)
            total += (u32)transforms.size();
    // Padded span: every group occupies align8(count) slots (256B-aligned
    // binding offsets, stride 96B → 8 instances = 768B). The span — not the
    // raw total — is what must be capacity-checked, mapped and advanced:
    // the GPU executes the whole frame's encodings AFTER later
    // RenderDynamicInstances calls have rewritten the same buffer, so any
    // group offset outside [firstInstance, firstInstance+span) gets
    // clobbered before the shadow draws ever run (2026-11-27, ShadowDump +
    // m00-encoding probe: shadow map filled with garbage-transformed
    // geometry after the 256B-alignment fix).
    u32 span = 0;
    for (u32 t = 0; t < TechniqueCount; ++t)
        for (auto& [_, transforms] : technique_groups[t])
            span += u32((transforms.size() + 7u) & ~7ull);
    for (auto& [_, meshMap] : graph_groups)
        for (auto& [_, transforms] : meshMap)
            span += u32((transforms.size() + 7u) & ~7ull);
    auto& instances = frame_instances_[frame_index % 3];
    // Metal：顶点缓冲绑定偏移须 256B 对齐。stride=96B → 每 8 实例=768B=3×256
    // ✓——组起始实例索引与帧起始都向上取整到 8 的倍数（未对齐的绑定偏移在
    // 真机校验层断言 "must be a multiple of 256 but was set to 672"，
    // 2026-11-27 模拟器 GPU 捕获实测；未校验时静默错绑 = ShadowPass 读到
    // 错误实例变换 → shadow map 空转 → 无影）。
    const u32 firstInstance = instances.used; // each group already ends on an aligned boundary
    if (u64(firstInstance) + span > instances.capacity) return;
    const u64 stride = sizeof(graphics::ForwardInstanceData);
    void* buf = device_->MapBuffer(instances.buffer, firstInstance * stride, u64(span) * stride);
    if (!buf) return;
    instances.used = firstInstance + span;

    // Compute group offsets per technique
    struct GroupRange { u32 offset; u32 count; };
    std::array<std::unordered_map<u32, GroupRange>, TechniqueCount> all_ranges;
    std::unordered_map<u64, std::unordered_map<u32, GroupRange>> graph_ranges;
    u32 off = 0;
    for (u32 t = 0; t < TechniqueCount; ++t) {
        for (auto& [meshIdx, instances] : technique_groups[t]) {
            // 每组起始对齐到 8 的倍数（256B 对齐，见上）；组推进同样按
            // align8(count)——保持写、绑、跨度三方一致
            off = (off + 7u) & ~7u;
            all_ranges[t][meshIdx] = {firstInstance + off, (u32)instances.size()};
            for (u32 j = 0; j < instances.size(); j++) {
                ((graphics::ForwardInstanceData*)buf)[off + j] = instances[j];
            }
            off += u32((instances.size() + 7u) & ~7ull);
        }
    }
    for (auto& [hash, meshMap] : graph_groups) {
        for (auto& [meshIdx, instances] : meshMap) {
            // 每组起始对齐到 8 的倍数（256B 对齐，见上）
            off = (off + 7u) & ~7u;
            graph_ranges[hash][meshIdx] = {firstInstance + off, (u32)instances.size()};
            for (u32 j = 0; j < instances.size(); j++) {
                ((graphics::ForwardInstanceData*)buf)[off + j] = instances[j];
            }
            off += u32((instances.size() + 7u) & ~7ull);
        }
    }
    device_->UnmapBuffer(instances.buffer);

#if defined(__APPLE__)
    // TEMP DIAG (2026-11-27 iOS): per-group dump for the first few
    // RenderDynamicInstances calls (shadow c0/c1 vs GBuffer/forward), to
    // compare what each pass actually draws.
    static bool instDumpArmed = std::getenv("PRIMAL_IOS_SHADOW_DUMP") != nullptr;
    static int instDumpCalls = 0;
    if (instDumpArmed && instDumpCalls < 6) {
        ++instDumpCalls;
        PRIMAL_LOG_STREAM(Info, "Render") << "[InstDump] call#" << instDumpCalls
            << " shadow=" << shadow_pass << " forward=" << forward_pass
            << " firstInstance=" << firstInstance << " total=" << total << std::endl;
        for (u32 t = 0; t < TechniqueCount; ++t) {
            for (auto& [meshIdx, r] : all_ranges[t]) {
                const auto& inst = technique_groups[t][meshIdx][0].transform;
                auto& mi = mesh_infos_[meshIdx];
                const bool vbOk = mi.mesh && mi.mesh->GetVertexBuffer() != rhi::handles::INVALID_RESOURCE;
                PRIMAL_LOG_STREAM(Info, "Render") << "  t=" << t << " mesh=" << meshIdx
                    << " name=" << (mi.name.empty() ? "?" : mi.name.c_str())
                    << " vb=" << (vbOk ? "ok" : "INVALID")
                    << " off=" << r.offset << " cnt=" << r.count
                    << " tx=(" << inst.columns[3][0] << "," << inst.columns[3][1] << "," << inst.columns[3][2] << ")" << std::endl;
            }
        }
    }


#endif
    // Select layout based on pass type
    auto layout = shadow_pass ? shadow_layout_ : gbuffer_layout_;

    // Draw each technique bucket in render order
    bool vtPipelineBound_ = false;   // VT 管线覆盖状态(桶内逐 mesh 切换)
    for (u32 t = 0; t < TechniqueCount; ++t) {
        if (all_ranges[t].empty()) continue;

        // Editor forward path: render everything (Opaque, AlphaClip,
        // Foliage, Water, Transparent) so the editor preview matches what
        // the production pipeline would composite.
        if (!editor_mode_) {
            if (forward_pass && t != 3 && t != 4) continue;
            if (!shadow_pass && !forward_pass && (t == 3 || t == 4)) continue;
        }

        // Bind technique-specific pipeline for GBuffer or forward pass
        if (!shadow_pass) {
            if (forward_pass) {
                cmd->BindGraphicsPipeline(GetForwardTechniquePipeline(static_cast<ShaderTechnique>(t)));
            } else {
                cmd->BindGraphicsPipeline(GetTechniquePipeline(static_cast<ShaderTechnique>(t)));
            }
        }

        for (auto& [meshIdx, range] : all_ranges[t]) {
            // T4.6.5 part 15.2: instance buffer bound via SSBO descriptor at binding 2
            // on Vulkan; Metal still uses BindVertexBuffers(3, 1, ...) at vertex stage.
            u64 inst_offset = range.offset * sizeof(graphics::ForwardInstanceData);
            if (device_->GetPlatform() == RHIPlatform::Dawn) {
                cmd->BindVertexBuffers(1, 1, &instances.buffer, &inst_offset);
            } else if (device_->GetPlatform() == RHIPlatform::Metal) {
                cmd->BindVertexBuffers(3, 1, &instances.buffer, &inst_offset);
            }
            auto matSet = (meshIdx < material_ds_.size()) ? material_ds_[meshIdx] : material_ds_[0];
            // VT M2:材质为 VT 且非 shadow/forward 桶 → 覆盖管线/set1(布局随管线)
            const bool meshVT = !shadow_pass && !forward_pass &&
                                meshIdx < material_is_vt_.size() && material_is_vt_[meshIdx] &&
                                gbuffer_vt_pipeline_ != handles::INVALID_PIPELINE &&
                                meshIdx < vt_material_ds_.size() &&
                                !vt_material_ds_[meshIdx].empty();
            if (meshVT) {
                cmd->BindGraphicsPipeline(gbuffer_vt_pipeline_);
                const auto& sets = vt_material_ds_[meshIdx];
                matSet = sets[frame_index % sets.size()];
            } else if (vtPipelineBound_) {
                // 前一 mesh 是 VT,恢复桶管线
                cmd->BindGraphicsPipeline(GetTechniquePipeline(static_cast<ShaderTechnique>(t)));
            }
            vtPipelineBound_ = meshVT;
            const DescriptorSetHandle matSets[] = {matSet};
            cmd->BindDescriptorSets(PipelineBindPoint::Graphics,
                                    meshVT ? gbuffer_vt_layout_ : layout, 1, 1, matSets, 0, nullptr);
            PCGPushConsts pc{};
            pc.transform = MatrixIdentity();
            pc.use_instances = 1;
            const auto platform = device_->GetPlatform();
            // SV_InstanceID is draw-local for a raw SRV. gl_InstanceIndex
            // already includes firstInstance, and Metal binds a byte offset.
            if (platform == RHIPlatform::D3D12) pc.instance_base = range.offset;
            cmd->PushConstants(layout, ShaderStage::Vertex, 0, sizeof(PCGPushConsts), &pc);
            const auto firstInstance = platform == RHIPlatform::Vulkan ? range.offset : 0;
            mesh_infos_[meshIdx].mesh->Draw(cmd, range.count, firstInstance,
                platform == RHIPlatform::Metal ? 20 : 0, frame_index % 3);
        }
    }

    // Compiled material-graph entities (editor world-material path). Same
    // GBuffer attachments/push constants as the fixed path; only the
    // pipeline and the texture set differ (per-variant, sampler at binding 8).
    static const bool kGraphDrawDisabled = std::getenv("PRIMAL_DISABLE_GRAPH_DRAW") != nullptr;
    if (!shadow_pass && !forward_pass && !kGraphDrawDisabled && !graph_ranges.empty() &&
        material_graph_vs_ != handles::INVALID_SHADER) {
        const DescriptorSetHandle globalSets[] = {global_ds_[frame_index]};
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, graph_material_layout_, 0, 1, globalSets, 0, nullptr);

        for (auto& [hash, meshMap] : graph_ranges) {
            auto vit = graph_variants_.find(hash);
            if (vit == graph_variants_.end()) continue;
            GraphVariant& variant = vit->second;

            cmd->BindGraphicsPipeline(variant.pipeline);
            const DescriptorSetHandle matSets[] = {variant.materialSet};
            cmd->BindDescriptorSets(PipelineBindPoint::Graphics, graph_material_layout_, 1, 1, matSets, 0, nullptr);
            PCGPushConsts pc{};
            pc.transform = MatrixIdentity();
            pc.use_instances = 1;
            cmd->PushConstants(graph_material_layout_, ShaderStage::Vertex, 0, sizeof(PCGPushConsts), &pc);

            for (auto& [meshIdx, range] : meshMap) {
                u64 inst_offset = range.offset * sizeof(graphics::ForwardInstanceData);
                cmd->BindVertexBuffers(3, 1, &instances.buffer, &inst_offset);
                mesh_infos_[meshIdx].mesh->Draw(cmd, range.count, 0, 20, frame_index % 3);
            }
        }
    }
}

// ============================================================================
// Shadow VP Computation
// ============================================================================

math::m4x4 ForwardSceneRenderer::ComputeCascadeVP(math::v3 lightDir, math::v3 camera_pos,
                                                    float ortho_extent, u32 shadow_map_size, u32 cascade,
                                                    float near_plane, float far_plane) {
    math::v3 lightUp{0.0f, 1.0f, 0.0f};
    if (std::abs(lightDir.y) > 0.9f) lightUp = {1.0f, 0.0f, 0.0f};

    // Match TestParticleSponza convention: lightEye = -lightDir * distance, looking at origin
    float cascadeDistance = 200.0f;
    math::v3 origin{0, 0, 0};
    math::v3 lightEye = {
        -lightDir.x * cascadeDistance,
        -lightDir.y * cascadeDistance,
        -lightDir.z * cascadeDistance
    };
    math::m4x4 lightView = CreateLookAtMatrix(lightEye, origin, lightUp);
    math::m4x4 lightProj = CreateOrthographicMatrix(-ortho_extent, ortho_extent,
                                                     ortho_extent, -ortho_extent,
                                                     near_plane, far_plane);
    cached_shadow_vp_[cascade] = lightProj * lightView;
    return cached_shadow_vp_[cascade];
}

// ============================================================================
// Streaming Mesh Pass (Phase 9.3b Task 12)
// ============================================================================

DescriptorSetHandle ForwardSceneRenderer::CreateStreamingMaterial(ResourceHandle albedo) {
    DescriptorSetDesc desc{};
    desc.layout = material_set_layout_;
    auto set = device_->CreateDescriptorSet(desc);
    if (set != handles::INVALID_DESCRIPTOR_SET) {
        DescData bindings[] = {
            {0, DescriptorType::SampledImage, albedo},
            {1, DescriptorType::SampledImage, flat_normal_texture_},
            {2, DescriptorType::SampledImage, white_texture_},
            {3, DescriptorType::Sampler, static_cast<ResourceHandle>(default_sampler_)},
        };
        UpdateDesc(device_, set, bindings, 4);
    }
    return set;
}

void ForwardSceneRenderer::DrawPublishedStreams(RHICommandBuffer* cmd, bool shadows) {
    if (!render_scene_ || device_->GetPlatform() != RHIPlatform::Metal) return;
    const auto pipeline = shadows ? streaming_shadow_pipeline_ : streaming_pipeline_;
    if (pipeline == handles::INVALID_PIPELINE) return;
    bool bound = false;
    render_scene_->ForEachStreamingMesh([&](const StreamingMeshRecord& record) {
        if (record.slot != PublishedStreamingMesh::slot || record.tombstoned || !record.visible) return;
        const auto& mesh = *static_cast<const PublishedStreamingMesh*>(record.mesh);
        if (!bound) { cmd->BindGraphicsPipeline(pipeline); bound = true; }
        ResourceHandle streams[] = {mesh.positions, mesh.elements, mesh.indices};
        u64 offsets[3]{};
        cmd->BindVertexBuffers(20, 3, streams, offsets);
        for (const auto& section : mesh.sections) {
            if (!shadows) {
                const bool textured = section.material != handles::INVALID_DESCRIPTOR_SET;
                auto set = textured ? section.material : streaming_material_ds_;
                cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 1, 1, &set, 0, nullptr);
                PCGPushConsts pc{};
                pc.transform = MatrixIdentity();
                pc.surface_mode = textured ? 2 : 1;
                cmd->PushConstants(gbuffer_layout_, ShaderStage::Vertex, 0, sizeof(pc), &pc);
            }
            cmd->Draw(section.index_count, section.first_index);
        }
    });
}

void ForwardSceneRenderer::RenderStreamingMeshes(RHICommandBuffer* cmd, u32 frame_index) {
    if (!render_scene_) return;
    if (device_->GetPlatform() == RHIPlatform::Dawn) return;
    if (streaming_pipeline_ == handles::INVALID_PIPELINE) return;
    if (streaming_material_ds_ == handles::INVALID_DESCRIPTOR_SET) return;

    // Triple-buffer slot: producer (GlobalSDFMeshNode::Execute) wrote slot
    // frame_index%MAX_FRAMES_IN_FLIGHT this frame; we read the matching slot.
    // Other slots' records are skipped — their GPU buffers are either being
    // read by an in-flight render cmd buffer or hold stale data.
    const u32 target_slot = frame_index % 3;

    // Early-out: any visible, non-tombstoned, valid streaming mesh for this slot?
    bool any_visible = false;
    render_scene_->ForEachStreamingMesh([&](const StreamingMeshRecord& sm) {
        if (sm.slot != target_slot) return;
        if (sm.visible && !sm.tombstoned && sm.mesh && sm.mesh->IsValid()) any_visible = true;
    });
    if (!any_visible) return;

    // Re-enter GBuffer render pass with Load op (preserve Pass 3's color+depth).
    RenderPassDesc rpDesc{};
    rpDesc.colorAttachments.resize(4);
    rpDesc.colorAttachments[0].texture = gbuffer_albedo_[frame_index];
    rpDesc.colorAttachments[0].loadOp = LoadAction::Load;
    rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
    rpDesc.colorAttachments[1].texture = gbuffer_normal_[frame_index];
    rpDesc.colorAttachments[1].loadOp = LoadAction::Load;
    rpDesc.colorAttachments[1].storeOp = StoreAction::Store;
    rpDesc.colorAttachments[2].texture = gbuffer_orm_[frame_index];
    rpDesc.colorAttachments[2].loadOp = LoadAction::Load;
    rpDesc.colorAttachments[2].storeOp = StoreAction::Store;
    rpDesc.colorAttachments[3].texture = gbuffer_velocity_[frame_index];
    rpDesc.colorAttachments[3].loadOp = LoadAction::Load;
    rpDesc.colorAttachments[3].storeOp = StoreAction::Store;
    rpDesc.depthAttachment.texture = gbuffer_depth_[frame_index];
    rpDesc.depthAttachment.loadOp = LoadAction::Load;
    rpDesc.depthAttachment.storeOp = StoreAction::Store;
    cmd->BeginRenderPass(rpDesc);

    cmd->BindGraphicsPipeline(streaming_pipeline_);
    cmd->SetViewport({{0, 0}, {(float)render_width_, (float)render_height_}, 0, 1});
    cmd->SetScissor({{0, 0}, {render_width_, render_height_}});

    const DescriptorSetHandle globalSets[] = {global_ds_[frame_index]};
    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 0, 1, globalSets, 0, nullptr);
    const DescriptorSetHandle matSets[] = {streaming_material_ds_};
    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 1, 1, matSets, 0, nullptr);

    // StreamingMesh positions are already in world space; identity transform.
    PCGPushConsts pc{};
    pc.transform = MatrixIdentity();
    pc.use_instances = 0;
    cmd->PushConstants(gbuffer_layout_, ShaderStage::Vertex, 0, sizeof(PCGPushConsts), &pc);

    render_scene_->ForEachStreamingMesh([&](const StreamingMeshRecord& sm) {
        if (sm.slot != target_slot) return;  // skip non-matching triple-buffer slots
        if (!sm.visible || sm.tombstoned) return;
        if (sm.mesh == nullptr || !sm.mesh->IsValid()) return;

        // Diagnostic: dump indirect_args + counters to find where vertexCount
        // corruption originates. counters[0]=vert_count, counters[1]=idx_count;
        // indirect_args.vertexCount should equal counters[1] (set by
        // write_indirect_args). If they diverge, write_indirect_args is racing
        // or never ran. If both equal 504978, emit_faces is over-producing.
        static u32 s_render_diag = 0;
        if (s_render_diag < 200) {
            auto* args = static_cast<u32*>(device_->MapBuffer(sm.mesh->indirect_args));
            auto* cnt  = static_cast<u32*>(device_->MapBuffer(sm.mesh->counters));
            if (args && cnt) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[RenderStream] frame_idx=" << frame_index
                          << " slot=" << sm.slot
                          << " args=(vc=" << args[0]
                          << " ic=" << args[1]
                          << " vs=" << args[2]
                          << " bi=" << args[3] << ")"
                          << " cnt=(v=" << cnt[0]
                          << " i=" << cnt[1] << ")"
                          << std::endl;
            }
            if (args) device_->UnmapBuffer(sm.mesh->indirect_args);
            if (cnt)  device_->UnmapBuffer(sm.mesh->counters);
            ++s_render_diag;
        }

        // T4.6.5 part 15.4: Vulkan writes SoA buffers as SSBOs at bindings 3/4/5
        // of global_ds_ per-mesh; Metal keeps BindVertexBuffers(20, 3, ...) vertex
        // slot semantics. Per-mesh UpdateDesc churn is accepted for correctness.
        if (device_->GetPlatform() == RHIPlatform::Vulkan) {
            DescData soaParams[] = {
                {3, DescriptorType::StorageBuffer, sm.mesh->positions},
                {4, DescriptorType::StorageBuffer, sm.mesh->elements},
                {5, DescriptorType::StorageBuffer, sm.mesh->indices},
            };
            UpdateDesc(device_, global_ds_[frame_index], soaParams, 3);
            const DescriptorSetHandle globalSets[] = {global_ds_[frame_index]};
            cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 0, 1, globalSets, 0, nullptr);
        } else {
            // Bind positions (20), elements (21), indices (22). The shader does
            // manual indexed drawing — DrawIndirect issues idx_count invocations,
            // and indices[vid] maps each invocation to the actual vertex.
            ResourceHandle vb[3] = { sm.mesh->positions, sm.mesh->elements, sm.mesh->indices };
            u64 offsets[3] = { 0, 0, 0 };
            cmd->BindVertexBuffers(20, 3, vb, offsets);
        }
        cmd->DrawIndirect(sm.mesh->indirect_args, 0, 1);
    });

    cmd->EndRenderPass();
}

void ForwardSceneRenderer::RenderOceanMesh(RHICommandBuffer* cmd, u32 frame_index) {
    if (!ocean_mesh_ || !ocean_mesh_->IsInitialized() ||
        !ocean_mesh_->HasPublishedFrame(frame_index) || ocean_mesh_->IndexCount() == 0) return;
    DrawWaterSurfaceMesh(cmd, frame_index, ocean_mesh_->VertexBuffer(frame_index),
                         ocean_mesh_->IndexBuffer(frame_index),
                         ocean_mesh_->IndexCount(), false);
}

void ForwardSceneRenderer::RenderLiquidMesh(RHICommandBuffer* cmd, u32 frame_index) {
    if (!liquid_mesh_ || !liquid_mesh_->IsInitialized() ||
        !liquid_mesh_->HasPublishedFrame(frame_index)) return;
    DrawWaterSurfaceMesh(cmd, frame_index, liquid_mesh_->VertexBuffer(frame_index),
                         liquid_mesh_->IndexBuffer(frame_index),
                         liquid_mesh_->IndexCount(frame_index), true);
}

void ForwardSceneRenderer::DrawWaterSurfaceMesh(RHICommandBuffer* cmd,
                                                 u32 frame_index,
                                                 ResourceHandle vertex,
                                                 ResourceHandle index,
                                                 u32 index_count,
                                                 bool liquid_surface) {
    if (!cmd || vertex == handles::INVALID_RESOURCE ||
        index == handles::INVALID_RESOURCE || index_count == 0) return;
    const auto pipeline = liquid_surface ? forward_liquid_pipeline_ : forward_water_pipeline_;
    if (pipeline == handles::INVALID_PIPELINE) return;

    cmd->BindGraphicsPipeline(pipeline);
    if (device_->GetPlatform() == RHIPlatform::D3D12) {
        const auto& instances = frame_instances_[frame_index % 3];
        if (instances.buffer != handles::INVALID_RESOURCE) {
            DescData instanceBinding{2, DescriptorType::StorageBuffer, instances.buffer};
            UpdateDesc(device_, global_ds_[frame_index % 3], &instanceBinding, 1);
        }
    }
    const DescriptorSetHandle globalSets[] = {global_ds_[frame_index % 3]};
    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 0, 1, globalSets, 0, nullptr);
    const DescriptorSetHandle materialSets[] = {streaming_material_ds_};
    cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 1, 1, materialSets, 0, nullptr);
    PCGPushConsts pc{};
    pc.transform = MatrixIdentity();
    pc.use_instances = 0;
    pc.surface_mode = liquid_surface ? (fluid_preview_studio_ ? 3u : 1u) : 0u;
    cmd->PushConstants(gbuffer_layout_, ShaderStage::Vertex, 0, sizeof(PCGPushConsts), &pc);

    const u64 offset = 0;
    if (device_->GetPlatform() == RHIPlatform::Metal) {
        const auto& instances = frame_instances_[frame_index % 3];
        cmd->BindVertexBuffers(3, 1, &instances.buffer, &offset);
    }
    const u32 vertexSlot = device_->GetPlatform() == RHIPlatform::Metal ? 20u : 0u;
    cmd->BindVertexBuffers(vertexSlot, 1, &vertex, &offset);
    cmd->BindIndexBuffer(index, DataFormat::R32_UInt, 0);
    cmd->DrawIndexed(index_count, 0, 0, 1, 0);
}

bool ForwardSceneRenderer::HasOceanMesh() const {
    return ocean_mesh_ && ocean_mesh_->IsInitialized();
}

bool ForwardSceneRenderer::HasLiquidMesh() const {
    return liquid_mesh_ && liquid_mesh_->IsInitialized();
}

double ForwardSceneRenderer::OceanSeconds(u32 frame_index) const {
    return HasOceanMesh() && ocean_mesh_->HasPublishedFrame(frame_index)
        ? ocean_mesh_->PublishedSeconds(frame_index) : 0.0;
}

void ForwardSceneRenderer::RenderOceanToTarget(RHICommandBuffer* cmd,
                                                ResourceHandle colorTarget,
                                                ResourceHandle depthTarget,
                                                u32 frame_index,
                                                const math::m4x4& view_matrix,
                                                const math::m4x4& proj_matrix,
                                                const math::v3& camera_position,
                                                double seconds,
                                                u32 width, u32 height) {
    if (!initialized_ || !cmd || colorTarget == handles::INVALID_RESOURCE ||
        depthTarget == handles::INVALID_RESOURCE ||
        (!HasOceanMesh() && !HasLiquidMesh()) ||
        width == 0 || height == 0) return;

    const u32 idx = frame_index % 3;
    auto& instances = frame_instances_[idx];
    // ForwardWater's shared descriptor layout includes binding 2 even when
    // use_instances is zero. Keep a valid one-entry buffer for player frames
    // that do not execute ForwardSceneRenderer::Render first.
    if (instances.buffer == handles::INVALID_RESOURCE) {
        BufferDesc bd{};
        bd.size = sizeof(graphics::ForwardInstanceData);
        bd.type = BufferType::Vertex;
        bd.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        bd.memoryUsage = GPUMemoryUsage::Dynamic;
        instances.buffer = device_->CreateBuffer(bd);
        if (instances.buffer == handles::INVALID_RESOURCE) return;
        instances.capacity = 1;
    }

    ViewData vd{};
    // Vulkan framebuffer rows run opposite to the Metal reference convention
    // used by the shared camera matrices. This is a surface-local projection
    // conversion: keep the ordinary Vulkan camera/RHI path and all other
    // draws untouched, while placing OceanSurface in the same screen-space
    // rows as the deferred scene it is depth-tested against.
    math::m4x4 surfaceProjection = proj_matrix;
    if (device_->GetPlatform() == RHIPlatform::Vulkan) {
        for (u32 column = 0; column < 4; ++column)
            math::set_elem(surfaceProjection, column, 1,
                           -math::elem(surfaceProjection, column, 1));
    }
    vd.viewProjection = surfaceProjection * view_matrix;
    vd.invViewProjection = Inverse(vd.viewProjection);
    vd.previousViewProjection = vd.viewProjection;
    if (auto* mapped = static_cast<ViewData*>(device_->MapBuffer(view_cb_[idx]))) {
        *mapped = vd;
        device_->UnmapBuffer(view_cb_[idx]);
    }

    SceneData sd{};
    sd.model = MatrixIdentity();
    sd.previousModel = MatrixIdentity();
    sd.lightPos = {0.35f, 0.82f, 0.45f, 0.0f};
    sd.lightColor = light_color_;
    sd.time = static_cast<float>(seconds);
    sd.viewPos = {camera_position.x, camera_position.y, camera_position.z, 1.0f};
    sd.shadowMatrix0 = MatrixIdentity();
    sd.shadowMatrix1 = MatrixIdentity();
    sd.shadowMatrix2 = MatrixIdentity();
    sd.shadowMatrix3 = MatrixIdentity();
    sd.ambientLight = ambient_light_;
    if (auto* mapped = static_cast<SceneData*>(device_->MapBuffer(scene_cb_[idx]))) {
        *mapped = sd;
        device_->UnmapBuffer(scene_cb_[idx]);
    }
    DescData globals[] = {
        {0, DescriptorType::UniformBuffer, view_cb_[idx]},
        {1, DescriptorType::UniformBuffer, scene_cb_[idx]},
        {2, DescriptorType::StorageBuffer, instances.buffer},
    };
    UpdateDesc(device_, global_ds_[idx], globals, device_->GetPlatform() == RHIPlatform::Metal ? 2u : 3u);

    RenderPassDesc rp{};
    rp.colorAttachments.resize(1);
    rp.colorAttachments[0].texture = colorTarget;
    rp.colorAttachments[0].loadOp = LoadAction::Load;
    rp.colorAttachments[0].storeOp = StoreAction::Store;
    rp.depthAttachment.texture = depthTarget;
    rp.depthAttachment.loadOp = LoadAction::Load;
    rp.depthAttachment.storeOp = StoreAction::Store;
    cmd->BeginRenderPass(rp);
    cmd->SetViewport({{0, 0}, {static_cast<float>(width), static_cast<float>(height)}, 0, 1});
    cmd->SetScissor({{0, 0}, {width, height}});
    RenderOceanMesh(cmd, idx);
    RenderLiquidMesh(cmd, idx);
    cmd->EndRenderPass();
}

// ============================================================================
// Main Render Method
// ============================================================================

PipelineHandle ForwardSceneRenderer::CreateFullscreenPipeline(ShaderHandle fragment, PipelineLayoutHandle layout, DataFormat format) {
    GraphicsPipelineDesc desc{};
    desc.layout = layout;
    desc.vertexShader = blit_vs_;
    desc.pixelShader = fragment;
    desc.renderTargetFormats[0] = format;
    desc.renderTargetCount = 1;
    desc.depthStencilFormat = DataFormat::Unknown;
    desc.enableDepthTest = false;
    desc.enableDepthWrite = false;
    desc.cullMode = CullMode::None;
    desc.vertexAttributes.clear();
    desc.vertexBindings.clear();
    return device_->CreateGraphicsPipeline(desc);
}

bool ForwardSceneRenderer::PrepareDeferredLayout() {
    if (multi_light_set_layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        auto depth = device_->GetPlatform() == RHIPlatform::Dawn
            ? DescriptorType::SampledDepthImage : DescriptorType::SampledImage;
        DescriptorSetLayoutBinding bindings[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel},
            {1, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel},
            {2, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {3, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {4, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {5, depth, 1, ShaderStage::Pixel}, {6, depth, 1, ShaderStage::Pixel},
            {8, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr, DescriptorBindingFlags::None, DataFormat::RGBA16_Float, false, false, true},
            {9, DescriptorType::SampledImage, 1, ShaderStage::Pixel, nullptr, DescriptorBindingFlags::None, DataFormat::RGBA16_Float, false, false, true},
            {10, DescriptorType::SampledImage, 1, ShaderStage::Pixel},
            {11, DescriptorType::Sampler, 1, ShaderStage::Pixel},
            {12, DescriptorType::Sampler, 1, ShaderStage::Pixel},
            {13, DescriptorType::UniformBuffer, 1, ShaderStage::Pixel},
        };
        multi_light_set_layout_ = device_->CreateDescriptorSetLayout({std::size(bindings), bindings});
        if (multi_light_set_layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
    }
    if (multi_light_layout_ == handles::INVALID_PIPELINE_LAYOUT) {
        multi_light_layout_ = device_->CreatePipelineLayout({1, &multi_light_set_layout_});
        if (multi_light_layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;
    }
    DescriptorSetDesc desc{};
    desc.layout = multi_light_set_layout_;
    for (auto& set : multi_light_sets_) {
        if (set == handles::INVALID_DESCRIPTOR_SET) set = device_->CreateDescriptorSet(desc);
        if (set == handles::INVALID_DESCRIPTOR_SET) return false;
    }
    return true;
}

ShaderHandle ForwardSceneRenderer::LoadBuiltinFragment(const char* sourceName, const char* entry, const char* wgslModule) {
    if (device_->GetPlatform() == RHIPlatform::Dawn) {
        auto source = LoadSceneWGSL(wgslModule);
        if (source.empty()) return handles::INVALID_SHADER;
        return device_->CreateShader(source.data(), source.size(), ShaderStage::Pixel, entry);
    }
    auto source = LoadShaderSource(sourceName, device_->GetPlatform(), ShaderStage::Pixel);
    if (source.empty()) return handles::INVALID_SHADER;
    return device_->CreateShader(source.data(), source.size(), ShaderStage::Pixel, entry);
}

bool ForwardSceneRenderer::SetBuiltinPipeline(BuiltinScenePipeline preset) {
    const auto id = static_cast<unsigned>(preset);
    if (!initialized_ || id >= std::size(presets_)) return false;
    const bool forward = preset == BuiltinScenePipeline::Forward;
    if (forward && !forward_multilight_) {
        active_preset_ = preset;
        return true;
    }
    auto prepare = [this](PresetResources& resource, const char* source, const char* entry, const char* wgsl,
                          PipelineLayoutHandle layout, DataFormat format) {
        if (resource.pipeline != handles::INVALID_PIPELINE) return true;
        if (resource.fragment == handles::INVALID_SHADER) resource.fragment = LoadBuiltinFragment(source, entry, wgsl);
        if (resource.fragment == handles::INVALID_SHADER) return false;
        resource.pipeline = CreateFullscreenPipeline(resource.fragment, layout, format);
        return resource.pipeline != handles::INVALID_PIPELINE;
    };

    if (preset == BuiltinScenePipeline::DynamicGI) {
        if (device_->GetPlatform() != RHIPlatform::Metal ||
            !prepare(presets_[id], "DeferredLighting", "fragmentBlitSSGI", nullptr, blit_layout_, blit_target_format_))
            return false;
    } else {
        // Each illustration pipeline uses the same HDR lighting inputs and its own final PSO.
        if (shadow_pipeline_ == handles::INVALID_PIPELINE || !PrepareDeferredLayout()) return false;
        const char* source = device_->GetPlatform() == RHIPlatform::Vulkan ? "DeferredMultiLightArray" : "DeferredMultiLight";
        if (!prepare(multi_light_, source, "DeferredMultiLight", "ForwardScene/DeferredMultiLight",
                     multi_light_layout_, DataFormat::RGBA16_Float)) return false;
        // Forward keeps its own display pipeline after lighting the editor GBuffer.
        if (forward) {
            active_preset_ = preset;
            return true;
        }
        const char* display = nullptr;
        switch (preset) {
            case BuiltinScenePipeline::DeferredShadowMultiLight: display = "DisplayHDR"; break;
            case BuiltinScenePipeline::Monochrome: display = "Monochrome"; break;
            case BuiltinScenePipeline::Comic: display = "Comic"; break;
            case BuiltinScenePipeline::Anime: display = "Anime"; break;
            default: return false;
        }
        if (!prepare(presets_[id], display, display, "ForwardScene/Illustration", blit_layout_, blit_target_format_))
            return false;
    }
    active_preset_ = preset;
    return true;
}

bool ForwardSceneRenderer::SetScreenSpaceGIEnabled(bool enabled) {
    return SetBuiltinPipeline(enabled ? BuiltinScenePipeline::DynamicGI : BuiltinScenePipeline::Forward);
}

void ForwardSceneRenderer::Render(RHICommandBuffer* cmd,
                                    const math::m4x4& view_matrix,
                                    const math::m4x4& camera_projection,
                                    const math::v3& camera_position,
                                    ResourceHandle backbuffer,
                                    u32 frame_index,
                                    DataFormat backbuffer_format,
                                    math::u32v2 output_size,
                                    bool* strict_draw_recorded) {
    if (!initialized_) return;
    if (!scene_loaded_) {
        bool hasStream = false;
        if (render_scene_) render_scene_->ForEachStreamingMesh([&](const StreamingMeshRecord& sm) {
            if (!sm.tombstoned && sm.visible) hasStream = true;
        });
        if (!hasStream && !HasOceanMesh() && !HasLiquidMesh()) {
            // The HUD blends with this target even when no 3D draw writes a pixel.
            RenderPassDesc pass{};
            pass.colorAttachments.resize(1);
            auto& color = pass.colorAttachments[0];
            color.texture = backbuffer;
            color.format = backbuffer_format;
            color.loadOp = LoadAction::Clear;
            color.storeOp = StoreAction::Store;
            color.clearValue.color = {0.f, 0.f, 0.f, 1.f};
            cmd->BeginRenderPass(pass);
            cmd->EndRenderPass();
            return;
        }
    }

    // A positive Vulkan viewport and the RHI's negative D3D12 viewport both
    // map +Y to later rows. Convert the camera once, before forming VP and
    // its inverse. Shadow projections and the screen-space HUD stay native.
    const bool rasterYDown = device_->GetPlatform() == RHIPlatform::Vulkan ||
                             device_->GetPlatform() == RHIPlatform::D3D12;
    math::m4x4 proj_matrix = camera_projection;
    if (rasterYDown) {
        for (u32 column = 0; column < 4; ++column)
            math::set_elem(proj_matrix, column, 1, -math::elem(proj_matrix, column, 1));
    }
    u32 idx = frame_index % 3;
    for (const auto& mesh : mesh_infos_) {
        if (mesh.mesh) mesh.mesh->UpdateSkinning(device_, idx);
    }

    // TEMP DIAG (2026-11-27 iOS): one-shot shadow map dump. Set
    // PRIMAL_IOS_SHADOW_DUMP=1 in the launch env; at the 32nd Render call
    // (past warm-up; frame_index here is the triple-buffer slot 0/1/2, not a
    // global counter) both cascade maps are read back to $TMPDIR.
    static bool shadowDumpDone = false;
    static u32 shadowDumpCall = 0;
    if (!shadowDumpDone && std::getenv("PRIMAL_IOS_SHADOW_DUMP") && ++shadowDumpCall >= 32) {
        shadowDumpDone = true;
        const char* tmpDir = std::getenv("TMPDIR");
        std::string dir = (tmpDir && *tmpDir) ? tmpDir : "/tmp";
        if (dir.back() != '/') dir += '/';
        PRIMAL_LOG_STREAM(Info, "Render") << "[ShadowDump] dumping cascades to " << dir << std::endl;
        // TEMP DIAG (shadow layer-④): texture handle identity — if the gbuffer
        // depth texture aliases a shadow map handle, the gbuffer pass (which
        // runs AFTER the shadow pass) overwrites it with camera-view depth.
        for (int c = 0; c < 2; ++c) {
            PRIMAL_LOG_STREAM(Info, "Render") << "[TexID] shadow_map_[" << c << "] handle="
                      << (u32)shadow_map_[c] << std::endl;
        }
        PRIMAL_LOG_STREAM(Info, "Render") << "[TexID] gbuffer_depth_[idx] handle="
                  << (u32)gbuffer_depth_[idx] << std::endl;
        DumpDepthTextureImmediate(device_, shadow_map_[0], 2048, 2048, dir + "shadowdump_c0.bin");
        DumpDepthTextureImmediate(device_, shadow_map_[1], 2048, 2048, dir + "shadowdump_c1.bin");
        PRIMAL_LOG_STREAM(Info, "Render") << "[ShadowDump] done" << std::endl;
    }

    auto& instances = frame_instances_[idx];
    instances.used = 0;
    const u64 proxyCount = render_scene_ ? render_scene_->GetProxies().size() : 0;
    // Both shadow cascades, opaque and transparent each visit at most all proxies.
    // 32×（原 16×）：Metal 实例绑定偏移须 256B 对齐 → 每组槽位按 8 对齐
    // （stride 96B，8 实例=768B=3×256），每组实际占用的槽位数是
    // align8(count) 而非 count——每帧 3 次 RenderDynamicInstances 调用
    // （shadow c0/c1 + GBuffer），单次跨度可达 proxyCount + 8×组数 ≈
    // 9×proxyCount，3 次合计 27×proxyCount ≤ 32×。
    // ⚠️ 跨度记账必须与组偏移一致：2026-11-27 曾按 total_padded（未含组
    // 对齐填充）记账，同帧 c1/gb 调用把 shadow 调用绑定偏移处的实例数据
    // 覆盖成垃圾变换（GPU 整帧编码后才执行）→ shadow map 画面=巨型野
    // 平面、其余实体错位/消失（桌面 ShadowDump+m00 深度编码探针实锤）。
    const u64 capacity = std::max<u64>(1, 32 * proxyCount);
    if (capacity > instances.capacity) {
        BufferDesc desc{};
        desc.size = capacity * sizeof(graphics::ForwardInstanceData);
        desc.type = BufferType::Vertex;
        if (device_->GetPlatform() == RHIPlatform::Vulkan || device_->GetPlatform() == RHIPlatform::D3D12)
            desc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        desc.memoryUsage = GPUMemoryUsage::Dynamic;
        const auto replacement = device_->CreateBuffer(desc);
        if (replacement == handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Failed to allocate forward instance buffer" << std::endl;
            return;
        }
        if (instances.buffer != handles::INVALID_RESOURCE) device_->DestroyBuffer(instances.buffer);
        instances.buffer = replacement;
        instances.capacity = capacity;
    }

    // Lazily recreate the blit pipeline if the caller changed target format
    // (e.g., headless creates RGBA16F, editor's MTKView backbuffer is BGRA8).
    if (backbuffer_format != blit_target_format_) {
        blit_target_format_ = backbuffer_format;
        if (blit_pipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(blit_pipeline_);
        blit_pipeline_ = CreateFullscreenPipeline(blit_ps_, blit_layout_, blit_target_format_);
        for (unsigned i = 1; i < std::size(presets_); ++i) {
            auto& pipe = presets_[i].pipeline;
            if (pipe != handles::INVALID_PIPELINE) device_->DestroyPipeline(pipe);
            pipe = handles::INVALID_PIPELINE;
        }
        if (!SetBuiltinPipeline(active_preset_)) active_preset_ = BuiltinScenePipeline::Forward;
    }

    const bool screenSpaceGI = active_preset_ == BuiltinScenePipeline::DynamicGI;
    const bool multiLight = !screenSpaceGI && (active_preset_ != BuiltinScenePipeline::Forward || forward_multilight_);
    if (multiLight && multi_light_.pipeline == handles::INVALID_PIPELINE) return;
    if (!multiLight && device_->GetPlatform() == RHIPlatform::D3D12 && !PrepareLightingPipeline()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[ForwardSceneRenderer] Cannot render without the lighting pipeline";
        return;
    }

    // Debug: first frame only
    static bool first_frame = true;
    if (first_frame) {
        size_t proxyCount = render_scene_ ? render_scene_->GetProxies().size() : 0;
        PRIMAL_LOG_STREAM(Info, "Render") << "[ForwardSceneRenderer::Render] scene_loaded_=" << scene_loaded_
                  << " proxies=" << proxyCount << " mesh_infos=" << mesh_infos_.size()
                  << " mesh_id_map=" << mesh_id_to_index_.size() << std::endl;
        first_frame = false;
    }

    // Update shadow VPs — consume lights from RenderScene if available
    // Default light position (fallback when no RenderScene or no directional lights)
    math::v3 lightPos{100.0f, 150.0f, 50.0f};
    math::v4 effectiveLightColor = light_color_;

    // === Phase 4.5: Pull ECS Light components into RenderScene ===
    // 在读 GetLights() 之前先同步，让 ECS Light 组件真正驱动渲染。
    // SyncLightsFromECS 内部会 ClearLights() + 重新填充，所以幂等可重入。
    //
    // const_cast 说明：render_scene_ 设计上是 const（renderer 其他路径只读），
    // 但 LightSyncSystem 是 per-frame 的状态准备阶段，需要写入 lights_。
    // RenderScene 的 mutator 用 mutable mutex_ 保护，逻辑上 const-correct，
    // 但 API 上没标 const。这里 const_cast 是最小侵入的接口适配方式，
    // 避免改 SetRenderScene 签名扩散到 StandardRenderPipeline。
    if (render_scene_) {
        scene_sync::SyncLightsFromECS(const_cast<RenderScene&>(*render_scene_));
    }

    // Override with RenderScene directional light if available
    if (render_scene_) {
        const auto& allLights = render_scene_->GetLights();
        for (const auto& rl : allLights) {
            if (rl.type == LightType::Directional) {
                // lightPos is opposite of direction (direction points from light to scene)
                math::v3 dir = rl.direction;
                float len = std::sqrt(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
                if (len > 0.001f) {
                    // Use a fixed distance for the shadow eye position
                    float dist = 200.0f;
                    lightPos = { -dir.x * dist, -dir.y * dist, -dir.z * dist };
                }
                effectiveLightColor = { rl.color.x, rl.color.y, rl.color.z, rl.intensity };
                break; // Use first directional light only
            }
        }
    }

    math::v3 lightDir = Normalize(math::v3{-lightPos.x, -lightPos.y, -lightPos.z});
    // 2026-11-27 shadow ortho fit: hardcoded 30m/500m extents + 0.1..1000/5000
    // near/far overscan a ~1.5m scan scene by 20-300× — occluders shrank to
    // ~7 texels / sub-texel footprint and per-meter depth deltas collapsed to
    // 0.0002 of range (exactly the sampling bias) → sun shadows mathematically
    // invisible on device (ShadowDump depth readback, 2026-11-27). Fit
    // cascade 0's box to the scene's light-space AABB instead; cascade 1 =
    // 3× extent (future CSM split). Light basis mirrors ComputeCascadeVP
    // (lightEye = -lightDir*200, target origin, up {0,1,0}).
    float c0Extent = 30.0f, c0Near = 0.1f, c0Far = 1000.0f;
    if (render_scene_) {
        math::v3 up{0.0f, 1.0f, 0.0f};
        if (std::abs(lightDir.y) > 0.9f) up = math::v3{1.0f, 0.0f, 0.0f};
        const math::v3 f = lightDir;
        const math::v3 r = Normalize(Cross(f, up));
        const math::v3 u = Cross(r, f);
        math::v3 bmin{1e30f, 1e30f, 1e30f}, bmax{-1e30f, -1e30f, -1e30f};
        u32 validProxies = 0;
        auto includeBounds = [&](const math::v3& lo, const math::v3& hi) {
            ++validProxies;
            for (int cx = 0; cx < 2; ++cx)
            for (int cy = 0; cy < 2; ++cy)
            for (int cz = 0; cz < 2; ++cz) {
                const math::v3 c{cx ? hi.x : lo.x,
                                 cy ? hi.y : lo.y,
                                 cz ? hi.z : lo.z};
                const float du = Dot(c, r), dv = Dot(c, u), dt = Dot(c, f);
                bmin.x = std::min(bmin.x, du); bmax.x = std::max(bmax.x, du);
                bmin.y = std::min(bmin.y, dv); bmax.y = std::max(bmax.y, dv);
                bmin.z = std::min(bmin.z, dt); bmax.z = std::max(bmax.z, dt);
            }
        };
        for (const auto& p : render_scene_->GetProxies())
            if (p.worldAABB.IsValid()) includeBounds(p.worldAABB.min, p.worldAABB.max);
        render_scene_->ForEachStreamingMesh([&](const StreamingMeshRecord& sm) {
            if (sm.slot == PublishedStreamingMesh::slot && sm.visible && !sm.tombstoned)
                includeBounds(sm.bounds_min, sm.bounds_max);
        });
        if (validProxies > 0) {
            c0Extent = std::max({1.0f, bmax.x, -bmin.x, bmax.y, -bmin.y}) * 1.15f + 0.25f;
            // Forward distance from lightEye: t = Dot(c, f) + 200 (lightEye is
            // at -lightDir*200). Pad 1m both sides.
            c0Near = std::max(0.5f, 200.0f + bmin.z - 1.0f);
            c0Far  = 200.0f + bmax.z + 1.0f;
            // 每帧 ShadowFit 刷屏默认静默；排查阴影拟合时设
            // PRIMAL_SHADOWFIT_LOG=1 打开（2026-12-09）。
            static const bool shadowFitLog =
                [] {
                    const char* v = std::getenv("PRIMAL_SHADOWFIT_LOG");
                    return v && *v && v[0] != '0';
                }();
            if (shadowFitLog)
                PRIMAL_LOG_STREAM(Info, "Render") << "[ShadowFit] extent=" << c0Extent
                          << " near=" << c0Near << " far=" << c0Far
                          << " (proxies=" << validProxies << ")" << std::endl;
        }
    }
#if defined(__APPLE__)
    // TEMP DIAG (PRIMAL_IOS_SHADOW_DUMP): read back the GPU instance buffer's
    // first slices — distinguishes CPU-side write offsets vs GPU-side binds.
    // Fires at the dump frame (frame 31's writes are visible; frame 1 was
    // pre-write zeros) and once at first Render for reference.
    if (std::getenv("PRIMAL_IOS_SHADOW_DUMP")) {
        static bool instBufLogged = false;
        const bool atDump = shadowDumpDone;
        if (!instBufLogged || atDump) {
            instBufLogged = true;
            auto& fb = frame_instances_[idx];
            if (fb.buffer != handles::INVALID_RESOURCE) {
                if (void* m = device_->MapBuffer(fb.buffer, 0, 96 * sizeof(graphics::ForwardInstanceData))) {
                    auto* inst = static_cast<const graphics::ForwardInstanceData*>(m);
                    // At this point used has already been reset for the current frame — use the fixed 96
                    for (u32 i = 0; i < 96; i += 8) {
                        const auto& t = inst[i].transform;
                        PRIMAL_LOG_STREAM(Info, "Render") << "[InstBuf" << (atDump ? "@dump" : "@f1") << "] slice " << i
                                  << " tx=(" << t.columns[3][0] << "," << t.columns[3][1] << "," << t.columns[3][2]
                                  << ") m00=" << t.columns[0][0] << " m11=" << t.columns[1][1]
                                  << " m22=" << t.columns[2][2] << std::endl;
                    }
                    device_->UnmapBuffer(fb.buffer);
                } else {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[InstBuf] MapBuffer FAILED (private storage?)" << std::endl;
                }
            }
        }
    }

#endif
    ComputeCascadeVP(lightDir, camera_position, c0Extent, 2048, 0, c0Near, c0Far);
    ComputeCascadeVP(lightDir, camera_position, c0Extent * 3.0f, 2048, 1,
                     std::max(0.5f, c0Near - 2.0f), c0Far + 2.0f);

#if defined(__APPLE__)
    // TEMP DIAG (PRIMAL_SHADOW_VP_SHIFT): translate the world by (N,0,0)
    // before projection. Distinctive write-path probe: if the dumped shadow
    // map shifts by the probe-predicted amount, the GPU consumed this exact
    // matrix; if the image does not move, the write side is reading a stale
    // or different VP (2026-11-27 layer-④ adjudication).
    if (const char* sh = std::getenv("PRIMAL_SHADOW_VP_SHIFT")) {
        const float shx = std::atof(sh);
        if (shx != 0.0f) {
            math::m4x4 T = MatrixIdentity();
            T.columns[3][0] = shx;
            cached_shadow_vp_[0] = cached_shadow_vp_[0] * T;
            cached_shadow_vp_[1] = cached_shadow_vp_[1] * T;
            PRIMAL_LOG_STREAM(Info, "Render") << "[VPShift] world x += " << shx << std::endl;
        }
    }


#endif
    // Update ViewData CB
    {
        ViewData vd{};
        vd.viewProjection = proj_matrix * view_matrix;
        vd.invViewProjection = Inverse(vd.viewProjection);
        vd.previousViewProjection = vd.viewProjection;
        auto* mapped = static_cast<ViewData*>(device_->MapBuffer(view_cb_[idx]));
        if (mapped) { *mapped = vd; device_->UnmapBuffer(view_cb_[idx]); }
    }
    // Update SceneData CB
    {
        SceneData sd{};
        sd.model = MatrixIdentity();
        sd.previousModel = MatrixIdentity();
        sd.lightPos = {lightPos.x, lightPos.y, lightPos.z, 0.0f};
        sd.lightColor = effectiveLightColor;
        static auto start_time = std::chrono::steady_clock::now();
        sd.time = std::chrono::duration<float>(std::chrono::steady_clock::now() - start_time).count();
        sd.viewPos = {camera_position.x, camera_position.y, camera_position.z, 1.0f};
        sd.shadowMatrix0 = cached_shadow_vp_[0];
        sd.shadowMatrix1 = cached_shadow_vp_[1];
        sd.shadowParams = {0.0f, 50.0f, 0.0f, 0.0f};
        // NDC-to-image Y for world reconstruction and shadow projection in the dedicated pass.
        if (multiLight) sd.shadowParams.w = rasterYDown ? 1.0f : -1.0f;
        // TEMP DIAG: shadowParams.z = diag mode (PRIMAL_IOS_SHADOW_DIAG):
        // 1=binary shadow mask, 2=raw sampled map depth, 3=raw reprojection z.
        if (const char* diag = std::getenv("PRIMAL_IOS_SHADOW_DIAG"))
            sd.shadowParams.z = float(std::atoi(diag));
        sd.ambientLight = ambient_light_;
        auto* mapped = static_cast<SceneData*>(device_->MapBuffer(scene_cb_[idx]));
        if (mapped) { *mapped = sd; device_->UnmapBuffer(scene_cb_[idx]); }
    }

    // Update global descriptor set
    {
        DescData params[] = {
            {0, DescriptorType::UniformBuffer, view_cb_[idx]},
            {1, DescriptorType::UniformBuffer, scene_cb_[idx]},
        };
        UpdateDesc(device_, global_ds_[idx], params, 2);
    }

    // T4.6.5 part 15.2: Vulkan wires instances.buffer as SSBO at binding 2 of
    // global_ds_. Metal path uses BindVertexBuffers(3, 1, ...) at vertex stage —
    // see RenderDynamicInstances (cpp:1621) — which has no equivalent on Vulkan.
    if ((device_->GetPlatform() == RHIPlatform::Vulkan || device_->GetPlatform() == RHIPlatform::D3D12) &&
        instances.buffer != handles::INVALID_RESOURCE) {
        DescData instParam = {2, DescriptorType::StorageBuffer, instances.buffer};
        UpdateDesc(device_, global_ds_[idx], &instParam, 1);
    }
    // Fill the GPU light array with ALL scene lights (multi-light lighting).
    // fragmentLighting_v3 loops directionals (sun = [0], the only caster with
    // cascade shadows) + punctual lights. Count/attenuation mapping mirrors
    // ForwardRenderer::SetupLights so both paths agree on semantics.
    {
        auto* lb = static_cast<rhi::ForwardLightBuffer*>(device_->MapBuffer(light_cb_[idx]));
        if (lb) {
            std::memset(lb, 0, sizeof(rhi::ForwardLightBuffer));
            lb->enableIBL = ibl_ready_ || diffuse_irradiance_ != handles::INVALID_RESOURCE;
            if (render_scene_) {
                // SceneBlit uses exposure 1.2. Match the world ACES calibration
                // (0.10) only for explicit physical lights, keeping legacy values intact.
                constexpr float physicalScale = 0.10f / 1.2f;
                const auto& allLights = render_scene_->GetLights();
                for (const auto& rl : allLights) {
                    const bool physical = multiLight && rl.photometric;
                    if (rl.type == LightType::Directional) {
                        if (lb->directionalLightCount >= 4) continue;
                        auto& dl = lb->directionalLights[lb->directionalLightCount++];
                        dl.directionAndIntensity = { rl.direction.x, rl.direction.y, rl.direction.z,
                            physical ? rl.intensity * physicalScale : rl.intensity };
                        dl.colorAndShadow = { rl.color.x, rl.color.y, rl.color.z, 1.0f };
                    } else if (rl.type == LightType::Point || rl.type == LightType::Spot) {
                        if (lb->punctualLightCount >= 128) continue;
                        auto& pl = lb->lights[lb->punctualLightCount++];
                        pl.position = rl.position;
                        pl.direction = rl.direction;
                        pl.range = rl.range;
                        pl.color = rl.color;
                        pl.cosPenumbra = physical ? std::clamp(rl.innerCone, -1.f, 1.f) : rl.innerCone;
                        pl.cosUmbra = physical ? std::clamp(rl.outerCone, -1.f, pl.cosPenumbra) : rl.outerCone;
                        pl.photometric = physical ? 1.f : 0.f;
                        pl.intensity = physical ? PunctualCandela(rl, pl.cosPenumbra, pl.cosUmbra) * physicalScale
                                                : rl.intensity;
                        pl.attenuation = { 1.0f, 0.0f, 0.0f };
                        pl.lightType = (rl.type == LightType::Point) ? 1 : 2;
                        pl.shadowIndex = -1;
                        pl.viewProjection = MatrixIdentity();
                    }
                }
            }
            static unsigned loggedFrames = 0;
            if (loggedFrames < 2) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[LightBuf] dir=" << lb->directionalLightCount
                    << " punc=" << lb->punctualLightCount << std::endl;
                for (u32 i = 0; i < lb->directionalLightCount; ++i) {
                    const auto& sun = lb->directionalLights[i];
                    PRIMAL_LOG_STREAM(Info, "Render") << "[LightBuf] dir" << i << " col=(" << sun.colorAndShadow.x
                        << "," << sun.colorAndShadow.y << "," << sun.colorAndShadow.z << ") i=" << sun.directionAndIntensity.w
                        << " dirV=(" << sun.directionAndIntensity.x << "," << sun.directionAndIntensity.y
                        << "," << sun.directionAndIntensity.z << ")" << std::endl;
                }
                ++loggedFrames;
            }
            device_->UnmapBuffer(light_cb_[idx]);
        }
    }

    // --- Direct rendering (bypass render graph for reliability) ---

    // While the editor shows a graph pass, the D3D12 frame slots can be
    // recycled repeatedly. Restore the material views before the first shadow draw.
    if (refresh_editor_materials_) {
        if (device_->GetPlatform() == RHIPlatform::D3D12) {
            for (u32 slot = 0; slot < material_ds_.size(); ++slot) {
                if (material_ds_[slot] == handles::INVALID_DESCRIPTOR_SET) continue;
                const auto base = slot * 3;
                UpdateMaterialSet(material_ds_[slot], material_textures_[base],
                                  material_textures_[base + 1], material_textures_[base + 2]);
            }
        }
        refresh_editor_materials_ = false;
    }

    // Pre-fill shadow VP constant buffers (before any render passes)
    for (int c = 0; c < 2; c++) {
        ViewData svd{};
        svd.viewProjection = cached_shadow_vp_[c];
        svd.invViewProjection = Inverse(svd.viewProjection);
        svd.previousViewProjection = svd.viewProjection;
        auto* mapped = static_cast<ViewData*>(device_->MapBuffer(shadow_cascades_[idx][c].view));
        if (mapped) { *mapped = svd; device_->UnmapBuffer(shadow_cascades_[idx][c].view); }
#if defined(__APPLE__)
        // TEMP DIAG (PRIMAL_IOS_SHADOW_DUMP): one-shot VP + probe-point clip
        // coords so the Mac-side Python reconstruction can be diffed exactly.
        if (c == 0 && std::getenv("PRIMAL_IOS_SHADOW_DUMP")) {
            static bool vpLogged = false;
            if (!vpLogged) {
                vpLogged = true;
                const auto& m = cached_shadow_vp_[0];
                PRIMAL_LOG_STREAM(Info, "Render") << "[VP] col0=(" << m.columns[0][0] << "," << m.columns[0][1]
                          << "," << m.columns[0][2] << "," << m.columns[0][3] << ")" << std::endl;
                PRIMAL_LOG_STREAM(Info, "Render") << "[VP] col1=(" << m.columns[1][0] << "," << m.columns[1][1]
                          << "," << m.columns[1][2] << "," << m.columns[1][3] << ")" << std::endl;
                PRIMAL_LOG_STREAM(Info, "Render") << "[VP] col2=(" << m.columns[2][0] << "," << m.columns[2][1]
                          << "," << m.columns[2][2] << "," << m.columns[2][3] << ")" << std::endl;
                PRIMAL_LOG_STREAM(Info, "Render") << "[VP] col3=(" << m.columns[3][0] << "," << m.columns[3][1]
                          << "," << m.columns[3][2] << "," << m.columns[3][3] << ")" << std::endl;
                for (const math::v3& p : {math::v3{0, 0, 0}, math::v3{0, 0, 2}, math::v3{3, 0, 0}}) {
                    const math::v4 cl = m * math::v4{p.x, p.y, p.z, 1.0f};
                    PRIMAL_LOG_STREAM(Info, "Render") << "[VP] probe (" << p.x << "," << p.y << "," << p.z
                              << ") clip=(" << cl.x << "," << cl.y << "," << cl.z << "," << cl.w << ")" << std::endl;
                }
            }
        }
#endif

    }

    // T4.6.5 part 15.3: write shadow_cascades_[idx][c].set bindings per-frame.
    // Binding 0 = shadow_cascades_[idx][c].view (cascade-specific VP); 1 mirrors
    // global_ds_. 2026-11-27: Metal 不再走 slot-0 顶点别名（真机实测被
    // global_ds_ 的相机 VP 压过），与 Vulkan 同走描述符集；Metal 的
    // global_set_layout_ 只有 2 个绑定，无 binding-2 SSBO。
    for (int c = 0; c < 2; c++) {
        DescData params[] = {
            {0, DescriptorType::UniformBuffer, shadow_cascades_[idx][c].view},
            {1, DescriptorType::UniformBuffer, scene_cb_[idx]},
        };
        UpdateDesc(device_, shadow_cascades_[idx][c].set, params, 2);
        if ((device_->GetPlatform() == RHIPlatform::Vulkan || device_->GetPlatform() == RHIPlatform::D3D12) &&
            instances.buffer != handles::INVALID_RESOURCE) {
            DescData instParam = {2, DescriptorType::StorageBuffer, instances.buffer};
            UpdateDesc(device_, shadow_cascades_[idx][c].set, &instParam, 1);
        }
    }

    // Each cascade binds its own view uniform through set 0.
    if (device_->GetPlatform() != RHIPlatform::Dawn || multiLight) {
        RenderPassDesc rpDesc{};
        rpDesc.depthAttachment.texture = shadow_map_[0];
        rpDesc.depthAttachment.loadOp = LoadAction::Clear;
        rpDesc.depthAttachment.storeOp = StoreAction::Store;
        rpDesc.depthAttachment.clearValue = ClearValue{math::v4{1.0f, 0.f, 0.f, 1.f}};
        cmd->BeginRenderPass(rpDesc);

        cmd->BindGraphicsPipeline(shadow_pipeline_);
        cmd->SetViewport({{0, 0}, {2048.0f, 2048.0f}, 0, 1});
        cmd->SetScissor({{0, 0}, {2048, 2048}});
        // T4.6.5 part 15.3: Vulkan uses shadow_cascades_[idx][0].set (binding 0 pre-set to
        // shadow_cascades_[idx][0].view). Metal keeps global_ds_[idx] + BindVertexBuffers override.
        const DescriptorSetHandle globalSets[] = {
            shadow_cascades_[idx][0].set
        };
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, shadow_layout_, 0, 1, globalSets, 0, nullptr);

        // Metal-only: override vertex slot 0 with dedicated shadow VP CB for this cascade.
        if (device_->GetPlatform() == RHIPlatform::Metal) {
            u64 zeroOffset = 0;
            cmd->BindVertexBuffers(0, 1, &shadow_cascades_[idx][0].view, &zeroOffset);
        }

        RenderDynamicInstances(cmd, cached_shadow_vp_[0], idx, true);
        DrawPublishedStreams(cmd, true);

        cmd->EndRenderPass();
    }

    // Pass 2: Shadow cascade 1
    if (device_->GetPlatform() != RHIPlatform::Dawn) {
        RenderPassDesc rpDesc{};
        const bool arrayShadows = device_->GetPlatform() == RHIPlatform::Vulkan;
        rpDesc.depthAttachment.texture = arrayShadows ? shadow_map_[0] : shadow_map_[1];
        rpDesc.depthAttachment.arrayLayer = arrayShadows ? 1 : 0;
        rpDesc.depthAttachment.loadOp = LoadAction::Clear;
        rpDesc.depthAttachment.storeOp = StoreAction::Store;
        rpDesc.depthAttachment.clearValue = ClearValue{math::v4{1.0f, 0.f, 0.f, 1.f}};
        cmd->BeginRenderPass(rpDesc);

        cmd->BindGraphicsPipeline(shadow_pipeline_);
        cmd->SetViewport({{0, 0}, {2048.0f, 2048.0f}, 0, 1});
        cmd->SetScissor({{0, 0}, {2048, 2048}});
        const DescriptorSetHandle globalSets[] = {
            shadow_cascades_[idx][1].set
        };
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, shadow_layout_, 0, 1, globalSets, 0, nullptr);

        // Metal-only: override vertex slot 0 with dedicated shadow VP CB for this cascade.
        if (device_->GetPlatform() == RHIPlatform::Metal) {
            u64 zeroOffset = 0;
            cmd->BindVertexBuffers(0, 1, &shadow_cascades_[idx][1].view, &zeroOffset);
        }

        RenderDynamicInstances(cmd, cached_shadow_vp_[1], idx, true);
        DrawPublishedStreams(cmd, true);

        cmd->EndRenderPass();
    }

    // Pass 3: GBuffer
    {
        RenderPassDesc rpDesc{};
        rpDesc.colorAttachments.resize(4);
        rpDesc.colorAttachments[0].texture = gbuffer_albedo_[idx];
        rpDesc.colorAttachments[0].loadOp = LoadAction::Clear;
        rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
        rpDesc.colorAttachments[1].texture = gbuffer_normal_[idx];
        rpDesc.colorAttachments[1].loadOp = LoadAction::Clear;
        rpDesc.colorAttachments[1].storeOp = StoreAction::Store;
        rpDesc.colorAttachments[2].texture = gbuffer_orm_[idx];
        rpDesc.colorAttachments[2].loadOp = LoadAction::Clear;
        rpDesc.colorAttachments[2].storeOp = StoreAction::Store;
        rpDesc.colorAttachments[3].texture = gbuffer_velocity_[idx];
        rpDesc.colorAttachments[3].loadOp = LoadAction::Clear;
        rpDesc.colorAttachments[3].storeOp = StoreAction::Store;
        rpDesc.depthAttachment.texture = gbuffer_depth_[idx];
        rpDesc.depthAttachment.loadOp = LoadAction::Clear;
        rpDesc.depthAttachment.storeOp = StoreAction::Store;
        rpDesc.depthAttachment.clearValue = ClearValue{math::v4{1.0f, 0.f, 0.f, 1.f}};
        cmd->BeginRenderPass(rpDesc);

        // Pipeline is now bound per-technique inside RenderDynamicInstances
        cmd->SetViewport({{0, 0}, {(float)render_width_, (float)render_height_}, 0, 1});
        cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
        const DescriptorSetHandle globalSets[] = {global_ds_[idx]};
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 0, 1, globalSets, 0, nullptr);

        // Unified rendering: all meshes (static + PCG) through RenderDynamicInstances
        RenderDynamicInstances(cmd, MatrixIdentity(), idx, false);
        DrawPublishedStreams(cmd, false);

        cmd->EndRenderPass();
    }

    // Pass 3b: Streaming meshes (Phase 9.3b Task 12)
    // Draw GPU-resident StreamingMesh records (GlobalSDFMeshNode output) into
    // the GBuffer attachments. Must run AFTER Pass 3 (so attachments have a
    // valid depth buffer) and BEFORE Pass 4 (so deferred lighting illuminates
    // the streaming surface). Loads existing color+depth, no clear.
    RenderStreamingMeshes(cmd, idx);

    // T4.6.5 part 8 Path B: per-frame UBO fill for compute lighting dispatch.
    // GlobalShaderData (480B) + ForwardLightBuffer (25808B) mirror the engine
    // UBO layout that DeferredLighting.spv expects at bindings 9 and 10.
    if (device_->GetPlatform() == RHIPlatform::Vulkan) {
        math::m4x4 viewInv = Inverse(view_matrix);
        math::v3 cameraDir = math::xyz(math::column(viewInv, 2));

        if (auto* frameData = static_cast<rhi::GlobalShaderData*>(lighting_global_mapped_[idx])) {
            frameData->view = view_matrix;
            frameData->projection = proj_matrix;
            frameData->viewProjection = proj_matrix * view_matrix;
            frameData->previousViewProjection = proj_matrix * view_matrix;
            frameData->invProjection = Inverse(proj_matrix);
            frameData->invViewProjection = Inverse(frameData->viewProjection);
            frameData->cameraPositionAndViewWidth = {camera_position.x, camera_position.y, camera_position.z, static_cast<float>(render_width_)};
            frameData->cameraDirectionAndViewHeight = {cameraDir.x, cameraDir.y, cameraDir.z, static_cast<float>(render_height_)};
            frameData->numDirectionalLights = 0;
            frameData->numPunctualLights = 0;
            frameData->deltaTime = 0.016f;
            frameData->frameCount = 0.0f;
            // The shared Vulkan compute shader normally expects position and
            // view depth. This pass binds base color and inverse emission instead.
            constexpr u32 forwardGBuffer = 1u << 31;
            frameData->renderMode = forwardGBuffer | (ibl_ready_ ? 2u : 0u);
            frameData->enableIBL = ibl_ready_ ? 1u : 0u;
            frameData->enableDDGI = 0u;
            frameData->jitterOffset = math::v2{0.0f, 0.0f};
            frameData->debug_directLightBoost = 2.0f;
            frameData->debug_iblStrength = 0.2f;
            frameData->debug_ddgiIndirectWeight = 1.0f;
            frameData->debug_exposure = 1.8f;
        }

        if (auto* lightBuf = static_cast<rhi::ForwardLightBuffer*>(lighting_light_mapped_[idx])) {
            lightBuf->directionalLightCount = 0;
            lightBuf->punctualLightCount = 0;

            if (render_scene_) {
                for (const auto& rl : render_scene_->GetLights()) {
                    if (rl.type == LightType::Directional) {
                        if (lightBuf->directionalLightCount < 4) {
                            auto& dl = lightBuf->directionalLights[lightBuf->directionalLightCount++];
                            dl.viewProjections[0] = cached_shadow_vp_[0];
                            dl.viewProjections[1] = cached_shadow_vp_[1];
                            dl.viewProjections[2] = cached_shadow_vp_[0];
                            dl.viewProjections[3] = cached_shadow_vp_[1];
                            dl.splits = {30.0f, (std::numeric_limits<float>::max)(), 0.0f, 0.0f};
                            dl.directionAndIntensity = {rl.direction.x, rl.direction.y, rl.direction.z, rl.intensity};
                            dl.colorAndShadow = {rl.color.x, rl.color.y, rl.color.z, 1.0f};
                        }
                    } else if (rl.type == LightType::Point || rl.type == LightType::Spot) {
                        if (lightBuf->punctualLightCount < 128) {
                            auto& pl = lightBuf->lights[lightBuf->punctualLightCount++];
                            pl.position = rl.position;
                            pl.intensity = rl.intensity;
                            pl.direction = rl.direction;
                            pl.range = rl.range;
                            pl.color = rl.color;
                            pl.cosUmbra = rl.outerCone;
                            pl.cosPenumbra = rl.innerCone;
                            pl.attenuation = {1.0f, 0.0f, 0.0f};
                            pl.lightType = (rl.type == LightType::Point) ? 1 : 2;
                            pl.shadowIndex = -1;
                            pl.viewProjection = MatrixIdentity();
                        }
                    }
                }
            }

            // ForwardShaderData.numDirectionalLights / numPunctualLights are read
            // from the ForwardLightBuffer header (bindings 10), but GlobalShaderData
            // also has these counts — sync them for any shader that reads from GSD.
            if (auto* frameData = static_cast<rhi::GlobalShaderData*>(lighting_global_mapped_[idx])) {
                frameData->numDirectionalLights = lightBuf->directionalLightCount;
                frameData->numPunctualLights = lightBuf->punctualLightCount;
            }
        }
    }

    // Pass 4: Deferred Lighting
    if (multiLight) {
        const auto platform = device_->GetPlatform();
        const auto depth = platform == RHIPlatform::Dawn
            ? DescriptorType::SampledDepthImage : DescriptorType::SampledImage;
        if (platform == RHIPlatform::Vulkan || platform == RHIPlatform::D3D12) {
            for (auto target : {gbuffer_albedo_[idx], gbuffer_normal_[idx], gbuffer_orm_[idx]})
                TransitionForSampling(cmd, target, ResourceState::RenderTarget);
            for (auto target : {gbuffer_depth_[idx], shadow_map_[0]})
                TransitionForSampling(cmd, target, ResourceState::DepthStencil);
        }
        DescData inputs[] = {
            {0, DescriptorType::UniformBuffer, view_cb_[idx]},
            {1, DescriptorType::UniformBuffer, scene_cb_[idx]},
            {2, DescriptorType::SampledImage, gbuffer_albedo_[idx]},
            {3, DescriptorType::SampledImage, gbuffer_normal_[idx]},
            {4, DescriptorType::SampledImage, gbuffer_orm_[idx]},
            {5, depth, gbuffer_depth_[idx]}, {6, depth, shadow_map_[0]},
            {8, DescriptorType::SampledImage, diffuse_irradiance_ != handles::INVALID_RESOURCE
                ? diffuse_irradiance_ : (ibl_ready_ ? irradiance_map_ : black_cube_texture_)},
            {9, DescriptorType::SampledImage, ibl_ready_ ? prefiltered_map_ : black_cube_texture_},
            {10, DescriptorType::SampledImage, ibl_ready_ ? brdf_lut_ : white_texture_},
            {11, DescriptorType::Sampler, static_cast<ResourceHandle>(default_sampler_)},
            {12, DescriptorType::Sampler, static_cast<ResourceHandle>(brdf_sampler_)},
            {13, DescriptorType::UniformBuffer, light_cb_[idx]},
        };
        UpdateDesc(device_, multi_light_sets_[idx], inputs, std::size(inputs));
        RenderPassDesc pass{};
        pass.colorAttachments.resize(1);
        pass.colorAttachments[0].texture = lighting_output_[idx];
        pass.colorAttachments[0].loadOp = LoadAction::DontCare;
        pass.colorAttachments[0].storeOp = StoreAction::Store;
        cmd->BeginRenderPass(pass);
        cmd->BindGraphicsPipeline(multi_light_.pipeline);
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, multi_light_layout_, 0, 1, &multi_light_sets_[idx], 0, nullptr);
        cmd->SetViewport({{0, 0}, {float(render_width_), float(render_height_)}, 0, 1});
        cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
        cmd->Draw(3, 0, 1, 0);
        cmd->EndRenderPass();
    } else if (device_->GetPlatform() == RHIPlatform::Vulkan) {
        // T4.6.5 part 7 Path B: compute dispatch using existing .spv. Writes
        // HDR output via OpImageStore (no render pass, no Draw).
        // Bindings match Engine/Graphics/Vulkan/shaders/DeferredLighting.spv.
        //
        // T4.6.5 part 9: explicit layout transitions for lighting_output_.
        // StorageImage descriptor (binding 11) requires GENERAL layout — fresh
        // texture starts Unknown, and previous frame's Blit left it in
        // SHADER_READ_ONLY. After Dispatch, transition back to ShaderResource
        // so Pass 4b (Forward Transparency render pass) or Pass 5 (Blit
        // sample) can read it.
        for (auto tex : {gbuffer_albedo_[idx], gbuffer_normal_[idx], gbuffer_orm_[idx], gbuffer_velocity_[idx]})
            TransitionForSampling(cmd, tex, ResourceState::RenderTarget);
        TransitionForSampling(cmd, shadow_map_[0], ResourceState::DepthStencil);

        ResourceBarrier toUA{};
        toUA.resource = lighting_output_[idx];
        toUA.beforeState = ResourceState::ShaderResource;
        toUA.afterState = ResourceState::UnorderedAccess;
        toUA.subresource = 0xFFFFFFFF;
        toUA.queueFamily = 0xFFFFFFFF;
        cmd->InsertBarrier(&toUA, 1);

        DescData params[] = {
            {0,  DescriptorType::SampledImage,   gbuffer_albedo_[idx]},
            {1,  DescriptorType::SampledImage,   gbuffer_normal_[idx]},
            {2,  DescriptorType::SampledImage,   gbuffer_orm_[idx]},
            {3,  DescriptorType::SampledImage,   gbuffer_velocity_[idx]},
            {4,  DescriptorType::SampledImage,   shadow_map_[0]},
            {5,  DescriptorType::SampledImage,   ibl_ready_ ? irradiance_map_ : black_cube_texture_},
            {6,  DescriptorType::SampledImage,   ibl_ready_ ? prefiltered_map_ : black_cube_texture_},
            {7,  DescriptorType::SampledImage,   ibl_ready_ ? brdf_lut_ : white_texture_},
            {8,  DescriptorType::Sampler,        static_cast<ResourceHandle>(default_sampler_)},
            {9,  DescriptorType::UniformBuffer,  lighting_global_ubos_[idx]},
            {10, DescriptorType::UniformBuffer,  lighting_light_ubos_[idx]},
            {11, DescriptorType::StorageImage,   lighting_output_[idx]},
        };
        UpdateDesc(device_, lighting_compute_ds_[idx], params, 12);

        cmd->BindComputePipeline(lighting_pipeline_);
        const DescriptorSetHandle sets[] = {lighting_compute_ds_[idx]};
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, lighting_compute_layout_, 0, 1, sets, 0, nullptr);
        cmd->Dispatch((render_width_ + 7) / 8, (render_height_ + 7) / 8, 1);

        ResourceBarrier toSR{};
        toSR.resource = lighting_output_[idx];
        toSR.beforeState = ResourceState::UnorderedAccess;
        toSR.afterState = ResourceState::ShaderResource;
        toSR.subresource = 0xFFFFFFFF;
        toSR.queueFamily = 0xFFFFFFFF;
        cmd->InsertBarrier(&toSR, 1);
    } else {
        const auto depthType = device_->GetPlatform() == RHIPlatform::Dawn
            ? DescriptorType::SampledDepthImage : DescriptorType::SampledImage;
        DescData params[] = {
            {0, DescriptorType::UniformBuffer, view_cb_[idx]},
            {1, DescriptorType::UniformBuffer, scene_cb_[idx]},
            {2, DescriptorType::SampledImage, gbuffer_albedo_[idx]},
            {3, DescriptorType::SampledImage, gbuffer_normal_[idx]},
            {4, DescriptorType::SampledImage, gbuffer_orm_[idx]},
            {5, depthType,                    gbuffer_depth_[idx]},
            {6, depthType, shadow_map_[0]},
            {7, depthType, shadow_map_[1]},
            {8, DescriptorType::SampledImage, ibl_ready_ ? irradiance_map_ : black_cube_texture_},
            {9, DescriptorType::SampledImage, ibl_ready_ ? prefiltered_map_ : black_cube_texture_},
            {10, DescriptorType::SampledImage, ibl_ready_ ? brdf_lut_ : white_texture_},
            {11, DescriptorType::Sampler, static_cast<ResourceHandle>(default_sampler_)},
            {12, DescriptorType::Sampler, static_cast<ResourceHandle>(brdf_sampler_)},
            {13, DescriptorType::StorageBuffer, light_cb_[idx]},
            // iOS 真机（2026-11-27）：fragmentLighting_v3 声明 shadowMoments0/1
            // 于 texture 13/14——缺失绑定时校验断言终止进程（模拟器 GPU 捕获
            // 实测）。VSM 路径未启用时不采样，占位白图即可。
            {13, DescriptorType::SampledImage, white_texture_},
            {14, DescriptorType::SampledImage, white_texture_},
        };
        UpdateDesc(device_, lighting_ds_[idx], params, device_->GetPlatform() == RHIPlatform::Metal ? 16 : (device_->GetPlatform() == RHIPlatform::Dawn ? 13 : 14));

        RenderPassDesc rpDesc{};
        rpDesc.colorAttachments.resize(1);
        rpDesc.colorAttachments[0].texture = lighting_output_[idx];
        rpDesc.colorAttachments[0].loadOp = LoadAction::Clear;
        rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
        rpDesc.colorAttachments[0].clearValue = ClearValue{math::v4{0.0f, 0.0f, 1.0f, 1.0f}};
        cmd->BeginRenderPass(rpDesc);

        cmd->BindGraphicsPipeline(lighting_pipeline_);
        cmd->SetViewport({{0, 0}, {(float)render_width_, (float)render_height_}, 0, 1});
        cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
        const DescriptorSetHandle sets[] = {lighting_ds_[idx]};
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, lighting_layout_, 0, 1, sets, 0, nullptr);
        cmd->Draw(3, 0, 1, 0);
        cmd->EndRenderPass();
    }

    // Pass 4a: Skybox — fills background pixels (depth == 1) with the HDR
    // environment cube. Runs after deferred lighting (which clears the sky to
    // black) and before forward transparency. Sky fragments sit exactly on
    // the far plane, so the pipeline's LessEqual test passes only where no
    // geometry was drawn; depth write is disabled.
    if (skybox_enabled_ && env_cube_ != handles::INVALID_RESOURCE && skybox_pipeline_ != handles::INVALID_PIPELINE) {
        DescData skyParams[] = {
            {0, DescriptorType::UniformBuffer, view_cb_[idx]},
            {1, DescriptorType::UniformBuffer, scene_cb_[idx]},
            {2, DescriptorType::SampledImage, env_cube_},
            {3, DescriptorType::Sampler, static_cast<ResourceHandle>(default_sampler_)},
        };
        UpdateDesc(device_, skybox_ds_[idx], skyParams, 4);

        RenderPassDesc rpDesc{};
        rpDesc.colorAttachments.resize(1);
        rpDesc.colorAttachments[0].texture = lighting_output_[idx];
        rpDesc.colorAttachments[0].loadOp = LoadAction::Load;
        rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
        rpDesc.depthAttachment.texture = gbuffer_depth_[idx];
        rpDesc.depthAttachment.loadOp = LoadAction::Load;
        rpDesc.depthAttachment.storeOp = screenSpaceGI ? StoreAction::Store : StoreAction::DontCare;
        cmd->BeginRenderPass(rpDesc);

        cmd->BindGraphicsPipeline(skybox_pipeline_);
        cmd->SetViewport({{0, 0}, {(float)render_width_, (float)render_height_}, 0, 1});
        cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
        const DescriptorSetHandle skySets[] = {skybox_ds_[idx]};
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, skybox_layout_, 0, 1, skySets, 0, nullptr);
        cmd->Draw(36, 0, 1, 0); // cube vertices generated from vertexID
        cmd->EndRenderPass();
    }

    // Pass 4b: Forward Transparency (Water/Transparent over deferred lighting)
    {
        // Check if any Water/Transparent instances exist
        bool has_forward = ocean_mesh_ && ocean_mesh_->IsInitialized() &&
                           ocean_mesh_->HasPublishedFrame(idx) && ocean_mesh_->IndexCount() > 0;
        has_forward = has_forward || (liquid_mesh_ && liquid_mesh_->IsInitialized() &&
                                        liquid_mesh_->HasPublishedFrame(idx));
        if (render_scene_) {
            for (auto& proxy : render_scene_->GetProxies()) {
                u32 t = static_cast<u32>(proxy.technique);
                if (t == 3 || t == 4) { has_forward = true; break; }
            }
        }
        if (has_forward) {
            RenderPassDesc rpDesc{};
            rpDesc.colorAttachments.resize(1);
            rpDesc.colorAttachments[0].texture = lighting_output_[idx];
            rpDesc.colorAttachments[0].loadOp = LoadAction::Load;
            rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
            rpDesc.depthAttachment.texture = gbuffer_depth_[idx];
            rpDesc.depthAttachment.loadOp = LoadAction::Load;
            rpDesc.depthAttachment.storeOp = screenSpaceGI ? StoreAction::Store : StoreAction::DontCare;
            cmd->BeginRenderPass(rpDesc);

            cmd->SetViewport({{0, 0}, {(float)render_width_, (float)render_height_}, 0, 1});
            cmd->SetScissor({{0, 0}, {render_width_, render_height_}});
            const DescriptorSetHandle globalSets[] = {global_ds_[idx]};
            cmd->BindDescriptorSets(PipelineBindPoint::Graphics, gbuffer_layout_, 0, 1, globalSets, 0, nullptr);

            // Ocean runs before other transparent proxies so its depth-tested
            // alpha composite establishes the water surface behind glass.
            RenderOceanMesh(cmd, idx);
            RenderLiquidMesh(cmd, idx);
            RenderDynamicInstances(cmd, MatrixIdentity(), idx, false, true);

            cmd->EndRenderPass();
        }
    }

    // Pass 4c: Particles (T4.6.5 part 38). Blend additive particles over the
    // deferred-lit scene before Blit. ParticlePass internally gates on
    // active_count==0 (ParticlePass.cpp:336), so zero-particle frames are no-op.
#ifndef DISABLE_PARTICLE_SYSTEM
    if (device_->GetPlatform() != RHIPlatform::Dawn) RenderParticlePass(cmd, idx, view_matrix, proj_matrix);
#endif

    // Geometry lines share the internal depth attachment. Draw them before
    // resampling when the presentation has a different size.
    if (output_size.x == 0 || output_size.y == 0) output_size = {render_width_, render_height_};
    const bool resampling = output_size.x != render_width_ || output_size.y != render_height_;
    auto drawLines = [&](ResourceHandle line_target, DataFormat line_format) {
        frame_local_debug_lines_.clear();
        debug_draw::drain_into(frame_local_debug_lines_);

        const bool has_debug_lines = !frame_local_debug_lines_.empty();
        if (!geometry_entity_ids_.empty() || has_debug_lines) {
            line_renderer_.BeginFrame();
            for (auto eid : geometry_entity_ids_) {
                auto geom = geometry::component::get(game_entity::entity_id{eid});
                if (!geom.is_valid()) continue;
                const auto& pts = geom.tessellate();
                if (pts.size() < 2) continue;
                line_renderer_.AddLines(pts.data(), static_cast<u32>(pts.size()), 0x33FF66u);
            }
            if (has_debug_lines) {
                for (const auto& l : frame_local_debug_lines_) {
                    line_renderer_.AddLine(l.a, l.b, l.rgb);
                }
            }

            RenderPassDesc rpDesc{};
            rpDesc.colorAttachments.resize(1);
            rpDesc.colorAttachments[0].texture = line_target;
            rpDesc.colorAttachments[0].loadOp = LoadAction::Load;
            rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
            rpDesc.depthAttachment.texture = gbuffer_depth_[idx];
            rpDesc.depthAttachment.loadOp = LoadAction::Load;
            rpDesc.depthAttachment.storeOp = StoreAction::DontCare;
            cmd->BeginRenderPass(rpDesc);

            cmd->SetViewport({{0, 0}, {(float)render_width_, (float)render_height_}, 0, 1});
            cmd->SetScissor({{0, 0}, {render_width_, render_height_}});

            math::m4x4 viewProj = proj_matrix * view_matrix;
            line_renderer_.Render(cmd, viewProj, line_format);

            cmd->EndRenderPass();
        }    };
    if (resampling && !strict_draw_recorded) drawLines(lighting_output_[idx], DataFormat::RGBA16_Float);

    // Pass 5: Blit to backbuffer
    {
        if (device_->GetPlatform() == RHIPlatform::Vulkan || device_->GetPlatform() == RHIPlatform::D3D12)
            TransitionForSampling(cmd, lighting_output_[idx], ResourceState::RenderTarget);
        DescData params[] = {
            {0, DescriptorType::SampledImage, lighting_output_[idx]},
            {1, DescriptorType::Sampler, static_cast<ResourceHandle>(default_sampler_)},
            {2, DescriptorType::SampledImage, gbuffer_albedo_[idx]},
            {3, DescriptorType::SampledImage, gbuffer_normal_[idx]},
            {4, DescriptorType::SampledImage, gbuffer_depth_[idx]},
            {5, DescriptorType::SampledImage, gbuffer_orm_[idx]},
            {6, DescriptorType::UniformBuffer, view_cb_[idx]},
        };
        UpdateDesc(device_, blit_ds_[idx], params, screenSpaceGI ? 7 : 2);

        RenderPassDesc rpDesc{};
        rpDesc.colorAttachments.resize(1);
        rpDesc.colorAttachments[0].texture = backbuffer;
        rpDesc.colorAttachments[0].loadOp = LoadAction::Clear;
        rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
        rpDesc.colorAttachments[0].clearValue = ClearValue{math::v4{1.0f, 0.0f, 0.0f, 1.0f}};
        cmd->BeginRenderPass(rpDesc);

        const auto terminal_pipeline = active_preset_ == BuiltinScenePipeline::Forward
            ? blit_pipeline_ : presets_[static_cast<unsigned>(active_preset_)].pipeline;
        if (terminal_pipeline == handles::INVALID_PIPELINE ||
            (strict_draw_recorded && (lighting_output_[idx] == handles::INVALID_RESOURCE ||
                                      blit_ds_[idx] == handles::INVALID_DESCRIPTOR_SET))) {
            cmd->EndRenderPass();
            return;
        }
        cmd->BindGraphicsPipeline(terminal_pipeline);
        cmd->SetViewport({{0, 0}, {float(output_size.x), float(output_size.y)}, 0, 1});
        cmd->SetScissor({{0, 0}, output_size});
        const DescriptorSetHandle sets[] = {blit_ds_[idx]};
        cmd->BindDescriptorSets(PipelineBindPoint::Graphics, blit_layout_, 0, 1, sets, 0, nullptr);
        cmd->Draw(3, 0, 1, 0);
        if (strict_draw_recorded) *strict_draw_recorded = true;
        cmd->EndRenderPass();
    }

    if (!resampling && !strict_draw_recorded) drawLines(backbuffer, backbuffer_format);
}

// T4.6.5 part 38: ParticlePass runtime wiring. Blends additive particles over
// the deferred-lit scene (lighting_output_[idx]) before Pass 5 Blit. Caller
// gates by check that ParticleSystem has emitted at least one particle this
// frame; ParticlePass::execute additionally early-returns on active_count==0.
// ParticlePass does NOT begin its own render pass — caller wraps it.
#ifndef DISABLE_PARTICLE_SYSTEM
void ForwardSceneRenderer::RenderParticlePass(rhi::RHICommandBuffer* cmd, u32 frame_index,
                                              const math::m4x4& view_matrix,
                                              const math::m4x4& proj_matrix) {
    if (!initialized_) return;
    u32 idx = frame_index % 3;

    RenderPassDesc rpDesc{};
    rpDesc.colorAttachments.resize(1);
    rpDesc.colorAttachments[0].texture = lighting_output_[idx];
    rpDesc.colorAttachments[0].loadOp  = LoadAction::Load;
    rpDesc.colorAttachments[0].storeOp = StoreAction::Store;
    rpDesc.depthAttachment.texture  = gbuffer_depth_[idx];
    rpDesc.depthAttachment.loadOp   = LoadAction::Load;
    rpDesc.depthAttachment.storeOp  = active_preset_ == BuiltinScenePipeline::DynamicGI ? StoreAction::Store : StoreAction::DontCare;
    cmd->BeginRenderPass(rpDesc);
    cmd->SetViewport({{0, 0}, {(float)render_width_, (float)render_height_}, 0, 1});
    cmd->SetScissor ({{0, 0}, {render_width_, render_height_}});

#ifndef DISABLE_PARTICLE_FX
    // PFX 渲染兼容桥：喂入按混合模式分桶的 PFX 粒子缓冲（§7-N2 前置）
    u32 pfx_total = 0;
    u32 pfx_blend_counts[4] = { 0, 0, 0, 0 };
    const auto* pfx_data = prism::pfx::packed_frame_pool(idx, &pfx_total, pfx_blend_counts);
    // packed_frame_pool groups contiguous sprites by blend mode. Trim only the
    // rendered prefix, keeping every emitter, simulation row and event intact.
    last_omitted_sprites_ = pfx_total > sprite_draw_limit_ ? pfx_total - sprite_draw_limit_ : 0u;
    if (last_omitted_sprites_) {
        pfx_total = sprite_draw_limit_;
        u32 remaining = pfx_total;
        for (auto& count : pfx_blend_counts) {
            count = std::min(count, remaining);
            remaining -= count;
        }
    }
    particle_pass_.set_pfx_data(pfx_data, pfx_total, pfx_blend_counts);

    // mesh 渲染器：renderer_type=mesh 的发射器 → 48B 实例（几何源 = instance 声明
    // 或内置立方体）。同发射器实例同槽且连续，pass 侧扫描分组绘制。
    {
        using prism::pfx::render::mesh_instance_data;
        using RendererType = prism::pfx::emitter_program;
        static thread_local mesh_instance_data mesh_buf[ParticleFXMeshPass::max_instances()];
        static thread_local u32 mesh_slots[ParticleFXMeshPass::max_instances()];
        u32 mesh_count = 0;
        prism::pfx::for_each_emitter([&](prism::pfx::pfx_emitter& em) {
            if (mesh_count >= ParticleFXMeshPass::max_instances()) return;
            if (em.editor_preview()) return;   // 编辑器私有预览不进世界场景
            if (!em.has_program() ||
                em.program().renderer_type != RendererType::renderer_mesh) return;

            // instance 声明的几何源 → 槽号（懒加载注册；失败回退立方体并缓存）。
            // "builtin:cube" / "builtin:sphere" 为内置程序化几何伪路径。
            u32 slot = 0;
            const std::string& mesh_path = em.program().instance_mesh_path;
            if (!mesh_path.empty() && mesh_path != "builtin:cube") {
                if (mesh_path == "builtin:sphere") {
                    slot = ParticleFXMeshPass::builtin_sphere_slot();
                } else if (auto it = pfx_instance_geometry_slots_.find(mesh_path);
                           it != pfx_instance_geometry_slots_.end()) {
                    slot = it->second;
                } else {
                    prism::pfx::render::instance_geometry geom;
                    std::string geom_err;
                    if (prism::pfx::render::load_instance_geometry(mesh_path.c_str(), geom,
                                                                    geom_err)) {
                        slot = particle_fx_mesh_pass_.register_geometry(
                            geom.positions.data(), geom.normals.data(),
                            (u32)geom.positions.size(), geom.indices.data(), geom.index_count);
                        if (slot == u32_invalid_id) slot = 0;   // 槽满等 → 立方体回退
                    } else {
                        PRIMAL_LOG_STREAM(Warn, "ParticleFX")
                            << "instance mesh '" << mesh_path << "' load failed (" << geom_err
                            << "), using cube fallback" << std::endl;
                        slot = 0;
                    }
                    pfx_instance_geometry_slots_.emplace(mesh_path, slot);
                }
            }

            const u32 base = mesh_count;
            mesh_count += prism::pfx::render::pack_mesh_instances(
                em.store(), mesh_buf + mesh_count,
                ParticleFXMeshPass::max_instances() - mesh_count);
            for (u32 i = base; i < mesh_count; ++i) mesh_slots[i] = slot;
        });
        particle_fx_mesh_pass_.stage_instances(mesh_buf, mesh_slots, mesh_count, idx);
    }
#endif

    particle_pass_.execute(cmd, frame_index, view_matrix, proj_matrix);

#ifndef DISABLE_PARTICLE_FX
    particle_fx_mesh_pass_.execute(cmd, idx, view_matrix, proj_matrix);
#endif

#ifndef DISABLE_PARTICLE_FX
    // §7-N6 light 渲染器：亮粒子 → 加色 HDR billboard 灯（同一 lighting 输出）
    {
        constexpr u32 kMaxLights = prism::graphics::ParticleFXLightPass::max_lights();
        float staged[kMaxLights * 8] = {};
        u32 n = 0;
        prism::pfx::for_each_emitter([&](prism::pfx::pfx_emitter& em) {
            if (em.editor_preview()) return;   // 编辑器私有预览不进世界场景
            auto& store = em.store();
            const u32 capacity = store.capacity();
            if (store.alive_count() == 0 || n >= kMaxLights) return;
            const math::v4* pos = store.v4_channel(prism::pfx::attr::position);
            const math::v4* col = store.v4_channel(prism::pfx::attr::color);
            if (!pos || !col) return;
            for (u32 row = 0; row < capacity && n < kMaxLights; ++row) {
                if (!store.is_row_alive(row)) continue;
                float* l = staged + n * 8;
                l[0] = pos[row].x; l[1] = pos[row].y; l[2] = pos[row].z;
                l[3] = col[row].w;                       // intensity = alpha（淡出即灯弱）
                l[4] = col[row].x; l[5] = col[row].y; l[6] = col[row].z; l[7] = 0.f;
                ++n;
            }
        });
        particle_fx_light_pass_.stage_lights(staged, n, idx);
        particle_fx_light_pass_.execute(cmd, idx, view_matrix, proj_matrix);
    }
#endif

    cmd->EndRenderPass();
}
#endif // DISABLE_PARTICLE_SYSTEM

} // namespace prism::graphics
