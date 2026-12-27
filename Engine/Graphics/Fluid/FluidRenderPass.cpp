#include "Fluid/SmokeOptics.h"
#include "FluidRenderPass.h"

#include "Graphics/RenderGraph/RenderGraph.h"
#include "Graphics/RenderGraph/RenderGraphBuilder.h"
#include "Graphics/RenderGraph/RenderGraphPass.h"
#include "Graphics/RenderGraph/RenderGraphResource.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/Utils/ShaderRegistry.h"
#include "Engine/Common/CoreLogStream.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <string>
#include <array>
#include <bit>
#include <vector>

namespace prism::graphics::fluid {
using namespace rhi;
using namespace rendergraph;

namespace {

struct GpuParticle { float x, y, z, radius; };
static_assert(sizeof(GpuParticle) == 16);
struct GpuTileRange { u32 offset, count; };
static_assert(sizeof(GpuTileRange) == 8);
constexpr u32 kTileSize = 16;
constexpr u32 kMaxTileReferences = 262144;
constexpr u64 kMaxVolumeCells = 2ull * 1024 * 1024;

std::uint16_t float_to_half(float value) {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16) & 0x8000u;
    const int exponent = int((bits >> 23) & 0xffu) - 127 + 15;
    const std::uint32_t mantissa = bits & 0x7fffffu;
    if (exponent <= 0) {
        if (exponent < -10) return static_cast<std::uint16_t>(sign);
        const std::uint32_t shifted = (mantissa | 0x800000u) >> (1 - exponent);
        return static_cast<std::uint16_t>(sign | ((shifted + 0x1000u) >> 13));
    }
    if (exponent >= 31) return static_cast<std::uint16_t>(sign | 0x7c00u);
    return static_cast<std::uint16_t>(sign | ((std::uint32_t(exponent) << 10) +
        ((mantissa + 0x1000u) >> 13)));
}

struct FluidPassData {
    RGResourceHandle output;
};

std::vector<u8> load_shader(RHIPlatform platform) {
    std::string path;
    std::string entry;
    if (platform == RHIPlatform::Metal) {
        path = utils::ShaderRegistry::ResolveShaderPath(
            "Engine/Graphics/Metal/shaders/Fluid/FluidComposite.metal");
        entry = "fluid_composite";
    } else if (platform == RHIPlatform::Dawn) {
        path = utils::ShaderRegistry::ResolveShaderPath(
            "Engine/Graphics/Dawn/shaders/Fluid/FluidComposite.wgsl");
        entry = "main";
    } else {
        const std::string spirv = "Engine/Graphics/Vulkan/Shaders/Fluid/FluidComposite.comp.spv";
        path = utils::ShaderRegistry::ResolveShaderPath(platform, spirv);
        entry = "main";
    }

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[FluidRenderPass] shader unavailable: " << path << std::endl;
        return {};
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) return {};
    file.seekg(0);
    std::vector<u8> bytes(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(bytes.data()), size)) return {};
    if (platform == RHIPlatform::Metal || platform == RHIPlatform::Dawn)
        bytes.push_back(0);
    return bytes;
}

void update_descriptors(RHIDeviceBase* device, DescriptorSetHandle set,
                        ResourceHandle params, ResourceHandle particles,
                        ResourceHandle tileRanges, ResourceHandle tileParticles,
                        ResourceHandle extinctions,
                        ResourceHandle sceneColor, ResourceHandle sceneDepth,
                        ResourceHandle output, ResourceHandle volume, ResourceHandle material,
                        SamplerHandle volumeSampler, u32 particleCount, u32 tileCount,
                        u32 tileReferenceCount) {
    DescriptorBufferInfo uniformInfo{params, 0, sizeof(FluidParams)};
    DescriptorBufferInfo particleInfo{particles, 0, u64(sizeof(GpuParticle)) * std::max(1u, particleCount)};
    DescriptorBufferInfo tileRangeInfo{tileRanges, 0, u64(sizeof(GpuTileRange)) * tileCount};
    DescriptorBufferInfo tileParticleInfo{tileParticles, 0, std::max<u64>(sizeof(u32), u64(sizeof(u32)) * tileReferenceCount)};
    DescriptorBufferInfo extinctionInfo{extinctions, 0, u64(sizeof(float)) * std::max(1u, particleCount)};
    DescriptorImageInfo sceneColorInfo{handles::INVALID_SAMPLER, sceneColor, ResourceState::ShaderResource};
    DescriptorImageInfo sceneDepthInfo{handles::INVALID_SAMPLER, sceneDepth, ResourceState::ShaderResource};
    DescriptorImageInfo outputInfo{handles::INVALID_SAMPLER, output, ResourceState::UnorderedAccess};
    DescriptorImageInfo volumeInfo{handles::INVALID_SAMPLER, volume, ResourceState::ShaderResource};
    WriteDescriptorSet writes[] = {
        {set, 0, 0, 1, DescriptorType::UniformBuffer, nullptr, &uniformInfo},
        {set, 1, 0, 1, DescriptorType::StorageBuffer, nullptr, &particleInfo},
        {set, 2, 0, 1, DescriptorType::SampledImage, &sceneColorInfo, nullptr},
        {set, 3, 0, 1, DescriptorType::SampledImage, &sceneDepthInfo, nullptr},
        {set, 4, 0, 1, DescriptorType::StorageImage, &outputInfo, nullptr},
        {set, 5, 0, 1, DescriptorType::StorageBuffer, nullptr, &tileRangeInfo},
        {set, 6, 0, 1, DescriptorType::StorageBuffer, nullptr, &tileParticleInfo},
        {set, 7, 0, 1, DescriptorType::StorageBuffer, nullptr, &extinctionInfo},
        {set, 8, 0, 1, DescriptorType::SampledImage, &volumeInfo, nullptr},
        {set, 9, 0, 1, DescriptorType::Sampler, nullptr, nullptr},
        {set, 10, 0, 1, DescriptorType::SampledImage, nullptr, nullptr},
    };
    if (device->GetPlatform() == RHIPlatform::Dawn) writes[3].descriptorType = DescriptorType::SampledDepthImage;
    DescriptorImageInfo samplerInfo{volumeSampler, handles::INVALID_RESOURCE, ResourceState::Unknown};
    writes[9].imageInfo = &samplerInfo;
    DescriptorImageInfo materialInfo{handles::INVALID_SAMPLER, material, ResourceState::ShaderResource};
    writes[10].imageInfo = &materialInfo;
    device->UpdateDescriptorSets(11, writes);
}

bool build_tile_lists(const FluidInputs& inputs, const FluidConfig& config,
                      const std::vector<FluidParticle>& particles,
                      std::vector<GpuTileRange>& ranges, std::vector<u32>& indices) {
    const u32 tilesX = (inputs.width + kTileSize - 1) / kTileSize;
    const u32 tilesY = (inputs.height + kTileSize - 1) / kTileSize;
    ranges.assign(size_t(tilesX) * tilesY, {});
    std::vector<std::vector<u32>> bins(ranges.size());
    const math::m4x4 vp = inputs.proj_matrix * inputs.view_matrix;
    math::v4 c[4];
    for (int i = 0; i < 4; ++i) {
        c[i] = math::column(vp, i);
        if (!std::isfinite(c[i].x) || !std::isfinite(c[i].y) ||
            !std::isfinite(c[i].z) || !std::isfinite(c[i].w)) return false;
    }
    const float rowNorm[4] = {
        std::sqrt(c[0].x*c[0].x + c[1].x*c[1].x + c[2].x*c[2].x),
        std::sqrt(c[0].y*c[0].y + c[1].y*c[1].y + c[2].y*c[2].y),
        std::sqrt(c[0].z*c[0].z + c[1].z*c[1].z + c[2].z*c[2].z),
        std::sqrt(c[0].w*c[0].w + c[1].w*c[1].w + c[2].w*c[2].w)};
    u64 referenceCount = 0;
    for (u32 i = 0; i < particles.size(); ++i) {
        const auto& p = particles[i];
        const float radius = p.radius > 0.0f ? p.radius : config.particle_radius;
        const math::v4 world{p.position.x, p.position.y, p.position.z, 1.0f};
        const math::v4 clip = c[0] * world.x + c[1] * world.y + c[2] * world.z + c[3];
        const float absW = std::abs(clip.w);
        const float minW = absW - radius * rowNorm[3];
        float minNdcX = -1.0f, maxNdcX = 1.0f, minNdcY = -1.0f, maxNdcY = 1.0f;
        if (minW > 1.0e-5f) {
            const float centerX = clip.x / clip.w;
            const float centerY = clip.y / clip.w;
            const float extentX = radius * (rowNorm[0] * absW + std::abs(clip.x) * rowNorm[3]) /
                                  (absW * minW);
            const float extentY = radius * (rowNorm[1] * absW + std::abs(clip.y) * rowNorm[3]) /
                                  (absW * minW);
            minNdcX = centerX - extentX; maxNdcX = centerX + extentX;
            minNdcY = centerY - extentY; maxNdcY = centerY + extentY;
        }
        if (maxNdcX < -1.0f || minNdcX > 1.0f || maxNdcY < -1.0f || minNdcY > 1.0f) continue;
        const int x0 = std::clamp(int(std::floor((std::max(-1.0f, minNdcX) * 0.5f + 0.5f) * inputs.width / kTileSize)), 0, int(tilesX)-1);
        const int x1 = std::clamp(int(std::floor((std::min( 1.0f, maxNdcX) * 0.5f + 0.5f) * inputs.width / kTileSize)), 0, int(tilesX)-1);
        const int y0 = std::clamp(int(std::floor((1.0f - (std::min( 1.0f, maxNdcY) * 0.5f + 0.5f)) * inputs.height / kTileSize)), 0, int(tilesY)-1);
        const int y1 = std::clamp(int(std::floor((1.0f - (std::max(-1.0f, minNdcY) * 0.5f + 0.5f)) * inputs.height / kTileSize)), 0, int(tilesY)-1);
        for (int y = y0; y <= y1; ++y) for (int x = x0; x <= x1; ++x) {
            if (++referenceCount > kMaxTileReferences) return false;
            bins[size_t(y) * tilesX + x].push_back(i);
        }
    }
    indices.clear();
    indices.reserve(static_cast<size_t>(referenceCount));
    for (size_t tile = 0; tile < bins.size(); ++tile) {
        ranges[tile] = {static_cast<u32>(indices.size()), static_cast<u32>(bins[tile].size())};
        indices.insert(indices.end(), bins[tile].begin(), bins[tile].end());
    }
    return true;
}

} // namespace

FluidRenderPass::~FluidRenderPass() { Shutdown(); }

bool FluidRenderPass::Initialize(RHIDeviceBase* device, u32 renderWidth, u32 renderHeight,
                                 const FluidConfig& config) {
    if (initialized_) return device_ == device && render_width_ == renderWidth && render_height_ == renderHeight;
    if (!device || renderWidth == 0 || renderHeight == 0 || config.maximum_particle_count == 0 ||
        config.maximum_particle_count > kMaxParticles || !std::isfinite(config.particle_radius) ||
        config.particle_radius <= 0.0f || !std::isfinite(config.absorption) || config.absorption < 0.0f ||
        !std::isfinite(config.ior) || config.ior < 1.0f || !std::isfinite(config.splat_scale) ||
        config.splat_scale <= 0.0f || !std::isfinite(config.smooth_sigma_depth) ||
        config.smooth_sigma_depth <= 0.0f || config.smooth_iterations > 16) return false;
    device_ = device;
    render_width_ = renderWidth;
    render_height_ = renderHeight;
    config_ = config;
    if (!CreateResources() || !CreatePipeline()) {
        DestroyResources();
        device_ = nullptr;
        return false;
    }
    initialized_ = true;
    return true;
}

bool FluidRenderPass::SetParticles(const std::vector<FluidParticle>& particles) {
    if (volume_enabled_ && !particles.empty()) return false;
    if (particles.size() > config_.maximum_particle_count) return false;
    for (const FluidParticle& particle : particles) {
        if (!std::isfinite(particle.position.x) || !std::isfinite(particle.position.y) ||
            !std::isfinite(particle.position.z) || !std::isfinite(particle.radius) || particle.radius < 0.0f ||
            !std::isfinite(particle.extinction_per_meter) || particle.extinction_per_meter < 0.0f)
            return false;
    }
    particles_ = particles;
    return true;
}

bool FluidRenderPass::SetVolumeGrid(const FluidVolumeGrid& volume, u32 frame_index) {
    const auto [width, height, depth] = volume.dimensions;
    if (!initialized_ || width < 2 || height < 2 || depth < 2 ||
        u64(width) * height > kMaxVolumeCells / depth) return false;
    const u64 cellCount = u64(width) * height * depth;
    if (volume.cells.size() != cellCount ||
        (!volume.materialOffsetMeters.empty() && volume.materialOffsetMeters.size() != cellCount) ||
        !std::isfinite(volume.originMeters.x) || !std::isfinite(volume.originMeters.y) ||
        !std::isfinite(volume.originMeters.z) || !std::isfinite(volume.extentMeters.x) ||
        !std::isfinite(volume.extentMeters.y) || !std::isfinite(volume.extentMeters.z) ||
        volume.extentMeters.x <= 0.0f || volume.extentMeters.y <= 0.0f ||
        volume.extentMeters.z <= 0.0f ||
        !std::isfinite(volume.extinctionSquareMetersPerKg) ||
        volume.extinctionSquareMetersPerKg < 0.0f ||
        !std::isfinite(volume.heatEmissionScale) || volume.heatEmissionScale < 0.0f ||
        !particles_.empty()) return false;
    for (const auto& cell : volume.cells)
        if (!std::isfinite(cell.densityKgPerM3) || cell.densityKgPerM3 < 0.0f || cell.densityKgPerM3 > 65504.0f ||
            !std::isfinite(cell.temperatureKelvin) || cell.temperatureKelvin < 0.0f || cell.temperatureKelvin > 65504.0f)
            return false;
    for (size_t index = 0; index < volume.materialOffsetMeters.size(); ++index) {
        const float density = volume.cells[index].densityKgPerM3;
        const auto& offset = volume.materialOffsetMeters[index];
        for (float component : offset) {
            const float weighted = component * density;
            if (!std::isfinite(component) || !std::isfinite(weighted) || std::abs(weighted) > 65504.0f)
                return false;
        }
    }

    const u32 slot = frame_index % kFrameSlots;
    const bool dimensionsChanged = volume_dimensions_ != volume.dimensions;
    const bool hasMaterial = !volume.materialOffsetMeters.empty();
    const bool allocateMaterial = hasMaterial &&
        (dimensionsChanged || material_textures_[0] == handles::INVALID_RESOURCE);
    const u32 rowPitchBytes = (width * 4u + 255u) & ~255u;
    const u32 materialRowPitchBytes = (width * 8u + 255u) & ~255u;
    rhi::ResourceHandle newVolumeTextures[kFrameSlots]{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    rhi::ResourceHandle newVolumeStaging[kFrameSlots]{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    rhi::ResourceHandle newMaterialTextures[kFrameSlots]{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    rhi::ResourceHandle newMaterialStaging[kFrameSlots]{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    auto releaseCandidates = [&]() {
        for (u32 candidate = 0; candidate < kFrameSlots; ++candidate) {
            if (newVolumeTextures[candidate] != handles::INVALID_RESOURCE)
                device_->DestroyTexture(newVolumeTextures[candidate]);
            if (newVolumeStaging[candidate] != handles::INVALID_RESOURCE)
                device_->DestroyBuffer(newVolumeStaging[candidate]);
            if (newMaterialTextures[candidate] != handles::INVALID_RESOURCE)
                device_->DestroyTexture(newMaterialTextures[candidate]);
            if (newMaterialStaging[candidate] != handles::INVALID_RESOURCE)
                device_->DestroyBuffer(newMaterialStaging[candidate]);
        }
    };

    if (dimensionsChanged || allocateMaterial) {
        device_->WaitIdle();
        bool allocated = true;
        for (u32 candidate = 0; candidate < kFrameSlots; ++candidate) {
            if (dimensionsChanged) {
                TextureDesc texture{};
                texture.size = {width, height, depth};
                texture.mipLevels = 1;
                texture.arraySize = 1;
                texture.format = DataFormat::RG16_Float;
                texture.type = TextureType::Texture3D;
                texture.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
                texture.memoryUsage = GPUMemoryUsage::Static;
                texture.name = "FluidSmokeDensityTemperature";
                newVolumeTextures[candidate] = device_->CreateTexture(texture);

                BufferDesc staging{};
                staging.size = u64(rowPitchBytes) * height * depth;
                staging.memoryUsage = GPUMemoryUsage::Staging;
                staging.name = "FluidSmokeVolumeUpload";
                newVolumeStaging[candidate] = device_->CreateBuffer(staging);
                allocated = allocated && newVolumeTextures[candidate] != handles::INVALID_RESOURCE &&
                            newVolumeStaging[candidate] != handles::INVALID_RESOURCE;
            }
            if (allocateMaterial) {
                TextureDesc materialTexture{};
                materialTexture.size = {width, height, depth};
                materialTexture.mipLevels = 1;
                materialTexture.arraySize = 1;
                materialTexture.format = DataFormat::RGBA16_Float;
                materialTexture.type = TextureType::Texture3D;
                materialTexture.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
                materialTexture.memoryUsage = GPUMemoryUsage::Static;
                materialTexture.name = "FluidSmokeMaterialCoordinates";
                newMaterialTextures[candidate] = device_->CreateTexture(materialTexture);

                BufferDesc materialStaging{};
                materialStaging.size = u64(materialRowPitchBytes) * height * depth;
                materialStaging.memoryUsage = GPUMemoryUsage::Staging;
                materialStaging.name = "FluidSmokeMaterialUpload";
                newMaterialStaging[candidate] = device_->CreateBuffer(materialStaging);
                allocated = allocated && newMaterialTextures[candidate] != handles::INVALID_RESOURCE &&
                            newMaterialStaging[candidate] != handles::INVALID_RESOURCE;
            }
        }
        if (!allocated) {
            releaseCandidates();
            return false;
        }
    }

    const ResourceHandle volumeStaging = dimensionsChanged ? newVolumeStaging[slot] : volume_staging_[slot];
    const ResourceHandle materialStaging = allocateMaterial
        ? newMaterialStaging[slot] : material_staging_[slot];
    auto* mapped = static_cast<std::uint16_t*>(device_->MapBuffer(volumeStaging));
    if (!mapped) {
        releaseCandidates();
        return false;
    }
    std::uint16_t* materialMapped = nullptr;
    if (hasMaterial) {
        materialMapped = static_cast<std::uint16_t*>(device_->MapBuffer(materialStaging));
        if (!materialMapped) {
            device_->UnmapBuffer(volumeStaging);
            releaseCandidates();
            return false;
        }
    }
    const u32 activeVolumeRowPitchBytes = dimensionsChanged ? rowPitchBytes : volume_row_pitch_bytes_;
    const u32 activeMaterialRowPitchBytes = (dimensionsChanged || allocateMaterial)
        ? materialRowPitchBytes : material_row_pitch_bytes_;
    const u32 rowPitchHalf = activeVolumeRowPitchBytes / sizeof(std::uint16_t);
    const u32 materialRowPitchHalf = activeMaterialRowPitchBytes / sizeof(std::uint16_t);
    for (u32 z = 0; z < depth; ++z)
        for (u32 y = 0; y < height; ++y) {
            auto* row = mapped + (u64(z) * height + y) * rowPitchHalf;
            auto* materialRow = materialMapped
                ? materialMapped + (u64(z) * height + y) * materialRowPitchHalf : nullptr;
            const size_t source = (size_t(z) * height + y) * width;
            for (u32 x = 0; x < width; ++x) {
                const auto& cell = volume.cells[source + x];
                const float density = materialRow ? prism::fluid::FlameScatteringDensity(cell.densityKgPerM3,cell.temperatureKelvin) : cell.densityKgPerM3;
                row[x * 2] = float_to_half(density);
                // Filter temperature by smoke mass. Empty neighbours contribute
                // neither heat nor scattering at the fire's silhouette. Normalizing
                // first keeps the product representable throughout the RG16F range.
                row[x * 2 + 1] = float_to_half(density * (cell.temperatureKelvin / 65504.0f));
                if (materialRow) {
                    const auto& offset = volume.materialOffsetMeters[source + x];
                    materialRow[x * 4] = float_to_half(offset[0] * density);
                    materialRow[x * 4 + 1] = float_to_half(offset[1] * density);
                    materialRow[x * 4 + 2] = float_to_half(offset[2] * density);
                    materialRow[x * 4 + 3] = float_to_half(density);
                }
            }
        }
    device_->UnmapBuffer(volumeStaging);
    if (materialMapped) {
        device_->UnmapBuffer(materialStaging);
    }

    if (dimensionsChanged || allocateMaterial) {
        for (u32 candidate = 0; candidate < kFrameSlots; ++candidate) {
            if (dimensionsChanged) {
                if (volume_textures_[candidate] != handles::INVALID_RESOURCE)
                    device_->DestroyTexture(volume_textures_[candidate]);
                if (volume_staging_[candidate] != handles::INVALID_RESOURCE)
                    device_->DestroyBuffer(volume_staging_[candidate]);
                volume_textures_[candidate] = newVolumeTextures[candidate];
                volume_staging_[candidate] = newVolumeStaging[candidate];
                newVolumeTextures[candidate] = handles::INVALID_RESOURCE;
                newVolumeStaging[candidate] = handles::INVALID_RESOURCE;
                volume_needs_upload_[candidate] = false;
                volume_texture_ready_[candidate] = false;
                volume_material_enabled_[candidate] = false;
            }
            if (dimensionsChanged || allocateMaterial) {
                if (material_textures_[candidate] != handles::INVALID_RESOURCE)
                    device_->DestroyTexture(material_textures_[candidate]);
                if (material_staging_[candidate] != handles::INVALID_RESOURCE)
                    device_->DestroyBuffer(material_staging_[candidate]);
                material_textures_[candidate] = allocateMaterial
                    ? newMaterialTextures[candidate] : handles::INVALID_RESOURCE;
                material_staging_[candidate] = allocateMaterial
                    ? newMaterialStaging[candidate] : handles::INVALID_RESOURCE;
                newMaterialTextures[candidate] = handles::INVALID_RESOURCE;
                newMaterialStaging[candidate] = handles::INVALID_RESOURCE;
                material_needs_upload_[candidate] = false;
                material_texture_ready_[candidate] = false;
            }
        }
        if (dimensionsChanged) {
            volume_dimensions_ = volume.dimensions;
            volume_row_pitch_bytes_ = rowPitchBytes;
        }
        if (dimensionsChanged || allocateMaterial) material_row_pitch_bytes_ = materialRowPitchBytes;
    }

    releaseCandidates();
    volume_needs_upload_[slot] = true;
    material_needs_upload_[slot] = hasMaterial;

    volume_origin_ = volume.originMeters;
    volume_extent_ = volume.extentMeters;
    volume_extinction_square_meters_per_kg_ = volume.extinctionSquareMetersPerKg;
    volume_heat_emission_scale_ = volume.heatEmissionScale;
    volume_material_enabled_[slot] = !volume.materialOffsetMeters.empty();
    volume_enabled_ = true;
    return true;
}

void FluidRenderPass::ClearVolumeGrid() {
    volume_enabled_ = false;
    volume_extinction_square_meters_per_kg_ = 0.0f;
    volume_heat_emission_scale_ = 0.0f;
}

bool FluidRenderPass::CreateResources() {
    DescriptorSetLayoutBinding bindings[] = {
        {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
        {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        {2, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
        {3, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
        {4, DescriptorType::StorageImage, 1, ShaderStage::Compute, nullptr},
        {5, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        {6, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        {7, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        {8, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
        {9, DescriptorType::Sampler, 1, ShaderStage::Compute, nullptr},
        {10, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
    };
    bindings[4].format = DataFormat::RGBA16_Float;
    bindings[8].is3D = true;
    bindings[10].is3D = true;
    bindings[2].unfilterableFloat = true;
    if (device_->GetPlatform() == RHIPlatform::Dawn) bindings[3].descriptorType = DescriptorType::SampledDepthImage;
    bindings[1].readonly = true;
    bindings[5].readonly = true;
    bindings[6].readonly = true;
    bindings[7].readonly = true;
    set_layout_ = device_->CreateDescriptorSetLayout({11, bindings});
    if (set_layout_ == handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;

    SamplerDesc sampler{};
    sampler.comparisonFunc = ComparisonFunc::Never; // Regular filtered density and temperature.
    sampler.minFilter = FilterMode::Linear;
    sampler.magFilter = FilterMode::Linear;
    sampler.mipFilter = FilterMode::Nearest;
    sampler.addressU = TextureAddressMode::Clamp;
    sampler.addressV = TextureAddressMode::Clamp;
    sampler.addressW = TextureAddressMode::Clamp;
    volume_sampler_ = device_->CreateSampler(sampler);
    if (volume_sampler_ == handles::INVALID_SAMPLER) return false;

    PipelineLayoutDesc layoutDesc{};
    layoutDesc.setLayoutCount = 1;
    layoutDesc.setLayouts = &set_layout_;
    layout_ = device_->CreatePipelineLayout(layoutDesc);
    if (layout_ == handles::INVALID_PIPELINE_LAYOUT) return false;

    for (u32 slot = 0; slot < kFrameSlots; ++slot) {
        descriptor_sets_[slot] = device_->CreateDescriptorSet({set_layout_});
        if (descriptor_sets_[slot] == handles::INVALID_DESCRIPTOR_SET) return false;

        TextureDesc dummyVolume{};
        dummyVolume.size = {1, 1, 1};
        dummyVolume.format = DataFormat::RG16_Float;
        dummyVolume.type = TextureType::Texture3D;
        dummyVolume.usage = TextureUsage::ShaderResource;
        dummyVolume.memoryUsage = GPUMemoryUsage::Static;
        dummyVolume.name = "FluidSmokeVolumeDisabled";
        volume_textures_[slot] = device_->CreateTexture(dummyVolume);
        if (volume_textures_[slot] == handles::INVALID_RESOURCE) return false;

        TextureDesc dummyMaterial{};
        dummyMaterial.size = {1, 1, 1};
        dummyMaterial.format = DataFormat::RGBA16_Float;
        dummyMaterial.type = TextureType::Texture3D;
        dummyMaterial.usage = TextureUsage::ShaderResource;
        dummyMaterial.memoryUsage = GPUMemoryUsage::Static;
        dummyMaterial.name = "FluidSmokeMaterialDisabled";
        material_dummy_textures_[slot] = device_->CreateTexture(dummyMaterial);
        if (material_dummy_textures_[slot] == handles::INVALID_RESOURCE) return false;

        BufferDesc paramsDesc{};
        paramsDesc.size = sizeof(FluidParams);
        paramsDesc.type = BufferType::Constant;
        paramsDesc.usage = GPUMemoryUsage::Dynamic;
        paramsDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        params_buffers_[slot] = device_->CreateBuffer(paramsDesc);
        if (params_buffers_[slot] == handles::INVALID_RESOURCE) return false;

        BufferDesc particleDesc{};
        particleDesc.size = u64(kMaxParticles) * sizeof(GpuParticle);
        particleDesc.type = BufferType::Structured;
        particleDesc.usage = GPUMemoryUsage::Dynamic;
        particleDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        particleDesc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        particleDesc.structured.elementCount = kMaxParticles;
        particleDesc.structured.elementStride = sizeof(GpuParticle);
        particle_buffers_[slot] = device_->CreateBuffer(particleDesc);
        if (particle_buffers_[slot] == handles::INVALID_RESOURCE) return false;

        BufferDesc tileParticlesDesc{};
        tileParticlesDesc.size = u64(kMaxTileReferences) * sizeof(u32);
        tileParticlesDesc.type = BufferType::Structured;
        tileParticlesDesc.usage = GPUMemoryUsage::Dynamic;
        tileParticlesDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        tileParticlesDesc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        tileParticlesDesc.structured.elementCount = kMaxTileReferences;
        tileParticlesDesc.structured.elementStride = sizeof(u32);
        tile_particle_buffers_[slot] = device_->CreateBuffer(tileParticlesDesc);
        if (tile_particle_buffers_[slot] == handles::INVALID_RESOURCE) return false;

        BufferDesc extinctionDesc{};
        extinctionDesc.size = u64(kMaxParticles) * sizeof(float);
        extinctionDesc.type = BufferType::Structured;
        extinctionDesc.usage = GPUMemoryUsage::Dynamic;
        extinctionDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        extinctionDesc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        extinctionDesc.structured.elementCount = kMaxParticles;
        extinctionDesc.structured.elementStride = sizeof(float);
        extinction_buffers_[slot] = device_->CreateBuffer(extinctionDesc);
        if (extinction_buffers_[slot] == handles::INVALID_RESOURCE) return false;
    }
    return Resize(render_width_, render_height_);
}

bool FluidRenderPass::Resize(u32 width, u32 height) {
    const u32 tilesX = (width + kTileSize - 1) / kTileSize;
    const u32 tilesY = (height + kTileSize - 1) / kTileSize;
    for (u32 slot = 0; slot < kFrameSlots; ++slot) {
        if (tile_range_buffers_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(tile_range_buffers_[slot]);
        BufferDesc tileRangesDesc{};
        tileRangesDesc.size = u64(tilesX) * tilesY * sizeof(GpuTileRange);
        tileRangesDesc.type = BufferType::Structured;
        tileRangesDesc.usage = GPUMemoryUsage::Dynamic;
        tileRangesDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        tileRangesDesc.bindFlags = static_cast<u32>(BufferUsageFlags::Storage);
        tileRangesDesc.structured.elementCount = tilesX * tilesY;
        tileRangesDesc.structured.elementStride = sizeof(GpuTileRange);
        tile_range_buffers_[slot] = device_->CreateBuffer(tileRangesDesc);
        if (tile_range_buffers_[slot] == handles::INVALID_RESOURCE) return false;

        if (output_textures_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyTexture(output_textures_[slot]);
        TextureDesc outputDesc{};
        outputDesc.size = {width, height, 1};
        outputDesc.format = DataFormat::RGBA16_Float;
        outputDesc.type = TextureType::Texture2D;
        outputDesc.usage = TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::UnorderedAccess | TextureUsage::CopySource;
        outputDesc.memoryUsage = GPUMemoryUsage::Static;
        outputDesc.name = "FluidComposite";
        output_textures_[slot] = device_->CreateTexture(outputDesc);
        if (output_textures_[slot] == handles::INVALID_RESOURCE) return false;
    }
    render_width_ = width;
    render_height_ = height;
    return true;
}

bool FluidRenderPass::CreatePipeline() {
    std::vector<u8> code = load_shader(device_->GetPlatform());
    if (code.empty()) return false;
    const char* entry = device_->GetPlatform() == RHIPlatform::Metal ? "fluid_composite" : "main";
    ShaderHandle shader = device_->CreateShader(code.data(), code.size(), ShaderStage::Compute, entry);
    if (shader == handles::INVALID_SHADER) return false;
    ComputePipelineDesc desc{};
    desc.computeShader = shader;
    desc.layout = layout_;
    desc.threadGroupSize = {8, 8, 1};
    pipeline_ = device_->CreateComputePipeline(desc);
    device_->DestroyShader(shader);
    return pipeline_ != handles::INVALID_PIPELINE;
}

void FluidRenderPass::DestroyResources() {
    if (!device_) return;
    if (pipeline_ != handles::INVALID_PIPELINE) device_->DestroyPipeline(pipeline_);
    pipeline_ = handles::INVALID_PIPELINE;
    for (u32 slot = 0; slot < kFrameSlots; ++slot) {
        if (descriptor_sets_[slot] != handles::INVALID_DESCRIPTOR_SET)
            device_->DestroyDescriptorSet(descriptor_sets_[slot]);
        descriptor_sets_[slot] = handles::INVALID_DESCRIPTOR_SET;
        if (params_buffers_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(params_buffers_[slot]);
        params_buffers_[slot] = handles::INVALID_RESOURCE;
        if (particle_buffers_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(particle_buffers_[slot]);
        particle_buffers_[slot] = handles::INVALID_RESOURCE;
        if (tile_range_buffers_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(tile_range_buffers_[slot]);
        tile_range_buffers_[slot] = handles::INVALID_RESOURCE;
        if (tile_particle_buffers_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(tile_particle_buffers_[slot]);
        tile_particle_buffers_[slot] = handles::INVALID_RESOURCE;
        if (extinction_buffers_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(extinction_buffers_[slot]);
        extinction_buffers_[slot] = handles::INVALID_RESOURCE;
        if (volume_staging_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(volume_staging_[slot]);
        volume_staging_[slot] = handles::INVALID_RESOURCE;
        if (material_staging_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyBuffer(material_staging_[slot]);
        material_staging_[slot] = handles::INVALID_RESOURCE;
        if (volume_textures_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyTexture(volume_textures_[slot]);
        volume_textures_[slot] = handles::INVALID_RESOURCE;
        if (material_textures_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyTexture(material_textures_[slot]);
        material_textures_[slot] = handles::INVALID_RESOURCE;
        if (material_dummy_textures_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyTexture(material_dummy_textures_[slot]);
        material_dummy_textures_[slot] = handles::INVALID_RESOURCE;
        if (output_textures_[slot] != handles::INVALID_RESOURCE)
            device_->DestroyTexture(output_textures_[slot]);
        output_textures_[slot] = handles::INVALID_RESOURCE;
    }
    if (volume_sampler_ != handles::INVALID_SAMPLER) device_->DestroySampler(volume_sampler_);
    volume_sampler_ = handles::INVALID_SAMPLER;
    volume_enabled_ = false;
    for (u32 slot = 0; slot < kFrameSlots; ++slot) volume_material_enabled_[slot] = false;
    volume_dimensions_ = {};
    if (layout_ != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(layout_);
    layout_ = handles::INVALID_PIPELINE_LAYOUT;
    if (set_layout_ != handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        device_->DestroyDescriptorSetLayout(set_layout_);
    set_layout_ = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
}

void FluidRenderPass::Shutdown() {
    if (device_) DestroyResources();
    initialized_ = false;
    device_ = nullptr;
    particles_.clear();
}

FluidOutput FluidRenderPass::AddPass(RenderGraph& graph, const FluidInputs& inputs) {
    FluidOutput output{};
    if (!initialized_ || inputs.width != render_width_ || inputs.height != render_height_ ||
        !inputs.scene_color.IsValid() || !inputs.gbuffer_depth.IsValid()) return output;

    const bool callerBuffer = inputs.particle_buffer != handles::INVALID_RESOURCE;
    const u32 count = callerBuffer ? inputs.particle_count : static_cast<u32>(particles_.size());
    const bool volumeMode = volume_enabled_;
    if ((!preview_studio_ && !volumeMode && count == 0) || count > config_.maximum_particle_count) return output;
    if (volumeMode && callerBuffer) return output;
    // A caller-owned GPU buffer cannot be projected on the CPU. Keep that legacy
    // path bounded to 64 particles; the production SetParticles path is tile culled.
    if (callerBuffer && count > 64) return output;

    std::vector<GpuTileRange> tileRanges;
    std::vector<u32> tileParticles;
    if (!callerBuffer) {
        if (!build_tile_lists(inputs, config_, particles_, tileRanges, tileParticles)) return output;
    } else {
        const u32 tilesX = (render_width_ + kTileSize - 1) / kTileSize;
        const u32 tilesY = (render_height_ + kTileSize - 1) / kTileSize;
        tileRanges.resize(size_t(tilesX) * tilesY);
        if (u64(tileRanges.size()) * count > kMaxTileReferences) return output;
        tileParticles.reserve(tileRanges.size() * count);
        for (size_t tile = 0; tile < tileRanges.size(); ++tile) {
            tileRanges[tile] = {static_cast<u32>(tileParticles.size()), count};
            for (u32 i = 0; i < count; ++i) tileParticles.push_back(i);
        }
    }
    const u32 tileCount = static_cast<u32>(tileRanges.size());
    const u32 tileReferenceCount = static_cast<u32>(tileParticles.size());

    const u32 slot = inputs.frame_index % kFrameSlots;
    FluidParams params{};
    params.CameraPos = {inputs.camera_position.x, inputs.camera_position.y,
                        inputs.camera_position.z, 1.0f};
    params.ScreenParams = {float(render_width_), float(render_height_),
                           1.0f / float(render_width_), 1.0f / float(render_height_)};
    const math::m4x4 viewProjection = inputs.proj_matrix * inputs.view_matrix;
    const math::m4x4 inverseViewProjection = rhi::math::Inverse(viewProjection);
    for (int column = 0; column < 4; ++column) {
        params.InvViewProj[column] = math::column(inverseViewProjection, column);
        params.ViewProj[column] = math::column(viewProjection, column);
        const math::v4 a = params.InvViewProj[column];
        const math::v4 b = params.ViewProj[column];
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(a.z) || !std::isfinite(a.w) ||
            !std::isfinite(b.x) || !std::isfinite(b.y) || !std::isfinite(b.z) || !std::isfinite(b.w))
            return output;
    }
    params.FluidParams1 = {config_.particle_radius, config_.splat_scale,
                           config_.absorption, config_.ior};
    params.FluidParams2 = {config_.smooth_sigma_depth, float(config_.smooth_iterations),
                           0.35f, 0.8f};
    params.FluidParams3 = {0.45f, 0.9f, 0.95f, 1.0f};
    const bool smokeMode = !callerBuffer && std::any_of(particles_.begin(), particles_.end(),
        [](const FluidParticle& particle) { return particle.extinction_per_meter > 0.0f; });
    params.DepthParams = {0.1f, 1000.0f, float(count), smokeMode ? 1.0f : 0.0f};
    params.VolumeOriginEnabled = {volume_origin_.x, volume_origin_.y, volume_origin_.z,
                                  volumeMode ? 1.0f : 0.0f};
    const bool materialEnabled = volumeMode && volume_material_enabled_[slot];
    params.VolumeExtent = {volume_extent_.x, volume_extent_.y, volume_extent_.z,
                           materialEnabled ? 1.0f : 0.0f};
    params.VolumeAppearance = {volume_extinction_square_meters_per_kg_,
                               volume_heat_emission_scale_, 176.0f, preview_studio_ ? 1.0f : 0.0f};

    auto* mappedParams = static_cast<FluidParams*>(device_->MapBuffer(params_buffers_[slot]));
    if (!mappedParams) return output;
    *mappedParams = params;
    device_->UnmapBuffer(params_buffers_[slot]);

    ResourceHandle particleBuffer = inputs.particle_buffer;
    if (!callerBuffer) {
        auto* mappedParticles = static_cast<GpuParticle*>(device_->MapBuffer(particle_buffers_[slot]));
        if (!mappedParticles) return output;
        for (u32 i = 0; i < count; ++i) {
            const FluidParticle& particle = particles_[i];
            mappedParticles[i] = {particle.position.x, particle.position.y, particle.position.z,
                                  particle.radius > 0.0f ? particle.radius : config_.particle_radius};
        }
        device_->UnmapBuffer(particle_buffers_[slot]);
        particleBuffer = particle_buffers_[slot];
    }

    auto* mappedExtinction = static_cast<float*>(device_->MapBuffer(extinction_buffers_[slot]));
    if (!mappedExtinction) return output;
    for (u32 i = 0; i < count; ++i)
        mappedExtinction[i] = callerBuffer ? 0.0f : particles_[i].extinction_per_meter;
    device_->UnmapBuffer(extinction_buffers_[slot]);

    auto* mappedRanges = static_cast<GpuTileRange*>(device_->MapBuffer(tile_range_buffers_[slot]));
    if (!mappedRanges) return output;
    std::memcpy(mappedRanges, tileRanges.data(), tileRanges.size() * sizeof(GpuTileRange));
    device_->UnmapBuffer(tile_range_buffers_[slot]);
    auto* mappedTileParticles = static_cast<u32*>(device_->MapBuffer(tile_particle_buffers_[slot]));
    if (!mappedTileParticles) return output;
    if (!tileParticles.empty())
        std::memcpy(mappedTileParticles, tileParticles.data(), tileParticles.size() * sizeof(u32));
    device_->UnmapBuffer(tile_particle_buffers_[slot]);

    auto result = graph.ImportResource("FluidComposite_" + std::to_string(slot), output_textures_[slot]);
    output.fluid_color = result;
    auto volumeTexture = graph.ImportResource("FluidSmokeVolume_" + std::to_string(slot), volume_textures_[slot]);
    const ResourceHandle materialTextureHandle = materialEnabled
        ? material_textures_[slot] : material_dummy_textures_[slot];
    auto materialTexture = graph.ImportResource("FluidSmokeMaterial_" + std::to_string(slot),
                                                  materialTextureHandle);
    const bool uploadVolume = volumeMode && volume_needs_upload_[slot];
    const bool uploadMaterial = materialEnabled && material_needs_upload_[slot];

    graph.AddPass<FluidPassData>("FluidComposite", RGPassType::Compute, RGPassCategory::Lighting,
        [this, inputs, result, volumeTexture, materialTexture](FluidPassData& data, RenderGraphBuilder& builder) {
            builder.Read(inputs.scene_color, ResourceState::ShaderResource);
            builder.Read(inputs.gbuffer_depth, ResourceState::ShaderResource);
            builder.Read(volumeTexture, ResourceState::ShaderResource);
            builder.Read(materialTexture, ResourceState::ShaderResource);
            data.output = builder.Write(result, ResourceState::UnorderedAccess);
        },
        [this, inputs, result, volumeTexture, materialTexture, slot, count, tileCount, tileReferenceCount,
         particleBuffer, uploadVolume, uploadMaterial](const FluidPassData& data,
                                                            RenderGraphContext& context) {
            auto* cmd = context.cmdBuffer;
            if (!cmd) return;
            auto* sceneResource = context.graph->GetResource(inputs.scene_color);
            auto* depthResource = context.graph->GetResource(inputs.gbuffer_depth);
            auto* outputResource = context.graph->GetResource(result);
            auto* volumeResource = context.graph->GetResource(volumeTexture);
            auto* materialResource = context.graph->GetResource(materialTexture);
            if (!sceneResource || !depthResource || !outputResource || !volumeResource || !materialResource) return;
            const ResourceHandle physicalVolume = volumeResource->GetPhysicalHandle();
            const ResourceHandle physicalMaterial = materialResource->GetPhysicalHandle();
            auto uploadGrid = [&](ResourceHandle staging, ResourceHandle texture, u32 rowTexels, bool& ready) {
                ResourceBarrier barrier{};
                barrier.resource = texture;
                barrier.subresource = 0xFFFFFFFF;
                barrier.beforeState = ready ? ResourceState::ShaderResource : ResourceState::Unknown;
                barrier.afterState = ResourceState::CopyDest;
                cmd->InsertBarrier(&barrier, 1);
                BufferTextureCopyRegion region{};
                region.bufferRowLength = rowTexels;
                region.bufferImageHeight = volume_dimensions_[1];
                region.imageSubresource = {0, 0, 1};
                region.imageExtent = {volume_dimensions_[0], volume_dimensions_[1], volume_dimensions_[2]};
                cmd->CopyBufferToTexture(staging, texture, &region, 1);
                barrier.beforeState = ResourceState::CopyDest;
                barrier.afterState = ResourceState::ShaderResource;
                cmd->InsertBarrier(&barrier, 1);
                ready = true;
            };
            if (uploadVolume) {
                uploadGrid(volume_staging_[slot], physicalVolume, volume_row_pitch_bytes_ / 4u,
                           volume_texture_ready_[slot]);
                volume_needs_upload_[slot] = false;
            }
            if (uploadMaterial) {
                uploadGrid(material_staging_[slot], physicalMaterial, material_row_pitch_bytes_ / 8u,
                           material_texture_ready_[slot]);
                material_needs_upload_[slot] = false;
            }
            update_descriptors(device_, descriptor_sets_[slot], params_buffers_[slot], particleBuffer,
                               tile_range_buffers_[slot], tile_particle_buffers_[slot],
                               extinction_buffers_[slot],
                               sceneResource->GetPhysicalHandle(), depthResource->GetPhysicalHandle(),
                               outputResource->GetPhysicalHandle(), physicalVolume, physicalMaterial, volume_sampler_,
                               count, tileCount, tileReferenceCount);

            cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                               AccessFlag::HostWrite, AccessFlag::ShaderRead);
            cmd->BindComputePipeline(pipeline_);
            const DescriptorSetHandle set = descriptor_sets_[slot];
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, layout_, 0, 1, &set, 0, nullptr);
            cmd->Dispatch((render_width_ + 7) / 8, (render_height_ + 7) / 8, 1);
        });

    output.valid = true;
    return output;
}

} // namespace prism::graphics::fluid
