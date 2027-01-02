#include "Graphics/Utilities/CPUStallAudit.h"
#include <optional>
#include "ClusterDagStreaming.h"
#include "Graphics/MaterialInstance.h"
#include "GPUDrivenDrawPipeline.h"
#include "GPUMaterialRegistry.h"
#include "GeometryUpload.h"
#include "../Scene/WorldSurfaceMaterial.h"
#include "QualifiedLegacyNormalSigns.h"
#include "GPUCullingPipeline.h"
#include "NaniteResourceManager.h"
#include "NaniteStreamingManager.h"
#include "HZBSystem.h"
#include "NaniteComputeAccess.h"
#include "Graphics/RenderPipeline/Modules/WorldShadowCull.h"
#include "MeshletSynthesis.h"
#include "../Scene/WorldLightBinding.h"
#include "VisibilityBufferSystem.h"
#include "../RHI/Core/RHIDevice.h"
#include "../RHI/Core/RHICommand.h"
#include "../RHI/Core/RHIMath.h"
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
#include "../RHI/Platforms/Vulkan/VulkanDevice.h"
#include "../RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#endif
#include "../RHI/Core/RHIGpuMesh.h"
#include "../Scene/RenderSceneSnapshot.h"
#include "../RenderScene.h"
#include "../RenderMesh.h"
#include "../RenderPipeline/StreamingMesh.h"
#include "../../Content/ContentToEngine.h"
#include "../Dawn/ShaderLoader.h"
#include "Graphics/Utils/ComputeViewAccess.h"
#include "Graphics/RenderGraph/LumenCompareCapture.h"
#include "../Utils/ShaderRegistry.h"
#include "../Utils/HaltonSequence.h"
#include "CommonHeaders.h"
#include <cassert>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <map>
#include "Engine/Common/CoreLogStream.h"
#include "../RHI/Core/P2UploadFeatures.h"

namespace prism::graphics::nanite {

namespace {
    void BeginRetestRaster(rhi::RHICommandBuffer& cmd, rhi::RenderPassDesc desc) {
        // Reuse Pass 1 color, velocity, optional emission, and depth.
        for (auto& attachment : desc.colorAttachments) attachment.loadOp = rhi::LoadAction::Load;
        desc.depthAttachment.loadOp = rhi::LoadAction::Load;
        cmd.BeginRenderPass(desc);
    }

    bool LegacyNormalSignsEnabled(rhi::RHIDeviceBase* device) {
        const char* setting = std::getenv("PRIMAL_RASTER_LEGACY_NORMAL_SIGNS");
        return setting && std::strcmp(setting, "1") == 0 && device &&
               device->GetPlatform() == rhi::RHIPlatform::Vulkan;
    }
    template<class T> void RecoverLegacyRasterSigns(const rhi::RHIMeshAsset& asset,
                                                    T& elements, size_t begin) {
        using namespace qualified_normal_signs;
        const size_t count=asset.num_vertices;
        const size_t stride=count ? asset.element_buffer.size()/count : 0;
        if (!count || (stride!=20 && stride!=24) || asset.position_buffer.size()!=count*12 ||
            asset.element_buffer.size()!=count*stride || asset.num_indices%3 ||
            (asset.index_size!=2 && asset.index_size!=4) ||
            asset.index_buffer.size()!=size_t(asset.num_indices)*asset.index_size ||
            begin+count!=elements.size()) {
            PRIMAL_LOG_STREAM(Warn,"Render") << "[RASTER_LEGACY_N] rejected malformed/unsupported mesh" << std::endl;
            return;
        }
        static_assert(sizeof(Vec)==12 && sizeof(XY)==4);
        std::vector<Vec> positions(count);std::memcpy(positions.data(),asset.position_buffer.data(),count*12);
        std::vector<XY> xy(count);std::vector<uint8_t> signs(count);std::vector<uint32_t> indices(asset.num_indices);
        for(size_t i=0;i<count;++i){const auto* src=asset.element_buffer.data()+i*stride;
            std::memcpy(&xy[i],src+4,4);signs[i]=src[3];}
        for(size_t i=0;i<indices.size();++i){if(asset.index_size==2){uint16_t v;std::memcpy(&v,asset.index_buffer.data()+i*2,2);indices[i]=v;}
            else std::memcpy(&indices[i],asset.index_buffer.data()+i*4,4);}
        const auto result=Recover(positions,xy,indices,signs);
        if(result.qualified)for(size_t i=0;i<count;++i)elements[begin+i].padding=uint32_t(result.signs[i])<<24;
        PRIMAL_LOG_STREAM(Info,"Render") << "[RASTER_LEGACY_N] vertices="<<count<<" indices="<<indices.size()
            <<" qualified="<<result.qualified<<" max_xy_delta="<<result.maxXYDelta<<" mismatch="<<result.mismatch
            <<" positive="<<result.positive<<" source_tangent_SC_unchanged=1"<<std::endl;
    }
    float BoundingSphereScale(const math::m4x4& world) {
        float maxColumn = 0.f, maxRow = 0.f;
        for (u32 a = 0; a < 3; ++a) {
            float column = 0.f, row = 0.f;
            for (u32 b = 0; b < 3; ++b) {
                column += std::abs(math::elem(world, b, a));
                row += std::abs(math::elem(world, a, b));
            }
            maxColumn = std::max(maxColumn, column);
            maxRow = std::max(maxRow, row);
        }
        return std::sqrt(maxColumn * maxRow);
    }

    std::string ResolveDrawShaderPath(rhi::RHIPlatform platform, const char* name, const char* entry) {
        using utils::ShaderRegistry;
        if (platform != rhi::RHIPlatform::Vulkan && platform != rhi::RHIPlatform::D3D12 &&
            platform != rhi::RHIPlatform::Dawn)
            return ShaderRegistry::ResolveShaderPath(std::string("EngineTest/shaders/") + name + ".metal");
        const auto generic = ShaderRegistry::GetNaniteShaderPath(platform, name);
        if (platform != rhi::RHIPlatform::D3D12)
            return ShaderRegistry::ResolveShaderPath(generic);

        // DXIL packaging supports entry, stage and single-entry filenames.
        // Exhaust those names in the selected deployment before allowing an
        // entry-specific file from the working directory to win.
        std::array<std::string, 3> candidates{
            ShaderRegistry::GetNaniteShaderPath(platform, std::string(name) + "." + entry), {}, generic};
        if (std::strstr(entry, "vert") || std::strstr(entry, "_vs"))
            candidates[1] = ShaderRegistry::GetNaniteShaderPath(platform, std::string(name) + ".vert");
        else if (std::strstr(entry, "frag") || std::strstr(entry, "_fs"))
            candidates[1] = ShaderRegistry::GetNaniteShaderPath(platform, std::string(name) + ".frag");

        const char* root = std::getenv("PRIMAL_SHADER_ROOT");
        std::string fallback;
        for (const auto& relative : candidates) {
            if (relative.empty()) continue;
            auto path = ShaderRegistry::ResolveShaderPath(relative);
            if (root && *root && std::filesystem::path(root) / relative == path)
                return path;
            std::error_code ec;
            if (fallback.empty() && (relative == generic || std::filesystem::is_regular_file(path, ec))) {
                if (!root || !*root) return path;
                fallback = std::move(path);
            }
        }
        return fallback;
    }

    utl::vector<u8> LoadShaderBytecode(const char* shaderName, const char* entryPoint,
                                       rhi::RHIDeviceBase* device, bool optional = false) {
        const auto platform = device ? device->GetPlatform() : rhi::RHIPlatform::Metal;
#ifdef __EMSCRIPTEN__
        if (platform == rhi::RHIPlatform::Dawn) {
            const auto src = dawn::LoadWGSL((std::string("Nanite/") + shaderName).c_str());
            if (src.empty()) {
                if (!optional) {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to load WGSL shader: "
                              << shaderName << " (entry: " << entryPoint << ")" << std::endl;
                }
                return {};
            }
            utl::vector<u8> bytecode(src.size() + 1);
            std::memcpy(bytecode.data(), src.c_str(), src.size() + 1);
            return bytecode;
        }
#endif
        std::string path = ResolveDrawShaderPath(platform, shaderName, entryPoint);
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file.is_open() && platform == rhi::RHIPlatform::Metal) {
            path = utils::ShaderRegistry::ResolveShaderPath(std::string("shaders/") + shaderName + ".metal");
            file.open(path, std::ios::binary | std::ios::ate);
        }
        if (!file.is_open()) {
            if (!optional) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to load " << path
                                                  << " (entry: " << entryPoint << ")" << std::endl;
            }
            return {};
        }
        const std::streamsize size = file.tellg();
        if (size <= 0) return {};
        file.seekg(0, std::ios::beg);
        // Dawn uses WGPU_STRLEN. SPIR-V, DXIL and Metal retain their exact byte counts.
        utl::vector<u8> bytecode(static_cast<size_t>(size) + (platform == rhi::RHIPlatform::Dawn), 0);
        if (!file.read(reinterpret_cast<char*>(bytecode.data()), size)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to read " << path << std::endl;
            return {};
        }
        return bytecode;
    }
} // anonymous namespace

GPUDrivenDrawPipeline& GPUDrivenDrawPipeline::Get() {
    static GPUDrivenDrawPipeline instance;
    return instance;
}

GPUDrivenDrawPipeline::~GPUDrivenDrawPipeline() {
    Shutdown();
}

bool VisibilityBufferConfig::UseWorldAlbedoMips(rhi::RHIPlatform platform) const {
    const char* lod0 = std::getenv("PRIMAL_VK_ALBEDO_SAMPLE_LOD0");
    const char* mips = std::getenv("PRIMAL_VK_WORLD_ALBEDO_MIPS");
    return platform == rhi::RHIPlatform::Vulkan && player_world_materials &&
           !(lod0 && std::strcmp(lod0, "1") == 0) &&
           (mips ? std::strcmp(mips, "1") == 0 : enable_world_albedo_mips);
}

bool GPUDrivenDrawPipeline::Initialize(rhi::RHIDeviceBase* device,
                                     const BinningConfig& binning_config,
                                     const VisibilityBufferConfig& visibility_config) {
    if (initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Already initialized" << std::endl;
        return false;
    }

    device_ = device;
    binning_config_ = binning_config;
    visibility_config_ = visibility_config;
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
    world_albedo_mips_ = visibility_config_.UseWorldAlbedoMips(device_->GetPlatform());
#endif
    // One request covers all enabled consumers, including shadow views
    // whose capacity may be exceeded before the main view's.
    const char* batch = std::getenv("PRIMAL_BATCH_VISIBILITY");
    batching_enabled_ = batch && std::strcmp(batch, "1") == 0 &&
        (device_->GetPlatform() == rhi::RHIPlatform::Metal || device_->GetPlatform() == rhi::RHIPlatform::Vulkan);
    const char* frustum = std::getenv("PRIMAL_BATCH_FRUSTUM");
    batch_frustum_enabled_ = batching_enabled_ && frustum && std::strcmp(frustum, "1") == 0;

    // std::cout << "[GPUDrivenDrawPipeline] Initializing..." << std::endl;
    // std::cout << "  Bin Size: " << binning_config_.bin_size << " pixels" << std::endl;
    // std::cout << "  Max Bins: " << binning_config_.max_bins_per_frame << std::endl;
    // std::cout << "  Visibility Buffer: " << visibility_config_.width << "x" << visibility_config_.height << std::endl;

    if (!CreateResources()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create resources" << std::endl;
        ReleaseMaterialBindings();
        return false;
    }

    if (!CreateRenderPasses()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create render passes" << std::endl;
        ReleaseMaterialBindings();
        return false;
    }

    if (!CreatePipelines()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create pipelines" << std::endl;
        DestroyPipelineResources();
        ReleaseMaterialBindings();
        return false;
    }

//    std::cout << "[GPUDrivenDrawPipeline] CreatePipelines() succeeded, draw_pipeline_layout_: "
//              << draw_pipeline_layout_ << std::endl;

    if (!CreateDescriptorSets()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create descriptor sets" << std::endl;
        DestroyPipelineResources();
        ReleaseMaterialBindings();
        return false;
    }

    initialized_ = true;
    // std::cout << "[GPUDrivenDrawPipeline] Initialized successfully" << std::endl;
    return true;
}

void GPUDrivenDrawPipeline::SetSurfaceBakeMaterialSource(u32 id, MaterialInstance* source) {
    if (source) surface_bake_materials_[id] = {source,source->SurfaceBakeLifetime()};
    else surface_bake_materials_.erase(id);
}

void GPUDrivenDrawPipeline::RemoveSurfaceBakeMaterialSource(const MaterialInstance* source) {
    for (auto it = surface_bake_materials_.begin(); it != surface_bake_materials_.end();) {
        if (it->second.instance == source) it = surface_bake_materials_.erase(it);
        else ++it;
    }
}

std::shared_ptr<const WorldSurfaceMaterial> GPUDrivenDrawPipeline::GetWorldSurfaceSource(u32 id) const {
    if (global_material_data_buffer_ == editor_material_buffer_ && id < editor_surfaces_.size())
        return editor_surfaces_[id];
    const auto it = surface_bake_materials_.find(id);
    if (it == surface_bake_materials_.end() || it->second.lifetime.expired()) return {};
    return it->second.instance->GetWorldSurface();
}

u64 GPUDrivenDrawPipeline::GetWorldBounceMaterialDigest(u32 id) const {
    if (editor_material_buffer_ != rhi::handles::INVALID_RESOURCE &&
        global_material_data_buffer_ == editor_material_buffer_ && id < editor_material_count_) {
        if (id == 0) return (u64(editor_material_revision_) << 32) | 1u;
        if (id >= content_material_textures_.size() || !content_material_textures_[id]) return 0;
        // A caller may bind another atlas while retaining the material SSBO.
        const auto& textures = *content_material_textures_[id];
        if ((textures[0] != u32_invalid_id && albedo_texture_array_ != editor_albedo_array_) ||
            (textures[1] != u32_invalid_id && normal_texture_array_ != editor_normal_array_) ||
            (textures[2] != u32_invalid_id && orm_texture_array_ != editor_orm_array_)) return 0;
        return (u64(editor_material_revision_) << 32) | (u64(id) + 1);
    }
    const auto it = surface_bake_materials_.find(id);
    return it == surface_bake_materials_.end() || it->second.lifetime.expired() ? 0 : it->second.instance->GetWorldBounceSourceDigest();
}

u64 GPUDrivenDrawPipeline::GetSurfaceBakeMaterialDigest(u32 id) const {
    const auto it = surface_bake_materials_.find(id);
    return it == surface_bake_materials_.end() || it->second.lifetime.expired() ? 0 : it->second.instance->GetSurfaceBakeDigest();
}

// Keep the displaced attachments alive while creating replacements. This also
// keeps resource handles distinct for consumers that cache texture bindings.
struct GPUDrivenDrawPipeline::RasterTargets {
    rhi::RenderPassDesc base;
    rhi::RenderPassHandle visibilityPass{rhi::handles::INVALID_RENDER_PASS};
    rhi::RenderPassDesc visibilityDesc, emissionDesc;
    rhi::ResourceHandle splitDepth{rhi::handles::INVALID_RESOURCE};
    rhi::RenderPassHandle finalPass{rhi::handles::INVALID_RENDER_PASS};
    rhi::RenderPassHandle surfacePass{rhi::handles::INVALID_RENDER_PASS};
    rhi::ResourceHandle visibility{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle depth{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle albedo{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle normal{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle orm{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle velocity{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle emission{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle resolve{rhi::handles::INVALID_RESOURCE};

    void Swap(GPUDrivenDrawPipeline& draw) {
        std::swap(visibilityDesc, draw.visibility_pass_desc_);
        std::swap(emissionDesc, draw.surface_emission_pass_desc_);
        std::swap(splitDepth, draw.visibility_split_depth_);
        std::swap(base, draw.surface_base_pass_);
        std::swap(visibilityPass, draw.visibility_render_pass_);
        std::swap(finalPass, draw.final_render_pass_);
        std::swap(surfacePass, draw.surface_pass_);
        std::swap(visibility, draw.visibility_buffer_);
        std::swap(depth, draw.final_depth_texture_);
        std::swap(albedo, draw.gbuffer_albedo_texture_);
        std::swap(normal, draw.gbuffer_normal_texture_);
        std::swap(orm, draw.gbuffer_orm_texture_);
        std::swap(velocity, draw.gbuffer_velocity_texture_);
        std::swap(emission, draw.surface_emission_);
        std::swap(resolve, draw.resolve_output_texture_);
        draw.final_color_texture_ = draw.gbuffer_albedo_texture_;
    }

    void Release(rhi::RHIDeviceBase& device) const {
        for (auto pass : {visibilityPass, finalPass, surfacePass})
            if (pass != rhi::handles::INVALID_RENDER_PASS) device.DestroyRenderPass(pass);
        for (auto texture : {splitDepth, visibility, depth, albedo, normal, orm, velocity, emission, resolve})
            if (texture != rhi::handles::INVALID_RESOURCE) device.DestroyTexture(texture);
    }
};

bool GPUDrivenDrawPipeline::Resize(u32 width, u32 height) {
    using namespace rhi;
    if (!initialized_ || !width || !height) return false;
    if (visibility_config_.width == width && visibility_config_.height == height) return true;

    RasterTargets previous;
    previous.Swap(*this);
    const auto config = visibility_config_;
    visibility_config_.width = width;
    visibility_config_.height = height;
    if ((previous.visibility != handles::INVALID_RESOURCE && !CreateVisibilityTexture()) ||
        (previous.resolve != handles::INVALID_RESOURCE && !CreateResolveOutput()) ||
        !CreateRenderPasses() || (previous.surfacePass != handles::INVALID_RENDER_PASS && !CreateSurfacePass())) {
        previous.Swap(*this);
        previous.Release(*device_);
        visibility_config_ = config;
        return false;
    }

    previous.Release(*device_);
    for (auto& frame : frame_resources_) frame.resolve_inputs = {};
    RestoreFrameHistory({});
    results_ = {};
    return true;
}

// Called before the first submission on setup failure, or after the owner has
// drained the last submission at shutdown. Layouts and sets use normal RHI GC.
void GPUDrivenDrawPipeline::DestroyPipelineResources() {
    using namespace rhi;
    for (auto& frame : frame_resources_) {
        for (auto set : {frame.global_draw_descriptor_set, frame.visibility_descriptor_set, frame.global_draw_descriptor_set_pass2,
                         frame.visibility_descriptor_set_pass2, frame.resolve_set})
            if (set != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(set);
        for (auto* sets : {&frame.extra_visibility_sets, &frame.extra_draw_sets})
            for (auto set : *sets) device_->DestroyDescriptorSet(set);
        for (auto buffer : {frame.camera_constants_buffer, frame.visibility_cb, frame.camera_constants_buffer_pass2,
                            frame.visibility_cb_pass2, frame.resolve_constants})
            if (buffer != handles::INVALID_RESOURCE) device_->DestroyBuffer(buffer);
    }
    frame_resources_.clear();

    // The solid, wireframe and WorldSurface PSOs share a single draw layout.
    // DestroyPipeline also unregisters shader dependencies on Vulkan and Metal.
    for (auto* pipeline : {&opaque_surface_pipeline_, &opaque_pipeline_, &shaded_surface_pipeline_, &shaded_pipeline_,
                           &surface_pipeline_, &draw_pipeline_wireframe_, &draw_pipeline_,
                           &visibility_mask_pipeline_, &visibility_pipeline_, &binning_pipeline_, &resolve_pipeline_}) {
        if (*pipeline != handles::INVALID_PIPELINE) device_->DestroyPipeline(*pipeline);
        *pipeline = handles::INVALID_PIPELINE;
    }
    for (auto* layout : {&draw_pipeline_layout_, &visibility_pipeline_layout_,
                         &binning_pipeline_layout_, &resolve_pipeline_layout_}) {
        if (*layout != handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(*layout);
        *layout = handles::INVALID_PIPELINE_LAYOUT;
    }
    for (auto* layout : {&draw_descriptor_layout_, &visibility_descriptor_set_layout_,
                         &binning_descriptor_layout_, &resolve_descriptor_layout_, &global_descriptor_layout_}) {
        if (*layout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(*layout);
        *layout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    for (auto* shader : {&surface_base_pipeline_.vertexShader, &surface_base_pipeline_.pixelShader,
                         &shaded_vs_, &shaded_fs_, &shaded_surface_fs_, &opaque_fs_, &opaque_surface_fs_,
                         &surface_fs_, &visibility_vs_, &visibility_fs_, &visibility_mask_vs_, &visibility_mask_fs_,
                         &binning_shader_, &resolve_shader_}) {
        if (*shader != handles::INVALID_SHADER) device_->DestroyShader(*shader);
        *shader = handles::INVALID_SHADER;
    }
    surface_base_pipeline_ = {};
    RasterTargets targets;
    targets.Swap(*this);
    targets.Release(*device_);
    if (resolve_sampler_ != handles::INVALID_SAMPLER) device_->DestroySampler(resolve_sampler_);
    resolve_sampler_ = handles::INVALID_SAMPLER;
    resolve_slot_ = 0;
}

std::array<rhi::ResourceHandle, 3> GPUDrivenDrawPipeline::TextureArrays(u32 pages) const {
    return {pages & 1 ? extra_arrays_[0] : albedo_texture_array_,
            pages & 2 ? extra_arrays_[1] : normal_texture_array_,
            pages & 4 ? extra_arrays_[2] : orm_texture_array_};
}

void GPUDrivenDrawPipeline::ReleaseEditorArrays() {
    for (auto texture : {editor_albedo_array_, editor_normal_array_, editor_orm_array_,
                         extra_arrays_[0], extra_arrays_[1], extra_arrays_[2]})
        if (texture != rhi::handles::INVALID_RESOURCE) device_->DestroyTexture(texture);
    editor_albedo_array_ = editor_normal_array_ = editor_orm_array_ = rhi::handles::INVALID_RESOURCE;
    extra_arrays_.fill(rhi::handles::INVALID_RESOURCE);
    paged_materials_ = false;
}

void GPUDrivenDrawPipeline::ReleaseMaterialBindings() {
    if (editor_material_buffer_ != rhi::handles::INVALID_RESOURCE)
        device_->DestroyBuffer(editor_material_buffer_);
    editor_material_buffer_ = global_material_data_buffer_ = rhi::handles::INVALID_RESOURCE;
    placeholder_textures_layout_done_ = false;
    auto& defaults = material_defaults_;
    ReleaseEditorArrays();
    for (auto texture : {defaults.albedo, defaults.normal, defaults.orm}) {
        if (texture != rhi::handles::INVALID_RESOURCE) device_->DestroyTexture(texture);
    }
    if (defaults.sampler != rhi::handles::INVALID_SAMPLER)
        device_->DestroySampler(defaults.sampler);
    editor_array_layers_.fill(32);
    content_layers_reserved_ = false;
    defaults = {};
    SetTextureArrays(defaults.albedo, defaults.normal, defaults.orm, defaults.sampler);
}

void GPUDrivenDrawPipeline::Shutdown() {
    content_material_textures_.clear();
    editor_surfaces_.assign(1, nullptr);
    editor_material_words_.clear();
    editor_alpha_clip_ = false;
    editor_next_texture_layer_.fill(1);
    editor_material_count_ = 1;
    editor_array_layers_.fill(32);
    content_layers_reserved_ = false;
    surface_bake_materials_.clear();
    if (!initialized_) return;

    // std::cout << "[GPUDrivenDrawPipeline] Shutting down..." << std::endl;

    // Cleanup resources
    if (device_) {
        ShutdownCardCaptureResources();
        ShutdownReflectionResources();
        DestroyStage3DynamicUbo();
        DestroyPipelineResources();

        // Destroy single buffers
        if (bin_data_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(bin_data_buffer_);
        if (bin_counter_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(bin_counter_buffer_);
        if (indirect_draw_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(indirect_draw_buffer_);
        
        DestroyGlobalGeometryBuffers();
        if (editor_material_buffer_ != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(editor_material_buffer_);
        }
        global_material_data_buffer_ = rhi::handles::INVALID_RESOURCE;
        editor_material_buffer_ = rhi::handles::INVALID_RESOURCE;
        // Destroy test geometry buffers
        if (vertex_position_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(vertex_position_buffer_);
        if (vertex_normal_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(vertex_normal_buffer_);
        if (vertex_uv_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(vertex_uv_buffer_);
        if (index_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(index_buffer_);
        
        world_surface_table_ = rhi::handles::INVALID_RESOURCE;

        DestroyEditorCopyPipeline();

        ReleaseMaterialBindings();

        // Cleanup shadow resources
        ShutdownShadowResources();
    }

    // This singleton survives pipeline recreation. A fresh raster generation
    // must not consume the last view's velocity, jitter policy or raster ID.
    has_prev_frame_ = false;
    geometry_signature_ = 0;
    prev_view_matrix_ = {};
    prev_proj_matrix_ = {};
    jitter_enabled_ = false;
    prev_jitter_ = {0.0f, 0.0f};
    last_raster_jitter_ndc_ = {0.0f, 0.0f};
    last_raster_jitter_frame_ = ~u32(0);
    initialized_ = false;
}

bool GPUDrivenDrawPipeline::CreateVisibilityTexture() {
    // Create visibility buffer
    rhi::TextureDesc visibilityDesc{};
    visibilityDesc.size = { visibility_config_.width, visibility_config_.height, 1 };
    visibilityDesc.format = visibility_config_.format;
    // T4.6.5 part 22: RenderTarget for Stage2 color attachment + CopySource for test readback.
    visibilityDesc.usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource
                         | rhi::TextureUsage::RenderTarget | rhi::TextureUsage::CopySource;

    visibility_buffer_ = device_->CreateTexture(visibilityDesc);
    return visibility_buffer_ != rhi::handles::INVALID_RESOURCE;
}

bool GPUDrivenDrawPipeline::CreateResolveOutput() {
    rhi::TextureDesc resolveOutputDesc{};
    resolveOutputDesc.size = { visibility_config_.width, visibility_config_.height, 1 };
    resolveOutputDesc.format = rhi::DataFormat::RGBA8_UNorm;
    // T4.6.5 part 20: UnorderedAccess for imageStore + CopySource for test readback.
    resolveOutputDesc.usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopySource;
    resolve_output_texture_ = device_->CreateTexture(resolveOutputDesc);
    return resolve_output_texture_ != rhi::handles::INVALID_RESOURCE;
}

bool GPUDrivenDrawPipeline::CreateResources() {
    // std::cout << "[GPUDrivenDrawPipeline] Creating resources..." << std::endl;

    // Create bin data buffer
    rhi::BufferDesc binBufferDesc{};
    binBufferDesc.size = binning_config_.max_bins_per_frame * sizeof(u32) * binning_config_.max_clusters_per_bin;
    binBufferDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::Indirect);
    binBufferDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;

    bin_data_buffer_ = device_->CreateBuffer(binBufferDesc);
    if (bin_data_buffer_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create bin data buffer" << std::endl;
        return false;
    }

    // Create bin counter buffer
    rhi::BufferDesc binCounterDesc{};
    binCounterDesc.size = sizeof(u32) * binning_config_.max_bins_per_frame;
    binCounterDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferDst);
    binCounterDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;

    bin_counter_buffer_ = device_->CreateBuffer(binCounterDesc);
    if (bin_counter_buffer_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create bin counter buffer" << std::endl;
        return false;
    }

    // Stage 2 is optional at initialization. Resize must preserve it once present.
    if (device_->GetPlatform() != rhi::RHIPlatform::Dawn && !CreateVisibilityTexture()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Visibility buffer unavailable" << std::endl;
    }

    // Create indirect draw buffer
    rhi::BufferDesc indirectDesc{};
    indirectDesc.size = sizeof(u32) * 5 * binning_config_.max_bins_per_frame; // 5 params per draw
    indirectDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Indirect | rhi::BufferUsageFlags::Storage);
    indirectDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;

    indirect_draw_buffer_ = device_->CreateBuffer(indirectDesc);
    if (indirect_draw_buffer_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create indirect draw buffer" << std::endl;
        return false;
    }

    // Create camera constants buffer (Triple Buffered)
    frame_resources_.resize(3);
    for (int i = 0; i < 3; ++i) {
        rhi::BufferDesc constantsDesc{};
        constantsDesc.size = 368; // sizeof(DrawConstants) with prev matrices + TAA jitter
        constantsDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDst);
        constantsDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic; // Updated every frame

        frame_resources_[i].camera_constants_buffer = device_->CreateBuffer(constantsDesc);
        if (frame_resources_[i].camera_constants_buffer == rhi::handles::INVALID_RESOURCE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create camera constants buffer for frame " << i << std::endl;
            return false;
        }
        
        // Create Descriptor Set for this frame
        // Note: Descriptor Layout must be created before this!
        // We will do this in CreateDescriptorSets() instead
    }

    // 🎨 NEW: Create texture sampler
    rhi::SamplerDesc samplerDesc{};
    samplerDesc.comparisonFunc = rhi::ComparisonFunc::Never;
    samplerDesc.minFilter = rhi::FilterMode::Linear;
    samplerDesc.magFilter = rhi::FilterMode::Linear;
    samplerDesc.mipFilter = rhi::FilterMode::Linear;
    samplerDesc.addressU = rhi::TextureAddressMode::Wrap;
    samplerDesc.addressV = rhi::TextureAddressMode::Wrap;
    samplerDesc.addressW = rhi::TextureAddressMode::Wrap;
    samplerDesc.maxLod = 100.0f;
    material_defaults_.sampler = texture_sampler_ = device_->CreateSampler(samplerDesc);

    if (texture_sampler_ == rhi::handles::INVALID_SAMPLER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create texture sampler" << std::endl;
        return false;
    }

    // 🎨 NEW: Create placeholder texture arrays (1x1 white textures for now)
    // TODO: Replace with real texture arrays from material data
    rhi::TextureDesc textureArrayDesc{};
    textureArrayDesc.size = { 1, 1, 1 };  // 1x1 texture
    textureArrayDesc.arraySize = 1;        // Array size = 1 (will be increased when real textures are loaded)
    textureArrayDesc.mipLevels = 1;
    textureArrayDesc.format = rhi::DataFormat::RGBA8_UNorm;
    textureArrayDesc.type = rhi::TextureType::Texture2DArray;
    textureArrayDesc.usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopyDest;
    textureArrayDesc.memoryUsage = rhi::GPUMemoryUsage::Static;

    // Create albedo texture array
    material_defaults_.albedo = albedo_texture_array_ = device_->CreateTexture(textureArrayDesc);
    if (albedo_texture_array_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create albedo texture array" << std::endl;
        return false;
    }

    // Create normal texture array
    material_defaults_.normal = normal_texture_array_ = device_->CreateTexture(textureArrayDesc);
    if (normal_texture_array_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create normal texture array" << std::endl;
        return false;
    }

    // Create ORM texture array
    material_defaults_.orm = orm_texture_array_ = device_->CreateTexture(textureArrayDesc);
    if (orm_texture_array_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create ORM texture array" << std::endl;
        return false;
    }

    // 🎨 NOTE: Texture arrays are currently placeholder (1x1)
    // TODO: Initialize with white color or upload actual texture data
    // For now, textures will use default values

    // Material data buffer: if no caller wired one up via SetMaterialDataBuffer,
    // allocate a small default SSBO so binding 9 isn't VK_NULL_HANDLE. Without this,
    // vkUpdateDescriptorSets + vkCmdDrawIndirect both fire validation errors
    // (VUID-VkWriteDescriptorSet-descriptorType-00330 + VUID-vkCmdDraw-None-02749).
    // [PassDebugView 排查] 旧实现是 16B 全零 → 记录 0 的 albedo_tint 读出
    // (0,0,0) → 无材质实体 albedo 全黑。填成一条"无纹理白模"记录
    // （纹理 idx=0xFFFFFFFF→采样回退白，tint=1.0），语义对齐
    // CreateDefaultMaterial 的未纹理化默认材质。
    if (global_material_data_buffer_ == rhi::handles::INVALID_RESOURCE) {
        rhi::BufferDesc matDesc{};
        matDesc.size = 48; // 12 words × u32，与 GPUDrivenDraw.metal 的 material_base 步长一致
        matDesc.type = rhi::BufferType::Structured;
        matDesc.bindFlags = static_cast<u32>(rhi::BufferUsageFlags::Storage);
        // Metal 上 Static→Private，contents() 为 null，MapBuffer 写入静默丢失
        //（对齐 GPUMaterialRegistry 的 Unknown=Shared 做法）
        matDesc.memoryUsage = device_->GetPlatform() == rhi::RHIPlatform::Metal
                                  ? rhi::GPUMemoryUsage::Unknown
                                  : rhi::GPUMemoryUsage::Dynamic;
        matDesc.name = "GPUDrivenDrawPipeline_default_material_data";
        global_material_data_buffer_ = device_->CreateBuffer(matDesc);
        if (global_material_data_buffer_ != rhi::handles::INVALID_RESOURCE) {
            const u32 default_words[12] = {
                0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,          // albedo/normal/orm 纹理 idx：无效
                0x3F800000u, 0x3F800000u, 0x3F800000u,          // albedo_tint = (1,1,1)
                0u,          0x3F800000u, 0x3F800000u,          // metallic=0, roughness=1, normal_scale=1
                0x3F800000u, 0x3F800000u, 0u,                   // uv_scale=(1,1), flags=0
            };
            // [PassDebugView 排查] 默认记录必须同时进入 editor_material_words_，
            // 否则 RegisterEditorMaterial 重建缓冲时记录 0（白模）丢失 →
            // 未绑材质实体读到错误记录（此前表现为 albedo 全黑/洋红）。
            void* mapped = device_->MapBuffer(global_material_data_buffer_);
            if (!mapped) {
                device_->DestroyBuffer(global_material_data_buffer_);
                global_material_data_buffer_ = rhi::handles::INVALID_RESOURCE;
                return false;
            }
            std::memcpy(mapped, default_words, sizeof(default_words));
            device_->UnmapBuffer(global_material_data_buffer_);
            editor_material_words_.assign(std::begin(default_words), std::end(default_words));
            editor_material_buffer_ = global_material_data_buffer_;
            ++editor_material_revision_;
        } else {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create default material data buffer" << std::endl;
            return false;
        }
    }

    // std::cout << "[GPUDrivenDrawPipeline] Resources created successfully" << std::endl;
    return true;
}

// ============================================================================
// [PassDebugView 排查] 编辑器材质注册（GPUMaterialRegistry 未接入前的轻量路径）
// ============================================================================
// 把内容系统纹理 blit 进编辑器纹理数组的新层，追加一条 MaterialData 记录
//（与 GPUDrivenDraw.metal 的 12-word 布局一致），返回记录索引。
// 记录 0/层 0 保留给无纹理白模默认；首个注册材质 = 1。
void GPUDrivenDrawPipeline::DestroyEditorCopyPipeline() {
    if (editor_copy_pipeline_ != rhi::handles::INVALID_PIPELINE) device_->DestroyPipeline(editor_copy_pipeline_);
    if (editor_copy_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(editor_copy_layout_);
    if (editor_copy_dsl_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) device_->DestroyDescriptorSetLayout(editor_copy_dsl_);
    if (editor_copy_sampler_ != rhi::handles::INVALID_SAMPLER) device_->DestroySampler(editor_copy_sampler_);
    editor_copy_pipeline_ = rhi::handles::INVALID_PIPELINE;
    editor_copy_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    editor_copy_dsl_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    editor_copy_sampler_ = rhi::handles::INVALID_SAMPLER;
}

bool GPUDrivenDrawPipeline::EnsureEditorCopyPipeline() {
    if (editor_copy_pipeline_ != rhi::handles::INVALID_PIPELINE) return true;

    auto vs = LoadShaderBytecode("EditorTextureCopy", "editor_texture_copy_vs", device_);
    auto fs = LoadShaderBytecode("EditorTextureCopy", "editor_texture_copy_fs", device_);
    if (vs.empty() || fs.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] EditorTextureCopy shader missing" << std::endl;
        return false;
    }
    rhi::ShaderHandle vsh = device_->CreateShader(vs.data(), vs.size(), rhi::ShaderStage::Vertex, "editor_texture_copy_vs");
    rhi::ShaderHandle fsh = device_->CreateShader(fs.data(), fs.size(), rhi::ShaderStage::Pixel, "editor_texture_copy_fs");
    if (vsh == rhi::handles::INVALID_SHADER || fsh == rhi::handles::INVALID_SHADER) {
        if (vsh != rhi::handles::INVALID_SHADER) device_->DestroyShader(vsh);
        if (fsh != rhi::handles::INVALID_SHADER) device_->DestroyShader(fsh);
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] EditorTextureCopy shader creation failed" << std::endl;
        return false;
    }

    rhi::DescriptorSetLayoutBinding bindings[3]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = rhi::DescriptorType::SampledImage;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = rhi::ShaderStage::Pixel;
    // Metal：纹理与 sampler 是独立命名空间。shader 声明 src_sampler
    // [[sampler(0)]]——sampler 必须落在 sampler 索引 0（DSL binding 号
    // 直接映射 Metal 索引，此前放 binding 1 → 采样器跑到索引 1，
    // shader 读 sampler(0) 落空：真机校验断言+拷贝黑屏）。
    bindings[1].binding = device_->GetPlatform() == rhi::RHIPlatform::Metal ? 0u : 1u;
    bindings[1].descriptorType = rhi::DescriptorType::Sampler;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = rhi::ShaderStage::Pixel;
    bindings[2].binding = 2;
    bindings[2].descriptorType = rhi::DescriptorType::UniformBuffer;
    bindings[2].descriptorCount = 1;
    bindings[2].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel; // FS 读 uv_scale
    rhi::DescriptorSetLayoutDesc dslDesc{};
    dslDesc.bindingCount = 3;
    dslDesc.bindings = bindings;
    editor_copy_dsl_ = device_->CreateDescriptorSetLayout(dslDesc);

    rhi::PipelineLayoutDesc layoutDesc{};
    if (editor_copy_dsl_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        layoutDesc.setLayoutCount = 1;
        layoutDesc.setLayouts = &editor_copy_dsl_;
        editor_copy_layout_ = device_->CreatePipelineLayout(layoutDesc);
    }

    rhi::GraphicsPipelineDesc pso{};
    pso.vertexShader = vsh;
    pso.pixelShader = fsh;
    pso.layout = editor_copy_layout_;
    pso.renderTargetCount = 1;
    pso.renderTargetFormats[0] = rhi::DataFormat::RGBA8_UNorm;
    pso.enableDepthTest = false;
    pso.enableBlend = false;
    pso.cullMode = rhi::CullMode::None; // 全屏三角形，默认 Back 会把它整个剔掉
    if (editor_copy_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT)
        editor_copy_pipeline_ = device_->CreateGraphicsPipeline(pso);
    device_->DestroyShader(vsh);
    device_->DestroyShader(fsh);
    if (editor_copy_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        DestroyEditorCopyPipeline();
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] EditorTextureCopy pipeline creation failed" << std::endl;
        return false;
    }

    rhi::SamplerDesc samp{};
    samp.comparisonFunc = rhi::ComparisonFunc::Never;
    samp.minFilter = rhi::FilterMode::Linear;
    samp.magFilter = rhi::FilterMode::Linear;
    samp.mipFilter = rhi::FilterMode::Point;
    samp.addressU = rhi::TextureAddressMode::Clamp;
    samp.addressV = rhi::TextureAddressMode::Clamp;
    samp.addressW = rhi::TextureAddressMode::Clamp;
    editor_copy_sampler_ = device_->CreateSampler(samp);
    if (editor_copy_sampler_ == rhi::handles::INVALID_SAMPLER) {
        DestroyEditorCopyPipeline();
        return false;
    }
    return true;
}

rhi::ResourceHandle GPUDrivenDrawPipeline::CreateEditorArrayLayerView(rhi::ResourceHandle array, u32 layer) {
    rhi::TextureViewDesc desc{};
    desc.texture = array;
    desc.viewType = rhi::TextureType::Texture2D;
    desc.format = rhi::DataFormat::RGBA8_UNorm;
    desc.mostDetailedMip = 0;
    desc.mipCount = 1;
    desc.firstArraySlice = layer;
    desc.arraySize = 1;
    return device_->CreateTextureView(desc);
}

bool GPUDrivenDrawPipeline::EditorBlitToLayer(rhi::ResourceHandle src, rhi::RenderPassHandle pass,
                                              float uv_scale_x, float uv_scale_y,
                                              rhi::ResourceHandle dst_layer_view,
                                              rhi::ResourceHandle mip_array, u32 layer) {
    // 缩放常量
    rhi::BufferDesc cbDesc{};
    cbDesc.size = 16;
    cbDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Uniform);
    cbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
    rhi::ResourceHandle scaleCB = device_->CreateBuffer(cbDesc);
    if (scaleCB == rhi::handles::INVALID_RESOURCE) return false;
    float v[4] = { uv_scale_x, uv_scale_y, 0.f, 0.f };
    if (!device_->UpdateBufferData(scaleCB, v, sizeof(v), 0)) {
        device_->DestroyBuffer(scaleCB);
        return false;
    }

    // 描述符集
    rhi::DescriptorSetHandle ds = device_->CreateDescriptorSet({ editor_copy_dsl_ });
    if (ds == rhi::handles::INVALID_DESCRIPTOR_SET) { device_->DestroyBuffer(scaleCB); return false; }
    rhi::DescriptorBufferInfo cbInfo{ scaleCB, 0, ~0ULL };
    rhi::DescriptorImageInfo imgInfo{ editor_copy_sampler_, src, rhi::ResourceState::ShaderResource };
    rhi::WriteDescriptorSet writes[3]{};
    writes[0].dstSet = ds; writes[0].dstBinding = 0; writes[0].descriptorCount = 1;
    writes[0].descriptorType = rhi::DescriptorType::SampledImage; writes[0].imageInfo = &imgInfo;
    rhi::DescriptorImageInfo sampInfo{ editor_copy_sampler_, src, rhi::ResourceState::ShaderResource };
    writes[1].dstSet = ds; writes[1].dstBinding = device_->GetPlatform() == rhi::RHIPlatform::Metal ? 0u : 1u; writes[1].descriptorCount = 1;
    writes[1].descriptorType = rhi::DescriptorType::Sampler; writes[1].imageInfo = &sampInfo;
    writes[2].dstSet = ds; writes[2].dstBinding = 2; writes[2].descriptorCount = 1;
    writes[2].descriptorType = rhi::DescriptorType::UniformBuffer; writes[2].bufferInfo = &cbInfo;
    device_->UpdateDescriptorSets(3, writes);

    rhi::CommandBufferHandle cbh = device_->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
    if (cbh == rhi::handles::INVALID_COMMAND_BUFFER) {
        device_->DestroyDescriptorSet(ds);
        device_->DestroyBuffer(scaleCB);
        return false;
    }
    rhi::RHICommandBuffer* cmd = rhi::GetCommandBuffer(cbh);
    bool ok = false;
    if (cmd && cmd->Initialize() && cmd->Begin()) {
        cmd->BeginRenderPass(pass);
        cmd->SetViewport({ {0,0}, {1024.f, 1024.f}, 0.f, 1.f });
        cmd->SetScissor({ {0,0}, {1024, 1024} });
        cmd->BindGraphicsPipeline(editor_copy_pipeline_);
        rhi::DescriptorSetHandle dsHandles[] = { ds };
        cmd->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, editor_copy_layout_, 0, 1, dsHandles, 0, nullptr);
        cmd->Draw(3, 0, 1, 0); // vertexCount=3, startVertex=0, instanceCount=1, startInstance=0
        cmd->EndRenderPass();
        // R24：层 blit 写后把目标层（view 句柄；D3D12 经 view→源重映射落到
        // 材质数组本体的对应子资源）转回 ShaderResource。层 blit 可发生在
        // 任意注册时机（编辑器运行期注册材质时），不能依赖 Execute 首帧的
        // 一次性数组 barrier（placeholder_textures_layout_done_）——运行期
        // 注册时该 barrier 已消耗，层会滞留 RenderTarget 态被采样（D3D12
        // 写类态不自动衰减）。Vulkan/Metal 端为幂等/合法转换，语义安全。
        if (dst_layer_view != rhi::handles::INVALID_RESOURCE) {
            rhi::ResourceBarrier toSRV{};
            toSRV.resource = dst_layer_view;
            toSRV.beforeState = rhi::ResourceState::RenderTarget;
            toSRV.afterState = rhi::ResourceState::ShaderResource;
            toSRV.subresource = rhi::RHI_ALL_SUBRESOURCES;
            cmd->InsertBarrier(&toSRV, 1);
        }
        bool generated = true;
#if defined(ENABLE_VULKAN) && ENABLE_VULKAN
        if (mip_array != rhi::handles::INVALID_RESOURCE) {
            generated = rhi::vulkan::GenerateAlbedoMipLayer(static_cast<rhi::VulkanDevice&>(*device_),
                static_cast<rhi::VulkanCommandBuffer&>(*cmd), mip_array, layer);
            if (!generated)
                PRIMAL_LOG_STREAM(Error, "Render") << "[MaterialArrays] albedo mip generation failed, layer=" << layer;
        }
#else
        (void)mip_array;
        (void)layer;
#endif
        rhi::QueueSubmitInfo submit{};
        submit.cmdBuffer = cbh;
        ok = cmd->End() && generated && device_->Submit(submit);
    }
    device_->DestroyCommandBuffer(cbh);
    device_->DestroyBuffer(scaleCB);
    device_->DestroyDescriptorSet(ds);
    return ok;
}

bool GPUDrivenDrawPipeline::BeginWorldMaterials(const std::array<u32, 3>& counts) {
    if (!device_ || !initialized_ || editor_material_words_.size() < 12 ||
        global_material_data_buffer_ != editor_material_buffer_) return false;

    // Reject unsupported plans before retiring the current arrays and layer limits.
    constexpr u32 maxTexturesPerRole = 257;
    if (*std::max_element(counts.begin(), counts.end()) > maxTexturesPerRole) return false;

    // Called only before the first injection or after the old world's GPU
    // drain and proxy removal. Content IDs are not reused across reloads.
    ReleaseEditorArrays();
    const auto& defaults = material_defaults_;
    SetTextureArrays(defaults.albedo, defaults.normal, defaults.orm, defaults.sampler);
    placeholder_textures_layout_done_ = false;
    RegisterWorldSurfaceTable(rhi::handles::INVALID_RESOURCE, false, 0, 0);
    content_material_textures_.clear();
    editor_surfaces_.assign(1, nullptr);
    editor_material_words_.resize(12); // row zero is the same in every SSBO
    editor_alpha_clip_ = false;
    editor_material_count_ = 1;
    ++editor_material_revision_;
    editor_next_texture_layer_.fill(1);
    editor_array_layers_.fill(32);
    content_layers_reserved_ = false;
    // An empty plan restores the ordinary path on return to an older scene.
    if (counts == std::array<u32, 3>{}) return true;

    for (size_t i = 0; i < counts.size(); ++i) editor_array_layers_[i] = counts[i] + 1;
    // Use the portable 256-layer ceiling on the backends that record
    // bounded draws. Other paths keep their original single binding.
    const auto api = device_->GetPlatform();
    if (visibility_config_.player_world_materials &&
        (api == rhi::RHIPlatform::Metal || api == rhi::RHIPlatform::Vulkan) &&
        *std::max_element(counts.begin(), counts.end()) > kPageTextures)
        paged_materials_ = true;
    content_layers_reserved_ = true;
    return true;
}

u32 GPUDrivenDrawPipeline::RegisterContentMaterial(const std::array<u32, 3>& textureIds,
                                                   std::shared_ptr<const WorldSurfaceMaterial> surface,
                                                   bool hasTangentFrame) {
    std::array<rhi::ResourceHandle, 3> handles;
    bool resolved = true;
    bool textured = false;
    for (size_t i = 0; i < textureIds.size(); ++i) {
        handles[i] = rhi::handles::INVALID_RESOURCE;
        if (textureIds[i] == id::invalid_id) continue;
        handles[i] = content::get_rhi_texture_handle(textureIds[i]);
        resolved &= handles[i] != rhi::handles::INVALID_RESOURCE;
        textured |= handles[i] != rhi::handles::INVALID_RESOURCE;
    }
    if (!textured && !surface) return 0;
    const u32 albedoFlags = content::get_texture_flags(textureIds[0]);
    u32 flags = 0;
    if (albedoFlags & content::texture_flags::inverse_emission_mask)
        flags = GPUMaterialRegistry::kMaterialEmissionMaskFlag;
    else if (albedoFlags & content::texture_flags::alpha_clip) {
        // A material without SMAT can use one shared mip-zero mask for all
        // passes. Avoid a second test against the resampled GBuffer array.
        auto cutout = visibility_config_.player_world_materials && !surface
            ? content::get_texture_cutout(textureIds[0]) : nullptr;
        if (cutout) surface = std::move(cutout);
        else flags = GPUMaterialRegistry::kMaterialAlphaClipFlag;
    }
    if (hasTangentFrame && textureIds[1] != id::invalid_id)
        flags |= GPUMaterialRegistry::kMaterialTangentFrameFlag;

    // Meshes can share baked textures while retaining independent emission and opacity.
    auto logicalLayer = [&](u32 material, size_t role) {
        const u32 layer = editor_material_words_[12 * material + role];
        return (MaterialPages(material) & (1u << role)) ? layer + kPageTextures : layer;
    };
    u32 existing = 0;
    std::array<u32, 3> layers{};
    if (resolved) {
        for (u32 i = 1; i < content_material_textures_.size(); ++i) {
            if (content_layers_reserved_ && content_material_textures_[i]) {
                for (size_t role = 0; role < 3; ++role)
                    if (textureIds[role] != id::invalid_id && (*content_material_textures_[i])[role] == textureIds[role])
                        layers[role] = logicalLayer(i, role);
            }
            if (content_material_textures_[i] != textureIds) continue;
            existing = i;
            // Placement follows texture identity. It is not a material property.
            const u32 properties = editor_material_words_[12 * existing + 11] & ~(7u << kPageShift);
            if (editor_surfaces_[existing] == surface && properties == flags)
                return existing;
        }
    }
    u32 materialId;
    if (existing) {
        materialId = AppendEditorMaterial(logicalLayer(existing, 0), logicalLayer(existing, 1),
                                          logicalLayer(existing, 2), std::move(surface), flags);
    } else {
        materialId = RegisterEditorMaterial(handles[0], handles[1], handles[2], std::move(surface), flags, layers);
    }
    // The untextured default returned above is valid. Failed registration
    // must not replace a planned or masked material with that default.
    if (!materialId && (content_layers_reserved_ ||
                        (visibility_config_.player_world_materials && WorldTextureMasksEnabled())))
        return id::invalid_id;
    if (resolved && materialId) {
        if (content_material_textures_.size() <= materialId) content_material_textures_.resize(size_t(materialId) + 1);
        content_material_textures_[materialId] = textureIds;
    }
    return materialId;
}

u32 GPUDrivenDrawPipeline::RegisterEditorMaterial(rhi::ResourceHandle albedo_tex,
                                                  rhi::ResourceHandle normal_tex,
                                                  rhi::ResourceHandle orm_tex,
                                                  std::shared_ptr<const WorldSurfaceMaterial> surface, u32 flags,
                                                  std::array<u32, 3> reusedLayers) {
    if (!device_) return 0;

    if (surface && albedo_tex == rhi::handles::INVALID_RESOURCE &&
        normal_tex == rhi::handles::INVALID_RESOURCE && orm_tex == rhi::handles::INVALID_RESOURCE) {
        for (u32 i = 1; i < editor_surfaces_.size(); ++i)
            if (editor_surfaces_[i] == surface && editor_material_words_[12*i] == u32_invalid_id &&
                editor_material_words_[12*i+1] == u32_invalid_id && editor_material_words_[12*i+2] == u32_invalid_id)
                return i;
        return AppendEditorMaterial(u32_invalid_id, u32_invalid_id, u32_invalid_id, std::move(surface), 0);
    }
    constexpr u32 kCanvas = 1024;
    if (editor_albedo_array_ == rhi::handles::INVALID_RESOURCE) {
        rhi::TextureDesc arr{};
        arr.mipLevels = 1;
        arr.format = rhi::DataFormat::RGBA8_UNorm;
        arr.type = rhi::TextureType::Texture2DArray;
        arr.usage = rhi::TextureUsage::ShaderResource | rhi::TextureUsage::CopyDest
                  | rhi::TextureUsage::RenderTarget;
        arr.memoryUsage = rhi::GPUMemoryUsage::Static;
        const auto baseUsage = arr.usage;
        // Keep the original three descriptor bindings per draw. Only the
        // roles that cross the page boundary allocate a second array.
        std::array<rhi::ResourceHandle, 6> arrays;
        arrays.fill(rhi::handles::INVALID_RESOURCE);
        rhi::ResourceBarrier barriers[6]{};
        u32 barrierCount = 0;
        u64 texelBytes = 0;
        u64 addedMipBytes = 0;
        auto allocate = [&](u32 index, u32 layers) {
            const u32 size = layers == 1 ? 1 : kCanvas;
            const bool mipmapped = world_albedo_mips_ && index % 3 == 0 && size > 1;
            arr.size = {size, size, 1};
            arr.arraySize = layers;
            arr.mipLevels = mipmapped ? std::bit_width(size) : 1u;
            arr.usage = mipmapped ? baseUsage | rhi::TextureUsage::CopySource : baseUsage;
            arrays[index] = device_->CreateTexture(arr);
            if (arrays[index] == rhi::handles::INVALID_RESOURCE) return false;
            u64 layerBytes = 0;
            for (u32 mip = 0; mip < arr.mipLevels; ++mip)
                layerBytes += u64(size >> mip) * (size >> mip) * 4;
            texelBytes += u64(layers) * layerBytes;
            if (mipmapped) {
                addedMipBytes += u64(layers) * (layerBytes - u64(size) * size * 4);
                PRIMAL_LOG_STREAM(Info, "Render") << "[WorldAlbedoMips] page=" << index / 3
                    << " layers=" << layers << " levels=" << arr.mipLevels << " texel_bytes_per_layer=" << layerBytes;
            }
            auto& b = barriers[barrierCount++];
            b.resource = arrays[index];
            b.beforeState = rhi::ResourceState::Unknown;
            b.afterState = rhi::ResourceState::ShaderResource;
            b.subresource = rhi::RHI_ALL_SUBRESOURCES;
            return true;
        };
        auto initialize = [&] {
            for (u32 i = 0; i < 3; ++i) {
                const auto layers = editor_array_layers_[i];
                const bool split = HasMaterialPages() && layers > kPageTextures + 1;
                if (!allocate(i, split ? kPageTextures + 1 : layers)) return false;
                if (split && !allocate(i + 3, layers - kPageTextures)) return false;
            }
            const auto handle = device_->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
            if (handle == rhi::handles::INVALID_COMMAND_BUFFER) return false;
            auto* cmd = rhi::GetCommandBuffer(handle);
            bool ready = false;
            if (cmd && cmd->Initialize() && cmd->Begin()) {
                cmd->InsertBarrier(barriers, barrierCount);
                rhi::QueueSubmitInfo submit{};
                submit.cmdBuffer = handle;
                ready = cmd->End() && device_->Submit(submit);
            }
            device_->DestroyCommandBuffer(handle);
            return ready;
        };
        if (!initialize()) {
            for (auto texture : arrays)
                if (texture != rhi::handles::INVALID_RESOURCE) device_->DestroyTexture(texture);
            return 0;
        }
        editor_albedo_array_ = arrays[0];
        editor_normal_array_ = arrays[1];
        editor_orm_array_ = arrays[2];
        std::copy_n(arrays.begin() + 3, 3, extra_arrays_.begin());
        PRIMAL_LOG_STREAM(Info, "Render") << "[MaterialArrays] arrays=" << barrierCount << " bytes=" << texelBytes
            << " albedo_extra_mip_bytes=" << addedMipBytes;
        SetTextureArrays(arrays[0], arrays[1], arrays[2], material_defaults_.sampler);
        placeholder_textures_layout_done_ = true;
    }

    auto copyLayer = [&](rhi::ResourceHandle source, rhi::ResourceHandle array, u32 role) {
        if (source == rhi::handles::INVALID_RESOURCE || reusedLayers[role]) return true;
        u32 layer = editor_next_texture_layer_[role];
        if (layer >= editor_array_layers_[role]) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Material array exhausted, role " << role << " layer " << layer;
            return false;
        }
        if (HasMaterialPages() && layer > kPageTextures) {
            layer -= kPageTextures;
            array = extra_arrays_[role];
        }
        if (!EnsureEditorCopyPipeline()) return false;
        rhi::ResourceHandle layerView = CreateEditorArrayLayerView(array, layer);
        if (layerView == rhi::handles::INVALID_RESOURCE) return false;

        rhi::RenderPassDesc passDesc{};
        rhi::RenderPassDesc::Attachment colorAtt{};
        colorAtt.texture = layerView;
        colorAtt.format = rhi::DataFormat::RGBA8_UNorm;
        colorAtt.loadOp = rhi::LoadAction::Clear;
        colorAtt.storeOp = rhi::StoreAction::Store;
        colorAtt.clearValue.color = math::v4{0.0f, 0.0f, 0.0f, 1.0f};
        passDesc.colorAttachments.push_back(colorAtt);
        passDesc.viewport.size.x = kCanvas;
        passDesc.viewport.size.y = kCanvas;
        passDesc.scissor.extent.x = kCanvas;
        passDesc.scissor.extent.y = kCanvas;
        rhi::RenderPassHandle copyPass = device_->CreateRenderPass(passDesc);
        if (copyPass == rhi::handles::INVALID_RENDER_PASS) {
            device_->DestroyTexture(layerView);
            return false;
        }

        const auto mipArray = world_albedo_mips_ && role == 0 ? array : rhi::handles::INVALID_RESOURCE;
        const bool copied = EditorBlitToLayer(source, copyPass, 1.0f, 1.0f, layerView, mipArray, layer);
        // Only the array is sampled afterwards. Retire the one-shot pass and its
        // attachment view, in order, once submitted commands have finished.
        device_->DestroyRenderPass(copyPass);
        device_->GetGarbageCollector().DeferredDestroy([device = device_, layerView]() {
            device->DestroyTexture(layerView);
        });
        return copied;
    };
    if (!copyLayer(albedo_tex, editor_albedo_array_, 0) || !copyLayer(normal_tex, editor_normal_array_, 1) ||
        !copyLayer(orm_tex, editor_orm_array_, 2)) return 0;

    // [PassDebugView 排查] 回读 albedo 层 4×4 像素验证拷贝落地；写 /tmp 文件
    //（open 启动的 .app stderr 不落盘，CLI 日志环被刷屏）。
    // R11: 该诊断块无条件 WaitIdle()→gc_.Flush()——它在 UpdateGeometryData
    //（Execute 期间）执行，主 command buffer 仍在录制，Flush 会把
    // EndRenderPass 延迟销毁的临时 framebuffer 提前释放，后续 barrier 录制
    // 进已失效 cmdbuf（十测 TestVulkanNaniteSmoke 420 条
    // InvalidCommandBuffer-VkFramebuffer destroyed 实锤）。默认关闭，
    // 仅 PRIMAL_NANITE_DIAG=1 时启用。
    if (const char* diag=std::getenv("PRIMAL_NANITE_DIAG"); diag && diag[0]=='1' &&
        albedo_tex != rhi::handles::INVALID_RESOURCE) {
        const u32 logical = reusedLayers[0] ? reusedLayers[0] : editor_next_texture_layer_[0];
        const bool extra = HasMaterialPages() && logical > kPageTextures;
        const u32 layer = extra ? logical - kPageTextures : logical;
        u32 sw{}, sh{};
        device_->GetTextureSize(albedo_tex, sw, sh);
        rhi::BufferDesc rbDesc{};
        rbDesc.size = 4 * 4 * 4;
        rbDesc.bindFlags = (u32)(rhi::BufferUsageFlags::TransferDst);
        rbDesc.memoryUsage = rhi::GPUMemoryUsage::Readback;
        auto rb = device_->CreateBuffer(rbDesc);
        if (rb != rhi::handles::INVALID_RESOURCE) {
            rhi::BufferTextureCopyRegion rbRegion{};
            rbRegion.imageSubresource = { 0, layer, 1 };
            rbRegion.imageOffset = { 508, 508, 0 };  // 纹理中心区（Lion 中心非黑，可判别拷贝成败）
            rbRegion.imageExtent = { 4, 4, 1 };
            rhi::CommandBufferHandle cbh2 = device_->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
            if (cbh2 != rhi::handles::INVALID_COMMAND_BUFFER) {
                rhi::RHICommandBuffer* cmd2 = rhi::GetCommandBuffer(cbh2);
                if (cmd2 && cmd2->Initialize() && cmd2->Begin()) {
                    cmd2->CopyTextureToBuffer(extra ? extra_arrays_[0] : editor_albedo_array_, rb, &rbRegion, 1);
                    cmd2->End();
                    rhi::QueueSubmitInfo sub2{};
                    sub2.cmdBuffer = cbh2;
                    device_->Submit(sub2);
                }
                device_->DestroyCommandBuffer(cbh2);
            }
            device_->WaitIdle();
            if (const u8* px = static_cast<const u8*>(device_->MapBuffer(rb))) {
                if (FILE* f = std::fopen("/tmp/primal_mat_diag.txt", "a")) {
                    std::fprintf(f, "[EditorMatDiag] layer=%u src=%ux%u px(0,0)=(%u,%u,%u,%u) px(1,1)=(%u,%u,%u,%u)\n",
                                 layer, sw, sh,
                                 (unsigned)px[0], (unsigned)px[1], (unsigned)px[2], (unsigned)px[3],
                                 (unsigned)px[4], (unsigned)px[5], (unsigned)px[6], (unsigned)px[7]);
                    std::fclose(f);
                }
                device_->UnmapBuffer(rb);
            }
            device_->DestroyBuffer(rb);
        }
    }

    const rhi::ResourceHandle sources[]{albedo_tex, normal_tex, orm_tex};
    auto layer = [&](size_t role) {
        if (sources[role] == rhi::handles::INVALID_RESOURCE) return u32_invalid_id;
        return reusedLayers[role] ? reusedLayers[role] : editor_next_texture_layer_[role];
    };
    const u32 id = AppendEditorMaterial(layer(0), layer(1), layer(2), std::move(surface), flags);
    if (id) {
        for (size_t role = 0; role < 3; ++role)
            if (!content_layers_reserved_ || (!reusedLayers[role] && sources[role] != rhi::handles::INVALID_RESOURCE))
                ++editor_next_texture_layer_[role];
    }
    return id;
}

u32 GPUDrivenDrawPipeline::AppendEditorMaterial(u32 albedo, u32 normal, u32 orm,
                                                std::shared_ptr<const WorldSurfaceMaterial> surface, u32 flags) {
    constexpr u32 oneBits = std::bit_cast<u32>(1.f);
    u32 words[12] = {
        albedo, normal, orm,
        oneBits, oneBits, oneBits,          // albedo_tint = (1,1,1)
        0u, oneBits, oneBits,               // metallic=0, roughness=1, normal_scale=1
        oneBits, oneBits, flags,            // uv_scale=(1,1)
    };
    // Keep each shader row at 48 bytes. The draw selects pages and the row
    // stores the corresponding layers, including for shared textures.
    u8 pages = 0;
    if (HasMaterialPages()) {
        for (u32 role = 0; role < 3; ++role) {
            if (words[role] == u32_invalid_id || words[role] <= kPageTextures) continue;
            words[role] -= kPageTextures;
            pages |= 1u << role;
        }
        words[11] |= u32(pages) << kPageShift;
    }
    auto packed = editor_material_words_;
    packed.insert(packed.end(), std::begin(words), std::end(words));
    auto sources = editor_surfaces_;
    sources.push_back(std::move(surface));
    const bool hasSurface = std::any_of(sources.begin(),sources.end(),[](const auto& m){ return bool(m); });
    if (hasSurface && !AppendWorldSurfaceMaterials(sources, packed)) {
        PRIMAL_LOG_STREAM(Error,"Render") << "Editor material table exceeds the storage buffer limit";
        return 0;
    }

    rhi::BufferDesc desc{};
    desc.size = packed.size() * sizeof(u32);
    desc.type = rhi::BufferType::Structured;
    desc.bindFlags = u32(rhi::BufferUsageFlags::Storage);
    desc.memoryUsage = device_->GetPlatform() == rhi::RHIPlatform::Metal
                         ? rhi::GPUMemoryUsage::Unknown : rhi::GPUMemoryUsage::Dynamic;
    desc.name = "GPUDrivenDrawPipeline_editor_material_data";
    const auto replacement = device_->CreateBuffer(desc);
    if (replacement == rhi::handles::INVALID_RESOURCE) return 0;
    auto* mapped = device_->MapBuffer(replacement);
    if (!mapped) { device_->DestroyBuffer(replacement); return 0; }
    std::memcpy(mapped, packed.data(), desc.size);
    device_->UnmapBuffer(replacement);
    if (editor_material_buffer_ != rhi::handles::INVALID_RESOURCE)
        device_->DestroyBuffer(editor_material_buffer_);
    editor_material_buffer_ = global_material_data_buffer_ = replacement;
    ++editor_material_revision_;
    editor_material_words_.insert(editor_material_words_.end(),std::begin(words),std::end(words));
    editor_alpha_clip_ |= (flags & GPUMaterialRegistry::kMaterialAlphaClipFlag) != 0;
    editor_surfaces_ = std::move(sources);
    const u32 id = editor_material_count_++;
    if (hasSurface) {
        const bool mask = std::any_of(editor_surfaces_.begin(), editor_surfaces_.end(),
                                      [](const auto& m){ return m && m->values.masked; });
        RegisterWorldSurfaceTable(replacement, mask, desc.size, editor_material_count_);
        SetMaterialDataBuffer(replacement);
    }

    return id;
}

// Optional Vulkan Player PSOs. Keep both original stages intact for debug,
// older packs and any failure. The four- and five-target variants share a VS.
void GPUDrivenDrawPipeline::TryCreateShadedRaster(const rhi::GraphicsPipelineDesc& base, bool surface) {
    using namespace rhi;
    if (device_->GetPlatform() != RHIPlatform::Vulkan || !visibility_config_.player_world_materials ||
        LegacyNormalSignsEnabled(device_)) return;
    if (const char* opt = std::getenv("PRIMAL_NANITE_SHADED"); opt && *opt == '0') return;

    const auto load = [&](const char* name, ShaderStage stage) {
        const char* entry = stage == ShaderStage::Vertex ? "gpu_driven_vertex_shader" : "gpu_driven_fragment_shader";
        // Never source optional modules from an unrelated working directory
        // when the selected Player bundle predates this specialization.
        if (const char* root = std::getenv("PRIMAL_SHADER_ROOT"); root && *root) {
            const auto file = utils::ShaderRegistry::GetNaniteShaderPath(RHIPlatform::Vulkan, name);
            std::error_code ec;
            if (!std::filesystem::is_regular_file(std::filesystem::path(root) / file, ec))
                return handles::INVALID_SHADER;
        }
        auto bytes = LoadShaderBytecode(name, entry, device_, true);
        if (bytes.size() < 20 || bytes.size() % 4) return handles::INVALID_SHADER;
        return device_->CreateShader(bytes.data(), bytes.size(), stage, entry);
    };
    if (!surface) {
        shaded_vs_ = load("GPUDrivenDrawWorldShaded.frag", ShaderStage::Vertex);
    }
    if (shaded_vs_ == handles::INVALID_SHADER) return;
    auto desc = base;
    desc.vertexShader = shaded_vs_;
    const auto create = [&](const char* name, ShaderHandle& shader, PipelineHandle& pipeline) {
        desc.pixelShader = load(name, ShaderStage::Pixel);
        if (desc.pixelShader == handles::INVALID_SHADER) return false;
        pipeline = device_->CreateGraphicsPipeline(desc);
        if (pipeline == handles::INVALID_PIPELINE) {
            device_->DestroyShader(desc.pixelShader);
            return false;
        }
        shader = desc.pixelShader;
        return true;
    };
    // Keep the general PSO resident for late material registration and old bundles.
    const char* shadedName = surface ? "GPUDrivenDrawWorldSurfaceShaded.frag" : "GPUDrivenDrawWorldShaded.frag";
    const char* opaqueName = surface ? "GPUDrivenDrawWorldSurfaceOpaque.frag" : "GPUDrivenDrawWorldOpaque.frag";
    if (world_albedo_mips_) {
        shadedName = surface ? "GPUDrivenDrawWorldSurfaceShadedMips.frag" : "GPUDrivenDrawWorldShadedMips.frag";
        opaqueName = surface ? "GPUDrivenDrawWorldSurfaceOpaqueMips.frag" : "GPUDrivenDrawWorldOpaqueMips.frag";
    }
    if (!create(shadedName,
                surface ? shaded_surface_fs_ : shaded_fs_, surface ? shaded_surface_pipeline_ : shaded_pipeline_))
        return;
    const bool opaque = create(opaqueName,
                               surface ? opaque_surface_fs_ : opaque_fs_,
                               surface ? opaque_surface_pipeline_ : opaque_pipeline_);
    PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteRaster] shaded PSO ready surface=" << surface
                                      << " opaque_available=" << opaque
                                      << " fragment=" << shadedName;
}

bool GPUDrivenDrawPipeline::EnsureWorldSurfaceRaster() {
    using namespace rhi;
    if (surface_pipeline_ != handles::INVALID_PIPELINE) return true;
    const auto platform = device_ ? device_->GetPlatform() : RHIPlatform::Unknown;
    if (!device_ || (platform != RHIPlatform::Vulkan && platform != RHIPlatform::Metal &&
                     platform != RHIPlatform::D3D12) ||
        draw_pipeline_layout_==handles::INVALID_PIPELINE_LAYOUT) return false;
    const char* name = platform == RHIPlatform::Metal
        ? "GPUDrivenDraw"
        : ((visibility_config_.player_world_materials || platform == RHIPlatform::D3D12)
               ? "GPUDrivenDrawWorldSurface.frag" : "GPUDrivenDrawSurface");
    if (world_albedo_mips_) name = "GPUDrivenDrawWorldSurfaceMips.frag";
    const char* entry = platform == RHIPlatform::Metal
        ? "gpu_driven_surface_fragment_shader"
        : "gpu_driven_fragment_shader";
    auto bytes=LoadShaderBytecode(name,entry,device_);
    if (bytes.empty() || device_->GetDeviceInfo().maxRenderTargets<5) return false;
    auto shader=device_->CreateShader(bytes.data(),bytes.size(),ShaderStage::Pixel,entry);
    if (shader==handles::INVALID_SHADER) return false;
    auto pso=surface_base_pipeline_;
    pso.pixelShader=shader;
    pso.renderTargetCount=5;
    pso.renderTargetFormats[4]=DataFormat::RGBA16_Float;
    auto pipeline=device_->CreateGraphicsPipeline(pso);
    if (pipeline==handles::INVALID_PIPELINE) {device_->DestroyShader(shader);return false;}
    if (!CreateSurfacePass()) {
        device_->DestroyPipeline(pipeline);
        device_->DestroyShader(shader);
        return false;
    }
    surface_fs_=shader;
    surface_pipeline_=pipeline;
    TryCreateShadedRaster(pso, true);
    PRIMAL_LOG_STREAM(Info,"Render") << "[WorldSurface] GBuffer emission target ready; shader=" << name;
    return true;
}

bool GPUDrivenDrawPipeline::CreateSurfacePass() {
    using namespace rhi;
    TextureDesc desc{};
    desc.name = "WorldSurfaceEmission";
    desc.size = {visibility_config_.width, visibility_config_.height, 1};
    desc.format = DataFormat::RGBA16_Float;
    desc.usage = TextureUsage::RenderTarget | TextureUsage::ShaderResource | TextureUsage::CopySource;
    const auto texture = device_->CreateTexture(desc);
    if (texture == handles::INVALID_RESOURCE) return false;
    auto pass = surface_base_pass_;
    auto attachment = pass.colorAttachments[0];
    attachment.texture = texture;
    attachment.format = desc.format;
    attachment.clearValue.color = math::v4{0,0,0,0};
    pass.colorAttachments.push_back(attachment);
    surface_emission_pass_desc_ = pass;
    surface_pass_ = device_->CreateRenderPass(pass);
    if (surface_pass_ == handles::INVALID_RENDER_PASS) {
        device_->DestroyTexture(texture);
        return false;
    }
    surface_emission_ = texture;
    return true;
}

bool GPUDrivenDrawPipeline::CreateRenderPasses() {
    // std::cout << "[GPUDrivenDrawPipeline] Creating render passes..." << std::endl;

    // T4.6.5 part 22.2: Create final_depth_texture_ FIRST so both
    // visibility_render_pass_ (Stage2) and final_render_pass_ (Stage3) can
    // share it as their depth attachment. Previously this was created later
    // (between GBuffer textures and final_render_pass_), which left
    // visibility_render_pass_ with a texture-less depth attachment.
    rhi::TextureDesc finalDepthDesc{};
    finalDepthDesc.size = { visibility_config_.width, visibility_config_.height, 1 };
    finalDepthDesc.format = rhi::DataFormat::D32_Float;
    // DepthStencil = render target for depth. ShaderResource = HZB sampling.
    // (Do NOT add TextureUsage::RenderTarget — that maps to COLOR_ATTACHMENT_BIT
    // in Vulkan, which is illegal on a D32_SFLOAT image. Metal silently accepts
    // the redundant bit; Vulkan rejects with VUID-VkImageCreateInfo-imageCreateMaxMipLevels-02251.)
    finalDepthDesc.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource;

    final_depth_texture_ = device_->CreateTexture(finalDepthDesc);
    if (final_depth_texture_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create final depth texture" << std::endl;
        return false;
    }

    // Create Visibility Buffer Render Pass — only when the visibility buffer
    // texture was actually created. On Dawn the R32_UInt storage format isn't
    // always supported (see CreateResources), and Stage2 is bypassed in the
    // meshlet-draw path so the render pass isn't needed.
    if (visibility_buffer_ != rhi::handles::INVALID_RESOURCE) {
        rhi::RenderPassDesc visibilityPassDesc{};

        // Color attachment - visibility buffer (R32_UINT format)
        rhi::RenderPassDesc::Attachment visibilityColorAttachment{};
        visibilityColorAttachment.texture = visibility_buffer_;
        visibilityColorAttachment.format = rhi::DataFormat::R32_UInt;
        visibilityColorAttachment.loadOp = rhi::LoadAction::Clear;
        visibilityColorAttachment.storeOp = rhi::StoreAction::Store;
        visibilityColorAttachment.clearValue.color = math::v4{0.0f, 0.0f, 0.0f, 0.0f}; // Clear to 0 (no visible geometry)

        visibilityPassDesc.colorAttachments.push_back(visibilityColorAttachment);

        // Depth attachment — T4.6.5 part 22.2: share final_depth_texture_ with
        // Stage3 so both stages share the same depth buffer convention.
        rhi::RenderPassDesc::Attachment depthAttachment{};
        depthAttachment.texture = final_depth_texture_;
        depthAttachment.format = rhi::DataFormat::D32_Float;
        depthAttachment.loadOp = rhi::LoadAction::Clear;
        depthAttachment.storeOp = rhi::StoreAction::Store;
        depthAttachment.clearValue.depth = 1.0f;
        depthAttachment.clearValue.stencil = 0;

        visibilityPassDesc.depthAttachment = depthAttachment;

        // Set viewport to match visibility buffer size
        visibilityPassDesc.viewport.size.x = static_cast<float>(visibility_config_.width);
        visibilityPassDesc.viewport.size.y = static_cast<float>(visibility_config_.height);
        visibilityPassDesc.scissor.extent.x = visibility_config_.width;
        visibilityPassDesc.scissor.extent.y = visibility_config_.height;

        visibility_pass_desc_ = visibilityPassDesc;
        visibility_render_pass_ = device_->CreateRenderPass(visibilityPassDesc);
        if (visibility_render_pass_ == rhi::handles::INVALID_RENDER_PASS) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create visibility render pass" << std::endl;
            return false;
        }
    }

    // std::cout << "[GPUDrivenDrawPipeline] Visibility render pass created successfully" << std::endl;

    // Create Final Render Pass (for Stage 3)
    // NEW: Create GBuffer render targets (4 color attachments)
    // CopySource|CopyDest are required so the test can blit meshlet GBuffer
    // outputs into its own GBuffer textures for the deferred lighting pass.
    rhi::TextureDesc gbufferDesc{};
    gbufferDesc.size = { visibility_config_.width, visibility_config_.height, 1 };
    gbufferDesc.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::ShaderResource |
                        rhi::TextureUsage::CopySource | rhi::TextureUsage::CopyDest;

    // GBuffer Target 0: Albedo (BGRA8)
    gbufferDesc.format = rhi::DataFormat::BGRA8_UNorm;
    gbuffer_albedo_texture_ = device_->CreateTexture(gbufferDesc);
    if (gbuffer_albedo_texture_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GBuffer Albedo texture" << std::endl;
        return false;
    }

    // GBuffer Target 1: Normal (BGRA8)
    gbufferDesc.format = rhi::DataFormat::BGRA8_UNorm;
    gbuffer_normal_texture_ = device_->CreateTexture(gbufferDesc);
    if (gbuffer_normal_texture_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GBuffer Normal texture" << std::endl;
        return false;
    }

    // GBuffer Target 2: ORM (BGRA8)
    gbufferDesc.format = rhi::DataFormat::BGRA8_UNorm;
    gbuffer_orm_texture_ = device_->CreateTexture(gbufferDesc);
    if (gbuffer_orm_texture_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GBuffer ORM texture" << std::endl;
        return false;
    }

    // GBuffer Target 3: Velocity — RG16_Float (signed, range [-0.5, 0.5]).
    // RG16_UNorm isn't in WebGPU's core format list; the velocity vector can be
    // negative so a float format is the right call anyway.
    gbufferDesc.format = rhi::DataFormat::RG16_Float;
    gbuffer_velocity_texture_ = device_->CreateTexture(gbufferDesc);
    if (gbuffer_velocity_texture_ == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GBuffer Velocity texture" << std::endl;
        return false;
    }

    // Keep final_color_texture_ for compatibility (use albedo as output)
    final_color_texture_ = gbuffer_albedo_texture_;

    // T4.6.5 part 22.2: final_depth_texture_ is now created at the top of
    // CreateRenderPasses (before visibility_render_pass_) so Stage2 + Stage3
    // can share it. Skip the duplicate creation here.

    rhi::RenderPassDesc finalPassDesc{};

    // 🔥 NEW: GBuffer color attachments
    // Attachment 0: Albedo
    rhi::RenderPassDesc::Attachment albedoAttachment{};
    albedoAttachment.texture = gbuffer_albedo_texture_;
    albedoAttachment.format = rhi::DataFormat::BGRA8_UNorm;
    albedoAttachment.loadOp = rhi::LoadAction::Clear;
    albedoAttachment.storeOp = rhi::StoreAction::Store;
    albedoAttachment.clearValue.color = math::v4{0.0f, 0.0f, 0.0f, 1.0f};
    finalPassDesc.colorAttachments.push_back(albedoAttachment);

    // Attachment 1: Normal
    rhi::RenderPassDesc::Attachment normalAttachment{};
    normalAttachment.texture = gbuffer_normal_texture_;
    normalAttachment.format = rhi::DataFormat::BGRA8_UNorm;
    normalAttachment.loadOp = rhi::LoadAction::Clear;
    normalAttachment.storeOp = rhi::StoreAction::Store;
    normalAttachment.clearValue.color = math::v4{0.5f, 0.5f, 1.0f, 1.0f}; // (0,0,1) in [0,1]
    finalPassDesc.colorAttachments.push_back(normalAttachment);

    // Attachment 2: ORM
    rhi::RenderPassDesc::Attachment ormAttachment{};
    ormAttachment.texture = gbuffer_orm_texture_;
    ormAttachment.format = rhi::DataFormat::BGRA8_UNorm;
    ormAttachment.loadOp = rhi::LoadAction::Clear;
    ormAttachment.storeOp = rhi::StoreAction::Store;
    ormAttachment.clearValue.color = math::v4{1.0f, 0.8f, 0.0f, 1.0f}; // AO=1, Roughness=0.8, Metallic=0
    finalPassDesc.colorAttachments.push_back(ormAttachment);

    // Attachment 3: Velocity
    rhi::RenderPassDesc::Attachment velocityAttachment{};
    velocityAttachment.texture = gbuffer_velocity_texture_;
    velocityAttachment.format = rhi::DataFormat::RG16_Float;
    velocityAttachment.loadOp = rhi::LoadAction::Clear;
    velocityAttachment.storeOp = rhi::StoreAction::Store;
    velocityAttachment.clearValue.color = math::v4{0.0f, 0.0f, 0.0f, 0.0f};
    finalPassDesc.colorAttachments.push_back(velocityAttachment);

    // Depth attachment - use the created depth texture
    rhi::RenderPassDesc::Attachment finalDepthAttachment{};
    finalDepthAttachment.texture = final_depth_texture_;
    finalDepthAttachment.format = rhi::DataFormat::D32_Float;
    finalDepthAttachment.loadOp = rhi::LoadAction::Clear;
    finalDepthAttachment.storeOp = rhi::StoreAction::Store;
    finalDepthAttachment.clearValue.depth = 1.0f;

    finalPassDesc.depthAttachment = finalDepthAttachment;

    // Set viewport to match screen size
    finalPassDesc.viewport.size.x = static_cast<float>(visibility_config_.width);
    finalPassDesc.viewport.size.y = static_cast<float>(visibility_config_.height);
    finalPassDesc.scissor.extent.x = visibility_config_.width;
    finalPassDesc.scissor.extent.y = visibility_config_.height;

    surface_base_pass_ = finalPassDesc;
    final_render_pass_ = device_->CreateRenderPass(finalPassDesc);
    if (final_render_pass_ == rhi::handles::INVALID_RENDER_PASS) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create final render pass" << std::endl;
        return false;
    }

    // std::cout << "[GPUDrivenDrawPipeline] Final render pass created successfully" << std::endl;

    return true;
}

// Keep the default depth-only material path free of UV pulls and fragment discards.
static rhi::GraphicsPipelineDesc VisibilityRaster(rhi::PipelineLayoutHandle layout,
                                                 rhi::ShaderHandle vs, rhi::ShaderHandle fs) {
    rhi::GraphicsPipelineDesc desc{};
    desc.vertexShader = vs;
    desc.pixelShader = fs;
    desc.layout = layout;
    desc.renderTargetCount = 1;
    desc.renderTargetFormats[0] = rhi::DataFormat::R32_UInt;
    desc.depthStencilFormat = rhi::DataFormat::D32_Float;
    desc.enableDepthTest = desc.enableDepthWrite = true;
    desc.depthFunc = rhi::ComparisonFunc::Less;
    desc.cullMode = rhi::CullMode::None;
    desc.enableBlend = false;
    return desc;
}

bool GPUDrivenDrawPipeline::EnsureMaskedVisibilityPipeline() {
    using namespace rhi;
    if (visibility_mask_pipeline_ != handles::INVALID_PIPELINE) return true;
    const bool metal = device_->GetPlatform() == RHIPlatform::Metal;
    auto load = [&](const char* name, const char* entry, ShaderStage stage, ShaderHandle& shader) {
        if (shader != handles::INVALID_SHADER) return true;
        auto code = LoadShaderBytecode(metal ? "GPUDrivenDraw" : name, entry, device_);
        if (code.empty()) return false;
        shader = device_->CreateShader(code.data(), code.size(), stage, entry);
        return shader != handles::INVALID_SHADER;
    };
    if (!load("VisibilityBufferMasked.vert", "visibility_mask_vertex_shader", ShaderStage::Vertex, visibility_mask_vs_) ||
        !load("VisibilityBufferMasked.frag", "visibility_mask_fragment_shader", ShaderStage::Pixel, visibility_mask_fs_))
        return false;
    visibility_mask_pipeline_ = device_->CreateGraphicsPipeline(
        VisibilityRaster(visibility_pipeline_layout_, visibility_mask_vs_, visibility_mask_fs_));
    return visibility_mask_pipeline_ != handles::INVALID_PIPELINE;
}

bool GPUDrivenDrawPipeline::CreatePipelines() {
    PRIMAL_LOG_STREAM(Info, "Render") << "[GPUDrivenDrawPipeline] CreatePipelines enter (platform="
              << (device_ ? static_cast<int>(device_->GetPlatform()) : -1) << ")" << std::endl;
    // std::cout << "[GPUDrivenDrawPipeline] Creating pipelines..." << std::endl;

    // TEMPORARILY DISABLE minimal test pipeline to test fixed complex pipeline
    // std::cout << "[GPUDrivenDrawPipeline] Skipping minimal test pipeline - testing fixed complex pipeline" << std::endl;
    /*
    // FIRST: Create a minimal test pipeline with absolutely no dependencies
//    std::cout << "[GPUDrivenDrawPipeline] Creating minimal test pipeline..." << std::endl;
    auto minimalVertexShaderCode = LoadShaderBytecode("MinimalTest", "minimal_test_vertex", device_);
    auto minimalFragmentShaderCode = LoadShaderBytecode("MinimalTest", "minimal_test_fragment", device_);

    if (!minimalVertexShaderCode.empty() && !minimalFragmentShaderCode.empty()) {
//        std::cout << "[GPUDrivenDrawPipeline] Minimal test shaders loaded successfully" << std::endl;

        rhi::ShaderHandle minimalVS = device_->CreateShader(
            minimalVertexShaderCode.data(),
            minimalVertexShaderCode.size(),
            rhi::ShaderStage::Vertex,
            "minimal_test_vertex"
        );
        rhi::ShaderHandle minimalFS = device_->CreateShader(
            minimalFragmentShaderCode.data(),
            minimalFragmentShaderCode.size(),
            rhi::ShaderStage::Pixel,
            "minimal_test_fragment"
        );

        if (minimalVS != rhi::handles::INVALID_SHADER && minimalFS != rhi::handles::INVALID_SHADER) {
//            std::cout << "[GPUDrivenDrawPipeline] Minimal test shaders created successfully" << std::endl;

            // Create minimal pipeline layout (no descriptor sets needed!)
            rhi::PipelineLayoutDesc minimalLayoutDesc{};
            minimalLayoutDesc.setLayoutCount = 0;
            minimalLayoutDesc.setLayouts = nullptr;

            rhi::PipelineLayoutHandle minimalLayout = device_->CreatePipelineLayout(minimalLayoutDesc);
            if (minimalLayout != rhi::handles::INVALID_PIPELINE_LAYOUT) {
//                std::cout << "[GPUDrivenDrawPipeline] Minimal pipeline layout created" << std::endl;

                // Create minimal graphics pipeline
                rhi::GraphicsPipelineDesc minimalPipelineDesc{};
                minimalPipelineDesc.vertexShader = minimalVS;
                minimalPipelineDesc.pixelShader = minimalFS;
                minimalPipelineDesc.layout = minimalLayout;

                // Render target format - match swapchain format
                minimalPipelineDesc.renderTargetCount = 1;
                minimalPipelineDesc.renderTargetFormats[0] = rhi::DataFormat::RGBA8_UNorm; // Try different format
                minimalPipelineDesc.renderTargetFormats[0] = rhi::DataFormat::BGRA8_UNorm; // Common swapchain format

                // No depth testing for minimal test
                minimalPipelineDesc.enableDepthTest = false;
                minimalPipelineDesc.enableDepthWrite = false;

                // No blending for clearer test
                minimalPipelineDesc.enableBlend = false;

                // Create the minimal pipeline
                rhi::PipelineHandle minimalPipeline = device_->CreateGraphicsPipeline(minimalPipelineDesc);
                if (minimalPipeline != rhi::handles::INVALID_PIPELINE) {
//                    std::cout << "[GPUDrivenDrawPipeline] MINIMAL TEST PIPELINE CREATED SUCCESSFULLY!" << std::endl;
                    // Replace the complex draw pipeline with our minimal test pipeline
                    draw_pipeline_ = minimalPipeline;
                    draw_pipeline_layout_ = minimalLayout;
                } else {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create minimal test pipeline" << std::endl;
                }
            } else {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create minimal pipeline layout" << std::endl;
            }
        } else {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create minimal test shaders" << std::endl;
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to load minimal test shaders" << std::endl;
    }
    */

    // Load Cluster Binning shader (optional on Dawn where direct meshlet draw bypasses binning/visibility)
    const bool optionalOnDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn);
    auto binningShaderCode = LoadShaderBytecode("ClusterBinning", "cluster_binning_kernel", device_, optionalOnDawn);
    if (!binningShaderCode.empty()) {
        binning_shader_ = device_->CreateShader(
            binningShaderCode.data(),
            binningShaderCode.size(),
            rhi::ShaderStage::Compute,
            "cluster_binning_kernel"
        );

        if (binning_shader_ != rhi::handles::INVALID_SHADER) {
            // T4.6.5 part 17.2: Vulkan validation rejects pipelines whose SPIR-V
            // uses descriptors not declared in the layout. Metal is permissive —
            // empty PipelineLayoutDesc still allows buffer(N) binding at runtime.
            // Build a 4-binding DSL (clusters/config/bins/bin_counter) on Vulkan
            // to match ClusterBinning.comp.
            // D3D12 与 Vulkan 同形：root signature 同样要求显式声明 flat 绑定。
            const bool isVulkan = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
            if (isVulkan) {
                rhi::DescriptorSetLayoutBinding binningBindings[4]{};
                binningBindings[0].binding = 0;
                binningBindings[0].descriptorType = rhi::DescriptorType::StorageBuffer;
                binningBindings[0].descriptorCount = 1;
                binningBindings[0].stageFlags = rhi::ShaderStage::Compute;
                // R12-A（2026-11-13，Cluster Binning PSO E_INVALIDARG 根修）：
                // 镜像 ClusterBinning.cso（dxc -dumpbin 实测）声明
                //   ByteAddressBuffer clusterData : register(t0)
                // ——只读 SRV t0。binding 0 未置 readonly 时 D3D12
                // ClassifyBinding 对 compute 可见 storage 按 readonly 选段，
                // 产出 UAV u0 range，根签名缺 SRV t0 →
                // CreateComputePipelineState 0x80070057（GTX1060 r12 实测，
                // debug layer id=882 "Shader SRV descriptor range
                // (BaseShaderRegister=0,NumDescriptors=1) is not fully bound"）。
                // 与 GLSL 源（clusterData 只读消费）及 binding 2/3（RW bin/
                // counter → u2/u3）一致。
                binningBindings[0].readonly = true;
                binningBindings[1].binding = 1;
                binningBindings[1].descriptorType = rhi::DescriptorType::UniformBuffer;
                binningBindings[1].descriptorCount = 1;
                binningBindings[1].stageFlags = rhi::ShaderStage::Compute;
                binningBindings[2].binding = 2;
                binningBindings[2].descriptorType = rhi::DescriptorType::StorageBuffer;
                binningBindings[2].descriptorCount = 1;
                binningBindings[2].stageFlags = rhi::ShaderStage::Compute;
                binningBindings[3].binding = 3;
                binningBindings[3].descriptorType = rhi::DescriptorType::StorageBuffer;
                binningBindings[3].descriptorCount = 1;
                binningBindings[3].stageFlags = rhi::ShaderStage::Compute;

                rhi::DescriptorSetLayoutDesc dslDesc{};
                dslDesc.bindingCount = 4;
                dslDesc.bindings = binningBindings;
                binning_descriptor_layout_ = device_->CreateDescriptorSetLayout(dslDesc);
                if (binning_descriptor_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
                    rhi::PipelineLayoutDesc plDesc{};
                    plDesc.setLayoutCount = 1;
                    plDesc.setLayouts = &binning_descriptor_layout_;
                    binning_pipeline_layout_ = device_->CreatePipelineLayout(plDesc);
                }
            }

            rhi::ComputePipelineDesc binningPipelineDesc{};
            binningPipelineDesc.computeShader = binning_shader_;
            binningPipelineDesc.threadGroupSize = {64, 1, 1};
            if (isVulkan) binningPipelineDesc.layout = binning_pipeline_layout_;

            if (!isVulkan || binning_pipeline_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT)
                binning_pipeline_ = device_->CreateComputePipeline(binningPipelineDesc);
            if (binning_pipeline_ != rhi::handles::INVALID_PIPELINE) {
                // std::cout << "[GPUDrivenDrawPipeline] Cluster Binning pipeline created successfully" << std::endl;
            } else {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create Cluster Binning pipeline" << std::endl;
            }
        }
    } else {
        // std::cout << "[GPUDrivenDrawPipeline] Cluster Binning shader not found, using CPU fallback" << std::endl;
    }

    // Load Visibility Buffer shaders and create graphics pipeline (optional on Dawn)
    auto visibilityVertexShaderCode = LoadShaderBytecode("VisibilityBuffer", "visibility_vertex_shader", device_, optionalOnDawn);
    auto visibilityFragmentShaderCode = LoadShaderBytecode("VisibilityBuffer", "visibility_fragment_shader", device_, optionalOnDawn);

    if (!visibilityVertexShaderCode.empty() && !visibilityFragmentShaderCode.empty()) {
        visibility_vs_ = device_->CreateShader(
            visibilityVertexShaderCode.data(),
            visibilityVertexShaderCode.size(),
            rhi::ShaderStage::Vertex,
            "visibility_vertex_shader"
        );

        visibility_fs_ = device_->CreateShader(
            visibilityFragmentShaderCode.data(),
            visibilityFragmentShaderCode.size(),
            rhi::ShaderStage::Pixel,
            "visibility_fragment_shader"
        );

        if (visibility_vs_ != rhi::handles::INVALID_SHADER && visibility_fs_ != rhi::handles::INVALID_SHADER) {
            // T4.6.5 part 22.1: Vulkan validation rejects pipelines whose SPIR-V
            // uses descriptors not declared in the layout. Metal is permissive.
            // Opaque and masked draws share sets. Only the masked stages
            // read the UV stream (8) and the logical material table (9).
            {
                const auto platform = device_->GetPlatform();
                const u32 count = (platform == rhi::RHIPlatform::Metal || platform == rhi::RHIPlatform::Vulkan) ? 10u : 8u;
                rhi::DescriptorSetLayoutBinding visBindings[10]{};
                for (u32 i = 0; i < count; ++i) {
                    visBindings[i].binding = i;
                    visBindings[i].descriptorType = i ? rhi::DescriptorType::StorageBuffer : rhi::DescriptorType::UniformBuffer;
                    visBindings[i].descriptorCount = 1;
                    visBindings[i].stageFlags = i == 9 ? rhi::ShaderStage::Pixel : rhi::ShaderStage::Vertex;
                }
                visBindings[0].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel;
                rhi::DescriptorSetLayoutDesc dslDesc{};
                std::move(visBindings + 7, visBindings + count, visBindings + 6);
                dslDesc.bindingCount = count - 1;
                dslDesc.bindings = visBindings;
                visibility_descriptor_set_layout_ = device_->CreateDescriptorSetLayout(dslDesc);
            }

            rhi::PipelineLayoutDesc visibilityLayoutDesc{};
            if (visibility_descriptor_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
                visibilityLayoutDesc.setLayoutCount = 1;
                visibilityLayoutDesc.setLayouts = &visibility_descriptor_set_layout_;
            }
            visibility_pipeline_layout_ = device_->CreatePipelineLayout(visibilityLayoutDesc);
            // T4.6.5 part 22.4: Do NOT destroy visibility_descriptor_set_layout_ here.
            // It must remain alive for descriptor set allocation below + each frame.

            if (visibility_pipeline_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
                visibility_pipeline_ = device_->CreateGraphicsPipeline(
                    VisibilityRaster(visibility_pipeline_layout_, visibility_vs_, visibility_fs_));
                if (visibility_pipeline_ != rhi::handles::INVALID_PIPELINE) {
                    // T4.6.5 part 22.4 + part 30 X10: Allocate per-frame CB + descriptor
                    // set for Stage2, triple-buffered (one slot per FrameResource).
                    // Single-set version caused VUID-vkUpdateDescriptorSets-None-03047
                    // when the next frame's Stage2 updated the same set the prior frame's
                    // cmd buffer was still referencing.
                    // [PassDebugView 排查] 移除 isVulkan 门：Metal 上 cb/descriptor
                    // 恒 INVALID → Stage2 静默跳过（见上方 DSL 注记）。
                    if (visibility_descriptor_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
                        rhi::BufferDesc visCbDesc{};
                        visCbDesc.size = 256;  // DrawConstants is 208B (3 m4x4 + 4 u32); 256B padded
                        visCbDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDst);
                        visCbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                        for (u32 i = 0; i < frame_resources_.size(); ++i) {
                            frame_resources_[i].visibility_cb = device_->CreateBuffer(visCbDesc);
                            frame_resources_[i].visibility_descriptor_set =
                                device_->CreateDescriptorSet({ visibility_descriptor_set_layout_ });
                            if (frame_resources_[i].visibility_descriptor_set == rhi::handles::INVALID_DESCRIPTOR_SET) {
                                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to allocate visibility descriptor set " << i << std::endl;
                            }
                        }
                    }
                    // std::cout << "[GPUDrivenDrawPipeline] Visibility Buffer pipeline created successfully" << std::endl;
                } else {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create Visibility Buffer pipeline" << std::endl;
                }
            }
        }
    } else {
        // std::cout << "[GPUDrivenDrawPipeline] Visibility Buffer shaders not found" << std::endl;
    }
    
    // The tangent-frame variant requires qualified tangent.z and handedness data.
    const char* tangentFrameSetting = std::getenv("PRIMAL_VK_TANGENT_FRAME");
    const bool tangentFrame = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                               device_->GetPlatform() == rhi::RHIPlatform::D3D12) &&
                              tangentFrameSetting && std::strcmp(tangentFrameSetting, "1") == 0;
    if (tangentFrame && LegacyNormalSignsEnabled(device_)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[VK_TANGENT_FRAME] incompatible with PRIMAL_RASTER_LEGACY_NORMAL_SIGNS; refusing uncertified combination" << std::endl;
        return false;
    }

    world_tangent_frame_ = tangentFrame && visibility_config_.player_world_materials;
    const char* albedoMips = std::getenv("PRIMAL_VK_ALBEDO_MIPS");
    const char* forceAlbedoLod0 = std::getenv("PRIMAL_VK_ALBEDO_SAMPLE_LOD0");
    const bool useAlbedoMips = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                device_->GetPlatform() == rhi::RHIPlatform::D3D12) &&
        albedoMips && std::strcmp(albedoMips, "1") == 0 &&
        !(forceAlbedoLod0 && std::strcmp(forceAlbedoLod0, "1") == 0);
    // The generated Vulkan world module contains both entry points. Only
    // the world variant understands the material-slot tangent convention.
    const bool worldModule = visibility_config_.player_world_materials &&
                             device_->GetPlatform() == rhi::RHIPlatform::Vulkan;
    const char* vertexName = worldModule ? "GPUDrivenDrawWorld.frag" :
        (tangentFrame ? "GPUDrivenDrawTangentFrame" : "GPUDrivenDraw");
    auto gpuDrawVertexShaderCode = LoadShaderBytecode(vertexName, "gpu_driven_vertex_shader", device_);
    if (LegacyNormalSignsEnabled(device_)) {
        gpuDrawVertexShaderCode=LoadShaderBytecode("GPUDrivenDrawQualifiedNormal.vert", "gpu_driven_vertex_shader",device_);
        if(gpuDrawVertexShaderCode.empty())return false;
        PRIMAL_LOG_STREAM(Info,"Render")<<"[RASTER_LEGACY_N] experimental Vulkan normal-only shader enabled"<<std::endl;
    }
    const char* fragmentName = tangentFrame
        ? (useAlbedoMips ? "GPUDrivenDrawTangentFrameAlbedoMips.frag" : "GPUDrivenDrawTangentFrame")
        : (useAlbedoMips ? "GPUDrivenDrawAlbedoMips.frag" : "GPUDrivenDraw");
    if (visibility_config_.player_world_materials &&
        device_->GetPlatform() != rhi::RHIPlatform::Metal) {
        fragmentName = world_albedo_mips_ ? "GPUDrivenDrawWorldMips.frag" : "GPUDrivenDrawWorld.frag";
    }
    auto gpuDrawFragmentShaderCode = LoadShaderBytecode(fragmentName, "gpu_driven_fragment_shader", device_);
    if ((tangentFrame || visibility_config_.player_world_materials) &&
        (gpuDrawVertexShaderCode.empty() || gpuDrawFragmentShaderCode.empty())) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[VK_TANGENT_FRAME] required shader missing" << std::endl;
        return false;
    }
    if (tangentFrame) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[VK_TANGENT_FRAME] enabled; fragment=" << fragmentName
            << "; requires qualified tangent data" << std::endl;
    }
    if (useAlbedoMips) {
        if(gpuDrawFragmentShaderCode.empty())return false;
        PRIMAL_LOG_STREAM(Info,"Render") << "[VK_ALBEDO_MIPS] albedo gradient sampling; normal/ORM remain LOD0" << std::endl;
    }

    if (!gpuDrawVertexShaderCode.empty() && !gpuDrawFragmentShaderCode.empty()) {
        // std::cout << "[GPUDrivenDrawPipeline] Loaded GPU Draw shaders (" << gpuDrawVertexShaderCode.size()
        //           << " VS bytes, " << gpuDrawFragmentShaderCode.size() << " FS bytes)" << std::endl;

        const char* vsEntry = "gpu_driven_vertex_shader";
        const char* fsEntry = "gpu_driven_fragment_shader";

        auto& gpuDrawPipelineDesc = surface_base_pipeline_;
        gpuDrawPipelineDesc.vertexShader = device_->CreateShader(
            gpuDrawVertexShaderCode.data(),
            gpuDrawVertexShaderCode.size(),
            rhi::ShaderStage::Vertex,
            vsEntry
        );
        gpuDrawPipelineDesc.pixelShader = device_->CreateShader(
            gpuDrawFragmentShaderCode.data(),
            gpuDrawFragmentShaderCode.size(),
            rhi::ShaderStage::Pixel,
            fsEntry
        );

        if (gpuDrawPipelineDesc.vertexShader != rhi::handles::INVALID_SHADER &&
            gpuDrawPipelineDesc.pixelShader != rhi::handles::INVALID_SHADER) {
            // Create GPU Draw descriptor layout
            rhi::DescriptorSetLayoutBinding gpuDrawBindings[17]{};
            gpuDrawBindings[0].binding = 0;
            gpuDrawBindings[0].descriptorType = rhi::DescriptorType::UniformBufferDynamic;
            gpuDrawBindings[0].descriptorCount = 1;
            gpuDrawBindings[0].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel;

            gpuDrawBindings[1].binding = 1;
            gpuDrawBindings[1].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[1].descriptorCount = 1;
            gpuDrawBindings[1].stageFlags = rhi::ShaderStage::Vertex;

            gpuDrawBindings[2].binding = 2;
            gpuDrawBindings[2].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[2].descriptorCount = 1;
            gpuDrawBindings[2].stageFlags = rhi::ShaderStage::Vertex;

            gpuDrawBindings[3].binding = 3;
            gpuDrawBindings[3].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[3].descriptorCount = 1;
            gpuDrawBindings[3].stageFlags = rhi::ShaderStage::Vertex;

            gpuDrawBindings[4].binding = 4;
            gpuDrawBindings[4].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[4].descriptorCount = 1;
            gpuDrawBindings[4].stageFlags = rhi::ShaderStage::Vertex;

            gpuDrawBindings[5].binding = 5;
            gpuDrawBindings[5].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[5].descriptorCount = 1;
            gpuDrawBindings[5].stageFlags = rhi::ShaderStage::Vertex;


            gpuDrawBindings[7].binding = 7;
            gpuDrawBindings[7].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[7].descriptorCount = 1;
            gpuDrawBindings[7].stageFlags = rhi::ShaderStage::Vertex;

            // 🔥 NEW: Element buffer binding
            gpuDrawBindings[8].binding = 8;
            gpuDrawBindings[8].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[8].descriptorCount = 1;
            gpuDrawBindings[8].stageFlags = rhi::ShaderStage::Vertex;

            // 🎨 NEW: Material data buffer (vertex + fragment shader)
            // Both stages need access: vertex reads materialID, fragment reads full material data
            gpuDrawBindings[9].binding = 9;
            gpuDrawBindings[9].descriptorType = rhi::DescriptorType::StorageBuffer;
            gpuDrawBindings[9].descriptorCount = 1;
            gpuDrawBindings[9].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel;

            // 🎨 NEW: Texture arrays (fragment shader) — shader declares texture_2d_array<f32>,
            // so isArray must be true so DawnDescriptorSetLayout emits WGPUTextureViewDimension_2DArray.
            gpuDrawBindings[10].binding = 10;
            gpuDrawBindings[10].descriptorType = rhi::DescriptorType::SampledImage;
            gpuDrawBindings[10].descriptorCount = 1;
            gpuDrawBindings[10].stageFlags = rhi::ShaderStage::Pixel;
            gpuDrawBindings[10].isArray = true;

            gpuDrawBindings[11].binding = 11;
            gpuDrawBindings[11].descriptorType = rhi::DescriptorType::SampledImage;
            gpuDrawBindings[11].descriptorCount = 1;
            gpuDrawBindings[11].stageFlags = rhi::ShaderStage::Pixel;
            gpuDrawBindings[11].isArray = true;

            gpuDrawBindings[12].binding = 12;
            gpuDrawBindings[12].descriptorType = rhi::DescriptorType::SampledImage;
            gpuDrawBindings[12].descriptorCount = 1;
            gpuDrawBindings[12].stageFlags = rhi::ShaderStage::Pixel;
            gpuDrawBindings[12].isArray = true;

            // 🎨 NEW: Texture sampler (fragment shader)
            gpuDrawBindings[13].binding = 13;
            gpuDrawBindings[13].descriptorType = rhi::DescriptorType::Sampler;
            gpuDrawBindings[13].descriptorCount = 1;
            gpuDrawBindings[13].stageFlags = rhi::ShaderStage::Pixel;

            rhi::DescriptorSetLayoutDesc gpuDrawLayoutDesc{};
            // Metal can address both pages in one draw. Keep the portable
            // layout for other APIs and split those draws at binding changes.
            indexed_pages_ = device_->GetPlatform() == rhi::RHIPlatform::Metal;
            if (indexed_pages_) {
                for (u32 i = 0; i < 3; ++i) {
                    gpuDrawBindings[14+i] = gpuDrawBindings[10+i];
                    gpuDrawBindings[14+i].binding = 14+i;
                }
            }
            gpuDrawLayoutDesc.bindingCount = indexed_pages_ ? 17 : 14;
            std::move(gpuDrawBindings + 7, gpuDrawBindings + gpuDrawLayoutDesc.bindingCount, gpuDrawBindings + 6);
            --gpuDrawLayoutDesc.bindingCount;
            gpuDrawLayoutDesc.bindings = gpuDrawBindings;

            draw_descriptor_layout_ = device_->CreateDescriptorSetLayout(gpuDrawLayoutDesc);
            if (draw_descriptor_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GPU Draw descriptor layout" << std::endl;
            } else {
                // std::cout << "[GPUDrivenDrawPipeline] GPU Draw descriptor layout created successfully" << std::endl;
            }

            rhi::PipelineLayoutDesc gpuDrawPipelineLayoutDesc{};
            gpuDrawPipelineLayoutDesc.setLayoutCount = 1;
            gpuDrawPipelineLayoutDesc.setLayouts = &draw_descriptor_layout_;

            draw_pipeline_layout_ = device_->CreatePipelineLayout(gpuDrawPipelineLayoutDesc);
            if (draw_pipeline_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GPU Draw pipeline layout" << std::endl;
            } else {
                // std::cout << "[GPUDrivenDrawPipeline] Pipeline layout created successfully" << std::endl;
            }

            // Create the main GPU Draw graphics pipeline with proper depth testing
            gpuDrawPipelineDesc.layout = draw_pipeline_layout_;

            // 🔥 NEW: GBuffer render targets (4 outputs)
            gpuDrawPipelineDesc.renderTargetCount = 4;
            gpuDrawPipelineDesc.renderTargetFormats[0] = rhi::DataFormat::BGRA8_UNorm; // Albedo
            gpuDrawPipelineDesc.renderTargetFormats[1] = rhi::DataFormat::BGRA8_UNorm; // Normal (packed)
            gpuDrawPipelineDesc.renderTargetFormats[2] = rhi::DataFormat::BGRA8_UNorm; // ORM
            gpuDrawPipelineDesc.renderTargetFormats[3] = rhi::DataFormat::RG16_Float;  // Velocity

            // DEPTH SETTINGS - CRITICAL FOR PROPER RENDERING
            // Based on UE5 Nanite depth rendering practices
            // Relaxed depth testing to ensure geometry visibility
            gpuDrawPipelineDesc.depthStencilFormat = rhi::DataFormat::D32_Float;
            gpuDrawPipelineDesc.enableDepthTest = true;
            gpuDrawPipelineDesc.enableDepthWrite = true;
            gpuDrawPipelineDesc.depthFunc = rhi::ComparisonFunc::Less;

            // Match Metal TestNaniteStreamingPipeline:1435 — double-sided so walls/
            // banners/floor visible from any angle. Default CullMode::Back culls
            // back-facing triangles, hiding walls viewed from inside the atrium.
            gpuDrawPipelineDesc.cullMode = rhi::CullMode::None;

            // No blending for opaque geometry
            gpuDrawPipelineDesc.enableBlend = false;

            gpuDrawPipelineDesc.cullMode = rhi::CullMode::None; // Keep disabled - meshlet winding may vary

            draw_pipeline_ = device_->CreateGraphicsPipeline(gpuDrawPipelineDesc);
            if (draw_pipeline_ != rhi::handles::INVALID_PIPELINE) {
                // std::cout << "[GPUDrivenDrawPipeline] GPU Driven Draw pipeline created successfully!" << std::endl;
                // std::cout << "[GPUDrivenDrawPipeline] Pipeline will render meshlets with proper depth testing" << std::endl;
            } else {
                PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GPU Driven Draw pipeline" << std::endl;
            }

            // A7: wireframe twin of the GBuffer pipeline (same shaders, same
            // state, fill mode = lines). Failure is non-fatal — view mode 1
            // falls back to the solid pipeline.
            if (draw_pipeline_ != rhi::handles::INVALID_PIPELINE) {
                TryCreateShadedRaster(gpuDrawPipelineDesc, false);
                auto wireframe = gpuDrawPipelineDesc;
                wireframe.fillMode = rhi::FillMode::Wireframe;
                draw_pipeline_wireframe_ = device_->CreateGraphicsPipeline(wireframe);
                if (draw_pipeline_wireframe_ == rhi::handles::INVALID_PIPELINE) {
                    PRIMAL_LOG_STREAM(Warn, "Render") << "[GPUDrivenDrawPipeline] Wireframe pipeline unavailable — view mode 1 falls back to shaded" << std::endl;
                }
            }
        } else {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create GPU Draw shaders" << std::endl;
        }
    } else {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to load GPU Draw shaders" << std::endl;
    }

    if ((tangentFrame || visibility_config_.player_world_materials) && draw_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[VK_TANGENT_FRAME] pipeline creation failed" << std::endl;
        return false;
    }
    auto resolveShaderCode = LoadShaderBytecode("VisibilityBufferResolve", "ComputeMain", device_, optionalOnDawn);

    if (resolveShaderCode.empty()) {
        // VisibilityBufferResolve is part of the visibility-buffer path, which is bypassed
        // in this port (mirrors the Metal test where it's disabled). Skip resolve pipeline
        // creation and return — the main gpu_driven_draw_pipeline_ already handles rendering.
        return true;
    }
    
    // std::cout << "[GPUDrivenDrawPipeline] Creating Visibility Buffer Resolve compute pipeline..." << std::endl;
    
    rhi::DescriptorSetLayoutBinding resolveBindings[5];
    // T4.6.5 part 17.4: Vulkan unified buffer+texture namespace. Mirror the
    // Metal layout (3 textures + 2 buffers) into a single binding sequence:
    //   0: visibility_buffer (usampler2D / R32UINT combined image sampler)
    //   1: depth_buffer (sampler2D / D32 combined image sampler)
    //   2: output_color (storage image RGBA8, write-only)
    //   3: DrawConstants (UBO)
    //   4: ClusterData[] (SSBO)
    resolveBindings[0].binding = 0;
    resolveBindings[0].descriptorType = rhi::DescriptorType::CombinedImageSampler;
    resolveBindings[0].descriptorCount = 1;
    resolveBindings[0].stageFlags = rhi::ShaderStage::Compute;
    resolveBindings[1].binding = 1;
    resolveBindings[1].descriptorType = rhi::DescriptorType::CombinedImageSampler;
    resolveBindings[1].descriptorCount = 1;
    resolveBindings[1].stageFlags = rhi::ShaderStage::Compute;
    resolveBindings[2].binding = 2;
    resolveBindings[2].descriptorType = rhi::DescriptorType::StorageImage;
    resolveBindings[2].descriptorCount = 1;
    resolveBindings[2].stageFlags = rhi::ShaderStage::Compute;
    resolveBindings[3].binding = 3;
    resolveBindings[3].descriptorType = rhi::DescriptorType::UniformBuffer;
    resolveBindings[3].descriptorCount = 1;
    resolveBindings[3].stageFlags = rhi::ShaderStage::Compute;
    resolveBindings[4].binding = 4;
    resolveBindings[4].descriptorType = rhi::DescriptorType::StorageBuffer;
    resolveBindings[4].descriptorCount = 1;
    resolveBindings[4].stageFlags = rhi::ShaderStage::Compute;
    if (ExactNaniteComputeViews(device_->GetPlatform())) {
        // VisibilityBufferResolve reads clusterData as ByteAddressBuffer t4.
        resolveBindings[4].readonly = true;
        resolveBindings[4].flags = rhi::DescriptorBindingFlags::ExactAccess;
    }
    
    rhi::DescriptorSetLayoutDesc resolveLayoutDesc{};
    resolveLayoutDesc.bindingCount = 5;
    resolveLayoutDesc.bindings = resolveBindings;
    resolve_descriptor_layout_ = device_->CreateDescriptorSetLayout(resolveLayoutDesc);
    if (resolve_descriptor_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create resolve descriptor layout" << std::endl;
        return true;
    }
    
    rhi::PipelineLayoutDesc resolvePipelineLayoutDesc{};
    resolvePipelineLayoutDesc.setLayoutCount = 1;
    resolvePipelineLayoutDesc.setLayouts = &resolve_descriptor_layout_;
    resolve_pipeline_layout_ = device_->CreatePipelineLayout(resolvePipelineLayoutDesc);
    if (resolve_pipeline_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create resolve pipeline layout" << std::endl;
        return true;
    }
    
    resolve_shader_ = device_->CreateShader(
        resolveShaderCode.data(),
        resolveShaderCode.size(),
        rhi::ShaderStage::Compute,
        "ComputeMain"
    );
    if (resolve_shader_ == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create resolve shader" << std::endl;
        return true;
    }
    
    rhi::ComputePipelineDesc resolvePipelineDesc{};
    resolvePipelineDesc.layout = resolve_pipeline_layout_;
    resolvePipelineDesc.computeShader = resolve_shader_;
    resolvePipelineDesc.threadGroupSize = {8, 8, 1};
    resolve_pipeline_ = device_->CreateComputePipeline(resolvePipelineDesc);
    if (resolve_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create resolve compute pipeline" << std::endl;
        return true;
    }
    
    // std::cout << "[GPUDrivenDrawPipeline] Visibility Buffer Resolve pipeline created successfully!" << std::endl;
    
    rhi::SamplerDesc resolveSamplerDesc{};
    resolveSamplerDesc.minFilter = rhi::FilterMode::Nearest;
    resolveSamplerDesc.magFilter = rhi::FilterMode::Nearest;
    // T4.6.5 part 20: R32_UINT visibility buffer has no SAMPLED_IMAGE_FILTER_LINEAR_BIT format
    // feature — mip filter must also be Nearest or vkCmdDispatch validation fires.
    resolveSamplerDesc.mipFilter = rhi::FilterMode::Nearest;
    resolveSamplerDesc.addressU = rhi::TextureAddressMode::Clamp;
    resolveSamplerDesc.addressV = rhi::TextureAddressMode::Clamp;
    // T4.6.5 part 20: MoltenVK portability requires compareEnable=FALSE on non-comparison samplers.
    // SamplerDesc defaults comparisonFunc=Always which VulkanSampler treats as compareEnable=TRUE
    // (VUID-VkDescriptorImageInfo-mutableComparisonSamplers-04450).
    resolveSamplerDesc.comparisonFunc = rhi::ComparisonFunc::Never;
    resolve_sampler_ = device_->CreateSampler(resolveSamplerDesc);

    CreateResolveOutput();

    // T4.6.5 part 20: per-frame DrawConstants CB for the resolve compute shader.
    // Layout: 3 m4x4 (192B) + 4 u32 (16B) = 208 bytes; pad to 256 for 16-byte alignment safety.
    rhi::BufferDesc resolveCbDesc{};
    resolveCbDesc.size = 256;
    resolveCbDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDst);
    resolveCbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
    for (auto& frame : frame_resources_) {
        frame.resolve_constants = device_->CreateBuffer(resolveCbDesc);
        frame.resolve_set = device_->CreateDescriptorSet({resolve_descriptor_layout_});
        if (frame.resolve_constants == rhi::handles::INVALID_RESOURCE || frame.resolve_set == rhi::handles::INVALID_DESCRIPTOR_SET)
            PRIMAL_LOG_STREAM(Error, "Render") << "Visibility resolve frame resource allocation failed" << std::endl;
    }
    
    // std::cout << "[GPUDrivenDrawPipeline] Visibility Buffer Resolve resources created successfully!" << std::endl;
    
    return true;
}

bool GPUDrivenDrawPipeline::CreateDescriptorSets() {
    // std::cout << "[GPUDrivenDrawPipeline] Creating descriptor sets..." << std::endl;

    // Create descriptor set layouts for Visibility Buffer pipeline
    if (visibility_pipeline_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        // Create bindings array
        static rhi::DescriptorSetLayoutBinding visibilityBindings[4];

        // Binding 0: Cluster ID (uniform buffer)
        visibilityBindings[0].binding = 0;
        visibilityBindings[0].descriptorType = rhi::DescriptorType::UniformBuffer;
        visibilityBindings[0].descriptorCount = 1;
        visibilityBindings[0].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel;

        // Binding 1: Vertex positions (storage buffer)
        visibilityBindings[1].binding = 1;
        visibilityBindings[1].descriptorType = rhi::DescriptorType::StorageBuffer;
        visibilityBindings[1].descriptorCount = 1;
        visibilityBindings[1].stageFlags = rhi::ShaderStage::Vertex;

        // Binding 2: Vertex normals (storage buffer)
        visibilityBindings[2].binding = 2;
        visibilityBindings[2].descriptorType = rhi::DescriptorType::StorageBuffer;
        visibilityBindings[2].descriptorCount = 1;
        visibilityBindings[2].stageFlags = rhi::ShaderStage::Vertex;

        // Binding 3: Vertex UVs (storage buffer)
        visibilityBindings[3].binding = 3;
        visibilityBindings[3].descriptorType = rhi::DescriptorType::StorageBuffer;
        visibilityBindings[3].descriptorCount = 1;
        visibilityBindings[3].stageFlags = rhi::ShaderStage::Vertex;

        // Create the layout
        rhi::DescriptorSetLayoutDesc visibilityLayoutDesc{};
        visibilityLayoutDesc.bindingCount = 4;
        visibilityLayoutDesc.bindings = visibilityBindings;

        global_descriptor_layout_ = device_->CreateDescriptorSetLayout(visibilityLayoutDesc);
        if (global_descriptor_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            // std::cout << "[GPUDrivenDrawPipeline] Visibility descriptor layout created successfully" << std::endl;
        }

        // TODO: Create descriptor pool and allocate descriptor sets
        // std::cout << "[GPUDrivenDrawPipeline] Descriptor layout creation - PLACEHOLDER for set allocation" << std::endl;
    }

    // Create descriptor set layouts for GPU Draw pipeline
    if (draw_pipeline_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
//        std::cout << "[GPUDrivenDrawPipeline] Creating GPU Draw descriptor sets..." << std::endl;
//        std::cout << "  draw_descriptor_layout_: " << draw_descriptor_layout_ << std::endl;
//        std::cout << "  frame_resources_.size(): " << frame_resources_.size() << std::endl;

        // Allocate 3 descriptor sets for triple buffering
        for (u32 i = 0; i < 3; ++i) {
            if (i < frame_resources_.size()) {
                frame_resources_[i].global_draw_descriptor_set = device_->CreateDescriptorSet({draw_descriptor_layout_});
//                std::cout << "  Frame " << i << " descriptor set: " << frame_resources_[i].global_draw_descriptor_set << std::endl;
                if (frame_resources_[i].global_draw_descriptor_set == rhi::handles::INVALID_DESCRIPTOR_SET) {
                    PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Failed to create descriptor set for frame " << i << std::endl;
                    return false;
                }
//                std::cout << "  Frame " << i << " camera buffer: " << frame_resources_[i].camera_constants_buffer << std::endl;
            }
        }
//        std::cout << "[GPUDrivenDrawPipeline] GPU Draw descriptor sets created successfully" << std::endl;
    }

    return true;
}

void GPUDrivenDrawPipeline::CancelDagStreaming() {
    if (dag_stream_) dag_stream_->cancel.store(true, std::memory_order_relaxed);
}

void GPUDrivenDrawPipeline::FinishDagSceneAfterDrain() {
    if (!dag_stream_) return;
    // The pipeline confirmed completion before joining the page reader.
    // Its mapped spare must be unmapped before any bank is destroyed.
    dag_stream_.reset();
    ReleaseRetiredDagBuffers(true, true);
    DestroyGlobalGeometryBuffers();
}

void GPUDrivenDrawPipeline::DestroyGlobalGeometryBuffers() {
    CancelDagStreaming();
    dag_stream_.reset();
    if (dag_voxel_instances_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(dag_voxel_instances_);
    dag_voxel_instances_ = rhi::handles::INVALID_RESOURCE;
    if (!retired_dag_buffers_.empty()) ReleaseRetiredDagBuffers(true);
    active_dag_layout_.reset();
    dag_instance_group_count_.clear();
    dag_group_resident_bits_.clear();
    cpu_packed_dag_.clear();
    dag_streaming_generation_applied_ = dag_requested_generation_ = 0;
    if (dag_streaming_active_ && dag_streaming_manager_) dag_streaming_manager_->ClearDagGroups();
    dag_streaming_active_ = false;
    // [PassDebugView 排查] 几何集签名重建用：销毁一次构建的全局几何缓冲。
    // 材质数据缓冲（editor_material_buffer_）不在此列——记录索引随
    // 注册递增，与几何集无关。
    if (global_meshlet_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(global_meshlet_buffer_);
    if (global_meshlet_vertices_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(global_meshlet_vertices_buffer_);
    if (global_meshlet_triangles_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(global_meshlet_triangles_buffer_);
    if (global_vertex_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(global_vertex_buffer_);
    if (global_element_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(global_element_buffer_);
    if (global_instance_data_buffer_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(global_instance_data_buffer_);
    global_meshlet_buffer_ = rhi::handles::INVALID_RESOURCE;
    global_meshlet_vertices_buffer_ = rhi::handles::INVALID_RESOURCE;
    global_meshlet_triangles_buffer_ = rhi::handles::INVALID_RESOURCE;
    global_vertex_buffer_ = rhi::handles::INVALID_RESOURCE;
    global_element_buffer_ = rhi::handles::INVALID_RESOURCE;
    global_instance_data_buffer_ = rhi::handles::INVALID_RESOURCE;
    instance_pose_ = {};
    total_meshlet_count_ = 0;
    cluster_map_entry_count_ = 0;
    for (auto& range : skinned_vertex_ranges_)
        for (auto& binding : range.bindings) animation::release_skinning_bindings(*device_, binding);
    skinned_vertex_ranges_.clear();
    total_meshlet_vertex_count_ = total_meshlet_triangle_count_ = total_vertex_count_ = 0;
    if (global_dag_layout_.buffer != rhi::handles::INVALID_RESOURCE)
        device_->DestroyBuffer(global_dag_layout_.buffer);
    global_dag_layout_ = {};
    cpu_dag_cache_.Clear();
    cpu_meshlet_cache_.clear();
    geometry_signature_ = 0;
    instance_meshlet_bases_.clear();
    merged_geometry_valid_ = false;
    results_ = {};
}

void GPUDrivenDrawPipeline::ReleaseRetiredDagBuffers(bool shutdown, bool waited) {
    if (shutdown) active_dag_layout_.reset();
    const auto& fences = device_->FrameSlotCompletions();
    for (auto it = retired_dag_buffers_.begin(); it != retired_dag_buffers_.end();) {
        if (waited || fences.Serial(it->slot) > it->serial) it->complete = true;
        // A layout denotes a recyclable native bank. Keep it in place
        // until the generation targeting that layout is published. A CPU
        // plan can use immutable offsets before the GPU releases the bank.
        if (shutdown) it->layout.reset();
        if (it->layout || !it->complete) { ++it; continue; }
        for (auto h : it->buffers)
            if (h != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(h);
        it = retired_dag_buffers_.erase(it);
    }
}

bool GPUDrivenDrawPipeline::PublishDagCut(DagCompactCut&& cut, u32 slot) {
    if (!cut.valid || cut.resident.size() != cpu_dag_cache_.groups.size()) return false;
    if (cut.headers.empty() && (!skinned_vertex_ranges_.empty() || !cut.base || cut.base->resident != cut.resident ||
                                !cut.patches.empty() || !cut.headerRanges.empty())) return false;
    const auto start = DagGeometryStream::Clock::now();
    const size_t resOff = global_dag_layout_.clusters_word_offset +
        size_t(global_dag_layout_.cluster_count) * (sizeof(rhi::RHIDagClusterMeta) / sizeof(u32));
    const size_t metadataWords = (resOff + cut.resident.size() + 3) & ~size_t(3);
    auto& stream = *dag_stream_;
    std::array<rhi::ResourceHandle*, 6> outputs{
        &global_dag_layout_.buffer, &global_meshlet_buffer_, &global_meshlet_vertices_buffer_,
        &global_meshlet_triangles_buffer_, &global_vertex_buffer_, &global_element_buffer_};
    const bool first = global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE;
    const bool replacePositions = first || stream.compactPositions;
    const bool delta = cut.base != nullptr;
    for (const auto& range : skinned_vertex_ranges_) {
        const u32 end = range.first_meshlet + range.meshlets;
        if (end > cut.headers.size()) return false;
        for (u32 i = range.first_meshlet; i < end; ++i)
            cut.headers[i].radius = cpu_meshlet_cache_[i].radius;
    }
    if (cut.donor && (first || cut.donor != active_dag_layout_)) return false;
    const auto restore = [&]() {
        if (!cut.donor) return true;
        // These dynamic buffers on Apple silicon are host visible. Only
        // read the immutable, CPU-uploaded suffix. Skinning writes the
        // disjoint eager prefix. No mapped address escapes this scope.
        const auto& cap = cut.donor->capacity;
        const auto* refs = static_cast<const u32*>(device_->MapBuffer(*outputs[2]));
        const auto* pos = static_cast<const DagPosition*>(device_->MapBuffer(*outputs[4]));
        const auto* attr = static_cast<const DagVertexElement*>(device_->MapBuffer(*outputs[5]));
        const bool ok = refs && pos && attr &&
            cut.RestoreStaticRows({refs, cap.index}, {pos, cap.vertex}, {attr, cap.vertex});
        if (attr) device_->UnmapBuffer(*outputs[5]);
        if (pos) device_->UnmapBuffer(*outputs[4]);
        if (refs) device_->UnmapBuffer(*outputs[2]);
        if (!ok) return false;
        cut.copies.clear();
        cut.retained.reset();
        return true;
    };
    if (delta && !restore()) return false;
    const u64 metadataBytes = u64(metadataWords) * sizeof(u32);
    // An exact static revisit omits the CPU copy, but every bank still
    // owns the complete header buffer including the duplicate root rows.
    const u64 headerCount = cut.headers.empty() ? cpu_meshlet_cache_.size() + stream.roots.size()
                                                : cut.headers.size();
    const u64 headerBytes = headerCount * sizeof(rhi::RHIMeshlet);
    bool reuseDense = false;
    RetiredDagBuffers next{};
    next.buffers.fill(rhi::handles::INVALID_RESOURCE);
    if (delta || cut.repack) {
        if (first || !cut.layout || retired_dag_buffers_.empty()) return false;
        auto& spare = retired_dag_buffers_.front();
        if (!spare.complete || !spare.layout || (delta && cut.base != spare.layout)) return false;
        // Fragmentation may require dense offsets even when the completed
        // bank is large enough. Reuse all six handles together and overwrite
        // all live ranges. A failed write still discards the whole spare.
        if (!delta && stream.compactPositions) {
            const DagRegion have = spare.layout->capacity;
            const std::array<u64, 6> sizes{metadataBytes, headerBytes, u64(have.index) * sizeof(u32),
                have.triangle, u64(have.vertex) * sizeof(DagPosition), u64(have.vertex) * sizeof(DagVertexElement)};
            reuseDense = cut.layout->FitsDense(have);
            for (size_t i = 0; reuseDense && i < sizes.size(); ++i) {
                u64 bytes = 0;
                reuseDense = device_->GetBufferByteSize(spare.buffers[i], bytes) && bytes >= sizes[i];
            }
            if (reuseDense) cut.layout->capacity = have;
        }
        if (delta || reuseDense) next = std::move(spare);
        else for (auto h : spare.buffers) device_->DestroyBuffer(h);
        retired_dag_buffers_.erase(retired_dag_buffers_.begin());
    }

    u64 uploaded = 0;
    const auto write = [&](size_t i, const void* data, u64 bytes, u64 offset, u64 capacity) {
        if (!data || !bytes || offset > capacity || bytes > capacity - offset ||
            ((bytes | offset) & 3u)) return false;
        uploaded += bytes;
        return device_->UpdateBufferData(next.buffers[i], data, bytes, offset);
    };
    const auto upload = [&](size_t i, const auto& data, const char* name, u64 count = 0,
                            const void* prefix = nullptr, u64 prefixBytes = 0) {
        rhi::BufferDesc desc{};
        const bool gather = cut.gatherDense && (i == 4 || i == 5);
        const u64 bytes = gather ? u64(cut.layout->live.vertex - cut.layout->pinned.vertex) * sizeof(*data.data())
                                 : u64(data.size()) * sizeof(*data.data());
        desc.size = count ? count * sizeof(*data.data()) : bytes;
        desc.bindFlags = u32(rhi::BufferUsageFlags::Storage) | u32(rhi::ResourceUsage::UnorderedAccess);
        desc.usage = rhi::GPUMemoryUsage::Dynamic;
        if (device_->GetPlatform() == rhi::RHIPlatform::Metal) desc.memoryUsage = desc.usage;
        desc.name = name;
        auto& h = next.buffers[i];
        if (!reuseDense) h = device_->CreateBuffer(desc);
        if (h == rhi::handles::INVALID_RESOURCE) return false;
        if (prefixBytes || gather) {
            const bool leased = (i==4 || i==5) && stream.pinnedVertices.count;
            if ((prefixBytes && !leased && !prefix) || prefixBytes > desc.size || bytes > desc.size - prefixBytes) return false;
            if (void* mapped = device_->MapBuffer(h)) {
                bool ok = true;
                if (gather) {
                    const auto old = *outputs[i];
                    const void* source = device_->MapBuffer(old);
                    ok = cut.GatherDenseRows(mapped, data.data(), source, sizeof(*data.data()),
                                             data.size(), cut.layout->live.vertex);
                    if (source) device_->UnmapBuffer(old);
                } else if (bytes) {
                    std::memcpy(static_cast<u8*>(mapped) + prefixBytes, data.data(), bytes);
                }
                // The static suffix is already in the mapped bank. Retire
                // its staging before touching the large animated prefix.
                if (ok && leased) {
                    if (i == 5) { cut.elements = {}; cut.elementStorage.reset(); }
                    else { cut.positions = {}; cut.positionStorage.reset(); }
                    stream.pinnedVertices.Write(mapped, i == 5);
                } else if (ok && prefixBytes) {
                    std::memcpy(mapped, prefix, prefixBytes);
                }
                device_->UnmapBuffer(h);
                if (!ok) return false;
                uploaded += prefixBytes + bytes;
                return true;
            }
            if (gather) return false; // Never upload sparse slices as contiguous data.
            std::unique_ptr<u8[]> scratch;
            if (leased) {
                scratch = std::unique_ptr<u8[]>(new u8[static_cast<std::size_t>(prefixBytes)]);
                stream.pinnedVertices.Write(scratch.get(), i==5);
                prefix = scratch.get();
            }
            return write(i, prefix, prefixBytes, 0, desc.size) &&
                   (!bytes || write(i, data.data(), bytes, prefixBytes, desc.size));
        }
        if (device_->GetPlatform() == rhi::RHIPlatform::Dawn)
            return write(i, data.data(), bytes, 0, desc.size);
        uploaded += bytes;
        return UploadGeometryBuffer(*device_, h, data.data(), bytes, desc.size);
    };
    // Retain the static starting view without speculative space. Mixed
    // cuts can return with a different vertex count even for the same
    // camera, so their first bank also needs the suffix growth reserve.
    const bool exactStart = first && !stream.pinEagerVertices;
    if (cut.layout && (exactStart || (device_->GetPlatform() != rhi::RHIPlatform::Metal &&
                                      device_->GetPlatform() != rhi::RHIPlatform::Vulkan)))
        cut.layout->capacity = cut.layout->live;
    const DagRegion capacity = cut.layout ? cut.layout->capacity : DagRegion{};
    const DagRegion prefix = cut.layout ? cut.layout->pinned : DagRegion{};
    const auto initializeMetadata = [&] {
        rhi::BufferDesc desc{};
        desc.name = "Dag.Metadata";
        desc.size = metadataBytes;
        desc.bindFlags = u32(rhi::BufferUsageFlags::Storage) | u32(rhi::ResourceUsage::UnorderedAccess);
        desc.usage = rhi::GPUMemoryUsage::Dynamic;
        if (device_->GetPlatform() == rhi::RHIPlatform::Metal) desc.memoryUsage = desc.usage;
        const auto buffer = next.buffers[0] = device_->CreateBuffer(desc);
        if (buffer == rhi::handles::INVALID_RESOURCE) return false;
        const auto pack = [&](u32* dst) {
            return WriteDagMetadata({dst, metadataWords}, cpu_dag_cache_.instance_meta,
                cpu_dag_cache_.nodes, cpu_dag_cache_.groups, cpu_dag_cache_.cluster_meta, cut.resident);
        };
        if (device_->GetPlatform() != rhi::RHIPlatform::Dawn) {
            if (void* mapped = device_->MapBuffer(buffer)) {
                const bool ok = pack(static_cast<u32*>(mapped));
                device_->UnmapBuffer(buffer);
                uploaded += metadataBytes;
                return ok;
            }
        }
        // Only unmappable buffers require a linear upload source.
        cpu_packed_dag_.resize(metadataWords);
        return pack(cpu_packed_dag_.data()) &&
               write(0, cpu_packed_dag_.data(), metadataBytes, 0, metadataBytes);
    };
    const auto update = [&]() {
        // Completed banks already contain this scene's immutable hierarchy,
        // including when we have to repack their geometry densely.
        if ((delta || reuseDense) && !write(0, cut.resident.data(), cut.resident.size() * sizeof(u32),
                                            resOff * sizeof(u32), metadataBytes)) return false;
        if (!delta) {
            if ((!reuseDense && !initializeMetadata()) ||
                !upload(1, cut.headers, "Dag.Meshlets") ||
                !upload(2, cut.indices, "Dag.Indices", capacity.index, stream.eagerIndices.data(),
                        u64(prefix.index) * sizeof(u32))) return false;
            // Dense uploads consume their sources synchronously. Once the layout
            // owns the live counts, release staging before allocating the next
            // buffer. Failed generations are discarded, never retried in place.
            if (cut.layout) { cut.indices = {}; cut.indexStorage.reset(); }
            if (!upload(3, cut.triangles, "Dag.Triangles", capacity.triangle,
                        stream.eagerTriangles.data(), prefix.triangle)) return false;
            if (cut.layout) { cut.triangles = {}; cut.triangleStorage.reset(); }
            // The live donor remains bound until all uploads succeed.
            // Fill retained rows only once the temporary index and
            // triangle arrays have been released.
            if (!restore()) return false;
            if (!replacePositions) return true;
            if (!stream.compactPositions)
                return upload(4, stream.positions, "Dag.Positions") && upload(5, stream.elements, "Dag.Elements");
            if (!upload(5, cut.elements, "Dag.Elements", capacity.vertex, stream.elements.data(),
                        u64(prefix.vertex) * sizeof(DagVertexElement))) return false;
            cut.elements = {};
            cut.elementStorage.reset();
            return upload(4, cut.positions, "Dag.Positions", capacity.vertex, stream.positions.data(),
                          u64(prefix.vertex) * sizeof(DagPosition));
        }
        for (const auto& range : skinned_vertex_ranges_) {
            constexpr u64 stride = sizeof(rhi::RHIMeshlet);
            if (!write(1, cut.headers.data() + range.first_meshlet, range.meshlets * stride,
                       range.first_meshlet * stride, headerBytes)) return false;
        }
        for (const auto& [begin, end] : cut.headerRanges) {
            constexpr u64 stride = sizeof(rhi::RHIMeshlet);
            if (begin >= end || end > cut.headers.size() ||
                !write(1, cut.headers.data() + begin, (end - begin) * stride, begin * stride, headerBytes))
                return false;
        }
        const auto transfer = [&](const auto& patch, auto&& store) {
            const auto& region = cut.layout->meshes[patch.mesh];
            const auto& src = patch.staging;
            const auto& dst = region.offset;
            const auto& n = region.count;
            const auto range = [&](size_t i, const auto& data, u32 from, u32 to, u32 length, u32 limit) {
                if (!length) return true;
                if (u64(from) + length > data.size()) return false;
                const u64 stride = sizeof(*data.data());
                return store(i, data.data() + from, length * stride, to * stride, limit * stride);
            };
            if (!range(2, cut.indices, src.index, dst.index, n.index, capacity.index) ||
                !range(3, cut.triangles, src.triangle, dst.triangle, n.triangle, capacity.triangle) ||
                !range(4, cut.positions, src.vertex, dst.vertex, n.vertex, capacity.vertex) ||
                !range(5, cut.elements, src.vertex, dst.vertex, n.vertex, capacity.vertex)) return false;
            return true;
        };
#if defined(__APPLE__) && defined(__aarch64__)
        // Large deltas target a completed, unpublished bank. Map only on
        // the render thread. Each patch owns a disjoint region of every
        // destination, and all copies join before unmapping or publishing.
        if (cut.coldBatch && cut.patches.size() >= DagGeometryStream::ParallelBatchSize &&
            (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
             device_->GetPlatform() == rhi::RHIPlatform::Metal)) {
            std::array<std::byte*, 6> mapped{};
            const std::array<u64, 6> limits{0, 0, u64(capacity.index) * sizeof(u32),
                capacity.triangle, u64(capacity.vertex) * sizeof(DagPosition),
                u64(capacity.vertex) * sizeof(DagVertexElement)};
            size_t count = 2;
            for (; count < mapped.size(); ++count) {
                u64 size = 0;
                if (!device_->GetBufferByteSize(next.buffers[count], size) || size < limits[count]) break;
                mapped[count] = static_cast<std::byte*>(device_->MapBuffer(next.buffers[count]));
                if (!mapped[count]) break;
            }
            const bool ready = count == mapped.size();
            std::atomic<bool> failed{};
            std::array<u64, DagGeometryStream::MaxLanes> copied{};
            if (ready) {
                stream.RunBatch(cut.patches.size(), [&](u32 lane, size_t j) {
                    if (!transfer(cut.patches[j], [&](size_t i, const void* src, u64 n, u64 offset, u64 limit) {
                        if (!src || !n || offset > limit || n > limit - offset || ((n | offset) & 3u))
                            return false;
                        std::memcpy(mapped[i] + offset, src, n);
                        copied[lane] += n;
                        return true;
                    })) failed.store(true, std::memory_order_relaxed);
                }, 0, 4);
            }
            while (count > 2) device_->UnmapBuffer(next.buffers[--count]);
            if (ready) {
                for (auto n : copied) uploaded += n;
                return !failed.load(std::memory_order_relaxed);
            }
        }
#endif
        for (const auto& patch : cut.patches)
            if (!transfer(patch, write)) return false;
        return true;
    };
    if (!update()) {
        // Writes may already have modified the spare. Discard its layout and
        // handles together. No published handle or residency bit was touched.
        for (auto h : next.buffers)
            if (h != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(h);
        return false;
    }
    for (size_t i = 0; i < (replacePositions ? 6u : 4u); ++i)
        std::swap(*outputs[i], next.buffers[i]);
    stream.ObservePublication(active_dag_layout_);
    next.layout = std::move(active_dag_layout_);
    if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan || device_->GetPlatform() == rhi::RHIPlatform::Metal)
        active_dag_layout_ = cut.layout;
    if (!first) {
        next.complete = false;
        next.slot = slot;
        next.serial = device_->FrameSlotCompletions().Serial(slot);
        retired_dag_buffers_.push_back(std::move(next));
    }
    dag_group_resident_bits_.assign(cut.resident.begin(), cut.resident.end());
    ++dag_cut_serial_;
    dag_streaming_generation_applied_ = cut.generation;
    const DagRegion live = cut.layout ? cut.layout->live :
        DagRegion{static_cast<u32>(cut.indices.size()), static_cast<u32>(cut.triangles.size()),
                  static_cast<u32>(stream.compactPositions ? cut.positions.size() : stream.positions.size())};
    total_meshlet_vertex_count_ = live.index;
    total_meshlet_triangle_count_ = live.triangle;
    total_vertex_count_ = live.vertex;
    const double publishMs = DagGeometryStream::Ms(start);

    if (first || std::getenv("PRIMAL_DAG_STREAM_STATS")) {
        u64 bankBytes = (cut.layout ? capacity : live).Bytes() + headerBytes + metadataBytes;
        for (const auto& item : retired_dag_buffers_)
            if (item.layout) bankBytes += item.layout->capacity.Bytes() + headerBytes + metadataBytes;
        u64 headerUpload = delta ? 0 : headerBytes;
        for (const auto& range : cut.headerRanges) headerUpload += (range.end - range.begin) * sizeof(rhi::RHIMeshlet);
        PRIMAL_LOG_STREAM(Info, "Render") << "[DagStream] generation=" << cut.generation
            << " resident=" << std::count(cut.resident.begin(), cut.resident.end(), 1u)
            << " reads=" << cut.reads << " evicted=" << cut.evictions
            << " read_bytes=" << cut.bytesRead << " cache_bytes=" << cut.pageBytes
            << " index_bytes=" << u64(live.index) * sizeof(u32) + live.triangle
            << " positions=" << total_vertex_count_ << " source_positions=" << stream.positions.size() + stream.pinnedVertices.count + stream.leasedPositions
            << " copied_meshes=" << std::count_if(cut.patches.begin(), cut.patches.end(),
                [&](const auto& patch) { return cut.donor && cut.copyMesh[patch.mesh]; })
            << " pinned_source=" << stream.pinnedVertices.count
            << " leased_positions=" << stream.leasedPositions
            << " remap_bytes=" << cut.remapBytes + (stream.localRemap.capacity() + stream.remap.capacity()) * sizeof(u32)
            << " attribute_scratch=" << cut.attributeScratchBytes
            << " attribute_bytes=" << u64(total_vertex_count_) * (sizeof(DagPosition) + sizeof(DagVertexElement))
            << " read_ms=" << cut.readMs << " compact_ms=" << cut.buildMs << " publish_ms=" << publishMs
            << " vertex_read_ms=" << cut.vertexReadMs << " vertex_read_bytes=" << cut.vertexReadBytes
            << " upload_bytes=" << uploaded << " delta=" << u32(delta) << " repack=" << u32(cut.repack)
            << " reused_bank=" << u32(reuseDense) << " reused_meshes=" << cut.reusedMeshes << " rebuilt_meshes=" << cut.patches.size()
            << " live_bytes=" << live.Bytes() << " capacity_bytes=" << (cut.layout ? capacity : live).Bytes()
            << " cold_batch=" << int(cut.coldBatch) << " bank_bytes=" << bankBytes << " worker_ms=" << cut.readMs + cut.buildMs
            << " header_bytes=" << headerUpload << " header_total=" << headerBytes
            << " header_ranges=" << cut.headerRanges.size()
            << " retiring=" << retired_dag_buffers_.size() << std::endl;
    }
    return true;
}

void GPUDrivenDrawPipeline::PrefetchDagCameraCut(const math::m4x4& target, u32 framesUntilCut) {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    if (dag_streaming_active_ && dag_stream_) {
        dag_stream_->hint.target = target;
        dag_stream_->hint.remaining = framesUntilCut;
    }
#else
    (void)target;
    (void)framesUntilCut;
#endif
}

void GPUDrivenDrawPipeline::RequestDagStreaming(const RenderSceneSnapshot& scene_snapshot,
                                                const math::m4x4& currentView,
                                                const math::m4x4& projection_matrix,
                                                u64 frame, f32 pixel_error, bool cameraCut) {
    if (!dag_streaming_active_ || !dag_streaming_manager_ || !cpu_dag_cache_.IsValid()) return;
    auto& stream = *dag_stream_;
    if (stream.requestedFrame == frame) return;
    const auto& instances = scene_snapshot.GetInstanceData();
    if (instances.size() != cpu_dag_cache_.instance_meta.size()) return;
    // Hint selection also marks expiry and cancellation as discontinuities
    // to discard obsolete jobs. Only an actual view cut may wait for pages.
    const bool actualCut = cameraCut;
    const bool predicted = stream.hint.Select(currentView, cameraCut);
    const auto& view_matrix = predicted ? stream.hint.target : currentView;
    const math::m4x4 invView = rhi::math::Inverse(view_matrix);
    const f32 camPos[3] = {
        math::elem(invView, 3, 0), math::elem(invView, 3, 1), math::elem(invView, 3, 2)};
    const f32 projY = std::max(1e-4f, std::fabs(math::elem(projection_matrix, 1, 1)));
    const f32 errThreshold = std::max(0.0f, pixel_error) /
        static_cast<f32>(std::max(1u, visibility_config_.height));

    auto maxScale = [](const math::m4x4& w) -> f32 {
        const f32 c0 = std::sqrt(math::elem(w, 0, 0) * math::elem(w, 0, 0) +
                                 math::elem(w, 0, 1) * math::elem(w, 0, 1) +
                                 math::elem(w, 0, 2) * math::elem(w, 0, 2));
        const f32 c1 = std::sqrt(math::elem(w, 1, 0) * math::elem(w, 1, 0) +
                                 math::elem(w, 1, 1) * math::elem(w, 1, 1) +
                                 math::elem(w, 1, 2) * math::elem(w, 1, 2));
        const f32 c2 = std::sqrt(math::elem(w, 2, 0) * math::elem(w, 2, 0) +
                                 math::elem(w, 2, 1) * math::elem(w, 2, 1) +
                                 math::elem(w, 2, 2) * math::elem(w, 2, 2));
        return std::max(std::max(c0, c1), c2);
    };

    // Demand is per group. The manager closes it over *all* coarser parents.
    // Expand the side planes a little to prefetch before the next camera turn.
    const f32 projX = std::abs(math::elem(projection_matrix, 0, 0));
    const f32 forward = math::elem(projection_matrix, 2, 3) > 0.f ? 1.f : -1.f;
    constexpr f32 margin = 1.1f;
    // A queued view can be several frames old when it is published.
    // Shift only the spare frustum margin toward the incoming edge. The
    // current frustum remains covered even if the turn stops or reverses.
    constexpr f32 guard = margin - 1.f;
    const auto sweep = [&](u32 axis, f32 projection) {
        if (cameraCut || stream.requestedFrame == UINT64_MAX || frame <= stream.requestedFrame ||
            std::abs(math::elem(projection_matrix, 2, 3)) < 1.e-4f)
            return 0.f;
        return DagGeometryStream::GuardShift(stream.requestedView, currentView, axis, projection,
                                             forward, guard, math::elem(projection_matrix, 2, axis));
    };
    const float dx = sweep(0, projX), dy = sweep(1, projY);
    const bool previousTurn = stream.turning && frame > 0 && stream.requestedFrame == frame - 1;
    stream.turning = std::max(std::abs(dx), std::abs(dy)) > guard / rhi::MAX_FRAMES_IN_FLIGHT;
    // While panning, incoming clusters may be on screen by the time
    // the new cut is published. Keep the swept guard at equal priority.
    const bool prioritizeVisible = !stream.turning;
    struct Plane { f32 slope, scale; };
    const auto plane = [](f32 proj, f32 slope) {
        return Plane{slope, std::sqrt(proj * proj + slope * slope)};
    };
    const f32 visibleX = plane(projX, 1.f).scale, visibleY = plane(projY, 1.f).scale;
    const Plane left = plane(projX, margin - dx), right = plane(projX, margin + dx);
    const Plane bottom = plane(projY, margin - dy), top = plane(projY, margin + dy);
    for (u32 i = 0; i < instances.size(); ++i) {
        const auto& meta = cpu_dag_cache_.instance_meta[i];
        if ((meta.flags & 1u) == 0u) continue;
        const auto& world = instances[i].world_matrix;
        const f32 scale = maxScale(world);
        const auto localToView = view_matrix * world;
        for (u32 j = 0; j < dag_instance_group_count_[i]; ++j) {
            const u32 index = meta.group_base + j;
            const auto& group = cpu_dag_cache_.groups[index];
            const auto* c = group.lod_center;
            const auto v = localToView * math::v4{c[0], c[1], c[2], 1.f};
            const f32 z = forward * v.z;
            const f32 radius = group.lod_radius * scale;
            if (z + radius < 0.f || v.x * projX > right.slope * z + right.scale * radius ||
                -v.x * projX > left.slope * z + left.scale * radius ||
                 v.y * projY > top.slope * z + top.scale * radius ||
                -v.y * projY > bottom.slope * z + bottom.scale * radius) continue;
            const f32 error = rhi::ComputeDagPerspectiveProjectedError(
                c, group.lod_radius, group.simplified_error, world, scale, camPos, projY, 0.1f);
            if (error > errThreshold) {
                // Keep the first moving view on its original ordering.
                // On sustained turns, rank refinements by their projected
                // size, page cost and coverage. Keep a nonzero floor
                // for refinements that have yet to enter the swept view.
                float score = error;
                if (stream.turning) {
                    if (previousTurn) {
                        // Simplification spheres can extend far past the
                        // incoming edge. Rank the covered fraction using
                        // the constituent meshlets and the swept frustum.
                        u32 covered = 0, fine = 0;
                        for (u32 k = 0; k < group.cluster_count; ++k) {
                            const auto& h = cpu_meshlet_cache_[meta.cluster_base + group.first_cluster + k];
                            const auto a = localToView * math::v4{h.center[0], h.center[1], h.center[2], 1.f};
                            const float depth = forward * a.z, r = h.radius * scale;
                            if (depth + r >= 0.f && std::abs(a.x * projX - dx * depth) <= depth + r * visibleX &&
                                std::abs(a.y * projY - dy * depth) <= depth + r * visibleY) {
                                ++covered;
                                if (r * 4.f < radius && r * projY < 0.025f * depth) ++fine;
                            }
                        }
                        const float fraction = float(covered) / std::max(1u, u32(group.cluster_count));
                        const float angular = radius * projY / std::max(0.1f, z);
                        const float coverage = std::clamp(angular, 0.375f, 1.f);
                        // Use the covered fraction directly so a barely
                        // intersecting mesh cannot crowd out small visible
                        // details. The angular floor bounds the size bias.
                        const float weight = 0.0625f + 0.9375f * fraction;
                        score = error * std::sqrt(coverage) * weight / stream.pages[index].pageCost;
                        // Compact groups of many small meshlets lose thin silhouettes
                        // together. Favor their intermediate cut before leaf detail.
                        if (group.depth > 0 && group.cluster_count >= 8 && angular < 0.125f)
                            score *= 1.f + 3.f * float(fine) / float(group.cluster_count);
                    } else {
                        score /= std::sqrt(float(std::max(1u, u32(group.cluster_count))));
                    }
                }
                const u32 priority = static_cast<u32>(std::min(score * 1000000.f, 1000000000.f));
                // Guard-only requests may populate spare capacity, but must
                // not displace a visible refinement under pressure. Parents
                // inherit the maximum priority across all requesting views.
                const bool visible = std::abs(v.x) * projX <= z + radius * visibleX &&
                                     std::abs(v.y) * projY <= z + radius * visibleY;
                // A simplified group sphere can extend far beyond the
                // actual clusters. Test their bounds before spending the
                // visible priority tier, without suppressing guard requests.
                bool onScreen = false;
                if (prioritizeVisible && visible) {
                    for (u32 k = 0; k < group.cluster_count; ++k) {
                        const auto& h = cpu_meshlet_cache_[meta.cluster_base + group.first_cluster + k];
                        const auto a = localToView * math::v4{h.center[0], h.center[1], h.center[2], 1.f};
                        const f32 depth = forward * a.z, r = h.radius * scale;
                        if (depth + r >= 0.f && std::abs(a.x) * projX <= depth + r * visibleX &&
                            std::abs(a.y) * projY <= depth + r * visibleY) {
                            onScreen = true;
                            break;
                        }
                    }
                }
                const u32 demand = std::max(1u, priority) | (onScreen ? 0x40000000u : 0u);
                auto& stored = dag_request_priorities_[index];
                if (!stored) dag_request_touched_.push_back(index);
                stored = std::max(stored, demand);
            }
        }
    }

    stream.requestedProjection = projection_matrix;
    dag_request_batch_.clear();
    for (u32 index : dag_request_touched_) {
        dag_request_batch_.push_back({index, dag_request_priorities_[index]});
        dag_request_priorities_[index] = 0;
    }
    dag_request_touched_.clear();
    const auto generation = dag_streaming_manager_->SubmitDagRequestsAndProcess(
        frame, dag_request_batch_, nullptr, dag_requested_bits_);
    dag_requested_generation_ = generation;
    stream.ObserveView(currentView, frame, generation, cameraCut);
    stream.MarkView(frame, generation, actualCut);
    if (cameraCut) {
        if (std::getenv("PRIMAL_DAG_STREAM_STATS"))
            PRIMAL_LOG_STREAM(Info, "Render") << "[DagDemand] cull=" << frame << " generation=" << generation
                << " predicted=" << predicted << " applied=" << dag_streaming_generation_applied_;
        // A pan may accept partial progress. A discontinuous view must never
        // publish an in-flight generation from the other side of the cut.
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
        if (stream.pending.valid() && stream.pendingGeneration != generation) {
            stream.cancel.store(true, std::memory_order_relaxed);
            stream.discardPending = true;
        }
#endif
    }
}

void GPUDrivenDrawPipeline::ScheduleDagCut() {
    if (dag_stream_ && global_meshlet_buffer_ != rhi::handles::INVALID_RESOURCE)
        QueueDagCut(dag_stream_->requestedFrame, dag_requested_generation_);
}

void GPUDrivenDrawPipeline::QueueDagCut(u64 frame, u64 generation) {
#if !defined(__EMSCRIPTEN__) || defined(__EMSCRIPTEN_PTHREADS__)
    auto& stream = *dag_stream_;
    if (stream.discardPending && stream.pending.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        stream.pending.get();
        stream.mappedTriangles.reset();
        stream.discardPending = false;
    }
    if (stream.pending.valid() || generation == dag_streaming_generation_applied_ || frame < stream.retryAfter) return;
    const auto& bits = dag_requested_bits_;
    if (std::equal(bits.begin(), bits.end(), dag_group_resident_bits_.begin())) {
        stream.firstDeferred = UINT64_MAX;
        dag_streaming_generation_applied_ = generation;
        return;
    }
    stream.cancel.store(false, std::memory_order_relaxed);
    stream.pendingGeneration = generation;
    ReleaseRetiredDagBuffers(false);
    // Select only between generations. Move handles, offsets and their
    // completion serial together. Publication still checks the front fence.
    const bool urgent = stream.IsCut(frame, generation);
    auto& retired = retired_dag_buffers_;
    if (retired.size() == 2 && retired[0].layout && retired[1].layout) {
        if (urgent && retired[0].complete != retired[1].complete) {
            if (retired[1].complete) std::swap(retired[0], retired[1]);
        } else if (stream.PreferSecond(*retired[0].layout, *retired[1].layout, bits, urgent)) {
            std::swap(retired[0], retired[1]);
        }
    }
    if (retired.size() == 2 && retired.back().layout && retired.back().layout == stream.settled.lock() &&
        (stream.DeferMotion(frame, !retired.front().complete) ||
         stream.CoalesceSmallChange(frame, bits, dag_group_resident_bits_))) return;
    // Never allocate a fourth bank. A normal update may plan with a bank
    // still in flight, but cannot write it until its slot has completed.
    const bool preserve = !urgent && retired.size() == 1 && retired.front().layout &&
                          retired.front().layout == stream.settled.lock();
    stream.targetingBank = !retired.empty() && retired.front().layout && !preserve &&
                           (retired.front().complete || retired.size() >= 2);
    auto base = stream.targetingBank ? retired.front().layout : nullptr;
    std::shared_ptr<const DagResidentLayout> donor;
#if defined(__APPLE__) && defined(__aarch64__)
    // Retained corners can be recovered from the immutable displayed
    // suffix even when the destination is a different, completed bank.
    if ((urgent && stream.pinnedVertices.count) || (skinned_vertex_ranges_.empty() && !stream.pinEagerVertices))
        donor = active_dag_layout_;
#endif
    const bool staticRevisit = urgent && skinned_vertex_ranges_.empty();
    std::span<const u8> bankTriangles;
#if defined(__APPLE__) && defined(__aarch64__)
    // Only map a fence-complete, matching static bank. An unavailable
    // mapping leaves the original two-stream disk path in place.
    if (staticRevisit && base && retired.front().complete && base->resident == bits &&
        (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
         device_->GetPlatform() == rhi::RHIPlatform::Metal)) {
        const auto handle = retired.front().buffers[3];
        u64 bytes = 0;
        if (device_->GetBufferByteSize(handle, bytes) && bytes >= base->capacity.triangle) {
            if (auto* p = static_cast<const u8*>(device_->MapBuffer(handle))) {
                stream.mappedTriangles = {p, [dev = device_, handle](const u8*) { dev->UnmapBuffer(handle); }};
                bankTriangles = {p, base->capacity.triangle};
            }
        }
    }
#endif
    stream.pending = std::async(std::launch::async, [this, &stream, bankTriangles, donor,
                                                     bits = std::vector<u32>(bits), generation, staticRevisit,
                                                     urgent, base = std::move(base)]() mutable {
#if defined(__APPLE__)
        // A real cut blocks first-frame culling. Only its short-lived async
        // worker carries user-initiated QoS into the two synchronous batches.
        if (urgent) pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#else
        (void)urgent;
#endif
        const auto& headers = stream.bindHeaders.empty() ? cpu_meshlet_cache_ : stream.bindHeaders;
        return stream.Build(headers, std::move(bits), generation, base, donor, staticRevisit, bankTriangles);
    });
#else
    (void)frame;
    (void)generation;
#endif
}

bool GPUDrivenDrawPipeline::PrepareDagStreaming(const RenderSceneSnapshot& scene_snapshot,
                                                NaniteStreamingManager* streaming,
                                                const math::m4x4& view_matrix,
                                                const math::m4x4& projection_matrix,
                                                u64 frame,
                                                f32 pixel_error, u32 bufferIndex, rhi::RHICommandBuffer& cmd) {
    // A residency change may replace both destination buffers this frame.
    if (!PublishDagStreaming(scene_snapshot, streaming, view_matrix, projection_matrix,
                             frame, pixel_error, bufferIndex)) return false;
    if (skinned_vertex_ranges_.empty()) return true;
    if (dag_streaming_active_ && !UpdateMergedSkinning(scene_snapshot, &cmd, bufferIndex)) return false;
    if (std::getenv("PRIMAL_DAG_STREAM_STATS"))
        PRIMAL_LOG_STREAM(Info, "Render") << "[DagSkin] cull=" << frame
            << " generation=" << dag_streaming_generation_applied_ << " ranges=" << skinned_vertex_ranges_.size()
            << " recorded=" << (last_skin_recorded_ ? "true" : "false");
    return true;
}

bool GPUDrivenDrawPipeline::PublishDagStreaming(const RenderSceneSnapshot& scene_snapshot,
                                                NaniteStreamingManager* streaming,
                                                const math::m4x4& view_matrix,
                                                const math::m4x4& projection_matrix,
                                                u64 frame,
                                                f32 pixel_error, u32 bufferIndex) {
    if (streaming) dag_streaming_manager_ = streaming;
    if (!dag_streaming_active_ || !dag_streaming_manager_ || !cpu_dag_cache_.IsValid()) return true;

    ReleaseRetiredDagBuffers(false);
    RequestDagStreaming(scene_snapshot, view_matrix, projection_matrix, frame, pixel_error, false);
    auto& stream = *dag_stream_;
    const u64 generation = dag_requested_generation_;
    ScheduleDagCut();
    // Only the recording thread publishes buffers, before culling binds
    // the new geometry. Never write into a frame slot still used by the GPU.
    DagCompactCut cut;
#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    return true;
#else
    const auto writable = [&] {
        if (stream.targetingBank)
            return !retired_dag_buffers_.empty() && retired_dag_buffers_.front().complete;
        return retired_dag_buffers_.size() < rhi::MAX_FRAMES_IN_FLIGHT;
    };
    const bool trace = stream.IsCut(frame, generation) && std::getenv("PRIMAL_DAG_STREAM_STATS");
    const auto start = trace ? DagGeometryStream::Clock::now() : DagGeometryStream::Clock::time_point{};
    const bool prepared = stream.TakePrepared(frame, generation, cut, writable,
                                              [&] { QueueDagCut(frame, generation); });
    if (trace) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[DagCut] cull=" << frame << " generation=" << generation
            << " wait_ms=" << DagGeometryStream::Ms(start) << " writable=" << writable()
            << " ready=" << (prepared && cut.valid) << std::endl;
    }
    if (!prepared) return true;
    if (cut.generation != generation) {
        const auto& latest = dag_requested_bits_;
        if (std::equal(latest.begin(), latest.end(), dag_group_resident_bits_.begin()))
            dag_streaming_generation_applied_ = generation;
    }
#endif
    if (generation != dag_streaming_generation_applied_ &&
        (!cut.valid || !PublishDagCut(std::move(cut), bufferIndex))) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[DagStream] kept previous cut, failed group=" << cut.failedGroup;
        stream.retryAfter = frame + 60;
    }
    // A different demand may have arrived while the worker was busy.
    QueueDagCut(frame, generation);
    return true;
}


void GPUDrivenDrawPipeline::MarkSkinnedInstances(std::span<InstanceData> instances) const {
    if (skinned_vertex_ranges_.empty()) return;
    // Private ranges are appended in merged meshlet order. A packed batch
    // can start partway through a range, so test membership, not equality.
    for (auto& instance : instances) {
        if (!instance.cluster_count) continue;
        const auto it = std::lower_bound(skinned_vertex_ranges_.begin(), skinned_vertex_ranges_.end(),
            instance.meshlet_base, [](const SkinnedRange& range, u32 base) {
                return u64(range.first_meshlet) + range.meshlets <= base;
            });
        if (it != skinned_vertex_ranges_.end() && it->first_meshlet <= instance.meshlet_base)
            instance.culling_flags |= InstanceData::kSkipHZB;
    }
}

bool GPUDrivenDrawPipeline::ReplaceMergedInstances(const RenderSceneSnapshot& snapshot) {
    auto instances = snapshot.GetInstanceData();
    if (instances.empty() || instances.size() != instance_meshlet_bases_.size()) return false;
    for (u32 i = 0; i < instances.size(); ++i) {
        instances[i].meshlet_base = instance_meshlet_bases_[i];
        instances[i].source_instance_index = i;
    }
    MarkSkinnedInstances({instances.data(), static_cast<size_t>(instances.size())});
    rhi::BufferDesc desc{};
    desc.size = instances.size() * sizeof(InstanceData);
    desc.bindFlags = u32(rhi::BufferUsageFlags::Storage) | u32(rhi::ResourceUsage::UnorderedAccess);
    // An external command buffer is already recording when pose patches land.
    // Metal must map them directly, before this frame's draws and voxelization.
    desc.usage = desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
    auto replacement = device_->CreateBuffer(desc);
    if (!UploadGeometryBuffer(*device_, replacement, instances.data(), desc.size, desc.size)) {
        if (replacement != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(replacement);
        return false;
    }
    if (dag_stream_) {
        if (dag_stream_->voxelRanges.size() != instances.size()) {
            device_->DestroyBuffer(replacement);
            return false;
        }
        for (size_t i = 0; i < instances.size(); ++i) {
            const auto [base, count] = dag_stream_->voxelRanges[i];
            if (!count) continue;
            instances[i].meshlet_base = base;
            instances[i].cluster_count = count;
        }
        auto voxel = device_->CreateBuffer(desc);
        if (!UploadGeometryBuffer(*device_, voxel, instances.data(), desc.size, desc.size)) {
            if (voxel != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(voxel);
            device_->DestroyBuffer(replacement);
            return false;
        }
        if (dag_voxel_instances_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(dag_voxel_instances_);
        dag_voxel_instances_ = voxel;
    }
    // Earlier submissions retain their pose until their descriptors retire.
    if (global_instance_data_buffer_ != rhi::handles::INVALID_RESOURCE)
        device_->DestroyBuffer(global_instance_data_buffer_);
    global_instance_data_buffer_ = replacement;
    instance_pose_ = snapshot.GetDepthIdentity();
    return true;
}

namespace {
u64 MergedGeometryKey(const InstanceData& instance) {
    const auto* mesh = RenderMesh::GetByEntityId(instance.entity_id);
    const u64 owner = mesh && mesh->HasSkinning() ? u64(instance.entity_id) + 1 : 0;
    return (owner << 32) | instance.geometry_id;
}

// A skinned instance owns a private vertex range. Upload and culling must
// agree on the owner and its slot, even when two slots share the same asset.
u64 MergedGeometrySignature(const RenderSceneSnapshot& snapshot) {
    u64 signature = snapshot.GetGeometrySignature();
    const auto& instances = snapshot.GetInstanceData();
    for (size_t slot = 0; slot < instances.size(); ++slot) {
        const u64 key = MergedGeometryKey(instances[slot]);
        if (key >> 32)
            signature = (signature ^ (key * 0x9E3779B97F4A7C15ull + slot)) * 1099511628211ull;
    }
    return signature;
}
} // namespace

bool GPUDrivenDrawPipeline::RequiresVisibilityRaster() const {
    const char* force = std::getenv("PRIMAL_NANITE_FULL_VISIBILITY");
    return render_mode_ != GPURenderMode::GBuffer || device_->GetPlatform() != rhi::RHIPlatform::Vulkan ||
           (force && std::strcmp(force, "1") == 0) ||
           (lumencompare::enabled && lumencompare::Selected("Nanite.Visibility"));
}

bool GPUDrivenDrawPipeline::HasOpaqueMaterialCoverage(u32 material) const {
    // Both fragment coverage tests must be known. A foreign or incomplete
    // table cannot prove that a depth-only draw would cover the same pixels.
    if (editor_material_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_material_data_buffer_ != editor_material_buffer_ || material >= editor_material_count_ ||
        material >= editor_surfaces_.size() || editor_material_words_.size() / 12 <= material ||
        (editor_material_words_[12 * material + 11] & GPUMaterialRegistry::kMaterialAlphaClipFlag)) return false;
    if (!HasWorldSurfaceMaterials()) return true;
    const auto& surface = editor_surfaces_[material];
    return world_surface_material_count_ == editor_material_count_ && (!surface || !surface->values.masked);
}

bool GPUDrivenDrawPipeline::CanCullBatchSides(const RenderSceneSnapshot& snapshot) const {
    return batch_frustum_enabled_ && instance_pose_ == snapshot.GetDepthIdentity();
}

u32 GPUDrivenDrawPipeline::GetCullingMeshletCount(const RenderSceneSnapshot& snapshot) const {
    const auto& instances = snapshot.GetInstanceData();
    if (snapshot.HasPendingGeometry() || MergedGeometrySignature(snapshot) != geometry_signature_ ||
        snapshot.GetClusterRefCount() != cluster_map_entry_count_ ||
        snapshot.GetInstanceCount() != instances.size() || instances.empty() ||
        cluster_map_entry_count_ == 0 ||
        instance_meshlet_bases_.size() != instances.size() ||
        !merged_geometry_valid_ || total_meshlet_count_ == 0 ||
        global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE) {
        return 0;
    }
    return total_meshlet_count_;
}

void GPUDrivenDrawPipeline::UpdateGeometryData(const RenderSceneSnapshot& scene_snapshot) {
    UpdateGeometryData(scene_snapshot, false);
}

bool GPUDrivenDrawPipeline::UpdateMergedSkinning(const RenderSceneSnapshot& snapshot,
                                                 rhi::RHICommandBuffer* cmd, u32 slot) {
    const auto& instances = snapshot.GetInstanceData();
    if (instances.empty()) return true;
    if (skinned_vertex_ranges_.empty() && std::none_of(instances.begin(), instances.end(), [](const auto& instance) {
            const auto* mesh = RenderMesh::GetByEntityId(instance.entity_id);
            return mesh && mesh->HasSkinning();
        })) return true;

    last_skin_recorded_ = cmd != nullptr;
    if (slot >= rhi::MAX_FRAMES_IN_FLIGHT || !TryUpdateGeometryData(snapshot, false)) return false;
    for (auto& range : skinned_vertex_ranges_) {
        auto* mesh = RenderMesh::GetByEntityId(range.entity);
        if (!mesh || !mesh->UpdateSkinning(device_, slot, range.first_vertex, global_vertex_buffer_,
                global_element_buffer_, snapshot.GetSkinPose(range.entity), cmd, &range.bindings[slot])) {
            PRIMAL_LOG_STREAM(Error, "Render") << "Merged skinning failed for mesh entity " << range.entity;
            return false;
        }
    }
    return true;
}

void GPUDrivenDrawPipeline::UpdateGeometryData(const RenderSceneSnapshot& scene_snapshot, bool refreshInstances) {
    (void)TryUpdateGeometryData(scene_snapshot, refreshInstances);
}

bool GPUDrivenDrawPipeline::TryUpdateGeometryData(const RenderSceneSnapshot& scene_snapshot, bool refreshInstances,
                                                 const std::array<u64, 4>* drainedPose,
                                                 const std::function<void()>& selectInitialDagView) {
    if (!device_) return false;
    const auto failUpload = [this]() {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDraw] Incomplete merged geometry upload";
        DestroyGlobalGeometryBuffers();
        return false;
    };
    // [PassDebugView 排查] 快照实例数变化时打一条——观察编辑器 RG 路径下
    // 场景几何是否到达 Nanite。
    {
        static u32 s_lastInst = 0xFFFFFFFF;
        const u32 instCount = scene_snapshot.GetInstanceCount();
        if (instCount != s_lastInst) {
            s_lastInst = instCount;
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[NaniteGeo] snapshot instances=" << instCount
                << " builtMeshlets=" << total_meshlet_count_ << std::endl;
        }
    }
    // Even a newly available one-meshlet asset needs a fresh snapshot:
    // the placeholder has the same count but different bounds.
    if (scene_snapshot.HasPendingGeometry()) {
        if (total_meshlet_count_) DestroyGlobalGeometryBuffers();
        return false;
    }
    // Private skinned ranges have no valid bind-pose culling sphere.
    // Retain previous coverage as well: the SDF marks both footprints
    // with this same meshlet table when an animated blocker moves away.
    const auto expandSkinBounds = [&](auto& meshlets, bool upload) {
        for (const auto& range : skinned_vertex_ranges_) {
            const auto* pose = scene_snapshot.GetSkinPose(range.entity);
            if (!pose) continue;
            auto* data = meshlets.data() + range.first_meshlet;
            bool changed = false;
            for (u32 i = 0; i < range.meshlets; ++i) {
                auto& m = data[i];
                const float x = std::abs(m.center[0] - pose->center.x) + pose->extent.x;
                const float y = std::abs(m.center[1] - pose->center.y) + pose->extent.y;
                const float z = std::abs(m.center[2] - pose->center.z) + pose->extent.z;
                const float radius = std::nextafter(std::sqrt(x*x + y*y + z*z), std::numeric_limits<float>::infinity());
                if (radius > m.radius) {
                    m.radius = radius;
                    changed = true;
                }
            }
            if (changed && upload && !device_->UpdateBufferData(global_meshlet_buffer_, data,
                    range.meshlets * sizeof(*data), range.first_meshlet * sizeof(*data))) return false;
        }
        return true;
    };
    const auto& instanceData = scene_snapshot.GetInstanceData();
    std::optional<cpu_stall_audit::Scope> phase;
    phase.emplace("draw_geo.fast_path");
    if (total_meshlet_count_ > 0) {
        if (instanceData.empty()) { DestroyGlobalGeometryBuffers(); return true; }
        if (GetCullingMeshletCount(scene_snapshot)) {
            if (refreshInstances && !expandSkinBounds(cpu_meshlet_cache_, true)) return failUpload();
            if (!dag_stream_ && drainedPose && *drainedPose == instance_pose_ &&
                global_instance_data_buffer_ != rhi::handles::INVALID_RESOURCE) {
                u64 bytes = 0;
                for (const auto& range : scene_snapshot.DrawChanges()) {
                    const u64 size = range.count * sizeof(InstanceData);
                    std::vector<InstanceData> patch(instanceData.data() + range.first, instanceData.data() + range.first + range.count);
                    for (u32 j = 0; j < range.count; ++j) {
                        patch[j].meshlet_base = instance_meshlet_bases_[range.first + j];
                        patch[j].source_instance_index = range.first + j;
                    }
                    MarkSkinnedInstances(patch);
                    if (!device_->UpdateBufferData(global_instance_data_buffer_, patch.data(),
                                                   size, range.first * sizeof(InstanceData))) return failUpload();
                    bytes += size;
                }
                instance_pose_ = scene_snapshot.GetDepthIdentity();
                PRIMAL_LOG_STREAM(Info, "Render") << "[DrawMotion] instance_bytes=" << bytes;
                return true;
            }
            if ((refreshInstances || global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE) &&
                !ReplaceMergedInstances(scene_snapshot)) return failUpload();
            return true;
        }
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[NaniteGeo] geometry set changed — rebuilding global buffers (instances="
            << instanceData.size() << ")" << std::endl;
    }
    {
        phase.emplace("draw_geo.destroy_old");
        if (total_meshlet_count_) DestroyGlobalGeometryBuffers();
        phase.reset();
    }
    geometry_signature_ = MergedGeometrySignature(scene_snapshot);

    const u32 totalClusters = scene_snapshot.GetClusterRefCount();
    if (instanceData.size() != scene_snapshot.GetInstanceCount()) return failUpload();

    using PackedV3 = DagPosition;
    using VertexElement = DagVertexElement;
    const bool wantStream = !NeedsMaterialBatches() && culling_pipeline_ && culling_pipeline_->DagTraversalEnabled() &&
        dag_streaming_manager_ && dag_streaming_manager_->GetConfig().enable_dag_streaming;
    // DDGI source-triangle diagnostics address the original vertex numbers.
    const bool compactPositions = !std::getenv("DDGI_FIRST_NATIVE_NORMAL") &&
        !std::getenv("DDGI_ANALYTIC_FIRST_RHO") && !std::getenv("DDGI_ANALYTIC_FIRST_POSITION") &&
        !std::getenv("DDGI_ANALYTIC_FIRST_RHO_PREFIX");
    std::vector<DagGeometryStream::Page> pages;
    DagGeometryStream::PinnedVertices pinned;
    bool leasePrefix = wantStream && compactPositions &&
        (device_->GetPlatform()==rhi::RHIPlatform::Metal || device_->GetPlatform()==rhi::RHIPlatform::Vulkan);
    std::vector<std::shared_ptr<const rhi::RHIMeshAsset>> leases;
    u64 leasedPositions = 0;
    utl::vector<rhi::RHIMeshlet> mergedMeshlets;
    utl::vector<u32> mergedVertices;
    utl::vector<u8> mergedTriangles;
    utl::vector<PackedV3> mergedPositions;
    utl::vector<VertexElement> mergedElements;

    struct GeometryDagInfo {
        u32 node_base{0};
        u32 node_count{0};
        u32 group_base{0};
        u32 cluster_base{0};
        u32 cluster_count{0};
        u32 group_count{0};
        u32 max_depth{0};
        bool has_dag{false};
    };
    std::unordered_map<id::id_type, GeometryDagInfo> geometryDagMap;
    utl::vector<rhi::RHIDagHierarchyNode> mergedDagNodes;
    utl::vector<rhi::RHIDagClusterGroup>  mergedDagGroups;
    utl::vector<rhi::RHIDagClusterMeta>   mergedDagClusterMeta;
    u32 maxDagDepth = 0;
    u32 maxBvhHeight = 0;

    // Acquire each source once, including independent ranges for deforming
    // instances. Do not reserve the full payload of file-backed streaming pages.
    std::unordered_map<u64, std::shared_ptr<const rhi::RHIMeshAsset>> uniqueMeshes;
    u64 positionCount = 0, meshletCount = 0, vertexCount = 0, triangleBytes = 0;
    for (const auto& instance : instanceData) {
        if (!instance.cluster_count) continue;
        const u64 key = MergedGeometryKey(instance);
        auto [it, first] = uniqueMeshes.try_emplace(key);
        if (!first) continue;
        {
            cpu_stall_audit::Scope lock("draw_geo.asset_lock", cpu_stall_audit::Group::Adjacent);
            it->second = content::acquire_rhi_mesh_asset(content::get_rhi_mesh_id(instance.geometry_id));
        }
        if (!it->second) return failUpload();
        const auto& mesh = *it->second;
        const auto& dag = mesh.cluster_dag;
        const bool useDag = !(key >> 32) && dag.HasDag();
        if (!(wantStream && compactPositions && useDag && dag.page_source) && !leasePrefix)
            positionCount += mesh.vertex_pages ? mesh.vertex_pages->VertexCount() :
                mesh.position_buffer.size() / sizeof(PackedV3);
        if (useDag) {
            meshletCount += dag.clusters.size();
            if (!wantStream && dag.page_source) {
                vertexCount += dag.page_source->VertexCount();
                triangleBytes += dag.page_source->TriangleBytes();
            } else {
                vertexCount += dag.cluster_vertices.size();
                triangleBytes += dag.cluster_triangles.size();
            }
        } else {
            meshletCount += instance.cluster_count;
            vertexCount += mesh.meshlet_vertices.size();
            triangleBytes += mesh.meshlet_triangles.size();
        }
    }
    phase.emplace("draw_geo.cpu_pack");
    if (positionCount > std::min<u64>(UINT32_MAX, SIZE_MAX / sizeof(VertexElement)) ||
        meshletCount > std::min<u64>(UINT32_MAX, SIZE_MAX / sizeof(rhi::RHIMeshlet)) ||
        vertexCount > std::min<u64>(UINT32_MAX, SIZE_MAX / sizeof(u32)) ||
        triangleBytes > UINT32_MAX - 3u) return failUpload();
    mergedPositions.reserve(static_cast<std::size_t>(positionCount));
    mergedElements.reserve(static_cast<std::size_t>(positionCount));
    mergedMeshlets.reserve(static_cast<std::size_t>(meshletCount));
    mergedDagClusterMeta.reserve(static_cast<std::size_t>(meshletCount));
    mergedVertices.reserve(static_cast<std::size_t>(vertexCount));
    mergedTriangles.reserve(static_cast<std::size_t>(triangleBytes));

    auto appendGeometry = [&](const InstanceData& instance, u64 key) -> MergedGeometrySpan {
        const auto geometry = instance.geometry_id;
        const bool deform = (key >> 32) != 0;
        auto lease = std::move(uniqueMeshes.find(key)->second);
        if (!lease) return {};
        const bool legacySigns = LegacyNormalSignsEnabled(device_);
        if (lease->vertex_pages && (deform || !wantStream || !compactPositions || legacySigns ||
            !lease->cluster_dag.HasDag() || !lease->cluster_dag.page_source || lease->cluster_dag.groups.empty())) {
            auto full = std::make_shared<rhi::RHIMeshAsset>(*lease);
            if (!rhi::MaterializeVertexBuffers(*full)) return {};
            lease = std::move(full);
        }
        const auto& meshAsset = *lease;
        const auto& fileVertices = meshAsset.vertex_pages;
        if (!fileVertices && (meshAsset.position_buffer.empty() || meshAsset.position_buffer.size() % sizeof(PackedV3)))
            return {};
        const u64 positions = fileVertices ? fileVertices->VertexCount() :
            meshAsset.position_buffer.size() / sizeof(PackedV3);
        const u32 currentPositionOffset = leasePrefix ? pinned.count : static_cast<u32>(mergedPositions.size());
        if (positions > UINT32_MAX - currentPositionOffset) return {};
        const u32 posCount = static_cast<u32>(positions);
        if (deform) skinned_vertex_ranges_.push_back({instance.entity_id, currentPositionOffset,
            static_cast<u32>(mergedMeshlets.size()), instance.cluster_count});
        u32 sourceIndex = UINT32_MAX;
        if (!deform && wantStream && compactPositions && !legacySigns && meshAsset.cluster_dag.HasDag() &&
            meshAsset.cluster_dag.page_source && !meshAsset.cluster_dag.groups.empty() &&
            (fileVertices || meshAsset.element_buffer.size() == positions * 20 || meshAsset.element_buffer.size() == positions * 24)) {
            sourceIndex = static_cast<u32>(leases.size());
            leases.push_back(lease);
            leasedPositions += positions;
        } else if (!leasePrefix || legacySigns || meshAsset.cluster_dag.HasDag() || !pinned.Add(lease)) {
            // One incompatible source ends deferred packing. Preserve all
            // earlier offsets, then append this mesh through legacy conversion.
            pinned.Materialize(mergedPositions, mergedElements);
            leasePrefix = false;
            const u64 required = currentPositionOffset + positions;
            if (required > mergedPositions.capacity()) {
                const u64 capacity = mergedPositions.capacity();
                mergedPositions.reserve(std::max(required, capacity + capacity / 2));
            }
            mergedPositions.resize(required);
            std::memcpy(mergedPositions.data() + currentPositionOffset, meshAsset.position_buffer.data(),
                        meshAsset.position_buffer.size());

            const u32 elemCount = posCount;
            const u64 srcStride = meshAsset.element_buffer.size() / elemCount;
            if (srcStride == 24 || srcStride == 20) {
                const auto* srcData = meshAsset.element_buffer.data();
                for (u32 i = 0; i < elemCount; ++i)
                    mergedElements.push_back(PackDagElement(srcData + i * srcStride, static_cast<u32>(srcStride)));
            } else if (meshAsset.element_buffer.size() >= u64(elemCount) * 8) {
                // 8-byte source format (static_normal: color[3]+t_sign+normal[2]) - convert to 24-byte
                const u8* srcData = meshAsset.element_buffer.data();
                for(u32 i=0; i<elemCount; ++i) {
                    const u8* src = srcData + u64(i) * 8;
                    VertexElement dest{};
                    dest.colorTSign = (u32)src[0] | ((u32)src[1] << 8) | ((u32)src[2] << 16) | ((u32)src[3] << 24);
                    u16 n0 = *reinterpret_cast<const u16*>(src + 4);
                    u16 n1 = *reinterpret_cast<const u16*>(src + 6);
                    dest.normal = ((u32)n0 << 16) | (u32)n1;
                    dest.tangent = 0; // No tangent data
                    dest.padding = 0;
                    dest.uv = math::v2{0.0f, 0.0f};
                    mergedElements.push_back(dest);
                }
            } else {
                // Element buffer missing or wrong size - fill with defaults
                VertexElement defaultElem{};
                defaultElem.colorTSign = 0xFFFFFFFF;
                defaultElem.normal = 0x80008000; // {0, 0} → Z=1 (up)
                defaultElem.tangent = 0x80008000;
                defaultElem.uv = math::v2{0.0f, 0.0f};
                for(u32 i=0; i<elemCount; ++i) mergedElements.push_back(defaultElem);
            }

            if (legacySigns)
                RecoverLegacyRasterSigns(meshAsset, mergedElements, mergedElements.size() - elemCount);
        }

        auto verifyRadius = [&](rhi::RHIMeshlet& global) {
            // The cooked sphere can round inward. Verify the local radius
            // once per static meshlet, leaving HZB and shadow bounds intact.
            // The merged header's last word is zero for deforming geometry.
            static_assert(offsetof(rhi::RHIMeshlet, padding) == 60);
            global.padding = 0;
            if (!wantStream && batch_frustum_enabled_ && !deform) {
                double maxSquared = 0;
                for (u32 i = 0; i < global.vertex_count; ++i) {
                    const auto& p = mergedPositions[mergedVertices[global.vertex_offset + i]];
                    const double x = double(p.x) - global.center[0];
                    const double y = double(p.y) - global.center[1];
                    const double z = double(p.z) - global.center[2];
                    const double squared = x*x + y*y + z*z;
                    // This target uses fast math. Test the exponent bits
                    // explicitly so invalid geometry cannot enable culling.
                    const volatile u64 bits = std::bit_cast<u64>(squared);
                    if (((bits >> 52) & 0x7ffu) == 0x7ffu) { maxSquared = 0; break; }
                    maxSquared = std::max(maxSquared, squared);
                }
                if (maxSquared > 0) {
                    // Round a positive radius outward by one float ULP.
                    const u32 bits = std::bit_cast<u32>(float(std::sqrt(maxSquared)));
                    if (bits < 0x7f7fffffu) global.padding = bits + 1u;
                }
            }
        };

        if (!(key >> 32) && meshAsset.cluster_dag.HasDag()) {
            rhi::RHIClusterDagData eager;
            if (meshAsset.cluster_dag.page_source && !wantStream) eager = meshAsset.cluster_dag;
            const auto& dag = eager.page_source ? eager : meshAsset.cluster_dag;
            // The loader can run before graphics pipelines are available.
            // Recover the original eager layout if streaming cannot be used.
            if (eager.page_source) {
                auto& source = *eager.page_source;
                eager.cluster_vertices.resize(source.VertexCount());
                eager.cluster_triangles.resize(source.TriangleBytes());
                std::vector<u32> v;
                std::vector<u8> t;
                for (u32 local = 0; local < eager.groups.size(); ++local) {
                    if (eager.groups[local].first_cluster >= eager.clusters.size() || !source.ReadGroup(local, v, t)) return {};
                    const auto& first = eager.clusters[eager.groups[local].first_cluster];
                    if (u64(first.vertex_offset) + v.size() > eager.cluster_vertices.size() ||
                        u64(first.triangle_offset) + t.size() > eager.cluster_triangles.size()) return {};
                    std::copy(v.begin(), v.end(), eager.cluster_vertices.begin() + first.vertex_offset);
                    std::copy(t.begin(), t.end(), eager.cluster_triangles.begin() + first.triangle_offset);
                }
                eager.page_source.reset();
            }
            const auto& vertices = dag.cluster_vertices;
            const auto& triangles = dag.cluster_triangles;
            if (dag.clusters.size() > UINT32_MAX - mergedMeshlets.size() ||
                vertices.size() > UINT32_MAX - mergedVertices.size() ||
                triangles.size() > UINT32_MAX - 3u - mergedTriangles.size() ||
                dag.nodes.size() > UINT32_MAX - mergedDagNodes.size() ||
                dag.groups.size() > UINT32_MAX - mergedDagGroups.size()) {
                return {};
            }
            const u32 clusterBase = static_cast<u32>(mergedMeshlets.size());
            const u32 vertexBase = static_cast<u32>(mergedVertices.size());
            const u32 triangleBase = static_cast<u32>(mergedTriangles.size());
            const u32 nodeBase = static_cast<u32>(mergedDagNodes.size());
            const u32 groupBase = static_cast<u32>(mergedDagGroups.size());
            for (u32 idx : vertices) {
                if (idx >= posCount) return {};
                mergedVertices.push_back(idx + currentPositionOffset);
            }
            const auto& file = dag.page_source;
            if (wantStream) {
                for (u32 local = 0; local < dag.groups.size(); ++local) {
                    const auto& group = dag.groups[local];
                    if (!group.cluster_count || u64(group.first_cluster) + group.cluster_count > dag.clusters.size())
                        return {};
                    const auto& first = dag.clusters[group.first_cluster];
                    pages.push_back({file, local, first.vertex_offset, first.triangle_offset,
                                     sourceIndex == UINT32_MAX ? currentPositionOffset : 0u, {}, sourceIndex});
                }
            }
            for (const auto& dc : dag.clusters) {
                if (dc.vertex_count > kMeshletMaxVertices || dc.triangle_count > kMeshletMaxTriangles ||
                    u64(dc.vertex_offset) + dc.vertex_count > (file ? file->VertexCount() : vertices.size()) ||
                    u64(dc.triangle_offset) + 3u * dc.triangle_count > (file ? file->TriangleBytes() : triangles.size()) ||
                    dc.group_id >= dag.groups.size() ||
                    (dc.refined_group_id != rhi::kClusterDagInvalidRef && dc.refined_group_id >= dag.groups.size())) {
                    return {};
                }
                if (!file && !ValidLocalTriangleIndices(triangles.data(), triangles.size(), dc.triangle_offset,
                                               dc.triangle_count, dc.vertex_count)) {
                    return {};
                }
                rhi::RHIMeshlet ml{};
                ml.vertex_offset = dc.vertex_offset + vertexBase;
                ml.triangle_offset = dc.triangle_offset + triangleBase;
                ml.vertex_count = dc.vertex_count;
                ml.triangle_count = dc.triangle_count;
                std::memcpy(ml.cone_apex, dc.cone_apex, sizeof(f32) * 3);
                std::memcpy(ml.cone_axis, dc.cone_axis, sizeof(f32) * 3);
                ml.cone_cutoff = dc.cone_cutoff;
                std::memcpy(ml.center, dc.bounds_center, sizeof(f32) * 3);
                ml.radius = dc.bounds_radius;
                static_assert(sizeof(rhi::RHIMeshlet) == 64 && offsetof(rhi::RHIMeshlet, padding) == 60);
                mergedDagClusterMeta.push_back(rhi::RHIDagClusterMeta{
                    dc.group_id, dc.refined_group_id, dc.flags, dc.material_slot});
                verifyRadius(ml);
                mergedMeshlets.push_back(ml);
            }
            for (u8 idx : triangles) mergedTriangles.push_back(idx);
            for (const auto& n : dag.nodes) mergedDagNodes.push_back(n);
            for (const auto& g : dag.groups) mergedDagGroups.push_back(g);

            const u32 leafCount = dag.LeafClusterCount();
            const u32 dagClusters = static_cast<u32>(dag.clusters.size());
            maxDagDepth = std::max(maxDagDepth, dag.max_depth);
            if (!dag.nodes.empty()) {
                utl::vector<u32> nodeDepth(dag.nodes.size(), 0u);
                nodeDepth[0] = 1u;
                u32 meshHeight = 1u;
                for (u32 ni = 0; ni < dag.nodes.size(); ++ni) {
                    const u32 d = nodeDepth[ni];
                    if (d == 0u) continue;
                    for (u32 k = 0; k < rhi::kClusterDagFanout; ++k) {
                        const u32 ref = dag.nodes[ni].children[k].child_ref;
                        if (ref == rhi::kClusterDagInvalidRef || (ref & 0x80000000u) != 0u) continue;
                        const u32 child = ref & 0x00FFFFFFu;
                        if (child < dag.nodes.size()) {
                            nodeDepth[child] = d + 1u;
                            meshHeight = std::max(meshHeight, d + 1u);
                        }
                    }
                }
                maxBvhHeight = std::max(maxBvhHeight, meshHeight);
            }
            geometryDagMap[geometry] = GeometryDagInfo{
                nodeBase, static_cast<u32>(dag.nodes.size()), groupBase, clusterBase,
                dagClusters, static_cast<u32>(dag.groups.size()), dag.max_depth, true};
            return {leafCount, dagClusters};
        }

        auto appendMeshlets = [&](const auto& source) -> MergedGeometrySpan {
            const auto& vertices = source.meshlet_vertices;
            const auto& triangles = source.meshlet_triangles;
            if (source.meshlets.empty() || source.meshlets.size() > UINT32_MAX - mergedMeshlets.size() ||
                vertices.size() > UINT32_MAX - mergedVertices.size() ||
                triangles.size() > UINT32_MAX - 3u - mergedTriangles.size()) return {};
            const u32 vertexBase = static_cast<u32>(mergedVertices.size());
            const u32 triangleBase = static_cast<u32>(mergedTriangles.size());
            for (u32 idx : vertices) {
                if (idx >= posCount) return {};
                mergedVertices.push_back(idx + currentPositionOffset);
            }
            for (const auto& m : source.meshlets) {
                if (m.vertex_count > kMeshletMaxVertices || m.triangle_count > kMeshletMaxTriangles ||
                    u64(m.vertex_offset) + m.vertex_count > vertices.size() ||
                    u64(m.triangle_offset) + 3u * m.triangle_count > triangles.size()) return {};
                if (!meshAsset.meshlets.empty() &&
                    !ValidLocalTriangleIndices(triangles.data(), triangles.size(), m.triangle_offset,
                                               m.triangle_count, m.vertex_count)) return {};
                auto global = m;
                global.vertex_offset += vertexBase;
                global.triangle_offset += triangleBase;
                verifyRadius(global);
                if (key >> 32) global.cone_cutoff = 1.0f;
                mergedMeshlets.push_back(global);
                mergedDagClusterMeta.push_back({0u, rhi::kClusterDagInvalidRef, rhi::kDagClusterFlagLeaf, 0u});
            }
            for (u8 idx : triangles) mergedTriangles.push_back(idx);
            const auto count = static_cast<u32>(source.meshlets.size());
            return {count, count};
        };
        if (!meshAsset.meshlets.empty()) return appendMeshlets(meshAsset);
        SynthesizedMeshlets synthesized;
        SynthesizeMeshlets(meshAsset, synthesized);
        return appendMeshlets(synthesized);
    };

    if (!BuildMergedInstanceMeshletBasesWithSpans(instanceData, totalClusters, MergedGeometryKey, appendGeometry,
                                          instance_meshlet_bases_)) return failUpload();
    if (!totalClusters) return true;
    expandSkinBounds(mergedMeshlets, false);

    const u32 totalMeshlets = static_cast<u32>(mergedMeshlets.size());
    const u32 totalVertices = static_cast<u32>(mergedVertices.size());
    const u32 totalTriangles = static_cast<u32>(mergedTriangles.size());
    const bool streamDag = wantStream && !mergedDagGroups.empty();
    // A scene with no DAG, or even one nonpaged group, needs an
    // ordinary contiguous vertex array before upload.
    if (pinned.count && (!streamDag || leases.empty() ||
        !std::all_of(pages.begin(), pages.end(), [&](const auto& p) {
            return p.source && p.sourceIndex < leases.size() && leases[p.sourceIndex];
        }))) {
        pinned.Materialize(mergedPositions, mergedElements);
    }
    const u32 totalPositions = pinned.count ? pinned.count : static_cast<u32>(mergedPositions.size());
    const u32 totalElements = pinned.count ? pinned.count : static_cast<u32>(mergedElements.size());
    if (!streamDag) {
    phase.emplace("draw_geo.create_buffers");
    // R19（2026-11-16，run 43887484324）：本函数创建的全部全局 buffer 的
    // bindFlags 补显式 ResourceUsage::UnorderedAccess 位。D3D12 端 R16 reroute
    // 据此把宿主可见堆（Dynamic→UPLOAD）改道 DEFAULT+ALLOW_UNORDERED_ACCESS
    // ——set 写入侧对 t/u 双行的 UAV 视图（set=69/76/77/78 bindings 2-7，
    // canary 32 条点名）随标志齐备自然合法；填充路径见下方 UploadBuffer 的
    // UpdateBufferData 回落。其余后端零变化：Vulkan 的 Structured 类型映射
    // 已无条件蕴含 STORAGE usage 位（同位 OR）、Metal 忽略 bindFlags、Dawn
    // 仅在 type 未设时才读 bindFlags。
    // Meshlets
    rhi::BufferDesc meshletDesc{};
    meshletDesc.size = totalMeshlets * sizeof(rhi::RHIMeshlet);
    meshletDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage) | (u32)(rhi::ResourceUsage::UnorderedAccess);
    meshletDesc.usage = rhi::GPUMemoryUsage::Dynamic; // Changed to Dynamic
    global_meshlet_buffer_ = device_->CreateBuffer(meshletDesc);

    // Meshlet Vertices (Global Vertex Indices)
    rhi::BufferDesc meshletVerticesDesc{};
    meshletVerticesDesc.size = u64(totalVertices) * sizeof(u32);
    meshletVerticesDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage) | (u32)(rhi::ResourceUsage::UnorderedAccess);
    meshletVerticesDesc.usage = rhi::GPUMemoryUsage::Dynamic; // Changed to Dynamic
    global_meshlet_vertices_buffer_ = device_->CreateBuffer(meshletVerticesDesc);

    // Meshlet Triangles (Local Indices) — byte-packed u8.
    rhi::BufferDesc meshletTrianglesDesc{};
    const u32 triangleBytesPadded = (totalTriangles + 3u) & ~3u;
    meshletTrianglesDesc.size = triangleBytesPadded;
    meshletTrianglesDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage) | (u32)(rhi::ResourceUsage::UnorderedAccess);
    meshletTrianglesDesc.usage = rhi::GPUMemoryUsage::Dynamic; // Changed to Dynamic
    global_meshlet_triangles_buffer_ = device_->CreateBuffer(meshletTrianglesDesc);

    // Global Positions
    // Use packed float3 (12 bytes) to match Metal's packed_float3
    // Vulkan vertex pulling reads these buffers repeatedly in every shadow cascade.
    // Stage their uploads once so static and skinned geometry both use device memory.
    const auto platform = device_->GetPlatform();
    const bool deviceLocalGeometry = platform == rhi::RHIPlatform::Vulkan ||
        (!skinned_vertex_ranges_.empty() && platform != rhi::RHIPlatform::Metal);
    rhi::BufferDesc positionDesc{};
    positionDesc.size = totalPositions * sizeof(PackedV3);
    positionDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage) | (u32)(rhi::ResourceUsage::UnorderedAccess); // Vertex pulling
    positionDesc.usage = deviceLocalGeometry ? rhi::GPUMemoryUsage::Static : rhi::GPUMemoryUsage::Dynamic;
    global_vertex_buffer_ = device_->CreateBuffer(positionDesc);

    // 🔥 NEW: Global Elements (Normal, Tangent, UV)
    rhi::BufferDesc elementDesc{};
    elementDesc.size = totalElements * sizeof(VertexElement);
    elementDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage) | (u32)(rhi::ResourceUsage::UnorderedAccess);
    elementDesc.usage = positionDesc.usage;
    global_element_buffer_ = device_->CreateBuffer(elementDesc);

    // Publish a generation only once its raster and culling inputs are complete.
    auto upload = [this](rhi::ResourceHandle handle, const auto& source, const rhi::BufferDesc& desc) {
        return UploadGeometryBuffer(*device_, handle, source.data(),
                                    u64(source.size()) * sizeof(*source.data()), desc.size,
                                    desc.usage != rhi::GPUMemoryUsage::Static);
    };
    phase.emplace("draw_geo.upload_dynamic");
    if (!upload(global_meshlet_buffer_, mergedMeshlets, meshletDesc) ||
        !upload(global_meshlet_vertices_buffer_, mergedVertices, meshletVerticesDesc) ||
        !upload(global_meshlet_triangles_buffer_, mergedTriangles, meshletTrianglesDesc)) return failUpload();
    if (deviceLocalGeometry) phase.emplace("draw_geo.upload_static");
    if (!upload(global_vertex_buffer_, mergedPositions, positionDesc) ||
        !upload(global_element_buffer_, mergedElements, elementDesc)) return failUpload();

    }
    phase.emplace("draw_geo.dag_upload");
    cpu_meshlet_cache_ = std::move(mergedMeshlets);
    if (streamDag) {
        dag_stream_ = std::make_unique<DagGeometryStream>();
        auto& stream = *dag_stream_;
        // Pose bounds may grow while a worker builds a future cut. Give it
        // immutable source headers and patch the current radii at publication.
        if (!skinned_vertex_ranges_.empty()) stream.bindHeaders = cpu_meshlet_cache_;
        stream.pages = std::move(pages);
        stream.eagerIndices = std::move(mergedVertices);
        stream.eagerTriangles = std::move(mergedTriangles);
        stream.positions = std::move(mergedPositions);
        stream.elements = std::move(mergedElements);
        stream.compactPositions = compactPositions;
        // Rigid controls and animated actors share the same fast path when
        // every DAG group is paged. Never pin an eager DAG's finer LODs here.
        stream.pinEagerVertices = !skinned_vertex_ranges_.empty() ||
            (!stream.positions.empty() && !leases.empty() &&
             std::all_of(stream.pages.begin(), stream.pages.end(), [&](const auto& page) {
                 return page.source && page.sourceIndex < leases.size();
             }));
        if (pinned.count) {
            stream.pinEagerVertices = true;
            stream.pinnedVertices = std::move(pinned);
        }
        if (stream.pinEagerVertices)
            while (stream.eagerTriangles.size() % 4) stream.eagerTriangles.push_back(0);
        stream.meshes = std::move(leases);
        stream.leasedPositions = leasedPositions;
        stream.owner.assign(totalMeshlets, UINT32_MAX);
        stream.voxelRanges.resize(instanceData.size());
        for (const auto& [geometry, info] : geometryDagMap) {
            if (!info.has_dag) continue;
            for (u32 c = 0; c < info.cluster_count; ++c) {
                const auto mi = info.cluster_base + c;
                stream.owner[mi] = info.group_base + mergedDagClusterMeta[mi].group_id;
            }
        }
    }

    // If any mesh carries an offline ClusterDAG ("CDAG"), pack all 4 read-only
    // hierarchy tables into one 16B-aligned SSBO (zero overhead for legacy scenes).
    if (!mergedDagNodes.empty() && !mergedDagGroups.empty()) {
        utl::vector<rhi::RHIDagInstanceMeta> instDagMeta(instanceData.size());
        for (u32 i = 0; i < instanceData.size(); ++i) {
            const auto it = geometryDagMap.find(instanceData[i].geometry_id);
            if (!(MergedGeometryKey(instanceData[i]) >> 32) && it != geometryDagMap.end() && it->second.has_dag) {
                const auto& d = it->second;
                instDagMeta[i] = rhi::RHIDagInstanceMeta{
                    d.node_base, d.node_base, d.group_base,
                    instance_meshlet_bases_[i], d.cluster_count,
                    d.node_count, d.max_depth, 1u};
            } else {
                instDagMeta[i] = rhi::RHIDagInstanceMeta{
                    rhi::kClusterDagInvalidRef, 0u, 0u,
                    instance_meshlet_bases_[i], instanceData[i].cluster_count,
                    0u, 0u, 0u};
            }
        }
        if (u64(instDagMeta.size()) * 8 + u64(mergedDagNodes.size()) * 48 +
            u64(mergedDagGroups.size()) * 9 + u64(mergedDagClusterMeta.size()) * 4 + 3 >
            std::min<u64>(UINT32_MAX, SIZE_MAX / sizeof(u32))) return failUpload();
        const u32 instWords    = static_cast<u32>(instDagMeta.size()) * (sizeof(rhi::RHIDagInstanceMeta) / 4u);
        const u32 nodeWords    = static_cast<u32>(mergedDagNodes.size()) * (sizeof(rhi::RHIDagHierarchyNode) / 4u);
        const u32 groupWords   = static_cast<u32>(mergedDagGroups.size()) * (sizeof(rhi::RHIDagClusterGroup) / 4u);
        const u32 clusterWords = static_cast<u32>(mergedDagClusterMeta.size()) * (sizeof(rhi::RHIDagClusterMeta) / 4u);
        const u32 nodesOff     = instWords;
        const u32 groupsOff    = nodesOff + nodeWords;
        const u32 clustersOff  = groupsOff + groupWords;
        const u32 groupCount = static_cast<u32>(mergedDagGroups.size());
        const u32 resWords = groupCount;
        const u32 resPad = (4u - (resWords & 3u)) & 3u;
        const u32 totalWords = clustersOff + clusterWords + resWords + resPad;

        rhi::BufferDesc dagDesc{};
        dagDesc.size = u64(totalWords) * sizeof(u32);
        dagDesc.bindFlags = u32(rhi::BufferUsageFlags::Storage) | u32(rhi::ResourceUsage::UnorderedAccess);
        dagDesc.usage = rhi::GPUMemoryUsage::Dynamic;
        dagDesc.name = "GlobalClusterDagBuffer";
        auto dagBuf = streamDag ? rhi::handles::INVALID_RESOURCE : device_->CreateBuffer(dagDesc);
        if (!streamDag) {
            utl::vector<u32> packedDag(totalWords);
            if (!WriteDagMetadata(packedDag, instDagMeta, mergedDagNodes, mergedDagGroups,
                                  mergedDagClusterMeta, {}) ||
                !UploadGeometryBuffer(*device_, dagBuf, packedDag.data(), dagDesc.size, dagDesc.size)) {
                if (dagBuf != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(dagBuf);
                return failUpload();
            }
        }
        global_dag_layout_ = GlobalDagLayout{
            dagBuf, 0u, nodesOff, groupsOff, clustersOff,
            static_cast<u32>(instanceData.size()),
            static_cast<u32>(mergedDagNodes.size()),
            static_cast<u32>(mergedDagGroups.size()),
            totalMeshlets, maxDagDepth, maxBvhHeight};
        cpu_dag_cache_.instance_meta = std::move(instDagMeta);
        cpu_dag_cache_.nodes         = std::move(mergedDagNodes);
        cpu_dag_cache_.groups        = std::move(mergedDagGroups);
        cpu_dag_cache_.cluster_meta  = std::move(mergedDagClusterMeta);
        dag_streaming_active_ = streamDag;
        if (dag_streaming_active_) {
            dag_request_priorities_.assign(groupCount, 0);
            dag_request_touched_.clear();
            dag_request_touched_.reserve(groupCount);
            dag_request_batch_.reserve(groupCount);
            dag_requested_bits_.resize(groupCount);
            dag_group_resident_bits_.resize(groupCount, 1u);
            dag_instance_group_count_.resize(instanceData.size(), 0u);
            for (u32 i = 0; i < instanceData.size(); ++i) {
                const auto it = geometryDagMap.find(instanceData[i].geometry_id);
                if (!(MergedGeometryKey(instanceData[i]) >> 32) && it != geometryDagMap.end()) dag_instance_group_count_[i] = it->second.group_count;
            }
            dag_streaming_manager_->ClearDagGroups();
            std::unordered_map<id::id_type, std::pair<u32, u32>> voxelRanges;
            for (const auto& [geometry, info] : geometryDagMap) {
                if (!info.has_dag) continue;
                // Cooked max_depth is the next unused level after the last emit,
                // so the coarsest groups sit at max(group.depth), not dag.max_depth.
                const u32 rootBase = static_cast<u32>(dag_stream_->roots.size());
                u32 coarsest = 0;
                utl::vector<u8> refined(info.group_count, 0u);
                for (u32 local = 0; local < info.group_count; ++local) {
                    const u32 global = info.group_base + local;
                    if (global >= cpu_dag_cache_.groups.size()) return failUpload();
                    coarsest = std::max(coarsest, cpu_dag_cache_.groups[global].depth);
                }
                for (u32 c = 0; c < info.cluster_count; ++c) {
                    const u32 mi = info.cluster_base + c;
                    if (mi >= cpu_dag_cache_.cluster_meta.size()) return failUpload();
                    const u32 refinedId = cpu_dag_cache_.cluster_meta[mi].refined_group_id;
                    if (refinedId != rhi::kClusterDagInvalidRef && refinedId < info.group_count) {
                        refined[refinedId] = 1u;
                    }
                }
                for (u32 local = 0; local < info.group_count; ++local) {
                    const u32 global = info.group_base + local;
                    const auto& group = cpu_dag_cache_.groups[global];
                    u64 payload = 0;
                    for (u32 c = 0; c < group.cluster_count; ++c) {
                        const u32 mi = info.cluster_base + group.first_cluster + c;
                        if (mi >= cpu_meshlet_cache_.size()) return failUpload();
                        payload += DagClusterPayloadBytes(cpu_meshlet_cache_[mi].vertex_count,
                                                          cpu_meshlet_cache_[mi].triangle_count);
                    }
                    // Approximate one cluster by 512 bytes. Clamp tiny
                    // pages to one unit so they cannot dominate by size alone.
                    if (global >= dag_stream_->pages.size()) return failUpload();
                    dag_stream_->pages[global].pageCost = std::sqrt(std::max(1.f, float(payload) / 512.f));
                    // Root/terminal groups are never a finer refinement target.
                    // They are the last covering cut when budget cannot hold children.
                    const bool pinned = group.depth == coarsest || refined[local] == 0u;
                    if (pinned) {
                        for (u32 j = 0; j < group.cluster_count; ++j)
                            dag_stream_->roots.push_back(info.cluster_base + group.first_cluster + j);
                    }
                    if (!dag_streaming_manager_->RegisterDagGroup(global, geometry, local, group.depth,
                                                                  payload, pinned)) {
                        return failUpload();
                    }
                }
                if (dag_stream_->roots.size() > UINT32_MAX - totalMeshlets) return failUpload();
                voxelRanges.emplace(geometry, std::make_pair(totalMeshlets + rootBase,
                    static_cast<u32>(dag_stream_->roots.size()) - rootBase));
            }
            for (u32 i = 0; i < instanceData.size(); ++i) {
                const auto it = voxelRanges.find(instanceData[i].geometry_id);
                if (!(MergedGeometryKey(instanceData[i]) >> 32) && it != voxelRanges.end()) dag_stream_->voxelRanges[i] = it->second;
            }
            // A child can replace clusters from multiple coarser groups.
            // Keeping every ancestor resident prevents overlapping cuts after eviction.
            for (const auto& [geometry, info] : geometryDagMap) {
                if (!info.has_dag) continue;
                for (u32 c = 0; c < info.cluster_count; ++c) {
                    const auto& cm = cpu_dag_cache_.cluster_meta[info.cluster_base + c];
                    if (cm.refined_group_id != rhi::kClusterDagInvalidRef &&
                        !dag_streaming_manager_->RegisterDagDependency(
                            info.group_base + cm.refined_group_id, info.group_base + cm.group_id))
                        return failUpload();
                }
            }
            std::vector<u32> pinned(groupCount), selected;
            if (dag_streaming_manager_->CopyDagResidencyBits(pinned.data(), groupCount) != groupCount)
                return failUpload();
            const u64 rootGeneration = dag_streaming_manager_->DagResidencyGeneration();
            const u64 rootBytes = dag_streaming_manager_->DagResidentPayloadBytes();
            dag_requested_generation_ = rootGeneration;
            dag_requested_bits_ = pinned;
            if (selectInitialDagView && dag_stream_->compactPositions) selectInitialDagView();
            const u64 generation = dag_requested_generation_;
            const auto* option = std::getenv("PRIMAL_DAG_INITIAL_ROOTS_FIRST");
            const bool rootsFirst = option && std::strcmp(option, "1") == 0;
            if (!rootsFirst && generation != rootGeneration) selected = dag_requested_bits_;
            if (!dag_stream_->PublishInitial(cpu_meshlet_cache_, std::move(pinned), rootGeneration,
                    std::move(selected), generation, [&](DagCompactCut&& cut) {
                        return PublishDagCut(std::move(cut), 0);
                    }, rootsFirst)) return failUpload();
            const bool fallback = dag_streaming_generation_applied_ != generation;
            if (fallback) QueueDagCut(dag_stream_->requestedFrame, generation);
            PRIMAL_LOG_STREAM(Info, "Render") << "[GPUDraw] ClusterDAG streaming: groups="
                      << dag_streaming_manager_->DagRegisteredGroupCount()
                      << " resident=" << std::count(dag_group_resident_bits_.begin(), dag_group_resident_bits_.end(), 1u)
                      << " payload=" << (fallback ? rootBytes : dag_streaming_manager_->DagResidentPayloadBytes())
                      << "/" << dag_streaming_manager_->DagPayloadBudgetBytes()
                      << " initial_fallback=" << fallback << std::endl;
        }
        PRIMAL_LOG_STREAM(Info, "Render") << "[GPUDraw] ClusterDAG GPU buffer built: nodes="
                  << global_dag_layout_.node_count << " groups=" << global_dag_layout_.group_count
                  << " dagClusters=" << totalMeshlets << " maxDepth=" << maxDagDepth
                  << " maxBvhHeight=" << maxBvhHeight
                  << " bytes=" << dagDesc.size << std::endl;
    }

    phase.emplace("draw_geo.replace_instances");
    if (!ReplaceMergedInstances(scene_snapshot)) return failUpload();
    phase.reset();
    merged_geometry_valid_ = true;
    cluster_map_entry_count_ = totalClusters;
    ++meshlet_revision_;

    PRIMAL_LOG_STREAM(Info, "Render") << "[GPUDraw] Global buffers built: totalMeshlets=" << totalMeshlets
              << " totalPositions=" << totalPositions
              << " totalElements=" << totalElements
              << " totalInstances=" << instanceData.size() << std::endl;
//              << " instances (full InstanceData with material_id)" << std::endl;

    total_meshlet_count_ = totalMeshlets;

    // [PassDebugView 排查] 一次性回读材质数据缓冲头 48B，验证记录 0（白模默认）落地。
    // R11: 同上——无条件 WaitIdle()→gc_.Flush() 会把录制中 cmdbuf 引用的临时
    // framebuffer 提前销毁（VUID InvalidCommandBuffer-VkFramebuffer destroyed），
    // 默认关闭，仅 PRIMAL_NANITE_DIAG=1 时启用。
    if (const char* diag=std::getenv("PRIMAL_NANITE_DIAG");
        diag && diag[0]=='1' && global_material_data_buffer_ != rhi::handles::INVALID_RESOURCE) {
        rhi::BufferDesc rbDesc2{};
        rbDesc2.size = 48;
        rbDesc2.bindFlags = (u32)(rhi::BufferUsageFlags::TransferDst);
        rbDesc2.memoryUsage = rhi::GPUMemoryUsage::Readback;
        auto rb2 = device_->CreateBuffer(rbDesc2);
        if (rb2 != rhi::handles::INVALID_RESOURCE) {
            rhi::CommandBufferHandle cbh3 = device_->CreateCommandBuffer(rhi::CommandQueueType::Graphics);
            if (cbh3 != rhi::handles::INVALID_COMMAND_BUFFER) {
                rhi::RHICommandBuffer* cmd3 = rhi::GetCommandBuffer(cbh3);
                if (cmd3 && cmd3->Initialize() && cmd3->Begin()) {
                    cmd3->CopyBuffer(global_material_data_buffer_, rb2, 0, 0, 48);
                    cmd3->End();
                    rhi::QueueSubmitInfo sub3{};
                    sub3.cmdBuffer = cbh3;
                    device_->Submit(sub3);
                }
                device_->DestroyCommandBuffer(cbh3);
            }
            device_->WaitIdle();
            if (const u32* w = static_cast<const u32*>(device_->MapBuffer(rb2))) {
                if (FILE* f = std::fopen("/tmp/primal_mat_words.txt", "a")) {
                    std::fprintf(f, "[MatWords]");
                    for (int i = 0; i < 12; ++i) std::fprintf(f, " %08x", w[i]);
                    std::fprintf(f, "\n");
                    std::fclose(f);
                }
                device_->UnmapBuffer(rb2);
            }
            device_->DestroyBuffer(rb2);
        }
    }
    if (!streamDag) {
        total_meshlet_vertex_count_ = totalVertices;
        total_meshlet_triangle_count_ = totalTriangles;
        total_vertex_count_ = totalPositions;
    }
    
//    std::cout << "[GPUDrivenDrawPipeline] Global Buffers Built Successfully!" << std::endl;

    // 🔥 NEW DEBUG: Print critical buffer statistics
//    std::cout << "[GPUDrivenDrawPipeline] Buffer Statistics:" << std::endl;
//    std::cout << "  Total meshlets: " << totalMeshlets << std::endl;
//    std::cout << "  Total meshlet_vertices: " << totalVertices << std::endl;
//    std::cout << "  Total meshlet_triangles: " << totalTriangles << std::endl;
//    std::cout << "  Total positions: " << totalPositions << std::endl;
//    std::cout << "  Total instances: " << instanceDataFull.size() << std::endl;
    return true;
}

bool GPUDrivenDrawPipeline::CreateGeometryBuffers(u32 vertex_count, u32 index_count) {
//    std::cout << "[GPUDrivenDrawPipeline] Creating GPU geometry buffers..." << std::endl;

    if (vertex_count == 0 || index_count == 0) {
//        std::cout << "[GPUDrivenDrawPipeline]   Invalid geometry count" << std::endl;
        return false;
    }

    // Create vertex position buffer
    rhi::BufferDesc positionBufferDesc{};
    positionBufferDesc.size = vertex_count * sizeof(math::v3);
    positionBufferDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::Vertex);
    positionBufferDesc.usage = rhi::GPUMemoryUsage::Static;

    vertex_position_buffer_ = device_->CreateBuffer(positionBufferDesc);
    if (vertex_position_buffer_ != rhi::handles::INVALID_RESOURCE) {
//        std::cout << "[GPUDrivenDrawPipeline]   Vertex position buffer created: "
//                  << positionBufferDesc.size << " bytes" << std::endl;
    }

    // Create vertex normal buffer
    rhi::BufferDesc normalBufferDesc{};
    normalBufferDesc.size = vertex_count * sizeof(math::v3);
    normalBufferDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::Vertex);
    normalBufferDesc.usage = rhi::GPUMemoryUsage::Static;

    vertex_normal_buffer_ = device_->CreateBuffer(normalBufferDesc);
    if (vertex_normal_buffer_ != rhi::handles::INVALID_RESOURCE) {
//        std::cout << "[GPUDrivenDrawPipeline]   Vertex normal buffer created: "
//                  << normalBufferDesc.size << " bytes" << std::endl;
    }

    // Create vertex UV buffer
    rhi::BufferDesc uvBufferDesc{};
    uvBufferDesc.size = vertex_count * sizeof(math::v2);
    uvBufferDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::Vertex);
    uvBufferDesc.usage = rhi::GPUMemoryUsage::Static;

    vertex_uv_buffer_ = device_->CreateBuffer(uvBufferDesc);
    if (vertex_uv_buffer_ != rhi::handles::INVALID_RESOURCE) {
//        std::cout << "[GPUDrivenDrawPipeline]   Vertex UV buffer created: "
//                  << uvBufferDesc.size << " bytes" << std::endl;
    }

    // Create index buffer
    rhi::BufferDesc indexBufferDesc{};
    indexBufferDesc.size = index_count * sizeof(u32);
    indexBufferDesc.bindFlags = (u32)rhi::BufferUsageFlags::Index;
    indexBufferDesc.usage = rhi::GPUMemoryUsage::Static;

    index_buffer_ = device_->CreateBuffer(indexBufferDesc);
    if (index_buffer_ != rhi::handles::INVALID_RESOURCE) {
//        std::cout << "[GPUDrivenDrawPipeline]   Index buffer created: "
//                  << indexBufferDesc.size << " bytes" << std::endl;
    }

    // Check if all buffers were created successfully
    bool success = (vertex_position_buffer_ != rhi::handles::INVALID_RESOURCE) &&
                   (vertex_normal_buffer_ != rhi::handles::INVALID_RESOURCE) &&
                   (vertex_uv_buffer_ != rhi::handles::INVALID_RESOURCE) &&
                   (index_buffer_ != rhi::handles::INVALID_RESOURCE);

    if (success) {
//        std::cout << "[GPUDrivenDrawPipeline]   All geometry buffers created successfully" << std::endl;
    } else {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline]   Failed to create some geometry buffers" << std::endl;
    }

    return success;
}

void GPUDrivenDrawPipeline::UploadGeometryData(const RenderSceneSnapshot& scene_snapshot) {
//    std::cout << "[GPUDrivenDrawPipeline] Uploading test geometry data..." << std::endl;

    // Since we don't have direct access to the actual geometry data through the current API,
    // we'll create a simple test scene to verify the pipeline works

    // Create a simple cube or pyramid shape for testing
    std::vector<math::v3> positions;
    std::vector<math::v3> normals;
    std::vector<math::v2> uvs;
    std::vector<u32> indices;

    // Create a simple pyramid (5 vertices, 18 indices for 6 triangles)
    positions = {
        math::v3{0.0f, 0.5f, 0.0f},    // Top
        math::v3{-0.5f, -0.5f, 0.5f},  // Front left
        math::v3{0.5f, -0.5f, 0.5f},   // Front right
        math::v3{0.5f, -0.5f, -0.5f},  // Back right
        math::v3{-0.5f, -0.5f, -0.5f}  // Back left
    };

    // Create normals pointing outward
    normals = {
        math::v3{0.0f, 1.0f, 0.0f},    // Top normal
        math::v3{0.0f, -1.0f, 1.0f},   // Front left normal
        math::v3{0.0f, -1.0f, 1.0f},   // Front right normal
        math::v3{0.0f, -1.0f, -1.0f},  // Back right normal
        math::v3{0.0f, -1.0f, -1.0f}   // Back left normal
    };

    // Simple UV coordinates
    uvs = {
        math::v2{0.5f, 1.0f},  // Top
        math::v2{0.0f, 0.0f},  // Front left
        math::v2{1.0f, 0.0f},  // Front right
        math::v2{1.0f, 0.0f},  // Back right
        math::v2{0.0f, 0.0f}   // Back left
    };

    // Create pyramid triangles (18 indices for 6 faces, 3 triangles per face)
    indices = {
        // Front face
        0, 1, 2,
        // Right face
        0, 2, 3,
        // Back face
        0, 3, 4,
        // Left face
        0, 4, 1,
        // Bottom (2 triangles)
        1, 4, 3,
        1, 3, 2
    };

//    std::cout << "[GPUDrivenDrawPipeline]   Created test pyramid: "
//              << positions.size() << " vertices, " << indices.size() << " indices" << std::endl;

    // Upload test geometry to GPU buffers
    if (!positions.empty() && !indices.empty()) {
        // Upload positions
        void* pos_data = device_->MapBuffer(vertex_position_buffer_);
        if (pos_data) {
            memcpy(pos_data, positions.data(), positions.size() * sizeof(math::v3));
            device_->UnmapBuffer(vertex_position_buffer_);
//            std::cout << "[GPUDrivenDrawPipeline]   Test positions uploaded" << std::endl;
        }

        // Upload normals
        void* norm_data = device_->MapBuffer(vertex_normal_buffer_);
        if (norm_data) {
            memcpy(norm_data, normals.data(), normals.size() * sizeof(math::v3));
            device_->UnmapBuffer(vertex_normal_buffer_);
//            std::cout << "[GPUDrivenDrawPipeline]   Test normals uploaded" << std::endl;
        }

        // Upload UVs
        void* uv_data = device_->MapBuffer(vertex_uv_buffer_);
        if (uv_data) {
            memcpy(uv_data, uvs.data(), uvs.size() * sizeof(math::v2));
            device_->UnmapBuffer(vertex_uv_buffer_);
//            std::cout << "[GPUDrivenDrawPipeline]   Test UVs uploaded" << std::endl;
        }

        // Upload indices
        void* idx_data = device_->MapBuffer(index_buffer_);
        if (idx_data) {
            memcpy(idx_data, indices.data(), indices.size() * sizeof(u32));
            device_->UnmapBuffer(index_buffer_);
//            std::cout << "[GPUDrivenDrawPipeline]   Test indices uploaded" << std::endl;
        }

        // Update counts to match actual test data
        vertex_count_ = positions.size();
        index_count_ = indices.size();

//        std::cout << "[GPUDrivenDrawPipeline]   Test geometry data upload complete!" << std::endl;
    } else {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline]   Failed to create test geometry!" << std::endl;
    }
}

// Phase 9.3b: Draw streaming meshes via non-indexed DrawIndirect.
// Each StreamingMesh's indirect_args is a MTLDrawPrimitivesIndirectCommand
// {vertexStart, vertexCount, instanceCount, instanceStart} written by Pass 4 of
// the SurfaceNets GPU meshing kernel. v1 binds positions to slot 0 and elements
// (packed normal+uv) to slot 1, then issues one DrawIndirect per visible mesh.
// No index buffer is bound — the draw is non-indexed (vertexCount in the indirect
// args equals the index count from generation; the vertices are read sequentially).
// v1: relies on whatever material/pipeline is currently bound (Task 12 validates).
void GPUDrivenDrawPipeline::DrawStreamingMeshes(rhi::RHICommandBuffer* cmd_buffer) {
    if (render_scene_ == nullptr) return;

    // Iterate under RenderScene::mutex_ — a PCG node thread may concurrently
    // RegisterStreamingMesh / UpdateStreamingMesh / UnregisterStreamingMesh and
    // invalidate the vector reference returned by GetStreamingMeshes().
    render_scene_->ForEachStreamingMesh([&](const StreamingMeshRecord& sm) {
        if (!sm.visible || sm.tombstoned) return;
        if (sm.mesh == nullptr || !sm.mesh->IsValid()) return;

        // NOTE: v1 — draw_pipeline_ uses storage-buffer vertex pulling (no vertex
        // input attributes in the pipeline desc). This BindVertexBuffers call has
        // no effect until Task 12 introduces a dedicated vertex-input pipeline for
        // streaming meshes. Kept here so the binding site is already correct.
        rhi::ResourceHandle vb_handles[2] = { sm.mesh->positions, sm.mesh->elements };
        u64 vb_offsets[2] = { 0, 0 };
        cmd_buffer->BindVertexBuffers(0, 2, vb_handles, vb_offsets);

        // Non-indexed indirect draw. The indirect_args buffer contains a
        // MTLDrawPrimitivesIndirectCommand (4 x u32) written by the GPU meshing pass.
        cmd_buffer->DrawIndirect(sm.mesh->indirect_args, 0, 1);
    });
}

math::v2 GPUDrivenDrawPipeline::RasterJitterNDC(u32 frame, u32 sampleOffset) const {
    return jitter_enabled_
        ? utils::GetJitterOffset(frame + sampleOffset, visibility_config_.width, visibility_config_.height)
        : math::v2{0.0f, 0.0f};
}

bool GPUDrivenDrawPipeline::Execute(rhi::RHICommandBuffer* cmd_buffer,
                                   const RenderSceneSnapshot& scene_snapshot,
                                   const math::m4x4& view_matrix,
                                   const math::m4x4& projection_matrix,
                                   const CullingResults& culling_results,
                                   u32 frame_index,
                                   u32 buffer_index,
                                   NaniteStreamingManager* streaming,
                                   u32 jitterSampleOffset,
                                   bool requireVisibility) {
    if (!initialized_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Not initialized" << std::endl;
        return false;
    }

    // RenderGraph imports physical slots before recording. Only a successful
    // cull publishes the pair that can be consumed by the two raster passes.
    if (!cmd_buffer || buffer_index >= frame_resources_.size()) return false;
    // Dynamic and legacy camera constants share the same draw descriptor.
    // A busy slot cannot be overwritten by falling back to the legacy path.
    const bool pass2Draw = culling_pipeline_ && culling_pipeline_->HzbOcclusionPass2Ran();
    if (pass2Draw && frame_resources_[buffer_index].stage3_serial &&
        frame_resources_[buffer_index].stage3_command != cmd_buffer) return false;
    if (!pass2Draw && frame_resources_[buffer_index].stage3_serial) {
        if (!CanRecordSlot(buffer_index)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDraw] Stage 3 slot still in use: " << buffer_index;
            return false;
        }
        CompleteStage3Slot(buffer_index, frame_resources_[buffer_index].stage3_command);
    }
    if (scene_snapshot.GetInstanceCount() && scene_snapshot.GetClusterRefCount() &&
        (culling_results.indirect_args_buffer == rhi::handles::INVALID_RESOURCE ||
         culling_results.visible_cluster_list_buffer == rhi::handles::INVALID_RESOURCE ||
         (culling_pipeline_ && !culling_pipeline_->CanConsumeResults(culling_results, buffer_index)))) {
        results_ = {};
        has_prev_frame_ = false;
        return false;
    }

    // Both Stage3 passes clear their own depth, including world materials.
    // Keep visibility for explicit consumers, diagnostic captures and page
    // draw tests. No depth prepass data or visibility IDs feed Stage3.
    const bool drawVisibility = requireVisibility || streaming || RequiresVisibilityRaster();
    // Reserve before either pass clears its targets. Each extra list is
    // produced by the same slot as the first pair, checked above.
    if (culling_results.batch_meshlets != rhi::handles::INVALID_RESOURCE || !culling_results.additional_draws.empty()) {
        if (!culling_pipeline_ || culling_results.visible_cluster_count != scene_snapshot.GetClusterRefCount() ||
            culling_results.batch_meshlet_revision != meshlet_revision_ ||
            culling_results.batch_meshlets != global_meshlet_buffer_ ||
            culling_results.batch_instances != global_instance_data_buffer_ ||
            !GetCullingMeshletCount(scene_snapshot)) return false;
        auto& frame = frame_resources_[buffer_index];
        const auto reserveSets = [&](auto& sets, rhi::DescriptorSetLayoutHandle layout) {
            if (layout == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) return false;
            while (sets.size() < culling_results.additional_draws.size()) {
                const auto set = device_->CreateDescriptorSet({layout});
                if (set == rhi::handles::INVALID_DESCRIPTOR_SET) return false;
                sets.push_back(set);
            }
            return true;
        };
        if ((drawVisibility && !reserveSets(frame.extra_visibility_sets, visibility_descriptor_set_layout_)) ||
            (render_mode_ != GPURenderMode::VisibilityBufferOnly &&
             !reserveSets(frame.extra_draw_sets, draw_descriptor_layout_))) return false;
    }

    // Cache camera matrices for use in Stage3
    cached_view_matrix_ = view_matrix;
    cached_proj_matrix_ = projection_matrix;

    // First-frame: transition placeholder texture arrays (albedo/normal/ORM, 1×1
    // RGBA8_UNorm) from VK_IMAGE_LAYOUT_UNDEFINED to SHADER_READ_ONLY_OPTIMAL.
    // Without this, descriptor writes at Stage3 reference SHADER_READ_ONLY but the
    // images are still in UNDEFINED — vkQueueSubmit validation fires VUID for
    // each texture (3 errors). The pipeline owns these placeholder textures so
    // the transition belongs here, not in callers.
    if (!placeholder_textures_layout_done_) {
        rhi::ResourceBarrier barriers[3];
        barriers[0].resource = albedo_texture_array_;
        barriers[0].beforeState = rhi::ResourceState::Unknown;
        barriers[0].afterState  = rhi::ResourceState::ShaderResource;
        barriers[1].resource = normal_texture_array_;
        barriers[1].beforeState = rhi::ResourceState::Unknown;
        barriers[1].afterState  = rhi::ResourceState::ShaderResource;
        barriers[2].resource = orm_texture_array_;
        barriers[2].beforeState = rhi::ResourceState::Unknown;
        barriers[2].afterState  = rhi::ResourceState::ShaderResource;
        cmd_buffer->InsertBarrier(barriers, 3);
        placeholder_textures_layout_done_ = true;
    }

    // T4.6.5 part 24.1 (B4 fix): empty-scene no-op. UpdateGeometryData
    // early-returns leaving global buffers INVALID when the snapshot has no
    // instances; Stage2/3 would cascade-fail on INVALID descriptor writes.
    // Skip GPU stages cleanly + let StandardRenderPipeline continue to other
    // passes (HZB/Deferred/Blit) which don't depend on geometry.
    //
    // T4.6.5 part 24.8 (B7 fix): fire Stage3's render pass + transition GBuffer
    // textures to ShaderResource. Without this, the GBuffer textures stay in
    // UNDEFINED layout and DeferredLighting's descriptor reads (expecting
    // SHADER_READ_ONLY_OPTIMAL) trigger VUID-vkCmdDraw-None-09600. RenderGraph
    // skips barriers for imported resources (RenderGraph.cpp:337-340), so the
    // transition must happen here in the producer.
    if (scene_snapshot.GetInstanceCount() == 0 ||
        scene_snapshot.GetClusterRefCount() == 0) {
        // [PassDebugView 排查] 空场景命中时打一条（限频）。
        {
            static u32 s_emptyLogged = 0;
            if (s_emptyLogged++ % 300 == 0) {
                PRIMAL_LOG_STREAM(Info, "Render")
                    << "[NaniteGeo] empty-scene branch: instances="
                    << scene_snapshot.GetInstanceCount()
                    << " clusterRefs=" << scene_snapshot.GetClusterRefCount() << std::endl;
            }
        }
        if (final_render_pass_ != rhi::handles::INVALID_RENDER_PASS) {
            cmd_buffer->BeginRenderPass(final_render_pass_);
            cmd_buffer->EndRenderPass();

            // T4.6.5 part 24.8 (B7 fix): transition GBuffer color textures
            // (albedo/normal/orm/velocity) to ShaderResource. Depth is left
            // in DEPTH_STENCIL_ATTACHMENT_OPTIMAL from final_render_pass_ —
            // downstream HZB read needs ShaderResource but a separate
            // barrier fires VUID-vkCmdPipelineBarrier-None-01224 because the
            // render pass auto-transition already put the texture in a known
            // state. The depth UNDEFINED errors come from shadow cascade
            // textures, not final_depth_texture_.
            rhi::ResourceBarrier barriers[4];
            barriers[0].resource = gbuffer_albedo_texture_;
            barriers[0].beforeState = rhi::ResourceState::RenderTarget;
            barriers[0].afterState  = rhi::ResourceState::ShaderResource;
            barriers[0].subresource = rhi::RHI_ALL_SUBRESOURCES;
            barriers[0].queueFamily = 0xFFFFFFFF;
            barriers[1] = barriers[0]; barriers[1].resource = gbuffer_normal_texture_;
            barriers[2] = barriers[0]; barriers[2].resource = gbuffer_orm_texture_;
            barriers[3] = barriers[0]; barriers[3].resource = gbuffer_velocity_texture_;
            cmd_buffer->InsertBarrier(barriers, 4);
        }
        results_ = {};
        has_prev_frame_ = false;
        return true;
    }

    // Update geometry data from scene snapshot
    if (!TryUpdateGeometryData(scene_snapshot)) return false;

    // Stage 1: Cluster Binning
    if (!Stage1_ClusterBinning(cmd_buffer, scene_snapshot, culling_results, frame_index)) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Cluster Binning failed" << std::endl;
        return false;
    }

    // Optional page workload: the same packed headers and exact descriptor
    // range feed both raster stages. Unsupported requests keep the global SSBO.
    rhi::DescriptorBufferInfo meshlets{global_meshlet_buffer_, 0, ~0ULL};
    NaniteStreamingManager* pageOwner = nullptr;
    if (!dag_streaming_active_ && streaming && streaming->GetConfig().enable_meshlet_page_draw && merged_geometry_valid_ &&
        !scene_snapshot.GetInstanceData().empty() && cpu_meshlet_cache_.size() == total_meshlet_count_) {
        const auto page = streaming->RecordMeshletPage(*cmd_buffer, scene_snapshot.GetInstanceData()[0].geometry_id,
            meshlet_revision_, {cpu_meshlet_cache_.data(), total_meshlet_count_}, frame_index, buffer_index);
        if (page.buffer != rhi::handles::INVALID_RESOURCE) {
            meshlets = page;
            pageOwner = streaming;
        }
    }

    results_.visibility_buffer = rhi::handles::INVALID_RESOURCE;
    // Both rasters must cover the same pixels. Stage 2 has no jitter field
    // in its constants, so apply the same clip-space shift to its projection.
    const auto jitter = RasterJitterNDC(frame_index, jitterSampleOffset);
    if (drawVisibility) {
        const auto visibilityProjection = rhi::math::MatrixTranslation({jitter.x, jitter.y, 0.f}) * projection_matrix;
        if (!Stage2_VisibilityBuffer(cmd_buffer, scene_snapshot, view_matrix, visibilityProjection,
                                      culling_results, frame_index, buffer_index, meshlets, pageOwner)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Visibility Buffer failed" << std::endl;
            return false;
        }
        if (!culling_results.additional_draws.empty() &&
            results_.visibility_buffer == rhi::handles::INVALID_RESOURCE) return false;
    }

    // T4.6.5 part 39: Stage3 only runs in GBuffer (default) or Hybrid modes.
    // VisibilityBufferOnly mode skips Stage3 — downstream passes read
    // resolve_output_texture_ instead of GBuffer RTs.
    if (render_mode_ != GPURenderMode::VisibilityBufferOnly) {
        // Stage 3: GPU Draw Calls
        if (!Stage3_GPUDrawCalls(cmd_buffer, scene_snapshot, culling_results, !drawVisibility, frame_index, buffer_index,
                                meshlets, pageOwner, jitter)) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] GPU Draw Calls failed" << std::endl;
            return false;
        }
        // [PassDebugView 排查] 绘制统计变化时打一条（draws=0 → 没有可见几何）。
        {
            static u32 s_lastDraws = 0xFFFFFFFF;
            const u32 draws = results_.total_draw_calls;
            if (draws != s_lastDraws) {
                s_lastDraws = draws;
                PRIMAL_LOG_STREAM(Info, "Render")
                    << "[NaniteDraw] draw_calls=" << draws
                    << " cluster_refs=" << scene_snapshot.GetClusterRefCount()
                    << " total_meshlets=" << total_meshlet_count_ << std::endl;
            }
        }
    }

    if (drawVisibility) {
        resolve_slot_ = buffer_index;
        ResolveVisibilityBuffer(cmd_buffer);
    } else {
        // Resolve normally publishes final depth to HZB and the render graph.
        // This path has no visibility image to transition or resolve.
        rhi::ResourceBarrier depth{};
        depth.resource = final_depth_texture_;
        depth.beforeState = rhi::ResourceState::DepthStencil;
        depth.afterState = rhi::ResourceState::ShaderResource;
        cmd_buffer->InsertBarrier(&depth, 1);
    }

    if (const char* stats = std::getenv("PRIMAL_NANITE_RASTER_STATS"); stats && *stats == '1') {
        // Count recorded cluster commands only. CullingResults stores upper
        // bounds, so actual GPU counts must come from Culling.Order.
        const size_t batches = 1 + culling_results.additional_draws.size();
        const size_t vis = results_.visibility_buffer != rhi::handles::INVALID_RESOURCE ? batches : 0;
        const size_t gbuffer = render_mode_ == GPURenderMode::VisibilityBufferOnly ? 0 : batches;
        PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteRaster] frame=" << frame_index
            << " refs=" << scene_snapshot.GetClusterRefCount() << " batches=" << batches
            << " visibility_draws=" << vis << " gbuffer_draws=" << gbuffer
            << " repeated_lists=" << std::min(vis, gbuffer)
            << " commands_per_batch=" << culling_results.draw_command_count;
    }

    // [PassDebugView 排查] PRIMAL_NANITE_DIAG=1：读回 indirect args（GPU 写入的
    // 绘制参数）一次。instanceCount=0 = culling dispatch 输出空；>0 = draw 有
    // 实例但 raster 无像素。indirect buffer 为 Dynamic（shared），GPU 写后 CPU
    // 直读（此前已有 fence 的路径可安全读）。
    if (const char* e = std::getenv("PRIMAL_NANITE_DIAG"); e && e[0] == '1') {
        static bool s_diagDone = false;
        if (!s_diagDone && frame_index > 4 && culling_pipeline_) {
            s_diagDone = true;
            auto indirectHandle = culling_pipeline_->GetIndirectBuffer(buffer_index);
            auto counterHandle = culling_pipeline_->GetVisibleCounterBuffer(buffer_index);
            if (indirectHandle != rhi::handles::INVALID_RESOURCE) {
                if (void* m = device_->MapBuffer(indirectHandle)) {
                    const u32* args = static_cast<const u32*>(m);
                    u32 visibleFromCounter = 0xFFFFFFFF;
                    if (counterHandle != rhi::handles::INVALID_RESOURCE) {
                        if (void* cm = device_->MapBuffer(counterHandle)) {
                            visibleFromCounter = *static_cast<const u32*>(cm);
                            device_->UnmapBuffer(counterHandle);
                        }
                    }
                    PRIMAL_LOG_STREAM(Info, "Render")
                        << "[NaniteDiag] indirect args: vertexCount=" << args[0]
                        << " instanceCount=" << args[1]
                        << " firstVertex=" << args[2]
                        << " firstInstance=" << args[3]
                        << " | visibleCounter=" << visibleFromCounter << std::endl;
                    device_->UnmapBuffer(indirectHandle);
                } else {
                    PRIMAL_LOG_STREAM(Info, "Render")
                        << "[NaniteDiag] indirect args MapBuffer failed" << std::endl;
                }
            }
        }
    }

    if (frame_index == 0) {
//        std::cout << "[GPUDrivenDrawPipeline] Pipeline execution complete" << std::endl;
//        std::cout << "  Total Draw Calls: " << results_.total_draw_calls << std::endl;
//        std::cout << "  Total Clusters Rendered: " << results_.total_clusters_rendered << std::endl;
    }

    // Store current frame matrices for next frame's velocity computation
    if (!culling_pipeline_ || !culling_pipeline_->NeedsHzbOcclusionPass2()) {
        prev_view_matrix_ = cached_view_matrix_;
        prev_proj_matrix_ = cached_proj_matrix_;
        has_prev_frame_ = true;
    }

    return true;
}

bool GPUDrivenDrawPipeline::Stage1_ClusterBinning(rhi::RHICommandBuffer* cmd_buffer,
                                                   const RenderSceneSnapshot& scene_snapshot,
                                                   const CullingResults& culling_results,
                                                   u32 frame_index) {
    if (frame_index == 0) {
//        std::cout << "[GPUDrivenDrawPipeline] Stage 1: Cluster Binning" << std::endl;
    }

    // Always assume we have some bins, or base it on a maximum size, 
    // since we want this to be entirely GPU-driven
    // For CPU fallback, we can't do accurate binning without a readback,
    // but we can just use 1 bin that covers everything.
    results_.bin_count = 1;
    results_.total_clusters_rendered = 0; // Will be updated by GPU stats if needed

    // If we have a GPU binning pipeline, use it
    if (binning_pipeline_ != rhi::handles::INVALID_PIPELINE) {
        // TODO: Implement GPU-based cluster binning
        // 1. Bind compute pipeline
        // 2. Set descriptor sets with cluster data, bin buffers
        // 3. Dispatch compute shader
        // 4. Barrier for bin buffer writes

        if (frame_index == 0) {
//            std::cout << "[GPUDrivenDrawPipeline]   GPU binning - PLACEHOLDER" << std::endl;
//            std::cout << "[GPUDrivenDrawPipeline]   TODO: Implement compute shader dispatch" << std::endl;
        }

        // cmd_buffer->BindComputePipeline(binning_pipeline_);
        // cmd_buffer->Dispatch(...);
    } else {
        // CPU fallback: Simple binning based on cluster index
        if (frame_index == 0) {
//            std::cout << "[GPUDrivenDrawPipeline]   CPU binning fallback" << std::endl;
//            std::cout << "[GPUDrivenDrawPipeline]   Visible clusters: " << culling_results.visible_cluster_count << std::endl;
        }

        // Calculate bin count
        results_.bin_count = (culling_results.visible_cluster_count + binning_config_.max_clusters_per_bin - 1) /
                            binning_config_.max_clusters_per_bin;

        if (frame_index == 0) {
//            std::cout << "[GPUDrivenDrawPipeline]   Generated bins: " << results_.bin_count << std::endl;
        }

        // TODO: Actually implement CPU binning logic
        // For now, just track the counts
        results_.total_clusters_rendered = culling_results.visible_cluster_count;
    }

    return true;
}

// Stage 2 and Stage 3 use the same compact-list binding and full scene
// map. Stage 3 also binds each list's texture pages in the same pass.
template<class BindPages = decltype([](const ClusterDrawBatch&) {})>
static void DrawAdditionalClusters(rhi::RHIDeviceBase* device, rhi::RHICommandBuffer* cmd,
                                   std::span<const ClusterDrawBatch> batches, rhi::PipelineLayoutHandle layout,
                                   std::span<const rhi::DescriptorSetHandle> sets,
                                   std::span<rhi::WriteDescriptorSet> writes, rhi::DescriptorBufferInfo& list,
                                   const u32* dynamicOffset = nullptr, BindPages bindPages = {}) {
    for (size_t i = 0; i < batches.size(); ++i) {
        const auto& batch = batches[i];
        bindPages(batch);
        list.buffer = batch.visible_cluster_list_buffer;
        for (auto& w : writes) w.dstSet = sets[i];
        device->UpdateDescriptorSets(static_cast<u32>(writes.size()), writes.data());
        cmd->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, layout, 0, 1, &sets[i],
                                dynamicOffset ? 1u : 0u, dynamicOffset);
        for (u32 b = 0; b < batch.draw_command_count; ++b) cmd->DrawIndirect(batch.indirect_args_buffer, b * 16u, 1);
    }
}

bool GPUDrivenDrawPipeline::Stage2_VisibilityBuffer(rhi::RHICommandBuffer* cmd_buffer,
                                                    const RenderSceneSnapshot& scene_snapshot,
                                                    const math::m4x4& view_matrix,
                                                    const math::m4x4& projection_matrix,
                                                    const CullingResults& culling_results,
                                                    u32 frame_index,
                                                    u32 buffer_index,
                                                    const rhi::DescriptorBufferInfo& meshletInfo,
                                                    NaniteStreamingManager* pageOwner) {
    // T4.6.5 part 22.5: Stage2 rasterizes meshlets into visibility_buffer_
    // (R32_UINT packed (cluster_id << 8) | (primitive_id + 1)). Stage3 then rasterizes
    // the same meshlets to GBuffer using a separate pipeline. Both stages
    // share final_depth_texture_ as their depth attachment.
    //
    // Bail-out conditions: Stage2 only runs if the visibility pipeline,
    // render pass, per-frame CB, and descriptor set are all initialized.
    // On Dawn the R32_UInt storage format isn't always supported, so
    // visibility_buffer_ may be INVALID — skip silently in that case.
    // [PassDebugView 排查] 三个 INVALID 任一成立会静默跳过整个 visibility
    // raster——一次性日志定位编辑器路径的断链点。
    if (visibility_pipeline_ == rhi::handles::INVALID_PIPELINE ||
        visibility_render_pass_ == rhi::handles::INVALID_RENDER_PASS ||
        visibility_buffer_ == rhi::handles::INVALID_RESOURCE) {
        static bool s_stage2SkipLogged = false;
        if (!s_stage2SkipLogged) {
            s_stage2SkipLogged = true;
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[Stage2] SKIP: visibility_pipeline_="
                << (visibility_pipeline_ == rhi::handles::INVALID_PIPELINE ? "INVALID" : "ok")
                << " render_pass="
                << (visibility_render_pass_ == rhi::handles::INVALID_RENDER_PASS ? "INVALID" : "ok")
                << " buffer="
                << (visibility_buffer_ == rhi::handles::INVALID_RESOURCE ? "INVALID" : "ok")
                << std::endl;
        }
        return true;
    }

    // T4.6.5 part 30 X10: per-frame CB + descriptor set (triple-buffered).
    u32 visResourceIndex = buffer_index;
    if (visResourceIndex >= frame_resources_.size()) visResourceIndex = 0;
    FrameResource& visFrame = frame_resources_[visResourceIndex];
    const bool pass2Draw = culling_pipeline_ && culling_pipeline_->HzbOcclusionPass2Ran();
    if (pass2Draw) {
        if (visFrame.visibility_cb_pass2 == rhi::handles::INVALID_RESOURCE) {
            rhi::BufferDesc visCbDesc{};
            visCbDesc.size = 256;
            visCbDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDst);
            visCbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
            visFrame.visibility_cb_pass2 = device_->CreateBuffer(visCbDesc);
        }
        if (visFrame.visibility_descriptor_set_pass2 == rhi::handles::INVALID_DESCRIPTOR_SET &&
            visibility_descriptor_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            visFrame.visibility_descriptor_set_pass2 =
                device_->CreateDescriptorSet({ visibility_descriptor_set_layout_ });
        }
    }
    rhi::ResourceHandle visCb = pass2Draw ? visFrame.visibility_cb_pass2 : visFrame.visibility_cb;
    rhi::DescriptorSetHandle visSet = pass2Draw ? visFrame.visibility_descriptor_set_pass2
                                                : visFrame.visibility_descriptor_set;
    if (visCb == rhi::handles::INVALID_RESOURCE || visSet == rhi::handles::INVALID_DESCRIPTOR_SET)
        return false;

    // Do not bind a partial Vulkan descriptor set before geometry is ready.
    if (global_meshlet_buffer_           == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_vertices_buffer_  == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_triangles_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_vertex_buffer_            == rhi::handles::INVALID_RESOURCE ||
        global_instance_data_buffer_     == rhi::handles::INVALID_RESOURCE) {
        return true;
    }

    if (results_.bin_count == 0) {
        results_.bin_count = 1;
        results_.total_clusters_rendered = 0;
    }

    const auto platform = device_->GetPlatform();
    const bool masked = HasWorldMaskedMaterials() &&
        (platform == rhi::RHIPlatform::Metal || platform == rhi::RHIPlatform::Vulkan);
    if (masked && (global_element_buffer_ == rhi::handles::INVALID_RESOURCE || !EnsureMaskedVisibilityPipeline())) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDraw] Masked visibility raster unavailable";
        return false;
    }

    // 1. Fill DrawConstants CB (matches VisibilityBuffer.vert struct layout:
    // 3 m4x4 + 4 u32 = 208 bytes).
    struct VisDrawConstants {
        math::m4x4 view_matrix;
        math::m4x4 proj_matrix;
        math::m4x4 world_matrix;
        u32 view_width;
        u32 view_height;
        u32 meshlet_count;
        u32 surface_word_count;
    };
    VisDrawConstants dc{};
    dc.view_matrix = view_matrix;
    dc.proj_matrix = projection_matrix;
    dc.world_matrix = rhi::math::MatrixIdentity();
    dc.view_width = visibility_config_.width;
    dc.view_height = visibility_config_.height;
    dc.meshlet_count = total_meshlet_count_;
    dc.surface_word_count = masked ? static_cast<u32>(world_surface_bytes_ / sizeof(u32)) : 0u;

    void* mapped = device_->MapBuffer(visCb);
    if (!mapped) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDraw] Failed to map Stage 2 camera constants for frame " << frame_index;
        return false;
    }
    memcpy(mapped, &dc, sizeof(dc));
    device_->UnmapBuffer(visCb);

    const auto indirectBuffer = culling_results.indirect_args_buffer;
    const auto correctVisibleClusterBuffer = culling_results.visible_cluster_list_buffer;

    // The opacity source is indexed by global material ID, independently
    // of the albedo/normal/ORM pages selected by each Stage 3 draw.
    const u32 bindingCount = masked ? 10u : 8u;
    rhi::DescriptorBufferInfo buffers[10]{
        {visCb, 0, ~0ULL},
        meshletInfo,
        {global_meshlet_vertices_buffer_, 0, ~0ULL},
        {global_meshlet_triangles_buffer_, 0, ~0ULL},
        {global_vertex_buffer_, 0, ~0ULL},
        {correctVisibleClusterBuffer, 0, ~0ULL},
        {},
        {global_instance_data_buffer_, 0, ~0ULL},
        {global_element_buffer_, 0, ~0ULL},
        {global_material_data_buffer_, 0, ~0ULL},
    };
    rhi::WriteDescriptorSet writes[10]{};
    for (u32 i = 0; i < bindingCount; ++i) {
        writes[i].dstSet = visSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i ? rhi::DescriptorType::StorageBuffer : rhi::DescriptorType::UniformBuffer;
        writes[i].bufferInfo = &buffers[i];
    }
    std::move(writes + 7, writes + bindingCount, writes + 6);
    device_->UpdateDescriptorSets(bindingCount - 1, writes);

    // 4. BeginRenderPass + viewport + bind + draw.
    const bool splitDepth = render_mode_ != GPURenderMode::VisibilityBufferOnly &&
        (pass2Draw || (culling_pipeline_ && culling_pipeline_->NeedsHzbOcclusionPass2()));
    if (splitDepth) {
        if (visibility_split_depth_ == rhi::handles::INVALID_RESOURCE) {
            rhi::TextureDesc desc{};
            desc.name = "NaniteVisibilityDepth";
            desc.size = {visibility_config_.width, visibility_config_.height, 1};
            desc.format = rhi::DataFormat::D32_Float;
            desc.usage = rhi::TextureUsage::DepthStencil;
            visibility_split_depth_ = device_->CreateTexture(desc);
            if (visibility_split_depth_ == rhi::handles::INVALID_RESOURCE) return false;
        }
        auto pass = visibility_pass_desc_;
        pass.depthAttachment.texture = visibility_split_depth_;
        if (pass2Draw) BeginRetestRaster(*cmd_buffer, std::move(pass));
        else cmd_buffer->BeginRenderPass(pass);
    } else if (pass2Draw) {
        BeginRetestRaster(*cmd_buffer, visibility_pass_desc_);
    } else {
        cmd_buffer->BeginRenderPass(visibility_render_pass_);
    }
    cmd_buffer->SetViewport({
        {0, 0},
        {static_cast<float>(visibility_config_.width), static_cast<float>(visibility_config_.height)},
        0, 1
    });
    cmd_buffer->SetScissor({
        {0, 0},
        {visibility_config_.width, visibility_config_.height}
    });
    cmd_buffer->BindGraphicsPipeline(masked ? visibility_mask_pipeline_ : visibility_pipeline_);

    const rhi::DescriptorSetHandle dsHandles[] = { visSet };
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Graphics,
                                    visibility_pipeline_layout_,
                                    0, 1, dsHandles, 0, nullptr);

    for (u32 b = 0; b < culling_results.draw_command_count; ++b) cmd_buffer->DrawIndirect(indirectBuffer, b * 16u, 1);
    DrawAdditionalClusters(device_, cmd_buffer, culling_results.additional_draws, visibility_pipeline_layout_,
                           visFrame.extra_visibility_sets, {writes, bindingCount - 1}, buffers[5]);
    if (pageOwner) pageOwner->RecordPageDraw(buffer_index);
    cmd_buffer->EndRenderPass();
    results_.visibility_buffer = visibility_buffer_;
    if (render_mode_ == GPURenderMode::VisibilityBufferOnly)
        results_.total_draw_calls = 1 + static_cast<u32>(culling_results.additional_draws.size());

    return true;
}

bool GPUDrivenDrawPipeline::CanRecordSlot(u32 slot) const {
    if (slot >= frame_resources_.size()) return false;
    const auto serial = frame_resources_[slot].stage3_serial;
    return !serial || device_->FrameSlotCompletions().CanReuse(slot, *serial);
}

void GPUDrivenDrawPipeline::CompleteStage3Slot(u32 slot, const rhi::RHICommandBuffer* command) {
    if (slot >= frame_resources_.size()) return;
    if (!command || frame_resources_[slot].stage3_command != command) return;
    if (stage3_dynamic_ubo_) stage3_dynamic_ubo_->CompleteSnapshot(slot);
    frame_resources_[slot].stage3_serial.reset();
    frame_resources_[slot].stage3_command = nullptr;
}

void GPUDrivenDrawPipeline::DestroyStage3DynamicUbo() {
    if (device_) {
        for (rhi::ResourceHandle page : stage3_ubo_pages_) {
            if (page != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(page);
        }
    }
    stage3_ubo_pages_.clear();
    stage3_dynamic_ubo_.reset();
    stage3_ubo_resident_bytes_ = 0;
    stage3_ubo_gave_up_ = false;
    stage3_ubo_logged_adopt_ = false;
    stage3_ubo_logged_cache_ = false;
    stage3_ubo_logged_fallback_ = false;
}

bool GPUDrivenDrawPipeline::TryStage3DynamicUbo(const void* bytes, u32 byteCount, u64 bindingHash,
                                                u32 snapshotIndex, rhi::ResourceHandle& outBuffer,
                                                rhi::p2_ubo::Slice& outSlice) {
    if (stage3_ubo_gave_up_ || !device_ || !bytes || byteCount < rhi::p2_ubo::kStage3DrawConstantsBytes) {
        return false;
    }
    const auto features = rhi::p2_upload::QueryFeatures();
    if (!features.uRequested || !rhi::p2_upload::DynamicUboImplemented()) return false;
    if (!rhi::p2_ubo::DynamicUboNonZeroOffsetAllowed(device_->GetPlatform())) {
        if (!stage3_ubo_logged_fallback_) {
            rhi::p2_upload::NoteDynamicUboEffective(false);
            const char* reason = device_->GetPlatform() == rhi::RHIPlatform::D3D12 ? "d3d12" : "platform";
            rhi::p2_ubo::LogDynamicUboStatus("fallback", reason, 0, 0, 0, 0, {});
            rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
            stage3_ubo_logged_fallback_ = true;
        }
        stage3_ubo_gave_up_ = true;
        return false;
    }
    if (!stage3_dynamic_ubo_) {
        rhi::p2_ubo::UboPoolConfig cfg;
        cfg.alignment = rhi::p2_ubo::QueryMinUniformBufferOffsetAlignment(device_);
        if (cfg.alignment == 0u) cfg.alignment = 256u;
        cfg.payloadBytes = rhi::p2_ubo::kStage3DrawConstantsBytes;
        cfg.budgetBytes = rhi::p2_ubo::kDynamicUboBudgetBytes;
        cfg.snapshotCount = static_cast<u32>(frame_resources_.size());
        const u32 stride = rhi::p2_ubo::AlignUpU32(cfg.payloadBytes, cfg.alignment);
        cfg.pageBytes = 64ull * 1024ull;
        if (cfg.pageBytes < stride) cfg.pageBytes = stride;
        stage3_dynamic_ubo_ = std::make_unique<rhi::p2_ubo::P2DynamicUboPool>(cfg);
        if (!stage3_dynamic_ubo_->ConfigOk()) {
            stage3_dynamic_ubo_.reset();
            rhi::p2_upload::NoteDynamicUboEffective(false);
            rhi::p2_ubo::LogDynamicUboStatus("fallback", "config", 0, 0, 0, 0, {});
            rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
            stage3_ubo_logged_fallback_ = true;
            stage3_ubo_gave_up_ = true;
            return false;
        }
    }

    auto& pool = *stage3_dynamic_ubo_;
    rhi::p2_ubo::ReserveDesc reserve;
    reserve.bindingHash = bindingHash;
    reserve.preferredSnapshot = snapshotIndex;
    reserve.lockSnapshot = true;
    reserve.avoidInFlightPages = true;
    rhi::p2_ubo::Slice slice;
    const auto status = pool.Reserve(reserve, slice);
    if (status != rhi::p2_ubo::ReserveStatus::Ok) {
        if (status == rhi::p2_ubo::ReserveStatus::RejectedBudget ||
            status == rhi::p2_ubo::ReserveStatus::RejectedConfig) {
            rhi::p2_upload::NoteDynamicUboEffective(false);
            rhi::p2_ubo::LogDynamicUboStatus("fallback", "budget", pool.Stride(), 0, 0, 0, pool.Stats());
            rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
            stage3_ubo_logged_fallback_ = true;
            stage3_ubo_gave_up_ = true;
        }
        return false;
    }

    if (slice.pageId >= stage3_ubo_pages_.size()) {
        stage3_ubo_pages_.resize(static_cast<size_t>(slice.pageId) + 1, rhi::handles::INVALID_RESOURCE);
    }
    rhi::ResourceHandle pageBuffer = stage3_ubo_pages_[slice.pageId];
    if (pageBuffer == rhi::handles::INVALID_RESOURCE) {
        rhi::BufferDesc desc{};
        desc.size = pool.PageBytes();
        desc.type = rhi::BufferType::Constant;
        desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        desc.bindFlags = static_cast<u32>(rhi::BufferUsageFlags::Uniform);
        desc.name = "P2Stage3DynamicUbo";
        pageBuffer = device_->CreateBuffer(desc);
        if (pageBuffer == rhi::handles::INVALID_RESOURCE ||
            stage3_ubo_resident_bytes_ + desc.size > rhi::p2_ubo::kDynamicUboBudgetBytes) {
            if (pageBuffer != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(pageBuffer);
            pool.Abort(slice);
            rhi::p2_upload::NoteDynamicUboEffective(false);
            rhi::p2_ubo::LogDynamicUboStatus("fallback", "budget", pool.Stride(), 0, 0, 0, pool.Stats());
            rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
            stage3_ubo_logged_fallback_ = true;
            stage3_ubo_gave_up_ = true;
            return false;
        }
        stage3_ubo_pages_[slice.pageId] = pageBuffer;
        stage3_ubo_resident_bytes_ += desc.size;
    }

    void* mapped = device_->MapBuffer(pageBuffer, slice.dynamicOffset, slice.logicalBytes);
    if (!mapped) {
        pool.Abort(slice);
        return false;
    }
    std::memcpy(mapped, bytes, slice.logicalBytes);
    device_->UnmapBuffer(pageBuffer);

    outSlice = slice;
    outBuffer = pageBuffer;
    return true;
}

bool GPUDrivenDrawPipeline::CommitStage3DynamicUbo(const rhi::p2_ubo::Slice& slice, u64 serial) {
    // The next publication on this slot is the earliest reuse witness.
    // Independent slot serials must never advance a global completion prefix.
    if (!stage3_dynamic_ubo_->Commit(slice, serial + 1)) {
        stage3_dynamic_ubo_->Abort(slice);
        return false;
    }
    if (!stage3_ubo_logged_adopt_) {
        rhi::p2_upload::NoteDynamicUboEffective(true);
        rhi::p2_ubo::LogDynamicUboStatus(
            "adopted", "stage3", stage3_dynamic_ubo_->Stride(), slice.dynamicOffset,
            slice.pageId, slice.snapshotId, stage3_dynamic_ubo_->Stats());
        rhi::p2_upload::LogFeatureState(rhi::p2_upload::QueryFeatures());
        stage3_ubo_logged_adopt_ = true;
    }
    if (slice.cacheHit && !stage3_ubo_logged_cache_) {
        rhi::p2_ubo::LogDynamicUboStatus(
            "cache_hit", "bindings_unchanged", stage3_dynamic_ubo_->Stride(),
            slice.dynamicOffset, slice.pageId, slice.snapshotId, stage3_dynamic_ubo_->Stats());
        stage3_ubo_logged_cache_ = true;
    }
    return true;
}

bool GPUDrivenDrawPipeline::Stage3_GPUDrawCalls(rhi::RHICommandBuffer* cmd_buffer,
                                                 const RenderSceneSnapshot& scene_snapshot,
                                                 const CullingResults& culling_results,
                                                 bool shadedOnly,
                                                 u32 frame_index,
                                                 u32 buffer_index,
                                                 const rhi::DescriptorBufferInfo& meshletBufferInfo,
                                                 NaniteStreamingManager* pageOwner,
                                                 math::v2 jitter) {
    if (results_.bin_count == 0) {
        results_.bin_count = 1;
        results_.total_clusters_rendered = 0;
    }

    const bool materialSurface=HasWorldSurfaceMaterials();
    if (materialSurface && !EnsureWorldSurfaceRaster()) {
        PRIMAL_LOG_STREAM(Error,"Render")<<"Could not initialize world surface material raster";
        return false;
    }
    const bool pass2Draw = culling_pipeline_ && culling_pipeline_->HzbOcclusionPass2Ran();
    if (pass2Draw) BeginRetestRaster(*cmd_buffer, materialSurface ? surface_emission_pass_desc_ : surface_base_pass_);
    else cmd_buffer->BeginRenderPass(materialSurface ? surface_pass_ : final_render_pass_);

    // Set viewport and scissor for final output
    cmd_buffer->SetViewport({
        {0, 0},
        {static_cast<float>(visibility_config_.width), static_cast<float>(visibility_config_.height)},
        0, 1
    });
    cmd_buffer->SetScissor({
        {0, 0},
        {visibility_config_.width, visibility_config_.height}
    });

    // Validate that we have the necessary pre-built buffers
    if (global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
        final_color_texture_ == rhi::handles::INVALID_RESOURCE ||
        // T4.6.5 part 30.3: extend guard to cover all 8 SSBOs written below.
        // Without these, vkUpdateDescriptorSets feeds VK_NULL_HANDLE and
        // DrawIndirect fires VUID-vkCmdDraw-None-02729 cascade.
        global_meshlet_buffer_           == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_vertices_buffer_  == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_triangles_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_vertex_buffer_            == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDraw] Frame " << frame_index << " ERROR: Invalid resources:" << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  global_instance_data_buffer_: " << global_instance_data_buffer_ << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  final_color_texture_: " << final_color_texture_ << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  global_meshlet_buffer_: " << global_meshlet_buffer_ << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  global_meshlet_vertices_buffer_: " << global_meshlet_vertices_buffer_ << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  global_meshlet_triangles_buffer_: " << global_meshlet_triangles_buffer_ << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  global_vertex_buffer_: " << global_vertex_buffer_ << std::endl;
        cmd_buffer->EndRenderPass();
        return false;
    }

    // Select Frame Resource for Triple Buffering
    u32 resourceIndex = buffer_index; // Use the passed-in buffer_index for perfect synchronization
    if (resourceIndex >= frame_resources_.size()) resourceIndex = 0;
    FrameResource& currentFrame = frame_resources_[resourceIndex];

    if (pass2Draw) {
        if (currentFrame.camera_constants_buffer_pass2 == rhi::handles::INVALID_RESOURCE) {
            rhi::BufferDesc constantsDesc{};
            constantsDesc.size = 368;
            constantsDesc.bindFlags = (u32)(rhi::BufferUsageFlags::Uniform | rhi::BufferUsageFlags::TransferDst);
            constantsDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
            currentFrame.camera_constants_buffer_pass2 = device_->CreateBuffer(constantsDesc);
        }
        if (currentFrame.global_draw_descriptor_set_pass2 == rhi::handles::INVALID_DESCRIPTOR_SET &&
            draw_descriptor_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            currentFrame.global_draw_descriptor_set_pass2 =
                device_->CreateDescriptorSet({ draw_descriptor_layout_ });
        }
    }
    rhi::DescriptorSetHandle globalDrawDS = pass2Draw ? currentFrame.global_draw_descriptor_set_pass2
                                                      : currentFrame.global_draw_descriptor_set;
    rhi::ResourceHandle cameraConstBuffer = pass2Draw ? currentFrame.camera_constants_buffer_pass2
                                                      : currentFrame.camera_constants_buffer;

    if (globalDrawDS == rhi::handles::INVALID_DESCRIPTOR_SET || cameraConstBuffer == rhi::handles::INVALID_RESOURCE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDraw] Frame " << frame_index << " ERROR: Invalid frame resources:" << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  global_draw_descriptor_set: " << globalDrawDS << std::endl;
        PRIMAL_LOG_STREAM(Error, "Render") << "  camera_constants_buffer: " << cameraConstBuffer << std::endl;
        cmd_buffer->EndRenderPass();
        return false;
    }

    // Update Global Constants
    struct DrawConstants {
        // --- Existing fields (DO NOT REORDER) ---
        math::m4x4 view_matrix;
        math::m4x4 proj_matrix;
        math::m4x4 world_matrix;       // Unused
        u32 view_width;
        u32 view_height;
        u32 meshlet_count;
        u32 world_materials;
        // --- New fields appended at end ---
        math::m4x4 prev_view_matrix;   // Previous frame view matrix
        math::m4x4 prev_proj_matrix;   // Previous frame proj matrix
        u32 has_prev_frame;            // 1 if previous frame data is available
        u32 debug_mode;                // 0=off, 1=meshlet, 2=triangle, 3=mesh
        u32 surface_word_count;
        u32 world_tangent_frame;
        // --- TAA jitter (368 bytes total) ---
        math::v2 jitter;               // TAA sub-pixel jitter (current frame)
        math::v2 prev_jitter;          // previous frame's jitter — velocity
                                       // must be jitter-inclusive on BOTH
                                       // sides for TAA's reprojection.
    } drawConsts;
    static_assert(sizeof(DrawConstants) == rhi::p2_ubo::kStage3DrawConstantsBytes,
                  "Stage3 DrawConstants must stay 368 bytes");
    static_assert(sizeof(math::m4x4) == 64, "DrawConstants matrix must stay 64 bytes");
    static_assert(sizeof(math::v2) == 8, "DrawConstants jitter must stay 8 bytes");
    static_assert(offsetof(DrawConstants, prev_jitter) + sizeof(math::v2) == sizeof(DrawConstants),
                  "prev_jitter is the DrawConstants tail");

    drawConsts.view_matrix = cached_view_matrix_;
    drawConsts.proj_matrix = cached_proj_matrix_;
    drawConsts.world_matrix = rhi::math::MatrixIdentity();
    drawConsts.view_width = visibility_config_.width;
    drawConsts.view_height = visibility_config_.height;
    // CRITICAL FIX: Pass the TOTAL meshlet count to the shader for safety checks,
    // NOT the visible cluster count (which can be 0 or small and causes out-of-bounds clipping)
    drawConsts.meshlet_count = total_meshlet_count_;
    // Metal shares its vertex entry with the legacy Sponza path. Vulkan
    // selects the world decoder through its separate vertex module.
    drawConsts.world_materials = visibility_config_.player_world_materials ? 1u : 0u;
    drawConsts.prev_view_matrix = prev_view_matrix_;
    drawConsts.prev_proj_matrix = prev_proj_matrix_;
    drawConsts.has_prev_frame = has_prev_frame_ ? 1u : 0u;
    drawConsts.debug_mode = meshlet_debug_mode_;
    drawConsts.surface_word_count = HasWorldSurfaceMaterials() ? static_cast<u32>(world_surface_bytes_ / sizeof(u32)) : 0u;
    drawConsts.world_tangent_frame = world_tangent_frame_ ? 1u : 0u;
    // TAA sub-pixel jitter (Halton(2,3) sequence, 16-sample cycle).
    drawConsts.jitter = jitter;
    drawConsts.prev_jitter = prev_jitter_;   // what the previous frame rendered with
    // prev_jitter_ / last_raster_jitter_* advance only after write and bind both succeed.

    auto mixBinding = [](u64 hash, u64 value) {
        return hash ^ (value + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2));
    };
    u64 bindingHash = 14695981039346656037ull;
    bindingHash = mixBinding(bindingHash, meshletBufferInfo.buffer);
    bindingHash = mixBinding(bindingHash, meshletBufferInfo.offset);
    bindingHash = mixBinding(bindingHash, meshletBufferInfo.range);
    bindingHash = mixBinding(bindingHash, global_meshlet_vertices_buffer_);
    bindingHash = mixBinding(bindingHash, global_meshlet_triangles_buffer_);
    bindingHash = mixBinding(bindingHash, global_vertex_buffer_);
    bindingHash = mixBinding(bindingHash, culling_results.visible_cluster_list_buffer);
    bindingHash = mixBinding(bindingHash, global_instance_data_buffer_);
    bindingHash = mixBinding(bindingHash, global_element_buffer_);
    bindingHash = mixBinding(bindingHash, global_material_data_buffer_);
    const auto textures = TextureArrays(culling_results.first_material_pages);
    for (auto texture : textures) bindingHash = mixBinding(bindingHash, texture);
    if (indexed_pages_)
        for (auto texture : extra_arrays_) bindingHash = mixBinding(bindingHash, texture);
    bindingHash = mixBinding(bindingHash, texture_sampler_);

    rhi::ResourceHandle constBuffer = cameraConstBuffer;
    rhi::p2_ubo::Slice slice{};
    // Switch default off. D3D12 and a failed adopt stay on the 3-slot buffer with offset 0.
    const bool usedDynamic = !pass2Draw && TryStage3DynamicUbo(
        &drawConsts, static_cast<u32>(sizeof(DrawConstants)), bindingHash, resourceIndex,
        constBuffer, slice);
    bool writeOk = usedDynamic;
    if (!usedDynamic) {
        void* constData = device_->MapBuffer(cameraConstBuffer);
        if (constData) {
            memcpy(constData, &drawConsts, sizeof(DrawConstants));
            device_->UnmapBuffer(cameraConstBuffer);
            writeOk = true;
        }
    }
    if (!writeOk) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDraw] Failed to map Stage 3 camera constants for frame " << frame_index;
        cmd_buffer->EndRenderPass();
        return false;
    }

    // Descriptor base stays 0. dynamicOffset is applied once in BindDescriptorSets.
    rhi::DescriptorBufferInfo globalConstInfo{ constBuffer, 0, sizeof(DrawConstants) };
    rhi::DescriptorBufferInfo meshletVerticesInfo{ global_meshlet_vertices_buffer_, 0, ~0ULL };
    rhi::DescriptorBufferInfo meshletTrianglesInfo{ global_meshlet_triangles_buffer_, 0, ~0ULL };
    rhi::DescriptorBufferInfo positionBufferInfo{ global_vertex_buffer_, 0, ~0ULL };

    rhi::DescriptorBufferInfo compactClusterInfo{ culling_results.visible_cluster_list_buffer, 0, ~0ULL };
    rhi::DescriptorBufferInfo instanceInfo{ global_instance_data_buffer_, 0, ~0ULL };


    // 🔥 NEW: Element buffer (Normal, Tangent, UV)
    rhi::DescriptorBufferInfo elementBufferInfo{ global_element_buffer_, 0, ~0ULL };

    // 🎨 NEW: Material data buffer (for fragment shader)
    rhi::DescriptorBufferInfo materialDataBufferInfo{ global_material_data_buffer_, 0, ~0ULL };

    // 🎨 NEW: Texture arrays and sampler (for fragment shader)
    // Note: DescriptorImageInfo order is sampler, imageView, imageLayout
    rhi::DescriptorImageInfo albedoTextureInfo{ texture_sampler_, textures[0], rhi::ResourceState::ShaderResource };
    rhi::DescriptorImageInfo normalTextureInfo{ texture_sampler_, textures[1], rhi::ResourceState::ShaderResource };
    rhi::DescriptorImageInfo ormTextureInfo{ texture_sampler_, textures[2], rhi::ResourceState::ShaderResource };
    rhi::DescriptorImageInfo samplerInfo{ texture_sampler_, rhi::handles::INVALID_RESOURCE, rhi::ResourceState::General };

    rhi::WriteDescriptorSet writes[17]{};
    writes[0].dstSet = globalDrawDS;
    writes[0].dstBinding = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType = rhi::DescriptorType::UniformBufferDynamic; // Or UniformBuffer
    writes[0].bufferInfo = &globalConstInfo;

    writes[1].dstSet = globalDrawDS;
    writes[1].dstBinding = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[1].bufferInfo = &meshletBufferInfo;

    writes[2].dstSet = globalDrawDS;
    writes[2].dstBinding = 2;
    writes[2].descriptorCount = 1;
    writes[2].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[2].bufferInfo = &meshletVerticesInfo;

    writes[3].dstSet = globalDrawDS;
    writes[3].dstBinding = 3;
    writes[3].descriptorCount = 1;
    writes[3].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[3].bufferInfo = &meshletTrianglesInfo;

    writes[4].dstSet = globalDrawDS;
    writes[4].dstBinding = 4;
    writes[4].descriptorCount = 1;
    writes[4].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[4].bufferInfo = &positionBufferInfo;

    writes[5].dstSet = globalDrawDS;
    writes[5].dstBinding = 5;
    writes[5].descriptorCount = 1;
    writes[5].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[5].bufferInfo = &compactClusterInfo;


    writes[7].dstSet = globalDrawDS;
    writes[7].dstBinding = 7;
    writes[7].descriptorCount = 1;
    writes[7].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[7].bufferInfo = &instanceInfo;

    // 🔥 NEW: Bind Element Buffer to binding 8
    writes[8].dstSet = globalDrawDS;
    writes[8].dstBinding = 8;
    writes[8].descriptorCount = 1;
    writes[8].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[8].bufferInfo = &elementBufferInfo;

    // 🎨 NEW: Material data buffer to binding 9
    writes[9].dstSet = globalDrawDS;
    writes[9].dstBinding = 9;
    writes[9].descriptorCount = 1;
    writes[9].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[9].bufferInfo = &materialDataBufferInfo;

    // 🎨 NEW: Texture arrays to bindings 10, 11, 12
    writes[10].dstSet = globalDrawDS;
    writes[10].dstBinding = 10;
    writes[10].descriptorCount = 1;
    writes[10].descriptorType = rhi::DescriptorType::SampledImage;
    writes[10].imageInfo = &albedoTextureInfo;

    writes[11].dstSet = globalDrawDS;
    writes[11].dstBinding = 11;
    writes[11].descriptorCount = 1;
    writes[11].descriptorType = rhi::DescriptorType::SampledImage;
    writes[11].imageInfo = &normalTextureInfo;

    writes[12].dstSet = globalDrawDS;
    writes[12].dstBinding = 12;
    writes[12].descriptorCount = 1;
    writes[12].descriptorType = rhi::DescriptorType::SampledImage;
    writes[12].imageInfo = &ormTextureInfo;

    // 🎨 NEW: Texture sampler to binding 13
    writes[13].dstSet = globalDrawDS;
    writes[13].dstBinding = 13;
    writes[13].descriptorCount = 1;
    writes[13].descriptorType = rhi::DescriptorType::Sampler;
    writes[13].imageInfo = &samplerInfo;

    rhi::DescriptorImageInfo extraInfo[3]{};
    const u32 writeCount = indexed_pages_ ? 17 : 14;
    if (indexed_pages_) {
        for (u32 i = 0; i < 3; ++i) {
            extraInfo[i] = *writes[10+i].imageInfo;
            if (extra_arrays_[i] != rhi::handles::INVALID_RESOURCE)
                extraInfo[i].imageView = extra_arrays_[i];
            writes[14+i] = writes[10+i];
            writes[14+i].dstBinding = 14+i;
            writes[14+i].imageInfo = &extraInfo[i];
        }
    }

    std::move(writes + 7, writes + writeCount, writes + 6);
    // A page switch or any changed binding rewrites a non-in-flight set.
    if (!usedDynamic || slice.descriptorWrite) {
        if (!usedDynamic && stage3_dynamic_ubo_)
            stage3_dynamic_ubo_->InvalidateSnapshot(resourceIndex);
        device_->UpdateDescriptorSets(writeCount - 1, writes);
    }

    // Bind Pipeline and Descriptor Set
    // NOTE: No memory barrier needed here - Metal automatically handles encoder transitions
    // The GPU culling work is guaranteed to be complete by the Metal driver
    // A7: view mode 1 (wireframe) binds the fill-mode twin when available.
    const rhi::PipelineHandle gbufferPipeline =
        (view_mode_ == 1 && draw_pipeline_wireframe_ != rhi::handles::INVALID_PIPELINE)
            ? draw_pipeline_wireframe_
            : draw_pipeline_;
    const auto shaded = materialSurface ? shaded_surface_pipeline_ : shaded_pipeline_;
    const bool useShaded = shadedOnly && !meshlet_debug_mode_ && !view_mode_ && shaded != rhi::handles::INVALID_PIPELINE;
    // Keep streaming meshes and unclassified draws on the whole-world policy.
    const auto opaque = materialSurface ? opaque_surface_pipeline_ : opaque_pipeline_;
    const bool useOpaque = useShaded && opaque != rhi::handles::INVALID_PIPELINE &&
        HasOpaqueWorldCoverage();
    const auto* mixed = std::getenv("PRIMAL_NANITE_BATCH_OPAQUE");
    const bool specialize = mixed && std::strcmp(mixed, "1") == 0 && !useOpaque && useShaded &&
        opaque != rhi::handles::INVALID_PIPELINE && !pageOwner && culling_pipeline_ &&
        device_->GetPlatform() == rhi::RHIPlatform::Vulkan && materialSurface &&
        global_material_data_buffer_ == editor_material_buffer_ &&
        culling_results.coverage_material_revision == MaterialRevision() &&
        culling_results.coverage_surface_revision == GetWorldSurfaceRevision();
    const auto raster = useShaded ? (useOpaque ? opaque : shaded) : (materialSurface ? surface_pipeline_ : gbufferPipeline);
    cmd_buffer->BindGraphicsPipeline(raster);
    if (const char* stats = std::getenv("PRIMAL_NANITE_RASTER_STATS"); stats && *stats == '1')
        PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteCoverage] frame=" << frame_index
            << " shaded=" << useShaded << " opaque=" << useOpaque << " surface=" << materialSurface
            << " masked=" << HasWorldMaskedMaterials() << " alpha_clip=" << editor_alpha_clip_;

    rhi::DescriptorSetHandle dsHandles[1] = { globalDrawDS };
    u32 dynOffsets[1] = { slice.dynamicOffset };
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, draw_pipeline_layout_, 0, 1, dsHandles, 1, dynOffsets);
    if (stage3_dynamic_ubo_ || culling_results.batch_meshlets != rhi::handles::INVALID_RESOURCE) {
        const u64 serial = device_->FrameSlotCompletions().Serial(resourceIndex);
        if (usedDynamic && !CommitStage3DynamicUbo(slice, serial)) {
            cmd_buffer->EndRenderPass();
            return false;
        }
        currentFrame.stage3_serial = serial;
        currentFrame.stage3_command = cmd_buffer;
    }
    const bool bindOk = writeOk;
    rhi::p2_ubo::RasterJitterState jitterState;
    jitterState.prevX = prev_jitter_.x;
    jitterState.prevY = prev_jitter_.y;
    jitterState.lastX = last_raster_jitter_ndc_.x;
    jitterState.lastY = last_raster_jitter_ndc_.y;
    jitterState.lastFrame = last_raster_jitter_frame_;
    if (rhi::p2_ubo::CommitRasterJitter(jitterState, drawConsts.jitter.x, drawConsts.jitter.y,
                                        frame_index, writeOk, bindOk)) {
        if (!culling_pipeline_ || !culling_pipeline_->NeedsHzbOcclusionPass2())
            prev_jitter_ = {jitterState.prevX, jitterState.prevY};
        last_raster_jitter_ndc_ = {jitterState.lastX, jitterState.lastY};
        last_raster_jitter_frame_ = jitterState.lastFrame;
    }

    // Phase 9.3b: Draw streaming meshes (GPU SurfaceNets terrain) before the
    // Nanite cluster draw. Uses the same render pass and currently-bound pipeline
    // (v1 limitation — Task 12 will validate visually and wire a proper default
    // material pipeline if needed).
    if (!pass2Draw) DrawStreamingMeshes(cmd_buffer);

    bool boundOpaque = useOpaque;
    u32 specializedDraws = 0;
    const auto bindCoverage = [&](bool provenOpaque) {
        if (!specialize) return;
        specializedDraws += provenOpaque;
        if (boundOpaque == provenOpaque) return;
        cmd_buffer->BindGraphicsPipeline(provenOpaque ? opaque : shaded);
        boundOpaque = provenOpaque;
    };
    bindCoverage(culling_results.first_opaque_coverage);
    for (u32 b = 0; b < culling_results.draw_command_count; ++b) cmd_buffer->DrawIndirect(culling_results.indirect_args_buffer, b * 16u, 1);
    DrawAdditionalClusters(device_, cmd_buffer, culling_results.additional_draws, draw_pipeline_layout_,
                           currentFrame.extra_draw_sets, {writes, writeCount - 1}, compactClusterInfo, dynOffsets, [&](const ClusterDrawBatch& batch) {
        bindCoverage(batch.opaqueCoverage);
        const auto bound = TextureArrays(batch.materialPages);
        albedoTextureInfo.imageView = bound[0];
        normalTextureInfo.imageView = bound[1];
        ormTextureInfo.imageView = bound[2];
    });
    if (pageOwner) pageOwner->RecordPageDraw(buffer_index);
    if (const auto* stats = std::getenv("PRIMAL_NANITE_RASTER_STATS"); stats && *stats == '1' && specialize)
        PRIMAL_LOG_STREAM(Info, "Render") << "[NaniteOpaque] frame=" << frame_index << " draws=" << specializedDraws;
    results_.total_draw_calls = 1 + static_cast<u32>(culling_results.additional_draws.size());

    cmd_buffer->EndRenderPass();

    // CRITICAL FIX: Blit the rendered result to the swapchain!
    // Without this, our Nanite rendering is invisible because we render to an off-screen texture
    if (final_color_texture_ != rhi::handles::INVALID_RESOURCE) {
        // Get swapchain texture (assume it's the current render target)
        // For now, we need to blit our final_color_texture to the current swapchain image
        // This is a simplified approach - in production you'd want proper render graph integration

        // std::cout << "[GPUDraw] Blitting final render result to swapchain" << std::endl;

        // Note: This is a placeholder for the actual blit operation
        // In a real implementation, you would:
        // 1. Get the current swapchain texture
        // 2. Blit final_color_texture_ to swapchain
        // 3. Or use the swapchain directly as render target in Stage3
    }

    return true;
}

void GPUDrivenDrawPipeline::SetupVisibilityBufferPipeline(rhi::RHICommandBuffer* cmd_buffer) {
    if (visibility_pipeline_ == rhi::handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[GPUDrivenDrawPipeline] Invalid visibility buffer pipeline" << std::endl;
        return;
    }

    // Bind visibility buffer specific pipeline
    cmd_buffer->BindGraphicsPipeline(visibility_pipeline_);

    // Set viewport and scissor for visibility buffer
    cmd_buffer->SetViewport({
        {0, 0},
        {static_cast<float>(visibility_config_.width), static_cast<float>(visibility_config_.height)},
        0, 1
    });
    cmd_buffer->SetScissor({
        {0, 0},
        {visibility_config_.width, visibility_config_.height}
    });
}

rhi::ResourceHandle GPUDrivenDrawPipeline::GetPreviousFrameDepth() {
    // Return the visibility depth buffer from previous frame
    // This will be used for HZB generation
    // For now, return the depth texture from visibility buffer system
    if (visibility_buffer_system_) {
        return visibility_buffer_system_->GetDepthBuffer();
    }
    return rhi::handles::INVALID_RESOURCE;
}

void GPUDrivenDrawPipeline::ResolveVisibilityBuffer(rhi::RHICommandBuffer* cmd_buffer) {
    if (!initialized_ || results_.visibility_buffer == rhi::handles::INVALID_RESOURCE) return;
    if (resolve_pipeline_ == rhi::handles::INVALID_PIPELINE) return;
    if (visibility_buffer_ == rhi::handles::INVALID_RESOURCE) return;
    if (final_depth_texture_ == rhi::handles::INVALID_RESOURCE) return;
    if (global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE ||
        resolve_output_texture_ == rhi::handles::INVALID_RESOURCE || resolve_slot_ >= frame_resources_.size()) return;
    auto& frame = frame_resources_[resolve_slot_];
    if (frame.resolve_constants == rhi::handles::INVALID_RESOURCE) return;
    if (frame.resolve_set == rhi::handles::INVALID_DESCRIPTOR_SET) return;

    // 1. Fill DrawConstants CB (matches shader layout at VisibilityBufferResolve.comp:23-31).
    struct ResolveDrawConstants {
        math::m4x4 view_matrix;
        math::m4x4 proj_matrix;
        math::m4x4 world_matrix;
        u32 view_width;
        u32 view_height;
        u32 meshlet_count;
        u32 _pad;
    };
    ResolveDrawConstants dc{
        cached_view_matrix_,
        cached_proj_matrix_,
        rhi::math::MatrixIdentity(),
        visibility_config_.width,
        visibility_config_.height,
        total_meshlet_count_,
        0
    };
    void* mapped = device_->MapBuffer(frame.resolve_constants);
    if (mapped) {
        memcpy(mapped, &dc, sizeof(dc));
        device_->UnmapBuffer(frame.resolve_constants);
    }

    // Only touch the retired slot. Topology changes can replace the meshlet buffer.
    const std::array<rhi::ResourceHandle, 4> inputs{
        visibility_buffer_, final_depth_texture_, resolve_output_texture_, global_meshlet_buffer_};
    if (frame.resolve_inputs != inputs) {
        rhi::DescriptorImageInfo visInfo{ resolve_sampler_, visibility_buffer_, rhi::ResourceState::ShaderResource };
        rhi::DescriptorImageInfo depthInfo{ resolve_sampler_, final_depth_texture_, rhi::ResourceState::ShaderResource };
        rhi::DescriptorImageInfo outInfo{ rhi::handles::INVALID_SAMPLER, resolve_output_texture_, rhi::ResourceState::UnorderedAccess };
        rhi::DescriptorBufferInfo cbInfo{ frame.resolve_constants, 0, ~0ULL };
        rhi::DescriptorBufferInfo meshletInfo{ global_meshlet_buffer_, 0, ~0ULL };

        rhi::WriteDescriptorSet writes[5];
        writes[0].dstSet = frame.resolve_set;
        writes[0].dstBinding = 0;
        writes[0].descriptorCount = 1;
        writes[0].descriptorType = rhi::DescriptorType::CombinedImageSampler;
        writes[0].imageInfo = &visInfo;
        writes[1] = writes[0];
        writes[1].dstBinding = 1;
        writes[1].imageInfo = &depthInfo;
        writes[2] = writes[0];
        writes[2].dstBinding = 2;
        writes[2].descriptorType = rhi::DescriptorType::StorageImage;
        writes[2].imageInfo = &outInfo;
        writes[3] = writes[0];
        writes[3].dstBinding = 3;
        writes[3].descriptorType = rhi::DescriptorType::UniformBuffer;
        writes[3].imageInfo = nullptr;
        writes[3].bufferInfo = &cbInfo;
        writes[4] = writes[3];
        writes[4].dstBinding = 4;
        writes[4].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[4].bufferInfo = &meshletInfo;

        device_->UpdateDescriptorSets(5, writes);
        frame.resolve_inputs = inputs;
    }

    // 3. Layout transitions before dispatch.
    //    visibility_buffer_ (T4.6.5 part 22): Stage2 now rasterizes into it, so
    //    before-state is RenderTarget (COLOR_ATTACHMENT_OPTIMAL). Using Unknown
    //    (UNDEFINED) discards Stage2's content and resolve reads zeros.
    //    final_depth_texture_: Stage3 leaves it in DepthStencil (after
    //    storeOp=Store). Transition to ShaderResource.
    //    resolve_output_texture_ → UnorderedAccess (storage image, GENERAL).
    rhi::ResourceBarrier barriers[3];
    barriers[0].resource = visibility_buffer_;
    barriers[0].beforeState = rhi::ResourceState::RenderTarget;
    barriers[0].afterState = rhi::ResourceState::ShaderResource;
    barriers[1].resource = final_depth_texture_;
    barriers[1].beforeState = rhi::ResourceState::DepthStencil;
    barriers[1].afterState = rhi::ResourceState::ShaderResource;
    barriers[2].resource = resolve_output_texture_;
    barriers[2].beforeState = rhi::ResourceState::Unknown;
    barriers[2].afterState = rhi::ResourceState::UnorderedAccess;
    cmd_buffer->InsertBarrier(barriers, 3);

    // 4. Bind + dispatch.
    cmd_buffer->BindComputePipeline(resolve_pipeline_);
    const rhi::DescriptorSetHandle sets[] = { frame.resolve_set };
    cmd_buffer->BindDescriptorSets(
        rhi::PipelineBindPoint::Compute,
        resolve_pipeline_layout_,
        0, 1, sets,
        0, nullptr
    );
    const u32 gx = (visibility_config_.width + 7) / 8;
    const u32 gy = (visibility_config_.height + 7) / 8;
    cmd_buffer->Dispatch(gx, gy, 1);

    // 5. Transition output to CopySource so the test/caller can read it back.
    rhi::ResourceBarrier after;
    after.resource = resolve_output_texture_;
    after.beforeState = rhi::ResourceState::UnorderedAccess;
    after.afterState = rhi::ResourceState::CopySource;
    cmd_buffer->InsertBarrier(&after, 1);
}

// ============================================================================
// Shadow Mapping Implementation
// ============================================================================

// R30：InitializeShadowResources 静默 return false 点名（行号定位）。
#define PRIMAL_SHADOW_INIT_FAIL() \
    do { PRIMAL_LOG_STREAM(Error, "Render") \
             << "[D3D12_SHADOW_INIT] step failed at line " << __LINE__ << std::endl; \
         return false; } while (0)

bool GPUDrivenDrawPipeline::InitializeShadowResources(u32 num_instances, u32 max_clusters) {
    if (shadow_initialized_) return true;
    if (!device_) PRIMAL_SHADOW_INIT_FAIL();

    shadow_max_clusters_ = max_clusters;
    shadow_dag_shaders_.fill(rhi::handles::INVALID_SHADER);
    // Ortho CSM shadow CDAG LOD runtime overrides (defaults: enabled, 1.0 texel, all cascades).
    if (const char* env = std::getenv("PRIMAL_SHADOW_DAG_TRAVERSAL")) {
        shadow_dag_traversal_enabled_ = (env[0] != '0');
    } else if (const char* globalEnv = std::getenv("PRIMAL_DAG_TRAVERSAL")) {
        shadow_dag_traversal_enabled_ = (globalEnv[0] != '0');
    }
    if (const char* gpuEnv = std::getenv("PRIMAL_SHADOW_GPU_DAG")) {
        shadow_gpu_dag_enabled_ = (gpuEnv[0] != '0');
    }
    if (const char* errEnv = std::getenv("PRIMAL_SHADOW_DAG_TEXEL_ERROR")) {
        shadow_dag_texel_error_ = std::max(0.0f, std::strtof(errEnv, nullptr));
    }
    if (const char* minEnv = std::getenv("PRIMAL_SHADOW_DAG_MIN_CASCADE")) {
        shadow_dag_min_cascade_ = static_cast<u32>(std::max(0, std::atoi(minEnv)));
    }
    // 5-bucket indirect draw requires non-zero firstInstance to be included in
    // vertex shader instance index (Vulkan gl_InstanceIndex, Metal [[instance_id]],
    // Dawn @builtin(instance_index)). D3D12 HLSL SV_InstanceID is 0-based and
    // ignores StartInstanceLocation. Dawn does not request IndirectFirstInstance.
    const bool platformSupportsFirstInstance = device_->GetPlatform() != rhi::RHIPlatform::D3D12 &&
                                               device_->GetPlatform() != rhi::RHIPlatform::Dawn;
    shadow_draw_buckets_enabled_ = platformSupportsFirstInstance;
    if (const char* bEnv = std::getenv("PRIMAL_SHADOW_DRAW_BUCKETS")) {
        shadow_draw_buckets_enabled_ = platformSupportsFirstInstance && (bEnv[0] != '0');
    }


    // --- Load & create shadow shaders ---

    // Shadow culling compute shader
    auto cullCode = LoadShaderBytecode("ShadowCulling", "shadow_cluster_culling", device_);
    auto finalizeCode = LoadShaderBytecode("ShadowCulling", "shadow_finalize_indirect", device_);
    auto depthVSCode = LoadShaderBytecode("ShadowDepth", "shadow_depth_vs", device_);
    auto blitCode = LoadShaderBytecode("ShadowBlit", "shadow_depth_blit", device_);

    if (cullCode.empty() || finalizeCode.empty() || depthVSCode.empty() || blitCode.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Shadow] Failed to load shadow shaders" << std::endl;
        PRIMAL_SHADOW_INIT_FAIL();
    }

    auto cullShader = device_->CreateShader(cullCode.data(), cullCode.size(), rhi::ShaderStage::Compute, "shadow_cluster_culling");
    auto finalizeShader = device_->CreateShader(finalizeCode.data(), finalizeCode.size(), rhi::ShaderStage::Compute, "shadow_finalize_indirect");
    auto depthVS = device_->CreateShader(depthVSCode.data(), depthVSCode.size(), rhi::ShaderStage::Vertex, "shadow_depth_vs");
    auto blitShader = device_->CreateShader(blitCode.data(), blitCode.size(), rhi::ShaderStage::Compute, "shadow_depth_blit");

    if (cullShader == rhi::handles::INVALID_SHADER || finalizeShader == rhi::handles::INVALID_SHADER ||
        depthVS == rhi::handles::INVALID_SHADER || blitShader == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Shadow] Failed to create shadow shader handles" << std::endl;
        PRIMAL_SHADOW_INIT_FAIL();
    }

    // --- Shadow cull descriptor layout (7 bindings) ---
    {
        rhi::DescriptorSetLayoutBinding cullBindings[7];
        for (int i = 0; i < 7; ++i) {
            cullBindings[i].binding = i;
            cullBindings[i].descriptorCount = 1;
            cullBindings[i].stageFlags = rhi::ShaderStage::Compute;
        }
        cullBindings[0].descriptorType = rhi::DescriptorType::StorageBuffer; // instances
        cullBindings[0].readonly = true;  // shader: var<storage, read>
        cullBindings[1].descriptorType = rhi::DescriptorType::StorageBuffer; // meshlets
        cullBindings[1].readonly = true;  // shader: var<storage, read>
        cullBindings[3].descriptorType = rhi::DescriptorType::UniformBuffer; // uniforms
        cullBindings[4].descriptorType = rhi::DescriptorType::StorageBuffer; // visible_counter
        cullBindings[5].descriptorType = rhi::DescriptorType::StorageBuffer; // visible_clusters
        cullBindings[6].descriptorType = rhi::DescriptorType::StorageBuffer; // indirect_args

        std::move(cullBindings + 3, cullBindings + 7, cullBindings + 2);
        rhi::DescriptorSetLayoutDesc cullLayoutDesc{ .bindingCount = 6, .bindings = cullBindings };
        shadow_cull_set_layout_ = device_->CreateDescriptorSetLayout(cullLayoutDesc);
        if (shadow_cull_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) PRIMAL_SHADOW_INIT_FAIL();

        rhi::PipelineLayoutDesc cullPLDesc{ .setLayoutCount = 1, .setLayouts = &shadow_cull_set_layout_ };
        shadow_cull_layout_ = device_->CreatePipelineLayout(cullPLDesc);
        if (shadow_cull_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) PRIMAL_SHADOW_INIT_FAIL();
    }

    // Shadow cull pipeline
    {
        rhi::ComputePipelineDesc desc{};
        desc.layout = shadow_cull_layout_;
        desc.computeShader = cullShader;
        desc.threadGroupSize = {64, 1, 1};
        shadow_cull_pipeline_ = device_->CreateComputePipeline(desc);
        if (shadow_cull_pipeline_ == rhi::handles::INVALID_PIPELINE) PRIMAL_SHADOW_INIT_FAIL();
    }

    // Shadow finalize pipeline (reuses same layout as cull)
    {
        rhi::ComputePipelineDesc desc{};
        desc.layout = shadow_cull_layout_;
        desc.computeShader = finalizeShader;
        desc.threadGroupSize = {64, 1, 1};
        shadow_finalize_pipeline_ = device_->CreateComputePipeline(desc);
        if (shadow_finalize_pipeline_ == rhi::handles::INVALID_PIPELINE) PRIMAL_SHADOW_INIT_FAIL();
    }

    // --- Shadow depth descriptor layout ---
    {
        rhi::DescriptorSetLayoutBinding depthBindings[10]{};
        for (int i = 0; i < 8; ++i) {
            depthBindings[i].binding = i;
            depthBindings[i].descriptorCount = 1;
            depthBindings[i].stageFlags = rhi::ShaderStage::Vertex;
        }
        depthBindings[0].descriptorType = rhi::DescriptorType::UniformBuffer; // ShadowDepthUniforms
        // Metal's shadow_mask_fs reads the surface table length from padding[0].
        if (device_->GetPlatform() == rhi::RHIPlatform::Metal)
            depthBindings[0].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel;
        depthBindings[1].descriptorType = rhi::DescriptorType::StorageBuffer; // visible_clusters
        depthBindings[3].descriptorType = rhi::DescriptorType::StorageBuffer; // instances
        depthBindings[4].descriptorType = rhi::DescriptorType::StorageBuffer; // meshlets
        depthBindings[5].descriptorType = rhi::DescriptorType::StorageBuffer; // meshlet_vertex_indices
        depthBindings[6].descriptorType = rhi::DescriptorType::StorageBuffer; // meshlet_triangle_indices
        depthBindings[7].descriptorType = rhi::DescriptorType::StorageBuffer; // vertex_positions
        // The Dawn shadow vertex shader reads these buffers without writing.
        if (device_->GetPlatform() == rhi::RHIPlatform::Dawn)
            for (int i = 1; i < 8; ++i) depthBindings[i].readonly = true;

        u32 bindingCount = 8;
        if (device_->GetPlatform()==rhi::RHIPlatform::Vulkan || device_->GetPlatform()==rhi::RHIPlatform::Metal ||
            device_->GetPlatform()==rhi::RHIPlatform::D3D12) {
            depthBindings[8] = {8,rhi::DescriptorType::StorageBuffer,1,rhi::ShaderStage::Vertex,nullptr};
            depthBindings[9] = {9,rhi::DescriptorType::StorageBuffer,1,rhi::ShaderStage::Pixel,nullptr};
            bindingCount = 10;
        }
        std::move(depthBindings + 3, depthBindings + bindingCount, depthBindings + 2);
        rhi::DescriptorSetLayoutDesc depthLayoutDesc{ .bindingCount = bindingCount - 1, .bindings = depthBindings };
        shadow_depth_set_layout_ = device_->CreateDescriptorSetLayout(depthLayoutDesc);
        if (shadow_depth_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) PRIMAL_SHADOW_INIT_FAIL();

        rhi::PipelineLayoutDesc depthPLDesc{ .setLayoutCount = 1, .setLayouts = &shadow_depth_set_layout_ };
        shadow_depth_layout_ = device_->CreatePipelineLayout(depthPLDesc);
        if (shadow_depth_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) PRIMAL_SHADOW_INIT_FAIL();
    }

    // Shadow depth graphics pipeline (depth-only, no fragment shader)
    {
        rhi::GraphicsPipelineDesc desc{};
        desc.layout = shadow_depth_layout_;
        desc.vertexShader = depthVS;
        desc.pixelShader = rhi::handles::INVALID_SHADER; // depth-only pass
        desc.depthStencilFormat = rhi::DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = rhi::ComparisonFunc::Less;
        desc.renderTargetCount = 0;
        // 2026-09-07 根修：CullMode::Back → None。meshlet 缠绕方向不一致
        // （2026-09-02 伪影1 同源），光视图下庭院地板等大面积面片被按
        // 背面剔除 → shadow map 只有建筑外壳 → 接收器采到屋顶深度 →
        // vis 全零 → 直射死亡。阴影贴图惯例渲染双面（深度取任一面）。
        desc.cullMode = rhi::CullMode::None;
        desc.vertexAttributes.clear();
        desc.vertexBindings.clear();

        shadow_depth_pipeline_ = device_->CreateGraphicsPipeline(desc);
        if (shadow_depth_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Shadow] Failed to create shadow depth graphics pipeline" << std::endl;
            PRIMAL_SHADOW_INIT_FAIL();
        }
        if (device_->GetPlatform()==rhi::RHIPlatform::Vulkan || device_->GetPlatform()==rhi::RHIPlatform::Metal ||
            device_->GetPlatform()==rhi::RHIPlatform::D3D12) {
            const bool isMetalShadow = device_->GetPlatform() == rhi::RHIPlatform::Metal;
            const bool isD3D12Shadow = device_->GetPlatform() == rhi::RHIPlatform::D3D12;
            const char* maskShader = isMetalShadow ? "ShadowDepth" : "ShadowDepthMasked";
            const char* maskVsEntry = isMetalShadow ? "shadow_mask_vs" : "shadow_depth_vs";
            auto vsCode = LoadShaderBytecode(maskShader, maskVsEntry, device_);
            auto fsCode = isD3D12Shadow ? LoadShaderBytecode(maskShader, "shadow_mask_fs", device_) : vsCode;
            if (!vsCode.empty() && !fsCode.empty()) {
                const auto vs=device_->CreateShader(vsCode.data(),vsCode.size(),rhi::ShaderStage::Vertex,
                                                    isD3D12Shadow ? "main" : maskVsEntry);
                const auto fs=device_->CreateShader(fsCode.data(),fsCode.size(),rhi::ShaderStage::Pixel,
                                                    isD3D12Shadow ? "main" : "shadow_mask_fs");
                if (vs!=rhi::handles::INVALID_SHADER && fs!=rhi::handles::INVALID_SHADER) {
                    desc.vertexShader=vs; desc.pixelShader=fs;
                    shadow_mask_pipeline_=device_->CreateGraphicsPipeline(desc);
                }
                if (vs!=rhi::handles::INVALID_SHADER) device_->DestroyShader(vs);
                if (fs!=rhi::handles::INVALID_SHADER) device_->DestroyShader(fs);
            }
        }
    }

    // --- VSM moments graphics pipeline (ShadowDepth VS + moments FS) ---
    // Writes (z, z²) into an RG32_Float color target while depth-testing
    // against the shared D32 — replaces the D32→R32 blit + ShadowFilter chain
    // when VSM is enabled. Vertex pulling bindings are identical to the
    // depth-only pipeline, so it reuses shadow_depth_layout_.
    {
        // Vulkan SPIR-V carries a stage suffix in the file name
        // (Nanite/ShadowMoments.frag.spv); Metal source is
        // EngineTest/shaders/ShadowMoments.metal.
        // R31：D3D12 镜像同 GLSL 链（build_d3d12_shaders.py Nanite/ShadowMoments.frag）
        // ——此前 isVulkan 排他使 D3D12 落 Metal 裸名分支，镜像树无该产物 →
        // **InitializeShadowResources 在此 return false → 全部阴影资源
        // （shadow_depth_rt/shadow_map/moments/cull 缓冲）从未创建** →
        // ShadowFilter 无米之炊 → shadow_vis 全零 → deferred 直射链死
        //（run 44114290122 [D3D12_SHADOW_INIT] line 3658 实测；同 MirrorReflection
        // R28 / ShadowFilter isVkShadow R27 口径：D3D12 恒随 GLSL 链）。
        // 注：VSM moments 是否启用由 harness 级 SetVSMShadows(false)（TVSRG
        // 无条件 PCSS 切换）对称决定，本修复只解锁资源创建，不改变分支选择。
        const bool isVulkanChain = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                    device_->GetPlatform() == rhi::RHIPlatform::D3D12);
        auto momentsCode = LoadShaderBytecode(isVulkanChain ? "ShadowMoments.frag" : "ShadowMoments",
                                              "main", device_);
        if (momentsCode.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Shadow] Failed to load ShadowMoments fragment shader" << std::endl;
            PRIMAL_SHADOW_INIT_FAIL();
        }
        auto momentsFS = device_->CreateShader(momentsCode.data(), momentsCode.size(),
                                               rhi::ShaderStage::Pixel,
                                               isVulkanChain ? "main" : "shadow_moments_fs");
        if (momentsFS == rhi::handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Shadow] Failed to create ShadowMoments fragment shader" << std::endl;
            PRIMAL_SHADOW_INIT_FAIL();
        }

        rhi::GraphicsPipelineDesc desc{};
        desc.layout = shadow_depth_layout_;
        desc.vertexShader = depthVS;
        desc.pixelShader = momentsFS;
        desc.depthStencilFormat = rhi::DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = rhi::ComparisonFunc::Less;
        desc.renderTargetCount = 1;
        desc.renderTargetFormats[0] = rhi::DataFormat::RG32_Float;
        // 2026-09-02 伪影1 修复：CullMode::Back → None。meshlet 缠绕方向不一致
        // （见 3728/4073 的同类注释——投影 det=-1 时 Back 会剔错面），被剔的
        // 三角形在 moments raster 里成为孔洞：该区域保持 ClearValue (1,1)=
        // "全亮 z=1"，Chebyshev 直接判 lit → 暗区三角形楔状亮斑（SPGI_CAM
        // 锁相机 + PRIMAL_SHADOW_CULLNONE 探针实证：None 后亮斑全部消失）。
        // VSM moments 捕获双面（薄几何厚度）本就是标准做法。
        desc.cullMode = rhi::CullMode::None;
        desc.vertexAttributes.clear();
        desc.vertexBindings.clear();

        shadow_moments_pipeline_ = device_->CreateGraphicsPipeline(desc);
        if (shadow_moments_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Shadow] Failed to create shadow moments graphics pipeline" << std::endl;
            PRIMAL_SHADOW_INIT_FAIL();
        }
    }

    // --- Shadow blit descriptor layout (3 bindings) ---
    // N1a: On Dawn the source is texture_depth_2d (D32_Float depth target) and
    // must be bound as SampledDepthImage. Metal treats depth and color textures
    // uniformly via SampledImage.
    {
        bool isDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                   device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
        rhi::DescriptorSetLayoutBinding blitBindings[3];
        blitBindings[0].binding = 0;
        blitBindings[0].descriptorType = isDawn ? rhi::DescriptorType::SampledDepthImage
                                                 : rhi::DescriptorType::SampledImage;
        blitBindings[0].descriptorCount = 1;
        blitBindings[0].stageFlags = rhi::ShaderStage::Compute;
        blitBindings[1].binding = 1;
        blitBindings[1].descriptorType = rhi::DescriptorType::StorageImage;
        blitBindings[1].descriptorCount = 1;
        blitBindings[1].stageFlags = rhi::ShaderStage::Compute;
        blitBindings[1].format = rhi::DataFormat::R32_Float;  // matches dst_depth: texture_storage_2d<r32float, write>
        blitBindings[2].binding = 2;
        blitBindings[2].descriptorType = rhi::DescriptorType::UniformBuffer;
        blitBindings[2].descriptorCount = 1;
        blitBindings[2].stageFlags = rhi::ShaderStage::Compute;

        rhi::DescriptorSetLayoutDesc blitLayoutDesc{ 3, blitBindings };
        utils::ExactComputeReads(device_->GetPlatform(), blitBindings, blitLayoutDesc.bindingCount, {0});
        shadow_blit_set_layout_ = device_->CreateDescriptorSetLayout(blitLayoutDesc);
        if (shadow_blit_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) PRIMAL_SHADOW_INIT_FAIL();

        rhi::PipelineLayoutDesc blitPLDesc{ 1, &shadow_blit_set_layout_, 0, nullptr };
        shadow_blit_layout_ = device_->CreatePipelineLayout(blitPLDesc);
        if (shadow_blit_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) PRIMAL_SHADOW_INIT_FAIL();
    }

    // Shadow blit compute pipeline
    {
        rhi::ComputePipelineDesc desc{};
        desc.layout = shadow_blit_layout_;
        desc.computeShader = blitShader;
        desc.threadGroupSize = {8, 8, 1};
        shadow_blit_pipeline_ = device_->CreateComputePipeline(desc);
        if (shadow_blit_pipeline_ == rhi::handles::INVALID_PIPELINE) PRIMAL_SHADOW_INIT_FAIL();
    }

    // --- Per-frame per-cascade resources ---
    for (u32 f = 0; f < 3; ++f) {
        auto& frame = shadow_frames_[f];

        for (u32 cascade = 0; cascade < GPUDrivenDrawPipeline::ShadowFrameResources::kShadowCascades; ++cascade) {
            // Shadow depth render target (D32_Float, 2048x2048)
            {
                rhi::TextureDesc desc{};
                desc.size = {2048, 2048, 1};
                desc.format = rhi::DataFormat::D32_Float;
                desc.usage = rhi::TextureUsage::DepthStencil | rhi::TextureUsage::ShaderResource;
                desc.memoryUsage = rhi::GPUMemoryUsage::Static;
                auto& rt = frame.shadow_depth_rt[cascade];
                rt = device_->CreateTexture(desc);
                if (rt == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // VSM moments (RG32_Float, 2048x2048) — color target of the
            // moments raster pass, blurred in place by BlurPass afterwards.
            {
                rhi::TextureDesc desc{};
                desc.size = {2048, 2048, 1};
                desc.format = rhi::DataFormat::RG32_Float;
                desc.usage = rhi::TextureUsage::RenderTarget | rhi::TextureUsage::ShaderResource |
                              rhi::TextureUsage::UnorderedAccess;
                desc.memoryUsage = rhi::GPUMemoryUsage::Static;
                auto& mom = frame.shadow_moments[cascade];
                mom = device_->CreateTexture(desc);
                PRIMAL_LOG_STREAM(Error, "Render") << "[SHADOW_TEX] cascade=" << cascade
                          << " handle=" << mom << " usage=" << (int)desc.usage << std::endl;
                if (mom == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Shadow map sampleable (R32_Float, 2048x2048)
            {
                rhi::TextureDesc desc{};
                desc.size = {2048, 2048, 1};
                desc.format = rhi::DataFormat::R32_Float;
                desc.usage = rhi::TextureUsage::UnorderedAccess | rhi::TextureUsage::ShaderResource;
                desc.memoryUsage = rhi::GPUMemoryUsage::Static;
                auto& sm = frame.shadow_map[cascade];
                sm = device_->CreateTexture(desc);
                if (sm == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Visible clusters buffer
            {
                rhi::BufferDesc desc{};
                desc.size = max_clusters * 2 * sizeof(u32);
                desc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferSrc);
                desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                frame.visible_clusters_buffer[cascade] = device_->CreateBuffer(desc);
                if (frame.visible_clusters_buffer[cascade] == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Per-cascade atomic counter (no longer shared between cascades/frames)
            {
                rhi::BufferDesc desc{};
                desc.size = sizeof(u32); // atomic_uint
                desc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferDst);
                desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                frame.visible_counter_buffer[cascade] = device_->CreateBuffer(desc);
                if (frame.visible_counter_buffer[cascade] == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Indirect draw buffer
            {
                rhi::BufferDesc desc{};
                desc.size = sizeof(world_shadow::ShadowArgs); // Up to five commands
                desc.bindFlags = (u32)(rhi::BufferUsageFlags::Indirect | rhi::BufferUsageFlags::Storage |
                                       rhi::BufferUsageFlags::TransferSrc);
                desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                frame.indirect_draw_buffer[cascade] = device_->CreateBuffer(desc);
                if (frame.indirect_draw_buffer[cascade] == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Light frustum CB
            {
                rhi::BufferDesc desc{};
                desc.size = 256; // ShadowCullUniforms + padding
                desc.bindFlags = (u32)rhi::BufferUsageFlags::Uniform;
                desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                frame.light_frustum_cb[cascade] = device_->CreateBuffer(desc);
                if (frame.light_frustum_cb[cascade] == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Shadow depth CB (ShadowDepthUniforms)
            {
                rhi::BufferDesc desc{};
                desc.size = 128;
                desc.bindFlags = (u32)rhi::BufferUsageFlags::Uniform;
                desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                frame.shadow_depth_cb[cascade] = device_->CreateBuffer(desc);
                if (frame.shadow_depth_cb[cascade] == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Blit resolution CB
            {
                rhi::BufferDesc desc{};
                desc.size = 16; // uint2 + padding
                desc.bindFlags = (u32)rhi::BufferUsageFlags::Uniform;
                desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                frame.blit_resolution_cb[cascade] = device_->CreateBuffer(desc);
                if (frame.blit_resolution_cb[cascade] == rhi::handles::INVALID_RESOURCE) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Shadow cull descriptor set
            {
                rhi::DescriptorSetDesc dsDesc{ .layout = shadow_cull_set_layout_ };
                frame.shadow_cull_descriptor_set[cascade] = device_->CreateDescriptorSet(dsDesc);
                if (frame.shadow_cull_descriptor_set[cascade] == rhi::handles::INVALID_DESCRIPTOR_SET) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Shadow depth descriptor set
            {
                rhi::DescriptorSetDesc dsDesc{ .layout = shadow_depth_set_layout_ };
                frame.shadow_depth_descriptor_set[cascade] = device_->CreateDescriptorSet(dsDesc);
                if (frame.shadow_depth_descriptor_set[cascade] == rhi::handles::INVALID_DESCRIPTOR_SET) PRIMAL_SHADOW_INIT_FAIL();
            }

            // Shadow blit descriptor set
            {
                rhi::DescriptorSetDesc dsDesc{ .layout = shadow_blit_set_layout_ };
                frame.shadow_blit_descriptor_set[cascade] = device_->CreateDescriptorSet(dsDesc);
                if (frame.shadow_blit_descriptor_set[cascade] == rhi::handles::INVALID_DESCRIPTOR_SET) PRIMAL_SHADOW_INIT_FAIL();
            }
        }
    }

    // --- GBuffer depth blit resources (reuse shadow_blit_pipeline_) ---
    {
        rhi::DescriptorSetDesc dsDesc{ .layout = shadow_blit_set_layout_ };
        gbuffer_depth_blit_descriptor_set_ = device_->CreateDescriptorSet(dsDesc);

        rhi::BufferDesc cbDesc{};
        cbDesc.size = 16;
        cbDesc.bindFlags = (u32)rhi::BufferUsageFlags::Uniform;
        cbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        gbuffer_depth_blit_cb_ = device_->CreateBuffer(cbDesc);
    }

    shadow_initialized_ = true;
    return true;
}

#undef PRIMAL_SHADOW_INIT_FAIL

bool GPUDrivenDrawPipeline::InitShadowDagPipelines() {
    if (!device_) return false;
    shadow_dag_shaders_.fill(rhi::handles::INVALID_SHADER);
    const auto platform = device_->GetPlatform();
    const bool exact = ExactNaniteComputeViews(platform);

    // Layout A (10 bindings: 1 UBO + 8 SSBOs + 1 dummy SampledImage at binding 10; WebGPU <= 8 SSBO compliant).
    rhi::DescriptorSetLayoutBinding travBindings[10] = {
        { 0, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 1, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 2, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 3, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 4, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 5, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 6, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 7, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 8, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 10, rhi::DescriptorType::SampledImage, 1, rhi::ShaderStage::Compute, nullptr },
    };
    travBindings[0].readonly = true; // instances
    travBindings[1].readonly = true; // dummy instance_visibility
    travBindings[3].readonly = true; // dag_data
    travBindings[4].readonly = true; // meshlets
    travBindings[9].unfilterableFloat = true; // dummy HZB R32Float (not sampled in shadow mode)
    if (exact) {
        for (auto& b : travBindings) {
            if (b.descriptorType != rhi::DescriptorType::UniformBuffer)
                b.flags = rhi::DescriptorBindingFlags::ExactAccess;
        }
    }

    // Layout B (3 bindings: 1 UBO + 2 SSBOs; isolates IndirectArg buffers from Layout A).
    rhi::DescriptorSetLayoutBinding prepBindings[3] = {
        { 2, rhi::DescriptorType::UniformBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 5, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
        { 9, rhi::DescriptorType::StorageBuffer, 1, rhi::ShaderStage::Compute, nullptr },
    };
    if (exact) {
        prepBindings[1].flags = rhi::DescriptorBindingFlags::ExactAccess;
        prepBindings[2].flags = rhi::DescriptorBindingFlags::ExactAccess;
    }

    shadow_dag_traversal_dsl_ = device_->CreateDescriptorSetLayout({10u, travBindings});
    shadow_dag_prepare_dsl_   = device_->CreateDescriptorSetLayout({3u, prepBindings});
    if (shadow_dag_traversal_dsl_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT ||
        shadow_dag_prepare_dsl_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        DestroyShadowDagResources();
        return false;
    }

    shadow_dag_traversal_layout_ = device_->CreatePipelineLayout({1u, &shadow_dag_traversal_dsl_, 0u, nullptr});
    shadow_dag_prepare_layout_   = device_->CreatePipelineLayout({1u, &shadow_dag_prepare_dsl_, 0u, nullptr});
    if (shadow_dag_traversal_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT ||
        shadow_dag_prepare_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) {
        DestroyShadowDagResources();
        return false;
    }

    struct StageDef {
        const char* entry;
        rhi::PipelineHandle& pipeline;
        rhi::PipelineLayoutHandle layout;
    };
    const StageDef stages[9] = {
        {"dag_reset",                  shadow_dag_reset_pipeline_,           shadow_dag_prepare_layout_},
        {"dag_seed_roots",             shadow_dag_seed_roots_pipeline_,      shadow_dag_traversal_layout_},
        {"dag_prepare_nodes",          shadow_dag_prepare_nodes_pipeline_,   shadow_dag_prepare_layout_},
        {"dag_traverse_bvh4",          shadow_dag_traverse_bvh4_pipeline_,   shadow_dag_traversal_layout_},
        {"dag_prepare_leaves",         shadow_dag_prepare_leaves_pipeline_,  shadow_dag_prepare_layout_},
        {"dag_eval_clusters",          shadow_dag_eval_clusters_pipeline_,   shadow_dag_traversal_layout_},
        {"dag_finalize_shadow_draw",   shadow_dag_finalize_draw_pipeline_,   shadow_dag_prepare_layout_},
        {"dag_prepare_shadow_scatter", shadow_dag_prepare_scatter_pipeline_, shadow_dag_prepare_layout_},
        {"dag_scatter_shadow_buckets", shadow_dag_scatter_buckets_pipeline_, shadow_dag_traversal_layout_},
    };

    utl::vector<u8> code;
    for (u32 i = 0; i < 9u; ++i) {
        if (code.empty() || platform == rhi::RHIPlatform::D3D12) {
            code = LoadShaderBytecode("ClusterDagTraversal", stages[i].entry, device_, /*optional=*/true);
        }
        if (code.empty()) {
            DestroyShadowDagResources();
            return false;
        }
        shadow_dag_shaders_[i] = device_->CreateShader(code.data(), code.size(),
                                                       rhi::ShaderStage::Compute, stages[i].entry);
        if (shadow_dag_shaders_[i] == rhi::handles::INVALID_SHADER) {
            DestroyShadowDagResources();
            return false;
        }
        rhi::ComputePipelineDesc pd{};
        pd.layout = stages[i].layout;
        pd.computeShader = shadow_dag_shaders_[i];
        pd.threadGroupSize = {64, 1, 1};
        stages[i].pipeline = device_->CreateComputePipeline(pd);
        if (stages[i].pipeline == rhi::handles::INVALID_PIPELINE) {
            DestroyShadowDagResources();
            return false;
        }
    }
    PRIMAL_LOG_STREAM(Info, "Render") << "[ShadowDag] GPU 4-way BVH shadow traversal ready (gpu="
                                      << (shadow_gpu_dag_enabled_ ? 1 : 0)
                                      << " buckets=" << (shadow_draw_buckets_enabled_ ? 5 : 1)
                                      << " texel_error=" << shadow_dag_texel_error_
                                      << " min_cascade=" << shadow_dag_min_cascade_ << ")" << std::endl;
    return true;
}

bool GPUDrivenDrawPipeline::EnsureShadowDagFrameResources(rhi::ResourceHandle instances,
                                                          rhi::ResourceHandle dag_data,
                                                          rhi::ResourceHandle meshlets) {
    if (shadow_dag_resources_created_) return true;
    if (!device_ || !shadow_dag_pipelines_ready_) return false;

    shadow_dag_max_nodes_queue_  = std::max(4096u, shadow_max_clusters_);
    shadow_dag_max_leaf_batches_ = std::max(4096u, shadow_max_clusters_);
    const u64 queueWords = u64(shadow_dag_max_nodes_queue_) * 4u + u64(shadow_dag_max_leaf_batches_) * 4u;

    if (shadow_dag_dummy_hzb_ == rhi::handles::INVALID_RESOURCE) {
        rhi::TextureDesc hzbDesc{};
        hzbDesc.size = {1, 1, 1};
        hzbDesc.mipLevels = 1;
        hzbDesc.arraySize = 1;
        hzbDesc.format = rhi::DataFormat::R32_Float;
        hzbDesc.type = rhi::TextureType::Texture2D;
        hzbDesc.usage = rhi::TextureUsage::ShaderResource;
        hzbDesc.memoryUsage = rhi::GPUMemoryUsage::Static;
        hzbDesc.name = "Nanite.ShadowDagDummyHZB";
        shadow_dag_dummy_hzb_ = device_->CreateTexture(hzbDesc);
        if (shadow_dag_dummy_hzb_ == rhi::handles::INVALID_RESOURCE) return false;
    }

    for (u32 f = 0; f < 3u; ++f) {
        auto& frame = shadow_frames_[f];

        rhi::BufferDesc cntDesc{};
        cntDesc.size = sizeof(u32) * 16u;
        cntDesc.type = rhi::BufferType::Structured;
        cntDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        cntDesc.bindFlags = u32(rhi::BufferUsageFlags::Storage) |
                            u32(rhi::ResourceUsage::UnorderedAccess) |
                            u32(rhi::BufferUsageFlags::TransferDst);
        frame.dag_counters_buffer = device_->CreateBuffer(cntDesc);

        rhi::BufferDesc argsDesc{};
        argsDesc.size = sizeof(u32) * 8u;
        argsDesc.type = rhi::BufferType::Structured;
        argsDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        argsDesc.bindFlags = u32(rhi::ResourceUsage::IndirectArg) |
                             u32(rhi::BufferUsageFlags::Storage) |
                             u32(rhi::ResourceUsage::UnorderedAccess) |
                             u32(rhi::BufferUsageFlags::TransferDst);
        frame.dag_dispatch_args_buffer = device_->CreateBuffer(argsDesc);

        rhi::BufferDesc qDesc{};
        qDesc.size = queueWords * sizeof(u32);
        qDesc.type = rhi::BufferType::Structured;
        qDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        qDesc.bindFlags = u32(rhi::BufferUsageFlags::Storage) |
                          u32(rhi::ResourceUsage::UnorderedAccess) |
                          u32(rhi::BufferUsageFlags::TransferDst);
        frame.dag_queues_buffer = device_->CreateBuffer(qDesc);

        rhi::BufferDesc dummyDesc{};
        dummyDesc.size = u64(shadow_max_clusters_) * 4 * sizeof(u32);
        dummyDesc.type = rhi::BufferType::Structured;
        dummyDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        dummyDesc.bindFlags = u32(rhi::BufferUsageFlags::Storage) |
                              u32(rhi::ResourceUsage::UnorderedAccess) |
                              u32(rhi::BufferUsageFlags::TransferDst);
        if (frame.dag_counters_buffer == rhi::handles::INVALID_RESOURCE ||
            frame.dag_dispatch_args_buffer == rhi::handles::INVALID_RESOURCE ||
            frame.dag_queues_buffer == rhi::handles::INVALID_RESOURCE) return false;
        for (u32 c = 0; c < ShadowFrameResources::kShadowCascades; ++c) {
            frame.dag_visibility[c] = device_->CreateBuffer(dummyDesc);
            if (frame.dag_visibility[c] == rhi::handles::INVALID_RESOURCE) return false;
            rhi::BufferDesc cbDesc{};
            cbDesc.size = sizeof(ShadowDagUniforms);
            cbDesc.type = rhi::BufferType::Constant;
            cbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
            cbDesc.bindFlags = u32(rhi::ResourceUsage::ConstantBuffer) |
                               u32(rhi::BufferUsageFlags::TransferDst);
            frame.shadow_dag_cb[c] = device_->CreateBuffer(cbDesc);
            frame.shadow_dag_traversal_set[c] = device_->CreateDescriptorSet({shadow_dag_traversal_dsl_});
            frame.shadow_dag_prepare_set[c]   = device_->CreateDescriptorSet({shadow_dag_prepare_dsl_});
            frame.shadow_dag_finalize_set[c]  = device_->CreateDescriptorSet({shadow_dag_prepare_dsl_});
            if (frame.shadow_dag_cb[c] == rhi::handles::INVALID_RESOURCE ||
                frame.shadow_dag_traversal_set[c] == rhi::handles::INVALID_DESCRIPTOR_SET ||
                frame.shadow_dag_prepare_set[c] == rhi::handles::INVALID_DESCRIPTOR_SET ||
                frame.shadow_dag_finalize_set[c] == rhi::handles::INVALID_DESCRIPTOR_SET) {
                return false;
            }

            // Layout A (10 bindings: 0..8 buffers + 10 dummy HZB sampled image)
            rhi::DescriptorBufferInfo tInfos[9] = {
                {instances, 0, ~0ull},
                {frame.dag_visibility[c], 0, dummyDesc.size},
                {frame.shadow_dag_cb[c], 0, sizeof(ShadowDagUniforms)},
                {dag_data, 0, ~0ull},
                {meshlets, 0, ~0ull},
                {frame.dag_counters_buffer, 0, sizeof(u32) * 16u},
                {frame.dag_queues_buffer, 0, ~0ull},
                {frame.visible_clusters_buffer[c], 0, ~0ull},
                {frame.visible_counter_buffer[c], 0, sizeof(u32)},
            };
            rhi::DescriptorImageInfo hzbInfo{};
            hzbInfo.imageView = shadow_dag_dummy_hzb_;
            hzbInfo.imageLayout = rhi::ResourceState::ShaderResource;
            rhi::WriteDescriptorSet tWrites[10]{};
            for (u32 b = 0; b < 9u; ++b) {
                tWrites[b].dstSet = frame.shadow_dag_traversal_set[c];
                tWrites[b].dstBinding = b;
                tWrites[b].descriptorCount = 1;
                tWrites[b].descriptorType = (b == 2u) ? rhi::DescriptorType::UniformBuffer
                                                      : rhi::DescriptorType::StorageBuffer;
                tWrites[b].bufferInfo = &tInfos[b];
            }
            tWrites[9].dstSet = frame.shadow_dag_traversal_set[c];
            tWrites[9].dstBinding = 10u;
            tWrites[9].descriptorCount = 1;
            tWrites[9].descriptorType = rhi::DescriptorType::SampledImage;
            tWrites[9].imageInfo = &hzbInfo;
            device_->UpdateDescriptorSets(10u, tWrites);

            // Layout B prepare set (bindings 2, 5, 9 -> dag_dispatch_args_buffer)
            constexpr u32 pBindings[3] = {2u, 5u, 9u};
            rhi::DescriptorBufferInfo pInfos[3] = {
                {frame.shadow_dag_cb[c], 0, sizeof(ShadowDagUniforms)},
                {frame.dag_counters_buffer, 0, sizeof(u32) * 16u},
                {frame.dag_dispatch_args_buffer, 0, sizeof(u32) * 8u},
            };
            rhi::WriteDescriptorSet pWrites[3]{};
            for (u32 k = 0; k < 3u; ++k) {
                pWrites[k].dstSet = frame.shadow_dag_prepare_set[c];
                pWrites[k].dstBinding = pBindings[k];
                pWrites[k].descriptorCount = 1;
                pWrites[k].descriptorType = (pBindings[k] == 2u) ? rhi::DescriptorType::UniformBuffer
                                                                 : rhi::DescriptorType::StorageBuffer;
                pWrites[k].bufferInfo = &pInfos[k];
            }
            device_->UpdateDescriptorSets(3u, pWrites);

            // Layout B finalize set (bindings 2, 5, 9 -> indirect_draw_buffer[c], 5 buckets = 80B)
            rhi::DescriptorBufferInfo fInfos[3] = {
                {frame.shadow_dag_cb[c], 0, sizeof(ShadowDagUniforms)},
                {frame.dag_counters_buffer, 0, sizeof(u32) * 16u},
                {frame.indirect_draw_buffer[c], 0, sizeof(u32) * 4u * ShadowFrameResources::kShadowDrawBuckets},
            };
            rhi::WriteDescriptorSet fWrites[3]{};
            for (u32 k = 0; k < 3u; ++k) {
                fWrites[k].dstSet = frame.shadow_dag_finalize_set[c];
                fWrites[k].dstBinding = pBindings[k];
                fWrites[k].descriptorCount = 1;
                fWrites[k].descriptorType = (pBindings[k] == 2u) ? rhi::DescriptorType::UniformBuffer
                                                                 : rhi::DescriptorType::StorageBuffer;
                fWrites[k].bufferInfo = &fInfos[k];
            }
            device_->UpdateDescriptorSets(3u, fWrites);
            frame.shadow_dag_bound_geom[c] = {instances, dag_data, meshlets};
        }
    }

    shadow_dag_resources_created_ = true;
    return true;
}

void GPUDrivenDrawPipeline::DestroyShadowDagResources() {
    if (!device_) return;
    auto destroyBuf = [this](rhi::ResourceHandle& h) {
        if (h != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(h);
            h = rhi::handles::INVALID_RESOURCE;
        }
    };
    auto destroyDs = [this](rhi::DescriptorSetHandle& h) {
        if (h != rhi::handles::INVALID_DESCRIPTOR_SET) {
            device_->DestroyDescriptorSet(h);
            h = rhi::handles::INVALID_DESCRIPTOR_SET;
        }
    };
    for (u32 f = 0; f < 3u; ++f) {
        auto& frame = shadow_frames_[f];
        destroyBuf(frame.dag_counters_buffer);
        destroyBuf(frame.dag_dispatch_args_buffer);
        destroyBuf(frame.dag_queues_buffer);
        for (auto& vis : frame.dag_visibility) destroyBuf(vis);
        for (u32 c = 0; c < ShadowFrameResources::kShadowCascades; ++c) {
            destroyBuf(frame.shadow_dag_cb[c]);
            destroyDs(frame.shadow_dag_traversal_set[c]);
            destroyDs(frame.shadow_dag_prepare_set[c]);
            destroyDs(frame.shadow_dag_finalize_set[c]);
            frame.shadow_dag_bound_geom[c] = {};
        }
    }
    auto destroyPipe = [this](rhi::PipelineHandle& p) {
        if (p != rhi::handles::INVALID_PIPELINE) {
            device_->DestroyPipeline(p);
            p = rhi::handles::INVALID_PIPELINE;
        }
    };
    destroyPipe(shadow_dag_reset_pipeline_);
    destroyPipe(shadow_dag_seed_roots_pipeline_);
    destroyPipe(shadow_dag_prepare_nodes_pipeline_);
    destroyPipe(shadow_dag_traverse_bvh4_pipeline_);
    destroyPipe(shadow_dag_prepare_leaves_pipeline_);
    destroyPipe(shadow_dag_eval_clusters_pipeline_);
    destroyPipe(shadow_dag_finalize_draw_pipeline_);
    destroyPipe(shadow_dag_prepare_scatter_pipeline_);
    destroyPipe(shadow_dag_scatter_buckets_pipeline_);
    for (auto& s : shadow_dag_shaders_) {
        if (s != rhi::handles::INVALID_SHADER) {
            device_->DestroyShader(s);
            s = rhi::handles::INVALID_SHADER;
        }
    }
    if (shadow_dag_dummy_hzb_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyTexture(shadow_dag_dummy_hzb_);
        shadow_dag_dummy_hzb_ = rhi::handles::INVALID_RESOURCE;
    }
    if (shadow_dag_traversal_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(shadow_dag_traversal_layout_);
        shadow_dag_traversal_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    }
    if (shadow_dag_prepare_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(shadow_dag_prepare_layout_);
        shadow_dag_prepare_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    }
    if (shadow_dag_traversal_dsl_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(shadow_dag_traversal_dsl_);
        shadow_dag_traversal_dsl_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    if (shadow_dag_prepare_dsl_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(shadow_dag_prepare_dsl_);
        shadow_dag_prepare_dsl_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    shadow_dag_pipelines_ready_ = false;
    shadow_dag_resources_created_ = false;
    shadow_dag_max_nodes_queue_ = 0;
    shadow_dag_max_leaf_batches_ = 0;
}

u64 GPUDrivenDrawPipeline::GetShadowDagConfigKey(u32 cascade_index) const {
    if (!dag_streaming_active_ && (!shadow_dag_traversal_enabled_ || cascade_index < shadow_dag_min_cascade_ || !HasDagGeometry())) {
        return 0;
    }
    u32 errBits = 0u;
    std::memcpy(&errBits, &shadow_dag_texel_error_, sizeof(u32));
    return ((1ull << 63) | static_cast<u64>(errBits)) ^
           (cascade_index == ~0u ? 0 : PublishedDagCut() * 0x9e3779b97f4a7c15ull);
}

bool GPUDrivenDrawPipeline::ExecuteShadowCullingGpuDag(rhi::RHICommandBuffer* cmd_buffer,
                                                       const RenderSceneSnapshot& scene_snapshot,
                                                       const math::m4x4& light_vp,
                                                       f32 world_units_per_texel,
                                                       bool shadow_no_cull,
                                                       u32 cascade_index,
                                                       u32 bi, u32 instanceCount, std::span<const u8> exclude) {
    if (!cmd_buffer || !shadow_dag_pipelines_ready_ || !HasDagGeometry()) return false;
    if (global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE) return false;

    const auto& dag = global_dag_layout_;
    if (!EnsureShadowDagFrameResources(global_instance_data_buffer_, dag.buffer, global_meshlet_buffer_)) {
        return false;
    }
    // Shadow traversal binds the same sampled-image slot as the camera pass.
    // Vulkan validates the descriptor layout even when HZB tests are disabled.
    if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan) {
        rhi::ResourceBarrier sampled{};
        sampled.resource = shadow_dag_dummy_hzb_;
        sampled.afterState = rhi::ResourceState::ShaderResource;
        cmd_buffer->InsertBarrier(&sampled, 1);
    }

    auto& frame = shadow_frames_[bi];
    const std::array<rhi::ResourceHandle, 3> geom{
        global_instance_data_buffer_, dag.buffer, global_meshlet_buffer_};
    if (frame.shadow_dag_bound_geom[cascade_index] != geom) {
        constexpr u32 bindings[3] = {0u, 3u, 4u};
        rhi::DescriptorBufferInfo infos[3]{};
        rhi::WriteDescriptorSet writes[3]{};
        for (u32 k = 0; k < 3u; ++k) {
            infos[k] = {geom[k], 0, ~0ull};
            writes[k].dstSet = frame.shadow_dag_traversal_set[cascade_index];
            writes[k].dstBinding = bindings[k];
            writes[k].descriptorCount = 1;
            writes[k].descriptorType = rhi::DescriptorType::StorageBuffer;
            writes[k].bufferInfo = &infos[k];
        }
        device_->UpdateDescriptorSets(3u, writes);
        frame.shadow_dag_bound_geom[cascade_index] = geom;
    }

    const bool forceLod0 = (cascade_index < shadow_dag_min_cascade_);
    const bool useBuckets = shadow_draw_buckets_enabled_;
    if (!exclude.empty()) {
        auto visibility = frame.dag_visibility[cascade_index];
        auto* mask = static_cast<u32*>(device_->MapBuffer(visibility, 0, u64(instanceCount) * 16));
        if (!mask) return false;
        for (u32 i = 0; i < instanceCount; ++i) mask[4*i] = exclude[i] ? 0u : 1u;
        device_->UnmapBuffer(visibility);
    }
    ShadowDagUniforms u{};
    u.view_matrix = rhi::math::MatrixIdentity();
    u.projection_matrix = light_vp;
    u.view_projection_matrix = light_vp;
    u.camera_position = math::v4{0.0f, 0.0f, 0.0f, 1.0f};
    u.near_plane = 0.1f;
    u.far_plane = 1000.0f;
    u.error_threshold = shadow_dag_texel_error_;
    u.view_forward_sign = -1.0f;
    u.instance_count = instanceCount;
    u.max_clusters = shadow_max_clusters_;
    u.max_nodes_queue = shadow_dag_max_nodes_queue_;
    u.max_leaf_batches = shadow_dag_max_leaf_batches_;
    u.frame_index = bi;
    u.force_pass_all = 0u;
    u.total_meshlet_count = total_meshlet_count_;
    // bit 0: SHADOW_PAIRS, bit 1: FORCE_LOD0, bit 2: SHADOW_BUCKETS (5-bucket GPU scatter)
    u.pass_index = 1u | (exclude.empty() ? 0u : 64u) | (forceLod0 ? 2u : 0u) | (useBuckets ? 4u : 0u);
    u.nodes_word_offset = dag.nodes_word_offset;
    u.groups_word_offset = dag.groups_word_offset;
    u.clusters_word_offset = dag.clusters_word_offset;
    u.queue_b_word_offset = shadow_dag_max_nodes_queue_ * 2u;
    u.leaf_queue_word_offset = shadow_dag_max_nodes_queue_ * 4u;
    u.enable_frustum_cull = shadow_no_cull ? 0u : 1u;
    u.enable_backface_cull = 0u;
    u.ortho_world_units_per_texel = world_units_per_texel;
    u.prev_view_matrix = u.view_matrix;
    u.prev_projection_matrix = u.projection_matrix;

    if (void* mapped = device_->MapBuffer(frame.shadow_dag_cb[cascade_index])) {
        std::memcpy(mapped, &u, sizeof(u));
        device_->UnmapBuffer(frame.shadow_dag_cb[cascade_index]);
    } else if (!device_->UpdateBufferData(frame.shadow_dag_cb[cascade_index], &u, sizeof(u), 0)) {
        return false;
    }

    cmd_buffer->MemoryBarrier(
        rhi::PipelineStage::Host,
        rhi::PipelineStage::ComputeShader,
        rhi::AccessFlag::HostWrite,
        rhi::AccessFlag::UniformRead | rhi::AccessFlag::ShaderRead);

    const bool exact = ExactNaniteComputeViews(device_->GetPlatform());
    auto barrierCompute = [&]() {
        cmd_buffer->MemoryBarrier(
            rhi::PipelineStage::ComputeShader,
            rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::ShaderWrite,
            rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite);
    };
    auto barrierIndirect = [&]() {
        cmd_buffer->MemoryBarrier(
            rhi::PipelineStage::ComputeShader,
            rhi::PipelineStage::DrawIndirect | rhi::PipelineStage::ComputeShader,
            rhi::AccessFlag::ShaderWrite,
            rhi::AccessFlag::IndirectCommandRead | rhi::AccessFlag::ShaderRead | rhi::AccessFlag::ShaderWrite);
    };

    auto& travSet = frame.shadow_dag_traversal_set[cascade_index];
    auto& prepSet = frame.shadow_dag_prepare_set[cascade_index];
    auto& finSet  = frame.shadow_dag_finalize_set[cascade_index];

    // 1. Reset DAG counters & dispatch args
    if (exact) {
        cmd_buffer->RequireBufferState(frame.dag_dispatch_args_buffer, rhi::ResourceState::UnorderedAccess);
        cmd_buffer->RequireBufferState(frame.visible_clusters_buffer[cascade_index], rhi::ResourceState::UnorderedAccess);
    }
    cmd_buffer->BindComputePipeline(shadow_dag_reset_pipeline_);
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_prepare_layout_,
                                   0, 1, &prepSet, 0, nullptr);
    cmd_buffer->Dispatch(1, 1, 1);
    barrierCompute();

    // 2. Seed frustum-visible DAG roots & non-DAG fallback leaf batches
    cmd_buffer->BindComputePipeline(shadow_dag_seed_roots_pipeline_);
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_traversal_layout_,
                                   0, 1, &travSet, 0, nullptr);
    cmd_buffer->Dispatch((u.instance_count + 63u) / 64u, 1, 1);
    barrierCompute();

    // 3. Ping-pong 4-way BVH traversal via DispatchIndirect (exact scene max BVH4 height)
    const u32 estHeight = static_cast<u32>(std::ceil(std::log2(std::max(4.0, double(dag.node_count))) / 2.0)) + 2u;
    const u32 bvhPasses = (dag.max_bvh_height > 0u)
        ? std::clamp(dag.max_bvh_height, 1u, 10u)
        : std::clamp(estHeight, 4u, 10u);
    for (u32 p = 0; p < bvhPasses; ++p) {
        if (exact) cmd_buffer->RequireBufferState(frame.dag_dispatch_args_buffer, rhi::ResourceState::UnorderedAccess);
        cmd_buffer->BindComputePipeline(shadow_dag_prepare_nodes_pipeline_);
        cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_prepare_layout_,
                                       0, 1, &prepSet, 0, nullptr);
        cmd_buffer->Dispatch(1, 1, 1);
        barrierIndirect();

        if (exact) cmd_buffer->RequireBufferState(frame.dag_dispatch_args_buffer, rhi::ResourceState::IndirectArgument);
        cmd_buffer->BindComputePipeline(shadow_dag_traverse_bvh4_pipeline_);
        cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_traversal_layout_,
                                       0, 1, &travSet, 0, nullptr);
        cmd_buffer->DispatchIndirect(frame.dag_dispatch_args_buffer, 0);
        barrierCompute();
    }

    // 4. Prepare leaf batch indirect dispatch & emit watertight shadow (inst_id, meshlet_id) pairs
    if (exact) cmd_buffer->RequireBufferState(frame.dag_dispatch_args_buffer, rhi::ResourceState::UnorderedAccess);
    cmd_buffer->BindComputePipeline(shadow_dag_prepare_leaves_pipeline_);
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_prepare_layout_,
                                   0, 1, &prepSet, 0, nullptr);
    cmd_buffer->Dispatch(1, 1, 1);
    barrierIndirect();

    if (exact) cmd_buffer->RequireBufferState(frame.dag_dispatch_args_buffer, rhi::ResourceState::IndirectArgument);
    cmd_buffer->BindComputePipeline(shadow_dag_eval_clusters_pipeline_);
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_traversal_layout_,
                                   0, 1, &travSet, 0, nullptr);
    cmd_buffer->DispatchIndirect(frame.dag_dispatch_args_buffer, 16);
    barrierCompute();

    // 5. Finalize DrawIndirect args (5 bucket commands when useBuckets, else 1) into indirect_draw_buffer[cascade]
    if (exact) cmd_buffer->RequireBufferState(frame.indirect_draw_buffer[cascade_index], rhi::ResourceState::UnorderedAccess);
    cmd_buffer->BindComputePipeline(shadow_dag_finalize_draw_pipeline_);
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_prepare_layout_,
                                   0, 1, &finSet, 0, nullptr);
    cmd_buffer->Dispatch(1, 1, 1);

    if (useBuckets) {
        // 5b. Prepare indirect dispatch for 5-bucket scatter from staged dag_queues -> visible_clusters_buffer[c]
        if (exact) cmd_buffer->RequireBufferState(frame.dag_dispatch_args_buffer, rhi::ResourceState::UnorderedAccess);
        cmd_buffer->BindComputePipeline(shadow_dag_prepare_scatter_pipeline_);
        cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_prepare_layout_,
                                       0, 1, &prepSet, 0, nullptr);
        cmd_buffer->Dispatch(1, 1, 1);
        barrierIndirect();

        // 6. Scatter staged (inst_id, meshlet_id) pairs into their 5 contiguous triangle-count buckets
        if (exact) cmd_buffer->RequireBufferState(frame.dag_dispatch_args_buffer, rhi::ResourceState::IndirectArgument);
        cmd_buffer->BindComputePipeline(shadow_dag_scatter_buckets_pipeline_);
        cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_dag_traversal_layout_,
                                       0, 1, &travSet, 0, nullptr);
        cmd_buffer->DispatchIndirect(frame.dag_dispatch_args_buffer, 16);
    }

    frame.shadow_draw_command_count[cascade_index] =
        useBuckets ? ShadowFrameResources::kShadowDrawBuckets : 1u;

    if (exact) {
        cmd_buffer->RequireBufferState(frame.visible_clusters_buffer[cascade_index], rhi::ResourceState::ShaderResource);
        cmd_buffer->RequireBufferState(frame.indirect_draw_buffer[cascade_index], rhi::ResourceState::IndirectArgument);
    }
    cmd_buffer->MemoryBarrier(
        rhi::PipelineStage::ComputeShader,
        rhi::PipelineStage::DrawIndirect | rhi::PipelineStage::VertexShader,
        rhi::AccessFlag::ShaderWrite,
        rhi::AccessFlag::IndirectCommandRead | rhi::AccessFlag::ShaderRead);

    static u32 gpuDagLogMask = 0;
    const u32 bit = (cascade_index < 32u) ? (1u << cascade_index) : 0u;
    if ((gpuDagLogMask & bit) == 0u) {
        gpuDagLogMask |= bit;
        PRIMAL_LOG_STREAM(Info, "Render") << "[ShadowDagGpu] cascade=" << cascade_index
                  << " instances=" << u.instance_count
                  << " wupt=" << world_units_per_texel
                  << " texelErr=" << shadow_dag_texel_error_
                  << " forceLod0=" << (forceLod0 ? 1 : 0)
                  << " buckets=" << (useBuckets ? 5 : 1)
                  << " bvhPasses=" << bvhPasses << std::endl;
    }
    return true;
}


void GPUDrivenDrawPipeline::ShutdownShadowResources() {
    if (!shadow_initialized_ || !device_) return;
    DestroyShadowDagResources();

    for (u32 f = 0; f < 3; ++f) {
        auto& frame = shadow_frames_[f];

        // P4.2: 按级联循环销毁（原具名 _0/_1 分段销毁）
        for (u32 cascade = 0; cascade < ShadowFrameResources::kShadowCascades; ++cascade) {
            for (auto set : frame.additional_sets[cascade]) device_->DestroyDescriptorSet(set);
            for (const auto& batch : frame.additional_draws[cascade]) {
                if (batch.visible_cluster_list_buffer != rhi::handles::INVALID_RESOURCE)
                    device_->DestroyBuffer(batch.visible_cluster_list_buffer);
                if (batch.indirect_args_buffer != rhi::handles::INVALID_RESOURCE)
                    device_->DestroyBuffer(batch.indirect_args_buffer);
            }
            frame.additional_sets[cascade].clear();
            frame.additional_draws[cascade].clear();
            frame.active_draws[cascade] = 0;
            if (frame.shadow_depth_rt[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyTexture(frame.shadow_depth_rt[cascade]); frame.shadow_depth_rt[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.shadow_map[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyTexture(frame.shadow_map[cascade]); frame.shadow_map[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.shadow_moments[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyTexture(frame.shadow_moments[cascade]); frame.shadow_moments[cascade] = rhi::handles::INVALID_RESOURCE; }
        }

        for (u32 cascade = 0; cascade < ShadowFrameResources::kShadowCascades; ++cascade) {
            if (frame.visible_counter_buffer[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyBuffer(frame.visible_counter_buffer[cascade]); frame.visible_counter_buffer[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.visible_clusters_buffer[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyBuffer(frame.visible_clusters_buffer[cascade]); frame.visible_clusters_buffer[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.indirect_draw_buffer[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyBuffer(frame.indirect_draw_buffer[cascade]); frame.indirect_draw_buffer[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.light_frustum_cb[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyBuffer(frame.light_frustum_cb[cascade]); frame.light_frustum_cb[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.shadow_depth_cb[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyBuffer(frame.shadow_depth_cb[cascade]); frame.shadow_depth_cb[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.blit_resolution_cb[cascade] != rhi::handles::INVALID_RESOURCE) { device_->DestroyBuffer(frame.blit_resolution_cb[cascade]); frame.blit_resolution_cb[cascade] = rhi::handles::INVALID_RESOURCE; }
            if (frame.shadow_cull_descriptor_set[cascade] != rhi::handles::INVALID_DESCRIPTOR_SET) { device_->DestroyDescriptorSet(frame.shadow_cull_descriptor_set[cascade]); frame.shadow_cull_descriptor_set[cascade] = rhi::handles::INVALID_DESCRIPTOR_SET; }
            if (frame.shadow_depth_descriptor_set[cascade] != rhi::handles::INVALID_DESCRIPTOR_SET) { device_->DestroyDescriptorSet(frame.shadow_depth_descriptor_set[cascade]); frame.shadow_depth_descriptor_set[cascade] = rhi::handles::INVALID_DESCRIPTOR_SET; }
            if (frame.shadow_blit_descriptor_set[cascade] != rhi::handles::INVALID_DESCRIPTOR_SET) { device_->DestroyDescriptorSet(frame.shadow_blit_descriptor_set[cascade]); frame.shadow_blit_descriptor_set[cascade] = rhi::handles::INVALID_DESCRIPTOR_SET; }
        }
    }

    if (shadow_cull_pipeline_ != rhi::handles::INVALID_PIPELINE) { device_->DestroyPipeline(shadow_cull_pipeline_); shadow_cull_pipeline_ = rhi::handles::INVALID_PIPELINE; }
    if (shadow_finalize_pipeline_ != rhi::handles::INVALID_PIPELINE) { device_->DestroyPipeline(shadow_finalize_pipeline_); shadow_finalize_pipeline_ = rhi::handles::INVALID_PIPELINE; }
    if (shadow_mask_pipeline_ != rhi::handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(shadow_mask_pipeline_); shadow_mask_pipeline_=rhi::handles::INVALID_PIPELINE;
    }
    if (shadow_depth_pipeline_ != rhi::handles::INVALID_PIPELINE) { device_->DestroyPipeline(shadow_depth_pipeline_); shadow_depth_pipeline_ = rhi::handles::INVALID_PIPELINE; }
    if (shadow_moments_pipeline_ != rhi::handles::INVALID_PIPELINE) { device_->DestroyPipeline(shadow_moments_pipeline_); shadow_moments_pipeline_ = rhi::handles::INVALID_PIPELINE; }
    if (shadow_blit_pipeline_ != rhi::handles::INVALID_PIPELINE) { device_->DestroyPipeline(shadow_blit_pipeline_); shadow_blit_pipeline_ = rhi::handles::INVALID_PIPELINE; }
    if (shadow_cull_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) { device_->DestroyPipelineLayout(shadow_cull_layout_); shadow_cull_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT; }
    if (shadow_depth_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) { device_->DestroyPipelineLayout(shadow_depth_layout_); shadow_depth_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT; }
    if (shadow_blit_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) { device_->DestroyPipelineLayout(shadow_blit_layout_); shadow_blit_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT; }
    if (shadow_cull_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) { device_->DestroyDescriptorSetLayout(shadow_cull_set_layout_); shadow_cull_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT; }
    if (shadow_depth_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) { device_->DestroyDescriptorSetLayout(shadow_depth_set_layout_); shadow_depth_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT; }
    if (shadow_blit_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) { device_->DestroyDescriptorSetLayout(shadow_blit_set_layout_); shadow_blit_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT; }

    if (gbuffer_depth_blit_descriptor_set_ != rhi::handles::INVALID_DESCRIPTOR_SET) {
        device_->DestroyDescriptorSet(gbuffer_depth_blit_descriptor_set_);
        gbuffer_depth_blit_descriptor_set_ = rhi::handles::INVALID_DESCRIPTOR_SET;
    }
    if (gbuffer_depth_blit_cb_ != rhi::handles::INVALID_RESOURCE) {
        device_->DestroyBuffer(gbuffer_depth_blit_cb_);
        gbuffer_depth_blit_cb_ = rhi::handles::INVALID_RESOURCE;
    }

    shadow_initialized_ = false;
}

namespace {
    /// Extract 6 frustum planes from a VP matrix (row-major, Metal convention).
    /// Planes are normalized: (xyz=normal, w=signed distance from origin).
    void ExtractFrustumPlanes(const math::m4x4& vp, math::v4 planes[6]) {
        // Left
        planes[0] = math::v4{
            math::elem(vp, 0, 3) + math::elem(vp, 0, 0),
            math::elem(vp, 1, 3) + math::elem(vp, 1, 0),
            math::elem(vp, 2, 3) + math::elem(vp, 2, 0),
            math::elem(vp, 3, 3) + math::elem(vp, 3, 0)
        };
        // Right
        planes[1] = math::v4{
            math::elem(vp, 0, 3) - math::elem(vp, 0, 0),
            math::elem(vp, 1, 3) - math::elem(vp, 1, 0),
            math::elem(vp, 2, 3) - math::elem(vp, 2, 0),
            math::elem(vp, 3, 3) - math::elem(vp, 3, 0)
        };
        // Bottom
        planes[2] = math::v4{
            math::elem(vp, 0, 3) + math::elem(vp, 0, 1),
            math::elem(vp, 1, 3) + math::elem(vp, 1, 1),
            math::elem(vp, 2, 3) + math::elem(vp, 2, 1),
            math::elem(vp, 3, 3) + math::elem(vp, 3, 1)
        };
        // Top
        planes[3] = math::v4{
            math::elem(vp, 0, 3) - math::elem(vp, 0, 1),
            math::elem(vp, 1, 3) - math::elem(vp, 1, 1),
            math::elem(vp, 2, 3) - math::elem(vp, 2, 1),
            math::elem(vp, 3, 3) - math::elem(vp, 3, 1)
        };
        // Near
        planes[4] = math::v4{
            math::elem(vp, 0, 2),
            math::elem(vp, 1, 2),
            math::elem(vp, 2, 2),
            math::elem(vp, 3, 2)
        };
        // Far
        planes[5] = math::v4{
            math::elem(vp, 0, 3) - math::elem(vp, 0, 2),
            math::elem(vp, 1, 3) - math::elem(vp, 1, 2),
            math::elem(vp, 2, 3) - math::elem(vp, 2, 2),
            math::elem(vp, 3, 3) - math::elem(vp, 3, 2)
        };

        // Normalize
        for (int i = 0; i < 6; ++i) {
            float len = sqrtf(planes[i].x * planes[i].x + planes[i].y * planes[i].y + planes[i].z * planes[i].z);
            if (len > 1e-6f) {
                float invLen = 1.0f / len;
                planes[i].x *= invLen;
                planes[i].y *= invLen;
                planes[i].z *= invLen;
                planes[i].w *= invLen;
            }
        }
    }
} // anonymous namespace

template<class Emit>
void GPUDrivenDrawPipeline::VisitDagCut(const InstanceData& inst, u32 owner, const math::v4* planes,
                                         f32 unitsPerTexel, f32 threshold, const math::v3* camera,
                                         f32 projY, utl::vector<u32>& stack, Emit emit) const {
    const auto& dag = cpu_dag_cache_;
    const auto& world = inst.world_matrix;
    // Project the three box axes separately, including mirrored and non-uniform transforms.
    auto visible = [&](const f32* center, const f32* extent) {
        if (!planes) return true;
        const auto p = world * math::v4{center[0], center[1], center[2], 1.f};
        for (u32 i = 0; i < 6; ++i) {
            const auto& n = planes[i];
            float r = 0;
            for (u32 j = 0; j < 3; ++j)
                r += extent[j] * std::abs(n.x * math::elem(world, j, 0) + n.y * math::elem(world, j, 1) +
                                          n.z * math::elem(world, j, 2));
            if (n.x*p.x + n.y*p.y + n.z*p.z + n.w < -r) return false;
        }
        return true;
    };
    f32 scale = 0;
    for (u32 j = 0; j < 3; ++j) {
        const auto x = math::elem(world, j, 0), y = math::elem(world, j, 1), z = math::elem(world, j, 2);
        scale = std::max(scale, std::sqrt(x*x + y*y + z*z));
    }
    if (camera) {
        const f32 origin[] = {camera->x, camera->y, camera->z};
        rhi::TraverseDagBvh4Perspective(dag.nodes.data(), static_cast<u32>(dag.nodes.size()),
            dag.groups.data(), static_cast<u32>(dag.groups.size()),
            dag.cluster_meta.data(), static_cast<u32>(dag.cluster_meta.size()), dag.instance_meta[owner],
            world, scale, origin, projY, .1f, threshold, stack, visible, emit,
            dag_streaming_active_ ? dag_group_resident_bits_.data() : nullptr,
            static_cast<u32>(dag_group_resident_bits_.size()));
    } else {
        rhi::TraverseDagBvh4Ortho(dag.nodes.data(), static_cast<u32>(dag.nodes.size()),
            dag.groups.data(), static_cast<u32>(dag.groups.size()),
            dag.cluster_meta.data(), static_cast<u32>(dag.cluster_meta.size()), dag.instance_meta[owner],
            scale, unitsPerTexel, threshold, stack, visible, emit,
            dag_streaming_active_ ? dag_group_resident_bits_.data() : nullptr,
            static_cast<u32>(dag_group_resident_bits_.size()));
    }
}

void GPUDrivenDrawPipeline::CullPerspectiveShadowClusters(const RenderSceneSnapshot& snapshot,
        const math::m4x4& vp, const math::v3& origin, f32 projY, u32 resolution,
        u32 exclude_entity_id, std::vector<u32>& pairs) const {
    math::v4 planes[6];
    ExtractFrustumPlanes(vp, planes);
    const auto active = snapshot.ActiveInstances();
    utl::vector<u32> stack;
    for (u32 i = 0; i < active.size(); ++i) {
        const auto& inst = active[i];
        if (!IsDagInstance(i) || world_shadow::ExcludedCaster(inst.entity_id, exclude_entity_id)) continue;
        const auto scale = BoundingSphereScale(inst.world_matrix);
        VisitDagCut(inst, i, planes, 0, shadow_dag_texel_error_ / resolution, &origin, projY, stack, [&](u32 id) {
            if (id >= cpu_meshlet_cache_.size()) return;
            const auto& m = cpu_meshlet_cache_[id];
            const auto p = inst.world_matrix * math::v4{m.center[0], m.center[1], m.center[2], 1.f};
            for (const auto& n : planes)
                if (n.x*p.x + n.y*p.y + n.z*p.z + n.w < -m.radius * scale) return;
            pairs.push_back(i);
            pairs.push_back(id);
        });
    }
}

bool GPUDrivenDrawPipeline::ExecuteShadowCulling(rhi::RHICommandBuffer* cmd_buffer,
                                                   const RenderSceneSnapshot& scene_snapshot,
                                                   const DirectionalLightData& light_data,
                                                   u32 cascade_index,
                                                   u32 buffer_index,
                                                   std::span<const u8> exclude_instances,
                                                   bool worldShadow) {
    if (!shadow_initialized_ || !cmd_buffer) return false;
    if (cascade_index >= ShadowFrameResources::kShadowCascades) return false;
    const u32 bi = buffer_index % 3;
    auto& frame = shadow_frames_[bi];
    frame.active_draws[cascade_index] = 0;
    frame.shadow_draw_command_count[cascade_index] = 1;
    const bool batched = IsBatchingEnabled();
    if (!exclude_instances.empty() && exclude_instances.size() != scene_snapshot.ActiveInstances().size()) return false;

    // T4.6.5 part 24.1 (B4 fix): mirror Execute's empty-scene guard. Without
    // this, ExecuteShadowRaster's "geometry buffers not ready" path fires per
    // cascade per frame even though Execute() is now clean.
    if (scene_snapshot.GetInstanceCount() == 0) {
        if (!batched) return true;
        auto* args = static_cast<u32*>(device_->MapBuffer(frame.indirect_draw_buffer[cascade_index], 0, 4 * sizeof(u32)));
        if (!args) return false;
        args[0] = kMeshletMaxTriangles * 3;
        args[1] = args[2] = args[3] = 0;
        device_->UnmapBuffer(frame.indirect_draw_buffer[cascade_index]);
        frame.active_draws[cascade_index] = 1;
        return true;
    }

    // Ensure global geometry buffers are built before shadow passes run
    if (!TryUpdateGeometryData(scene_snapshot)) return false;

    if (batched && (!shadow_max_clusters_ || !merged_geometry_valid_)) return false;

    // The reserved transient tail has no active caster and must never
    // become part of a persistent static depth layer.
    const auto& resident = scene_snapshot.GetInstanceData();
    const auto instances = worldShadow || !exclude_instances.empty() ? scene_snapshot.ActiveInstances()
        : std::span<const InstanceData>{resident.data(), static_cast<std::size_t>(resident.size())};
    const math::m4x4& lightVP = (cascade_index == 0) ? light_data.shadowMatrix0 : light_data.shadowMatrix1;

    const auto wupt = rhi::ExtractOrthoWorldUnitsPerTexel(lightVP, 2048);
    const bool dagCut = dag_streaming_active_ || (wupt > 0 && shadow_dag_traversal_enabled_ && HasDagGeometry());
    const bool shadowNoCull = std::getenv("PRIMAL_SHADOW_NO_CULL") != nullptr;
    if (dagCut && shadow_gpu_dag_enabled_ && !instances.empty() && instances.size() <= shadow_max_clusters_ &&
        scene_snapshot.GetClusterRefCount() <= shadow_max_clusters_) {
        if (!shadow_dag_pipelines_ready_ && !(shadow_dag_pipelines_ready_ = InitShadowDagPipelines())) {
            DestroyShadowDagResources();
            shadow_gpu_dag_enabled_ = false;
        }
        if (shadow_dag_pipelines_ready_) {
            frame.active_draws[cascade_index] = 1;
            return ExecuteShadowCullingGpuDag(cmd_buffer, scene_snapshot, lightVP, wupt, shadowNoCull,
                                              cascade_index, bi, static_cast<u32>(instances.size()), exclude_instances);
        }
    }
    world_shadow::ShadowArgs primary{};
    frame.shadow_draw_command_count[cascade_index] = shadow_draw_buckets_enabled_ ? 5 : 1;
    utl::vector<u32> stack;
    // --- Extract light frustum planes from VP matrix ---
    math::v4 frustumPlanes[6];
    ExtractFrustumPlanes(lightVP, frustumPlanes);

    // --- CPU frustum culling: instance-level + meshlet-level ---
    // outRejectPlane (optional) reports which plane rejected the sphere —
    // used by the PRIMAL_SHADOW_CULL_DIAG block below to attribute lost
    // geometry to a specific frustum plane (left/right/bottom/top/near/far).
    auto sphereVsFrustum = [&](const math::v3& center, float radius, int* outRejectPlane = nullptr) -> bool {
        for (int i = 0; i < 6; ++i) {
            float dist = frustumPlanes[i].x*center.x + frustumPlanes[i].y*center.y +
                         frustumPlanes[i].z*center.z + frustumPlanes[i].w;
            if (dist < -radius) {
                if (outRejectPlane) *outRejectPlane = i;
                return false;
            }
        }
        return true;
    };

    // CPU-side meshlet culling using cached meshlet data.
    // Dawn Storage buffers are GPU-only; MapBuffer returns zeroed staging,
    // and Unmap uploads those zeros back — clobbering the meshlet data.
    u32 totalMeshlets = 0;
    u32 vertices = kMeshletMaxTriangles * 3;
    size_t rawMeshlets = 0;
    u32 drawCount = 1;
    u32 tailId = 0;
    {
        if (!cpu_meshlet_cache_.empty()) {
            const auto* meshlets = cpu_meshlet_cache_.data();

            std::vector<u32> visibleClusters;
            visibleClusters.reserve(shadow_max_clusters_);

            // B16 诊断门（2026-09-11）：PRIMAL_SHADOW_NO_CULL=1 跳过实例/簇级
            // 光视锥剔除——定位"拱腹直射泄漏"（锁相机 A/B 证明阴影贴图缺拱圈
            // 遮挡层）。若开启后泄漏消失即为剔除丢几何；仅诊断用，不进生产默认。


            // B17 诊断门（2026-09-11）：PRIMAL_SHADOW_CULL_DIAG=1 一次性打印
            // cascade 级剔除归因——6 个 plane 的实例/簇拒绝分布、实例 scale、
            // 拱圈区域被拒 meshlet 样本。与 NO_CULL 互斥使用（NO_CULL 开着时
            // 拒绝计数恒 0）。
            const bool cullDiag17 = cascade_index == 0 &&
                                  std::getenv("PRIMAL_SHADOW_CULL_DIAG") != nullptr;
            static bool cullDiagDone = false;
            int instRejectsByPlane[6] = {0, 0, 0, 0, 0, 0};
            int meshletRejectsByPlane[6] = {0, 0, 0, 0, 0, 0};
            u32 diagInstTotal = 0, diagInstPassed = 0;
            u32 diagMeshletTotal = 0, diagMeshletPassed = 0;
            f32 diagMaxScale = 0.0f, diagMinScale = 1e9f;
            struct RejectedMeshletSample {
                math::v3 worldCenter; f32 radius; f32 minPlaneDist; int plane;
            };
            utl::vector<RejectedMeshletSample> diagAtriumRejects;

            for (size_t index = 0; index < instances.size(); ++index) {
                if (!exclude_instances.empty() && exclude_instances[index]) continue;
                const auto& inst = instances[index];
                math::v3 instCenter = inst.bounds_center;
                float instRadius = inst.bounds_radius;

                const f32 instScale = BoundingSphereScale(inst.world_matrix);
                if (cullDiag17) {
                    diagMaxScale = std::max(diagMaxScale, instScale);
                    diagMinScale = std::min(diagMinScale, instScale);
                    diagInstTotal++;
                }

                // Instance-level cull
                int rejectPlane = -1;
                if (!shadowNoCull && !sphereVsFrustum(instCenter, instRadius, &rejectPlane)) {
                    if (cullDiag17 && rejectPlane >= 0) instRejectsByPlane[rejectPlane]++;
                    continue;
                }
                if (cullDiag17) diagInstPassed++;

                auto emit = [&](u32 meshletId) {
                    if (meshletId >= cpu_meshlet_cache_.size()) return;
                    const auto& meshlet = meshlets[meshletId];

                    // Transform meshlet center to world space
                    math::v3 localCenter{meshlet.center[0], meshlet.center[1], meshlet.center[2]};
                    math::v4 worldCenter4 = inst.world_matrix * math::v4{localCenter.x, localCenter.y, localCenter.z, 1.0f};
                    math::v3 worldCenter{worldCenter4.x, worldCenter4.y, worldCenter4.z};

                    // B17 fix candidate: meshlet center/radius are local-space;
                    // radius must scale with the instance transform or scaled
                    // instances cull their edge meshlets out of the shadow map.
                    const f32 worldRadius = meshlet.radius * instScale;

                    rejectPlane = -1;
                    if (!shadowNoCull && !sphereVsFrustum(worldCenter, worldRadius, &rejectPlane)) {
                        if (cullDiag17) {
                            if (rejectPlane >= 0) meshletRejectsByPlane[rejectPlane]++;
                            diagMeshletTotal++;
                            // Atrium/arch band sample (camera at (0,5,0) looking
                            // at the great hall; arches live in this box).
                            if (std::abs(worldCenter.x) < 12.0f && std::abs(worldCenter.z) < 12.0f &&
                                worldCenter.y > 0.0f && worldCenter.y < 12.0f &&
                                diagAtriumRejects.size() < 8) {
                                f32 minDist = 1e9f; int minPlane = -1;
                                for (int pi = 0; pi < 6; ++pi) {
                                    f32 d = frustumPlanes[pi].x*worldCenter.x + frustumPlanes[pi].y*worldCenter.y +
                                            frustumPlanes[pi].z*worldCenter.z + frustumPlanes[pi].w;
                                    if (d < minDist) { minDist = d; minPlane = pi; }
                                }
                                diagAtriumRejects.push_back({worldCenter, worldRadius, minDist, minPlane});
                            }
                        }
                        return;
                    }
                    if (cullDiag17) diagMeshletPassed++;

                    visibleClusters.push_back(static_cast<u32>(index));
                    visibleClusters.push_back(meshletId);
                    tailId = meshletId;
                };
                const auto owner = static_cast<u32>(index);
                if (dagCut && (dag_streaming_active_ || cascade_index >= shadow_dag_min_cascade_) && IsDagInstance(owner)) {
                    VisitDagCut(inst, owner, shadowNoCull ? nullptr : frustumPlanes, wupt,
                                shadow_dag_texel_error_, nullptr, 0, stack, emit);
                } else {
                    for (u32 c = 0; c < inst.cluster_count; ++c) emit(instance_meshlet_bases_[index] + c);
                }
            }

            if (cullDiag17 && !cullDiagDone) {
                cullDiagDone = true;
                PRIMAL_LOG_STREAM(Info, "Render") << "[CullDiag17] planes:"
                    << " L(" << frustumPlanes[0].x << "," << frustumPlanes[0].y << "," << frustumPlanes[0].z << "," << frustumPlanes[0].w << ")"
                    << " R(" << frustumPlanes[1].x << "," << frustumPlanes[1].y << "," << frustumPlanes[1].z << "," << frustumPlanes[1].w << ")"
                    << " B(" << frustumPlanes[2].x << "," << frustumPlanes[2].y << "," << frustumPlanes[2].z << "," << frustumPlanes[2].w << ")"
                    << " T(" << frustumPlanes[3].x << "," << frustumPlanes[3].y << "," << frustumPlanes[3].z << "," << frustumPlanes[3].w << ")"
                    << " N(" << frustumPlanes[4].x << "," << frustumPlanes[4].y << "," << frustumPlanes[4].z << "," << frustumPlanes[4].w << ")"
                    << " F(" << frustumPlanes[5].x << "," << frustumPlanes[5].y << "," << frustumPlanes[5].z << "," << frustumPlanes[5].w << ")"
                    << std::endl;
                PRIMAL_LOG_STREAM(Info, "Render") << "[CullDiag17] instRejectsByPlane LRTBNF ="
                    << " " << instRejectsByPlane[0] << " " << instRejectsByPlane[1]
                    << " " << instRejectsByPlane[2] << " " << instRejectsByPlane[3]
                    << " " << instRejectsByPlane[4] << " " << instRejectsByPlane[5]
                    << " | passed=" << diagInstPassed << "/" << diagInstTotal
                    << " scale=[" << diagMinScale << "," << diagMaxScale << "]" << std::endl;
                PRIMAL_LOG_STREAM(Info, "Render") << "[CullDiag17] meshletRejectsByPlane LRTBNF ="
                    << " " << meshletRejectsByPlane[0] << " " << meshletRejectsByPlane[1]
                    << " " << meshletRejectsByPlane[2] << " " << meshletRejectsByPlane[3]
                    << " " << meshletRejectsByPlane[4] << " " << meshletRejectsByPlane[5]
                    << " | passed=" << diagMeshletPassed << " rejected=" << diagMeshletTotal << std::endl;
                for (const auto& s : diagAtriumRejects) {
                    PRIMAL_LOG_STREAM(Info, "Render") << "[CullDiag17] atriumReject worldCenter("
                        << s.worldCenter.x << "," << s.worldCenter.y << "," << s.worldCenter.z
                        << ") r=" << s.radius << " minPlaneDist=" << s.minPlaneDist
                        << " plane=" << s.plane << std::endl;
                }
            }

            const size_t casters = visibleClusters.size() / 2;
            rawMeshlets = visibleClusters.size() / 2;
            if (worldShadow && !batched && rawMeshlets > shadow_max_clusters_) return false;
            if (worldShadow) {
                static u32 samples[ShadowFrameResources::kShadowCascades]{};
                if ((samples[cascade_index]++ % 180) == 0)
                    PRIMAL_LOG_STREAM(Info, "Render") << "[Shadow.SunDraw] cascade=" << cascade_index
                        << " casters=" << casters << " rows=" << rawMeshlets << " vertices=" << vertices
                        << " slots=" << u64(rawMeshlets) * vertices
                        << " legacy_slots=" << u64(casters) * kMeshletMaxTriangles * 3;
            }
            totalMeshlets = static_cast<u32>(std::min(rawMeshlets, size_t(shadow_max_clusters_)));
            const std::span<const rhi::RHIMeshlet> headers{meshlets, static_cast<std::size_t>(cpu_meshlet_cache_.size())};
            primary = world_shadow::BucketCasters(std::span(visibleClusters).first(2 * totalMeshlets), headers,
                                                   shadow_draw_buckets_enabled_);
            if (batched && rawMeshlets) {
                drawCount = static_cast<u32>((rawMeshlets - 1) / shadow_max_clusters_ + 1);
                auto& draws = frame.additional_draws[cascade_index];
                auto& sets = frame.additional_sets[cascade_index];
                while (draws.size() < drawCount - 1) {
                    rhi::BufferDesc desc{};
                    desc.size = u64(shadow_max_clusters_) * 2 * sizeof(u32);
                    desc.bindFlags = u32(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferSrc);
                    desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
                    const auto list = device_->CreateBuffer(desc);
                    if (list == rhi::handles::INVALID_RESOURCE) return false;
                    desc.size = sizeof(primary);
                    desc.bindFlags = u32(rhi::BufferUsageFlags::Indirect | rhi::BufferUsageFlags::Storage |
                                         rhi::BufferUsageFlags::TransferSrc);
                    const auto args = device_->CreateBuffer(desc);
                    const auto set = args == rhi::handles::INVALID_RESOURCE
                        ? rhi::handles::INVALID_DESCRIPTOR_SET
                        : device_->CreateDescriptorSet({shadow_depth_set_layout_});
                    if (args == rhi::handles::INVALID_RESOURCE || set == rhi::handles::INVALID_DESCRIPTOR_SET) {
                        device_->DestroyBuffer(list);
                        if (args != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(args);
                        return false;
                    }
                    draws.push_back({list, args});
                    sets.push_back(set);
                }
                for (u32 b = 1; b < drawCount; ++b) {
                    const size_t offset = size_t(b) * shadow_max_clusters_;
                    const u32 count = static_cast<u32>(std::min(rawMeshlets - offset, size_t(shadow_max_clusters_)));
                    auto& draw = draws[b - 1];
                    draw.draw_command_count = frame.shadow_draw_command_count[cascade_index];
                    const auto commands = world_shadow::BucketCasters(
                        std::span(visibleClusters).subspan(2 * offset, 2 * count), headers, shadow_draw_buckets_enabled_);
                    void* list = device_->MapBuffer(draw.visible_cluster_list_buffer, 0, u64(count) * 2 * sizeof(u32));
                    if (!list) return false;
                    memcpy(list, visibleClusters.data() + 2 * offset, u64(count) * 2 * sizeof(u32));
                    device_->UnmapBuffer(draw.visible_cluster_list_buffer);
                    auto* args = static_cast<u32*>(device_->MapBuffer(draw.indirect_args_buffer, 0, sizeof(commands)));
                    if (!args) return false;
                    std::memcpy(args, commands.data(), sizeof(commands));
                    device_->UnmapBuffer(draw.indirect_args_buffer);
                }
            }

            // TEMP DIAGNOSTIC
            static u32 cullDiag = 0;
            if (cullDiag < 6) {
                PRIMAL_LOG_STREAM(Info, "Render") << "[CullDiag] cascade=" << cascade_index << " instances=" << instances.size()
                          << " visibleClusters=" << totalMeshlets << " raw=" << rawMeshlets
                          << " issued=" << (batched ? rawMeshlets : totalMeshlets)
                          << " batches=" << drawCount << " tail=" << tailId << std::endl;
                cullDiag++;
            }

            // Write visible clusters to GPU buffer
            void* clusterMapped = device_->MapBuffer(frame.visible_clusters_buffer[cascade_index],
                                                      0, totalMeshlets * 2 * sizeof(u32));
            if (!clusterMapped && totalMeshlets) return false;
            if (clusterMapped) {
                if (totalMeshlets) memcpy(clusterMapped, visibleClusters.data(), totalMeshlets * 2 * sizeof(u32));
                device_->UnmapBuffer(frame.visible_clusters_buffer[cascade_index]);
            }
        }
    }

    // Set indirect draw args
    {
        void* args = device_->MapBuffer(frame.indirect_draw_buffer[cascade_index], 0, sizeof(primary));
        if (!args) return false;
        std::memcpy(args, primary.data(), sizeof(primary));
        device_->UnmapBuffer(frame.indirect_draw_buffer[cascade_index]);
    }

    frame.active_draws[cascade_index] = drawCount;
    if (batched) {
        cmd_buffer->MemoryBarrier(rhi::PipelineStage::Host,
                                  rhi::PipelineStage::VertexShader | rhi::PipelineStage::DrawIndirect,
                                  rhi::AccessFlag::HostWrite,
                                  rhi::AccessFlag::ShaderRead | rhi::AccessFlag::IndirectCommandRead);
    }
    if (batched && lumencompare::enabled && lumencompare::Selected("Shadow.Order")) {
        cmd_buffer->MemoryBarrier(rhi::PipelineStage::Host, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlag::HostWrite, rhi::AccessFlag::TransferRead);
        for (u32 b = 0; b < drawCount; ++b) {
            const size_t offset = size_t(b) * shadow_max_clusters_;
            const u32 count = static_cast<u32>(std::min(rawMeshlets - offset, size_t(shadow_max_clusters_)));
            const auto suffix = "-b" + std::to_string(b);
            const auto prefix = "c" + std::to_string(cascade_index) + suffix;
            const auto list = b ? frame.additional_draws[cascade_index][b - 1].visible_cluster_list_buffer
                                : frame.visible_clusters_buffer[cascade_index];
            const auto args = b ? frame.additional_draws[cascade_index][b - 1].indirect_args_buffer
                                : frame.indirect_draw_buffer[cascade_index];
            lumencompare::BufferSlice(device_, cmd_buffer, "Shadow.Order", prefix + "-draw", args, 0, sizeof(primary));
            if (count) lumencompare::BufferSlice(device_, cmd_buffer, "Shadow.Order", prefix + "-ids",
                                                 list, 0, u64(count) * 2 * sizeof(u32));
        }
    }

    return true;
}

bool GPUDrivenDrawPipeline::ExecuteShadowRaster(rhi::RHICommandBuffer* cmd_buffer,
                                                  const math::m4x4& light_view_projection,
                                                  u32 cascade_index,
                                                  u32 buffer_index) {
    if (!shadow_initialized_ || !cmd_buffer) return false;
    if (cascade_index >= ShadowFrameResources::kShadowCascades) return false;
    // R33 因果对分门（诊断用）：PRIMAL_SHADOW_RENDER_OFF=1 跳过阴影 GPU 渲染
    // 录制（资源照建、cull 照跑）——定位"R31 起阴影 GPU 路径每帧插入后
    // UAV compute 写全灭（SPGI/DDGI/blit 输出归零）"的因果性。对分预期：
    // 关掉后 global_sdf/spgi_output/ddgi_irradiance 复活即坐实 barrier/
    // 状态机污染面，下一步再缩到具体 barrier。
    {
        static const bool s_renderOff = [] {
            const char* v = std::getenv("PRIMAL_SHADOW_RENDER_OFF");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (s_renderOff) return false;
    }

    // TEMP DIAGNOSTIC
    static u32 rasterDiag = 0;
    if (rasterDiag < 4) {
        PRIMAL_LOG_STREAM(Info, "Render") << "[RasterDiag] cascade=" << cascade_index
                  << " pipeline=" << shadow_depth_pipeline_
                  << " layout=" << shadow_depth_layout_ << std::endl;
        rasterDiag++;
    }

    u32 bi = buffer_index % 3;
    auto& frame = shadow_frames_[bi];
    auto& ds = frame.shadow_depth_descriptor_set[cascade_index];
    auto& depthRT = frame.shadow_depth_rt[cascade_index];

    // Validate critical geometry buffers before proceeding.
    // T4.6.5 part 24.1 (B4 fix): post-empty-scene-guard, INVALID buffers here
    // means the cascade from ExecuteShadowCulling's empty-scene early-return —
    // not a real error. Silently skip; logging every frame floods production
    // output. Real "geometry not ready" bugs surface via Stage3's explicit
    // INVALID-buffer guard which still logs.
    if (global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_vertices_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_triangles_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_vertex_buffer_ == rhi::handles::INVALID_RESOURCE) {
        return false;
    }

    // Upload ShadowDepthUniforms
    struct ShadowDepthCB {
        float light_view_projection[16];
        u32 visible_cluster_count;
        u32 padding[3];
    } depthCB;

    // Copy m4x4 to float[16] (column-major)
    memcpy(depthCB.light_view_projection, &light_view_projection, sizeof(float) * 16);
    depthCB.visible_cluster_count = shadow_max_clusters_; // Will be clamped by indirect draw
    depthCB.padding[0] = HasWorldSurfaceMaterials() ? static_cast<u32>(world_surface_bytes_ / sizeof(u32)) : 0u;
    depthCB.padding[1] = depthCB.padding[2] = 0;

    void* mapped = device_->MapBuffer(frame.shadow_depth_cb[cascade_index]);
    if (!mapped) return false;
    {
        memcpy(mapped, &depthCB, sizeof(ShadowDepthCB));
        device_->UnmapBuffer(frame.shadow_depth_cb[cascade_index]);
    }

    // Update descriptor set (8 bindings)
    const u32 bindingCount=HasWorldMaskedMaterials() ? 10u : 8u;
    const auto pipeline = GetShadowDepthPipeline();
    if (pipeline == rhi::handles::INVALID_PIPELINE) return false;
    rhi::DescriptorBufferInfo bufInfos[10];
    rhi::WriteDescriptorSet writes[10];
    for (u32 i = 0; i < bindingCount; ++i) {
        writes[i] = {};  // Zero-initialize to avoid uninitialized fields
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[i].bufferInfo = &bufInfos[i];
    }
    writes[0].descriptorType = rhi::DescriptorType::UniformBuffer;

    bufInfos[0] = { frame.shadow_depth_cb[cascade_index], 0, sizeof(ShadowDepthCB) };
    bufInfos[1] = { frame.visible_clusters_buffer[cascade_index], 0, ~0ULL };
    bufInfos[3] = { global_instance_data_buffer_, 0, ~0ULL };
    bufInfos[4] = { global_meshlet_buffer_, 0, ~0ULL };
    bufInfos[5] = { global_meshlet_vertices_buffer_, 0, ~0ULL };
    bufInfos[6] = { global_meshlet_triangles_buffer_, 0, ~0ULL };
    bufInfos[7] = { global_vertex_buffer_, 0, ~0ULL };

    bufInfos[8] = {global_element_buffer_,0,~0ULL};
    bufInfos[9] = {global_material_data_buffer_,0,~0ULL};
    std::move(writes + 3, writes + bindingCount, writes + 2);
    device_->UpdateDescriptorSets(bindingCount - 1,writes);

    // Begin depth-only render pass
    rhi::RenderPassDesc rpDesc{};
    rpDesc.depthAttachment.texture = depthRT;
    rpDesc.depthAttachment.format = rhi::DataFormat::D32_Float;
    rpDesc.depthAttachment.loadOp = rhi::LoadAction::Clear;
    rpDesc.depthAttachment.storeOp = rhi::StoreAction::Store;
    rpDesc.depthAttachment.clearValue.depth = 1.0f;

    cmd_buffer->BeginRenderPass(rpDesc);
    cmd_buffer->SetViewport({{0, 0}, {2048.0f, 2048.0f}, 0, 1});
    cmd_buffer->SetScissor({{0, 0}, {2048, 2048}});

    cmd_buffer->BindGraphicsPipeline(pipeline);
    rhi::DescriptorSetHandle dsHandle = ds;
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, shadow_depth_layout_, 0, 1, &dsHandle, 0, nullptr);

    // DrawIndirect using the indirect args from culling pass
    for (u32 b = 0; b < frame.shadow_draw_command_count[cascade_index]; ++b)
        cmd_buffer->DrawIndirect(frame.indirect_draw_buffer[cascade_index], 16u * b, 1);
    const size_t extra = frame.active_draws[cascade_index] ? frame.active_draws[cascade_index] - 1 : 0;
    DrawAdditionalClusters(device_, cmd_buffer, {frame.additional_draws[cascade_index].data(), extra},
                           shadow_depth_layout_, {frame.additional_sets[cascade_index].data(), extra},
                           {writes, bindingCount - 1}, bufInfos[1]);

    cmd_buffer->EndRenderPass();

    return true;
}

bool GPUDrivenDrawPipeline::ExecuteShadowMomentsRaster(rhi::RHICommandBuffer* cmd_buffer,
                                                        const math::m4x4& light_view_projection,
                                                        u32 cascade_index,
                                                        u32 buffer_index) {
    if (!shadow_initialized_ || !cmd_buffer) return false;
    if (cascade_index >= ShadowFrameResources::kShadowCascades) return false;
    if (shadow_moments_pipeline_ == rhi::handles::INVALID_PIPELINE) return false;
    if (IsBatchingEnabled() && HasWorldMaskedMaterials()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Shadow] Batched VSM has no masked fragment stage";
        return false;
    }

    u32 bi = buffer_index % 3;
    auto& frame = shadow_frames_[bi];
    auto& ds = frame.shadow_depth_descriptor_set[cascade_index];
    auto& depthRT = frame.shadow_depth_rt[cascade_index];
    auto& momentsRT = frame.shadow_moments[cascade_index];

    // Same geometry-readiness guard as ExecuteShadowRaster (B4 fix).
    if (global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_vertices_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_triangles_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_vertex_buffer_ == rhi::handles::INVALID_RESOURCE) {
        return false;
    }

    // Upload ShadowDepthUniforms — identical layout to the depth-only path;
    // the moments pipeline reuses the same vertex shader and descriptor set.
    struct ShadowDepthCB {
        float light_view_projection[16];
        u32 visible_cluster_count;
        u32 padding[3];
    } depthCB;

    memcpy(depthCB.light_view_projection, &light_view_projection, sizeof(float) * 16);
    depthCB.visible_cluster_count = shadow_max_clusters_;
    depthCB.padding[0] = depthCB.padding[1] = depthCB.padding[2] = 0;

    void* mapped = device_->MapBuffer(frame.shadow_depth_cb[cascade_index]);
    if (!mapped) return false;
    memcpy(mapped, &depthCB, sizeof(ShadowDepthCB));
    device_->UnmapBuffer(frame.shadow_depth_cb[cascade_index]);

    rhi::DescriptorBufferInfo bufInfos[8];
    rhi::WriteDescriptorSet writes[8];
    for (int i = 0; i < 8; ++i) {
        writes[i] = {};
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[i].bufferInfo = &bufInfos[i];
    }
    writes[0].descriptorType = rhi::DescriptorType::UniformBuffer;

    bufInfos[0] = { frame.shadow_depth_cb[cascade_index], 0, sizeof(ShadowDepthCB) };
    bufInfos[1] = { frame.visible_clusters_buffer[cascade_index], 0, ~0ULL };
    bufInfos[3] = { global_instance_data_buffer_, 0, ~0ULL };
    bufInfos[4] = { global_meshlet_buffer_, 0, ~0ULL };
    bufInfos[5] = { global_meshlet_vertices_buffer_, 0, ~0ULL };
    bufInfos[6] = { global_meshlet_triangles_buffer_, 0, ~0ULL };
    bufInfos[7] = { global_vertex_buffer_, 0, ~0ULL };

    std::move(writes + 3, writes + 8, writes + 2);
    device_->UpdateDescriptorSets(7, writes);

    // Color = moments (cleared to (1,1) = fully lit), depth = shared D32 for
    // correct self-occlusion during raster.
    rhi::RenderPassDesc rpDesc{};
    rpDesc.colorAttachments.resize(1);
    rpDesc.colorAttachments[0].texture = momentsRT;
    rpDesc.colorAttachments[0].format = rhi::DataFormat::RG32_Float;
    rpDesc.colorAttachments[0].loadOp = rhi::LoadAction::Clear;
    rpDesc.colorAttachments[0].storeOp = rhi::StoreAction::Store;
    rpDesc.colorAttachments[0].clearValue = rhi::ClearValue{math::v4{1.0f, 1.0f, 1.0f, 1.0f}};

    rpDesc.depthAttachment.texture = depthRT;
    rpDesc.depthAttachment.format = rhi::DataFormat::D32_Float;
    rpDesc.depthAttachment.loadOp = rhi::LoadAction::Clear;
    rpDesc.depthAttachment.storeOp = rhi::StoreAction::DontCare;
    rpDesc.depthAttachment.clearValue.depth = 1.0f;

    cmd_buffer->BeginRenderPass(rpDesc);
    cmd_buffer->SetViewport({{0, 0}, {2048.0f, 2048.0f}, 0, 1});
    cmd_buffer->SetScissor({{0, 0}, {2048, 2048}});

    cmd_buffer->BindGraphicsPipeline(shadow_moments_pipeline_);
    rhi::DescriptorSetHandle dsHandle = ds;
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, shadow_depth_layout_, 0, 1, &dsHandle, 0, nullptr);

    for (u32 b = 0; b < frame.shadow_draw_command_count[cascade_index]; ++b)
        cmd_buffer->DrawIndirect(frame.indirect_draw_buffer[cascade_index], 16u * b, 1);
    const size_t extra = frame.active_draws[cascade_index] ? frame.active_draws[cascade_index] - 1 : 0;
    DrawAdditionalClusters(device_, cmd_buffer, {frame.additional_draws[cascade_index].data(), extra},
                           shadow_depth_layout_, {frame.additional_sets[cascade_index].data(), extra},
                           writes, bufInfos[1]);

    cmd_buffer->EndRenderPass();

    return true;
}

// R37：RG 命令缓冲内 UAV 探针读回（frame+1 的 dump 面调用——READBACK
// 在 blit cmd 内 CopyTextureToBuffer 落盘，此时帧 fence 早已完成）。
bool GPUDrivenDrawPipeline::ReadRGUavProbe(float* outFloats, u32 count) const {
    if (!rgProbeCopied_ || rgProbeReadback_ == rhi::handles::INVALID_RESOURCE || !device_)
        return false;
    if (const float* p = static_cast<const float*>(
            device_->MapBuffer(rgProbeReadback_, 0, u64(count) * sizeof(float)))) {
        for (u32 i = 0; i < count; ++i) outFloats[i] = p[i];
        device_->UnmapBuffer(rgProbeReadback_);
        return true;
    }
    return false;
}

bool GPUDrivenDrawPipeline::ExecuteShadowDepthBlit(rhi::RHICommandBuffer* cmd_buffer,
                                                     u32 cascade_index,
                                                     u32 buffer_index) {
    if (!shadow_initialized_ || !cmd_buffer) return false;
    if (cascade_index >= ShadowFrameResources::kShadowCascades) return false;
    // R33 因果对分门（诊断用，同 ExecuteShadowRaster 的 PRIMAL_SHADOW_RENDER_OFF）。
    {
        static const bool s_renderOff = [] {
            const char* v = std::getenv("PRIMAL_SHADOW_RENDER_OFF");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        if (s_renderOff) return false;
    }

    // T4.6.5 part 24.9 (B7 fix): mirror ExecuteShadowRaster's empty-scene
    // guard. In empty scene, ExecuteShadowRaster early-returns leaving
    // shadow_depth_rt_X in UNDEFINED layout; without this guard, the blit
    // shader reads UNDEFINED depth + writes UNDEFINED shadow_map_X via
    // StorageImage, triggering VUID-vkCmdDraw-None-09600 (2 depth + 1 color
    // layout UNDEFINED errors per frame).
    if (global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE) {
        return false;
    }

    u32 bi = buffer_index % 3;
    auto& frame = shadow_frames_[bi];
    auto& ds = frame.shadow_blit_descriptor_set[cascade_index];
    auto& depthRT = frame.shadow_depth_rt[cascade_index];
    auto& shadowMap = frame.shadow_map[cascade_index];

    // Upload resolution
    struct { u32 x, y; } resolution = {2048, 2048};
    void* mapped = device_->MapBuffer(frame.blit_resolution_cb[cascade_index]);
    if (!mapped) return false;
    {
        memcpy(mapped, &resolution, 8);
        device_->UnmapBuffer(frame.blit_resolution_cb[cascade_index]);
    }
    // R45：blit 分辨率 CB CPU 侧直读回验（一次性）。R44 判读：GPU copy
    // 通道的 readback 不可信（UPLOAD 源 COPY_SOURCE 转换疑被毒化闸门丢弃，
    // 读到回收堆垃圾 (1023,2047,0,0)）；持久映射绕开 GPU——memcpy 后直读，
    // CPU 写入是否落位在此一行。CBV 侧的 BufferLocation（GetGpuAddress）
    // 审计在 D3D12Device 的 CBV 创建点统一打点（[D3D12_CBV] 行）。
    {
        static const bool s_cbAudit = [] {
            const char* v = std::getenv("PRIMAL_D3D12_BLACK_STAGE_DUMP");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        static bool s_cbAuditDone = false;
        if (s_cbAudit && !s_cbAuditDone && mapped) {
            s_cbAuditDone = true;
            const u32 u0 = static_cast<const u32*>(mapped)[0];
            const u32 u1 = static_cast<const u32*>(mapped)[1];
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[D3D12_BLIT_CB] post-map readback=(" << u0 << "," << u1
                << ") expected=(2048,2048) size=16 heap=UPLOAD "
                   "(CPU persistent map, no GPU copy)" << std::endl;
        }
    }

    // T4.6.5 part 28 (B7+HZB layout fix): insert layout transitions before the
    // blit dispatch. ExecuteShadowRaster's render pass left depthRT in
    // DEPTH_STENCIL_ATTACHMENT_OPTIMAL; the blit shader samples it as
    // SHADER_READ_ONLY (per DescriptorImageInfo::ShaderResource → validation
    // expects SHADER_READ_ONLY_OPTIMAL). shadowMap has no prior write — its
    // actual layout is UNDEFINED, so use Unknown (maps to UNDEFINED) for the
    // beforeState. Without these barriers, dispatch triggers
    // VUID-vkCmdDraw-None-09600 (2 errors per cascade per frame).
    {
        rhi::ResourceBarrier barriers[2];
        barriers[0].resource = depthRT;
        barriers[0].beforeState = rhi::ResourceState::DepthStencil;
        barriers[0].afterState = rhi::ResourceState::ShaderResource;
        barriers[1].resource = shadowMap;
        barriers[1].beforeState = rhi::ResourceState::Unknown;
        barriers[1].afterState = rhi::ResourceState::UnorderedAccess;
        cmd_buffer->InsertBarrier(barriers, 2);
    }

    // Update descriptor set (3 bindings)
    rhi::DescriptorImageInfo srcInfo{ rhi::handles::INVALID_SAMPLER, depthRT, rhi::ResourceState::ShaderResource };
    rhi::DescriptorImageInfo dstInfo{ rhi::handles::INVALID_SAMPLER, shadowMap, rhi::ResourceState::UnorderedAccess };
    rhi::DescriptorBufferInfo resInfo{ frame.blit_resolution_cb[cascade_index], 0, 8 };

    bool isDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                   device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    rhi::DescriptorType srcType = isDawn ? rhi::DescriptorType::SampledDepthImage
                                         : rhi::DescriptorType::SampledImage;

    rhi::WriteDescriptorSet writes[3];
    writes[0] = { ds, 0, 0, 1, srcType, &srcInfo, nullptr };
    writes[1] = { ds, 1, 0, 1, rhi::DescriptorType::StorageImage, &dstInfo, nullptr };
    writes[2] = { ds, 2, 0, 1, rhi::DescriptorType::UniformBuffer, nullptr, &resInfo };

    device_->UpdateDescriptorSets(3, writes);

    // Dispatch
    u32 groups = (2048 + 7) / 8;
    cmd_buffer->BindComputePipeline(shadow_blit_pipeline_);
    rhi::DescriptorSetHandle dsHandle = ds;
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_blit_layout_, 0, 1, &dsHandle, 0, nullptr);
    // R32 blit 审计（一次性）：shadow_map（R32）内容全零的上游判别——
    // depth raster 有录制（RasterDiag pipeline=22）而 blit 目标零，此行
    // 确认 blit dispatch 录制与管线/描述符有效性。
    {
        static const bool s_blitAudit = [] {
            const char* v = std::getenv("PRIMAL_D3D12_BLACK_STAGE_DUMP");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        static bool s_blitAuditDone = false;
        if (s_blitAudit && !s_blitAuditDone) {
            s_blitAuditDone = true;
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[D3D12_BLIT_AUDIT] pipeline_valid="
                << (shadow_blit_pipeline_ != rhi::handles::INVALID_PIPELINE)
                << " ds_valid=" << (ds != rhi::handles::INVALID_RESOURCE)
                << " groups=" << groups << "x" << groups
                << " depthRT=" << depthRT << " shadowMap=" << shadowMap << std::endl;
        }
    }
    cmd_buffer->Dispatch(groups, groups, 1);

    // R37：RG 命令缓冲内 UAV 写探针（一次性，PRIMAL_D3D12_BLACK_STAGE_DUMP
    // 门控）。R35b 已证独立命令缓冲内探针 imageStore 精确落地（双组），
    // 而业务管线（blit/SPGI/voxelization）在同引擎上"录制有效→写零"且
    // frame 50 起从未活——最后一个未检验差异 = **dispatch 所在命令缓冲**。
    // 本探针用与 R35b 相同的最小资源（自建 64×64 RGBA16F + 单 binding
    // StorageImage），但 dispatch 录入 **本 blit 的 RG 命令缓冲**，同 cmd
    // CopyTextureToBuffer 到 READBACK——frame+1 的 dump 面读出：
    //   非零 → RG cmd 内 UAV 写活（业务死因在各管线自身绑定/输入）
    //   零   → RG 提交路径的 compute/描述符状态问题（收敛方向明确）
    {
        static const bool s_rgProbeEnabled = [] {
            const char* v = std::getenv("PRIMAL_D3D12_BLACK_STAGE_DUMP");
            return v && v[0] == '1' && v[1] == '\0';
        }();
        static bool s_rgProbeDone = false;
        if (s_rgProbeEnabled && !s_rgProbeDone) {
            s_rgProbeDone = true;
            struct RgProbeRes {
                rhi::ResourceHandle tex = rhi::handles::INVALID_RESOURCE;
                rhi::ResourceHandle readback = rhi::handles::INVALID_RESOURCE;
                rhi::ResourceHandle set = rhi::handles::INVALID_RESOURCE;
                rhi::PipelineHandle pipe = rhi::handles::INVALID_PIPELINE;
                rhi::PipelineLayoutHandle layout = rhi::handles::INVALID_PIPELINE_LAYOUT;
                rhi::DescriptorSetLayoutHandle setLayout = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
                bool ready = false;
                bool copied = false;
            };
            static RgProbeRes rg;
            if (!rg.ready) {
                rhi::TextureDesc td{};
                td.size = {64, 64, 1};
                td.format = rhi::DataFormat::RGBA16_Float;
                td.type = rhi::TextureType::Texture2D;
                td.usage = rhi::TextureUsage::UnorderedAccess |
                           rhi::TextureUsage::CopySource | rhi::TextureUsage::CopyDest;
                td.memoryUsage = rhi::GPUMemoryUsage::Static;
                td.name = "R37_RG_UAV_PROBE";
                rg.tex = device_->CreateTexture(td);
                rg_probe_tex_ = rg.tex;  // R43：dump 面独立读回本体
                rhi::BufferDesc rb{};
                rb.size = 64ull * 64ull * 8ull;
                rb.bindFlags = static_cast<u32>(rhi::BufferUsageFlags::TransferDst);
                rb.memoryUsage = rhi::GPUMemoryUsage::Readback;
                rg.readback = device_->CreateBuffer(rb);
                // R42：layout 对齐 R41 双源 UavProbe.comp（b0 UAV + b1/b2
                // SampledImage）——旧单 binding 布局对 R41 shader 产出缺
                // t1/t2 的根签名，PSO E_INVALIDARG（R41b 实证
                // "SRV BaseShaderRegister=1 not fully bound"）→ 探针静默
                // 死亡。b1/b2 均绑本 blit 的 depthRT（D32）：shader 输出
                // R=1+d*0.25 / B=0.25+d*0.5——D32 SRV 读活则非纯常数，
                // 读死则 (1, 0.5, 0.25)——正是 blit 读侧死因的判别面。
                rhi::DescriptorSetLayoutBinding pb[3]{};
                pb[0].binding = 0;
                pb[0].descriptorCount = 1;
                pb[0].descriptorType = rhi::DescriptorType::StorageImage;
                pb[0].stageFlags = rhi::ShaderStage::Compute;
                pb[1].binding = 1;
                pb[1].descriptorCount = 1;
                pb[1].descriptorType = rhi::DescriptorType::SampledImage;
                pb[1].stageFlags = rhi::ShaderStage::Compute;
                pb[2].binding = 2;
                pb[2].descriptorCount = 1;
                pb[2].descriptorType = rhi::DescriptorType::SampledImage;
                pb[2].stageFlags = rhi::ShaderStage::Compute;
                rhi::DescriptorSetLayoutDesc pld{3, pb};
                rg.setLayout = device_->CreateDescriptorSetLayout(pld);
                rhi::PipelineLayoutDesc ppld{1, &rg.setLayout};
                rg.layout = device_->CreatePipelineLayout(ppld);
                rg.set = device_->CreateDescriptorSet({rg.setLayout});
                const std::string probePath = utils::ShaderRegistry::ResolveShaderPath(
                    rhi::RHIPlatform::D3D12,
                    "Engine/Graphics/Vulkan/shaders/Debug/UavProbe.comp.spv");
                std::ifstream pf(probePath, std::ios::binary | std::ios::ate);
                if (pf.is_open()) {
                    const std::streamsize psz = pf.tellg();
                    pf.seekg(0, std::ios::beg);
                    std::vector<u8> pcode(static_cast<size_t>(psz));
                    if (pf.read(reinterpret_cast<char*>(pcode.data()), psz)) {
                        auto psh = device_->CreateShader(pcode.data(), pcode.size(),
                                                          rhi::ShaderStage::Compute, "main");
                        rhi::ComputePipelineDesc ppd{};
                        ppd.layout = rg.layout;
                        ppd.computeShader = psh;
                        ppd.threadGroupSize = {8, 8, 1};
                        rg.pipe = device_->CreateComputePipeline(ppd);
                        device_->DestroyShader(psh);
                    }
                }
                rg.ready = (rg.tex != rhi::handles::INVALID_RESOURCE &&
                            rg.readback != rhi::handles::INVALID_RESOURCE &&
                            rg.set != rhi::handles::INVALID_RESOURCE &&
                            rg.pipe != rhi::handles::INVALID_PIPELINE);
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[D3D12_UAV_PROBE_RG] resources ready=" << rg.ready
                    << " tex=" << rg.tex << " readback=" << rg.readback
                    << " pipe=" << rg.pipe << std::endl;
            }
            if (rg.ready) {
                rhi::DescriptorImageInfo pImg{rhi::handles::INVALID_SAMPLER, rg.tex,
                                              rhi::ResourceState::UnorderedAccess};
                // R42：b1/b2 绑当前 blit 的 depthRT（D32 SRV 读判别面，见
                // 上方 layout 注）——blit 的 barrier 已把 depthRT 转到
                // ShaderResource，本 dispatch 同 cmd 直接采样合法。
                rhi::DescriptorImageInfo pSrc{rhi::handles::INVALID_SAMPLER, depthRT,
                                              rhi::ResourceState::ShaderResource};
                rhi::DescriptorImageInfo pDep{rhi::handles::INVALID_SAMPLER, depthRT,
                                              rhi::ResourceState::ShaderResource};
                rhi::WriteDescriptorSet pw[3]{};
                pw[0].dstSet = rg.set;
                pw[0].dstBinding = 0;
                pw[0].descriptorCount = 1;
                pw[0].descriptorType = rhi::DescriptorType::StorageImage;
                pw[0].imageInfo = &pImg;
                pw[1].dstSet = rg.set;
                pw[1].dstBinding = 1;
                pw[1].descriptorCount = 1;
                pw[1].descriptorType = rhi::DescriptorType::SampledImage;
                pw[1].imageInfo = &pSrc;
                pw[2].dstSet = rg.set;
                pw[2].dstBinding = 2;
                pw[2].descriptorCount = 1;
                pw[2].descriptorType = rhi::DescriptorType::SampledImage;
                pw[2].imageInfo = &pDep;
                device_->UpdateDescriptorSets(3, pw);

                rhi::ResourceBarrier toUav{};
                toUav.resource = rg.tex;
                toUav.beforeState = rhi::ResourceState::Unknown;
                toUav.afterState = rhi::ResourceState::UnorderedAccess;
                toUav.subresource = 0xFFFFFFFF;
                toUav.queueFamily = 0xFFFFFFFF;
                cmd_buffer->InsertBarrier(&toUav, 1);
                cmd_buffer->BindComputePipeline(rg.pipe);
                rhi::DescriptorSetHandle rgSet = rg.set;
                cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute,
                                               rg.layout, 0, 1, &rgSet, 0, nullptr);
                cmd_buffer->Dispatch(8, 8, 1);
                // UA→CopySource（供本 cmd 内 CopyTextureToBuffer 读取）
                rhi::ResourceBarrier toCopy{};
                toCopy.resource = rg.tex;
                toCopy.beforeState = rhi::ResourceState::UnorderedAccess;
                toCopy.afterState = rhi::ResourceState::CopySource;
                toCopy.subresource = 0xFFFFFFFF;
                toCopy.queueFamily = 0xFFFFFFFF;
                cmd_buffer->InsertBarrier(&toCopy, 1);
                rhi::BufferTextureCopyRegion pr{};
                pr.imageSubresource = {0, 0, 1};
                pr.imageExtent = {64, 64, 1};
                cmd_buffer->CopyTextureToBuffer(rg.tex, rg.readback, &pr, 1);
                rg.copied = true;
                rgProbeReadback_ = rg.readback;
                rgProbeCopied_ = true;
                PRIMAL_LOG_STREAM(Error, "Render")
                    << "[D3D12_UAV_PROBE_RG] dispatch+copy recorded (readback "
                       "read at dump time)" << std::endl;
            }
        }
    }

    return true;
}

// =====================================================================================
// Planar reflection (Mirror)
// =====================================================================================

template<class Visit>
void GPUDrivenDrawPipeline::VisitViewClusters(const RenderSceneSnapshot& scene_snapshot,
                                              const math::m4x4& view_proj, u32 owning_instance_id,
                                              bool owner_only, u32 resolution, const math::v3* camera,
                                              f32 projY, Visit visit) const {
    const auto& instances = scene_snapshot.GetInstanceData();
    if (cpu_meshlet_cache_.empty() || (owner_only && owning_instance_id >= instances.size())) return;
    // Both orthographic card projections and reflected cameras use world-space spheres.
    math::v4 frustumPlanes[6];
    ExtractFrustumPlanes(view_proj, frustumPlanes);

    auto sphereVsFrustum = [&](const math::v3& center, float radius) -> bool {
        for (int i = 0; i < 6; ++i) {
            float dist = frustumPlanes[i].x*center.x + frustumPlanes[i].y*center.y +
                         frustumPlanes[i].z*center.z + frustumPlanes[i].w;
            if (dist < -radius) return false;
        }
        return true;
    };

    const auto* meshlets = cpu_meshlet_cache_.data();
    const f32 wupt = camera ? 0.f : rhi::ExtractOrthoWorldUnitsPerTexel(view_proj, resolution);
    const auto* opt = std::getenv(camera ? "PRIMAL_REFLECTION_DAG" : "PRIMAL_CARD_CAPTURE_DAG");
    if (!opt) opt = std::getenv("PRIMAL_DAG_TRAVERSAL");
    const bool useDag = (!opt || *opt != '0') && resolution && (camera ? projY > 0 : wupt > 0);
    utl::vector<u32> stack;
    const u32 end = owner_only ? owning_instance_id + 1 : static_cast<u32>(instances.size());
    for (u32 instIdx = owner_only ? owning_instance_id : 0; instIdx < end; ++instIdx) {
        const auto& inst = instances[instIdx];
        if (!sphereVsFrustum(inst.bounds_center, inst.bounds_radius)) continue;
        const float instScale = BoundingSphereScale(inst.world_matrix);
        auto emit = [&](u32 meshletId, u32 reference) {
            if (meshletId >= cpu_meshlet_cache_.size()) return;
            const auto& meshlet = meshlets[meshletId];
            math::v3 localCenter{meshlet.center[0], meshlet.center[1], meshlet.center[2]};
            math::v4 worldCenter4 = inst.world_matrix *
                math::v4{localCenter.x, localCenter.y, localCenter.z, 1.0f};
            if (!sphereVsFrustum(math::v3{worldCenter4.x, worldCenter4.y, worldCenter4.z},
                                 meshlet.radius * instScale)) return;
            visit(meshletId, instIdx, inst.material_id, meshlet.triangle_count, reference);
        };
        if ((useDag || dag_streaming_active_) && IsDagInstance(instIdx)) {
            VisitDagCut(inst, instIdx, frustumPlanes, wupt, camera ? 1.f / resolution : 1.f, camera, projY,
                        stack, [&](u32 id) { emit(id, id); });
        } else {
            for (u32 c = 0; c < inst.cluster_count; ++c)
                emit(instance_meshlet_bases_[instIdx] + c, inst.cluster_start + c);
        }
    }
}

namespace {
struct ReflectionParamsCB {
    math::m4x4 reflected_view_projection;
    math::v4 light_dir, light_color, ambient, clip_plane;
};
static_assert(sizeof(ReflectionParamsCB) == 128);
}

bool GPUDrivenDrawPipeline::InitializeReflectionResources(u32 max_clusters) {
    if (reflection_initialized_) return true;
    if (!device_ || !max_clusters) return false;
    reflection_max_clusters_ = max_clusters;

    // Vulkan SPIR-V carries stage suffixes (Nanite/MirrorReflection.vert.spv);
    // Metal source is a single EngineTest/shaders/MirrorReflection.metal.
    // R28：D3D12 镜像同 GLSL 链（build_d3d12_shaders.py Nanite/MirrorReflection
    // 两件，出 .vert/.frag 自然名）——此前 D3D12 落 Metal 名分支（裸
    // "MirrorReflection"+入口中缀命名），镜像树无该产物 → 平面反射链死
    // （Vulkan 参照静默成功=活路径，planar reflection 属 parity 面）。
    const bool isVulkanChain = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    auto vsCode = LoadShaderBytecode(isVulkanChain ? "MirrorReflection.vert" : "MirrorReflection",
                                     "main", device_);
    auto fsCode = LoadShaderBytecode(isVulkanChain ? "MirrorReflection.frag" : "MirrorReflection",
                                     "main", device_);
    if (vsCode.empty() || fsCode.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Mirror] Failed to load MirrorReflection shaders" << std::endl;
        return false;
    }
    const auto fail = [&] {
        ShutdownReflectionResources();
        return false;
    };
    reflection_vs_ = device_->CreateShader(vsCode.data(), vsCode.size(), rhi::ShaderStage::Vertex,
                                    isVulkanChain ? "main" : "mirror_reflection_vs");
    reflection_fs_ = device_->CreateShader(fsCode.data(), fsCode.size(), rhi::ShaderStage::Pixel,
                                    isVulkanChain ? "main" : "mirror_reflection_fs");
    if (reflection_vs_ == rhi::handles::INVALID_SHADER || reflection_fs_ == rhi::handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Mirror] Failed to create MirrorReflection shader handles" << std::endl;
        return fail();
    }

    // 11 bindings — flat, matches MirrorReflection.vert/.frag:
    //   0 UBO params (VS|PS), 1..8 SSBOs (VS), 9 albedo array (PS), 10 sampler (PS).
    {
        rhi::DescriptorSetLayoutBinding b[11];
        for (int i = 0; i < 11; ++i) {
            b[i].binding = i;
            b[i].descriptorCount = 1;
        }
        b[0].descriptorType = rhi::DescriptorType::UniformBuffer;
        b[0].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel;
        const rhi::ShaderStage vsStage = rhi::ShaderStage::Vertex;
        b[1].descriptorType = rhi::DescriptorType::StorageBuffer;  b[1].stageFlags = vsStage;  // meshlets
        b[1].readonly = true;
        b[2].descriptorType = rhi::DescriptorType::StorageBuffer;  b[2].stageFlags = vsStage;  // meshlet vertex indices
        b[2].readonly = true;
        b[3].descriptorType = rhi::DescriptorType::StorageBuffer;  b[3].stageFlags = vsStage;  // meshlet triangle indices
        b[3].readonly = true;
        b[4].descriptorType = rhi::DescriptorType::StorageBuffer;  b[4].stageFlags = vsStage;  // positions
        b[4].readonly = true;
        b[5].descriptorType = rhi::DescriptorType::StorageBuffer;  b[5].stageFlags = vsStage;  // elements
        b[5].readonly = true;
        b[6].descriptorType = rhi::DescriptorType::StorageBuffer;  b[6].stageFlags = vsStage;  // reflection visible list
        b[6].readonly = true;
        b[7].descriptorType = rhi::DescriptorType::StorageBuffer;  b[7].stageFlags = vsStage;  // instances
        b[7].readonly = true;
        b[8].descriptorType = rhi::DescriptorType::StorageBuffer;  b[8].stageFlags = vsStage;  // material data
        b[8].readonly = true;
        b[9].descriptorType = rhi::DescriptorType::SampledImage;   b[9].stageFlags = rhi::ShaderStage::Pixel;  // albedo array
        b[10].descriptorType = rhi::DescriptorType::Sampler;       b[10].stageFlags = rhi::ShaderStage::Pixel;

        rhi::DescriptorSetLayoutDesc dslDesc{11, b};
        reflection_set_layout_ = device_->CreateDescriptorSetLayout(dslDesc);
        if (reflection_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) return fail();

        rhi::PipelineLayoutDesc plDesc{1, &reflection_set_layout_};
        reflection_layout_ = device_->CreatePipelineLayout(plDesc);
        if (reflection_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) return fail();
    }

    // Graphics pipeline — RGBA16F color + D32. The reflection matrix mirrors
    // winding (det = -1), so cull NOTHING rather than guessing the flipped
    // front-face convention per backend.
    {
        rhi::GraphicsPipelineDesc desc{};
        desc.layout = reflection_layout_;
        desc.vertexShader = reflection_vs_;
        desc.pixelShader = reflection_fs_;
        desc.renderTargetCount = 1;
        desc.renderTargetFormats[0] = rhi::DataFormat::RGBA16_Float;
        desc.depthStencilFormat = rhi::DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = rhi::ComparisonFunc::Less;
        desc.cullMode = rhi::CullMode::None;
        desc.vertexAttributes.clear();
        desc.vertexBindings.clear();
        reflection_pipeline_ = device_->CreateGraphicsPipeline(desc);
        if (reflection_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[Mirror] Failed to create reflection graphics pipeline" << std::endl;
            return fail();
        }
    }

    for (auto& cb : reflection_cb_) {
        rhi::BufferDesc desc{};
        desc.size = sizeof(ReflectionParamsCB);
        desc.type = rhi::BufferType::Constant;
        desc.bindFlags = u32(rhi::BufferUsageFlags::Uniform);
        desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        cb = device_->CreateBuffer(desc);
        if (cb == rhi::handles::INVALID_RESOURCE) return fail();
    }
    reflection_initialized_ = true;
    return true;
}

void GPUDrivenDrawPipeline::ShutdownReflectionResources() {
    if (!device_) return;
    for (u32 f = 0; f < 3; ++f) {
        for (const auto& page : reflection_pages_[f]) {
            if (page.set != rhi::handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(page.set);
            if (page.args != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(page.args);
            if (page.list != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(page.list);
        }
        reflection_pages_[f].clear();
        if (reflection_cb_[f] != rhi::handles::INVALID_RESOURCE) {
            device_->DestroyBuffer(reflection_cb_[f]);
            reflection_cb_[f] = rhi::handles::INVALID_RESOURCE;
        }
    }
    if (reflection_pipeline_ != rhi::handles::INVALID_PIPELINE) {
        device_->DestroyPipeline(reflection_pipeline_);
        reflection_pipeline_ = rhi::handles::INVALID_PIPELINE;
    }
    if (reflection_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) {
        device_->DestroyPipelineLayout(reflection_layout_);
        reflection_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    }
    if (reflection_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        device_->DestroyDescriptorSetLayout(reflection_set_layout_);
        reflection_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    }
    for (auto* shader : {&reflection_vs_, &reflection_fs_}) {
        if (*shader != rhi::handles::INVALID_SHADER) device_->DestroyShader(*shader);
        *shader = rhi::handles::INVALID_SHADER;
    }
    reflection_initialized_ = false;
}

bool GPUDrivenDrawPipeline::ExecuteReflectionPass(rhi::RHICommandBuffer* cmd_buffer,
                                                   const RenderSceneSnapshot& scene_snapshot,
                                                   const math::m4x4& reflected_view_projection,
                                                   const math::v4& light_dir,
                                                   const math::v4& light_color,
                                                   const math::v4& ambient,
                                                   rhi::ResourceHandle color_rt,
                                                   rhi::ResourceHandle depth_rt,
                                                   u32 buffer_index, const math::v4& clip_plane,
                                                   const math::v3& reflected_camera_pos, f32 proj_y) {
    if (!reflection_initialized_ || !cmd_buffer) return false;
    if (color_rt == rhi::handles::INVALID_RESOURCE || depth_rt == rhi::handles::INVALID_RESOURCE) return false;
    u32 width = 0, height = 0;
    if (!device_->GetTextureSize(color_rt, width, height) || !width || !height) return false;

    // Cull against this camera, in global cluster order. The fourth word is
    // unused by the shaders and identifies the reference for GPU readback.
    struct Entry { u32 meshlet, instance, material, cluster; };
    static_assert(sizeof(Entry) == 16);
    std::vector<Entry> visible;
    if (scene_snapshot.GetClusterRefCount()) {
        if (!GetCullingMeshletCount(scene_snapshot) ||
            global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
            global_meshlet_vertices_buffer_ == rhi::handles::INVALID_RESOURCE ||
            global_meshlet_triangles_buffer_ == rhi::handles::INVALID_RESOURCE ||
            global_vertex_buffer_ == rhi::handles::INVALID_RESOURCE ||
            global_element_buffer_ == rhi::handles::INVALID_RESOURCE ||
            global_material_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
            albedo_texture_array_ == rhi::handles::INVALID_RESOURCE ||
            texture_sampler_ == rhi::handles::INVALID_SAMPLER) return false;
        visible.reserve(std::min(scene_snapshot.GetClusterRefCount(), reflection_max_clusters_));
        VisitViewClusters(scene_snapshot, reflected_view_projection, 0, false, height, &reflected_camera_pos, proj_y,
            [&](u32 meshlet, u32 instance, u32 material, u32, u32 reference) {
                visible.push_back({meshlet, instance, material, reference});
            });
    }
    if (!IsBatchingEnabled() && visible.size() > reflection_max_clusters_) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[Mirror] required=" << visible.size()
            << " capacity=" << reflection_max_clusters_ << " first_missing=" << visible[reflection_max_clusters_].cluster;
        return false;
    }

    const u32 bi = buffer_index % 3;
    const ReflectionParamsCB params{reflected_view_projection, light_dir, light_color, ambient, clip_plane};
    void* cb = device_->MapBuffer(reflection_cb_[bi], 0, sizeof(params));
    if (!cb) return false;
    memcpy(cb, &params, sizeof(params));
    device_->UnmapBuffer(reflection_cb_[bi]);

    // Descriptor set (11 bindings)
    rhi::DescriptorBufferInfo bufInfos[9];
    rhi::DescriptorImageInfo imgInfos[2];
    rhi::WriteDescriptorSet writes[11];
    for (int i = 0; i < 11; ++i) {
        writes[i] = {};
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = rhi::DescriptorType::UniformBuffer;
    writes[0].bufferInfo = &bufInfos[0];
    for (int i = 1; i <= 8; ++i) {
        writes[i].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[i].bufferInfo = &bufInfos[i];
    }
    writes[9].descriptorType = rhi::DescriptorType::SampledImage;
    writes[9].imageInfo = &imgInfos[0];
    writes[10].descriptorType = rhi::DescriptorType::Sampler;
    writes[10].imageInfo = &imgInfos[1];

    bufInfos[0] = { reflection_cb_[bi], 0, sizeof(ReflectionParamsCB) };
    bufInfos[1] = { global_meshlet_buffer_, 0, ~0ULL };
    bufInfos[2] = { global_meshlet_vertices_buffer_, 0, ~0ULL };
    bufInfos[3] = { global_meshlet_triangles_buffer_, 0, ~0ULL };
    bufInfos[4] = { global_vertex_buffer_, 0, ~0ULL };
    bufInfos[5] = { global_element_buffer_, 0, ~0ULL };
    bufInfos[6] = { rhi::handles::INVALID_RESOURCE, 0, ~0ULL };
    bufInfos[7] = { global_instance_data_buffer_, 0, ~0ULL };
    bufInfos[8] = { global_material_data_buffer_, 0, ~0ULL };
    imgInfos[0].imageView = albedo_texture_array_;
    imgInfos[0].imageLayout = rhi::ResourceState::ShaderResource;
    imgInfos[1].sampler = texture_sampler_;

    // Each slot retains its high-water page count. Prepare all pages before
    // clearing either attachment, and issue only this frame's active prefix.
    auto& pages = reflection_pages_[bi];
    const bool capture = lumencompare::enabled && lumencompare::Selected("Mirror.Order");
    u32 active = 0;
    size_t offset = 0;
    do {
        if (active == pages.size()) pages.emplace_back();
        auto& page = pages[active];
        rhi::BufferDesc desc{};
        desc.size = u64(reflection_max_clusters_) * sizeof(Entry);
        desc.bindFlags = u32(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferSrc);
        desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        if (page.list == rhi::handles::INVALID_RESOURCE) page.list = device_->CreateBuffer(desc);
        desc.size = 4 * sizeof(u32);
        desc.bindFlags |= u32(rhi::BufferUsageFlags::Indirect);
        if (page.args == rhi::handles::INVALID_RESOURCE) page.args = device_->CreateBuffer(desc);
        if (page.set == rhi::handles::INVALID_DESCRIPTOR_SET)
            page.set = device_->CreateDescriptorSet({reflection_set_layout_});
        if (page.list == rhi::handles::INVALID_RESOURCE || page.args == rhi::handles::INVALID_RESOURCE ||
            page.set == rhi::handles::INVALID_DESCRIPTOR_SET) return false;

        u64 bytes = 0;
        u32 capacity = reflection_max_clusters_;
        if (device_->GetBufferByteSize(page.list, bytes))
            capacity = static_cast<u32>(std::min<u64>(capacity, bytes / sizeof(Entry)));
        else if (IsBatchingEnabled()) return false;
        if (!capacity || (!IsBatchingEnabled() && capacity < visible.size())) return false;
        u32 count = static_cast<u32>(std::min<size_t>(capacity, visible.size() - offset));
        if (count && HasMaterialPages()) {
            // Reflection reads only the albedo array.
            const auto first = visible.begin() + offset;
            const u32 albedoPage = MaterialPages(first->material) & 1u;
            count = static_cast<u32>(std::find_if(first + 1, first + count, [&](const Entry& entry) {
                return (MaterialPages(entry.material) & 1u) != albedoPage;
            }) - first);
            imgInfos[0].imageView = TextureArrays(albedoPage)[0];
        }
        if (count) {
            auto* list = device_->MapBuffer(page.list, 0, count * sizeof(Entry));
            if (!list) return false;
            memcpy(list, visible.data() + offset, count * sizeof(Entry));
            device_->UnmapBuffer(page.list);
            bufInfos[6].buffer = page.list;
            for (auto& write : writes) write.dstSet = page.set;
            device_->UpdateDescriptorSets(11, writes);
        }
        auto* args = static_cast<u32*>(device_->MapBuffer(page.args, 0, 4 * sizeof(u32)));
        if (!args) return false;
        args[0] = kMeshletMaxTriangles * 3;
        args[1] = count;
        args[2] = args[3] = 0;
        device_->UnmapBuffer(page.args);
        if (capture) {
            cmd_buffer->MemoryBarrier(rhi::PipelineStage::Host, rhi::PipelineStage::Transfer,
                                      rhi::AccessFlag::HostWrite, rhi::AccessFlag::TransferRead);
            const auto suffix = "-" + std::to_string(active);
            lumencompare::BufferSlice(device_, cmd_buffer, "Mirror.Order", "draw" + suffix, page.args, 0, 16);
            if (count) lumencompare::BufferSlice(device_, cmd_buffer, "Mirror.Order", "entries" + suffix,
                                                 page.list, 0, count * sizeof(Entry));
        }
        ++active;
        offset += count;
    } while (offset < visible.size());
    cmd_buffer->MemoryBarrier(rhi::PipelineStage::Host,
        rhi::PipelineStage::VertexShader | rhi::PipelineStage::FragmentShader | rhi::PipelineStage::DrawIndirect,
        rhi::AccessFlag::HostWrite, rhi::AccessFlag::ShaderRead | rhi::AccessFlag::UniformRead | rhi::AccessFlag::IndirectCommandRead);

    // Render pass into the caller's RTs.
    rhi::RenderPassDesc rpDesc{};
    rpDesc.colorAttachments.resize(1);
    rpDesc.colorAttachments[0].texture = color_rt;
    rpDesc.colorAttachments[0].format = rhi::DataFormat::RGBA16_Float;
    rpDesc.colorAttachments[0].loadOp = rhi::LoadAction::Clear;
    rpDesc.colorAttachments[0].storeOp = rhi::StoreAction::Store;
    rpDesc.colorAttachments[0].clearValue = rhi::ClearValue{math::v4{0.0f, 0.0f, 0.0f, 1.0f}};
    rpDesc.depthAttachment.texture = depth_rt;
    rpDesc.depthAttachment.format = rhi::DataFormat::D32_Float;
    rpDesc.depthAttachment.loadOp = rhi::LoadAction::Clear;
    rpDesc.depthAttachment.storeOp = rhi::StoreAction::DontCare;
    rpDesc.depthAttachment.clearValue.depth = 1.0f;

    cmd_buffer->BeginRenderPass(rpDesc);
    cmd_buffer->SetViewport({{0, 0}, {float(width), float(height)}, 0, 1});
    cmd_buffer->SetScissor({{0, 0}, {width, height}});
    if (!visible.empty()) {
        cmd_buffer->BindGraphicsPipeline(reflection_pipeline_);
        for (u32 i = 0; i < active; ++i) {
            cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, reflection_layout_, 0, 1,
                                           &pages[i].set, 0, nullptr);
            cmd_buffer->DrawIndirect(pages[i].args, 0, 1);
        }
    }

    cmd_buffer->EndRenderPass();
    return true;
}

// =====================================================================================
// T8.12 Card-view capture (Surface Cache atlas)
// =====================================================================================

// Matches CardCapture.vert/.frag binding 0 (176 bytes).
struct CardCaptureParamsCB {
    math::m4x4 view;
    math::m4x4 proj;
    math::v4   center;
    math::v4   fwd;
    math::v4   misc;   // x=depth_near, y=depth_far
};

bool GPUDrivenDrawPipeline::InitializeCardCaptureResources(u32 max_clusters,
                                                           bool writer_audit,
                                                           bool geometry_audit) {
    if (!device_) return false;

    // The writer variant is deliberately a separate Vulkan pipeline.  It
    // shares the production 12-binding set and scratch buffers, but never
    // changes the default three-RT pipeline or its layout.
    auto ensureWriterPipeline = [&]() -> bool {
        if (card_capture_writer_initialized_) return true;
        if (device_->GetPlatform() != rhi::RHIPlatform::Vulkan) return false;
        if (card_capture_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) return false;

        auto vsCode = LoadShaderBytecode("CardCapture_writer.vert", "main", device_);
        auto fsCode = LoadShaderBytecode("CardCapture_writer.frag", "main", device_);
        if (vsCode.empty() || fsCode.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[CardCapture] SC_CAPTURE_SOURCE_AUDIT requested but writer shader variant is missing"
                << std::endl;
            return false;
        }
        const auto vs = device_->CreateShader(vsCode.data(), vsCode.size(),
                                               rhi::ShaderStage::Vertex, "main");
        const auto fs = device_->CreateShader(fsCode.data(), fsCode.size(),
                                               rhi::ShaderStage::Pixel, "main");
        if (vs == rhi::handles::INVALID_SHADER || fs == rhi::handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[CardCapture] failed to create writer shader variant" << std::endl;
            return false;
        }

        rhi::GraphicsPipelineDesc writerDesc{};
        writerDesc.layout = card_capture_layout_;
        writerDesc.vertexShader = vs;
        writerDesc.pixelShader = fs;
        writerDesc.renderTargetCount = 4;
        writerDesc.renderTargetFormats[0] = rhi::DataFormat::RGBA8_UNorm;
        writerDesc.renderTargetFormats[1] = rhi::DataFormat::RG16_Float;
        writerDesc.renderTargetFormats[2] = rhi::DataFormat::R32_Float;
        writerDesc.renderTargetFormats[3] = rhi::DataFormat::RGBA32_UInt;
        writerDesc.depthStencilFormat = rhi::DataFormat::D32_Float;
        writerDesc.enableDepthTest = true;
        writerDesc.enableDepthWrite = true;
        writerDesc.depthFunc = rhi::ComparisonFunc::Less;
        writerDesc.cullMode = rhi::CullMode::None;
        card_capture_writer_pipeline_ = device_->CreateGraphicsPipeline(writerDesc);
        if (card_capture_writer_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[CardCapture] failed to create writer graphics pipeline" << std::endl;
            return false;
        }
        card_capture_writer_initialized_ = true;
        return true;
    };

    auto ensureGeometryPipeline = [&]() -> bool {
        if (card_capture_geometry_initialized_) return true;
        if (device_->GetPlatform() != rhi::RHIPlatform::Vulkan) return false;
        const auto& caps = device_->GetDeviceInfo();
        if (caps.maxRenderTargets < 8u ||
            caps.maxTexture2DSize == 0u) return false;
        if (card_capture_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) return false;

        auto vsCode = LoadShaderBytecode("CardCapture_geometry.vert", "main", device_);
        auto fsCode = LoadShaderBytecode("CardCapture_geometry.frag", "main", device_);
        if (vsCode.empty() || fsCode.empty()) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[CardCapture] SC_CAPTURE_GEOMETRY_AUDIT requested but geometry shader variant is missing"
                << std::endl;
            return false;
        }
        const auto vs = device_->CreateShader(vsCode.data(), vsCode.size(),
                                               rhi::ShaderStage::Vertex, "main");
        const auto fs = device_->CreateShader(fsCode.data(), fsCode.size(),
                                               rhi::ShaderStage::Pixel, "main");
        if (vs == rhi::handles::INVALID_SHADER || fs == rhi::handles::INVALID_SHADER) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[CardCapture] failed to create geometry witness shader variant" << std::endl;
            return false;
        }

        rhi::GraphicsPipelineDesc geometryDesc{};
        geometryDesc.layout = card_capture_layout_;
        geometryDesc.vertexShader = vs;
        geometryDesc.pixelShader = fs;
        geometryDesc.renderTargetCount = 8;
        geometryDesc.renderTargetFormats[0] = rhi::DataFormat::RGBA8_UNorm;
        geometryDesc.renderTargetFormats[1] = rhi::DataFormat::RG16_Float;
        geometryDesc.renderTargetFormats[2] = rhi::DataFormat::R32_Float;
        for (u32 i = 3; i < 8; ++i)
            geometryDesc.renderTargetFormats[i] = rhi::DataFormat::RGBA32_UInt;
        geometryDesc.depthStencilFormat = rhi::DataFormat::D32_Float;
        geometryDesc.enableDepthTest = true;
        geometryDesc.enableDepthWrite = true;
        geometryDesc.depthFunc = rhi::ComparisonFunc::Less;
        geometryDesc.cullMode = rhi::CullMode::None;
        card_capture_geometry_pipeline_ = device_->CreateGraphicsPipeline(geometryDesc);
        if (card_capture_geometry_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render")
                << "[CardCapture] failed to create geometry witness graphics pipeline" << std::endl;
            return false;
        }
        card_capture_geometry_initialized_ = true;
        return true;
    };

    if (card_capture_initialized_) {
        return (!writer_audit || ensureWriterPipeline()) &&
               (!geometry_audit || ensureGeometryPipeline());
    }

    card_capture_max_clusters_ = max_clusters;

    // T8.13 Vulkan↔Metal sync: Metal hosts both entries in one
    // EngineTest/shaders/CardCapture.metal (a single MSL library cannot carry
    // two functions named "main"), resolved by name. Vulkan keeps the
    // two-file GLSL pair CardCapture.vert/.frag with entry "main".
    const bool isMetal = (device_->GetPlatform() == rhi::RHIPlatform::Metal);
    const char* vsName  = isMetal ? "CardCapture" : "CardCapture.vert";
    const char* fsName  = isMetal ? "CardCapture" : "CardCapture.frag";
    const char* vsEntry = isMetal ? "card_capture_vertex" : "main";
    const char* fsEntry = isMetal ? "card_capture_fragment" : "main";
    auto vsCode = LoadShaderBytecode(vsName, "main", device_);
    auto fsCode = LoadShaderBytecode(fsName, "main", device_);
    if (vsCode.empty() || fsCode.empty()) {
        PRIMAL_LOG_STREAM(Error, "Render") << "[CardCapture] Failed to load CardCapture shaders" << std::endl;
        return false;
    }
    // Pipeline reload depends on the original shader handles until PSO teardown.
    card_capture_vs_ = device_->CreateShader(vsCode.data(), vsCode.size(), rhi::ShaderStage::Vertex, vsEntry);
    card_capture_fs_ = device_->CreateShader(fsCode.data(), fsCode.size(), rhi::ShaderStage::Pixel, fsEntry);
    // A failed allocation can be retried before recording. Only the slots
    // actually attempted have valid handles or explicit invalid sentinels.
    u32 slots = 0;
    const auto fail = [&] {
        ReleaseCardCaptureResources(slots);
        return false;
    };
    if (card_capture_vs_ == rhi::handles::INVALID_SHADER || card_capture_fs_ == rhi::handles::INVALID_SHADER) return fail();

    // Vulkan also samples the packed ORM array at binding 12 for diffuse transport.
    //   0 UBO params (VS|PS), 1..8 SSBOs (VS: meshlets/mverts/mtris/positions/
    //   visible-clusters/cluster-map/instances/elements), 9 material SSBO (PS),
    //   10 albedo texture2DArray (PS), 11 sampler (PS).
    {
        const bool hasOrmBinding = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                                    device_->GetPlatform() == rhi::RHIPlatform::Metal ||
                                    device_->GetPlatform() == rhi::RHIPlatform::D3D12);
        const u32 count = hasOrmBinding ? 13u : 12u;
        rhi::DescriptorSetLayoutBinding b[13]{};
        for (u32 i = 0; i < count; ++i) {
            b[i].binding = i;
            b[i].descriptorCount = 1;
        }
        b[0].descriptorType = rhi::DescriptorType::UniformBuffer;
        b[0].stageFlags = rhi::ShaderStage::Vertex | rhi::ShaderStage::Pixel;
        const rhi::ShaderStage vsStage = rhi::ShaderStage::Vertex;
        for (int i = 1; i <= 8; ++i) {
            b[i].descriptorType = rhi::DescriptorType::StorageBuffer;
            b[i].stageFlags = vsStage;
            b[i].readonly = true;
        }
        b[9].descriptorType = rhi::DescriptorType::StorageBuffer;
        b[9].stageFlags = rhi::ShaderStage::Pixel;
        b[9].readonly = true;
        b[10].descriptorType = rhi::DescriptorType::SampledImage;
        b[10].stageFlags = rhi::ShaderStage::Pixel;
        b[11].descriptorType = rhi::DescriptorType::Sampler;
        b[11].stageFlags = rhi::ShaderStage::Pixel;

        b[12].descriptorType = rhi::DescriptorType::SampledImage;
        b[12].stageFlags = rhi::ShaderStage::Pixel;
        std::move(b + 7, b + count, b + 6);
        rhi::DescriptorSetLayoutDesc dslDesc{count - 1, b};
        card_capture_set_layout_ = device_->CreateDescriptorSetLayout(dslDesc);
        if (card_capture_set_layout_ == rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT) return fail();

        rhi::PipelineLayoutDesc plDesc{1, &card_capture_set_layout_};
        card_capture_layout_ = device_->CreatePipelineLayout(plDesc);
        if (card_capture_layout_ == rhi::handles::INVALID_PIPELINE_LAYOUT) return fail();
    }

    // Graphics pipeline — 3 RTs matching the atlas pages
    // (albedo rgba8, normal rg16f, axis-depth r32f) + D32 occlusion depth.
    // Cull NOTHING: cloth/thin geometry must capture from both windings.
    {
        rhi::GraphicsPipelineDesc desc{};
        desc.layout = card_capture_layout_;
        desc.vertexShader = card_capture_vs_;
        desc.pixelShader = card_capture_fs_;
        desc.renderTargetCount = 3;
        desc.renderTargetFormats[0] = rhi::DataFormat::RGBA8_UNorm;
        desc.renderTargetFormats[1] = rhi::DataFormat::RG16_Float;
        desc.renderTargetFormats[2] = rhi::DataFormat::R32_Float;
        desc.depthStencilFormat = rhi::DataFormat::D32_Float;
        desc.enableDepthTest = true;
        desc.enableDepthWrite = true;
        desc.depthFunc = rhi::ComparisonFunc::Less;
        desc.cullMode = rhi::CullMode::None;
        desc.vertexAttributes.clear();
        desc.vertexBindings.clear();
        card_capture_pipeline_ = device_->CreateGraphicsPipeline(desc);
        if (card_capture_pipeline_ == rhi::handles::INVALID_PIPELINE) {
            PRIMAL_LOG_STREAM(Error, "Render") << "[CardCapture] Failed to create card capture graphics pipeline" << std::endl;
            return fail();
        }
    }

    if (device_->GetPlatform() == rhi::RHIPlatform::Vulkan || device_->GetPlatform() == rhi::RHIPlatform::Metal ||
        device_->GetPlatform() == rhi::RHIPlatform::D3D12) {
        const bool isMetalCard = device_->GetPlatform() == rhi::RHIPlatform::Metal;
        const char* surfShaderName = isMetalCard ? "CardCapture" : "CardCapture_surface.frag";
        const char* surfEntry = isMetalCard ? "card_capture_surface_fragment" : "main";
        auto surfaceCode=LoadShaderBytecode(surfShaderName,surfEntry,device_);
        if (!surfaceCode.empty()) {
            card_surface_fs_ = device_->CreateShader(surfaceCode.data(), surfaceCode.size(), rhi::ShaderStage::Pixel, surfEntry);
            if (card_surface_fs_ != rhi::handles::INVALID_SHADER) {
                rhi::GraphicsPipelineDesc desc{};
                desc.layout = card_capture_layout_;
                desc.vertexShader = card_capture_vs_;
                desc.pixelShader = card_surface_fs_;
                desc.renderTargetCount=4;
                desc.renderTargetFormats[0]=rhi::DataFormat::RGBA8_UNorm;
                desc.renderTargetFormats[1]=rhi::DataFormat::RG16_Float;
                desc.renderTargetFormats[2]=rhi::DataFormat::R32_Float;
                desc.renderTargetFormats[3]=rhi::DataFormat::RGBA16_Float;
                desc.depthStencilFormat=rhi::DataFormat::D32_Float;
                desc.enableDepthTest=desc.enableDepthWrite=true;
                desc.depthFunc=rhi::ComparisonFunc::Less; desc.cullMode=rhi::CullMode::None;
                card_surface_pipeline_=device_->CreateGraphicsPipeline(desc);
            }
        }
    }
    if (writer_audit && !ensureWriterPipeline()) {
        // Keep the failure explicit.  The caller must not silently fall back
        // to the production three-RT pipeline for an audit run.
        return fail();
    }
    if (geometry_audit && !ensureGeometryPipeline()) {
        // Keep the geometry witness request fail-closed.  The caller must not
        // silently bind the four MRTs to the production or writer-only PSO.
        return fail();
    }

    for (u32 f = 0; f < kCardCaptureFrameCopies * kCardCaptureSlots; ++f) {
        slots = f + 1;
        rhi::BufferDesc visDesc{};
        visDesc.size = u64(max_clusters) * 2 * sizeof(u32);
        visDesc.type = rhi::BufferType::Structured;
        visDesc.bindFlags = u32(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferSrc);
        visDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        visDesc.structured.elementCount = 2 * max_clusters;
        visDesc.structured.elementStride = sizeof(u32);
        card_capture_visible_buffer_[f] = device_->CreateBuffer(visDesc);

        rhi::BufferDesc indDesc{};
        indDesc.size = sizeof(u32) * 4;
        indDesc.type = rhi::BufferType::Structured;
        indDesc.bindFlags = u32(rhi::BufferUsageFlags::Indirect | rhi::BufferUsageFlags::Storage |
                                rhi::BufferUsageFlags::TransferSrc);
        indDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        indDesc.structured.elementCount = 4;
        indDesc.structured.elementStride = sizeof(u32);
        card_capture_indirect_buffer_[f] = device_->CreateBuffer(indDesc);

        rhi::BufferDesc cbDesc{};
        cbDesc.size = sizeof(CardCaptureParamsCB);
        cbDesc.type = rhi::BufferType::Constant;
        cbDesc.bindFlags = (u32)rhi::BufferUsageFlags::Uniform;
        cbDesc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        card_capture_params_buffer_[f] = device_->CreateBuffer(cbDesc);

        rhi::DescriptorSetDesc dsDesc;
        dsDesc.layout = card_capture_set_layout_;
        card_capture_ds_[f] = device_->CreateDescriptorSet(dsDesc);

        if (card_capture_visible_buffer_[f] == rhi::handles::INVALID_RESOURCE ||
            card_capture_indirect_buffer_[f] == rhi::handles::INVALID_RESOURCE ||
            card_capture_params_buffer_[f] == rhi::handles::INVALID_RESOURCE ||
            card_capture_ds_[f] == rhi::handles::INVALID_DESCRIPTOR_SET) {
            return fail();
        }
    }

    card_capture_initialized_ = true;
    return true;
}

void GPUDrivenDrawPipeline::ShutdownCardCaptureResources() {
    if (card_capture_initialized_ && device_) ReleaseCardCaptureResources(kCardCaptureFrameCopies * kCardCaptureSlots);
}

void GPUDrivenDrawPipeline::ReleaseCardCaptureResources(u32 slots) {
    for (u32 f = 0; f < slots; ++f) {
        if (card_capture_visible_buffer_[f] != rhi::handles::INVALID_RESOURCE)
            device_->DestroyBuffer(card_capture_visible_buffer_[f]);
        if (card_capture_indirect_buffer_[f] != rhi::handles::INVALID_RESOURCE)
            device_->DestroyBuffer(card_capture_indirect_buffer_[f]);
        if (card_capture_params_buffer_[f] != rhi::handles::INVALID_RESOURCE)
            device_->DestroyBuffer(card_capture_params_buffer_[f]);
        if (card_capture_ds_[f] != rhi::handles::INVALID_DESCRIPTOR_SET)
            device_->DestroyDescriptorSet(card_capture_ds_[f]);
        card_capture_visible_buffer_[f] = rhi::handles::INVALID_RESOURCE;
        card_capture_indirect_buffer_[f] = rhi::handles::INVALID_RESOURCE;
        card_capture_params_buffer_[f] = rhi::handles::INVALID_RESOURCE;
        card_capture_ds_[f] = rhi::handles::INVALID_DESCRIPTOR_SET;
    }
    if (card_surface_pipeline_ != rhi::handles::INVALID_PIPELINE) device_->DestroyPipeline(card_surface_pipeline_);
    card_surface_pipeline_=rhi::handles::INVALID_PIPELINE;
    if (card_capture_pipeline_ != rhi::handles::INVALID_PIPELINE)
        device_->DestroyPipeline(card_capture_pipeline_);
    if (card_capture_writer_pipeline_ != rhi::handles::INVALID_PIPELINE)
        device_->DestroyPipeline(card_capture_writer_pipeline_);
    if (card_capture_geometry_pipeline_ != rhi::handles::INVALID_PIPELINE)
        device_->DestroyPipeline(card_capture_geometry_pipeline_);
    for (auto* shader : {&card_capture_vs_, &card_capture_fs_, &card_surface_fs_}) {
        if (*shader != rhi::handles::INVALID_SHADER) device_->DestroyShader(*shader);
        *shader = rhi::handles::INVALID_SHADER;
    }
    if (card_capture_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT)
        device_->DestroyPipelineLayout(card_capture_layout_);
    if (card_capture_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        device_->DestroyDescriptorSetLayout(card_capture_set_layout_);
    card_capture_pipeline_ = rhi::handles::INVALID_PIPELINE;
    card_capture_writer_pipeline_ = rhi::handles::INVALID_PIPELINE;
    card_capture_geometry_pipeline_ = rhi::handles::INVALID_PIPELINE;
    card_capture_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    card_capture_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    card_capture_initialized_ = false;
    card_capture_writer_initialized_ = false;
    card_capture_geometry_initialized_ = false;
}

u32 GPUDrivenDrawPipeline::CardSlotCapacity(u32 slot) const {
    u64 bytes = 0;
    u32 capacity = card_capture_max_clusters_;
    if (!device_->GetBufferByteSize(card_capture_visible_buffer_[slot], bytes))
        return NeedsCardBatches() ? 0 : capacity;
    return static_cast<u32>(std::min<u64>(capacity, bytes / (2 * sizeof(u32))));
}

u64 GPUDrivenDrawPipeline::CardCaptureCapacity(u32 frame, u32 upperBound) const {
    if (!card_capture_initialized_) return 0;
    const u32 first = (frame % kCardCaptureFrameCopies) * kCardCaptureSlots;
    u64 capacity = 0;
    for (u32 i = 0; i < kCardCaptureSlots && capacity < upperBound; ++i) {
        const u32 size = CardSlotCapacity(first + i);
        if (!size) break;
        capacity += size;
    }
    return capacity;
}

// The preflight and recorder must agree about unused capacity at a page
// boundary. Card draws sample albedo and ORM, and use vertex normals.
bool GPUDrivenDrawPipeline::AppendCardCluster(CardPages& pages, CardCaptureReceipt& receipt,
    u32 first, u32 slots, u32 cluster, u32 material) const {
    const u32 textures = MaterialPages(material) & 5u;
    if (pages.count && pages.textures[pages.count - 1] != textures &&
        receipt.requiredClusters < receipt.capacity)
        receipt.capacity = receipt.requiredClusters;
    if (receipt.requiredClusters == receipt.capacity && pages.count < slots) {
        const u32 size = CardSlotCapacity(first + pages.count);
        if (size) {
            receipt.capacity += size;
            pages.textures[pages.count++] = textures;
        }
    }
    if (++receipt.requiredClusters > receipt.capacity) {
        if (receipt.firstMissingCluster == u32_invalid_id) receipt.firstMissingCluster = cluster;
        return false;
    }
    ++pages.sizes[pages.count - 1];
    return true;
}

GPUDrivenDrawPipeline::CardCaptureReceipt GPUDrivenDrawPipeline::MeasureCardCapture(
    const RenderSceneSnapshot& snapshot, const math::m4x4& viewProjection, u32 owner,
    bool ownerOnly, u64 capacity, u32 frame, u32 resolution) const {
    CardCaptureReceipt result{};
    const bool paged = HasMaterialPages() && !ownerOnly;
    if (!paged) result.capacity = capacity;
    CardPages pages;
    const u32 first = (frame % kCardCaptureFrameCopies) * kCardCaptureSlots;
    VisitViewClusters(snapshot, viewProjection, owner, ownerOnly, resolution, nullptr, 0,
                      [&](u32, u32, u32 material, u32, u32 cluster) {
        if (paged) AppendCardCluster(pages, result, first, kCardCaptureSlots, cluster, material);
        else if (result.requiredClusters++ == capacity) result.firstMissingCluster = cluster;
    });
    return result;
}

bool GPUDrivenDrawPipeline::ExecuteCardCapturePass(rhi::RHICommandBuffer* cmd_buffer,
                                                   const RenderSceneSnapshot& scene_snapshot,
                                                   const math::m4x4& view,
                                                   const math::m4x4& proj,
                                                   const math::v4& card_center,
                                                   const math::v4& card_fwd,
                                                   float depth_near, float depth_far,
                                                   u32 first_slot, u32 available_slots, CardCaptureReceipt& receipt,
                                                   u32 frame_index,
                                                   u32 viewport_x, u32 viewport_y, u32 resolution,
                                                   rhi::ResourceHandle albedo_rt,
                                                   rhi::ResourceHandle normal_rt,
                                                   rhi::ResourceHandle depth_rt,
                                                   rhi::ResourceHandle depth_attachment_rt,
                                                   u32 owning_instance_id,
                                                   bool owner_only,
                                                   rhi::ResourceHandle writer_rt,
                                                   rhi::ResourceHandle geometry_rt0,
                                                   rhi::ResourceHandle geometry_rt1,
                                                   rhi::ResourceHandle geometry_rt2,
                                                   rhi::ResourceHandle geometry_rt3,
                                                   bool diffuse_reflectance, rhi::ResourceHandle emission_rt) {
    receipt = {};
    const bool surface=emission_rt!=rhi::handles::INVALID_RESOURCE;
    if (surface && card_surface_pipeline_==rhi::handles::INVALID_PIPELINE) return false;
    if (!card_capture_initialized_ || !cmd_buffer) return false;
    if (first_slot >= kCardCaptureSlots || !available_slots ||
        available_slots > kCardCaptureSlots - first_slot) return false;
    if (albedo_rt == rhi::handles::INVALID_RESOURCE ||
        normal_rt == rhi::handles::INVALID_RESOURCE ||
        depth_rt == rhi::handles::INVALID_RESOURCE ||
        depth_attachment_rt == rhi::handles::INVALID_RESOURCE) return false;
    const bool writer = writer_rt != rhi::handles::INVALID_RESOURCE;
    const bool geometry = geometry_rt0 != rhi::handles::INVALID_RESOURCE ||
                          geometry_rt1 != rhi::handles::INVALID_RESOURCE ||
                          geometry_rt2 != rhi::handles::INVALID_RESOURCE ||
                          geometry_rt3 != rhi::handles::INVALID_RESOURCE;
    if (geometry && (!writer || geometry_rt0 == rhi::handles::INVALID_RESOURCE ||
                     geometry_rt1 == rhi::handles::INVALID_RESOURCE ||
                     geometry_rt2 == rhi::handles::INVALID_RESOURCE ||
                     geometry_rt3 == rhi::handles::INVALID_RESOURCE ||
                     !card_capture_geometry_initialized_ ||
                     device_->GetPlatform() != rhi::RHIPlatform::Vulkan)) {
        return false;
    }
    if (writer && (!card_capture_writer_initialized_ ||
                   device_->GetPlatform() != rhi::RHIPlatform::Vulkan)) {
        // An audit request must fail closed; do not render the default path and
        // claim that MRT3 was captured.
        return false;
    }
    if (scene_snapshot.GetInstanceCount() == 0 || scene_snapshot.GetClusterRefCount() == 0) return true;
    const bool batched = NeedsCardBatches();
    if ((batched || diffuse_reflectance) && !merged_geometry_valid_) return false;

    if (global_instance_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_vertices_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_meshlet_triangles_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_vertex_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_element_buffer_ == rhi::handles::INVALID_RESOURCE ||
        global_material_data_buffer_ == rhi::handles::INVALID_RESOURCE ||
        albedo_texture_array_ == rhi::handles::INVALID_RESOURCE ||
        texture_sampler_ == rhi::handles::INVALID_SAMPLER) {
        // Only the legacy three-target path permits an unavailable source.
        return !batched && !writer && !diffuse_reflectance;
    }

    // Triple-buffered scratch: (frame%3) selects the per-frame copy so the
    // CPU upload for a future frame never races this frame's GPU reads.
    const u32 first = (frame_index % kCardCaptureFrameCopies) * kCardCaptureSlots + first_slot;

    // Reserve contiguous scratch slots lazily. A short slot cannot borrow
    // padding or consume the next card's descriptors. Count the full demand
    // even on rejection, without allocating beyond this recording's budget.
    CardPages pages;
    bool visibleSurface = false;
    utl::vector<u32> visibleClusters;
    visibleClusters.reserve(std::min(card_capture_max_clusters_, scene_snapshot.GetClusterRefCount()));
    // Vulkan CardCapture.vert uses gl_VertexIndex relative to each instance.
    // Only the degenerate tail above the largest meshlet on a page can be
    // dropped. Preserve the original indirect commands for audit replays.
    const bool captureOrder = lumencompare::enabled && lumencompare::Selected("Card.Order", true);
    const bool trimPages = owner_only && !writer && !geometry && !captureOrder &&
                           merged_geometry_valid_ && device_->GetPlatform() == rhi::RHIPlatform::Vulkan;
    u32 pageTriangles[kCardCaptureSlots]{};
    u32 lastMaterial = 0;
    VisitViewClusters(scene_snapshot, proj * view, owning_instance_id, owner_only, resolution, nullptr, 0,
                      [&](u32 meshletId, u32 owner, u32 material, u32 triangles, u32 globalIdx) {
        if (!AppendCardCluster(pages, receipt, first, available_slots, globalIdx, material)) return;
        if (trimPages) {
            auto& largest = pageTriangles[pages.count - 1];
            largest = std::max(largest, triangles);
        }
        if (surface && !visibleSurface && (visibleClusters.empty() || material != lastMaterial)) {
            visibleSurface = bool(GetWorldSurfaceSource(material));
            lastMaterial = material;
        }
        visibleClusters.push_back(owner);
        visibleClusters.push_back(meshletId);
    });

    const auto pageCount = pages.count;
    const auto& pageSizes = pages.sizes;
    if (!receipt.requiredClusters) return true;
    if (receipt.requiredClusters > receipt.capacity) return false;

    const u32 bindingCount = (device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                              device_->GetPlatform() == rhi::RHIPlatform::Metal ||
                              device_->GetPlatform() == rhi::RHIPlatform::D3D12) ? 13u : 12u;
    rhi::DescriptorBufferInfo bufInfos[10];
    rhi::DescriptorImageInfo imgInfos[3]{};
    rhi::WriteDescriptorSet writes[13];
    for (u32 i = 0; i < bindingCount; ++i) {
        writes[i] = {};
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
    }
    writes[0].descriptorType = rhi::DescriptorType::UniformBuffer;
    writes[0].bufferInfo = &bufInfos[0];
    for (int i = 1; i <= 8; ++i) {
        writes[i].descriptorType = rhi::DescriptorType::StorageBuffer;
        writes[i].bufferInfo = &bufInfos[i];
    }
    writes[9].descriptorType = rhi::DescriptorType::StorageBuffer;
    writes[9].bufferInfo = &bufInfos[9];
    writes[10].descriptorType = rhi::DescriptorType::SampledImage;
    writes[10].imageInfo = &imgInfos[0];
    writes[11].descriptorType = rhi::DescriptorType::Sampler;
    writes[11].imageInfo = &imgInfos[1];

    bufInfos[1] = { global_meshlet_buffer_, 0, ~0ULL };
    bufInfos[2] = { global_meshlet_vertices_buffer_, 0, ~0ULL };
    bufInfos[3] = { global_meshlet_triangles_buffer_, 0, ~0ULL };
    bufInfos[4] = { global_vertex_buffer_, 0, ~0ULL };
    bufInfos[7] = { global_instance_data_buffer_, 0, ~0ULL };
    bufInfos[8] = { global_element_buffer_, 0, ~0ULL };
    bufInfos[9] = { global_material_data_buffer_, 0, ~0ULL };
    imgInfos[0].imageView = albedo_texture_array_;
    imgInfos[0].imageLayout = rhi::ResourceState::ShaderResource;
    imgInfos[1].sampler = texture_sampler_;

    if (bindingCount == 13) {
        imgInfos[2].imageView = orm_texture_array_;
        imgInfos[2].imageLayout = rhi::ResourceState::ShaderResource;
        writes[12].descriptorType = rhi::DescriptorType::SampledImage;
        writes[12].imageInfo = &imgInfos[2];
    }

    // Prepare every page before entering the render pass. A failed upload
    std::move(writes + 7, writes + bindingCount, writes + 6);
    // must leave the previously published atlas region untouched.
    u32 offset = 0;
    for (u32 page = 0; page < pageCount; ++page) {
        const u32 slot = first + page;
        const u32 totalVisible = pageSizes[page];
        const auto bytes = totalVisible * 2 * sizeof(u32);
        void* vis = device_->MapBuffer(card_capture_visible_buffer_[slot], 0, bytes);
        if (!vis) return false;
        memcpy(vis, visibleClusters.data() + 2 * offset, bytes);
        device_->UnmapBuffer(card_capture_visible_buffer_[slot]);

        auto* args = static_cast<u32*>(device_->MapBuffer(card_capture_indirect_buffer_[slot], 0, sizeof(u32) * 4));
        if (!args) return false;
        const u32 largest = pageTriangles[page];
        const u32 vertices = (largest && largest <= kMeshletMaxTriangles ? largest : kMeshletMaxTriangles) * 3;
        args[0] = vertices;
        args[1] = totalVisible;  // instanceCount = visible clusters
        args[2] = args[3] = 0;
        device_->UnmapBuffer(card_capture_indirect_buffer_[slot]);
        if (const auto* stats = std::getenv("PRIMAL_NANITE_RASTER_STATS"); stats && *stats == '1')
            PRIMAL_LOG_STREAM(Info, "Render") << "[CardCapture.Page] frame=" << frame_index
                << " owner=" << owning_instance_id << " slot=" << first_slot + page
                << " clusters=" << totalVisible << " vertices=" << vertices
                << " slots=" << u64(totalVisible) * vertices
                << " legacy_slots=" << u64(totalVisible) * kMeshletMaxTriangles * 3;

        void* cbMem = device_->MapBuffer(card_capture_params_buffer_[slot], 0,
                                         sizeof(CardCaptureParamsCB));
        if (cbMem) {
            auto* p = static_cast<CardCaptureParamsCB*>(cbMem);
            p->view = view;
            p->proj = proj;
            p->center = card_center;
            p->fwd = card_fwd;
            p->misc = math::v4{depth_near, depth_far, 0.0f, diffuse_reflectance ? 1.0f : 0.0f};
            if (writer) {
                // CardCapture_writer.frag consumes misc.z as raw uint bits.
                // memcpy avoids a float conversion/rounding step.
                u32 frame_bits = frame_index;
                static_assert(sizeof(math::v4) == 4u * sizeof(f32));
                std::memcpy(reinterpret_cast<u8*>(&p->misc) + 2u * sizeof(f32),
                            &frame_bits, sizeof(frame_bits));
            } else if (surface) {
                u32 surface_words = static_cast<u32>(world_surface_bytes_ / sizeof(u32));
                static_assert(sizeof(math::v4) == 4u * sizeof(f32));
                std::memcpy(reinterpret_cast<u8*>(&p->misc) + 2u * sizeof(f32),
                            &surface_words, sizeof(surface_words));
            }
            device_->UnmapBuffer(card_capture_params_buffer_[slot]);
        } else {
            return false;
        }

        bufInfos[0] = { card_capture_params_buffer_[slot], 0, sizeof(CardCaptureParamsCB) };
        bufInfos[5] = { card_capture_visible_buffer_[slot], 0, ~0ULL };
        const auto bound = TextureArrays(pages.textures[page]);
        imgInfos[0].imageView = bound[0];
        imgInfos[2].imageView = bound[2];
        for (u32 i = 0; i < bindingCount; ++i) writes[i].dstSet = card_capture_ds_[slot];
        device_->UpdateDescriptorSets(bindingCount - 1, writes);
        offset += totalVisible;
    }

    if (captureOrder) {
        cmd_buffer->MemoryBarrier(rhi::PipelineStage::Host, rhi::PipelineStage::Transfer,
                                  rhi::AccessFlag::HostWrite, rhi::AccessFlag::TransferRead);
        const auto face = "s" + std::to_string(first_slot) + "-b";
        for (u32 page = 0; page < pageCount; ++page) {
            const auto prefix = face + std::to_string(page);
            lumencompare::BufferSlice(device_, cmd_buffer, "Card.Order", prefix + "-draw",
                                      card_capture_indirect_buffer_[first + page], 0, 4 * sizeof(u32));
            lumencompare::BufferSlice(device_, cmd_buffer, "Card.Order", prefix + "-ids",
                                      card_capture_visible_buffer_[first + page], 0, pageSizes[page] * 2 * sizeof(u32));
        }
    }

    // Render one card face into the atlas region. Colors LOAD (preserve every
    // other card's pages); depth CLEARS (scratch, pass-local).
    rhi::RenderPassDesc rpDesc{};
    rpDesc.colorAttachments.resize(geometry ? 8u : (writer || surface ? 4u : 3u));
    rpDesc.colorAttachments[0].texture = albedo_rt;
    rpDesc.colorAttachments[0].format = rhi::DataFormat::RGBA8_UNorm;
    rpDesc.colorAttachments[0].loadOp = rhi::LoadAction::Load;
    rpDesc.colorAttachments[0].storeOp = rhi::StoreAction::Store;
    rpDesc.colorAttachments[1].texture = normal_rt;
    rpDesc.colorAttachments[1].format = rhi::DataFormat::RG16_Float;
    rpDesc.colorAttachments[1].loadOp = rhi::LoadAction::Load;
    rpDesc.colorAttachments[1].storeOp = rhi::StoreAction::Store;
    rpDesc.colorAttachments[2].texture = depth_rt;
    rpDesc.colorAttachments[2].format = rhi::DataFormat::R32_Float;
    rpDesc.colorAttachments[2].loadOp = rhi::LoadAction::Load;
    rpDesc.colorAttachments[2].storeOp = rhi::StoreAction::Store;
    if (surface) {
        rpDesc.colorAttachments[3] = rpDesc.colorAttachments[0];
        rpDesc.colorAttachments[3].texture = emission_rt;
        rpDesc.colorAttachments[3].format = rhi::DataFormat::RGBA16_Float;
    }
    if (writer) {
        rpDesc.colorAttachments[3].texture = writer_rt;
        rpDesc.colorAttachments[3].format = rhi::DataFormat::RGBA32_UInt;
        rpDesc.colorAttachments[3].loadOp = rhi::LoadAction::Load;
        rpDesc.colorAttachments[3].storeOp = rhi::StoreAction::Store;
    }
    if (geometry) {
        const rhi::ResourceHandle geometryTargets[4] = {
            geometry_rt0, geometry_rt1, geometry_rt2, geometry_rt3 };
        for (u32 i = 0; i < 4; ++i) {
            auto& attachment = rpDesc.colorAttachments[4 + i];
            attachment.texture = geometryTargets[i];
            attachment.format = rhi::DataFormat::RGBA32_UInt;
            attachment.loadOp = rhi::LoadAction::Load;
            attachment.storeOp = rhi::StoreAction::Store;
        }
    }
    rpDesc.depthAttachment.texture = depth_attachment_rt;
    rpDesc.depthAttachment.format = rhi::DataFormat::D32_Float;
    rpDesc.depthAttachment.loadOp = rhi::LoadAction::Clear;
    rpDesc.depthAttachment.storeOp = rhi::StoreAction::DontCare;
    rpDesc.depthAttachment.clearValue.depth = 1.0f;

    auto drawFace = [&](rhi::PipelineHandle pipeline) {
        cmd_buffer->BeginRenderPass(rpDesc);
        cmd_buffer->SetViewport({{float(viewport_x), float(viewport_y)},
                                 {float(resolution), float(resolution)}, 0.0f, 1.0f});
        cmd_buffer->SetScissor({{int(viewport_x), int(viewport_y)}, {resolution, resolution}});
        cmd_buffer->BindGraphicsPipeline(pipeline);
        // One depth clear per face, including the optional material replay.
        for (u32 page = 0; page < pageCount; ++page) {
            const u32 slot = first + page;
            const auto ds = card_capture_ds_[slot];
            cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Graphics, card_capture_layout_, 0, 1, &ds, 0, nullptr);
            cmd_buffer->DrawIndirect(card_capture_indirect_buffer_[slot], 0, 1);
        }
        cmd_buffer->EndRenderPass();
    };
    drawFace(geometry ? card_capture_geometry_pipeline_ : writer ? card_capture_writer_pipeline_ :
             surface ? card_surface_pipeline_ : card_capture_pipeline_);
    if (writer && surface) {
        // An eight-target geometry receipt fills the device MRT budget. Replay
        // its exact draw and descriptor set into the four material attachments.
        rpDesc.colorAttachments.resize(4);
        rpDesc.colorAttachments[3] = rpDesc.colorAttachments[0];
        rpDesc.colorAttachments[3].texture = emission_rt;
        rpDesc.colorAttachments[3].format = rhi::DataFormat::RGBA16_Float;
        drawFace(card_surface_pipeline_);
    }
    receipt.pages = pageCount;
    receipt.drewSurface = visibleSurface;
    return true;
}

bool GPUDrivenDrawPipeline::ExecuteGBufferDepthBlit(rhi::RHICommandBuffer* cmd_buffer) {
    if (!shadow_initialized_ || !cmd_buffer) return false;
    if (final_depth_texture_ == rhi::handles::INVALID_RESOURCE) return false;
    if (gbuffer_depth_sampleable_ == rhi::handles::INVALID_RESOURCE) return false;

    // Upload resolution
    struct { u32 x, y; } resolution = { visibility_config_.width, visibility_config_.height };
    void* mapped = device_->MapBuffer(gbuffer_depth_blit_cb_);
    if (mapped) {
        memcpy(mapped, &resolution, 8);
        device_->UnmapBuffer(gbuffer_depth_blit_cb_);
    }

    // Update descriptor set
    rhi::DescriptorImageInfo srcInfo{ rhi::handles::INVALID_SAMPLER, final_depth_texture_, rhi::ResourceState::ShaderResource };
    rhi::DescriptorImageInfo dstInfo{ rhi::handles::INVALID_SAMPLER, gbuffer_depth_sampleable_, rhi::ResourceState::UnorderedAccess };
    rhi::DescriptorBufferInfo resInfo{ gbuffer_depth_blit_cb_, 0, 8 };

    bool isDawn = (device_->GetPlatform() == rhi::RHIPlatform::Dawn ||
                   device_->GetPlatform() == rhi::RHIPlatform::Vulkan ||
                   device_->GetPlatform() == rhi::RHIPlatform::D3D12);
    rhi::DescriptorType srcType = isDawn ? rhi::DescriptorType::SampledDepthImage
                                         : rhi::DescriptorType::SampledImage;

    rhi::WriteDescriptorSet writes[3];
    writes[0] = { gbuffer_depth_blit_descriptor_set_, 0, 0, 1, srcType, &srcInfo, nullptr };
    writes[1] = { gbuffer_depth_blit_descriptor_set_, 1, 0, 1, rhi::DescriptorType::StorageImage, &dstInfo, nullptr };
    writes[2] = { gbuffer_depth_blit_descriptor_set_, 2, 0, 1, rhi::DescriptorType::UniformBuffer, nullptr, &resInfo };

    device_->UpdateDescriptorSets(3, writes);

    u32 groupsX = (visibility_config_.width + 7) / 8;
    u32 groupsY = (visibility_config_.height + 7) / 8;
    cmd_buffer->BindComputePipeline(shadow_blit_pipeline_);
    rhi::DescriptorSetHandle dsHandle = gbuffer_depth_blit_descriptor_set_;
    cmd_buffer->BindDescriptorSets(rhi::PipelineBindPoint::Compute, shadow_blit_layout_, 0, 1, &dsHandle, 0, nullptr);
    cmd_buffer->Dispatch(groupsX, groupsY, 1);

    return true;
}

} // namespace prism::graphics::nanite
