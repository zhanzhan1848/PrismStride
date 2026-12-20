#include "Graphics/PCG/GPU/GPUMesher.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
#include <cstring>

#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHITypes.h"
#if !defined(__EMSCRIPTEN__)
#if defined(__APPLE__)
#include "Graphics/RHI/Platforms/Metal/MetalDevice.h"
#endif
#endif
#include "Graphics/Nanite/GlobalSDF.h"
#include "Graphics/RenderPipeline/StreamingMesh.h"
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::pcg {

namespace {

// Uniform struct — must match SurfaceNetsUniforms in SurfaceNetsGPU.metal exactly.
struct SurfaceNetsUniforms {
    u32  resolution;
    u32  n;
    u32  n2;
    f32  voxel_x, voxel_y, voxel_z;
    f32  origin_x, origin_y, origin_z;
    f32  extent_x, extent_y, extent_z;
    f32  iso_value;
    u32  pad0, pad1, pad2;
};

// Extended uniforms for the SDF variant. Must match SurfaceNetsSDFUniforms in
// SurfaceNetsGPUSDF.metal:32-47 exactly. The 9.3a base fields occupy the first
// 64 bytes (including the 3 u32 pads that align the struct to 16 bytes); the
// cascade data follows. Each Metal float3 in a constant struct is 16-byte
// aligned, so SdfOrigins uses v4 (xyz + unused w) per element.
struct SurfaceNetsSDFUniforms {
    // --- 9.3a base (offsets 0..63, 64 bytes) ---
    u32  resolution;
    u32  n;
    u32  n2;
    f32  voxel_x, voxel_y, voxel_z;
    f32  origin_x, origin_y, origin_z;
    f32  extent_x, extent_y, extent_z;
    f32  iso_value;
    u32  pad0, pad1, pad2;
    // --- GlobalSDF cascades (offsets 64..) ---
    math::v4 SdfOrigins[3];      // 3 × 16 bytes (Metal float3 array = 16-byte stride)
    f32      SdfVoxelSizes[3];   // 12 bytes
    f32      SdfExtents[3];      // 12 bytes
    u32      SdfResolutions[3];  // 12 bytes
};

struct ScratchBuffers {
    rhi::ResourceHandle uniforms{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle scalar_volume{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle dual_id{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle positions{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle elements{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle indices{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle counters{rhi::handles::INVALID_RESOURCE};
    rhi::ResourceHandle indirect_args{rhi::handles::INVALID_RESOURCE};
};

void DestroyScratch(rhi::RHIDeviceBase* dev, ScratchBuffers& s) {
    if (s.uniforms       != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.uniforms);
    if (s.scalar_volume  != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.scalar_volume);
    if (s.dual_id        != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.dual_id);
    if (s.positions      != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.positions);
    if (s.elements       != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.elements);
    if (s.indices        != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.indices);
    if (s.counters       != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.counters);
    if (s.indirect_args  != rhi::handles::INVALID_RESOURCE) dev->DestroyBuffer(s.indirect_args);
    s = ScratchBuffers{};
}

// Read self-contained .metal source as raw bytes. Pattern: LumenSSAOPass::LoadShaderBytecode
// minus the #include resolver (our shader has no engine includes).
std::vector<u8> LoadShaderSource(const char* shader_name) {
    const std::string rel_path = std::string("Engine/Graphics/Metal/shaders/PCG/") + shader_name + ".metal";

    // Try 1: relative to CWD (works when test/bin runs from project root).
    {
        std::ifstream f(rel_path, std::ios::binary);
        if (f) {
            std::stringstream ss;
            ss << f.rdbuf();
            const std::string s = ss.str();
            return std::vector<u8>(s.begin(), s.end());
        }
    }

    // Try 2: walk up CWD ancestors looking for an "Engine/" directory.
    namespace fs = std::filesystem;
    fs::path p = fs::current_path();
    for (int i = 0; i < 8 && p.has_parent_path(); ++i) {
        fs::path candidate = p / rel_path;
        if (fs::exists(candidate)) {
            std::ifstream f(candidate, std::ios::binary);
            if (f) {
                std::stringstream ss;
                ss << f.rdbuf();
                const std::string s = ss.str();
                return std::vector<u8>(s.begin(), s.end());
            }
        }
        p = p.parent_path();
    }

    PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] Failed to load shader '" << shader_name
              << "' (searched: " << rel_path << " and CWD ancestors)" << std::endl;
    return {};
}

} // namespace

GPUMesher& GPUMesher::Get() {
    static GPUMesher instance;
    return instance;
}

void GPUMesher::Initialize(rhi::RHIDeviceBase* device) {
    if (device_ != nullptr) return;  // already initialized
    if (device == nullptr) return;
    device_ = device;
    // Pipelines created lazily on first GenerateSurfaceNets call.
}

void GPUMesher::Shutdown() {
    DrainDeferredDestroys();  // free queued handles while device_ is still valid
    DestroyPipelines();
    DestroySDFPipelines();
    // Free persistent cached transient buffers
    if (device_) {
        if (cached_uni_buf_     != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(cached_uni_buf_);
        if (cached_scalar_buf_  != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(cached_scalar_buf_);
        if (cached_dual_id_buf_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(cached_dual_id_buf_);
    }
    cached_uni_buf_     = rhi::handles::INVALID_RESOURCE;
    cached_scalar_buf_  = rhi::handles::INVALID_RESOURCE;
    cached_dual_id_buf_ = rhi::handles::INVALID_RESOURCE;
    cached_resolution_  = 0;
    device_ = nullptr;
}

void GPUMesher::EnqueueDeferredDestroy(rhi::ResourceHandle handle) {
    if (handle == rhi::handles::INVALID_RESOURCE) return;
    deferred_destroy_queue_.push_back(handle);
}

void GPUMesher::DrainDeferredDestroys() {
    if (device_ == nullptr) {
        deferred_destroy_queue_.clear();
        return;
    }
    for (auto h : deferred_destroy_queue_) {
        device_->DestroyBuffer(h);
    }
    deferred_destroy_queue_.clear();
}

void GPUMesher::CreatePipelines() {
    if (pipelines_created_ || !device_) return;

    using namespace rhi;

    // ---- Descriptor set layouts (one per kernel binding signature) ----
    auto make_set_layout = [&](const DescriptorSetLayoutBinding* bindings, u32 count) -> DescriptorSetLayoutHandle {
        DescriptorSetLayoutDesc desc{};
        desc.bindingCount = count;
        desc.bindings = bindings;
        return device_->CreateDescriptorSetLayout(desc);
    };

    // classify_cells: uniforms(0), scalar(1), dual_id(2), counters(3)
    {
        DescriptorSetLayoutBinding b[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        };
        classify_set_layout_ = make_set_layout(b, 4);
    }
    // emit_vertices: uniforms(0), scalar(1), dual_id(2), positions(3), elements(4)
    {
        DescriptorSetLayoutBinding b[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {4, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        };
        emit_vertices_set_layout_ = make_set_layout(b, 5);
    }
    // emit_faces_x/y/z: uniforms(0), scalar(1), dual_id(2), indices(3), counters(4)
    {
        DescriptorSetLayoutBinding b[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {4, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        };
        emit_faces_set_layout_ = make_set_layout(b, 5);
    }
    // write_indirect_args: uniforms(0), counters(1), indirect_args(2)
    {
        DescriptorSetLayoutBinding b[] = {
            {0, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        };
        write_indirect_set_layout_ = make_set_layout(b, 3);
    }

    // ---- Pipeline layouts ----
    auto make_pipe_layout = [&](DescriptorSetLayoutHandle setLayout) -> PipelineLayoutHandle {
        PipelineLayoutDesc desc{};
        desc.setLayoutCount = 1;
        desc.setLayouts = &setLayout;
        return device_->CreatePipelineLayout(desc);
    };
    classify_layout_      = make_pipe_layout(classify_set_layout_);
    emit_vertices_layout_ = make_pipe_layout(emit_vertices_set_layout_);
    emit_faces_layout_    = make_pipe_layout(emit_faces_set_layout_);
    write_indirect_layout_ = make_pipe_layout(write_indirect_set_layout_);

    // ---- Shader source + pipelines ----
    auto src = LoadShaderSource("SurfaceNetsGPU");
    if (src.empty()) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] SurfaceNetsGPU.metal not found\n";
        return;
    }

    // Compile-once-per-entry-point. Each ShaderHandle is a separate RHI allocation
    // (Metal compiles each entry point into a distinct MTLFunction) and must be
    // destroyed in DestroyPipelines — pipelines reference shaders but don't own them.
    auto make_compute = [&](const char* entry, PipelineLayoutHandle layout,
                            ShaderHandle& out_shader) -> PipelineHandle {
        ShaderHandle shader = device_->CreateShader(src.data(), src.size(),
                                                    ShaderStage::Compute, entry);
        if (shader == handles::INVALID_SHADER) return handles::INVALID_PIPELINE;
        ComputePipelineDesc desc{};
        desc.computeShader = shader;
        desc.layout = layout;
        desc.threadGroupSize = math::u32v3{4, 4, 4};
        out_shader = shader;
        return device_->CreateComputePipeline(desc);
    };

    classify_pipeline_        = make_compute("classify_cells",        classify_layout_,        classify_shader_);
    emit_vertices_pipeline_   = make_compute("emit_vertices",         emit_vertices_layout_,   emit_vertices_shader_);
    emit_faces_x_pipeline_    = make_compute("emit_faces_x",          emit_faces_layout_,      emit_faces_x_shader_);
    emit_faces_y_pipeline_    = make_compute("emit_faces_y",          emit_faces_layout_,      emit_faces_y_shader_);
    emit_faces_z_pipeline_    = make_compute("emit_faces_z",          emit_faces_layout_,      emit_faces_z_shader_);
    write_indirect_pipeline_  = make_compute("write_indirect_args",   write_indirect_layout_,  write_indirect_shader_);

    pipelines_created_ =
        classify_set_layout_        != handles::INVALID_DESCRIPTOR_SET_LAYOUT &&
        emit_vertices_set_layout_   != handles::INVALID_DESCRIPTOR_SET_LAYOUT &&
        emit_faces_set_layout_      != handles::INVALID_DESCRIPTOR_SET_LAYOUT &&
        write_indirect_set_layout_  != handles::INVALID_DESCRIPTOR_SET_LAYOUT &&
        classify_layout_            != handles::INVALID_PIPELINE_LAYOUT &&
        emit_vertices_layout_       != handles::INVALID_PIPELINE_LAYOUT &&
        emit_faces_layout_          != handles::INVALID_PIPELINE_LAYOUT &&
        write_indirect_layout_      != handles::INVALID_PIPELINE_LAYOUT &&
        classify_pipeline_          != handles::INVALID_PIPELINE &&
        emit_vertices_pipeline_     != handles::INVALID_PIPELINE &&
        emit_faces_x_pipeline_      != handles::INVALID_PIPELINE &&
        emit_faces_y_pipeline_      != handles::INVALID_PIPELINE &&
        emit_faces_z_pipeline_      != handles::INVALID_PIPELINE &&
        write_indirect_pipeline_    != handles::INVALID_PIPELINE;

    if (!pipelines_created_) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] Pipeline creation partially failed; destroying\n";
        DestroyPipelines();
    }
}

void GPUMesher::DestroyPipelines() {
    if (!device_) return;

    if (classify_pipeline_ != rhi::handles::INVALID_PIPELINE)        device_->DestroyPipeline(classify_pipeline_);
    if (emit_vertices_pipeline_ != rhi::handles::INVALID_PIPELINE)   device_->DestroyPipeline(emit_vertices_pipeline_);
    if (emit_faces_x_pipeline_ != rhi::handles::INVALID_PIPELINE)    device_->DestroyPipeline(emit_faces_x_pipeline_);
    if (emit_faces_y_pipeline_ != rhi::handles::INVALID_PIPELINE)    device_->DestroyPipeline(emit_faces_y_pipeline_);
    if (emit_faces_z_pipeline_ != rhi::handles::INVALID_PIPELINE)    device_->DestroyPipeline(emit_faces_z_pipeline_);
    if (write_indirect_pipeline_ != rhi::handles::INVALID_PIPELINE)  device_->DestroyPipeline(write_indirect_pipeline_);

    if (classify_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT)      device_->DestroyPipelineLayout(classify_layout_);
    if (emit_vertices_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(emit_vertices_layout_);
    if (emit_faces_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT)    device_->DestroyPipelineLayout(emit_faces_layout_);
    if (write_indirect_layout_ != rhi::handles::INVALID_PIPELINE_LAYOUT) device_->DestroyPipelineLayout(write_indirect_layout_);

    if (classify_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)        device_->DestroyDescriptorSetLayout(classify_set_layout_);
    if (emit_vertices_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)   device_->DestroyDescriptorSetLayout(emit_vertices_set_layout_);
    if (emit_faces_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)      device_->DestroyDescriptorSetLayout(emit_faces_set_layout_);
    if (write_indirect_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)  device_->DestroyDescriptorSetLayout(write_indirect_set_layout_);

    // Pipelines don't own shaders — destroy after pipelines.
    if (classify_shader_ != rhi::handles::INVALID_SHADER)        device_->DestroyShader(classify_shader_);
    if (emit_vertices_shader_ != rhi::handles::INVALID_SHADER)   device_->DestroyShader(emit_vertices_shader_);
    if (emit_faces_x_shader_ != rhi::handles::INVALID_SHADER)    device_->DestroyShader(emit_faces_x_shader_);
    if (emit_faces_y_shader_ != rhi::handles::INVALID_SHADER)    device_->DestroyShader(emit_faces_y_shader_);
    if (emit_faces_z_shader_ != rhi::handles::INVALID_SHADER)    device_->DestroyShader(emit_faces_z_shader_);
    if (write_indirect_shader_ != rhi::handles::INVALID_SHADER)  device_->DestroyShader(write_indirect_shader_);

    classify_pipeline_        = rhi::handles::INVALID_PIPELINE;
    emit_vertices_pipeline_   = rhi::handles::INVALID_PIPELINE;
    emit_faces_x_pipeline_    = rhi::handles::INVALID_PIPELINE;
    emit_faces_y_pipeline_    = rhi::handles::INVALID_PIPELINE;
    emit_faces_z_pipeline_    = rhi::handles::INVALID_PIPELINE;
    write_indirect_pipeline_  = rhi::handles::INVALID_PIPELINE;
    classify_shader_        = rhi::handles::INVALID_SHADER;
    emit_vertices_shader_   = rhi::handles::INVALID_SHADER;
    emit_faces_x_shader_    = rhi::handles::INVALID_SHADER;
    emit_faces_y_shader_    = rhi::handles::INVALID_SHADER;
    emit_faces_z_shader_    = rhi::handles::INVALID_SHADER;
    write_indirect_shader_  = rhi::handles::INVALID_SHADER;
    classify_layout_      = rhi::handles::INVALID_PIPELINE_LAYOUT;
    emit_vertices_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    emit_faces_layout_    = rhi::handles::INVALID_PIPELINE_LAYOUT;
    write_indirect_layout_ = rhi::handles::INVALID_PIPELINE_LAYOUT;
    classify_set_layout_        = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    emit_vertices_set_layout_   = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    emit_faces_set_layout_      = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    write_indirect_set_layout_  = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    pipelines_created_ = false;
}

void GPUMesher::CreateSDFPipelines() {
    if (sdf_pipelines_created_ || !device_) return;

    using namespace rhi;

    // Descriptor set layout for fill_scalar_from_sdf:
    //   buffer(0):  SurfaceNetsSDFUniforms
    //   buffer(1):  scalar_volume (f32[n³], write)
    //   texture(0..2): GlobalSDF cascades (access::sample)
    //
    // 5 bindings — no dual_id or counters (those go through the 9.3a
    // classify_cells kernel which has its own descriptor set layout).
    DescriptorSetLayoutBinding b[5] = {
        {0, DescriptorType::UniformBuffer,  1, ShaderStage::Compute, nullptr},
        {1, DescriptorType::StorageBuffer,  1, ShaderStage::Compute, nullptr},
        {0, DescriptorType::SampledImage,   1, ShaderStage::Compute, nullptr},
        {1, DescriptorType::SampledImage,   1, ShaderStage::Compute, nullptr},
        {2, DescriptorType::SampledImage,   1, ShaderStage::Compute, nullptr},
    };
    {
        DescriptorSetLayoutDesc desc{};
        desc.bindingCount = 5;
        desc.bindings = b;
        fill_scalar_set_layout_ = device_->CreateDescriptorSetLayout(desc);
    }

    {
        PipelineLayoutDesc desc{};
        desc.setLayoutCount = 1;
        desc.setLayouts = &fill_scalar_set_layout_;
        fill_scalar_layout_ = device_->CreatePipelineLayout(desc);
    }

    auto src = LoadShaderSource("SurfaceNetsGPUSDF");
    if (src.empty()) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] SurfaceNetsGPUSDF.metal not found\n";
        DestroySDFPipelines();
        return;
    }

    fill_scalar_shader_ = device_->CreateShader(
        src.data(), src.size(), ShaderStage::Compute, "fill_scalar_from_sdf");
    if (fill_scalar_shader_ == handles::INVALID_SHADER) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] fill_scalar_from_sdf compile failed\n";
        DestroySDFPipelines();
        return;
    }

    ComputePipelineDesc cp_desc{};
    cp_desc.computeShader  = fill_scalar_shader_;
    cp_desc.layout         = fill_scalar_layout_;
    cp_desc.threadGroupSize = math::u32v3{4, 4, 4};
    fill_scalar_pipeline_ = device_->CreateComputePipeline(cp_desc);

    if (fill_scalar_pipeline_ == handles::INVALID_PIPELINE) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] fill_scalar_from_sdf pipeline creation failed\n";
        DestroySDFPipelines();
        return;
    }

    sdf_pipelines_created_ = true;
}

void GPUMesher::DestroySDFPipelines() {
    if (!device_) { sdf_pipelines_created_ = false; return; }

    if (fill_scalar_pipeline_   != rhi::handles::INVALID_PIPELINE)         device_->DestroyPipeline(fill_scalar_pipeline_);
    if (fill_scalar_shader_     != rhi::handles::INVALID_SHADER)           device_->DestroyShader(fill_scalar_shader_);
    if (fill_scalar_layout_     != rhi::handles::INVALID_PIPELINE_LAYOUT)  device_->DestroyPipelineLayout(fill_scalar_layout_);
    if (fill_scalar_set_layout_ != rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT)
        device_->DestroyDescriptorSetLayout(fill_scalar_set_layout_);

    fill_scalar_pipeline_   = rhi::handles::INVALID_PIPELINE;
    fill_scalar_shader_     = rhi::handles::INVALID_SHADER;
    fill_scalar_layout_     = rhi::handles::INVALID_PIPELINE_LAYOUT;
    fill_scalar_set_layout_ = rhi::handles::INVALID_DESCRIPTOR_SET_LAYOUT;
    sdf_pipelines_created_   = false;
}

MarchingCubesResult GPUMesher::GenerateSurfaceNets(
    const PCGField& field,
    const math::v3& bounds_min,
    const math::v3& bounds_max,
    u32 resolution,
    f32 iso_value)
{
    MarchingCubesResult empty;
    if (!IsReady()) return empty;
    if (!pipelines_created_) CreatePipelines();
    if (!pipelines_created_) return empty;
    if (resolution < 2 || resolution > 256) return empty;

    const math::v3 extent{
        bounds_max.x - bounds_min.x,
        bounds_max.y - bounds_min.y,
        bounds_max.z - bounds_min.z,
    };
    if (extent.x <= 0.0f || extent.y <= 0.0f || extent.z <= 0.0f) return empty;

    const math::v3 voxel{
        extent.x / static_cast<f32>(resolution),
        extent.y / static_cast<f32>(resolution),
        extent.z / static_cast<f32>(resolution),
    };

    const u32 n  = resolution + 1;
    const u32 n2 = n * n;
    const u32 n3 = n * n * n;
    const u32 res3 = resolution * resolution * resolution;

    // Pack uniforms
    SurfaceNetsUniforms uni{};
    uni.resolution = resolution;
    uni.n = n;
    uni.n2 = n2;
    uni.voxel_x = voxel.x; uni.voxel_y = voxel.y; uni.voxel_z = voxel.z;
    uni.origin_x = bounds_min.x; uni.origin_y = bounds_min.y; uni.origin_z = bounds_min.z;
    uni.extent_x = extent.x; uni.extent_y = extent.y; uni.extent_z = extent.z;
    uni.iso_value = iso_value;

    ScratchBuffers scratch;

    // Allocate buffers (worst-case sizes per spec §4.2)
    // Dynamic (Shared storage on Metal) so we can MapBuffer for synchronous readback.
    // Static would give us StorageModePrivate → contents() == nullptr → MapBuffer fails.
    auto make_storage_buf = [&](u64 bytes) -> rhi::ResourceHandle {
        rhi::BufferDesc desc{};
        desc.size = bytes;
        desc.bindFlags = (u32)rhi::BufferUsageFlags::Storage;
        desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        desc.usage = rhi::GPUMemoryUsage::Dynamic;
        return device_->CreateBuffer(desc);
    };

    // Uniform buffer (Dynamic so we can UpdateBufferData)
    {
        rhi::BufferDesc desc{};
        desc.size = sizeof(SurfaceNetsUniforms);
        desc.bindFlags = (u32)rhi::BufferUsageFlags::Uniform;
        desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        desc.usage = rhi::GPUMemoryUsage::Dynamic;
        scratch.uniforms = device_->CreateBuffer(desc);
    }
    // scalar_volume: Storage + TransferDst for upload
    {
        rhi::BufferDesc desc{};
        desc.size = sizeof(f32) * n3;
        desc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::TransferDst);
        desc.memoryUsage = rhi::GPUMemoryUsage::Static;
        desc.usage = rhi::GPUMemoryUsage::Static;
        scratch.scalar_volume = device_->CreateBuffer(desc);
    }
    scratch.dual_id   = make_storage_buf(sizeof(u32) * res3);
    scratch.positions = make_storage_buf(sizeof(f32) * 3 * res3);
    scratch.elements  = make_storage_buf(20u * res3);
    // emit_faces iterates grid vertices (n³ ≈ res³); each can emit up to 6
    // triangles (2 per axis × 3 axes) when all adjacent cells straddle. Worst
    // case = 6 tris × 3 idx = 18 idx per grid vertex. res³ bound is tight.
    scratch.indices   = make_storage_buf(sizeof(u32) * 18 * res3);
    // counters: Dynamic so we can UpdateBufferData (zero init)
    {
        rhi::BufferDesc desc{};
        desc.size = sizeof(u32) * 2;
        desc.bindFlags = (u32)rhi::BufferUsageFlags::Storage;
        desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
        desc.usage = rhi::GPUMemoryUsage::Dynamic;
        scratch.counters = device_->CreateBuffer(desc);
    }
    // indirect_args: Storage + Indirect
    {
        rhi::BufferDesc desc{};
        desc.size = 16u;
        desc.bindFlags = (u32)(rhi::BufferUsageFlags::Storage | rhi::BufferUsageFlags::Indirect);
        desc.memoryUsage = rhi::GPUMemoryUsage::Static;
        desc.usage = rhi::GPUMemoryUsage::Static;
        scratch.indirect_args = device_->CreateBuffer(desc);
    }

    if (scratch.uniforms       == rhi::handles::INVALID_RESOURCE ||
        scratch.scalar_volume  == rhi::handles::INVALID_RESOURCE ||
        scratch.dual_id        == rhi::handles::INVALID_RESOURCE ||
        scratch.positions      == rhi::handles::INVALID_RESOURCE ||
        scratch.elements       == rhi::handles::INVALID_RESOURCE ||
        scratch.indices        == rhi::handles::INVALID_RESOURCE ||
        scratch.counters       == rhi::handles::INVALID_RESOURCE ||
        scratch.indirect_args  == rhi::handles::INVALID_RESOURCE) {
        DestroyScratch(device_, scratch);
        return empty;
    }

    // Pass 0: CPU sample loop
    std::vector<f32> scalar(n3);
    for (u32 k = 0; k < n; ++k) {
        for (u32 j = 0; j < n; ++j) {
            for (u32 i = 0; i < n; ++i) {
                math::v3 p{
                    bounds_min.x + voxel.x * static_cast<f32>(i),
                    bounds_min.y + voxel.y * static_cast<f32>(j),
                    bounds_min.z + voxel.z * static_cast<f32>(k),
                };
                scalar[i + n * j + n2 * k] = field.SampleFloat(p);
            }
        }
    }
    device_->UpdateBufferData(scratch.scalar_volume, scalar.data(), scalar.size() * sizeof(f32));
    device_->UpdateBufferData(scratch.uniforms, &uni, sizeof(uni));

    // Zero counters
    u32 zero_counters[2] = {0u, 0u};
    device_->UpdateBufferData(scratch.counters, zero_counters, sizeof(zero_counters));

    using namespace rhi;

    // ---- Create 4 descriptor sets (one per kernel signature) ----
    auto make_ds = [&](DescriptorSetLayoutHandle set_layout,
                       const DescriptorBufferInfo* infos,
                       const DescriptorType* types,
                       u32 count) -> DescriptorSetHandle {
        DescriptorSetHandle ds = device_->CreateDescriptorSet({set_layout});
        if (ds == handles::INVALID_DESCRIPTOR_SET) return ds;
        // Build writes with per-binding info. We use stack arrays sized to the max binding count.
        WriteDescriptorSet writes[8];
        for (u32 i = 0; i < count; ++i) {
            writes[i] = {ds, i, 0, 1, types[i], nullptr, &infos[i]};
        }
        device_->UpdateDescriptorSets(count, writes);
        return ds;
    };

    DescriptorSetHandle classify_ds      = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle emit_vertices_ds = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle emit_faces_ds    = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle write_indirect_ds = handles::INVALID_DESCRIPTOR_SET;
    {
        DescriptorBufferInfo infos[4] = {
            {scratch.uniforms,      0, 0},
            {scratch.scalar_volume, 0, 0},
            {scratch.dual_id,       0, 0},
            {scratch.counters,      0, 0},
        };
        DescriptorType types[4] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer,
        };
        classify_ds = make_ds(classify_set_layout_, infos, types, 4);
    }
    {
        DescriptorBufferInfo infos[5] = {
            {scratch.uniforms,      0, 0},
            {scratch.scalar_volume, 0, 0},
            {scratch.dual_id,       0, 0},
            {scratch.positions,     0, 0},
            {scratch.elements,      0, 0},
        };
        DescriptorType types[5] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
        };
        emit_vertices_ds = make_ds(emit_vertices_set_layout_, infos, types, 5);
    }
    {
        DescriptorBufferInfo infos[5] = {
            {scratch.uniforms,      0, 0},
            {scratch.scalar_volume, 0, 0},
            {scratch.dual_id,       0, 0},
            {scratch.indices,       0, 0},
            {scratch.counters,      0, 0},
        };
        DescriptorType types[5] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
        };
        emit_faces_ds = make_ds(emit_faces_set_layout_, infos, types, 5);
    }
    {
        DescriptorBufferInfo infos[3] = {
            {scratch.uniforms,      0, 0},
            {scratch.counters,      0, 0},
            {scratch.indirect_args, 0, 0},
        };
        DescriptorType types[3] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer,
        };
        write_indirect_ds = make_ds(write_indirect_set_layout_, infos, types, 3);
    }

    if (classify_ds       == handles::INVALID_DESCRIPTOR_SET ||
        emit_vertices_ds  == handles::INVALID_DESCRIPTOR_SET ||
        emit_faces_ds     == handles::INVALID_DESCRIPTOR_SET ||
        write_indirect_ds == handles::INVALID_DESCRIPTOR_SET) {
        if (classify_ds       != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(classify_ds);
        if (emit_vertices_ds  != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(emit_vertices_ds);
        if (emit_faces_ds     != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(emit_faces_ds);
        if (write_indirect_ds != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(write_indirect_ds);
        DestroyScratch(device_, scratch);
        return empty;
    }

    // ---- Command buffer + dispatch ----
    CommandBufferHandle cmd_handle = device_->CreateCommandBuffer(CommandQueueType::Compute);
    if (cmd_handle == handles::INVALID_COMMAND_BUFFER) {
        device_->DestroyDescriptorSet(classify_ds);
        device_->DestroyDescriptorSet(emit_vertices_ds);
        device_->DestroyDescriptorSet(emit_faces_ds);
        device_->DestroyDescriptorSet(write_indirect_ds);
        DestroyScratch(device_, scratch);
        return empty;
    }
    // ODR workaround (see GlobalSDF.cpp DebugFill): bypass the global singleton.
#if defined(__EMSCRIPTEN__)
    RHICommandBuffer* cmd = rhi::GetCommandBuffer(cmd_handle);
#else
    RHICommandBuffer* cmd = nullptr;
#if defined(__APPLE__)
    auto* metal_dev = dynamic_cast<MetalDevice*>(device_);
    cmd = metal_dev ? metal_dev->GetCommandBuffer(cmd_handle) : nullptr;
#endif
#endif
    if (!cmd) {
        device_->DestroyDescriptorSet(classify_ds);
        device_->DestroyDescriptorSet(emit_vertices_ds);
        device_->DestroyDescriptorSet(emit_faces_ds);
        device_->DestroyDescriptorSet(write_indirect_ds);
        DestroyScratch(device_, scratch);
        return empty;
    }

    cmd->Begin();

    const u32 res_groups = (resolution + 3) / 4;
    const u32 n_groups    = (n + 3) / 4;

    // Pass 1: classify_cells
    {
        cmd->BindComputePipeline(classify_pipeline_);
        DescriptorSetHandle ds = classify_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, classify_layout_, 0, 1, &ds, 0, nullptr);
        cmd->Dispatch(res_groups, res_groups, res_groups);
    }
    // Pass 2: emit_vertices
    {
        cmd->BindComputePipeline(emit_vertices_pipeline_);
        DescriptorSetHandle ds = emit_vertices_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_vertices_layout_, 0, 1, &ds, 0, nullptr);
        cmd->Dispatch(res_groups, res_groups, res_groups);
    }
    // Pass 3: emit_faces_x / y / z (share emit_faces_ds)
    {
        cmd->BindComputePipeline(emit_faces_x_pipeline_);
        DescriptorSetHandle ds = emit_faces_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_faces_layout_, 0, 1, &ds, 0, nullptr);
        cmd->Dispatch(n_groups, n_groups, n_groups);
    }
    {
        cmd->BindComputePipeline(emit_faces_y_pipeline_);
        DescriptorSetHandle ds = emit_faces_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_faces_layout_, 0, 1, &ds, 0, nullptr);
        cmd->Dispatch(n_groups, n_groups, n_groups);
    }
    {
        cmd->BindComputePipeline(emit_faces_z_pipeline_);
        DescriptorSetHandle ds = emit_faces_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_faces_layout_, 0, 1, &ds, 0, nullptr);
        cmd->Dispatch(n_groups, n_groups, n_groups);
    }
    // Pass 4: write_indirect_args
    {
        cmd->BindComputePipeline(write_indirect_pipeline_);
        DescriptorSetHandle ds = write_indirect_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, write_indirect_layout_, 0, 1, &ds, 0, nullptr);
        cmd->Dispatch(1, 1, 1);
    }

    cmd->End();

    QueueSubmitInfo submit{};
    submit.cmdBuffer = cmd_handle;
    device_->Submit(submit);
    cmd->WaitForCompletion();  // synchronous readback (spec §5) — scopes stall to this cmd buffer

    // ---- Readback ----
    MarchingCubesResult result;

    // Read counters (u32[2]) to size the position/index readback.
    u32 counters[2] = {0u, 0u};
    if (void* mapped = device_->MapBuffer(scratch.counters, 0, sizeof(counters))) {
        std::memcpy(counters, mapped, sizeof(counters));
        device_->UnmapBuffer(scratch.counters);
    }
    const u32 vert_count = counters[0];
    const u32 idx_count  = counters[1];

    if (vert_count == 0u || idx_count == 0u || vert_count > res3 || idx_count > 18u * res3) {
        // Empty surface (e.g. iso_value out of range) or corrupted counters.
        device_->DestroyDescriptorSet(classify_ds);
        device_->DestroyDescriptorSet(emit_vertices_ds);
        device_->DestroyDescriptorSet(emit_faces_ds);
        device_->DestroyDescriptorSet(write_indirect_ds);
        device_->DestroyCommandBuffer(cmd_handle);
        DestroyScratch(device_, scratch);
        return empty;
    }

    result.positions.resize(vert_count * 3);
    result.normals.resize  (vert_count * 3);
    result.uvs.resize      (vert_count * 2);
    result.indices.resize  (idx_count);

    bool readback_ok = true;
    // Read positions.
    if (void* mapped = device_->MapBuffer(scratch.positions, 0, sizeof(f32) * 3 * vert_count)) {
        std::memcpy(result.positions.data(), mapped, sizeof(f32) * 3 * vert_count);
        device_->UnmapBuffer(scratch.positions);
    } else {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] MapBuffer failed for positions\n";
        readback_ok = false;
    }

    // Read elements (20B each), unpack into normals + uvs.
    constexpr f32 INV_INTERVALS = 2.0f / 65535.0f;
    {
        std::vector<u8> elems(20u * vert_count);
        if (void* mapped = device_->MapBuffer(scratch.elements, 0, 20u * vert_count)) {
            std::memcpy(elems.data(), mapped, 20u * vert_count);
            device_->UnmapBuffer(scratch.elements);
        } else {
            PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] MapBuffer failed for elements\n";
            readback_ok = false;
        }
        for (u32 v = 0; v < vert_count; ++v) {
            const u8* p = elems.data() + v * 20u;
            u16 n0, n1;
            std::memcpy(&n0, p + 4, 2);
            std::memcpy(&n1, p + 6, 2);
            const u8 sign_byte = p[3];  // top byte of ColorTSign
            const f32 nx = static_cast<f32>(n0) * INV_INTERVALS - 1.f;
            const f32 ny = static_cast<f32>(n1) * INV_INTERVALS - 1.f;
            const f32 nz_sign = (sign_byte & 0x02) ? 1.f : -1.f;
            const f32 nz_sq = std::max(0.f, 1.f - nx * nx - ny * ny);
            const f32 nz = std::copysign(std::sqrt(nz_sq), nz_sign);
            result.normals[v * 3 + 0] = nx;
            result.normals[v * 3 + 1] = ny;
            result.normals[v * 3 + 2] = nz;
            std::memcpy(&result.uvs[v * 2 + 0], p + 12, 4);
            std::memcpy(&result.uvs[v * 2 + 1], p + 16, 4);
        }
    }

    // Read indices.
    if (void* mapped = device_->MapBuffer(scratch.indices, 0, sizeof(u32) * idx_count)) {
        std::memcpy(result.indices.data(), mapped, sizeof(u32) * idx_count);
        device_->UnmapBuffer(scratch.indices);
    } else {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] MapBuffer failed for indices\n";
        readback_ok = false;
    }

    if (!readback_ok) {
        PRIMAL_LOG_STREAM(Error, "Engine") << "[GPUMesher] GPU readback partially failed; returning empty result\n";
        device_->DestroyDescriptorSet(classify_ds);
        device_->DestroyDescriptorSet(emit_vertices_ds);
        device_->DestroyDescriptorSet(emit_faces_ds);
        device_->DestroyDescriptorSet(write_indirect_ds);
        device_->DestroyCommandBuffer(cmd_handle);
        DestroyScratch(device_, scratch);
        return empty;
    }

    // ---- Cleanup ----
    device_->DestroyDescriptorSet(classify_ds);
    device_->DestroyDescriptorSet(emit_vertices_ds);
    device_->DestroyDescriptorSet(emit_faces_ds);
    device_->DestroyDescriptorSet(write_indirect_ds);
    device_->DestroyCommandBuffer(cmd_handle);
    DestroyScratch(device_, scratch);

    return result;
}

bool GPUMesher::GenerateSurfaceNetsFromGlobalSDF(
    const prism::graphics::nanite::GlobalSDF& sdf,
    const math::v3& bounds_min,
    const math::v3& bounds_max,
    u32 resolution,
    f32 iso_value,
    prism::graphics::StreamingMesh& target)
{
    if (!IsReady()) return false;
    if (!pipelines_created_) CreatePipelines();
    if (!pipelines_created_) return false;
    if (!sdf_pipelines_created_) CreateSDFPipelines();
    if (!sdf_pipelines_created_) return false;
    if (!target.IsValid()) return false;
    if (resolution < 2 || resolution > 256) return false;

    const math::v3 extent{
        bounds_max.x - bounds_min.x,
        bounds_max.y - bounds_min.y,
        bounds_max.z - bounds_min.z,
    };
    if (extent.x <= 0.0f || extent.y <= 0.0f || extent.z <= 0.0f) return false;

    const math::v3 voxel{
        extent.x / static_cast<f32>(resolution),
        extent.y / static_cast<f32>(resolution),
        extent.z / static_cast<f32>(resolution),
    };
    const u32 n  = resolution + 1;
    const u32 n2 = n * n;
    const u32 n3 = n * n * n;
    const u32 res3 = resolution * resolution * resolution;

    // Pack SDF uniforms. Must match SurfaceNetsSDFUniforms in
    // SurfaceNetsGPUSDF.metal:32-47 (base 9.3a fields + cascade data).
    SurfaceNetsSDFUniforms uni{};
    uni.resolution = resolution; uni.n = n; uni.n2 = n2;
    uni.voxel_x = voxel.x; uni.voxel_y = voxel.y; uni.voxel_z = voxel.z;
    uni.origin_x = bounds_min.x; uni.origin_y = bounds_min.y; uni.origin_z = bounds_min.z;
    uni.extent_x = extent.x; uni.extent_y = extent.y; uni.extent_z = extent.z;
    uni.iso_value = iso_value;
    uni.pad0 = uni.pad1 = uni.pad2 = 0u;

    // Populate cascade data. Cascades are cubic — extent.x is representative.
    // If config has fewer than 3 cascades, the remaining slots stay zero-initialized
    // and the shader's in_cascade check returns false for them (safe).
    const auto& cfg = sdf.GetConfig();
    for (u32 i = 0; i < cfg.cascade_count && i < 3; ++i) {
        const auto& c = sdf.GetCascade(i);
        uni.SdfOrigins[i]      = math::v4{c.origin.x, c.origin.y, c.origin.z, 0.0f};
        uni.SdfVoxelSizes[i]   = c.voxel_size;
        uni.SdfExtents[i]      = c.extent.x;
        uni.SdfResolutions[i]  = c.resolution;
    }

    // Zero counters (atomic counter must start at 0). Target owns this buffer.
    u32 zero_counters[2] = {0u, 0u};
    device_->UpdateBufferData(target.counters, zero_counters, sizeof(zero_counters));

    // Persistent transient buffers (uni / scalar / dual_id). Previously these
    // were allocated fresh every call, which caused pool churn that destabilized
    // hazard tracking after ~55 frames and corrupted scalar_buf with NaN. Now
    // we cache them across frames (same resolution) — caller waits for GPU
    // completion before returning, so no cross-frame read/write race.
    if (cached_resolution_ != resolution ||
        cached_uni_buf_     == rhi::handles::INVALID_RESOURCE ||
        cached_scalar_buf_  == rhi::handles::INVALID_RESOURCE ||
        cached_dual_id_buf_ == rhi::handles::INVALID_RESOURCE) {
        // Resolution changed (or first call) — reallocate.
        if (cached_uni_buf_     != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(cached_uni_buf_);
        if (cached_scalar_buf_  != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(cached_scalar_buf_);
        if (cached_dual_id_buf_ != rhi::handles::INVALID_RESOURCE) device_->DestroyBuffer(cached_dual_id_buf_);
        cached_uni_buf_     = rhi::handles::INVALID_RESOURCE;
        cached_scalar_buf_  = rhi::handles::INVALID_RESOURCE;
        cached_dual_id_buf_ = rhi::handles::INVALID_RESOURCE;

        auto make_storage_buf = [&](u64 bytes) -> rhi::ResourceHandle {
            rhi::BufferDesc desc{};
            desc.size = bytes;
            desc.bindFlags = (u32)rhi::BufferUsageFlags::Storage;
            desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
            desc.usage = rhi::GPUMemoryUsage::Dynamic;
            return device_->CreateBuffer(desc);
        };
        // Uniform buffer (Dynamic so we can UpdateBufferData)
        {
            rhi::BufferDesc desc{};
            desc.size = sizeof(SurfaceNetsSDFUniforms);
            desc.bindFlags = (u32)rhi::BufferUsageFlags::Uniform;
            desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
            desc.usage = rhi::GPUMemoryUsage::Dynamic;
            cached_uni_buf_ = device_->CreateBuffer(desc);
        }
        cached_dual_id_buf_ = make_storage_buf(sizeof(u32) * res3);
        cached_scalar_buf_  = make_storage_buf(sizeof(f32) * n3);

        if (cached_uni_buf_     == rhi::handles::INVALID_RESOURCE ||
            cached_dual_id_buf_ == rhi::handles::INVALID_RESOURCE ||
            cached_scalar_buf_  == rhi::handles::INVALID_RESOURCE) {
            return false;
        }
        cached_resolution_ = resolution;
    }

    const rhi::ResourceHandle uni_buf     = cached_uni_buf_;
    const rhi::ResourceHandle dual_id_buf = cached_dual_id_buf_;
    const rhi::ResourceHandle scalar_buf  = cached_scalar_buf_;

    device_->UpdateBufferData(uni_buf, &uni, sizeof(uni));

    using namespace rhi;

    // ---- Create 5 descriptor sets ----
    //
    // fill_scalar_ds: 2 buffers + 3 textures (uses fill_scalar_set_layout_)
    //   binding 0: UniformBuffer  uni_buf
    //   binding 1: StorageBuffer  scalar_buf (write)
    //   binding 0: SampledImage   cascade[0].sdf_texture
    //   binding 1: SampledImage   cascade[1].sdf_texture
    //   binding 2: SampledImage   cascade[2].sdf_texture
    //   (Metal uses separate binding namespaces for buffer vs texture — same
    //   binding number with different DescriptorType is unambiguous, see
    //   MetalDescriptorSet.cpp:66-72.)
    //
    // classify_ds: 4 buffers (uses 9.3a classify_set_layout_)
    //   0: uni_buf, 1: scalar_buf (read), 2: dual_id_buf, 3: target.counters
    //
    // emit_vertices_ds: 5 buffers (uses emit_vertices_set_layout_)
    //   0: uni_buf, 1: scalar_buf, 2: dual_id_buf, 3: target.positions, 4: target.elements
    //
    // emit_faces_ds: 5 buffers (uses emit_faces_set_layout_)
    //   0: uni_buf, 1: scalar_buf, 2: dual_id_buf, 3: target.indices, 4: target.counters
    //
    // write_indirect_ds: 3 buffers (uses write_indirect_set_layout_)
    //   0: uni_buf, 1: target.counters, 2: target.indirect_args

    auto make_buffer_ds = [&](DescriptorSetLayoutHandle set_layout,
                              const DescriptorBufferInfo* infos,
                              const DescriptorType* types,
                              u32 count) -> DescriptorSetHandle {
        DescriptorSetHandle ds = device_->CreateDescriptorSet({set_layout});
        if (ds == handles::INVALID_DESCRIPTOR_SET) return ds;
        WriteDescriptorSet writes[8];
        for (u32 i = 0; i < count; ++i) {
            writes[i] = {ds, i, 0, 1, types[i], nullptr, &infos[i]};
        }
        device_->UpdateDescriptorSets(count, writes);
        return ds;
    };

    DescriptorSetHandle fill_scalar_ds   = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle classify_ds      = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle emit_vertices_ds = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle emit_faces_ds    = handles::INVALID_DESCRIPTOR_SET;
    DescriptorSetHandle write_indirect_ds = handles::INVALID_DESCRIPTOR_SET;

    // fill_scalar_ds — Pass 0: writes scalar[] from texture3D samples.
    // Bindings: uniforms(0), scalar(1) + cascade textures(0..2).
    fill_scalar_ds = device_->CreateDescriptorSet({fill_scalar_set_layout_});
    if (fill_scalar_ds != handles::INVALID_DESCRIPTOR_SET) {
        DescriptorBufferInfo buf_infos[2] = {
            {uni_buf,        0, 0},
            {scalar_buf,     0, 0},
        };
        DescriptorType buf_types[2] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer,
        };
        WriteDescriptorSet writes[2];
        for (u32 i = 0; i < 2; ++i) {
            writes[i] = {fill_scalar_ds, i, 0, 1, buf_types[i], nullptr, &buf_infos[i]};
        }
        device_->UpdateDescriptorSets(2, writes);

        // Texture half (bindings 0..2 in texture namespace).
        DescriptorImageInfo img_infos[3];
        for (u32 i = 0; i < 3; ++i) {
            if (i < cfg.cascade_count) {
                img_infos[i].imageView   = sdf.GetCascade(i).sdf_texture;
            } else {
                img_infos[i].imageView   = handles::INVALID_RESOURCE;
            }
            img_infos[i].sampler    = handles::INVALID_SAMPLER;
            img_infos[i].imageLayout = ResourceState::ShaderResource;
        }
        WriteDescriptorSet tex_writes[3];
        for (u32 i = 0; i < 3; ++i) {
            tex_writes[i] = {fill_scalar_ds, i, 0, 1, DescriptorType::SampledImage, &img_infos[i], nullptr};
        }
        device_->UpdateDescriptorSets(3, tex_writes);
    }

    // classify_ds — Pass 1: 9.3a classify_cells kernel reads scalar[] and
    // writes dual_id + atomic counter. Uses 9.3a classify_set_layout_.
    {
        DescriptorBufferInfo infos[4] = {
            {uni_buf,        0, 0},
            {scalar_buf,     0, 0},
            {dual_id_buf,    0, 0},
            {target.counters, 0, 0},
        };
        DescriptorType types[4] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer,
        };
        classify_ds = make_buffer_ds(classify_set_layout_, infos, types, 4);
    }

    // emit_vertices_ds
    {
        DescriptorBufferInfo infos[5] = {
            {uni_buf,          0, 0},
            {scalar_buf,       0, 0},
            {dual_id_buf,      0, 0},
            {target.positions, 0, 0},
            {target.elements,  0, 0},
        };
        DescriptorType types[5] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
        };
        emit_vertices_ds = make_buffer_ds(emit_vertices_set_layout_, infos, types, 5);
    }
    // emit_faces_ds
    {
        DescriptorBufferInfo infos[5] = {
            {uni_buf,         0, 0},
            {scalar_buf,      0, 0},
            {dual_id_buf,     0, 0},
            {target.indices,  0, 0},
            {target.counters, 0, 0},
        };
        DescriptorType types[5] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer, DescriptorType::StorageBuffer,
        };
        emit_faces_ds = make_buffer_ds(emit_faces_set_layout_, infos, types, 5);
    }
    // write_indirect_ds
    {
        DescriptorBufferInfo infos[3] = {
            {uni_buf,             0, 0},
            {target.counters,     0, 0},
            {target.indirect_args, 0, 0},
        };
        DescriptorType types[3] = {
            DescriptorType::UniformBuffer,
            DescriptorType::StorageBuffer,
            DescriptorType::StorageBuffer,
        };
        write_indirect_ds = make_buffer_ds(write_indirect_set_layout_, infos, types, 3);
    }

    if (fill_scalar_ds   == handles::INVALID_DESCRIPTOR_SET ||
        classify_ds      == handles::INVALID_DESCRIPTOR_SET ||
        emit_vertices_ds  == handles::INVALID_DESCRIPTOR_SET ||
        emit_faces_ds     == handles::INVALID_DESCRIPTOR_SET ||
        write_indirect_ds == handles::INVALID_DESCRIPTOR_SET) {
        if (fill_scalar_ds   != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(fill_scalar_ds);
        if (classify_ds       != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(classify_ds);
        if (emit_vertices_ds  != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(emit_vertices_ds);
        if (emit_faces_ds     != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(emit_faces_ds);
        if (write_indirect_ds != handles::INVALID_DESCRIPTOR_SET) device_->DestroyDescriptorSet(write_indirect_ds);
        // Cached buffers (uni/dual_id/scalar) are NOT destroyed here — they're
        // persistent across frames. Caller can retry with same buffers.
        return false;
    }

    // ---- Command buffer + dispatch ----
    // Graphics queue (not Compute) so SurfaceNets shares the same Metal queue
    // as the subsequent DrawIndirect render cmd buffer. Metal guarantees
    // same-queue submission ordering, which protects the streaming mesh
    // buffers from cross-queue read/write races without needing explicit
    // fences or triple-buffering (cross-queue runs in parallel → no implicit
    // sync). See memory: streaming-mesh-cross-frame-hazard.md.
    CommandBufferHandle cmd_handle = device_->CreateCommandBuffer(CommandQueueType::Graphics);
    if (cmd_handle == handles::INVALID_COMMAND_BUFFER) {
        device_->DestroyDescriptorSet(fill_scalar_ds);
        device_->DestroyDescriptorSet(classify_ds);
        device_->DestroyDescriptorSet(emit_vertices_ds);
        device_->DestroyDescriptorSet(emit_faces_ds);
        device_->DestroyDescriptorSet(write_indirect_ds);
        return false;
    }
    // ODR workaround: see GlobalSDF.cpp DebugFill for details. Test binaries
    // link both libEngine.a (static) and libEngineDLL.dylib, so the global
    // CommandBufferManager singleton has two instances — dylib registers,
    // static reads, lookup returns nullptr, Begin() segfaults. MetalDevice's
    // own allocator is singleton-free.
#if defined(__EMSCRIPTEN__)
    RHICommandBuffer* cmd = rhi::GetCommandBuffer(cmd_handle);
#else
    RHICommandBuffer* cmd = nullptr;
#if defined(__APPLE__)
    auto* metal_dev = dynamic_cast<MetalDevice*>(device_);
    cmd = metal_dev ? metal_dev->GetCommandBuffer(cmd_handle) : nullptr;
#endif
#endif
    if (!cmd) {
        device_->DestroyDescriptorSet(fill_scalar_ds);
        device_->DestroyDescriptorSet(classify_ds);
        device_->DestroyDescriptorSet(emit_vertices_ds);
        device_->DestroyDescriptorSet(emit_faces_ds);
        device_->DestroyDescriptorSet(write_indirect_ds);
        device_->DestroyCommandBuffer(cmd_handle);
        return false;
    }

    cmd->Begin();

    const u32 res_groups = (resolution + 3) / 4;
    const u32 n_groups   = (n + 3) / 4;

    // Pass 0: fill_scalar_from_sdf — 1 texture3D sample per grid vertex
    // (n³ threads). Writes scalar[] which all subsequent passes read.
    {
        cmd->BindComputePipeline(fill_scalar_pipeline_);
        DescriptorSetHandle ds = fill_scalar_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, fill_scalar_layout_,
                                0, 1, &ds, 0, nullptr);
        cmd->Dispatch(n_groups, n_groups, n_groups);
    }
    // Barrier: fill_scalar writes scalar[]; classify_cells reads it.
    cmd->MemoryBarrier(
        PipelineStage::ComputeShader, PipelineStage::ComputeShader,
        AccessFlag::ShaderWrite, AccessFlag::ShaderRead);
    // Pass 1: classify_cells (9.3a kernel) — reads scalar[], writes dual_id + atomic counter.
    {
        cmd->BindComputePipeline(classify_pipeline_);
        DescriptorSetHandle ds = classify_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, classify_layout_,
                                0, 1, &ds, 0, nullptr);
        cmd->Dispatch(res_groups, res_groups, res_groups);
    }
    // Barrier: classify writes scalar_buf + dual_id_buf; emit_vertices reads them.
    // Metal does NOT insert implicit barriers between compute dispatches within
    // the same encoder. Without this, Pass 2 can read stale scalar_buf values
    // (random garbage on first frame, previous frame's data on subsequent
    // frames), producing non-deterministic vertex emission that flickers even
    // when the input SDF is bit-stable. See memory: streaming-mesh stability.
    cmd->MemoryBarrier(
        PipelineStage::ComputeShader, PipelineStage::ComputeShader,
        AccessFlag::ShaderWrite, AccessFlag::ShaderRead);
    // Pass 2: emit_vertices (9.3a pipeline, reads scalar buf written by Pass 1)
    {
        cmd->BindComputePipeline(emit_vertices_pipeline_);
        DescriptorSetHandle ds = emit_vertices_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_vertices_layout_,
                                0, 1, &ds, 0, nullptr);
        cmd->Dispatch(res_groups, res_groups, res_groups);
    }
    // Barrier: emit_vertices writes positions, elements, dual_id_buf, counters[0];
    // emit_faces reads dual_id_buf (to map cell → vertex slot for index emission).
    cmd->MemoryBarrier(
        PipelineStage::ComputeShader, PipelineStage::ComputeShader,
        AccessFlag::ShaderWrite, AccessFlag::ShaderRead);
    // Pass 3: emit_faces_{x,y,z} (3 dispatches sharing emit_faces_ds)
    {
        cmd->BindComputePipeline(emit_faces_x_pipeline_);
        DescriptorSetHandle ds = emit_faces_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_faces_layout_,
                                0, 1, &ds, 0, nullptr);
        cmd->Dispatch(n_groups, n_groups, n_groups);
    }
    {
        cmd->BindComputePipeline(emit_faces_y_pipeline_);
        DescriptorSetHandle ds = emit_faces_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_faces_layout_,
                                0, 1, &ds, 0, nullptr);
        cmd->Dispatch(n_groups, n_groups, n_groups);
    }
    {
        cmd->BindComputePipeline(emit_faces_z_pipeline_);
        DescriptorSetHandle ds = emit_faces_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, emit_faces_layout_,
                                0, 1, &ds, 0, nullptr);
        cmd->Dispatch(n_groups, n_groups, n_groups);
    }
    // Barrier: emit_faces atomic-writes counters[1]; write_indirect_args reads
    // counters[1] non-atomically. Without this, vertexCount in indirect_args
    // can be a partial/stale value, causing DrawIndirect to issue wrong number
    // of invocations and the shader's indices[vid] lookup to read garbage.
    cmd->MemoryBarrier(
        PipelineStage::ComputeShader, PipelineStage::ComputeShader,
        AccessFlag::ShaderWrite, AccessFlag::ShaderRead);
    // Pass 4: write_indirect_args
    {
        cmd->BindComputePipeline(write_indirect_pipeline_);
        DescriptorSetHandle ds = write_indirect_ds;
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, write_indirect_layout_,
                                0, 1, &ds, 0, nullptr);
        cmd->Dispatch(1, 1, 1);
    }

    cmd->End();

    QueueSubmitInfo submit{};
    submit.cmdBuffer = cmd_handle;
    device_->Submit(submit);
    cmd->WaitForCompletion();  // ensure counters are valid for caller readback

    // ---- Cleanup transient resources ----
    // Note: target's buffers (positions, elements, indices, counters,
    // indirect_args) are caller-owned — NOT destroyed here.
    // uni_buf / dual_id_buf / scalar_buf are persistent (cached_*_) — kept for
    // reuse next frame. Eliminating per-frame pool churn fixes the frame-55+
    // NaN corruption that stemmed from pool aliasing / hazard tracking issues.
    device_->DestroyDescriptorSet(fill_scalar_ds);
    device_->DestroyDescriptorSet(classify_ds);
    device_->DestroyDescriptorSet(emit_vertices_ds);
    device_->DestroyDescriptorSet(emit_faces_ds);
    device_->DestroyDescriptorSet(write_indirect_ds);
    device_->DestroyCommandBuffer(cmd_handle);

    return true;
}

} // namespace prism::graphics::pcg
