#include "RHIGpuMesh.h"
#include "RHICommand.h"
#include "Graphics/Utilities/CommandGpuTiming.h"
#include <cstring>
#include <iostream>
#include <utility>
#include "Engine/Common/CoreLogStream.h"

namespace prism::graphics::rhi
{
    RHIGpuMesh::RHIGpuMesh(RHIGpuMesh&& other) noexcept
        : device_(other.device_)
        , registration_(other.registration_)
        , ready_(std::exchange(other.ready_, false))
        , pending_upload_(std::move(other.pending_upload_))
        , position_buffer_(other.position_buffer_)
        , element_buffer_(other.element_buffer_)
        , index_buffer_(other.index_buffer_)
        , meshlet_buffer_(other.meshlet_buffer_)
        , meshlet_vertices_buffer_(other.meshlet_vertices_buffer_)
        , meshlet_triangles_buffer_(other.meshlet_triangles_buffer_)
        , sdf_texture_(other.sdf_texture_)
        , voxel_texture_(other.voxel_texture_)
        , vector_field_texture_(other.vector_field_texture_)
        , card_bake_(std::move(other.card_bake_))
        , index_count_(other.index_count_)
        , vertex_count_(other.vertex_count_)
        , meshlet_count_(other.meshlet_count_)
    {
        memcpy(sdf_resolution_, other.sdf_resolution_, sizeof(sdf_resolution_));
        memcpy(vector_field_resolution_, other.vector_field_resolution_, sizeof(vector_field_resolution_));

        other.device_ = nullptr;
        other.position_buffer_ = handles::INVALID_RESOURCE;
        other.element_buffer_ = handles::INVALID_RESOURCE;
        other.index_buffer_ = handles::INVALID_RESOURCE;
        other.meshlet_buffer_ = handles::INVALID_RESOURCE;
        other.meshlet_vertices_buffer_ = handles::INVALID_RESOURCE;
        other.meshlet_triangles_buffer_ = handles::INVALID_RESOURCE;
        other.sdf_texture_ = handles::INVALID_RESOURCE;
        other.voxel_texture_ = handles::INVALID_RESOURCE;
        other.vector_field_texture_ = handles::INVALID_RESOURCE;
        other.index_count_ = 0;
        other.vertex_count_ = 0;
        other.meshlet_count_ = 0;
        memset(other.sdf_resolution_, 0, sizeof(other.sdf_resolution_));
        memset(other.vector_field_resolution_, 0, sizeof(other.vector_field_resolution_));
    }

    RHIGpuMesh& RHIGpuMesh::operator=(RHIGpuMesh&& other) noexcept
    {
        if (this != &other)
        {
            Destroy();

            device_ = other.device_;
            registration_ = other.registration_;
            ready_ = std::exchange(other.ready_, false);
            pending_upload_ = std::move(other.pending_upload_);
            position_buffer_ = other.position_buffer_;
            element_buffer_ = other.element_buffer_;
            index_buffer_ = other.index_buffer_;
            meshlet_buffer_ = other.meshlet_buffer_;
            meshlet_vertices_buffer_ = other.meshlet_vertices_buffer_;
            meshlet_triangles_buffer_ = other.meshlet_triangles_buffer_;
            sdf_texture_ = other.sdf_texture_;
            voxel_texture_ = other.voxel_texture_;
            vector_field_texture_ = other.vector_field_texture_;
            card_bake_ = std::move(other.card_bake_);
            index_count_ = other.index_count_;
            vertex_count_ = other.vertex_count_;
            meshlet_count_ = other.meshlet_count_;
            memcpy(sdf_resolution_, other.sdf_resolution_, sizeof(sdf_resolution_));
            memcpy(vector_field_resolution_, other.vector_field_resolution_, sizeof(vector_field_resolution_));
            memcpy(bounds_min_, other.bounds_min_, sizeof(bounds_min_));
            memcpy(bounds_max_, other.bounds_max_, sizeof(bounds_max_));

            other.device_ = nullptr;
            other.position_buffer_ = handles::INVALID_RESOURCE;
            other.element_buffer_ = handles::INVALID_RESOURCE;
            other.index_buffer_ = handles::INVALID_RESOURCE;
            other.meshlet_buffer_ = handles::INVALID_RESOURCE;
            other.meshlet_vertices_buffer_ = handles::INVALID_RESOURCE;
            other.meshlet_triangles_buffer_ = handles::INVALID_RESOURCE;
            other.sdf_texture_ = handles::INVALID_RESOURCE;
            other.voxel_texture_ = handles::INVALID_RESOURCE;
            other.vector_field_texture_ = handles::INVALID_RESOURCE;
            other.index_count_ = 0;
            other.vertex_count_ = 0;
            other.meshlet_count_ = 0;
            memset(other.sdf_resolution_, 0, sizeof(other.sdf_resolution_));
            memset(other.vector_field_resolution_, 0, sizeof(other.vector_field_resolution_));
            memset(other.bounds_min_, 0, sizeof(other.bounds_min_));
            memset(other.bounds_max_, 0, sizeof(other.bounds_max_));
        }
        return *this;
    }

    RHIGpuMesh::~RHIGpuMesh()
    {
        Destroy();
    }

    void RHIGpuMesh::ReleaseAfterIdle(RHIDeviceBase& owner)
    {
        // A device may have been recreated at the same address.
        if (device_ != &owner || !registration_ || g_deviceManager.GetDevice(registration_) != device_)
            return;
        if (pending_upload_) {
            owner.DestroyCommandBuffer(pending_upload_->command);
            if (pending_upload_->timestamps != handles::INVALID_QUERY_POOL)
                owner.DestroyQueryPool(pending_upload_->timestamps);
            for (auto buffer : pending_upload_->staging) owner.DestroyBuffer(buffer);
        }
        for (auto h : {position_buffer_, element_buffer_, index_buffer_, meshlet_buffer_,
                       meshlet_vertices_buffer_, meshlet_triangles_buffer_})
            if (h != handles::INVALID_RESOURCE) owner.DestroyBuffer(h);
        for (auto h : {sdf_texture_, voxel_texture_, vector_field_texture_})
            if (h != handles::INVALID_RESOURCE) owner.DestroyTexture(h);
        Destroy();
    }

    void RHIGpuMesh::Destroy()
    {
        // Destruction alone does not prove that the device is live or the GPU is idle.
        ready_ = false;
        pending_upload_.reset();
        registration_ = 0;
        position_buffer_ = handles::INVALID_RESOURCE;
        element_buffer_ = handles::INVALID_RESOURCE;
        index_buffer_ = handles::INVALID_RESOURCE;
        meshlet_buffer_ = handles::INVALID_RESOURCE;
        meshlet_vertices_buffer_ = handles::INVALID_RESOURCE;
        meshlet_triangles_buffer_ = handles::INVALID_RESOURCE;
        sdf_texture_ = handles::INVALID_RESOURCE;
        voxel_texture_ = handles::INVALID_RESOURCE;
        vector_field_texture_ = handles::INVALID_RESOURCE;
        device_ = nullptr;
        index_count_ = 0;
        vertex_count_ = 0;
        meshlet_count_ = 0;
        card_bake_.cards.clear();
        card_bake_.surfels.clear();
        sdf_signed_ = 0;
        memset(sdf_resolution_, 0, sizeof(sdf_resolution_));
        memset(vector_field_resolution_, 0, sizeof(vector_field_resolution_));
        memset(bounds_min_, 0, sizeof(bounds_min_));
        memset(bounds_max_, 0, sizeof(bounds_max_));
    }

    // A Vulkan mesh owns one graphics submission. Other backends still
    // submit each staging copy separately (Dawn writes buffers directly).
    class RHIGpuMesh::MeshUpload {
    public:
        explicit MeshUpload(RHIGpuMesh& mesh)
            : mesh_(mesh), device_(mesh.device_), batch_(device_->GetPlatform() == RHIPlatform::Vulkan) {}
        ~MeshUpload() { Release(); }

        bool Buffer(const void* data, u64 size, ResourceHandle& out_buffer, BufferUsageFlags usage, const char* name);
        bool Texture3D(const void* data, u32 width, u32 height, u32 depth, DataFormat format, ResourceHandle& out_texture, const char* name);

        bool Flush() {
            if (!cmd_) return true;
            if (batch_) {
                // InsertBarrier only handles images on Vulkan. Geometry
                // also feeds copies into the shared draw buffers.
                cmd_->MemoryBarrier(PipelineStage::Transfer,
                    PipelineStage::AllGraphics | PipelineStage::ComputeShader | PipelineStage::Transfer,
                    AccessFlag::TransferWrite,
                    AccessFlag::IndexRead | AccessFlag::VertexAttributeRead | AccessFlag::ShaderRead | AccessFlag::TransferRead);
            }
            if (!cmd_->End()) return false;
            const bool submitted = cmd_->Submit();
            if (!submitted && batch_) return false; // Vulkan rejected the submission.
            if (!submitted || !cmd_->WaitForCompletion()) {
                // The caller drains after dropping the cache lock. Retain
                // both sides of this copy until the same device confirms idle.
                UnregisterCommandBuffer(handle_);
                mesh_.pending_upload_ = std::make_unique<PendingUpload>(handle_, std::move(staging_),
                    std::exchange(timestamps_, handles::INVALID_QUERY_POOL));
                handle_ = handles::INVALID_COMMAND_BUFFER;
                PRIMAL_LOG_STREAM(Error, "RHI") << "Mesh upload completion unknown";
                return false;
            }
            if (timestamps_ != handles::INVALID_QUERY_POOL)
                CommandGpuTiming::UploadAfterWait(*device_, timestamps_, cmd_->GetStats().gpuSubmissionTicket, "mesh");
            else if (device_->GetPlatform() == RHIPlatform::Metal && CommandGpuTiming::WholeFrameRequested())
                CommandGpuTiming{}.AfterWait(*device_, *cmd_, handle_, "upload");
            Release();
            return true;
        }

    private:
        RHICommandBuffer* BeginCopy(ResourceHandle staging) {
            if (staging_.empty() && batch_) staging_.reserve(9); // six geometry buffers and three volumes
            staging_.push_back(staging);
            if (cmd_) return cmd_;
            handle_ = device_->CreateCommandBuffer(CommandQueueType::Graphics);
            if (handle_ == handles::INVALID_COMMAND_BUFFER) return nullptr;
            cmd_ = GetCommandBuffer(handle_);
            if (!cmd_) return nullptr;
            if (batch_) {
                timestamps_ = CommandGpuTiming::AcquireUploadPool(*device_);
                if (timestamps_ != handles::INVALID_QUERY_POOL) cmd_->SetGpuCommandPool(timestamps_);
            }
            if (!cmd_->Begin()) return nullptr;
            if (batch_)
                cmd_->MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer, AccessFlag::HostWrite, AccessFlag::TransferRead);
            return cmd_;
        }

        void Release() {
            if (handle_ != handles::INVALID_COMMAND_BUFFER) device_->DestroyCommandBuffer(handle_);
            if (timestamps_ != handles::INVALID_QUERY_POOL)
                device_->ReturnUploadQueries(std::exchange(timestamps_, handles::INVALID_QUERY_POOL));
            for (auto buffer : staging_) device_->DestroyBuffer(buffer);
            handle_ = handles::INVALID_COMMAND_BUFFER;
            cmd_ = nullptr;
            staging_.clear();
        }

        RHIGpuMesh& mesh_;
        RHIDeviceBase* device_;
        bool batch_;
        CommandBufferHandle handle_ = handles::INVALID_COMMAND_BUFFER;
        RHICommandBuffer* cmd_ = nullptr;
        QueryPoolHandle timestamps_ = handles::INVALID_QUERY_POOL;
        std::vector<ResourceHandle> staging_;
    };

    bool RHIGpuMesh::Initialize(RHIDeviceBase& device, const RHIMeshAsset& asset)
    {
        Destroy();
        device_ = &device;
        registration_ = g_deviceManager.GetRegistrationId(&device);

        index_count_ = asset.num_indices;
        vertex_count_ = asset.num_vertices;
        meshlet_count_ = (u32)asset.meshlets.size();
        index_size_ = asset.index_size; // Store index size (2 or 4)

        MeshUpload upload(*this);

        // Position Buffer
        if (!asset.position_buffer.empty())
        {
            if (!upload.Buffer(asset.position_buffer.data(), asset.position_buffer.size(), position_buffer_, BufferUsageFlags::Vertex | BufferUsageFlags::Storage, "MeshPositionBuffer")) return false;
        }

        // Element Buffer
        if (!asset.element_buffer.empty())
        {
            // std::cout << "RHIGpuMesh: Creating element buffer, size=" << asset.element_buffer.size() << std::endl;
            if (!upload.Buffer(asset.element_buffer.data(), asset.element_buffer.size(), element_buffer_, BufferUsageFlags::Vertex, "MeshElementBuffer")) return false;
        } else if (!asset.vertex_pages) {
            PRIMAL_LOG_STREAM(Info, "RHI") << "RHIGpuMesh: WARNING - element_buffer is EMPTY! num_vertices=" << asset.num_vertices << ", elements_type=" << asset.elements_type << std::endl;
        }

        // Index Buffer
        if (!asset.index_buffer.empty())
        {
            if (!upload.Buffer(asset.index_buffer.data(), asset.index_buffer.size(), index_buffer_, BufferUsageFlags::Index, "MeshIndexBuffer")) return false;
        }

        // 1. Meshlet Buffer
        if (!asset.meshlets.empty())
        {
            if (!upload.Buffer(asset.meshlets.data(), asset.meshlets.size() * sizeof(RHIMeshlet), meshlet_buffer_, BufferUsageFlags::Storage, "MeshletBuffer")) return false;
            meshlet_count_ = (u32)asset.meshlets.size();
        }

        // 2. Meshlet Vertices Buffer
        if (!asset.meshlet_vertices.empty())
        {
            if (!upload.Buffer(asset.meshlet_vertices.data(), asset.meshlet_vertices.size() * sizeof(u32), meshlet_vertices_buffer_, BufferUsageFlags::Storage, "MeshletVerticesBuffer")) return false;
        }

        // 3. Meshlet Triangles Buffer
        if (!asset.meshlet_triangles.empty())
        {
            if (!upload.Buffer(asset.meshlet_triangles.data(), asset.meshlet_triangles.size() * sizeof(u8), meshlet_triangles_buffer_, BufferUsageFlags::Storage, "MeshletTrianglesBuffer")) return false;
        }

        // Initialize bounds and resolutions
        memcpy(sdf_resolution_, asset.sdf.resolution, sizeof(sdf_resolution_));
        memcpy(voxel_resolution_, asset.sdf.resolution, sizeof(voxel_resolution_));
        memcpy(vector_field_resolution_, asset.sdf.resolution, sizeof(vector_field_resolution_));

        memcpy(bounds_min_, asset.sdf.bounds_min, sizeof(bounds_min_));
        memcpy(bounds_max_, asset.sdf.bounds_max, sizeof(bounds_max_));

        // T4.2: hold the offline card bake (CPU-side; SurfaceCache consumes).
        card_bake_ = asset.card_bake;

        // T4.3: SDF distance encoding (decode contract for the detail-SDF
        // slots — see RHIMeshAsset.h RHISDFData).
        sdf_signed_ = asset.sdf.signed_encoding;

        // SDF Texture
        if (!asset.sdf.data.empty())
        {
            // T4.3: the u16 payload is pack_float<16>-encoded (unorm), NOT
            // float16 bits — R16_Float reinterpreted the raw values as halfs
            // and every sample was garbage. Upload as R16_UNorm; consumers
            // decode d = unorm * scale + offset with scale/offset from the
            // slot table (signed: 2*max_dim / -max_dim; legacy: max_dim / 0).
            if (upload.Texture3D(asset.sdf.data.data(), asset.sdf.resolution[0], asset.sdf.resolution[1], asset.sdf.resolution[2], DataFormat::R16_UNorm, sdf_texture_, "SDFTexture")) {
                sdf_resolution_[0] = asset.sdf.resolution[0];
                sdf_resolution_[1] = asset.sdf.resolution[1];
                sdf_resolution_[2] = asset.sdf.resolution[2];
                // std::cout << "RHIGpuMesh: SDF Texture uploaded successfully. Res: " << sdf_resolution_[0] << "x" << sdf_resolution_[1] << "x" << sdf_resolution_[2] << std::endl;
            } else {
                 PRIMAL_LOG_STREAM(Error, "RHI") << "RHIGpuMesh: Failed to upload SDF Texture." << std::endl;
                 return false;
            }
        }
        else 
        {
            // std::cout << "RHIGpuMesh: No SDF data to upload." << std::endl;
        }

        // Voxel Texture
        if (!asset.sdf.voxels.empty())
        {
            // Assume R8_UNorm for voxel density/occupancy
            if (upload.Texture3D(asset.sdf.voxels.data(), asset.sdf.resolution[0], asset.sdf.resolution[1], asset.sdf.resolution[2], DataFormat::R8_UNorm, voxel_texture_, "VoxelTexture")) {
                voxel_resolution_[0] = asset.sdf.resolution[0];
                voxel_resolution_[1] = asset.sdf.resolution[1];
                voxel_resolution_[2] = asset.sdf.resolution[2];
                // std::cout << "RHIGpuMesh: Voxel Texture uploaded successfully." << std::endl;
            } else {
                return false;
            }
        }

        // Vector Field Texture
        if (!asset.sdf.vector_field.empty())
        {
            u32 total_elements = (u32)asset.sdf.vector_field.size();
            u32 voxel_count = asset.sdf.resolution[0] * asset.sdf.resolution[1] * asset.sdf.resolution[2];
            u32 channels = (voxel_count > 0) ? (total_elements / voxel_count) : 0;

            DataFormat format = DataFormat::Unknown;
            if (channels == 1) format = DataFormat::R16_Float;
            else if (channels == 2) format = DataFormat::RG16_Float;
            else if (channels == 4) format = DataFormat::RGBA16_Float;

            if (format != DataFormat::Unknown)
            {
                if (upload.Texture3D(asset.sdf.vector_field.data(), asset.sdf.resolution[0], asset.sdf.resolution[1], asset.sdf.resolution[2], format, vector_field_texture_, "VectorFieldTexture")) {
                     vector_field_resolution_[0] = asset.sdf.resolution[0];
                     vector_field_resolution_[1] = asset.sdf.resolution[1];
                     vector_field_resolution_[2] = asset.sdf.resolution[2];
                } else {
                    return false;
                }
            }
            else
            {
                PRIMAL_LOG_STREAM(Error, "RHI") << "Unsupported vector field channel count: " << channels << std::endl;
            }
        }

        ready_ = upload.Flush();
        return ready_;
    }

    bool RHIGpuMesh::MeshUpload::Buffer(const void* data, u64 size, ResourceHandle& out_buffer, BufferUsageFlags usage, const char* name)
    {
        if (!data || size == 0) return false;

        BufferDesc desc{};
        desc.size = size;
        desc.bindFlags = (u32)(usage | BufferUsageFlags::TransferDst); // Allow transfer to this buffer
        desc.memoryUsage = GPUMemoryUsage::Static; // GPU Local
        desc.usage = GPUMemoryUsage::Static;
        desc.name = name;

        out_buffer = device_->CreateBuffer(desc);
        if (out_buffer == handles::INVALID_RESOURCE)
        {
            PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to create GPU buffer: " << name << std::endl;
            return false;
        }

        // WebGPU supports direct queue writes to the destination. In WASM,
        // synchronous polling cannot complete an asynchronous staging map
        // without returning control to the browser event loop.
        if (device_->GetPlatform() == RHIPlatform::Dawn)
        {
            if (device_->UpdateBufferData(out_buffer, data, size, 0)) return true;
            PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to upload GPU buffer: " << name << std::endl;
            device_->DestroyBuffer(out_buffer);
            out_buffer = handles::INVALID_RESOURCE;
            return false;
        }

        // Staging Buffer
        BufferDesc stagingDesc{};
        stagingDesc.size = size;
        stagingDesc.bindFlags = (u32)BufferUsageFlags::TransferSrc;
        stagingDesc.memoryUsage = GPUMemoryUsage::Staging; // CPU Write, GPU Read
        stagingDesc.usage = GPUMemoryUsage::Staging;
        stagingDesc.name = "StagingBuffer";

        ResourceHandle stagingBuffer = device_->CreateBuffer(stagingDesc);
        if (stagingBuffer == handles::INVALID_RESOURCE)
        {
            PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to create Staging buffer for: " << name << std::endl;
            return false;
        }

        // Map and Copy
        void* mappedData = device_->MapBuffer(stagingBuffer, 0, size);
        if (mappedData)
        {
            memcpy(mappedData, data, size);
            device_->UnmapBuffer(stagingBuffer);
        }
        else
        {
            PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to map Staging buffer for: " << name << std::endl;
            device_->DestroyBuffer(stagingBuffer);
            return false;
        }

        auto* cmd = BeginCopy(stagingBuffer);
        if (!cmd) return false;
        cmd->CopyBuffer(stagingBuffer, out_buffer, 0, 0, size);
        return batch_ || Flush();
    }

    bool RHIGpuMesh::MeshUpload::Texture3D(const void* data, u32 width, u32 height, u32 depth, DataFormat format, ResourceHandle& out_texture, const char* name)
    {
        if (!data || width == 0 || height == 0 || depth == 0) return false;

        TextureDesc desc{};
        desc.size = {width, height, depth};
        desc.type = TextureType::Texture3D;
        desc.format = format;
        desc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        desc.memoryUsage = GPUMemoryUsage::Static;
        desc.mipLevels = 1;
        desc.arraySize = 1;
        desc.name = name;

        out_texture = device_->CreateTexture(desc);
        if (out_texture == handles::INVALID_RESOURCE)
        {
            PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to create GPU Texture3D: " << name << std::endl;
            return false;
        }

        // Calculate size
        u32 bytesPerPixel = 0;
        switch (format)
        {
        case DataFormat::R8_UNorm:
        case DataFormat::R8_UInt:
            bytesPerPixel = 1; break;
        case DataFormat::R16_Float:
        case DataFormat::R16_UInt:
        case DataFormat::R16_UNorm:   // T4.3: per-mesh SDF（u16 unorm 距离）
            bytesPerPixel = 2; break;
        case DataFormat::RG16_Float:
        case DataFormat::RGBA8_UNorm:
            bytesPerPixel = 4; break;
        case DataFormat::RGBA16_Float:
            bytesPerPixel = 8; break;
        default:
            PRIMAL_LOG_STREAM(Error, "RHI") << "Unsupported texture format for upload: " << (int)format << std::endl;
            return false;
        }

        u32 srcRowPitch = width * bytesPerPixel;
        u32 alignedBytesPerRow = srcRowPitch;
        
        // Align bytesPerRow to 256 bytes for Metal compatibility
        if (alignedBytesPerRow % 256 != 0) {
            alignedBytesPerRow = (alignedBytesPerRow + 255) & ~255;
        }
        
        u64 slicePitch = alignedBytesPerRow * height;
        u64 totalSize = slicePitch * depth;

        // Staging Buffer
        BufferDesc stagingDesc{};
        stagingDesc.size = totalSize;
        stagingDesc.bindFlags = (u32)BufferUsageFlags::TransferSrc;
        stagingDesc.memoryUsage = GPUMemoryUsage::Staging;
        stagingDesc.usage = GPUMemoryUsage::Staging;
        stagingDesc.name = "TextureStagingBuffer";

        ResourceHandle stagingBuffer = device_->CreateBuffer(stagingDesc);
        if (stagingBuffer == handles::INVALID_RESOURCE)
        {
             PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to create Staging buffer for texture: " << name << std::endl;
             return false;
        }

        void* mappedData = device_->MapBuffer(stagingBuffer, 0, totalSize);
        if (mappedData)
        {
            if (alignedBytesPerRow == srcRowPitch) {
                // Tightly packed, single copy
                memcpy(mappedData, data, width * height * depth * bytesPerPixel);
            } else {
                // Need padding
                u8* dst = (u8*)mappedData;
                const u8* src = (const u8*)data;
                for (u32 z = 0; z < depth; ++z) {
                    for (u32 y = 0; y < height; ++y) {
                        memcpy(dst, src, srcRowPitch);
                        dst += alignedBytesPerRow;
                        src += srcRowPitch;
                    }
                }
            }
            device_->UnmapBuffer(stagingBuffer);
        }
        else
        {
            PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to map Staging buffer for texture: " << name << std::endl;
            device_->DestroyBuffer(stagingBuffer);
            return false;
        }

        auto* cmd = BeginCopy(stagingBuffer);
        if (!cmd) return false;

        BufferTextureCopyRegion region{};
        region.bufferOffset = 0;
        region.bufferRowLength = alignedBytesPerRow / bytesPerPixel; // Specify padded row length
        region.bufferImageHeight = height; 
        
        region.imageSubresource.mipLevel = 0;
        region.imageSubresource.baseArrayLayer = 0;
        region.imageSubresource.layerCount = 1;
        
        region.imageOffset = { 0, 0, 0 };
        region.imageExtent = { width, height, depth };

        cmd->CopyBufferToTexture(stagingBuffer, out_texture, &region, 1);

        // P0（2026-09-16，同 FroxelFogPass 噪声纹理修法）: CopyBufferToTexture
        // 停在 TRANSFER_DST_OPTIMAL；此纹理不经 RenderGraph 管理，首次
        // shader 采样即报布局 validation。收尾收敛到 ShaderResource。
        {
            ResourceBarrier sdfBarrier{};
            sdfBarrier.resource = out_texture;
            sdfBarrier.beforeState = ResourceState::CopyDest;
            sdfBarrier.afterState = ResourceState::ShaderResource;
            sdfBarrier.subresource = 0xFFFFFFFF;
            cmd->InsertBarrier(&sdfBarrier, 1);
        }

        return batch_ || Flush();
    }
}
