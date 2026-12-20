#include "Graphics/Fluid/OceanMesh.h"

#include "Content/ProceduralMesh.h"
#include "Graphics/RenderScene.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include <cmath>
#include <cstring>
#include <limits>

namespace prism::graphics::fluid {
namespace {
constexpr u32 kSlotCount = 3;

bool finite_desc(const OceanGridDesc& d) {
    return std::isfinite(d.minX) && std::isfinite(d.maxX) && d.maxX > d.minX &&
           std::isfinite(d.maxX - d.minX) &&
           std::isfinite(d.minZ) && std::isfinite(d.maxZ) && d.maxZ > d.minZ &&
           std::isfinite(d.maxZ - d.minZ) &&
           std::isfinite(d.baseY) &&
           std::isfinite(d.depthMeters) && d.depthMeters > 0.0f &&
           std::isfinite(d.flowX) && std::isfinite(d.flowZ) &&
           d.resolution >= 2 && d.resolution <= 256;
}

rhi::ResourceHandle make_buffer(rhi::RHIDeviceBase* device, u64 bytes,
                                rhi::BufferType type, rhi::BufferUsageFlags flags,
                                const char* name) {
    rhi::BufferDesc desc{};
    desc.size = bytes;
    desc.type = type;
    desc.usage = rhi::GPUMemoryUsage::Dynamic;
    desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
    desc.bindFlags = static_cast<u32>(flags);
    desc.name = name;
    return device->CreateBuffer(desc);
}

void destroy_buffers(rhi::RHIDeviceBase* device, rhi::ResourceHandle (&vertices)[3],
                     rhi::ResourceHandle (&indices)[3]) {
    if (!device) return;
    for (u32 i = 0; i < 3; ++i) {
        if (vertices[i] != rhi::handles::INVALID_RESOURCE) device->DestroyBuffer(vertices[i]);
        if (indices[i] != rhi::handles::INVALID_RESOURCE) device->DestroyBuffer(indices[i]);
        vertices[i] = rhi::handles::INVALID_RESOURCE;
        indices[i] = rhi::handles::INVALID_RESOURCE;
    }
}

} // namespace

bool BuildOceanGrid(const OceanGridDesc& desc, double seconds, OceanGridData& out) {
    if (!finite_desc(desc) || !std::isfinite(seconds)) return false;
    const u64 side = u64(desc.resolution) + 1;
    const u64 vertex_count = side * side;
    const u64 index_count = u64(desc.resolution) * desc.resolution * 6;
    if (vertex_count > std::numeric_limits<u32>::max() ||
        index_count > std::numeric_limits<u32>::max()) return false;

    OceanGridData next{};
    next.vertices.resize(static_cast<size_t>(vertex_count));
    next.indices.resize(static_cast<size_t>(index_count));
    for (u32 z = 0; z <= desc.resolution; ++z) {
        const float v = float(z) / float(desc.resolution);
        const float wz = desc.minZ + (desc.maxZ - desc.minZ) * v;
        for (u32 x = 0; x <= desc.resolution; ++x) {
            const float u = float(x) / float(desc.resolution);
            const float wx = desc.minX + (desc.maxX - desc.minX) * u;
            ::prism::fluid::OceanSample sample{};
            if (!::prism::fluid::SampleOcean(desc.waves, desc.depthMeters,
                    desc.flowX, desc.flowZ, wx, wz, seconds, sample, desc.flowMap ? &*desc.flowMap : nullptr)) return false;
            const float worldY = sample.position[1] + desc.baseY;
            if (!std::isfinite(worldY)) return false;
            const size_t index = size_t(z) * size_t(side) + x;
            next.vertices[index] = {{sample.position[0], worldY, sample.position[2]},
                                    {sample.normal[0], sample.normal[1], sample.normal[2]},
                                    {u, v}};
        }
    }

    size_t cursor = 0;
    for (u32 z = 0; z < desc.resolution; ++z) {
        for (u32 x = 0; x < desc.resolution; ++x) {
            const u32 a = z * static_cast<u32>(side) + x;
            const u32 b = a + 1;
            const u32 c = a + static_cast<u32>(side);
            const u32 d = c + 1;
            // XZ grid winding produces an upward-facing geometric normal (+Y).
            next.indices[cursor++] = a; next.indices[cursor++] = c; next.indices[cursor++] = b;
            next.indices[cursor++] = b; next.indices[cursor++] = c; next.indices[cursor++] = d;
        }
    }
    out = std::move(next);
    return true;
}

bool OceanMesh::Initialize(rhi::RHIDeviceBase* device, RenderScene* scene,
                           const OceanGridDesc& desc) {
    (void)scene;
    if (initialized_ || !device || !finite_desc(desc)) return false;
    OceanGridData initial{};
    if (!BuildOceanGrid(desc, 0.0, initial)) return false;
    desc_ = desc;
    cpu_data_ = std::move(initial);

    const u32 vertex_count = static_cast<u32>(cpu_data_.vertices.size());
    index_count_ = static_cast<u32>(cpu_data_.indices.size());
    for (u32 slot = 0; slot < kSlotCount; ++slot) {
        vertex_buffers_[slot] = make_buffer(device, u64(vertex_count) * 32u,
            rhi::BufferType::Vertex, rhi::BufferUsageFlags::Vertex, "OceanWaterVertices");
        index_buffers_[slot] = make_buffer(device, u64(index_count_) * sizeof(u32),
            rhi::BufferType::Index, rhi::BufferUsageFlags::Index, "OceanWaterIndices");
        if (vertex_buffers_[slot] == rhi::handles::INVALID_RESOURCE ||
            index_buffers_[slot] == rhi::handles::INVALID_RESOURCE) {
            destroy_buffers(device, vertex_buffers_, index_buffers_);
            cpu_data_ = {};
            index_count_ = 0;
            return false;
        }
    }
    initialized_ = true;
    return true;
}

bool OceanMesh::PublishFrame(rhi::RHIDeviceBase* device, RenderScene* scene,
                             rhi::RHICommandBuffer* command, u32 frameIndex,
                             double seconds, std::span<const ::prism::fluid::OceanSample> samples) {
    (void)scene;
    if (!initialized_ || !device || !command) return false;
    OceanGridData next{};
    if (samples.empty()) {
        if (!BuildOceanGrid(desc_, seconds, next)) return false;
    } else {
        if (samples.size() != cpu_data_.vertices.size()) return false;
        next = cpu_data_;
        for (size_t i = 0; i < samples.size(); ++i) {
            next.vertices[i].normal = samples[i].normal;
            next.vertices[i].position = samples[i].position;
            next.vertices[i].position[1] += desc_.baseY;
        }
    }
    const u32 slot = frameIndex % kSlotCount;
    void* vertices = device->MapBuffer(vertex_buffers_[slot]);
    void* indices = device->MapBuffer(index_buffers_[slot]);
    if (!vertices || !indices) {
        if (vertices) device->UnmapBuffer(vertex_buffers_[slot]);
        if (indices) device->UnmapBuffer(index_buffers_[slot]);
        return false;
    }

    auto* vertex_bytes = static_cast<u8*>(vertices);
    for (size_t i = 0; i < next.vertices.size(); ++i) {
        const auto& vertex = next.vertices[i];
        content::WriteVertex(vertex_bytes + i * 32,
                             vertex_bytes + i * 32 + 12,
                             vertex.position[0], vertex.position[1], vertex.position[2],
                             vertex.normal[0], vertex.normal[1], vertex.normal[2],
                             vertex.uv[0], vertex.uv[1]);
    }
    std::memcpy(indices, next.indices.data(), next.indices.size() * sizeof(u32));
    device->UnmapBuffer(vertex_buffers_[slot]);
    device->UnmapBuffer(index_buffers_[slot]);

    command->MemoryBarrier(rhi::PipelineStage::Host,
        rhi::PipelineStage::VertexInput | rhi::PipelineStage::VertexShader |
        rhi::PipelineStage::DrawIndirect,
        rhi::AccessFlag::HostWrite,
        rhi::AccessFlag::VertexAttributeRead | rhi::AccessFlag::IndexRead);

    cpu_data_ = std::move(next);
    published_[slot] = true;
    published_seconds_[slot] = seconds;
    return true;
}

void OceanMesh::Shutdown(rhi::RHIDeviceBase* device, RenderScene* scene) {
    (void)scene;
    if (!device) return;
    destroy_buffers(device, vertex_buffers_, index_buffers_);
    for (bool& published : published_) published = false;
    for (double& seconds : published_seconds_) seconds = 0.0;
    cpu_data_ = {};
    desc_ = {};
    index_count_ = 0;
    initialized_ = false;
}

} // namespace prism::graphics::fluid
