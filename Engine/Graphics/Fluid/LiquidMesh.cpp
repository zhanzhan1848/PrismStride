#include "Graphics/Fluid/LiquidMesh.h"

#include "Content/ProceduralMesh.h"
#include "Graphics/RHI/Core/RHICommand.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace prism::graphics::fluid {
namespace {

rhi::ResourceHandle make_buffer(rhi::RHIDeviceBase* device, std::uint64_t bytes,
                                rhi::BufferType type,
                                rhi::BufferUsageFlags usage,
                                const char* name) {
    rhi::BufferDesc desc{};
    desc.size = bytes;
    desc.type = type;
    desc.usage = rhi::GPUMemoryUsage::Dynamic;
    desc.memoryUsage = rhi::GPUMemoryUsage::Dynamic;
    desc.bindFlags = static_cast<std::uint32_t>(usage);
    desc.name = name;
    return device->CreateBuffer(desc);
}

std::uint32_t grown_capacity(std::uint32_t current, std::uint32_t required) {
    std::uint32_t capacity = std::max(current, 256u);
    while (capacity < required) {
        if (capacity > std::numeric_limits<std::uint32_t>::max() / 2u)
            return required;
        capacity *= 2u;
    }
    return capacity;
}

} // namespace

bool LiquidMesh::Initialize(rhi::RHIDeviceBase* device) {
    if (initialized_ || !device) return false;
    vertex_buffers_.fill(rhi::handles::INVALID_RESOURCE);
    index_buffers_.fill(rhi::handles::INVALID_RESOURCE);
    vertex_capacities_.fill(0);
    index_capacities_.fill(0);
    index_counts_.fill(0);
    published_seconds_.fill(0.0);
    published_.fill(false);
    initialized_ = true;
    return true;
}

bool LiquidMesh::EnsureCapacity(rhi::RHIDeviceBase* device, std::size_t slot,
                                std::uint32_t vertexCount,
                                std::uint32_t indexCount) {
    const bool growVertices = vertexCount > vertex_capacities_[slot];
    const bool growIndices = indexCount > index_capacities_[slot];
    if (!growVertices && !growIndices) return true;

    const std::uint32_t nextVertexCapacity = growVertices
        ? grown_capacity(vertex_capacities_[slot], vertexCount)
        : vertex_capacities_[slot];
    const std::uint32_t nextIndexCapacity = growIndices
        ? grown_capacity(index_capacities_[slot], indexCount)
        : index_capacities_[slot];
    const auto nextVertexBuffer = growVertices
        ? make_buffer(device, std::uint64_t(nextVertexCapacity) * 32u,
                      rhi::BufferType::Vertex,
                      rhi::BufferUsageFlags::Vertex,
                      "LiquidSurfaceVertices")
        : vertex_buffers_[slot];
    if (nextVertexBuffer == rhi::handles::INVALID_RESOURCE) return false;
    const auto nextIndexBuffer = growIndices
        ? make_buffer(device, std::uint64_t(nextIndexCapacity) * sizeof(std::uint32_t),
                      rhi::BufferType::Index,
                      rhi::BufferUsageFlags::Index,
                      "LiquidSurfaceIndices")
        : index_buffers_[slot];
    if (nextIndexBuffer == rhi::handles::INVALID_RESOURCE) {
        if (growVertices) device->DestroyBuffer(nextVertexBuffer);
        return false;
    }

    if (growVertices && vertex_buffers_[slot] != rhi::handles::INVALID_RESOURCE)
        device->DestroyBuffer(vertex_buffers_[slot]);
    if (growIndices && index_buffers_[slot] != rhi::handles::INVALID_RESOURCE)
        device->DestroyBuffer(index_buffers_[slot]);
    vertex_buffers_[slot] = nextVertexBuffer;
    index_buffers_[slot] = nextIndexBuffer;
    vertex_capacities_[slot] = nextVertexCapacity;
    index_capacities_[slot] = nextIndexCapacity;
    return true;
}

bool LiquidMesh::PublishFrame(
    rhi::RHIDeviceBase* device, rhi::RHICommandBuffer* command,
    std::uint32_t frameIndex,
    const ::prism::fluid::LiquidSurfaceMeshData& data, double seconds) {
    if (!initialized_ || !device || !command || !std::isfinite(seconds) ||
        data.vertices.empty() || data.indices.empty() ||
        data.indices.size() % 3 != 0 ||
        data.vertices.size() > std::numeric_limits<std::uint32_t>::max() ||
        data.indices.size() > std::numeric_limits<std::uint32_t>::max()) return false;
    for (std::uint32_t index : data.indices)
        if (index >= data.vertices.size()) return false;

    const std::size_t slot = frameIndex % kFrameSlots;
    const auto vertexCount = static_cast<std::uint32_t>(data.vertices.size());
    const auto indexCount = static_cast<std::uint32_t>(data.indices.size());
    published_[slot] = false;
    index_counts_[slot] = 0;
    if (!EnsureCapacity(device, slot, vertexCount, indexCount)) return false;

    void* vertices = device->MapBuffer(vertex_buffers_[slot]);
    void* indices = device->MapBuffer(index_buffers_[slot]);
    if (!vertices || !indices) {
        if (vertices) device->UnmapBuffer(vertex_buffers_[slot]);
        if (indices) device->UnmapBuffer(index_buffers_[slot]);
        return false;
    }

    auto* vertexBytes = static_cast<std::uint8_t*>(vertices);
    for (std::size_t i = 0; i < data.vertices.size(); ++i) {
        const auto& vertex = data.vertices[i];
        content::WriteVertex(vertexBytes + i * 32,
                             vertexBytes + i * 32 + 12,
                             vertex.positionMeters[0], vertex.positionMeters[1],
                             vertex.positionMeters[2], vertex.normal[0],
                             vertex.normal[1], vertex.normal[2],
                             vertex.normalThicknessMeters, 0.0f);
    }
    std::memcpy(indices, data.indices.data(),
                data.indices.size() * sizeof(std::uint32_t));
    device->UnmapBuffer(vertex_buffers_[slot]);
    device->UnmapBuffer(index_buffers_[slot]);

    command->MemoryBarrier(
        rhi::PipelineStage::Host,
        rhi::PipelineStage::VertexInput | rhi::PipelineStage::VertexShader |
            rhi::PipelineStage::DrawIndirect,
        rhi::AccessFlag::HostWrite,
        rhi::AccessFlag::VertexAttributeRead | rhi::AccessFlag::IndexRead);

    index_counts_[slot] = indexCount;
    published_seconds_[slot] = seconds;
    published_[slot] = true;
    return true;
}

void LiquidMesh::Shutdown(rhi::RHIDeviceBase* device) {
    if (!device) return;
    for (std::size_t slot = 0; slot < kFrameSlots; ++slot) {
        if (vertex_buffers_[slot] != rhi::handles::INVALID_RESOURCE)
            device->DestroyBuffer(vertex_buffers_[slot]);
        if (index_buffers_[slot] != rhi::handles::INVALID_RESOURCE)
            device->DestroyBuffer(index_buffers_[slot]);
        vertex_buffers_[slot] = rhi::handles::INVALID_RESOURCE;
        index_buffers_[slot] = rhi::handles::INVALID_RESOURCE;
    }
    vertex_capacities_.fill(0);
    index_capacities_.fill(0);
    index_counts_.fill(0);
    published_seconds_.fill(0.0);
    published_.fill(false);
    initialized_ = false;
}

} // namespace prism::graphics::fluid
