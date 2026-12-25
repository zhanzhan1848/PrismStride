#include "Engine/Fluid/SmokeVolume.h"

#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/Utils/ShaderRegistry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>

namespace prism::fluid {
namespace {
using namespace graphics::rhi;

struct alignas(16) GpuCell {
    float density, temperature, velocityX, velocityY;
    float velocityZ, materialX, materialY, materialZ;
};
static_assert(sizeof(GpuCell) == 2 * sizeof(std::array<float, 4>));

struct alignas(16) GpuParams {
    std::array<float, 4> originAndDt{};
    std::array<float, 4> extentAndTime{};
    std::array<float, 4> countsAndStyle{};
    std::array<float, 4> seedAndPadding{};
};
static_assert(sizeof(GpuParams) == 64);

std::vector<u8> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

std::string shader_path(RHIPlatform platform) {
    switch (platform) {
    case RHIPlatform::Metal: return "Engine/Graphics/Metal/shaders/Fluid/SmokeVolumeStep.metal";
    case RHIPlatform::Vulkan: return "Engine/Graphics/Vulkan/Shaders/Fluid/SmokeVolumeStep.comp.spv";
    case RHIPlatform::Dawn: return "Engine/Graphics/Dawn/shaders/Fluid/SmokeVolumeStep.wgsl";
    case RHIPlatform::D3D12: return "EngineTest/shaders/d3d12/Fluid/SmokeVolumeStep.comp.cso";
    default: return {};
    }
}

bool supported_backend(RHIPlatform platform) {
    return platform == RHIPlatform::Metal || platform == RHIPlatform::Vulkan ||
           platform == RHIPlatform::Dawn || platform == RHIPlatform::D3D12;
}

void transition_buffer(RHICommandBuffer& command, ResourceHandle handle,
                       ResourceState before, ResourceState after) {
    if (before == after) return;
    ResourceBarrier barrier{};
    barrier.resource = handle;
    barrier.resourceType = ResourceType::Buffer;
    barrier.beforeState = before;
    barrier.afterState = after;
    command.InsertBarrier(&barrier, 1);
    command.RequireBufferState(handle, after);
}

ResourceHandle create_buffer(RHIDeviceBase& device, std::size_t bytes,
                             GPUMemoryUsage memory, u32 usage, u32 stride) {
    BufferDesc desc{};
    desc.size = bytes;
    desc.type = (usage & u32(BufferUsageFlags::Storage)) ? BufferType::Structured : BufferType::Unknown;
    desc.usage = desc.memoryUsage = memory;
    desc.bindFlags = usage;
    if (desc.type == BufferType::Structured) {
        desc.structured.elementCount = u32(bytes / stride);
        desc.structured.elementStride = stride;
    }
    return device.CreateBuffer(desc);
}

bool map_write(RHIDeviceBase& device, ResourceHandle handle,
               const void* source, std::size_t bytes) {
    void* mapped = device.MapBuffer(handle, 0, bytes);
    if (!mapped) return false;
    std::memcpy(mapped, source, bytes);
    device.UnmapBuffer(handle);
    return true;
}

float smooth(float a, float b, float value) {
    const float t = std::clamp((value - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

} // namespace

struct SmokeVolumeField::GpuCompute::Impl {
    RHIDeviceBase* owner{};
    ResourceHandle upload{handles::INVALID_RESOURCE};
    ResourceHandle source{handles::INVALID_RESOURCE};
    ResourceHandle output{handles::INVALID_RESOURCE};
    ResourceHandle readback{handles::INVALID_RESOURCE};
    ResourceHandle paramsUpload{handles::INVALID_RESOURCE};
    ResourceHandle paramsStorage{handles::INVALID_RESOURCE};
    ShaderHandle shader{handles::INVALID_SHADER};
    DescriptorSetLayoutHandle setLayout{handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    PipelineLayoutHandle pipelineLayout{handles::INVALID_PIPELINE_LAYOUT};
    DescriptorSetHandle set{handles::INVALID_DESCRIPTOR_SET};
    PipelineHandle pipeline{handles::INVALID_PIPELINE};
    CommandBufferHandle commandHandle{handles::INVALID_COMMAND_BUFFER};
    std::size_t capacity{};
    bool poisoned{};
    ResourceState sourceState{ResourceState::Unknown};
    ResourceState outputState{ResourceState::Unknown};
    ResourceState paramsState{ResourceState::Unknown};
    ResourceState readbackState{ResourceState::Unknown};

    ~Impl() { Reset(); }

    void Reset() {
        if (owner) {
            if (commandHandle != handles::INVALID_COMMAND_BUFFER) owner->DestroyCommandBuffer(commandHandle);
            if (pipeline != handles::INVALID_PIPELINE) owner->DestroyPipeline(pipeline);
            if (set != handles::INVALID_DESCRIPTOR_SET) owner->DestroyDescriptorSet(set);
            if (pipelineLayout != handles::INVALID_PIPELINE_LAYOUT) owner->DestroyPipelineLayout(pipelineLayout);
            if (setLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) owner->DestroyDescriptorSetLayout(setLayout);
            if (shader != handles::INVALID_SHADER) owner->DestroyShader(shader);
            for (ResourceHandle handle : {upload, source, output, readback, paramsUpload, paramsStorage})
                if (handle != handles::INVALID_RESOURCE) owner->DestroyBuffer(handle);
        }
        owner = nullptr;
        upload = source = output = readback = paramsUpload = paramsStorage = handles::INVALID_RESOURCE;
        shader = handles::INVALID_SHADER;
        setLayout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        pipelineLayout = handles::INVALID_PIPELINE_LAYOUT;
        set = handles::INVALID_DESCRIPTOR_SET;
        pipeline = handles::INVALID_PIPELINE;
        commandHandle = handles::INVALID_COMMAND_BUFFER;
        capacity = 0;
        poisoned = false;
        sourceState = outputState = paramsState = readbackState = ResourceState::Unknown;
    }

    bool Initialize(RHIDeviceBase& device, std::size_t cellCount, std::string& error) {
        if (owner && owner != &device) {
            error = "Smoke volume GPU session cannot change RHI device";
            return false;
        }
        if (owner && capacity >= cellCount && pipeline != handles::INVALID_PIPELINE) return true;
        Reset();
        owner = &device;
        capacity = cellCount;
        const std::size_t stateBytes = cellCount * sizeof(GpuCell);
        const u32 transferSource = u32(BufferUsageFlags::TransferSrc);
        const u32 storageTransfer = u32(BufferUsageFlags::Storage) |
            u32(BufferUsageFlags::TransferDst) | u32(BufferUsageFlags::TransferSrc);
        const u32 storageOnly = u32(BufferUsageFlags::Storage) | u32(BufferUsageFlags::TransferDst);
        upload = create_buffer(device, stateBytes, GPUMemoryUsage::Dynamic, transferSource, sizeof(GpuCell));
        source = create_buffer(device, stateBytes, GPUMemoryUsage::Static, storageTransfer, sizeof(GpuCell));
        output = create_buffer(device, stateBytes, GPUMemoryUsage::Static, storageTransfer, sizeof(GpuCell));
        readback = create_buffer(device, stateBytes, GPUMemoryUsage::Readback,
                                 u32(BufferUsageFlags::TransferDst), sizeof(GpuCell));
        paramsUpload = create_buffer(device, sizeof(GpuParams), GPUMemoryUsage::Dynamic,
                                     transferSource, sizeof(GpuParams));
        paramsStorage = create_buffer(device, sizeof(GpuParams), GPUMemoryUsage::Static,
                                      storageOnly, sizeof(GpuParams));
        if (upload == handles::INVALID_RESOURCE || source == handles::INVALID_RESOURCE ||
            output == handles::INVALID_RESOURCE || readback == handles::INVALID_RESOURCE ||
            paramsUpload == handles::INVALID_RESOURCE || paramsStorage == handles::INVALID_RESOURCE) {
            error = "Failed to allocate smoke volume GPU buffers";
            return false;
        }

        const auto platform = device.GetPlatform();
        if (!supported_backend(platform)) {
            error = "No smoke volume compute shader exists for this RHI backend";
            return false;
        }
        const auto resolvedPath = graphics::utils::ShaderRegistry::ResolveShaderPath(shader_path(platform));
        const auto shaderBytes = read_file(resolvedPath);
        if (shaderBytes.empty()) {
            error = "Metal smoke volume compute shader is missing";
            return false;
        }
        shader = device.CreateShader(shaderBytes.data(), shaderBytes.size(), ShaderStage::Compute,
            platform == RHIPlatform::Metal ? "fluid_smoke_volume_step" :
            platform == RHIPlatform::D3D12 ? "fluid_smoke_volume_step" : "main");
        if (shader == handles::INVALID_SHADER) {
            error = "RHI rejected Metal smoke volume shader";
            return false;
        }
        std::array<DescriptorSetLayoutBinding, 3> bindings{{
            {0, DescriptorType::StorageBuffer, 1, ShaderStage::Compute},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute},
            {2, DescriptorType::StorageBuffer, 1, ShaderStage::Compute}}};
        bindings[0].readonly = true;
        bindings[1].readonly = true;
        setLayout = device.CreateDescriptorSetLayout({u32(bindings.size()), bindings.data()});
        if (setLayout == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
            error = "Failed to create smoke volume descriptor layout";
            return false;
        }
        pipelineLayout = device.CreatePipelineLayout({1, &setLayout});
        set = device.CreateDescriptorSet({setLayout});
        if (pipelineLayout == handles::INVALID_PIPELINE_LAYOUT || set == handles::INVALID_DESCRIPTOR_SET) {
            error = "Failed to create smoke volume pipeline layout or descriptor set";
            return false;
        }
        std::array<DescriptorBufferInfo, 3> infos{{
            {source, 0, stateBytes}, {paramsStorage, 0, sizeof(GpuParams)}, {output, 0, stateBytes}}};
        std::array<WriteDescriptorSet, 3> writes{};
        for (u32 i = 0; i < u32(writes.size()); ++i)
            writes[i] = {set, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &infos[i]};
        device.UpdateDescriptorSets(u32(writes.size()), writes.data());
        ComputePipelineDesc pipelineDesc{};
        pipelineDesc.computeShader = shader;
        pipelineDesc.layout = pipelineLayout;
        pipelineDesc.threadGroupSize = {64, 1, 1};
        pipeline = device.CreateComputePipeline(pipelineDesc);
        commandHandle = device.CreateCommandBuffer(CommandQueueType::Graphics);
        if (pipeline == handles::INVALID_PIPELINE ||
            commandHandle == handles::INVALID_COMMAND_BUFFER || !GetCommandBuffer(commandHandle)) {
            error = "Failed to create smoke volume compute pipeline or command buffer";
            return false;
        }
        return true;
    }
};

bool SmokeVolumeField::GpuCompute::Step(RHIDeviceBase& device, const Config& config,
                                        const Snapshot& sourceSnapshot, Snapshot& destination,
                                        float dt, std::string& error) {
    if (!impl_) impl_ = std::make_shared<Impl>();
    auto& gpu = *impl_;
    const std::size_t count = sourceSnapshot.densityKgPerM3.size();
    if (!count || count > std::numeric_limits<u32>::max() ||
        sourceSnapshot.temperatureKelvin.size() != count ||
        sourceSnapshot.velocityMetersPerSecond.size() != count ||
        sourceSnapshot.materialOffsetMeters.size() != count) {
        error = "Smoke volume snapshot has invalid GPU input topology";
        return false;
    }
    if (count > std::size_t(65535u) * 64u) {
        error = "Smoke volume exceeds the RHI one-dimensional compute dispatch limit";
        return false;
    }
    if (!gpu.Initialize(device, count, error) || gpu.poisoned) return false;

    std::vector<GpuCell> packed(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& velocity = sourceSnapshot.velocityMetersPerSecond[i];
        const auto& material = sourceSnapshot.materialOffsetMeters[i];
        packed[i] = {sourceSnapshot.densityKgPerM3[i], sourceSnapshot.temperatureKelvin[i],
                     velocity[0], velocity[1], velocity[2], material[0], material[1], material[2]};
    }
    GpuParams params{};
    params.originAndDt = {sourceSnapshot.originMeters[0], sourceSnapshot.originMeters[1],
                          sourceSnapshot.originMeters[2], dt};
    params.extentAndTime = {sourceSnapshot.extentMeters[0], sourceSnapshot.extentMeters[1],
                            sourceSnapshot.extentMeters[2], float(sourceSnapshot.timeSeconds)};
    params.countsAndStyle = {float(sourceSnapshot.resolutionX), float(sourceSnapshot.resolutionY),
                             float(sourceSnapshot.resolutionZ), float(config.style)};
    params.seedAndPadding = {float(config.seed & 0xffffu), config.highFidelity ? 1.0f : 0.0f,
                             float(count), 0.0f};
    const std::size_t bytes = packed.size() * sizeof(GpuCell);
    if (!map_write(device, gpu.upload, packed.data(), bytes) ||
        !map_write(device, gpu.paramsUpload, &params, sizeof(params))) {
        error = "Failed to upload smoke volume state";
        return false;
    }
    auto* command = GetCommandBuffer(gpu.commandHandle);
    if (!command || (command->GetState() == CommandBufferState::Executed && !command->Reset()) ||
        !command->Begin()) {
        error = "Failed to begin smoke volume GPU command buffer";
        return false;
    }
    command->MemoryBarrier(PipelineStage::Host | PipelineStage::AllCommands,
        PipelineStage::Transfer, AccessFlag::HostWrite | AccessFlag::MemoryWrite,
        AccessFlag::TransferRead);
    const bool d3d12 = device.GetPlatform() == RHIPlatform::D3D12;
    if (d3d12) {
        transition_buffer(*command, gpu.source, gpu.sourceState, ResourceState::CopyDest);
        transition_buffer(*command, gpu.paramsStorage, gpu.paramsState, ResourceState::CopyDest);
        transition_buffer(*command, gpu.output, gpu.outputState, ResourceState::UnorderedAccess);
        transition_buffer(*command, gpu.readback, gpu.readbackState, ResourceState::CopyDest);
    }
    command->CopyBuffer(gpu.upload, gpu.source, 0, 0, bytes);
    command->CopyBuffer(gpu.paramsUpload, gpu.paramsStorage, 0, 0, sizeof(params));
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
        AccessFlag::TransferWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    if (d3d12) {
        transition_buffer(*command, gpu.source, ResourceState::CopyDest, ResourceState::ShaderResource);
        transition_buffer(*command, gpu.paramsStorage, ResourceState::CopyDest, ResourceState::ShaderResource);
    }
    command->BindComputePipeline(gpu.pipeline);
    command->BindDescriptorSets(PipelineBindPoint::Compute, gpu.pipelineLayout,
                                0, 1, &gpu.set, 0, nullptr);
    command->Dispatch((u32(count) + 63u) / 64u, 1, 1);
    command->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
        AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    if (d3d12)
        transition_buffer(*command, gpu.output, ResourceState::UnorderedAccess, ResourceState::CopySource);
    command->CopyBuffer(gpu.output, gpu.readback, 0, 0, bytes);
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
        AccessFlag::TransferWrite, AccessFlag::HostRead);
    if (!command->End() || !command->Submit() || !command->WaitForCompletion()) {
        device.WaitIdle();
        gpu.poisoned = true;
        error = "Smoke volume GPU submission/completion failed";
        return false;
    }
    if (d3d12) {
        gpu.sourceState = ResourceState::ShaderResource;
        gpu.paramsState = ResourceState::ShaderResource;
        gpu.outputState = ResourceState::CopySource;
        gpu.readbackState = ResourceState::CopyDest;
    }
    const void* mapped = device.MapBuffer(gpu.readback, 0, bytes);
    if (!mapped) {
        error = "Failed to map smoke volume GPU result";
        return false;
    }
    packed.assign(static_cast<const GpuCell*>(mapped), static_cast<const GpuCell*>(mapped) + count);
    device.UnmapBuffer(gpu.readback);

    Snapshot result;
    result.originMeters = sourceSnapshot.originMeters;
    result.extentMeters = sourceSnapshot.extentMeters;
    result.resolutionX = sourceSnapshot.resolutionX;
    result.resolutionY = sourceSnapshot.resolutionY;
    result.resolutionZ = sourceSnapshot.resolutionZ;
    result.densityKgPerM3.resize(count);
    result.temperatureKelvin.resize(count);
    result.velocityMetersPerSecond.resize(count);
    result.materialOffsetMeters.resize(count);
    result.timeSeconds = sourceSnapshot.timeSeconds + (1.0 / 30.0);
    for (std::size_t i = 0; i < count; ++i) {
        const auto& cell = packed[i];
        if (!std::isfinite(cell.density) || !std::isfinite(cell.temperature) ||
            !std::isfinite(cell.velocityX) || !std::isfinite(cell.velocityY) ||
            !std::isfinite(cell.velocityZ) || !std::isfinite(cell.materialX) ||
            !std::isfinite(cell.materialY) || !std::isfinite(cell.materialZ)) {
            error = "Metal smoke solver returned a non-finite field value";
            return false;
        }
        result.densityKgPerM3[i] = std::max(0.0f, cell.density);
        result.temperatureKelvin[i] = std::max(293.15f, cell.temperature);
        result.velocityMetersPerSecond[i] = {cell.velocityX, cell.velocityY, cell.velocityZ};
        result.materialOffsetMeters[i] = {cell.materialX, cell.materialY, cell.materialZ};
    }
    destination = std::move(result);
    return true;
}

} // namespace prism::fluid
