#include "Graphics/Fluid/FluidExtrasCompute.h"

#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/Utils/ShaderRegistry.h"

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <type_traits>

namespace prism::graphics::fluid {
namespace {
using namespace prism::graphics::rhi;

struct OceanGpuParams {
    std::array<float, 4> metadata{};
    std::array<float, 4> currentBounds{};
    std::array<std::array<float, 4>, 4> currents{};
    std::array<std::array<float, 4>, 4> waves{};
    std::array<std::array<float, 4>, 4> waveInfo{};
    std::array<std::uint32_t, 4> counts{};
};

struct CoupledGpuParams {
    std::array<float, 4> metadata0{};
    std::array<float, 4> metadata1{};
    std::array<float, 4> metadata2{};
    std::array<float, 4> spherePosition{};
    std::array<float, 4> sphereVelocity{};
    std::array<float, 4> previousSpherePosition{};
    std::array<float, 4> contactImpulse{};
    std::array<std::uint32_t, 4> counts{};
};

static_assert(sizeof(OceanGpuParams) == 4 * (4 + 4 + 16 + 16 + 16) + 16);
static_assert(sizeof(CoupledGpuParams) == 8 * 4 * sizeof(float));
static_assert(sizeof(prism::fluid::Particle) == 7 * sizeof(float));

struct DeviceKernel {
    RHIDeviceBase* device{};
    ShaderHandle shader{handles::INVALID_SHADER};
    DescriptorSetLayoutHandle setLayout{handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    PipelineLayoutHandle pipelineLayout{handles::INVALID_PIPELINE_LAYOUT};
    PipelineHandle pipeline{handles::INVALID_PIPELINE};

    void Reset() {
        if (!device) return;
        if (pipeline != handles::INVALID_PIPELINE) device->DestroyPipeline(pipeline);
        if (pipelineLayout != handles::INVALID_PIPELINE_LAYOUT) device->DestroyPipelineLayout(pipelineLayout);
        if (setLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device->DestroyDescriptorSetLayout(setLayout);
        if (shader != handles::INVALID_SHADER) device->DestroyShader(shader);
        device = nullptr;
        pipeline = handles::INVALID_PIPELINE;
        pipelineLayout = handles::INVALID_PIPELINE_LAYOUT;
        setLayout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        shader = handles::INVALID_SHADER;
    }
    ~DeviceKernel() { Reset(); }
};

struct OceanBuffers {
    RHIDeviceBase* device{};
    std::size_t capacity{};
    ResourceHandle coordinateUpload{handles::INVALID_RESOURCE};
    ResourceHandle parameterUpload{handles::INVALID_RESOURCE};
    ResourceHandle coordinateStorage{handles::INVALID_RESOURCE};
    ResourceHandle parameterStorage{handles::INVALID_RESOURCE};
    ResourceHandle sampleStorage{handles::INVALID_RESOURCE};
    ResourceHandle readback{handles::INVALID_RESOURCE};
    DescriptorSetHandle set{handles::INVALID_DESCRIPTOR_SET};
    CommandBufferHandle command{handles::INVALID_COMMAND_BUFFER};
    ResourceState coordinateState{ResourceState::Unknown};
    ResourceState parameterState{ResourceState::Unknown};
    ResourceState sampleState{ResourceState::Unknown};
    ResourceState readbackState{ResourceState::Unknown};
    bool poisoned{};

    void Reset() {
        if (!device) return;
        if (command != handles::INVALID_COMMAND_BUFFER) device->DestroyCommandBuffer(command);
        if (set != handles::INVALID_DESCRIPTOR_SET) device->DestroyDescriptorSet(set);
        for (auto buffer : {coordinateUpload, parameterUpload, coordinateStorage,
                            parameterStorage, sampleStorage, readback})
            if (buffer != handles::INVALID_RESOURCE) device->DestroyBuffer(buffer);
        device = nullptr;
        capacity = 0;
        coordinateUpload = parameterUpload = coordinateStorage = parameterStorage =
            sampleStorage = readback = handles::INVALID_RESOURCE;
        set = handles::INVALID_DESCRIPTOR_SET;
        command = handles::INVALID_COMMAND_BUFFER;
        coordinateState = parameterState = sampleState = readbackState = ResourceState::Unknown;
        poisoned = false;
    }
    ~OceanBuffers() { Reset(); }
};

struct CoupledBuffers {
    RHIDeviceBase* device{};
    std::size_t capacity{};
    ResourceHandle inputUpload{handles::INVALID_RESOURCE};
    ResourceHandle parameterUpload{handles::INVALID_RESOURCE};
    ResourceHandle inputStorage{handles::INVALID_RESOURCE};
    ResourceHandle outputStorage{handles::INVALID_RESOURCE};
    ResourceHandle parameterStorage{handles::INVALID_RESOURCE};
    ResourceHandle stateStorage{handles::INVALID_RESOURCE};
    ResourceHandle particleReadback{handles::INVALID_RESOURCE};
    ResourceHandle stateReadback{handles::INVALID_RESOURCE};
    DescriptorSetHandle set{handles::INVALID_DESCRIPTOR_SET};
    CommandBufferHandle command{handles::INVALID_COMMAND_BUFFER};
    std::array<ResourceState,4> storageStates{ResourceState::Unknown,ResourceState::Unknown,
                                               ResourceState::Unknown,ResourceState::Unknown};
    std::array<ResourceState,2> readbackStates{ResourceState::Unknown,ResourceState::Unknown};
    bool poisoned{};

    void Reset() {
        if (!device) return;
        if(command!=handles::INVALID_COMMAND_BUFFER)device->DestroyCommandBuffer(command);
        if(set!=handles::INVALID_DESCRIPTOR_SET)device->DestroyDescriptorSet(set);
        for(auto buffer:{inputUpload,parameterUpload,inputStorage,outputStorage,parameterStorage,
                         stateStorage,particleReadback,stateReadback})
            if(buffer!=handles::INVALID_RESOURCE)device->DestroyBuffer(buffer);
        device=nullptr;capacity=0;
        inputUpload=parameterUpload=inputStorage=outputStorage=parameterStorage=stateStorage=
            particleReadback=stateReadback=handles::INVALID_RESOURCE;
        set=handles::INVALID_DESCRIPTOR_SET;command=handles::INVALID_COMMAND_BUFFER;
        storageStates.fill(ResourceState::Unknown);readbackStates.fill(ResourceState::Unknown);poisoned=false;
    }
    ~CoupledBuffers(){Reset();}
};

std::string ocean_shader_path(RHIPlatform platform) {
    switch (platform) {
    case RHIPlatform::Vulkan: return "Engine/Graphics/Vulkan/Shaders/Fluid/OceanSample.comp.spv";
    case RHIPlatform::Metal: return "Engine/Graphics/Metal/shaders/Fluid/OceanSample.metal";
    case RHIPlatform::D3D12: return "EngineTest/shaders/d3d12/Fluid/OceanSample.comp.cso";
    case RHIPlatform::Dawn: return "Engine/Graphics/Dawn/shaders/Fluid/OceanSample.wgsl";
    default: return {};
    }
}

std::string coupled_shader_path(RHIPlatform platform) {
    switch (platform) {
    case RHIPlatform::Vulkan: return "Engine/Graphics/Vulkan/Shaders/Fluid/CoupledSphereStep.comp.spv";
    case RHIPlatform::Metal: return "Engine/Graphics/Metal/shaders/Fluid/CoupledSphereStep.metal";
    case RHIPlatform::D3D12: return "EngineTest/shaders/d3d12/Fluid/CoupledSphereStep.comp.cso";
    case RHIPlatform::Dawn: return "Engine/Graphics/Dawn/shaders/Fluid/CoupledSphereStep.wgsl";
    default: return {};
    }
}

bool initialize_kernel(RHIDeviceBase& device, DeviceKernel& kernel, FluidExtrasReport& report) {
    if (kernel.device == &device && kernel.pipeline != handles::INVALID_PIPELINE) return true;
    if (kernel.device) kernel.Reset();
    kernel.device = &device;
    const std::string path = utils::ShaderRegistry::ResolveShaderPath(ocean_shader_path(device.GetPlatform()));
    std::ifstream input(path, std::ios::binary);
    std::vector<u8> code{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (code.empty()) {
        report.detail = "GPU ocean shader missing: " + path;
        return false;
    }
    const char* entry = device.GetPlatform() == RHIPlatform::Metal ? "fluid_ocean_sample" : "main";
    kernel.shader = device.CreateShader(code.data(), code.size(), ShaderStage::Compute, entry);
    if (kernel.shader == handles::INVALID_SHADER) {
        report.detail = "RHI rejected GPU ocean compute shader";
        return false;
    }
    std::array<DescriptorSetLayoutBinding, 3> bindings{};
    for (std::uint32_t i = 0; i < bindings.size(); ++i)
        bindings[i] = {i, DescriptorType::StorageBuffer, 1, ShaderStage::Compute};
    bindings[0].readonly = true;
    bindings[2].readonly = true;
    kernel.setLayout = device.CreateDescriptorSetLayout({3, bindings.data()});
    if (kernel.setLayout == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        report.detail = "Could not create GPU ocean descriptor layout";
        return false;
    }
    kernel.pipelineLayout = device.CreatePipelineLayout({1, &kernel.setLayout});
    if (kernel.pipelineLayout == handles::INVALID_PIPELINE_LAYOUT) {
        report.detail = "Could not create GPU ocean pipeline layout";
        return false;
    }
    ComputePipelineDesc desc{};
    desc.computeShader = kernel.shader;
    desc.layout = kernel.pipelineLayout;
    desc.threadGroupSize = {64, 1, 1};
    kernel.pipeline = device.CreateComputePipeline(desc);
    if (kernel.pipeline == handles::INVALID_PIPELINE) {
        report.detail = "Could not create GPU ocean compute pipeline";
        return false;
    }
    return true;
}

bool initialize_coupled_kernel(RHIDeviceBase& device, DeviceKernel& kernel, FluidExtrasReport& report) {
    if (kernel.device == &device && kernel.pipeline != handles::INVALID_PIPELINE) return true;
    if (kernel.device) kernel.Reset();
    kernel.device = &device;
    const std::string path = utils::ShaderRegistry::ResolveShaderPath(coupled_shader_path(device.GetPlatform()));
    std::ifstream input(path, std::ios::binary);
    std::vector<u8> code{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (code.empty()) {
        report.detail = "GPU coupled-sphere shader missing: " + path;
        return false;
    }
    const char* entry = device.GetPlatform() == RHIPlatform::Metal ? "fluid_coupled_sphere_step" : "main";
    kernel.shader = device.CreateShader(code.data(), code.size(), ShaderStage::Compute, entry);
    if (kernel.shader == handles::INVALID_SHADER) {
        report.detail = "RHI rejected GPU coupled-sphere compute shader";
        return false;
    }
    std::array<DescriptorSetLayoutBinding, 4> bindings{};
    for (std::uint32_t i = 0; i < bindings.size(); ++i)
        bindings[i] = {i, DescriptorType::StorageBuffer, 1, ShaderStage::Compute};
    bindings[0].readonly = bindings[2].readonly = true;
    kernel.setLayout = device.CreateDescriptorSetLayout({4, bindings.data()});
    if (kernel.setLayout == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        report.detail = "Could not create GPU coupled-sphere descriptor layout";
        return false;
    }
    kernel.pipelineLayout = device.CreatePipelineLayout({1, &kernel.setLayout});
    if (kernel.pipelineLayout == handles::INVALID_PIPELINE_LAYOUT) {
        report.detail = "Could not create GPU coupled-sphere pipeline layout";
        return false;
    }
    ComputePipelineDesc desc{};
    desc.computeShader = kernel.shader;
    desc.layout = kernel.pipelineLayout;
    desc.threadGroupSize = {1, 1, 1};
    kernel.pipeline = device.CreateComputePipeline(desc);
    if (kernel.pipeline == handles::INVALID_PIPELINE) {
        report.detail = "Could not create GPU coupled-sphere compute pipeline";
        return false;
    }
    return true;
}

ResourceHandle make_buffer(RHIDeviceBase& device, std::size_t size, GPUMemoryUsage memory,
                           std::uint32_t flags, std::uint32_t elementCount = 0,
                           std::uint32_t elementStride = 0) {
    BufferDesc desc{};
    desc.size = size;
    desc.type = (flags & std::uint32_t(BufferUsageFlags::Storage))
        ? BufferType::Structured : BufferType::Unknown;
    desc.usage = desc.memoryUsage = memory;
    desc.bindFlags = flags;
    if (desc.type == BufferType::Structured) {
        desc.structured.elementCount = elementCount;
        desc.structured.elementStride = elementStride;
    }
    return device.CreateBuffer(desc);
}

bool ensure_ocean_buffers(RHIDeviceBase& device, DeviceKernel& kernel, OceanBuffers& buffers,
                          std::size_t count, FluidExtrasReport& report) {
    if (buffers.device == &device && buffers.capacity >= count && !buffers.poisoned) return true;
    if (buffers.device) buffers.Reset();
    buffers.device = &device;
    std::size_t capacity = std::max<std::size_t>(256, std::bit_ceil(count));
    const std::size_t coordinateBytes = capacity * sizeof(std::array<float, 2>);
    const std::size_t sampleBytes = capacity * 9 * sizeof(float);
    constexpr std::uint32_t uploadFlags = std::uint32_t(BufferUsageFlags::TransferSrc);
    constexpr std::uint32_t storageFlags = std::uint32_t(BufferUsageFlags::Storage) |
        std::uint32_t(BufferUsageFlags::TransferDst) | std::uint32_t(BufferUsageFlags::TransferSrc);
    buffers.coordinateUpload = make_buffer(device, coordinateBytes, GPUMemoryUsage::Dynamic, uploadFlags);
    buffers.parameterUpload = make_buffer(device, sizeof(OceanGpuParams), GPUMemoryUsage::Dynamic, uploadFlags);
    buffers.coordinateStorage = make_buffer(device, coordinateBytes, GPUMemoryUsage::Static, storageFlags,
        static_cast<std::uint32_t>(capacity), sizeof(std::array<float, 2>));
    buffers.parameterStorage = make_buffer(device, sizeof(OceanGpuParams), GPUMemoryUsage::Static, storageFlags,
        1, static_cast<std::uint32_t>(sizeof(OceanGpuParams)));
    buffers.sampleStorage = make_buffer(device, sampleBytes, GPUMemoryUsage::Static, storageFlags,
        static_cast<std::uint32_t>(capacity * 9), sizeof(float));
    buffers.readback = make_buffer(device, sampleBytes, GPUMemoryUsage::Readback,
        std::uint32_t(BufferUsageFlags::TransferDst));
    if (buffers.coordinateUpload == handles::INVALID_RESOURCE || buffers.parameterUpload == handles::INVALID_RESOURCE ||
        buffers.coordinateStorage == handles::INVALID_RESOURCE || buffers.parameterStorage == handles::INVALID_RESOURCE ||
        buffers.sampleStorage == handles::INVALID_RESOURCE || buffers.readback == handles::INVALID_RESOURCE) {
        report.detail = "Could not allocate persistent GPU ocean buffers";
        buffers.poisoned = true;
        return false;
    }
    buffers.set = device.CreateDescriptorSet({kernel.setLayout});
    if (buffers.set == handles::INVALID_DESCRIPTOR_SET) {
        report.detail = "Could not create persistent GPU ocean descriptor set";
        buffers.poisoned = true;
        return false;
    }
    std::array<DescriptorBufferInfo, 3> infos{{
        {buffers.coordinateStorage, 0, coordinateBytes},
        {buffers.sampleStorage, 0, sampleBytes},
        {buffers.parameterStorage, 0, sizeof(OceanGpuParams)}}};
    std::array<WriteDescriptorSet, 3> writes{};
    for (std::uint32_t i = 0; i < writes.size(); ++i)
        writes[i] = {buffers.set, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &infos[i]};
    device.UpdateDescriptorSets(std::uint32_t(writes.size()), writes.data());
    buffers.command = device.CreateCommandBuffer(CommandQueueType::Graphics);
    if (buffers.command == handles::INVALID_COMMAND_BUFFER || !GetCommandBuffer(buffers.command)) {
        report.detail = "Could not create persistent GPU ocean command buffer";
        buffers.poisoned = true;
        return false;
    }
    buffers.capacity = capacity;
    return true;
}

bool ensure_coupled_buffers(RHIDeviceBase& device, DeviceKernel& kernel, CoupledBuffers& buffers,
                            std::size_t count, FluidExtrasReport& report) {
    if (buffers.device == &device && buffers.capacity >= count && !buffers.poisoned) return true;
    if (buffers.device) buffers.Reset();
    buffers.device = &device;
    const std::size_t capacity = std::max<std::size_t>(64, std::bit_ceil(count));
    const std::size_t particleBytes = capacity * sizeof(prism::fluid::Particle);
    constexpr std::uint32_t uploadFlags=std::uint32_t(BufferUsageFlags::TransferSrc);
    constexpr std::uint32_t storageFlags=std::uint32_t(BufferUsageFlags::Storage)|
        std::uint32_t(BufferUsageFlags::TransferDst)|std::uint32_t(BufferUsageFlags::TransferSrc);
    buffers.inputUpload=make_buffer(device,particleBytes,GPUMemoryUsage::Dynamic,uploadFlags);
    buffers.parameterUpload=make_buffer(device,sizeof(CoupledGpuParams),GPUMemoryUsage::Dynamic,uploadFlags);
    buffers.inputStorage=make_buffer(device,particleBytes,GPUMemoryUsage::Static,storageFlags,
        static_cast<std::uint32_t>(capacity),sizeof(prism::fluid::Particle));
    buffers.outputStorage=make_buffer(device,particleBytes,GPUMemoryUsage::Static,storageFlags,
        static_cast<std::uint32_t>(capacity),sizeof(prism::fluid::Particle));
    buffers.parameterStorage=make_buffer(device,sizeof(CoupledGpuParams),GPUMemoryUsage::Static,storageFlags,
        1,static_cast<std::uint32_t>(sizeof(CoupledGpuParams)));
    buffers.stateStorage=make_buffer(device,sizeof(float)*20,GPUMemoryUsage::Static,storageFlags,20,sizeof(float));
    buffers.particleReadback=make_buffer(device,particleBytes,GPUMemoryUsage::Readback,
        std::uint32_t(BufferUsageFlags::TransferDst));
    buffers.stateReadback=make_buffer(device,sizeof(float)*20,GPUMemoryUsage::Readback,
        std::uint32_t(BufferUsageFlags::TransferDst));
    if(buffers.inputUpload==handles::INVALID_RESOURCE||buffers.parameterUpload==handles::INVALID_RESOURCE||
       buffers.inputStorage==handles::INVALID_RESOURCE||buffers.outputStorage==handles::INVALID_RESOURCE||
       buffers.parameterStorage==handles::INVALID_RESOURCE||buffers.stateStorage==handles::INVALID_RESOURCE||
       buffers.particleReadback==handles::INVALID_RESOURCE||buffers.stateReadback==handles::INVALID_RESOURCE){
        report.detail="Could not allocate persistent coupled-sphere buffers";buffers.poisoned=true;return false;}
    buffers.set=device.CreateDescriptorSet({kernel.setLayout});
    if(buffers.set==handles::INVALID_DESCRIPTOR_SET){report.detail="Could not create persistent coupled-sphere descriptor set";buffers.poisoned=true;return false;}
    std::array<DescriptorBufferInfo,4> infos{{
        {buffers.inputStorage,0,particleBytes},{buffers.outputStorage,0,particleBytes},
        {buffers.parameterStorage,0,sizeof(CoupledGpuParams)},{buffers.stateStorage,0,sizeof(float)*20}}};
    std::array<WriteDescriptorSet,4>writes{};
    for(std::uint32_t i=0;i<writes.size();++i)writes[i]={buffers.set,i,0,1,DescriptorType::StorageBuffer,nullptr,&infos[i]};
    device.UpdateDescriptorSets(std::uint32_t(writes.size()),writes.data());
    buffers.command=device.CreateCommandBuffer(CommandQueueType::Graphics);
    if(buffers.command==handles::INVALID_COMMAND_BUFFER||!GetCommandBuffer(buffers.command)){
        report.detail="Could not create persistent coupled-sphere command buffer";buffers.poisoned=true;return false;}
    buffers.capacity=capacity;
    return true;
}

bool map_write(RHIDeviceBase& device, ResourceHandle handle, const void* data, std::size_t size) {
    void* mapped = device.MapBuffer(handle, 0, size);
    if (!mapped) return false;
    std::memcpy(mapped, data, size);
    device.UnmapBuffer(handle);
    return true;
}

bool dispatch_ocean(RHIDeviceBase& device, DeviceKernel& kernel, OceanBuffers& buffers,
                    std::span<const std::array<float, 2>> coordinates,
                    const OceanGpuParams& params, std::vector<float>& values,
                    FluidExtrasReport& report) {
    if (!initialize_kernel(device, kernel, report)) return false;
    if (!ensure_ocean_buffers(device, kernel, buffers, coordinates.size(), report)) return false;
    const std::size_t coordinateBytes = coordinates.size() * sizeof(coordinates.front());
    const std::size_t outputBytes = values.size() * sizeof(float);
    if (!map_write(device, buffers.coordinateUpload, coordinates.data(), coordinateBytes) ||
        !map_write(device, buffers.parameterUpload, &params, sizeof(params))) {
        report.detail = "Could not allocate or upload GPU ocean buffers";
        return false;
    }
    RHICommandBuffer* command = GetCommandBuffer(buffers.command);
    if (!command || (command->GetState() == CommandBufferState::Executed && !command->Reset()) ||
        !command->Begin()) {
        buffers.poisoned = true;
        report.detail = "Could not begin reusable GPU ocean command buffer";
        return false;
    }
    const auto platform = device.GetPlatform();
    command->MemoryBarrier(PipelineStage::Host | PipelineStage::AllCommands,
        PipelineStage::Transfer, AccessFlag::HostWrite | AccessFlag::MemoryWrite,
        AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12) {
        const std::array<std::pair<ResourceHandle, ResourceState>, 3> current{{
            {buffers.coordinateStorage,buffers.coordinateState},
            {buffers.parameterStorage,buffers.parameterState},
            {buffers.sampleStorage,buffers.sampleState}}};
        for (const auto& [buffer,state] : current) {
            ResourceBarrier barrier{};
            barrier.resource = buffer;
            barrier.beforeState = state;
            barrier.afterState = ResourceState::CopyDest;
            if (state != ResourceState::CopyDest) command->InsertBarrier(&barrier, 1);
            command->RequireBufferState(buffer, ResourceState::CopyDest);
        }
        ResourceBarrier readbackBarrier{};
        readbackBarrier.resource=buffers.readback;
        readbackBarrier.beforeState=buffers.readbackState;
        readbackBarrier.afterState=ResourceState::CopyDest;
        if(buffers.readbackState!=ResourceState::CopyDest)command->InsertBarrier(&readbackBarrier,1);
        command->RequireBufferState(buffers.readback,ResourceState::CopyDest);
    }
    command->CopyBuffer(buffers.coordinateUpload, buffers.coordinateStorage, 0, 0, coordinateBytes);
    command->CopyBuffer(buffers.parameterUpload, buffers.parameterStorage, 0, 0, sizeof(params));
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
        AccessFlag::TransferWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    if (platform == RHIPlatform::D3D12) {
        for (auto [buffer, state] : {std::pair{buffers.coordinateStorage,ResourceState::ShaderResource},
                                     std::pair{buffers.parameterStorage,ResourceState::ShaderResource},
                                     std::pair{buffers.sampleStorage,ResourceState::UnorderedAccess}}) {
            ResourceBarrier barrier{};
            barrier.resource = buffer;
            barrier.beforeState = ResourceState::CopyDest;
            barrier.afterState = state;
            command->InsertBarrier(&barrier, 1);
            command->RequireBufferState(buffer, state);
        }
    }
    command->BindComputePipeline(kernel.pipeline);
    command->BindDescriptorSets(PipelineBindPoint::Compute, kernel.pipelineLayout,
                                0, 1, &buffers.set, 0, nullptr);
    command->Dispatch(static_cast<std::uint32_t>((coordinates.size() + 63) / 64), 1, 1);
    command->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
        AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12) {
        ResourceBarrier barrier{};
        barrier.resource = buffers.sampleStorage;
        barrier.beforeState = ResourceState::UnorderedAccess;
        barrier.afterState = ResourceState::CopySource;
        command->InsertBarrier(&barrier, 1);
        command->RequireBufferState(buffers.sampleStorage, ResourceState::CopySource);
    }
    command->CopyBuffer(buffers.sampleStorage, buffers.readback, 0, 0, outputBytes);
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
        AccessFlag::TransferWrite, AccessFlag::HostRead);
    if (!command->End() || !command->Submit() || !command->WaitForCompletion()) {
        device.WaitIdle();
        buffers.poisoned = true;
        report.detail = "GPU ocean command submission or completion failed";
        return false;
    }
    if (platform == RHIPlatform::D3D12) {
        buffers.coordinateState = buffers.parameterState = ResourceState::ShaderResource;
        buffers.sampleState = ResourceState::CopySource;
        buffers.readbackState = ResourceState::CopyDest;
    }
    const void* mapped = device.MapBuffer(buffers.readback, 0, outputBytes);
    if (!mapped) {
        buffers.poisoned = true;
        report.detail = "GPU ocean readback mapping failed";
        return false;
    }
    std::memcpy(values.data(), mapped, outputBytes);
    device.UnmapBuffer(buffers.readback);
    return true;
}

bool dispatch_coupled(RHIDeviceBase& device, DeviceKernel& kernel, CoupledBuffers& buffers,
                      const std::vector<prism::fluid::Particle>& particles,
                      const CoupledGpuParams& params, std::vector<prism::fluid::Particle>& output,
                      std::array<float, 20>& state, FluidExtrasReport& report) {
    using namespace prism::fluid;
    if (!initialize_coupled_kernel(device, kernel, report)) return false;
    if (!ensure_coupled_buffers(device, kernel, buffers, particles.size(), report)) return false;
    const std::size_t particleBytes = particles.size() * sizeof(Particle);
    const std::size_t stateBytes = sizeof(state);
    if (!map_write(device,buffers.inputUpload,particles.data(),particleBytes) ||
        !map_write(device,buffers.parameterUpload,&params,sizeof(params))) {
        report.detail="Could not upload coupled-sphere buffers";return false;
    }
    RHICommandBuffer* command=GetCommandBuffer(buffers.command);
    if(!command || (command->GetState()==CommandBufferState::Executed && !command->Reset()) || !command->Begin()){
        buffers.poisoned=true;report.detail="Could not begin reusable coupled-sphere command buffer";return false;}
    const auto platform=device.GetPlatform();
    command->MemoryBarrier(PipelineStage::Host|PipelineStage::AllCommands,PipelineStage::Transfer,
        AccessFlag::HostWrite|AccessFlag::MemoryWrite,AccessFlag::TransferRead);
    if(platform==RHIPlatform::D3D12){
        const std::array<ResourceHandle,4> storage{buffers.inputStorage,buffers.outputStorage,
                                                   buffers.parameterStorage,buffers.stateStorage};
        for(std::size_t i=0;i<storage.size();++i){
            const auto state=buffers.storageStates[i];
            ResourceBarrier barrier{};barrier.resource=storage[i];barrier.beforeState=state;barrier.afterState=ResourceState::CopyDest;
            if(state!=ResourceState::CopyDest)command->InsertBarrier(&barrier,1);
            command->RequireBufferState(storage[i],ResourceState::CopyDest);
        }
        const std::array<ResourceHandle,2> readbacks{buffers.particleReadback,buffers.stateReadback};
        for(std::size_t i=0;i<readbacks.size();++i){
            const auto state=buffers.readbackStates[i];ResourceBarrier barrier{};barrier.resource=readbacks[i];
            barrier.beforeState=state;barrier.afterState=ResourceState::CopyDest;
            if(state!=ResourceState::CopyDest)command->InsertBarrier(&barrier,1);
            command->RequireBufferState(readbacks[i],ResourceState::CopyDest);
        }
    }
    command->CopyBuffer(buffers.inputUpload,buffers.inputStorage,0,0,particleBytes);
    command->CopyBuffer(buffers.parameterUpload,buffers.parameterStorage,0,0,sizeof(params));
    command->MemoryBarrier(PipelineStage::Transfer,PipelineStage::ComputeShader,
        AccessFlag::TransferWrite,AccessFlag::ShaderRead|AccessFlag::ShaderWrite);
    if(platform==RHIPlatform::D3D12)for(auto [buffer,next]:{std::pair{buffers.parameterStorage,ResourceState::ShaderResource},
        std::pair{buffers.outputStorage,ResourceState::UnorderedAccess},
        std::pair{buffers.stateStorage,ResourceState::UnorderedAccess}}){ResourceBarrier barrier{};barrier.resource=buffer;
        barrier.beforeState=ResourceState::CopyDest;barrier.afterState=next;command->InsertBarrier(&barrier,1);command->RequireBufferState(buffer,next);}
    if(platform==RHIPlatform::D3D12){ResourceBarrier barrier{};barrier.resource=buffers.inputStorage;
        barrier.beforeState=ResourceState::CopyDest;barrier.afterState=ResourceState::ShaderResource;
        command->InsertBarrier(&barrier,1);command->RequireBufferState(buffers.inputStorage,ResourceState::ShaderResource);}
    command->BindComputePipeline(kernel.pipeline);
    command->BindDescriptorSets(PipelineBindPoint::Compute,kernel.pipelineLayout,0,1,&buffers.set,0,nullptr);
    command->Dispatch(1,1,1);
    command->MemoryBarrier(PipelineStage::ComputeShader,PipelineStage::Transfer,
        AccessFlag::ShaderWrite,AccessFlag::TransferRead);
    if(platform==RHIPlatform::D3D12)for(auto buffer:{buffers.outputStorage,buffers.stateStorage}){ResourceBarrier barrier{};
        barrier.resource=buffer;barrier.beforeState=ResourceState::UnorderedAccess;barrier.afterState=ResourceState::CopySource;
        command->InsertBarrier(&barrier,1);command->RequireBufferState(buffer,ResourceState::CopySource);}
    command->CopyBuffer(buffers.outputStorage,buffers.particleReadback,0,0,particleBytes);
    command->CopyBuffer(buffers.stateStorage,buffers.stateReadback,0,0,stateBytes);
    command->MemoryBarrier(PipelineStage::Transfer,PipelineStage::Host,AccessFlag::TransferWrite,AccessFlag::HostRead);
    if(!command->End()||!command->Submit()||!command->WaitForCompletion()){
        device.WaitIdle();buffers.poisoned=true;report.detail="Coupled-sphere command submission/completion failed";return false;}
    if(platform==RHIPlatform::D3D12){buffers.storageStates={ResourceState::ShaderResource,ResourceState::CopySource,
        ResourceState::ShaderResource,ResourceState::CopySource};buffers.readbackStates.fill(ResourceState::CopyDest);}
    const void* particlesMapped=device.MapBuffer(buffers.particleReadback,0,particleBytes);
    const void* stateMapped=device.MapBuffer(buffers.stateReadback,0,stateBytes);
    if(!particlesMapped||!stateMapped){if(particlesMapped)device.UnmapBuffer(buffers.particleReadback);if(stateMapped)device.UnmapBuffer(buffers.stateReadback);
        buffers.poisoned=true;report.detail="Coupled-sphere readback mapping failed";return false;}
    output.resize(particles.size());std::memcpy(output.data(),particlesMapped,particleBytes);std::memcpy(state.data(),stateMapped,stateBytes);
    device.UnmapBuffer(buffers.particleReadback);device.UnmapBuffer(buffers.stateReadback);return true;
}

} // namespace

struct FluidExtrasComputeSession::Impl {
    RHIDeviceBase* owner{};
    DeviceKernel ocean;
    DeviceKernel coupled;
    OceanBuffers oceanBuffers;
    CoupledBuffers coupledBuffers;
};

FluidExtrasComputeSession::FluidExtrasComputeSession() : impl_(std::make_unique<Impl>()) {}
FluidExtrasComputeSession::~FluidExtrasComputeSession() = default;
FluidExtrasComputeSession::FluidExtrasComputeSession(FluidExtrasComputeSession&&) noexcept = default;
FluidExtrasComputeSession& FluidExtrasComputeSession::operator=(FluidExtrasComputeSession&&) noexcept = default;

FluidExtrasReport FluidExtrasComputeSession::DispatchOceanGrid(
    rhi::RHIDeviceBase& device, float originX, float originZ,
    float stepX, float stepZ, std::uint32_t nx, std::uint32_t nz,
    std::span<const prism::fluid::OceanWave> waves, float depthMeters,
    float flowX, float flowZ, double seconds,
    const prism::fluid::OceanFlowMap* flowMap,
    std::vector<prism::fluid::OceanSample>& samples) {
    FluidExtrasReport report;
    report.deviceName = device.GetDeviceInfo().deviceName;
    if (!std::isfinite(originX) || !std::isfinite(originZ) || !std::isfinite(stepX) ||
        !std::isfinite(stepZ) || stepX == 0 || stepZ == 0 || nx == 0 || nz == 0 ||
        nx > 256 || nz > 256) {
        report.detail = "Invalid GPU ocean grid dimensions";
        return report;
    }
    std::vector<std::array<float, 2>> coordinates(std::size_t(nx) * nz);
    for (std::uint32_t z = 0; z < nz; ++z)
        for (std::uint32_t x = 0; x < nx; ++x)
            coordinates[std::size_t(z) * nx + x] = {originX + float(x) * stepX, originZ + float(z) * stepZ};
    return DispatchOceanSamples(device, coordinates, waves, depthMeters, flowX, flowZ,
                                seconds, flowMap, samples);
}

FluidExtrasReport FluidExtrasComputeSession::DispatchOceanSamples(
    rhi::RHIDeviceBase& device, std::span<const std::array<float, 2>> coordinates,
    std::span<const prism::fluid::OceanWave> waves, float depthMeters,
    float flowX, float flowZ, double seconds,
    const prism::fluid::OceanFlowMap* flowMap,
    std::vector<prism::fluid::OceanSample>& samples) {
    FluidExtrasReport report;
    report.deviceName = device.GetDeviceInfo().deviceName;
    if (impl_->owner && impl_->owner != &device) {
        report.detail = "FluidExtrasComputeSession cannot be reused with another RHI device";
        return report;
    }
    impl_->owner = &device;
    if (coordinates.empty() || coordinates.size() > 65536 || waves.size() > 4 || !std::isfinite(depthMeters) ||
        depthMeters <= 0 || !std::isfinite(flowX) || !std::isfinite(flowZ) || !std::isfinite(seconds) ||
        (flowMap && !flowMap->valid())) {
        report.detail = "Invalid GPU ocean coordinates or wave configuration";
        return report;
    }
    for (const auto& coordinate : coordinates)
        if (!std::isfinite(coordinate[0]) || !std::isfinite(coordinate[1])) {
            report.detail = "GPU ocean coordinates contain a non-finite value";
            return report;
        }
    const std::size_t count = coordinates.size();
    OceanGpuParams params{};
    params.metadata = {depthMeters, flowX, flowZ, static_cast<float>(seconds)};
    params.counts = {static_cast<std::uint32_t>(count), flowMap ? 1u : 0u,
                     static_cast<std::uint32_t>(waves.size()), 0u};
    if (flowMap) {
        params.currentBounds = {flowMap->minX, flowMap->maxX, flowMap->minZ, flowMap->maxZ};
        for (std::size_t i = 0; i < flowMap->currents.size(); ++i)
            params.currents[i] = {flowMap->currents[i][0], flowMap->currents[i][1], 0, 0};
    }
    for (std::size_t i = 0; i < waves.size(); ++i) {
        const auto& wave = waves[i];
        params.waves[i] = {wave.wavelength, wave.amplitude, wave.directionX, wave.directionZ};
        params.waveInfo[i] = {wave.steepness, wave.phase, 0, 0};
    }
    prism::fluid::OceanSample validationSample{};
    if (!prism::fluid::SampleOcean(waves, depthMeters, flowX, flowZ,
            coordinates.front()[0], coordinates.front()[1], seconds, validationSample, flowMap)) {
        report.detail = "CPU reference rejected GPU ocean inputs";
        return report;
    }
    std::vector<float> values(count * 9);
    if (!dispatch_ocean(device, impl_->ocean, impl_->oceanBuffers,
                        coordinates, params, values, report)) return report;
    std::vector<prism::fluid::OceanSample> next(count);
    for (std::size_t i = 0; i < count; ++i) {
        auto& sample = next[i];
        for (std::size_t axis = 0; axis < 3; ++axis) {
            sample.position[axis] = values[i * 9 + axis];
            sample.normal[axis] = values[i * 9 + 3 + axis];
            sample.velocity[axis] = values[i * 9 + 6 + axis];
            if (!std::isfinite(sample.position[axis]) || !std::isfinite(sample.normal[axis]) ||
                !std::isfinite(sample.velocity[axis])) {
                report.detail = "GPU ocean returned a non-finite sample";
                return report;
            }
        }
    }
    samples.swap(next);
    report.success = true;
    report.detail = "GPU ocean grid evaluated and synchronously read back";
    return report;
}

FluidExtrasReport FluidExtrasComputeSession::DispatchCoupledSphereStep(
    rhi::RHIDeviceBase& device, const prism::fluid::CoupledWaterSphereConfig& config,
    const prism::fluid::CoupledWaterSphereState& currentState, float initialWaterSurfaceYMeters,
    const std::vector<prism::fluid::Particle>& gpuSolvedWater, float deltaSeconds,
    std::vector<prism::fluid::Particle>& waterWithReaction,
    prism::fluid::CoupledWaterSphereState& nextState,
    const prism::fluid::CoupledWaterSphereState& previousState,
    const prism::fluid::Vec3& contactImpulseNewtonSeconds) {
    FluidExtrasReport report;
    report.deviceName = device.GetDeviceInfo().deviceName;
    if (impl_->owner && impl_->owner != &device) {
        report.detail = "FluidExtrasComputeSession cannot be reused with another RHI device";
        return report;
    }
    if (device.GetPlatform() == RHIPlatform::Vulkan &&
        !device.GetDeviceInfo().supportsShaderSignedZeroInfNanPreserveFloat32) {
        report.detail = "Vulkan coupled-water compute requires signed-zero/Inf/NaN float controls; use CPU fallback";
        return report;
    }
    impl_->owner = &device;
    if (gpuSolvedWater.empty() || gpuSolvedWater.size() > 100000 ||
        !std::isfinite(initialWaterSurfaceYMeters) || !std::isfinite(deltaSeconds) ||
        deltaSeconds <= 0 || deltaSeconds > 0.1f || !std::isfinite(currentState.sphereMassKg) ||
        currentState.sphereMassKg <= 0 || !std::isfinite(currentState.sphereRadiusMeters) ||
        currentState.sphereRadiusMeters <= 0 || !std::isfinite(currentState.spherePositionMeters[0]) ||
        !std::isfinite(currentState.spherePositionMeters[1]) || !std::isfinite(currentState.spherePositionMeters[2]) ||
        !std::isfinite(currentState.sphereVelocityMetersPerSecond[0]) ||
        !std::isfinite(currentState.sphereVelocityMetersPerSecond[1]) ||
        !std::isfinite(currentState.sphereVelocityMetersPerSecond[2]) ||
        !std::isfinite(contactImpulseNewtonSeconds[0]) ||
        !std::isfinite(contactImpulseNewtonSeconds[1]) ||
        !std::isfinite(contactImpulseNewtonSeconds[2]) ||
        !std::isfinite(previousState.spherePositionMeters[0]) ||
        !std::isfinite(previousState.spherePositionMeters[1]) ||
        !std::isfinite(previousState.spherePositionMeters[2]) ||
        !std::isfinite(previousState.localWaterSurfaceYMeters)) {
        report.detail = "Invalid GPU coupled-sphere state or water particle count";
        return report;
    }
    CoupledGpuParams params{};
    params.metadata0={initialWaterSurfaceYMeters,config.particleSpacingMeters,
                      config.liquid.particleRadiusMeters,config.sphereDragPerSecond};
    params.metadata1={deltaSeconds,config.liquid.restDensityKgPerM3,
                      config.liquid.gravityMetersPerSecond2[0],config.liquid.gravityMetersPerSecond2[1]};
    params.metadata2={config.liquid.gravityMetersPerSecond2[2],currentState.sphereRadiusMeters,
                      currentState.sphereMassKg,previousState.localWaterSurfaceYMeters};
    params.spherePosition={currentState.spherePositionMeters[0],currentState.spherePositionMeters[1],
                           currentState.spherePositionMeters[2],0};
    params.sphereVelocity={currentState.sphereVelocityMetersPerSecond[0],
                           currentState.sphereVelocityMetersPerSecond[1],
                           currentState.sphereVelocityMetersPerSecond[2],0};
    params.previousSpherePosition={previousState.spherePositionMeters[0],previousState.spherePositionMeters[1],
                                   previousState.spherePositionMeters[2],0};
    params.contactImpulse={contactImpulseNewtonSeconds[0],contactImpulseNewtonSeconds[1],
                           contactImpulseNewtonSeconds[2],0};
    // counts.y is the runtime-zero XOR mask used by WGSL's binary32 round trip.
    params.counts={static_cast<std::uint32_t>(gpuSolvedWater.size()),0,0,0};
    std::array<float,20> outputState{};
    std::vector<prism::fluid::Particle> output;
    if (!dispatch_coupled(device,impl_->coupled,impl_->coupledBuffers,gpuSolvedWater,params,output,outputState,report)) return report;
    for (float value : outputState) if (!std::isfinite(value)) {
        report.detail="GPU coupled-sphere returned non-finite state";
        return report;
    }
    for (const auto& particle : output) {
        for (float value : particle.position) if (!std::isfinite(value)) {
            report.detail="GPU coupled-sphere returned non-finite water position";return report;
        }
        for (float value : particle.velocity) if (!std::isfinite(value)) {
            report.detail="GPU coupled-sphere returned non-finite water velocity";return report;
        }
    }
    auto state=currentState;
    state.spherePositionMeters={outputState[0],outputState[1],outputState[2]};
    state.sphereVelocityMetersPerSecond={outputState[3],outputState[4],outputState[5]};
    state.sphereHydrodynamicForceNewtons={outputState[6],outputState[7],outputState[8]};
    state.waterReactionImpulseNewtonSeconds={outputState[9],outputState[10],outputState[11]};
    state.sphereFloorClearanceMeters=outputState[14];
    state.localWaterSurfaceYMeters=outputState[15];
    state.submergedFraction=outputState[16];
    waterWithReaction.swap(output);
    nextState=state;
    report.success=true;
    report.detail="GPU buoyancy and drag applied with equal and opposite water-particle impulse";
    return report;
}

void FluidExtrasComputeSession::Reset() {
    impl_->oceanBuffers.Reset();
    impl_->coupledBuffers.Reset();
    impl_->coupled.Reset();
    impl_->ocean.Reset();
    impl_->owner = nullptr;
}

} // namespace prism::graphics::fluid
