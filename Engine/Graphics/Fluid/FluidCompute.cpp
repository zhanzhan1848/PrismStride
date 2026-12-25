#include "FluidCompute.h"

#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/Utils/ShaderRegistry.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <type_traits>

namespace prism::graphics::fluid {
namespace {

using namespace prism::graphics::rhi;
using namespace prism::fluid;

constexpr std::size_t kMaximumGasParticles = 256;
constexpr std::size_t kMaximumGasObstacles = 1;
constexpr std::size_t kMaximumLiquidParticles = 64;
constexpr std::size_t kMaximumLiquidObstacles = 4;
constexpr std::size_t kMaximumLargeLiquidParticles = 100000;
constexpr std::uint32_t kLargeLiquidPassCount = 7;
constexpr std::uint32_t kLargeLiquidDispatchSlots = 2 * kLargeLiquidPassCount;
constexpr float kFluidPi = 3.14159265358979323846f;

struct GpuParams {
    std::array<float, 4> container_minimum{};
    std::array<float, 4> container_maximum{};
    std::array<float, 4> gravity{};
    std::array<float, 4> step_and_buoyancy{};
    std::array<float, 4> collision_and_count{};
    std::array<float, 4> obstacle_minimum{};
    std::array<float, 4> obstacle_maximum{};
};

struct GpuLiquidParams {
    std::array<float, 4> bounds_minimum{};
    std::array<float, 4> bounds_maximum{};
    std::array<float, 4> gravity_and_rest_density{};
    std::array<float, 4> fluid{};
    std::array<float, 4> counts{};
};

struct GpuLargeLiquidParams {
    std::array<float, 4> bounds_minimum{};
    std::array<float, 4> bounds_maximum{};
    std::array<float, 4> gravity_and_rest_density{};
    std::array<float, 4> fluid{};
    std::array<float, 4> counts{};
    std::array<std::uint32_t, 4> grid_dimensions{};
    // x=mode, y=predicted buffer, z=runtime-zero f32 rounding mask, w=reserved.
    std::array<std::uint32_t, 4> dispatch_control{};
};

struct GpuSphere { std::array<float, 4> center_radius{}; };
struct GpuLargeSphere {
    std::array<float, 4> center_radius{};
    std::array<float, 4> velocity_dynamic{};
};

static_assert(sizeof(GasParticle) == 9 * sizeof(float));
static_assert(std::is_trivially_copyable_v<GasParticle>);
static_assert(sizeof(GpuParams) == 7 * 4 * sizeof(float));
static_assert(sizeof(Particle) == 7 * sizeof(float));
static_assert(sizeof(GpuLiquidParams) == 5 * 4 * sizeof(float));
static_assert(sizeof(GpuLargeSphere) == 8 * sizeof(float));
static_assert(sizeof(GpuLargeLiquidParams) == 7 * 4 * sizeof(float));

std::vector<u8> read_file(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) return {};
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

bool map_write(RHIDeviceBase& device, ResourceHandle buffer, const void* source,
               std::size_t size) {
    void* mapped = device.MapBuffer(buffer, 0, size);
    if (!mapped) return false;
    std::memcpy(mapped, source, size);
    device.UnmapBuffer(buffer);
    return true;
}

std::string shader_path(RHIPlatform platform, bool liquid) {
    if (liquid) {
        switch (platform) {
        case RHIPlatform::Vulkan: return "Engine/Graphics/Vulkan/Shaders/Fluid/PbfStep.comp.spv";
        case RHIPlatform::Metal: return "Engine/Graphics/Metal/shaders/Fluid/PbfStep.metal";
        case RHIPlatform::D3D12: return "EngineTest/shaders/d3d12/Fluid/PbfStep.comp.cso";
        case RHIPlatform::Dawn: return "Engine/Graphics/Dawn/shaders/Fluid/PbfStep.wgsl";
        default: return {};
        }
    }
    switch (platform) {
    case RHIPlatform::Vulkan: return "Engine/Graphics/Vulkan/Shaders/Fluid/GasStep.comp.spv";
    case RHIPlatform::Metal: return "Engine/Graphics/Metal/shaders/Fluid/GasStep.metal";
    case RHIPlatform::D3D12: return "EngineTest/shaders/d3d12/Fluid/GasStep.comp.cso";
    case RHIPlatform::Dawn: return "Engine/Graphics/Dawn/shaders/Fluid/GasStep.wgsl";
    default: return {};
    }
}

const char* shader_entry(RHIPlatform platform, bool liquid) {
    return platform == RHIPlatform::Metal ? (liquid ? "fluid_pbf_step" : "fluid_gas_step") : "main";
}

bool supported_backend(RHIPlatform platform) {
    return platform == RHIPlatform::Vulkan || platform == RHIPlatform::Metal ||
           platform == RHIPlatform::D3D12 || platform == RHIPlatform::Dawn;
}

GpuParams make_gas_params(const GasConfig& config, const std::vector<GasObstacle>& obstacles,
                          std::size_t particle_count) {
    GpuParams params{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        params.container_minimum[axis] = config.container.minimum[axis];
        params.container_maximum[axis] = config.container.maximum[axis];
        params.gravity[axis] = config.gravity_mps2[axis];
    }
    params.step_and_buoyancy = {config.fixed_time_step_seconds,
        config.buoyancy_mps2_per_kelvin, config.ambient_temperature_kelvin,
        config.linear_drag_per_second};
    params.collision_and_count = {config.restitution, config.maximum_displacement_fraction,
        static_cast<float>(obstacles.size()), static_cast<float>(particle_count)};
    if (!obstacles.empty()) {
        for (std::size_t axis = 0; axis < 3; ++axis) {
            params.obstacle_minimum[axis] = obstacles[0].bounds.minimum[axis];
            params.obstacle_maximum[axis] = obstacles[0].bounds.maximum[axis];
        }
    }
    return params;
}

GpuLiquidParams make_liquid_params(const LiquidConfig& config,
                                   const std::vector<SphereObstacle>& obstacles,
                                   std::size_t particle_count) {
    GpuLiquidParams params{};
    for (std::size_t axis = 0; axis < 3; ++axis) {
        params.bounds_minimum[axis] = config.bounds.minimum[axis];
        params.bounds_maximum[axis] = config.bounds.maximum[axis];
        params.gravity_and_rest_density[axis] = config.gravityMetersPerSecond2[axis];
    }
    params.gravity_and_rest_density[3] = config.restDensityKgPerM3;
    params.fluid = {config.smoothingRadiusMeters, config.particleRadiusMeters,
                    config.maximumStepSeconds, config.collisionDamping};
    params.counts = {static_cast<float>(particle_count),
        static_cast<float>(config.solverIterations), static_cast<float>(obstacles.size()), 0.0f};
    return params;
}

bool validate_gas_input(const GasConfig& config, const std::vector<GasObstacle>& obstacles,
                        const std::vector<GasParticle>& particles, std::string& detail) {
    GasSolver validator;
    if (!validator.initialize(config) || !validator.set_obstacles(obstacles)) {
        detail = "invalid gas config or obstacle";
        return false;
    }
    for (std::size_t i = 0; i < particles.size(); ++i) {
        if (!validator.add_particle(particles[i])) {
            detail = "invalid gas input particle " + std::to_string(i);
            return false;
        }
        const auto& p = particles[i];
        const float buoyancy = config.buoyancy_mps2_per_kelvin *
                               (p.temperature_kelvin - config.ambient_temperature_kelvin);
        const Vec3 acceleration{config.gravity_mps2[0], config.gravity_mps2[1] + buoyancy,
                                config.gravity_mps2[2]};
        const float speed2 = p.velocity[0]*p.velocity[0] + p.velocity[1]*p.velocity[1] + p.velocity[2]*p.velocity[2];
        const float accel2 = acceleration[0]*acceleration[0] + acceleration[1]*acceleration[1] + acceleration[2]*acceleration[2];
        const float travel = (std::sqrt(speed2) + std::sqrt(accel2) * config.fixed_time_step_seconds) *
                             config.fixed_time_step_seconds;
        if (!std::isfinite(travel) || travel > p.radius_m * config.maximum_displacement_fraction) {
            detail = "CPU gas reference rejects unstable fixed step at particle " + std::to_string(i);
            return false;
        }
    }
    return true;
}

bool validate_gas_output(const GasConfig& config, const std::vector<GasObstacle>& obstacles,
                         const std::vector<GasParticle>& particles, std::string& detail) {
    GasSolver validator;
    if (!validator.initialize(config) || !validator.set_obstacles(obstacles)) {
        detail = "invalid gas config or obstacle during output validation";
        return false;
    }
    for (std::size_t i = 0; i < particles.size(); ++i) {
        const GasParticle& particle = particles[i];
        if (!validator.add_particle(particle)) {
            detail = "GPU gas output rejected particle " + std::to_string(i) + ": ";
            if (!std::isfinite(particle.position[0]) || !std::isfinite(particle.position[1]) ||
                !std::isfinite(particle.position[2]) || !std::isfinite(particle.velocity[0]) ||
                !std::isfinite(particle.velocity[1]) || !std::isfinite(particle.velocity[2])) {
                detail += "non-finite state";
            } else {
                bool boundary = false;
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    const float lo = config.container.minimum[axis];
                    const float hi = config.container.maximum[axis];
                    if (particle.position[axis] - particle.radius_m < lo ||
                        particle.position[axis] + particle.radius_m > hi) {
                        detail += "container-axis=" + std::to_string(axis) +
                                  " center=" + std::to_string(particle.position[axis]) +
                                  " radius=" + std::to_string(particle.radius_m) +
                                  " bounds=[" + std::to_string(lo) + "," + std::to_string(hi) + "]";
                        boundary = true;
                        break;
                    }
                }
                if (!boundary) {
                    for (std::size_t obstacleIndex = 0; obstacleIndex < obstacles.size(); ++obstacleIndex) {
                        float distanceSquared = 0.0f;
                        for (std::size_t axis = 0; axis < 3; ++axis) {
                            const float closest = std::clamp(particle.position[axis],
                                obstacles[obstacleIndex].bounds.minimum[axis],
                                obstacles[obstacleIndex].bounds.maximum[axis]);
                            const float delta = particle.position[axis] - closest;
                            distanceSquared += delta * delta;
                        }
                        if (distanceSquared < particle.radius_m * particle.radius_m) {
                            detail += "overlaps-obstacle=" + std::to_string(obstacleIndex) +
                                      " distance=" + std::to_string(std::sqrt(distanceSquared)) +
                                      " radius=" + std::to_string(particle.radius_m);
                            boundary = true;
                            break;
                        }
                    }
                }
                if (!boundary) detail += "invalid mass/radius/temperature or particle capacity";
            }
            return false;
        }
    }
    return true;
}

bool validate_liquid_input(const LiquidConfig& config, const std::vector<SphereObstacle>& obstacles,
                           const std::vector<Particle>& particles, std::string& detail) {
    LiquidSolver validator;
    if (!validator.Configure(config) || !validator.SetObstacles(obstacles) ||
        !validator.AddParticles(particles)) {
        detail = "CPU PBF reference rejects the config, particles, or obstacles";
        return false;
    }
    return true;
}

bool validate_liquid_output(const LiquidConfig& config, const std::vector<SphereObstacle>& obstacles,
                            const std::vector<Particle>& particles, std::string& detail) {
    LiquidSolver validator;
    if (!validator.Configure(config) || !validator.SetObstacles(obstacles) ||
        !validator.AddParticles(particles)) {
        detail = "GPU PBF output failed finite/state/boundary validation";
        return false;
    }
    return true;
}

bool validate_large_liquid_shape(const LiquidConfig& config, std::size_t particleCount,
                                 GpuLargeLiquidParams& params, std::string& detail) {
    constexpr std::uint64_t kMaximumGridCells = 2'000'000;
    const float h = config.smoothingRadiusMeters;
    std::uint64_t cellCount = 1;
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const double extent = double(config.bounds.maximum[axis]) - config.bounds.minimum[axis];
        const double dimension = std::ceil(extent / h) + 1.0;
        if (!std::isfinite(dimension) || dimension < 1.0 || dimension > 1'000'000.0) {
            detail = "large PBF spatial grid dimension is invalid or exceeds its limit";
            return false;
        }
        const auto cells = static_cast<std::uint32_t>(dimension);
        params.grid_dimensions[axis] = cells;
        if (cellCount > kMaximumGridCells / cells) {
            detail = "large PBF spatial grid exceeds 2,000,000 cells";
            return false;
        }
        cellCount *= cells;
    }
    if (cellCount > kMaximumGridCells || cellCount > std::numeric_limits<std::uint32_t>::max()) {
        detail = "large PBF spatial grid exceeds its index capacity";
        return false;
    }
    params.grid_dimensions[3] = static_cast<std::uint32_t>(cellCount);
    for (std::size_t axis = 0; axis < 3; ++axis) {
        params.bounds_minimum[axis] = config.bounds.minimum[axis];
        params.bounds_maximum[axis] = config.bounds.maximum[axis];
        params.gravity_and_rest_density[axis] = config.gravityMetersPerSecond2[axis];
    }
    params.bounds_minimum[3] = 315.0f /
        (64.0f * kFluidPi * std::pow(h, 9.0f));
    params.bounds_maximum[3] = -45.0f /
        (kFluidPi * std::pow(h, 6.0f));
    params.gravity_and_rest_density[3] = config.restDensityKgPerM3;
    params.fluid = {h, config.particleRadiusMeters, config.maximumStepSeconds,
                    config.collisionDamping};
    params.counts = {static_cast<float>(particleCount),
        static_cast<float>(config.solverIterations), 0.0f, 0.0f};
    return true;
}

struct CachedResources {
    RHIDeviceBase* device{nullptr};
    std::array<ResourceHandle, 4> upload{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    std::array<ResourceHandle, 10> storage{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    ResourceHandle readback{handles::INVALID_RESOURCE};
    ShaderHandle shader{handles::INVALID_SHADER};
    DescriptorSetLayoutHandle set_layout{handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    PipelineLayoutHandle pipeline_layout{handles::INVALID_PIPELINE_LAYOUT};
    DescriptorSetHandle set{handles::INVALID_DESCRIPTOR_SET};
    std::array<DescriptorSetHandle, kLargeLiquidDispatchSlots> dispatch_sets{
        handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET,
        handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET,
        handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET,
        handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET,
        handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET,
        handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET,
        handles::INVALID_DESCRIPTOR_SET, handles::INVALID_DESCRIPTOR_SET};
    std::array<ResourceHandle, kLargeLiquidDispatchSlots> phase_upload{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    std::array<ResourceHandle, kLargeLiquidDispatchSlots> phase_storage{
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE,
        handles::INVALID_RESOURCE, handles::INVALID_RESOURCE};
    std::array<ResourceState, kLargeLiquidDispatchSlots> phase_states{};
    PipelineHandle pipeline{handles::INVALID_PIPELINE};
    CommandBufferHandle command_handle{handles::INVALID_COMMAND_BUFFER};
    std::array<ResourceState, 10> storage_states{};
    ResourceState readback_state{ResourceState::Unknown};
    std::size_t particle_capacity{0};
    std::size_t cell_capacity{0};
    bool ready{false};
    bool poisoned{false};

    void Reset() {
        if (!device) return;
        if (command_handle != handles::INVALID_COMMAND_BUFFER) device->DestroyCommandBuffer(command_handle);
        if (pipeline != handles::INVALID_PIPELINE) device->DestroyPipeline(pipeline);
        if (set != handles::INVALID_DESCRIPTOR_SET) device->DestroyDescriptorSet(set);
        for (auto dispatchSet : dispatch_sets)
            if (dispatchSet != handles::INVALID_DESCRIPTOR_SET) device->DestroyDescriptorSet(dispatchSet);
        for (auto buffer : phase_upload)
            if (buffer != handles::INVALID_RESOURCE) device->DestroyBuffer(buffer);
        for (auto buffer : phase_storage)
            if (buffer != handles::INVALID_RESOURCE) device->DestroyBuffer(buffer);
        if (pipeline_layout != handles::INVALID_PIPELINE_LAYOUT) device->DestroyPipelineLayout(pipeline_layout);
        if (set_layout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device->DestroyDescriptorSetLayout(set_layout);
        if (shader != handles::INVALID_SHADER) device->DestroyShader(shader);
        for (auto h : upload) if (h != handles::INVALID_RESOURCE) device->DestroyBuffer(h);
        for (auto h : storage) if (h != handles::INVALID_RESOURCE) device->DestroyBuffer(h);
        if (readback != handles::INVALID_RESOURCE) device->DestroyBuffer(readback);
        device = nullptr;
        command_handle = handles::INVALID_COMMAND_BUFFER;
        pipeline = handles::INVALID_PIPELINE;
        set = handles::INVALID_DESCRIPTOR_SET;
        dispatch_sets.fill(handles::INVALID_DESCRIPTOR_SET);
        phase_upload.fill(handles::INVALID_RESOURCE);
        phase_storage.fill(handles::INVALID_RESOURCE);
        phase_states.fill(ResourceState::Unknown);
        pipeline_layout = handles::INVALID_PIPELINE_LAYOUT;
        set_layout = handles::INVALID_DESCRIPTOR_SET_LAYOUT;
        shader = handles::INVALID_SHADER;
        upload.fill(handles::INVALID_RESOURCE);
        storage.fill(handles::INVALID_RESOURCE);
        readback = handles::INVALID_RESOURCE;
        storage_states.fill(ResourceState::Unknown);
        readback_state = ResourceState::Unknown;
        particle_capacity = cell_capacity = 0;
        ready = poisoned = false;
    }

    ~CachedResources() { Reset(); }
};

bool begin_cached_command(CachedResources& resources, RHICommandBuffer*& command);
void transition_buffer(RHICommandBuffer& command, ResourceHandle handle,
                       ResourceState before, ResourceState after);
bool finish_cached_command(RHIDeviceBase& device, RHICommandBuffer& command,
                           CachedResources& resources, FluidComputeReport& report);

ResourceHandle create_buffer(RHIDeviceBase& device, u64 bytes, GPUMemoryUsage memory,
                             u32 flags, u32 count, u32 stride) {
    BufferDesc desc{};
    desc.size = bytes;
    desc.type = (flags & u32(BufferUsageFlags::Storage)) ? BufferType::Structured : BufferType::Unknown;
    desc.usage = desc.memoryUsage = memory;
    desc.bindFlags = flags;
    desc.structured.elementCount = count;
    desc.structured.elementStride = stride;
    return device.CreateBuffer(desc);
}

bool create_cached_pipeline(RHIDeviceBase& device, CachedResources& r, bool liquid,
                            std::size_t upload_count, std::size_t storage_count,
                            std::size_t stride, std::size_t params_size,
                            std::size_t obstacle_stride, std::size_t obstacle_count,
                            FluidComputeReport& report) {
    if (r.ready) return true;
    r.device = &device;
    const auto platform = device.GetPlatform();
    const std::size_t particle_bytes = upload_count * stride;
    const std::size_t parameter_bytes = params_size;
    const std::size_t obstacle_bytes = obstacle_stride * obstacle_count;
    const u32 transfer_src = u32(BufferUsageFlags::TransferSrc);
    const u32 storage_transfer = u32(BufferUsageFlags::Storage) |
                                 u32(BufferUsageFlags::TransferDst) |
                                 u32(BufferUsageFlags::TransferSrc);
    const u32 storage_only = u32(BufferUsageFlags::Storage) | u32(BufferUsageFlags::TransferDst);

    r.upload[0] = create_buffer(device, particle_bytes, GPUMemoryUsage::Dynamic, transfer_src,
                                static_cast<u32>(upload_count), static_cast<u32>(stride));
    r.upload[1] = create_buffer(device, parameter_bytes, GPUMemoryUsage::Dynamic, transfer_src,
                                1, static_cast<u32>(parameter_bytes));
    r.storage[0] = create_buffer(device, particle_bytes, GPUMemoryUsage::Static, storage_transfer,
                                 static_cast<u32>(storage_count), static_cast<u32>(stride));
    r.storage[1] = create_buffer(device, parameter_bytes, GPUMemoryUsage::Static, storage_only,
                                 1, static_cast<u32>(parameter_bytes));
    if (liquid) {
        r.upload[2] = create_buffer(device, obstacle_bytes, GPUMemoryUsage::Dynamic, transfer_src,
                                    static_cast<u32>(obstacle_count), static_cast<u32>(obstacle_stride));
        r.storage[2] = create_buffer(device, obstacle_bytes, GPUMemoryUsage::Static, storage_only,
                                     static_cast<u32>(obstacle_count), static_cast<u32>(obstacle_stride));
    }
    r.readback = create_buffer(device, particle_bytes, GPUMemoryUsage::Readback,
        u32(BufferUsageFlags::TransferDst), static_cast<u32>(storage_count), static_cast<u32>(stride));
    if (r.upload[0] == handles::INVALID_RESOURCE || r.upload[1] == handles::INVALID_RESOURCE ||
        r.storage[0] == handles::INVALID_RESOURCE || r.storage[1] == handles::INVALID_RESOURCE ||
        r.readback == handles::INVALID_RESOURCE ||
        (liquid && (r.upload[2] == handles::INVALID_RESOURCE || r.storage[2] == handles::INVALID_RESOURCE))) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to create reusable fluid upload/storage/readback buffers";
        return false;
    }

    const std::string relative = shader_path(platform, liquid);
    const std::string resolved = utils::ShaderRegistry::ResolveShaderPath(relative);
    const std::vector<u8> shader_code = read_file(resolved);
    if (shader_code.empty()) {
        report.status = FluidComputeStatus::shader_unavailable;
        report.detail = std::string("fluid compute shader missing or empty: ") + resolved;
        return false;
    }
    r.shader = device.CreateShader(shader_code.data(), shader_code.size(), ShaderStage::Compute,
                                   shader_entry(platform, liquid));
    if (r.shader == handles::INVALID_SHADER) {
        report.status = FluidComputeStatus::shader_unavailable;
        report.detail = "RHI rejected fluid compute shader";
        return false;
    }
    const u32 binding_count = liquid ? 3u : 2u;
    std::array<DescriptorSetLayoutBinding, 3> bindings{};
    for (u32 i = 0; i < binding_count; ++i)
        bindings[i] = {i, DescriptorType::StorageBuffer, 1, ShaderStage::Compute};
    for (u32 i = 1; i < binding_count; ++i) bindings[i].readonly = true;
    r.set_layout = device.CreateDescriptorSetLayout({binding_count, bindings.data()});
    if (r.set_layout == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to create fluid descriptor-set layout";
        return false;
    }
    r.pipeline_layout = device.CreatePipelineLayout({1, &r.set_layout});
    r.set = device.CreateDescriptorSet({r.set_layout});
    if (r.pipeline_layout == handles::INVALID_PIPELINE_LAYOUT || r.set == handles::INVALID_DESCRIPTOR_SET) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to create fluid pipeline layout or descriptor set";
        return false;
    }
    std::array<DescriptorBufferInfo, 3> infos{};
    std::array<WriteDescriptorSet, 3> writes{};
    for (u32 i = 0; i < binding_count; ++i) {
        const std::size_t size = i == 0 ? particle_bytes : i == 1 ? parameter_bytes : obstacle_bytes;
        infos[i] = {r.storage[i], 0, size};
        writes[i] = {r.set, i, 0, 1, DescriptorType::StorageBuffer, nullptr, &infos[i]};
    }
    device.UpdateDescriptorSets(binding_count, writes.data());
    ComputePipelineDesc pipeline_desc{};
    pipeline_desc.computeShader = r.shader;
    pipeline_desc.layout = r.pipeline_layout;
    pipeline_desc.threadGroupSize = {64, 1, 1};
    r.pipeline = device.CreateComputePipeline(pipeline_desc);
    if (r.pipeline == handles::INVALID_PIPELINE) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to create reusable fluid compute pipeline";
        return false;
    }
    r.command_handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    if (r.command_handle == handles::INVALID_COMMAND_BUFFER || !GetCommandBuffer(r.command_handle)) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "failed to create reusable fluid command buffer";
        return false;
    }
    r.ready = true;
    return true;
}

bool create_large_liquid_pipeline(RHIDeviceBase& device, CachedResources& r,
                                  std::size_t particleCount, std::size_t cellCount,
                                  FluidComputeReport& report) {
    if (device.GetPlatform() == RHIPlatform::Vulkan) {
        if (!device.GetDeviceInfo().supportsShaderSignedZeroInfNanPreserveFloat32) {
            report.status = FluidComputeStatus::shader_unavailable;
            report.detail = "large PBF requires Vulkan f32 signed-zero/Inf/NaN float controls; caller can use CPU fallback";
            return false;
        }
    }
    const std::size_t particleCapacity = std::bit_ceil(particleCount);
    const std::size_t cellCapacity = std::bit_ceil(cellCount);
    if (r.ready && r.particle_capacity >= particleCapacity && r.cell_capacity >= cellCapacity)
        return true;
    if (r.ready) r.Reset();
    r.device = &device;
    r.particle_capacity = particleCapacity;
    r.cell_capacity = cellCapacity;

    const std::array<std::size_t, 9> sizes{
        particleCapacity * sizeof(Particle), sizeof(GpuLargeLiquidParams),
        kMaximumLiquidObstacles * sizeof(GpuLargeSphere), cellCapacity * sizeof(std::uint32_t),
        particleCapacity * sizeof(std::uint32_t), particleCapacity * sizeof(std::array<float, 4>),
        particleCapacity * sizeof(std::array<float, 4>), particleCapacity * sizeof(float),
        particleCapacity * sizeof(Particle)};
    constexpr u32 transfer_src = u32(BufferUsageFlags::TransferSrc);
    constexpr u32 storage = u32(BufferUsageFlags::Storage) |
                            u32(BufferUsageFlags::TransferDst) |
                            u32(BufferUsageFlags::TransferSrc);
    for (std::size_t i = 0; i < 3; ++i) {
        const std::size_t uploadSize = sizes[i];
        r.upload[i] = create_buffer(device, uploadSize, GPUMemoryUsage::Dynamic,
            transfer_src, 1, static_cast<u32>(uploadSize));
        if (r.upload[i] == handles::INVALID_RESOURCE) {
            report.status = FluidComputeStatus::device_resource_failure;
            report.detail = "failed to allocate large PBF upload buffers";
            return false;
        }
    }
    for (auto& upload : r.phase_upload) {
        upload = create_buffer(device, sizeof(GpuLargeLiquidParams), GPUMemoryUsage::Dynamic,
            transfer_src, 1, sizeof(GpuLargeLiquidParams));
        if (upload == handles::INVALID_RESOURCE) {
            report.status = FluidComputeStatus::device_resource_failure;
            report.detail = "failed to allocate large PBF dispatch parameter buffers";
            return false;
        }
    }
    for (auto& phaseBuffer : r.phase_storage) {
        phaseBuffer = create_buffer(device, sizeof(GpuLargeLiquidParams), GPUMemoryUsage::Static,
            u32(BufferUsageFlags::Uniform) | u32(BufferUsageFlags::TransferDst),
            1, sizeof(GpuLargeLiquidParams));
        if (phaseBuffer == handles::INVALID_RESOURCE) {
            report.status = FluidComputeStatus::device_resource_failure;
            report.detail = "failed to allocate large PBF phase buffers";
            return false;
        }
    }
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        if (i == 1) continue;
        const u32 count = static_cast<u32>(i == 3 ? cellCapacity :
            (i == 2 ? kMaximumLiquidObstacles : particleCapacity));
        const u32 stride = static_cast<u32>(i == 0 || i == 8 ? sizeof(Particle) :
            i == 2 ? sizeof(GpuLargeSphere) :
            i == 5 || i == 6 ? sizeof(std::array<float, 4>) :
            i == 7 || i == 3 || i == 4 ? sizeof(std::uint32_t) : 1);
        r.storage[i] = create_buffer(device, sizes[i], GPUMemoryUsage::Static,
                                     storage, count, stride);
        if (r.storage[i] == handles::INVALID_RESOURCE) {
            report.status = FluidComputeStatus::device_resource_failure;
            report.detail = "failed to allocate large PBF storage buffers";
            return false;
        }
    }
    r.readback = create_buffer(device, sizes[8], GPUMemoryUsage::Readback,
        u32(BufferUsageFlags::TransferDst), static_cast<u32>(particleCapacity),
        sizeof(Particle));
    if (r.readback == handles::INVALID_RESOURCE) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to allocate large PBF readback buffer";
        return false;
    }

    const auto platform = device.GetPlatform();
    if (platform == RHIPlatform::Vulkan) {
        const auto path = utils::ShaderRegistry::ResolveShaderPath(
            "Engine/Graphics/Vulkan/Shaders/Fluid/PbfLargeStep.comp.spv");
        const auto code = read_file(path);
        if (code.empty()) {
            report.status = FluidComputeStatus::shader_unavailable;
            report.detail = std::string("large PBF Vulkan shader missing or empty: ") + path;
            return false;
        }
        if (r.shader != handles::INVALID_SHADER) device.DestroyShader(r.shader);
        r.shader = device.CreateShader(code.data(), code.size(), ShaderStage::Compute, "main");
    } else if (platform == RHIPlatform::D3D12) {
        const auto path = utils::ShaderRegistry::ResolveShaderPath(
            "EngineTest/shaders/d3d12/Fluid/PbfLargeStep.comp.cso");
        const auto code = read_file(path);
        if (code.empty()) {
            report.status = FluidComputeStatus::shader_unavailable;
            report.detail = std::string("large PBF D3D12 shader missing or empty: ") + path;
            return false;
        }
        if (r.shader != handles::INVALID_SHADER) device.DestroyShader(r.shader);
        r.shader = device.CreateShader(code.data(), code.size(), ShaderStage::Compute, "main");
    } else {
        const std::string relative = platform == RHIPlatform::Dawn
            ? "Engine/Graphics/Dawn/shaders/Fluid/PbfLargeStep.wgsl"
            : "Engine/Graphics/Metal/shaders/Fluid/PbfLargeStep.metal";
        const std::string resolved = utils::ShaderRegistry::ResolveShaderPath(relative);
        const std::vector<u8> shaderCode = read_file(resolved);
        if (shaderCode.empty()) {
            report.status = FluidComputeStatus::shader_unavailable;
            report.detail = std::string(platform == RHIPlatform::Metal
                ? "large PBF Metal shader missing or empty: "
                : "large PBF Dawn shader missing or empty: ") + resolved;
            return false;
        }
        const char* entry = platform == RHIPlatform::Metal ? "main0" : "main";
        r.shader = device.CreateShader(shaderCode.data(), shaderCode.size(),
                                       ShaderStage::Compute, entry);
    }
    if (r.shader == handles::INVALID_SHADER) {
        report.status = FluidComputeStatus::shader_unavailable;
        report.detail = "RHI rejected large PBF compute shader";
        return false;
    }

    std::array<DescriptorSetLayoutBinding, 9> bindings{};
    for (u32 i = 0; i < bindings.size(); ++i)
        bindings[i] = {i, i == 1 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer,
                       1, ShaderStage::Compute};
    for (u32 i : {0u, 1u, 2u}) bindings[i].readonly = true;
    r.set_layout = device.CreateDescriptorSetLayout({static_cast<u32>(bindings.size()), bindings.data()});
    if (r.set_layout == handles::INVALID_DESCRIPTOR_SET_LAYOUT) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to create large PBF descriptor-set layout";
        return false;
    }
    r.pipeline_layout = device.CreatePipelineLayout({1, &r.set_layout, 0, nullptr});
    if (r.pipeline_layout == handles::INVALID_PIPELINE_LAYOUT) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to create large PBF pipeline layout";
        return false;
    }
    std::array<DescriptorBufferInfo, kLargeLiquidDispatchSlots * 9> infos{};
    std::array<WriteDescriptorSet, kLargeLiquidDispatchSlots * 9> writes{};
    for (u32 slot = 0; slot < r.dispatch_sets.size(); ++slot) {
        r.dispatch_sets[slot] = device.CreateDescriptorSet({r.set_layout});
        if (r.dispatch_sets[slot] == handles::INVALID_DESCRIPTOR_SET) {
            report.status = FluidComputeStatus::device_resource_failure;
            report.detail = "failed to create large PBF phase descriptor set";
            return false;
        }
        for (u32 binding = 0; binding < 9; ++binding) {
            const u32 index = slot * 9 + binding;
            const ResourceHandle buffer = binding == 1 ? r.phase_storage[slot] : r.storage[binding];
            const u64 range = binding == 1 ? sizeof(GpuLargeLiquidParams) : sizes[binding];
            infos[index] = {buffer, 0, range};
            writes[index] = {r.dispatch_sets[slot], binding, 0, 1,
                binding == 1 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer,
                nullptr, &infos[index]};
        }
    }
    device.UpdateDescriptorSets(static_cast<u32>(writes.size()), writes.data());
    ComputePipelineDesc pipeline{};
    pipeline.computeShader = r.shader;
    pipeline.layout = r.pipeline_layout;
    pipeline.threadGroupSize = {64, 1, 1};
    r.pipeline = device.CreateComputePipeline(pipeline);
    if (r.pipeline == handles::INVALID_PIPELINE) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to create large PBF compute pipeline";
        return false;
    }
    r.command_handle = device.CreateCommandBuffer(CommandQueueType::Graphics);
    if (r.command_handle == handles::INVALID_COMMAND_BUFFER || !GetCommandBuffer(r.command_handle)) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "failed to create large PBF command buffer";
        return false;
    }
    r.ready = true;
    return true;
}

bool dispatch_large_liquid_step(RHIDeviceBase& device, CachedResources& resources,
                                const LiquidConfig& config,
                                const std::vector<SphereObstacle>& obstacles,
                                const std::vector<Particle>& particles,
                                std::vector<Particle>& output,
                                std::vector<Vec3>* obstacleImpulses,
                                FluidComputeReport& report) {
    const auto platform = device.GetPlatform();
    GpuLargeLiquidParams base{};
    if (!validate_large_liquid_shape(config, particles.size(), base, report.detail)) {
        report.status = FluidComputeStatus::unsupported_particle_count;
        return false;
    }
    base.counts[2] = static_cast<float>(obstacles.size());
    if (!create_large_liquid_pipeline(device, resources, particles.size(),
            base.grid_dimensions[3], report)) {
        resources.Reset();
        return false;
    }

    std::array<GpuLargeLiquidParams, kLargeLiquidDispatchSlots> phaseParams{};
    for (std::uint32_t predictedIndex = 0; predictedIndex < 2; ++predictedIndex) {
        for (std::uint32_t mode = 0; mode < kLargeLiquidPassCount; ++mode) {
            const std::uint32_t slot = predictedIndex * kLargeLiquidPassCount + mode;
            phaseParams[slot] = base;
            phaseParams[slot].dispatch_control[0] = mode;
            phaseParams[slot].dispatch_control[1] = predictedIndex;
            // round32 XORs each f32 bit pattern with this runtime uniform zero;
            // the observable bitcast round trip prevents multiply/add contraction.
            phaseParams[slot].dispatch_control[2] = 0u;
            phaseParams[slot].dispatch_control[3] = 0u; // reserved
        }
    }
    std::array<GpuLargeSphere, kMaximumLiquidObstacles> spheres{};
    for (std::size_t i = 0; i < obstacles.size(); ++i)
        spheres[i].center_radius = {obstacles[i].center[0], obstacles[i].center[1],
            obstacles[i].center[2], obstacles[i].radiusMeters};
    for (std::size_t i = 0; i < obstacles.size(); ++i)
        spheres[i].velocity_dynamic = {obstacles[i].velocityMetersPerSecond[0],
            obstacles[i].velocityMetersPerSecond[1], obstacles[i].velocityMetersPerSecond[2],
            obstacles[i].dynamic ? 1.0f : 0.0f};
    const std::size_t particleBytes = particles.size() * sizeof(Particle);
    const std::size_t obstacleBytes = sizeof(spheres);
    if (!map_write(device, resources.upload[0], particles.data(), particleBytes) ||
        !map_write(device, resources.upload[2], spheres.data(), obstacleBytes)) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to upload large PBF input state";
        resources.poisoned = true;
        return false;
    }
    for (std::size_t slot = 0; slot < phaseParams.size(); ++slot) {
        if (!map_write(device, resources.phase_upload[slot], &phaseParams[slot],
                       sizeof(GpuLargeLiquidParams))) {
            report.status = FluidComputeStatus::device_resource_failure;
            report.detail = "failed to upload large PBF dispatch parameters";
            resources.poisoned = true;
            return false;
        }
    }
    RHICommandBuffer* command = nullptr;
    if (!begin_cached_command(resources, command)) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "failed to begin large PBF command buffer";
        return false;
    }
    command->MemoryBarrier(PipelineStage::Host | PipelineStage::AllCommands,
        PipelineStage::Transfer, AccessFlag::HostWrite | AccessFlag::MemoryWrite,
        AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12) {
        for (u32 i : {0u, 2u})
            transition_buffer(*command, resources.storage[i], resources.storage_states[i],
                ResourceState::CopyDest);
        for (u32 slot = 0; slot < resources.phase_storage.size(); ++slot)
            transition_buffer(*command, resources.phase_storage[slot], resources.phase_states[slot],
                              ResourceState::CopyDest);
        transition_buffer(*command, resources.storage[8], resources.storage_states[8],
                          ResourceState::UnorderedAccess);
        transition_buffer(*command, resources.readback, resources.readback_state,
                          ResourceState::CopyDest);
    }
    command->CopyBuffer(resources.upload[0], resources.storage[0], 0, 0, particleBytes);
    command->CopyBuffer(resources.upload[2], resources.storage[2], 0, 0, obstacleBytes);
    for (std::size_t slot = 0; slot < phaseParams.size(); ++slot)
        command->CopyBuffer(resources.phase_upload[slot], resources.phase_storage[slot], 0,
                            0, sizeof(GpuLargeLiquidParams));
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
        AccessFlag::TransferWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    if (platform == RHIPlatform::D3D12) {
        for (u32 i : {0u, 2u})
            transition_buffer(*command, resources.storage[i], ResourceState::CopyDest,
                              ResourceState::ShaderResource);
        for (u32 slot = 0; slot < resources.phase_storage.size(); ++slot)
            transition_buffer(*command, resources.phase_storage[slot], ResourceState::CopyDest,
                              ResourceState::ShaderResource);
        for (u32 i = 3; i < 9; ++i)
            transition_buffer(*command, resources.storage[i], resources.storage_states[i],
                              ResourceState::UnorderedAccess);
    }
    auto dispatch = [&](std::uint32_t phase, std::uint32_t predictedIndex,
                        std::size_t itemCount) {
        const std::uint32_t slot = predictedIndex * kLargeLiquidPassCount + phase;
        // Metal ends the compute encoder at every memory barrier. BindComputePipeline
        // creates the next encoder; BindDescriptorSets intentionally does not, so
        // it must follow the pipeline bind on every phase or Metal silently keeps
        // replaying the previous phase's descriptor set.
        command->BindComputePipeline(resources.pipeline);
        command->BindDescriptorSets(PipelineBindPoint::Compute, resources.pipeline_layout,
            0, 1, &resources.dispatch_sets[slot], 0, nullptr);
        command->Dispatch(static_cast<u32>((itemCount + 63) / 64), 1, 1);
        command->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
            AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        return true;
    };
    bool success = dispatch(0, 0, base.grid_dimensions[3]) &&
                   dispatch(1, 0, particles.size()) &&
                   dispatch(6, 0, base.grid_dimensions[3]);
    std::uint32_t predictedIndex = 0;
    for (std::uint32_t iteration = 0; success && iteration < config.solverIterations; ++iteration) {
        if (iteration != 0) {
            success = dispatch(0, predictedIndex, base.grid_dimensions[3]) &&
                      dispatch(2, predictedIndex, particles.size()) &&
                      dispatch(6, predictedIndex, base.grid_dimensions[3]);
        }
        success = success && dispatch(3, predictedIndex, particles.size()) &&
                  dispatch(4, predictedIndex, particles.size());
        predictedIndex = 1u - predictedIndex;
    }
    success = success && dispatch(5, predictedIndex, particles.size());
    if (!success) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to update large PBF pass parameters";
        resources.poisoned = true;
        return false;
    }
    command->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
        AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12)
        transition_buffer(*command, resources.storage[8], ResourceState::UnorderedAccess,
                          ResourceState::CopySource);
    command->CopyBuffer(resources.storage[8], resources.readback, 0, 0, particleBytes);
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
        AccessFlag::TransferWrite, AccessFlag::HostRead);
    if (!finish_cached_command(device, *command, resources, report)) return false;
    if (platform == RHIPlatform::D3D12) {
        resources.storage_states[0] = ResourceState::ShaderResource;
        resources.storage_states[2] = ResourceState::ShaderResource;
        for (u32 i = 3; i < 8; ++i) resources.storage_states[i] = ResourceState::UnorderedAccess;
        resources.storage_states[8] = ResourceState::CopySource;
        resources.phase_states.fill(ResourceState::ShaderResource);
        resources.readback_state = ResourceState::CopyDest;
    }
    const void* mapped = device.MapBuffer(resources.readback, 0, particleBytes);
    if (!mapped) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "large PBF readback mapping failed";
        return false;
    }
    std::vector<Particle> next(particles.size());
    std::memcpy(next.data(), mapped, particleBytes);
    device.UnmapBuffer(resources.readback);
    if (!validate_liquid_output(config, obstacles, next, report.detail)) {
        report.status = FluidComputeStatus::invalid_input;
        return false;
    }
    if (obstacleImpulses) {
        std::vector<Vec3> impulses(obstacles.size(), Vec3{0.0f, 0.0f, 0.0f});
        for (std::size_t i = 0; i < next.size(); ++i) {
            for (std::size_t obstacleIndex = 0; obstacleIndex < obstacles.size(); ++obstacleIndex) {
                const SphereObstacle& obstacle = obstacles[obstacleIndex];
                if (!obstacle.dynamic) continue;
                Vec3 offset{};
                float distanceSquared = 0.0f;
                for (std::size_t axis = 0; axis < 3; ++axis) {
                    offset[axis] = next[i].position[axis] - obstacle.center[axis];
                    distanceSquared += offset[axis] * offset[axis];
                }
                const float distance = std::sqrt(distanceSquared);
                if (distance > obstacle.radiusMeters + config.particleRadiusMeters + 1.0e-5f)
                    continue;
                Vec3 normal{0.0f, 1.0f, 0.0f};
                if (distance > 1.0e-8f) {
                    const float inverseDistance = 1.0f / distance;
                    for (std::size_t axis = 0; axis < 3; ++axis)
                        normal[axis] = offset[axis] * inverseDistance;
                }
                float incoming = 0.0f;
                for (std::size_t axis = 0; axis < 3; ++axis)
                    incoming += (particles[i].velocity[axis] - obstacle.velocityMetersPerSecond[axis]) * normal[axis];
                if (incoming >= 0.0f) continue;
                const float magnitude = -particles[i].massKg * (1.0f + config.collisionDamping) * incoming;
                for (std::size_t axis = 0; axis < 3; ++axis)
                    impulses[obstacleIndex][axis] -= normal[axis] * magnitude;
            }
        }
        *obstacleImpulses = std::move(impulses);
    }
    output.swap(next);
    report.status = FluidComputeStatus::success;
    report.detail = "large PBF spatial-grid dispatch completed with identity order and fenced readback";
    return true;
}

bool begin_cached_command(CachedResources& r, RHICommandBuffer*& command) {
    command = GetCommandBuffer(r.command_handle);
    if (!command) return false;
    if (command->GetState() == CommandBufferState::Executed && !command->Reset()) return false;
    return command->Begin();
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

bool finish_cached_command(RHIDeviceBase& device, RHICommandBuffer& command,
                           CachedResources& r, FluidComputeReport& report) {
    if (!command.End() || !command.Submit() || !command.WaitForCompletion()) {
        device.WaitIdle();
        r.poisoned = true;
        report.status = FluidComputeStatus::command_failure;
        report.detail = "fluid command submission/completion failed; cached resources invalidated";
        return false;
    }
    return true;
}

} // namespace

struct FluidComputeSession::Impl {
    RHIDeviceBase* owner{nullptr};
    CachedResources gas;
    CachedResources liquid;
    CachedResources largeLiquid;
    ~Impl() { Reset(); }
    void Reset() {
        gas.Reset();
        liquid.Reset();
        largeLiquid.Reset();
        owner = nullptr;
    }
    bool bind_device(RHIDeviceBase& device, FluidComputeReport& report) {
        if (!owner) owner = &device;
        if (owner != &device) {
            report.status = FluidComputeStatus::invalid_input;
            report.detail = "FluidComputeSession cannot be reused with another RHI device";
            return false;
        }
        return true;
    }
};

FluidComputeSession::FluidComputeSession() : impl_(std::make_unique<Impl>()) {}
FluidComputeSession::~FluidComputeSession() = default;
FluidComputeSession::FluidComputeSession(FluidComputeSession&&) noexcept = default;
FluidComputeSession& FluidComputeSession::operator=(FluidComputeSession&&) noexcept = default;
void FluidComputeSession::Reset() { if (impl_) impl_->Reset(); }

FluidComputeReport FluidComputeSession::DispatchGasStep(RHIDeviceBase& device,
        const GasConfig& config, const std::vector<GasObstacle>& obstacles,
        const std::vector<GasParticle>& particles, std::vector<GasParticle>& gpu_particles) {
    FluidComputeReport report;
    report.device_name = device.GetDeviceInfo().deviceName;
    const RHIPlatform platform = device.GetPlatform();
    if (!supported_backend(platform)) {
        report.status = FluidComputeStatus::unsupported_backend;
        report.detail = "RHI backend has no fluid compute shader";
        return report;
    }
    if (particles.empty() || particles.size() > kMaximumGasParticles) {
        report.status = FluidComputeStatus::unsupported_particle_count;
        report.detail = "GPU gas path accepts 1 to 256 particles";
        return report;
    }
    if (obstacles.size() > kMaximumGasObstacles) {
        report.status = FluidComputeStatus::unsupported_obstacle_count;
        report.detail = "GPU gas path accepts at most one AABB obstacle";
        return report;
    }
    if (!impl_->bind_device(device, report)) return report;
    if (impl_->gas.poisoned) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "cached gas resources are invalid after a previous command failure";
        return report;
    }
    if (!validate_gas_input(config, obstacles, particles, report.detail)) {
        report.status = FluidComputeStatus::invalid_input;
        return report;
    }
    if (!create_cached_pipeline(device, impl_->gas, false, kMaximumGasParticles,
            kMaximumGasParticles, sizeof(GasParticle), sizeof(GpuParams), 0, 0, report)) {
        impl_->gas.Reset();
        return report;
    }

    const std::size_t particle_bytes = particles.size() * sizeof(GasParticle);
    const GpuParams params = make_gas_params(config, obstacles, particles.size());
    if (!map_write(device, impl_->gas.upload[0], particles.data(), particle_bytes) ||
        !map_write(device, impl_->gas.upload[1], &params, sizeof(params))) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to write reusable gas upload buffers";
        return report;
    }
    RHICommandBuffer* command = nullptr;
    if (!begin_cached_command(impl_->gas, command)) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "failed to begin reusable gas command buffer";
        return report;
    }
    command->MemoryBarrier(PipelineStage::Host | PipelineStage::AllCommands,
        PipelineStage::Transfer, AccessFlag::HostWrite | AccessFlag::MemoryWrite,
        AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12) {
        for (u32 i = 0; i < 2; ++i)
            transition_buffer(*command, impl_->gas.storage[i], impl_->gas.storage_states[i], ResourceState::CopyDest);
        transition_buffer(*command, impl_->gas.readback, impl_->gas.readback_state, ResourceState::CopyDest);
    }
    command->CopyBuffer(impl_->gas.upload[0], impl_->gas.storage[0], 0, 0, particle_bytes);
    command->CopyBuffer(impl_->gas.upload[1], impl_->gas.storage[1], 0, 0, sizeof(params));
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
        AccessFlag::TransferWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    if (platform == RHIPlatform::D3D12) {
        transition_buffer(*command, impl_->gas.storage[0], ResourceState::CopyDest, ResourceState::UnorderedAccess);
        transition_buffer(*command, impl_->gas.storage[1], ResourceState::CopyDest, ResourceState::ShaderResource);
    }
    command->BindComputePipeline(impl_->gas.pipeline);
    command->BindDescriptorSets(PipelineBindPoint::Compute, impl_->gas.pipeline_layout,
                                0, 1, &impl_->gas.set, 0, nullptr);
    command->Dispatch((static_cast<u32>(particles.size()) + 63u) / 64u, 1, 1);
    command->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
        AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12)
        transition_buffer(*command, impl_->gas.storage[0], ResourceState::UnorderedAccess, ResourceState::CopySource);
    command->CopyBuffer(impl_->gas.storage[0], impl_->gas.readback, 0, 0, particle_bytes);
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
        AccessFlag::TransferWrite, AccessFlag::HostRead);
    if (!finish_cached_command(device, *command, impl_->gas, report)) return report;
    if (platform == RHIPlatform::D3D12) {
        impl_->gas.storage_states[0] = ResourceState::CopySource;
        impl_->gas.storage_states[1] = ResourceState::ShaderResource;
        impl_->gas.readback_state = ResourceState::CopyDest;
    }
    const void* mapped = device.MapBuffer(impl_->gas.readback, 0, particle_bytes);
    if (!mapped) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "gas readback mapping failed";
        return report;
    }
    std::vector<GasParticle> next(particles.size());
    std::memcpy(next.data(), mapped, particle_bytes);
    device.UnmapBuffer(impl_->gas.readback);
    if (!validate_gas_output(config, obstacles, next, report.detail)) {
        report.status = FluidComputeStatus::invalid_input;
        return report;
    }
    gpu_particles.swap(next);
    report.status = FluidComputeStatus::success;
    report.detail = "reused gas compute pipeline and buffers; fenced readback completed";
    return report;
}

FluidComputeReport FluidComputeSession::DispatchLiquidStep(RHIDeviceBase& device,
        const LiquidConfig& config, const std::vector<SphereObstacle>& obstacles,
        const std::vector<Particle>& particles, std::vector<Particle>& gpu_particles,
        std::vector<Vec3>* obstacleImpulses) {
    FluidComputeReport report;
    report.device_name = device.GetDeviceInfo().deviceName;
    const RHIPlatform platform = device.GetPlatform();
    if (!supported_backend(platform)) {
        report.status = FluidComputeStatus::unsupported_backend;
        report.detail = "RHI backend has no PBF compute shader";
        return report;
    }
    if (particles.empty() || particles.size() > kMaximumLargeLiquidParticles) {
        report.status = FluidComputeStatus::unsupported_particle_count;
        report.detail = "GPU PBF accepts at most 100,000 particles";
        return report;
    }
    if (obstacles.size() > kMaximumLiquidObstacles) {
        report.status = FluidComputeStatus::unsupported_obstacle_count;
        report.detail = "GPU PBF path accepts at most four sphere obstacles";
        return report;
    }
    if (!impl_->bind_device(device, report)) return report;
    const bool hasDynamicObstacle = std::any_of(obstacles.begin(), obstacles.end(),
        [](const SphereObstacle& obstacle) { return obstacle.dynamic; });
    if (particles.size() > kMaximumLiquidParticles || hasDynamicObstacle) {
        if (impl_->largeLiquid.poisoned) {
            report.status = FluidComputeStatus::command_failure;
            report.detail = "cached large PBF resources were invalidated after a command failure";
            return report;
        }
        if (!validate_liquid_input(config, obstacles, particles, report.detail)) {
            report.status = FluidComputeStatus::invalid_input;
            return report;
        }
        if (!dispatch_large_liquid_step(device, impl_->largeLiquid, config, obstacles,
                                        particles, gpu_particles, obstacleImpulses, report))
            return report;
        report.detail += "; stable particle identity preserved";
        return report;
    }
    if (impl_->liquid.poisoned) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "cached PBF resources are invalid after a previous command failure";
        return report;
    }
    if (!validate_liquid_input(config, obstacles, particles, report.detail)) {
        report.status = FluidComputeStatus::invalid_input;
        return report;
    }
    if (!create_cached_pipeline(device, impl_->liquid, true, kMaximumLiquidParticles,
            kMaximumLiquidParticles, sizeof(Particle), sizeof(GpuLiquidParams), sizeof(GpuSphere),
            kMaximumLiquidObstacles, report)) {
        impl_->liquid.Reset();
        return report;
    }

    const std::size_t particle_bytes = particles.size() * sizeof(Particle);
    const GpuLiquidParams params = make_liquid_params(config, obstacles, particles.size());
    std::array<GpuSphere, kMaximumLiquidObstacles> spheres{};
    for (std::size_t i = 0; i < obstacles.size(); ++i)
        spheres[i].center_radius = {obstacles[i].center[0], obstacles[i].center[1],
                                    obstacles[i].center[2], obstacles[i].radiusMeters};
    const std::size_t obstacle_bytes = sizeof(spheres);
    if (!map_write(device, impl_->liquid.upload[0], particles.data(), particle_bytes) ||
        !map_write(device, impl_->liquid.upload[1], &params, sizeof(params)) ||
        !map_write(device, impl_->liquid.upload[2], spheres.data(), obstacle_bytes)) {
        report.status = FluidComputeStatus::device_resource_failure;
        report.detail = "failed to write reusable PBF upload buffers";
        return report;
    }
    RHICommandBuffer* command = nullptr;
    if (!begin_cached_command(impl_->liquid, command)) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "failed to begin reusable PBF command buffer";
        return report;
    }
    command->MemoryBarrier(PipelineStage::Host | PipelineStage::AllCommands,
        PipelineStage::Transfer, AccessFlag::HostWrite | AccessFlag::MemoryWrite,
        AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12) {
        for (u32 i = 0; i < 3; ++i)
            transition_buffer(*command, impl_->liquid.storage[i], impl_->liquid.storage_states[i], ResourceState::CopyDest);
        transition_buffer(*command, impl_->liquid.readback, impl_->liquid.readback_state, ResourceState::CopyDest);
    }
    command->CopyBuffer(impl_->liquid.upload[0], impl_->liquid.storage[0], 0, 0, particle_bytes);
    command->CopyBuffer(impl_->liquid.upload[1], impl_->liquid.storage[1], 0, 0, sizeof(params));
    command->CopyBuffer(impl_->liquid.upload[2], impl_->liquid.storage[2], 0, 0, obstacle_bytes);
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
        AccessFlag::TransferWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
    if (platform == RHIPlatform::D3D12) {
        transition_buffer(*command, impl_->liquid.storage[0], ResourceState::CopyDest, ResourceState::UnorderedAccess);
        transition_buffer(*command, impl_->liquid.storage[1], ResourceState::CopyDest, ResourceState::ShaderResource);
        transition_buffer(*command, impl_->liquid.storage[2], ResourceState::CopyDest, ResourceState::ShaderResource);
    }
    command->BindComputePipeline(impl_->liquid.pipeline);
    command->BindDescriptorSets(PipelineBindPoint::Compute, impl_->liquid.pipeline_layout,
                                0, 1, &impl_->liquid.set, 0, nullptr);
    command->Dispatch(1, 1, 1);
    command->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
        AccessFlag::ShaderWrite, AccessFlag::TransferRead);
    if (platform == RHIPlatform::D3D12)
        transition_buffer(*command, impl_->liquid.storage[0], ResourceState::UnorderedAccess, ResourceState::CopySource);
    command->CopyBuffer(impl_->liquid.storage[0], impl_->liquid.readback, 0, 0, particle_bytes);
    command->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
        AccessFlag::TransferWrite, AccessFlag::HostRead);
    if (!finish_cached_command(device, *command, impl_->liquid, report)) return report;
    if (platform == RHIPlatform::D3D12) {
        impl_->liquid.storage_states[0] = ResourceState::CopySource;
        impl_->liquid.storage_states[1] = ResourceState::ShaderResource;
        impl_->liquid.storage_states[2] = ResourceState::ShaderResource;
        impl_->liquid.readback_state = ResourceState::CopyDest;
    }
    const void* mapped = device.MapBuffer(impl_->liquid.readback, 0, particle_bytes);
    if (!mapped) {
        report.status = FluidComputeStatus::command_failure;
        report.detail = "PBF readback mapping failed";
        return report;
    }
    std::vector<Particle> next(particles.size());
    std::memcpy(next.data(), mapped, particle_bytes);
    device.UnmapBuffer(impl_->liquid.readback);
    if (!validate_liquid_output(config, obstacles, next, report.detail)) {
        report.status = FluidComputeStatus::invalid_input;
        return report;
    }
    gpu_particles.swap(next);
    report.status = FluidComputeStatus::success;
    report.detail = "reused PBF compute pipeline and buffers; fenced readback completed";
    if (obstacleImpulses)
        obstacleImpulses->assign(obstacles.size(), Vec3{0.0f, 0.0f, 0.0f});
    return report;
}

FluidComputeReport DispatchGasStep(RHIDeviceBase& device, const GasConfig& config,
        const std::vector<GasObstacle>& obstacles, const std::vector<GasParticle>& particles,
        std::vector<GasParticle>& gpu_particles) {
    FluidComputeSession one_step;
    return one_step.DispatchGasStep(device, config, obstacles, particles, gpu_particles);
}

FluidComputeReport DispatchLiquidStep(RHIDeviceBase& device, const LiquidConfig& config,
        const std::vector<SphereObstacle>& obstacles, const std::vector<Particle>& particles,
        std::vector<Particle>& gpu_particles, std::vector<Vec3>* obstacleImpulses) {
    FluidComputeSession one_step;
    return one_step.DispatchLiquidStep(device, config, obstacles, particles, gpu_particles,
                                       obstacleImpulses);
}

} // namespace prism::graphics::fluid
