#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(ENABLE_VULKAN)
#define STABLE_COMPACTION_VULKAN 1
#endif

using namespace primal;
using namespace primal::graphics::rhi;

namespace {
constexpr u32 kGroupSize = 64;
constexpr u32 kCanary = 0xC0FFEE11u;
constexpr u32 kInputCanary = 0xA55A1234u;
constexpr u32 kListCanary = 0xD15EA5E0u;
constexpr u32 kCommandCanary = 0xBADC0DE0u;
constexpr std::array<u32, 7> kCapacities{0, 1, 63, 64, 65, 129, 2278};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Byte-for-byte CullingUniforms ABI used by GPUCullingPipeline.wgsl and Metal.
// Three matrices + camera float4 + 17 scalar words = 276 bytes, rounded to
// 288 by the 16-byte uniform alignment.
struct alignas(16) CullingUniforms {
    primal::math::m4x4 view{}, projection{}, viewProjection{};
    primal::math::v4 camera{};
    float nearPlane{}, farPlane{};
    u32 frameIndex{}, unusedCullingOptions[6]{};
    u32 instanceCount{}, clusterCount{}, forcePassAll{}, debugOutput{}, totalMeshletCount{};
    float viewForwardSign{};
    u32 padding[2]{};
};
static_assert(sizeof(CullingUniforms) == 288);
static_assert(offsetof(CullingUniforms, clusterCount) == 248);
static_assert(offsetof(CullingUniforms, totalMeshletCount) == 260);

struct Row {
    u32 visible;
    u32 clusterId;
    u32 instanceId, lod, frame;
    float x, y, z, radius;
    u32 scratch[3];
};
static_assert(sizeof(Row) == 48);

struct Readback {
    ResourceHandle buffer;
    void* destination;
    u64 size;
};

struct Fixture {
    RHIDeviceBase* device{};
    utl::vector<ResourceHandle> buffers;
    utl::vector<ShaderHandle> shaders;
    utl::vector<PipelineHandle> pipelines;
    PipelineLayoutHandle pipelineLayout{handles::INVALID_PIPELINE_LAYOUT};
    DescriptorSetLayoutHandle setLayout{handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    DescriptorSetHandle descriptorSet{handles::INVALID_DESCRIPTOR_SET};

    explicit Fixture(RHIDeviceBase* sharedDevice) : device(sharedDevice) {}
    ~Fixture() {
        if (!device) return;
        if (descriptorSet != handles::INVALID_DESCRIPTOR_SET) device->DestroyDescriptorSet(descriptorSet);
        for (auto p : pipelines) if (p != handles::INVALID_PIPELINE) device->DestroyPipeline(p);
        if (pipelineLayout != handles::INVALID_PIPELINE_LAYOUT) device->DestroyPipelineLayout(pipelineLayout);
        if (setLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device->DestroyDescriptorSetLayout(setLayout);
        for (auto s : shaders) if (s != handles::INVALID_SHADER) device->DestroyShader(s);
        for (auto b : buffers) if (b != handles::INVALID_RESOURCE) device->DestroyBuffer(b);
    }
    ResourceHandle makeBuffer(u64 size, GPUMemoryUsage usage, u32 flags, const void* initial = nullptr) {
        BufferDesc desc{};
        desc.size = size;
        desc.type = BufferType::Raw;
        desc.memoryUsage = usage;
        desc.usage = usage;
        desc.bindFlags = flags;
        desc.name = "StableClusterCompactionFixture";
        auto handle = device->CreateBuffer(desc);
        check(handle != handles::INVALID_RESOURCE, "create buffer");
        buffers.push_back(handle);
        if (initial) check(device->UpdateBufferData(handle, initial, size), "initialize buffer");
        return handle;
    }
    struct Binding {
        u32 index;
        const void* initial;
        u64 size;
        u64 range{}; // default to the full allocation
    };
    std::array<ResourceHandle, 13> bind(std::initializer_list<Binding> entries) {
        const auto count = static_cast<u32>(entries.size());
        utl::vector<DescriptorSetLayoutBinding> layouts(count);
        utl::vector<DescriptorBufferInfo> infos(count);
        utl::vector<WriteDescriptorSet> writes(count);
        std::array<ResourceHandle, 13> resources{};
        u32 i = 0;
        for (const auto& entry : entries) {
            const u32 slot = entry.index;
            check(slot < resources.size(), "unexpected culling binding");
            const auto type = slot == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer;
            const auto flags = slot == 2 ? BufferUsageFlags::Uniform : BufferUsageFlags::Storage | BufferUsageFlags::TransferSrc;
            layouts[i] = {slot, type, 1, ShaderStage::Compute, nullptr};
            // Stage 4 writes 4 and 9. WGSL Stage 6 also uses word 9 of each block's first row.
            layouts[i].readonly = slot == 0 || slot == 11 || slot == 12;
            resources[slot] = makeBuffer(entry.size, GPUMemoryUsage::Dynamic, static_cast<u32>(flags), entry.initial);
            infos[i] = {resources[slot], 0, entry.range ? entry.range : entry.size};
            ++i;
        }
        setLayout = device->CreateDescriptorSetLayout({count, layouts.data()});
        check(setLayout != handles::INVALID_DESCRIPTOR_SET_LAYOUT, "create set layout");
        pipelineLayout = device->CreatePipelineLayout({1, &setLayout});
        check(pipelineLayout != handles::INVALID_PIPELINE_LAYOUT, "create pipeline layout");
        descriptorSet = device->CreateDescriptorSet({setLayout});
        check(descriptorSet != handles::INVALID_DESCRIPTOR_SET, "create descriptor set");
        for (i = 0; i < count; ++i)
            writes[i] = {descriptorSet, layouts[i].binding, 0, 1, layouts[i].descriptorType, nullptr, &infos[i]};
        device->UpdateDescriptorSets(count, writes.data());
        return resources;
    }
    void addPipeline(const void* shaderBytes, size_t shaderSize, const char* entrypoint) {
        auto shader = device->CreateShader(shaderBytes, shaderSize, ShaderStage::Compute, entrypoint);
        check(shader != handles::INVALID_SHADER, "create compute shader");
        shaders.push_back(shader);
        ComputePipelineDesc desc{};
        desc.layout = pipelineLayout;
        desc.computeShader = shader;
        desc.threadGroupSize = {kGroupSize, 1, 1};
        auto pipeline = device->CreateComputePipeline(desc);
        check(pipeline != handles::INVALID_PIPELINE, "create compute pipeline");
        pipelines.push_back(pipeline);
    }
    void dispatchAndRead(const void* shader, size_t size, std::initializer_list<const char*> stages,
                         std::initializer_list<Readback> outputs) {
        for (auto stage : stages) addPipeline(shader, size, stage);
        u64 bytes = 0;
        for (const auto& out : outputs) bytes += out.size;
        auto readback = makeBuffer(bytes, GPUMemoryUsage::Readback, static_cast<u32>(BufferUsageFlags::TransferDst));
        auto handle = device->CreateCommandBuffer(CommandQueueType::Compute);
        check(handle != handles::INVALID_COMMAND_BUFFER, "create command buffer");
        auto* cmd = GetCommandBuffer(handle);
        check(cmd && cmd->Reset() && cmd->Begin(), "begin command buffer");
        cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
            AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        for (size_t i = 0; i < pipelines.size(); ++i) {
            if (i) cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            cmd->BindComputePipeline(pipelines[i]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, pipelineLayout, 0, 1, &descriptorSet, 0, nullptr);
            cmd->Dispatch(1, 1, 1); // one 64-lane group, including the empty stable scan
        }
        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
            AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        u64 offset = 0;
        for (const auto& out : outputs) {
            cmd->CopyBuffer(out.buffer, readback, 0, offset, out.size);
            offset += out.size;
        }
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
            AccessFlag::TransferWrite, AccessFlag::HostRead);
        check(cmd->End(), "end command buffer");
        check(cmd->Submit(0), "submit command buffer");
        check(cmd->WaitForCompletion(), "wait for GPU completion");
        device->DestroyCommandBuffer(handle);

        auto* mapped = static_cast<const u8*>(device->MapBuffer(readback, 0, bytes));
        check(mapped != nullptr, "map readback");
        offset = 0;
        for (const auto& out : outputs) {
            std::memcpy(out.destination, mapped + offset, out.size);
            offset += out.size;
        }
        device->UnmapBuffer(readback);
    }
};

std::vector<u8> readFile(const char* path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    check(bool(file), "open shader module");
    auto size = file.tellg();
    check(size > 0, "shader module is empty");
    std::vector<u8> bytes(static_cast<size_t>(size));
    file.seekg(0);
    check(bool(file.read(reinterpret_cast<char*>(bytes.data()), size)), "read shader module");
    return bytes;
}

void checkCommand(const std::array<u32, 6>& command, u32 expected) {
    check(command[0] == 384u && command[1] == expected && command[2] == 0u && command[3] == 0u,
        "indirect command does not match compacted count");
    check(command[4] == kCommandCanary && command[5] == kCommandCanary,
        "indirect command write crossed its guard words");
}

void runCase(RHIDeviceBase* device, const void* shader, size_t shaderSize, u32 capacity) {
    Fixture f(device);
    CullingUniforms uniforms{};
    uniforms.clusterCount = capacity;
    std::vector<u32> rowStorage(std::max<u32>(capacity, 1) * 12u, kInputCanary);
    std::vector<u32> expected;
    for (u32 i = 0; i < capacity; ++i) {
        const u32 id = capacity - 1u - i; // intentionally non-ascending input order
        const bool hidden = (i % 5u) == 1u;
        const bool outOfRange = (i % 7u) == 3u;
        rowStorage[i * 12u] = hidden ? 0u : 1u;
        rowStorage[i * 12u + 1u] = outOfRange ? capacity + 11u + i : id;
        if (!hidden && !outOfRange) expected.push_back(id);
    }
    // An oversized counter must be clamped before inspecting any row past capacity.
    const u32 submittedRows = capacity == 0 ? 0u : capacity + 1u;
    const u64 inputBytes = u64(std::max<u32>(capacity, 1) * 12u) * sizeof(u32);
    std::vector<u32> list(capacity + 1u, kListCanary);
    std::array<u32, 6> command;
    command.fill(kCommandCanary);
    u32 visibleCount = kCanary;
    u32 inputCount = submittedRows;

    const auto buffers = f.bind({
        {2, &uniforms, sizeof(uniforms)}, {4, rowStorage.data(), inputBytes},
        {5, &visibleCount, sizeof(visibleCount)},
        {6, list.data(), list.size() * sizeof(u32), std::max<u64>(1, capacity) * sizeof(u32)},
        {7, command.data(), sizeof(command)}, {9, &inputCount, sizeof(inputCount)},
    });
    f.dispatchAndRead(shader, shaderSize, {"stage6_compact_stable", "stage7_build_indirect_commands"}, {
        {buffers[5], &visibleCount, sizeof(visibleCount)},
        {buffers[6], list.data(), list.size() * sizeof(u32)},
        {buffers[7], command.data(), sizeof(command)},
    });

    check(visibleCount == expected.size(), "visible count differs from CPU reference");
    check(std::equal(expected.begin(), expected.end(), list.begin()), "stable output order differs from input order");
    for (size_t i = expected.size(); i < list.size(); ++i)
        check(list[i] == kListCanary, "compaction wrote past visible count");
    checkCommand(command, static_cast<u32>(expected.size()));
    std::cout << "[STABLE_CLUSTER_COMPACTION] platform=" << (device->GetPlatform() == RHIPlatform::Vulkan ? "Vulkan" : "Metal")
              << " capacity=" << capacity << " rows=" << submittedRows << " visible=" << visibleCount
              << " group_size=" << kGroupSize << " order=stable guards=ok indirect=ok\n";
}

void runExpansion(RHIDeviceBase* device, const void* shader, size_t size, bool force, bool mapped) {
    namespace rhimath = primal::graphics::rhi::math;
    constexpr u32 split = 256, total = split + 257;
    struct ClusterMapEntry { u32 meshlet, owner, material, padding; };
    static_assert(sizeof(ClusterMapEntry) == 16 && sizeof(RHIMeshlet) == 64);

    CullingUniforms uniforms{};
    uniforms.nearPlane = 0.1f;
    uniforms.farPlane = 100.f;
    uniforms.viewForwardSign = -1.f;
    uniforms.view = rhimath::MatrixIdentity();
    uniforms.viewProjection = uniforms.projection = rhimath::CreatePerspectiveMatrix(
        std::numbers::pi_v<float> / 2.f, 1.f, uniforms.nearPlane, uniforms.farPlane);
    uniforms.instanceCount = 2;
    uniforms.clusterCount = total;
    uniforms.forcePassAll = force;
    uniforms.frameIndex = 37;
    uniforms.totalMeshletCount = mapped ? total + 1 : 0;

    std::array<graphics::InstanceData, 2> instances{};
    std::array<std::array<u32, 4>, 2> visibility{};
    for (u32 i = 0; i < instances.size(); ++i) {
        auto& inst = instances[i];
        inst.world_matrix = inst.inverse_world_matrix = uniforms.view;
        inst.cluster_count = i ? 257 : split;
        inst.cluster_start = inst.cluster_map_base = i ? split : 0;
        inst.bounds_center = {4.f, 0.f, -20.f};
        inst.bounds_radius = 4.5f;
        visibility[i] = {force ? 0u : 1u, i, 2u, 0u}; // force must bypass hidden instances
    }
    std::array<RHIMeshlet, total + 1> meshlets{};
    std::array<ClusterMapEntry, total> map{};
    for (u32 i = 0; i < total; ++i) {
        // Leave a gap between geometries. A flat cluster ID is not a global meshlet ID.
        const u32 owner = i < split ? 0u : 1u;
        map[i] = {i + owner, owner, 0, 0};
        auto& m = meshlets[map[i].meshlet];
        m.center[0] = i == 0 ? 8.f : (i - 1) / 64.f;
        m.center[2] = -20.f;
        m.radius = 0.5f;
        m.cone_axis[2] = 1.f; // front-facing, including off-axis meshlet zero
    }

    std::array<Row, total + 1> rows{};
    std::memset(rows.data(), 0xa5, sizeof(rows));
    const Row guard = rows.back();
    std::array<u32, 2> expanded{kCanary, kInputCanary}, visible{kCanary, kInputCanary};
    std::array<u32, total + 1> list;
    list.fill(kListCanary);
    std::array<u32, 6> command;
    command.fill(kCommandCanary);

    Fixture f(device);
    const auto buffers = f.bind({
        {0, instances.data(), sizeof(instances)}, {1, visibility.data(), sizeof(visibility)},
        {2, &uniforms, sizeof(uniforms)}, {4, rows.data(), sizeof(rows)},
        {5, visible.data(), sizeof(visible)}, {6, list.data(), sizeof(list)},
        {7, command.data(), sizeof(command)}, {9, expanded.data(), sizeof(expanded)},
        {10, nullptr, 256}, // Metal debug binding, debug output disabled
        {11, meshlets.data(), mapped ? sizeof(meshlets) : sizeof(RHIMeshlet)},
        {12, map.data(), mapped ? sizeof(map) : sizeof(ClusterMapEntry)},
    });
    f.dispatchAndRead(shader, size, {"stage4_cluster_expansion", "stage6_compact_stable",
                                   "stage7_build_indirect_commands"}, {
        {buffers[4], rows.data(), sizeof(rows)}, {buffers[5], visible.data(), sizeof(visible)},
        {buffers[6], list.data(), sizeof(list)}, {buffers[7], command.data(), sizeof(command)},
        {buffers[9], expanded.data(), sizeof(expanded)},
    });

    check(expanded[0] == total, "Stage 4 dropped an in-frustum cluster or truncated an instance");
    check(visible[0] == total, "Stage 6 count differs from Stage 4");
    check(visible[1] == kInputCanary && expanded[1] == kInputCanary, "counter guard overwritten");
    check(std::memcmp(&guard, &rows.back(), sizeof(Row)) == 0, "Stage 4 row guard overwritten");
    check(list.back() == kListCanary, "Stage 6 list guard overwritten");
    for (u32 i = 0; i < total; ++i) {
        const Row& row = rows[i];
        check(row.visible == 1 && row.clusterId == i && row.instanceId == map[i].owner &&
              row.lod == (force ? 0u : 2u) && row.frame == uniforms.frameIndex, "Stage 4 row metadata");
        const auto& m = meshlets[map[i].meshlet];
        check(row.x == (mapped ? m.center[0] : 4.f) && row.y == 0.f && row.z == -20.f &&
              row.radius == (mapped ? m.radius : 4.5f), "Stage 4 mapped or fallback sphere");
        check(list[i] == i, "Stage 6 dropped, duplicated or reordered a cluster");
    }
    checkCommand(command, total);
    std::cout << "[CLUSTER_EXPANSION] platform=" << (device->GetPlatform() == RHIPlatform::Vulkan ? "Vulkan" : "Metal")
              << " force_pass=" << force << " mapped=" << mapped << " instances=256+257 rows=" << expanded[0]
              << " visible=" << visible[0] << " spheres=ok order=stable guards=ok indirect=ok\n";
}

void runLargeIndirect(RHIDeviceBase* device, const void* shader, size_t size) {
    // Stage 7 counts clusters, independent of the 100000-instance expansion limit.
    constexpr u32 count = 100001;
    CullingUniforms uniforms{};
    uniforms.instanceCount = 1;
    uniforms.clusterCount = count;
    utl::vector<u32> list(count);
    for (u32 i = 0; i < count; ++i) list[i] = i;
    std::array<u32, 6> command;
    command.fill(kCommandCanary);
    Fixture f(device);
    const auto buffers = f.bind({
        {2, &uniforms, sizeof(uniforms)}, {5, &count, sizeof(count)},
        {6, list.data(), count * sizeof(u32)}, {7, command.data(), sizeof(command)},
    });
    f.dispatchAndRead(shader, size, {"stage7_build_indirect_commands"},
                      {{buffers[7], command.data(), sizeof(command)}});
    checkCommand(command, count);
    std::cout << "[CLUSTER_EXPANSION] platform=" << (device->GetPlatform() == RHIPlatform::Vulkan ? "Vulkan" : "Metal")
              << " stage=7 clusters=" << command[1] << " guards=ok indirect=ok\n";
}

void run(RHIPlatform platform, bool expand) {
    std::vector<u8> bytes;
    if (platform == RHIPlatform::Vulkan) {
#if defined(STABLE_COMPACTION_VULKAN)
        const char* overridePath = std::getenv("STABLE_COMPACTION_VULKAN_SPV");
        bytes = readFile(overridePath ? overridePath : STABLE_COMPACTION_VULKAN_SPV);
#else
        throw std::runtime_error("Vulkan backend is not built");
#endif
    } else if (platform == RHIPlatform::Metal) {
#if defined(STABLE_COMPACTION_METAL_SOURCE)
        bytes = readFile(STABLE_COMPACTION_METAL_SOURCE);
#else
        throw std::runtime_error("Metal backend is not built on this platform");
#endif
    }
    DeviceDesc desc{};
    desc.platform = platform;
    desc.enableValidation = true;
    desc.enableDebug = true;
    const std::unique_ptr<RHIDeviceBase, decltype(&DestroyRHIDevice)> device(CreateRHIDevice(desc), DestroyRHIDevice);
    check(device != nullptr, "create RHI device");
    if (expand) {
        runExpansion(device.get(), bytes.data(), bytes.size(), false, true);
        runExpansion(device.get(), bytes.data(), bytes.size(), true, true);
        runExpansion(device.get(), bytes.data(), bytes.size(), false, false);
        runLargeIndirect(device.get(), bytes.data(), bytes.size());
    } else {
        for (u32 capacity : kCapacities)
            runCase(device.get(), bytes.data(), bytes.size(), capacity);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool expand = argc == 3 && std::string(argv[2]) == "expand";
        check(argc == 2 || expand, "usage: TestStableClusterCompaction <vulkan|metal> [expand]");
        const std::string backend = argv[1];
        if (backend == "vulkan") run(RHIPlatform::Vulkan, expand);
        else if (backend == "metal") run(RHIPlatform::Metal, expand);
        else throw std::runtime_error("unknown backend");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[STABLE_CLUSTER_COMPACTION] FAIL " << e.what() << '\n';
        return 1;
    }
}
