#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Nanite/ClusterBatchPlan.h"

#include <algorithm>
#include <array>
#include <bit>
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
u32 scanWidth = kGroupSize;
bool playerModule = false;
constexpr u32 kCanary = 0xC0FFEE11u;
constexpr u32 kInputCanary = 0xA55A1234u;
constexpr u32 kListCanary = 0xD15EA5E0u;
constexpr u32 kCommandCanary = 0xBADC0DE0u;
constexpr std::array<u32, 7> kCapacities{0, 1, 63, 64, 65, 129, 2278};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Byte-for-byte CullingUniforms ABI used by GPUCullingPipeline.wgsl and Metal.
// Three matrices + camera float4 + 19 scalar words = 284 bytes, rounded to
// 288 by the 16-byte uniform alignment.
struct alignas(16) CullingUniforms {
    primal::math::m4x4 view{}, projection{}, viewProjection{};
    primal::math::v4 camera{};
    float nearPlane{}, farPlane{};
    u32 frameIndex{}, unusedCullingOptions[6]{};
    u32 instanceCount{}, clusterCount{}, forcePassAll{}, debugOutput{}, totalMeshletCount{};
    float viewForwardSign{};
    u32 globalClusterBase{}, packedBatch{};
    float clipGuardX{}, clipGuardY{};
};
static_assert(sizeof(CullingUniforms) == 288);
static_assert(offsetof(CullingUniforms, clusterCount) == 248);
static_assert(offsetof(CullingUniforms, totalMeshletCount) == 260);
static_assert(offsetof(CullingUniforms, globalClusterBase) == 268);
static_assert(offsetof(CullingUniforms, packedBatch) == 272);
static_assert(offsetof(CullingUniforms, clipGuardX) == 276);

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
        const bool scan = std::strcmp(entrypoint, "stage6_compact_stable") == 0;
        desc.threadGroupSize = {scan ? scanWidth : kGroupSize, 1, 1};
        auto pipeline = device->CreateComputePipeline(desc);
        check(pipeline != handles::INVALID_PIPELINE, "create compute pipeline");
        pipelines.push_back(pipeline);
    }
    void dispatchAndRead(const void* shader, size_t size, std::initializer_list<const char*> stages,
                         std::initializer_list<Readback> outputs, u32 expansionItems = 0) {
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
            // Stage 4 dispatches per cluster for packed batches. Scan and command each own one group.
            const bool expand = std::strcmp(stages.begin()[i], "stage4_cluster_expansion") == 0;
            cmd->Dispatch(expand ? (expansionItems + kGroupSize - 1) / kGroupSize : 1, 1, 1);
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
    uniforms.totalMeshletCount = uniforms.clusterCount = capacity;
    std::vector<u32> rowStorage(std::max<u32>(capacity, 1) * 12u, kInputCanary);
    std::vector<u32> expected;
    for (u32 i = 0; i < capacity; ++i) {
        const u32 id = capacity - 1u - i; // intentionally non-ascending input order
        const bool hidden = (i % 5u) == 1u;
        const bool outOfRange = (i % 7u) == 3u;
        rowStorage[i * 12u] = hidden ? 0u : 1u;
        rowStorage[i * 12u + 1u] = outOfRange ? capacity + 11u + i : id;
        rowStorage[i * 12u + 2u] = i + 19;
        if (!hidden && !outOfRange) expected.insert(expected.end(), {i + 19, id});
    }
    // An oversized counter must be clamped before inspecting any row past capacity.
    const u32 submittedRows = capacity == 0 ? 0u : capacity + 1u;
    const u64 inputBytes = u64(std::max<u32>(capacity, 1) * 12u) * sizeof(u32);
    std::vector<u32> list(2 * capacity + 1u, kListCanary);
    std::array<u32, 6> command;
    command.fill(kCommandCanary);
    u32 visibleCount = kCanary;
    u32 inputCount = submittedRows;

    const auto buffers = f.bind({
        {2, &uniforms, sizeof(uniforms)}, {4, rowStorage.data(), inputBytes},
        {5, &visibleCount, sizeof(visibleCount)},
        {6, list.data(), list.size() * sizeof(u32), std::max<u64>(1, 2 * capacity) * sizeof(u32)},
        {7, command.data(), sizeof(command)}, {9, &inputCount, sizeof(inputCount)},
    });
    f.dispatchAndRead(shader, shaderSize, {"stage6_compact_stable", "stage7_build_indirect_commands"}, {
        {buffers[5], &visibleCount, sizeof(visibleCount)},
        {buffers[6], list.data(), list.size() * sizeof(u32)},
        {buffers[7], command.data(), sizeof(command)},
    });

    check(visibleCount == expected.size() / 2, "visible count differs from CPU reference");
    check(std::equal(expected.begin(), expected.end(), list.begin()), "stable output order differs from input order");
    for (size_t i = expected.size(); i < list.size(); ++i)
        check(list[i] == kListCanary, "compaction wrote past visible count");
    checkCommand(command, static_cast<u32>(expected.size() / 2));
    std::cout << "[STABLE_CLUSTER_COMPACTION] platform=" << (device->GetPlatform() == RHIPlatform::Vulkan ? "Vulkan" : "Metal")
              << " capacity=" << capacity << " rows=" << submittedRows << " visible=" << visibleCount
              << " group_size=" << scanWidth << " order=stable guards=ok indirect=ok\n";
}

// Exercise segment prefix sums across slices and whole-draw fallbacks.
void runOrdered(RHIDeviceBase* device, const void* shader, size_t size, u32 pieces, bool expanded = false) {
    constexpr u32 capacity = 1025;
    CullingUniforms u{};
    u.clusterCount = capacity;
    const u32 listCapacity = expanded ? 7 * capacity : capacity;
    u.packedBatch = 2 | (expanded ? listCapacity << 2 : 0);
    u.globalClusterBase = 100000;
    std::vector<Row> rows(capacity);
    std::vector<u32> expected;
    // One in three rows is visible. Four pieces require extra list space,
    // seven never save vertex work and zero marks an invalid meshlet.
    const bool split = pieces == 2 || (expanded && pieces == 4);
    for (u32 i = 0; i < capacity; i += 3) {
        rows[i].visible = 1;
        rows[i].instanceId = 42;
        rows[i].clusterId = u.globalClusterBase + i;
        rows[i].scratch[2] = pieces;
        expected.insert(expected.end(), {42, u.globalClusterBase + i});
        if (split) {
            for (u32 part = 1; part < pieces; ++part)
                expected.insert(expected.end(), {42, (u.globalClusterBase + i) | (part << 24)});
        }
    }
    std::vector<u32> list(2 * listCapacity + 1, kListCanary);
    u32 visible = kCanary;
    std::array<u32, 6> command;
    command.fill(kCommandCanary);
    Fixture f(device);
    const auto buffers = f.bind({
        {2, &u, sizeof(u)}, {4, rows.data(), rows.size() * sizeof(Row)}, {5, &visible, sizeof(visible)},
        {6, list.data(), list.size() * sizeof(u32)}, {7, command.data(), sizeof(command)},
        {9, &capacity, sizeof(capacity)},
    });
    f.dispatchAndRead(shader, size, {"stage6_compact_stable", "stage7_build_indirect_commands"}, {
        {buffers[5], &visible, sizeof(visible)}, {buffers[6], list.data(), list.size() * sizeof(u32)},
        {buffers[7], command.data(), sizeof(command)},
    });
    check(visible == (capacity + 2) / 3 && command[0] == (split ? 63u : 384u) &&
          command[1] == expected.size() / 2 && command[2] == 0 && command[3] == 0 &&
          command[4] == kCommandCanary && command[5] == kCommandCanary, "ordered command mismatch");
    check(std::equal(expected.begin(), expected.end(), list.begin()) &&
          list[expected.size()] == kListCanary && list.back() == kListCanary, "ordered output mismatch");
}

namespace nanite = primal::graphics::nanite;
using Visibility = std::array<u32, 4>;

CullingUniforms expansionUniforms(bool force, u32 meshletCount) {
    namespace rhimath = primal::graphics::rhi::math;
    CullingUniforms uniforms{};
    uniforms.nearPlane = 0.1f;
    uniforms.farPlane = 100.f;
    uniforms.viewForwardSign = -1.f;
    uniforms.view = rhimath::MatrixIdentity();
    uniforms.viewProjection = uniforms.projection = rhimath::CreatePerspectiveMatrix(
        std::numbers::pi_v<float> / 2.f, 1.f, uniforms.nearPlane, uniforms.farPlane);
    uniforms.forcePassAll = force;
    uniforms.frameIndex = 37;
    uniforms.totalMeshletCount = meshletCount;
    return uniforms;
}

struct Expansion {
    std::vector<Row> rows;
    std::vector<u32> list;
};

Expansion dispatchExpansion(RHIDeviceBase* device, const void* shader, size_t size, CullingUniforms uniforms,
                            std::span<const graphics::InstanceData> instances, std::span<const Visibility> visibility,
                            std::span<const RHIMeshlet> meshlets, std::span<const nanite::ClusterMapEntry> map,
                            std::initializer_list<u32> outside = {}) {
    const bool mapped = uniforms.totalMeshletCount != 0;
    const u32 total = static_cast<u32>(map.size());
    uniforms.instanceCount = static_cast<u32>(instances.size());
    uniforms.clusterCount = total;
    std::vector<Row> rows(total + 1);
    std::memset(rows.data(), 0xa5, rows.size() * sizeof(Row));
    // The production reset clears visibility before expansion.
    for (u32 i = 0; i < total; ++i) rows[i].visible = 0;
    const Row guard = rows.back();
    std::array<u32, 2> expanded{kCanary, kInputCanary}, visible{kCanary, kInputCanary};
    std::vector<u32> list(2 * total + 1, kListCanary);
    std::array<u32, 6> command;
    command.fill(kCommandCanary);

    Fixture f(device);
    const auto buffers = f.bind({
        {0, instances.data(), instances.size_bytes()}, {1, visibility.data(), visibility.size_bytes()},
        {2, &uniforms, sizeof(uniforms)}, {4, rows.data(), rows.size() * sizeof(Row)},
        {5, visible.data(), sizeof(visible)}, {6, list.data(), list.size() * sizeof(u32)},
        {7, command.data(), sizeof(command)}, {9, expanded.data(), sizeof(expanded)},
        {10, nullptr, 256}, // Metal debug binding, debug output disabled
        {11, meshlets.data(), mapped ? meshlets.size_bytes() : sizeof(RHIMeshlet)},
    });
    f.dispatchAndRead(shader, size, {"stage4_cluster_expansion", "stage6_compact_stable",
                                   "stage7_build_indirect_commands"}, {
        {buffers[4], rows.data(), rows.size() * sizeof(Row)}, {buffers[5], visible.data(), sizeof(visible)},
        {buffers[6], list.data(), list.size() * sizeof(u32)}, {buffers[7], command.data(), sizeof(command)},
        {buffers[9], expanded.data(), sizeof(expanded)},
    }, uniforms.packedBatch ? total : uniforms.instanceCount);

    check(expanded[0] == total, "Stage 4 scan range must include rejected batch rows");
    check(visible[1] == kInputCanary && expanded[1] == kInputCanary, "counter guard overwritten");
    check(std::memcmp(&guard, &rows.back(), sizeof(Row)) == 0, "Stage 4 row guard overwritten");
    u32 count = 0;
    for (u32 i = 0; i < total; ++i) {
        const Row& row = rows[i];
        if ((uniforms.packedBatch && !uniforms.forcePassAll && !visibility[map[i].instanceIndex][0]) ||
            std::find(outside.begin(), outside.end(), i) != outside.end()) {
            check(!row.visible, "rejected cluster wrote a visible row");
            continue;
        }
        check(row.visible == 1 && row.clusterId == map[i].globalMeshletIndex && row.instanceId ==
              (uniforms.packedBatch ? instances[map[i].instanceIndex].source_instance_index : map[i].instanceIndex) &&
              row.lod == (uniforms.forcePassAll ? 0u : visibility[map[i].instanceIndex][2]) && row.frame == uniforms.frameIndex, "Stage 4 row metadata");
        const auto& m = meshlets[map[i].globalMeshletIndex];
        const auto center = instances[map[i].instanceIndex].world_matrix *
                            primal::math::v4{m.center[0], m.center[1], m.center[2], 1.f};
        check(row.x == (mapped ? center.x : 4.f) && row.y == (mapped ? center.y : 0.f) && row.z == (mapped ? center.z : -20.f) &&
              row.radius == (mapped ? m.radius : 4.5f), "Stage 4 mapped or fallback sphere");
        check(list[2 * count] == row.instanceId && list[2 * count + 1] == row.clusterId, "Stage 6 global cluster ID mismatch");
        ++count;
    }
    check(visible[0] == count && list[2 * count] == kListCanary && list.back() == kListCanary,
          "Stage 6 count or output guard mismatch");
    checkCommand(command, count);
    return {std::move(rows), std::move(list)};
}

Expansion dispatchBatch(RHIDeviceBase* device, const void* shader, size_t size, CullingUniforms uniforms,
                        std::span<const graphics::InstanceData> instances, std::span<const Visibility> visibility,
                        std::span<const RHIMeshlet> meshlets, std::span<const nanite::ClusterMapEntry> map,
                        const utl::vector<u32>& indices, const nanite::ClusterBatch& batch) {
    std::vector<graphics::InstanceData> local(batch.segments.size());
    std::vector<Visibility> localVisibility(batch.segments.size());
    std::vector<nanite::ClusterMapEntry> localMap(batch.cluster_count);
    std::vector<u32> bases(instances.size());
    for (const auto& part : batch.segments) {
        bases[part.source_instance] = indices[instances[part.source_instance].cluster_start];
        for (u32 j = 0; j < part.count; ++j) {
            const auto k = part.local_base + j;
            localMap[k] = map[batch.global_base + k];
            localMap[k].instanceIndex = static_cast<u32>(&part - batch.segments.data());
        }
    }
    check(batch.Pack(instances, bases, uniforms.totalMeshletCount, local), "pack expansion batch");
    uniforms.globalClusterBase = static_cast<u32>(batch.global_base);
    uniforms.packedBatch = 1;
    for (u32 i = 0; i < batch.segments.size(); ++i) {
        const u32 source = batch.segments[i].source_instance;
        check(local[i].entity_id == instances[source].entity_id, "packed owner lost its entity ID");
        localVisibility[i] = visibility[source];
        localVisibility[i][1] = i;
    }
    for (u32 i = 0; i < batch.cluster_count; ++i) {
        const auto& original = map[batch.global_base + i];
        check(localMap[i].globalMeshletIndex == original.globalMeshletIndex &&
              localMap[i].materialID == original.materialID &&
              localMap[i].instanceIndex < batch.segments.size() &&
              batch.segments[localMap[i].instanceIndex].source_instance == original.instanceIndex,
              "batch changed meshlet, material or owner");
    }
    return dispatchExpansion(device, shader, size, uniforms, local, localVisibility, meshlets, localMap);
}

void runExpansionBoundaries(RHIDeviceBase* device, const void* shader, size_t size) {
    // Pair the two limits. runLargeExpansion already checks 100001 clusters.
    struct Case { u32 owners, clusters; bool tailOnly{}; };
    constexpr Case cases[]{{0, 0}, {1, 1}, {9999, 99999}, {10000, 100000}, {10001, 10001},
                           {20001, 20001, true}, {10037, 144449}, {1, 194322}, {1, 200001}};
    for (const auto [owners, total, tailOnly] : cases) {
        // All but the last owner share meshlet zero. The last asset can span
        // several batches. Flatten the input without using the batch planner.
        std::vector<graphics::InstanceData> instances(owners + tailOnly);
        std::vector<Visibility> visibility(instances.size());
        std::vector<nanite::ClusterMapEntry> expected(total);
        utl::vector<u32> indices(total);
        std::vector<RHIMeshlet> meshlets(total - owners + 2);
        for (u32 i = 0; i < meshlets.size(); ++i) {
            meshlets[i].center[1] = i / 32768.f;
            meshlets[i].center[2] = -20.f;
            meshlets[i].radius = .5f;
        }
        for (u32 i = 0; i < owners; ++i) {
            // Leave an empty instance between the two full hidden batches.
            const u32 source = i + (tailOnly && i >= 10000);
            const bool last = i + 1 == owners;
            auto& inst = instances[source];
            inst.entity_id = (owners - i) * 97u;
            inst.geometry_id = last ? 7u : 65537u;
            inst.material_id = i + 11u;
            const float x = inst.entity_id / 131072.f;
            inst.world_matrix = graphics::rhi::math::MatrixTranslation({x, 0.f, 0.f});
            inst.inverse_world_matrix = graphics::rhi::math::MatrixTranslation({-x, 0.f, 0.f});
            inst.cluster_start = inst.cluster_map_base = i;
            inst.cluster_count = last ? total - i : 1u;
            visibility[source] = {tailOnly && !last ? 0u : 1u, source, i % 4, 0u};
            for (u32 j = 0; j < inst.cluster_count; ++j) {
                indices[i + j] = last ? 1u + j : 0u;
                expected[i + j] = {indices[i + j], source, inst.material_id, 0u};
            }
        }
        const auto uniforms = expansionUniforms(false, static_cast<u32>(meshlets.size()));
        u32 next = 0, batches = 0;
        check(nanite::ForEachClusterBatch(instances, total, 10000, 100000, [&](const nanite::ClusterBatch& batch) {
            check(batch.global_base == next && batch.cluster_count && batch.cluster_count <= 100000 &&
                  batch.segments.size() <= 10000, "noncontiguous or oversized expansion batch");
            const auto part = dispatchBatch(device, shader, size, uniforms, instances, visibility, meshlets,
                                            expected, indices, batch);
            next += batch.cluster_count;
            if (tailOnly)
                check(part.list[0] == (next == total ? expected.back().instanceIndex : kListCanary), "only the final owner should draw");
            ++batches;
            return true;
        }) && next == total, "missing expansion interval");
        std::cout << "[CLUSTER_EXPANSION] owners=" << owners << " clusters=" << total << " batches=" << batches
                  << " tail_only=" << tailOnly << " ids=ok guards=ok indirect=ok\n";
    }
}

void runLargeExpansion(RHIDeviceBase* device, const void* shader, size_t size) {
    // Mirror the asset sharing and counts in check_dispatch_limit.py, with every cluster in view.
    std::array<graphics::InstanceData, 273> instances{};
    std::array<Visibility, 273> visibility{};
    std::array<RHIMeshlet, 370> meshlets{};
    const auto uniforms = expansionUniforms(false, static_cast<u32>(meshlets.size()));
    u32 offset = 0;
    for (u32 i = 0; i < instances.size(); ++i) {
        auto& inst = instances[i];
        inst.world_matrix = inst.inverse_world_matrix = uniforms.view;
        inst.geometry_id = i < 271 ? 42 : 7;
        inst.material_id = 11u + i;
        inst.cluster_start = inst.cluster_map_base = offset;
        inst.cluster_count = i < 271 ? 369 : 1;
        offset += inst.cluster_count;
        visibility[i] = {1u, i, i % 4, 0u};
    }
    for (u32 i = 0; i < meshlets.size(); ++i) {
        meshlets[i].center[0] = i / 64.f;
        meshlets[i].center[2] = -20.f;
        meshlets[i].radius = 0.5f;
    }
    utl::vector<nanite::ClusterMapEntry> merged;
    utl::vector<u32> indices;
    check(nanite::BuildMergedClusterMap(instances, 100001, [](u32 id) { return id == 42 ? 369u : 1u; },
                                        merged, indices), "shared geometry layout");
    u32 consumed = 0;
    check(nanite::ForEachClusterBatch(instances, merged.size(), 10000, 100000, [&](const nanite::ClusterBatch& batch) {
        check(batch.global_base == consumed && batch.cluster_count == (consumed ? 1u : 100000u) &&
              batch.segments.size() == (consumed ? 1u : 272u), "expected only the last box in batch two");
        const auto part = dispatchBatch(device, shader, size, uniforms, instances, visibility, meshlets,
                                        {merged.data(), merged.size()}, indices, batch);
        for (u32 i = 0; i < batch.cluster_count; ++i, ++consumed) {
            const auto& row = part.rows[i];
            const u32 owner = consumed < 99999 ? consumed / 369 : 271 + (consumed - 99999);
            const u32 meshlet = consumed < 99999 ? consumed % 369 : 369;
            check(row.clusterId == meshlet && part.list[2*i] == owner && part.list[2*i+1] == meshlet &&
                  row.instanceId == owner && row.lod == owner % 4 &&
                  row.x == meshlets[meshlet].center[0], "large expansion global ID, owner or shared meshlet mismatch");
        }
        return true;
    }) && consumed == 100001, "incomplete expansion at dispatch limit");
    std::cout << "[CLUSTER_EXPANSION] batches=100000+1 instances=272+1 global_rows=" << consumed
              << " tail_owner=272 gpu_tail_id=100000 order=stable guards=ok indirect=ok\n";

    u32 batches = 0;
    check(nanite::ForEachClusterBatch(instances, merged.size(), 271, 100000, [&](const nanite::ClusterBatch& batch) {
        check(batch.cluster_count == (batches ? 2u : 99999u) && batch.segments.size() == (batches ? 2u : 271u),
              "instance capacity must also limit the batch");
        ++batches;
        return true;
    }) && batches == 2, "instance-limited plan");

    bool emitted = false;
    const auto emit = [&](const nanite::ClusterBatch&) { emitted = true; return true; };
    check(!nanite::ForEachClusterBatch(instances, merged.size(), 0, 100000, emit) &&
          !nanite::ForEachClusterBatch(instances, merged.size(), 10000, 0, emit) && !emitted,
          "nonempty draw accepted a zero capacity");
    // The global map has room for 370 rows, but owner zero only owns 369.
    const nanite::ClusterBatch overrun{0, 370, {{0, 0, 0, 370}}};
    std::array<graphics::InstanceData, 1> local{};
    std::vector<u32> bases(instances.size());
    check(!overrun.Pack(instances, bases, 370, local),
          "single batch crossed the source asset boundary");
    --instances.back().cluster_map_base;
    check(!nanite::ForEachClusterBatch(instances, merged.size(), 10000, 100000, emit) && !emitted,
          "bad tail allowed a partial plan");

    // Check a logical offset beyond u32 without allocating a huge map.
    instances[0].cluster_count = 0xffffffffu;
    instances[1].cluster_start = instances[1].cluster_map_base = 0xffffffffu;
    instances[1].cluster_count = 2;
    u64 end = 0;
    check(nanite::ForEachClusterBatch({instances.data(), 2}, 0x100000001ull, 2, 0x80000000u,
        [&](const nanite::ClusterBatch& batch) {
            check(batch.global_base == end && batch.cluster_count <= 0x80000000u, "wide cluster offset wrapped");
            end += batch.cluster_count;
            return true;
        }) && end == 0x100000001ull, "wide cluster extent");
    std::cout << "[CLUSTER_BATCH_PLAN] instance_limit=271 instances=271+2 clusters=99999+2 bad_tail=rejected wide_offsets=ok\n";
}

void runExpansion(RHIDeviceBase* device, const void* shader, size_t size, bool force, bool mapped) {
    constexpr u32 split = 256, total = split + 257;
    static_assert(sizeof(RHIMeshlet) == 64);
    const auto uniforms = expansionUniforms(force, mapped ? total + 1 : 0);
    std::array<graphics::InstanceData, 2> instances{};
    std::array<Visibility, 2> visibility{};
    for (u32 i = 0; i < instances.size(); ++i) {
        auto& inst = instances[i];
        inst.world_matrix = inst.inverse_world_matrix = uniforms.view;
        inst.geometry_id = i;
        inst.material_id = 11u + i;
        inst.cluster_count = i ? 257 : split;
        inst.cluster_start = inst.cluster_map_base = i ? split : 0;
        inst.bounds_center = {4.f, 0.f, -20.f};
        inst.bounds_radius = 4.5f;
        visibility[i] = {force ? 0u : 1u, i, 2u + i, 0u}; // force must bypass hidden instances
    }
    std::array<RHIMeshlet, total + 1> meshlets{};
    utl::vector<nanite::ClusterMapEntry> merged;
    utl::vector<u32> indices;
    check(nanite::BuildMergedClusterMap(instances, total, [](u32 id) { return id ? 257u : split; },
                                        merged, indices), "build full expansion map");
    std::span<nanite::ClusterMapEntry> map{merged.data(), merged.size()};
    for (u32 i = 0; i < total; ++i) {
        // Leave a gap between geometries. A flat cluster ID is not a global meshlet ID.
        const u32 owner = i < split ? 0u : 1u;
        check(map[i].instanceIndex == owner && map[i].globalMeshletIndex == i, "full expansion ownership");
        map[i].globalMeshletIndex += owner;
        indices[i] = map[i].globalMeshletIndex;
        auto& m = meshlets[map[i].globalMeshletIndex];
        m.center[0] = i == 0 ? 8.f : (i - 1) / 64.f;
        m.center[2] = -20.f;
        m.radius = 0.5f;
        m.cone_axis[2] = 1.f; // front-facing, including off-axis meshlet zero
    }

    instances[1].meshlet_base = split + 1;
    instances[1].source_instance_index = 1;
    const auto reference = dispatchExpansion(device, shader, size, uniforms, instances, visibility, meshlets, map);
    std::cout << "[CLUSTER_EXPANSION] platform=" << (device->GetPlatform() == RHIPlatform::Vulkan ? "Vulkan" : "Metal")
              << " force_pass=" << force << " mapped=" << mapped << " instances=256+257 rows=" << total
              << " visible=" << total << " spheres=ok order=stable guards=ok indirect=ok\n";
    if (!mapped || force) return;

    u32 consumed = 0;
    check(nanite::ForEachClusterBatch(instances, total, 2, 257, [&](const nanite::ClusterBatch& batch) {
        check(batch.global_base == consumed && batch.cluster_count == (consumed ? 256 : 257),
              "expected a split after the first cluster of the second instance");
        const auto part = dispatchBatch(device, shader, size, uniforms, instances, visibility, meshlets, map, indices, batch);
        if (batch.global_base == 0) {
            auto sparse = visibility;
            sparse[0][0] = 0;
            const auto tail = dispatchBatch(device, shader, size, uniforms, instances, sparse, meshlets, map, indices, batch);
            check(tail.rows[split].visible && tail.list[0] == 1 && tail.list[1] == split + 1, "lost the only visible cluster after a hidden prefix");
        }
        for (u32 i = 0; i < batch.cluster_count; ++i) {
            const auto& row = part.rows[i];
            const auto& expected = reference.rows[consumed];
            check(row.clusterId == expected.clusterId &&
                  row.instanceId == expected.instanceId &&
                  row.lod == expected.lod &&
                  row.x == expected.x && row.y == expected.y && row.z == expected.z && row.radius == expected.radius &&
                  part.list[2*i] == reference.list[2*consumed] && part.list[2*i+1] == reference.list[2*consumed+1], "batched expansion differs from single pass");
            ++consumed;
        }
        return true;
    }) && consumed == total, "incomplete expansion across batches");

    // At z=-20 and 90 degrees the horizontal viewport spans [-20, 20].
    // Keep a jitter-edge sphere and an offscreen row without a verified bound.
    auto sides = uniforms;
    sides.packedBatch = 1;
    sides.clipGuardX = 1.01f;
    sides.clipGuardY = 1.001f;
    meshlets[0].center[0] = -30.f;
    meshlets[1].center[0] = 30.f;
    meshlets[2].center[0] = 21.1f;
    meshlets[3].center[0] = 30.f;
    for (u32 i = 0; i < 3; ++i) meshlets[i].padding = std::bit_cast<u32>(0.5f);
    dispatchExpansion(device, shader, size, sides, instances, visibility, meshlets, map, {0, 1});
    sides.forcePassAll = 1;
    dispatchExpansion(device, shader, size, sides, instances, visibility, meshlets, map);

    if (playerModule) {
        // w=-z. Cull only a strictly rear, verified sphere. Retain a
        // tangent, a crossing sphere and an unverified rear sphere.
        sides.forcePassAll = 0;
        for (u32 i = 0; i < 4; ++i) meshlets[i].center[0] = 0.f;
        meshlets[0].center[2] = 1.f;
        meshlets[1].center[2] = 0.5f;
        meshlets[2].center[2] = 0.25f;
        meshlets[3].center[2] = 1.f;
        dispatchExpansion(device, shader, size, sides, instances, visibility, meshlets, map, {0});
        sides.forcePassAll = 1;
        dispatchExpansion(device, shader, size, sides, instances, visibility, meshlets, map);
    }

    // Rounding a large world translation before subtracting the eye moves
    // the center outside the viewport, but x=0.2532 still rasterizes inside.
    sides.forcePassAll = 0;
    sides.clipGuardX = 1.001f;
    sides.view = graphics::rhi::math::MatrixTranslation({-65536.f, 0.f, 0.f});
    sides.viewProjection = sides.projection * sides.view;
    instances[0].world_matrix = graphics::rhi::math::MatrixTranslation({65536.f, 0.f, 0.f});
    instances[0].cluster_count = 1;
    meshlets[0].center[0] = 0.254f;
    meshlets[0].center[2] = -0.254f;
    meshlets[0].padding = std::bit_cast<u32>(0.000895f);
    dispatchExpansion(device, shader, size, sides, std::span(instances).first(1), visibility, meshlets, map.first(1));
    std::cout << "[CLUSTER_EXPANSION] batches=257+256 global_rows=" << consumed
              << " owners=ok meshlets=ok spheres=ok lod=ok order=stable guards=ok indirect=ok\n";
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
        if (const char* width = std::getenv("STABLE_COMPACTION_VULKAN_GROUP")) {
            check(overridePath && (!std::strcmp(width, "256") || !std::strcmp(width, "64")),
                  "Player group override requires an explicit module and 64 or 256");
            scanWidth = !std::strcmp(width, "256") ? 256 : 64;
            playerModule = true;
        }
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
    if (scanWidth > kGroupSize) {
        const auto& limits = device->GetDeviceInfo();
        check(limits.maxComputeWorkGroupSizeX >= scanWidth && limits.maxComputeWorkGroupInvocations >= scanWidth,
              "device cannot run the wide Player module");
    }
    if (expand) {
        runLargeExpansion(device.get(), bytes.data(), bytes.size());
        runExpansionBoundaries(device.get(), bytes.data(), bytes.size());
        runExpansion(device.get(), bytes.data(), bytes.size(), false, true);
        runExpansion(device.get(), bytes.data(), bytes.size(), true, true);
        runExpansion(device.get(), bytes.data(), bytes.size(), false, false);
        runLargeIndirect(device.get(), bytes.data(), bytes.size());
    } else {
        for (u32 capacity : kCapacities)
            runCase(device.get(), bytes.data(), bytes.size(), capacity);
        if (playerModule) {
            for (u32 capacity : {255u, 256u, 257u, 100000u})
                runCase(device.get(), bytes.data(), bytes.size(), capacity);
            for (u32 pieces : {2u, 4u, 7u, 0u}) {
                runOrdered(device.get(), bytes.data(), bytes.size(), pieces);
                runOrdered(device.get(), bytes.data(), bytes.size(), pieces, true);
            }
        }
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
