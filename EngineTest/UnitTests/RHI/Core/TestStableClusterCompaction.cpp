#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"
#include "Graphics/Nanite/ClusterBatchPlan.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include "Graphics/Nanite/HZBSystem.h"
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

using namespace prism;
using namespace prism::graphics::rhi;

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
struct alignas(16) CullingUniforms {
    primal::math::m4x4 view{}, projection{}, viewProjection{};
    primal::math::v4 camera{};
    float nearPlane{}, farPlane{};
    u32 frameIndex{}, unusedCullingOptions[6]{};
    u32 instanceCount{}, clusterCount{}, forcePassAll{}, debugOutput{}, reserved{}, totalMeshletCount{};
    float viewForwardSign{};
    u32 b1Flags{}, dilation{};
    u32 globalClusterBase{}, packedBatch{};
    float clipGuardX{}, clipGuardY{};
};
static_assert(sizeof(CullingUniforms) == 304);
static_assert(offsetof(CullingUniforms, clusterCount) == 248);
static_assert(offsetof(CullingUniforms, totalMeshletCount) == 264);
static_assert(offsetof(CullingUniforms, globalClusterBase) == 280);
static_assert(offsetof(CullingUniforms, packedBatch) == 284);
static_assert(offsetof(CullingUniforms, clipGuardX) == 288);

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
        check(row.scratch[2] == instances[map[i].instanceIndex].culling_flags, "Stage 4 lost owner culling flags");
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
        check(local[i].culling_flags == instances[source].culling_flags, "batch lost owner culling flags");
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
                                        {merged.data(), static_cast<std::size_t>(merged.size())}, indices, batch);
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
    std::span<nanite::ClusterMapEntry> map{merged.data(), static_cast<std::size_t>(merged.size())};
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
    instances[1].culling_flags = graphics::InstanceData::kSkipHZB; // dynamic owner split across two batches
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

void runStageB1(RHIDeviceBase* device, const void* shader, size_t size) {
    namespace rhimath = prism::graphics::rhi::math;
    constexpr u32 kFlagParallel = 1u << 0;
    constexpr u32 kFlagBuckets  = 1u << 1;
    constexpr u32 kFlagMaxHzb   = 1u << 2;
    constexpr u32 kClusters     = 140; // spans multiple 64-lane groups & all 5 buckets

    // 1. Test parallel Stage 1 + Stage 4 (6-plane Gribb-Hartmann frustum) +
    //    Stage 6 (5-bucket deterministic compaction) + Stage 7 (5 indirect cmds).
    // Include:
    //   - Instance 0: in frustum (z = -20, x = 0), 120 clusters across all 5 tri tiers
    //   - Instance 1: outside right frustum plane (z = -20, x = +60, r = 1), 10 clusters -> culled!
    //   - Instance 2: behind camera (z = +10, r = 1), 10 clusters -> culled!
    CullingUniforms uniforms{};
    uniforms.nearPlane = 0.1f;
    uniforms.farPlane = 100.f;
    uniforms.viewForwardSign = -1.f;
    uniforms.view = rhimath::MatrixIdentity();
    uniforms.projection = rhimath::CreatePerspectiveMatrix(
        std::numbers::pi_v<float> / 2.f, 1.f, uniforms.nearPlane, uniforms.farPlane);
    uniforms.viewProjection = uniforms.projection * uniforms.view;
    uniforms.instanceCount = 3;
    uniforms.clusterCount = kClusters;
    uniforms.forcePassAll = 0;
    uniforms.frameIndex = 11;
    uniforms.totalMeshletCount = kClusters;
    uniforms.b1Flags = kFlagParallel | kFlagBuckets;
    uniforms.dilation = 0u;

    std::array<graphics::InstanceData, 3> instances{};
    auto initInst = [&](u32 idx, float cx, float cy, float cz, float r, u32 start, u32 count) {
        auto& inst = instances[idx];
        inst.world_matrix = inst.inverse_world_matrix = rhimath::MatrixIdentity();
        inst.cluster_start = inst.cluster_map_base = start;
        inst.meshlet_base = start;
        inst.cluster_count = count;
        inst.bounds_center = {cx, cy, cz};
        inst.bounds_radius = r;
    };
    initInst(0, 0.f, 0.f, -20.f, 6.f, 0, 120);
    initInst(1, 60.f, 0.f, -20.f, 1.f, 120, 10);
    initInst(2, 0.f, 0.f, 10.f, 1.f, 130, 10);

    std::array<std::array<u32, 4>, 3> instVis{};
    std::array<RHIMeshlet, kClusters> meshlets{};
    constexpr std::array<u32, 10> kTriSamples{1, 8, 9, 16, 17, 32, 33, 64, 65, 128};
    constexpr std::array<u32, 5> kExpectedVerts{24u, 48u, 96u, 192u, 384u};
    std::array<std::vector<u32>, 5> expectedBuckets;

    for (u32 i = 0; i < kClusters; ++i) {
        const u32 owner = (i < 120) ? 0u : ((i < 130) ? 1u : 2u);
        auto& m = meshlets[i];
        m.triangle_count = kTriSamples[i % kTriSamples.size()];
        m.cone_cutoff = 1.0f;
        m.radius = 0.5f;
        if (owner == 0) {
            // Put every 12th cluster off-left frustum (x = -50 at z = -20) to verify per-cluster 6-plane cull!
            const bool offLeft = (i % 12u) == 5u;
            m.center[0] = offLeft ? -50.f : ((i % 7u) - 3.f) * 0.5f;
            m.center[1] = 0.f;
            m.center[2] = -20.f;
            if (!offLeft) {
                const u32 tc = m.triangle_count;
                const u32 b = tc <= 8u ? 0u : (tc <= 16u ? 1u : (tc <= 32u ? 2u : (tc <= 64u ? 3u : 4u)));
                expectedBuckets[b].push_back(i);
            }
        } else if (owner == 1) {
            m.center[0] = 60.f; m.center[1] = 0.f; m.center[2] = -20.f;
        } else {
            m.center[0] = 0.f; m.center[1] = 0.f; m.center[2] = 10.f;
        }
    }

    std::array<Row, kClusters> rows{};
    std::array<u32, 336> visibleCounter{};
    std::array<u32, 1> expandedCounter{0u};
    std::array<u32, kClusters * 2u + 2u> list;
    list.fill(kListCanary);
    std::array<u32, 22> commands;
    commands.fill(kCommandCanary);

    {
        Fixture f(device);
        const auto buffers = f.bind({
            {0, instances.data(), sizeof(instances)},
            {1, instVis.data(), sizeof(instVis)},
            {2, &uniforms, sizeof(uniforms)},
            {4, rows.data(), sizeof(rows)},
            {5, visibleCounter.data(), sizeof(visibleCounter)},
            {6, list.data(), list.size() * sizeof(u32), kClusters * 2u * sizeof(u32)},
            {7, commands.data(), sizeof(commands)},
            {9, expandedCounter.data(), sizeof(expandedCounter)},
            {10, nullptr, 256},
            {11, meshlets.data(), sizeof(meshlets)},
        });
        // Dispatch Stage 0, 1, 4 (parallel: ceil(140/64)=3 groups!), 6 (1 group), 7 (1 group).
        const char* stageNames[] = {
            "stage0_reset_all_buffers",
            "stage1_instance_frustum_culling",
            "stage4_cluster_expansion",
            "stage6_compact_stable",
            "stage7_build_indirect_commands",
        };
        const u32 groupCounts[] = {3u, 1u, 3u, 1u, 1u};
        for (auto name : stageNames) f.addPipeline(shader, size, name);

        const u64 rbBytes = sizeof(visibleCounter) + list.size() * sizeof(u32) + sizeof(commands);
        auto readback = f.makeBuffer(rbBytes, GPUMemoryUsage::Readback, static_cast<u32>(BufferUsageFlags::TransferDst));
        auto handle = device->CreateCommandBuffer(CommandQueueType::Compute);
        auto* cmd = GetCommandBuffer(handle);
        check(cmd && cmd->Reset() && cmd->Begin(), "begin b1 cmd");
        cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
            AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        for (u32 i = 0; i < 5; ++i) {
            if (i) cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            cmd->BindComputePipeline(f.pipelines[i]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, f.pipelineLayout, 0, 1, &f.descriptorSet, 0, nullptr);
            cmd->Dispatch(groupCounts[i], 1, 1);
        }
        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
            AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        u64 off = 0;
        cmd->CopyBuffer(buffers[5], readback, 0, off, sizeof(visibleCounter)); off += sizeof(visibleCounter);
        cmd->CopyBuffer(buffers[6], readback, 0, off, list.size() * sizeof(u32)); off += list.size() * sizeof(u32);
        cmd->CopyBuffer(buffers[7], readback, 0, off, sizeof(commands));
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
            AccessFlag::TransferWrite, AccessFlag::HostRead);
        check(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit b1 cmd");
        device->DestroyCommandBuffer(handle);

        auto* mapped = static_cast<const u8*>(device->MapBuffer(readback, 0, rbBytes));
        check(mapped != nullptr, "map b1 readback");
        off = 0;
        std::memcpy(visibleCounter.data(), mapped + off, sizeof(visibleCounter)); off += sizeof(visibleCounter);
        std::memcpy(list.data(), mapped + off, list.size() * sizeof(u32)); off += list.size() * sizeof(u32);
        std::memcpy(commands.data(), mapped + off, sizeof(commands));
        device->UnmapBuffer(readback);
    }

    u32 expectedTotal = 0;
    for (u32 b = 0; b < 5; ++b) expectedTotal += static_cast<u32>(expectedBuckets[b].size());
    check(visibleCounter[0] == expectedTotal, "B1 total visible count mismatch");
    check(commands[20] == kCommandCanary && commands[21] == kCommandCanary, "B1 indirect guard overwritten");
    check(list[kClusters * 2u] == kListCanary && list[kClusters * 2u + 1u] == kListCanary, "B1 list guard overwritten");

    u32 runningOffset = 0;
    for (u32 b = 0; b < 5; ++b) {
        const u32 vc = commands[b * 4u + 0u];
        const u32 ic = commands[b * 4u + 1u];
        const u32 fv = commands[b * 4u + 2u];
        const u32 fi = commands[b * 4u + 3u];
        check(vc == kExpectedVerts[b], "B1 bucket vertex_count mismatch");
        check(ic == expectedBuckets[b].size(), "B1 bucket instance_count mismatch");
        check(fv == 0u, "B1 bucket first_vertex non-zero");
        check(fi == runningOffset, "B1 bucket first_instance offset mismatch");
        for (u32 k = 0; k < ic; ++k) {
            check(list[(fi + k) * 2u + 0u] == 0u && list[(fi + k) * 2u + 1u] == expectedBuckets[b][k],
                  "B1 bucket deterministic order mismatch");
        }
        runningOffset += ic;
    }

    // 2. Test conservative MAX-HZB on odd dimensions (135x67 -> 67x33 -> ... -> 4x2)
    //    and verify odd-column + thin-occluder preservation:
    //    - depth buffer mostly 0.25 (near wall), except odd last column x=134 has 0.90!
    //    - conservative MAX-HZB must preserve 0.90 on the rightmost texels (no missed odd column)
    //      and 0.85 at top-left (thin 0.05 pole next to 0.85 background)!
    auto uploadTexture2D = [&](ResourceHandle tex, u32 w, u32 h, const void* pixels, u64 bytes) {
        BufferDesc stgDesc{};
        stgDesc.size = bytes;
        stgDesc.type = BufferType::Raw;
        stgDesc.memoryUsage = GPUMemoryUsage::Dynamic;
        stgDesc.usage = GPUMemoryUsage::Dynamic;
        stgDesc.bindFlags = static_cast<u32>(BufferUsageFlags::TransferSrc);
        auto stg = device->CreateBuffer(stgDesc);
        check(stg != handles::INVALID_RESOURCE, "create texture upload staging");
        check(device->UpdateBufferData(stg, pixels, bytes), "fill texture upload staging");

        auto cmdH = device->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* c = GetCommandBuffer(cmdH);
        check(c && c->Reset() && c->Begin(), "begin upload cmd");
        c->MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer,
            AccessFlag::HostWrite, AccessFlag::TransferRead);
        ResourceBarrier toDst{};
        toDst.resource = tex;
        toDst.beforeState = ResourceState::Unknown;
        toDst.afterState = ResourceState::CopyDest;
        toDst.subresource = 0xFFFFFFFFu;
        toDst.queueFamily = 0xFFFFFFFFu;
        c->InsertBarrier(&toDst, 1);

        BufferTextureCopyRegion reg{};
        reg.bufferRowLength = w;
        reg.bufferImageHeight = h;
        reg.imageSubresource = {0, 0, 1};
        reg.imageExtent = {w, h, 1};
        c->CopyBufferToTexture(stg, tex, &reg, 1);

        ResourceBarrier toSrv{};
        toSrv.resource = tex;
        toSrv.beforeState = ResourceState::CopyDest;
        toSrv.afterState = ResourceState::ShaderResource;
        toSrv.subresource = 0xFFFFFFFFu;
        toSrv.queueFamily = 0xFFFFFFFFu;
        c->InsertBarrier(&toSrv, 1);
        c->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
            AccessFlag::TransferWrite, AccessFlag::ShaderRead);
        check(c->End() && c->Submit(0) && c->WaitForCompletion(), "submit upload cmd");
        device->DestroyCommandBuffer(cmdH);
        device->DestroyBuffer(stg);
    };

    {
        constexpr u32 W = 135, H = 67;
        TextureDesc depthDesc{};
        depthDesc.size = {W, H, 1};
        depthDesc.format = DataFormat::D32_Float;
        depthDesc.type = TextureType::Texture2D;
        depthDesc.mipLevels = 1;
        depthDesc.usage = TextureUsage::DepthStencil | TextureUsage::ShaderResource | TextureUsage::CopyDest;
        auto depthTex = device->CreateTexture(depthDesc);
        check(depthTex != handles::INVALID_RESOURCE, "create odd depth texture");

        std::vector<float> depthPixels(W * H, 0.25f);
        for (u32 y = 0; y < H; ++y) depthPixels[y * W + (W - 1)] = 0.90f; // odd last col!
        // Also place a thin pole (0.05) next to background (0.85) at top-left (x=0..1, y=0)
        depthPixels[0] = 0.05f;
        depthPixels[1] = 0.85f;
        uploadTexture2D(depthTex, W, H, depthPixels.data(), depthPixels.size() * sizeof(float));

        prism::graphics::nanite::HZBSystem hzb;
        prism::graphics::nanite::HZBSystem::Config cfg{W, H, 4, false, true};
        check(hzb.Initialize(device, cfg), "init HZBSystem odd");
        check(hzb.HasMaxHZB(), "HZBSystem must enable conservative MAX-HZB");

        auto handle = device->CreateCommandBuffer(CommandQueueType::Graphics);
        auto* cmd = GetCommandBuffer(handle);
        check(cmd && cmd->Reset() && cmd->Begin(), "begin HZB odd cmd");
        auto res = hzb.BuildHZB(depthTex, cmd, 0);
        check(res.hzb_texture != handles::INVALID_RESOURCE && hzb.HasValidMaxHistory(), "BuildHZB odd");

        // Read back MAX-HZB mip 0 (67x33) and verify odd-column 0.90 + thin-pole 0.85!
        const u32 m0W = W >> 1, m0H = H >> 1;
        const u64 m0Bytes = u64(m0W) * m0H * sizeof(float);
        BufferDesc rbDesc{};
        rbDesc.size = m0Bytes;
        rbDesc.type = BufferType::Raw;
        rbDesc.memoryUsage = GPUMemoryUsage::Readback;
        rbDesc.bindFlags = static_cast<u32>(BufferUsageFlags::TransferDst);
        auto rbBuf = device->CreateBuffer(rbDesc);
        check(rbBuf != handles::INVALID_RESOURCE, "create max-hzb readback");

        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
            AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        ResourceBarrier toSrc{};
        toSrc.resource = hzb.GetMaxHZBTexture();
        toSrc.beforeState = ResourceState::ShaderResource;
        toSrc.afterState = ResourceState::CopySource;
        toSrc.subresource = 0xFFFFFFFFu;
        toSrc.queueFamily = 0xFFFFFFFFu;
        cmd->InsertBarrier(&toSrc, 1);

        BufferTextureCopyRegion region{};
        region.bufferRowLength = m0W;
        region.bufferImageHeight = m0H;
        region.imageSubresource = {0, 0, 1};
        region.imageExtent = {m0W, m0H, 1};
        cmd->CopyTextureToBuffer(hzb.GetMaxHZBTexture(), rbBuf, &region, 1);
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
            AccessFlag::TransferWrite, AccessFlag::HostRead);
        check(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit max-hzb readback");
        device->DestroyCommandBuffer(handle);

        auto* m0 = static_cast<const float*>(device->MapBuffer(rbBuf, 0, m0Bytes));
        check(m0 != nullptr, "map max-hzb mip0");
        // Top-left (0,0) had 0.05 next to 0.85 -> MAX must be >= 0.849 (NOT 0.05)!
        check(m0[0] >= 0.849f, "MAX-HZB failed to keep max over thin occluder (got min instead)");
        // Rightmost column (m0W - 1, 10) covers source columns {132, 133, 134} -> MUST see odd col 134 (0.90)!
        check(m0[10 * m0W + (m0W - 1)] >= 0.899f, "MAX-HZB missed odd-dimension right-edge column");
        // Interior (20, 10) is pure 0.25 -> must be ~0.25!
        check(m0[10 * m0W + 20] >= 0.249f && m0[10 * m0W + 20] <= 0.251f, "MAX-HZB interior depth mismatch");
        device->UnmapBuffer(rbBuf);

        device->DestroyBuffer(rbBuf);
        check(hzb.Resize(129, 71) && hzb.HasMaxHZB() && !hzb.HasValidMaxHistory(), "resize MAX-HZB");
        check(hzb.GetMaxHZBTexture() != handles::INVALID_RESOURCE, "missing resized MAX-HZB");
        hzb.Shutdown();
        device->DestroyTexture(depthTex);
    }

    // 3. Test Stage 5 conservative MAX-HZB occlusion decision directly:
    //    depth = 0.5 everywhere in a 64x64 MAX-HZB (1 mip).
    //    - Cluster 0 at z = -20 (depth ~ 0.995 > 0.5) -> MUST be occluded (0)!
    //    - Cluster 1 at z = -0.15 (depth ~ 0.33 < 0.5) -> MUST stay visible (1)!
    //    - Cluster 2 intersecting near plane (z = -0.3, r = 0.5) -> MUST stay visible (1)!
    {
        TextureDesc texDesc{};
        texDesc.size = {64, 64, 1};
        texDesc.format = DataFormat::R32_Float;
        texDesc.type = TextureType::Texture2D;
        texDesc.mipLevels = 1;
        texDesc.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        auto hzbTex = device->CreateTexture(texDesc);
        std::vector<float> halfDepth(64 * 64, 0.5f);
        uploadTexture2D(hzbTex, 64, 64, halfDepth.data(), halfDepth.size() * sizeof(float));

        CullingUniforms u{};
        u.nearPlane = 0.1f;
        u.farPlane = 100.f;
        u.viewForwardSign = -1.f;
        u.view = rhimath::MatrixIdentity();
        u.projection = rhimath::CreatePerspectiveMatrix(
            std::numbers::pi_v<float> / 2.f, 1.f, u.nearPlane, u.farPlane);
        u.viewProjection = u.projection * u.view;
        u.unusedCullingOptions[0] = 1u; // enable_occlusion_culling
        u.clusterCount = 4u;
        u.b1Flags = kFlagMaxHzb;
        u.dilation = 0u;

        std::array<Row, 4> occRows{};
        occRows[0] = {1u, 0u, 0u, 0u, 0u, 0.f, 0.f, -20.f, 0.5f, {0, 0, 0}}; // behind 0.5 -> occluded
        occRows[1] = {1u, 1u, 0u, 0u, 0u, 0.f, 0.f, -0.15f, 0.01f, {0, 0, 0}}; // in front of 0.5 -> visible
        occRows[2] = {1u, 2u, 0u, 0u, 0u, 0.f, 0.f, -0.3f, 0.5f, {0, 0, 0}}; // crosses near -> visible
        // Same occluder and sphere as row 0, but with a dynamic global owner.
        occRows[3] = occRows[0];
        occRows[3].instanceId = 1001u;
        occRows[3].scratch[2] = graphics::InstanceData::kSkipHZB;
        u32 occCount = 4u;

        Fixture f(device);
        DescriptorSetLayoutBinding bindings[4]{};
        bindings[0] = {2, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr};
        bindings[1] = {4, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
        bindings[2] = {8, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr};
        bindings[2].unfilterableFloat = true;
        bindings[3] = {9, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr};
        f.setLayout = device->CreateDescriptorSetLayout({4, bindings});
        f.pipelineLayout = device->CreatePipelineLayout({1, &f.setLayout});
        f.descriptorSet = device->CreateDescriptorSet({f.setLayout});
        auto uBuf = f.makeBuffer(sizeof(u), GPUMemoryUsage::Dynamic, static_cast<u32>(BufferUsageFlags::Uniform), &u);
        auto rBuf = f.makeBuffer(sizeof(occRows), GPUMemoryUsage::Dynamic, static_cast<u32>(BufferUsageFlags::Storage | BufferUsageFlags::TransferSrc), occRows.data());
        auto cBuf = f.makeBuffer(sizeof(occCount), GPUMemoryUsage::Dynamic, static_cast<u32>(BufferUsageFlags::Storage), &occCount);
        DescriptorBufferInfo bInfos[3]{{uBuf, 0, sizeof(u)}, {rBuf, 0, sizeof(occRows)}, {cBuf, 0, sizeof(occCount)}};
        DescriptorImageInfo imgInfo{};
        imgInfo.imageView = hzbTex;
        imgInfo.imageLayout = ResourceState::ShaderResource;
        WriteDescriptorSet ws[4]{
            {f.descriptorSet, 2, 0, 1, DescriptorType::UniformBuffer, nullptr, &bInfos[0]},
            {f.descriptorSet, 4, 0, 1, DescriptorType::StorageBuffer, nullptr, &bInfos[1]},
            {f.descriptorSet, 8, 0, 1, DescriptorType::SampledImage, &imgInfo, nullptr},
            {f.descriptorSet, 9, 0, 1, DescriptorType::StorageBuffer, nullptr, &bInfos[2]},
        };
        device->UpdateDescriptorSets(4, ws);

        f.dispatchAndRead(shader, size, {"stage5_occlusion_culling"}, {{rBuf, occRows.data(), sizeof(occRows)}});
        check(occRows[0].visible == 0u, "Stage5 MAX-HZB failed to cull occluded cluster");
        check(occRows[1].visible == 1u, "Stage5 MAX-HZB falsely culled foreground cluster");
        check(occRows[2].visible == 1u, "Stage5 MAX-HZB falsely culled near-plane-crossing cluster");
        check(occRows[3].visible == 1u, "Stage5 MAX-HZB culled a dynamic owner");
        device->DestroyTexture(hzbTex);
    }

    // 4. Bistro-scale (150,000 clusters) Multi-WG Parallel Stable 5-Bucket Compaction
    //    stress test + timing A/B (Legacy single-thread Stage4 + 1-WG Stage6 vs
    //    Stage B1 Parallel Stage4 + 256-WG Stage6).
    {
        constexpr u32 kFlagMultiWg = 1u << 3;
        constexpr u32 kBistroClusters = 150000u;
        constexpr u32 kBistroInsts = 150u;
        constexpr u32 kPerInst = kBistroClusters / kBistroInsts; // 1000 clusters/instance
        constexpr u32 kNumGroups = 256u;

        CullingUniforms bu{};
        bu.nearPlane = 0.1f;
        bu.farPlane = 100.f;
        bu.viewForwardSign = -1.f;
        bu.view = rhimath::MatrixIdentity();
        bu.projection = rhimath::CreatePerspectiveMatrix(
            std::numbers::pi_v<float> / 2.f, 1.f, bu.nearPlane, bu.farPlane);
        bu.viewProjection = bu.projection * bu.view;
        bu.instanceCount = kBistroInsts;
        bu.clusterCount = kBistroClusters;
        bu.forcePassAll = 0u;
        bu.frameIndex = 42u;
        bu.totalMeshletCount = kBistroClusters;
        bu.b1Flags = kFlagParallel | kFlagBuckets | kFlagMultiWg;
        bu.dilation = 0u;

        std::vector<graphics::InstanceData> bInsts(kBistroInsts);
        for (u32 i = 0; i < kBistroInsts; ++i) {
            bInsts[i].world_matrix = bInsts[i].inverse_world_matrix = rhimath::MatrixIdentity();
            bInsts[i].cluster_start = bInsts[i].cluster_map_base = i * kPerInst;
            bInsts[i].meshlet_base = i * kPerInst;
            bInsts[i].cluster_count = kPerInst;
            // Half the instances are in frustum, 25% off-side, 25% behind camera
            const float cx = (i % 4u == 1u) ? 60.f : 0.f;
            const float cz = (i % 4u == 2u) ? 10.f : -20.f;
            bInsts[i].bounds_center = {cx, 0.f, cz};
            bInsts[i].bounds_radius = 4.f;
        }
        std::vector<std::array<u32, 4>> bInstVis(kBistroInsts);
        std::vector<RHIMeshlet> bMeshlets(kBistroClusters);
        // Bistro-like distribution: heavy weight on small meshlets (<=8, <=16, <=32 tris)
        constexpr std::array<u32, 8> kBistroTris{4, 8, 12, 16, 24, 32, 48, 96};
        std::array<std::vector<u32>, 5> expB;
        for (u32 i = 0; i < kBistroClusters; ++i) {
            const u32 owner = i / kPerInst;
            auto& m = bMeshlets[i];
            m.triangle_count = kBistroTris[i % kBistroTris.size()];
            m.cone_cutoff = 1.0f;
            m.radius = 0.25f;
            const bool instCulled = (owner % 4u == 1u) || (owner % 4u == 2u);
            const bool clusterOffLeft = !instCulled && ((i % 13u) == 0u);
            m.center[0] = (owner % 4u == 1u) ? 60.f : (clusterOffLeft ? -50.f : 0.f);
            m.center[1] = 0.f;
            m.center[2] = (owner % 4u == 2u) ? 10.f : -20.f;
            if (!instCulled && !clusterOffLeft) {
                const u32 tc = m.triangle_count;
                const u32 b = tc <= 8u ? 0u : (tc <= 16u ? 1u : (tc <= 32u ? 2u : (tc <= 64u ? 3u : 4u)));
                expB[b].push_back(i);
            }
        }

        std::vector<Row> bRows(kBistroClusters);
        std::vector<u32> bCounter(16u + kNumGroups * 5u + 1u, 0u);
        bCounter.back() = kCanary;
        std::array<u32, 1> bExpCounter{0u};
        std::vector<u32> bList(kBistroClusters * 2u + 2u, kListCanary);
        std::array<u32, 22> bCmds;
        bCmds.fill(kCommandCanary);

        Fixture f(device);
        const auto bufs = f.bind({
            {0, bInsts.data(), bInsts.size() * sizeof(graphics::InstanceData)},
            {1, bInstVis.data(), bInstVis.size() * sizeof(std::array<u32, 4>)},
            {2, &bu, sizeof(bu)},
            {4, bRows.data(), bRows.size() * sizeof(Row)},
            {5, bCounter.data(), bCounter.size() * sizeof(u32)},
            {6, bList.data(), bList.size() * sizeof(u32), kBistroClusters * 2u * sizeof(u32)},
            {7, bCmds.data(), sizeof(bCmds)},
            {9, bExpCounter.data(), sizeof(bExpCounter)},
            {10, nullptr, 256},
            {11, bMeshlets.data(), bMeshlets.size() * sizeof(RHIMeshlet)},
        });
        const char* names[] = {
            "stage0_reset_all_buffers",
            "stage1_instance_frustum_culling",
            "stage4_cluster_expansion",
            "stage6_compact_stable",
            "stage7_build_indirect_commands",
        };
        for (auto n : names) f.addPipeline(shader, size, n);

        // Execute multi-WG flow: Stage0 -> Stage1 -> Stage4 (parallel) -> Stage6 (256 WGs count)
        // -> Stage7 (1 WG prefix + indirect + flip phase) -> Stage6 (256 WGs scatter).
        auto runBistroPass = [&](bool multiWgMode) -> double {
            bu.b1Flags = multiWgMode ? (kFlagParallel | kFlagBuckets | kFlagMultiWg) : 0u;
            check(device->UpdateBufferData(bufs[2], &bu, sizeof(bu)), "update bistro uniforms");
            auto h = device->CreateCommandBuffer(CommandQueueType::Compute);
            auto* cmd = GetCommandBuffer(h);
            check(cmd && cmd->Reset() && cmd->Begin(), "begin bistro cmd");
            cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);

            auto dispatchStage = [&](u32 pipeIdx, u32 groups) {
                cmd->BindComputePipeline(f.pipelines[pipeIdx]);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, f.pipelineLayout, 0, 1, &f.descriptorSet, 0, nullptr);
                cmd->Dispatch(groups, 1, 1);
                cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                    AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            };
            dispatchStage(0, (kBistroClusters + 63u) / 64u);
            dispatchStage(1, (kBistroInsts + 63u) / 64u);
            dispatchStage(2, multiWgMode ? ((kBistroClusters + 63u) / 64u) : ((kBistroInsts + 63u) / 64u));
            dispatchStage(3, multiWgMode ? kNumGroups : 1u);
            dispatchStage(4, 1u);
            if (multiWgMode) {
                dispatchStage(3, kNumGroups);
            }
            check(cmd->End(), "end bistro cmd");
            const auto t0 = std::chrono::steady_clock::now();
            check(cmd->Submit(0) && cmd->WaitForCompletion(), "submit bistro cmd");
            const auto t1 = std::chrono::steady_clock::now();
            device->DestroyCommandBuffer(h);
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        // Warmup + measure legacy single-thread vs B1 multi-WG (5 iterations median)
        (void)runBistroPass(false);
        (void)runBistroPass(true);
        double legSum = 0.0, b1Sum = 0.0;
        for (int it = 0; it < 5; ++it) {
            legSum += runBistroPass(false);
            b1Sum += runBistroPass(true);
        }

        // Read back final B1 multi-WG results and verify 100% deterministic order across all 150,000 clusters!
        const u64 rbBytes = sizeof(u32) * bCounter.size() + bList.size() * sizeof(u32) + sizeof(bCmds);
        auto rb = f.makeBuffer(rbBytes, GPUMemoryUsage::Readback, static_cast<u32>(BufferUsageFlags::TransferDst));
        auto h = device->CreateCommandBuffer(CommandQueueType::Compute);
        auto* cmd = GetCommandBuffer(h);
        check(cmd && cmd->Reset() && cmd->Begin(), "begin bistro rb");
        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
            AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        u64 off = 0;
        cmd->CopyBuffer(bufs[5], rb, 0, off, sizeof(u32) * bCounter.size()); off += sizeof(u32) * bCounter.size();
        cmd->CopyBuffer(bufs[6], rb, 0, off, bList.size() * sizeof(u32)); off += bList.size() * sizeof(u32);
        cmd->CopyBuffer(bufs[7], rb, 0, off, sizeof(bCmds));
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
            AccessFlag::TransferWrite, AccessFlag::HostRead);
        check(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit bistro rb");
        device->DestroyCommandBuffer(h);

        auto* mapped = static_cast<const u8*>(device->MapBuffer(rb, 0, rbBytes));
        check(mapped != nullptr, "map bistro rb");
        off = 0;
        std::memcpy(bCounter.data(), mapped + off, sizeof(u32) * bCounter.size()); off += sizeof(u32) * bCounter.size();
        std::memcpy(bList.data(), mapped + off, bList.size() * sizeof(u32)); off += bList.size() * sizeof(u32);
        std::memcpy(bCmds.data(), mapped + off, sizeof(bCmds));
        device->UnmapBuffer(rb);

        check(bCounter.back() == kCanary, "Stage 6 wrote lane scratch beyond the workgroup totals");
        u32 expTotal = 0;
        for (u32 b = 0; b < 5; ++b) expTotal += static_cast<u32>(expB[b].size());
        check(bCounter[0] == expTotal, "Bistro 150K multi-WG total visible mismatch");
        check(bCmds[20] == kCommandCanary && bCmds[21] == kCommandCanary, "Bistro 150K indirect guard overwritten");
        check(bList[kBistroClusters * 2u] == kListCanary && bList[kBistroClusters * 2u + 1u] == kListCanary,
              "Bistro 150K list guard overwritten");
        u32 runOff = 0;
        u64 b1Verts = 0;
        for (u32 b = 0; b < 5; ++b) {
            const u32 vc = bCmds[b * 4u + 0u];
            const u32 ic = bCmds[b * 4u + 1u];
            const u32 fi = bCmds[b * 4u + 3u];
            check(vc == kExpectedVerts[b], "Bistro 150K bucket vertex_count mismatch");
            check(ic == expB[b].size(), "Bistro 150K bucket count mismatch");
            check(fi == runOff, "Bistro 150K bucket offset mismatch");
            for (u32 k = 0; k < ic; ++k) {
                const u32 expMeshlet = expB[b][k];
                const u32 expOwner = expMeshlet / kPerInst;
                check(bList[(fi + k) * 2u + 0u] == expOwner && bList[(fi + k) * 2u + 1u] == expMeshlet,
                      "Bistro 150K multi-WG deterministic order mismatch");
            }
            runOff += ic;
            b1Verts += u64(vc) * ic;
        }
        const double legAvgVerts = 384.0;
        const double b1AvgVerts = expTotal ? (double(b1Verts) / double(expTotal)) : 0.0;
        std::cout << "[STAGE_B1_150K] platform=" << (device->GetPlatform() == RHIPlatform::Vulkan ? "Vulkan" : "Metal")
                  << " clusters=" << kBistroClusters << " visible=" << expTotal
                  << " legacy_cull_ms=" << (legSum / 5.0) << " b1_multiwg_cull_ms=" << (b1Sum / 5.0)
                  << " speedup=" << ((b1Sum > 0.0) ? (legSum / b1Sum) : 0.0) << "x"
                  << " avg_verts=" << b1AvgVerts << " (vs " << legAvgVerts << ")\n";
    }

    std::cout << "[STAGE_B1_GPU] platform=" << (device->GetPlatform() == RHIPlatform::Vulkan ? "Vulkan" : "Metal")
              << " visible=" << expectedTotal << "/" << kClusters
              << " buckets=[" << expectedBuckets[0].size() << "," << expectedBuckets[1].size() << ","
              << expectedBuckets[2].size() << "," << expectedBuckets[3].size() << ","
              << expectedBuckets[4].size() << "] odd_max_hzb=ok stage5_occ=ok\n";
}

void run(RHIPlatform platform, bool expand, bool b1) {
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
    if (b1) {
        runStageB1(device.get(), bytes.data(), bytes.size());
    } else if (expand) {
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
        }
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        const bool expand = argc == 3 && std::string(argv[2]) == "expand";
        const bool b1 = argc == 3 && std::string(argv[2]) == "b1";
        check(argc == 2 || expand || b1, "usage: TestStableClusterCompaction <vulkan|metal> [expand|b1]");
        const std::string backend = argv[1];
        if (backend == "vulkan") run(RHIPlatform::Vulkan, expand, b1);
        else if (backend == "metal") run(RHIPlatform::Metal, expand, b1);
        else throw std::runtime_error("unknown backend");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[STABLE_CLUSTER_COMPACTION] FAIL " << e.what() << '\n';
        return 1;
    }
}
