#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/RHI/Core/RHIResource.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include "Graphics/RHI/Core/RHIMeshAsset.h"
#include "Graphics/RHI/Core/ClusterDagTypes.h"
#include "Graphics/Nanite/GeometryUpload.h"
#include "Graphics/Scene/RenderSceneSnapshot.h"

#include "modules/cluster_dag/ClusterDag.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <vector>

using namespace prism;
using namespace prism::graphics::rhi;
namespace cdag = prism::tools::cluster_dag;

namespace {

void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}

std::vector<u8> readFile(const char* path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    check(bool(f), "open ClusterDagTraversal shader");
    const auto sz = f.tellg();
    check(sz > 0, "empty shader file");
    std::vector<u8> buf(static_cast<size_t>(sz));
    f.seekg(0);
    check(bool(f.read(reinterpret_cast<char*>(buf.data()), sz)), "read shader file");
    return buf;
}

prism::tools::ProcessableMesh makeUvSphere(u32 stacks, u32 slices, f32 radius) {
    prism::tools::ProcessableMesh m{};
    m.positions.reserve((stacks + 1) * (slices + 1));
    m.normals.reserve((stacks + 1) * (slices + 1));
    for (u32 st = 0; st <= stacks; ++st) {
        const f32 v = static_cast<f32>(st) / static_cast<f32>(stacks);
        const f32 phi = v * std::numbers::pi_v<f32>;
        const f32 sinPhi = std::sin(phi);
        const f32 cosPhi = std::cos(phi);
        for (u32 sl = 0; sl <= slices; ++sl) {
            const f32 u = static_cast<f32>(sl) / static_cast<f32>(slices);
            const f32 theta = u * 2.0f * std::numbers::pi_v<f32>;
            const f32 nx = sinPhi * std::cos(theta);
            const f32 ny = cosPhi;
            const f32 nz = sinPhi * std::sin(theta);
            m.positions.push_back(prism::math::v3{nx * radius, ny * radius, nz * radius});
            m.normals.push_back(prism::math::v3{nx, ny, nz});
        }
    }
    const u32 stride = slices + 1;
    for (u32 st = 0; st < stacks; ++st) {
        for (u32 sl = 0; sl < slices; ++sl) {
            const u32 a = st * stride + sl;
            const u32 b = a + stride;
            const u32 c = b + 1;
            const u32 d = a + 1;
            if (st > 0) {
                m.indices.push_back(a); m.indices.push_back(b); m.indices.push_back(d);
            }
            if (st + 1 < stacks) {
                m.indices.push_back(d); m.indices.push_back(b); m.indices.push_back(c);
            }
        }
    }
    return m;
}

struct alignas(16) DagUniforms {
    prism::math::m4x4 view_matrix;
    prism::math::m4x4 projection_matrix;
    prism::math::m4x4 view_projection_matrix;
    prism::math::v4   camera_position;
    f32        near_plane;
    f32        far_plane;
    f32        error_threshold;
    f32        view_forward_sign;
    u32        instance_count;
    u32        max_clusters;
    u32        max_nodes_queue;
    u32        max_leaf_batches;
    u32        frame_index;
    u32        force_pass_all;
    u32        total_meshlet_count;
    u32        pass_index;
    u32        nodes_word_offset;
    u32        groups_word_offset;
    u32        clusters_word_offset;
    u32        queue_b_word_offset;
    u32        leaf_queue_word_offset;
    u32        enable_frustum_cull;
    u32        enable_backface_cull;
    f32        ortho_world_units_per_texel;
    prism::math::m4x4 prev_view_matrix;
    prism::math::m4x4 prev_projection_matrix;
};
static_assert(sizeof(DagUniforms) == 416);

struct ClusterVisRow {
    u32 visible;
    u32 meshlet_id;
    u32 instance_id;
    u32 lod_level;
    u32 frame_index;
    f32 cx, cy, cz, radius;
    u32 pad0, tri_bucket, pad2;
};
static_assert(sizeof(ClusterVisRow) == 48);

struct DagGpuRunner {
    RHIDeviceBase* device{};
    DescriptorSetLayoutHandle travDsl{handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    PipelineLayoutHandle travLayout{handles::INVALID_PIPELINE_LAYOUT};
    DescriptorSetLayoutHandle prepDsl{handles::INVALID_DESCRIPTOR_SET_LAYOUT};
    PipelineLayoutHandle prepLayout{handles::INVALID_PIPELINE_LAYOUT};
    std::array<ShaderHandle, 10> shaders{};
    std::array<PipelineHandle, 10> pipes{};
    ResourceHandle dummyHzb{handles::INVALID_RESOURCE};

    DagGpuRunner(RHIDeviceBase* dev, const std::vector<u8>& code) : device(dev) {
        shaders.fill(handles::INVALID_SHADER);
        pipes.fill(handles::INVALID_PIPELINE);

        TextureDesc hd{};
        hd.size = {1, 1, 1};
        hd.mipLevels = 1;
        hd.arraySize = 1;
        hd.format = DataFormat::R32_Float;
        hd.type = TextureType::Texture2D;
        hd.usage = TextureUsage::ShaderResource;
        hd.memoryUsage = GPUMemoryUsage::Static;
        dummyHzb = device->CreateTexture(hd);
        check(dummyHzb != handles::INVALID_RESOURCE, "CreateTexture dummyHzb");

        // Binding 10 is statically used even when the dispatch skips HZB
        // sampling. Establish the descriptor layout once on the traversal queue.
        const auto initH = device->CreateCommandBuffer(CommandQueueType::Compute);
        auto* init = GetCommandBuffer(initH);
        check(init && init->Reset() && init->Begin(), "dummy HZB cmd begin");
        ResourceBarrier toSrv{};
        toSrv.resource = dummyHzb;
        toSrv.afterState = ResourceState::ShaderResource;
        init->InsertBarrier(&toSrv, 1);
        check(init->End() && init->Submit(0) && init->WaitForCompletion(), "dummy HZB transition");
        device->DestroyCommandBuffer(initH);

        DescriptorSetLayoutBinding tb[10] = {
            {0, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {1, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {2, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
            {3, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {4, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {5, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {6, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {7, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {8, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {10, DescriptorType::SampledImage, 1, ShaderStage::Compute, nullptr},
        };
        tb[0].readonly = tb[1].readonly = tb[3].readonly = tb[4].readonly = true;
        tb[9].unfilterableFloat = true;
        DescriptorSetLayoutBinding pb[3] = {
            {2, DescriptorType::UniformBuffer, 1, ShaderStage::Compute, nullptr},
            {5, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
            {9, DescriptorType::StorageBuffer, 1, ShaderStage::Compute, nullptr},
        };
        travDsl = device->CreateDescriptorSetLayout({10, tb});
        prepDsl = device->CreateDescriptorSetLayout({3, pb});
        check(travDsl != handles::INVALID_DESCRIPTOR_SET_LAYOUT && prepDsl != handles::INVALID_DESCRIPTOR_SET_LAYOUT, "DSL");
        travLayout = device->CreatePipelineLayout({1, &travDsl, 0, nullptr});
        prepLayout = device->CreatePipelineLayout({1, &prepDsl, 0, nullptr});
        check(travLayout != handles::INVALID_PIPELINE_LAYOUT && prepLayout != handles::INVALID_PIPELINE_LAYOUT, "PL");

        const char* entries[10] = {
            "dag_reset", "dag_seed_roots", "dag_prepare_nodes",
            "dag_traverse_bvh4", "dag_prepare_leaves", "dag_eval_clusters",
            "dag_finalize_shadow_draw", "dag_prepare_shadow_scatter",
            "dag_scatter_shadow_buckets", "dag_reseed_occluded",
        };
        const PipelineLayoutHandle layouts[10] = {
            prepLayout, travLayout, prepLayout, travLayout, prepLayout, travLayout,
            prepLayout, prepLayout, travLayout, travLayout,
        };
        for (u32 i = 0; i < 10; ++i) {
            shaders[i] = device->CreateShader(code.data(), code.size(), ShaderStage::Compute, entries[i]);
            check(shaders[i] != handles::INVALID_SHADER, "CreateShader");
            ComputePipelineDesc pd{};
            pd.layout = layouts[i];
            pd.computeShader = shaders[i];
            pd.threadGroupSize = {64, 1, 1};
            pipes[i] = device->CreateComputePipeline(pd);
            check(pipes[i] != handles::INVALID_PIPELINE, "CreateComputePipeline");
        }
    }

    ~DagGpuRunner() {
        if (dummyHzb != handles::INVALID_RESOURCE) device->DestroyTexture(dummyHzb);
        for (auto p : pipes) if (p != handles::INVALID_PIPELINE) device->DestroyPipeline(p);
        for (auto s : shaders) if (s != handles::INVALID_SHADER) device->DestroyShader(s);
        if (travLayout != handles::INVALID_PIPELINE_LAYOUT) device->DestroyPipelineLayout(travLayout);
        if (prepLayout != handles::INVALID_PIPELINE_LAYOUT) device->DestroyPipelineLayout(prepLayout);
        if (travDsl != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device->DestroyDescriptorSetLayout(travDsl);
        if (prepDsl != handles::INVALID_DESCRIPTOR_SET_LAYOUT) device->DestroyDescriptorSetLayout(prepDsl);
    }

    struct RunOutput {
        std::vector<std::pair<u32, u32>> pairs; // (instance_id, global_meshlet_id)
        u32 nodesVisited{0};
        u32 leafBatches{0};
        u32 hzbNodesPruned{0};
        u32 hzbClustersPruned{0};
    };

    RunOutput run(const std::vector<graphics::InstanceData>& instances,
                  const std::vector<std::array<u32, 4>>& instVis,
                  const std::vector<u32>& packedDag,
                  const std::vector<RHIMeshlet>& meshlets,
                  const DagUniforms& uniforms,
                  u32 bvhPasses,
                  ResourceHandle hzbTexOverride = handles::INVALID_RESOURCE) {
        std::vector<ResourceHandle> bufs;
        auto makeBuf = [&](u64 bytes, GPUMemoryUsage mem, u32 flags, const void* init) {
            BufferDesc d{};
            d.size = bytes;
            d.type = BufferType::Raw;
            d.memoryUsage = mem;
            d.usage = mem;
            d.bindFlags = flags;
            auto h = device->CreateBuffer(d);
            check(h != handles::INVALID_RESOURCE, "CreateBuffer");
            bufs.push_back(h);
            if (init) check(device->UpdateBufferData(h, init, bytes), "UpdateBufferData");
            return h;
        };

        const u32 stgFlags = u32(BufferUsageFlags::Storage) | u32(BufferUsageFlags::TransferSrc);
        auto bInst = makeBuf(instances.size() * sizeof(graphics::InstanceData), GPUMemoryUsage::Dynamic, stgFlags, instances.data());
        auto bVis  = makeBuf(instVis.size() * sizeof(std::array<u32, 4>), GPUMemoryUsage::Dynamic, stgFlags, instVis.data());
        auto bUbo  = makeBuf(sizeof(DagUniforms), GPUMemoryUsage::Dynamic, u32(BufferUsageFlags::Uniform), &uniforms);
        auto bDag  = makeBuf(packedDag.size() * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, packedDag.data());
        auto bMsh  = makeBuf(meshlets.size() * sizeof(RHIMeshlet), GPUMemoryUsage::Dynamic, stgFlags, meshlets.data());
        auto bCnt  = makeBuf(16u * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        const u64 qWords = u64(uniforms.max_nodes_queue) * 4u + u64(uniforms.max_leaf_batches) * 4u
                         + u64(uniforms.max_nodes_queue) * 4u;
        auto bQ    = makeBuf(qWords * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        auto bOut  = makeBuf(u64(uniforms.max_clusters) * sizeof(ClusterVisRow), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        u32 zero = 0u;
        auto bOutC = makeBuf(sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, &zero);
        auto bArgs = makeBuf(8u * sizeof(u32), GPUMemoryUsage::Dynamic,
                             u32(ResourceUsage::IndirectArg) | u32(ResourceUsage::UnorderedAccess) | stgFlags, nullptr);

        auto tSet = device->CreateDescriptorSet({travDsl});
        auto pSet = device->CreateDescriptorSet({prepDsl});
        check(tSet != handles::INVALID_DESCRIPTOR_SET && pSet != handles::INVALID_DESCRIPTOR_SET, "DS");

        DescriptorBufferInfo ti[9] = {
            {bInst, 0, ~0ull}, {bVis, 0, ~0ull}, {bUbo, 0, sizeof(DagUniforms)},
            {bDag, 0, ~0ull}, {bMsh, 0, ~0ull}, {bCnt, 0, 16u * sizeof(u32)},
            {bQ, 0, ~0ull}, {bOut, 0, ~0ull}, {bOutC, 0, sizeof(u32)},
        };
        DescriptorImageInfo hzbImg{};
        hzbImg.imageView = (hzbTexOverride != handles::INVALID_RESOURCE) ? hzbTexOverride : dummyHzb;
        hzbImg.imageLayout = ResourceState::ShaderResource;
        WriteDescriptorSet tw[10]{};
        for (u32 b = 0; b < 9; ++b) {
            tw[b] = {tSet, b, 0, 1, b == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer, nullptr, &ti[b]};
        }
        tw[9] = {tSet, 10, 0, 1, DescriptorType::SampledImage, &hzbImg, nullptr};
        device->UpdateDescriptorSets(10, tw);

        DescriptorBufferInfo pi[3] = {{bUbo, 0, sizeof(DagUniforms)}, {bCnt, 0, 16u * sizeof(u32)}, {bArgs, 0, 8u * sizeof(u32)}};
        constexpr u32 pbIdx[3] = {2, 5, 9};
        WriteDescriptorSet pw[3]{};
        for (u32 k = 0; k < 3; ++k) {
            pw[k] = {pSet, pbIdx[k], 0, 1, pbIdx[k] == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer, nullptr, &pi[k]};
        }
        device->UpdateDescriptorSets(3, pw);

        const u64 rbBytes = sizeof(u32) + 16u * sizeof(u32) + u64(uniforms.max_clusters) * sizeof(ClusterVisRow);
        auto bRb = makeBuf(rbBytes, GPUMemoryUsage::Readback, u32(BufferUsageFlags::TransferDst), nullptr);

        auto cmdH = device->CreateCommandBuffer(CommandQueueType::Compute);
        auto* cmd = GetCommandBuffer(cmdH);
        check(cmd && cmd->Reset() && cmd->Begin(), "cmd begin");

        auto barComp = [&]() {
            cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                               AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        };
        auto barInd = [&]() {
            cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::DrawIndirect | PipelineStage::ComputeShader,
                               AccessFlag::ShaderWrite, AccessFlag::IndirectCommandRead | AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        };

        cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                           AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite | AccessFlag::UniformRead);

        // 0. Reset
        cmd->BindComputePipeline(pipes[0]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
        cmd->Dispatch(1, 1, 1);
        barComp();

        // 1. Seed roots
        cmd->BindComputePipeline(pipes[1]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
        cmd->Dispatch((uniforms.instance_count + 63u) / 64u, 1, 1);
        barComp();

        // 2. BVH4 ping-pong levels
        for (u32 p = 0; p < bvhPasses; ++p) {
            cmd->BindComputePipeline(pipes[2]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
            cmd->Dispatch(1, 1, 1);
            barInd();

            cmd->BindComputePipeline(pipes[3]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
            cmd->DispatchIndirect(bArgs, 0);
            barComp();
        }

        // 3. Leaf evaluation
        cmd->BindComputePipeline(pipes[4]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
        cmd->Dispatch(1, 1, 1);
        barInd();

        cmd->BindComputePipeline(pipes[5]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
        cmd->DispatchIndirect(bArgs, 16);

        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                           AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        u64 off = 0;
        cmd->CopyBuffer(bOutC, bRb, 0, off, sizeof(u32)); off += sizeof(u32);
        cmd->CopyBuffer(bCnt,  bRb, 0, off, 16u * sizeof(u32)); off += 16u * sizeof(u32);
        cmd->CopyBuffer(bOut,  bRb, 0, off, u64(uniforms.max_clusters) * sizeof(ClusterVisRow));
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                           AccessFlag::TransferWrite, AccessFlag::HostRead);

        check(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit/wait");
        device->DestroyCommandBuffer(cmdH);

        const auto* mapped = static_cast<const u8*>(device->MapBuffer(bRb, 0, rbBytes));
        check(mapped != nullptr, "map readback");
        u32 outCount = 0;
        std::array<u32, 16> cnt{};
        std::memcpy(&outCount, mapped, sizeof(u32));
        std::memcpy(cnt.data(), mapped + sizeof(u32), sizeof(cnt));
        check(outCount <= uniforms.max_clusters, "outCount overflow");

        std::vector<ClusterVisRow> rows(outCount);
        if (outCount > 0) {
            std::memcpy(rows.data(), mapped + sizeof(u32) + sizeof(cnt), outCount * sizeof(ClusterVisRow));
        }
        device->UnmapBuffer(bRb);

        device->DestroyDescriptorSet(tSet);
        device->DestroyDescriptorSet(pSet);
        for (auto h : bufs) device->DestroyBuffer(h);

        RunOutput res{};
        res.nodesVisited = cnt[3];
        res.leafBatches = cnt[2];
        res.hzbNodesPruned = cnt[13];
        res.hzbClustersPruned = cnt[14];
        res.pairs.reserve(outCount);
        for (const auto& r : rows) {
            check(r.visible == 1u, "emitted row not visible");
            res.pairs.emplace_back(r.instance_id, r.meshlet_id);
        }
        return res;
    }

    struct TwoPassOutput {
        std::vector<std::pair<u32, u32>> first;
        std::vector<std::pair<u32, u32>> restored;
    };

    TwoPassOutput runTwoPassHzb(const std::vector<graphics::InstanceData>& instances,
                            const std::vector<std::array<u32, 4>>& instVis,
                            const std::vector<u32>& packedDag,
                            const std::vector<RHIMeshlet>& meshlets,
                            DagUniforms uniforms,
                            u32 bvhPasses,
                            ResourceHandle pass1Hzb,
                            ResourceHandle pass2Hzb) {
        uniforms.prev_view_matrix = uniforms.view_matrix;
        uniforms.prev_projection_matrix = uniforms.projection_matrix;
        std::vector<ResourceHandle> bufs;
        auto makeBuf = [&](u64 bytes, GPUMemoryUsage mem, u32 flags, const void* init) {
            BufferDesc d{};
            d.size = bytes;
            d.type = BufferType::Raw;
            d.memoryUsage = mem;
            d.usage = mem;
            d.bindFlags = flags;
            auto h = device->CreateBuffer(d);
            check(h != handles::INVALID_RESOURCE, "CreateBuffer");
            bufs.push_back(h);
            if (init) check(device->UpdateBufferData(h, init, bytes), "UpdateBufferData");
            return h;
        };

        const u32 stgFlags = u32(BufferUsageFlags::Storage) | u32(BufferUsageFlags::TransferSrc);
        auto bInst = makeBuf(instances.size() * sizeof(graphics::InstanceData), GPUMemoryUsage::Dynamic, stgFlags, instances.data());
        auto bVis  = makeBuf(instVis.size() * sizeof(std::array<u32, 4>), GPUMemoryUsage::Dynamic, stgFlags, instVis.data());
        auto bUbo  = makeBuf(sizeof(DagUniforms), GPUMemoryUsage::Dynamic, u32(BufferUsageFlags::Uniform), &uniforms);
        auto bDag  = makeBuf(packedDag.size() * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, packedDag.data());
        auto bMsh  = makeBuf(meshlets.size() * sizeof(RHIMeshlet), GPUMemoryUsage::Dynamic, stgFlags, meshlets.data());
        auto bCnt  = makeBuf(16u * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        const u64 qWords = u64(uniforms.max_nodes_queue) * 4u + u64(uniforms.max_leaf_batches) * 4u
                         + u64(uniforms.max_nodes_queue) * 4u;
        auto bQ    = makeBuf(qWords * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        auto bOut  = makeBuf(u64(uniforms.max_clusters) * sizeof(ClusterVisRow), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        u32 zero = 0u;
        auto bOutC = makeBuf(sizeof(u32), GPUMemoryUsage::Dynamic,
                             stgFlags | u32(BufferUsageFlags::TransferDst), &zero);
        auto bZero = makeBuf(sizeof(u32), GPUMemoryUsage::Dynamic, u32(BufferUsageFlags::TransferSrc), &zero);
        auto bArgs = makeBuf(8u * sizeof(u32), GPUMemoryUsage::Dynamic,
                             u32(ResourceUsage::IndirectArg) | u32(ResourceUsage::UnorderedAccess) | stgFlags, nullptr);

        auto tSet = device->CreateDescriptorSet({travDsl});
        auto pSet = device->CreateDescriptorSet({prepDsl});
        check(tSet != handles::INVALID_DESCRIPTOR_SET && pSet != handles::INVALID_DESCRIPTOR_SET, "DS");

        DescriptorBufferInfo ti[9] = {
            {bInst, 0, ~0ull}, {bVis, 0, ~0ull}, {bUbo, 0, sizeof(DagUniforms)},
            {bDag, 0, ~0ull}, {bMsh, 0, ~0ull}, {bCnt, 0, 16u * sizeof(u32)},
            {bQ, 0, ~0ull}, {bOut, 0, ~0ull}, {bOutC, 0, sizeof(u32)},
        };
        DescriptorImageInfo hzbImg{};
        hzbImg.imageView = pass1Hzb;
        hzbImg.imageLayout = ResourceState::ShaderResource;
        WriteDescriptorSet tw[10]{};
        for (u32 b = 0; b < 9; ++b) {
            tw[b] = {tSet, b, 0, 1, b == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer, nullptr, &ti[b]};
        }
        tw[9] = {tSet, 10, 0, 1, DescriptorType::SampledImage, &hzbImg, nullptr};
        device->UpdateDescriptorSets(10, tw);

        DescriptorBufferInfo pi[3] = {{bUbo, 0, sizeof(DagUniforms)}, {bCnt, 0, 16u * sizeof(u32)}, {bArgs, 0, 8u * sizeof(u32)}};
        constexpr u32 pbIdx[3] = {2, 5, 9};
        WriteDescriptorSet pw[3]{};
        for (u32 k = 0; k < 3; ++k) {
            pw[k] = {pSet, pbIdx[k], 0, 1, pbIdx[k] == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer, nullptr, &pi[k]};
        }
        device->UpdateDescriptorSets(3, pw);

        const u64 rowBytes = u64(uniforms.max_clusters) * sizeof(ClusterVisRow);
        const u64 passBytes = sizeof(u32) + rowBytes;
        auto bRb = makeBuf(2u * passBytes, GPUMemoryUsage::Readback, u32(BufferUsageFlags::TransferDst), nullptr);
        auto copyResults = [&](RHICommandBuffer* cmd, u64 offset) {
            cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                               AccessFlag::ShaderWrite, AccessFlag::TransferRead);
            cmd->CopyBuffer(bOutC, bRb, 0, offset, sizeof(u32));
            cmd->CopyBuffer(bOut, bRb, 0, offset + sizeof(u32), rowBytes);
            cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                               AccessFlag::TransferWrite, AccessFlag::HostRead);
        };

        auto recordTraverse = [&](RHICommandBuffer* cmd, bool retest) {
            auto barComp = [&]() {
                cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                                   AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            };
            auto barInd = [&]() {
                cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::DrawIndirect | PipelineStage::ComputeShader,
                                   AccessFlag::ShaderWrite, AccessFlag::IndirectCommandRead | AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
            };
            cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                               AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite | AccessFlag::UniformRead);
            cmd->BindComputePipeline(pipes[0]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
            cmd->Dispatch(1, 1, 1);
            barComp();
            if (retest) {
                cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::DrawIndirect | PipelineStage::ComputeShader,
                                   AccessFlag::ShaderWrite, AccessFlag::IndirectCommandRead | AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
                cmd->BindComputePipeline(pipes[9]);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
                cmd->DispatchIndirect(bArgs, 0);
                barComp();
            } else {
                cmd->BindComputePipeline(pipes[1]);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
                cmd->Dispatch((uniforms.instance_count + 63u) / 64u, 1, 1);
                barComp();
            }
            for (u32 p = 0; p < bvhPasses; ++p) {
                cmd->BindComputePipeline(pipes[2]);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
                cmd->Dispatch(1, 1, 1);
                barInd();
                cmd->BindComputePipeline(pipes[3]);
                cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
                cmd->DispatchIndirect(bArgs, 0);
                barComp();
            }
            cmd->BindComputePipeline(pipes[4]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
            cmd->Dispatch(1, 1, 1);
            barInd();
            cmd->BindComputePipeline(pipes[5]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
            cmd->DispatchIndirect(bArgs, 16);
            barComp();
        };

        uniforms.pass_index = 8u | 16u;
        check(device->UpdateBufferData(bUbo, &uniforms, sizeof(uniforms)), "Pass1 UBO");
        auto cmdH = device->CreateCommandBuffer(CommandQueueType::Compute);
        auto* cmd = GetCommandBuffer(cmdH);
        check(cmd && cmd->Reset() && cmd->Begin(), "cmd begin pass1");
        recordTraverse(cmd, false);
        copyResults(cmd, 0);
        check(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit/wait pass1");
        device->DestroyCommandBuffer(cmdH);

        uniforms.pass_index = 8u | 32u;
        check(device->UpdateBufferData(bUbo, &uniforms, sizeof(uniforms)), "Pass2 UBO");
        hzbImg.imageView = pass2Hzb;
        tw[9] = {tSet, 10, 0, 1, DescriptorType::SampledImage, &hzbImg, nullptr};
        device->UpdateDescriptorSets(1, &tw[9]);

        cmdH = device->CreateCommandBuffer(CommandQueueType::Compute);
        cmd = GetCommandBuffer(cmdH);
        check(cmd && cmd->Reset() && cmd->Begin(), "cmd begin pass2");
        // Mirror the production counter reset. The two rejected-work queues
        // and their lengths survive, while Pass 1 rows leave the output list.
        cmd->MemoryBarrier(PipelineStage::Host | PipelineStage::ComputeShader | PipelineStage::Transfer,
                           PipelineStage::Transfer | PipelineStage::ComputeShader,
                           AccessFlag::HostWrite | AccessFlag::ShaderWrite | AccessFlag::TransferRead,
                           AccessFlag::TransferRead | AccessFlag::TransferWrite |
                               AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        cmd->CopyBuffer(bZero, bOutC, 0, 0, sizeof(u32));
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::ComputeShader,
                           AccessFlag::TransferWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        recordTraverse(cmd, true);
        copyResults(cmd, passBytes);
        check(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit/wait pass2");
        device->DestroyCommandBuffer(cmdH);

        const auto* mapped = static_cast<const u8*>(device->MapBuffer(bRb, 0, 2u * passBytes));
        check(mapped != nullptr, "map readback");
        auto readPass = [&](u64 offset, auto& pairs) {
            u32 count = 0;
            std::memcpy(&count, mapped + offset, sizeof(count));
            check(count <= uniforms.max_clusters, "outCount overflow");
            for (u32 i = 0; i < count; ++i) {
                ClusterVisRow row{};
                std::memcpy(&row, mapped + offset + sizeof(count) + i * sizeof(row), sizeof(row));
                check(row.visible == 1u, "emitted row not visible");
                pairs.emplace_back(row.instance_id, row.meshlet_id);
            }
            std::sort(pairs.begin(), pairs.end());
        };
        TwoPassOutput res{};
        readPass(0, res.first);
        readPass(passBytes, res.restored);
        device->UnmapBuffer(bRb);
        device->DestroyDescriptorSet(tSet);
        device->DestroyDescriptorSet(pSet);
        for (auto h : bufs) device->DestroyBuffer(h);
        return res;
    }

    struct ShadowPairOutput {
        std::vector<std::pair<u32, u32>> pairs;
        std::array<u32, 4> drawArgs{};
        std::array<u32, 20> drawArgs5{};
        u32 nodesVisited{0};
    };

    ShadowPairOutput runShadowPairs(const std::vector<graphics::InstanceData>& instances,
                                    const std::vector<u32>& packedDag,
                                    const std::vector<RHIMeshlet>& meshlets,
                                    const DagUniforms& uniforms,
                                    u32 bvhPasses, u32 includeFirst = 0u) {
        const bool useBuckets = (uniforms.pass_index & 4u) != 0u;
        std::vector<ResourceHandle> bufs;
        auto makeBuf = [&](u64 bytes, GPUMemoryUsage mem, u32 flags, const void* init) {
            BufferDesc d{};
            d.size = bytes;
            d.type = BufferType::Raw;
            d.memoryUsage = mem;
            d.usage = mem;
            d.bindFlags = flags;
            auto h = device->CreateBuffer(d);
            check(h != handles::INVALID_RESOURCE, "CreateBuffer");
            bufs.push_back(h);
            if (init) check(device->UpdateBufferData(h, init, bytes), "UpdateBufferData");
            return h;
        };

        const u32 stgFlags = u32(BufferUsageFlags::Storage) | u32(BufferUsageFlags::TransferSrc);
        const u32 dummyVis[8] = {includeFirst}; // Mask is ignored unless the exclusion flag is set.
        auto bInst = makeBuf(instances.size() * sizeof(graphics::InstanceData), GPUMemoryUsage::Dynamic, stgFlags, instances.data());
        auto bVis  = makeBuf(sizeof(dummyVis), GPUMemoryUsage::Dynamic, stgFlags, dummyVis);
        auto bUbo  = makeBuf(sizeof(DagUniforms), GPUMemoryUsage::Dynamic, u32(BufferUsageFlags::Uniform), &uniforms);
        auto bDag  = makeBuf(packedDag.size() * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, packedDag.data());
        auto bMsh  = makeBuf(meshlets.size() * sizeof(RHIMeshlet), GPUMemoryUsage::Dynamic, stgFlags, meshlets.data());
        auto bCnt  = makeBuf(16u * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        const u64 qWords = u64(uniforms.max_nodes_queue) * 4u + u64(uniforms.max_leaf_batches) * 4u
                         + u64(uniforms.max_nodes_queue) * 4u;
        auto bQ    = makeBuf(qWords * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        auto bPairs = makeBuf(u64(uniforms.max_clusters) * 2u * sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, nullptr);
        u32 zero = 0u;
        auto bOutC = makeBuf(sizeof(u32), GPUMemoryUsage::Dynamic, stgFlags, &zero);
        auto bArgs = makeBuf(8u * sizeof(u32), GPUMemoryUsage::Dynamic,
                             u32(ResourceUsage::IndirectArg) | u32(ResourceUsage::UnorderedAccess) | stgFlags, nullptr);
        auto bDraw = makeBuf(20u * sizeof(u32), GPUMemoryUsage::Dynamic,
                             u32(ResourceUsage::IndirectArg) | u32(ResourceUsage::UnorderedAccess) | stgFlags, nullptr);

        auto tSet = device->CreateDescriptorSet({travDsl});
        auto pSet = device->CreateDescriptorSet({prepDsl});
        auto fSet = device->CreateDescriptorSet({prepDsl});
        check(tSet != handles::INVALID_DESCRIPTOR_SET &&
              pSet != handles::INVALID_DESCRIPTOR_SET &&
              fSet != handles::INVALID_DESCRIPTOR_SET, "DS");

        DescriptorBufferInfo ti[9] = {
            {bInst, 0, ~0ull}, {bVis, 0, sizeof(dummyVis)}, {bUbo, 0, sizeof(DagUniforms)},
            {bDag, 0, ~0ull}, {bMsh, 0, ~0ull}, {bCnt, 0, 16u * sizeof(u32)},
            {bQ, 0, ~0ull}, {bPairs, 0, ~0ull}, {bOutC, 0, sizeof(u32)},
        };
        DescriptorImageInfo hzbImg{};
        hzbImg.imageView = dummyHzb;
        hzbImg.imageLayout = ResourceState::ShaderResource;
        WriteDescriptorSet tw[10]{};
        for (u32 b = 0; b < 9; ++b) {
            tw[b] = {tSet, b, 0, 1, b == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer, nullptr, &ti[b]};
        }
        tw[9] = {tSet, 10, 0, 1, DescriptorType::SampledImage, &hzbImg, nullptr};
        device->UpdateDescriptorSets(10, tw);

        constexpr u32 pbIdx[3] = {2, 5, 9};
        DescriptorBufferInfo pi[3] = {{bUbo, 0, sizeof(DagUniforms)}, {bCnt, 0, 16u * sizeof(u32)}, {bArgs, 0, 8u * sizeof(u32)}};
        DescriptorBufferInfo fi[3] = {{bUbo, 0, sizeof(DagUniforms)}, {bCnt, 0, 16u * sizeof(u32)}, {bDraw, 0, 20u * sizeof(u32)}};
        WriteDescriptorSet pw[3]{}, fw[3]{};
        for (u32 k = 0; k < 3; ++k) {
            pw[k] = {pSet, pbIdx[k], 0, 1, pbIdx[k] == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer, nullptr, &pi[k]};
            fw[k] = {fSet, pbIdx[k], 0, 1, pbIdx[k] == 2 ? DescriptorType::UniformBuffer : DescriptorType::StorageBuffer, nullptr, &fi[k]};
        }
        device->UpdateDescriptorSets(3, pw);
        device->UpdateDescriptorSets(3, fw);

        const u64 rbBytes = 20u * sizeof(u32) + 16u * sizeof(u32) + u64(uniforms.max_clusters) * 2u * sizeof(u32);
        auto bRb = makeBuf(rbBytes, GPUMemoryUsage::Readback, u32(BufferUsageFlags::TransferDst), nullptr);

        auto cmdH = device->CreateCommandBuffer(CommandQueueType::Compute);
        auto* cmd = GetCommandBuffer(cmdH);
        check(cmd && cmd->Reset() && cmd->Begin(), "cmd begin");

        auto barComp = [&]() {
            cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::ComputeShader,
                               AccessFlag::ShaderWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        };
        auto barInd = [&]() {
            cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::DrawIndirect | PipelineStage::ComputeShader,
                               AccessFlag::ShaderWrite, AccessFlag::IndirectCommandRead | AccessFlag::ShaderRead | AccessFlag::ShaderWrite);
        };

        cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::ComputeShader,
                           AccessFlag::HostWrite, AccessFlag::ShaderRead | AccessFlag::ShaderWrite | AccessFlag::UniformRead);

        cmd->BindComputePipeline(pipes[0]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
        cmd->Dispatch(1, 1, 1);
        barComp();

        cmd->BindComputePipeline(pipes[1]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
        cmd->Dispatch((uniforms.instance_count + 63u) / 64u, 1, 1);
        barComp();

        for (u32 p = 0; p < bvhPasses; ++p) {
            cmd->BindComputePipeline(pipes[2]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
            cmd->Dispatch(1, 1, 1);
            barInd();

            cmd->BindComputePipeline(pipes[3]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
            cmd->DispatchIndirect(bArgs, 0);
            barComp();
        }

        cmd->BindComputePipeline(pipes[4]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
        cmd->Dispatch(1, 1, 1);
        barInd();

        cmd->BindComputePipeline(pipes[5]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
        cmd->DispatchIndirect(bArgs, 16);
        barComp();

        cmd->BindComputePipeline(pipes[6]);
        cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &fSet, 0, nullptr);
        cmd->Dispatch(1, 1, 1);

        if (useBuckets) {
            cmd->BindComputePipeline(pipes[7]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, prepLayout, 0, 1, &pSet, 0, nullptr);
            cmd->Dispatch(1, 1, 1);
            barInd();

            cmd->BindComputePipeline(pipes[8]);
            cmd->BindDescriptorSets(PipelineBindPoint::Compute, travLayout, 0, 1, &tSet, 0, nullptr);
            cmd->DispatchIndirect(bArgs, 16);
        }

        cmd->MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                           AccessFlag::ShaderWrite, AccessFlag::TransferRead);
        u64 off = 0;
        cmd->CopyBuffer(bDraw,  bRb, 0, off, 20u * sizeof(u32)); off += 20u * sizeof(u32);
        cmd->CopyBuffer(bCnt,   bRb, 0, off, 16u * sizeof(u32)); off += 16u * sizeof(u32);
        cmd->CopyBuffer(bPairs, bRb, 0, off, u64(uniforms.max_clusters) * 2u * sizeof(u32));
        cmd->MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                           AccessFlag::TransferWrite, AccessFlag::HostRead);

        check(cmd->End() && cmd->Submit(0) && cmd->WaitForCompletion(), "submit/wait shadow");
        device->DestroyCommandBuffer(cmdH);

        const auto* mapped = static_cast<const u8*>(device->MapBuffer(bRb, 0, rbBytes));
        check(mapped != nullptr, "map readback shadow");
        ShadowPairOutput res{};
        std::array<u32, 16> cnt{};
        std::memcpy(res.drawArgs5.data(), mapped, sizeof(res.drawArgs5));
        std::memcpy(res.drawArgs.data(), res.drawArgs5.data(), sizeof(res.drawArgs));
        std::memcpy(cnt.data(), mapped + sizeof(res.drawArgs5), sizeof(cnt));
        res.nodesVisited = cnt[3];
        u32 count = 0;
        if (useBuckets) {
            for (u32 b = 0; b < 5u; ++b) count += res.drawArgs5[b * 4u + 1u];
        } else {
            count = res.drawArgs[1];
        }
        check(count <= uniforms.max_clusters, "shadow pair count overflow");
        res.pairs.reserve(count);
        const auto* pairWords = reinterpret_cast<const u32*>(mapped + sizeof(res.drawArgs5) + sizeof(cnt));
        for (u32 i = 0; i < count; ++i) {
            res.pairs.emplace_back(pairWords[i * 2u + 0u], pairWords[i * 2u + 1u]);
        }
        device->UnmapBuffer(bRb);

        device->DestroyDescriptorSet(tSet);
        device->DestroyDescriptorSet(pSet);
        device->DestroyDescriptorSet(fSet);
        for (auto h : bufs) device->DestroyBuffer(h);
        return res;
    }
};

void packDagPayload(const cdag::ClusterDagData& dag,
                    const std::vector<RHIDagInstanceMeta>& instMeta,
                    u32 extraFlatMeshlets,
                    std::vector<u32>& outPacked,
                    std::vector<RHIMeshlet>& outMeshlets,
                    u32& nodesOff, u32& groupsOff, u32& clustersOff) {
    outMeshlets.clear();
    std::vector<RHIDagClusterMeta> cmeta;
    for (const auto& dc : dag.clusters) {
        RHIMeshlet ml{};
        ml.vertex_offset = dc.vertex_offset;
        ml.triangle_offset = dc.triangle_offset;
        ml.vertex_count = dc.vertex_count;
        ml.triangle_count = dc.triangle_count;
        std::memcpy(ml.cone_apex, dc.cone_apex, sizeof(f32) * 3);
        std::memcpy(ml.cone_axis, dc.cone_axis, sizeof(f32) * 3);
        ml.cone_cutoff = dc.cone_cutoff;
        std::memcpy(ml.center, dc.bounds_center, sizeof(f32) * 3);
        ml.radius = dc.bounds_radius;
        outMeshlets.push_back(ml);
        cmeta.push_back(RHIDagClusterMeta{dc.group_id, dc.refined_group_id, dc.flags, 0u});
    }
    for (u32 i = 0; i < extraFlatMeshlets; ++i) {
        RHIMeshlet ml{};
        ml.triangle_count = 32;
        ml.cone_cutoff = 1.0f;
        ml.center[0] = 0.f; ml.center[1] = 0.f; ml.center[2] = 0.f;
        ml.radius = 0.5f;
        outMeshlets.push_back(ml);
        cmeta.push_back(RHIDagClusterMeta{0u, kClusterDagInvalidRef, kDagClusterFlagLeaf, 0u});
    }

    const u32 instWords = static_cast<u32>(instMeta.size()) * (sizeof(RHIDagInstanceMeta) / 4u);
    const u32 nodeWords = static_cast<u32>(dag.nodes.size()) * (sizeof(cdag::PackedHierarchyNode) / 4u);
    const u32 grpWords  = static_cast<u32>(dag.groups.size()) * (sizeof(cdag::ClusterGroupWire) / 4u);
    const u32 clsWords  = static_cast<u32>(cmeta.size()) * (sizeof(RHIDagClusterMeta) / 4u);
    nodesOff    = instWords;
    groupsOff   = nodesOff + nodeWords;
    clustersOff = groupsOff + grpWords;
    const u32 resWords = static_cast<u32>(dag.groups.size());
    const u32 resPad = (4u - (resWords & 3u)) & 3u;
    outPacked.assign(clustersOff + clsWords + resWords + resPad, 0u);
    std::memcpy(outPacked.data(), instMeta.data(), u64(instWords) * 4u);
    std::memcpy(outPacked.data() + nodesOff, dag.nodes.data(), u64(nodeWords) * 4u);
    std::memcpy(outPacked.data() + groupsOff, dag.groups.data(), u64(grpWords) * 4u);
    std::memcpy(outPacked.data() + clustersOff, cmeta.data(), u64(clsWords) * 4u);
    for (u32 g = 0; g < resWords; ++g) outPacked[clustersOff + clsWords + g] = 1u;
}

void runSuite(RHIPlatform platform) {
    namespace rhimath = prism::graphics::rhi::math;
    const char* platformName = (platform == RHIPlatform::Vulkan) ? "Vulkan" : "Metal";
    std::vector<u8> shaderBytes;
    if (platform == RHIPlatform::Vulkan) {
#if defined(ENABLE_VULKAN)
        const char* spv = std::getenv("PRIMAL_TEST_DAG_SPV");
        shaderBytes = readFile(spv ? spv : CLUSTER_DAG_VULKAN_SPV);
#else
        throw std::runtime_error("Vulkan not built");
#endif
    } else {
#if defined(CLUSTER_DAG_METAL_SOURCE)
        const char* metal = std::getenv("PRIMAL_TEST_DAG_METAL");
        shaderBytes = readFile(metal ? metal : CLUSTER_DAG_METAL_SOURCE);
#else
        throw std::runtime_error("Metal not built");
#endif
    }

    // Build a real 64x64 sphere ClusterGroup DAG + 4-way BVH (8192 tris, ~7 levels, ~128 clusters)
    const auto sphere = makeUvSphere(64, 64, 1.0f);
    cdag::Params params{};
    cdag::ClusterDagData dag{};
    utl::vector<prism::tools::ErrorReport> errs;
    check(cdag::Run(sphere, params, dag, errs) && !dag.nodes.empty(), "cdag::Run failed");

    DeviceDesc desc{};
    desc.platform = platform;
    desc.enableValidation = true;
    desc.enableDebug = true;
    std::unique_ptr<RHIDeviceBase, decltype(&DestroyRHIDevice)> device(CreateRHIDevice(desc), DestroyRHIDevice);
    check(device != nullptr, "CreateRHIDevice");

    // Two static uses share all LODs. The skinned copy owns a flat range.
    {
        std::array<graphics::InstanceData, 3> rows{};
        for (u32 i = 0; i < rows.size(); ++i) {
            rows[i].cluster_count = 5;
            rows[i].cluster_map_base = i * 5;
            rows[i].entity_id = i;
        }
        utl::vector<u32> bases;
        check(graphics::nanite::BuildMergedInstanceMeshletBasesWithSpans(rows, 15,
            [](const auto& row) -> u64 { return row.entity_id == 2 ? 1ull << 32 : 0ull; },
            [](const auto&, u64 key) { return graphics::nanite::MergedGeometrySpan{5, key ? 5u : 12u}; },
            bases) && bases[0] == 0 && bases[1] == 0 && bases[2] == 12, "mixed geometry bases");
    }
    {
        std::array<RHIDagClusterGroup, 3> groups{};
        std::array<u32, 28> words{};
        words.fill(~0u);
        check(graphics::nanite::WriteDagMetadata(words, {}, {}, groups, {}, {}) &&
              words[24] == 1 && words[25] == 1 && words[26] == 1 && words[27] == 0,
              "resident tail must be group-sized and padded to four words");
        check(!graphics::nanite::WriteDagMetadata(std::span(words).first(24), {}, {}, groups, {}, {}),
              "unbounded Metal reads require the residency tail");
    }
    DagGpuRunner runner(device.get(), shaderBytes);

    // ---- Test 1: Exact GPU vs CPU Oracle Cut across 4 camera distances ----
    {
        const f32 fovY = std::numbers::pi_v<f32> / 3.0f; // 60 deg
        const f32 zNear = 0.1f, zFar = 500.0f;
        const auto proj = rhimath::CreatePerspectiveMatrix(fovY, 16.0f / 9.0f, zNear, zFar);
        const f32 projY = std::abs(prism::math::elem(proj, 1, 1));
        const f32 errThreshold = 1.0f / 1080.0f; // 1.0 px at 1080p

        std::vector<graphics::InstanceData> insts(1);
        insts[0].world_matrix = insts[0].inverse_world_matrix = rhimath::MatrixIdentity();
        insts[0].cluster_count = static_cast<u32>(dag.clusters.size());
        insts[0].meshlet_base = 0u;
        insts[0].bounds_center = {0.f, 0.f, 0.f};
        insts[0].bounds_radius = 1.0f;

        std::vector<std::array<u32, 4>> instVis{{1u, 0u, 0u, 0u}};
        std::vector<RHIDagInstanceMeta> instMeta{{
            0u, 0u, 0u, 0u, static_cast<u32>(dag.clusters.size()),
            static_cast<u32>(dag.nodes.size()), dag.max_depth, 1u}};

        std::vector<u32> packedDag;
        std::vector<RHIMeshlet> meshlets;
        u32 nodesOff = 0, groupsOff = 0, clustersOff = 0;
        packDagPayload(dag, instMeta, 0u, packedDag, meshlets, nodesOff, groupsOff, clustersOff);

        const f32 distances[4] = {2.0f, 8.0f, 25.0f, 120.0f};
        u32 prevTris = UINT32_MAX;
        for (f32 dist : distances) {
            const f32 cam[3] = {0.f, 0.f, dist};
            utl::vector<u32> cpuCut;
            cdag::ExtractDagCutLinear(dag, cam, projY, zNear, errThreshold, cpuCut);
            std::vector<u32> expected(cpuCut.begin(), cpuCut.end());
            std::sort(expected.begin(), expected.end());

            DagUniforms u{};
            u.view_matrix = rhimath::CreateLookAtMatrix({cam[0], cam[1], cam[2]}, {0.f, 0.f, 0.f}, {0.f, 1.f, 0.f});
            u.projection_matrix = proj;
            u.view_projection_matrix = u.projection_matrix * u.view_matrix;
            u.camera_position = {cam[0], cam[1], cam[2], projY};
            u.near_plane = zNear;
            u.far_plane = zFar;
            u.error_threshold = errThreshold;
            u.view_forward_sign = -1.f;
            u.instance_count = 1u;
            u.max_clusters = 1024u;
            u.max_nodes_queue = 256u;
            u.max_leaf_batches = 256u;
            u.total_meshlet_count = static_cast<u32>(meshlets.size());
            u.nodes_word_offset = nodesOff;
            u.groups_word_offset = groupsOff;
            u.clusters_word_offset = clustersOff;
            u.queue_b_word_offset = u.max_nodes_queue * 2u;
            u.leaf_queue_word_offset = u.max_nodes_queue * 4u;
            u.enable_frustum_cull = 0u;
            u.enable_backface_cull = 0u;

            const auto gpuOut = runner.run(insts, instVis, packedDag, meshlets, u, 6u);
            std::vector<u32> actual;
            actual.reserve(gpuOut.pairs.size());
            u32 tris = 0;
            for (const auto& [iid, mid] : gpuOut.pairs) {
                check(iid == 0u, "unexpected instance_id");
                actual.push_back(mid);
                tris += dag.clusters[mid].triangle_count;
            }
            std::sort(actual.begin(), actual.end());

            check(actual == expected, "GPU 4-way BVH cut differs from CPU ExtractDagCutLinear oracle!");
            check(tris <= prevTris, "LOD triangles did not decrease monotonically with distance");
            prevTris = tris;
            std::cout << "[CLUSTER_DAG_GPU] platform=" << platformName
                      << " dist=" << dist << " clusters=" << actual.size()
                      << " tris=" << tris << " nodes_visited=" << gpuOut.nodesVisited
                      << " oracle_match=exact\n";
        }
        check(prevTris < 8192u, "far distance did not simplify below LOD0 triangle count");
    }

    // ---- Test 2: Scaled/Translated Instances + 6-Plane Frustum Cull + Mixed Non-DAG Fallback ----
    {
        const f32 fovY = std::numbers::pi_v<f32> / 2.0f;
        const f32 zNear = 0.1f, zFar = 200.0f;
        const auto proj = rhimath::CreatePerspectiveMatrix(fovY, 1.0f, zNear, zFar);
        const f32 projY = std::abs(prism::math::elem(proj, 1, 1));
        const f32 errThreshold = 1.0f / 1080.0f;

        // 4 instances:
        //   0: DAG in-frustum at (0, 0, -25) with uniform scale 2.0
        //   1: DAG off-right frustum at (+120, 0, -25) -> frustum culled to 0!
        //   2: DAG behind camera at (0, 0, +20) -> frustum culled to 0!
        //   3: non-DAG flat mesh (5 clusters) at (0, 0, -10) -> all 5 clusters emitted!
        constexpr u32 kFlatClusters = 5u;
        const u32 dagClusters = static_cast<u32>(dag.clusters.size());
        std::vector<graphics::InstanceData> insts(4);
        auto setTransform = [](graphics::InstanceData& inst, f32 tx, f32 ty, f32 tz, f32 s) {
            prism::math::m4x4 w = rhimath::MatrixIdentity();
            prism::math::set_elem(w, 0, 0, s);
            prism::math::set_elem(w, 1, 1, s);
            prism::math::set_elem(w, 2, 2, s);
            prism::math::set_elem(w, 3, 0, tx);
            prism::math::set_elem(w, 3, 1, ty);
            prism::math::set_elem(w, 3, 2, tz);
            inst.world_matrix = w;
            inst.inverse_world_matrix = rhimath::Inverse(w);
            inst.bounds_center = {tx, ty, tz};
            inst.bounds_radius = s;
        };
        setTransform(insts[0], 0.f, 0.f, -25.f, 2.f);
        setTransform(insts[1], 120.f, 0.f, -25.f, 1.f);
        setTransform(insts[2], 0.f, 0.f, 20.f, 1.f);
        setTransform(insts[3], 0.f, 0.f, -10.f, 1.f);

        std::vector<std::array<u32, 4>> instVis(4, {1u, 0u, 0u, 0u});
        std::vector<RHIDagInstanceMeta> instMeta = {
            {0u, 0u, 0u, 0u, dagClusters, static_cast<u32>(dag.nodes.size()), dag.max_depth, 1u},
            {0u, 0u, 0u, 0u, dagClusters, static_cast<u32>(dag.nodes.size()), dag.max_depth, 1u},
            {0u, 0u, 0u, 0u, dagClusters, static_cast<u32>(dag.nodes.size()), dag.max_depth, 1u},
            {kClusterDagInvalidRef, 0u, 0u, dagClusters, kFlatClusters, 0u, 0u, 0u},
        };

        std::vector<u32> packedDag;
        std::vector<RHIMeshlet> meshlets;
        u32 nodesOff = 0, groupsOff = 0, clustersOff = 0;
        packDagPayload(dag, instMeta, kFlatClusters, packedDag, meshlets, nodesOff, groupsOff, clustersOff);

        DagUniforms u{};
        u.view_matrix = rhimath::MatrixIdentity();
        u.projection_matrix = proj;
        u.view_projection_matrix = proj;
        u.camera_position = {0.f, 0.f, 0.f, projY};
        u.near_plane = zNear;
        u.far_plane = zFar;
        u.error_threshold = errThreshold;
        u.view_forward_sign = -1.f;
        u.instance_count = 4u;
        u.max_clusters = 1024u;
        u.max_nodes_queue = 256u;
        u.max_leaf_batches = 256u;
        u.total_meshlet_count = static_cast<u32>(meshlets.size());
        u.nodes_word_offset = nodesOff;
        u.groups_word_offset = groupsOff;
        u.clusters_word_offset = clustersOff;
        u.queue_b_word_offset = u.max_nodes_queue * 2u;
        u.leaf_queue_word_offset = u.max_nodes_queue * 4u;
        u.enable_frustum_cull = 1u;
        u.enable_backface_cull = 0u;

        const auto gpuOut = runner.run(insts, instVis, packedDag, meshlets, u, 6u);
        u32 counts[4]{};
        std::vector<u32> inst0Clusters;
        std::vector<u32> inst3Clusters;
        for (const auto& [iid, mid] : gpuOut.pairs) {
            check(iid < 4u, "iid OOB");
            ++counts[iid];
            if (iid == 0u) inst0Clusters.push_back(mid);
            if (iid == 3u) inst3Clusters.push_back(mid);
        }
        check(counts[1] == 0u, "off-right DAG instance was not frustum culled");
        check(counts[2] == 0u, "behind-camera DAG instance was not frustum culled");
        check(counts[3] == kFlatClusters, "non-DAG mixed-scene fallback count mismatch");
        std::sort(inst3Clusters.begin(), inst3Clusters.end());
        for (u32 k = 0; k < kFlatClusters; ++k) {
            check(inst3Clusters[k] == dagClusters + k, "non-DAG meshlet_id mismatch");
        }
        // Scaled 2x at z=-25 is mathematically equivalent to unscaled at z=12.5!
        const f32 equivCam[3] = {0.f, 0.f, 12.5f};
        utl::vector<u32> cpuScaled;
        cdag::ExtractDagCutLinear(dag, equivCam, projY, zNear / 2.0f, errThreshold, cpuScaled);
        std::vector<u32> exp0(cpuScaled.begin(), cpuScaled.end());
        std::sort(exp0.begin(), exp0.end());
        std::sort(inst0Clusters.begin(), inst0Clusters.end());
        check(inst0Clusters == exp0, "scaled instance DAG cut differs from equivalent local-space oracle");

        std::cout << "[CLUSTER_DAG_GPU_MIXED] platform=" << platformName
                  << " inst0_scaled=" << counts[0] << " inst1_culled=" << counts[1]
                  << " inst2_culled=" << counts[2] << " inst3_flat=" << counts[3]
                  << " mixed_frustum=ok\n";
    }

    // ---- Test 3: Orthographic CSM Shadow Cascades (CPU rhi::TraverseDagBvh4Ortho + GPU Ortho vs Offline Oracle) ----
    {
        // 3a. Verify ExtractOrthoWorldUnitsPerTexel on 4 CSM extents (12/30/90/270 @ 2048^2)
        //     with a rotated directional light lookAt matrix, and verify perspective rejection.
        constexpr u32 kShadowRes = 2048u;
        const f32 kExtents[4] = {12.0f, 30.0f, 90.0f, 270.0f};
        const auto lightView = rhimath::CreateLookAtMatrix({-40.f, 80.f, -35.f}, {0.f, 0.f, 0.f}, {0.f, 1.f, 0.f});
        const auto perspVP = rhimath::CreatePerspectiveMatrix(std::numbers::pi_v<f32> / 3.0f, 1.0f, 0.1f, 500.f) * lightView;
        check(ExtractOrthoWorldUnitsPerTexel(perspVP, kShadowRes) == 0.0f,
              "ExtractOrthoWorldUnitsPerTexel must reject perspective matrix");

        // Use a larger 4m-radius sphere so all 4 CSM texel sizes exercise distinct LOD cuts.
        const auto sphere4m = makeUvSphere(64, 64, 4.0f);
        cdag::Params p4{};
        cdag::ClusterDagData dag4{};
        utl::vector<prism::tools::ErrorReport> errs4;
        check(cdag::Run(sphere4m, p4, dag4, errs4) && !dag4.nodes.empty(), "cdag::Run (4m sphere) failed");

        std::vector<RHIDagHierarchyNode> rhiNodes(dag4.nodes.size());
        std::memcpy(rhiNodes.data(), dag4.nodes.data(), dag4.nodes.size() * sizeof(RHIDagHierarchyNode));
        std::vector<RHIDagClusterGroup> rhiGroups(dag4.groups.size());
        std::memcpy(rhiGroups.data(), dag4.groups.data(), dag4.groups.size() * sizeof(RHIDagClusterGroup));
        std::vector<RHIDagClusterMeta> rhiClusterMeta;
        rhiClusterMeta.reserve(dag4.clusters.size());
        for (const auto& dc : dag4.clusters) {
            rhiClusterMeta.push_back(RHIDagClusterMeta{dc.group_id, dc.refined_group_id, dc.flags, 0u});
        }

        const RHIDagInstanceMeta instMeta0{
            0u, 0u, 0u, 0u, static_cast<u32>(dag4.clusters.size()),
            static_cast<u32>(dag4.nodes.size()), dag4.max_depth, 1u};

        std::vector<graphics::InstanceData> insts(1);
        insts[0].world_matrix = insts[0].inverse_world_matrix = rhimath::MatrixIdentity();
        insts[0].cluster_count = static_cast<u32>(dag4.clusters.size());
        insts[0].meshlet_base = 0u;
        insts[0].bounds_center = {0.f, 0.f, 0.f};
        insts[0].bounds_radius = 4.0f;

        std::vector<std::array<u32, 4>> instVis{{1u, 0u, 0u, 0u}};
        std::vector<RHIDagInstanceMeta> instMetaVec{instMeta0};
        std::vector<u32> packedDag;
        std::vector<RHIMeshlet> meshlets;
        u32 nodesOff = 0, groupsOff = 0, clustersOff = 0;
        packDagPayload(dag4, instMetaVec, 0u, packedDag, meshlets, nodesOff, groupsOff, clustersOff);

        utl::vector<u32> scratchStack;
        u32 cascadeTris[4]{};
        for (u32 c = 0; c < 4u; ++c) {
            const auto lightProj = rhimath::CreateOrthographicMatrix(
                -kExtents[c], kExtents[c], -kExtents[c], kExtents[c], 0.5f, 300.0f);
            const auto lightVP = lightProj * lightView;
            const f32 expectedWupt = (kExtents[c] * 2.0f) / static_cast<f32>(kShadowRes);
            const f32 extractedWupt = ExtractOrthoWorldUnitsPerTexel(lightVP, kShadowRes);
            check(std::fabs(extractedWupt - expectedWupt) < 1e-6f,
                  "ExtractOrthoWorldUnitsPerTexel precision drift");

            // 1. Offline oracle (ContentTools::cluster_dag::Traverse4WayBvhOrtho)
            utl::vector<u32> offlineCut;
            cdag::Traverse4WayBvhOrtho(dag4, extractedWupt, /*texel_error_threshold=*/1.0f, 6144u, offlineCut);
            std::vector<u32> expected(offlineCut.begin(), offlineCut.end());
            std::sort(expected.begin(), expected.end());

            // 2. Runtime CPU shadow culling traversal (rhi::TraverseDagBvh4Ortho)
            std::vector<u32> runtimeCpuCut;
            const u32 cpuVisited = TraverseDagBvh4Ortho(
                rhiNodes.data(), static_cast<u32>(rhiNodes.size()),
                rhiGroups.data(), static_cast<u32>(rhiGroups.size()),
                rhiClusterMeta.data(), static_cast<u32>(rhiClusterMeta.size()),
                instMeta0, /*max_scale=*/1.0f, extractedWupt, /*texel_error_threshold=*/1.0f,
                scratchStack,
                [](const f32[3], const f32[3]) { return true; },
                [&](u32 cid) { runtimeCpuCut.push_back(cid); });
            std::sort(runtimeCpuCut.begin(), runtimeCpuCut.end());
            check(cpuVisited > 0u && runtimeCpuCut == expected,
                  "Runtime CPU rhi::TraverseDagBvh4Ortho differs from offline oracle!");

            // 3. Runtime GPU ClusterDagTraversal in ortho mode
            DagUniforms u{};
            u.view_matrix = lightView;
            u.projection_matrix = lightProj;
            u.view_projection_matrix = lightVP;
            u.camera_position = {-40.f, 80.f, -35.f, 1.0f};
            u.near_plane = 0.5f;
            u.far_plane = 300.0f;
            u.error_threshold = 1.0f; // 1.0 shadow texel
            u.view_forward_sign = -1.f;
            u.instance_count = 1u;
            u.max_clusters = 1024u;
            u.max_nodes_queue = 256u;
            u.max_leaf_batches = 256u;
            u.total_meshlet_count = static_cast<u32>(meshlets.size());
            u.nodes_word_offset = nodesOff;
            u.groups_word_offset = groupsOff;
            u.clusters_word_offset = clustersOff;
            u.queue_b_word_offset = u.max_nodes_queue * 2u;
            u.leaf_queue_word_offset = u.max_nodes_queue * 4u;
            u.enable_frustum_cull = 1u;
            u.enable_backface_cull = 0u;
            u.ortho_world_units_per_texel = extractedWupt;

            const auto gpuOut = runner.run(insts, instVis, packedDag, meshlets, u, 6u);
            std::vector<u32> gpuActual;
            gpuActual.reserve(gpuOut.pairs.size());
            u32 tris = 0;
            for (const auto& [iid, mid] : gpuOut.pairs) {
                check(iid == 0u, "ortho unexpected instance_id");
                gpuActual.push_back(mid);
                tris += dag4.clusters[mid].triangle_count;
            }
            std::sort(gpuActual.begin(), gpuActual.end());
            check(gpuActual == expected,
                  "GPU ortho 4-way BVH cut differs from offline Traverse4WayBvhOrtho oracle!");

            cascadeTris[c] = tris;
            std::cout << "[CLUSTER_DAG_ORTHO_CSM] platform=" << platformName
                      << " cascade=" << c << " extent=" << kExtents[c]
                      << " wupt=" << extractedWupt
                      << " clusters=" << gpuActual.size() << " tris=" << tris
                      << " cpu_nodes=" << cpuVisited << " gpu_nodes=" << gpuOut.nodesVisited
                      << " oracle_match=exact\n";
        }
        check(cascadeTris[1] <= cascadeTris[0] &&
              cascadeTris[2] <= cascadeTris[1] &&
              cascadeTris[3] <= cascadeTris[2] &&
              cascadeTris[3] < cascadeTris[0],
              "CSM ortho cascades did not monotonically coarsen from C0 to C3");

        // 3b. Scaled + 45-deg rotated instance & ortho frustum cull parity
        //     Scale 2.0 rotated 45 deg around Y must have exact max_scale = 2.0
        //     (NOT sqrt(2)*2.0!), matching oracle at wupt / 2.0.
        const f32 c45 = std::cos(std::numbers::pi_v<f32> * 0.25f);
        const f32 s45 = std::sin(std::numbers::pi_v<f32> * 0.25f);
        prism::math::m4x4 rotScale = rhimath::MatrixIdentity();
        prism::math::set_elem(rotScale, 0, 0, 2.0f * c45);
        prism::math::set_elem(rotScale, 0, 2, -2.0f * s45);
        prism::math::set_elem(rotScale, 1, 1, 2.0f);
        prism::math::set_elem(rotScale, 2, 0, 2.0f * s45);
        prism::math::set_elem(rotScale, 2, 2, 2.0f * c45);

        std::vector<graphics::InstanceData> twoInsts(2);
        twoInsts[0].world_matrix = rotScale;
        twoInsts[0].inverse_world_matrix = rhimath::Inverse(rotScale);
        twoInsts[0].cluster_count = static_cast<u32>(dag4.clusters.size());
        twoInsts[0].bounds_center = {0.f, 0.f, 0.f};
        twoInsts[0].bounds_radius = 8.0f;

        // Instance 1 is far outside Cascade 2's +-90m ortho frustum -> must be culled to 0.
        prism::math::m4x4 offBox = rhimath::MatrixIdentity();
        prism::math::set_elem(offBox, 3, 0, 250.0f);
        twoInsts[1].world_matrix = offBox;
        twoInsts[1].inverse_world_matrix = rhimath::Inverse(offBox);
        twoInsts[1].cluster_count = static_cast<u32>(dag4.clusters.size());
        twoInsts[1].bounds_center = {250.f, 0.f, 0.f};
        twoInsts[1].bounds_radius = 4.0f;

        std::vector<std::array<u32, 4>> twoVis(2, {1u, 0u, 0u, 0u});
        std::vector<RHIDagInstanceMeta> twoMeta = {instMeta0, instMeta0};
        std::vector<u32> packed2;
        std::vector<RHIMeshlet> meshlets2;
        packDagPayload(dag4, twoMeta, 0u, packed2, meshlets2, nodesOff, groupsOff, clustersOff);

        const auto projC2 = rhimath::CreateOrthographicMatrix(-90.f, 90.f, -90.f, 90.f, 0.5f, 300.f);
        const auto vpC2 = projC2 * lightView;
        const f32 wuptC2 = ExtractOrthoWorldUnitsPerTexel(vpC2, kShadowRes);

        utl::vector<u32> scaledOracle;
        cdag::Traverse4WayBvhOrtho(dag4, wuptC2 * 0.5f, 1.0f, 6144u, scaledOracle);
        std::vector<u32> expScaled(scaledOracle.begin(), scaledOracle.end());
        std::sort(expScaled.begin(), expScaled.end());

        std::vector<u32> cpuScaled;
        TraverseDagBvh4Ortho(
            rhiNodes.data(), static_cast<u32>(rhiNodes.size()),
            rhiGroups.data(), static_cast<u32>(rhiGroups.size()),
            rhiClusterMeta.data(), static_cast<u32>(rhiClusterMeta.size()),
            instMeta0, /*max_scale=*/2.0f, wuptC2, 1.0f,
            scratchStack,
            [](const f32[3], const f32[3]) { return true; },
            [&](u32 cid) { cpuScaled.push_back(cid); });
        std::sort(cpuScaled.begin(), cpuScaled.end());
        check(cpuScaled == expScaled, "CPU scaled+rotated ortho cut mismatch");

        DagUniforms u2{};
        u2.view_matrix = lightView;
        u2.projection_matrix = projC2;
        u2.view_projection_matrix = vpC2;
        u2.camera_position = {-40.f, 80.f, -35.f, 1.0f};
        u2.near_plane = 0.5f;
        u2.far_plane = 300.0f;
        u2.error_threshold = 1.0f;
        u2.view_forward_sign = -1.f;
        u2.instance_count = 2u;
        u2.max_clusters = 1024u;
        u2.max_nodes_queue = 256u;
        u2.max_leaf_batches = 256u;
        u2.total_meshlet_count = static_cast<u32>(meshlets2.size());
        u2.nodes_word_offset = nodesOff;
        u2.groups_word_offset = groupsOff;
        u2.clusters_word_offset = clustersOff;
        u2.queue_b_word_offset = u2.max_nodes_queue * 2u;
        u2.leaf_queue_word_offset = u2.max_nodes_queue * 4u;
        u2.enable_frustum_cull = 1u;
        u2.enable_backface_cull = 0u;
        u2.ortho_world_units_per_texel = wuptC2;

        const auto gpuOut2 = runner.run(twoInsts, twoVis, packed2, meshlets2, u2, 6u);
        std::vector<u32> gpuInst0;
        u32 gpuInst1 = 0;
        for (const auto& [iid, mid] : gpuOut2.pairs) {
            if (iid == 0u) gpuInst0.push_back(mid);
            else if (iid == 1u) ++gpuInst1;
        }
        std::sort(gpuInst0.begin(), gpuInst0.end());
        check(gpuInst0 == expScaled, "GPU scaled+rotated ortho cut mismatch");
        check(gpuInst1 == 0u, "off-frustum ortho instance was not culled");
        std::cout << "[CLUSTER_DAG_ORTHO_SCALED] platform=" << platformName
                  << " inst0_rot_scale2=" << gpuInst0.size()
                  << " inst1_culled=" << gpuInst1 << " exact=ok\n";

        // 3c. GPU Shadow-Pair Mode (pass_index bit 0 = SHADOW_PAIRS, bit 1 = FORCE_LOD0)
        //     + dag_finalize_shadow_draw indirect draw args verification (with dummy instVis=0!)
        {
            u2.pass_index = 1u; // K_PASS_FLAG_SHADOW_PAIRS
            const auto shOut = runner.runShadowPairs(twoInsts, packed2, meshlets2, u2, 6u);
            check(shOut.drawArgs[0] == 384u && shOut.drawArgs[2] == 0u && shOut.drawArgs[3] == 0u,
                  "dag_finalize_shadow_draw indirect draw args header mismatch");
            check(shOut.drawArgs[1] == expScaled.size(),
                  "GPU shadow-pair count differs from oracle");
            std::vector<u32> shInst0;
            for (const auto& [iid, mid] : shOut.pairs) {
                check(iid == 0u, "off-frustum shadow instance leaked in GPU shadow-pair mode");
                shInst0.push_back(mid);
            }
            std::sort(shInst0.begin(), shInst0.end());
            check(shInst0 == expScaled, "GPU shadow-pair cut differs from oracle");
            u2.pass_index = 1u | 64u;
            const auto excluded = runner.runShadowPairs(twoInsts, packed2, meshlets2, u2, 6u);
            check(excluded.pairs.empty() && excluded.drawArgs[1] == 0, "dynamic casters leaked into static depth");
            const auto fixed = runner.runShadowPairs(twoInsts, packed2, meshlets2, u2, 6u, 1u);
            check(fixed.drawArgs[1] == expScaled.size(), "static casters lost when exclusion is enabled");

            // Force-LOD0 mode (pass_index = 1 | 2 = 3): must emit exact leaf count for inst 0, 0 for inst 1!
            u32 expectedLeaves = 0;
            for (const auto& dc : dag4.clusters) {
                if ((dc.flags & kDagClusterFlagLeaf) != 0u) ++expectedLeaves;
            }
            u2.pass_index = 3u; // K_PASS_FLAG_SHADOW_PAIRS | K_PASS_FLAG_FORCE_LOD0
            const auto shLod0 = runner.runShadowPairs(twoInsts, packed2, meshlets2, u2, 6u);
            check(shLod0.drawArgs[0] == 384u && shLod0.drawArgs[1] == expectedLeaves,
                  "GPU shadow-pair FORCE_LOD0 leaf count mismatch");
            for (const auto& [iid, mid] : shLod0.pairs) {
                check(iid == 0u && (dag4.clusters[mid].flags & kDagClusterFlagLeaf) != 0u,
                      "GPU shadow-pair FORCE_LOD0 emitted non-leaf or culled instance");
            }
            std::cout << "[CLUSTER_DAG_GPU_SHADOW_PAIRS] platform=" << platformName
                      << " ortho_c2=" << shOut.drawArgs[1]
                      << " force_lod0=" << shLod0.drawArgs[1]
                      << " indirect_verts=" << shOut.drawArgs[0] << " exact=ok\n";
        }

        // 3d. Runtime CPU perspective 4-way BVH (rhi::TraverseDagBvh4Perspective, used by WorldShadowAtlas)
        //     vs offline ContentTools::ExtractDagCutLinear oracle at 256x256 90-deg point/spot shadow page
        {
            const f32 zNearP = 0.1f;
            const f32 projYP = 1.0f; // 90-deg FOV cubemap face
            const f32 errP = 1.0f / 256.0f; // 1.0 px at 256x256 WorldShadowAtlas page
            const f32 pDists[4] = {6.0f, 16.0f, 40.0f, 100.0f};
            const auto idMat = rhimath::MatrixIdentity();
            u32 prevPTris = UINT32_MAX;
            for (f32 dist : pDists) {
                const f32 cam[3] = {0.f, 0.f, dist};
                utl::vector<u32> oracleCut;
                cdag::ExtractDagCutLinear(dag4, cam, projYP, zNearP, errP, oracleCut);
                std::vector<u32> expP(oracleCut.begin(), oracleCut.end());
                std::sort(expP.begin(), expP.end());

                std::vector<u32> cpuPersp;
                const u32 pVisited = TraverseDagBvh4Perspective(
                    rhiNodes.data(), static_cast<u32>(rhiNodes.size()),
                    rhiGroups.data(), static_cast<u32>(rhiGroups.size()),
                    rhiClusterMeta.data(), static_cast<u32>(rhiClusterMeta.size()),
                    instMeta0, idMat, /*max_scale=*/1.0f, cam, projYP, zNearP, errP,
                    scratchStack,
                    [](const f32[3], const f32[3]) { return true; },
                    [&](u32 cid) { cpuPersp.push_back(cid); });
                std::sort(cpuPersp.begin(), cpuPersp.end());
                check(pVisited > 0u && cpuPersp == expP,
                      "rhi::TraverseDagBvh4Perspective differs from offline ExtractDagCutLinear oracle!");
                u32 pTris = 0;
                for (u32 cid : cpuPersp) pTris += dag4.clusters[cid].triangle_count;
                check(pTris <= prevPTris, "WorldShadowAtlas perspective LOD did not coarsen monotonically");
                prevPTris = pTris;
            }
            check(prevPTris < 8064u, "WorldShadowAtlas 256px perspective cut did not simplify at 100m");
            std::cout << "[CLUSTER_DAG_PERSP_ATLAS] platform=" << platformName
                      << " far100m_tris=" << prevPTris << " oracle_match=exact\n";
        }

        // 3e. GPU 5-Bucket Shadow Indirect Draw Scatter (pass_index bit 2 = K_PASS_FLAG_SHADOW_BUCKETS)
        //     Verify all 5 DrawIndirectCommands ({24/48/96/192/384, cnt, 0, off}), bucket membership,
        //     and exact union match against offline ortho oracle with synthetic multi-bucket tri counts!
        {
            auto triBucket = [](u32 t) -> u32 {
                if (t <= 8u)  return 0u;
                if (t <= 16u) return 1u;
                if (t <= 32u) return 2u;
                if (t <= 64u) return 3u;
                return 4u;
            };
            constexpr u32 kBucketVerts[5] = {24u, 48u, 96u, 192u, 384u};
            constexpr u32 kSyntheticTris[5] = {6u, 14u, 28u, 52u, 112u};

            // Copy meshlets2 and assign deterministic triangle counts covering all 5 buckets.
            auto variedMeshlets = meshlets2;
            for (size_t i = 0; i < variedMeshlets.size(); ++i) {
                variedMeshlets[i].triangle_count = kSyntheticTris[i % 5u];
            }

            DagUniforms u5 = u2;
            u5.max_nodes_queue = 512u; // ensures leaf_queue_word_offset (2048) >= 2 * max_clusters
            u5.queue_b_word_offset = u5.max_nodes_queue * 2u;
            u5.leaf_queue_word_offset = u5.max_nodes_queue * 4u;
            u5.pass_index = 1u | 4u; // K_PASS_FLAG_SHADOW_PAIRS | K_PASS_FLAG_SHADOW_BUCKETS

            const auto bOut = runner.runShadowPairs(twoInsts, packed2, variedMeshlets, u5, 6u);
            check(bOut.nodesVisited > 0u, "5-bucket shadow scatter clobbered dag_counters[3] nodesVisited");

            u32 expectedOff = 0u;
            u32 nonEmptyBuckets = 0u;
            std::vector<u32> scatteredIds;
            for (u32 b = 0; b < 5u; ++b) {
                const u32 verts = bOut.drawArgs5[b * 4u + 0u];
                const u32 cnt   = bOut.drawArgs5[b * 4u + 1u];
                const u32 fVert = bOut.drawArgs5[b * 4u + 2u];
                const u32 fInst = bOut.drawArgs5[b * 4u + 3u];
                check(verts == kBucketVerts[b], "5-bucket shadow vertexCount mismatch");
                check(fVert == 0u, "5-bucket shadow firstVertex must be 0");
                check(fInst == expectedOff, "5-bucket shadow firstInstance prefix-sum mismatch");
                if (cnt > 0u) ++nonEmptyBuckets;
                for (u32 k = 0; k < cnt; ++k) {
                    const auto [iid, mid] = bOut.pairs[fInst + k];
                    check(iid == 0u, "5-bucket shadow leaked off-frustum instance");
                    check(triBucket(variedMeshlets[mid].triangle_count) == b,
                          "5-bucket shadow placed cluster in wrong triangle bucket!");
                    scatteredIds.push_back(mid);
                }
                expectedOff += cnt;
            }
            check(nonEmptyBuckets == 5u, "synthetic 5-bucket test did not exercise all 5 buckets");
            check(expectedOff == expScaled.size(), "5-bucket shadow total count differs from oracle");
            std::sort(scatteredIds.begin(), scatteredIds.end());
            check(scatteredIds == expScaled, "5-bucket shadow scattered union differs from oracle");

            std::cout << "[CLUSTER_DAG_GPU_SHADOW_5BUCKETS] platform=" << platformName
                      << " total=" << expectedOff
                      << " buckets=[" << bOut.drawArgs5[1] << "," << bOut.drawArgs5[5]
                      << "," << bOut.drawArgs5[9] << "," << bOut.drawArgs5[13]
                      << "," << bOut.drawArgs5[17] << "] exact=ok\n";
        }

        // 3f. CardCapture mirrored-U ortho ExtractOrthoWorldUnitsPerTexel + monotonic 128->64->32px cut
        {
            const auto cardView = rhimath::CreateLookAtMatrix({0.f, 0.f, -20.f}, {0.f, 0.f, 0.f}, {0.f, 1.f, 0.f});
            const auto orthoNormal   = rhimath::CreateOrthographicMatrix(-12.f,  12.f, -12.f, 12.f, 0.05f, 40.f);
            const auto orthoMirrored = rhimath::CreateOrthographicMatrix( 12.f, -12.f, -12.f, 12.f, 0.05f, 40.f);
            const f32 wNorm = ExtractOrthoWorldUnitsPerTexel(orthoNormal * cardView, 64u);
            const f32 wMirr = ExtractOrthoWorldUnitsPerTexel(orthoMirrored * cardView, 64u);
            check(wNorm > 0.0f && std::abs(wNorm - wMirr) < 1e-5f,
                  "ExtractOrthoWorldUnitsPerTexel must be invariant to CardCapture mirror_u flip");

            const u32 cardRes[3] = {128u, 64u, 32u};
            u32 prevCardTris = UINT32_MAX;
            for (u32 res : cardRes) {
                const f32 wupt = ExtractOrthoWorldUnitsPerTexel(orthoMirrored * cardView, res);
                utl::vector<u32> oracleCut;
                cdag::Traverse4WayBvhOrtho(dag4, wupt, 1.0f, 6144u, oracleCut);
                std::vector<u32> expCard(oracleCut.begin(), oracleCut.end());
                std::sort(expCard.begin(), expCard.end());

                std::vector<u32> cpuCard;
                TraverseDagBvh4Ortho(
                    rhiNodes.data(), static_cast<u32>(rhiNodes.size()),
                    rhiGroups.data(), static_cast<u32>(rhiGroups.size()),
                    rhiClusterMeta.data(), static_cast<u32>(rhiClusterMeta.size()),
                    instMeta0, /*max_scale=*/1.0f, wupt, 1.0f,
                    scratchStack,
                    [](const f32[3], const f32[3]) { return true; },
                    [&](u32 cid) { cpuCard.push_back(cid); });
                std::sort(cpuCard.begin(), cpuCard.end());
                check(cpuCard == expCard, "CardCapture ortho BVH4 cut differs from offline oracle");

                u32 cardTris = 0;
                for (u32 cid : cpuCard) cardTris += dag4.clusters[cid].triangle_count;
                check(cardTris <= prevCardTris, "CardCapture LOD did not coarsen monotonically 128->64->32px");
                prevCardTris = cardTris;
            }
            check(prevCardTris < 8064u, "CardCapture 32px ortho cut did not simplify");
            std::cout << "[CLUSTER_DAG_CARD_CAPTURE_ORTHO] platform=" << platformName
                      << " res32_tris=" << prevCardTris << " mirror_u_wupt=" << wMirr << " exact=ok\n";
        }
    }

    // ---- Test 4: Hierarchical BVH4 + Cluster Conservative MAX-HZB Subtree Pruning ----
    // Verifies binding 10 (MAX-HZB) inside dag_traverse_bvh4 & dag_eval_clusters:
    //   a) Full-screen near occluder (HZB = 0.25): prunes entire BVH4 subtree at root/depth-1
    //      (visible == 0, hzbNodesPruned > 0, nodesVisited drops sharply vs unoccluded).
    //   b) Far occluder (HZB = 0.9999): zero false occlusion (exact match with unoccluded oracle).
    //   c) Half-screen occluder (left x < W/2 -> 0.25, right x >= W/2 -> 1.0) on two spheres
    //      at x=-3 (left, occluded) and x=+3 (right, visible): left sphere pruned at BVH4 level
    //      (0 clusters), right sphere 100% preserved!
    {
        auto makeHzbTex = [&](u32 w, u32 h, auto fillFn) -> ResourceHandle {
            TextureDesc td{};
            td.size = {w, h, 1};
            td.mipLevels = 1;
            td.arraySize = 1;
            td.format = DataFormat::R32_Float;
            td.type = TextureType::Texture2D;
            td.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
            td.memoryUsage = GPUMemoryUsage::Static;
            auto tex = device->CreateTexture(td);
            check(tex != handles::INVALID_RESOURCE, "CreateTexture HZB test");
            std::vector<f32> pixels(size_t(w) * h);
            for (u32 y = 0; y < h; ++y)
                for (u32 x = 0; x < w; ++x)
                    pixels[size_t(y) * w + x] = fillFn(x, y);

            BufferDesc bd{};
            bd.size = pixels.size() * sizeof(f32);
            bd.type = BufferType::Raw;
            bd.memoryUsage = GPUMemoryUsage::Dynamic;
            bd.usage = GPUMemoryUsage::Dynamic;
            bd.bindFlags = u32(BufferUsageFlags::TransferSrc);
            auto stg = device->CreateBuffer(bd);
            check(stg != handles::INVALID_RESOURCE, "CreateBuffer HZB staging");
            check(device->UpdateBufferData(stg, pixels.data(), bd.size), "UpdateBufferData HZB staging");

            auto cmdH = device->CreateCommandBuffer(CommandQueueType::Graphics);
            auto* c = GetCommandBuffer(cmdH);
            check(c && c->Reset() && c->Begin(), "HZB upload cmd begin");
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
            check(c->End() && c->Submit(0) && c->WaitForCompletion(), "HZB upload submit");
            device->DestroyCommandBuffer(cmdH);
            device->DestroyBuffer(stg);
            return tex;
        };

        const f32 fovY = std::numbers::pi_v<f32> / 3.0f;
        const f32 zNear = 0.1f, zFar = 500.0f;
        const auto proj = rhimath::CreatePerspectiveMatrix(fovY, 16.0f / 9.0f, zNear, zFar);
        const f32 projY = std::abs(prism::math::elem(proj, 1, 1));
        const auto view = rhimath::CreateLookAtMatrix({0.f, 0.f, 12.f}, {0.f, 0.f, 0.f}, {0.f, 1.f, 0.f});
        const auto vp = proj * view;

        std::vector<graphics::InstanceData> hInsts(2);
        // Instance 0: left side (x = -3, z = 0)
        hInsts[0].world_matrix = rhimath::CreateTranslationMatrix({-3.f, 0.f, 0.f});
        hInsts[0].inverse_world_matrix = rhimath::CreateTranslationMatrix({3.f, 0.f, 0.f});
        hInsts[0].cluster_count = static_cast<u32>(dag.clusters.size());
        hInsts[0].bounds_center = {-3.f, 0.f, 0.f};
        hInsts[0].bounds_radius = 1.0f;
        // Instance 1: right side (x = +3, z = 0)
        hInsts[1].world_matrix = rhimath::CreateTranslationMatrix({3.f, 0.f, 0.f});
        hInsts[1].inverse_world_matrix = rhimath::CreateTranslationMatrix({-3.f, 0.f, 0.f});
        hInsts[1].cluster_count = static_cast<u32>(dag.clusters.size());
        hInsts[1].bounds_center = {3.f, 0.f, 0.f};
        hInsts[1].bounds_radius = 1.0f;

        std::vector<std::array<u32, 4>> hVis(2, {1u, 0u, 0u, 0u});
        RHIDagInstanceMeta hm{0u, 0u, 0u, 0u, static_cast<u32>(dag.clusters.size()),
                              static_cast<u32>(dag.nodes.size()), dag.max_depth, 1u};
        std::vector<RHIDagInstanceMeta> hMeta = {hm, hm};
        std::vector<u32> hPacked;
        std::vector<RHIMeshlet> hMeshlets;
        u32 nOff = 0, gOff = 0, cOff = 0;
        packDagPayload(dag, hMeta, 0u, hPacked, hMeshlets, nOff, gOff, cOff);

        DagUniforms uh{};
        uh.view_matrix = view;
        uh.projection_matrix = proj;
        uh.view_projection_matrix = vp;
        uh.camera_position = {0.f, 0.f, 12.f, projY};
        uh.near_plane = zNear;
        uh.far_plane = zFar;
        uh.error_threshold = 1.0f / 1080.0f;
        uh.view_forward_sign = -1.f;
        uh.instance_count = 2u;
        uh.max_clusters = 1024u;
        uh.max_nodes_queue = 256u;
        uh.max_leaf_batches = 256u;
        uh.total_meshlet_count = static_cast<u32>(hMeshlets.size());
        uh.pass_index = 0u; // baseline without HZB
        uh.nodes_word_offset = nOff;
        uh.groups_word_offset = gOff;
        uh.clusters_word_offset = cOff;
        uh.queue_b_word_offset = uh.max_nodes_queue * 2u;
        uh.leaf_queue_word_offset = uh.max_nodes_queue * 4u;
        uh.enable_frustum_cull = 1u;
        uh.enable_backface_cull = 0u;

        const auto baseOut = runner.run(hInsts, hVis, hPacked, hMeshlets, uh, 6u);
        std::vector<u32> baseRight;
        for (const auto& [iid, mid] : baseOut.pairs) {
            if (iid == 1u) baseRight.push_back(mid);
        }
        std::sort(baseRight.begin(), baseRight.end());
        check(baseOut.pairs.size() >= 2u && !baseRight.empty(), "HZB baseline must emit both spheres");

        // 4a. Full near occluder (HZB = 0.25 << sphere depth ~0.991)
        uh.pass_index = 8u; // K_PASS_FLAG_HZB_OCCLUSION, dilation=0
        auto texNear = makeHzbTex(4, 4, [](u32, u32) { return 0.25f; });
        const auto nearOut = runner.run(hInsts, hVis, hPacked, hMeshlets, uh, 6u, texNear);
        check(nearOut.pairs.empty(), "near HZB occluder failed to cull occluded spheres");
        check(nearOut.hzbNodesPruned > 0u, "near HZB occluder did not prune BVH4 nodes hierarchically");
        check(nearOut.nodesVisited < baseOut.nodesVisited,
              "near HZB occluder did not reduce BVH4 nodesVisited vs unoccluded");
        // Only the dynamic owner bypasses both subtree and leaf HZB tests.
        hInsts[1].culling_flags = graphics::InstanceData::kSkipHZB;
        const auto dynamicOut = runner.run(hInsts, hVis, hPacked, hMeshlets, uh, 6u, texNear);
        std::vector<u32> dynamicRight;
        for (const auto& [iid, mid] : dynamicOut.pairs) {
            check(iid == 1u, "dynamic owner disabled HZB for static geometry");
            dynamicRight.push_back(mid);
        }
        std::sort(dynamicRight.begin(), dynamicRight.end());
        check(dynamicRight == baseRight, "MAX-HZB culled dynamic DAG clusters");
        // Merged skinning uses the flat fallback even in a scene with a DAG.
        auto flatMeta = hMeta;
        const auto flatBase = static_cast<u32>(dag.clusters.size());
        flatMeta[1] = {kClusterDagInvalidRef, 0u, 0u, flatBase, 1u, 0u, 0u, 0u};
        std::vector<u32> flatPacked;
        std::vector<RHIMeshlet> flatMeshlets;
        auto flatUniforms = uh;
        packDagPayload(dag, flatMeta, 1u, flatPacked, flatMeshlets, flatUniforms.nodes_word_offset,
                       flatUniforms.groups_word_offset, flatUniforms.clusters_word_offset);
        flatUniforms.total_meshlet_count = flatBase + 1u;
        const auto flat = runner.run(hInsts, hVis, flatPacked, flatMeshlets, flatUniforms, 6u, texNear);
        check(flat.pairs.size() == 1 && flat.pairs.front() == std::pair{1u, flatBase},
              "mixed MAX-HZB must keep only the dynamic flat meshlet");
        hInsts[1].culling_flags = 0u;
        check(runner.run(hInsts, hVis, flatPacked, flatMeshlets, flatUniforms, 6u, texNear).pairs.empty(),
              "static flat meshlet escaped MAX-HZB in mixed traversal");
        device->DestroyTexture(texNear);

        // 4b. Far background (HZB = 0.9999 > sphere depth ~0.991)
        auto texFar = makeHzbTex(4, 4, [](u32, u32) { return 0.9999f; });
        const auto farOut = runner.run(hInsts, hVis, hPacked, hMeshlets, uh, 6u, texFar);
        check(farOut.hzbNodesPruned == 0u && farOut.hzbClustersPruned == 0u,
              "far HZB caused false occlusion");
        check(farOut.pairs.size() == baseOut.pairs.size(),
              "far HZB lost visible clusters");
        device->DestroyTexture(texFar);

        // 4c. Half-screen occluder: left half occluded (0.25), right half open (1.0)
        auto texHalf = makeHzbTex(8, 8, [](u32 x, u32) { return (x < 4u) ? 0.25f : 1.0f; });
        const auto halfOut = runner.run(hInsts, hVis, hPacked, hMeshlets, uh, 6u, texHalf);
        std::vector<u32> halfRight;
        u32 halfLeftCount = 0;
        for (const auto& [iid, mid] : halfOut.pairs) {
            if (iid == 0u) ++halfLeftCount;
            else if (iid == 1u) halfRight.push_back(mid);
        }
        std::sort(halfRight.begin(), halfRight.end());
        check(halfLeftCount == 0u && halfOut.hzbNodesPruned > 0u,
              "half-screen HZB failed to prune left occluded sphere");
        check(halfRight == baseRight,
              "half-screen HZB damaged right unoccluded sphere!");

        std::cout << "[CLUSTER_DAG_BVH4_HZB] platform=" << platformName
                  << " base_vis=" << baseOut.pairs.size() << " base_nodes=" << baseOut.nodesVisited
                  << " near_vis=" << nearOut.pairs.size() << " near_nodes=" << nearOut.nodesVisited
                  << " near_pruned=" << nearOut.hzbNodesPruned
                  << " half_left=" << halfLeftCount << " half_right=" << halfRight.size()
                  << " exact=ok\n";

        // 4d / Test 5: 2-Pass HZB. Pass 1 records a full near occluder; Pass 2
        // retests against an open far HZB and must restore the unoccluded cut.
        auto texPass1 = makeHzbTex(4, 4, [](u32, u32) { return 0.25f; });
        auto texPass2 = makeHzbTex(4, 4, [](u32, u32) { return 0.9999f; });
        const auto twoPassOut = runner.runTwoPassHzb(hInsts, hVis, hPacked, hMeshlets, uh, 6u, texPass1, texPass2);
        auto baseline = baseOut.pairs;
        std::sort(baseline.begin(), baseline.end());
        check(twoPassOut.first.empty() && twoPassOut.restored == baseline,
              "2-pass HZB failed to restore clusters disoccluded in Pass 2");

        // The right sphere was already drawn. The second indirect list must
        // contain exactly the newly exposed left sphere, without duplicates.
        const auto mixed = runner.runTwoPassHzb(hInsts, hVis, hPacked, hMeshlets, uh, 6u, texHalf, texPass2);
        auto expectedFirst = halfOut.pairs;
        std::sort(expectedFirst.begin(), expectedFirst.end());
        check(mixed.first == expectedFirst && !mixed.first.empty() && !mixed.restored.empty(),
              "mixed HZB must issue work in both passes");
        auto combined = mixed.first;
        combined.insert(combined.end(), mixed.restored.begin(), mixed.restored.end());
        std::sort(combined.begin(), combined.end());
        check(std::adjacent_find(combined.begin(), combined.end()) == combined.end(),
              "retest duplicates a cluster already drawn");
        check(combined == baseline, "retest union differs from the unoccluded cut");
        device->DestroyTexture(texHalf);
        device->DestroyTexture(texPass1);
        device->DestroyTexture(texPass2);

        auto texStay = makeHzbTex(4, 4, [](u32, u32) { return 0.25f; });
        const auto stayOut = runner.runTwoPassHzb(hInsts, hVis, hPacked, hMeshlets, uh, 6u, texStay, texStay);
        check(stayOut.first.empty() && stayOut.restored.empty(), "2-pass HZB re-drew clusters that stayed occluded");
        device->DestroyTexture(texStay);

        std::cout << "[CLUSTER_DAG_TWO_PASS_HZB] platform=" << platformName
                  << " restored=" << twoPassOut.restored.size()
                  << " stayed=" << stayOut.restored.size()
                  << " mixed_first=" << mixed.first.size()
                  << " mixed_restored=" << mixed.restored.size()
                  << " exact=ok\n";
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "usage: TestClusterDagGpu <vulkan|metal>");
        const std::string backend = argv[1];
        if (backend == "vulkan") runSuite(RHIPlatform::Vulkan);
        else if (backend == "metal") runSuite(RHIPlatform::Metal);
        else throw std::runtime_error("unknown backend");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[CLUSTER_DAG_GPU] FAIL: " << e.what() << "\n";
        return 1;
    }
}
