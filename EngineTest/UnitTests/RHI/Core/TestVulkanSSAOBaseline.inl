// Opt-in P0 observation of the existing single-pass Vulkan Lumen SSAO graph.
// No production hooks. Each submission retires before reading or reusing it.
#include "SSAOBaselineSignal.h"
#include "Engine/Common/CoreLogStream.h"
#include "third_party/VulkanMemoryAllocator/include/vk_mem_alloc.h"
#include <chrono>
#include <sstream>

namespace ssao_baseline {
using Clock = std::chrono::steady_clock;
static u64 Elapsed(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

static TestResult TestSignal() {
    utl::vector<u16> values;
    values.resize(64*64);
    for (auto& h : values) h = 0x3c00;
    Signal result;
    TEST_ASSERT(Measure(values.data(), 64, false, result), "flat control");
    TEST_ASSERT(!Measure(values.data(), 64, true, result), "all-white is not occlusion");
    for (u32 y=24; y<40; ++y)
        for (u32 x=24; x<40; ++x) values[y*64+x] = 0x3800;
    TEST_ASSERT(Measure(values.data(), 64, true, result) && result.center == 0.5, "R16F cavity");
    TEST_ASSERT(FilterCenter(values.data(), 128) == 0.5, "flat kernel CPU reference");
    for (u16 bad : {0x0000, 0x2e00, 0x3c01, 0x7c00, 0x7e00, 0xbc00}) {
        values[32*64+32] = bad;
        TEST_ASSERT(!Measure(values.data(), 64, true, result), "invalid R16F or AO floor");
    }
    values[32*64+32] = 0x3800;
    values[0] = 0x3800;
    TEST_ASSERT(!Measure(values.data(), 64, true, result), "sky control");
    return TestResult::Passed;
}

struct Device final : VulkanDevice {
    using VulkanDevice::VulkanDevice;
    using VulkanDevice::UpdateBufferData;
    using VulkanDevice::GetDeviceInfo;
    u32 textures{}, buffers{};
    bool observe{};
    bool failNextTexture{};
    struct Binding {
        DescriptorSetHandle set{handles::INVALID_DESCRIPTOR_SET};
        ResourceHandle src{handles::INVALID_RESOURCE}, dst{handles::INVALID_RESOURCE};
        bool valid{};
    } binding[2];

    ResourceHandle CreateTexture(const TextureDesc& d) override {
        ++textures;
        if (failNextTexture) {
            failNextTexture = false;
            return handles::INVALID_RESOURCE;
        }
        return VulkanDevice::CreateTexture(d);
    }
    ResourceHandle CreateBuffer(const BufferDesc& d) override {
        ++buffers;
        return VulkanDevice::CreateBuffer(d);
    }
    void UpdateDescriptorSets(u32 n, const WriteDescriptorSet* writes) override {
        VulkanDevice::UpdateDescriptorSets(n, writes);
        if (!observe || (n != 5 && n != 6)) return;
        auto& b = binding[n-5];
        const auto& out = writes[n-3]; // trace storage binding 2, filter storage binding 3
        b.set = out.dstSet;
        b.valid = out.dstBinding == n-3 && out.descriptorType == DescriptorType::StorageImage &&
                  out.imageInfo && GetDescriptorSet(b.set) && GetDescriptorSet(b.set)->GetNativeSet();
        if (b.valid) b.dst = out.imageInfo->imageView;
        if (n == 6) {
            const auto& input = writes[0];
            b.valid = b.valid && input.dstSet == b.set && input.dstBinding == 0 &&
                      input.descriptorType == DescriptorType::SampledImage && input.imageInfo;
            if (b.valid) b.src = input.imageInfo->imageView;
        }
    }
};

struct Command final : VulkanCommandBuffer {
    explicit Command(Device& d) : VulkanCommandBuffer(d, CommandQueueType::Graphics), dev(d) {}
    Device& dev;
    VkQueryPool pool{};
    DescriptorSetHandle bound{handles::INVALID_DESCRIPTOR_SET};
    u32 side{}, dispatched{}, readTransitions{};
    bool valid{true};
    bool exerciseSameLayoutWrite{};
    void BindDescriptorSets(PipelineBindPoint point, PipelineLayoutHandle layout, u32 first,
                            u32 count, const DescriptorSetHandle* sets, u32 dynamic, const u32* offsets) override {
        VulkanCommandBuffer::BindDescriptorSets(point, layout, first, count, sets, dynamic, offsets);
        bound = point == PipelineBindPoint::Compute && !first && count == 1 && sets
            ? sets[0] : handles::INVALID_DESCRIPTOR_SET;
    }
    void InsertBarrier(const ResourceBarrier* barriers, u32 count) override {
        VulkanCommandBuffer::InsertBarrier(barriers, count);
        if (!dev.observe || dispatched == 0 || dispatched > 2) return;
        for (u32 i = 0; i < count; ++i) {
            const auto& b = barriers[i];
            if (b.resource == dev.binding[dispatched-1].dst && b.beforeState == ResourceState::UnorderedAccess &&
                b.afterState == ResourceState::ShaderResource) ++readTransitions;
        }
    }
    void Dispatch(u32 x, u32 y, u32 z) override {
        const u32 i = dispatched++;
        const auto groups = ((i ? side : side / 2) + 7) / 8;
        valid = valid && i < 2 && bound == dev.binding[i].set && dev.binding[i].valid &&
                x == groups && y == groups && z == 1 && readTransitions == i;
        if (i < 2 && pool) vkCmdWriteTimestamp(GetNativeCmdBuffer(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 2*i);
        VulkanCommandBuffer::Dispatch(x, y, z);
        if (i == 0 && exerciseSameLayoutWrite) {
            ResourceBarrier writeAfterWrite{};
            writeAfterWrite.resource = dev.binding[0].dst;
            writeAfterWrite.beforeState = writeAfterWrite.afterState = ResourceState::UnorderedAccess;
            writeAfterWrite.subresource = RHI_ALL_SUBRESOURCES;
            writeAfterWrite.queueFamily = 0xFFFFFFFF;
            InsertBarrier(&writeAfterWrite, 1);
            VulkanCommandBuffer::Dispatch(x, y, z);
        }
        if (i < 2 && pool) vkCmdWriteTimestamp(GetNativeCmdBuffer(), VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, pool, 2*i+1);
        valid = valid && GetStats().computeDispatchCount == dispatched + (exerciseSameLayoutWrite ? 1u : 0u);
    }
};

struct Allocation {
    u64 block{}, image{}, offset{}, size{}, blockBytes{}, alignment{};
    u32 type{};
    bool Read(Device& dev, ResourceHandle handle, u32 side) {
        auto* tex = dev.GetTexture(handle);
        if (!tex || !tex->GetAllocation() || !tex->GetNativeImage()) return false;
        const auto& d = tex->GetTextureDesc();
        if (d.size.x != side || d.size.y != side || d.format != DataFormat::R16_Float) return false;
        VmaAllocationInfo2 v{};
        vmaGetAllocationInfo2(dev.GetVmaAllocator(), tex->GetAllocation(), &v);
        VkMemoryRequirements req{};
        vkGetImageMemoryRequirements(dev.GetNativeDevice(), tex->GetNativeImage(), &req);
        block = (u64)(uintptr_t)v.allocationInfo.deviceMemory;
        image = (u64)(uintptr_t)tex->GetNativeImage();
        type = v.allocationInfo.memoryType;
        offset = v.allocationInfo.offset;
        size = v.allocationInfo.size;
        blockBytes = v.blockSize;
        alignment = req.alignment;
        return block && alignment && offset % alignment == 0 && size >= req.size &&
               size >= 2ull * side * side && offset <= blockBytes && size <= blockBytes - offset;
    }
    void Print(std::ostream& out, ResourceHandle handle, u32 side) const {
        out << "{\"handle\":\"" << handle << "\",\"image\":\"" << image << "\",\"block\":\"" << block
            << "\",\"offset\":" << offset << ",\"allocation_bytes\":" << size << ",\"block_bytes\":" << blockBytes
            << ",\"alignment\":" << alignment << ",\"memory_type\":" << type
            << ",\"side\":" << side << ",\"format\":\"R16F\",\"logical_bytes\":" << 2ull*side*side << "}";
    }
};

struct Snapshot {
    u64 allocations{}, bytes{}, blockBytes{};
    explicit Snapshot(Device& dev) {
        VmaBudget heaps[VK_MAX_MEMORY_HEAPS]{};
        vmaGetHeapBudgets(dev.GetVmaAllocator(), heaps);
        for (const auto& h : heaps) {
            allocations += h.statistics.allocationCount;
            bytes += h.statistics.allocationBytes;
            blockBytes += h.statistics.blockBytes;
        }
    }
    bool operator==(const Snapshot&) const = default;
};

static u32 TimestampBits(Device& dev) {
    u32 count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(dev.GetNativePhysicalDevice(), &count, nullptr);
    utl::vector<VkQueueFamilyProperties> families;
    families.resize(count);
    vkGetPhysicalDeviceQueueFamilyProperties(dev.GetNativePhysicalDevice(), &count, families.data());
    return dev.GetGraphicsQueueFamily() < count ? families[dev.GetGraphicsQueueFamily()].timestampValidBits : 0;
}

static void ReadTime(std::ostream& out, Command& cmd, u32 bits, u64 bound) {
    struct Tick { u64 value, available; } q[4]{};
    const auto rc = cmd.pool ? vkGetQueryPoolResults(cmd.dev.GetNativeDevice(), cmd.pool, 0, 4, sizeof(q), q,
        sizeof(Tick), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) : VK_NOT_READY;
    const auto period = cmd.dev.GetTimestampPeriod();
    out << ",\"timestamp_bits\":" << bits << ",\"period_ns\":" << period
        << ",\"gpu_source\":\"bottom_of_pipe\"";
    for (u32 i = 0; i < 4; i += 2) {
        const auto time = pass_timestamp::Evaluate(rc, q[i].available, q[i+1].available, q[i].value,
                                                    q[i+1].value, bits, period, bound);
        out << (i ? ",\"filter_gpu\":" : ",\"trace_gpu\":")
            << "{\"start\":\"" << q[i].value << "\",\"end\":\"" << q[i+1].value
            << "\",\"available\":" << int(q[i].available && q[i+1].available)
            << ",\"vk_result\":" << int(rc) << ",\"ms\":";
        if (time.accepted && time.nanoseconds > 0)
            out << double(time.nanoseconds * 1e-6L) << ",\"status\":\"ok\"}";
        else
            out << "null,\"status\":\"" << (!cmd.pool ? "unsupported" : "invalid_sample")
                << "\",\"reason\":\"" << (!cmd.pool ? "query_unavailable" : time.accepted ? "zero_ticks" : time.reason)
                << "\"}";
    }
}

static BufferTextureCopyRegion Region(u32 side, u64 offset = 0) {
    BufferTextureCopyRegion r{};
    r.bufferOffset = offset;
    r.imageSubresource = {0, 0, 1};
    r.imageExtent = {side, side, 1};
    return r;
}

struct Inputs {
    ResourceHandle normal{}, depth{}, upload{}, readback{};
    bool Create(Device& dev, u32 side) {
        TextureDesc t{};
        t.size = {side, side, 1};
        t.type = TextureType::Texture2D;
        t.memoryUsage = GPUMemoryUsage::Static;
        t.format = DataFormat::RGBA16_Float;
        t.usage = TextureUsage::ShaderResource | TextureUsage::CopyDest;
        normal = dev.CreateTexture(t);
        t.format = DataFormat::D32_Float;
        t.usage = t.usage | TextureUsage::DepthStencil;
        depth = dev.CreateTexture(t);
        BufferDesc b{};
        b.type = BufferType::Raw;
        b.memoryUsage = GPUMemoryUsage::Dynamic;
        b.size = 12ull * side * side;
        upload = dev.CreateBuffer(b);
        b.memoryUsage = GPUMemoryUsage::Readback;
        b.size = (side * side + side * side / 4) * sizeof(u16);
        readback = dev.CreateBuffer(b);
        return normal != handles::INVALID_RESOURCE && depth != handles::INVALID_RESOURCE &&
               upload != handles::INVALID_RESOURCE && readback != handles::INVALID_RESOURCE;
    }
    void Release(Device& dev) {
        dev.DestroyTexture(normal);
        dev.DestroyTexture(depth);
        dev.DestroyBuffer(upload);
        dev.DestroyBuffer(readback);
    }
    bool Fill(Command& cmd, u32 side, bool cavity) const {
        // Fixed tilted normal encoded as (0.875,0.5,0.75,1). Only depth changes
        // between controls. A +Z front-facing normal saturates this plane to white.
        utl::vector<u16> normals;
        utl::vector<float> depths;
        const auto n = side*side;
        normals.resize(4*n);
        depths.resize(n);
        for (u32 i = 0; i < n; ++i) {
            normals[4*i+0] = 0x3b00;
            normals[4*i+1] = 0x3800;
            normals[4*i+2] = 0x3a00;
            normals[4*i+3] = 0x3c00;
            const u32 x=i%side, y=i/side;
            const u32 lo=side/2-side/32, hi=side/2+side/32;
            const bool pit = cavity && x>lo && x<hi && y>lo && y<hi;
            depths[i] = y < side/8 ? 1.0f : pit ? 0.970f : 0.967f;
        }
        if (!cmd.dev.UpdateBufferData(upload, normals.data(), 8ull*n, 0) ||
            !cmd.dev.UpdateBufferData(upload, depths.data(), 4ull*n, 8ull*n)) return false;
        cmd.MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer, AccessFlag::HostWrite, AccessFlag::TransferRead);
        const auto a = Region(side), b = Region(side, 8ull*n);
        cmd.CopyBufferToTexture(upload, normal, &a, 1);
        cmd.CopyBufferToTexture(upload, depth, &b, 1);
        ResourceBarrier barriers[2]{};
        barriers[0].resource = normal;
        barriers[1].resource = depth;
        for (auto& barrier : barriers) {
            barrier.beforeState = ResourceState::CopyDest;
            barrier.afterState = ResourceState::ShaderResource;
        }
        cmd.InsertBarrier(barriers, 2);
        return true;
    }
};

static bool Outputs(RenderGraph& graph, ResourceHandle& trace, ResourceHandle& filter) {
    // This A path declares two external writes in ONE pass. The descriptor
    // read of trace in the second dispatch is not yet a graph input edge.
    if (graph.GetPasses().size() != 1 || graph.GetResources().size() != 4 || graph.GetPoolSize()) return false;
    const auto* pass = graph.GetPasses()[0];
    if (pass->GetName() != "LumenSSAO" || pass->GetInputs().size() != 2 || pass->GetOutputs().size() != 2)
        return false;
    for (const auto& write : pass->GetOutputs()) {
        const auto* r = write.resource;
        if (!r || !HasFlag(r->GetFlags(), RGResourceFlags::Imported) ||
            r->GetFirstPass() != pass || r->GetLastPass() != pass ||
            write.state != ResourceState::UnorderedAccess) return false;
        if (r->GetName() == "LumenSSAO_Trace") trace = r->GetPhysicalHandle();
        if (r->GetName() == "LumenSSAO_Filter") filter = r->GetPhysicalHandle();
    }
    return trace != handles::INVALID_RESOURCE && filter != handles::INVALID_RESOURCE && trace != filter;
}

static bool CandidateOutputs(RenderGraph& graph, ResourceHandle& trace, ResourceHandle& filter) {
    const auto& passes = graph.GetPasses();
    if (passes.size() != 2 || graph.GetResources().size() != 4 || graph.GetPoolSize() != 1) return false;
    const auto* producer = passes[0];
    const auto* consumer = passes[1];
    if (producer->GetName() != "LumenSSAO_Trace" || consumer->GetName() != "LumenSSAO_Filter" ||
        producer->GetInputs().size() != 2 || producer->GetOutputs().size() != 1 ||
        consumer->GetInputs().size() != 3 || consumer->GetOutputs().size() != 1) return false;
    const auto& written = producer->GetOutputs()[0];
    const auto& sampled = consumer->GetInputs()[2];
    const auto& output = consumer->GetOutputs()[0];
    const auto* scratch = written.resource;
    if (!HasFlag(scratch->GetFlags(), RGResourceFlags::Transient) ||
        HasFlag(scratch->GetFlags(), RGResourceFlags::Imported) ||
        !HasFlag(output.resource->GetFlags(), RGResourceFlags::Imported) ||
        scratch->GetFirstPass() != producer || scratch->GetLastPass() != consumer ||
        written.state != ResourceState::UnorderedAccess || sampled.resource != scratch ||
        sampled.state != ResourceState::ShaderResource || output.state != ResourceState::UnorderedAccess)
        return false;
    trace = scratch->GetPhysicalHandle();
    filter = output.resource->GetPhysicalHandle();
    return trace != handles::INVALID_RESOURCE && filter != handles::INVALID_RESOURCE && trace != filter;
}

static TestResult RunExtent(Device& dev, u32 side, u32 generation, u64& firstTrace, u64& firstFilter, bool candidate) {
    Inputs in;
    TEST_ASSERT(in.Create(dev, side), "test inputs");
    Command cmd(dev);
    TEST_ASSERT(cmd.Initialize(), "dedicated graphics command");
    cmd.side = side;
    const u32 bits = TimestampBits(dev);
    std::unique_ptr<VulkanQueryPool> query;
    if (bits && bits <= 64) {
        query = std::make_unique<VulkanQueryPool>(dev.GetNativeDevice(), QueryType::Timestamp, 4);
        cmd.pool = query->GetNativePool();
    }
    RenderGraph graph(dev);
    TEST_ASSERT(!graph.AreTimestampsEnabled(), "use PRIMAL_RG_TIMESTAMPS=0 for isolated dispatch queries");
    LumenSSAOPass pass;
    SSAOCameraData camera{};
    camera.prev_view_matrix = camera.view_matrix = make_identity_m4x4();
    camera.prev_proj_matrix = camera.proj_matrix = make_perspective(1.0472f, 1.0f, 0.1f, 1000.0f);
    camera.delta_time = 0.016f;
    const u32 traceN = side * side / 4, filterN = side * side;
    const u64 bytes = (traceN + filterN) * sizeof(u16);
    utl::vector<u16> reference;
    reference.resize(traceN + filterN);
    DescriptorSetHandle traceSets[3]{}, filterSets[3]{};
    ResourceHandle trace = handles::INVALID_RESOURCE, filter = handles::INVALID_RESOURCE;
    const char* cases[] = {"cold_off", "flat", "cavity", "cavity", "cavity", "hot_off", "restored"};
    for (u32 i = 0; i < 7; ++i) {
        const bool active = i != 0 && i != 5;
        const bool cavity = active && i >= 2;
        const u32 slot = i >= 2 && i <= 4 ? i-2 : 0;
        u32 initTextures = 0, initBuffers = 0;
        if (i == 1) {
            const auto t = dev.textures, b = dev.buffers;
            TEST_ASSERT(pass.Initialize(&dev, side, side) && pass.IsInitialized(), "initialize SSAO");
            initTextures = dev.textures-t;
            initBuffers = dev.buffers-b;
            TEST_ASSERT(initTextures == (candidate ? 1u : 2u) && initBuffers == 9,
                        "candidate initialization omits persistent Trace");
        }
        graph.Clear();
        const auto t = dev.textures, b = dev.buffers;
        const Snapshot before(dev);
        const auto normal = graph.ImportResource("GBufferNormal_SSAO", in.normal, ResourceState::ShaderResource);
        const auto depth = graph.ImportResource("GBufferDepth_SSAO", in.depth, ResourceState::ShaderResource);
        LumenSSAOOutput result{};
        // Mirrors the pass-level NeedsScreenSpaceAO gate. This is not a
        // production pipeline toggle and doesn't retire previously owned outputs.
        if (active) result = pass.AddPass(graph, normal, depth, camera, slot);
        const auto compileStart = Clock::now();
        graph.Compile();
        const auto compileNs = Elapsed(compileStart);
        TEST_ASSERT(cmd.Reset() && cmd.Begin(), "begin baseline");
        cmd.dispatched = cmd.readTransitions = 0;
        cmd.valid = true;
        dev.binding[0] = dev.binding[1] = {};
        ResourceHandle tr = handles::INVALID_RESOURCE, fl = handles::INVALID_RESOURCE;
        if (active) {
            TEST_ASSERT(candidate ? CandidateOutputs(graph, tr, fl) : Outputs(graph, tr, fl),
                        "trace producer and filter consumer topology");
            TEST_ASSERT(fl == pass.GetFilterTexture() && graph.GetResource(result.ssao_output) &&
                        graph.GetResource(result.ssao_output)->GetPhysicalHandle() == fl, "filter export");
            if (i == 1) { trace = tr; filter = fl; }
            TEST_ASSERT(trace == tr && filter == fl, "retained SSAO handles");
            TEST_ASSERT(in.Fill(cmd, side, cavity), "upload deterministic GBuffer");
            if (cmd.pool) vkCmdResetQueryPool(cmd.GetNativeCmdBuffer(), cmd.pool, 0, 4);
        }
        dev.observe = true;
        const auto executeStart = Clock::now();
        TEST_ASSERT(graph.ExecuteChecked(&cmd), "record valid SSAO graph");
        const auto executeNs = Elapsed(executeStart);
        dev.observe = false;
        TEST_ASSERT(cmd.valid && cmd.dispatched == (active ? 2u : 0u) && cmd.readTransitions == cmd.dispatched,
                    "actual dispatches with matching descriptor sets, dimensions and transitions");
        std::ostringstream row;
        row << "{\"case\":\"" << cases[i] << "\",\"side\":" << side << ",\"slot\":" << slot
            << ",\"generation\":" << generation << ",\"init_textures\":" << initTextures
            << ",\"init_buffers\":" << initBuffers << ",\"compile_ns\":" << compileNs << ",\"encode_ns\":" << executeNs
            << ",\"passes\":" << graph.GetPasses().size() << ",\"pool_objects\":" << graph.GetPoolSize()
            << ",\"dispatches\":" << cmd.dispatched;
        if (active) {
            TEST_ASSERT(dev.binding[0].dst == trace && dev.binding[1].src == trace && dev.binding[1].dst == filter,
                        "trace storage write, filter sample and storage write");
            if (i >= 2 && i <= 4) {
                traceSets[slot] = dev.binding[0].set;
                filterSets[slot] = dev.binding[1].set;
                for (u32 j = 0; j < slot; ++j)
                    TEST_ASSERT(traceSets[j] != traceSets[slot] && filterSets[j] != filterSets[slot], "distinct frame sets");
            }
            if (i == 6)
                TEST_ASSERT(traceSets[slot] == dev.binding[0].set && filterSets[slot] == dev.binding[1].set,
                            "descriptor slot restored");
            cmd.MemoryBarrier(PipelineStage::ComputeShader, PipelineStage::Transfer,
                              AccessFlag::ShaderWrite, AccessFlag::TransferRead);
            const auto a = Region(side/2), f = Region(side, traceN*sizeof(u16));
            cmd.CopyTextureToBuffer(trace, in.readback, &a, 1);
            cmd.CopyTextureToBuffer(filter, in.readback, &f, 1);
            cmd.MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host,
                              AccessFlag::TransferWrite, AccessFlag::HostRead);
        }
        TEST_ASSERT(cmd.End(), "end command");
        const auto start = Clock::now();
        TEST_ASSERT(cmd.Submit(0) && cmd.WaitForCompletion(), "retire before map and reuse");
        if (candidate) graph.CompleteTrackedResourcesAfterWait(true);
        const auto bound = Elapsed(start);
        const Snapshot after(dev);
        row << ",\"submit_through_fence_ns\":" << bound << ",\"texture_creates\":" << (dev.textures-t)
            << ",\"buffer_creates\":" << (dev.buffers-b) << ",\"vma_allocations\":" << after.allocations
            << ",\"vma_bytes\":" << after.bytes << ",\"vma_block_bytes\":" << after.blockBytes;
        if (!active) {
            TEST_ASSERT(graph.GetPasses().empty() && graph.GetResources().size() == 2 &&
                        graph.GetPoolSize() == (candidate && i ? 1u : 0u) &&
                        t == dev.textures && b == dev.buffers && before == after, "off creates no new resources");
            TEST_ASSERT(i ? pass.IsInitialized() && pass.GetFilterTexture() == filter : !pass.IsInitialized(),
                        "cold versus retained off");
            row << ",\"retained\":" << (i ? "true" : "false");
        } else {
            ReadTime(row, cmd, bits, bound);
            const auto* pixels = static_cast<const u16*>(dev.MapBuffer(in.readback, 0, bytes));
            TEST_ASSERT(pixels, "map exact half-float payload");
            Signal a{}, f{};
            const bool valid = Measure(pixels, side/2, cavity, a) &&
                Measure(pixels+traceN, side, cavity, f) &&
                std::abs(FilterCenter(pixels, side) - Value(pixels[traceN+(side/2)*side+side/2])) <= 0.002;
            if (const char* prefix = std::getenv("PRIMAL_P3_SSAO_DUMP"); prefix && *prefix) {
                const std::string path = std::string(prefix) + "-" + std::to_string(generation)
                    + "-" + std::to_string(i) + ".r16f";
                std::ofstream dump(path, std::ios::binary);
                dump.write(reinterpret_cast<const char*>(pixels), bytes);
                TEST_ASSERT(dump, "write complete Trace and Filter payloads");
            }
            if (i == 2) std::memcpy(reference.data(), pixels, bytes);
            const bool same = !cavity || i == 2 || std::memcmp(reference.data(), pixels, bytes) == 0;
            dev.UnmapBuffer(in.readback);
            TEST_ASSERT(valid && same, "sky, AO, filter reconstruction and repeated R16F payloads");
            if (i == 2) {
                if (!generation) { firstTrace = a.hash; firstFilter = f.hash; }
                if (generation == 2)
                    TEST_ASSERT(firstTrace == a.hash && firstFilter == f.hash, "payloads after extent restore");
                if (const char* prefix = std::getenv("PRIMAL_P0_SSAO_DUMP"); prefix && *prefix && generation < 2) {
                    const std::string base = std::string(prefix)+"-"+std::to_string(side);
                    std::ofstream traceFile(base+"-trace.r16f", std::ios::binary);
                    std::ofstream filterFile(base+"-filter.r16f", std::ios::binary);
                    traceFile.write(reinterpret_cast<const char*>(reference.data()), traceN*sizeof(u16));
                    filterFile.write(reinterpret_cast<const char*>(reference.data()+traceN), filterN*sizeof(u16));
                    traceFile.close();
                    filterFile.close();
                    TEST_ASSERT(traceFile && filterFile, "write exact R16F evidence");
                }
            }
            row << ",\"rg_imported_writes\":" << (candidate ? 1u : 2u)
                << ",\"rg_first_last\":\"" << (candidate ? "LumenSSAO_Trace/LumenSSAO_Filter" : "LumenSSAO")
                << "\",\"trace_sampled_by_filter\":true"
                << ",\"trace_hash\":\"" << a.hash << "\",\"filter_hash\":\"" << f.hash
                << "\",\"trace_center\":" << a.center << ",\"filter_center\":" << f.center
                << ",\"trace_darker\":" << a.darker << ",\"filter_darker\":" << f.darker
                << ",\"trace_set\":\"" << dev.binding[0].set << "\",\"filter_set\":\"" << dev.binding[1].set << "\"";
        }
        if (i) {
            Allocation a, f;
            TEST_ASSERT(a.Read(dev, trace, side/2) && f.Read(dev, filter, side) && a.image != f.image &&
                        (a.block != f.block || a.offset+a.size <= f.offset || f.offset+f.size <= a.offset),
                        "valid, distinct physical ranges");
            row << ",\"trace\":";
            a.Print(row, trace, side/2);
            row << ",\"filter\":";
            f.Print(row, filter, side);
            row << ",\"unique_backing_bytes\":" << a.blockBytes+(a.block == f.block ? 0 : f.blockBytes);
        }
        PRIMAL_LOG_STREAM(Info, "Render") << (candidate ? "[P3SSAOFixtureV1] " : "[P0SSAO] ") << row.str() << "}" << std::endl;
    }
    pass.Shutdown();
    in.Release(dev);
    return TestResult::Passed;
}

static TestResult RunCandidatePressure(Device& dev) {
    RenderGraph graph(dev);
    LumenSSAOPass pass;
    TEST_ASSERT(pass.Initialize(&dev, 256, 256), "initialize pressure SSAO");
    const auto oldFilter = pass.GetFilterTexture();
    Inputs inputs[3];
    std::unique_ptr<Command> commands[3];
    ResourceHandle scratch[3]{};
    SSAOCameraData camera{};
    camera.prev_view_matrix = camera.view_matrix = make_identity_m4x4();
    camera.prev_proj_matrix = camera.proj_matrix = make_perspective(1.0472f, 1.f, 0.1f, 1000.f);

    for (u32 slot = 0; slot < 3; ++slot) {
        graph.Clear();
        const auto side = slot < 2 ? 256u : 254u;
        if (slot == 2) {
            TEST_ASSERT(graph.GetTrackedPendingSubmissions() == 2, "two submitted slots without a wait");
            TEST_ASSERT(pass.Resize(graph, side, side) && pass.GetFilterTexture() != oldFilter,
                        "resize without draining either graphics slot");
        }
        TEST_ASSERT(inputs[slot].Create(dev, side), "independent G-buffer per slot");
        auto& cmd = commands[slot] = std::make_unique<Command>(dev);
        TEST_ASSERT(cmd->Initialize() && cmd->Begin(), "begin slot command");
        cmd->side = side;
        cmd->exerciseSameLayoutWrite = slot == 0;
        TEST_ASSERT(inputs[slot].Fill(*cmd, side, true), "fill slot inputs");
        const auto normal = graph.ImportResource("normal", inputs[slot].normal, ResourceState::ShaderResource);
        const auto depth = graph.ImportResource("depth", inputs[slot].depth, ResourceState::ShaderResource);
        TEST_ASSERT(pass.AddPass(graph, normal, depth, camera, slot).ssao_output.IsValid(), "slot graph");
        graph.Compile();
        TEST_ASSERT(graph.GetPasses().size() == 2, "split passes reach active graph");
        scratch[slot] = graph.GetPasses()[0]->GetOutputs()[0].resource->GetPhysicalHandle();
        for (u32 previous = 0; previous < slot; ++previous)
            TEST_ASSERT(scratch[slot] != scratch[previous], "unconfirmed slots hold distinct scratch objects");
        dev.binding[0] = dev.binding[1] = {};
        dev.observe = true;
        graph.SetTrackedRecordingSlot(slot);
        const bool encoded = graph.ExecuteChecked(cmd.get());
        dev.observe = false;
        TEST_ASSERT(encoded && cmd->valid && cmd->dispatched == 2, "slot has exact Trace and Filter bindings");
        TEST_ASSERT(cmd->End() && cmd->Submit(0), "submit slot without waiting");
        TEST_ASSERT(graph.SubmitTrackedResources(slot), "correct submitted slot receipt");
        pass.ResolveRecording(true);
    }
    TEST_ASSERT(graph.GetTrackedPendingSubmissions() == 3 && dev.GetTexture(oldFilter),
                "all three slots submitted, prior output retained");

    TEST_ASSERT(commands[0]->WaitForCompletion(), "wait on first slot only");
    dev.FrameSlotCompletions().Publish(0);
    graph.PollTrackedResources(0);
    graph.Clear();
    TEST_ASSERT(graph.GetTrackedPendingSubmissions() == 2 && dev.GetTexture(oldFilter),
                "slot zero cannot retire output still referenced by slot one");
    TEST_ASSERT(commands[2]->WaitForCompletion(), "later graphics fence covers earlier commands");
    dev.FrameSlotCompletions().Publish(2);
    graph.PollTrackedResources(2);
    graph.Clear();
    TEST_ASSERT(!graph.GetTrackedPendingSubmissions(), "all slot receipts confirmed");
    TEST_ASSERT(pass.Resize(graph, 250, 250), "fresh scratch size for fault injection");
    const auto normal = graph.ImportResource("normal", inputs[2].normal, ResourceState::ShaderResource);
    const auto depth = graph.ImportResource("depth", inputs[2].depth, ResourceState::ShaderResource);
    pass.AddPass(graph, normal, depth, camera, 0);
    dev.failNextTexture = true;
    graph.Compile();
    Command fault(dev);
    TEST_ASSERT(fault.Initialize() && fault.Begin(), "begin unsubmitted fault recording");
    TEST_ASSERT(!graph.ExecuteChecked(&fault) && fault.dispatched == 0 && fault.End(),
                "allocation failure prevents either dispatch");
    graph.CancelTrackedResources();
    pass.ResolveRecording(false);
    graph.Clear();
    const auto nextNormal = graph.ImportResource("normal", inputs[2].normal, ResourceState::ShaderResource);
    const auto nextDepth = graph.ImportResource("depth", inputs[2].depth, ResourceState::ShaderResource);
    pass.AddPass(graph, nextNormal, nextDepth, camera, 0);
    graph.Compile();
    TEST_ASSERT(graph.GetPasses().size() == 1 && graph.GetPasses()[0]->GetName() == "LumenSSAO",
                "next recording selects the single legacy pass");
    Command fallback(dev);
    TEST_ASSERT(fallback.Initialize() && fallback.Begin(), "begin fallback command");
    fallback.side = 250;
    dev.binding[0] = dev.binding[1] = {};
    dev.observe = true;
    const bool recovered = graph.ExecuteChecked(&fallback);
    dev.observe = false;
    TEST_ASSERT(recovered && fallback.valid && fallback.dispatched == 2, "legacy dispatches after rollback");
    TEST_ASSERT(fallback.End() && fallback.Submit(0) && fallback.WaitForCompletion(), "complete fallback command");
    graph.CompleteTrackedResourcesAfterWait(true);
    pass.ResolveRecording(true);
    pass.Shutdown();
    for (auto& input : inputs) input.Release(dev);
    PRIMAL_LOG_STREAM(Info, "Render") << "[P3SSAOPressureV1] resize_pending=2 max_pending=3 fallback=1";
    return TestResult::Passed;
}

static TestResult TestGPU() {
    TEST_ASSERT(!std::getenv("SSAO_DIRS") && !std::getenv("SSAO_SAMPLES"), "frozen 6 directions x 3 samples");
    DeviceDesc desc{};
    desc.platform = RHIPlatform::Vulkan;
    desc.enableValidation = desc.enableDebug = true;
    auto device = std::make_unique<Device>(desc);
    TEST_ASSERT(device->Initialize(), "P0 requires an actual Vulkan device");
    PRIMAL_LOG_STREAM(Info, "Render") << "[P0SSAODevice] hardware="
        << int(device->GetDeviceInfo().adapterKind == AdapterKind::Hardware) << " directions=6 samples=3 kernel=2";
    const char* request = std::getenv("PRIMAL_P3_SSAO_TRANSIENT");
    const bool candidate = request && std::strcmp(request, "1") == 0;
    const bool oddExtent = std::getenv("PRIMAL_P3_SSAO_ODD_EXTENT") != nullptr;
    u64 firstTrace{}, firstFilter{};
    for (u32 generation = 0; generation < (oddExtent ? 4u : 3u); ++generation) {
        const auto side = generation == 3 ? 254u : generation == 1 ? 128u : 256u;
        const Snapshot base(*device);
        TEST_ASSERT(RunExtent(*device, side, generation, firstTrace, firstFilter, candidate) == TestResult::Passed,
                    "SSAO extent baseline");
        // Serial fixture: retire before reinitializing. No swapchain or in-flight resize claim.
        device->GetGarbageCollector().Flush();
        const Snapshot drained(*device);
        TEST_ASSERT(drained.allocations == base.allocations && drained.bytes == base.bytes,
                    "fixture returns VMA live allocations to pre-extent values");
        PRIMAL_LOG_STREAM(Info, "Render") << "[P0SSAODrain] generation=" << generation
            << " live_bytes=" << drained.bytes << " retained_block_bytes=" << drained.blockBytes << std::endl;
    }
    for (const u32 side : {0u, 1u}) {
        LumenSSAOPass pass;
        RenderGraph graph(*device);
        const auto before = device->textures;
        TEST_ASSERT(pass.Initialize(device.get(), side, side), "initialize degenerate extent");
        TEST_ASSERT(!pass.AddPass(graph, {}, {}, {}, 0).ssao_output.IsValid(), "degenerate extent skips SSAO");
        graph.Compile();
        TEST_ASSERT(device->textures == before && graph.GetPasses().empty(), "no zero-sized allocation or dispatch");
    }
    if (candidate) {
        TEST_ASSERT(RunCandidatePressure(*device) == TestResult::Passed, "undrained resize and allocation fallback");
    }
    device->Shutdown();
    return TestResult::Passed;
}
} // namespace ssao_baseline
