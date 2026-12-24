// TestVulkanSponzaRenderGraph only. Replay the same scene bytes into unrelated targets.
// Setup/priming, API time and verification are different windows. No streaming claim.
namespace p0_burst {
using Bytes = primal::utl::vector<u8>;
using Meshes = primal::utl::vector<SceneDataMeshInfo>;
using card_surface_identity::Hash;
constexpr u64 payload = 4u << 20, prefix = 64 * 64 * 4, guard = 64;
constexpr u32 patchSide = 64, payloadSide = 1024;
constexpr u64 smallTotal = prefix + 2 * patchSide * 4, largeTotal = payload + 2 * payloadSide * 4;

void Require(bool ok, const char* why) {
    if (ok) return;
    PRIMAL_LOG_STREAM(Error, "Render") << "[P0Burst] failed " << why << std::endl;
    // A timeout cannot authorize destruction of a command, its fence or referenced storage.
    std::_Exit(7);
}

struct Chunk {
    ResourceHandle source, target;
    u64 bytes, sourceOffset, verifyOffset;
};
struct Replay {
    bool force{};
    Bytes vertices, rgba, patch;
    primal::utl::vector<Chunk> chunks;
    u32 sampleMesh{};
    ResourceHandle prefixImage{}, image{}, readback{}, poison{};
    u64 vertexEnd{}, total{}, sourceHash{}, expectedOffset{};
    u32 primedFor{};

    void CapturePixels(u32 mesh, const u8* src, int w, int h) {
        if (!rgba.empty() || !src || w < int(payloadSide) || h < int(payloadSide)) return;
        sampleMesh = mesh;
        rgba.resize(payload);
        patch.resize(prefix);
        for (u32 y = 0; y < payloadSide; ++y) {
            std::memcpy(rgba.data() + y * payloadSide * 4, src + u64(y) * w * 4, payloadSide * 4);
            if (y < patchSide) std::memcpy(patch.data() + y * patchSide * 4, src + u64(y) * w * 4, patchSide * 4);
        }
    }

    static ResourceHandle Buffer(VulkanDevice& vk, u64 bytes, GPUMemoryUsage memory) {
        BufferDesc desc{};
        desc.type = memory == GPUMemoryUsage::Static ? BufferType::Vertex : BufferType::Raw;
        desc.usage = desc.memoryUsage = memory;
        desc.size = bytes;
        desc.bindFlags = u32(ResourceUsage::CopySource) | u32(ResourceUsage::CopyDest);
        if (desc.type == BufferType::Vertex) desc.bindFlags |= u32(ResourceUsage::VertexBuffer);
        desc.name = "P0Burst";
        const auto result = vk.CreateBuffer(desc);
        Require(result != handles::INVALID_RESOURCE, "buffer allocation");
        return result;
    }
    static ResourceHandle Texture(VulkanDevice& vk, u32 width) {
        TextureDesc desc{};
        desc.size = {width, width + 2, 1}; // one guard row on each side
        desc.mipLevels = desc.arraySize = 1;
        desc.type = TextureType::Texture2D;
        desc.format = DataFormat::RGBA8_UNorm;
        desc.usage = TextureUsage::ShaderResource | TextureUsage::CopySource | TextureUsage::CopyDest;
        desc.memoryUsage = GPUMemoryUsage::Static;
        desc.name = "P0Burst";
        const auto tex = vk.CreateTexture(desc);
        Require(tex != handles::INVALID_RESOURCE, "image allocation");
        return tex;
    }
    static void Complete(VulkanCommandBuffer& cmd, u64 copies) {
        cmd.MemoryBarrier(PipelineStage::Transfer, PipelineStage::Host, AccessFlag::TransferWrite, AccessFlag::HostRead);
        Require(cmd.GetStats().copyCommandCount == copies && cmd.End() && cmd.Submit(0) && cmd.WaitForCompletion(),
                "missing copy, submit or completion");
    }

    void Prepare(VulkanDevice& vk, VulkanCommandBuffer& cmd, const Meshes& meshes) {
        Require(!rgba.empty() && meshes.size() == 393 && chunks.empty(), "frozen scene input");
        u64 offset = 0;
        for (const auto& info : meshes) {
            if (offset == payload) break;
            Require(info.mesh && info.mesh->GetVertexStride() == 32, "unexpected mesh");
            const auto src = info.mesh->GetVertexBuffer();
            const u64 bytes = std::min<u64>(payload - offset, u64(info.mesh->GetVertexCount()) * 32);
            u64 capacity = 0;
            Require(bytes && vk.GetBufferByteSize(src, capacity) && capacity >= bytes, "source bounds");
            chunks.push_back({src, Buffer(vk, bytes + 2 * guard, GPUMemoryUsage::Static), bytes, offset, vertexEnd});
            offset += bytes;
            vertexEnd += bytes + 2 * guard;
        }
        Require(offset == payload && chunks.size() > 1, "short model");
        total = vertexEnd + smallTotal + largeTotal;
        prefixImage = Texture(vk, patchSide);
        image = Texture(vk, payloadSide);
        readback = Buffer(vk, total, GPUMemoryUsage::Readback);
        poison = Buffer(vk, largeTotal, GPUMemoryUsage::Staging);
        // VulkanBuffer::BufferDescToVkUsage enables TRANSFER_SRC on every native VB.
        Require(cmd.Begin(), "source begin");
        cmd.MemoryBarrier(PipelineStage::AllCommands, PipelineStage::Transfer,
                          AccessFlag::MemoryWrite, AccessFlag::TransferRead);
        for (const auto& c : chunks) cmd.CopyBuffer(c.source, readback, 0, c.sourceOffset, c.bytes);
        Complete(cmd, chunks.size());
        const auto* raw = static_cast<const u8*>(vk.MapBuffer(readback));
        Require(raw != nullptr, "source map");
        vertices.resize(payload);
        std::memcpy(vertices.data(), raw, payload);
        vk.UnmapBuffer(readback);
        // Verify the original GPU input independently against the registered model's
        // split position and element streams, including the padded macOS UV layout.
        for (u32 i = 0; i < chunks.size(); ++i) {
            RHIMeshAsset mesh{};
            const auto& c = chunks[i];
            const auto id = primal::content::get_rhi_mesh_id(meshes[i].meshEntityId);
            Require(primal::content::get_rhi_mesh_asset(id, mesh) &&
                    mesh.num_vertices == meshes[i].mesh->GetVertexCount() && mesh.num_vertices &&
                    mesh.position_buffer.size() == u64(mesh.num_vertices) * 12 &&
                    mesh.element_buffer.size() % mesh.num_vertices == 0, "source structure");
            const auto stride = mesh.element_buffer.size() / mesh.num_vertices;
            Require(stride > 0, "missing element stream");
            for (u64 j = 0; j < c.bytes / 32; ++j) {
                const auto* v = vertices.data() + c.sourceOffset + j * 32;
                const auto* e = mesh.element_buffer.data() + j * stride;
                u8 attributes[20]{};
                if (stride >= 24) {
                    std::memcpy(attributes, e, 12);
                    std::memcpy(attributes + 12, e + 16, 8);
                } else std::memcpy(attributes, e, std::min<u64>(stride, 20));
                Require(!std::memcmp(v, mesh.position_buffer.data() + j * 12, 12) &&
                        !std::memcmp(v + 12, attributes, 20), "source vertex differs from model");
            }
        }
        const u64 vhash = Hash(vertices.data(), payload);
        sourceHash = Hash(rgba.data(), payload, Hash(patch.data(), prefix, vhash));
        PRIMAL_LOG_STREAM(Info, "Render") << "[P0Burst] source frame=60 meshes=" << chunks.size()
            << " diffuse_mesh=" << sampleMesh << " vertex_hash=" << vhash
            << " pixel_hash=" << Hash(rgba.data(), payload) << " combined=" << sourceHash << std::endl;
    }

    // Create a fresh poison pattern before each window. Verify the full targets,
    // then overwrite the readback with distinct bytes to reject stale readbacks.
    u64 Read(VulkanDevice& vk, VulkanCommandBuffer& cmd, u8 sentinel, bool prime) {
        Require(cmd.Reset() && cmd.Begin(), "copy begin");
        auto imageCopy = [&](ResourceHandle tex, u32 width, u64 offset, bool fill) {
            BufferTextureCopyRegion r{};
            r.bufferOffset = fill ? 0 : offset;
            r.imageSubresource = {0, 0, 1};
            r.imageExtent = {width, width + 2, 1};
            if (fill) cmd.CopyBufferToTexture(poison, tex, &r, 1);
            else cmd.CopyTextureToBuffer(tex, readback, &r, 1);
        };
        if (prime) {
            Bytes bytes(largeTotal, sentinel);
            Require(static_cast<RHIDeviceBase&>(vk).UpdateBufferData(poison, bytes.data(), bytes.size(), 0), "poison fill");
            cmd.MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer, AccessFlag::HostWrite, AccessFlag::TransferRead);
            for (const auto& c : chunks) cmd.CopyBuffer(poison, c.target, 0, 0, c.bytes + 2 * guard);
            imageCopy(prefixImage, patchSide, 0, true);
            imageCopy(image, payloadSide, 0, true);
        }
        cmd.MemoryBarrier(PipelineStage::Transfer, PipelineStage::Transfer, AccessFlag::TransferWrite, AccessFlag::TransferRead);
        for (const auto& c : chunks) cmd.CopyBuffer(c.target, readback, 0, c.verifyOffset, c.bytes + 2 * guard);
        imageCopy(prefixImage, patchSide, vertexEnd, false);
        imageCopy(image, payloadSide, vertexEnd + smallTotal, false);
        Complete(cmd, (chunks.size() + 2) * (prime ? 2 : 1));
        auto* raw = static_cast<u8*>(vk.MapBuffer(readback));
        Require(raw != nullptr, "readback map");
        u64 digest = 0xcbf29ce484222325ull;
        auto check = [&](u64 off, u64 margin, const u8* src, u64 bytes) {
            const auto* ptr = raw + off;
            for (u64 i = 0; i < margin; ++i)
                Require(ptr[i] == sentinel && ptr[i + margin + bytes] == sentinel, "corrupt guard");
            if (prime) {
                Require(std::all_of(ptr + margin, ptr + margin + bytes, [=](u8 b) { return b == sentinel; }),
                        "target not initialized");
            } else {
                Require(!std::memcmp(ptr + margin, src, bytes), "payload mismatch");
                digest = Hash(ptr + margin, bytes, digest);
            }
        };
        for (const auto& c : chunks) check(c.verifyOffset, guard, vertices.data() + c.sourceOffset, c.bytes);
        check(vertexEnd, patchSide * 4, patch.data(), prefix);
        check(vertexEnd + smallTotal, payloadSide * 4, rgba.data(), payload);
        if (prime) {
            std::memset(raw, sentinel ^ 255, total);
            auto allocation = vk.GetBufferAllocation(readback);
            Require(allocation && vmaFlushAllocation(vk.GetVmaAllocator(), allocation, 0, total) == VK_SUCCESS,
                    "poison flush");
        }
        vk.UnmapBuffer(readback);
        return digest;
    }

    void Run(VulkanDevice& vk, const Meshes& meshes, u32 frame, u32 slot) {
        if (frame != 60 && frame != 220 && frame != 320 && !IsBurst(frame)) return;
        Require(!upload_audit::active && vk.FrameSlotCompletions().CanReuse(slot, 0), "unconfirmed frame slot");
        auto& pool = vk.GetStagingAllocator();
        Require(!vk.IsFrameRecording() && !pool.HasPendingBlits(), "busy recording or pending production upload");
        // Keep this one-shot, fenced command outside the host command allocator.
        VulkanCommandBuffer cmd(vk, CommandQueueType::Graphics);
        Require(cmd.Initialize(), "command init");
        if (!IsBurst(frame)) {
            if (frame == 60) Prepare(vk, cmd, meshes);
            Require(!chunks.empty() && !primedFor, "unexpected prime order");
            primedFor = frame == 60 ? 180 : frame == 220 ? 270 : 360;
            Read(vk, cmd, u8(primedFor), true);
            PRIMAL_LOG_STREAM(Info, "Render") << "[P0Burst] primed frame=" << frame << " for=" << primedFor;
            return;
        }
        Require(primedFor == frame, "unprimed replay");
        primedFor = 0;
        auto* a = vk.GetTexture(prefixImage);
        auto* b = vk.GetTexture(image);
        Require(a && b && a != b, "invalid texture targets");
        const std::string label = "sponza_burst_" + std::to_string(frame) + (force ? "_overflow" : "_normal");
        upload_audit::Begin(label.c_str());
        auto* audit = upload_audit::active;
        Require(audit != nullptr, "missing upload audit");
        // These destinations are live and pre-primed. Count placement, never creation time.
        for (const auto& c : chunks) {
            auto allocation = vk.GetBufferAllocation(c.target);
            Require(allocation != nullptr, "stale target");
            VmaAllocationInfo info{};
            vmaGetAllocationInfo(vk.GetVmaAllocator(), allocation, &info);
            audit->vertex.destination[info.memoryType].Add(info.size, info.pMappedData);
        }
        audit->geometry = true;
        const auto begin = upload_audit::Now();
        for (const auto& c : chunks)
            Require(static_cast<RHIDeviceBase&>(vk).UpdateBufferData(c.target, vertices.data() + c.sourceOffset, c.bytes, guard), "vertex update");
        audit->geometryNs = upload_audit::Now() - begin;
        audit->geometry = false;
        Require(!audit->errors && !audit->vertex.submit.errors && !audit->vertex.idle.errors, "vertex submission");
        // Same reservation and pending-prefix control as TestVulkanStagingUpload.
        Require(cmd.Begin(), "texture begin");
        audit->fixture = true;
        if (force) {
            audit->reserve = pool.GetPoolCapacity() - payload;
            const auto reservation = pool.Allocate(audit->reserve);
            Require(reservation.cpuPtr && !reservation.offset, "ring not empty");
        }
        const auto textureStart = upload_audit::Now();
        Require(a->UpdateData(patch.data(), prefix, patchSide * 4) && pool.HasPendingBlits() &&
                audit->highWater == audit->reserve + prefix, "missing prefix or nonempty ring");
        Require(b->UpdateData(rgba.data(), payload, payloadSide * 4) && pool.HasPendingBlits() == !force &&
                cmd.End(), "unexpected overflow state");
        if (!force) {
            Require(cmd.Reset() && cmd.Begin() && !pool.HasPendingBlits() && cmd.End(), "encode pending pair");
            audit->command = &audit->ring;
            Require(cmd.Submit(0) && cmd.WaitForCompletion(), "ring submit/wait");
            audit->command = nullptr;
        }
        audit->materialsNs = upload_audit::Now() - textureStart;
        audit->uploadNs = audit->geometryNs + audit->materialsNs;
        audit->fixture = false;
        Require(!audit->errors && !audit->ring.submit.errors && !audit->ring.idle.errors &&
                !audit->fallback.submit.errors && !audit->fallback.idle.errors &&
                !vk.IsFrameRecording() && !pool.HasPendingBlits(), "texture submission");
        const auto verifyStart = upload_audit::Now();
        audit->fingerprint = Read(vk, cmd, u8(frame), false);
        Require(audit->fingerprint == sourceHash, "different GPU bytes");
        const auto verifyNs = upload_audit::Now() - verifyStart;
        audit->readbackBytes = total;
        expectedOffset = audit->highWater;
        upload_audit::End(vk);
        PRIMAL_LOG_STREAM(Info, "Render") << "[P0Burst] verified frame=" << frame << " overflow=" << int(force)
            << " payload=" << 2 * payload + prefix << " guards=" << total - 2 * payload - prefix
            << " hash=" << sourceHash << " verify_ns=" << verifyNs;
        if (frame == 360) {
            for (const auto& c : chunks) vk.DestroyBuffer(c.target);
            vk.DestroyBuffer(poison);
            vk.DestroyBuffer(readback);
            vk.DestroyTexture(prefixImage);
            vk.DestroyTexture(image);
        }
    }

    static bool IsBurst(u32 f) { return f == 180 || f == 270 || f == 360; }
    void Submitted(VulkanDevice& vk, const RHICommandBuffer* mainCmd, u32 frame, bool submitted) {
        Require(submitted, "production command rejected");
        if (!IsBurst(frame)) return;
        auto& pool = vk.GetStagingAllocator();
        // After EndFrame, prove that the main frame did not need the reserved space.
        // One unused byte is consumed only on these three diagnostic frames.
        const auto end = pool.Allocate(1, 1);
        const auto& stats = mainCmd->GetStats();
        Require(expectedOffset && end.cpuPtr && end.offset == expectedOffset && !pool.HasPendingBlits() &&
                !vk.IsFrameRecording() && stats.drawCallCount && stats.computeDispatchCount, "main work or ring changed");
        PRIMAL_LOG_STREAM(Info, "Render") << "[P0Burst] submitted frame=" << frame
            << " draws=" << stats.drawCallCount << " dispatches=" << stats.computeDispatchCount
            << " ring_offset=" << end.offset;
        expectedOffset = 0;
    }
};

Replay* Active() {
    static Replay* const selected = []() -> Replay* {
        const auto* mode = std::getenv("PRIMAL_VK_UPLOAD_BURST");
        if (!mode) return nullptr;
        const auto* camera = std::getenv("SPONZA_CAM_SCRIPT");
        Require(upload_audit::Requested() && camera && !std::strcmp(camera, "1") &&
                (!std::strcmp(mode, "normal") || !std::strcmp(mode, "overflow")), "invalid replay controls");
        static Replay state;
        state.force = !std::strcmp(mode, "overflow");
        return &state;
    }();
    return selected;
}
} // namespace p0_burst
