#include "P2StreamDrawHost.h"

#if defined(ENABLE_VULKAN) && ENABLE_VULKAN

#include "Graphics/RenderMesh.h"
#include "Graphics/RHI/Core/P2GeometryLoadBatch.h"
#include "Graphics/RHI/Core/P2GeometryPagePool.h"
#include "Graphics/RHI/Core/P2UploadFeatures.h"
#include "Graphics/RHI/Core/RHICommand.h"
#include "Graphics/RHI/Core/RHIDevice.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanCommandBuffer.h"
#include "Graphics/RHI/Platforms/Vulkan/VulkanDevice.h"
#include "Common/CoreLogStream.h"

#include <cstring>
#include <cstdlib>
#include <vector>

namespace prism::graphics::rhi::p2_stream_draw {
namespace {

constexpr u32 kStreamVertSpv[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000021, 0x00000000, 0x00020011, 0x00000001,
    0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x000a000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000,
    0x0000000d, 0x00000012, 0x00000015, 0x0000001e, 0x0000001f, 0x00030003, 0x00000002,
    0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00060005, 0x0000000b,
    0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000000b, 0x00000000,
    0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000000b, 0x00000001, 0x505f6c67,
    0x746e696f, 0x657a6953, 0x00000000, 0x00070006, 0x0000000b, 0x00000002, 0x435f6c67,
    0x4470696c, 0x61747369, 0x0065636e, 0x00070006, 0x0000000b, 0x00000003, 0x435f6c67,
    0x446c6c75, 0x61747369, 0x0065636e, 0x00030005, 0x0000000d, 0x00000000, 0x00040005,
    0x00000012, 0x6f506e69, 0x00000073, 0x00030005, 0x00000015, 0x005a6e69, 0x00050005,
    0x0000001e, 0x6e655376, 0x656e6974, 0x0000006c, 0x00050005, 0x0000001f, 0x65536e69,
    0x6e69746e, 0x00006c65, 0x00030047, 0x0000000b, 0x00000002, 0x00050048, 0x0000000b,
    0x00000000, 0x0000000b, 0x00000000, 0x00050048, 0x0000000b, 0x00000001, 0x0000000b,
    0x00000001, 0x00050048, 0x0000000b, 0x00000002, 0x0000000b, 0x00000003, 0x00050048,
    0x0000000b, 0x00000003, 0x0000000b, 0x00000004, 0x00040047, 0x00000012, 0x0000001e,
    0x00000000, 0x00040047, 0x00000015, 0x0000001e, 0x00000001, 0x00040047, 0x0000001e,
    0x0000001e, 0x00000000, 0x00040047, 0x0000001f, 0x0000001e, 0x00000002, 0x00020013,
    0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020,
    0x00040017, 0x00000007, 0x00000006, 0x00000004, 0x00040015, 0x00000008, 0x00000020,
    0x00000000, 0x0004002b, 0x00000008, 0x00000009, 0x00000001, 0x0004001c, 0x0000000a,
    0x00000006, 0x00000009, 0x0006001e, 0x0000000b, 0x00000007, 0x00000006, 0x0000000a,
    0x0000000a, 0x00040020, 0x0000000c, 0x00000003, 0x0000000b, 0x0004003b, 0x0000000c,
    0x0000000d, 0x00000003, 0x00040015, 0x0000000e, 0x00000020, 0x00000001, 0x0004002b,
    0x0000000e, 0x0000000f, 0x00000000, 0x00040017, 0x00000010, 0x00000006, 0x00000002,
    0x00040020, 0x00000011, 0x00000001, 0x00000010, 0x0004003b, 0x00000011, 0x00000012,
    0x00000001, 0x00040020, 0x00000014, 0x00000001, 0x00000006, 0x0004003b, 0x00000014,
    0x00000015, 0x00000001, 0x0004002b, 0x00000006, 0x00000017, 0x3f800000, 0x00040020,
    0x0000001b, 0x00000003, 0x00000007, 0x00040020, 0x0000001d, 0x00000003, 0x00000006,
    0x0004003b, 0x0000001d, 0x0000001e, 0x00000003, 0x0004003b, 0x00000014, 0x0000001f,
    0x00000001, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8,
    0x00000005, 0x0004003d, 0x00000010, 0x00000013, 0x00000012, 0x0004003d, 0x00000006,
    0x00000016, 0x00000015, 0x00050051, 0x00000006, 0x00000018, 0x00000013, 0x00000000,
    0x00050051, 0x00000006, 0x00000019, 0x00000013, 0x00000001, 0x00070050, 0x00000007,
    0x0000001a, 0x00000018, 0x00000019, 0x00000016, 0x00000017, 0x00050041, 0x0000001b,
    0x0000001c, 0x0000000d, 0x0000000f, 0x0003003e, 0x0000001c, 0x0000001a, 0x0004003d,
    0x00000006, 0x00000020, 0x0000001f, 0x0003003e, 0x0000001e, 0x00000020, 0x000100fd,
    0x00010038,
};

constexpr u32 kStreamFragSpv[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000010, 0x00000000, 0x00020011, 0x00000001,
    0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
    0x00000000, 0x00000001, 0x0007000f, 0x00000004, 0x00000004, 0x6e69616d, 0x00000000,
    0x00000009, 0x0000000b, 0x00030010, 0x00000004, 0x00000007, 0x00030003, 0x00000002,
    0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00050005, 0x00000009,
    0x4374756f, 0x726f6c6f, 0x00000000, 0x00050005, 0x0000000b, 0x6e655376, 0x656e6974,
    0x0000006c, 0x00040047, 0x00000009, 0x0000001e, 0x00000000, 0x00040047, 0x0000000b,
    0x0000001e, 0x00000000, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002,
    0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006, 0x00000004,
    0x00040020, 0x00000008, 0x00000003, 0x00000007, 0x0004003b, 0x00000008, 0x00000009,
    0x00000003, 0x00040020, 0x0000000a, 0x00000001, 0x00000006, 0x0004003b, 0x0000000a,
    0x0000000b, 0x00000001, 0x0004002b, 0x00000006, 0x0000000d, 0x00000000, 0x0004002b,
    0x00000006, 0x0000000e, 0x3f800000, 0x00050036, 0x00000002, 0x00000004, 0x00000000,
    0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000006, 0x0000000c, 0x0000000b,
    0x00070050, 0x00000007, 0x0000000f, 0x0000000c, 0x0000000d, 0x0000000d, 0x0000000e,
    0x0003003e, 0x00000009, 0x0000000f, 0x000100fd, 0x00010038,
};

constexpr u32 kVertexStride = 32;
constexpr u32 kVertexCount = 3;
constexpr u32 kPayloadBytes = kVertexCount * kVertexStride;
constexpr u32 kRtSize = 8;

bool EnvOn(const char* name) {
    const char* value = std::getenv(name);
    return value && value[0] && std::strcmp(value, "0") != 0;
}

u32 SentinelByte(u32 frame) { return 64u + (frame % 191u); }

void WriteSentinelMesh(u8* dst, u32 sentinelByte) {
    const float sentinel = static_cast<float>(sentinelByte) / 255.0f;
    const float positions[3][2] = {{-1.f, -1.f}, {3.f, -1.f}, {-1.f, 3.f}};
    std::memset(dst, 0, kPayloadBytes);
    for (u32 i = 0; i < kVertexCount; ++i) {
        u8* vertex = dst + i * kVertexStride;
        const float z = 0.f;
        std::memcpy(vertex, positions[i], sizeof(float) * 2);
        std::memcpy(vertex + 8, &z, sizeof(float));
        std::memcpy(vertex + 12, &sentinel, sizeof(float));
        std::memset(vertex + 16, 0xA5, 16);
    }
}

const char* CameraTag() { return EnvOn("SPONZA_CAM_SCRIPT") ? "v5" : "unset"; }

class StreamDrawer {
public:
    explicit StreamDrawer(VulkanDevice& device)
        : device_(&device)
        , pool_((device.IsDiscreteGpu() &&
                 device.GetDeviceLocalHeapBytes() > 0 &&
                 device.GetDeviceLocalHeapBytes() <= VulkanStagingAllocator::DISCRETE_6GB_VRAM_THRESHOLD)
                    ? p2_geometry::P2GeometryPagePool::ConfigDiscrete6GiB()
                    : p2_geometry::P2GeometryPagePool::ConfigDesktop()) {}
    ~StreamDrawer() { Release(); }

    VulkanDevice& Device() const { return *device_; }

    StreamProofResult Trigger(u32 frame, bool readback) {
        StreamProofResult result{};
        if (!PollInFlight(frame)) {
            result.skipped = true;
            result.ok = true;
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[P2StreamDraw] status=skipped_inflight frame=" << frame << std::endl;
            return result;
        }
        if (!Ensure()) return result;

        const u32 sentinel = SentinelByte(frame);
        WriteSentinelMesh(payload_.data(), sentinel);

        p2_geometry::UploadRequestDesc upload{};
        upload.resourceId = 1;
        upload.resourceGeneration = static_cast<u32>(mesh_->GetVertexBuffer() >> 32);
        upload.dstOffset = 0;
        u64 capacity = 0;
        if (!device_->GetBufferByteSize(mesh_->GetVertexBuffer(), capacity) || capacity < kPayloadBytes) {
            capacity = kPayloadBytes;
        }
        upload.dstCapacityBytes = capacity;
        upload.payloadBytes = kPayloadBytes;
        upload.src = payload_.data();
        upload.srcBytes = kPayloadBytes;

        u32 requestId = 0;
        p2_geometry::SliceView slice{};
        if (pool_.EnqueueCopy(upload, requestId, slice) != p2_geometry::EnqueueStatus::Ok || !slice.valid) {
            return result;
        }
        p2_geometry::GeometryBatchReport poolReport{};
        poolReport.pageId = slice.pageId;
        poolReport.pageGeneration = slice.pageGeneration;
        if (!p2_geometry::RecordAndSubmitPoolBatch(pool_, &requestId, 1, 0, poolReport.poolTicket)) {
            pool_.CancelRequest(requestId);
            return result;
        }

        void* mapped = device_->MapBuffer(staging_, 0, kPayloadBytes);
        if (!mapped) {
            pool_.AdvanceCompletedTicket(poolReport.poolTicket, false);
            return result;
        }
        std::memcpy(mapped, payload_.data(), kPayloadBytes);
        device_->UnmapBuffer(staging_);

        VulkanCommandBuffer* cmd = device_->GetCommandBuffer(cmd_);
        if (!cmd || !cmd->Reset() || !cmd->Begin()) {
            pool_.AdvanceCompletedTicket(poolReport.poolTicket, false);
            return result;
        }
        cmd->MemoryBarrier(PipelineStage::Host, PipelineStage::Transfer,
                           AccessFlag::HostWrite, AccessFlag::TransferRead);
        cmd->CopyBuffer(staging_, mesh_->GetVertexBuffer(), 0, 0, kPayloadBytes);
        cmd->MemoryBarrier(PipelineStage::Transfer | PipelineStage::Host, PipelineStage::VertexInput,
                           AccessFlag::TransferWrite | AccessFlag::HostWrite,
                           AccessFlag::VertexAttributeRead | AccessFlag::IndexRead);

        RenderPassDesc pass{};
        pass.colorAttachments.resize(1);
        pass.colorAttachments[0].texture = target_;
        pass.colorAttachments[0].format = DataFormat::RG8B8A8_UNorm;
        pass.colorAttachments[0].loadOp = LoadAction::Clear;
        pass.colorAttachments[0].storeOp = StoreAction::Store;
        pass.colorAttachments[0].clearValue.color = primal::math::v4{0.f, 0.f, 0.f, 0.f};
        pass.viewport.topLeft = {0.f, 0.f};
        pass.viewport.size = {static_cast<float>(kRtSize), static_cast<float>(kRtSize)};
        pass.viewport.minDepth = 0.f;
        pass.viewport.maxDepth = 1.f;
        pass.scissor.offset = {0, 0};
        pass.scissor.extent = {kRtSize, kRtSize};
        cmd->BeginRenderPass(pass);
        cmd->SetViewport(pass.viewport);
        cmd->SetScissor(pass.scissor);
        cmd->BindGraphicsPipeline(pipeline_);
        mesh_->Draw(cmd);
        cmd->EndRenderPass();
        if (readback) {
            BufferTextureCopyRegion region{};
            region.imageSubresource.mipLevel = 0;
            region.imageSubresource.baseArrayLayer = 0;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = {kRtSize, kRtSize, 1};
            cmd->CopyTextureToBuffer(target_, readback_, &region, 1);
        }
        if (!cmd->End()) {
            pool_.AdvanceCompletedTicket(poolReport.poolTicket, false);
            cmd->Reset();
            return result;
        }

        const u64 before = device_->GraphicsTimeline().Submitted();
        if (!cmd->Submit(0)) {
            pool_.AdvanceCompletedTicket(poolReport.poolTicket, false);
            return result;
        }
        const u64 after = device_->GraphicsTimeline().Submitted();
        inFlight_ = true;
        pendingPoolTicket_ = poolReport.poolTicket;
        pendingSubmitTicket_ = after;
        pendingSubmitFrame_ = frame;
        result.proof.ticket = after;
        result.proof.generation = upload.resourceGeneration;
        result.proof.offset = 0;
        result.proof.sentinel = sentinel;
        result.proof.frame = frame;
        result.proof.firstUse = drawn_ ? 0 : 1;
        result.proof.pageId = poolReport.pageId;
        result.proof.pageGeneration = poolReport.pageGeneration;
        result.proof.poolTicket = poolReport.poolTicket;
        result.proof.camera = CameraTag();
        if (after == before || after == 0) {
            return result;
        }
        drawn_ = true;
        p2_upload::LogStreamDrawProof(result.proof);
        if (readback) {
            if (!cmd->WaitForCompletion() || !MatchReadback(sentinel, result.pixelR)) {
                pool_.AdvanceCompletedTicket(pendingPoolTicket_, false);
                inFlight_ = false;
                pendingSubmitTicket_ = 0;
                return result;
            }
            pool_.AdvanceCompletedTicket(pendingPoolTicket_, true);
            pool_.ReclaimReadyPages();
            inFlight_ = false;
            cmd->Reset();
            result.pixelMatched = true;
            PRIMAL_LOG_STREAM(Info, "Render")
                << "[P2StreamDrawComplete] ticket=" << pendingSubmitTicket_
                << " pool_ticket=" << pendingPoolTicket_
                << " submit_frame=" << pendingSubmitFrame_
                << " complete_frame=" << frame
                << " completed=1 readback=1 guard_ok=1 pixel_matched=1" << std::endl;
            pendingSubmitTicket_ = 0;
        }
        result.ok = true;
        return result;
    }

    void PollProgress(u32 frame) {
        PollInFlight(frame);
    }

    void Release() {
        if (!device_) return;
        if (inFlight_ && cmd_ != handles::INVALID_COMMAND_BUFFER) {
            if (auto* cmd = device_->GetCommandBuffer(cmd_)) {
                if (cmd->WaitForCompletion() && pendingPoolTicket_) {
                    pool_.AdvanceCompletedTicket(pendingPoolTicket_, true);
                    pool_.ReclaimReadyPages();
                    PRIMAL_LOG_STREAM(Info, "Render")
                        << "[P2StreamDrawComplete] ticket=" << pendingSubmitTicket_
                        << " pool_ticket=" << pendingPoolTicket_
                        << " submit_frame=" << pendingSubmitFrame_
                        << " complete_frame=shutdown"
                        << " completed=1 readback=0 guard_ok=unobserved pixel_matched=unobserved" << std::endl;
                }
            }
            inFlight_ = false;
            pendingSubmitTicket_ = 0;
        }
        if (mesh_) {
            mesh_->Destroy(device_);
            delete mesh_;
            mesh_ = nullptr;
        }
        if (cmd_ != handles::INVALID_COMMAND_BUFFER) {
            device_->DestroyCommandBuffer(cmd_);
            cmd_ = handles::INVALID_COMMAND_BUFFER;
        }
        auto destroyBuffer = [&](ResourceHandle& handle) {
            if (handle != handles::INVALID_RESOURCE) {
                device_->DestroyBuffer(handle);
                handle = handles::INVALID_RESOURCE;
            }
        };
        destroyBuffer(staging_);
        destroyBuffer(readback_);
        if (target_ != handles::INVALID_RESOURCE) {
            device_->DestroyTexture(target_);
            target_ = handles::INVALID_RESOURCE;
        }
        if (pipeline_ != handles::INVALID_PIPELINE) {
            device_->DestroyPipeline(pipeline_);
            pipeline_ = handles::INVALID_PIPELINE;
        }
        if (vertexShader_ != handles::INVALID_SHADER) {
            device_->DestroyShader(vertexShader_);
            vertexShader_ = handles::INVALID_SHADER;
        }
        if (fragmentShader_ != handles::INVALID_SHADER) {
            device_->DestroyShader(fragmentShader_);
            fragmentShader_ = handles::INVALID_SHADER;
        }
        ready_ = false;
    }

private:
    bool PollInFlight(u32 currentFrame) {
        if (!inFlight_ || cmd_ == handles::INVALID_COMMAND_BUFFER) return true;
        VulkanCommandBuffer* cmd = device_->GetCommandBuffer(cmd_);
        if (!cmd) return false;
        if (!cmd->IsSubmitFinished()) return false;
        pool_.AdvanceCompletedTicket(pendingPoolTicket_, true);
        pool_.ReclaimReadyPages();
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[P2StreamDrawComplete] ticket=" << pendingSubmitTicket_
            << " pool_ticket=" << pendingPoolTicket_
            << " submit_frame=" << pendingSubmitFrame_
            << " complete_frame=" << currentFrame
            << " completed=1 readback=0 guard_ok=unobserved pixel_matched=unobserved" << std::endl;
        inFlight_ = false;
        pendingSubmitTicket_ = 0;
        cmd->Reset();
        return true;
    }

    bool Ensure() {
        if (ready_) return true;
        if (vertexShader_ == handles::INVALID_SHADER) {
            vertexShader_ = device_->CreateShader(kStreamVertSpv, sizeof(kStreamVertSpv),
                                                  ShaderStage::Vertex, "main");
        }
        if (fragmentShader_ == handles::INVALID_SHADER) {
            fragmentShader_ = device_->CreateShader(kStreamFragSpv, sizeof(kStreamFragSpv),
                                                    ShaderStage::Pixel, "main");
        }
        if (vertexShader_ == handles::INVALID_SHADER || fragmentShader_ == handles::INVALID_SHADER) {
            return false;
        }
        if (pipeline_ == handles::INVALID_PIPELINE) {
            GraphicsPipelineDesc pipeline{};
            pipeline.vertexShader = vertexShader_;
            pipeline.pixelShader = fragmentShader_;
            pipeline.topology = PrimitiveTopology::TriangleList;
            pipeline.cullMode = CullMode::None;
            pipeline.renderTargetCount = 1;
            pipeline.renderTargetFormats[0] = DataFormat::RG8B8A8_UNorm;
            pipeline.depthStencilFormat = DataFormat::Unknown;
            pipeline.enableDepthTest = false;
            pipeline.enableDepthWrite = false;
            VertexInputBinding binding{};
            binding.binding = 0;
            binding.stride = kVertexStride;
            binding.perVertex = true;
            pipeline.vertexBindings.push_back(binding);
            auto addAttr = [&](u32 location, u32 offset, DataFormat format) {
                VertexInputAttribute attr{};
                attr.location = location;
                attr.binding = 0;
                attr.offset = offset;
                attr.format = format;
                pipeline.vertexAttributes.push_back(attr);
            };
            addAttr(0, 0, DataFormat::RG32_Float);
            addAttr(1, 8, DataFormat::R32_Float);
            addAttr(2, 12, DataFormat::R32_Float);
            pipeline_ = device_->CreateGraphicsPipeline(pipeline);
        }
        if (pipeline_ == handles::INVALID_PIPELINE) return false;

        if (target_ == handles::INVALID_RESOURCE) {
            TextureDesc target{};
            target.size = {kRtSize, kRtSize, 1};
            target.mipLevels = 1;
            target.arraySize = 1;
            target.format = DataFormat::RG8B8A8_UNorm;
            target.type = TextureType::Texture2D;
            target.usage = TextureUsage::RenderTarget | TextureUsage::CopySource;
            target.memoryUsage = GPUMemoryUsage::Static;
            target.name = "P2StreamRT";
            target_ = device_->CreateTexture(target);
        }
        if (staging_ == handles::INVALID_RESOURCE) {
            BufferDesc staging{};
            staging.size = 256;
            staging.type = BufferType::Raw;
            staging.memoryUsage = GPUMemoryUsage::Staging;
            staging.bindFlags = static_cast<u32>(ResourceUsage::CopySource);
            staging.name = "P2StreamStaging";
            staging_ = device_->CreateBuffer(staging);
        }
        if (readback_ == handles::INVALID_RESOURCE) {
            BufferDesc readback{};
            readback.size = kRtSize * kRtSize * 4;
            readback.type = BufferType::Raw;
            readback.memoryUsage = GPUMemoryUsage::Readback;
            readback.bindFlags = static_cast<u32>(ResourceUsage::CopyDest);
            readback.name = "P2StreamReadback";
            readback_ = device_->CreateBuffer(readback);
        }
        if (cmd_ == handles::INVALID_COMMAND_BUFFER) {
            cmd_ = device_->CreateCommandBuffer(CommandQueueType::Graphics);
        }
        if (target_ == handles::INVALID_RESOURCE || staging_ == handles::INVALID_RESOURCE ||
            readback_ == handles::INVALID_RESOURCE || cmd_ == handles::INVALID_COMMAND_BUFFER) {
            return false;
        }
        if (!mesh_) {
            payload_.assign(kPayloadBytes, 0);
            WriteSentinelMesh(payload_.data(), SentinelByte(45));
            const u16 indices[3] = {0, 1, 2};
            mesh_ = new primal::graphics::RenderMesh();
            if (!mesh_->CreateUnpublished(device_, id::invalid_id, payload_.data(), kVertexCount,
                                          kVertexStride, indices, 3, DataIndexType::UInt16)) {
                delete mesh_;
                mesh_ = nullptr;
                return false;
            }
            mesh_->Publish();
        }
        ready_ = true;
        return true;
    }

    bool MatchReadback(u32 sentinel, u32& pixelR) const {
        void* mapped = device_->MapBuffer(readback_, 0, kRtSize * kRtSize * 4);
        if (!mapped) return false;
        const auto* pixels = static_cast<const u8*>(mapped);
        bool matched = false;
        pixelR = pixels[0];
        for (u32 i = 0; i < kRtSize * kRtSize; ++i) {
            if (pixels[i * 4] == static_cast<u8>(sentinel) && pixels[i * 4 + 3] == 255) {
                pixelR = pixels[i * 4];
                matched = true;
                break;
            }
        }
        device_->UnmapBuffer(readback_);
        return matched;
    }

    VulkanDevice* device_ = nullptr;
    p2_geometry::P2GeometryPagePool pool_;
    primal::graphics::RenderMesh* mesh_ = nullptr;
    CommandBufferHandle cmd_ = handles::INVALID_COMMAND_BUFFER;
    ShaderHandle vertexShader_ = handles::INVALID_SHADER;
    ShaderHandle fragmentShader_ = handles::INVALID_SHADER;
    PipelineHandle pipeline_ = handles::INVALID_PIPELINE;
    ResourceHandle target_ = handles::INVALID_RESOURCE;
    ResourceHandle staging_ = handles::INVALID_RESOURCE;
    ResourceHandle readback_ = handles::INVALID_RESOURCE;
    std::vector<u8> payload_;
    u64 pendingPoolTicket_ = 0;
    u64 pendingSubmitTicket_ = 0;
    u32 pendingSubmitFrame_ = 0;
    bool ready_ = false;
    bool drawn_ = false;
    bool inFlight_ = false;
};

StreamDrawer*& Slot() {
    static StreamDrawer* drawer = nullptr;
    return drawer;
}

bool g_loggedSchedule = false;

} // namespace

bool StreamDrawEnabled() {
    return EnvOn("PRIMAL_P2_STREAM_DRAW") || EnvOn("PRIMAL_P2_DENSE_STREAM");
}

u32 EnvU32Or(const char* name, u32 fallback) {
    const char* v = std::getenv(name);
    if (!v || !v[0]) return fallback;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(v, &end, 10);
    if (!end || end == v || *end != '\0' || parsed > 100000ul) return fallback;
    return static_cast<u32>(parsed);
}

void Tick(VulkanDevice& device, u32 frame) {
    if (!StreamDrawEnabled()) return;
    const u32 interval = p2_upload::QueryFeatures().denseStreamInterval;
    const u32 start = EnvU32Or("PRIMAL_P2_DENSE_STREAM_START", 0u);
    const u32 window = EnvU32Or("PRIMAL_P2_DENSE_STREAM_WINDOW", p2_upload::kDenseStreamWindow);
    if (!g_loggedSchedule) {
        const u32 triggers = p2_upload::CountDenseStreamTriggers(interval, window, start);
        PRIMAL_LOG_STREAM(Info, "Render")
            << "[P2StreamDraw] schedule start=" << start << " window=" << window
            << " interval=" << interval << " triggers=" << triggers
            << " consumer=RenderMesh::Draw" << std::endl;
        g_loggedSchedule = true;
    }
    auto*& slot = Slot();
    if (slot) slot->PollProgress(frame);
    if (!p2_upload::IsDenseStreamTrigger(frame, interval, window, start)) {
        return;
    }
    if (!slot) slot = new StreamDrawer(device);
    slot->Trigger(frame, EnvOn("PRIMAL_P2_STREAM_READBACK"));
}

void Shutdown(VulkanDevice& device) {
    auto*& slot = Slot();
    if (!slot) return;
    if (&slot->Device() != &device) return;
    delete slot;
    slot = nullptr;
    g_loggedSchedule = false;
}

StreamProofResult RunProof(VulkanDevice& device) {
    StreamDrawer drawer(device);
    return drawer.Trigger(45, true);
}

} // namespace prism::graphics::rhi::p2_stream_draw

#else

namespace prism::graphics::rhi::p2_stream_draw {
bool StreamDrawEnabled() { return false; }
void Tick(VulkanDevice&, u32) {}
void Shutdown(VulkanDevice&) {}
StreamProofResult RunProof(VulkanDevice&) { return {}; }
} // namespace prism::graphics::rhi::p2_stream_draw

#endif
