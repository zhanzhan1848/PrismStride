#include "Engine/Graphics/RHI/Platforms/Vulkan/VulkanSync.h"
#include <bit>
#include <cmath>

namespace prism::graphics::nanite {

// The integration host preallocates a second primary Stage3 render target set.
// Both sets remain alive until the final graphics drain.
class P3GBufferPressure {
    using Device = rhi::VulkanDevice;
    struct Targets {
        rhi::RenderPassDesc desc{};
        rhi::RenderPassHandle pass{rhi::handles::INVALID_RENDER_PASS};
        u32 width{}, height{};
    };
    struct Slot {
        u64 frame{UINT64_MAX}, serial{};
        rhi::SyncHandle fence{rhi::handles::INVALID_SYNC};
    };
    enum class Phase { Original, Smaller, Restored };

public:
    bool BeforeFrame(Device& device, StandardRenderPipeline& pipeline, RenderView& view,
                     u64 frame, u32 recordingSlot) {
        auto& draw = GPUDrivenDrawPipeline::Get();
        if (alternate_.pass == rhi::handles::INVALID_RENDER_PASS && !Prepare(device, draw)) return false;
        if (draw.GetRenderMode() != GPURenderMode::GBuffer || draw.HasWorldSurfaceMaterials()) return false;
        if (phase_ == Phase::Restored || frame < 6 ||
            (phase_ == Phase::Smaller && frame < switchedAt_ + 32)) return true;

        u32 pendingMask = 0;
        u32 nativePendingMask = 0;
        for (u32 slot = 0; slot < slots_.size(); ++slot) {
            const auto& submitted = slots_[slot];
            if (slot == recordingSlot || submitted.frame == UINT64_MAX ||
                device.FrameSlotCompletions().Serial(slot) != submitted.serial) continue;
            pendingMask |= 1u << slot;
            auto* sync = device.GetSync(submitted.fence);
            if (!sync || !sync->GetFence()) return false;
            const auto status = vkGetFenceStatus(device.GetNativeDevice(), sync->GetFence());
            if (status != VK_SUCCESS && status != VK_NOT_READY) return false;
            if (status == VK_NOT_READY) nativePendingMask |= 1u << slot;
        }
        if (std::popcount(nativePendingMask) < 2) return true;

        const u32 width = alternate_.width, height = alternate_.height;
        const float scale = pipeline.GetSettings().quality.render_scale;
        if (!(scale > 0)) return false;
        const u32 logicalWidth = static_cast<u32>(std::ceil(width / scale));
        const u32 logicalHeight = static_cast<u32>(std::ceil(height / scale));
        if (static_cast<u32>(logicalWidth * scale) != width ||
            static_cast<u32>(logicalHeight * scale) != height) return false;

        std::swap(alternate_.desc, draw.surface_base_pass_);
        std::swap(alternate_.pass, draw.final_render_pass_);
        std::swap(alternate_.width, draw.visibility_config_.width);
        std::swap(alternate_.height, draw.visibility_config_.height);
        const auto& active = draw.surface_base_pass_;
        draw.gbuffer_albedo_texture_ = draw.final_color_texture_ = active.colorAttachments[0].texture;
        draw.gbuffer_normal_texture_ = active.colorAttachments[1].texture;
        draw.gbuffer_orm_texture_ = active.colorAttachments[2].texture;
        draw.gbuffer_velocity_texture_ = active.colorAttachments[3].texture;
        draw.final_depth_texture_ = active.depthAttachment.texture;

        pipeline.SetViewportSize(logicalWidth, logicalHeight);
        view.SetViewport({{0, 0}, {static_cast<float>(width), static_cast<float>(height)}, 0, 1});
        view.SetScissor({{0, 0}, {width, height}});
        phase_ = phase_ == Phase::Original ? Phase::Smaller : Phase::Restored;
        switchedAt_ = frame;
        PRIMAL_LOG_STREAM(Info, "Render") << "[P3GBuffer] event=switch frame=" << frame
            << " slot=" << recordingSlot << " pending_mask=" << pendingMask
            << " native_pending_mask=" << nativePendingMask << " width=" << width << " height=" << height
            << " normal=" << draw.gbuffer_normal_texture_ << " depth=" << draw.final_depth_texture_ << std::endl;
        return true;
    }

    void Submitted(Device& device, u64 frame, u32 slot, rhi::SyncHandle fence) {
        slots_[slot] = {frame, device.FrameSlotCompletions().Serial(slot), fence};
        PRIMAL_LOG_STREAM(Info, "Render") << "[P3GBuffer] event=submit frame=" << frame
            << " slot=" << slot << " serial=" << slots_[slot].serial << " fence=" << fence << std::endl;
    }

    bool FinishAfterDrain(Device& device) {
        if (phase_ != Phase::Restored) return false;
        Release(device, alternate_);
        PRIMAL_LOG_STREAM(Info, "Render") << "[P3GBuffer] event=drained last_switch=" << switchedAt_ << std::endl;
        return true;
    }

private:
    static void Release(Device& device, Targets& swap) {
        using namespace rhi;
        if (swap.pass != handles::INVALID_RENDER_PASS) device.DestroyRenderPass(swap.pass);
        for (const auto& attachment : swap.desc.colorAttachments) {
            if (attachment.texture != handles::INVALID_RESOURCE) device.DestroyTexture(attachment.texture);
        }
        if (swap.desc.depthAttachment.texture != handles::INVALID_RESOURCE)
            device.DestroyTexture(swap.desc.depthAttachment.texture);
        swap = {};
    }

    bool Prepare(Device& device, GPUDrivenDrawPipeline& draw) {
        using namespace rhi;
        if (!draw.IsInitialized() || draw.surface_base_pass_.colorAttachments.size() != 4 ||
            draw.GetRenderMode() != GPURenderMode::GBuffer || draw.HasWorldSurfaceMaterials()) return false;
        Targets next;
        next.width = draw.visibility_config_.width * 3 / 4;
        next.height = draw.visibility_config_.height * 3 / 4;
        if (next.width < 2 || next.height < 2) return false;

        next.desc = draw.surface_base_pass_;
        for (auto& attachment : next.desc.colorAttachments) attachment.texture = handles::INVALID_RESOURCE;
        next.desc.depthAttachment.texture = handles::INVALID_RESOURCE;
        const auto allocate = [&](ResourceHandle original) {
            const auto* texture = device.GetTexture(original);
            if (!texture) return handles::INVALID_RESOURCE;
            auto desc = texture->GetTextureDesc();
            desc.size = {next.width, next.height, 1};
            return device.CreateTexture(desc);
        };
        for (size_t i = 0; i < next.desc.colorAttachments.size(); ++i) {
            auto& attachment = next.desc.colorAttachments[i];
            attachment.texture = allocate(draw.surface_base_pass_.colorAttachments[i].texture);
            if (attachment.texture == handles::INVALID_RESOURCE) {
                Release(device, next);
                return false;
            }
        }
        next.desc.depthAttachment.texture = allocate(draw.final_depth_texture_);
        if (next.desc.depthAttachment.texture == handles::INVALID_RESOURCE) {
            Release(device, next);
            return false;
        }
        next.desc.viewport.size = {static_cast<float>(next.width), static_cast<float>(next.height)};
        next.desc.scissor.extent = {next.width, next.height};
        next.pass = device.CreateRenderPass(next.desc);
        if (next.pass == handles::INVALID_RENDER_PASS) {
            Release(device, next);
            return false;
        }
        alternate_ = std::move(next);
        return true;
    }

    Targets alternate_;
    std::array<Slot, rhi::MAX_FRAMES_IN_FLIGHT> slots_{};
    Phase phase_{Phase::Original};
    u64 switchedAt_{};
};

} // namespace prism::graphics::nanite
