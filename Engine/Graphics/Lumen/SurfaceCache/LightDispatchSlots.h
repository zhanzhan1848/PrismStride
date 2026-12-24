#pragma once

#include "Graphics/Lumen/DDGISlotMap.h"
#include "Graphics/RHI/Core/FrameSlotCompletion.h"
#include "Graphics/RHI/Core/RHITypes.h"
#include <array>

namespace prism::graphics::lumen {

struct LightDispatchRecording {
    rhi::CommandBufferHandle command{rhi::handles::INVALID_COMMAND_BUFFER};
    rhi::SyncHandle fence{rhi::handles::INVALID_SYNC};
    u64 serial{};
};

struct SurfaceLightUpload {
    static constexpr u32 kBufferBytes = 4096;
    static constexpr u32 kStride = 48;
    static constexpr u32 kMaxLights = 64;
    static_assert(kMaxLights <= kBufferBytes / kStride);

    // Zero denotes invalid input. Use the returned count for both Map and the shader.
    static constexpr u32 Count(u32 realCount, u32 fallbackCount) {
        if (realCount) return realCount <= kMaxLights ? realCount : 0;
        if (fallbackCount > kBufferBytes / kStride) return 0;
        return fallbackCount ? fallbackCount : 1;
    }
};

// One render thread, one RenderSystem and its fixed command/fence pairs.
// The host must check BeginFrame's actual command and signal fence. The
// completion publisher alone only knows which slot was waited successfully.
class LightDispatchSlots {
    struct Slot {
        u64 serial{};
        rhi::CommandBufferHandle command{rhi::handles::INVALID_COMMAND_BUFFER};
        rhi::SyncHandle fence{rhi::handles::INVALID_SYNC};
    };
    enum class Phase : u8 { Idle, Reserved, Executed, Uncertain };
    std::array<Slot, rhi::MAX_FRAMES_IN_FLIGHT> slots_{};
    const rhi::FrameSlotCompletion* publisher_{};
    u32 active_{UINT32_MAX};
    Phase phase_{Phase::Idle};

    bool Current(const rhi::FrameSlotCompletion& completed, u32 slot, u64 serial,
                 rhi::CommandBufferHandle command) const {
        return publisher_ == &completed && Pending(slot, serial) && slots_[slot].command == command &&
               completed.Serial(slot) == serial && completed.CanReuse(slot, 0);
    }
    void Close() {
        phase_ = Phase::Idle;
        active_ = UINT32_MAX;
    }

public:
    bool Pending() const { return phase_ != Phase::Idle; }
    bool Pending(u32 slot, u64 serial) const {
        return slot < slots_.size() && slot == active_ && slots_[slot].serial == serial;
    }
    bool Executed(u32 slot, u64 serial) const {
        return phase_ == Phase::Executed && Pending(slot, serial);
    }
    bool NeedsDrain() const { return phase_ == Phase::Uncertain; }

    // Capture the returned serial by value in the graph and in the host
    // submission receipt. Never recover it from a later frame's active slot.
    [[nodiscard]] u64 Begin(const rhi::FrameSlotCompletion& completed, u32 localFrame, u32 slot,
                            rhi::CommandBufferHandle command, rhi::SyncHandle fence) {
        if (Pending() || slot >= slots_.size() || slot != DDGISlotsForFrame(localFrame).writeIndex ||
            (publisher_ && publisher_ != &completed) || command == rhi::handles::INVALID_COMMAND_BUFFER ||
            fence == rhi::handles::INVALID_SYNC || !completed.CanReuse(slot, slots_[slot].serial))
            return 0;
        auto& target = slots_[slot];
        if (target.command == rhi::handles::INVALID_COMMAND_BUFFER) {
            for (const auto& entry : slots_)
                if (entry.command == command || entry.fence == fence) return 0;
        } else if (target.command != command || target.fence != fence) {
            return 0;
        }
        publisher_ = &completed;
        target = {completed.Serial(slot), command, fence};
        active_ = slot;
        phase_ = Phase::Reserved;
        return target.serial;
    }

    bool Matches(const rhi::FrameSlotCompletion& completed, u32 slot, u64 serial,
                 rhi::CommandBufferHandle command, rhi::SyncHandle fence) const {
        return phase_ == Phase::Reserved && Current(completed, slot, serial, command) &&
               slots_[slot].fence == fence;
    }
    [[nodiscard]] bool Execute(const rhi::FrameSlotCompletion& completed, u32 slot, u64 serial,
                               rhi::CommandBufferHandle command) {
        if (phase_ != Phase::Reserved || !Current(completed, slot, serial, command)) return false;
        phase_ = Phase::Executed;
        return true;
    }

    // Only after a successful submit. Even an unrecognized receipt could
    // correspond to live GPU work. Do not make a second timeline Commit.
    [[nodiscard]] u64 Commit(rhi::GraphicsSubmissionTimeline& timeline,
                             const rhi::FrameSlotCompletion& completed, u32 slot, u64 serial,
                             rhi::CommandBufferHandle command, rhi::SyncHandle fence) {
        if (phase_ == Phase::Executed && Current(completed, slot, serial, command) &&
            slots_[slot].fence == fence) {
            if (const auto ticket = timeline.Commit(completed, slot)) {
                Close();
                return ticket;
            }
        }
        RequireDrain();
        return 0;
    }

    // The caller has discarded the command without submission. Keep the
    // consumed serial so the same publication cannot authorize a retry.
    bool Cancel(u32 slot, u64 serial) {
        if (NeedsDrain() || !Pending(slot, serial)) return false;
        Close();
        return true;
    }

    // Use for uncertain execution (including a failed Signal after Execute).
    void RequireDrain() { phase_ = Phase::Uncertain; }
    // Called only after confirmed device idle with the host still alive.
    // An idle wait cannot cancel a borrowed, still-recordable command.
    bool OnConfirmedIdle(const rhi::FrameSlotCompletion& completed) {
        if (!NeedsDrain() || (publisher_ && publisher_ != &completed)) return false;
        if (publisher_) {
            for (u32 i = 0; i < slots_.size(); ++i)
                slots_[i].serial = completed.Serial(i);
        }
        Close();
        return true;
    }
};

} // namespace prism::graphics::lumen
