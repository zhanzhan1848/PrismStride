#pragma once
#include <array>
#include <optional>
#include <cstdint>
namespace prism::graphics::rhi {
// Render-thread contract: publish only after the host's slot fence succeeded.
// A frame number or device BeginFrame by itself never proves completion.
class FrameSlotCompletion {
    std::array<uint64_t,3> serials_{};
    uint32_t active_=UINT32_MAX;
public:
    void Invalidate(){active_=UINT32_MAX;}
    bool Publish(uint32_t slot){
        if(slot>=serials_.size() || serials_[slot]==UINT64_MAX){Invalidate();return false;}
        ++serials_[slot];active_=slot;return true;
    }
    uint64_t Serial(uint32_t slot)const{return slot<serials_.size()?serials_[slot]:0;}
    bool CanReuse(uint32_t slot,uint64_t previous)const{
        return slot<serials_.size() && active_==slot && serials_[slot]>previous;
    }
};

// A readback belongs to a submitted copy in one physical frame slot.
// Recording, a newer frame number, or the completion of another slot alone
// cannot authorize mapping it. Payload is metadata about the recorded copy.
template<class Payload>
class FrameSlotReadback {
    struct Slot {
        uint64_t serial{};
        bool used{};
        std::optional<Payload> submitted{};
    };
    std::array<Slot, 3> slots_{};
    std::optional<Payload> pending_{};
    uint32_t recordingSlot_{UINT32_MAX};
public:
    void Cancel() {
        pending_.reset();
        recordingSlot_ = UINT32_MAX;
    }
    bool Record(const FrameSlotCompletion& fences, uint32_t slot, Payload payload) {
        if (pending_ || slot >= slots_.size()) return false;
        auto& dst = slots_[slot];
        // A fresh buffer or a proven synchronous wait has no prior GPU user.
        // An abandoned recording still needs a new slot serial before reuse.
        if (dst.submitted || (dst.used && !fences.CanReuse(slot, dst.serial))) return false;
        dst.used = true;
        dst.serial = fences.Serial(slot);
        recordingSlot_ = slot;
        pending_ = payload;
        return true;
    }
    bool Commit(const FrameSlotCompletion& fences, uint32_t slot, bool success) {
        const bool accept = success && pending_ && slot == recordingSlot_ &&
                            fences.Serial(slot) == slots_[slot].serial;
        if (accept) slots_[slot].submitted = pending_;
        Cancel();
        return accept;
    }
    std::optional<Payload> Take(const FrameSlotCompletion& fences, uint32_t slot) {
        if (slot >= slots_.size()) return {};
        auto& src = slots_[slot];
        if (!src.submitted || !fences.CanReuse(slot, src.serial)) return {};
        return TakeAfterWait(slot);
    }
    // The synchronous graphics path has no frame-slot publisher. Only call
    // after waiting successfully on the actual submitted command.
    std::optional<Payload> TakeAfterWait(uint32_t slot) {
        if (slot >= slots_.size() || !slots_[slot].submitted) return {};
        auto result = slots_[slot].submitted;
        slots_[slot] = {}; // consume even if the subsequent map fails
        return result;
    }
};

// Render-thread submission order for one graphics queue. Slot serials are
// independent witnesses. A successful wait on a later submission also covers
// earlier work on that queue. Never compare serials from different slots.
class GraphicsSubmissionTimeline {
    struct Slot { uint64_t ticket{}, serial{}; };
    std::array<Slot, 3> slots_{};
    uint64_t submitted_{}, completed_{};
public:
    uint64_t Submitted() const { return submitted_; }
    uint64_t Completed() const { return completed_; }
    bool Pending() const { return completed_ != submitted_; }

    uint64_t Commit(const FrameSlotCompletion& fences, uint32_t slot) {
        if (slot >= slots_.size() || submitted_ == UINT64_MAX) return 0;
        slots_[slot] = {++submitted_, fences.Serial(slot)};
        return submitted_;
    }

    bool Poll(const FrameSlotCompletion& fences, uint32_t slot) {
        if (slot >= slots_.size()) return false;
        const Slot& prior = slots_[slot];
        if (prior.ticket <= completed_ || !fences.CanReuse(slot, prior.serial)) return false;
        completed_ = prior.ticket;
        return true;
    }

    bool CompleteLatest(uint64_t ticket, bool waitSucceeded) {
        if (!waitSucceeded || !Pending() || ticket != submitted_) return false;
        completed_ = ticket;
        return true;
    }
};
}
