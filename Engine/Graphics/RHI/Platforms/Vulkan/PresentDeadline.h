#pragma once

#include <cstdint>

namespace prism::graphics::rhi {

// Optional VK_GOOGLE_display_timing hint. All times are nanoseconds in the
// presentation clock domain. Never wait on the CPU or manufacture a receipt.
class PresentDeadline {
    using Time = std::uint64_t;
    using Id = std::uint32_t;
public:
    void Reset(Time refresh) {
        *this = {};
        if (refresh >= 1'000'000 && refresh <= 50'000'000) refresh_ = refresh;
    }

    void Displayed(Id id, Time actual) {
        if (id && actual && id > displayedId_ && id <= submittedId_ && actual > displayed_) {
            displayedId_ = id;
            displayed_ = actual;
        }
    }

    Time Prepare(Id id, Time now) {
        if (!refresh_) return 0;
        const bool consecutive = submittedId_ && id && id == submittedId_ + 1;
        const auto delta = now > submitted_ ? now - submitted_ : 0;
        submitted_ = now;
        submittedId_ = id;
        if (!consecutive || delta < refresh_ || delta > refresh_ * 5) {
            displayed_ = period_ = 0;
            displayedId_ = 0;
            return 0;
        }
        // Follow measured throughput, not a fixed frame rate. With more
        // than one previous image outstanding, let the queue drain instead.
        period_ = period_ ? (period_ * 7 + delta) / 8 : delta;
        if (!displayedId_ || id - displayedId_ > 2 || displayed_ > now ||
            period_ <= refresh_ || period_ >= refresh_ * 4) return 0;
        // Round to the nearest refresh. Reject implausible clock offsets
        // and avoid holding a drawable for more than two refreshes.
        const auto lead = (id - displayedId_) * period_ - refresh_ / 2;
        const auto age = now - displayed_;
        if (lead <= age || lead - age > 2 * refresh_) return 0;
        const auto target = displayed_ + lead;
        return target > now ? target : 0;
    }
private:
    Time refresh_{}, submitted_{}, displayed_{}, period_{};
    Id submittedId_{}, displayedId_{};
};
} // namespace prism::graphics::rhi
