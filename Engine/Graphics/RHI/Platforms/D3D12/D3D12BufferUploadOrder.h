#pragma once
#include <cstdint>

namespace prism::graphics::rhi::d3d12 {

// Device writes join the next DIRECT submission, regardless of which API
// submits it. A canceled recording can only invalidate writes still queued.
// The sequence does not establish GPU completion. Slot fences do that.
class BufferUploadOrder {
public:
    using Serial = std::uint64_t;
    struct Recording {
        Serial begin = 0;
        Serial end = 0;
    };
    Recording Begin() const { return {issued_, issued_}; }
    void Record() { ++issued_; }
    void End(Recording& recording) const { recording.end = issued_; }
    void Submitted() { submitted_ = issued_; }
    bool HasUnsubmitted(const Recording& recording) const {
        return recording.end != recording.begin && recording.end > submitted_;
    }

private:
    Serial issued_ = 0;
    Serial submitted_ = 0;
};

} // namespace prism::graphics::rhi::d3d12
