#pragma once

#include "JobSystem/JobSystem.h"
#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <utility>

namespace prism::graphics {

// A batch owns disjoint probe rows. Once all rows are accounted for, a helper
// still sitting in a JobSystem queue can only see an exhausted cursor. It owns
// this small group, never the frame's resources or a reference to the module.
class SCProbeBatchGroup {
public:
    SCProbeBatchGroup(u32 count, std::function<void(u32)> build)
        : count_(count), build_(std::move(build)), rows_(count) {}

    // One claim per helper also supports a passive submit-and-wait batch.
    // Finish can safely recover the rest after partial publication.
    bool DrainOne() {
        const u32 index = next_.fetch_add(1, std::memory_order_relaxed);
        if (index >= count_) return false;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
        try {
            build_(index);
        } catch (...) {
            // Never unwind across the pool or leave a mapped writer pending.
            rows_.NotifyJobFailed();
            return true;
        }
#else
        build_(index);
#endif
        rows_.NotifyJobCompleted();
        return true;
    }

    void Drain() {
        while (DrainOne()) {}
    }

    // The render thread participates even if no worker has started or the
    // scheduler rejected some helpers. Only actual writers delay the unmap.
    bool Finish() {
        Drain();
        rows_.Wait();
        build_ = {};
        return !rows_.HasFailed();
    }

    template<class Build>
    static bool Run(std::weak_ptr<SCProbeBatchGroup>& previous, u32 count, u32 workers,
                    Build&& build) {
        std::shared_ptr<SCProbeBatchGroup> group;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
        try {
#endif
            group = std::make_shared<SCProbeBatchGroup>(count, std::forward<Build>(build));
            // Bound outstanding work across frames even if the entire pool is busy.
            if (count > 1 && workers && previous.expired()) {
                previous = group;
                jobsystem::JobSystem::ParallelFor(std::min(workers, count - 1),
                    [group](u32) { group->Drain(); });
            }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
        } catch (...) {
            // An allocation failure can follow a partial publication. Finish
            // must still join every batch already claimed before unmapping.
            if (!group) return false;
        }
#endif
        return group->Finish();
    }

private:
    const u32 count_;
    std::atomic<u32> next_{0};
    std::function<void(u32)> build_;
    jobsystem::JobStateTracker rows_;
};

} // namespace prism::graphics
