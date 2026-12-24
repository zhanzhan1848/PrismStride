#pragma once

#include <cstdint>

namespace primal::graphics::rhi::hangdiag {

// Before a history allocation exists, use the largest device-local heap.
// Visit heaps in index order so a tie stays on the first one. The selection
// depends on physical size, never on fluctuating usage or available budget.
struct LocalBudgetSample {
    std::uint64_t used{}, budget{};
    int heap{-1};
    std::uint64_t capacity{};

    void ConsiderLocal(int index, std::uint64_t size, std::uint64_t usage, std::uint64_t limit) {
        if (size > capacity) *this = {usage, limit, index, size};
    }
};

} // namespace primal::graphics::rhi::hangdiag
