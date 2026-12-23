#include "Graphics/VirtualTexture/MemoryPressure.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string_view>

namespace {
using primal::graphics::vt::MemoryPressure;
using Bytes = MemoryPressure::Bytes;
using Count = MemoryPressure::Count;

constexpr Bytes kBlock = 1359872ull; // M4 Pro VT block size; exact integer math
constexpr Bytes kFull = 8ull * kBlock;

int g_failures = 0;

#define EXPECT_EQ(actual, expected)                                                                 \
    do {                                                                                            \
        const auto _a = (actual);                                                                   \
        const auto _e = (expected);                                                                 \
        if (_a != _e) {                                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s (%llu) != %s (%llu)\n", __FILE__, __LINE__,        \
                         #actual, static_cast<unsigned long long>(_a), #expected,                   \
                         static_cast<unsigned long long>(_e));                                      \
            ++g_failures;                                                                           \
        }                                                                                           \
    } while (false)

#define EXPECT_TRUE(cond)                                                                           \
    do {                                                                                            \
        if (!(cond)) {                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: expected true: %s\n", __FILE__, __LINE__, #cond);     \
            ++g_failures;                                                                           \
        }                                                                                           \
    } while (false)

Bytes BudgetAt(std::string_view name, std::uint32_t i, Bytes full) {
    const Bytes high = full * 3 / 2;
    const Bytes tight = full * 9 / 10;
    if (name == "no_budget") return 0;
    if (i < 60) return high;
    if (name == "gradual") return high - (high - tight) * std::min(i - 60, 240u) / 240;
    if (name == "oscillating") return full * 100 / (((i - 60) / 30) % 2 ? 84 : 86);
    if (name == "unsatisfiable") return full / 2;
    if (name == "recovery" && i >= 240) return high;
    return tight;
}

void TestZeroBudgetResetsDwellAndHoldsTier() {
    MemoryPressure mp(4);
    const Bytes budget = 10000;
    const Bytes aboveSafe = budget * 85 / 100 + 1;
    // Build 119 frames of high dwell (just shy of trigger).
    for (int i = 0; i < 119; ++i) {
        const auto d = mp.step(aboveSafe, budget, 1000, 4);
        EXPECT_EQ(d.limit, 4u);
        EXPECT_EQ(d.expected, 0ull);
    }
    // Zero budget must clear dwell counters and hold current tier.
    {
        const auto d = mp.step(aboveSafe, 0, 1000, 4);
        EXPECT_EQ(d.limit, 4u);
        EXPECT_EQ(d.expected, 0ull);
    }
    // Must require a full 120 frames again after the zero-budget frame.
    for (int i = 0; i < 119; ++i) {
        const auto d = mp.step(aboveSafe, budget, 1000, 4);
        EXPECT_EQ(d.limit, 4u);
    }
    const auto triggered = mp.step(aboveSafe, budget, 1000, 4);
    EXPECT_EQ(triggered.limit, 2u);
    EXPECT_EQ(triggered.expected, 2000ull);
}

void TestStrictThresholdBoundaries() {
    MemoryPressure mp(4);
    const Bytes budget = 10000;
    const Bytes exactSafe = budget * 85 / 100; // 8500: not > safe
    for (int i = 0; i < 200; ++i) {
        const auto d = mp.step(exactSafe, budget, 1000, 4);
        EXPECT_EQ(d.limit, 4u);
        EXPECT_EQ(d.expected, 0ull);
    }
    // Drop to middle tier via sustained over-safe usage.
    for (int i = 0; i < 120; ++i) {
        mp.step(exactSafe + 1, budget, 1000, 4);
    }
    // At exact 70% (7000), used * 10 < budget * 7 is false -> must NOT recover.
    const Bytes exactLow = budget * 7 / 10;
    for (int i = 0; i < 400; ++i) {
        const auto d = mp.step(exactLow, budget, 1000, 2);
        EXPECT_EQ(d.limit, 2u);
        EXPECT_EQ(d.expected, 0ull);
    }
    // At 70% - 1, recovers after 300 frames (provided growth fits under 85%).
    // Budget 20000 -> safe 17000, used 10000 (< 14000), growth 2000 -> 12000 <= 17000.
    for (int i = 0; i < 299; ++i) {
        const auto d = mp.step(10000, 20000, 1000, 2);
        EXPECT_EQ(d.limit, 2u);
    }
    const auto restored = mp.step(10000, 20000, 1000, 2);
    EXPECT_EQ(restored.limit, 4u);
    EXPECT_EQ(restored.expected, 0ull);
}

void TestShockVsNonShockDrop() {
    // 1. A 19% drop while over budget is NOT a shock (requires 120-frame dwell).
    {
        MemoryPressure mp(4);
        mp.step(8500, 10000, 1000, 4);
        const auto d = mp.step(8500, 8100, 1000, 4); // drop 1900 < 2000
        EXPECT_EQ(d.limit, 4u);
    }
    // 2. A >=20% drop while still under budget is NOT a shock.
    {
        MemoryPressure mp(4);
        mp.step(7000, 10000, 1000, 4);
        const auto d = mp.step(7000, 8000, 1000, 4); // drop 2000 >= 2000, but 7000 <= 8000
        EXPECT_EQ(d.limit, 4u);
    }
    // 3. A >=20% drop AND over budget triggers immediate drop to middle when affordable.
    {
        MemoryPressure mp(4);
        mp.step(8500, 10000, 1000, 4);
        // budget=8000, safe=6800, excess=1700 <= possible=2000 -> middle (2)
        const auto d = mp.step(8500, 8000, 1000, 4);
        EXPECT_EQ(d.limit, 2u);
        EXPECT_EQ(d.expected, 2000ull);
    }
    // 4. A >=20% drop AND over budget drops straight to floor (1) when middle is unaffordable.
    {
        MemoryPressure mp(4);
        mp.step(9500, 10000, 1000, 4);
        // budget=8000, safe=6800, excess=2700 > possible=2000 -> floor (1)
        const auto d = mp.step(9500, 8000, 1000, 4);
        EXPECT_EQ(d.limit, 1u);
        EXPECT_EQ(d.expected, 3000ull);
    }
}

void TestTieredRecoveryOneStepAndGrowthGuard() {
    MemoryPressure mp(4);
    // Drop straight to floor (1) via shock.
    mp.step(4 * kBlock, 6 * kBlock, kBlock, 4);
    const auto dropped = mp.step(4 * kBlock, kBlock / 2, kBlock, 4);
    EXPECT_EQ(dropped.limit, 1u);
    EXPECT_EQ(dropped.expected, 3 * kBlock);

    // Growth safety guard: used = 1*kBlock, budget = 2*kBlock -> safe = 1.7*kBlock, low = 1.4*kBlock.
    // used < low is true, so low_ reaches 300, BUT used + 1*kBlock = 2*kBlock > safe (1.7*kBlock).
    // Controller MUST refuse to step up until headroom covers the growth.
    for (int i = 0; i < 350; ++i) {
        const auto d = mp.step(1 * kBlock, 2 * kBlock, kBlock, 1);
        EXPECT_EQ(d.limit, 1u);
        EXPECT_EQ(d.expected, 0ull);
    }

    // Now raise budget to 6*kBlock: low_ is already >= 300 and used + growth (2*kBlock) <= safe (5.1*kBlock).
    // Must step up at most ONE tier (1 -> 2), never 1 -> 4!
    const auto step1 = mp.step(1 * kBlock, 6 * kBlock, kBlock, 1);
    EXPECT_EQ(step1.limit, 2u);
    EXPECT_EQ(step1.expected, 0ull);

    // Next 299 frames at allocated=2 must stay at limit=2 (cooldown reset on step up).
    for (int i = 0; i < 299; ++i) {
        const auto d = mp.step(2 * kBlock, 6 * kBlock, kBlock, 2);
        EXPECT_EQ(d.limit, 2u);
    }
    // Frame 300 steps up 2 -> 4.
    const auto step2 = mp.step(2 * kBlock, 6 * kBlock, kBlock, 2);
    EXPECT_EQ(step2.limit, 4u);
    EXPECT_EQ(step2.expected, 0ull);
}

void TestTwoBlockDawnCapacity() {
    constexpr Bytes kPage = 4096;
    constexpr Bytes kTable = 40;
    constexpr Bytes kDawnFull = 2 * kPage + kTable;
    constexpr Bytes kHigh = kDawnFull * 3 / 2;
    constexpr Bytes kImpossible = kDawnFull / 2;

    MemoryPressure mp(2);
    // Warm at High
    for (int i = 0; i < 60; ++i) {
        const auto d = mp.step(kDawnFull, kHigh, kPage, 2);
        EXPECT_EQ(d.limit, 2u);
        EXPECT_EQ(d.expected, 0ull);
    }
    // Shock at frame 60 -> drops 2 -> 1
    const auto shrink = mp.step(kDawnFull, kImpossible, kPage, 2);
    EXPECT_EQ(shrink.limit, 1u);
    EXPECT_EQ(shrink.expected, kPage);

    // Remain at Impossible (4116) while using 4136 (> 70% of 4116) until frame 239.
    for (int i = 61; i < 240; ++i) {
        const auto d = mp.step(kPage + kTable, kImpossible, kPage, 1);
        EXPECT_EQ(d.limit, 1u);
        EXPECT_EQ(d.expected, 0ull);
    }
    // At High (12348), 4136 < 70% -> recovers on 300th low frame (frame 240 + 299 = 539).
    for (int i = 240; i < 539; ++i) {
        const auto d = mp.step(kPage + kTable, kHigh, kPage, 1);
        EXPECT_EQ(d.limit, 1u);
    }
    const auto restore = mp.step(kPage + kTable, kHigh, kPage, 1);
    EXPECT_EQ(restore.limit, 2u);
    EXPECT_EQ(restore.expected, 0ull);
}

void TestFrozenP0SixCurvesSchedule() {
    struct CurveExpect {
        std::string_view name;
        int dropFrame;
        Count floorLimit;
        int restoreFrame;
    };
    const CurveExpect cases[] = {
        {"gradual", 309, 2, -1},
        {"sudden", 60, 2, -1},
        {"oscillating", -1, 4, -1},
        {"recovery", 60, 2, 539},
        {"unsatisfiable", 60, 1, -1},
        {"no_budget", -1, 4, -1},
    };
    for (const auto& c : cases) {
        MemoryPressure active(4);
        MemoryPressure shadow(4);
        Count blocks = 4;
        int firstDrop = -1;
        int firstRestore = -1;
        int lastDropFrame = -1000;
        int reversals = 0;
        Count prevLimit = 4;
        for (std::uint32_t i = 0; i < 600; ++i) {
            const Bytes budget = BudgetAt(c.name, i, kFull);
            const auto s = shadow.step(kFull, budget, kBlock, 4);
            const auto a = active.step((4 + blocks) * kBlock, budget, kBlock, blocks);
            const Count expectedTier = (c.dropFrame >= 0 && static_cast<int>(i) >= c.dropFrame &&
                                        (c.restoreFrame < 0 || static_cast<int>(i) < c.restoreFrame))
                                           ? c.floorLimit
                                           : 4u;
            EXPECT_EQ(s.limit, expectedTier);
            EXPECT_EQ(a.limit, expectedTier);
            if (a.limit < prevLimit) {
                if (firstDrop < 0) firstDrop = static_cast<int>(i);
                lastDropFrame = static_cast<int>(i);
            } else if (a.limit > prevLimit) {
                if (firstRestore < 0) firstRestore = static_cast<int>(i);
                if (static_cast<int>(i) - lastDropFrame < 300) ++reversals;
            }
            prevLimit = a.limit;
            // Active pool shrinks immediately upon retirement, grows back on restore.
            if (a.limit < blocks) blocks = a.limit;
            else if (a.limit > blocks) blocks = a.limit;
        }
        EXPECT_EQ(firstDrop, c.dropFrame);
        EXPECT_EQ(firstRestore, c.restoreFrame);
        EXPECT_EQ(reversals, 0);
    }
}
} // namespace

int main() {
    TestZeroBudgetResetsDwellAndHoldsTier();
    TestStrictThresholdBoundaries();
    TestShockVsNonShockDrop();
    TestTieredRecoveryOneStepAndGrowthGuard();
    TestTwoBlockDawnCapacity();
    TestFrozenP0SixCurvesSchedule();
    if (g_failures) {
        std::fprintf(stderr, "UnitMemoryPressure FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::puts("UnitMemoryPressure PASS");
    return 0;
}
