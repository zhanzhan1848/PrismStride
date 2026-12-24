#include "Graphics/RenderPipeline/Modules/AdaptiveQuality.h"
#include "Graphics/VirtualTexture/MemoryPressure.h"
#include <chrono>
#include <cstdio>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using namespace primal::graphics;
    using P = GIAdaptiveGovernor::Permission;
    AdaptiveQuality policy;
    AdaptiveQuality::Input in{10, 1ull<<30, 4ull<<30};
    in.proposed = true;
    auto grant = policy.Decide(in);
    CHECK(grant.temporal && grant.gi == P::Hold);
    in.active = true;
    policy.Committed(in.frame++, true);
    CHECK(policy.Decide(in).temporal);
    in.restricted = true;
    CHECK(!policy.Decide(in).temporal && policy.Decide(in).gi == P::Hold);
    in.active = in.restricted = false;
    in.frame = 26;
    CHECK(!policy.Decide(in).temporal && policy.Decide(in).cooldown == 1);
    ++in.frame;
    CHECK(policy.Decide(in).temporal);
    policy.Committed(in.frame++, false, true);
    CHECK(!policy.Decide(in).temporal && policy.Decide(in).gi == P::Normal);
    in.proposed = false;
    CHECK(!policy.Decide(in).temporal);
    in.proposed = true;
    CHECK(policy.Decide(in).temporal);
    in.lightLocked = true;
    CHECK(!policy.Decide(in).temporal && policy.Decide(in).gi == P::Normal);
    in.lightLocked = false;
    in.moving = true;
    CHECK(!policy.Decide(in).temporal);
    in.moving = false;
    in.budget = 0;
    CHECK(!policy.Decide(in).temporal && policy.Decide(in).gi == P::ReduceOnly);

    vt::MemoryPressure pool(2);
    pool.step(500, 1000, 100, 2);
    CHECK(pool.step(500, 400, 100, 2, false).limit == 1);
    for (int i = 0; i < 300; ++i) CHECK(pool.step(500, 1000, 100, 1, false).limit == 1);
    CHECK(pool.step(500, 1000, 100, 1).limit == 2);

    GIAdaptiveGovernor gi;
    std::chrono::steady_clock::time_point now{};
    gi.RecordFrame(now);
    auto tick = [&](unsigned n, int ms, P permission) {
        while (n--) gi.RecordFrame(now += std::chrono::milliseconds(ms), permission);
    };
    tick(70, 50, P::ReduceOnly);
    CHECK(gi.Scale() == .5f);
    tick(100, 10, P::ReduceOnly);
    tick(59, 10, P::Normal);
    CHECK(gi.Scale() == .5f);
    tick(1, 10, P::Hold);
    tick(59, 10, P::Normal);
    CHECK(gi.Scale() == .5f);
    tick(1, 10, P::Normal);
    CHECK(gi.Scale() == 1.f);
}
