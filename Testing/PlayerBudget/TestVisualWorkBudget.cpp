#include "Tools/PrimalPlayer/VisualWorkBudget.h"
#include <limits>

int main() {
    const auto unlimited = std::numeric_limits<std::uint32_t>::max();
    prism::player::VisualWorkBudget legacy({});
    legacy.BeginFrame(10, 50000);
    if (legacy.Pressured() || legacy.SpriteLimit() != unlimited || legacy.MaterialAllowance(10)) return 1;

    prism::player::VisualWorkBudget budget({20000, 3, 2, 50});
    budget.BeginFrame(5, 0);
    if (!budget.Pressured() || budget.SpriteLimit() != 50 || budget.MaterialAllowance(5) != 2) return 1;
    if (budget.MaterialAllowance(1) != 1 || budget.MaterialAllowance(0) != 0) return 1;
    budget.BeginFrame(0, 20000);
    budget.BeginFrame(0, 20000);
    if (!budget.Pressured()) return 1;
    budget.BeginFrame(0, 20001);  // A slow frame restarts the recovery window.
    budget.BeginFrame(0, 20000);
    budget.BeginFrame(0, 20000);
    if (!budget.Pressured()) return 1;
    budget.BeginFrame(0, 20000);
    if (budget.Pressured() || budget.SpriteLimit() != unlimited) return 1;
    budget.BeginFrame(0, 20001);  // Frame-time pressure without an upload backlog.
    if (!budget.Pressured()) return 1;
    return 0;
}
