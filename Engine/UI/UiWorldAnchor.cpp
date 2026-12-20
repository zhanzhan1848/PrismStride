#include "UiWorldAnchor.h"

#include <algorithm>
#include <cmath>

namespace prism::ui
{
    namespace
    {
        float FadeAlpha(const UiWorldAnchorPose& p)
        {
            if (p.fadeFar <= p.fadeNear) return 1.f;
            if (p.distance <= p.fadeNear) return 1.f;
            if (p.distance >= p.fadeFar) return 0.15f;
            const float t = (p.distance - p.fadeNear) / (p.fadeFar - p.fadeNear);
            return 1.f - t * 0.85f;
        }

        bool Overlap(float ax, float ay, float aw, float ah,
                     float bx, float by, float bw, float bh, float gap)
        {
            return ax < bx + bw + gap && ax + aw + gap > bx
                && ay < by + bh + gap && ay + ah + gap > by;
        }
    }

    std::vector<UiWorldAnchorScreen> ResolveWorldAnchors(
        const float viewProj[16], float vpW, float vpH,
        const std::vector<UiWorldAnchorPose>& poses,
        float minGapPx)
    {
        struct Item
        {
            UiWorldAnchorPose pose;
            UiWorldAnchorScreen screen;
        };
        std::vector<Item> items;
        items.reserve(poses.size());
        for (const auto& pose : poses)
        {
            Item it;
            it.pose = pose;
            it.screen.nodeId = pose.nodeId;
            it.screen.visible = false;
            it.screen.alpha = FadeAlpha(pose);
            if (auto sp = ProjectWorldToScreen(viewProj, vpW, vpH, pose.worldX, pose.worldY, pose.worldZ))
            {
                it.screen.leaderX = sp->x;
                it.screen.leaderY = sp->y;
                it.screen.x = sp->x - pose.contentW * 0.5f;
                it.screen.y = sp->y - pose.contentH - 8.f; // 默认头顶
                it.screen.depth = sp->depth;
                it.screen.visible = it.screen.alpha > 0.05f;
            }
            items.push_back(std::move(it));
        }

        // 近（小 depth）优先占位。
        std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) {
            return a.screen.depth < b.screen.depth;
        });

        for (std::size_t i = 0; i < items.size(); ++i)
        {
            if (!items[i].screen.visible) continue;
            auto& A = items[i];
            for (int iter = 0; iter < 24; ++iter)
            {
                bool moved = false;
                for (std::size_t j = 0; j < i; ++j)
                {
                    auto& B = items[j];
                    if (!B.screen.visible) continue;
                    if (A.pose.avoidGroup != B.pose.avoidGroup) continue;
                    if (!Overlap(A.screen.x, A.screen.y, A.pose.contentW, A.pose.contentH,
                                 B.screen.x, B.screen.y, B.pose.contentW, B.pose.contentH, minGapPx))
                        continue;
                    // 推开：优先上移，再左右。
                    A.screen.y = B.screen.y - A.pose.contentH - minGapPx;
                    if (A.screen.y < 0.f)
                    {
                        A.screen.y = B.screen.y + B.pose.contentH + minGapPx;
                        A.screen.x = B.screen.x + B.pose.contentW + minGapPx;
                    }
                    moved = true;
                }
                if (!moved) break;
            }
            // 钳到视口
            A.screen.x = std::clamp(A.screen.x, 0.f, std::max(0.f, vpW - A.pose.contentW));
            A.screen.y = std::clamp(A.screen.y, 0.f, std::max(0.f, vpH - A.pose.contentH));
        }

        std::vector<UiWorldAnchorScreen> out;
        out.reserve(items.size());
        for (auto& it : items) out.push_back(std::move(it.screen));
        return out;
    }
}
