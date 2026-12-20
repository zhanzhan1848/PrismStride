#include "UiLayoutEngine.h"

#include <algorithm>
#include <cmath>

namespace prism::ui
{
    namespace
    {
        float ClampSize(float v, float minV, float maxV)
        {
            if (!IsFiniteF(v) || v < 0.f) v = 0.f;
            if (v < minV) v = minV;
            if (maxV > 0.f && v > maxV) v = maxV;
            return v;
        }

        float PivotX(const UiLayout& L)
        {
            if (L.pivot.x >= 0.f) return L.pivot.x;
            if (L.anchor & Anchor_HCenter) return 0.5f;
            if (L.anchor & Anchor_Right) return 1.f;
            return 0.f;
        }
        float PivotY(const UiLayout& L)
        {
            if (L.pivot.y >= 0.f) return L.pivot.y;
            if (L.anchor & Anchor_VCenter) return 0.5f;
            if (L.anchor & Anchor_Bottom) return 1.f;
            return 0.f;
        }

        bool UsesFlow(const UiNode& parent, const UiNode& child)
        {
            if (child.layout.mode == UiLayoutMode::Anchor) return false;
            if (child.layout.mode == UiLayoutMode::Flow) return true;
            return parent.type == UiNodeType::Flex;
        }

        float DefaultContentW(const UiNode& n, float scale)
        {
            if (n.layout.size.x >= 0.f) return n.layout.size.x * scale;
            // 粗估：Text/Button 按字数；Slider/Progress 默认宽度。
            if (n.type == UiNodeType::Text || n.type == UiNodeType::Button)
            {
                const std::string& t = n.Prop("text", "");
                float fs = 16.f;
                ParseUiFloat(n.Prop("fontSize", "16"), fs);
                return std::max(8.f, static_cast<float>(t.size()) * fs * 0.6f * scale);
            }
            if (n.type == UiNodeType::Slider || n.type == UiNodeType::ProgressBar
                || n.type == UiNodeType::LineChart || n.type == UiNodeType::Gauge)
                return 160.f * scale;
            if (n.type == UiNodeType::Image)
                return 64.f * scale;
            if (n.type == UiNodeType::StatusBadge || n.type == UiNodeType::TextInput)
                return 96.f * scale;
            if (n.type == UiNodeType::WorldAnchor)
                return 120.f * scale;
            return 0.f;
        }

        float DefaultContentH(const UiNode& n, float scale)
        {
            if (n.layout.size.y >= 0.f) return n.layout.size.y * scale;
            float fs = 16.f;
            ParseUiFloat(n.Prop("fontSize", "16"), fs);
            if (n.type == UiNodeType::Text || n.type == UiNodeType::Button)
                return std::max(8.f, fs * 1.4f * scale);
            if (n.type == UiNodeType::Slider || n.type == UiNodeType::TextInput) return 24.f * scale;
            if (n.type == UiNodeType::ProgressBar || n.type == UiNodeType::StatusBadge) return 20.f * scale;
            if (n.type == UiNodeType::LineChart || n.type == UiNodeType::Gauge) return 80.f * scale;
            if (n.type == UiNodeType::WorldAnchor) return 32.f * scale;
            if (n.type == UiNodeType::Image) return 64.f * scale;
            return 0.f;
        }

        struct Ctx
        {
            float scale = 1.f;
            UiLayoutResult* out = nullptr;
        };

        void LayoutNode(const UiNode& node, Rect parentContent, const Ctx& ctx);

        void LayoutFlexChildren(const UiNode& node, Rect content, const Ctx& ctx)
        {
            const float scale = ctx.scale;
            const bool row = node.layout.direction == FlexDirection::Row;
            const float gap = node.layout.gap * scale;

            struct Item
            {
                const UiNode* n = nullptr;
                float main = 0.f;
                float cross = 0.f;
                float grow = 0.f;
                float shrink = 0.f;
                float marginMain0 = 0.f;
                float marginMain1 = 0.f;
                float marginCross0 = 0.f;
                float marginCross1 = 0.f;
            };
            std::vector<Item> items;
            items.reserve(node.children.size());

            for (const UiNode& c : node.children)
            {
                if (!c.layout.visible) continue;
                if (!UsesFlow(node, c)) continue;
                Item it;
                it.n = &c;
                it.grow = c.layout.grow;
                it.shrink = c.layout.shrink;
                const float mw = c.layout.margin.left * scale;
                const float mt = c.layout.margin.top * scale;
                const float mr = c.layout.margin.right * scale;
                const float mb = c.layout.margin.bottom * scale;
                if (row)
                {
                    it.marginMain0 = mw; it.marginMain1 = mr;
                    it.marginCross0 = mt; it.marginCross1 = mb;
                    it.main = DefaultContentW(c, scale);
                    it.cross = DefaultContentH(c, scale);
                    if (c.layout.size.x >= 0.f) it.main = c.layout.size.x * scale;
                    if (c.layout.size.y >= 0.f) it.cross = c.layout.size.y * scale;
                }
                else
                {
                    it.marginMain0 = mt; it.marginMain1 = mb;
                    it.marginCross0 = mw; it.marginCross1 = mr;
                    it.main = DefaultContentH(c, scale);
                    it.cross = DefaultContentW(c, scale);
                    if (c.layout.size.y >= 0.f) it.main = c.layout.size.y * scale;
                    if (c.layout.size.x >= 0.f) it.cross = c.layout.size.x * scale;
                }
                it.main = ClampSize(it.main,
                                    (row ? c.layout.minSize.x : c.layout.minSize.y) * scale,
                                    (row ? c.layout.maxSize.x : c.layout.maxSize.y) * scale);
                items.push_back(it);
            }

            const float mainSize = row ? content.w : content.h;
            float used = 0.f;
            float growSum = 0.f;
            float shrinkSum = 0.f;
            for (size_t i = 0; i < items.size(); ++i)
            {
                used += items[i].marginMain0 + items[i].main + items[i].marginMain1;
                if (i + 1 < items.size()) used += gap;
                growSum += std::max(0.f, items[i].grow);
                shrinkSum += std::max(0.f, items[i].shrink) * items[i].main;
            }
            float free = mainSize - used;
            if (free > 0.f && growSum > 0.f)
            {
                for (Item& it : items)
                    if (it.grow > 0.f)
                        it.main += free * (it.grow / growSum);
            }
            else if (free < 0.f && shrinkSum > 0.f)
            {
                const float need = -free;
                for (Item& it : items)
                {
                    if (it.shrink <= 0.f || it.main <= 0.f) continue;
                    const float share = (it.shrink * it.main) / shrinkSum;
                    it.main = std::max(0.f, it.main - need * share);
                }
            }

            // 重新算 used（grow/shrink 后）用于 justify
            used = 0.f;
            for (size_t i = 0; i < items.size(); ++i)
            {
                used += items[i].marginMain0 + items[i].main + items[i].marginMain1;
                if (i + 1 < items.size()) used += gap;
            }
            free = mainSize - used;
            float cursor = row ? content.x : content.y;
            float between = 0.f;
            switch (node.layout.justify)
            {
            case FlexJustify::Start: break;
            case FlexJustify::Center: cursor += free * 0.5f; break;
            case FlexJustify::End: cursor += free; break;
            case FlexJustify::SpaceBetween:
                if (items.size() > 1) between = free / static_cast<float>(items.size() - 1);
                break;
            case FlexJustify::SpaceAround:
                if (!items.empty())
                {
                    between = free / static_cast<float>(items.size());
                    cursor += between * 0.5f;
                }
                break;
            }

            const float crossSize = row ? content.h : content.w;
            for (size_t i = 0; i < items.size(); ++i)
            {
                Item& it = items[i];
                cursor += it.marginMain0;
                FlexAlign align = it.n->layout.alignSelf;
                if (align == FlexAlign::Auto) align = node.layout.alignItems;

                float cross = it.cross;
                float crossPos;
                const float crossAvail = crossSize - it.marginCross0 - it.marginCross1;
                if (align == FlexAlign::Stretch && (row ? it.n->layout.size.y < 0.f : it.n->layout.size.x < 0.f))
                    cross = std::max(0.f, crossAvail);
                switch (align)
                {
                case FlexAlign::End:
                    crossPos = (row ? content.y : content.x) + it.marginCross0 + (crossAvail - cross);
                    break;
                case FlexAlign::Center:
                    crossPos = (row ? content.y : content.x) + it.marginCross0 + (crossAvail - cross) * 0.5f;
                    break;
                case FlexAlign::Stretch:
                case FlexAlign::Start:
                case FlexAlign::Auto:
                default:
                    crossPos = (row ? content.y : content.x) + it.marginCross0;
                    break;
                }

                Rect childBox;
                if (row)
                {
                    childBox.x = cursor;
                    childBox.y = crossPos;
                    childBox.w = it.main;
                    childBox.h = cross;
                }
                else
                {
                    childBox.x = crossPos;
                    childBox.y = cursor;
                    childBox.w = cross;
                    childBox.h = it.main;
                }
                LayoutNode(*it.n, childBox, ctx);
                cursor += it.main + it.marginMain1;
                if (i + 1 < items.size()) cursor += gap + between;
            }

            // Anchor 子节点（相对本容器 content）
            for (const UiNode& c : node.children)
            {
                if (!c.layout.visible) continue;
                if (UsesFlow(node, c)) continue;
                LayoutNode(c, content, ctx);
            }
        }

        void LayoutAnchorChild(const UiNode& node, Rect parentContent, const Ctx& ctx)
        {
            const float scale = ctx.scale;
            float w = DefaultContentW(node, scale);
            float h = DefaultContentH(node, scale);
            if (node.layout.size.x >= 0.f) w = node.layout.size.x * scale;
            if (node.layout.size.y >= 0.f) h = node.layout.size.y * scale;

            const std::uint8_t a = node.layout.anchor;
            if ((a & Anchor_Left) && (a & Anchor_Right) && node.layout.size.x < 0.f)
                w = std::max(0.f, parentContent.w - (node.layout.margin.Horizontal()) * scale);
            if ((a & Anchor_Top) && (a & Anchor_Bottom) && node.layout.size.y < 0.f)
                h = std::max(0.f, parentContent.h - (node.layout.margin.Vertical()) * scale);

            w = ClampSize(w, node.layout.minSize.x * scale, node.layout.maxSize.x * scale);
            h = ClampSize(h, node.layout.minSize.y * scale, node.layout.maxSize.y * scale);

            float ax = parentContent.x;
            float ay = parentContent.y;
            if (a & Anchor_HCenter) ax = parentContent.x + parentContent.w * 0.5f;
            else if (a & Anchor_Right) ax = parentContent.Right();
            else ax = parentContent.x; // left / none

            if (a & Anchor_VCenter) ay = parentContent.y + parentContent.h * 0.5f;
            else if (a & Anchor_Bottom) ay = parentContent.Bottom();
            else ay = parentContent.y;

            ax += node.layout.offset.x * scale;
            ay += node.layout.offset.y * scale;
            // margin：左/上增加，右/下减少锚点空间——简化为位移
            ax += node.layout.margin.left * scale;
            ay += node.layout.margin.top * scale;

            Rect box;
            box.w = w;
            box.h = h;
            box.x = ax - w * PivotX(node.layout);
            box.y = ay - h * PivotY(node.layout);
            LayoutNode(node, box, ctx);
        }

        void LayoutNode(const UiNode& node, Rect box, const Ctx& ctx)
        {
            if (!node.layout.visible) return;
            // 容器自身矩形
            ctx.out->rects[node.id] = box;
            ctx.out->order.push_back(node.id);

            const float scale = ctx.scale;
            Rect content = box;
            content.x += node.layout.padding.left * scale;
            content.y += node.layout.padding.top * scale;
            content.w = std::max(0.f, box.w - node.layout.padding.Horizontal() * scale);
            content.h = std::max(0.f, box.h - node.layout.padding.Vertical() * scale);

            if (node.type == UiNodeType::Flex)
            {
                LayoutFlexChildren(node, content, ctx);
                return;
            }

            // Panel / 其它：子节点默认锚点；声明 Flow 的仍按列堆叠（简易）
            bool anyFlow = false;
            for (const UiNode& c : node.children)
                if (c.layout.visible && UsesFlow(node, c)) { anyFlow = true; break; }

            if (anyFlow)
            {
                // 临时按 Column Flex 处理
                UiNode fake = node;
                fake.type = UiNodeType::Flex;
                fake.layout.direction = FlexDirection::Column;
                LayoutFlexChildren(fake, content, ctx);
            }
            else
            {
                for (const UiNode& c : node.children)
                {
                    if (!c.layout.visible) continue;
                    LayoutAnchorChild(c, content, ctx);
                }
            }
        }
    } // namespace

    UiLayoutResult LayoutUiDocument(const UiDocument& doc, const UiLayoutViewport& vp)
    {
        UiLayoutResult result;
        float scale = vp.contentScale;
        if (!IsFiniteF(scale) || scale <= 0.f) scale = 1.f;
        float w = vp.widthPx;
        float h = vp.heightPx;
        if (!IsFiniteF(w) || w < 1.f) w = 1.f;
        if (!IsFiniteF(h) || h < 1.f) h = 1.f;

        Rect rootBox{ 0.f, 0.f, w, h };
        // 安全区收缩根内容
        rootBox.x += vp.safeAreaDp.left * scale;
        rootBox.y += vp.safeAreaDp.top * scale;
        rootBox.w = std::max(0.f, w - (vp.safeAreaDp.left + vp.safeAreaDp.right) * scale);
        rootBox.h = std::max(0.f, h - (vp.safeAreaDp.top + vp.safeAreaDp.bottom) * scale);

        // 若根指定了尺寸/锚点，仍铺满视口（Player HUD 约定）
        Ctx ctx;
        ctx.scale = scale;
        ctx.out = &result;

        // 根节点：强制使用视口矩形（忽略根 margin 外漂）
        if (doc.root.layout.visible)
        {
            if (doc.root.type == UiNodeType::Flex)
            {
                result.rects[doc.root.id] = rootBox;
                result.order.push_back(doc.root.id);
                Rect content = rootBox;
                content.x += doc.root.layout.padding.left * scale;
                content.y += doc.root.layout.padding.top * scale;
                content.w = std::max(0.f, rootBox.w - doc.root.layout.padding.Horizontal() * scale);
                content.h = std::max(0.f, rootBox.h - doc.root.layout.padding.Vertical() * scale);
                LayoutFlexChildren(doc.root, content, ctx);
            }
            else
            {
                LayoutNode(doc.root, rootBox, ctx);
            }
        }
        return result;
    }
}
