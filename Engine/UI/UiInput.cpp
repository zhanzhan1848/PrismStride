#include "UiInput.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <vector>

namespace prism::ui
{
    void UiInputRouter::Reset()
    {
        states_.clear();
        pressed_id_.clear();
        hover_id_.clear();
        focus_id_.clear();
    }

    void UiInputRouter::SyncDisabled(const UiDocument& doc)
    {
        ForEachNode(doc.root, [&](const UiNode& n) {
            bool disabled = false;
            const std::string& en = n.Prop("enabled", "true");
            bool b = true;
            if (ParseUiBool(en, b)) disabled = !b;
            MutableState(n.id).disabled = disabled;
        });
    }

    void UiInputRouter::ClearHiddenInteractions(const UiLayoutResult& layout)
    {
        // Hiding a parent removes its entire subtree from the computed layout.
        if (!focus_id_.empty() && !layout.rects.count(focus_id_)) ClearFocus();
        if (!hover_id_.empty() && !layout.rects.count(hover_id_))
        {
            MutableState(hover_id_).hovered = false;
            hover_id_.clear();
        }
        if (!pressed_id_.empty() && !layout.rects.count(pressed_id_))
        {
            MutableState(pressed_id_).pressed = false;
            pressed_id_.clear();
        }
    }

    bool UiInputRouter::IsInteractive(UiNodeType t)
    {
        return t == UiNodeType::Button || t == UiNodeType::Slider || t == UiNodeType::TextInput;
    }

    bool UiInputRouter::IsFocusable(UiNodeType t)
    {
        return t == UiNodeType::Button || t == UiNodeType::Slider || t == UiNodeType::TextInput;
    }

    int UiInputRouter::FocusOrderOf(const UiNode& n)
    {
        float f = 0.f;
        if (!ParseUiFloat(n.Prop("focusOrder", ""), f))
            return std::numeric_limits<int>::max() / 4; // 未声明排后
        return static_cast<int>(f);
    }

    UiNodeId UiInputRouter::HitTest(const UiDocument& doc, const UiLayoutResult& layout, Vec2 pos) const
    {
        // 从后向前（后绘制 = 更上层）
        for (auto it = layout.order.rbegin(); it != layout.order.rend(); ++it)
        {
            const UiNodeId& id = *it;
            auto rectIt = layout.rects.find(id);
            if (rectIt == layout.rects.end()) continue;
            if (!rectIt->second.Contains(pos)) continue;

            // 查找节点类型
            const UiNode* found = nullptr;
            ForEachNode(doc.root, [&](const UiNode& n) {
                if (!found && n.id == id) found = &n;
            });
            if (!found || !found->layout.visible) continue;
            if (!IsInteractive(found->type)) continue;
            auto st = states_.find(id);
            if (st != states_.end() && st->second.disabled) continue;
            return id;
        }
        return {};
    }

    UiWidgetState& UiInputRouter::MutableState(const UiNodeId& id)
    {
        return states_[id];
    }

    const UiWidgetState* UiInputRouter::State(const UiNodeId& id) const
    {
        auto it = states_.find(id);
        return it == states_.end() ? nullptr : &it->second;
    }

    UiInputResult UiInputRouter::Process(const UiDocument& doc, const UiLayoutResult& layout,
                                         const UiPointerEvent& ev)
    {
        UiInputResult result;
        SyncDisabled(doc);

        const UiNodeId hit = HitTest(doc, layout, ev.pos);
        if (hover_id_ != hit)
        {
            if (!hover_id_.empty()) MutableState(hover_id_).hovered = false;
            if (!hit.empty()) MutableState(hit).hovered = true;
            hover_id_ = hit;
            result.visualChanged = true;
        }
        if (!hit.empty())
        {
            result.hitId = hit;
            result.consumed = true; // 命中交互控件即消费，禁止穿透
        }

        if (ev.phase == UiPointerPhase::Down && ev.button == 0)
        {
            if (!hit.empty())
            {
                pressed_id_ = hit;
                MutableState(hit).pressed = true;
                result.visualChanged = true;
                result.consumed = true;

                // Slider：按 x 比例写 value
                const UiNode* node = nullptr;
                ForEachNode(doc.root, [&](const UiNode& n) {
                    if (!node && n.id == hit) node = &n;
                });
                if (node && node->type == UiNodeType::Slider)
                {
                    auto rectIt = layout.rects.find(hit);
                    if (rectIt != layout.rects.end() && rectIt->second.w > 0.f)
                    {
                        float t = (ev.pos.x - rectIt->second.x) / rectIt->second.w;
                        if (t < 0.f) t = 0.f;
                        if (t > 1.f) t = 1.f;
                        float minV = 0.f, maxV = 1.f;
                        ParseUiFloat(node->Prop("min", "0"), minV);
                        ParseUiFloat(node->Prop("max", "1"), maxV);
                        MutableState(hit).value = minV + t * (maxV - minV);
                    }
                }
            }
            else
            {
                // 命中非交互 UI（Panel/Text）仍可选择消费——S1：仅交互控件消费，
                // 但半透明 HUD 背景若需拦截，可给 Panel 设 properties.blockInput=true
                const UiNodeId any = [&]() -> UiNodeId {
                    for (auto it = layout.order.rbegin(); it != layout.order.rend(); ++it)
                    {
                        auto rectIt = layout.rects.find(*it);
                        if (rectIt != layout.rects.end() && rectIt->second.Contains(ev.pos))
                            return *it;
                    }
                    return {};
                }();
                if (!any.empty())
                {
                    const UiNode* n = nullptr;
                    ForEachNode(doc.root, [&](const UiNode& node) {
                        if (!n && node.id == any) n = &node;
                    });
                    bool block = false;
                    if (n) ParseUiBool(n->Prop("blockInput", "false"), block);
                    if (block) result.consumed = true;
                }
            }
        }
        else if (ev.phase == UiPointerPhase::Up && ev.button == 0)
        {
            if (!pressed_id_.empty())
            {
                MutableState(pressed_id_).pressed = false;
                result.visualChanged = true;
                if (pressed_id_ == hit)
                {
                    result.clickedId = pressed_id_;
                    result.consumed = true;
                    SetFocus(doc, pressed_id_);
                }
                else
                {
                    // 移出后松开：仍消费 Up，避免穿透
                    result.consumed = true;
                }
                pressed_id_.clear();
            }
        }
        else if (ev.phase == UiPointerPhase::Move)
        {
            if (!pressed_id_.empty())
            {
                result.consumed = true;
                // 拖动 Slider
                const UiNode* node = nullptr;
                ForEachNode(doc.root, [&](const UiNode& n) {
                    if (!node && n.id == pressed_id_) node = &n;
                });
                if (node && node->type == UiNodeType::Slider)
                {
                    auto rectIt = layout.rects.find(pressed_id_);
                    if (rectIt != layout.rects.end() && rectIt->second.w > 0.f)
                    {
                        float t = (ev.pos.x - rectIt->second.x) / rectIt->second.w;
                        if (t < 0.f) t = 0.f;
                        if (t > 1.f) t = 1.f;
                        float minV = 0.f, maxV = 1.f;
                        ParseUiFloat(node->Prop("min", "0"), minV);
                        ParseUiFloat(node->Prop("max", "1"), maxV);
                        auto& value = MutableState(pressed_id_).value;
                        const float next = minV + t * (maxV - minV);
                        if (value != next) result.visualChanged = true;
                        value = next;
                    }
                }
            }
            else if (!hit.empty())
                result.consumed = true;
        }

        return result;
    }

    void UiInputRouter::ClearFocus()
    {
        if (!focus_id_.empty())
        {
            MutableState(focus_id_).focused = false;
            focus_id_.clear();
        }
    }

    void UiInputRouter::SetFocus(const UiDocument& doc, const UiNodeId& id)
    {
        (void)doc;
        if (id == focus_id_) return;
        ClearFocus();
        if (id.empty()) return;
        focus_id_ = id;
        MutableState(id).focused = true;
    }

    bool UiInputRouter::MoveFocus(const UiDocument& doc, const UiLayoutResult& layout, UiFocusDir dir)
    {
        struct Entry { UiNodeId id; int order; Rect rect; };
        std::vector<Entry> entries;
        ForEachNode(doc.root, [&](const UiNode& n) {
            if (!IsFocusable(n.type) || !n.layout.visible) return;
            auto st = states_.find(n.id);
            if (st != states_.end() && st->second.disabled) return;
            auto rit = layout.rects.find(n.id);
            if (rit == layout.rects.end()) return;
            entries.push_back({ n.id, FocusOrderOf(n), rit->second });
        });
        if (entries.empty()) return false;

        if (dir == UiFocusDir::Next || dir == UiFocusDir::Prev)
        {
            std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
                if (a.order != b.order) return a.order < b.order;
                return a.id < b.id;
            });
            int idx = 0;
            for (std::size_t i = 0; i < entries.size(); ++i)
                if (entries[i].id == focus_id_) { idx = static_cast<int>(i); break; }
            if (focus_id_.empty())
                idx = dir == UiFocusDir::Next ? -1 : 0;
            const int n = static_cast<int>(entries.size());
            const int next = dir == UiFocusDir::Next ? (idx + 1) % n : (idx - 1 + n) % n;
            SetFocus(doc, entries[static_cast<std::size_t>(next)].id);
            return true;
        }

        // 方向：在焦点中心沿轴找最近同向控件
        Rect cur{};
        bool have = false;
        for (const auto& e : entries)
            if (e.id == focus_id_) { cur = e.rect; have = true; break; }
        if (!have)
        {
            SetFocus(doc, entries.front().id);
            return true;
        }
        const float cx = cur.x + cur.w * 0.5f;
        const float cy = cur.y + cur.h * 0.5f;
        float best = 1e30f;
        UiNodeId bestId;
        for (const auto& e : entries)
        {
            if (e.id == focus_id_) continue;
            const float ex = e.rect.x + e.rect.w * 0.5f;
            const float ey = e.rect.y + e.rect.h * 0.5f;
            float dx = ex - cx, dy = ey - cy;
            bool ok = false;
            switch (dir)
            {
            case UiFocusDir::Left: ok = dx < -1.f && std::fabs(dy) <= std::fabs(dx); break;
            case UiFocusDir::Right: ok = dx > 1.f && std::fabs(dy) <= std::fabs(dx); break;
            case UiFocusDir::Up: ok = dy < -1.f && std::fabs(dx) <= std::fabs(dy); break;
            case UiFocusDir::Down: ok = dy > 1.f && std::fabs(dx) <= std::fabs(dy); break;
            default: break;
            }
            if (!ok) continue;
            const float d = dx * dx + dy * dy;
            if (d < best) { best = d; bestId = e.id; }
        }
        if (bestId.empty()) return false;
        SetFocus(doc, bestId);
        return true;
    }

    bool UiInputRouter::ProcessTextInput(const UiDocument& doc, char32_t codepoint)
    {
        if (focus_id_.empty() || codepoint == 0) return false;
        const UiNode* node = nullptr;
        ForEachNode(doc.root, [&](const UiNode& n) {
            if (!node && n.id == focus_id_) node = &n;
        });
        if (!node || node->type != UiNodeType::TextInput) return false;
        auto& st = MutableState(focus_id_);
        if (st.text.empty()) st.text = node->Prop("text", "");
        // UTF-8 encode
        char buf[5]{};
        if (codepoint < 0x80) { buf[0] = static_cast<char>(codepoint); }
        else if (codepoint < 0x800)
        {
            buf[0] = static_cast<char>(0xC0 | (codepoint >> 6));
            buf[1] = static_cast<char>(0x80 | (codepoint & 0x3F));
        }
        else if (codepoint < 0x10000)
        {
            buf[0] = static_cast<char>(0xE0 | (codepoint >> 12));
            buf[1] = static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F));
            buf[2] = static_cast<char>(0x80 | (codepoint & 0x3F));
        }
        else return true; // 消费但不写入四字节以上
        st.text += buf;
        return true;
    }

    bool UiInputRouter::ProcessBackspace(const UiDocument& doc)
    {
        if (focus_id_.empty()) return false;
        const UiNode* node = nullptr;
        ForEachNode(doc.root, [&](const UiNode& n) {
            if (!node && n.id == focus_id_) node = &n;
        });
        if (!node || node->type != UiNodeType::TextInput) return false;
        auto& st = MutableState(focus_id_);
        if (st.text.empty()) st.text = node->Prop("text", "");
        if (st.text.empty()) return true;
        // 删一个 UTF-8 码点
        std::size_t i = st.text.size();
        do { --i; } while (i > 0 && (static_cast<unsigned char>(st.text[i]) & 0xC0) == 0x80);
        st.text.erase(i);
        return true;
    }

    bool UiInputRouter::MoveFocusGamepad(const UiDocument& doc, const UiLayoutResult& layout,
                                         float axisX, float axisY)
    {
        // S2 预留：阈值死区映射到方向键语义。
        constexpr float kDead = 0.5f;
        if (std::fabs(axisX) < kDead && std::fabs(axisY) < kDead) return false;
        if (std::fabs(axisX) >= std::fabs(axisY))
            return MoveFocus(doc, layout, axisX > 0.f ? UiFocusDir::Right : UiFocusDir::Left);
        return MoveFocus(doc, layout, axisY > 0.f ? UiFocusDir::Down : UiFocusDir::Up);
    }
}
