#include "UiRuntime.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace prism::ui
{
    namespace
    {
        void SetPathLeaf(UiBindingContext& root, std::string_view path, std::string value)
        {
            if (path.empty()) return;
            std::vector<std::string> segs;
            std::size_t start = 0;
            while (start < path.size())
            {
                const std::size_t dot = path.find('.', start);
                if (dot == std::string_view::npos)
                {
                    segs.emplace_back(path.substr(start));
                    break;
                }
                segs.emplace_back(path.substr(start, dot - start));
                start = dot + 1;
            }
            if (segs.empty()) return;
            UiBindingContext* cur = &root;
            for (std::size_t i = 0; i + 1 < segs.size(); ++i)
                cur = &cur->Child(segs[i]);
            auto& leaf = cur->Child(segs.back());
            leaf = UiBindingContext::MakeString(std::move(value));
        }
    }

    bool UiRuntime::LoadDocumentJson(std::string_view json, std::string& error)
    {
        UiDocument parsed;
        if (!ParseUiDocument(json, parsed, error))
            return false;
        return LoadDocument(std::move(parsed), error);
    }

    bool UiRuntime::ExpandComponentsInPlace(std::string& error)
    {
        const auto exp = ExpandUiComponents(doc_, component_lib_);
        for (const auto& d : exp.diagnostics)
            diags_.push_back(d);
        if (!exp.ok)
        {
            error = exp.diagnostics.empty() ? "component expand failed" : exp.diagnostics.front().message;
            return false;
        }
        // 展开后重新校验 ID
        std::vector<std::string> errs;
        if (!ValidateUiDocument(doc_, errs))
        {
            error = errs.empty() ? "validate after expand failed" : errs.front();
            return false;
        }
        return true;
    }

    bool UiRuntime::LoadDocument(UiDocument doc, std::string& error)
    {
        std::vector<std::string> errs;
        if (!ValidateUiDocument(doc, errs))
        {
            error = errs.empty() ? "validate failed" : errs.front();
            return false;
        }
        doc_ = std::move(doc);
        input_.Reset();
        diags_.clear();
        pending_click_.clear();
        overrides_.clear();
        events_.clear();
        layout_dirty_ = true;
        draw_dirty_ = true;
        has_last_vp_ = false;
        if (!ExpandComponentsInPlace(error))
            return false;
        RebuildBindings();
        return true;
    }

    void UiRuntime::RebuildBindings()
    {
        // 保留非绑定诊断之外：绑定诊断每次重算。
        std::vector<UiDiagnostic> kept;
        for (const auto& d : diags_)
            if (d.code != "binding.missing" && d.code != "binding.ok")
                kept.push_back(d);
        diags_.swap(kept);

        const auto applied = ApplyUiBindings(doc_, has_context_ ? &context_ : nullptr);
        overrides_ = std::move(applied.overrides);
        for (const auto& d : applied.diagnostics)
        {
            if (d.code == "binding.missing")
                diags_.push_back(d);
        }
        if (applied.layoutDirty) layout_dirty_ = true;
        if (applied.drawDirty || applied.appliedMissing > 0) draw_dirty_ = true;
        // 无绑定时仍允许纯静态绘制。
        if (overrides_.empty() && !has_context_)
            draw_dirty_ = true;
    }

    void UiRuntime::SetBindingContext(UiBindingContext ctx)
    {
        context_ = std::move(ctx);
        has_context_ = true;
        RebuildBindings();
    }

    void UiRuntime::ClearBindingContext()
    {
        context_ = {};
        has_context_ = false;
        overrides_.clear();
        layout_dirty_ = true;
        draw_dirty_ = true;
        RebuildBindings();
    }

    void UiRuntime::SetBindingLeaf(std::string_view path, std::string value)
    {
        if (!has_context_)
        {
            context_ = UiBindingContext::MakeTable();
            has_context_ = true;
        }
        SetPathLeaf(context_, path, std::move(value));
        RebuildBindings();
    }

    const std::string& UiRuntime::EffectiveProp(const UiNode& node, const std::string& key,
                                                const std::string& def) const
    {
        // 1) 绑定覆盖 2) 节点自身（含实例局部覆盖）3) 主题 role 4) def
        auto oit = overrides_.find(node.id);
        if (oit != overrides_.end())
        {
            auto pit = oit->second.find(key);
            if (pit != oit->second.end())
                return pit->second;
        }
        if (node.HasProp(key))
            return node.Prop(key, def);
        if (has_theme_)
        {
            if (const std::string* themed = TryThemeRoleProp(theme_, node.type, key))
                return *themed;
        }
        return node.Prop(key, def);
    }

    void UiRuntime::SetTheme(UiTheme theme)
    {
        theme_ = std::move(theme);
        std::vector<UiDiagnostic> td;
        ResolveUiTheme(theme_, td);
        for (const auto& d : td) diags_.push_back(d);
        has_theme_ = true;
        draw_dirty_ = true;
        layout_dirty_ = true;
    }

    void UiRuntime::ClearTheme()
    {
        theme_ = {};
        has_theme_ = false;
        draw_dirty_ = true;
        layout_dirty_ = true;
    }

    bool UiRuntime::LoadThemeFile(const char* path, std::string& error)
    {
        UiTheme t;
        if (!LoadUiThemeFile(path, t, error)) return false;
        SetTheme(std::move(t));
        return true;
    }

    void UiRuntime::SetComponentLibrary(UiComponentLibrary lib)
    {
        component_lib_ = std::move(lib);
    }

    void UiRuntime::ClearComponentLibrary()
    {
        component_lib_ = {};
    }

    bool UiRuntime::LoadComponentLibraryFile(const char* path, std::string& error)
    {
        UiComponentLibrary lib;
        if (!LoadUiComponentLibraryFile(path, lib, error)) return false;
        MergeUiComponentLibrary(component_lib_, lib);
        return true;
    }

    void UiRuntime::SetViewProjection(const float viewProjColMajor[16])
    {
        if (!viewProjColMajor) return;
        std::memcpy(view_proj_.data(), viewProjColMajor, sizeof(float) * 16);
        has_view_proj_ = true;
        draw_dirty_ = true;
    }

    void UiRuntime::SetWorldAnchorPose(const UiNodeId& id, float wx, float wy, float wz, float distance)
    {
        UiWorldAnchorPose& p = world_poses_[id];
        p.nodeId = id;
        p.worldX = wx;
        p.worldY = wy;
        p.worldZ = wz;
        p.distance = distance;
        draw_dirty_ = true;
        layout_dirty_ = true; // 屏幕矩形变化
    }

    void UiRuntime::ClearWorldAnchorPoses()
    {
        world_poses_.clear();
        world_screens_.clear();
        draw_dirty_ = true;
    }

    void UiRuntime::SetChartSamples(const UiNodeId& id, const float* samples, std::uint32_t count)
    {
        auto& buf = chart_samples_[id];
        buf.clear();
        if (samples && count)
            buf.assign(samples, samples + count);
        draw_dirty_ = true;
    }

    void UiRuntime::DrawTextInRect(const UiNode& node, const Rect& r, const std::string& text)
    {
        float fs = 16.f;
        ParseUiFloat(EffectiveProp(node, "fontSize", "16"), fs);
        fs *= last_vp_.contentScale;
        ColorRGBA tc{ 1, 1, 1, 1 };
        if (node.HasProp("color") || (overrides_.count(node.id) && overrides_.at(node.id).count("color")))
            ParseUiColor(EffectiveProp(node, "color", ""), tc);
        float penX = r.x + 4.f * last_vp_.contentScale;
        float penY = r.y + fs;
        size_t i = 0;
        while (i < text.size())
        {
            char32_t cp = 0;
            if (!UiFontAtlas::DecodeUtf8(text, i, cp)) break;
            if (cp == U'\n')
            {
                penX = r.x + 4.f * last_vp_.contentScale;
                penY += fs * 1.2f;
                continue;
            }
            UiGlyphQuad q;
            UiDiagnostic diag;
            fonts_.GetGlyphQuad(cp, fs, penX, penY, q, &diag);
            if (q.placeholder && !diag.code.empty())
            {
                diag.nodeId = node.id;
                diags_.push_back(diag);
            }
            draw_.AddGlyph(q, tc, node.id);
            penX += fonts_.Advance(cp, fs);
        }
    }

    void UiRuntime::ResolveAndPlaceWorldAnchors()
    {
        world_screens_.clear();
        if (!has_view_proj_) return;
        std::vector<UiWorldAnchorPose> poses;
        auto collect = [&](auto&& self, const UiNode& n) -> void {
            if (n.type == UiNodeType::WorldAnchor)
            {
                UiWorldAnchorPose pose;
                pose.nodeId = n.id;
                auto it = world_poses_.find(n.id);
                if (it != world_poses_.end()) pose = it->second;
                else
                {
                    ParseUiFloat(EffectiveProp(n, "worldX", "0"), pose.worldX);
                    ParseUiFloat(EffectiveProp(n, "worldY", "0"), pose.worldY);
                    ParseUiFloat(EffectiveProp(n, "worldZ", "0"), pose.worldZ);
                    pose.nodeId = n.id;
                }
                float w = 120.f, h = 32.f;
                ParseUiFloat(EffectiveProp(n, "width", "120"), w);
                ParseUiFloat(EffectiveProp(n, "height", "32"), h);
                pose.contentW = w * last_vp_.contentScale;
                pose.contentH = h * last_vp_.contentScale;
                int grp = 0;
                float gf = 0.f;
                if (ParseUiFloat(EffectiveProp(n, "avoidGroup", "0"), gf)) grp = static_cast<int>(gf);
                pose.avoidGroup = grp;
                poses.push_back(pose);
            }
            for (const auto& c : n.children) self(self, c);
        };
        collect(collect, doc_.root);
        world_screens_ = ResolveWorldAnchors(view_proj_.data(), last_vp_.widthPx, last_vp_.heightPx, poses, 4.f);
        for (const auto& s : world_screens_)
        {
            if (!s.visible) continue;
            Rect r;
            r.x = s.x;
            r.y = s.y;
            // 尺寸取自 poses 匹配
            for (const auto& p : poses)
            {
                if (p.nodeId == s.nodeId)
                {
                    r.w = p.contentW;
                    r.h = p.contentH;
                    break;
                }
            }
            layout_.rects[s.nodeId] = r;
            layout_.order.push_back(s.nodeId);
        }
    }

    void UiRuntime::BuildDrawForNode(const UiNode& node)
    {
        if (!node.layout.visible) return;
        auto it = layout_.rects.find(node.id);
        if (it == layout_.rects.end()) return;
        const Rect& r = it->second;

        ColorRGBA bg{ 0, 0, 0, 0 };
        if (node.HasProp("background") || (overrides_.count(node.id) && overrides_.at(node.id).count("background")))
            ParseUiColor(EffectiveProp(node, "background", ""), bg);

        const UiWidgetState* st = input_.State(node.id);
        const bool hovered = st && st->hovered;
        const bool pressed = st && st->pressed;
        const bool focused = st && st->focused;
        const bool disabled = st && st->disabled;

        if (node.type == UiNodeType::Button)
        {
            ColorRGBA c = bg.a > 0.f ? bg : ColorRGBA{ 0.2f, 0.45f, 0.85f, 1.f };
            if (disabled) c = { 0.35f, 0.35f, 0.35f, 1.f };
            else if (pressed) { c.r *= 0.7f; c.g *= 0.7f; c.b *= 0.7f; }
            else if (hovered) { c.r = std::min(1.f, c.r * 1.15f); c.g = std::min(1.f, c.g * 1.15f); c.b = std::min(1.f, c.b * 1.15f); }
            draw_.AddRect(r, c, 4.f, node.id);
        }
        else if (node.type == UiNodeType::TextInput)
        {
            ColorRGBA field = bg.a > 0.f ? bg : ColorRGBA{ 0.12f, 0.13f, 0.16f, 0.95f };
            if (disabled) field = { 0.25f, 0.25f, 0.25f, 0.9f };
            draw_.AddRect(r, field, 3.f, node.id);
        }
        else if (node.type == UiNodeType::Panel || node.type == UiNodeType::Flex)
        {
            if (bg.a > 0.f)
                draw_.AddRect(r, bg, 0.f, node.id);
        }
        else if (node.type == UiNodeType::ProgressBar || node.type == UiNodeType::Slider)
        {
            ColorRGBA track = bg.a > 0.f ? bg : ColorRGBA{ 0.15f, 0.15f, 0.15f, 1.f };
            draw_.AddRect(r, track, 2.f, node.id);
            float minV = 0.f, maxV = 1.f, value = 0.f;
            ParseUiFloat(EffectiveProp(node, "min", "0"), minV);
            ParseUiFloat(EffectiveProp(node, "max", "1"), maxV);
            ParseUiFloat(EffectiveProp(node, "value", "0"), value);
            if (st && (st->pressed || st->value != 0.f))
                value = st->value;
            float t = (maxV > minV) ? (value - minV) / (maxV - minV) : 0.f;
            if (t < 0.f) t = 0.f;
            if (t > 1.f) t = 1.f;
            Rect fill = r;
            fill.w = r.w * t;
            ColorRGBA fillC{ 0.2f, 0.8f, 0.35f, 1.f };
            if (node.HasProp("fill") || (overrides_.count(node.id) && overrides_.at(node.id).count("fill")))
                ParseUiColor(EffectiveProp(node, "fill", ""), fillC);
            draw_.AddRect(fill, fillC, 2.f, node.id);
        }
        else if (node.type == UiNodeType::Image)
        {
            const std::string& path = EffectiveProp(node, "image", "");
            ColorRGBA tint{ 1.f, 1.f, 1.f, 1.f };
            if (node.HasProp("tint") || (overrides_.count(node.id) && overrides_.at(node.id).count("tint")))
                ParseUiColor(EffectiveProp(node, "tint", "#FFFFFFFF"), tint);
            else if (node.HasProp("color") || (overrides_.count(node.id) && overrides_.at(node.id).count("color")))
                ParseUiColor(EffectiveProp(node, "color", "#FFFFFFFF"), tint);

            if (path.empty())
            {
                draw_.AddRect(r, ColorRGBA{ 1.f, 0.f, 1.f, 0.35f }, 0.f, node.id);
                UiDiagnostic d;
                d.severity = UiDiagnostic::Severity::Warning;
                d.code = "image.missing";
                d.nodeId = node.id;
                d.message = "image path empty or missing";
                diags_.push_back(d);
            }
            else
            {
                const int slot = images_.LoadOrGet(path.c_str());
                if (slot < 0)
                {
                    draw_.AddRect(r, ColorRGBA{ 0.4f, 0.4f, 0.45f, 1.f }, 0.f, node.id);
                    UiDiagnostic d;
                    d.severity = UiDiagnostic::Severity::Warning;
                    d.code = "image.load_failed";
                    d.nodeId = node.id;
                    d.message = "image '" + path + "' not found or decode failed";
                    diags_.push_back(d);
                }
                else
                {
                    const int srcW = images_.Width(slot);
                    const int srcH = images_.Height(slot);
                    const std::string& nine = EffectiveProp(node, "nineSlice", "");
                    Insets borders{};
                    if (!nine.empty() && ParseUiInsets(nine, borders)
                        && (borders.left > 0.f || borders.top > 0.f
                            || borders.right > 0.f || borders.bottom > 0.f))
                    {
                        const float scale = has_last_vp_ ? std::max(1.f, last_vp_.contentScale) : 1.f;
                        draw_.AddNineSlice(r, slot, srcW, srcH,
                                           borders.left, borders.top, borders.right, borders.bottom,
                                           scale, tint, node.id);
                    }
                    else
                    {
                        draw_.AddImage(r, slot, 0.f, 0.f, 1.f, 1.f, tint, node.id);
                    }
                }
            }
        }

        if (node.type == UiNodeType::Text || node.type == UiNodeType::Button
            || node.type == UiNodeType::TextInput)
        {
            std::string text = EffectiveProp(node, "text", "");
            if (node.type == UiNodeType::TextInput && st && !st->text.empty())
                text = st->text;
            DrawTextInRect(node, r, text);
        }

        if (focused && (node.type == UiNodeType::Button || node.type == UiNodeType::Slider
                        || node.type == UiNodeType::TextInput))
        {
            // 焦点环：四边线（S2 视觉可辨，无独立 stroke 原语）
            ColorRGBA ring{ 1.f, 0.85f, 0.2f, 1.f };
            ParseUiColor(EffectiveProp(node, "focusColor", ""), ring);
            const float t = 2.f * std::max(1.f, last_vp_.contentScale);
            draw_.AddLine({ r.x, r.y }, { r.x + r.w, r.y }, ring, t, node.id);
            draw_.AddLine({ r.x + r.w, r.y }, { r.x + r.w, r.y + r.h }, ring, t, node.id);
            draw_.AddLine({ r.x + r.w, r.y + r.h }, { r.x, r.y + r.h }, ring, t, node.id);
            draw_.AddLine({ r.x, r.y + r.h }, { r.x, r.y }, ring, t, node.id);
        }

        if (node.type == UiNodeType::StatusBadge)
        {
            ColorRGBA badge = bg.a > 0.f ? bg : ColorRGBA{ 0.85f, 0.2f, 0.15f, 1.f };
            draw_.AddRect(r, badge, 3.f, node.id);
            DrawTextInRect(node, r, EffectiveProp(node, "text", "ALERT"));
        }
        else if (node.type == UiNodeType::LineChart)
        {
            ColorRGBA track = bg.a > 0.f ? bg : ColorRGBA{ 0.1f, 0.1f, 0.12f, 0.9f };
            draw_.AddRect(r, track, 2.f, node.id);
            std::vector<float> samples;
            auto it = chart_samples_.find(node.id);
            if (it != chart_samples_.end() && !it->second.empty())
                samples = it->second;
            else
            {
                // properties "samples"="0.1,0.4,0.8"
                const std::string& raw = EffectiveProp(node, "samples", "");
                std::size_t start = 0;
                while (start < raw.size())
                {
                    const std::size_t comma = raw.find(',', start);
                    const std::string part = raw.substr(start, comma == std::string::npos ? std::string::npos : comma - start);
                    float f = 0.f;
                    if (ParseUiFloat(part, f)) samples.push_back(f);
                    if (comma == std::string::npos) break;
                    start = comma + 1;
                }
            }
            if (samples.size() >= 2)
            {
                float minV = samples[0], maxV = samples[0];
                for (float s : samples) { minV = std::min(minV, s); maxV = std::max(maxV, s); }
                if (maxV - minV < 1e-5f) { minV -= 1.f; maxV += 1.f; }
                ColorRGBA line{ 0.3f, 0.85f, 1.f, 1.f };
                if (node.HasProp("color")) ParseUiColor(EffectiveProp(node, "color", ""), line);
                const float pad = 4.f * last_vp_.contentScale;
                for (std::size_t i = 1; i < samples.size(); ++i)
                {
                    const float t0 = static_cast<float>(i - 1) / static_cast<float>(samples.size() - 1);
                    const float t1 = static_cast<float>(i) / static_cast<float>(samples.size() - 1);
                    const float y0 = r.y + r.h - pad - (samples[i - 1] - minV) / (maxV - minV) * (r.h - 2.f * pad);
                    const float y1 = r.y + r.h - pad - (samples[i] - minV) / (maxV - minV) * (r.h - 2.f * pad);
                    draw_.AddLine({ r.x + pad + t0 * (r.w - 2.f * pad), y0 },
                                  { r.x + pad + t1 * (r.w - 2.f * pad), y1 },
                                  line, 2.f, node.id);
                }
            }
        }
        else if (node.type == UiNodeType::Gauge)
        {
            ColorRGBA track = bg.a > 0.f ? bg : ColorRGBA{ 0.15f, 0.15f, 0.15f, 1.f };
            draw_.AddRect(r, track, 4.f, node.id);
            float minV = 0.f, maxV = 1.f, value = 0.f;
            ParseUiFloat(EffectiveProp(node, "min", "0"), minV);
            ParseUiFloat(EffectiveProp(node, "max", "1"), maxV);
            ParseUiFloat(EffectiveProp(node, "value", "0"), value);
            float t = (maxV > minV) ? (value - minV) / (maxV - minV) : 0.f;
            t = std::clamp(t, 0.f, 1.f);
            Rect fill = r;
            fill.w = r.w * t;
            ColorRGBA fillC{ 0.95f, 0.7f, 0.15f, 1.f };
            if (node.HasProp("fill")) ParseUiColor(EffectiveProp(node, "fill", ""), fillC);
            draw_.AddRect(fill, fillC, 4.f, node.id);
            DrawTextInRect(node, r, EffectiveProp(node, "text", FormatBindingNumber(value)));
        }
        else if (node.type == UiNodeType::WorldAnchor)
        {
            ColorRGBA card = bg.a > 0.f ? bg : ColorRGBA{ 0.12f, 0.14f, 0.18f, 0.92f };
            draw_.AddRect(r, card, 4.f, node.id);
            // 引导线：标注底边中点 → 投影原点
            for (const auto& s : world_screens_)
            {
                if (s.nodeId != node.id || !s.visible) continue;
                draw_.AddLine({ r.x + r.w * 0.5f, r.y + r.h }, { s.leaderX, s.leaderY },
                              ColorRGBA{ 1.f, 1.f, 1.f, s.alpha * 0.7f }, 1.5f, node.id);
                break;
            }
            DrawTextInRect(node, r, EffectiveProp(node, "text", node.id));
        }

        for (const UiNode& c : node.children)
            BuildDrawForNode(c);
    }

    void UiRuntime::RebuildDrawOnly()
    {
        // 去掉上一帧绘制类诊断（保留 binding.missing）。
        std::vector<UiDiagnostic> kept;
        for (const auto& d : diags_)
            if (d.code == "binding.missing" || d.code == "binding.ok")
                kept.push_back(d);
        diags_.swap(kept);
        draw_.Clear();
        BuildDrawForNode(doc_.root);
        ++draw_pass_count_;
        draw_dirty_ = false;
    }

    void UiRuntime::LayoutAndBuild(const UiLayoutViewport& vp)
    {
        const bool vpChanged = !has_last_vp_
            || last_vp_.widthPx != vp.widthPx
            || last_vp_.heightPx != vp.heightPx
            || last_vp_.contentScale != vp.contentScale;
        last_vp_ = vp;
        has_last_vp_ = true;

        if (vpChanged || layout_dirty_ || layout_.rects.empty())
        {
            // 布局属性绑定：写回 UiLayout 后再排版（不改持久 properties 字符串表）。
            if (!overrides_.empty())
            {
                auto applyLayoutOverrides = [&](auto&& self, UiNode& n) -> void {
                    auto oit = overrides_.find(n.id);
                    if (oit != overrides_.end())
                    {
                        for (const auto& [k, v] : oit->second)
                        {
                            if (IsUiLayoutProperty(k))
                                ApplyUiLayoutProperty(n.layout, k, v);
                        }
                    }
                    for (auto& c : n.children) self(self, c);
                };
                applyLayoutOverrides(applyLayoutOverrides, doc_.root);
            }
            layout_ = LayoutUiDocument(doc_, vp);
            ResolveAndPlaceWorldAnchors();
            input_.ClearHiddenInteractions(layout_);
            ++layout_pass_count_;
            layout_dirty_ = false;
            draw_dirty_ = true;
        }
        else if (has_view_proj_ && !world_poses_.empty())
        {
            ResolveAndPlaceWorldAnchors();
            draw_dirty_ = true;
        }

        if (draw_dirty_ || vpChanged)
            RebuildDrawOnly();
    }

    bool UiRuntime::ProcessPointer(const UiPointerEvent& ev)
    {
        const UiInputResult r = input_.Process(doc_, layout_, ev);
        if (!r.clickedId.empty())
        {
            pending_click_ = r.clickedId;
            UiRuntimeEvent e;
            e.nodeId = r.clickedId;
            e.type = "click";
            events_.push_back(std::move(e));
        }
        if (r.visualChanged)
            draw_dirty_ = true;
        for (const auto& d : r.diagnostics)
            diags_.push_back(d);
        return r.consumed;
    }

    bool UiRuntime::MoveFocus(UiFocusDir dir)
    {
        if (!input_.MoveFocus(doc_, layout_, dir)) return false;
        draw_dirty_ = true;
        return true;
    }

    void UiRuntime::SetFocus(const UiNodeId& id)
    {
        input_.SetFocus(doc_, id);
        draw_dirty_ = true;
    }

    void UiRuntime::ClearFocus()
    {
        input_.ClearFocus();
        draw_dirty_ = true;
    }

    bool UiRuntime::ProcessTextInput(char32_t codepoint)
    {
        if (!input_.ProcessTextInput(doc_, codepoint)) return false;
        draw_dirty_ = true;
        return true;
    }

    bool UiRuntime::ProcessBackspace()
    {
        if (!input_.ProcessBackspace(doc_)) return false;
        draw_dirty_ = true;
        return true;
    }

    bool UiRuntime::MoveFocusGamepad(float axisX, float axisY)
    {
        if (!input_.MoveFocusGamepad(doc_, layout_, axisX, axisY)) return false;
        draw_dirty_ = true;
        return true;
    }

    UiNodeId UiRuntime::ConsumeClicked()
    {
        UiNodeId id = pending_click_;
        pending_click_.clear();
        return id;
    }

    bool UiRuntime::ConsumeEvent(UiRuntimeEvent& out)
    {
        if (events_.empty()) return false;
        out = std::move(events_.front());
        events_.pop_front();
        return true;
    }
}
