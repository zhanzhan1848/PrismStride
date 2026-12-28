#include "UiDocument.h"
#include "UiComponent.h"
#include "UiTheme.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>

namespace prism::ui
{
    namespace
    {
        // ================================================================================
        // 字符串工具
        // ================================================================================
        std::string_view Trim(std::string_view s)
        {
            while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' || s.front() == '\n'))
                s.remove_prefix(1);
            while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' || s.back() == '\n'))
                s.remove_suffix(1);
            return s;
        }

        std::string Lower(std::string_view s)
        {
            std::string r(s);
            for (char& c : r)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            return r;
        }

        /// 按任一分隔符切分并 Trim；空片段保留（让 "1,,2" 解析失败而非静默）。
        std::vector<std::string_view> Split(std::string_view s, std::string_view seps)
        {
            std::vector<std::string_view> out;
            size_t begin = 0;
            for (size_t i = 0; i <= s.size(); ++i)
            {
                if (i == s.size() || seps.find(s[i]) != std::string_view::npos)
                {
                    out.push_back(Trim(s.substr(begin, i - begin)));
                    begin = i + 1;
                }
            }
            return out;
        }

        std::string FormatFloat(float v)
        {
            char buf[40];
            std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
            return buf;
        }

        std::string FormatDouble(double v)
        {
            char buf[40];
            std::snprintf(buf, sizeof(buf), "%.17g", v);
            return buf;
        }

        // ================================================================================
        // 手写 JSON 解析器（无异常）
        // ================================================================================
        // 递归成员用 unique_ptr：clang + libstdc++15 不允许
        // vector<pair<string, Json>> 在 Json 尚未完整时实例化析构。
        struct Json
        {
            enum class Kind { Null, Bool, Num, Str, Arr, Obj };
            Kind kind = Kind::Null;
            bool b = false;
            double num = 0.0;
            std::string str;
            std::vector<std::unique_ptr<Json>> arr;
            std::vector<std::pair<std::string, std::unique_ptr<Json>>> obj;

            const Json* Find(std::string_view key) const
            {
                for (const auto& kv : obj)
                    if (kv.first == key) return kv.second.get();
                return nullptr;
            }
        };

        void AppendUtf8(std::string& out, std::uint32_t cp)
        {
            if (cp < 0x80) out.push_back(static_cast<char>(cp));
            else if (cp < 0x800)
            {
                out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            else if (cp < 0x10000)
            {
                out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
            else
            {
                out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
            }
        }

        class JsonParser
        {
        public:
            explicit JsonParser(std::string_view s) : s_(s) {}

            bool Parse(Json& out, std::string& error)
            {
                if (s_.size() >= 3 && static_cast<unsigned char>(s_[0]) == 0xEF
                    && static_cast<unsigned char>(s_[1]) == 0xBB && static_cast<unsigned char>(s_[2]) == 0xBF)
                    p_ = 3;
                SkipWs();
                if (!Value(out, 0)) { error = err_; return false; }
                SkipWs();
                if (p_ != s_.size()) { Fail("unexpected trailing characters"); error = err_; return false; }
                return true;
            }

        private:
            static constexpr int kMaxDepth = 64;

            bool Fail(const char* msg)
            {
                if (err_.empty())
                {
                    int line = 1, col = 1;
                    for (size_t i = 0; i < p_ && i < s_.size(); ++i)
                    {
                        if (s_[i] == '\n') { ++line; col = 1; }
                        else ++col;
                    }
                    err_ = std::string("JSON syntax error at line ") + std::to_string(line)
                         + ", column " + std::to_string(col) + ": " + msg;
                }
                return false;
            }

            void SkipWs()
            {
                while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
            }

            bool Literal(std::string_view lit)
            {
                if (s_.substr(p_, lit.size()) == lit) { p_ += lit.size(); return true; }
                return Fail("invalid literal");
            }

            bool Value(Json& out, int depth)
            {
                if (depth > kMaxDepth) return Fail("nesting too deep");
                if (p_ >= s_.size()) return Fail("unexpected end of input");
                const char c = s_[p_];
                switch (c)
                {
                case '{': return Object(out, depth);
                case '[': return Array(out, depth);
                case '"': out.kind = Json::Kind::Str; return String(out.str);
                case 't': out.kind = Json::Kind::Bool; out.b = true; return Literal("true");
                case 'f': out.kind = Json::Kind::Bool; out.b = false; return Literal("false");
                case 'n': out.kind = Json::Kind::Null; return Literal("null");
                default:
                    if (c == '-' || (c >= '0' && c <= '9')) return Number(out);
                    return Fail("unexpected character");
                }
            }

            bool Number(Json& out)
            {
                const size_t begin = p_;
                while (p_ < s_.size())
                {
                    const char c = s_[p_];
                    if ((c >= '0' && c <= '9') || c == '-' || c == '+' || c == '.' || c == 'e' || c == 'E') ++p_;
                    else break;
                }
                const std::string tok(s_.substr(begin, p_ - begin));
                char* end = nullptr;
                const double v = std::strtod(tok.c_str(), &end);
                if (tok.empty() || end != tok.c_str() + tok.size()) return Fail("invalid number");
                out.kind = Json::Kind::Num;
                out.num = v;
                return true;
            }

            bool Hex4(std::uint32_t& out)
            {
                if (p_ + 4 > s_.size()) return Fail("truncated \\u escape");
                std::uint32_t v = 0;
                for (int i = 0; i < 4; ++i)
                {
                    const char c = s_[p_ + i];
                    v <<= 4;
                    if (c >= '0' && c <= '9') v |= static_cast<std::uint32_t>(c - '0');
                    else if (c >= 'a' && c <= 'f') v |= static_cast<std::uint32_t>(c - 'a' + 10);
                    else if (c >= 'A' && c <= 'F') v |= static_cast<std::uint32_t>(c - 'A' + 10);
                    else return Fail("invalid \\u escape");
                }
                p_ += 4;
                out = v;
                return true;
            }

            bool String(std::string& out)
            {
                ++p_; // opening quote
                out.clear();
                while (true)
                {
                    if (p_ >= s_.size()) return Fail("unterminated string");
                    const char c = s_[p_++];
                    if (c == '"') return true;
                    if (static_cast<unsigned char>(c) < 0x20) return Fail("control character in string");
                    if (c != '\\') { out.push_back(c); continue; }
                    if (p_ >= s_.size()) return Fail("unterminated escape");
                    const char e = s_[p_++];
                    switch (e)
                    {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                    {
                        std::uint32_t cp = 0;
                        if (!Hex4(cp)) return false;
                        if (cp >= 0xD800 && cp <= 0xDBFF)
                        {
                            std::uint32_t lo = 0;
                            if (p_ + 2 <= s_.size() && s_[p_] == '\\' && s_[p_ + 1] == 'u')
                            {
                                p_ += 2;
                                if (!Hex4(lo)) return false;
                                if (lo < 0xDC00 || lo > 0xDFFF) return Fail("invalid surrogate pair");
                                cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                            }
                            else return Fail("lone high surrogate");
                        }
                        else if (cp >= 0xDC00 && cp <= 0xDFFF) return Fail("lone low surrogate");
                        AppendUtf8(out, cp);
                        break;
                    }
                    default: return Fail("invalid escape");
                    }
                }
            }

            bool Array(Json& out, int depth)
            {
                out.kind = Json::Kind::Arr;
                ++p_; // [
                SkipWs();
                if (p_ < s_.size() && s_[p_] == ']') { ++p_; return true; }
                while (true)
                {
                    out.arr.push_back(std::make_unique<Json>());
                    SkipWs();
                    if (!Value(*out.arr.back(), depth + 1)) return false;
                    SkipWs();
                    if (p_ >= s_.size()) return Fail("unterminated array");
                    if (s_[p_] == ',') { ++p_; continue; }
                    if (s_[p_] == ']') { ++p_; return true; }
                    return Fail("expected ',' or ']'");
                }
            }

            bool Object(Json& out, int depth)
            {
                out.kind = Json::Kind::Obj;
                ++p_; // {
                SkipWs();
                if (p_ < s_.size() && s_[p_] == '}') { ++p_; return true; }
                while (true)
                {
                    SkipWs();
                    if (p_ >= s_.size() || s_[p_] != '"') return Fail("expected string key");
                    std::string key;
                    if (!String(key)) return false;
                    SkipWs();
                    if (p_ >= s_.size() || s_[p_] != ':') return Fail("expected ':'");
                    ++p_;
                    SkipWs();
                    out.obj.emplace_back(std::move(key), std::make_unique<Json>());
                    if (!Value(*out.obj.back().second, depth + 1)) return false;
                    SkipWs();
                    if (p_ >= s_.size()) return Fail("unterminated object");
                    if (s_[p_] == ',') { ++p_; continue; }
                    if (s_[p_] == '}') { ++p_; return true; }
                    return Fail("expected ',' or '}'");
                }
            }

            std::string_view s_;
            size_t p_ = 0;
            std::string err_;
        };

        // ================================================================================
        // 布局键 <-> UiLayout
        // ================================================================================
        enum class KeyResult { NotLayoutKey, Ok, BadValue };

        bool ParseEnumFlexAlign(std::string_view v, FlexAlign& out)
        {
            const std::string s = Lower(v);
            if (s == "auto") out = FlexAlign::Auto;
            else if (s == "start" || s == "flex-start") out = FlexAlign::Start;
            else if (s == "center") out = FlexAlign::Center;
            else if (s == "end" || s == "flex-end") out = FlexAlign::End;
            else if (s == "stretch") out = FlexAlign::Stretch;
            else return false;
            return true;
        }

        /// width/height 类：数字或 "auto"（-1）。
        bool ParseSizeValue(std::string_view v, float& out)
        {
            if (Lower(v) == "auto") { out = -1.f; return true; }
            float f;
            if (!ParseUiFloat(v, f) || f < 0.f) return false;
            out = f;
            return true;
        }

        KeyResult ApplyLayoutKey(UiLayout& l, const std::string& key, const std::string& value)
        {
            auto bad = [] { return KeyResult::BadValue; };
            float f = 0.f;
            if (key == "layoutMode")
            {
                const std::string s = Lower(value);
                if (s == "auto") l.mode = UiLayoutMode::Auto;
                else if (s == "flow" || s == "flex") l.mode = UiLayoutMode::Flow;
                else if (s == "anchor") l.mode = UiLayoutMode::Anchor;
                else return bad();
            }
            else if (key == "flexDirection")
            {
                const std::string s = Lower(value);
                if (s == "row") l.direction = FlexDirection::Row;
                else if (s == "column") l.direction = FlexDirection::Column;
                else return bad();
            }
            else if (key == "justify" || key == "justifyContent")
            {
                const std::string s = Lower(value);
                if (s == "start" || s == "flex-start") l.justify = FlexJustify::Start;
                else if (s == "center") l.justify = FlexJustify::Center;
                else if (s == "end" || s == "flex-end") l.justify = FlexJustify::End;
                else if (s == "space-between") l.justify = FlexJustify::SpaceBetween;
                else if (s == "space-around") l.justify = FlexJustify::SpaceAround;
                else return bad();
            }
            else if (key == "alignItems")
            {
                FlexAlign a;
                if (!ParseEnumFlexAlign(value, a) || a == FlexAlign::Auto) return bad();
                l.alignItems = a;
            }
            else if (key == "alignSelf")
            {
                if (!ParseEnumFlexAlign(value, l.alignSelf)) return bad();
            }
            else if (key == "gap")
            {
                if (!ParseUiFloat(value, f) || f < 0.f) return bad();
                l.gap = f;
            }
            else if (key == "padding") { if (!ParseUiInsets(value, l.padding)) return bad(); }
            else if (key == "margin") { if (!ParseUiInsets(value, l.margin)) return bad(); }
            else if (key == "anchor") { if (!ParseUiAnchor(value, l.anchor)) return bad(); }
            else if (key == "pivot") { if (!ParseUiVec2(value, l.pivot)) return bad(); }
            else if (key == "offset") { if (!ParseUiVec2(value, l.offset)) return bad(); }
            else if (key == "width") { if (!ParseSizeValue(value, l.size.x)) return bad(); }
            else if (key == "height") { if (!ParseSizeValue(value, l.size.y)) return bad(); }
            else if (key == "minWidth") { if (!ParseUiFloat(value, f) || f < 0.f) return bad(); l.minSize.x = f; }
            else if (key == "minHeight") { if (!ParseUiFloat(value, f) || f < 0.f) return bad(); l.minSize.y = f; }
            else if (key == "maxWidth") { if (!ParseUiFloat(value, f)) return bad(); l.maxSize.x = f; }
            else if (key == "maxHeight") { if (!ParseUiFloat(value, f)) return bad(); l.maxSize.y = f; }
            else if (key == "grow" || key == "flexGrow")
            {
                if (!ParseUiFloat(value, f) || f < 0.f) return bad();
                l.grow = f;
            }
            else if (key == "shrink" || key == "flexShrink")
            {
                if (!ParseUiFloat(value, f) || f < 0.f) return bad();
                l.shrink = f;
            }
            else if (key == "wrap" || key == "flexWrap")
            {
                const std::string s = Lower(value);
                if (s == "wrap") l.wrap = true;
                else if (s == "nowrap") l.wrap = false;
                else if (!ParseUiBool(value, l.wrap)) return bad();
            }
            else if (key == "visible") { if (!ParseUiBool(value, l.visible)) return bad(); }
            else return KeyResult::NotLayoutKey;
            return KeyResult::Ok;
        }

        const char* AlignName(FlexAlign a)
        {
            switch (a)
            {
            case FlexAlign::Auto: return "auto";
            case FlexAlign::Start: return "start";
            case FlexAlign::Center: return "center";
            case FlexAlign::End: return "end";
            case FlexAlign::Stretch: return "stretch";
            }
            return "start";
        }

        std::string AnchorString(std::uint8_t a)
        {
            if (a == Anchor_Fill) return "fill";
            std::string s;
            auto add = [&](std::uint8_t bit, const char* n) {
                if (a & bit) { if (!s.empty()) s += '|'; s += n; }
            };
            add(Anchor_Left, "left");
            add(Anchor_Right, "right");
            add(Anchor_Top, "top");
            add(Anchor_Bottom, "bottom");
            add(Anchor_HCenter, "hcenter");
            add(Anchor_VCenter, "vcenter");
            return s.empty() ? "none" : s;
        }

        std::string InsetsString(const Insets& i)
        {
            return FormatFloat(i.left) + "," + FormatFloat(i.top) + "," + FormatFloat(i.right) + "," + FormatFloat(i.bottom);
        }

        /// 把与默认值不同的布局字段写成字符串键值（序列化到 properties）。
        void LayoutToProps(const UiLayout& l, std::map<std::string, std::string>& out)
        {
            const UiLayout d;
            if (l.mode != d.mode)
                out["layoutMode"] = l.mode == UiLayoutMode::Flow ? "flow" : (l.mode == UiLayoutMode::Anchor ? "anchor" : "auto");
            if (l.anchor != d.anchor) out["anchor"] = AnchorString(l.anchor);
            if (l.pivot.x != d.pivot.x || l.pivot.y != d.pivot.y)
                out["pivot"] = FormatFloat(l.pivot.x) + "," + FormatFloat(l.pivot.y);
            if (l.offset.x != 0.f || l.offset.y != 0.f)
                out["offset"] = FormatFloat(l.offset.x) + "," + FormatFloat(l.offset.y);
            if (l.size.x >= 0.f) out["width"] = FormatFloat(l.size.x);
            if (l.size.y >= 0.f) out["height"] = FormatFloat(l.size.y);
            if (l.minSize.x != 0.f) out["minWidth"] = FormatFloat(l.minSize.x);
            if (l.minSize.y != 0.f) out["minHeight"] = FormatFloat(l.minSize.y);
            if (l.maxSize.x > 0.f) out["maxWidth"] = FormatFloat(l.maxSize.x);
            if (l.maxSize.y > 0.f) out["maxHeight"] = FormatFloat(l.maxSize.y);
            if (!l.margin.IsZero()) out["margin"] = InsetsString(l.margin);
            if (!l.visible) out["visible"] = "false";
            if (l.direction != d.direction) out["flexDirection"] = "column";
            if (l.justify != d.justify)
            {
                static const char* kNames[] = { "start", "center", "end", "space-between", "space-around" };
                out["justify"] = kNames[static_cast<int>(l.justify)];
            }
            if (l.alignItems != d.alignItems) out["alignItems"] = AlignName(l.alignItems);
            if (!l.padding.IsZero()) out["padding"] = InsetsString(l.padding);
            if (l.gap != 0.f) out["gap"] = FormatFloat(l.gap);
            if (l.wrap) out["wrap"] = "true";
            if (l.grow != 0.f) out["grow"] = FormatFloat(l.grow);
            if (l.shrink != 1.f) out["shrink"] = FormatFloat(l.shrink);
            if (l.alignSelf != d.alignSelf) out["alignSelf"] = AlignName(l.alignSelf);
        }

        // ================================================================================
        // Json -> UiNode
        // ================================================================================
        bool ParseNodeType(const std::string& s, UiNodeType& out, bool& isStackPanel)
        {
            isStackPanel = false;
            if (s == "Panel") out = UiNodeType::Panel;
            else if (s == "Flex") out = UiNodeType::Flex;
            else if (s == "Text") out = UiNodeType::Text;
            else if (s == "Image") out = UiNodeType::Image;
            else if (s == "Button") out = UiNodeType::Button;
            else if (s == "Slider") out = UiNodeType::Slider;
            else if (s == "ProgressBar") out = UiNodeType::ProgressBar;
            else if (s == "WorldAnchor") out = UiNodeType::WorldAnchor;
            else if (s == "LineChart") out = UiNodeType::LineChart;
            else if (s == "Gauge") out = UiNodeType::Gauge;
            else if (s == "StatusBadge") out = UiNodeType::StatusBadge;
            else if (s == "TextInput") out = UiNodeType::TextInput;
            else if (s == "ComponentInstance") out = UiNodeType::ComponentInstance;
            else if (s == "StackPanel") { out = UiNodeType::Flex; isStackPanel = true; } // v1 别名
            else return false;
            return true;
        }

        /// 标量 / 标量数组 → 字符串。对象与嵌套数组不支持。
        bool JsonToText(const Json& v, std::string& out)
        {
            switch (v.kind)
            {
            case Json::Kind::Null: out.clear(); return true;
            case Json::Kind::Bool: out = v.b ? "true" : "false"; return true;
            case Json::Kind::Num: out = FormatDouble(v.num); return true;
            case Json::Kind::Str: out = v.str; return true;
            case Json::Kind::Arr:
            {
                out.clear();
                for (size_t i = 0; i < v.arr.size(); ++i)
                {
                    std::string part;
                    const Json& elem = *v.arr[i];
                    if (elem.kind == Json::Kind::Arr || elem.kind == Json::Kind::Obj) return false;
                    JsonToText(elem, part);
                    if (i) out += ',';
                    out += part;
                }
                return true;
            }
            case Json::Kind::Obj: return false;
            }
            return false;
        }

        bool ApplyKeyValues(UiNode& node, const Json& obj, bool layoutObject, std::string& error)
        {
            if (obj.kind != Json::Kind::Obj)
            {
                error = "node '" + node.id + "': '" + (layoutObject ? "layout" : "properties") + "' must be an object";
                return false;
            }
            for (const auto& kv : obj.obj)
            {
                std::string text;
                if (!JsonToText(*kv.second, text))
                {
                    error = "node '" + node.id + "': value of '" + kv.first + "' must be a scalar or array of scalars";
                    return false;
                }
                const KeyResult r = ApplyLayoutKey(node.layout, kv.first, text);
                if (r == KeyResult::BadValue)
                {
                    error = "node '" + node.id + "': invalid value '" + text + "' for layout key '" + kv.first + "'";
                    return false;
                }
                if (r == KeyResult::NotLayoutKey) node.properties[kv.first] = std::move(text);
            }
            return true;
        }

        bool ParseNode(const Json& j, UiNode& node, int depth, std::string& error)
        {
            if (depth > 48) { error = "node tree too deep"; return false; }
            if (j.kind != Json::Kind::Obj) { error = "node must be an object"; return false; }

            if (const Json* id = j.Find("id"))
            {
                if (id->kind != Json::Kind::Str) { error = "node 'id' must be a string"; return false; }
                node.id = id->str;
            }
            const Json* type = j.Find("type");
            if (!type || type->kind != Json::Kind::Str)
            {
                error = "node '" + node.id + "': missing string 'type'";
                return false;
            }
            bool stack = false;
            if (!ParseNodeType(type->str, node.type, stack))
            {
                error = "node '" + node.id + "': unknown node type '" + type->str + "'";
                return false;
            }
            if (stack) node.layout.direction = FlexDirection::Column;

            if (const Json* l = j.Find("layout"))
                if (!ApplyKeyValues(node, *l, true, error)) return false;
            if (const Json* p = j.Find("properties"))
                if (!ApplyKeyValues(node, *p, false, error)) return false;

            if (const Json* b = j.Find("bindings"))
            {
                if (b->kind != Json::Kind::Arr) { error = "node '" + node.id + "': 'bindings' must be an array"; return false; }
                for (const auto& ep : b->arr)
                {
                    const Json& e = *ep;
                    const Json* path = e.Find("path");
                    const Json* prop = e.Find("property");
                    if (e.kind != Json::Kind::Obj || !path || !prop
                        || path->kind != Json::Kind::Str || prop->kind != Json::Kind::Str)
                    {
                        error = "node '" + node.id + "': binding needs string 'path' and 'property'";
                        return false;
                    }
                    node.bindings.push_back({ path->str, prop->str });
                }
            }

            if (const Json* c = j.Find("children"))
            {
                if (c->kind != Json::Kind::Arr) { error = "node '" + node.id + "': 'children' must be an array"; return false; }
                node.children.resize(c->arr.size());
                for (size_t i = 0; i < c->arr.size(); ++i)
                    if (!ParseNode(*c->arr[i], node.children[i], depth + 1, error)) return false;
            }
            return true;
        }

        // ================================================================================
        // 序列化
        // ================================================================================
        void AppendJsonString(std::string& out, const std::string& s)
        {
            out.push_back('"');
            for (const char c : s)
            {
                switch (c)
                {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20)
                    {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
                        out += buf;
                    }
                    else out.push_back(c);
                }
            }
            out.push_back('"');
        }

        void Indent(std::string& out, int n) { out.append(static_cast<size_t>(n) * 2, ' '); }

        void WriteNode(std::string& out, const UiNode& n, int ind)
        {
            Indent(out, ind); out += "{\n";
            Indent(out, ind + 1); out += "\"id\": "; AppendJsonString(out, n.id); out += ",\n";
            Indent(out, ind + 1); out += "\"type\": "; AppendJsonString(out, UiNodeTypeName(n.type));

            std::map<std::string, std::string> props = n.properties;
            LayoutToProps(n.layout, props);
            if (!props.empty())
            {
                out += ",\n";
                Indent(out, ind + 1); out += "\"properties\": {\n";
                size_t i = 0;
                for (const auto& kv : props)
                {
                    Indent(out, ind + 2);
                    AppendJsonString(out, kv.first); out += ": "; AppendJsonString(out, kv.second);
                    out += (++i < props.size()) ? ",\n" : "\n";
                }
                Indent(out, ind + 1); out += "}";
            }
            if (!n.bindings.empty())
            {
                out += ",\n";
                Indent(out, ind + 1); out += "\"bindings\": [\n";
                for (size_t i = 0; i < n.bindings.size(); ++i)
                {
                    Indent(out, ind + 2); out += "{ \"path\": "; AppendJsonString(out, n.bindings[i].path);
                    out += ", \"property\": "; AppendJsonString(out, n.bindings[i].property);
                    out += (i + 1 < n.bindings.size()) ? " },\n" : " }\n";
                }
                Indent(out, ind + 1); out += "]";
            }
            if (!n.children.empty())
            {
                out += ",\n";
                Indent(out, ind + 1); out += "\"children\": [\n";
                for (size_t i = 0; i < n.children.size(); ++i)
                {
                    WriteNode(out, n.children[i], ind + 2);
                    out += (i + 1 < n.children.size()) ? ",\n" : "\n";
                }
                Indent(out, ind + 1); out += "]";
            }
            out += "\n";
            Indent(out, ind); out += "}";
        }

        // ---- Theme / ComponentLibrary（必须与 Json 同处第一匿名命名空间；
        // Linux clang+libstdc++ 在二次打开匿名命名空间里引用 Json 会报 incomplete type）----
        bool JsonScalarToString(const Json& v, std::string& out)
        {
            switch (v.kind)
            {
            case Json::Kind::Null: out.clear(); return true;
            case Json::Kind::Bool: out = v.b ? "true" : "false"; return true;
            case Json::Kind::Num: out = FormatDouble(v.num); return true;
            case Json::Kind::Str: out = v.str; return true;
            default: return false;
            }
        }

        bool ParseStringMap(const Json& obj, std::map<std::string, std::string>& out, std::string& error)
        {
            if (obj.kind != Json::Kind::Obj) { error = "expected object"; return false; }
            for (const auto& kv : obj.obj)
            {
                std::string val;
                if (!JsonScalarToString(*kv.second, val))
                {
                    error = "value for '" + kv.first + "' must be a scalar";
                    return false;
                }
                out[kv.first] = std::move(val);
            }
            return true;
        }

        bool ParseThemeImpl(std::string_view json, UiTheme& out, std::string& error)
        {
            Json root;
            std::string perr;
            if (!JsonParser(json).Parse(root, perr)) { error = perr; return false; }
            if (root.kind != Json::Kind::Obj) { error = "theme root must be a JSON object"; return false; }

            UiTheme theme;
            theme.schemaVersion = 1;
            if (const Json* v = root.Find("schemaVersion"))
            {
                if (v->kind != Json::Kind::Num) { error = "schemaVersion must be a number"; return false; }
                theme.schemaVersion = static_cast<int>(v->num);
            }
            if (theme.schemaVersion < 1 || theme.schemaVersion > kUiThemeSchemaVersion)
            {
                error = "unsupported theme schemaVersion " + std::to_string(theme.schemaVersion);
                return false;
            }
            if (const Json* n = root.Find("name"))
            {
                if (n->kind != Json::Kind::Str) { error = "'name' must be a string"; return false; }
                theme.name = n->str;
            }
            if (const Json* tok = root.Find("tokens"))
            {
                if (!ParseStringMap(*tok, theme.tokens, error))
                {
                    error = "tokens: " + error;
                    return false;
                }
            }
            if (const Json* roles = root.Find("roles"))
            {
                if (roles->kind != Json::Kind::Obj) { error = "'roles' must be an object"; return false; }
                for (const auto& kv : roles->obj)
                {
                    std::map<std::string, std::string> props;
                    if (!ParseStringMap(*kv.second, props, error))
                    {
                        error = "roles." + kv.first + ": " + error;
                        return false;
                    }
                    theme.roles[kv.first] = std::move(props);
                }
            }
            out = std::move(theme);
            return true;
        }

        bool ParseComponentLibraryImpl(std::string_view json, UiComponentLibrary& out, std::string& error)
        {
            Json root;
            std::string perr;
            if (!JsonParser(json).Parse(root, perr)) { error = perr; return false; }
            if (root.kind != Json::Kind::Obj) { error = "component library root must be a JSON object"; return false; }

            UiComponentLibrary lib;
            lib.schemaVersion = 1;
            if (const Json* v = root.Find("schemaVersion"))
            {
                if (v->kind != Json::Kind::Num) { error = "schemaVersion must be a number"; return false; }
                lib.schemaVersion = static_cast<int>(v->num);
            }
            if (lib.schemaVersion < 1 || lib.schemaVersion > kUiComponentLibSchemaVersion)
            {
                error = "unsupported component library schemaVersion " + std::to_string(lib.schemaVersion);
                return false;
            }
            const Json* comps = root.Find("components");
            if (!comps) { error = "missing 'components'"; return false; }
            if (comps->kind != Json::Kind::Obj) { error = "'components' must be an object"; return false; }
            for (const auto& kv : comps->obj)
            {
                UiNode tmpl;
                if (!ParseNode(*kv.second, tmpl, 0, error))
                {
                    error = "components." + kv.first + ": " + error;
                    return false;
                }
                lib.components[kv.first] = std::move(tmpl);
            }
            out = std::move(lib);
            return true;
        }

        bool ParseDocumentImpl(std::string_view json, UiDocument& out, std::string& error)
        {
            Json root;
            std::string perr;
            if (!JsonParser(json).Parse(root, perr)) { error = perr; return false; }
            if (root.kind != Json::Kind::Obj) { error = "document root must be a JSON object"; return false; }

            UiDocument doc;
            doc.schemaVersion = 1;
            if (const Json* v = root.Find("schemaVersion"))
            {
                if (v->kind != Json::Kind::Num || v->num != static_cast<double>(static_cast<int>(v->num)))
                {
                    error = "schemaVersion must be an integer";
                    return false;
                }
                doc.schemaVersion = static_cast<int>(v->num);
            }
            if (doc.schemaVersion < 1)
            {
                error = "invalid schemaVersion " + std::to_string(doc.schemaVersion);
                return false;
            }
            if (doc.schemaVersion > kUiSchemaVersion)
            {
                error = "schemaVersion " + std::to_string(doc.schemaVersion) + " exceeds supported "
                      + std::to_string(kUiSchemaVersion) + " - refusing to load (document must not be overwritten)";
                return false;
            }
            if (const Json* n = root.Find("name"))
            {
                if (n->kind != Json::Kind::Str) { error = "'name' must be a string"; return false; }
                doc.name = n->str;
            }
            if (const Json* th = root.Find("theme"))
            {
                if (th->kind != Json::Kind::Str) { error = "'theme' must be a string"; return false; }
                doc.theme = th->str;
            }
            if (const Json* comps = root.Find("components"))
            {
                if (comps->kind != Json::Kind::Obj) { error = "'components' must be an object"; return false; }
                for (const auto& kv : comps->obj)
                {
                    UiNode tmpl;
                    if (!ParseNode(*kv.second, tmpl, 0, error))
                    {
                        error = "components." + kv.first + ": " + error;
                        return false;
                    }
                    doc.components[kv.first] = std::move(tmpl);
                }
            }
            const Json* r = root.Find("root");
            if (!r) { error = "missing 'root'"; return false; }
            if (!ParseNode(*r, doc.root, 0, error)) return false;

            std::vector<std::string> verrs;
            if (!ValidateUiDocument(doc, verrs))
            {
                error = verrs.front();
                return false;
            }
            out = std::move(doc);
            return true;
        }
    } // namespace

    // ====================================================================================
    // 公共 API
    // ====================================================================================
    std::string UiNode::Prop(const std::string& key, std::string_view def) const
    {
        const auto it = properties.find(key);
        return it == properties.end() ? std::string(def) : it->second;
    }

    const char* UiNodeTypeName(UiNodeType t)
    {
        switch (t)
        {
        case UiNodeType::Panel: return "Panel";
        case UiNodeType::Flex: return "Flex";
        case UiNodeType::Text: return "Text";
        case UiNodeType::Image: return "Image";
        case UiNodeType::Button: return "Button";
        case UiNodeType::Slider: return "Slider";
        case UiNodeType::ProgressBar: return "ProgressBar";
        case UiNodeType::WorldAnchor: return "WorldAnchor";
        case UiNodeType::LineChart: return "LineChart";
        case UiNodeType::Gauge: return "Gauge";
        case UiNodeType::StatusBadge: return "StatusBadge";
        case UiNodeType::TextInput: return "TextInput";
        case UiNodeType::ComponentInstance: return "ComponentInstance";
        }
        return "Panel";
    }

    bool ParseUiFloat(std::string_view s, float& out)
    {
        const std::string t(Trim(s));
        if (t.empty()) return false;
        char* end = nullptr;
        const double v = std::strtod(t.c_str(), &end);
        if (end != t.c_str() + t.size()) return false;
        const float f = static_cast<float>(v);
        if (!IsFiniteF(f)) return false;
        out = f;
        return true;
    }

    bool ParseUiBool(std::string_view s, bool& out)
    {
        const std::string t = Lower(Trim(s));
        if (t == "true" || t == "1") { out = true; return true; }
        if (t == "false" || t == "0") { out = false; return true; }
        return false;
    }

    bool ParseUiColor(std::string_view s, ColorRGBA& out)
    {
        s = Trim(s);
        if (s.empty() || s[0] != '#') return false;
        s.remove_prefix(1);
        auto hex = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return -1;
        };
        int v[8];
        size_t n = s.size();
        if (n != 3 && n != 6 && n != 8) return false;
        for (size_t i = 0; i < n; ++i)
        {
            v[i] = hex(s[i]);
            if (v[i] < 0) return false;
        }
        if (n == 3)
        {
            out = { v[0] * 17 / 255.f, v[1] * 17 / 255.f, v[2] * 17 / 255.f, 1.f };
            return true;
        }
        out.r = static_cast<float>(v[0] * 16 + v[1]) / 255.f;
        out.g = static_cast<float>(v[2] * 16 + v[3]) / 255.f;
        out.b = static_cast<float>(v[4] * 16 + v[5]) / 255.f;
        out.a = n == 8 ? static_cast<float>(v[6] * 16 + v[7]) / 255.f : 1.f;
        return true;
    }

    bool ParseUiVec2(std::string_view s, Vec2& out)
    {
        const auto parts = Split(s, ", ");
        std::vector<std::string_view> p;
        for (auto v : parts) if (!v.empty()) p.push_back(v);   // "1, 2" 允许逗号+空格
        float x, y;
        if (p.size() == 1 && ParseUiFloat(p[0], x)) { out = { x, x }; return true; }
        if (p.size() == 2 && ParseUiFloat(p[0], x) && ParseUiFloat(p[1], y)) { out = { x, y }; return true; }
        return false;
    }

    bool ParseUiInsets(std::string_view s, Insets& out)
    {
        const auto parts = Split(s, ", ");
        std::vector<std::string_view> p;
        for (auto v : parts) if (!v.empty()) p.push_back(v);
        float f[4];
        if (p.size() != 1 && p.size() != 2 && p.size() != 4) return false;
        for (size_t i = 0; i < p.size(); ++i)
            if (!ParseUiFloat(p[i], f[i])) return false;
        if (p.size() == 1) out = { f[0], f[0], f[0], f[0] };
        else if (p.size() == 2) out = { f[0], f[1], f[0], f[1] };   // 水平, 垂直
        else out = { f[0], f[1], f[2], f[3] };                       // 左, 上, 右, 下
        return true;
    }

    bool ParseUiAnchor(std::string_view s, std::uint8_t& out)
    {
        std::uint8_t bits = 0;
        bool any = false;
        for (std::string_view tok : Split(s, "|, "))
        {
            if (tok.empty()) continue;
            const std::string t = Lower(tok);
            any = true;
            if (t == "left") bits |= Anchor_Left;
            else if (t == "right") bits |= Anchor_Right;
            else if (t == "top") bits |= Anchor_Top;
            else if (t == "bottom") bits |= Anchor_Bottom;
            else if (t == "hcenter") bits |= Anchor_HCenter;
            else if (t == "vcenter") bits |= Anchor_VCenter;
            else if (t == "center") bits |= Anchor_Center;
            else if (t == "fill" || t == "stretch") bits |= Anchor_Fill;
            else if (t == "none") {}
            else return false;
        }
        if (!any) return false;
        out = bits;
        return true;
    }

    bool ValidateUiDocument(const UiDocument& doc, std::vector<std::string>& errors)
    {
        const size_t before = errors.size();
        std::set<std::string> ids;
        ForEachNode(doc.root, [&](const UiNode& n) {
            if (n.id.empty()) errors.push_back(std::string("node without id (type=") + UiNodeTypeName(n.type) + ")");
            else if (!ids.insert(n.id).second) errors.push_back("duplicate node id: " + n.id);
        });
        return errors.size() == before;
    }

    bool ParseUiDocument(std::string_view json, UiDocument& out, std::string& error)
    {
        return ParseDocumentImpl(json, out, error);
    }

    std::string SerializeUiDocument(const UiDocument& doc)
    {
        std::string out = "{\n  \"schemaVersion\": " + std::to_string(kUiSchemaVersion) + ",\n  \"name\": ";
        AppendJsonString(out, doc.name);
        out += ",\n  \"root\":\n";
        WriteNode(out, doc.root, 1);
        out += "\n}\n";
        return out;
    }

    bool ApplyUiLayoutProperty(UiLayout& layout, const std::string& key, const std::string& value)
    {
        return ApplyLayoutKey(layout, key, value) == KeyResult::Ok;
    }

    bool ParseUiTheme(std::string_view json, UiTheme& out, std::string& error)
    {
        return ParseThemeImpl(json, out, error);
    }

    bool ParseUiComponentLibrary(std::string_view json, UiComponentLibrary& out, std::string& error)
    {
        return ParseComponentLibraryImpl(json, out, error);
    }
}
