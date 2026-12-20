#include "ScriptStateAPI.h"

#include "Components/ScriptState.h"
#include "UI/UiEvaluator.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace
{
    void SplitDot(const char* path, std::vector<std::string>& out)
    {
        out.clear();
        if (!path || !*path) return;
        const char* start = path;
        for (const char* p = path;; ++p)
        {
            if (*p == '.' || *p == '\0')
            {
                out.emplace_back(start, p - start);
                if (*p == '\0') break;
                start = p + 1;
            }
        }
    }

    bool FormatStateValue(const prism::script::StateValue& v, std::string& out)
    {
        using Tag = prism::script::StateValue::Tag;
        switch (v.tag)
        {
        case Tag::Bool:
            out = prism::ui::FormatBindingBool(v.b);
            return true;
        case Tag::Number:
            out = prism::ui::FormatBindingNumber(v.n);
            return true;
        case Tag::String:
            out = v.s;
            return true;
        case Tag::Nil:
        case Tag::Table:
        default:
            return false;
        }
    }
}

EDITOR_INTERFACE std::uint32_t ScriptStateTryGetPath(const char* dot_path,
                                                     char* dst, std::uint32_t capacity)
{
    if (!dst || capacity == 0) return 0;
    dst[0] = '\0';
    if (!dot_path || !*dot_path) return 0;
    if (!prism::script::state().is_initialized()) return 0;

    std::vector<std::string> segs;
    SplitDot(dot_path, segs);
    if (segs.empty()) return 0;

    const prism::script::StateValue v = prism::script::state().get(segs);
    std::string formatted;
    if (!FormatStateValue(v, formatted)) return 0;

    const std::uint32_t n = static_cast<std::uint32_t>(formatted.size());
    const std::uint32_t copy = n < capacity - 1 ? n : capacity - 1;
    std::memcpy(dst, formatted.data(), copy);
    dst[copy] = '\0';
    return 1;
}
