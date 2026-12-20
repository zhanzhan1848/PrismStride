#pragma once
#include "UiTypes.h"
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace prism::ui
{
    struct UiGlyphQuad
    {
        float x0 = 0.f, y0 = 0.f, x1 = 0.f, y1 = 0.f;
        float u0 = 0.f, v0 = 0.f, u1 = 0.f, v1 = 0.f;
        int page = 0;
        bool placeholder = false;
    };

    /// 按需动态字形图集：优先 stb_truetype；无 TTF 时用内置 5x7 ASCII 位图回退（CI 零字体文件）。
    class UiFontAtlas
    {
    public:
        static constexpr int kPageSize = 512;

        UiFontAtlas();
        ~UiFontAtlas();

        UiFontAtlas(const UiFontAtlas&) = delete;
        UiFontAtlas& operator=(const UiFontAtlas&) = delete;

        /// 从内存加载 TTF/OTF。失败返回 false（仍可用内置回退）。
        bool LoadFromMemory(const std::uint8_t* data, int size, std::string& error);
        bool LoadFromFile(const char* path, std::string& error);
        /// 尝试加载当前平台的系统默认中英文字体（已加载 TrueType 时直接返回 true）。
        bool LoadSystemDefaultFont();

        bool HasTrueType() const { return stb_fontinfo_ != nullptr; }

        /// 测量文本（物理像素）。maxWidthPx<=0 表示不换行。
        Vec2 MeasureText(std::string_view utf8, float pixelHeight, float maxWidthPx = 0.f) const;

        /// 取出绘字形；缺失码点 → placeholder 方框 + 可选诊断。
        bool GetGlyphQuad(char32_t cp, float pixelHeight, float penX, float penY,
                          UiGlyphQuad& out, UiDiagnostic* diag = nullptr) const;

        int PageCount() const { return static_cast<int>(pages_.size()); }
        const std::uint8_t* PagePixels(int page) const;
        int PageWidth(int page) const { (void)page; return kPageSize; }
        int PageHeight(int page) const { (void)page; return kPageSize; }

        /// 推进笔：返回下一 penX；换行时由调用方处理。
        float Advance(char32_t cp, float pixelHeight) const;

        static bool DecodeUtf8(std::string_view utf8, size_t& i, char32_t& cp);

    private:
        struct GlyphKey
        {
            char32_t cp = 0;
            int px = 0;
            bool operator==(const GlyphKey& o) const { return cp == o.cp && px == o.px; }
        };
        struct GlyphKeyHash
        {
            size_t operator()(const GlyphKey& k) const
            {
                return static_cast<size_t>(k.cp) * 131u + static_cast<size_t>(k.px);
            }
        };
        struct GlyphEntry
        {
            int page = 0;
            int x = 0, y = 0, w = 0, h = 0;
            float advance = 0.f;
            float xoff = 0.f, yoff = 0.f;
            bool placeholder = false;
        };

        GlyphEntry* EnsureGlyph(char32_t cp, int px) const;
        GlyphEntry BakePlaceholder(char32_t cp, int px) const;
        GlyphEntry BakeStb(char32_t cp, int px) const;
        GlyphEntry BakeBuiltin(char32_t cp, int px) const;

        mutable void* stb_fontinfo_ = nullptr; // stbtt_fontinfo*
        std::vector<std::uint8_t> ttf_copy_;
        mutable std::vector<std::vector<std::uint8_t>> pages_;
        mutable int pack_x_ = 1, pack_y_ = 1, pack_row_h_ = 0;
        mutable std::unordered_map<GlyphKey, GlyphEntry, GlyphKeyHash> cache_;
    };
}
