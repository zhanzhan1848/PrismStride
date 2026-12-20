#pragma once
#include "UiTypes.h"
#include <cstdint>
#include <string>
#include <vector>

namespace prism::ui
{
    enum class UiDrawCmdType : std::uint8_t
    {
        Rect,
        Image,
        NineSlice,
        TextGlyph,
        Line,
    };

    struct UiDrawCmd
    {
        UiDrawCmdType type = UiDrawCmdType::Rect;
        std::uint32_t vtxOffset = 0;
        std::uint32_t idxOffset = 0;
        std::uint32_t idxCount = 0;
        int texturePage = -1;       ///< TextGlyph=字形页；Image/NineSlice=UiImageStore slot；-1=纯色
        std::uint32_t rgba = 0xFFFFFFFFu;
        float rounding = 0.f;
        Rect clip{};
        UiNodeId nodeId;
    };

    class UiDrawList
    {
    public:
        void Clear();
        void PushClipRect(Rect r);
        void PopClipRect();

        void AddRect(Rect r, ColorRGBA color, float rounding = 0.f, const UiNodeId& id = {});
        void AddLine(Vec2 a, Vec2 b, ColorRGBA color, float thickness = 1.f, const UiNodeId& id = {});
        void AddImage(Rect r, int texturePage, float u0, float v0, float u1, float v1,
                      ColorRGBA tint = {}, const UiNodeId& id = {});
        /// nineSlice：border* = 源图像素（驱动 UV）；destScale 缩放目标角区（通常=contentScale）。
        void AddNineSlice(Rect dest, int texturePage, int srcW, int srcH,
                          float borderL, float borderT, float borderR, float borderB,
                          float destScale = 1.f,
                          ColorRGBA tint = {}, const UiNodeId& id = {});
        void AddGlyph(const struct UiGlyphQuad& q, ColorRGBA color, const UiNodeId& id = {});

        const std::vector<UIVertex>& Vertices() const { return vtx_; }
        const std::vector<std::uint16_t>& Indices() const { return idx_; }
        const std::vector<UiDrawCmd>& Commands() const { return cmds_; }

    private:
        void EmitQuad(float x0, float y0, float x1, float y1,
                      float u0, float v0, float u1, float v1,
                      std::uint32_t rgba, UiDrawCmdType type, int page,
                      float rounding, const UiNodeId& id);

        std::vector<UIVertex> vtx_;
        std::vector<std::uint16_t> idx_;
        std::vector<UiDrawCmd> cmds_;
        std::vector<Rect> clip_stack_;
    };
}
