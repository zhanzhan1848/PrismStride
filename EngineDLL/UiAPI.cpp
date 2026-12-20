#include "UiAPI.h"

#include "Graphics/RenderPipeline/StandardRenderPipeline.h"
#include "UI/UiRuntime.h"
#include "UI/UiSoftwareRaster.h"
#include "Engine/Common/CoreLogStream.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>

namespace
{
    std::unique_ptr<prism::ui::UiRuntime> g_ui;
    std::unique_ptr<prism::ui::UiRuntime> g_play_hud;
    std::uint32_t g_layout_w = 1280;
    std::uint32_t g_layout_h = 720;
    std::uint32_t g_play_w = 1;
    std::uint32_t g_play_h = 1;
    std::uint64_t g_presented_pass = 0;

    prism::graphics::StandardRenderPipeline* GetPipeline()
    {
        auto* p = prism::graphics::RenderPipeline::Get();
        return p ? static_cast<prism::graphics::StandardRenderPipeline*>(p) : nullptr;
    }

    std::string ReadAll(const char* path, std::string& imageRoot)
    {
        if (!path) return {};
        const auto file = std::filesystem::u8path(path);
        std::ifstream f(file, std::ios::binary);
        if (!f) return {};
        const auto parent = file.parent_path().u8string();
        imageRoot.assign(reinterpret_cast<const char*>(parent.data()), parent.size());
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    std::unique_ptr<prism::ui::UiRuntime> CreateUiRuntime()
    {
        auto ui = std::make_unique<prism::ui::UiRuntime>();
        if (const char* envFont = std::getenv("PRIMAL_UI_FONT"); envFont && *envFont)
        {
            std::string fontErr;
            ui->Fonts().LoadFromFile(envFont, fontErr);
        }
        else if (const char* noSys = std::getenv("PRIMAL_UI_NO_SYSTEM_FONT");
                 !(noSys && std::strcmp(noSys, "1") == 0))
        {
            ui->Fonts().LoadSystemDefaultFont();
        }
        return ui;
    }

    void SetOverlay(prism::graphics::UiOverlayModule& overlay, prism::ui::UiRuntime* ui)
    {
        if (!ui || overlay.DrawList() != &ui->DrawList() || g_presented_pass != ui->DrawPassCount())
        {
            g_presented_pass = ui ? ui->DrawPassCount() : 0;
            overlay.SetDrawList(ui ? &ui->DrawList() : nullptr);
            overlay.SetFontAtlas(ui ? &ui->Fonts() : nullptr);
            overlay.SetImageStore(ui ? &ui->Images() : nullptr);
            overlay.PrepareCpuRaster();
        }
        // Vulkan and D3D12 consume queued texture copies at command-buffer Begin.
        // Publish the new raster before recording the first frame that samples it.
        if (overlay.HasContent()) overlay.UploadCpuImage();
    }
}

EDITOR_INTERFACE std::uint32_t UiLoadDocumentJson(const char* utf8_json)
{
    if (!utf8_json) return 0;
    if (!g_ui) g_ui = CreateUiRuntime();
    std::string err;
    if (!g_ui->LoadDocumentJson(utf8_json, err))
    {
        std::fprintf(stderr, "[UiAPI] LoadDocumentJson failed: %s\n", err.c_str());
        return 0;
    }
    return 1;
}

EDITOR_INTERFACE std::uint32_t UiPlayLoadDocumentJson(const char* utf8_json)
{
    if (!utf8_json || g_play_hud) return 0;
    auto hud = CreateUiRuntime();
    std::string error;
    if (!hud->LoadDocumentJson(utf8_json, error))
    {
        PRIMAL_LOG_STREAM(Error, "UI") << "Cannot load viewport Play HUD: " << error << std::endl;
        return 0;
    }
    g_play_hud = std::move(hud);
    return 1;
}

EDITOR_INTERFACE std::uint32_t UiPlayLoadDocumentFile(const char* path)
{
    std::string imageRoot;
    const auto json = ReadAll(path, imageRoot);
    if (json.empty() || !UiPlayLoadDocumentJson(json.c_str())) return 0;
    g_play_hud->AddImageSearchRoot(imageRoot);
    return 1;
}

EDITOR_INTERFACE void UiPlayUnloadDocument(void)
{
    if (!g_play_hud) return;
    if (auto* pipe = GetPipeline())
        if (auto* overlay = pipe->GetUiOverlayModule(); overlay && overlay->DrawList() == &g_play_hud->DrawList())
            SetOverlay(*overlay, nullptr);
    g_play_hud.reset();
}

EDITOR_INTERFACE void UiPlaySetBinding(const char* path, const char* utf8_value)
{
    if (g_play_hud && path && *path) g_play_hud->SetBindingLeaf(path, utf8_value ? utf8_value : "");
}

EDITOR_INTERFACE void UiPlayLayout(std::uint32_t width, std::uint32_t height, float content_scale)
{
    if (!g_play_hud) return;
    g_play_w = width;
    g_play_h = height;
    g_play_hud->LayoutAndBuild({static_cast<float>(width), static_cast<float>(height), content_scale});
}

EDITOR_INTERFACE std::uint32_t UiPlayPushOverlay(void)
{
    auto* pipe = GetPipeline();
    auto* overlay = pipe ? pipe->GetUiOverlayModule() : nullptr;
    if (!g_play_hud || !overlay) return 0;
    overlay->SetViewport(g_play_w, g_play_h);
    SetOverlay(*overlay, g_play_hud.get());
    return overlay->HasContent() ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiPlayProcessPointer(float x, float y, std::uint32_t phase,
                                                    char* clicked, std::uint32_t capacity)
{
    if (!g_play_hud || !clicked || !capacity) return 0;
    clicked[0] = '\0';
    using prism::ui::UiPointerPhase;
    const auto input = phase == 1 ? UiPointerPhase::Down : phase == 2 ? UiPointerPhase::Up : UiPointerPhase::Move;
    const bool consumed = g_play_hud->ProcessPointer({.phase = input, .pos = {x, y}});
    prism::ui::UiRuntimeEvent event;
    if (g_play_hud->ConsumeEvent(event))
    {
        const auto size = std::min<std::size_t>(event.nodeId.size(), capacity - 1);
        std::memcpy(clicked, event.nodeId.data(), size);
        clicked[size] = '\0';
    }
    return consumed ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiLoadDocumentFile(const char* path)
{
    std::string imageRoot;
    const auto json = ReadAll(path, imageRoot);
    if (json.empty())
    {
        std::fprintf(stderr, "[UiAPI] LoadDocumentFile missing/empty: %s\n", path ? path : "(null)");
        return 0;
    }
    const std::uint32_t ok = UiLoadDocumentJson(json.c_str());
    if (ok) g_ui->AddImageSearchRoot(imageRoot);
    return ok;
}

EDITOR_INTERFACE void UiUnloadDocument(void)
{
    if (!g_ui) return;
    if (auto* pipe = GetPipeline())
        if (auto* overlay = pipe->GetUiOverlayModule(); overlay && overlay->DrawList() == &g_ui->DrawList())
            SetOverlay(*overlay, nullptr);
    g_ui.reset();
}

EDITOR_INTERFACE std::uint32_t UiHasDocument(void)
{
    return g_ui ? 1u : 0u;
}

EDITOR_INTERFACE void UiLayout(std::uint32_t width_px, std::uint32_t height_px, float content_scale)
{
    if (!g_ui) return;
    g_layout_w = width_px > 0 ? width_px : 1u;
    g_layout_h = height_px > 0 ? height_px : 1u;
    prism::ui::UiLayoutViewport vp;
    vp.widthPx = static_cast<float>(g_layout_w);
    vp.heightPx = static_cast<float>(g_layout_h);
    vp.contentScale = content_scale > 0.f ? content_scale : 1.f;
    g_ui->LayoutAndBuild(vp);
    if (auto* pipe = GetPipeline(); pipe && !g_play_hud)
    {
        if (auto* overlay = pipe->GetUiOverlayModule())
            overlay->SetViewport(width_px, height_px);
    }
}

EDITOR_INTERFACE std::uint32_t UiProcessPointer(float x_px, float y_px, std::uint32_t phase, std::uint32_t button)
{
    if (!g_ui) return 0;
    prism::ui::UiPointerEvent ev;
    ev.pos = { x_px, y_px };
    ev.button = static_cast<int>(button);
    switch (phase)
    {
    case 1: ev.phase = prism::ui::UiPointerPhase::Down; break;
    case 2: ev.phase = prism::ui::UiPointerPhase::Up; break;
    default: ev.phase = prism::ui::UiPointerPhase::Move; break;
    }
    return g_ui->ProcessPointer(ev) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiConsumeClicked(char* dst, std::uint32_t capacity)
{
    if (!g_ui || !dst || capacity == 0) return 0;
    const auto id = g_ui->ConsumeClicked();
    if (id.empty())
    {
        dst[0] = '\0';
        return 0;
    }
    const std::uint32_t n = static_cast<std::uint32_t>(id.size());
    const std::uint32_t copy = n < capacity - 1 ? n : capacity - 1;
    std::memcpy(dst, id.data(), copy);
    dst[copy] = '\0';
    return copy;
}

EDITOR_INTERFACE std::uint32_t UiPushOverlay(void)
{
    if (!g_ui || g_play_hud) return 0;
    auto* pipe = GetPipeline();
    if (!pipe) return 0;
    auto* overlay = pipe->GetUiOverlayModule();
    if (!overlay) return 0;
    overlay->SetViewport(g_layout_w, g_layout_h);
    SetOverlay(*overlay, g_ui.get());
    return overlay->HasContent() ? 1u : 0u;
}

namespace
{
    void PrepareSoftwareRaster(prism::ui::UiSoftwareImage& img)
    {
        std::uint32_t w = g_layout_w ? g_layout_w : 1280u;
        std::uint32_t h = g_layout_h ? g_layout_h : 720u;
        if (auto* pipe = GetPipeline())
        {
            if (auto* overlay = pipe->GetUiOverlayModule())
            {
                if (overlay->Width() > 0 && overlay->Height() > 0)
                {
                    w = overlay->Width();
                    h = overlay->Height();
                }
            }
        }
        img.width = static_cast<int>(w);
        img.height = static_cast<int>(h);
        RasterizeUiDrawList(g_ui->DrawList(), img, 0x00000000u, &g_ui->Fonts(), &g_ui->Images());
    }
}

EDITOR_INTERFACE std::uint32_t UiDumpSoftwareRaster(const char* tga_path)
{
    if (!g_ui || !tga_path) return 0;
    prism::ui::UiSoftwareImage img;
    PrepareSoftwareRaster(img);
    return WriteTga(tga_path, img) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiDumpSoftwareRasterPng(const char* png_path)
{
    if (!g_ui || !png_path) return 0;
    prism::ui::UiSoftwareImage img;
    PrepareSoftwareRaster(img);
    return WritePng(png_path, img) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiSetBindingValue(const char* path, const char* utf8_value)
{
    if (!g_ui || !path || !*path) return 0;
    g_ui->SetBindingLeaf(path, utf8_value ? utf8_value : "");
    return 1;
}

EDITOR_INTERFACE void UiClearBindings(void)
{
    if (g_ui) g_ui->ClearBindingContext();
}

EDITOR_INTERFACE std::uint32_t UiConsumeEvent(char* type_dst, std::uint32_t type_cap,
                                              char* id_dst, std::uint32_t id_cap)
{
    if (!g_ui || !type_dst || type_cap == 0 || !id_dst || id_cap == 0) return 0;
    type_dst[0] = '\0';
    id_dst[0] = '\0';
    prism::ui::UiRuntimeEvent ev;
    if (!g_ui->ConsumeEvent(ev)) return 0;
    const auto copyStr = [](char* dst, std::uint32_t cap, const std::string& s) {
        const std::uint32_t n = static_cast<std::uint32_t>(s.size());
        const std::uint32_t copy = n < cap - 1 ? n : cap - 1;
        std::memcpy(dst, s.data(), copy);
        dst[copy] = '\0';
    };
    copyStr(type_dst, type_cap, ev.type);
    copyStr(id_dst, id_cap, ev.nodeId);
    return 1;
}

EDITOR_INTERFACE std::uint64_t UiLayoutPassCount(void)
{
    return g_ui ? g_ui->LayoutPassCount() : 0ull;
}

EDITOR_INTERFACE std::uint64_t UiDrawPassCount(void)
{
    return g_ui ? g_ui->DrawPassCount() : 0ull;
}

EDITOR_INTERFACE std::uint32_t UiSetViewProjection(const float* view_proj_16)
{
    if (!g_ui || !view_proj_16) return 0;
    g_ui->SetViewProjection(view_proj_16);
    return 1;
}

EDITOR_INTERFACE std::uint32_t UiSetWorldAnchorPose(const char* node_id,
                                                    float world_x, float world_y, float world_z,
                                                    float distance)
{
    if (!g_ui || !node_id || !*node_id) return 0;
    g_ui->SetWorldAnchorPose(node_id, world_x, world_y, world_z, distance);
    return 1;
}

EDITOR_INTERFACE void UiClearWorldAnchors(void)
{
    if (g_ui) g_ui->ClearWorldAnchorPoses();
}

EDITOR_INTERFACE std::uint32_t UiSetChartSamples(const char* node_id, const float* samples,
                                                 std::uint32_t count)
{
    if (!g_ui || !node_id || !*node_id) return 0;
    g_ui->SetChartSamples(node_id, samples, count);
    return 1;
}

EDITOR_INTERFACE std::uint32_t UiMoveFocus(std::uint32_t dir)
{
    if (!g_ui) return 0;
    using prism::ui::UiFocusDir;
    UiFocusDir d = UiFocusDir::Next;
    switch (dir)
    {
    case 1: d = UiFocusDir::Prev; break;
    case 2: d = UiFocusDir::Left; break;
    case 3: d = UiFocusDir::Right; break;
    case 4: d = UiFocusDir::Up; break;
    case 5: d = UiFocusDir::Down; break;
    default: d = UiFocusDir::Next; break;
    }
    return g_ui->MoveFocus(d) ? 1u : 0u;
}

EDITOR_INTERFACE void UiSetFocus(const char* node_id)
{
    if (!g_ui) return;
    g_ui->SetFocus(node_id ? node_id : "");
}

EDITOR_INTERFACE void UiClearFocus(void)
{
    if (g_ui) g_ui->ClearFocus();
}

EDITOR_INTERFACE std::uint32_t UiFocusedId(char* dst, std::uint32_t capacity)
{
    if (!g_ui || !dst || capacity == 0) return 0;
    const auto id = g_ui->FocusedId();
    if (id.empty())
    {
        dst[0] = '\0';
        return 0;
    }
    const std::uint32_t n = static_cast<std::uint32_t>(id.size());
    const std::uint32_t copy = n < capacity - 1 ? n : capacity - 1;
    std::memcpy(dst, id.data(), copy);
    dst[copy] = '\0';
    return copy;
}

EDITOR_INTERFACE std::uint32_t UiProcessTextInput(std::uint32_t codepoint)
{
    if (!g_ui || codepoint == 0) return 0;
    return g_ui->ProcessTextInput(static_cast<char32_t>(codepoint)) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiProcessBackspace(void)
{
    if (!g_ui) return 0;
    return g_ui->ProcessBackspace() ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiMoveFocusGamepad(float axis_x, float axis_y)
{
    if (!g_ui) return 0;
    return g_ui->MoveFocusGamepad(axis_x, axis_y) ? 1u : 0u;
}

EDITOR_INTERFACE std::uint32_t UiLoadThemeFile(const char* path)
{
    if (!g_ui || !path || !*path) return 0;
    std::string err;
    if (!g_ui->LoadThemeFile(path, err))
    {
        std::fprintf(stderr, "[UiAPI] LoadThemeFile failed: %s\n", err.c_str());
        return 0;
    }
    return 1;
}

EDITOR_INTERFACE void UiClearTheme(void)
{
    if (g_ui) g_ui->ClearTheme();
}

EDITOR_INTERFACE std::uint32_t UiLoadComponentLibraryFile(const char* path)
{
    if (!g_ui || !path || !*path) return 0;
    std::string err;
    if (!g_ui->LoadComponentLibraryFile(path, err))
    {
        std::fprintf(stderr, "[UiAPI] LoadComponentLibraryFile failed: %s\n", err.c_str());
        return 0;
    }
    return 1;
}

EDITOR_INTERFACE void UiClearComponentLibrary(void)
{
    if (g_ui) g_ui->ClearComponentLibrary();
}

EDITOR_INTERFACE std::uint32_t UiCopyRasterRgba(std::uint8_t* dst, std::uint32_t capacity,
                                                std::uint32_t* out_w, std::uint32_t* out_h)
{
    if (!g_ui || !dst || !out_w || !out_h) return 0;
    const std::uint32_t w = g_layout_w > 0 ? g_layout_w : 1u;
    const std::uint32_t h = g_layout_h > 0 ? g_layout_h : 1u;
    const std::uint64_t need = static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h) * 4ull;
    if (need == 0 || need > capacity) return 0;
    prism::ui::UiSoftwareImage img;
    img.width = static_cast<int>(w);
    img.height = static_cast<int>(h);
    RasterizeUiDrawList(g_ui->DrawList(), img, 0x00000000u, &g_ui->Fonts(), &g_ui->Images());
    if (img.rgba.size() < need) return 0;
    std::memcpy(dst, img.rgba.data(), static_cast<std::size_t>(need));
    *out_w = w;
    *out_h = h;
    return 1;
}

EDITOR_INTERFACE std::uint32_t UiAddImageSearchRoot(const char* path)
{
    if (!path || !*path) return 0;
    if (!g_ui)
        g_ui = std::make_unique<prism::ui::UiRuntime>();
    g_ui->AddImageSearchRoot(path);
    return 1;
}

EDITOR_INTERFACE std::uint32_t UiGetNodeRect(const char* node_id,
                                             float* out_x, float* out_y,
                                             float* out_w, float* out_h)
{
    if (!g_ui || !node_id || !*node_id || !out_x || !out_y || !out_w || !out_h) return 0;
    const auto& layout = g_ui->LastLayout();
    const auto it = layout.rects.find(node_id);
    if (it == layout.rects.end()) return 0;
    *out_x = it->second.x;
    *out_y = it->second.y;
    *out_w = it->second.w;
    *out_h = it->second.h;
    return 1;
}

EDITOR_INTERFACE std::uint32_t UiHitTest(float x_px, float y_px, char* dst, std::uint32_t capacity)
{
    if (!g_ui || !dst || capacity == 0) return 0;
    dst[0] = '\0';
    const auto id = g_ui->Input().HitTest(g_ui->Document(), g_ui->LastLayout(),
                                          { x_px, y_px });
    if (id.empty()) return 0;
    const std::uint32_t n = static_cast<std::uint32_t>(id.size());
    const std::uint32_t copy = n < capacity - 1 ? n : capacity - 1;
    std::memcpy(dst, id.data(), copy);
    dst[copy] = '\0';
    return copy;
}
