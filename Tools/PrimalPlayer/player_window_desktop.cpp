// Win32 / Linux：用 Engine PlayerWindowHost 实现与 macOS 同名的 C API，
// 使 main.cpp 的 PRIMAL_PLAYER_WINDOW 路径在三端可用。
#include "player_window.h"
#include "PlayerActivity.h"

#include "Platform/PlayerWindowHost.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32) || defined(__linux__)

namespace
{
    std::unique_ptr<prism::platform::PlayerWindowHost> g_host;
    PlayerActivity g_activity;
    PlayerInputState g_input{};
    float g_look_dx = 0.f;
    float g_look_dy = 0.f;
    float g_scroll = 0.f;
    int g_dragging = 0;
    float g_pointer_x = 0.f;
    float g_pointer_y = 0.f;
    int g_pointer_buttons = 0;
    int g_pointer_pressed = 0;
    int g_pointer_released = 0;
    int g_ui_tab_pressed = 0;
    int g_ui_shift_tab_pressed = 0;
    int g_ui_backspace_pressed = 0;
    unsigned g_ui_text_codepoint = 0;
    bool g_created = false;

    unsigned ToPlayerKeys(unsigned hostBits)
    {
        using namespace prism::platform;
        unsigned out = hostBits & ((1u << 11) - 1u); // WASD…arrows
        if (hostBits & kPwhKeyTab) out |= kPlayerKeyTab;
        if (hostBits & kPwhKeyShift) out |= kPlayerKeyShift;
        return out;
    }
}

extern "C" {

void* PlayerWindowCreate(int width, int height, const char* title, int resizable)
{
    prism::platform::PlayerWindowDesc desc;
    desc.width = width > 0 ? width : 1280;
    desc.height = height > 0 ? height : 720;
    desc.title = title ? title : "Prism Player";
    desc.resizable = resizable != 0;
    desc.backend = "auto";
    std::string err;
    g_host = prism::platform::CreatePlayerWindowHost(desc, err);
    if (!g_host)
    {
        std::fprintf(stderr, "[player] PlayerWindowCreate failed: %s\n", err.c_str());
        return nullptr;
    }
    g_created = true;
    g_input = {};
    g_look_dx = g_look_dy = g_scroll = 0.f;
    g_dragging = 0;
    g_pointer_x = g_pointer_y = 0.f;
    g_pointer_buttons = g_pointer_pressed = g_pointer_released = 0;
    g_ui_tab_pressed = g_ui_shift_tab_pressed = g_ui_backspace_pressed = 0;
    g_ui_text_codepoint = 0;
    return g_host->GetNativeSurface().handle;
}

int PlayerWindowPump(void)
{
    if (!g_host) return 0;
    std::vector<prism::platform::PlayerWindowEvent> ev;
    const bool open = g_host->PumpEvents(ev);
    for (const auto& e : ev)
    {
        using ET = prism::platform::PlayerWindowEventType;
        switch (e.type)
        {
        case ET::Suspend:
            g_activity.Set(PlayerActivity::Focus, true);
            break;
        case ET::Resume:
            g_activity.Set(PlayerActivity::Focus, false);
            break;
        case ET::FocusLost:
            g_activity.Set(PlayerActivity::Focus, true);
            break;
        case ET::FocusGained:
            g_activity.Set(PlayerActivity::Focus, false);
            break;
        case ET::PointerMove:
            g_pointer_x = e.x;
            g_pointer_y = e.y;
            if (g_dragging)
            {
                g_look_dx += e.dx != 0.f ? e.dx : 0.f;
                g_look_dy += e.dy != 0.f ? e.dy : 0.f;
            }
            break;
        case ET::PointerDown:
            g_pointer_x = e.x;
            g_pointer_y = e.y;
            if (e.button == prism::platform::PlayerPointerButton::Left)
            {
                g_dragging = 1;
                g_pointer_buttons |= 1;
                g_pointer_pressed = 1;
            }
            break;
        case ET::PointerUp:
            g_pointer_x = e.x;
            g_pointer_y = e.y;
            if (e.button == prism::platform::PlayerPointerButton::Left)
            {
                g_dragging = 0;
                g_pointer_buttons &= ~1;
                g_pointer_released = 1;
            }
            break;
        case ET::PointerWheel:
            g_scroll += e.wheelY;
            break;
        case ET::KeyDown:
            if (e.keyBits & prism::platform::kPwhKeyTab)
            {
                if (g_host && (g_host->KeysHeld() & prism::platform::kPwhKeyShift))
                    g_ui_shift_tab_pressed = 1;
                else
                    g_ui_tab_pressed = 1;
            }
            break;
        case ET::TextInput:
            if (e.codepoint == 8 || e.codepoint == 127)
                g_ui_backspace_pressed = 1;
            else if (e.codepoint >= 32)
                g_ui_text_codepoint = static_cast<unsigned>(e.codepoint);
            break;
        default:
            break;
        }
    }
    return open ? 1 : 0;
}

uint64_t PlayerWindowActivity(void) { return g_activity.Snapshot(); }

void PlayerWindowPollInput(PlayerInputState* out)
{
    if (!out) return;
    out->keys = g_host ? ToPlayerKeys(g_host->KeysHeld()) : 0;
    out->look_dx = g_look_dx;
    out->look_dy = g_look_dy;
    out->scroll_dy = g_scroll;
    out->dragging = g_dragging;
    out->pointer_x = g_pointer_x;
    out->pointer_y = g_pointer_y;
    out->pointer_buttons = g_pointer_buttons;
    out->pointer_pressed = g_pointer_pressed;
    out->pointer_released = g_pointer_released;
    out->ui_tab_pressed = g_ui_tab_pressed;
    out->ui_shift_tab_pressed = g_ui_shift_tab_pressed;
    out->ui_backspace_pressed = g_ui_backspace_pressed;
    out->ui_text_codepoint = g_ui_text_codepoint;
    g_look_dx = g_look_dy = g_scroll = 0.f;
    g_pointer_pressed = g_pointer_released = 0;
    g_ui_tab_pressed = g_ui_shift_tab_pressed = g_ui_backspace_pressed = 0;
    g_ui_text_codepoint = 0;
}

unsigned PlayerWindowKeysAtTime(int64_t boundary_ns)
{
    if (!g_host) return 0;
    return ToPlayerKeys(g_host->KeysAtTime(prism::platform::SteadyNs{ boundary_ns }));
}

void PlayerWindowDestroy(void)
{
    g_host.reset();
    g_created = false;
}

void* PlayerWindowNativeWindow(void)
{
    return g_host ? g_host->GetNativeSurface().handle : nullptr;
}

// 非 Apple：音频 / 世界菜单符号以弱 stub 提供（main 按平台守卫调用）。
int PlayerAudioPlayFile(const char*, float, int) { return 0; }
int PlayerAudioPlaySpatial(const char*, float, float, int) { return 0; }
int PlayerAudioVoiceCount(void) { return 0; }
void PlayerAudioStopVoice(int) {}
void PlayerAudioStopAll(void) {}
void PlayerAudioUpdateVoice(int, float, float) {}
void PlayerWorldMenuInstall(const char* const*, const char* const*, unsigned,
                            PlayerWorldMenuCommand, void*) {}
void PlayerWorldMenuStatus(const char*) {}
void PlayerWorldMenuClose(void) {}

} // extern "C"

// PlayerContentUI：Apple 用原生菜单/字幕；桌面 S1 先提供 no-op，待 Engine/UI 叠绘接管。
bool PlayerContentUIOpen(void*, const char*) { return false; }
void PlayerContentUIStep(std::uint64_t) {}
void PlayerContentUIClose() {}

#endif // _WIN32 || __linux__
