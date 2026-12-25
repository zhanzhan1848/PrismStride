// Win32 / Linux：用 Engine PlayerWindowHost 实现与 macOS 同名的 C API，
// 使 main.cpp 的 PRIMAL_PLAYER_WINDOW 路径在三端可用。
#include "player_window.h"
#include "PlayerActivity.h"
#include "../../Engine/Common/CoreLogStream.h"
#include <cstdlib>
#include <cstring>

#include "Platform/PlayerWindowHost.h"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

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
#ifdef _WIN32
    // Observe the production KeysAtTime fallback without changing the keys
    // consumed by the game. Win32 timestamps are WndProc dispatch times.
    bool g_inputTiming = false;
    unsigned g_movement = 0, g_edge = 0, g_pending = 0, g_logicEdge = 0;
    std::uint64_t g_inputFrame = 0;

    void TraceMovement(const prism::platform::PlayerWindowEvent& event)
    {
        using ET = prism::platform::PlayerWindowEventType;
        if (event.type == ET::FocusLost || event.type == ET::Suspend)
        {
            g_movement = g_pending = 0;
            g_logicEdge = g_edge;
            return;
        }
        if (event.type != ET::KeyDown && event.type != ET::KeyUp) return;
        constexpr unsigned movement = kPlayerKeyW | kPlayerKeyA | kPlayerKeyS |
                                      kPlayerKeyD | kPlayerKeyQ | kPlayerKeyE;
        const unsigned bit = event.keyBits & movement;
        const bool pressed = event.type == ET::KeyDown;
        const unsigned keys = pressed ? (g_movement | bit) : (g_movement & ~bit);
        if (keys == g_movement) return; // Ignore auto-repeat.
        g_movement = keys;
        ++g_edge;
        ++g_pending;
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputEdge] edge=" << g_edge
            << " pressed=" << int(pressed) << " event_ns=" << event.time.count()
            << " pump_ns=" << prism::platform::PlayerWindowHost::NowNs().count()
            << " source=win32_dispatch clock=steady";
    }
#endif

    void ClearInput()
    {
        g_look_dx = g_look_dy = g_scroll = 0.f;
        g_dragging = 0;
        g_pointer_buttons = g_pointer_pressed = g_pointer_released = 0;
        g_ui_tab_pressed = g_ui_shift_tab_pressed = g_ui_backspace_pressed = 0;
        g_ui_text_codepoint = 0;
    }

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
#ifdef _WIN32
    const auto* timing = std::getenv("PRIMAL_PLAYER_PRESENT_TIMING");
    g_inputTiming = timing && std::strcmp(timing, "1") == 0;
    g_inputFrame = g_edge = g_logicEdge = g_pending = g_movement = 0;
    if (g_inputTiming) {
        DWORD session = 0;
        const bool known = ProcessIdToSessionId(GetCurrentProcessId(), &session) != FALSE;
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.Desktop] session_known=" << known
            << " active_console=" << (known && session == WTSGetActiveConsoleSessionId())
            << " remote=" << (GetSystemMetrics(SM_REMOTESESSION) != 0)
            << " foreground=" << (GetForegroundWindow() == g_host->GetNativeSurface().handle);
    }
#endif
    g_input = {};
    g_pointer_x = g_pointer_y = 0.f;
    ClearInput();
    g_activity.Set(PlayerActivity::Focus, false);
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
#ifdef _WIN32
        if (g_inputTiming) TraceMovement(e);
#endif
        switch (e.type)
        {
        case ET::Suspend:
        case ET::FocusLost:
            ClearInput();
            g_activity.Set(PlayerActivity::Focus, true);
            break;
        case ET::Resume:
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
#ifdef _WIN32
    if (g_inputTiming)
    {
        ++g_inputFrame;
        if (g_pending)
        {
            PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputPoll] render_frame=" << g_inputFrame
                << " edge=" << g_edge << " edges=" << g_pending << " poll_ns=" << prism::platform::PlayerWindowHost::NowNs().count()
                << " clock=steady";
            g_pending = 0;
        }
    }
#endif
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
    const auto keys = ToPlayerKeys(g_host->KeysAtTime(prism::platform::SteadyNs{ boundary_ns }));
#ifdef _WIN32
    if (g_inputTiming && g_edge != g_logicEdge)
    {
        g_logicEdge = g_edge;
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputLogic] render_frame=" << g_inputFrame
            << " edge=" << g_logicEdge << " boundary_steady_ns=" << boundary_ns
            << " keys=" << keys << " source=held";
    }
#endif
    return keys;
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
