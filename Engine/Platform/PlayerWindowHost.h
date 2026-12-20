#pragma once
// 零外部依赖跨平台 Player 窗口宿主契约（runtime-ui S1 / T1.1）。
//
// 提供：Create/Destroy、PumpEvents（steady_clock 纳秒时间戳输入）、
// GetNativeSurface、GetFramebufferSize、GetContentScale、SetTitle/Fullscreen。
// Headless 后端恒可用（零窗口依赖，单测/CI 用）；桌面后端按平台编译。
#include <chrono>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace prism::platform
{
    using SteadyNs = std::chrono::nanoseconds;

    enum class PlayerWindowBackend : std::uint8_t
    {
        Headless = 0,
        Win32,
        X11,
        Wayland,
        AppKit,
        UIKit,
    };

    enum class PlayerWindowEventType : std::uint8_t
    {
        None = 0,
        CloseRequested,
        Resize,
        DpiChanged,
        FocusGained,
        FocusLost,
        Suspend,
        Resume,
        KeyDown,
        KeyUp,
        TextInput,
        PointerMove,
        PointerDown,
        PointerUp,
        PointerWheel,
    };

    enum class PlayerPointerButton : std::uint8_t
    {
        // 不用名 None：X11 头把 None 定义为 0L 宏，会弄坏枚举限定名。
        NoButton = 0,
        Left = 1,
        Right = 2,
        Middle = 3,
    };

    /// 与 Tools/PrimalPlayer/player_window.h 的 kPlayerKey* 位对齐，便于宿主桥接。
    enum PlayerWindowKeyBits : unsigned
    {
        kPwhKeyW = 1u << 0,
        kPwhKeyA = 1u << 1,
        kPwhKeyS = 1u << 2,
        kPwhKeyD = 1u << 3,
        kPwhKeyQ = 1u << 4,
        kPwhKeyE = 1u << 5,
        kPwhKeyShift = 1u << 6,
        kPwhKeyUp = 1u << 7,
        kPwhKeyDown = 1u << 8,
        kPwhKeyLeft = 1u << 9,
        kPwhKeyRight = 1u << 10,
        kPwhKeyEscape = 1u << 11,
        kPwhKeyTab = 1u << 12,
        kPwhKeyEnter = 1u << 13,
        kPwhKeySpace = 1u << 14,
    };

    struct PlayerWindowDesc
    {
        int width = 1280;
        int height = 720;
        const char* title = "Prism Player";
        bool resizable = true;
        bool fullscreen = false;
        /// 强制后端；空 / "auto" = 按环境探测（Linux: WAYLAND_DISPLAY → Wayland，否则 X11）。
        /// 合法值：headless / win32 / x11 / wayland / appkit / auto
        const char* backend = "auto";
    };

    struct PlayerWindowEvent
    {
        PlayerWindowEventType type = PlayerWindowEventType::None;
        SteadyNs time{};
        int width = 0;
        int height = 0;
        float scaleX = 1.f;
        float scaleY = 1.f;
        unsigned keyBits = 0;           ///< KeyDown/KeyUp
        char32_t codepoint = 0;         ///< TextInput（含 IME 提交）
        float x = 0.f;                  ///< 逻辑坐标（content 像素 / contentScale）
        float y = 0.f;
        float dx = 0.f;
        float dy = 0.f;
        float wheelX = 0.f;
        float wheelY = 0.f;
        PlayerPointerButton button = PlayerPointerButton::NoButton;
        bool pressed = false;
    };

    struct PlayerNativeSurface
    {
        void* handle = nullptr;         ///< HWND / wl_surface* / NSWindow* / X11 Window 装箱指针等
        void* display = nullptr;        ///< Display* / wl_display* / HINSTANCE 等（可空）
        PlayerWindowBackend backend = PlayerWindowBackend::Headless;
    };

    class PlayerWindowHost
    {
    public:
        virtual ~PlayerWindowHost() = default;

        virtual PlayerWindowBackend Backend() const = 0;
        virtual bool IsHeadless() const { return Backend() == PlayerWindowBackend::Headless; }

        /// 泵事件到 out（追加）。返回 false = 应关闭（CloseRequested 或 Esc）。
        virtual bool PumpEvents(std::vector<PlayerWindowEvent>& out) = 0;

        virtual PlayerNativeSurface GetNativeSurface() const = 0;
        /// 帧缓冲物理像素尺寸。
        virtual void GetFramebufferSize(int& outW, int& outH) const = 0;
        /// 内容缩放（DPI/96 或 backingScaleFactor）。
        virtual void GetContentScale(float& outX, float& outY) const = 0;
        /// 逻辑内容尺寸（framebuffer / contentScale）。
        virtual void GetContentSize(int& outW, int& outH) const = 0;

        virtual void SetTitle(std::string_view title) = 0;
        virtual void SetFullscreen(bool fullscreen) = 0;
        virtual bool IsFullscreen() const = 0;

        /// 低 bit=挂起；其余为世代（与 PlayerActivity 语义对齐）。
        virtual std::uint64_t ActivitySnapshot() const = 0;

        /// 当前按住键位集；KeysAtTime 按时间戳回放（无历史时退化为当前）。
        virtual unsigned KeysHeld() const = 0;
        virtual unsigned KeysAtTime(SteadyNs boundary) const = 0;

        static SteadyNs NowNs()
        {
            return std::chrono::duration_cast<SteadyNs>(
                std::chrono::steady_clock::now().time_since_epoch());
        }
    };

    /// 按 desc.backend / 环境变量创建宿主。失败返回 nullptr 并写 error。
    /// Headless 永不依赖显示服务器。
    std::unique_ptr<PlayerWindowHost> CreatePlayerWindowHost(const PlayerWindowDesc& desc,
                                                             std::string& error);

    /// 仅创建 Headless（忽略 desc.backend）。用于单测。
    std::unique_ptr<PlayerWindowHost> CreateHeadlessPlayerWindowHost(const PlayerWindowDesc& desc);

    const char* PlayerWindowBackendName(PlayerWindowBackend b);
}
