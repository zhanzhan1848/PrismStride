#include "PlayerWindowHost.h"

#include <cstdlib>
#include <cstring>

namespace prism::platform
{
    namespace
    {
        // ---- Headless -----------------------------------------------------------------
        class HeadlessPlayerWindowHost final : public PlayerWindowHost
        {
        public:
            explicit HeadlessPlayerWindowHost(PlayerWindowDesc desc)
                : width_(desc.width > 0 ? desc.width : 1280)
                , height_(desc.height > 0 ? desc.height : 720)
                , title_(desc.title ? desc.title : "Prism Player")
                , fullscreen_(desc.fullscreen)
            {
            }

            PlayerWindowBackend Backend() const override { return PlayerWindowBackend::Headless; }

            bool PumpEvents(std::vector<PlayerWindowEvent>& out) override
            {
                // 允许单测注入：关闭请求通过 RequestClose。
                if (close_requested_)
                {
                    PlayerWindowEvent e{};
                    e.type = PlayerWindowEventType::CloseRequested;
                    e.time = NowNs();
                    out.push_back(e);
                    return false;
                }
                return true;
            }

            PlayerNativeSurface GetNativeSurface() const override
            {
                PlayerNativeSurface s{};
                s.backend = PlayerWindowBackend::Headless;
                return s;
            }

            void GetFramebufferSize(int& outW, int& outH) const override
            {
                outW = static_cast<int>(width_ * scale_x_ + 0.5f);
                outH = static_cast<int>(height_ * scale_y_ + 0.5f);
                if (outW < 1) outW = 1;
                if (outH < 1) outH = 1;
            }

            void GetContentScale(float& outX, float& outY) const override
            {
                outX = scale_x_;
                outY = scale_y_;
            }

            void GetContentSize(int& outW, int& outH) const override
            {
                outW = width_;
                outH = height_;
            }

            void SetTitle(std::string_view title) override { title_.assign(title); }
            void SetFullscreen(bool fullscreen) override { fullscreen_ = fullscreen; }
            bool IsFullscreen() const override { return fullscreen_; }

            std::uint64_t ActivitySnapshot() const override { return activity_; }
            unsigned KeysHeld() const override { return keys_; }
            unsigned KeysAtTime(SteadyNs) const override { return keys_; }

            // ---- 测试注入 API（仅 Headless 通过 dynamic_cast / 友元；公开在同文件）----
            void InjectResize(int w, int h, float sx, float sy)
            {
                if (w < 1) w = 1;
                if (h < 1) h = 1;
                width_ = w;
                height_ = h;
                if (sx > 0.f) scale_x_ = sx;
                if (sy > 0.f) scale_y_ = sy;
            }
            void InjectKeys(unsigned bits) { keys_ = bits; }
            void InjectActivity(std::uint64_t snap) { activity_ = snap; }
            void RequestClose() { close_requested_ = true; }
            const std::string& Title() const { return title_; }

        private:
            int width_ = 1280;
            int height_ = 720;
            float scale_x_ = 1.f;
            float scale_y_ = 1.f;
            std::string title_;
            bool fullscreen_ = false;
            bool close_requested_ = false;
            unsigned keys_ = 0;
            std::uint64_t activity_ = 0;
        };

        std::string Lower(std::string_view s)
        {
            std::string r(s);
            for (char& c : r)
                if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            return r;
        }
    } // namespace

    // 供单测注入（声明在测试侧；不进公共头，避免污染生产 API）。
    void PlayerWindowHostHeadlessInjectResize(PlayerWindowHost* host, int w, int h, float sx, float sy)
    {
        if (auto* hh = dynamic_cast<HeadlessPlayerWindowHost*>(host))
            hh->InjectResize(w, h, sx, sy);
    }
    void PlayerWindowHostHeadlessRequestClose(PlayerWindowHost* host)
    {
        if (auto* hh = dynamic_cast<HeadlessPlayerWindowHost*>(host))
            hh->RequestClose();
    }
    void PlayerWindowHostHeadlessInjectKeys(PlayerWindowHost* host, unsigned bits)
    {
        if (auto* hh = dynamic_cast<HeadlessPlayerWindowHost*>(host))
            hh->InjectKeys(bits);
    }
    const std::string* PlayerWindowHostHeadlessTitle(PlayerWindowHost* host)
    {
        if (auto* hh = dynamic_cast<HeadlessPlayerWindowHost*>(host))
            return &hh->Title();
        return nullptr;
    }

    const char* PlayerWindowBackendName(PlayerWindowBackend b)
    {
        switch (b)
        {
        case PlayerWindowBackend::Headless: return "headless";
        case PlayerWindowBackend::Win32: return "win32";
        case PlayerWindowBackend::X11: return "x11";
        case PlayerWindowBackend::Wayland: return "wayland";
        case PlayerWindowBackend::AppKit: return "appkit";
        case PlayerWindowBackend::UIKit: return "uikit";
        }
        return "unknown";
    }

    std::unique_ptr<PlayerWindowHost> CreateHeadlessPlayerWindowHost(const PlayerWindowDesc& desc)
    {
        return std::make_unique<HeadlessPlayerWindowHost>(desc);
    }

    // 平台工厂前置声明（各 .cpp 提供；缺平台时链接到下方弱替代）。
    std::unique_ptr<PlayerWindowHost> CreateWin32PlayerWindowHost(const PlayerWindowDesc& desc,
                                                                  std::string& error);
    std::unique_ptr<PlayerWindowHost> CreateX11PlayerWindowHost(const PlayerWindowDesc& desc,
                                                                std::string& error);
    std::unique_ptr<PlayerWindowHost> CreateWaylandPlayerWindowHost(const PlayerWindowDesc& desc,
                                                                    std::string& error);
    std::unique_ptr<PlayerWindowHost> CreateAppKitPlayerWindowHost(const PlayerWindowDesc& desc,
                                                                   std::string& error);

#if !defined(_WIN32)
    std::unique_ptr<PlayerWindowHost> CreateWin32PlayerWindowHost(const PlayerWindowDesc&,
                                                                  std::string& error)
    {
        error = "win32 backend unavailable on this platform";
        return nullptr;
    }
#endif
#if !defined(__linux__) || defined(__ANDROID__)
    std::unique_ptr<PlayerWindowHost> CreateX11PlayerWindowHost(const PlayerWindowDesc&,
                                                                std::string& error)
    {
        error = "x11 backend unavailable on this platform";
        return nullptr;
    }
    std::unique_ptr<PlayerWindowHost> CreateWaylandPlayerWindowHost(const PlayerWindowDesc&,
                                                                    std::string& error)
    {
        error = "wayland backend unavailable on this platform";
        return nullptr;
    }
#endif
#if !defined(__APPLE__) || defined(PRIMAL_IOS)
    std::unique_ptr<PlayerWindowHost> CreateAppKitPlayerWindowHost(const PlayerWindowDesc&,
                                                                   std::string& error)
    {
        error = "appkit backend unavailable on this platform";
        return nullptr;
    }
#endif

    std::unique_ptr<PlayerWindowHost> CreatePlayerWindowHost(const PlayerWindowDesc& desc,
                                                             std::string& error)
    {
        error.clear();
        const std::string backend = Lower(desc.backend ? desc.backend : "auto");

        if (backend == "headless")
            return CreateHeadlessPlayerWindowHost(desc);

        if (backend == "win32")
            return CreateWin32PlayerWindowHost(desc, error);
        if (backend == "x11")
            return CreateX11PlayerWindowHost(desc, error);
        if (backend == "wayland")
            return CreateWaylandPlayerWindowHost(desc, error);
        if (backend == "appkit")
            return CreateAppKitPlayerWindowHost(desc, error);

        // auto
#if defined(_WIN32)
        return CreateWin32PlayerWindowHost(desc, error);
#elif defined(__APPLE__)
        return CreateAppKitPlayerWindowHost(desc, error);
#elif defined(__linux__) && !defined(__ANDROID__)
        const char* force = std::getenv("PRIMAL_PLAYER_BACKEND");
        if (force && *force)
        {
            PlayerWindowDesc forced = desc;
            forced.backend = force;
            return CreatePlayerWindowHost(forced, error);
        }
        if (std::getenv("WAYLAND_DISPLAY") && *std::getenv("WAYLAND_DISPLAY"))
        {
            auto host = CreateWaylandPlayerWindowHost(desc, error);
            if (host) return host;
            // Wayland 失败时回退 X11（常见于混合桌面）。
            error.clear();
        }
        if (std::getenv("DISPLAY") && *std::getenv("DISPLAY"))
            return CreateX11PlayerWindowHost(desc, error);
        error = "no display server (set DISPLAY / WAYLAND_DISPLAY, or backend=headless)";
        return nullptr;
#else
        error = "no window backend for this platform; use backend=headless";
        return nullptr;
#endif
    }
}
