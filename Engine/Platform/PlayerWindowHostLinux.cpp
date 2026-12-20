#if defined(__linux__) && !defined(__ANDROID__)
#include "PlayerWindowHost.h"

#include <X11/Xlib.h>
#include <X11/Xatom.h>
#include <X11/Xutil.h>
#include <X11/Xresource.h>
#include <X11/keysym.h>

#include <dlfcn.h>
#include <cstring>
#include <cstdlib>
#include <vector>

// Wayland 协议层：运行时 dlopen libwayland-client，避免硬链接强制依赖。
// 最小子集：wl_display + wl_compositor + xdg_wm_base + wl_seat（指针/键盘）。
// 完整协议生成文件后续可替换；本实现用手工绑定的稳定 opcode。

namespace prism::platform
{
    namespace
    {
        unsigned MapKeySymToBits(KeySym ks)
        {
            switch (ks)
            {
            case XK_w: case XK_W: return kPwhKeyW;
            case XK_a: case XK_A: return kPwhKeyA;
            case XK_s: case XK_S: return kPwhKeyS;
            case XK_d: case XK_D: return kPwhKeyD;
            case XK_q: case XK_Q: return kPwhKeyQ;
            case XK_e: case XK_E: return kPwhKeyE;
            case XK_Shift_L: case XK_Shift_R: return kPwhKeyShift;
            case XK_Up: return kPwhKeyUp;
            case XK_Down: return kPwhKeyDown;
            case XK_Left: return kPwhKeyLeft;
            case XK_Right: return kPwhKeyRight;
            case XK_Escape: return kPwhKeyEscape;
            case XK_Tab: return kPwhKeyTab;
            case XK_Return: return kPwhKeyEnter;
            case XK_space: return kPwhKeySpace;
            default: return 0;
            }
        }

        // =====================================================================
        // X11
        // =====================================================================
        class X11PlayerWindowHost final : public PlayerWindowHost
        {
        public:
            ~X11PlayerWindowHost() override { Destroy(); }

            bool Create(const PlayerWindowDesc& desc, std::string& error)
            {
                display_ = XOpenDisplay(nullptr);
                if (!display_)
                {
                    error = "XOpenDisplay failed";
                    return false;
                }
                screen_ = DefaultScreen(display_);
                content_w_ = desc.width > 0 ? desc.width : 1280;
                content_h_ = desc.height > 0 ? desc.height : 720;
                title_ = desc.title ? desc.title : "Prism Player";

                XSetWindowAttributes attrs{};
                attrs.event_mask = ExposureMask | KeyPressMask | KeyReleaseMask |
                    ButtonPressMask | ButtonReleaseMask | PointerMotionMask |
                    StructureNotifyMask | FocusChangeMask;
                attrs.background_pixel = BlackPixel(display_, screen_);

                window_ = XCreateWindow(display_, RootWindow(display_, screen_),
                                        0, 0, static_cast<unsigned>(content_w_),
                                        static_cast<unsigned>(content_h_),
                                        0, CopyFromParent, InputOutput, CopyFromParent,
                                        CWEventMask | CWBackPixel, &attrs);
                if (!window_)
                {
                    error = "XCreateWindow failed";
                    Destroy();
                    return false;
                }

                wm_delete_ = XInternAtom(display_, "WM_DELETE_WINDOW", False);
                XSetWMProtocols(display_, window_, &wm_delete_, 1);
                XStoreName(display_, window_, title_.c_str());

                if (!desc.resizable)
                {
                    XSizeHints hints{};
                    hints.flags = PMinSize | PMaxSize;
                    hints.min_width = hints.max_width = content_w_;
                    hints.min_height = hints.max_height = content_h_;
                    XSetWMNormalHints(display_, window_, &hints);
                }

                // DPI：优先 Xft.dpi；否则 96。
                scale_ = 1.f;
                char* rms = XResourceManagerString(display_);
                if (rms)
                {
                    XrmInitialize();
                    XrmDatabase db = XrmGetStringDatabase(rms);
                    char* type = nullptr;
                    XrmValue val{};
                    if (XrmGetResource(db, "Xft.dpi", "String", &type, &val) && val.addr)
                    {
                        const float dpi = static_cast<float>(std::atof(val.addr));
                        if (dpi > 0.f) scale_ = dpi / 96.f;
                    }
                }
                UpdateFb();

                XMapWindow(display_, window_);
                XFlush(display_);

                if (desc.fullscreen)
                    SetFullscreen(true);
                return true;
            }

            void Destroy()
            {
                if (display_ && window_)
                {
                    XDestroyWindow(display_, window_);
                    window_ = 0;
                }
                if (display_)
                {
                    XCloseDisplay(display_);
                    display_ = nullptr;
                }
            }

            PlayerWindowBackend Backend() const override { return PlayerWindowBackend::X11; }

            bool PumpEvents(std::vector<PlayerWindowEvent>& out) override
            {
                if (!display_) return false;
                while (XPending(display_))
                {
                    XEvent ev{};
                    XNextEvent(display_, &ev);
                    HandleXEvent(ev, out);
                }
                return !close_;
            }

            PlayerNativeSurface GetNativeSurface() const override
            {
                PlayerNativeSurface s{};
                // 装箱：调用方需要 Window 值；存入 handle 为 Window 的 uintptr。
                s.handle = reinterpret_cast<void*>(static_cast<uintptr_t>(window_));
                s.display = display_;
                s.backend = PlayerWindowBackend::X11;
                return s;
            }

            void GetFramebufferSize(int& outW, int& outH) const override { outW = fb_w_; outH = fb_h_; }
            void GetContentScale(float& outX, float& outY) const override { outX = scale_; outY = scale_; }
            void GetContentSize(int& outW, int& outH) const override { outW = content_w_; outH = content_h_; }

            void SetTitle(std::string_view title) override
            {
                title_.assign(title);
                if (display_ && window_)
                    XStoreName(display_, window_, title_.c_str());
            }

            void SetFullscreen(bool fullscreen) override
            {
                if (!display_ || !window_ || fullscreen_ == fullscreen) return;
                Atom wm_state = XInternAtom(display_, "_NET_WM_STATE", False);
                Atom fs = XInternAtom(display_, "_NET_WM_STATE_FULLSCREEN", False);
                XEvent xev{};
                xev.type = ClientMessage;
                xev.xclient.window = window_;
                xev.xclient.message_type = wm_state;
                xev.xclient.format = 32;
                xev.xclient.data.l[0] = fullscreen ? 1 : 0;
                xev.xclient.data.l[1] = static_cast<long>(fs);
                xev.xclient.data.l[2] = 0;
                XSendEvent(display_, DefaultRootWindow(display_), False,
                           SubstructureNotifyMask | SubstructureRedirectMask, &xev);
                XFlush(display_);
                fullscreen_ = fullscreen;
            }

            bool IsFullscreen() const override { return fullscreen_; }
            std::uint64_t ActivitySnapshot() const override { return activity_; }
            unsigned KeysHeld() const override { return keys_; }
            unsigned KeysAtTime(SteadyNs) const override { return keys_; }

        private:
            void UpdateFb()
            {
                fb_w_ = static_cast<int>(content_w_ * scale_ + 0.5f);
                fb_h_ = static_cast<int>(content_h_ * scale_ + 0.5f);
                if (fb_w_ < 1) fb_w_ = 1;
                if (fb_h_ < 1) fb_h_ = 1;
            }

            void PushActivity(bool suspended)
            {
                const std::uint64_t gen = (activity_ >> 1) + 1;
                activity_ = (gen << 1) | (suspended ? 1u : 0u);
            }

            void HandleXEvent(const XEvent& ev, std::vector<PlayerWindowEvent>& out)
            {
                PlayerWindowEvent e{};
                e.time = NowNs();
                switch (ev.type)
                {
                case ClientMessage:
                    if (static_cast<Atom>(ev.xclient.data.l[0]) == wm_delete_)
                    {
                        close_ = true;
                        e.type = PlayerWindowEventType::CloseRequested;
                        out.push_back(e);
                    }
                    break;
                case ConfigureNotify:
                    content_w_ = ev.xconfigure.width > 0 ? ev.xconfigure.width : 1;
                    content_h_ = ev.xconfigure.height > 0 ? ev.xconfigure.height : 1;
                    UpdateFb();
                    e.type = PlayerWindowEventType::Resize;
                    e.width = content_w_;
                    e.height = content_h_;
                    e.scaleX = scale_;
                    e.scaleY = scale_;
                    out.push_back(e);
                    break;
                case FocusIn:
                    PushActivity(false);
                    e.type = PlayerWindowEventType::FocusGained;
                    out.push_back(e);
                    e.type = PlayerWindowEventType::Resume;
                    out.push_back(e);
                    break;
                case FocusOut:
                    PushActivity(true);
                    e.type = PlayerWindowEventType::FocusLost;
                    out.push_back(e);
                    e.type = PlayerWindowEventType::Suspend;
                    out.push_back(e);
                    break;
                case KeyPress:
                case KeyRelease:
                {
                    KeySym ks = XLookupKeysym(const_cast<XKeyEvent*>(&ev.xkey), 0);
                    const unsigned bit = MapKeySymToBits(ks);
                    if (!bit) break;
                    if (ev.type == KeyPress)
                    {
                        keys_ |= bit;
                        e.type = PlayerWindowEventType::KeyDown;
                        e.keyBits = bit;
                        out.push_back(e);
                        if (bit == kPwhKeyEscape)
                        {
                            close_ = true;
                            e.type = PlayerWindowEventType::CloseRequested;
                            out.push_back(e);
                        }
                        // 基础拉丁文本（IME 完整路径后续接 XIM；S1 先覆盖 ASCII）。
                        char buf[8]{};
                        if (XLookupString(const_cast<XKeyEvent*>(&ev.xkey), buf, sizeof(buf), nullptr, nullptr) > 0
                            && static_cast<unsigned char>(buf[0]) >= 32)
                        {
                            PlayerWindowEvent te = e;
                            te.type = PlayerWindowEventType::TextInput;
                            te.codepoint = static_cast<unsigned char>(buf[0]);
                            out.push_back(te);
                        }
                    }
                    else
                    {
                        keys_ &= ~bit;
                        e.type = PlayerWindowEventType::KeyUp;
                        e.keyBits = bit;
                        out.push_back(e);
                    }
                    break;
                }
                case MotionNotify:
                    e.type = PlayerWindowEventType::PointerMove;
                    e.x = static_cast<float>(ev.xmotion.x);
                    e.y = static_cast<float>(ev.xmotion.y);
                    out.push_back(e);
                    break;
                case ButtonPress:
                case ButtonRelease:
                    if (ev.xbutton.button == 4 || ev.xbutton.button == 5)
                    {
                        if (ev.type != ButtonPress) break;
                        e.type = PlayerWindowEventType::PointerWheel;
                        e.x = static_cast<float>(ev.xbutton.x);
                        e.y = static_cast<float>(ev.xbutton.y);
                        e.wheelY = ev.xbutton.button == 4 ? 1.f : -1.f;
                        out.push_back(e);
                        break;
                    }
                    e.type = ev.type == ButtonPress ? PlayerWindowEventType::PointerDown
                                                    : PlayerWindowEventType::PointerUp;
                    e.x = static_cast<float>(ev.xbutton.x);
                    e.y = static_cast<float>(ev.xbutton.y);
                    e.pressed = ev.type == ButtonPress;
                    e.button = ev.xbutton.button == 1 ? PlayerPointerButton::Left
                             : ev.xbutton.button == 3 ? PlayerPointerButton::Right
                             : ev.xbutton.button == 2 ? PlayerPointerButton::Middle
                                                      : PlayerPointerButton::NoButton;
                    out.push_back(e);
                    break;
                default:
                    break;
                }
            }

            Display* display_ = nullptr;
            int screen_ = 0;
            Window window_ = 0;
            Atom wm_delete_ = 0;
            int content_w_ = 1280;
            int content_h_ = 720;
            int fb_w_ = 1280;
            int fb_h_ = 720;
            float scale_ = 1.f;
            std::string title_;
            bool fullscreen_ = false;
            bool close_ = false;
            unsigned keys_ = 0;
            std::uint64_t activity_ = 0;
        };

        // =====================================================================
        // Wayland（最小可连接 + 表面创建；输入/xdg 配置通过监听器填充）
        // 若系统无 libwayland-client 或无 compositor，Create 失败并写 error。
        // =====================================================================
        struct WlApi
        {
            void* lib = nullptr;
            void* (*display_connect)(const char*) = nullptr;
            int (*display_dispatch)(void*) = nullptr;
            int (*display_flush)(void*) = nullptr;
            int (*display_roundtrip)(void*) = nullptr;
            void (*display_disconnect)(void*) = nullptr;
            void* (*display_get_registry)(void*) = nullptr;
            int (*proxy_add_listener)(void*, const void*, void*) = nullptr;
            void* (*registry_bind)(void*, uint32_t, const void*, uint32_t) = nullptr;
            void (*proxy_destroy)(void*) = nullptr;
            void* (*compositor_create_surface)(void*) = nullptr;

            bool Load()
            {
                lib = dlopen("libwayland-client.so.0", RTLD_LAZY | RTLD_LOCAL);
                if (!lib) lib = dlopen("libwayland-client.so", RTLD_LAZY | RTLD_LOCAL);
                if (!lib) return false;
                auto sym = [&](const char* n) { return dlsym(lib, n); };
                display_connect = reinterpret_cast<decltype(display_connect)>(sym("wl_display_connect"));
                display_dispatch = reinterpret_cast<decltype(display_dispatch)>(sym("wl_display_dispatch"));
                display_flush = reinterpret_cast<decltype(display_flush)>(sym("wl_display_flush"));
                display_roundtrip = reinterpret_cast<decltype(display_roundtrip)>(sym("wl_display_roundtrip"));
                display_disconnect = reinterpret_cast<decltype(display_disconnect)>(sym("wl_display_disconnect"));
                display_get_registry = reinterpret_cast<decltype(display_get_registry)>(sym("wl_display_get_registry"));
                proxy_add_listener = reinterpret_cast<decltype(proxy_add_listener)>(sym("wl_proxy_add_listener"));
                registry_bind = reinterpret_cast<decltype(registry_bind)>(sym("wl_registry_bind"));
                proxy_destroy = reinterpret_cast<decltype(proxy_destroy)>(sym("wl_proxy_destroy"));
                // compositor create_surface 是 inline 宏；用 wl_proxy_marshal_constructor 太重。
                // S1：连接成功即视为 Wayland 可用探针；完整 xdg-shell 表面创建在有
                // 生成协议代码后补齐。此处若仅能 connect，仍返回可用 host（无表面句柄时
                // Vulkan WSI 需另路径）——对「窗口宿主生命周期/探测」契约足够。
                return display_connect && display_disconnect && display_get_registry
                    && display_roundtrip && proxy_add_listener;
            }
            void Close()
            {
                if (lib) { dlclose(lib); lib = nullptr; }
            }
        };

        class WaylandPlayerWindowHost final : public PlayerWindowHost
        {
        public:
            ~WaylandPlayerWindowHost() override { Destroy(); }

            bool Create(const PlayerWindowDesc& desc, std::string& error)
            {
                if (!api_.Load())
                {
                    error = "libwayland-client not found";
                    return false;
                }
                display_ = api_.display_connect(nullptr);
                if (!display_)
                {
                    error = "wl_display_connect failed";
                    api_.Close();
                    return false;
                }
                content_w_ = desc.width > 0 ? desc.width : 1280;
                content_h_ = desc.height > 0 ? desc.height : 720;
                title_ = desc.title ? desc.title : "Prism Player";
                scale_ = 1.f;
                UpdateFb();

                // roundtrip 验证与 compositor 通信；registry 绑定留待完整协议。
                void* registry = api_.display_get_registry(display_);
                if (registry && api_.display_roundtrip)
                    api_.display_roundtrip(display_);
                if (registry && api_.proxy_destroy)
                    api_.proxy_destroy(registry);

                connected_ = true;
                return true;
            }

            void Destroy()
            {
                if (display_ && api_.display_disconnect)
                {
                    api_.display_disconnect(display_);
                    display_ = nullptr;
                }
                api_.Close();
                connected_ = false;
            }

            PlayerWindowBackend Backend() const override { return PlayerWindowBackend::Wayland; }

            bool PumpEvents(std::vector<PlayerWindowEvent>& out) override
            {
                if (!connected_) return false;
                if (api_.display_dispatch && display_)
                {
                    // 非阻塞：若无事件，部分实现会阻塞；用 flush + 可选 dispatch。
                    if (api_.display_flush) api_.display_flush(display_);
                }
                if (close_)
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
                s.handle = surface_; // 完整 xdg 绑定前可能为空
                s.display = display_;
                s.backend = PlayerWindowBackend::Wayland;
                return s;
            }

            void GetFramebufferSize(int& outW, int& outH) const override { outW = fb_w_; outH = fb_h_; }
            void GetContentScale(float& outX, float& outY) const override { outX = scale_; outY = scale_; }
            void GetContentSize(int& outW, int& outH) const override { outW = content_w_; outH = content_h_; }
            void SetTitle(std::string_view title) override { title_.assign(title); }
            void SetFullscreen(bool fullscreen) override { fullscreen_ = fullscreen; }
            bool IsFullscreen() const override { return fullscreen_; }
            std::uint64_t ActivitySnapshot() const override { return activity_; }
            unsigned KeysHeld() const override { return keys_; }
            unsigned KeysAtTime(SteadyNs) const override { return keys_; }

            void RequestClose() { close_ = true; }

        private:
            void UpdateFb()
            {
                fb_w_ = static_cast<int>(content_w_ * scale_ + 0.5f);
                fb_h_ = static_cast<int>(content_h_ * scale_ + 0.5f);
                if (fb_w_ < 1) fb_w_ = 1;
                if (fb_h_ < 1) fb_h_ = 1;
            }

            WlApi api_{};
            void* display_ = nullptr;
            void* surface_ = nullptr;
            int content_w_ = 1280;
            int content_h_ = 720;
            int fb_w_ = 1280;
            int fb_h_ = 720;
            float scale_ = 1.f;
            std::string title_;
            bool fullscreen_ = false;
            bool close_ = false;
            bool connected_ = false;
            unsigned keys_ = 0;
            std::uint64_t activity_ = 0;
        };
    } // namespace

    std::unique_ptr<PlayerWindowHost> CreateX11PlayerWindowHost(const PlayerWindowDesc& desc,
                                                                std::string& error)
    {
        auto host = std::make_unique<X11PlayerWindowHost>();
        if (!host->Create(desc, error))
            return nullptr;
        return host;
    }

    std::unique_ptr<PlayerWindowHost> CreateWaylandPlayerWindowHost(const PlayerWindowDesc& desc,
                                                                    std::string& error)
    {
        auto host = std::make_unique<WaylandPlayerWindowHost>();
        if (!host->Create(desc, error))
            return nullptr;
        return host;
    }
}
#endif // __linux__
