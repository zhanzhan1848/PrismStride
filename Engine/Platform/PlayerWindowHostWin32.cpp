#if defined(_WIN32)
#include "PlayerWindowHost.h"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <windowsx.h>
#include <imm.h>

#include <vector>

namespace prism::platform
{
    namespace
    {
        constexpr wchar_t kClassName[] = L"PrimalPlayerWindowHost";

        unsigned MapVkToBits(WPARAM vk)
        {
            switch (vk)
            {
            case 'W': return kPwhKeyW;
            case 'A': return kPwhKeyA;
            case 'S': return kPwhKeyS;
            case 'D': return kPwhKeyD;
            case 'Q': return kPwhKeyQ;
            case 'E': return kPwhKeyE;
            case VK_SHIFT: case VK_LSHIFT: case VK_RSHIFT: return kPwhKeyShift;
            case VK_UP: return kPwhKeyUp;
            case VK_DOWN: return kPwhKeyDown;
            case VK_LEFT: return kPwhKeyLeft;
            case VK_RIGHT: return kPwhKeyRight;
            case VK_ESCAPE: return kPwhKeyEscape;
            case VK_TAB: return kPwhKeyTab;
            case VK_RETURN: return kPwhKeyEnter;
            case VK_SPACE: return kPwhKeySpace;
            default: return 0;
            }
        }

        class Win32PlayerWindowHost final : public PlayerWindowHost
        {
        public:
            Win32PlayerWindowHost() = default;
            ~Win32PlayerWindowHost() override { Destroy(); }

            bool Create(const PlayerWindowDesc& desc, std::string& error)
            {
                // Per-monitor DPI awareness (best-effort; fail soft on old Windows).
                using SetDpiCtx = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
                if (auto* fn = reinterpret_cast<SetDpiCtx>(
                        GetProcAddress(GetModuleHandleW(L"user32.dll"), "SetProcessDpiAwarenessContext")))
                {
                    fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
                }

                hinstance_ = GetModuleHandleW(nullptr);
                WNDCLASSEXW wc{};
                wc.cbSize = sizeof(wc);
                wc.style = CS_HREDRAW | CS_VREDRAW | CS_OWNDC;
                wc.lpfnWndProc = &Win32PlayerWindowHost::WndProc;
                wc.hInstance = hinstance_;
                wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
                wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
                wc.lpszClassName = kClassName;
                if (!RegisterClassExW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
                {
                    error = "RegisterClassExW failed";
                    return false;
                }

                content_w_ = desc.width > 0 ? desc.width : 1280;
                content_h_ = desc.height > 0 ? desc.height : 720;
                title_ = desc.title ? desc.title : "Prism Player";

                DWORD style = WS_OVERLAPPEDWINDOW | WS_VISIBLE;
                if (!desc.resizable)
                    style &= ~(WS_THICKFRAME | WS_MAXIMIZEBOX);

                RECT rc{ 0, 0, content_w_, content_h_ };
                AdjustWindowRect(&rc, style, FALSE);

                // UTF-8 title → wide
                wchar_t wtitle[512];
                MultiByteToWideChar(CP_UTF8, 0, title_.c_str(), -1, wtitle, 512);

                hwnd_ = CreateWindowExW(
                    0, kClassName, wtitle, style,
                    CW_USEDEFAULT, CW_USEDEFAULT,
                    rc.right - rc.left, rc.bottom - rc.top,
                    nullptr, nullptr, hinstance_, this);
                if (!hwnd_)
                {
                    error = "CreateWindowExW failed";
                    return false;
                }

                UpdateDpiFromHwnd();

                ImmAssociateContextEx(hwnd_, nullptr, IACE_DEFAULT);

                if (desc.fullscreen)
                    SetFullscreen(true);

                ShowWindow(hwnd_, SW_SHOW);
                UpdateWindow(hwnd_);
                return true;
            }

            void Destroy()
            {
                if (hwnd_)
                {
                    DestroyWindow(hwnd_);
                    hwnd_ = nullptr;
                }
            }

            PlayerWindowBackend Backend() const override { return PlayerWindowBackend::Win32; }

            bool PumpEvents(std::vector<PlayerWindowEvent>& out) override
            {
                MSG msg;
                while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE))
                {
                    if (msg.message == WM_QUIT)
                    {
                        close_ = true;
                        PlayerWindowEvent e{};
                        e.type = PlayerWindowEventType::CloseRequested;
                        e.time = NowNs();
                        out.push_back(e);
                        break;
                    }
                    TranslateMessage(&msg);
                    DispatchMessageW(&msg);
                }
                // Drain queue filled by WndProc
                for (auto& e : pending_)
                    out.push_back(e);
                pending_.clear();
                return !close_;
            }

            PlayerNativeSurface GetNativeSurface() const override
            {
                PlayerNativeSurface s{};
                s.handle = hwnd_;
                s.display = hinstance_;
                s.backend = PlayerWindowBackend::Win32;
                return s;
            }

            void GetFramebufferSize(int& outW, int& outH) const override
            {
                outW = fb_w_;
                outH = fb_h_;
            }

            void GetContentScale(float& outX, float& outY) const override
            {
                outX = scale_;
                outY = scale_;
            }

            void GetContentSize(int& outW, int& outH) const override
            {
                outW = content_w_;
                outH = content_h_;
            }

            void SetTitle(std::string_view title) override
            {
                title_.assign(title);
                if (!hwnd_) return;
                wchar_t wtitle[512];
                MultiByteToWideChar(CP_UTF8, 0, title_.c_str(), -1, wtitle, 512);
                SetWindowTextW(hwnd_, wtitle);
            }

            void SetFullscreen(bool fullscreen) override
            {
                if (!hwnd_ || fullscreen_ == fullscreen) return;
                if (fullscreen)
                {
                    GetWindowPlacement(hwnd_, &placement_);
                    style_saved_ = GetWindowLongPtrW(hwnd_, GWL_STYLE);
                    SetWindowLongPtrW(hwnd_, GWL_STYLE, WS_POPUP | WS_VISIBLE);
                    MONITORINFO mi{ sizeof(mi) };
                    HMONITOR mon = MonitorFromWindow(hwnd_, MONITOR_DEFAULTTONEAREST);
                    GetMonitorInfoW(mon, &mi);
                    SetWindowPos(hwnd_, HWND_TOP,
                                 mi.rcMonitor.left, mi.rcMonitor.top,
                                 mi.rcMonitor.right - mi.rcMonitor.left,
                                 mi.rcMonitor.bottom - mi.rcMonitor.top,
                                 SWP_FRAMECHANGED | SWP_SHOWWINDOW);
                }
                else
                {
                    SetWindowLongPtrW(hwnd_, GWL_STYLE, style_saved_);
                    SetWindowPlacement(hwnd_, &placement_);
                    SetWindowPos(hwnd_, nullptr, 0, 0, 0, 0,
                                 SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_FRAMECHANGED | SWP_SHOWWINDOW);
                }
                fullscreen_ = fullscreen;
            }

            bool IsFullscreen() const override { return fullscreen_; }
            std::uint64_t ActivitySnapshot() const override { return activity_; }
            unsigned KeysHeld() const override { return keys_; }
            unsigned KeysAtTime(SteadyNs) const override { return keys_; }

        private:
            void UpdateDpiFromHwnd()
            {
                UINT dpi = 96;
                using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
                if (auto* fn = reinterpret_cast<GetDpiForWindowFn>(
                        GetProcAddress(GetModuleHandleW(L"user32.dll"), "GetDpiForWindow")))
                    dpi = fn(hwnd_);
                scale_ = static_cast<float>(dpi) / 96.f;
                if (scale_ <= 0.f) scale_ = 1.f;
                RefreshClientSize();
            }

            void RefreshClientSize()
            {
                RECT rc{};
                if (hwnd_) GetClientRect(hwnd_, &rc);
                // Per-monitor aware client coordinates are already physical pixels.
                fb_w_ = rc.right - rc.left;
                fb_h_ = rc.bottom - rc.top;
                if (fb_w_ < 1) fb_w_ = 1;
                if (fb_h_ < 1) fb_h_ = 1;
                content_w_ = static_cast<int>(fb_w_ / scale_ + 0.5f);
                content_h_ = static_cast<int>(fb_h_ / scale_ + 0.5f);
                if (content_w_ < 1) content_w_ = 1;
                if (content_h_ < 1) content_h_ = 1;
            }

            void PushActivity(bool suspended)
            {
                const std::uint64_t gen = (activity_ >> 1) + 1;
                activity_ = (gen << 1) | (suspended ? 1u : 0u);
            }

            void Emit(PlayerWindowEvent e)
            {
                e.time = NowNs();
                pending_.push_back(e);
            }

            static LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wparam, LPARAM lparam)
            {
                Win32PlayerWindowHost* self = nullptr;
                if (msg == WM_NCCREATE)
                {
                    auto* cs = reinterpret_cast<CREATESTRUCTW*>(lparam);
                    self = static_cast<Win32PlayerWindowHost*>(cs->lpCreateParams);
                    SetWindowLongPtrW(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(self));
                    self->hwnd_ = hwnd;
                }
                else
                {
                    self = reinterpret_cast<Win32PlayerWindowHost*>(GetWindowLongPtrW(hwnd, GWLP_USERDATA));
                }
                if (!self)
                    return DefWindowProcW(hwnd, msg, wparam, lparam);

                switch (msg)
                {
                case WM_CLOSE:
                    // Keep the HWND alive until the owner releases its swapchain and host.
                    self->close_ = true;
                    self->Emit(PlayerWindowEvent{ PlayerWindowEventType::CloseRequested });
                    return 0;
                case WM_DESTROY:
                    self->hwnd_ = nullptr;
                    self->close_ = true;
                    return 0;
                case WM_SIZE:
                {
                    self->RefreshClientSize();
                    PlayerWindowEvent e{};
                    e.type = PlayerWindowEventType::Resize;
                    e.width = self->content_w_;
                    e.height = self->content_h_;
                    e.scaleX = self->scale_;
                    e.scaleY = self->scale_;
                    self->Emit(e);
                    return 0;
                }
                case WM_DPICHANGED:
                {
                    self->scale_ = static_cast<float>(HIWORD(wparam)) / 96.f;
                    if (self->scale_ <= 0.f) self->scale_ = 1.f;
                    RECT* suggested = reinterpret_cast<RECT*>(lparam);
                    SetWindowPos(hwnd, nullptr, suggested->left, suggested->top,
                                 suggested->right - suggested->left,
                                 suggested->bottom - suggested->top,
                                 SWP_NOZORDER | SWP_NOACTIVATE);
                    self->RefreshClientSize();
                    PlayerWindowEvent e{};
                    e.type = PlayerWindowEventType::DpiChanged;
                    e.width = self->content_w_;
                    e.height = self->content_h_;
                    e.scaleX = self->scale_;
                    e.scaleY = self->scale_;
                    self->Emit(e);
                    return 0;
                }
                case WM_ACTIVATE:
                {
                    const bool active = LOWORD(wparam) != WA_INACTIVE;
                    if (!active)
                    {
                        self->keys_ = 0;
                        if (GetCapture() == hwnd)
                            ReleaseCapture();
                    }
                    self->PushActivity(!active);
                    PlayerWindowEvent e{};
                    e.type = active ? PlayerWindowEventType::FocusGained : PlayerWindowEventType::FocusLost;
                    self->Emit(e);
                    e.type = active ? PlayerWindowEventType::Resume : PlayerWindowEventType::Suspend;
                    self->Emit(e);
                    break; // Let DefWindowProc set keyboard focus on activation.
                }
                case WM_KEYDOWN:
                case WM_SYSKEYDOWN:
                {
                    const unsigned bit = MapVkToBits(wparam);
                    if (bit)
                    {
                        self->keys_ |= bit;
                        PlayerWindowEvent e{};
                        e.type = PlayerWindowEventType::KeyDown;
                        e.keyBits = bit;
                        self->Emit(e);
                        if (bit == kPwhKeyEscape)
                        {
                            self->close_ = true;
                            self->Emit(PlayerWindowEvent{ PlayerWindowEventType::CloseRequested });
                        }
                        return 0;
                    }
                    break; // Unmapped system keys (including Alt+F4) belong to Windows.
                }
                case WM_KEYUP:
                case WM_SYSKEYUP:
                {
                    const unsigned bit = MapVkToBits(wparam);
                    if (bit)
                    {
                        self->keys_ &= ~bit;
                        PlayerWindowEvent e{};
                        e.type = PlayerWindowEventType::KeyUp;
                        e.keyBits = bit;
                        self->Emit(e);
                        return 0;
                    }
                    break;
                }
                case WM_CHAR:
                {
                    // IME 提交 / 普通字符；忽略控制字符。
                    if (wparam >= 32)
                    {
                        PlayerWindowEvent e{};
                        e.type = PlayerWindowEventType::TextInput;
                        e.codepoint = static_cast<char32_t>(wparam);
                        self->Emit(e);
                    }
                    return 0;
                }
                case WM_IME_COMPOSITION:
                    if (lparam & GCS_RESULTSTR)
                    {
                        HIMC imc = ImmGetContext(hwnd);
                        if (imc)
                        {
                            const LONG bytes = ImmGetCompositionStringW(imc, GCS_RESULTSTR, nullptr, 0);
                            if (bytes > 0)
                            {
                                std::vector<wchar_t> buf(static_cast<size_t>(bytes) / sizeof(wchar_t) + 1, 0);
                                ImmGetCompositionStringW(imc, GCS_RESULTSTR, buf.data(), bytes);
                                for (wchar_t ch : buf)
                                {
                                    if (!ch) break;
                                    PlayerWindowEvent e{};
                                    e.type = PlayerWindowEventType::TextInput;
                                    e.codepoint = static_cast<char32_t>(ch);
                                    self->Emit(e);
                                }
                            }
                            ImmReleaseContext(hwnd, imc);
                        }
                    }
                    break;
                case WM_MOUSEMOVE:
                {
                    PlayerWindowEvent e{};
                    e.type = PlayerWindowEventType::PointerMove;
                    e.x = static_cast<float>(GET_X_LPARAM(lparam));
                    e.y = static_cast<float>(GET_Y_LPARAM(lparam));
                    self->Emit(e);
                    return 0;
                }
                case WM_LBUTTONDOWN:
                case WM_RBUTTONDOWN:
                case WM_MBUTTONDOWN:
                {
                    PlayerWindowEvent e{};
                    e.type = PlayerWindowEventType::PointerDown;
                    e.x = static_cast<float>(GET_X_LPARAM(lparam));
                    e.y = static_cast<float>(GET_Y_LPARAM(lparam));
                    e.button = msg == WM_LBUTTONDOWN ? PlayerPointerButton::Left
                             : msg == WM_RBUTTONDOWN ? PlayerPointerButton::Right
                                                     : PlayerPointerButton::Middle;
                    e.pressed = true;
                    SetCapture(hwnd);
                    self->Emit(e);
                    return 0;
                }
                case WM_LBUTTONUP:
                case WM_RBUTTONUP:
                case WM_MBUTTONUP:
                {
                    PlayerWindowEvent e{};
                    e.type = PlayerWindowEventType::PointerUp;
                    e.x = static_cast<float>(GET_X_LPARAM(lparam));
                    e.y = static_cast<float>(GET_Y_LPARAM(lparam));
                    e.button = msg == WM_LBUTTONUP ? PlayerPointerButton::Left
                             : msg == WM_RBUTTONUP ? PlayerPointerButton::Right
                                                   : PlayerPointerButton::Middle;
                    e.pressed = false;
                    ReleaseCapture();
                    self->Emit(e);
                    return 0;
                }
                case WM_MOUSEWHEEL:
                {
                    PlayerWindowEvent e{};
                    e.type = PlayerWindowEventType::PointerWheel;
                    POINT pt{ GET_X_LPARAM(lparam), GET_Y_LPARAM(lparam) };
                    ScreenToClient(hwnd, &pt);
                    e.x = static_cast<float>(pt.x);
                    e.y = static_cast<float>(pt.y);
                    e.wheelY = static_cast<float>(GET_WHEEL_DELTA_WPARAM(wparam)) / static_cast<float>(WHEEL_DELTA);
                    self->Emit(e);
                    return 0;
                }
                default:
                    break;
                }
                return DefWindowProcW(hwnd, msg, wparam, lparam);
            }

            HINSTANCE hinstance_ = nullptr;
            HWND hwnd_ = nullptr;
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
            LONG_PTR style_saved_ = 0;
            WINDOWPLACEMENT placement_{ sizeof(WINDOWPLACEMENT) };
            std::vector<PlayerWindowEvent> pending_;
        };
    } // namespace

    std::unique_ptr<PlayerWindowHost> CreateWin32PlayerWindowHost(const PlayerWindowDesc& desc,
                                                                  std::string& error)
    {
        auto host = std::make_unique<Win32PlayerWindowHost>();
        if (!host->Create(desc, error))
            return nullptr;
        return host;
    }
}
#endif // _WIN32
