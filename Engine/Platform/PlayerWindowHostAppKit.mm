#if defined(__APPLE__) && !defined(PRIMAL_IOS)
#include "PlayerWindowHost.h"

#import <AppKit/AppKit.h>
#include <vector>

namespace prism::platform
{
    unsigned PwhMapKeyCode(unsigned short keyCode)
    {
        switch (keyCode)
        {
        case 13: return kPwhKeyW;
        case 0: return kPwhKeyA;
        case 1: return kPwhKeyS;
        case 2: return kPwhKeyD;
        case 12: return kPwhKeyQ;
        case 14: return kPwhKeyE;
        case 56: case 60: return kPwhKeyShift;
        case 126: return kPwhKeyUp;
        case 125: return kPwhKeyDown;
        case 123: return kPwhKeyLeft;
        case 124: return kPwhKeyRight;
        case 53: return kPwhKeyEscape;
        case 48: return kPwhKeyTab;
        case 36: return kPwhKeyEnter;
        case 49: return kPwhKeySpace;
        default: return 0;
        }
    }

    class AppKitPlayerWindowHost final : public PlayerWindowHost
    {
    public:
        ~AppKitPlayerWindowHost() override { Destroy(); }
        bool Create(const PlayerWindowDesc& desc, std::string& error);
        void Destroy();
        PlayerWindowBackend Backend() const override { return PlayerWindowBackend::AppKit; }
        bool PumpEvents(std::vector<PlayerWindowEvent>& out) override;
        PlayerNativeSurface GetNativeSurface() const override;
        void GetFramebufferSize(int& outW, int& outH) const override { outW = fb_w_; outH = fb_h_; }
        void GetContentScale(float& outX, float& outY) const override { outX = scale_; outY = scale_; }
        void GetContentSize(int& outW, int& outH) const override { outW = content_w_; outH = content_h_; }
        void SetTitle(std::string_view title) override;
        void SetFullscreen(bool fullscreen) override;
        bool IsFullscreen() const override { return fullscreen_; }
        std::uint64_t ActivitySnapshot() const override { return activity_; }
        unsigned KeysHeld() const override { return keys_; }
        unsigned KeysAtTime(SteadyNs) const override { return keys_; }

        void OnClose();
        void OnResize();
        void OnFocus(bool gained);
        void OnKey(unsigned short keyCode, bool down, NSString* chars);
        void OnPointer(PlayerWindowEventType type, NSPoint p, PlayerPointerButton button, float wheelY);

    private:
        void UpdateFb();
        NSWindow* __strong window_ = nil;
        NSView* __strong view_ = nil;
        id __strong delegate_ = nil;
        int content_w_ = 1280, content_h_ = 720, fb_w_ = 1280, fb_h_ = 720;
        float scale_ = 1.f;
        std::string title_;
        bool fullscreen_ = false, close_ = false;
        unsigned keys_ = 0;
        std::uint64_t activity_ = 0;
        std::vector<PlayerWindowEvent> pending_;
    };
}

@interface PwhHostDelegate : NSObject <NSWindowDelegate>
@property(nonatomic, assign) prism::platform::AppKitPlayerWindowHost* host;
@end
@interface PwhHostView : NSView
@property(nonatomic, assign) prism::platform::AppKitPlayerWindowHost* host;
@end

namespace prism::platform
{
    bool AppKitPlayerWindowHost::Create(const PlayerWindowDesc& desc, std::string& error)
    {
        @autoreleasepool {
            if (NSApp == nil)
            {
                [NSApplication sharedApplication];
                [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];
            }
            content_w_ = desc.width > 0 ? desc.width : 1280;
            content_h_ = desc.height > 0 ? desc.height : 720;
            title_ = desc.title ? desc.title : "Prism Player";
            NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable | NSWindowStyleMaskMiniaturizable;
            if (desc.resizable) style |= NSWindowStyleMaskResizable;
            const NSRect frame = NSMakeRect(80, 80, content_w_, content_h_);
            window_ = [[NSWindow alloc] initWithContentRect:frame styleMask:style
                                                    backing:NSBackingStoreBuffered defer:NO];
            if (!window_) { error = "NSWindow alloc failed"; return false; }
            [window_ setTitle:[NSString stringWithUTF8String:title_.c_str()]];
            PwhHostView* v = [[PwhHostView alloc] initWithFrame:frame];
            v.host = this;
            view_ = v;
            [window_ setContentView:view_];
            PwhHostDelegate* d = [[PwhHostDelegate alloc] init];
            d.host = this;
            delegate_ = d;
            [window_ setDelegate:d];
            [window_ makeKeyAndOrderFront:nil];
            [NSApp activateIgnoringOtherApps:YES];
            scale_ = static_cast<float>(window_.backingScaleFactor);
            if (scale_ <= 0.f) scale_ = 1.f;
            UpdateFb();
            if (desc.fullscreen) SetFullscreen(true);
            return true;
        }
    }

    void AppKitPlayerWindowHost::Destroy()
    {
        @autoreleasepool {
            if (window_) { [window_ setDelegate:nil]; [window_ close]; window_ = nil; }
            view_ = nil; delegate_ = nil;
        }
    }

    bool AppKitPlayerWindowHost::PumpEvents(std::vector<PlayerWindowEvent>& out)
    {
        @autoreleasepool {
            for (;;)
            {
                NSEvent* event = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                    untilDate:[NSDate distantPast]
                                                       inMode:NSDefaultRunLoopMode dequeue:YES];
                if (!event) break;
                [NSApp sendEvent:event];
            }
            out.insert(out.end(), pending_.begin(), pending_.end());
            pending_.clear();
            return !close_;
        }
    }

    PlayerNativeSurface AppKitPlayerWindowHost::GetNativeSurface() const
    {
        PlayerNativeSurface s{};
        s.handle = (__bridge void*)window_;
        s.display = (__bridge void*)view_;
        s.backend = PlayerWindowBackend::AppKit;
        return s;
    }

    void AppKitPlayerWindowHost::SetTitle(std::string_view title)
    {
        title_.assign(title.begin(), title.end());
        @autoreleasepool {
            if (window_) [window_ setTitle:[NSString stringWithUTF8String:title_.c_str()]];
        }
    }

    void AppKitPlayerWindowHost::SetFullscreen(bool fullscreen)
    {
        @autoreleasepool {
            if (!window_ || fullscreen_ == fullscreen) return;
            [window_ toggleFullScreen:nil];
            fullscreen_ = fullscreen;
        }
    }

    void AppKitPlayerWindowHost::UpdateFb()
    {
        fb_w_ = static_cast<int>(content_w_ * scale_ + 0.5f);
        fb_h_ = static_cast<int>(content_h_ * scale_ + 0.5f);
        if (fb_w_ < 1) fb_w_ = 1;
        if (fb_h_ < 1) fb_h_ = 1;
    }

    void AppKitPlayerWindowHost::OnClose()
    {
        close_ = true;
        PlayerWindowEvent e{};
        e.type = PlayerWindowEventType::CloseRequested;
        e.time = NowNs();
        pending_.push_back(e);
    }

    void AppKitPlayerWindowHost::OnResize()
    {
        @autoreleasepool {
            if (!view_) return;
            const NSSize sz = view_.bounds.size;
            content_w_ = static_cast<int>(sz.width) > 0 ? static_cast<int>(sz.width) : 1;
            content_h_ = static_cast<int>(sz.height) > 0 ? static_cast<int>(sz.height) : 1;
            scale_ = static_cast<float>(window_.backingScaleFactor);
            if (scale_ <= 0.f) scale_ = 1.f;
            UpdateFb();
            PlayerWindowEvent e{};
            e.type = PlayerWindowEventType::Resize;
            e.time = NowNs();
            e.width = content_w_; e.height = content_h_;
            e.scaleX = scale_; e.scaleY = scale_;
            pending_.push_back(e);
        }
    }

    void AppKitPlayerWindowHost::OnFocus(bool gained)
    {
        const std::uint64_t gen = (activity_ >> 1) + 1;
        activity_ = (gen << 1) | (gained ? 0u : 1u);
        PlayerWindowEvent e{};
        e.time = NowNs();
        e.type = gained ? PlayerWindowEventType::FocusGained : PlayerWindowEventType::FocusLost;
        pending_.push_back(e);
        e.type = gained ? PlayerWindowEventType::Resume : PlayerWindowEventType::Suspend;
        pending_.push_back(e);
    }

    void AppKitPlayerWindowHost::OnKey(unsigned short keyCode, bool down, NSString* chars)
    {
        const unsigned bit = PwhMapKeyCode(keyCode);
        if (bit)
        {
            PlayerWindowEvent e{};
            e.time = NowNs();
            e.keyBits = bit;
            if (down)
            {
                keys_ |= bit;
                e.type = PlayerWindowEventType::KeyDown;
                pending_.push_back(e);
                if (bit == kPwhKeyEscape) OnClose();
            }
            else
            {
                keys_ &= ~bit;
                e.type = PlayerWindowEventType::KeyUp;
                pending_.push_back(e);
            }
        }
        if (down && chars)
        {
            for (NSUInteger i = 0; i < chars.length; ++i)
            {
                const unichar c = [chars characterAtIndex:i];
                if (c < 32) continue;
                PlayerWindowEvent e{};
                e.type = PlayerWindowEventType::TextInput;
                e.time = NowNs();
                e.codepoint = c;
                pending_.push_back(e);
            }
        }
    }

    void AppKitPlayerWindowHost::OnPointer(PlayerWindowEventType type, NSPoint p,
                                           PlayerPointerButton button, float wheelY)
    {
        PlayerWindowEvent e{};
        e.type = type;
        e.time = NowNs();
        e.x = static_cast<float>(p.x);
        e.y = static_cast<float>(view_ ? (view_.bounds.size.height - p.y) : p.y);
        e.button = button;
        e.pressed = type == PlayerWindowEventType::PointerDown;
        e.wheelY = wheelY;
        pending_.push_back(e);
    }

    std::unique_ptr<PlayerWindowHost> CreateAppKitPlayerWindowHost(const PlayerWindowDesc& desc,
                                                                   std::string& error)
    {
        auto host = std::make_unique<AppKitPlayerWindowHost>();
        if (!host->Create(desc, error)) return nullptr;
        return host;
    }
}

@implementation PwhHostDelegate
- (BOOL)windowShouldClose:(id)sender { (void)sender; if (self.host) self.host->OnClose(); return NO; }
- (void)windowDidResize:(NSNotification*)n { (void)n; if (self.host) self.host->OnResize(); }
- (void)windowDidBecomeKey:(NSNotification*)n { (void)n; if (self.host) self.host->OnFocus(true); }
- (void)windowDidResignKey:(NSNotification*)n { (void)n; if (self.host) self.host->OnFocus(false); }
@end

@implementation PwhHostView
- (BOOL)acceptsFirstResponder { return YES; }
- (void)keyDown:(NSEvent*)e { if (self.host) self.host->OnKey(e.keyCode, true, e.characters); }
- (void)keyUp:(NSEvent*)e { if (self.host) self.host->OnKey(e.keyCode, false, nil); }
- (void)mouseMoved:(NSEvent*)e {
    if (self.host) self.host->OnPointer(prism::platform::PlayerWindowEventType::PointerMove,
        [self convertPoint:e.locationInWindow fromView:nil], prism::platform::PlayerPointerButton::NoButton, 0.f);
}
- (void)mouseDown:(NSEvent*)e {
    if (self.host) self.host->OnPointer(prism::platform::PlayerWindowEventType::PointerDown,
        [self convertPoint:e.locationInWindow fromView:nil], prism::platform::PlayerPointerButton::Left, 0.f);
}
- (void)mouseUp:(NSEvent*)e {
    if (self.host) self.host->OnPointer(prism::platform::PlayerWindowEventType::PointerUp,
        [self convertPoint:e.locationInWindow fromView:nil], prism::platform::PlayerPointerButton::Left, 0.f);
}
- (void)scrollWheel:(NSEvent*)e {
    if (self.host) self.host->OnPointer(prism::platform::PlayerWindowEventType::PointerWheel,
        [self convertPoint:e.locationInWindow fromView:nil], prism::platform::PlayerPointerButton::NoButton,
        static_cast<float>(e.scrollingDeltaY));
}
@end
#endif
