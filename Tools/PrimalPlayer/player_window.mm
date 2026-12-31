#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>
#import <QuartzCore/QuartzCore.h>

#include "player_window.h"
#include "PlayerInputStep.h"
#include "PlayerActivity.h"
#include "../../Engine/Common/CoreLogStream.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <thread>

static void PlayerAudioSetSuspended(bool suspended);

PlayerFramePool::PlayerFramePool() : pool_([[NSAutoreleasePool alloc] init]) {}
PlayerFramePool::~PlayerFramePool() { [(NSAutoreleasePool*)pool_ drain]; }

namespace {
NSApplication* g_app = nullptr;
NSWindow* g_window = nullptr;
NSView* g_content = nullptr;
bool g_shouldClose = false;
PlayerActivity g_activity;

// 输入状态（仅主线程触达——事件泵与 poll 都在主循环线程）。
unsigned g_keys = 0;
unsigned g_logic_keys = 0;
struct KeyTransition { std::int64_t time_ns; unsigned keys; unsigned movementEdge; };
std::deque<KeyTransition> g_key_transitions;

bool g_playerTiming = false;
std::uint64_t g_inputFrame = 0;
unsigned g_movementEdge = 0, g_pendingEdges = 0;

void SetKeys(NSEvent* event, unsigned keys) {
    if (keys == g_keys) return;
    const unsigned changed = keys ^ g_keys;
    g_keys = keys;
    using namespace std::chrono;
    // Event timestamps and systemUptime share the AppKit boot-time epoch.
    // Translate their difference to the same monotonic clock as the Player.
    const double age = [NSProcessInfo processInfo].systemUptime - event.timestamp;
    const auto now = duration_cast<nanoseconds>(steady_clock::now().time_since_epoch());
    auto stamp = now - duration_cast<nanoseconds>(duration<double>(age > 0.0 ? age : 0.0));
    if (!g_key_transitions.empty())
        stamp = std::max(stamp, nanoseconds(g_key_transitions.back().time_ns));
    unsigned edge = 0;
    constexpr unsigned movement = kPlayerKeyW | kPlayerKeyA | kPlayerKeyS | kPlayerKeyD | kPlayerKeyQ | kPlayerKeyE;
    if (g_playerTiming && (changed & movement)) {
        edge = ++g_movementEdge;
        ++g_pendingEdges;
        // Use host time for comparison with MTLDrawable.presentedTime. Leave
        // the logic scheduler's clamped steady_clock timestamp independent.
        const double nowHost = CACurrentMediaTime();
        const auto eventNs = event.timestamp > 0 ? static_cast<std::int64_t>((nowHost - age) * 1e9) : 0;
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputEdge] edge=" << edge
            << " pressed=" << int((keys & changed) != 0) << " event_ns=" << eventNs
            << " pump_ns=" << static_cast<std::int64_t>(nowHost * 1e9);
    }
    g_key_transitions.push_back({stamp.count(), keys, edge});
}
float g_look_dx = 0.f;
float g_look_dy = 0.f;
float g_scroll_dy = 0.f;
bool g_dragging = false;
float g_pointer_x = 0.f;
float g_pointer_y = 0.f;
int g_pointer_buttons = 0;
int g_pointer_pressed = 0;
int g_pointer_released = 0;
int g_ui_tab_pressed = 0;
int g_ui_shift_tab_pressed = 0;
int g_ui_backspace_pressed = 0;
unsigned g_ui_text_codepoint = 0;

void UpdateActivity(PlayerActivity::Reason reason, bool blocked) {
    if (!g_activity.Set(reason, blocked)) return;
    if (g_playerTiming)
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.AppKit] reason=" << int(reason)
            << " blocked=" << int(blocked) << " active=" << int(g_app.active) << " key=" << int(g_window.keyWindow)
            << " visible=" << int((g_window.occlusionState & NSWindowOcclusionStateVisible) != 0);
    g_keys = g_logic_keys = 0;
    g_pendingEdges = 0;
    g_key_transitions.clear();
    g_look_dx = g_look_dy = g_scroll_dy = 0;
    g_dragging = false;
    g_pointer_buttons = g_pointer_pressed = g_pointer_released = 0;
    g_ui_tab_pressed = g_ui_shift_tab_pressed = g_ui_backspace_pressed = 0;
    g_ui_text_codepoint = 0;
    PlayerAudioSetSuspended(PlayerActivity::Suspended(g_activity.Snapshot()));
}

static void UpdatePointerFromEvent(NSEvent* event, NSView* view)
{
    if (!event || !view) return;
    const NSPoint p = [view convertPoint:event.locationInWindow fromView:nil];
    const CGFloat h = view.bounds.size.height;
    // AppKit 原点在左下；UI 约定左上。
    g_pointer_x = static_cast<float>(p.x);
    g_pointer_y = static_cast<float>(h - p.y);
}

void SetShouldClose() { g_shouldClose = true; }

// keyCode → kPlayerKey* 位集（ANSI 布局虚拟键码；布局无关性够用——
// 运行时相机桥不追求文本输入级精确）。
unsigned KeyCodeBit(NSEvent* event)
{
    switch (event.keyCode) {
        case 13: return kPlayerKeyW;
        case 0:  return kPlayerKeyA;
        case 1:  return kPlayerKeyS;
        case 2:  return kPlayerKeyD;
        case 12: return kPlayerKeyQ;
        case 14: return kPlayerKeyE;
        case 126: return kPlayerKeyUpArrow;
        case 125: return kPlayerKeyDownArrow;
        case 123: return kPlayerKeyLeftArrow;
        case 124: return kPlayerKeyRightArrow;
        case 48: return kPlayerKeyTab;
        default: return 0;
    }
}
} // namespace

// Close-box handler: keep the window alive, flip the flag — the engine
// loop owns teardown order (surface → pipeline → engine must unwind
// before NSWindow goes away).
@interface PlayerWindowDelegate : NSObject <NSWindowDelegate> {
    NSUInteger menuDepth;
}
@end
@implementation PlayerWindowDelegate
- (void)windowDidResignKey:(NSNotification*)note { UpdateActivity(PlayerActivity::Focus, true); }
- (void)windowDidBecomeKey:(NSNotification*)note { UpdateActivity(PlayerActivity::Focus, false); }
- (void)windowDidMiniaturize:(NSNotification*)note { UpdateActivity(PlayerActivity::Background, true); }
- (void)windowDidDeminiaturize:(NSNotification*)note { UpdateActivity(PlayerActivity::Background, false); }
- (void)appInactive:(NSNotification*)note { UpdateActivity(PlayerActivity::Inactive, true); }
- (void)appActive:(NSNotification*)note { UpdateActivity(PlayerActivity::Inactive, false); }
- (void)appHidden:(NSNotification*)note { UpdateActivity(PlayerActivity::Hidden, true); }
- (void)appVisible:(NSNotification*)note { UpdateActivity(PlayerActivity::Hidden, false); }
- (void)menuOpened:(NSNotification*)note { if (menuDepth++ == 0) UpdateActivity(PlayerActivity::Menu, true); }
- (void)menuClosed:(NSNotification*)note { if (menuDepth && --menuDepth == 0) UpdateActivity(PlayerActivity::Menu, false); }
- (BOOL)windowShouldClose:(NSWindow*)window
{
    (void)window;
    SetShouldClose();
    return NO;
}
@end

// The menu operates on stable IDs. Labels can change or be translated independently.
@interface PlayerWorldMenuTarget : NSObject {
@public
    PlayerWorldMenuCommand dispatch;
    void* context;
}
- (void)invoke:(NSMenuItem*)sender;
@end
@implementation PlayerWorldMenuTarget
- (void)invoke:(NSMenuItem*)sender {
    NSArray* args = [sender representedObject];
    if (dispatch) dispatch(context,[args[0] UTF8String],[args[1] UTF8String]);
}
@end

static NSMenuItem* worldMenuItem;
static PlayerWorldMenuTarget* worldMenuTarget;
void PlayerWorldMenuClose(void) {
    if (worldMenuItem.menu) [worldMenuItem.menu removeItem:worldMenuItem];
    [worldMenuItem release];
    [worldMenuTarget release];
    worldMenuItem=nil;
    worldMenuTarget=nil;
}
void PlayerWorldMenuInstall(const char* const* ids,const char* const* names,unsigned count,
                            PlayerWorldMenuCommand command,void* context) {
    PlayerWorldMenuClose();
    NSMenu* bar=NSApp.mainMenu;
    if (!bar) {
        bar=[[[NSMenu alloc] init] autorelease];
        NSMenuItem* app=[bar addItemWithTitle:@"Prism Player" action:nil keyEquivalent:@""];
        app.submenu=[[[NSMenu alloc] initWithTitle:app.title] autorelease];
        [app.submenu addItemWithTitle:@"Quit Prism Player" action:@selector(terminate:) keyEquivalent:@"q"];
        NSApp.mainMenu=bar;
    }
    worldMenuTarget=[[PlayerWorldMenuTarget alloc] init];
    worldMenuTarget->dispatch=command;
    worldMenuTarget->context=context;
    worldMenuItem=[[bar addItemWithTitle:@"World" action:nil keyEquivalent:@""] retain];
    worldMenuItem.submenu=[[[NSMenu alloc] initWithTitle:@"World"] autorelease];
    auto add=[&](NSString* title,NSString* key,NSString* op,NSString* value) {
        auto* item=[worldMenuItem.submenu addItemWithTitle:title action:@selector(invoke:) keyEquivalent:key];
        item.target=worldMenuTarget;
        item.representedObject=@[op,value];
    };
    add(@"Save Game (Quick Slot)",@"s",@"save",@"quick");
    add(@"Continue (Quick Slot)",@"o",@"load",@"quick");
    add(@"Recover Previous Quick Save",@"",@"previous",@"quick");
    add(@"New Game",@"",@"new",@"");
    [worldMenuItem.submenu addItem:[NSMenuItem separatorItem]];
    for (unsigned i=0;i<count;++i) {
        NSString* title=[NSString stringWithUTF8String:names[i]];
        add(title,@"",@"switch",[NSString stringWithUTF8String:ids[i]]);
    }
}
void PlayerWorldMenuStatus(const char* text) {
    if (g_window && text) g_window.title=[@"Prism Player — " stringByAppendingString:[NSString stringWithUTF8String:text]];
}

// 输入视图：吃掉内容区全部键鼠事件（hitTest 返回 self，引擎挂进来的
// MTKView 只显示不参与命中），累计进全局状态供 PlayerWindowPollInput
// 快照消费。不做 addLocalMonitorForEventsMatchingMask（无 GUI 会话报
// unrecognized selector 的旧坑，2026-09-03 留痕①）。
@interface PlayerInputView : NSView
@end
@implementation PlayerInputView

- (BOOL)acceptsFirstResponder { return YES; }

// 引擎的 MTKView 是本视图的子视图且铺满内容区——默认命中测试会优先
// 派给最深的子视图；截获为本视图才能收到鼠标事件。
- (NSView*)hitTest:(NSPoint)point { (void)point; return self; }

- (void)keyDown:(NSEvent*)event
{
    if (event.keyCode == 53) { // Escape —— 与关闭按钮同一退出路径
        SetShouldClose();
        return;
    }
    if (event.keyCode == 48) { // Tab
        const bool shift = (event.modifierFlags & NSEventModifierFlagShift) != 0;
        if (shift) g_ui_shift_tab_pressed = 1;
        else g_ui_tab_pressed = 1;
        SetKeys(event, g_keys | kPlayerKeyTab);
        return;
    }
    if (event.keyCode == 51) { // Backspace
        g_ui_backspace_pressed = 1;
        return;
    }
    const unsigned bit = KeyCodeBit(event);
    if (bit != 0) {
        SetKeys(event, g_keys | bit);
        return;
    }
    // 文本 / IME 提交：取 characters 首码点（控制字符跳过）
    NSString* chars = event.characters;
    if (chars.length > 0) {
        const unichar c = [chars characterAtIndex:0];
        if (c >= 32) g_ui_text_codepoint = c;
        return;
    }
    [super keyDown:event];
}

- (void)keyUp:(NSEvent*)event
{
    const unsigned bit = KeyCodeBit(event);
    if (bit != 0) SetKeys(event, g_keys & ~bit);
}

- (void)flagsChanged:(NSEvent*)event
{
    const bool shift = (event.modifierFlags & NSEventModifierFlagShift) != 0;
    SetKeys(event, shift ? g_keys | kPlayerKeyShift : g_keys & ~kPlayerKeyShift);
}

- (void)mouseDown:(NSEvent*)event
{
    UpdatePointerFromEvent(event, self);
    g_dragging = true;
    g_pointer_buttons |= 1;
    g_pointer_pressed = 1;
}
- (void)mouseUp:(NSEvent*)event
{
    UpdatePointerFromEvent(event, self);
    g_dragging = false;
    g_pointer_buttons &= ~1;
    g_pointer_released = 1;
}
- (void)rightMouseDown:(NSEvent*)event { (void)event; g_dragging = true; }
- (void)rightMouseUp:(NSEvent*)event { (void)event; g_dragging = false; }

- (void)mouseDragged:(NSEvent*)event
{
    UpdatePointerFromEvent(event, self);
    // deltaX/deltaY 单位是点（points），主循环按灵敏度换算成度。
    g_look_dx += static_cast<float>(event.deltaX);
    g_look_dy += static_cast<float>(event.deltaY);
}
- (void)mouseMoved:(NSEvent*)event { UpdatePointerFromEvent(event, self); }
- (void)rightMouseDragged:(NSEvent*)event { [self mouseDragged:event]; }
- (void)otherMouseDragged:(NSEvent*)event { [self mouseDragged:event]; }

- (void)scrollWheel:(NSEvent*)event
{
    g_scroll_dy += static_cast<float>(event.scrollingDeltaY);
}

@end

void* PlayerWindowCreate(int width, int height, const char* title, int resizable)
{
    @autoreleasepool {
        const char* timing = std::getenv("PRIMAL_PLAYER_PRESENT_TIMING");
        g_playerTiming = timing && std::strcmp(timing, "1") == 0 && std::strcmp(getprogname(), "PrimalPlayer") == 0;
        g_inputFrame = g_movementEdge = g_pendingEdges = 0;
        g_shouldClose = false;
        UpdateActivity(PlayerActivity::Focus, false);
        UpdateActivity(PlayerActivity::Background, false);
        UpdateActivity(PlayerActivity::Menu, false);
        UpdateActivity(PlayerActivity::Inactive, false);
        UpdateActivity(PlayerActivity::Hidden, false);
        g_app = [NSApplication sharedApplication];
        [g_app setActivationPolicy:NSApplicationActivationPolicyRegular];
        [g_app finishLaunching];

        NSRect frame = NSMakeRect(0, 0, width, height);
        NSUInteger style = NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                           NSWindowStyleMaskMiniaturizable;
        if (resizable) style |= NSWindowStyleMaskResizable;
        g_window = [[NSWindow alloc] initWithContentRect:frame
                                               styleMask:style
                                                 backing:NSBackingStoreBuffered
                                                   defer:NO];
        NSString* nsTitle = [NSString stringWithUTF8String: title ? title : "Prism Player"];
        [g_window setTitle:nsTitle];
        if (resizable) [g_window setContentMinSize:NSMakeSize(320, 240)];
        [g_window center];

        g_content = [[PlayerInputView alloc] initWithFrame:frame];
        g_content.wantsLayer = YES;
        g_content.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        [g_window setContentView:g_content];

        PlayerWindowDelegate* delegate = [[PlayerWindowDelegate alloc] init];
        [g_window setDelegate:delegate];
        NSNotificationCenter* center = NSNotificationCenter.defaultCenter;
        [center addObserver:delegate selector:@selector(appInactive:) name:NSApplicationDidResignActiveNotification object:g_app];
        [center addObserver:delegate selector:@selector(appActive:) name:NSApplicationDidBecomeActiveNotification object:g_app];
        [center addObserver:delegate selector:@selector(appHidden:) name:NSApplicationDidHideNotification object:g_app];
        [center addObserver:delegate selector:@selector(appVisible:) name:NSApplicationDidUnhideNotification object:g_app];
        // Keep the delegate alive for the process lifetime (no ARC here —
        // matches the -fno-exceptions non-ARC build of the other tools).
        [[NSNotificationCenter defaultCenter] addObserver:delegate selector:@selector(menuOpened:)
            name:NSMenuDidBeginTrackingNotification object:nil];
        [[NSNotificationCenter defaultCenter] addObserver:delegate selector:@selector(menuClosed:)
            name:NSMenuDidEndTrackingNotification object:nil];

        // 相机桥：内容视图兼任 first responder 接收键鼠（Esc 在其 keyDown
        // 里走关闭路径）。退出路径 = 关闭按钮 / Esc，行为一致。
        [g_window makeFirstResponder:g_content];
        [g_window makeKeyAndOrderFront:nil];
        [g_app activateIgnoringOtherApps:YES];
        return (void*)g_content;
    }
}

// MoltenVK can report a callback time even for a drawable that was
// never displayed. Observe only this Player's layer, in timing runs.
@interface PlayerTimingLayer : CAMetalLayer {
    uint64_t nextId;
}
@end

@implementation PlayerTimingLayer
- (id<CAMetalDrawable>)nextDrawable {
    id<CAMetalDrawable> image = [super nextDrawable];
    if (image) {
        const uint64_t ordinal = ++nextId;
        [image addPresentedHandler:^(id<MTLDrawable> item) {
            PRIMAL_LOG_STREAM(Info, "Player") << "[Player.NativeDisplay] id=" << ordinal
                << " actual_ns=" << static_cast<uint64_t>(item.presentedTime * 1e9);
        }];
    }
    return image;
}
@end

void* PlayerWindowNativeWindow(void) {
    // The macOS native-window entry is used by PlayerVulkanSurfaceOpen.
    // The Metal path already observes the exact drawable it presents.
    if (g_playerTiming && ![g_content.layer isKindOfClass:[PlayerTimingLayer class]]) {
        g_content.layer = [PlayerTimingLayer layer];
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.NativeTiming] source=CAMetalLayer";
    }
    return (void*)g_window;
}

uint64_t PlayerWindowActivity(void) { return g_activity.Snapshot(); }

void PlayerWindowContentSize(uint32_t* width, uint32_t* height)
{
    const NSSize size = g_content.bounds.size;
    *width = static_cast<uint32_t>(size.width);
    *height = static_cast<uint32_t>(size.height);
}

int PlayerWindowPump(void)
{
    if (!g_app || g_shouldClose) return 0;
    @autoreleasepool {
        for (;;) {
            NSEvent* event = [g_app
                nextEventMatchingMask:NSEventMaskAny
                            untilDate:[NSDate distantPast]
                               inMode:NSDefaultRunLoopMode
                              dequeue:YES];
            if (!event) break;
            if (g_playerTiming && !g_movementEdge && event.type == NSEventTypeKeyDown) {
                PRIMAL_LOG_STREAM(Info, "Player") << "[Player.KeyPump] active=" << int(g_app.active)
                    << " key_window=" << int(g_window.keyWindow)
                    << " input_responder=" << int(g_window.firstResponder == g_content);
            }
            [g_app sendEvent:event];
        }
        [g_app updateWindows];
        // A new window can still be awaiting its first activation. Until then
        // AppKit has sent no resign notification to suspend the Player.
        UpdateActivity(PlayerActivity::Inactive, !g_app.active);
        UpdateActivity(PlayerActivity::Focus, !g_window.keyWindow);
    }
    return g_shouldClose ? 0 : 1;
}

void PlayerWindowPollInput(PlayerInputState* out)
{
    if (!out) return;
    // One poll per active window frame, after any suspension. An edge pair
    // batched by AppKit can cancel out before the camera sees either state.
    if (g_playerTiming) {
        ++g_inputFrame;
        const auto pollNs = static_cast<std::int64_t>(CACurrentMediaTime() * 1e9);
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputFocus] render_frame=" << g_inputFrame
            << " active=" << int(g_app.active) << " key_window=" << int(g_window.keyWindow)
            << " input_responder=" << int(g_window.firstResponder == g_content) << " poll_ns=" << pollNs;
        if (g_pendingEdges) {
            PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputPoll] render_frame=" << g_inputFrame
                << " edge=" << g_movementEdge << " edges=" << g_pendingEdges
                << " poll_ns=" << pollNs;
            g_pendingEdges = 0;
        }
    }
    out->keys = g_keys;
    out->look_dx = g_look_dx;
    out->look_dy = g_look_dy;
    out->scroll_dy = g_scroll_dy;
    out->dragging = g_dragging ? 1 : 0;
    out->pointer_x = g_pointer_x;
    out->pointer_y = g_pointer_y;
    out->pointer_buttons = g_pointer_buttons;
    out->pointer_pressed = g_pointer_pressed;
    out->pointer_released = g_pointer_released;
    out->ui_tab_pressed = g_ui_tab_pressed;
    out->ui_shift_tab_pressed = g_ui_shift_tab_pressed;
    out->ui_backspace_pressed = g_ui_backspace_pressed;
    out->ui_text_codepoint = g_ui_text_codepoint;
    g_look_dx = 0.f;
    g_look_dy = 0.f;
    g_scroll_dy = 0.f;
    g_pointer_pressed = 0;
    g_pointer_released = 0;
    g_ui_tab_pressed = g_ui_shift_tab_pressed = g_ui_backspace_pressed = 0;
    g_ui_text_codepoint = 0;
}

void PlayerWindowWaitForMovementStep(const prism::simulation::RuntimeClock& clock,
                                     std::chrono::steady_clock::time_point previous)
{
    constexpr unsigned movement = kPlayerKeyW | kPlayerKeyA | kPlayerKeyS | kPlayerKeyD | kPlayerKeyQ | kPlayerKeyE;
    // Leave bursts, short taps and unrelated UI input to the normal queue.
    // movementEdge is a diagnostic ID and is zero outside timing runs.
    if (g_key_transitions.size() != 1 || !((g_logic_keys ^ g_keys) & movement)) return;
    using namespace std::chrono;
    const auto now = steady_clock::now();
    const auto age = duration_cast<nanoseconds>(now.time_since_epoch()) -
                     nanoseconds(g_key_transitions.front().time_ns);
    const auto wait = player_input::WaitForMovementStep(clock, duration_cast<nanoseconds>(now - previous), age);
    if (wait.count() > 0) std::this_thread::sleep_until(now + wait);
}

unsigned PlayerWindowKeysAtTime(int64_t boundary_ns)
{
    while (!g_key_transitions.empty() && g_key_transitions.front().time_ns <= boundary_ns) {
        g_logic_keys = g_key_transitions.front().keys;
        if (const auto edge = g_key_transitions.front().movementEdge)
            PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputLogic] render_frame=" << g_inputFrame
                << " edge=" << edge << " boundary_steady_ns=" << boundary_ns;
        g_key_transitions.pop_front();
    }
    return g_logic_keys;
}

// audio S1 的停止入口在文件尾部定义（AVFoundation 段），此处前置声明。
void PlayerAudioStopAll(void);

void PlayerWindowDestroy(void)
{
    g_keys = g_logic_keys = 0;
    g_key_transitions.clear();
    @autoreleasepool {
        PlayerAudioStopAll();
        if (g_window) {
            id delegate = g_window.delegate;
            [[NSNotificationCenter defaultCenter] removeObserver:delegate];
            g_window.delegate = nil;
            [g_window orderOut:nil];
            [g_window release];
            [delegate release];
            g_window = nullptr;
        }
        [g_content release];
        g_content = nullptr;
    }
}

// ---- audio S1（2026-10-14）：AVAudioPlayer 播放 --------------------------
#import <AVFoundation/AVFoundation.h>

// audio S2（2026-10-15）：带声像播放 + 活动声源更新（volume/pan 每帧写）。
static NSMutableArray* g_audio_players = nil;
static NSMutableArray* g_audio_voices = nil;   // 与 g_audio_players 并存：带声像源
static NSMutableSet* g_paused_voices = nil;

static bool StartVoice(AVAudioPlayer* voice) {
    if (!PlayerActivity::Suspended(g_activity.Snapshot())) return [voice play];
    if (![voice prepareToPlay]) return false;
    if (!g_paused_voices) g_paused_voices = [[NSMutableSet alloc] init];
    [g_paused_voices addObject:voice];
    return true;
}

#ifdef PRIMAL_WINDOW_TEST
unsigned PlayerTestPlayingVoices() {
    unsigned count = 0;
    for (AVAudioPlayer* voice in g_audio_players) if (voice.playing) ++count;
    return count;
}
#endif

static void PlayerAudioSetSuspended(bool suspended)
{
    if (suspended) {
        if (!g_paused_voices) g_paused_voices = [[NSMutableSet alloc] init];
        for (AVAudioPlayer* voice in g_audio_players) {
            if (!voice.playing) continue;
            [g_paused_voices addObject:voice];
            [voice pause];
        }
    } else {
        for (AVAudioPlayer* voice in g_paused_voices) [voice play];
        [g_paused_voices removeAllObjects];
    }
}

int PlayerAudioPlaySpatial(const char* path, float volume, float pan, int loop)
{
    if (!path || !*path) return 0;
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]
                                isDirectory:NO];
        NSError* error = nil;
        AVAudioPlayer* player = [[AVAudioPlayer alloc] initWithContentsOfURL:url
                                                                       error:&error];
        if (!player || error) return 0;
        player.volume = volume < 0.f ? 0.f : (volume > 1.f ? 1.f : volume);
        player.pan = pan < -1.f ? -1.f : (pan > 1.f ? 1.f : pan);
        player.numberOfLoops = loop ? -1 : 0;
        if (!StartVoice(player)) { [player release]; return 0; }
        if (!g_audio_voices) g_audio_voices = [[NSMutableArray alloc] init];
        [g_audio_voices addObject:player];
        if (!g_audio_players) g_audio_players = [[NSMutableArray alloc] init];
        [g_audio_players addObject:player];   // stop-all 共管
        [player release];
        return 1;
    }
}

void PlayerAudioStopVoice(int index)
{
    if (index < 0 || index >= (int)g_audio_voices.count) return;
    id voice = g_audio_voices[index];
    if (voice == [NSNull null]) return;
    [voice stop];
    [g_paused_voices removeObject:voice];
    [g_audio_players removeObject:voice];
    g_audio_voices[index] = [NSNull null];
    while (g_audio_voices.lastObject == [NSNull null]) [g_audio_voices removeLastObject];
}

int PlayerAudioVoiceCount(void) { return g_audio_voices ? (int)g_audio_voices.count : 0; }

void PlayerAudioUpdateVoice(int index, float volume, float pan)
{
    if (!g_audio_voices || index < 0 || index >= (int)g_audio_voices.count) return;
    AVAudioPlayer* p = g_audio_voices[index];
    if ((id)p == [NSNull null]) return;
    p.volume = volume < 0.f ? 0.f : (volume > 1.f ? 1.f : volume);
    p.pan = pan < -1.f ? -1.f : (pan > 1.f ? 1.f : pan);
}




int PlayerAudioPlayFile(const char* path, float volume, int loop)
{
    if (!path || !*path) return 0;
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]
                                isDirectory:NO];
        NSError* error = nil;
        AVAudioPlayer* player = [[AVAudioPlayer alloc] initWithContentsOfURL:url
                                                                       error:&error];
        if (!player || error) {
            std::fprintf(stderr, "[player] audio open failed: %s (%s)\n", path,
                         error ? error.localizedDescription.UTF8String : "unknown");
            return 0;
        }
        player.volume = volume < 0.f ? 0.f : (volume > 1.f ? 1.f : volume);
        player.pan = 0.f;   // audio S2：声像由宿主每帧更新（见 UpdateAudioVoice）
        player.numberOfLoops = loop ? -1 : 0;   // -1 = 循环到 stop
        player.enableRate = NO;
        if (!StartVoice(player)) {
            std::fprintf(stderr, "[player] audio play failed: %s\n", path);
            [player release];
            return 0;
        }
        if (!g_audio_players) g_audio_players = [[NSMutableArray alloc] init];
        [g_audio_players addObject:player];
        [player release];
        return 1;
    }
}

void PlayerAudioStopAll(void)
{
    @autoreleasepool {
        for (AVAudioPlayer* p in g_audio_players) [p stop];
        [g_audio_players removeAllObjects];
        [g_audio_voices removeAllObjects];
        [g_paused_voices removeAllObjects];
    }
}
