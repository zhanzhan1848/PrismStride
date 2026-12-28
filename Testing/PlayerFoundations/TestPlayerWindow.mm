#import <AppKit/AppKit.h>
#import <AVFoundation/AVFoundation.h>
#include "../../Tools/PrimalPlayer/player_window.h"
#include "../../Tools/PrimalPlayer/PlayerActivity.h"
#include "../../Tools/PrimalPlayer/PlayerContentUI.h"
#include <cstdio>
#include <limits>
#include <string>
unsigned PlayerTestPlayingVoices();

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return 1; } } while (false)

int main(int argc, char** argv) {
    @autoreleasepool {
        CHECK(argc == 2);
        PlayerDrawableTimeout timeout;
        auto now = PlayerDrawableTimeout::Clock::now();
        CHECK(!timeout.Expired(true,now));
        CHECK(!timeout.Expired(false,now + std::chrono::seconds(3)));
        CHECK(!timeout.Expired(true,now + std::chrono::seconds(4)));
        CHECK(timeout.Expired(true,now + std::chrono::seconds(6)));
        NSView* view = (__bridge NSView*)PlayerWindowCreate(320, 240, "Player integration", 1);
        CHECK(view);
        PlayerWindowPump();
        NSWindow* window = view.window;
        const auto inspect = [] { return PlayerWindowActivity(); };
        CHECK(PlayerActivity::Suspended(inspect()) == (!NSApp.active || !window.keyWindow));
        // A key window cannot resume input or audio while the app is inactive.
        auto* notifications = NSNotificationCenter.defaultCenter;
        [notifications postNotificationName:NSApplicationDidResignActiveNotification object:NSApp];
        [window.delegate windowDidBecomeKey:nil];
        CHECK(PlayerActivity::Suspended(inspect()));
        [notifications postNotificationName:NSApplicationDidBecomeActiveNotification object:NSApp];
        CHECK(!PlayerActivity::Suspended(inspect()));
        auto down = [NSEvent keyEventWithType:NSEventTypeKeyDown location:NSZeroPoint modifierFlags:0
            timestamp:NSProcessInfo.processInfo.systemUptime windowNumber:window.windowNumber context:nil
            characters:@"w" charactersIgnoringModifiers:@"w" isARepeat:NO keyCode:13];
        [view keyDown:down];
        CHECK(PlayerWindowKeysAtTime(std::numeric_limits<int64_t>::max()) == kPlayerKeyW);
        NSURL* wav = [[NSURL fileURLWithPath:NSTemporaryDirectory()] URLByAppendingPathComponent:
            [NSUUID.UUID.UUIDString stringByAppendingPathExtension:@"wav"]];
        @autoreleasepool {
            AVAudioFormat* format = [[AVAudioFormat alloc] initStandardFormatWithSampleRate:16000 channels:1];
            AVAudioFile* file = [[AVAudioFile alloc] initForWriting:wav settings:format.settings error:nullptr];
            AVAudioPCMBuffer* data = [[AVAudioPCMBuffer alloc] initWithPCMFormat:format frameCapacity:16000];
            data.frameLength = data.frameCapacity;
            memset(data.floatChannelData[0], 0, data.frameLength * sizeof(float));
            CHECK([file writeFromBuffer:data error:nullptr]);
        }
        CHECK(PlayerAudioPlayFile(wav.fileSystemRepresentation, 0.f, 1));
        CHECK(PlayerTestPlayingVoices() == 1);
        auto initial = inspect();
        [window.delegate windowDidResignKey:nil];
        auto paused = inspect();
        CHECK(paused != initial && PlayerActivity::Suspended(paused));
        CHECK(PlayerTestPlayingVoices() == 0);
        [window.delegate windowDidMiniaturize:nil];
        [window.delegate windowDidBecomeKey:nil];
        CHECK(inspect() == paused);
        [window.delegate windowDidDeminiaturize:nil];
        auto resumed = inspect();
        CHECK(resumed != paused && !PlayerActivity::Suspended(resumed));
        [window.delegate windowDidBecomeKey:nil];
        CHECK(inspect() == resumed);
        CHECK(PlayerTestPlayingVoices() == 1);
        CHECK(PlayerWindowKeysAtTime(std::numeric_limits<int64_t>::max()) == 0);
        CHECK(PlayerContentUIOpen((__bridge void*)view,argv[1]));
        PlayerContentUIStep(1);
        NSTextField* caption = nil;
        for (NSView* sub in view.subviews)
            if ([sub.accessibilityIdentifier isEqual:@"primal.runtime.subtitle"]) caption = (NSTextField*)sub;
        std::fprintf(stderr,"subtitle role=%s text=%s hidden=%d\n", caption.accessibilityRole.UTF8String ?: "(none)", caption.stringValue.UTF8String ?: "(none)", (int)caption.hidden);
        CHECK(caption && !caption.hidden && [caption.accessibilityRole isEqual:NSAccessibilityStaticTextRole]);
        NSMenuItem* game = NSApp.mainMenu.itemArray.lastObject;
        NSMenu* languages = [game.submenu itemAtIndex:0].submenu;
        NSInteger zh = [languages indexOfItemWithTitle:@"简体中文"];
        CHECK(zh >= 0);
        [languages performActionForItemAtIndex:zh];
        CHECK([game.title isEqual:@"游戏"] && [caption.stringValue isEqual:@"通向庭院的大门已经打开。"]);
        CHECK([caption.accessibilityValue isEqual:caption.stringValue]);
        PlayerContentUIStep(75);
        CHECK([caption.stringValue isEqual:@"The guard returns to the courtyard."]);
        NSMenuItem* toggle = [game.submenu itemAtIndex:1];
        CHECK([toggle.title isEqual:@"显示字幕"] && [toggle.keyEquivalent isEqual:@"c"]);
        [game.submenu performActionForItemAtIndex:1];
        CHECK(caption.hidden && [game.submenu itemAtIndex:1].state == NSControlStateValueOff);
        [game.submenu performActionForItemAtIndex:1];
        CHECK(!caption.hidden);
        PlayerContentUIStep(165);
        CHECK(caption.hidden);
        PlayerContentUIStep(167);
        [view layoutSubtreeIfNeeded];
        CHECK(caption.frame.size.height > caption.font.pointSize * 2);
        CHECK(NSContainsRect(view.bounds, caption.frame));
        PlayerContentUIClose();
        const char* ids[]={"a","b"};
        const char* names[]={"Hall","Courtyard"};
        std::string request;
        PlayerWorldMenuInstall(ids,names,2,[](void* ctx,const char* op,const char* value) {
            *static_cast<std::string*>(ctx)=std::string(op)+":"+value;
        },&request);
        NSMenu* world=[NSApp.mainMenu itemWithTitle:@"World"].submenu;
        CHECK(world);
        for (auto pair : {std::pair{@"Save Game (Quick Slot)","save:quick"},
                          std::pair{@"Continue (Quick Slot)","load:quick"},
                          std::pair{@"Recover Previous Quick Save","previous:quick"},
                          std::pair{@"New Game","new:"},std::pair{@"Courtyard","switch:b"}}) {
            auto item=[world indexOfItemWithTitle:pair.first];
            CHECK(item >= 0);
            [world performActionForItemAtIndex:item];
            CHECK(request==pair.second);
        }
        PlayerWorldMenuStatus("Hall");
        CHECK([window.title hasSuffix:@"Hall"]);
        PlayerWorldMenuClose();
        CHECK(![NSApp.mainMenu itemWithTitle:@"World"]);
        PlayerWindowDestroy();
        [NSFileManager.defaultManager removeItemAtURL:wav error:nullptr];
        std::puts("PASS focus loss, held key, duplicate/overlapping events, language switch, fallback, subtitle interval, native accessibility role/value and caption toggle");
        return 0;
    }
}
