// Project-authored strings and captions for native, keyboard/VoiceOver-accessible game controls.
#import <Foundation/Foundation.h>
#import <QuartzCore/QuartzCore.h>
#import <TargetConditionals.h>
#if TARGET_OS_IPHONE
#import <UIKit/UIKit.h>
extern "C" void PlayerIOSSetContentMenuOpen(bool);
@interface PlayerMenuButton : UIButton {
    NSUInteger presentation;
}
@end
@implementation PlayerMenuButton
- (void)contextMenuInteraction:(UIContextMenuInteraction*)interaction
    willDisplayMenuForConfiguration:(UIContextMenuConfiguration*)configuration
    animator:(id<UIContextMenuInteractionAnimating>)animator {
    [super contextMenuInteraction:interaction willDisplayMenuForConfiguration:configuration animator:animator];
    ++presentation;
    PlayerIOSSetContentMenuOpen(true);
}
- (void)contextMenuInteraction:(UIContextMenuInteraction*)interaction
    willEndForConfiguration:(UIContextMenuConfiguration*)configuration
    animator:(id<UIContextMenuInteractionAnimating>)animator {
    [super contextMenuInteraction:interaction willEndForConfiguration:configuration animator:animator];
    const NSUInteger closing = presentation;
    if (animator) [animator addCompletion:^{
        if (self.window && self->presentation == closing) PlayerIOSSetContentMenuOpen(false);
    }];
    else PlayerIOSSetContentMenuOpen(false);
}
@end
#else
#import <AppKit/AppKit.h>
#endif
#include "PlayerContentUI.h"
#include <cstdio>

static bool Text(id value) {
    return [value isKindOfClass:NSString.class] && [(NSString*)value length] > 0;
}

@interface PlayerContentMenu : NSObject
@property(nonatomic, strong) NSDictionary* languages;
@property(nonatomic, strong) NSArray<NSString*>* codes;
@property(nonatomic, strong) NSString* fallback;
@property(nonatomic, strong) NSString* language;
@property(nonatomic, strong) NSString* captionKey;
@property BOOL showsCaptions;
#if TARGET_OS_IPHONE
@property(nonatomic, strong) UIButton* button;
@property(nonatomic, strong) UILabel* caption;
#else
@property(nonatomic, strong) NSMenuItem* menuItem;
@property(nonatomic, strong) NSMenu* previousMenu;
@property(nonatomic, strong) NSTextField* caption;
#endif
@end

@implementation PlayerContentMenu
- (NSString*)label:(NSString*)key {
    return self.languages[self.language][key] ?: self.languages[self.fallback][key];
}
- (void)showCaption {
    NSString* text = self.showsCaptions && self.captionKey ? [self label:self.captionKey] : @"";
    self.caption.hidden = text.length == 0;
#if TARGET_OS_IPHONE
    self.caption.text = text;
    self.caption.accessibilityLanguage = self.captionKey && self.languages[self.language][self.captionKey] ? self.language : self.fallback;
    if (text.length && UIAccessibilityIsVoiceOverRunning())
        UIAccessibilityPostNotification(UIAccessibilityAnnouncementNotification, text);
#else
    self.caption.stringValue = text;
    self.caption.accessibilityValue = text;
    if (text.length) NSAccessibilityPostNotificationWithUserInfo(self.caption,
        NSAccessibilityAnnouncementRequestedNotification,
        @{ NSAccessibilityAnnouncementKey:text, NSAccessibilityPriorityKey:@(NSAccessibilityPriorityMedium) });
#endif
}

- (void)refresh {
#if TARGET_OS_IPHONE
    UIButton* button = self.button;
    [button setTitle:[self label:@"menu"] forState:UIControlStateNormal];
    button.accessibilityLabel = [self label:@"menu"];
    NSMutableArray* choices = [NSMutableArray array];
    __weak PlayerContentMenu* weakSelf = self;
    for (NSString* code in self.codes) {
        UIAction* a = [UIAction actionWithTitle:self.languages[code][@"name"] image:nil identifier:nil
            handler:^(UIAction* action) { weakSelf.language = code; [weakSelf refresh]; }];
        a.state = [code isEqual:self.language] ? UIMenuElementStateOn : UIMenuElementStateOff;
        [choices addObject:a];
    }
    UIAction* toggle = [UIAction actionWithTitle:[self label:@"captions"] image:nil identifier:nil
        handler:^(UIAction* action) { weakSelf.showsCaptions = !weakSelf.showsCaptions; [weakSelf refresh]; }];
    toggle.state = self.showsCaptions ? UIMenuElementStateOn : UIMenuElementStateOff;
    button.menu = [UIMenu menuWithChildren:@[[UIMenu menuWithTitle:[self label:@"language"] children:choices],toggle]];
#else
    NSString* title = [self label:@"menu"];
    NSMenu* menu = [[NSMenu alloc] initWithTitle:title];
    NSMenuItem* languages = [menu addItemWithTitle:[self label:@"language"] action:nil keyEquivalent:@""];
    languages.submenu = [[NSMenu alloc] initWithTitle:languages.title];
    for (NSString* code in self.codes) {
        NSMenuItem* item = [languages.submenu addItemWithTitle:self.languages[code][@"name"]
            action:@selector(selectLanguage:) keyEquivalent:@""];
        item.target = self;
        item.representedObject = code;
        item.state = [code isEqual:self.language] ? NSControlStateValueOn : NSControlStateValueOff;
    }
    NSMenuItem* toggle = [menu addItemWithTitle:[self label:@"captions"] action:@selector(toggleCaptions:) keyEquivalent:@"c"];
    toggle.keyEquivalentModifierMask = NSEventModifierFlagCommand | NSEventModifierFlagShift;
    toggle.target = self;
    toggle.state = self.showsCaptions ? NSControlStateValueOn : NSControlStateValueOff;
    self.menuItem.title = title;
    self.menuItem.submenu = menu;
#endif
    [self showCaption];
}
#if !TARGET_OS_IPHONE
- (void)selectLanguage:(NSMenuItem*)sender {
    self.language = sender.representedObject;
    [self refresh];
}
- (void)toggleCaptions:(id)sender { self.showsCaptions = !self.showsCaptions; [self refresh]; }
#endif
@end

static PlayerContentMenu* menu;
static NSArray* cues;
static NSUInteger nextCue;
static NSString* activeKey;

static void OnUI(dispatch_block_t block) {
    if (NSThread.isMainThread) block();
    else dispatch_sync(dispatch_get_main_queue(), block);
}

static bool ValidStep(id number) {
    if (![number isKindOfClass:NSNumber.class] || CFGetTypeID((__bridge CFTypeRef)number) == CFBooleanGetTypeID()) return false;
    const double value = [number doubleValue];
    return value >= 0 && value <= 9007199254740991. && value == [number unsignedLongLongValue];
}

bool PlayerContentUIOpen(void* host, const char* catalogPath) {
    if (!host || !catalogPath) return false;
    NSData* data = [NSData dataWithContentsOfFile:[NSString stringWithUTF8String:catalogPath]];
    id root = data ? [NSJSONSerialization JSONObjectWithData:data options:0 error:nullptr] : nil;
    if (![root isKindOfClass:NSDictionary.class] || ![root[@"version"] isEqual:@1]) return false;
    NSString* fallback = root[@"default"];
    NSDictionary* languages = root[@"languages"];
    if (!Text(fallback) || ![languages isKindOfClass:NSDictionary.class] || !languages[fallback]) return false;
    for (NSString* code in languages) {
        NSDictionary* strings = languages[code];
        if (![strings isKindOfClass:NSDictionary.class] || !Text(strings[@"name"])) return false;
        for (NSString* key in strings) if (!Text(strings[key])) return false;
    }
    for (NSString* key in @[@"menu",@"language",@"captions"])
        if (!Text(languages[fallback][key])) return false;
    NSArray* timeline = root[@"subtitles"] ?: @[];
    if (![timeline isKindOfClass:NSArray.class]) return false;
    uint64_t previousEnd = 0;
    for (NSDictionary* cue in timeline) {
        if (![cue isKindOfClass:NSDictionary.class] || !ValidStep(cue[@"start"]) || !ValidStep(cue[@"end"])
            || !Text(cue[@"key"]) || !Text(languages[fallback][cue[@"key"]])) return false;
        uint64_t start = [cue[@"start"] unsignedLongLongValue], end = [cue[@"end"] unsignedLongLongValue];
        if (start < previousEnd || end <= start) return false;
        previousEnd = end;
    }
    cues = timeline;
    nextCue = 0;
    activeKey = nil;
    OnUI(^{
        menu = [PlayerContentMenu new];
        menu.fallback = fallback;
        menu.languages = languages;
        NSMutableArray* codes = [[languages.allKeys sortedArrayUsingSelector:@selector(compare:)] mutableCopy];
        [codes removeObject:fallback];
        [codes insertObject:fallback atIndex:0];
        menu.codes = codes;
        menu.language = [NSBundle preferredLocalizationsFromArray:codes].firstObject ?: fallback;
        menu.showsCaptions = YES;
#if TARGET_OS_IPHONE
        UIView* view = ((__bridge UIView*)host).superview;
        UIButton* button = [[PlayerMenuButton alloc] initWithFrame:CGRectZero];
        button.configuration = UIButtonConfiguration.tintedButtonConfiguration;
        button.backgroundColor = UIColor.secondarySystemBackgroundColor;
        button.showsMenuAsPrimaryAction = YES;
        button.translatesAutoresizingMaskIntoConstraints = NO;
        menu.button = button;
        [view addSubview:button];
        [NSLayoutConstraint activateConstraints:@[[button.leadingAnchor constraintEqualToAnchor:view.safeAreaLayoutGuide.leadingAnchor constant:12],
            [button.topAnchor constraintEqualToAnchor:view.safeAreaLayoutGuide.topAnchor constant:6],
            [button.widthAnchor constraintLessThanOrEqualToAnchor:view.safeAreaLayoutGuide.widthAnchor multiplier:0.45],
            [button.heightAnchor constraintGreaterThanOrEqualToConstant:44]]];
        UILabel* label = [UILabel new];
        label.numberOfLines = 0;
        label.adjustsFontForContentSizeCategory = YES;
        label.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
        label.textColor = UIColor.whiteColor;
        label.backgroundColor = UIColor.blackColor;
        label.textAlignment = NSTextAlignmentCenter;
        label.isAccessibilityElement = YES;
#else
        NSView* view = (__bridge NSView*)host;
        menu.previousMenu = NSApp.mainMenu;
        NSMenu* bar = NSApp.mainMenu ?: [[NSMenu alloc] initWithTitle:@""];
        if (!bar.numberOfItems) {
            NSMenuItem* app = [bar addItemWithTitle:@"Prism Player" action:nil keyEquivalent:@""];
            app.submenu = [[NSMenu alloc] initWithTitle:app.title];
            NSMenuItem* close = [app.submenu addItemWithTitle:NSLocalizedString(@"Close", nil) action:@selector(performClose:) keyEquivalent:@"w"];
            close.target = view.window;
        }
        menu.menuItem = [bar addItemWithTitle:@"" action:nil keyEquivalent:@""];
        NSApp.mainMenu = bar;
        NSTextField* label = [NSTextField wrappingLabelWithString:@""];
        label.drawsBackground = YES;
        label.backgroundColor = NSColor.blackColor;
        label.textColor = NSColor.whiteColor;
        label.alignment = NSTextAlignmentCenter;
        [label setAccessibilityElement:YES];
        label.accessibilityRole = NSAccessibilityStaticTextRole;
        label.accessibilityIdentifier = @"primal.runtime.subtitle";
        // Surface views may be attached after the UI. Keep the caption above their layers.
        label.wantsLayer = YES;
        label.layer.zPosition = 100;
#endif
        menu.caption = label;
        label.translatesAutoresizingMaskIntoConstraints = NO;
        [view addSubview:label];
        [NSLayoutConstraint activateConstraints:@[[label.centerXAnchor constraintEqualToAnchor:view.centerXAnchor],
            [label.widthAnchor constraintLessThanOrEqualToAnchor:view.widthAnchor multiplier:0.90],
#if TARGET_OS_IPHONE
            [label.topAnchor constraintEqualToAnchor:button.bottomAnchor constant:8]
#else
            [label.bottomAnchor constraintEqualToAnchor:view.bottomAnchor constant:-12]
#endif
        ]];
        [menu refresh];
    });
    PlayerContentUIStep(0);
    return true;
}
void PlayerContentUIStep(std::uint64_t step) {
    while (nextCue < cues.count && step >= [cues[nextCue][@"end"] unsignedLongLongValue]) ++nextCue;
    NSDictionary* cue = nextCue < cues.count ? cues[nextCue] : nil;
    NSString* key = cue && step >= [cue[@"start"] unsignedLongLongValue] ? cue[@"key"] : nil;
    if (activeKey == key || [activeKey isEqual:key]) return;
    activeKey = key;
    OnUI(^{ menu.captionKey = key; [menu showCaption]; });
}
void PlayerContentUIClose() {
    OnUI(^{
        if (!menu) return;
#if TARGET_OS_IPHONE
        PlayerIOSSetContentMenuOpen(false);
        [menu.button removeFromSuperview];
#else
        if (menu.menuItem.menu) [menu.menuItem.menu removeItem:menu.menuItem];
        NSApp.mainMenu = menu.previousMenu;
#endif
        [menu.caption removeFromSuperview];
        menu = nil;
    });
    cues = nil;
    activeKey = nil;
}
