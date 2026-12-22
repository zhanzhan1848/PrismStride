#import <AppKit/AppKit.h>
#import <QuartzCore/CAMetalLayer.h>

namespace primal::test {

// Fit the 1080p light fixture in a single desktop window. The Metal surface
// still receives the full pixel extent, independent of the AppKit point size.
void ConfigureLightWindow(void* handle, unsigned scale) {
    NSWindow* window = (__bridge NSWindow*)handle;
    NSRect area = window.screen.visibleFrame;
    [window setFrameTopLeftPoint:NSMakePoint(NSMaxX(area) - NSWidth(window.frame), NSMaxY(area))];
    CAMetalLayer* layer = [CAMetalLayer layer];
    layer.contentsScale = scale;
    window.contentView.wantsLayer = YES;
    window.contentView.layer = layer;
}

// Keep the opt-in timing window visible on its own desktop only.
void KeepPresentationWindowVisible(void* handle) {
    NSWindow* window = (__bridge NSWindow*)handle;
    window.level = NSFloatingWindowLevel;
}

bool PresentationWindowVisible(void* handle) {
    NSWindow* window = (__bridge NSWindow*)handle;
    return (window.occlusionState & NSWindowOcclusionStateVisible) != 0;
}

} // namespace primal::test
