// Opt-in macOS input for the fresh, default-layout editor in e2e_sponza_editor.py.
import AppKit
import CoreGraphics
import Foundation

let args = CommandLine.arguments
let pid = pid_t(args[1])!
let exe = URL(fileURLWithPath: args[2]).resolvingSymlinksInPath().path
guard let app = NSRunningApplication(processIdentifier: pid),
      app.executableURL?.resolvingSymlinksInPath().path == exe else { exit(2) }

if args[3] == "quit" { exit(app.terminate() ? 0 : 6) }

func isFront() -> Bool { NSWorkspace.shared.frontmostApplication?.processIdentifier == pid }
if args[3] == "focus" {
    _ = app.activate(options: [.activateAllWindows])
    // The app can be active with its viewport behind another window.
    var window: CFTypeRef?
    if AXUIElementCopyAttributeValue(AXUIElementCreateApplication(pid),
                                     kAXMainWindowAttribute as CFString, &window) == .success {
        AXUIElementPerformAction(window as! AXUIElement, kAXRaiseAction as CFString)
    }
    RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.35))
    for _ in 0..<40 {
        if isFront() { exit(0) }
        // NSWorkspace updates the active application on the main run loop.
        RunLoop.current.run(until: Date(timeIntervalSinceNow: 0.05))
    }
    exit(3)
}
guard isFront() else { exit(3) }
if args[3] == "key" {
    // postToPid returns no status when macOS refuses synthetic input.
    guard CGPreflightPostEventAccess() else {
        fputs("macOS denied keyboard event posting (CGPreflightPostEventAccess=false). No key sent.\n", stderr)
        exit(7)
    }
    let code = CGKeyCode(args[4])!
    CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: true)!.postToPid(pid)
    Thread.sleep(forTimeInterval: Double(args[5])!)
    CGEvent(keyboardEventSource: nil, virtualKey: code, keyDown: false)!.postToPid(pid)
} else {
    // Exclude floating tooltips from the default-layout main window search.
    let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
        as! [[String: Any]]
    let visible = windows.filter { $0[kCGWindowLayer as String] as? Int == 0 }
    guard let target = visible.first(where: {
        guard $0[kCGWindowOwnerPID as String] as? Int32 == pid,
              let frame = CGRect(dictionaryRepresentation: $0[kCGWindowBounds as String] as! CFDictionary)
        else { return false }
        return frame.width >= 600 && frame.height >= 400
    }),
          let bounds = CGRect(dictionaryRepresentation: target[kCGWindowBounds as String] as! CFDictionary)
    else { fputs("No visible test window of expected size\n", stderr); exit(4) }
    if args[3] == "window" {
        print(target[kCGWindowNumber as String] as! UInt32)
        exit(0)
    }
    guard args[3] == "click" || args[3] == "wheel" else { exit(5) }
    let point = CGPoint(x: bounds.minX + bounds.width * Double(args[4])!,
                        y: bounds.minY + bounds.height * Double(args[5])!)
    // A tap targets the on-screen point. Recheck the exact window immediately
    // before every event so switching apps interrupts the gesture.
    let number = target[kCGWindowNumber as String] as! UInt32
    let events: [CGEventType] = args[3] == "wheel"
        ? [.mouseMoved, .scrollWheel] : [.mouseMoved, .leftMouseDown, .leftMouseUp]
    for kind in events {
        let windows = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID)
            as! [[String: Any]]
        let hit = windows.first {
            $0[kCGWindowLayer as String] as? Int == 0 &&
            CGRect(dictionaryRepresentation: $0[kCGWindowBounds as String] as! CFDictionary)?.contains(point) == true
        }
        guard isFront(), hit?[kCGWindowNumber as String] as? UInt32 == number else {
            fputs("Test window covered at \(kind) by \(hit?[kCGWindowOwnerName as String] ?? "unknown"); no event sent\n", stderr)
            exit(4)
        }
        if kind == .scrollWheel {
            let scroll = CGEvent(scrollWheelEvent2Source: nil, units: .line, wheelCount: 1, wheel1: 3, wheel2: 0, wheel3: 0)!
            scroll.location = point
            scroll.post(tap: .cghidEventTap)
        } else {
            CGEvent(mouseEventSource: nil, mouseType: kind, mouseCursorPosition: point, mouseButton: .left)!
                .post(tap: .cghidEventTap)
        }
        Thread.sleep(forTimeInterval: 0.12)
    }
}
