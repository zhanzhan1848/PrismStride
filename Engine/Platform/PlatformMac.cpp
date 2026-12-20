#ifdef __APPLE__
#include "Platform.h"
#include "PlatformTypes.h"
#define NS_PRIVATE_IMPLEMENTATION
#define CA_PRIVATE_IMPLEMENTATION
#include <OSAPI/MAC/AppKit/AppKit.hpp>
#include <CoreGraphics/CGGeometry.h>
#include <CoreFoundation/CoreFoundation.h>
#include <atomic>

// T4.6.5 part 29: NSWindowWillCloseNotification observer installer.
// Defined in PlatformMacWindowDelegate.mm with C linkage.
extern "C" void primal_install_window_close_observer();

namespace prism::platform
{
	namespace
	{

		struct window_info
		{
			void*		    hwnd{ nullptr };
			CGRect	        client_area{ { 0, 0 }, { 1920, 1080 } };
			CGRect			fullscreen_area{};
			CGPoint		    top_left{ 0, 0 };
			bool			is_fullscreen{ false };
			bool			is_closed{ false };
			bool			is_external{ false };
		};

		utl::free_list<window_info> windows;

		// T4.6.5 part 29: flipped to true by NSWindowWillCloseNotification
		// observer (installed by PlatformMacWindowDelegate.mm). Per-window
		// info.is_closed is never set by current engine code; this global is
		// the only signal source. Test render loop polls window::is_closed()
		// which returns true once ANY window is closed. Sufficient for tests
		// with a single window; multi-window scenarios would need per-window
		// tracking via NSWindowDelegate + hwnd-keyed map (deferred).
		std::atomic<bool> g_any_window_closed{ false };

		window_info& get_from_id(window_id id)
		{
			assert(windows[id].hwnd);
			return windows[id];
		}

		bool resized{ false };

        void resize_window(window_id id, u32 width, u32 height)
        {
            window_info& info{ get_from_id(id) };

            // External windows are hosted by an external UI process (e.g. an
            // Avalonia contentView). The host owns the frame; the engine just
            // needs the size tracked. Calling setFrame on the host view
            // triggers AppKit to dispatch setFrame:display:, which crashes
            // the host view because it does not respond to that selector.
            if (info.is_external)
            {
                info.client_area.size.width = static_cast<CGFloat>(width);
                info.client_area.size.height = static_cast<CGFloat>(height);
                return;
            }

            NS::Window* window = static_cast<NS::Window*>(info.hwnd);

            CGRect frame{ { info.client_area.origin.x, info.client_area.origin.y },
            { static_cast<CGFloat>(width), static_cast<CGFloat>(height) } };

            window->setFrame(frame, true);

            info.client_area.size.width = static_cast<CGFloat>(width);
            info.client_area.size.height = static_cast<CGFloat>(height);
        }

		void set_window_fullscreen(window_id id, bool is_fullscreen)
		{
			window_info& info{ get_from_id(id) };
			if (info.is_fullscreen != is_fullscreen)
			{
				info.is_fullscreen = is_fullscreen;
                NS::Window* window = static_cast<NS::Window*>(info.hwnd);
				if (is_fullscreen)
				{
					CGRect rect{ window->frame() };
					info.top_left.x = rect.origin.x;
					info.top_left.y = rect.origin.y;
				}
				else
				{
					window->toggleFullScreen(nullptr);
				}
			}
		}

		bool is_window_fullscreen(window_id id)
		{
			return get_from_id(id).is_fullscreen;
		}

		window_handle get_window_handle(window_id id)
		{
			return get_from_id(id).hwnd;
		}

		void set_window_caption(window_id id, const char* caption)
		{
			window_info& info{ get_from_id(id) };
            NS::Window* window = static_cast<NS::Window*>(info.hwnd);
			window->setTitle(caption);
		}

		math::u32v4 get_window_size(window_id id)
		{
			window_info& info{ get_from_id(id) };

			return { (u32)info.client_area.origin.x, (u32)info.client_area.origin.y, (u32)(info.client_area.size.width + info.client_area.origin.x), (u32)(info.client_area.size.height + info.client_area.origin.y) };
		}

		bool is_window_closed(window_id id)
		{
			// T4.6.5 part 29: check both per-window flag (legacy, never set today)
			// and the global close-notification flag (set by observer in
			// PlatformMacWindowDelegate.mm when NSWindowWillCloseNotification fires).
			return get_from_id(id).is_closed || g_any_window_closed.load(std::memory_order_relaxed);
		}
	}// anonymous namespace

	// T4.6.5 part 29: called from PlatformMacWindowDelegate.mm's NSWindowWillClose
	// observer. Sets the global flag polled by is_window_closed.
	void notify_any_window_closed()
	{
		g_any_window_closed.store(true, std::memory_order_relaxed);
	}

	window create_window(const window_init_info* init_info /* = nullptr */)
	{
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
		// iOS 宿主（Samples/LiveScanRelighting）没有 NSWindow：宿主把 UIView
		// 经 parent 传入，语义与桌面嵌入路径一致——登记为 external 窗口，
		// metal_surface::create() 走 iOS 分支把 MTKView addSubview 到宿主视图。
		if (!init_info) return {};
		return register_external_window(init_info->parent,
			init_info->width, init_info->height);
#else
		// T4.6.5 part 29: install NSWindowWillCloseNotification observer on
		// first window creation. The observer (defined in
		// PlatformMacWindowDelegate.mm) sets g_any_window_closed on close,
		// breaking test render loops that poll window::is_closed().
		static bool observer_installed = []{ primal_install_window_close_observer(); return true; }();
		(void)observer_installed;

		window_proc callback{ init_info ? init_info->callback : nullptr };
		window_handle parent{ init_info ? init_info->parent : nullptr };

		window_info info{};
		info.client_area = { { static_cast<CGFloat>(init_info->left), static_cast<CGFloat>(init_info->top) }, { static_cast<CGFloat>(init_info->width), static_cast<CGFloat>(init_info->height) } };
		info.top_left = { static_cast<CGFloat>(init_info->left), static_cast<CGFloat>(init_info->top) };

		// Create an instance of the window class
		info.hwnd = NS::Window::alloc()->init(
			info.client_area,
			NS::WindowStyleMaskClosable|NS::WindowStyleMaskTitled,
			NS::BackingStoreBuffered,
			false
		);

		if (info.hwnd)
		{
			NS::Window* nsWindow = static_cast<NS::Window*>(info.hwnd);
			// if (callback) SetWindowLongPtr(info.hwnd, 0, (LONG_PTR)callback);
			if (init_info->caption)
			{
				nsWindow->setTitle(init_info->caption);
			}
			nsWindow->makeKeyAndOrderFront(nullptr);
			// T4.6.5 part 30.4: makeKeyAndOrderFront is queued; the window
			// server doesn't actually paint until the run loop spins. If
			// create_window runs inside applicationDidFinishLaunching and the
			// caller then blocks the main thread for ~60s of heavy init
			// (StandardRenderPipeline::InitializeSubsystems), the user sees
			// nothing. Force one event drain so the window appears immediately.
			while (CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0, false) == kCFRunLoopRunHandledSource) {}

			window_id id{ (id::id_type)windows.add(info) };

			return window{ id };
		}

		return {};
#endif // TARGET_OS_IPHONE
	}

	void remove_window(window_id id)
	{
		window_info& info{ get_from_id(id) };
		info.hwnd = nullptr;
		windows.remove(id);
	}

	window register_external_window(window_handle handle, u32 width, u32 height)
	{
		window_info info{};
		// Editor bridge path: the host NSWindow/NSView is owned by the Avalonia UI
		// process, not by the engine. We now store the host handle so the core's
		// create_surface -> metal_surface::create_external() path can attach the
		// MTKView as a subview itself, instead of pushing that responsibility to
		// the bridge layer.
		info.hwnd = handle;
		info.client_area = { { 0.f, 0.f }, { static_cast<CGFloat>(width), static_cast<CGFloat>(height) } };
		info.is_external = true;
		window_id id{ (id::id_type)windows.add(info) };
		return window{ id };
	}
}

#include "IncludeWindowCPP.h"
#endif // MacOS