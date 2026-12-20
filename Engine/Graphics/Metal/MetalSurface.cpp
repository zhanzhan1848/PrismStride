#include "MetalSurface.h"

#include <iostream>
#include <CoreGraphics/CoreGraphics.h>
#include <objc/objc.h>
#include <objc/message.h>
#include <OSAPI/MAC/AppKit/NSView.hpp>
#include "MetalCore.h"
#include "Engine/Common/CoreLogStream.h"

// C entry point into PassThroughMTKView.mm. The editor's embedded
// (create_external) path uses this to allocate a PassThroughMTKView
// subclass instance — the subclass overrides -hitTest: to return nil
// so the view passes pointer events through to the Avalonia controls
// underneath. The subclass is layout-compatible with the C++ MTK::View
// wrapper (the wrapper is a pure facade with no data members — see
// OSAPI/MAC/Foundation/NSObject.hpp), so reinterpret_cast<MTK::View*>
// is sound and the existing 2 call sites (MetalCore.cpp:47,
// MetalPostProcess.cpp:195) that use `static_cast<MTK::View*>(
// surface->view())` continue to work without any changes.
extern "C" void* PassThroughMTKView_Create(void* device, double x, double y, double w, double h);

namespace prism::graphics::metal
{
    namespace
    {

    } // anonymous namespace

bool metal_surface::create()
    {
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        // iOS 宿主路径：register_external_window 语义下 _window.handle() 是宿主
        // UIView（PlatformMac.cpp::create_window 的 iOS 分支转 register_external_window）。
        // 与桌面 create_external 同构——MTKView addSubview 到宿主视图并铺满。
        // 注意：传入的 w/h 是渲染目标分辨率（像素）；frame 取宿主 bounds（点），
        // drawableSize 显式设为渲染分辨率（与 blit 目标一致）。
        //
        // UIKit 线程纪律（2026-11-27 模拟器+真机实测，两处硬崩教训）：
        //  1. 视图层级/frame 变更必须主线程——后台 addSubview 触发
        //     NSInternalInconsistencyException；
        //  2. MTKView 的 **创建**（UIView init 即触碰布局引擎）同样必须主
        //     线程——宿主主线程建过 AutoLayout（加载遮罩）后，后台线程任何
        //     布局访问都是硬崩。因此 iOS 分支的 创建+配置+挂载 全程
        //     dispatch_sync 主队列；桌面分支维持原路径。
        _is_external = true;
        NS::View* host = static_cast<NS::View*>(_window.handle());
        if (!host) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[metal_surface::create] iOS host view is null" << std::endl;
            return false;
        }
        _host_view = host;
        __block BOOL attached = NO;
        dispatch_sync(dispatch_get_main_queue(), ^{
            const CGRect host_bounds = host->bounds();
            _mtk_view = MTK::View::alloc()->init(
                CGRect{ { 0.f, 0.f },
                        { host_bounds.size.width, host_bounds.size.height } },
                core::get_device());
            if (!_mtk_view) return;
            _mtk_view->setColorPixelFormat( MTL::PixelFormat::PixelFormatRGBA16Float );
            _mtk_view->setClearColor( MTL::ClearColor::Make( 1.0, 0.0, 0.0, 1.0 ) );
            _mtk_view->setPaused( true );
            _mtk_view->setEnableSetNeedsDisplay( true );
            _mtk_view->setAutoresizingMask(2u | 16u); // width+height sizable
            reinterpret_cast<void (*)(struct objc_object*, SEL, BOOL)>(objc_msgSend)(
                reinterpret_cast<struct objc_object*>(host),
                sel_registerName("setClipsToBounds:"), YES);
            host->addSubview(_mtk_view);
            // 显式固定 drawable 尺寸并关闭自动重算：渲染线程 draw 期间不再
            // 触碰布局引擎，渲染分辨率=引擎传入的 --width/--height。
            // （MTK::View C++ 封装未暴露 autoResizeDrawable/frame，走 msgSend。）
            reinterpret_cast<void (*)(struct objc_object*, SEL, BOOL)>(objc_msgSend)(
                reinterpret_cast<struct objc_object*>(_mtk_view),
                sel_registerName("setAutoResizeDrawable:"), NO);
            _mtk_view->setDrawableSize(CGSizeMake(
                static_cast<CGFloat>(_window.width()),
                static_cast<CGFloat>(_window.height())));
            // iOS UIView 只有无参 setNeedsDisplay（带 BOOL 的 setNeedsDisplay:
            // 是 macOS NSView 形态——iOS 上 unrecognized selector 崩溃）。
            reinterpret_cast<void (*)(struct objc_object*, SEL)>(objc_msgSend)(
                reinterpret_cast<struct objc_object*>(_mtk_view),
                sel_registerName("setNeedsDisplay"));
            attached = YES;
            // 层级诊断（纯 C++ 文件只能用 msgSend 取 POD；完整 UIKit 层级
            // 枚举在宿主 player_window_ios.mm 首帧回调里打印）。
            const CGRect host_frame = reinterpret_cast<CGRect (*)(struct objc_object*, SEL)>(
                objc_msgSend)(reinterpret_cast<struct objc_object*>(host),
                              sel_registerName("frame"));
            const CGRect mtk_frame = reinterpret_cast<CGRect (*)(struct objc_object*, SEL)>(
                objc_msgSend)(reinterpret_cast<struct objc_object*>(_mtk_view),
                              sel_registerName("frame"));
            const BOOL mtk_hidden = reinterpret_cast<BOOL (*)(struct objc_object*, SEL)>(
                objc_msgSend)(reinterpret_cast<struct objc_object*>(_mtk_view),
                              sel_registerName("isHidden"));
            std::fprintf(stderr,
                "[ios][surface] host frame=(%.0f,%.0f,%.0f,%.0f) mtkview frame=(%.0f,%.0f,%.0f,%.0f) hidden=%d drawable=%.0fx%.0f\n",
                host_frame.origin.x, host_frame.origin.y, host_frame.size.width, host_frame.size.height,
                mtk_frame.origin.x, mtk_frame.origin.y, mtk_frame.size.width, mtk_frame.size.height,
                (int)mtk_hidden,
                _mtk_view->drawableSize().width, _mtk_view->drawableSize().height);
        });
        if (attached != YES) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[metal_surface::create] iOS MTKView create/attach failed" << std::endl;
            return false;
        }
        return true;
#else
        CGRect frame = (CGRect){ { 0.f, 0.f }, { static_cast<CGFloat>(_window.width()), static_cast<CGFloat>(_window.height()) } };
        _mtk_view = MTK::View::alloc()->init(
            frame,
            core::get_device()
        );

        if(!_mtk_view)
        {
            PRIMAL_LOG_STREAM(Error, "RHI") << "Failed to create MTKView" << std::endl;
            return false;
        }

        _mtk_view->setColorPixelFormat( MTL::PixelFormat::PixelFormatRGBA16Float );
        _mtk_view->setClearColor( MTL::ClearColor::Make( 1.0, 0.0, 0.0, 1.0 ) );
        _mtk_view->setPaused( true );
        _mtk_view->setEnableSetNeedsDisplay( true );

        // 设置颜色空间以确保正确的颜色显示和调试一致性
        // 对于HDR内容使用扩展sRGB颜色空间，确保Xcode调试器和实际窗口显示一致
        // _mtk_view->setColorSpace(CGColorSpaceCreateWithName(kCGColorSpaceLinearSRGB));

        // _view_delegate = new metal_surface_delegate();
        // _mtk_view->setDelegate( _view_delegate );

        NS::Window* window = static_cast<NS::Window*>(_window.handle());
        if (!window) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[metal_surface::create] window handle is null, skipping contentView attach" << std::endl;
            return false;
        }
        window->setContentView( _mtk_view );
        window->makeKeyAndOrderFront( nullptr );

        return true;
#endif
    }

    void metal_surface::release()
    {
        if (_mtk_view)
        {
            // For externally-attached MTKViews (create_external) the
            // engine owns the MTKView lifetime but the host NSView owns
            // its position in the view hierarchy. Detach it explicitly
            // before release() — otherwise the host keeps a pointer to a
            // freed ObjC object, leaving a phantom view on screen (and
            // risking a crash on the next layout pass when AppKit
            // dispatches setFrame:display: to a freed target).
            if (_is_external)
            {
                // NS::Object::sendMessage is protected, so we drop down
                // to the public objc_msgSend C API. removeFromSuperview
                // takes no arguments and returns void. The variadic-cast
                // pattern is the Apple-recommended way to call
                // objc_msgSend from C++. We spell out `objc_object*`
                // rather than `id` because prism::id is a namespace in
                // Engine/Common/Id.h and shadows the Objective-C `id`
                // typedef in this translation unit.
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
                // iOS：removeFromSuperview 同样是布局引擎变更——shutdown 在
                // 渲染线程执行，必须回到主线程（同 create 的线程纪律）。
                dispatch_sync(dispatch_get_main_queue(), ^{
                    reinterpret_cast<void (*)(struct objc_object*, SEL)>(objc_msgSend)(
                        reinterpret_cast<struct objc_object*>(_mtk_view),
                        sel_registerName("removeFromSuperview"));
                });
#else
                reinterpret_cast<void (*)(struct objc_object*, SEL)>(objc_msgSend)(
                    reinterpret_cast<struct objc_object*>(_mtk_view),
                    sel_registerName("removeFromSuperview"));
#endif
            }
            _mtk_view->release();
        }
        _external_view = nullptr;
    }

    bool metal_surface::create_external()
    {
        // The "hwnd" of an externally-registered window is actually the
        // host NSView (set by platform::register_external_window). We use it
        // as the parent for the MTKView so the engine's forward pipeline
        // renders into the Avalonia-owned contentView.
        _host_view = reinterpret_cast<NS::View*>(_window.handle());
        if (!_host_view) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[metal_surface::create_external] host view is null" << std::endl;
            return false;
        }
        _is_external = true;

        // Validate the host view has non-zero bounds BEFORE allocating the
        // MTKView. The editor's MTKViewHost is a NativeControlHost whose
        // child NSView is laid out by Avalonia; if TryInitializeFromLayout
        // is called before the host's child has been laid out
        // (parent.Bounds = 0,0), the host's NSView.bounds is {{0,0},{0,0}}.
        // Allocating a MTKView with frame {0,0,0,0} produces a CAMetalLayer
        // whose drawableSize is 0,0; the first call to currentDrawable then
        // returns either nil or a drawable whose backing texture is invalid.
        // Either way, the first presentDrawable: block fires inside the
        // GPU completion queue with a freed / invalid drawable and we
        // crash with the EXC_BAD_ACCESS at
        // -[_MTLCommandBuffer presentDrawable:options:]_block_invoke
        // signature. Bail out cleanly so the editor can retry the next
        // layout pass when the host is actually laid out.
        const CGRect hostBounds = _host_view->bounds();
        if (hostBounds.size.width <= 0.0 || hostBounds.size.height <= 0.0) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[metal_surface::create_external] host view has zero-size "
                         "bounds (" << hostBounds.size.width << "x"
                      << hostBounds.size.height << "); deferring until layout pass" << std::endl;
            _is_external = false;
            _host_view = nullptr;
            return false;
        }

        const CGFloat width  = static_cast<CGFloat>(_window.width());
        const CGFloat height = static_cast<CGFloat>(_window.height());

        // Allocate a PassThroughMTKView (subclass of MTKView) so the
        // view's -hitTest: returns nil and pointer events fall through
        // to the Avalonia controls underneath.
        void* raw_view = PassThroughMTKView_Create(
            core::get_device(), 0.0, 0.0,
            hostBounds.size.width, hostBounds.size.height);
        if (!raw_view) {
            PRIMAL_LOG_STREAM(Error, "RHI") << "[metal_surface::create_external] PassThroughMTKView alloc failed" << std::endl;
            return false;
        }
        _mtk_view = reinterpret_cast<MTK::View*>(raw_view);

        // Match the legacy path's MTKView settings so the surface is
        // driven manually (RenderFrame calls pView->draw() in end_frame).
        _mtk_view->setColorPixelFormat(MTL::PixelFormat::PixelFormatBGRA8Unorm);
        _mtk_view->setDepthStencilPixelFormat(MTL::PixelFormat::PixelFormatDepth32Float_Stencil8);
        _mtk_view->setClearColor(MTL::ClearColor::Make(0.10f, 0.10f, 0.10f, 1.0f));
        _mtk_view->setPaused(true);
        _mtk_view->setEnableSetNeedsDisplay(true);

        // AppKit sizes the embedded view with the Avalonia host. The renderer
        // owns the drawable dimensions independently of the Retina backing scale.
        reinterpret_cast<void (*)(struct objc_object*, SEL, BOOL)>(objc_msgSend)(
            reinterpret_cast<struct objc_object*>(_mtk_view),
            sel_registerName("setAutoResizeDrawable:"), NO);
        _mtk_view->setDrawableSize(CGSizeMake(width, height));
        _mtk_view->setAutoresizingMask(2u | 16u);

        // NSView.clipsToBounds (macOS 14+): contain the MTKView within the
        // host view even if a frame update races Avalonia's native child
        // layout — without this the render surface can transiently (or
        // persistently) paint over sibling editor panels (the "render
        // surface floats above Content Browser / Build Log" mislayer).
        reinterpret_cast<void (*)(struct objc_object*, SEL, BOOL)>(objc_msgSend)(
            reinterpret_cast<struct objc_object*>(_host_view),
            sel_registerName("setClipsToBounds:"), YES);

        _host_view->addSubview(_mtk_view);

        _mtk_view->setNeedsDisplay(true);
        return true;
    }

    void metal_surface::set_external_frame(s32 x, s32 y, u32 w, u32 h)
    {
        if (!_is_external || !_mtk_view || !_host_view) return;

        // The MTKView's autoresizing mask (width+height sizable, set in
        // create_external) makes AppKit keep it filling the host view as
        // Avalonia resizes/repositions that host. Here we must only sync
        // the drawable resolution. Setting an explicit frame computed from
        // _host_view->bounds() races Avalonia's native child update (the
        // managed LayoutUpdated fires BEFORE the native frame lands), so
        // the frame gets computed against stale bounds and the surface is
        // left misaligned/oversized — the editor-side "错误叠层" bug. The
        // x/y parameters stay in the signature for ABI stability and are
        // intentionally ignored.
        (void)x; (void)y;
        _mtk_view->setDrawableSize(CGSizeMake(static_cast<CGFloat>(w), static_cast<CGFloat>(h)));
    }

    void metal_surface::resize(u32 w, u32 h)
    {
        if (w == 0 || h == 0) return;

        // Update the platform window's stored size so metal_surface::width()
        // /height() and downstream consumers (rendering passes, frame_info)
        // see the new dimensions. resize_window is a no-op when w/h match
        // the platform's stored value, so this is cheap on a no-op resize.
        _window.resize(w, h);

        if (!_mtk_view) return;

#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        // UIKit sizes the view in points. The render target sizes its backing in pixels.
        dispatch_sync(dispatch_get_main_queue(), ^{
            _mtk_view->setDrawableSize(CGSizeMake(w, h));
        });
        return;
#endif
        // For embedded views AppKit will apply the host's frame delta. An
        // explicit setFrame here would apply the same delta a second time.
        if (!_is_external) {
            _mtk_view->setFrame(CGRect{
                { 0.f, 0.f },
                { static_cast<CGFloat>(w), static_cast<CGFloat>(h) }
            });
        }
        _mtk_view->setDrawableSize(CGSizeMake(
            static_cast<CGFloat>(w), static_cast<CGFloat>(h)));
    }
}
