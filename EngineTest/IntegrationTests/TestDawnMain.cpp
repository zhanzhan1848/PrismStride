#if defined(ENABLE_WEBGPU) && ENABLE_WEBGPU

#include "TestDawnForwardRenderer.h"
#include <cstdio>
#include <iostream>

#ifdef __APPLE__
#include <AppKit/AppKit.hpp>
#endif

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#include "TestDawnSponza.h"
#include "DawnWebWorldGISuite.h"
#include <cstdlib>

extern "C" void EmscriptenInitInput();

static DawnSponzaRenderer* referenceRenderer = nullptr;
bool SetReferenceSunDirection(float yaw, float pitch) {
    if (!referenceRenderer) return false;
    referenceRenderer->SetSunDirection(yaw, pitch);
    return true;
}

static Engine_Test* g_test = nullptr;

void main_loop() {
    if (g_test) g_test->RenderFrame();
}

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    std::cout << "=== Dawn WebGPU WASM ===" << std::endl;

    // Optional diagnostic overrides from URL: ?width=256&height=144&spp=64&diagnostic=1
    // These reduce SwiftShader load for single-tier probes; not P0 acceptance specs.
    {
        const int diagW = EM_ASM_INT({
            const v = parseInt(new URLSearchParams(location.search).get("width") || "0", 10);
            return Number.isFinite(v) && v > 0 ? v : 0;
        });
        const int diagH = EM_ASM_INT({
            const v = parseInt(new URLSearchParams(location.search).get("height") || "0", 10);
            return Number.isFinite(v) && v > 0 ? v : 0;
        });
        const int diagSpp = EM_ASM_INT({
            const v = parseInt(new URLSearchParams(location.search).get("spp") || "0", 10);
            return Number.isFinite(v) && v > 0 ? v : 0;
        });
        if (diagW > 0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d", diagW);
            setenv("PRIMAL_WEBGPU_WIDTH", buf, 1);
        }
        if (diagH > 0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d", diagH);
            setenv("PRIMAL_WEBGPU_HEIGHT", buf, 1);
        }
        if (diagSpp > 0) {
            char buf[32];
            std::snprintf(buf, sizeof(buf), "%d", diagSpp);
            setenv("PRIMAL_WORLD_BOUNCE_SAMPLES", buf, 1);
        }
        if (EM_ASM_INT({ return new URLSearchParams(location.search).get("diagnostic") === "1"; })) {
            setenv("PRIMAL_WEBGPU_DIAGNOSTIC", "1", 1);
        }
    }

    if (EM_ASM_INT({ return new URLSearchParams(location.search).get("p4_wlg2") === "1"; })) {
        setenv("PRIMAL_P4_WLG2", "1", 1);
        setenv("PRIMAL_P4_LIGHT_AUDIT", "1", 1);
        if (EM_ASM_INT({ return new URLSearchParams(location.search).get("tier") === "constrained"; }))
            setenv("PRIMAL_DAWN_STORAGE_BUFFERS", "8", 1);
    }

    if (EM_ASM_INT({ return new URLSearchParams(location.search).get("mode") === "12"; })) {
        if (EM_ASM_INT({ return new URLSearchParams(location.search).get("p7_pressure") === "1"; })) {
            setenv("PRIMAL_P7_PRESSURE", "1", 1);
            setenv("PRIMAL_DAWN_STORAGE_BUFFERS", "8", 1);
            EM_ASM({
                window.setRenderMode?.(12, "VT memory pressure", "Local pool limits and recovery");
                window.hideLoading?.();
            });
        }
        if (EM_ASM_INT({ return new URLSearchParams(location.search).get("p6_vt") === "1"; })) {
            setenv("PRIMAL_P6_VT", "1", 1);
            if (EM_ASM_INT({ return new URLSearchParams(location.search).get("tier") === "constrained"; }))
                setenv("PRIMAL_DAWN_STORAGE_BUFFERS", "8", 1);
        }
        if (EM_ASM_INT({ return new URLSearchParams(location.search).get("p5b_fallback") === "1"; })) {
            setenv("PRIMAL_P5B_FALLBACK", "1", 1);
            if (EM_ASM_INT({ return new URLSearchParams(location.search).get("tier") === "constrained"; }))
                setenv("PRIMAL_DAWN_STORAGE_BUFFERS", "8", 1);
        }
        const int tierCode = EM_ASM_INT({
            const t = new URLSearchParams(location.search).get("tier");
            return t === "high" ? 1 : (t === "constrained" ? 2 : 0);
        });
        if (tierCode == 1) setenv("PRIMAL_DAWN_GI_TIER", "high", 1);
        else if (tierCode == 2) setenv("PRIMAL_DAWN_GI_TIER", "constrained", 1);
        else setenv("PRIMAL_DAWN_GI_TIER", "balanced", 1);
        static primal::tests::dawn_web_gi::DawnWebWorldGISuite suite;
        if (!suite.Initialize()) {
            std::cerr << "Failed to initialize Mode 12 (WebGPU World GI Suite)" << std::endl;
            return 1;
        }
        EmscriptenInitInput();
        EM_ASM({
            if (new URLSearchParams(location.search).get("p7_pressure") === "1") return;
            if (new URLSearchParams(location.search).get("p6_vt") === "1") {
                window.setRenderMode?.(12, "VT page sampling", "Resident tile and fallback mip");
            } else {
                window.setRenderMode?.(12, "World GI Suite", "Two-Room & Multi-Light WebGPU");
            }
            window.hideLoading?.();
        });
        emscripten_set_main_loop([] { suite.RenderLiveFrame(); }, 0, true);
    }

    if (EM_ASM_INT({ return new URLSearchParams(location.search).get("mode") === "11"; })) {
        static DawnSponzaRenderer renderer;
        setenv("PRIMAL_DAWN_SCREEN_PROBES_STAGE1", "1", 1);
        setenv("PRIMAL_DAWN_REFERENCE_RESOLUTION", "1", 1);
        setenv("PRIMAL_TEST_MODEL", "SponzaTangentFrames.model", 1);
        if (EM_ASM_INT({ return new URLSearchParams(location.search).get("world_gi") === "1"; })) {
            setenv("PRIMAL_DAWN_WORLD_GI", "1", 1);
            setenv("PRIMAL_TONE_ADAPT", "0", 1);
            setenv("PRIMAL_TONE_EV", "0.0", 1);
            const int tierCode = EM_ASM_INT({
                const t = new URLSearchParams(location.search).get("tier");
                return t === "high" ? 1 : (t === "constrained" ? 2 : 0);
            });
            if (tierCode == 1) setenv("PRIMAL_DAWN_GI_TIER", "high", 1);
            else if (tierCode == 2) setenv("PRIMAL_DAWN_GI_TIER", "constrained", 1);
        }
        if (!renderer.initialize()) {
            std::cerr << "Failed to initialize Mode 11" << std::endl;
            return 1;
        }
        referenceRenderer = &renderer;
        EmscriptenInitInput();
        EM_ASM({
            window.setRenderMode?.(11, "Dynamic GI", "Sponza");
            window.hideLoading?.();
        });
        emscripten_set_main_loop([] { renderer.run(); }, 0, true);
    }
    setenv("PRIMAL_DAWN_FORWARD_SHOWCASE", "1", 1);
    static Engine_Test test;
    g_test = &test;
    if (!test.initialize()) {
        std::cerr << "Failed to initialize" << std::endl;
        return 1;
    }
    EmscriptenInitInput();
    emscripten_run_script("if(window.hideLoading) window.hideLoading();");
    emscripten_set_main_loop(main_loop, 0, 1);
    test.shutdown();
    return 0;
}

#else // !__EMSCRIPTEN__

int main([[maybe_unused]] int argc, [[maybe_unused]] char* argv[]) {
    std::cout << "=== Dawn WebGPU RHI Backend Tests ===" << std::endl;

#ifdef __APPLE__
    NS::AutoreleasePool* pool = NS::AutoreleasePool::alloc()->init();
    Engine_Test test{};
    NS::Application* app = NS::Application::sharedApplication();
    app->setDelegate(&test);
    app->run();
    pool->release();
#else
    Engine_Test test{};
    if (!test.initialize()) {
        std::cerr << "Failed to initialize Dawn test suite" << std::endl;
        test.shutdown();
        return 1;
    }
    test.run();
    test.shutdown();
#endif

    std::cout << "=== Dawn WebGPU Tests Complete ===" << std::endl;
    return 0;
}

#endif // __EMSCRIPTEN__

#endif // ENABLE_WEBGPU
