#pragma once
#include "DawnVTPageProbe.h"
#include "Engine/Common/CoreLogStream.h"
#include "Engine/Graphics/VirtualTexture/MemoryPressure.h"
#include <chrono>
#include <memory>
#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

namespace primal::tests::dawn_sponza {

// Only the two page textures and page table belong to this engine pool.
// Staging, verification target and canvas are fixed test infrastructure.
class DawnPressureProbe {
    using Pages = DawnVTPageProbe;
    static constexpr u32 PageBytes = Pages::Tile * Pages::Tile * 4;
    static constexpr u32 Full = 2 * PageBytes + sizeof(Pages::Table);
    static constexpr u32 High = Full * 3 / 2, Tight = Full * 9 / 10, Impossible = Full / 2;
    static constexpr u32 Window = 600;

public:
    static bool Requested() {
        const char* flag = std::getenv("PRIMAL_P7_PRESSURE");
        return flag && !std::strcmp(flag, "1");
    }

    Pages& Current() { return *pages_; }

    template<class Draw>
    bool Run(DawnDevice& device, std::ostringstream& report, u32 seconds, Draw draw) {
        WGPULimits limits = WGPU_LIMITS_INIT;
        if (wgpuDeviceGetLimits(device.GetNativeDevice(), &limits) != WGPUStatus_Success ||
            limits.maxStorageBuffersPerShaderStage != 8 || limits.maxSampledTexturesPerShaderStage < 2 ||
            device.IsSoftwareAdapter() || !Build(device, Demand(0))) return false;

        graphics::vt::MemoryPressure gate{2}, shadow{2};
        u32 frame = 0, shadowFrame = Window, shrinks = 0, restores = 0, floorFrames = 0, gap = 0;
        u32 rebuilt = 0;
        std::ostringstream events;
        using Clock = std::chrono::steady_clock;
        auto last = Clock::now();
        double active = 0;
#ifdef __EMSCRIPTEN__
        u32 hidden = 0, visible = 0;
        EM_ASM({
            window.__PRIMAL_P7_HIDDEN = document.hidden ? 1 : 0;
            document.addEventListener('visibilitychange', () => {
                if (document.hidden) ++window.__PRIMAL_P7_HIDDEN;
            });
        });
#endif
        auto fail = [&](int line) {
            PRIMAL_LOG_STREAM(Error, "Dawn") << "[P7] line=" << line << " frame=" << frame
                << " checks=" << checks_ << " faults=" << faults_ << " deviceLost=" << device.IsDeviceLost();
            return false;
        };
#ifdef __EMSCRIPTEN__
        // Pause submissions while the tab is hidden.
        // The interval spanning an interruption earns no active time.
        auto waitVisible = [&] {
            while (EM_ASM_INT({ return document.hidden; })) emscripten_sleep(100);
            const u32 transitions = EM_ASM_INT({ return window.__PRIMAL_P7_HIDDEN; });
            if (hidden != transitions) {
                last = Clock::now();
                hidden = transitions;
            }
        };
        waitVisible();
#endif
        // Fixed 600-frame windows. First observe without a signal, then shadow
        // P0 recovery, then apply it. Every second cycle also forces a residual
        // gap at the root before the explicit limit returns to its high value.
        do {
            const u32 cycle = frame / Window, f = frame % Window;
            const bool tight = f >= 60 && f < 240;
            const u32 cap = !cycle ? 0 : !tight ? High : cycle >= 3 && cycle % 2 ? Impossible : Tight;
            const u32 before = Usage();
            const auto d = (cycle == 1 ? shadow : gate).step(before, cap, PageBytes, Blocks());
            if (cycle < 2) {
                if (before != Full || (!cycle && d.limit != 2)) return fail(__LINE__);
                if (cycle == 1 && d.limit == 1 && shadowFrame == Window) shadowFrame = f;
            } else if (d.limit != Blocks()) {
                if (d.limit == 1) {
                    if (!Drop()) return fail(__LINE__);
                    ++shrinks;
                } else {
                    if (!Restore(Demand(frame))) return fail(__LINE__);
                    ++restores;
                }
                if (shrinks + restores > 1) events << ',';
                events << "{\"frame\":" << frame << ",\"capBytes\":" << cap
                       << ",\"beforeBytes\":" << before << ",\"afterBytes\":" << Usage()
                       << ",\"expectedReleaseBytes\":" << d.expected
                       << ",\"checksum\":" << checksum_ << '}';
            }
            if (Blocks() == 1) {
                ++floorFrames;
                if (cap == Impossible) gap = Usage() - cap;
            } else if (frame != 3 * Window && page_ != Demand(frame)) {
                // Drain the old mapping before overwriting the same tile.
                if (!Publish(Pages::Root) || !Load(Demand(frame))) return fail(__LINE__);
            }
            if (frame == 3 * Window) {
                // Pause the producer, drain and drop its objects, then rebuild
                // root first on the same device. No browser visibility or loss injection.
                if (!Check()) return fail(__LINE__);
                pages_.reset();
                if (!Build(device, Demand(frame))) return fail(__LINE__);
                ++rebuilt;
                last = Clock::now();
            }
#ifdef __EMSCRIPTEN__
            // A map/readback above can yield to the page event loop.
            waitVisible();
            ++visible;
#endif
            if (!draw()) return fail(__LINE__);
            ++frame;
#ifdef __EMSCRIPTEN__
            emscripten_sleep(16);
            waitVisible();
#endif
            const auto now = Clock::now();
            // A suspended tab or long stall cannot satisfy the activity window.
            active += std::min(0.25, std::chrono::duration<double>(now - last).count());
            last = now;
        } while (frame < 4 * Window || active < seconds || frame % Window);

        const bool ok = Check() && shadowFrame < Window && shrinks == frame / Window - 2 &&
            shrinks == restores && gap == Full - PageBytes - Impossible && Usage() == Full &&
            rebuilt == 1 && !device.IsDeviceLost() && !device.GetValidationErrorCount();
        report << "{\"passed\":" << (ok ? "true" : "false")
               << ",\"limits\":{\"maxStorageBuffersPerShaderStage\":" << limits.maxStorageBuffersPerShaderStage
               << ",\"maxSampledTexturesPerShaderStage\":" << limits.maxSampledTexturesPerShaderStage
               << "},\"p7\":{\"osBudgetBytes\":null,\"scope\":\"engine-vt-pool\",\"frames\":" << frame
               << ",\"noSignalFrames\":" << Window << ",\"shadowFirstDropFrame\":" << shadowFrame
               << ",\"shadowUsedBytes\":" << Full << ",\"tableBytes\":" << sizeof(Pages::Table)
               << ",\"pageBytes\":" << PageBytes << ",\"floorFrames\":" << floorFrames
               << ",\"residualBytes\":" << gap << ",\"shrinks\":" << shrinks << ",\"restores\":" << restores
               << ",\"finalBytes\":" << Usage() << ",\"readbacks\":" << checks_ << ",\"pixelErrors\":" << faults_
               << ",\"validationErrors\":" << device.GetValidationErrorCount()
               << ",\"lifecycle\":\"same-device-pool-rebuild\",\"rebuilds\":" << rebuilt
               << ",\"activeSeconds\":" << active << ",\"requestedSeconds\":" << seconds
#ifdef __EMSCRIPTEN__
               << ",\"hiddenTransitions\":" << hidden << ",\"visibleFrames\":" << visible
               << ",\"longWindow\":" << (seconds >= 600 ? "true" : "false")
#endif
               << ",\"events\":[" << events.str() << "]}}";
        return ok;
    }

    bool DrawNative() { return pages_->DrawOffscreen(page_, generation_, faults_, checksum_, false); }

private:
    static u32 Demand(u32 frame) { return (frame / 120) % 2 ? 3 : 0; }
    u32 Blocks() const { return pages_->leaf_ == handles::INVALID_RESOURCE ? 1 : 2; }
    u32 Usage() const { return Blocks() * PageBytes + sizeof(Pages::Table); }

    bool Check() {
        ++checks_;
        return pages_->DrawOffscreen(page_, generation_, faults_, checksum_) && !faults_;
    }

    bool Publish(u32 page) {
        Pages::Table table{};
        table[Pages::Root] = {0, 1};
        if (page < Pages::Root) table[page] = {1, generation_};
        page_ = page;
        return pages_->device_->UpdateBufferData(pages_->table_, table.data(), sizeof(table)) && Check();
    }

    bool Load(u32 page) {
        // The readback's blue byte encodes six generation bits above the page color.
        generation_ = 2 + ((generation_ - 1) % 64);
        pages_->Upload(pages_->leaf_, page, 0);
        return Publish(page);
    }

    bool Build(DawnDevice& device, u32 page) {
        pages_ = std::make_unique<Pages>();
        if (!pages_->Initialize(device, true) || !pages_->CreateReadback()) return false;
        pages_->Upload(pages_->atlas_, Pages::Root, 0);
        return Publish(Pages::Root) && Restore(page);
    }

    bool Drop() {
        // Publish + readback waits for the last submission using the leaf.
        if (!Publish(Pages::Root)) return false;
        const auto old = pages_->leaf_;
        pages_->leaf_ = handles::INVALID_RESOURCE;
        const bool rebound = pages_->BindPages(true);
        pages_->device_->DestroyTexture(old);
        return rebound && Check();
    }

    bool Restore(u32 page) {
        pages_->leaf_ = pages_->CreateTile(Pages::Tile);
        return pages_->leaf_ != handles::INVALID_RESOURCE && pages_->BindPages(true) && Load(page);
    }

    std::unique_ptr<Pages> pages_;
    u32 page_ = Pages::Root, generation_ = 1, checks_ = 0, faults_ = 0, checksum_ = 0;
};
} // namespace primal::tests::dawn_sponza
