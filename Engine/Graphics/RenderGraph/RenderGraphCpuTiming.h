#pragma once

#include "Engine/Common/CoreDiag.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace prism::graphics::rendergraph::cpu_timing {

enum class Stage : unsigned { Compile, Encode };

inline bool Enabled(const char* name) {
    const char* value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

class Scope;

// The timing host opens one frame on the render thread. The two wall-clock
// scopes include the original RenderGraph compile and encode work.
class Frame {
public:
    explicit Frame(std::uint64_t index) : index_(index) {
        static const bool enabled = Enabled("PRIMAL_RG_CPU_TIMING");
        if (!enabled) return;
        static const bool threadTime = Enabled("PRIMAL_RG_CPU_THREAD_TIMING");
        threadTime_ = threadTime;
        current_ = this;
    }

    Frame(const Frame&) = delete;
    Frame& operator=(const Frame&) = delete;

    ~Frame() {
        if (current_ == this) current_ = nullptr;
    }

    void Finish() {
        if (current_ != this) return;
        current_ = nullptr;
        const auto& compile = samples_[static_cast<unsigned>(Stage::Compile)];
        const auto& encode = samples_[static_cast<unsigned>(Stage::Encode)];
        char row[512];
        std::snprintf(row, sizeof(row),
            "[RG_CPU_TIMING] frame=%llu compile_count=%u encode_count=%u"
            " compile_ns=%lld encode_ns=%lld compile_thread_ns=%lld encode_thread_ns=%lld",
            static_cast<unsigned long long>(index_), compile.count, encode.count,
            static_cast<long long>(compile.wallNs), static_cast<long long>(encode.wallNs),
            static_cast<long long>(compile.threadNs), static_cast<long long>(encode.threadNs));
        primal::diag::Emit(primal::diag::kLevelInfo, "Render", row);
    }

private:
    friend class Scope;
    struct Sample {
        unsigned count{};
        std::int64_t wallNs{};
        std::int64_t threadNs{-1};
    };

    inline static thread_local Frame* current_ = nullptr;
    std::uint64_t index_{};
    bool threadTime_{};
    std::array<Sample, 2> samples_{};
};

class Scope {
    using Clock = std::chrono::steady_clock;

public:
    explicit Scope(Stage stage) : frame_(Frame::current_), stage_(stage) {
        if (!frame_) return;
        if (frame_->threadTime_) threadStart_ = ThreadNow();
        start_ = Clock::now();
    }

    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    ~Scope() {
        if (!frame_) return;
        const auto end = Clock::now();
        auto& sample = frame_->samples_[static_cast<unsigned>(stage_)];
        sample.wallNs += std::chrono::duration_cast<std::chrono::nanoseconds>(end - start_).count();
        const auto threadEnd = frame_->threadTime_ ? ThreadNow() : -1;
        if (threadStart_ >= 0 && threadEnd >= threadStart_ &&
            (sample.count == 0 || sample.threadNs >= 0)) {
            if (sample.count == 0) sample.threadNs = 0;
            sample.threadNs += threadEnd - threadStart_;
        } else {
            sample.threadNs = -1;
        }
        ++sample.count;
    }

private:
    static std::int64_t ThreadNow() {
#if defined(CLOCK_THREAD_CPUTIME_ID) && !defined(_WIN32)
        timespec time{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &time) == 0) {
            return static_cast<std::int64_t>(time.tv_sec) * 1000000000 + time.tv_nsec;
        }
#endif
        return -1;
    }

    Frame* frame_{};
    Stage stage_;
    Clock::time_point start_{};
    std::int64_t threadStart_{-1};
};

} // namespace prism::graphics::rendergraph::cpu_timing
