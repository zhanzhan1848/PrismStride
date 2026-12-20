// runtime-ui 门禁 C（引擎侧 CPU 预算）采样：S1 C01 与 S2 C01。
//
//  S1 C01：100 个基础控件单帧 Engine/UI/ CPU 布局 + 指令生成 p95 ≤ 1.0 ms
//  S2 C01：50 个活跃 WorldAnchor + 30 Hz 折线推送，单帧 CPU 开销 p95 ≤ 2.0 ms（60 s = 1800 帧，
//          CPU 计时按帧顺序执行，不做真实 sleep）；RSS 峰值增量用于粗略检查泄漏。
//
// 编译/运行见 scripts/runtime_ui_s3_gate_c_engine.sh（直接编 Engine/UI 源码，不链接整个引擎）。
#include "Engine/UI/UiRuntime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace
{
    using Clock = std::chrono::steady_clock;

    double NearestRankP95(std::vector<double> v)
    {
        std::sort(v.begin(), v.end());
        const std::size_t idx = static_cast<std::size_t>(std::ceil(0.95 * static_cast<double>(v.size()))) - 1;
        return v[std::min(idx, v.size() - 1)];
    }

    double Median(std::vector<double> v)
    {
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    }

    long PeakRssKb()
    {
        rusage ru{};
        getrusage(RUSAGE_SELF, &ru);
        return ru.ru_maxrss / 1024; // macOS: bytes
    }

    // 100 个控件：5 列 Flex，每列 20 个（Text / Button / ProgressBar 混合），列内 gap 2，控件高 28。
    std::string BuildControlsDoc()
    {
        std::ostringstream os;
        os << R"({"schemaVersion":2,"name":"bench100","root":{"id":"root","type":"Panel","properties":{"width":"1280","height":"720"},"children":[)";
        os << R"({"id":"row","type":"Flex","properties":{"layoutMode":"anchor","anchor":"left|top|right","height":"720","padding":"8","gap":"8","flexDirection":"row"},"children":[)";
        int n = 0;
        for (int col = 0; col < 5; ++col)
        {
            if (col) os << ',';
            os << R"({"id":"col)" << col << R"(","type":"Flex","properties":{"width":"240","height":"700","gap":"2","flexDirection":"column"},"children":[)";
            for (int i = 0; i < 20; ++i)
            {
                if (i) os << ',';
                const int k = n++;
                switch (k % 3)
                {
                case 0:
                    os << R"({"id":"t)" << k << R"(","type":"Text","properties":{"text":"item )" << k
                       << R"(","width":"200","height":"28","fontSize":"14"}})";
                    break;
                case 1:
                    os << R"({"id":"b)" << k << R"(","type":"Button","properties":{"text":"btn )" << k
                       << R"(","width":"200","height":"28"}})";
                    break;
                default:
                    os << R"({"id":"p)" << k << R"(","type":"ProgressBar","properties":{"value":"0.5","width":"200","height":"28"}})";
                    break;
                }
            }
            os << "]}";
        }
        os << "]}]}}";
        return os.str();
    }

    // 50 个 WorldAnchor + 1 个 LineChart（64 点）。
    std::string BuildAnchorsDoc()
    {
        std::ostringstream os;
        os << R"({"schemaVersion":2,"name":"bench50","root":{"id":"root","type":"Panel","properties":{"width":"1280","height":"720"},"children":[)";
        os << R"({"id":"trend","type":"LineChart","properties":{"color":"#4FC3F7","width":"320","height":"120","layoutMode":"anchor","anchor":"right|bottom"}},)";
        for (int i = 0; i < 50; ++i)
        {
            if (i) os << ',';
            os << R"({"id":"tag)" << i << R"(","type":"WorldAnchor","properties":{"text":"T)" << i
               << R"(","width":"120","height":"32","worldX":"0","worldY":"0","worldZ":"0","avoidGroup":")" << (i % 4)
               << R"("}})";
        }
        os << "]}}";
        return os.str();
    }

    void MakeOrtho(float* m, float w, float h)
    {
        for (int i = 0; i < 16; ++i) m[i] = 0.f;
        m[0] = 2.f / w;
        m[5] = 2.f / h;
        m[10] = 1.f;
        m[12] = -1.f;
        m[13] = -1.f;
        m[15] = 1.f;
    }

    void PrintRow(const char* scenario, const char* build, const std::vector<double>& samples, double budget,
                  long rssDeltaKb)
    {
        const double p50 = Median(samples);
        const double p95 = NearestRankP95(samples);
        const double mx = *std::max_element(samples.begin(), samples.end());
        std::printf("%-22s %-8s n=%zu p50=%.3f p95=%.3f max=%.3f budget=%.1f rss_delta_kb=%ld verdict=%s\n",
                    scenario, build, samples.size(), p50, p95, mx, budget, rssDeltaKb,
                    p95 <= budget ? "PASS" : "FAIL");
    }
} // namespace

int main(int argc, char** argv)
{
    const char* build = argc > 1 ? argv[1] : "unknown";
    const prism::ui::UiLayoutViewport vp{ 1280, 720, 1.f, {} };

    // ---- S1 C01 ----
    {
        prism::ui::UiRuntime rt;
        std::string err;
        if (!rt.LoadDocumentJson(BuildControlsDoc(), err))
        {
            std::fprintf(stderr, "S1 doc load failed: %s\n", err.c_str());
            return 2;
        }
        // 未变化的帧只会跳过布局（vpChanged/layout_dirty_ 均为 false），不代表布局成本。
        // 这里每帧把视口宽度在 1280/1279 间切换，强制完整布局 + 指令重建（最坏单帧）。
        auto frameVp = [&](int i) {
            prism::ui::UiLayoutViewport v = vp;
            v.widthPx = (i % 2) ? 1279.f : 1280.f;
            return v;
        };
        for (int i = 0; i < 50; ++i) rt.LayoutAndBuild(frameVp(i)); // 预热
        std::vector<double> samples;
        samples.reserve(1000);
        for (int i = 0; i < 1000; ++i)
        {
            const auto v = frameVp(i);
            const auto t0 = Clock::now();
            rt.LayoutAndBuild(v);
            const auto t1 = Clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        if (rt.DrawList().Commands().empty())
        {
            std::fprintf(stderr, "S1: empty draw list\n");
            return 3;
        }
        // 证明每个采样帧都真实执行了布局（布局趟数 = 预热 + 采样帧）
        std::fprintf(stderr, "S1 sanity: layout_passes=%llu (expect %d) rects=%zu draw_cmds=%zu\n",
                     static_cast<unsigned long long>(rt.LayoutPassCount()), 50 + 1000,
                     rt.LastLayout().rects.size(), rt.DrawList().Commands().size());
        PrintRow("S1_100ctrl_layout", build, samples, 1.0, 0);
    }

    // ---- S2 C01 ----
    {
        prism::ui::UiRuntime rt;
        std::string err;
        if (!rt.LoadDocumentJson(BuildAnchorsDoc(), err))
        {
            std::fprintf(stderr, "S2 doc load failed: %s\n", err.c_str());
            return 2;
        }
        float viewProj[16];
        MakeOrtho(viewProj, 1280.f, 720.f);
        rt.SetViewProjection(viewProj);
        std::vector<float> chart(64, 0.f);
        const long rss0 = PeakRssKb();

        const int frames = 1800; // 60 s × 30 Hz
        std::vector<double> samples;
        samples.reserve(frames);
        for (int f = 0; f < frames; ++f)
        {
            const auto t0 = Clock::now();
            // 1) 50 个 WorldAnchor 位姿更新（轨道运动，每帧都变）
            const float phase = static_cast<float>(f) * 0.01f;
            for (int i = 0; i < 50; ++i)
            {
                const float a = phase + static_cast<float>(i) * 0.12566f; // 2π/50
                rt.SetWorldAnchorPose("tag" + std::to_string(i), 2.f * std::cos(a), 1.0f + 0.2f * std::sin(a),
                                      2.f * std::sin(a), 10.f);
            }
            // 2) 折线 64 点推送（30 Hz）
            for (int k = 0; k < 64; ++k) chart[k] = std::sin(phase + static_cast<float>(k) * 0.2f);
            rt.SetChartSamples("trend", chart.data(), 64);
            // 3) 布局 + 指令生成
            rt.LayoutAndBuild(vp);
            const auto t1 = Clock::now();
            samples.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        const long rssDelta = PeakRssKb() - rss0;
        if (rt.DrawList().Commands().empty())
        {
            std::fprintf(stderr, "S2: empty draw list\n");
            return 3;
        }
        // SetWorldAnchorPose 每次都置 layout_dirty_（屏幕矩形变化），故每帧全量布局 + 投影 + 指令重建，
        // 本测得值已包含布局成本。
        std::fprintf(stderr, "S2 sanity: layout_passes=%llu (expect ~frames=%d: anchor pose sets layout_dirty_) draw_passes=%llu world_anchors_placed=%zu\n",
                     static_cast<unsigned long long>(rt.LayoutPassCount()), frames,
                     static_cast<unsigned long long>(rt.DrawPassCount()),
                     rt.LastWorldAnchors().size());
        PrintRow("S2_50anchor_30hz", build, samples, 2.0, rssDelta);
    }
    return 0;
}
