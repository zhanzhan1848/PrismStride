// runtime-ui S1 T1.1：PlayerWindowHost 契约（Headless 全平台；可选真窗）。
#include "Engine/Platform/PlayerWindowHost.h"
#include "Engine/Platform/PlayerWindowHostTestHooks.h"

#include <iostream>
#include <string>
#include <vector>

namespace
{
    int g_failures = 0;
#define CHECK(cond, msg)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::cerr << "CHECK FAILED: " << msg << " (line " << __LINE__    \
                      << ")\n";                                              \
            ++g_failures;                                                    \
        }                                                                    \
    } while (0)
}

int main(int argc, char** argv)
{
    using namespace prism::platform;
    bool want_native = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--native") want_native = true;

    // Headless 创建 / 尺寸 / 标题 / 关闭
    {
        PlayerWindowDesc d;
        d.width = 1280;
        d.height = 720;
        d.title = "host-test";
        d.backend = "headless";
        std::string err;
        auto host = CreatePlayerWindowHost(d, err);
        CHECK(host != nullptr, err);
        CHECK(host && host->IsHeadless(), "headless");
        CHECK(host && host->Backend() == PlayerWindowBackend::Headless, "backend");
        int w = 0, h = 0;
        host->GetContentSize(w, h);
        CHECK(w == 1280 && h == 720, "content size");
        float sx = 0, sy = 0;
        host->GetContentScale(sx, sy);
        CHECK(sx == 1.f && sy == 1.f, "scale");
        host->GetFramebufferSize(w, h);
        CHECK(w == 1280 && h == 720, "fb size");
        host->SetTitle("renamed");
        const std::string* t = PlayerWindowHostHeadlessTitle(host.get());
        CHECK(t && *t == "renamed", "title");
        PlayerWindowHostHeadlessInjectResize(host.get(), 100, 50, 2.f, 2.f);
        host->GetContentSize(w, h);
        CHECK(w == 100 && h == 50, "resize content");
        host->GetFramebufferSize(w, h);
        CHECK(w == 200 && h == 100, "resize fb");
        std::vector<PlayerWindowEvent> ev;
        CHECK(host->PumpEvents(ev), "pump open");
        PlayerWindowHostHeadlessRequestClose(host.get());
        ev.clear();
        CHECK(!host->PumpEvents(ev), "pump close");
        CHECK(!ev.empty() && ev.front().type == PlayerWindowEventType::CloseRequested, "close evt");
    }

    // CreateHeadless 直达
    {
        PlayerWindowDesc d;
        auto host = CreateHeadlessPlayerWindowHost(d);
        CHECK(host != nullptr, "CreateHeadless");
        PlayerWindowHostHeadlessInjectKeys(host.get(), kPwhKeyW | kPwhKeyShift);
        CHECK(host->KeysHeld() == (kPwhKeyW | kPwhKeyShift), "keys");
    }

    // 未知后端错误
    {
        PlayerWindowDesc d;
        d.backend = "not-a-backend";
        // auto 路径在非桌面会落到平台探测；强制非法名走 Lower 后仍非 headless/win32...
        // CreatePlayerWindowHost 对未知名按 auto 处理——再测明确失败的 win32 on non-win：
#if !defined(_WIN32)
        d.backend = "win32";
        std::string err;
        auto host = CreatePlayerWindowHost(d, err);
        CHECK(host == nullptr, "win32 unavailable");
        CHECK(!err.empty(), "error string");
#endif
    }

    if (want_native)
    {
        PlayerWindowDesc d;
        d.width = 320;
        d.height = 240;
        d.title = "native-smoke";
        d.backend = "auto";
        std::string err;
        auto host = CreatePlayerWindowHost(d, err);
        if (!host)
        {
            std::cerr << "native skip: " << err << "\n";
        }
        else
        {
            CHECK(!host->IsHeadless(), "native not headless");
            std::vector<PlayerWindowEvent> ev;
            CHECK(host->PumpEvents(ev), "native pump");
            int w = 0, h = 0;
            host->GetContentSize(w, h);
            CHECK(w > 0 && h > 0, "native size");
            std::cerr << "native backend=" << PlayerWindowBackendName(host->Backend())
                      << " size=" << w << "x" << h << "\n";
        }
    }

    if (g_failures)
    {
        std::cerr << g_failures << " failure(s)\n";
        return 1;
    }
    std::cerr << "UnitTestPlayerWindowHost OK\n";
    return 0;
}
