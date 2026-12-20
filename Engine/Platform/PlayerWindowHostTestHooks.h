#pragma once
// 仅供单测注入 Headless 宿主状态；生产代码勿依赖。
#include "PlayerWindowHost.h"
#include <string>

namespace prism::platform
{
    void PlayerWindowHostHeadlessInjectResize(PlayerWindowHost* host, int w, int h, float sx, float sy);
    void PlayerWindowHostHeadlessRequestClose(PlayerWindowHost* host);
    void PlayerWindowHostHeadlessInjectKeys(PlayerWindowHost* host, unsigned bits);
    const std::string* PlayerWindowHostHeadlessTitle(PlayerWindowHost* host);
}
