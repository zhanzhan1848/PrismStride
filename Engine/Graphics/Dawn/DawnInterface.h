#pragma once

namespace prism::graphics
{
    struct platform_interface;

    namespace dawn
    {
        void get_platform_interface(platform_interface& pi);
    }
}
