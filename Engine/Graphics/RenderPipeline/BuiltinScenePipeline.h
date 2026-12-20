#pragma once

#include <cstdint>

namespace prism::graphics {
// Public preset IDs used by scene renderers and PipelineSetBuiltinScenePipeline.
enum class BuiltinScenePipeline : std::uint32_t {
    Forward = 0,
    DynamicGI = 1,
    DeferredShadowMultiLight = 2,
    Monochrome = 3,
    Comic = 4,
    Anime = 5,
};
}
