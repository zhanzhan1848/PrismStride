#pragma once

#include "Graphics/RenderGraph/RenderGraphDefinitions.h"

namespace prism::graphics::rendergraph {
    class RenderGraph;
}

namespace prism::graphics::PostProcess {

using namespace rendergraph;

struct HZBPassData {
    RGResourceHandle hzbTexture;
    u32 mipLevels{0};
};

const HZBPassData& AddHZBPass(RenderGraph& graph, RGResourceHandle depthTexture,
                                u32 width, u32 height);

} // namespace prism::graphics::PostProcess
