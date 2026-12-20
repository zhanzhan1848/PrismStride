#pragma once

#include "Graphics/RenderGraph/RenderGraphDefinitions.h"

namespace prism::graphics::rendergraph {
    class RenderGraph;
}

namespace prism::graphics::renderpass {

using namespace rendergraph;

struct SSDOPassData {
    RGResourceHandle ssdoOutput;
};

// Screen Space Directional Occlusion
const SSDOPassData& AddSSDOPass(RenderGraph& graph, RGResourceHandle depth, RGResourceHandle normal, RGResourceHandle color);

} // namespace prism::graphics::renderpass
