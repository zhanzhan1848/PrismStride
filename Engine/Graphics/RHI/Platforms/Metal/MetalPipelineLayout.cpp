#include "MetalPipelineLayout.h"
#include "MetalDevice.h"

namespace prism::graphics::rhi {

MetalPipelineLayout::MetalPipelineLayout(MetalDevice& device, const PipelineLayoutDesc& desc)
    : RHIPipelineLayout(device, desc) {
}

MetalPipelineLayout::~MetalPipelineLayout() {
    Destroy();
}

void MetalPipelineLayout::Destroy() {
    // Software layout
}

}
