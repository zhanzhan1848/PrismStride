#pragma once

#include "CommonHeaders.h"
#include "Graphics/RHI/Core/P2StreamDraw.h"

namespace prism::graphics::rhi {
class VulkanDevice;

namespace p2_stream_draw {

struct StreamProofResult {
    bool ok = false;
    bool pixelMatched = false;
    bool skipped = false;
    u32 pixelR = 0;
    p2_upload::StreamDrawProof proof{};
};

bool StreamDrawEnabled();
void Tick(VulkanDevice& device, u32 frame);
void Shutdown(VulkanDevice& device);
StreamProofResult RunProof(VulkanDevice& device);

} // namespace p2_stream_draw
} // namespace prism::graphics::rhi
