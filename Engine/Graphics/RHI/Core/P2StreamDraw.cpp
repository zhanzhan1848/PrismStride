#include "P2StreamDraw.h"

#include "Engine/Common/CoreLogStream.h"

#include <cstdio>

namespace prism::graphics::rhi::p2_upload {

bool IsDenseStreamTrigger(std::uint32_t frame, std::uint32_t interval, std::uint32_t window,
                          std::uint32_t start) {
    if (interval == 0 || window == 0 || frame <= start || frame >= window) return false;
    return ((frame - start) % interval) == 0;
}

std::uint32_t CountDenseStreamTriggers(std::uint32_t interval, std::uint32_t window,
                                       std::uint32_t start) {
    if (interval == 0 || window <= start + interval) return 0;
    std::uint32_t count = 0;
    for (std::uint32_t frame = start + interval; frame < window; frame += interval) ++count;
    return count;
}

void FormatStreamDrawLine(const StreamDrawProof& proof, char* out, std::size_t outBytes) {
    if (!out || outBytes == 0) return;
    const char* camera = proof.camera && proof.camera[0] ? proof.camera : "unset";
    std::snprintf(out, outBytes,
                  "[P2StreamDraw] first_use=%d ticket=%llu generation=%u offset=%llu sentinel=%u "
                  "frame=%u consumer=RenderMesh::Draw camera=%s page=%u page_generation=%u pool_ticket=%llu "
                  "guard=0xA5 layout=sponza32",
                  proof.firstUse,
                  static_cast<unsigned long long>(proof.ticket),
                  proof.generation,
                  static_cast<unsigned long long>(proof.offset),
                  proof.sentinel,
                  proof.frame,
                  camera,
                  proof.pageId,
                  proof.pageGeneration,
                  static_cast<unsigned long long>(proof.poolTicket));
}

void LogStreamDrawProof(const StreamDrawProof& proof) {
    char line[512];
    FormatStreamDrawLine(proof, line, sizeof(line));
    PRIMAL_LOG_STREAM(Info, "Render") << line << std::endl;
}

} // namespace prism::graphics::rhi::p2_upload
