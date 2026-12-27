#pragma once

#include "Graphics/RenderGraph/RenderGraphDefinitions.h"
#include <chrono>

namespace prism::graphics::rendergraph {
    class RenderGraph;
}
namespace prism::graphics::rhi { class RHIDeviceBase; }

namespace prism::graphics::PostProcess {

// Call after draining the device that created the pass resources.
void ShutdownToneMappingPass(rhi::RHIDeviceBase& device);

struct ToneMappingHistory {
    u64 resourceGeneration{}, nextLog{};
    std::chrono::steady_clock::time_point lastTime{};
    u32 ping{};
    float exposure{};
    bool hasTime{}, primed{};
};
ToneMappingHistory CaptureToneMappingHistory();
bool RestoreToneMappingHistory(const ToneMappingHistory& history);

using namespace rendergraph;

struct ToneMappingPassData {
    RGResourceHandle output;
};

// P0（sun-audit §7）：解析后的有效调色/曝光参数快照——供 provenance 导出
// （[SunContract] → capture.json），数值与 ToneParamsUBO 实际写入值同源。
struct ToneProvenance {
    float exposure_ev;        ///< PRIMAL_TONE_EV（默认 0）
    float base_exposure;      ///< 路径标定基值（passthrough 0.26 / ACES 0.10）
    float exposure;           ///< base × 2^EV = UBO 实际曝光
    bool  adapt_enabled;      ///< The selected display shader uses the GPU exposure state.
    bool  passthrough;        ///< The selected input is already display-referred, or explicitly overridden.
    bool  force_aces;         ///< PRIMAL_TONE_ACES 存在即强制 ACES 路径
    bool  force_passthrough;  ///< PRIMAL_TONE_PASSTHROUGH 存在即强制透传
    float contrast;
    float saturation;
    float vignette;
    float key;                ///< 适应目标（PRIMAL_TONE_KEY）
    float bloom_intensity;    ///< PRIMAL_BLOOM_INTENSITY（默认 4.0）
};

/// 当前进程的有效调色参数（供采集 provenance；不动渲染状态）。
ToneProvenance GetToneProvenance(bool linearHDR = false);

// Completed-frame diagnostics; frameIndex is the native pipeline frame.
// R27：输出纹理为模块自有持久纹理（见 TAAPass s_OutputTex 同款约定），
// 黑帧 dump 面可于目标帧+1 安全回读。
rhi::ResourceHandle GetToneMappingOutputTexture(u32 frameIndex);

/**
 * @brief Adds a Tone Mapping Pass
 * @details Applies tone mapping (ACES, Reinhard, etc.) and gamma correction. 
 *          Can optionally composite Bloom and other effects.
 */
const ToneMappingPassData& AddToneMappingPass(RenderGraph& graph, RGResourceHandle inputHDR, RGResourceHandle bloomTexture = {}, RGResourceHandle aoTexture = {}, RGResourceHandle ssgiTexture = {}, RGResourceHandle velocityTexture = {}, u32 frameIndex = 0, float additiveGainOverride = -1.0f, bool linearHDR = false);

} // namespace prism::graphics::PostProcess
