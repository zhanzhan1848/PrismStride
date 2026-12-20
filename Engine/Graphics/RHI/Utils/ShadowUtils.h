#pragma once
#include "Graphics/RenderView.h"
#include "Graphics/RHI/Core/RHIGeometry.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include <vector>

namespace prism::graphics::utils {

struct CascadeConfig {
    u32 cascadeCount{3};
    float splitLambda{0.5f}; // 0.0 = uniform, 1.0 = logarithmic
    float nearClip{0.1f};
    float farClip{100.0f};
    u32 shadowMapSize{2048};
};

/**
 * @brief Calculate split distances for CSM
 * @param config Cascade configuration
 * @param outSplits Output split distances (normalized 0..1 or view space z)
 */
void CalculateCascadeSplits(const CascadeConfig& config, utl::vector<float>& outSplits);

/**
 * @brief Create shadow views for a directional light
 * @param mainView The main camera view
 * @param lightDir Direction of the light (should be normalized)
 * @param config CSM configuration
 * @param outViews Output vector of RenderViews (one per cascade)
 */
void CreateCascadeViews(
    const RenderView& mainView,
    const math::v3& lightDir,
    const CascadeConfig& config,
    utl::vector<RenderView>& outViews
);

/**
 * @brief Create shadow view for a spot light
 * @param lightPos Position of the light
 * @param lightDir Direction of the light
 * @param outerCone Cosine of the outer cone angle
 * @param range Light range
 * @param shadowMapSize Resolution of the shadow map
 * @param outView Output RenderView
 */
void CreateSpotShadowView(
    const math::v3& lightPos,
    const math::v3& lightDir,
    float outerCone,
    float range,
    u32 shadowMapSize,
    RenderView& outView
);

/**
 * @brief Create shadow views for a point light (Cube Map)
 * @param lightPos Position of the light
 * @param range Light range
 * @param shadowMapSize Resolution of one face of the shadow map
 * @param outViews Output vector of RenderViews (6 views for cube faces)
 */
void CreatePointShadowViews(
    const math::v3& lightPos,
    float range,
    u32 shadowMapSize,
    utl::vector<RenderView>& outViews
);

} // namespace prism::graphics::utils
