#pragma once

#include "../../Utilities/MathTypes.h"
#include <algorithm>
#include <cmath>
#include <span>
#include <bit>

namespace prism::graphics::lumen {

// ============================================================================
// DDGI scene-fit probe grid derivation (pure arithmetic — shared by
// StandardRenderPipeline::InitializeLumenPasses and the unit tests).
// Contract: Docs/completed/2026-09-18-ddgi-scene-fit-probe-grid-plan.md §3
//   N_i    = clamp(ceil(E_i / S) + 1, min_count, max_count)   per axis
//   origin = fit_min (probe[0] sits on the coverage box's min corner —
//            RTXGI (N-1)×S coverage convention, reference doc §2.1)
//   covered_i = (N_i - 1) × S  >=  E_i + 2·margin
// ============================================================================

struct DDGIFitGrid {
    u32      count_x{4};
    u32      count_y{4};
    u32      count_z{4};
    math::v3 origin{};    // probe[0] world position = fit_min
    math::v3 covered{};   // (N-1)*S per axis — actual world coverage
};

// Per-axis count for one extent: ceil(E/S)+1, clamped to [min_count, max_count]
// (4..64 = the GIEditorPanel volume clamp range). spacing <= 0 falls back to 1
// so a bad config cannot produce a degenerate grid.
inline u32 DDGIFitCountForAxis(float extent, float spacing, u32 min_count = 4, u32 max_count = 64) {
    const float s = (spacing > 0.0f) ? spacing : 1.0f;
    const float cells = std::ceil(std::max(extent, 0.0f) / s);
    if (!(cells < float(max_count))) return max_count;
    u32 n = static_cast<u32>(cells) + 1u;
    return std::clamp(n, min_count, max_count);
}

// Derive the fitted grid for a world-space coverage box. margin expands the
// box outward on every side before the counts are derived.
inline DDGIFitGrid DDGIFitGridFromBounds(math::v3 bounds_min, math::v3 bounds_max,
                                         float spacing, float margin = 0.0f,
                                         u32 min_count = 4, u32 max_count = 64) {
    DDGIFitGrid g{};
    const math::v3 fit_min{ bounds_min.x - margin, bounds_min.y - margin, bounds_min.z - margin };
    const math::v3 fit_max{ bounds_max.x + margin, bounds_max.y + margin, bounds_max.z + margin };

    const float ex = std::max(fit_max.x - fit_min.x, 0.0f);
    const float ey = std::max(fit_max.y - fit_min.y, 0.0f);
    const float ez = std::max(fit_max.z - fit_min.z, 0.0f);

    g.count_x = DDGIFitCountForAxis(ex, spacing, min_count, max_count);
    g.count_y = DDGIFitCountForAxis(ey, spacing, min_count, max_count);
    g.count_z = DDGIFitCountForAxis(ez, spacing, min_count, max_count);

    g.origin  = fit_min;
    const float s = (spacing > 0.0f) ? spacing : 1.0f;
    g.covered = math::v3{ (float)(g.count_x - 1) * s,
                          (float)(g.count_y - 1) * s,
                          (float)(g.count_z - 1) * s };
    return g;
}

// Release builds use fast-math, where isfinite may be optimized away.
inline bool DDGIFinite(float value) {
    return (std::bit_cast<u32>(value) & 0x7f800000u) != 0x7f800000u;
}

struct DDGIStaticBoundsResult {
    bool valid{};
    math::v3 raw_min{}, raw_max{}, quantized_min{}, quantized_max{};
    u32 static_instance_count{};
};

struct DDGIStaticInstanceBoundsInput {
    math::m4x4 world_matrix{};
    math::v3 bounds_center{}; // Already transformed by RenderSceneSnapshot.
    float bounds_radius{-1.f};
    math::v3 local_extents{-1.f,-1.f,-1.f};
    bool excluded{};
};

// A binary-exact eighth of a metre limits grid phase shifts while suppressing small bounds changes.
inline constexpr float DDGIStaticFitQuantizeStep = 0.125f;

inline DDGIStaticBoundsResult DDGIComputeQuantizedStaticBounds(
    std::span<const DDGIStaticInstanceBoundsInput> instances, float quantize_step = DDGIStaticFitQuantizeStep)
{
    DDGIStaticBoundsResult result{};
    auto finite = [](math::v3 v) {
        return DDGIFinite(v.x) && DDGIFinite(v.y) && DDGIFinite(v.z);
    };
    for (const auto& ins : instances) {
        const auto e = ins.local_extents;
        if (ins.excluded || !DDGIFinite(ins.bounds_radius) || !(ins.bounds_radius > 0) ||
            !finite(ins.bounds_center) || !finite(e)) continue;
        bool valid = true;
        for (u32 c = 0; c < 4; ++c)
            for (u32 r = 0; r < 4; ++r)
                valid &= DDGIFinite(math::elem(ins.world_matrix,c,r));
        if (!valid) continue;
        const auto extent = [&](u32 r) {
            if (e.x < 0 || e.y < 0 || e.z < 0) return ins.bounds_radius;
            return std::abs(math::elem(ins.world_matrix,0,r))*e.x +
                   std::abs(math::elem(ins.world_matrix,1,r))*e.y +
                   std::abs(math::elem(ins.world_matrix,2,r))*e.z;
        };
        const math::v3 halfSize{extent(0),extent(1),extent(2)};
        const auto lo = ins.bounds_center - halfSize;
        const auto hi = ins.bounds_center + halfSize;
        if (!finite(lo) || !finite(hi)) continue;
        auto& a = result.raw_min;
        auto& b = result.raw_max;
        if (!result.valid) {
            a = lo;
            b = hi;
            result.valid = true;
        } else {
            a = {std::min(a.x,lo.x),std::min(a.y,lo.y),std::min(a.z,lo.z)};
            b = {std::max(b.x,hi.x),std::max(b.y,hi.y),std::max(b.z,hi.z)};
        }
        ++result.static_instance_count;
    }
    const auto quantize = [quantize_step](float x, bool upper) {
        if (!(quantize_step > 0) || !DDGIFinite(quantize_step)) return x;
        const double n = double(x) / quantize_step;
        return float((upper ? std::ceil(n) : std::floor(n)) * quantize_step);
    };
    const auto a = result.raw_min, b = result.raw_max;
    result.quantized_min = {quantize(a.x,false),quantize(a.y,false),quantize(a.z,false)};
    result.quantized_max = {quantize(b.x,true),quantize(b.y,true),quantize(b.z,true)};
    return result;
}

// The caller sets the hard spacing cap. Return it if no feasible grid exists.
inline float DDGIAdaptiveSpacingFromBounds(math::v3 lo, math::v3 hi, float min_spacing,
    float max_spacing, u32 max_total_probes, float margin = 0.f, u32 min_count = 4, u32 max_count = 64)
{
    float lower = std::max(0.5f, min_spacing);
    const float upper = std::max(lower, max_spacing);
    const auto fits = [&](float spacing) {
        const auto g = DDGIFitGridFromBounds(lo,hi,spacing,margin,min_count,max_count);
        return u64(g.count_x)*g.count_y*g.count_z <= max_total_probes &&
               g.covered.x >= hi.x-lo.x+2*margin && g.covered.y >= hi.y-lo.y+2*margin &&
               g.covered.z >= hi.z-lo.z+2*margin;
    };
    if (fits(lower)) return lower;
    if (!fits(upper)) return upper;
    float feasible = upper;
    for (int i = 0; i < 32; ++i) {
        const float mid = lower + (feasible-lower)*0.5f;
        if (fits(mid)) feasible = mid;
        else lower = mid;
    }
    return std::min(upper, std::ceil(feasible*4.f)*0.25f);
}

} // namespace prism::graphics::lumen
