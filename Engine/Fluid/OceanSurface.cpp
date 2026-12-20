#include "OceanSurface.h"
#include <algorithm>
#include <cmath>
#include <numbers>

namespace prism::fluid {
bool OceanFlowMap::valid() const {
    if (!std::isfinite(minX) || !std::isfinite(maxX) || maxX <= minX ||
        !std::isfinite(minZ) || !std::isfinite(maxZ) || maxZ <= minZ) return false;
    for (const auto& current : currents)
        for (float speed : current)
            if (!std::isfinite(speed) || std::abs(speed) > 10.f) return false;
    return true;
}

bool SampleOcean(std::span<const OceanWave> waves, float depth, float flowX, float flowZ,
                 float x, float z, double seconds, OceanSample& result, const OceanFlowMap* flowMap) {
    if (!std::isfinite(depth) || depth <= 0 || !std::isfinite(x) || !std::isfinite(z) ||
        !std::isfinite(flowX) || !std::isfinite(flowZ) || !std::isfinite(seconds)) return false;
    double px = x, py = 0, pz = z, vx = 0, vy = 0, vz = 0;
    double dxx = 1, dxz = 0, dzx = 0, dzz = 1, dyx = 0, dyz = 0, totalSteepness = 0;
    std::array<double, 2> current{flowX, flowZ}, gradientX{}, gradientZ{};
    if (flowMap) {
        if (!flowMap->valid()) return false;
        const double width = double(flowMap->maxX) - flowMap->minX;
        const double height = double(flowMap->maxZ) - flowMap->minZ;
        const double s = std::clamp((double(x) - flowMap->minX) / width, 0., 1.);
        const double t = std::clamp((double(z) - flowMap->minZ) / height, 0., 1.);
        const auto& corners = flowMap->currents;
        for (size_t i = 0; i < current.size(); ++i) {
            const double a = corners[0][i], b = corners[1][i], c = corners[2][i], d = corners[3][i];
            current[i] += std::lerp(std::lerp(a,b,s), std::lerp(c,d,s), t);
            if (x >= flowMap->minX && x <= flowMap->maxX) gradientX[i] = std::lerp(b-a,d-c,t) / width;
            if (z >= flowMap->minZ && z <= flowMap->maxZ) gradientZ[i] = std::lerp(c-a,d-b,s) / height;
        }
    }
    for (const OceanWave& w : waves) {
        const double length = std::hypot(double(w.directionX), double(w.directionZ));
        if (!std::isfinite(length) || length <= 0 || !std::isfinite(w.wavelength) ||
            w.wavelength <= 0 || !std::isfinite(w.amplitude) || w.amplitude < 0 ||
            !std::isfinite(w.phase) || !std::isfinite(w.steepness) || w.steepness < 0) return false;
        const double u = w.directionX / length, v = w.directionZ / length;
        const double k = 2 * std::numbers::pi / w.wavelength;
        const double omega = std::sqrt(9.81 * k * std::tanh(k * depth)) + k * (current[0]*u + current[1]*v);
        const double theta = k * (x*u + z*v) - omega*seconds + w.phase;
        const double c = std::cos(theta), s = std::sin(theta);
        const double a = w.amplitude, b = w.steepness * a;
        totalSteepness += b*k;
        if (totalSteepness >= 1) return false;
        px += b*u*c; py += a*s; pz += b*v*c;
        vx += omega*b*u*s; vy -= omega*a*c; vz += omega*b*v*s;
        const double phaseX = k * (u - seconds * (gradientX[0]*u + gradientX[1]*v));
        const double phaseZ = k * (v - seconds * (gradientZ[0]*u + gradientZ[1]*v));
        dxx -= b*u*phaseX*s; dxz -= b*u*phaseZ*s;
        dzx -= b*v*phaseX*s; dzz -= b*v*phaseZ*s;
        dyx += a*phaseX*c; dyz += a*phaseZ*c;
    }
    const double nx = dyz*dzx - dzz*dyx, ny = dzz*dxx - dxz*dzx, nz = dxz*dyx - dxx*dyz;
    const double length = std::hypot(nx, ny, nz);
    OceanSample next{{float(px),float(py),float(pz)}, {float(nx/length),float(ny/length),float(nz/length)},
                     {float(vx),float(vy),float(vz)}};
    for (const auto& vector : {next.position, next.normal, next.velocity})
        for (float value : vector) if (!std::isfinite(value)) return false;
    result = next;
    return true;
}
}
