#include "SmokeVolume.h"

#if !defined(PRIMAL_FLUID_SERIAL)
#include "Graphics/RHI/Core/RHIDevice.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace prism::fluid {
namespace {
constexpr float kAmbientTemperatureKelvin = 293.15f;
constexpr double kFixedStepSeconds = 1.0 / 30.0;
constexpr double kMaximumAdvanceSeconds = 0.25;
constexpr std::size_t kMaximumCells = 512u * 512u * 256u;

bool finite3(const Vec3& value) noexcept {
    return std::isfinite(value[0]) && std::isfinite(value[1]) && std::isfinite(value[2]);
}

float smooth(float a, float b, float value) noexcept {
    const float t = std::clamp((value - a) / (b - a), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

float turbulence(Vec3 p, std::uint32_t seed) noexcept {
    const float phase = float(seed & 0xffffu) * 0.000097f;
    const float a = std::sin(8.1f*p[0] + 4.7f*p[1] - 5.2f*p[2] + phase);
    const float b = std::sin(-3.4f*p[0] + 7.3f*p[1] + 9.2f*p[2] + phase*1.7f);
    const float c = std::sin(5.9f*p[0] - 8.4f*p[1] + 3.1f*p[2] - phase*0.63f);
    return 0.5f + 0.22f*a + 0.18f*b + 0.10f*c;
}

Vec3 plus(Vec3 a, Vec3 b) noexcept {
    return {a[0]+b[0], a[1]+b[1], a[2]+b[2]};
}

Vec3 scaled(Vec3 value, float amount) noexcept {
    return {value[0]*amount, value[1]*amount, value[2]*amount};
}

struct SmokeSource {
    float density{};
    float heat{};
    Vec3 velocityMomentum{};
};

struct EmitterFrame {
    Vec3 center{};
    Vec3 velocity{};
    float inverseWidthSquared{};
    float densityRate{};
    float hotDensityRate{};
    float smokeTemperature{};
};

struct CoreEmitterFrame {
    Vec3 center{};
    Vec3 velocity{};
    float inverseHorizontalSquared{};
    float inverseVerticalSquared{};
    float densityRate{};
    float temperature{};
};

std::array<EmitterFrame, 6> trailEmitters(float time, float dt,
                                          std::uint32_t seed) noexcept {
    constexpr std::array<float, 6> angles{0.12f, 0.91f, 2.04f,
                                          3.08f, 4.18f, 5.26f};
    constexpr std::array<float, 6> elevations{-0.10f, 0.80f, 0.28f,
                                              -0.34f, 0.72f, -0.18f};
    constexpr std::array<float, 6> durations{0.82f, 0.96f, 1.03f,
                                             0.78f, 0.93f, 0.86f};
    constexpr std::array<float, 6> lengths{1.55f, 2.08f, 1.76f,
                                           1.38f, 2.16f, 1.72f};
    constexpr std::array<float, 6> launches{0.00f, 0.045f, 0.085f,
                                            0.02f, 0.12f,  0.065f};
    std::array<EmitterFrame, 6> emitters{};
    const float seedPhase = float(seed & 255u) * (6.28318530718f / 256.0f);
    for (std::size_t i = 0; i < emitters.size(); ++i) {
        const float age = time - launches[i];
        if (age < 0.0f || age > durations[i])
            continue;
        const float progress = std::clamp(age / durations[i], 0.0f, 1.0f);
        const float phase = seedPhase + 0.73f * float(i);
        const float angle = angles[i] + 0.035f * std::sin(1.8f * age + phase);
        const float directionX = std::cos(angle), directionZ = std::sin(angle);
        const float distance = 0.16f + lengths[i] * progress;
        const float wave = 0.14f * std::sin(3.4f * progress + phase) +
                           0.07f * std::sin(7.2f * progress + 0.6f * phase);
        auto &emitter = emitters[i];
        const float correlatedBreakup = turbulence(
            {directionX * distance * 0.73f, 0.52f + elevations[i] * distance,
             -directionZ * distance * 0.73f},
            seed ^ std::uint32_t(0x9e3779b9u + 0x85ebca6bu * std::uint32_t(i)));
        const float lateral =
            wave + 0.12f * (correlatedBreakup - 0.5f) * progress;
        emitter.center = {
            0.02f + directionX * distance - directionZ * lateral,
            0.52f + elevations[i] * distance + 0.11f * progress + wave +
                0.055f * (correlatedBreakup - 0.5f) * progress,
            -0.03f + directionZ * distance + directionX * lateral};
        emitter.velocity = {directionX * lengths[i] / durations[i] -
                                directionZ * (0.22f + 0.12f * progress),
                            elevations[i] * lengths[i] / durations[i] + 0.11f +
                                0.10f * (correlatedBreakup - 0.5f),
                            directionZ * lengths[i] / durations[i] +
                                directionX * (0.22f + 0.12f * progress)};
        const float width =
            (0.13f - 0.055f * progress) * (0.88f + 0.24f * correlatedBreakup);
        emitter.inverseWidthSquared = 1.0f / (width * width);
        const float timing =
            smooth(0.0f, 0.055f, age) *
            (1.0f - smooth(durations[i] - 0.11f, durations[i], age));
        const float varied = 0.85f + 0.15f * std::sin(phase * 1.37f);
        emitter.densityRate = 1.35f * dt * timing * varied;
    }
    return emitters;
}

SmokeSource
trailBurstSource(Vec3 position,
                 const std::array<EmitterFrame, 6> &emitters) noexcept {
    SmokeSource source;
    for (const auto &emitter : emitters) {
        if (emitter.densityRate <= 0.0f)
            continue;
        const float dx = position[0] - emitter.center[0];
        const float dy = position[1] - emitter.center[1];
        const float dz = position[2] - emitter.center[2];
        const float density = emitter.densityRate *
                              std::exp(-(dx * dx + dz * dz + 0.80f * dy * dy) *
                                       emitter.inverseWidthSquared);
        source.density += density;
        source.heat += density * 500.0f;
        source.velocityMomentum =
            plus(source.velocityMomentum, scaled(emitter.velocity, density));
    }
    return source;
}

std::array<EmitterFrame, 7> clusterEmitters(float time, float dt,
                                            std::uint32_t seed) noexcept {
    constexpr std::array<float, 7> angles{0.22f, 1.15f, 2.12f, 3.18f,
                                          4.23f, 5.17f, 5.78f};
    constexpr std::array<float, 7> radii{0.55f, 0.96f, 1.26f, 0.68f,
                                         1.45f, 0.91f, 1.18f};
    constexpr std::array<float, 7> heights{0.66f, 1.40f, 2.12f, 1.02f,
                                           2.48f, 1.68f, 2.76f};
    constexpr std::array<float, 7> starts{0.12f, 0.31f, 0.49f, 0.72f,
                                          0.91f, 1.08f, 0.58f};
    constexpr std::array<float, 7> lifetimes{0.74f, 0.82f, 0.78f, 0.88f,
                                             0.76f, 0.84f, 0.90f};
    std::array<EmitterFrame, 7> emitters{};
    const float seedPhase = float(seed & 255u) * (6.28318530718f / 256.0f);
    for (std::size_t i = 0; i < emitters.size(); ++i) {
        const float age = time - starts[i];
        if (age < 0.0f || age > lifetimes[i])
            continue;
        const float progress = smooth(0.0f, lifetimes[i], age);
        const float phase = seedPhase + 0.91f * float(i);
        const float angle = angles[i] + 0.045f * std::sin(2.3f * age + phase);
        const float radius = radii[i] + 0.16f * progress;
        const float sway = 0.08f * std::sin(3.3f * age + phase);
        auto &emitter = emitters[i];
        emitter.center = {
            0.02f + std::cos(angle) * radius - std::sin(angle) * sway,
            heights[i] + 0.31f * progress + sway,
            -0.03f + std::sin(angle) * radius + std::cos(angle) * sway};
        emitter.velocity = {0.42f * std::cos(angle), 0.40f,
                            0.42f * std::sin(angle)};
        const float width = 0.24f + 0.12f * progress;
        emitter.inverseWidthSquared = 1.0f / (width * width);
        const float timing =
            smooth(0.0f, 0.08f, age) *
            (1.0f - smooth(lifetimes[i] - 0.12f, lifetimes[i], age));
        const float variation = 0.84f + 0.16f * std::sin(phase * 1.21f);
        emitter.densityRate = 1.15f * dt * timing * variation;
        const float hotPulse =
            smooth(0.0f, 0.05f, age) * (1.0f - smooth(0.21f, 0.28f, age));
        emitter.hotDensityRate = 5.0f * dt * hotPulse * variation;
        emitter.smokeTemperature = 390.0f + 115.0f * float(i % 3);
    }
    return emitters;
}

SmokeSource
clusterBloomSource(Vec3 position,
                   const std::array<EmitterFrame, 7> &emitters) noexcept {
    SmokeSource source;
    for (const auto &emitter : emitters) {
        if (emitter.densityRate <= 0.0f)
            continue;
        const float dx = position[0] - emitter.center[0];
        const float dy = position[1] - emitter.center[1];
        const float dz = position[2] - emitter.center[2];
        const float shape = (dx * dx + 1.12f * dz * dz + 1.55f * dy * dy) *
                            emitter.inverseWidthSquared;
        const float rollingDensity = emitter.densityRate * std::exp(-shape);
        const float hotKernel =
            emitter.hotDensityRate * std::exp(-4.2f * shape);
        const float density = rollingDensity + hotKernel;
        source.density += density;
        source.heat +=
            rollingDensity * emitter.smokeTemperature + hotKernel * 2550.0f;
        source.velocityMomentum =
            plus(source.velocityMomentum, scaled(emitter.velocity, density));
    }
    return source;
}

std::array<CoreEmitterFrame, 6> coreBloomEmitters(float time, float dt,
                                                  std::uint32_t seed) noexcept {
    constexpr std::array<float, 6> angles{0.18f, 1.28f, 2.35f,
                                          3.41f, 4.48f, 5.55f};
    constexpr std::array<float, 6> starts{1.02f, 1.12f, 1.20f,
                                          1.28f, 1.36f, 1.44f};
    constexpr std::array<float, 6> durations{0.42f, 0.40f, 0.38f,
                                             0.36f, 0.34f, 0.32f};
    std::array<CoreEmitterFrame, 6> emitters{};
    const float seedPhase = float(seed & 255u) * (6.28318530718f / 256.0f);
    for (std::size_t i = 0; i < emitters.size(); ++i) {
        const float age = time - starts[i];
        if (age < 0.0f || age > durations[i])
            continue;
        const float progress = smooth(0.0f, durations[i], age);
        const float phase = seedPhase + 0.83f * float(i);
        const float angle = angles[i] + 0.07f * std::sin(2.6f * age + phase);
        const float radial = 0.12f + 0.47f * progress;
        const float lobeHeight = 0.52f + 0.30f * progress +
                                 0.14f * float(i % 3) +
                                 0.07f * std::sin(3.0f * age + phase);
        auto &emitter = emitters[i];
        emitter.center = {0.02f + radial * std::cos(angle), lobeHeight,
                          -0.03f + radial * std::sin(angle)};
        emitter.velocity = {0.58f * std::cos(angle),
                            0.52f + 0.12f * float(i % 2),
                            0.58f * std::sin(angle)};
        const float horizontal = 0.18f + 0.12f * progress;
        const float vertical = 0.22f + 0.18f * progress;
        emitter.inverseHorizontalSquared = 1.0f / (horizontal * horizontal);
        emitter.inverseVerticalSquared = 1.0f / (vertical * vertical);
        const float timing =
            smooth(0.0f, 0.09f, age) *
            (1.0f - smooth(durations[i] - 0.10f, durations[i], age));
        const float variation = 0.84f + 0.16f * std::sin(phase * 1.23f);
        const bool hotSite = i == 0 || i == 2 || i == 4;
        emitter.densityRate =
            (hotSite ? 2.55f : 1.25f) * dt * timing * variation;
        emitter.temperature = hotSite ? 2450.0f : 580.0f + 95.0f * float(i % 3);
    }
    return emitters;
}

SmokeSource
delayedCoreBloom(Vec3 position,
                 const std::array<CoreEmitterFrame, 6> &emitters) noexcept {
  SmokeSource source;
  for (const auto &emitter : emitters) {
    if (emitter.densityRate <= 0.0f)
      continue;
    const float dx = position[0] - emitter.center[0];
    const float dy = position[1] - emitter.center[1];
    const float dz = position[2] - emitter.center[2];
    const float azimuthalBias =
        1.0f + 0.10f * dx / (std::sqrt(dx * dx + dz * dz) + 0.08f);
    const float shape =
        (dx * dx + dz * dz) * emitter.inverseHorizontalSquared * azimuthalBias +
        dy * dy * emitter.inverseVerticalSquared;
    const float density = emitter.densityRate * std::exp(-shape);
    source.density += density;
    source.heat += density * emitter.temperature;
    source.velocityMomentum =
        plus(source.velocityMomentum, scaled(emitter.velocity, density));
  }
  return source;
}

} // namespace

std::size_t SmokeVolumeField::Index(std::uint32_t x, std::uint32_t y,
                                    std::uint32_t z) const noexcept {
  return (std::size_t(z) * current_.resolutionY + y) * current_.resolutionX + x;
}

bool SmokeVolumeField::Initialize(const Config &config, std::string &error) {
  Reset();
  if (!finite3(config.originMeters) || !finite3(config.extentMeters) ||
      config.extentMeters[0] <= 0.0f || config.extentMeters[1] <= 0.0f ||
      config.extentMeters[2] <= 0.0f || config.resolutionX < 16 ||
      config.resolutionY < 16 || config.resolutionZ < 16 ||
      config.resolutionX > 256 || config.resolutionY > 256 ||
      config.resolutionZ > 256 ||
      (config.style != Style::Mushroom && config.style != Style::TrailBurst &&
       config.style != Style::ClusterBloom)) {
    error = "Invalid smoke volume bounds or dimensions";
    return false;
  }
  const float cellX = config.extentMeters[0] / float(config.resolutionX);
  const float cellY = config.extentMeters[1] / float(config.resolutionY);
  const float cellZ = config.extentMeters[2] / float(config.resolutionZ);
  if (std::abs(cellX - cellY) > cellX * 1e-4f ||
      std::abs(cellX - cellZ) > cellX * 1e-4f) {
    error = "Smoke volume cells must have equal spacing";
    return false;
  }
  const std::size_t count =
      std::size_t(config.resolutionX) * config.resolutionY * config.resolutionZ;
  if (count > kMaximumCells) {
    error = "Smoke volume cell count exceeds its configured memory limit";
    return false;
  }

  config_ = config;
  current_.originMeters = config.originMeters;
  current_.extentMeters = config.extentMeters;
  current_.resolutionX = config.resolutionX;
  current_.resolutionY = config.resolutionY;
  current_.resolutionZ = config.resolutionZ;
  current_.densityKgPerM3.assign(count, 0.0f);
  current_.temperatureKelvin.assign(count, kAmbientTemperatureKelvin);
  current_.velocityMetersPerSecond.assign(count, Vec3{0.0f, 0.0f, 0.0f});
  current_.materialOffsetMeters.assign(count, Vec3{0.0f, 0.0f, 0.0f});
  next_.originMeters = config.originMeters;
  next_.extentMeters = config.extentMeters;
  next_.resolutionX = config.resolutionX;
  next_.resolutionY = config.resolutionY;
  next_.resolutionZ = config.resolutionZ;
  next_.densityKgPerM3.resize(count);
  next_.temperatureKelvin.resize(count);
  next_.velocityMetersPerSecond.resize(count);
  next_.materialOffsetMeters.resize(count);
  initialized_ = true;
  if (!SeedExplosion(error)) {
    Reset();
    return false;
  }
  generation_ = 1;
  return true;
}

bool SmokeVolumeField::SeedExplosion(std::string& error) {
    const float dx = current_.extentMeters[0] / float(current_.resolutionX);
    const float dy = current_.extentMeters[1] / float(current_.resolutionY);
    const float dz = current_.extentMeters[2] / float(current_.resolutionZ);
    constexpr float originX = 0.02f;
    constexpr float originZ = -0.03f;
    constexpr float ignitionY = 0.52f;
    std::size_t seededCells = 0;
    for (std::uint32_t z=0; z<current_.resolutionZ; ++z) {
        for (std::uint32_t y=0; y<current_.resolutionY; ++y) {
            for (std::uint32_t x=0; x<current_.resolutionX; ++x) {
                const Vec3 position{
                    current_.originMeters[0] + (float(x)+0.5f)*dx,
                    current_.originMeters[1] + (float(y)+0.5f)*dy,
                    current_.originMeters[2] + (float(z)+0.5f)*dz};
                const float dx = position[0]-originX;
                const float dz = position[2]-originZ;
                if (config_.style != Style::Mushroom) {
                    const float dy = position[1] - ignitionY;
                    const float horizontalRadius = config_.style == Style::TrailBurst ? 0.092f : 0.16f;
                    const float verticalRadius = config_.style == Style::TrailBurst ? 0.082f : 0.14f;
                    const float envelope = std::exp(-(dx*dx+dz*dz)/(horizontalRadius*horizontalRadius) -
                                                    dy*dy/(verticalRadius*verticalRadius));
                    const std::size_t index = Index(x,y,z);
                    const float density = 0.70f * envelope;
                    const float radial = std::sqrt(dx*dx+dz*dz);
                    const float radialSpeed = config_.style == Style::TrailBurst ? 0.0f : 0.28f;
                    current_.densityKgPerM3[index] = density;
                    if (density > 0.012f) {
                        current_.temperatureKelvin[index] = kAmbientTemperatureKelvin +
                            (config_.style == Style::TrailBurst ? 700.0f : 1450.0f) * envelope;
                        current_.velocityMetersPerSecond[index] = {
                            radialSpeed * dx / (radial + 0.02f), 0.28f,
                            radialSpeed * dz / (radial + 0.02f)};
                        ++seededCells;
                    }
                    continue;
                }
                const float radial = std::sqrt(dx*dx+dz*dz);
                const float height = position[1]-ignitionY;
                const float broad = turbulence({dx*0.9f,position[1]*0.8f,dz*0.9f},config_.seed);
                const float fine = turbulence({dx*3.1f,position[1]*2.7f,dz*3.1f},config_.seed^0x9e3779b9u);
                // Start with an irregular, compact ignition kernel. A mature
                // crown is grown by the time-dependent source in Step(); the
                // first frame therefore cannot already look like a mushroom.
                float clumps = 0.0f;
                constexpr float clumpCenters[5][3] = {
                    {-0.22f,-0.07f,0.12f},{0.18f,0.02f,-0.14f},{0.04f,0.20f,0.18f},
                    {-0.12f,0.10f,-0.25f},{0.23f,-0.10f,-0.01f}};
                for (const auto& clump : clumpCenters) {
                    const float ox=dx-clump[0], oy=height-clump[1], oz=dz-clump[2];
                    clumps += 0.48f*std::exp(-(ox*ox+oy*oy+oz*oz)/0.015f);
                }
                const float kernel = 0.82f*std::exp(-radial*radial/0.095f-height*height/0.13f);
                const float envelope = (kernel+clumps)*std::clamp(0.86f+0.30f*broad+0.10f*fine,0.58f,1.28f);
                const std::size_t index = Index(x,y,z);
                const float radialOut = std::exp(-radial*radial/0.20f);
                const float radialImpulse = 0.40f+0.45f*smooth(0.12f,0.80f,position[1]);
                const Vec3 velocity{
                    radialImpulse*dx*radialOut - dz*0.28f*radialOut,
                    0.30f*(config_.highFidelity ? radialOut : 1.0f)+
                        2.10f*std::exp(-radial*radial/0.16f-height*height/0.3f),
                    radialImpulse*dz*radialOut + dx*0.28f*radialOut};
                const float density = envelope*0.43f*smooth(0.035f,0.11f,envelope);
                if (!finite3(velocity) || !std::isfinite(density)) {
                    error = "Non-finite initial smoke field value";
                    return false;
                }
                current_.velocityMetersPerSecond[index] = velocity;
                if (density < 0.012f) continue;
                current_.densityKgPerM3[index] = density;
                // Keep the full visible ignition kernel above the flame
                // threshold, including its tapered edge. Later transport and
                // mixing cool this field into the surrounding ash.
                current_.temperatureKelvin[index] = kAmbientTemperatureKelvin +
                    2000.0f*std::clamp(envelope,0.42f,1.0f);
                ++seededCells;
            }
        }
    }
    if (seededCells < 16) {
        const std::size_t minimumSeedCells = config_.style == Style::Mushroom ? 16u : 1u;
        if (seededCells >= minimumSeedCells) return true;
        error = "Smoke volume resolution does not capture the initial smoke source";
        return false;
    }
    return true;
}

float SmokeVolumeField::SampleDensity(Vec3 position) const noexcept {
    const Vec3 spacing{
        current_.extentMeters[0] / float(current_.resolutionX),
        current_.extentMeters[1] / float(current_.resolutionY),
        current_.extentMeters[2] / float(current_.resolutionZ)};
    float grid[3] = {(position[0]-current_.originMeters[0])/spacing[0]-0.5f,
                     (position[1]-current_.originMeters[1])/spacing[1]-0.5f,
                     (position[2]-current_.originMeters[2])/spacing[2]-0.5f};
    const std::uint32_t dimensions[3] = {current_.resolutionX,current_.resolutionY,current_.resolutionZ};
    const float maxCoordinate[3] = {float(dimensions[0]-1),float(dimensions[1]-1),float(dimensions[2]-1)};
    std::uint32_t lower[3], upper[3];
    float fraction[3];
    for (int axis=0; axis<3; ++axis) {
        if (grid[axis] < -1.0f || grid[axis] > maxCoordinate[axis]+1.0f) return 0.0f;
        grid[axis] = std::clamp(grid[axis],0.0f,maxCoordinate[axis]);
        lower[axis] = std::uint32_t(std::floor(grid[axis]));
        upper[axis] = std::min(lower[axis]+1,dimensions[axis]-1);
        fraction[axis] = grid[axis]-float(lower[axis]);
    }
    auto value = [&](std::uint32_t x,std::uint32_t y,std::uint32_t z) {
        return current_.densityKgPerM3[Index(x,y,z)];
    };
    const float z0y0 = std::lerp(value(lower[0],lower[1],lower[2]),value(upper[0],lower[1],lower[2]),fraction[0]);
    const float z0y1 = std::lerp(value(lower[0],upper[1],lower[2]),value(upper[0],upper[1],lower[2]),fraction[0]);
    const float z1y0 = std::lerp(value(lower[0],lower[1],upper[2]),value(upper[0],lower[1],upper[2]),fraction[0]);
    const float z1y1 = std::lerp(value(lower[0],upper[1],upper[2]),value(upper[0],upper[1],upper[2]),fraction[0]);
    return std::max(0.0f, std::lerp(std::lerp(z0y0,z0y1,fraction[1]),
                                    std::lerp(z1y0,z1y1,fraction[1]),fraction[2]));
}

float SmokeVolumeField::SampleTemperature(Vec3 position) const noexcept {
    const Vec3 spacing{
        current_.extentMeters[0] / float(current_.resolutionX),
        current_.extentMeters[1] / float(current_.resolutionY),
        current_.extentMeters[2] / float(current_.resolutionZ)};
    float grid[3] = {(position[0]-current_.originMeters[0])/spacing[0]-0.5f,
                     (position[1]-current_.originMeters[1])/spacing[1]-0.5f,
                     (position[2]-current_.originMeters[2])/spacing[2]-0.5f};
    const std::uint32_t dimensions[3] = {current_.resolutionX,current_.resolutionY,current_.resolutionZ};
    const float maxCoordinate[3] = {float(dimensions[0]-1),float(dimensions[1]-1),float(dimensions[2]-1)};
    std::uint32_t lower[3], upper[3];
    float fraction[3];
    for (int axis=0; axis<3; ++axis) {
        if (grid[axis] < -1.0f || grid[axis] > maxCoordinate[axis]+1.0f) return kAmbientTemperatureKelvin;
        grid[axis] = std::clamp(grid[axis],0.0f,maxCoordinate[axis]);
        lower[axis] = std::uint32_t(std::floor(grid[axis]));
        upper[axis] = std::min(lower[axis]+1,dimensions[axis]-1);
        fraction[axis] = grid[axis]-float(lower[axis]);
    }
    auto value = [&](std::uint32_t x,std::uint32_t y,std::uint32_t z) {
        return current_.temperatureKelvin[Index(x,y,z)];
    };
    const float z0y0 = std::lerp(value(lower[0],lower[1],lower[2]),value(upper[0],lower[1],lower[2]),fraction[0]);
    const float z0y1 = std::lerp(value(lower[0],upper[1],lower[2]),value(upper[0],upper[1],lower[2]),fraction[0]);
    const float z1y0 = std::lerp(value(lower[0],lower[1],upper[2]),value(upper[0],lower[1],upper[2]),fraction[0]);
    const float z1y1 = std::lerp(value(lower[0],upper[1],upper[2]),value(upper[0],upper[1],upper[2]),fraction[0]);
    return std::max(kAmbientTemperatureKelvin,std::lerp(std::lerp(z0y0,z0y1,fraction[1]),
                                    std::lerp(z1y0,z1y1,fraction[1]),fraction[2]));
}

Vec3 SmokeVolumeField::SampleVelocity(Vec3 position) const noexcept {
    const Vec3 spacing{
        current_.extentMeters[0] / float(current_.resolutionX),
        current_.extentMeters[1] / float(current_.resolutionY),
        current_.extentMeters[2] / float(current_.resolutionZ)};
    float grid[3] = {(position[0]-current_.originMeters[0])/spacing[0]-0.5f,
                     (position[1]-current_.originMeters[1])/spacing[1]-0.5f,
                     (position[2]-current_.originMeters[2])/spacing[2]-0.5f};
    const std::uint32_t dimensions[3] = {current_.resolutionX,current_.resolutionY,current_.resolutionZ};
    const float maxCoordinate[3] = {float(dimensions[0]-1),float(dimensions[1]-1),float(dimensions[2]-1)};
    std::uint32_t lower[3], upper[3];
    float fraction[3];
    for (int axis=0; axis<3; ++axis) {
        if (grid[axis] < -1.0f || grid[axis] > maxCoordinate[axis]+1.0f) return {0.0f,0.0f,0.0f};
        grid[axis] = std::clamp(grid[axis],0.0f,maxCoordinate[axis]);
        lower[axis] = std::uint32_t(std::floor(grid[axis]));
        upper[axis] = std::min(lower[axis]+1,dimensions[axis]-1);
        fraction[axis] = grid[axis]-float(lower[axis]);
    }
    auto value = [&](std::uint32_t x,std::uint32_t y,std::uint32_t z) {
        return current_.velocityMetersPerSecond[Index(x,y,z)];
    };
    auto interpolate = [](Vec3 a, Vec3 b, float t) { return plus(scaled(a,1.0f-t),scaled(b,t)); };
    const Vec3 z0 = interpolate(interpolate(value(lower[0],lower[1],lower[2]),value(upper[0],lower[1],lower[2]),fraction[0]),
                                interpolate(value(lower[0],upper[1],lower[2]),value(upper[0],upper[1],lower[2]),fraction[0]),fraction[1]);
    const Vec3 z1 = interpolate(interpolate(value(lower[0],lower[1],upper[2]),value(upper[0],lower[1],upper[2]),fraction[0]),
                                interpolate(value(lower[0],upper[1],upper[2]),value(upper[0],upper[1],upper[2]),fraction[0]),fraction[1]);
    return interpolate(z0,z1,fraction[2]);
}

bool SmokeVolumeField::Step(float dt, std::string& error) {
    const Vec3 spacing{
        current_.extentMeters[0] / float(current_.resolutionX),
        current_.extentMeters[1] / float(current_.resolutionY),
        current_.extentMeters[2] / float(current_.resolutionZ)};
    const float densityRetention = std::exp(-0.085f*dt);
    const float temperatureRetention = std::exp(-0.50f*dt);
    const float velocityRetention = std::exp(-0.38f*dt);
    const float effectTime = float(current_.timeSeconds);
    const float delayedPlumeSeconds = config_.style == Style::TrailBurst ? 1.10f : 0.0f;
    const float time = effectTime - delayedPlumeSeconds;
    const float headHeight = 0.52f+0.90f*time+0.03f*time*time;
    const float headRiseSpeed = 0.90f+0.06f*time;
    const float circulationWindow = config_.style == Style::ClusterBloom ? 0.0f :
        smooth(0.72f,1.02f,time)*(1.0f-smooth(4.65f,5.15f,time));
    const float radiusProgress = std::clamp((time-0.72f)/0.93f,0.0f,1.0f);
    const float headRadius = 0.08f+0.72f*smooth(0.72f,1.65f,time)+
                             0.18f*std::max(0.0f,time-1.65f);
    const float headRadiusRate = 0.72f*6.0f*radiusProgress*(1.0f-radiusProgress)/0.93f+
                                 (time>1.65f ? 0.18f : 0.0f);
    const Vec3 maximum{
        current_.originMeters[0]+current_.extentMeters[0],
        current_.originMeters[1]+current_.extentMeters[1],
        current_.originMeters[2]+current_.extentMeters[2]};
    float stemAxisX[256]{}, stemAxisZ[256]{}, stemRadiusByRow[256]{};
    for (std::uint32_t y=0; y<current_.resolutionY; ++y) {
        const float worldY=current_.originMeters[1]+(float(y)+0.5f)*spacing[1];
        stemAxisX[y]=0.02f+0.115f*std::sin(1.35f*worldY-0.44f*time)+
                              0.020f*std::sin(3.1f*worldY+0.73f*time+0.4f);
        stemAxisZ[y]=-0.03f+0.085f*std::sin(1.61f*worldY+0.37f*time+1.1f)+
                               0.018f*std::sin(2.7f*worldY-0.91f*time);
        stemRadiusByRow[y]=0.27f+0.12f*std::exp(-worldY*worldY/0.18f)+0.045f*std::sin(2.3f*worldY+0.72f*time)+
                                    0.018f*std::sin(4.1f*worldY-0.53f*time+0.8f);
    }

    // Bound the expensive transport/source loop to the occupied plume and
    // the clear-air volume that can affect its next backtrace. Empty cells
    // outside this box have zero smoke and zero velocity, so they do not need
    // the per-cell turbulence, trigonometry, or interpolation work.
    const std::array<std::uint32_t,3> dimensions{
        current_.resolutionX,current_.resolutionY,current_.resolutionZ};
    std::array<std::uint32_t,3> regionMinimum=dimensions;
    std::array<std::uint32_t,3> regionMaximum{};
    float maximumSpeedSquared=0.0f;
    for (std::size_t i=0; i<current_.densityKgPerM3.size(); ++i) {
        const Vec3& velocity=current_.velocityMetersPerSecond[i];
        maximumSpeedSquared=std::max(maximumSpeedSquared,
            velocity[0]*velocity[0]+velocity[1]*velocity[1]+velocity[2]*velocity[2]);
        if (current_.densityKgPerM3[i]<=1.0e-8f) continue;
        const std::uint32_t x=std::uint32_t(i%current_.resolutionX);
        const std::uint32_t y=std::uint32_t((i/current_.resolutionX)%current_.resolutionY);
        const std::uint32_t z=std::uint32_t(i/(std::size_t(current_.resolutionX)*current_.resolutionY));
        regionMinimum[0]=std::min(regionMinimum[0],x);
        regionMinimum[1]=std::min(regionMinimum[1],y);
        regionMinimum[2]=std::min(regionMinimum[2],z);
        regionMaximum[0]=std::max(regionMaximum[0],x+1);
        regionMaximum[1]=std::max(regionMaximum[1],y+1);
        regionMaximum[2]=std::max(regionMaximum[2],z+1);
    }
    const float crownGrowthForBounds=smooth(0.72f,1.05f,time);
    const float crownFadeForBounds=1.0f-smooth(3.85f,4.45f,time);
    const bool activeCrown=config_.style != Style::ClusterBloom &&
        (crownGrowthForBounds*crownFadeForBounds>1.0e-4f || circulationWindow>0.0f);
    float sourceRadius=0.0f;
    float sourceMinimumY=maximum[1],sourceMaximumY=current_.originMeters[1];
    if (1.0f-smooth(3.15f,4.25f,time)>1.0e-4f) {
        sourceRadius=0.98f;
        sourceMinimumY=current_.originMeters[1];
        sourceMaximumY=headHeight;
    }
    if (time<0.80f) {
        // The ignition impulse has compact support. Keep its clear-air halo
        // inside the transport box while the initial blast expands.
        sourceRadius=std::max(sourceRadius,1.30f);
        sourceMinimumY=std::min(sourceMinimumY,0.52f-1.10f);
        sourceMaximumY=std::max(sourceMaximumY,0.52f+1.10f);
    }
    if (config_.style == Style::TrailBurst && effectTime < 1.42f) {
        sourceRadius = std::max(sourceRadius, 2.24f);
        sourceMinimumY = std::min(sourceMinimumY, -0.10f);
        sourceMaximumY = std::max(sourceMaximumY, 2.70f);
    }
    if (config_.style == Style::ClusterBloom && effectTime < 2.08f) {
        sourceRadius = std::max(sourceRadius, 2.40f);
        sourceMinimumY = std::min(sourceMinimumY, -0.10f);
        sourceMaximumY = std::max(sourceMaximumY, 3.45f);
    }
    if (activeCrown) {
        sourceRadius=std::max(sourceRadius,headRadius+1.55f);
        sourceMinimumY=std::min(sourceMinimumY,headHeight-1.90f);
        sourceMaximumY=std::max(sourceMaximumY,headHeight+1.90f);
    }
    if (sourceRadius>0.0f) {
        const std::array<float,3> sourceMinimum{
            0.02f-sourceRadius,sourceMinimumY,-0.03f-sourceRadius};
        const std::array<float,3> sourceMaximum{
            0.02f+sourceRadius,sourceMaximumY,-0.03f+sourceRadius};
        for (std::size_t axis=0; axis<3; ++axis) {
            const float cell=spacing[axis];
            const int padding=2+int(std::ceil(std::sqrt(maximumSpeedSquared)*dt/cell));
            const int from=int(std::floor((sourceMinimum[axis]-current_.originMeters[axis])/cell))-padding;
            const int to=int(std::ceil((sourceMaximum[axis]-current_.originMeters[axis])/cell))+padding;
            const int limit=int(dimensions[axis]);
            regionMinimum[axis]=std::min(regionMinimum[axis],
                std::uint32_t(std::clamp(from,0,limit)));
            regionMaximum[axis]=std::max(regionMaximum[axis],
                std::uint32_t(std::clamp(to,0,limit)));
        }
    }
    for (std::size_t axis=0; axis<3; ++axis) {
        const std::uint32_t padding=2u+std::uint32_t(std::ceil(
            std::sqrt(maximumSpeedSquared)*dt/spacing[axis]));
        regionMinimum[axis]=regionMinimum[axis]>padding ? regionMinimum[axis]-padding : 0u;
        regionMaximum[axis]=std::min(dimensions[axis],regionMaximum[axis]+padding);
    }
    if (!config_.highFidelity) {
        // Keep the standard preset's historical full-domain update and
        // uniform clear-air updraft. The bounded loop is opt-in per config.
        regionMinimum={0,0,0};
        regionMaximum=dimensions;
    }
    std::fill(next_.densityKgPerM3.begin(),next_.densityKgPerM3.end(),0.0f);
    std::fill(next_.temperatureKelvin.begin(),next_.temperatureKelvin.end(),kAmbientTemperatureKelvin);
    std::fill(next_.velocityMetersPerSecond.begin(),next_.velocityMetersPerSecond.end(),Vec3{0.0f,0.0f,0.0f});
    std::fill(next_.materialOffsetMeters.begin(),next_.materialOffsetMeters.end(),Vec3{0.0f,0.0f,0.0f});
    const auto trailSourceFrames = config_.style == Style::TrailBurst
        ? trailEmitters(effectTime,dt,config_.seed) : std::array<EmitterFrame,6>{};
    const auto clusterSourceFrames = config_.style == Style::ClusterBloom
        ? clusterEmitters(effectTime,dt,config_.seed) : std::array<EmitterFrame,7>{};
    const auto coreSourceFrames = config_.style == Style::TrailBurst
        ? coreBloomEmitters(effectTime,dt,config_.seed) : std::array<CoreEmitterFrame,6>{};

    // All transported channels use the same backtraced location. Resolve its
    // trilinear footprint once instead of repeating three coordinate clamps,
    // floors, and index calculations for density, temperature, and velocity.
    struct SampledState { float density; float temperature; Vec3 velocity; Vec3 materialOffset; Vec3 samplePosition; };
    const auto sampleState = [&](Vec3 position) noexcept {
        float grid[3] = {(position[0]-current_.originMeters[0])/spacing[0]-0.5f,
                         (position[1]-current_.originMeters[1])/spacing[1]-0.5f,
                         (position[2]-current_.originMeters[2])/spacing[2]-0.5f};
        const std::uint32_t dimensions[3] = {current_.resolutionX,current_.resolutionY,current_.resolutionZ};
        std::uint32_t lo[3], hi[3];
        float t[3];
        for (int axis=0; axis<3; ++axis) {
            const float maxCoordinate = float(dimensions[axis]-1);
            if (grid[axis] < -1.0f || grid[axis] > maxCoordinate+1.0f)
                return SampledState{0.0f,kAmbientTemperatureKelvin,{0.0f,0.0f,0.0f},
                                    {0.0f,0.0f,0.0f},position};
            grid[axis] = std::clamp(grid[axis],0.0f,maxCoordinate);
            lo[axis] = std::uint32_t(grid[axis]);
            hi[axis] = std::min(lo[axis]+1,dimensions[axis]-1);
            t[axis] = grid[axis]-float(lo[axis]);
        }
        const std::size_t i000 = Index(lo[0],lo[1],lo[2]);
        const std::size_t i100 = Index(hi[0],lo[1],lo[2]);
        const std::size_t i010 = Index(lo[0],hi[1],lo[2]);
        const std::size_t i110 = Index(hi[0],hi[1],lo[2]);
        const std::size_t i001 = Index(lo[0],lo[1],hi[2]);
        const std::size_t i101 = Index(hi[0],lo[1],hi[2]);
        const std::size_t i011 = Index(lo[0],hi[1],hi[2]);
        const std::size_t i111 = Index(hi[0],hi[1],hi[2]);
        const auto scalar = [&](const std::vector<float>& values) {
            const float z0 = std::lerp(std::lerp(values[i000],values[i100],t[0]),
                                       std::lerp(values[i010],values[i110],t[0]),t[1]);
            const float z1 = std::lerp(std::lerp(values[i001],values[i101],t[0]),
                                       std::lerp(values[i011],values[i111],t[0]),t[1]);
            return std::lerp(z0,z1,t[2]);
        };
        const auto vector = [&](Vec3 a,Vec3 b,float amount) {
            return plus(scaled(a,1.0f-amount),scaled(b,amount));
        };
        const auto& values = current_.velocityMetersPerSecond;
        const Vec3 v0 = vector(vector(values[i000],values[i100],t[0]),
                               vector(values[i010],values[i110],t[0]),t[1]);
        const Vec3 v1 = vector(vector(values[i001],values[i101],t[0]),
                               vector(values[i011],values[i111],t[0]),t[1]);
        const float sampledDensity = std::max(0.0f,scalar(current_.densityKgPerM3));
        const auto& material = current_.materialOffsetMeters;
        Vec3 sampledMaterialOffset{};
        Vec3 sampledPosition{};
        for (std::size_t axis=0; axis<3; ++axis)
            sampledPosition[axis] = current_.originMeters[axis]+(grid[axis]+0.5f)*spacing[axis];
        if (sampledDensity > 1e-6f) {
            const auto weightedMaterial = [&](std::size_t axis) {
                const auto value = [&](std::size_t index) {
                    return current_.densityKgPerM3[index]*material[index][axis];
                };
                const float z0 = std::lerp(
                    std::lerp(value(i000),value(i100),t[0]),
                    std::lerp(value(i010),value(i110),t[0]),t[1]);
                const float z1 = std::lerp(
                    std::lerp(value(i001),value(i101),t[0]),
                    std::lerp(value(i011),value(i111),t[0]),t[1]);
                return std::lerp(z0,z1,t[2])/sampledDensity;
            };
            for (std::size_t axis=0; axis<3; ++axis) {
                sampledMaterialOffset[axis] = weightedMaterial(axis);
            }
        }
        return SampledState{sampledDensity,
                            std::max(kAmbientTemperatureKelvin,scalar(current_.temperatureKelvin)),
                            vector(v0,v1,t[2]),
                            sampledDensity>1e-6f ? sampledMaterialOffset : Vec3{0.0f,0.0f,0.0f},
                            sampledPosition};
    };

    for (std::uint32_t z=regionMinimum[2]; z<regionMaximum[2]; ++z) {
        for (std::uint32_t y=regionMinimum[1]; y<regionMaximum[1]; ++y) {
            for (std::uint32_t x=regionMinimum[0]; x<regionMaximum[0]; ++x) {
                const Vec3 position{
                    current_.originMeters[0] + (float(x)+0.5f)*spacing[0],
                    current_.originMeters[1] + (float(y)+0.5f)*spacing[1],
                    current_.originMeters[2] + (float(z)+0.5f)*spacing[2]};
                const std::size_t index = Index(x,y,z);
                const Vec3 advected = plus(position,scaled(current_.velocityMetersPerSecond[index],-dt));
                const float horizontalEdgeDistance = std::min({
                    position[0]-current_.originMeters[0], maximum[0]-position[0],
                    position[2]-current_.originMeters[2], maximum[2]-position[2]});
                const float lowerEdgeDistance = position[1]-current_.originMeters[1];
                const float upperEdgeDistance = maximum[1]-position[1];
                const float edgeFade = smooth(0.025f,1.25f,horizontalEdgeDistance)*
                                       smooth(0.025f,0.30f,lowerEdgeDistance)*
                                       smooth(0.025f,1.35f,upperEdgeDistance);
                const SampledState transported = sampleState(advected);
                float density = transported.density*densityRetention*edgeFade;
                Vec3 materialOffset = plus(plus(transported.samplePosition,transported.materialOffset),
                                           scaled(position,-1.0f));
                float temperature = kAmbientTemperatureKelvin +
                    (transported.temperature-kAmbientTemperatureKelvin)*temperatureRetention*edgeFade;
                Vec3 velocity = scaled(transported.velocity,velocityRetention);

                // Grow the crown outward from a compact ignition kernel. The
                // expanding, uneven toroidal source feeds the rim and a shallow
                // domed sheet; a cooler, narrow wake ties it to the ground.
                const float crownGrowth = smooth(0.72f,1.05f,time);
                const float crownSourceFade = 1.0f-smooth(3.85f,4.45f,time);
                const float lateCrownFeed = 1.0f-0.55f*smooth(2.35f,3.35f,time);
    const float wakeSourceFade = config_.style == Style::ClusterBloom ? 0.0f :
        (config_.style == Style::TrailBurst ?
            smooth(0.30f,0.55f,time)*(1.0f-smooth(3.15f,4.25f,time)) :
            1.0f-smooth(3.15f,4.25f,time));
                const float radialFromIgnition = std::sqrt((position[0]-0.02f)*(position[0]-0.02f)+
                                                           (position[2]+0.03f)*(position[2]+0.03f));
                float crownDensity = 0.0f;
                Vec3 crownMaterial = position;
                if (crownGrowth*crownSourceFade>1e-4f && radialFromIgnition<headRadius+1.35f &&
                    std::abs(position[1]-headHeight)<1.90f) {
                    // Source breakup is defined in coordinates attached to the
                    // expanding, rising cap. New smoke receives the same
                    // material coordinates that advected smoke will carry.
                    // Compress coordinates near the cap center while keeping
                    // a unit derivative at the moving lip. Smoothstep makes
                    // the transition bounded and C1 continuous at the lip.
                    const float chartRadius = headRadius+0.25f;
                    const float chartScale = std::clamp(0.18f/chartRadius,0.0f,1.0f);
                    const float chartT = std::clamp(radialFromIgnition/chartRadius,0.0f,1.0f);
                    const float chartBlend = chartT*chartT*(3.0f-2.0f*chartT);
                    const float mappedRadius = radialFromIgnition *
                        (chartScale+(1.0f-chartScale)*chartBlend);
                    const float radialMap = mappedRadius/(radialFromIgnition+1e-6f);
                    const float azimuth = std::atan2(position[2]+0.03f,position[0]-0.02f);
                    crownMaterial = {0.02f+(position[0]-0.02f)*radialMap,
                        0.52f+(position[1]-headHeight),
                        -0.03f+(position[2]+0.03f)*radialMap};
                    // Smoke entering an occupied cell inherits its transported
                    // material chart. At the moving interface, blend to the
                    // emitter chart as the available smoke mass goes to zero.
                    const float inherit = smooth(0.004f,0.045f,density);
                    const Vec3 transportedMaterial = plus(position,materialOffset);
                    for (std::size_t axis=0; axis<3; ++axis)
                        crownMaterial[axis] = std::lerp(crownMaterial[axis],transportedMaterial[axis],inherit);
                    const Vec3& noisePosition = crownMaterial;
                    const float broadNoise = turbulence({noisePosition[0]*0.72f,
                        noisePosition[1]*0.58f,noisePosition[2]*0.72f},config_.seed^0x35a61f2du);
                    const float fineNoise = turbulence({noisePosition[0]*2.9f,
                        noisePosition[1]*2.2f,noisePosition[2]*3.2f},config_.seed^0x9e3779b9u);
                    const float radialWobble = 0.22f*(broadNoise-0.5f)+0.10f*(fineNoise-0.5f);
                    const float heightWobble = 0.46f*(broadNoise-0.5f)+0.24f*(fineNoise-0.5f);
                    const float crownRadiusDelta = radialFromIgnition-(headRadius+radialWobble);
                    const float localHeadHeight = headHeight+heightWobble;
                    const float crownHeightDelta = position[1]-localHeadHeight;
                    const float crownRing = std::exp(-(crownRadiusDelta*crownRadiusDelta/0.11f+
                        crownHeightDelta*crownHeightDelta/0.34f));
                    const float normalizedRadius = radialFromIgnition/(headRadius+0.12f);
                    const float domeTopY = localHeadHeight+0.10f+
                        0.36f*(1.0f-smooth(0.0f,1.05f,normalizedRadius));
                    const float crownTop = std::exp(-2.30f*normalizedRadius*normalizedRadius-
                        (position[1]-domeTopY)*(position[1]-domeTopY)/0.17f);
                    const float lipRadialDelta = radialFromIgnition-(headRadius+0.12f+0.65f*radialWobble);
                    const float lipHeightDelta = position[1]-(localHeadHeight-0.30f-0.12f*fineNoise);
                    const float lowerLip = std::exp(-(lipRadialDelta*lipRadialDelta/0.12f+
                        lipHeightDelta*lipHeightDelta/0.16f));
                    // Feed the central sheet without injecting a layer over the rolling lip.
                    const float centralCanopy = 1.0f-smooth(0.24f,0.65f,normalizedRadius);
                    const float surfaceRoughness = std::clamp(0.72f+0.54f*broadNoise+0.34f*fineNoise,0.38f,1.48f);
                    const float threeSigmaFade =
                        (1.0f-smooth(headRadius+1.02f,headRadius+1.35f,radialFromIgnition))*
                        (1.0f-smooth(1.56f,1.90f,std::abs(position[1]-headHeight)));
                    const float lobePattern = 0.82f+0.18f*
                        (0.5f+0.5f*std::cos(3.0f*azimuth+0.45f));
                    const float pulsePhase = 6.2831853f*time/0.62f+2.0f*azimuth;
                    const float sourcePulse = 0.30f+0.70f*(0.5f+0.5f*std::cos(pulsePhase));
                    crownDensity = 0.45f*dt*crownGrowth*crownSourceFade*lateCrownFeed*
                        (0.88f*crownRing+(0.14f+0.33f*centralCanopy)*crownTop+0.66f*lowerLip)*surfaceRoughness*
                        edgeFade*threeSigmaFade*lobePattern*sourcePulse;
                    if (config_.style == Style::ClusterBloom) crownDensity = 0.0f;
                }
                float wakeDensity = 0.0f;
                const float stemDeltaX=position[0]-stemAxisX[y];
                const float stemDeltaZ=position[2]-stemAxisZ[y];
                const float stemRadial=std::sqrt(stemDeltaX*stemDeltaX+stemDeltaZ*stemDeltaZ);
                if (stemRadial<0.82f && position[1]<headHeight-0.12f) {
                    const float wakeRadialDenominator = 0.040f+0.012f*
                        (1.0f-smooth(0.08f,0.45f,position[1]));
                    wakeDensity = (0.32f+0.20f*turbulence({stemDeltaX*2.0f,position[1],stemDeltaZ*2.0f},config_.seed))*dt*wakeSourceFade*
                        std::exp(-stemRadial*stemRadial/wakeRadialDenominator)*
                        smooth(0.025f,0.085f,position[1])*
                        (1.0f-smooth(headHeight-0.45f,headHeight-0.16f,position[1]))*edgeFade;
                }
                SmokeSource styleSource;
                if (config_.style == Style::TrailBurst) {
                    styleSource = trailBurstSource(position, trailSourceFrames);
                    const SmokeSource core = delayedCoreBloom(position,coreSourceFrames);
                    styleSource.density += core.density;
                    styleSource.heat += core.heat;
                    styleSource.velocityMomentum = plus(styleSource.velocityMomentum,
                                                        core.velocityMomentum);
                } else if (config_.style == Style::ClusterBloom) {
                    styleSource = clusterBloomSource(position, clusterSourceFrames);
                }
                const float addedDensity = crownDensity+wakeDensity+styleSource.density;
                if (addedDensity > 1e-7f) {
                    const float mixedDensity = density+addedDensity;
                    const Vec3 wakeMaterial{0.02f+stemDeltaX,position[1],-0.03f+stemDeltaZ};
                    const Vec3 crownOffset = plus(crownMaterial,scaled(position,-1.0f));
                    const Vec3 wakeOffset = plus(wakeMaterial,scaled(position,-1.0f));
                    const Vec3 sourceOffset = scaled(plus(scaled(crownOffset,crownDensity),
                        scaled(wakeOffset,wakeDensity)),1.0f/addedDensity);
                    materialOffset = scaled(plus(scaled(materialOffset,density),
                        scaled(sourceOffset,addedDensity)),1.0f/mixedDensity);
                    const float targetRadialSpeed = 0.55f*std::max(0.0f,crownDensity/(addedDensity+1e-6f));
                    const float targetVx = (position[0]-0.02f)/(radialFromIgnition+1e-3f)*targetRadialSpeed;
                    const float targetVz = (position[2]+0.03f)/(radialFromIgnition+1e-3f)*targetRadialSpeed;
                    const float targetVy = 0.18f*crownDensity/(addedDensity+1e-6f)+0.08f*wakeDensity/(addedDensity+1e-6f);
                    const float crownTemperature = 730.0f+920.0f*(1.0f-smooth(0.35f,1.40f,time));
                    const float sourceHeat = crownTemperature*crownDensity+460.0f*wakeDensity+
                                             styleSource.heat;
                    temperature = (temperature*density+sourceHeat)/mixedDensity;
                    const Vec3 baseMomentum{targetVx*addedDensity,
                                            targetVy*addedDensity,
                                            targetVz*addedDensity};
                    velocity = scaled(plus(plus(scaled(velocity,density),baseMomentum),
                                           styleSource.velocityMomentum),1.0f/mixedDensity);
                    density = mixedDensity;
                }

                // Cool peripheral smoke below the moving crown entrains back
                // into ambient air gradually. The centerline and hot rolling
                // rim retain their density so the stem can stay narrow.
                if (density > 1e-5f) {
                    const float belowCap = 1.0f-smooth(headHeight-0.90f,
                                                        headHeight-0.32f,position[1]);
                    const float outsideStem = smooth(stemRadiusByRow[y]+0.04f,
                                                      stemRadiusByRow[y]+0.34f,stemRadial);
                    const float spentSmoke = 1.0f-smooth(650.0f,1250.0f,temperature);
                    const float peripheralDilution = 1.45f*belowCap*outsideStem*spentSmoke;
                    density *= std::exp(-peripheralDilution*dt);
                }

                // Buoyancy is driven by advected heat. A vertically wandering
                // vortex pair keeps the tall puff rolling as it rises.
                const float temperatureExcess = std::max(temperature-kAmbientTemperatureKelvin,0.0f);
                velocity[1] += std::min(0.38f,temperatureExcess*0.00025f)*dt;
                if (density > 0.006f) {
                    const float centerX = 0.28f*std::sin(1.13f*position[1]-0.84f*time)+
                                          0.08f*std::sin(2.7f*position[1]-1.6f*time+0.5f);
                    const float centerZ = 0.22f*std::sin(1.41f*position[1]+0.69f*time+0.7f)+
                                          0.06f*std::sin(2.3f*position[1]-1.2f*time);
                    const float radiusX = position[0]-centerX;
                    const float radiusZ = position[2]-centerZ;
                    const float radiusSquared = radiusX*radiusX+radiusZ*radiusZ;
                    const float cloudWeight = smooth(0.004f,0.055f,density);
                    const float signedSpin = 1.0f+0.45f*std::sin(2.2f*position[1]+time);
                    const float spin = signedSpin*0.48f*std::exp(-radiusSquared/0.28f)*cloudWeight;
                    velocity[0] -= radiusZ*spin*dt;
                    velocity[2] += radiusX*spin*dt;
                    velocity[0] += 0.08f*std::sin(3.3f*position[1]+time+position[2])*cloudWeight*dt;
                    velocity[2] += 0.07f*std::sin(2.8f*position[1]-0.77f*time+position[0])*cloudWeight*dt;

                    const float centralColumn = std::exp(-radiusSquared/0.08f)*
                        (1.0f-smooth(headHeight-0.35f,headHeight+0.05f,position[1]))*cloudWeight;
                    velocity[1] -= std::clamp(velocity[1]-0.65f,0.0f,1.8f)*1.6f*centralColumn*dt;
                }

                // The surrounding air participates in the roll. Its velocity on
                // the clear side of the interface is needed by the next backtrace.
                // The updraft carries the central canopy into the rising lip.
                // Confine it to the head so the lower stem keeps its own motion.
                if (circulationWindow>0.0f && radialFromIgnition<headRadius &&
                    position[1]>headHeight-0.45f && position[1]<headHeight+0.93f) {
                    const float capY = position[1]-headHeight;
                    const float canopy = (1.0f-smooth(0.20f,0.59f,radialFromIgnition/headRadius))*
                        smooth(-0.45f,0.05f,capY)*(1.0f-smooth(0.51f,0.93f,capY));
                    const float blend = -std::expm1(-8.0f*canopy*circulationWindow*dt);
                    velocity[1] = std::lerp(velocity[1],headRiseSpeed+0.06f,blend);
                }
                const float crossR = (radialFromIgnition-headRadius)/0.50f;
                const float crossY = (position[1]-headHeight)/0.56f;
                const float crossDistance2 = crossR*crossR+crossY*crossY;
                if (crossDistance2<6.25f && circulationWindow>0.0f) {
                    const float envelope = (1.0f-smooth(1.20f,3.80f,crossDistance2))*smooth(0.24f,0.57f,radialFromIgnition);
                    const float blend = -std::expm1(-15.0f*circulationWindow*envelope*dt);
                    const float spin = 2.75f*(1.0f-0.35f*smooth(0.90f,2.8f,crossDistance2));
                    const float radialSpeed = headRadiusRate+0.50f*spin*crossY;
                    const float axisWeight = smooth(0.0f,0.28f,radialFromIgnition);
                    const float horizontal = radialSpeed*axisWeight/std::max(0.001f,radialFromIgnition);
                    const float vertical = headRiseSpeed-0.56f*spin*crossR;
                    velocity[0] = std::lerp(velocity[0],(position[0]-0.02f)*horizontal,blend);
                    velocity[1] = std::lerp(velocity[1],vertical,blend);
                    velocity[2] = std::lerp(velocity[2],(position[2]+0.03f)*horizontal,blend);
                }
                const float speedSquared = velocity[0]*velocity[0]+velocity[1]*velocity[1]+velocity[2]*velocity[2];
                if (speedSquared > 24.0f*24.0f) velocity = scaled(velocity,24.0f/std::sqrt(speedSquared));
                if (!std::isfinite(density) || !std::isfinite(temperature) ||
                    !finite3(velocity) || !finite3(materialOffset)) {
                    error = "Non-finite state while advancing smoke volume";
                    return false;
                }
                next_.densityKgPerM3[index] = std::max(0.0f,density);
                next_.temperatureKelvin[index] = std::max(kAmbientTemperatureKelvin,temperature);
                next_.velocityMetersPerSecond[index] = velocity;
                next_.materialOffsetMeters[index] = materialOffset;
            }
        }
    }
    next_.timeSeconds = current_.timeSeconds+kFixedStepSeconds;
    current_.densityKgPerM3.swap(next_.densityKgPerM3);
    current_.temperatureKelvin.swap(next_.temperatureKelvin);
    current_.velocityMetersPerSecond.swap(next_.velocityMetersPerSecond);
    current_.materialOffsetMeters.swap(next_.materialOffsetMeters);
    current_.timeSeconds = next_.timeSeconds;
    if (config_.style != Style::ClusterBloom) AdvanceFolds(dt,headHeight,headRadius);
    ++generation_;
    return true;
}

// Short trains of material markers preserve density folds below the scale at
// which semi-Lagrangian interpolation would diffuse their contrast. The markers
// never draw geometry. They only redistribute existing mass on the volume grid.
void SmokeVolumeField::AdvanceFolds(float dt, float crownHeight, float crownRadius) {
    const float time = float(current_.timeSeconds);
    const float cell = current_.extentMeters[0] / float(current_.resolutionX);
    auto& optical = current_.foldedDensityKgPerM3;
    if (cell > 0.13f) {
        optical.clear();
        return;
    }

    constexpr float lifetime = 3.05f;
    std::erase_if(folds_, [&](const FoldParcel& p) { return time - p.birthSeconds >= lifetime; });
    const auto advect = [&](Vec3 position) {
        const Vec3 middle = plus(position, scaled(SampleVelocity(position), 0.5f*dt));
        return plus(position, scaled(SampleVelocity(middle), dt));
    };
    for (auto& parcel : folds_) {
        parcel.position = advect(parcel.position);
        parcel.tangentPoint = advect(parcel.tangentPoint);
    }

    constexpr unsigned firstBirth = 25;
    constexpr unsigned birthInterval = 8;
    if (generation_ >= firstBirth && generation_ <= 145 &&
        (generation_ - firstBirth) % birthInterval == 0) {
        constexpr float tau = 6.2831853f;
        constexpr int sectors = 14;
        constexpr float sectorAngle = tau / float(sectors);
        const float eventIndex = float((generation_ - firstBirth) / birthInterval);
        // A slowly turning, slightly uneven train keeps new folds entering
        // around the whole rim without producing a static radial stripe.
        const float phase = 0.31f * eventIndex +
                            float(config_.seed & 255u) * (tau / 256.0f);
        for (int sector = 0; sector < sectors; ++sector) {
            const float azimuth = phase + sectorAngle * float(sector);
            const float rx = std::cos(azimuth), rz = std::sin(azimuth);
            const float broadNoise = turbulence({0.9f * rx, 0.4f * eventIndex,
                                                  0.9f * rz}, config_.seed ^ 0xa511e9b3u);
            const float fineNoise = turbulence({2.1f * rx, 0.7f * eventIndex,
                                                 2.1f * rz}, config_.seed ^ 0x63d83595u);
            const float variation = 0.62f * std::sin(2.0f * azimuth + phase) +
                                    0.38f * (broadNoise - 0.5f);
            // Lay three linked parcels across the rising half of the toroidal
            // roll. Their continuous noise variation keeps the full crown
            // connected while avoiding evenly spaced puff beads.
            for (int knot = 0; knot < 3; ++knot) {
                const float knotPosition = float(knot) - 1.0f;
                const float arc = 1.08f * knotPosition + 0.22f * variation +
                                  0.10f * (fineNoise - 0.5f);
                const float radius = crownRadius - 0.035f +
                                     0.20f * std::cos(arc) +
                                     0.075f * (broadNoise - 0.5f);
                const float height = crownHeight + 0.38f +
                                     0.22f * std::sin(arc) +
                                     0.09f * variation +
                                     0.06f * (fineNoise - 0.5f);
                const float tangent = 0.075f * knotPosition +
                                      0.025f * (fineNoise - 0.5f);
                const Vec3 position{0.02f + rx * radius - rz * tangent, height,
                                    -0.03f + rz * radius + rx * tangent};
                const float density = SampleDensity(position);
                if (density > 0.009f) {
                    // Two neighboring material points define how the fold tips
                    // and stretches as it rolls over the lip.
                    const float tilt = -0.38f+0.75f*variation+0.27f*knotPosition;
                    const float horizontal = 0.13f*std::cos(tilt);
                    const Vec3 tangentPoint = plus(position, {rx*horizontal,
                        0.13f*std::sin(tilt),rz*horizontal});
                    folds_.push_back({position,tangentPoint,time,density});
                }
            }
        }
    }

    if (folds_.empty()) {
        optical.clear();
        return;
    }
    optical = current_.densityKgPerM3;
    struct CellWeights { std::size_t index; float core; float shoulder; };
    std::vector<CellWeights> cells;
    cells.reserve(2048);
    const std::array<int,3> dims{int(current_.resolutionX),int(current_.resolutionY),int(current_.resolutionZ)};
    for (const auto& p : folds_) {
        const float age = time - p.birthSeconds;
        const float weight = smooth(0.f, 0.18f, age) * (1.f - smooth(lifetime - 0.55f, lifetime, age));
        if (weight <= 0.f) continue;
        const float dx = p.position[0] - 0.02f, dz = p.position[2] + 0.03f;
        const float inverseRadius = 1.f / std::max(0.001f, std::hypot(dx,dz));
        const float rx = dx * inverseRadius, rz = dz * inverseRadius;
        const Vec3 axis = plus(p.tangentPoint,scaled(p.position,-1.0f));
        const float radialAxis = axis[0]*rx+axis[2]*rz;
        const float length = std::hypot(radialAxis,axis[1]);
        if (length<0.001f) continue;
        const float ca = radialAxis/length, sa = axis[1]/length;
        const float longRadius = 0.51f*std::clamp(length/0.13f,0.84f,1.16f);
        constexpr float shortRadius = 0.245f, tangentRadius = 0.64f;
        std::array<int,3> lo{}, hi{};
        for (std::size_t axis = 0; axis < 3; ++axis) {
            const float grid = (p.position[axis] - current_.originMeters[axis]) / cell - 0.5f;
            lo[axis] = std::max(0, int(std::ceil(grid - tangentRadius / cell)));
            hi[axis] = std::min(dims[axis]-1, int(std::floor(grid + tangentRadius / cell)));
        }
        cells.clear();
        double coreSum = 0.0, shoulderSum = 0.0;
        for (int z=lo[2]; z<=hi[2]; ++z) {
            const float oz = current_.originMeters[2] + (float(z)+0.5f)*cell - p.position[2];
            for (int y=lo[1]; y<=hi[1]; ++y) {
                const float oy = current_.originMeters[1] + (float(y)+0.5f)*cell - p.position[1];
                for (int x=lo[0]; x<=hi[0]; ++x) {
                    const float ox = current_.originMeters[0] + (float(x)+0.5f)*cell - p.position[0];
                    const float radial = ox*rx + oz*rz, tangent = oz*rx - ox*rz;
                    const float along = (radial*ca+oy*sa)/longRadius;
                    const float across = tangent/tangentRadius;
                    const float normal = (-radial*sa+oy*ca-0.105f*along*along-0.065f*across*across)/shortRadius;
                    const float q = along*along+normal*normal+across*across;
                    if (q >= 1.f) continue;
                    const auto i = Index(x,y,z);
                    const float edge = smooth(0.f, 0.012f, current_.densityKgPerM3[i]);
                    const float inner = std::max(0.f, 1.f - 3.0f*q);
                    const float core = inner * inner * edge;
                    const float shoulder = 4.f * q * (1.f-q) * (1.f-q) * optical[i];
                    coreSum += core;
                    shoulderSum += shoulder;
                    cells.push_back({i,core,shoulder});
                }
            }
        }
        if (coreSum <= 1e-8 || shoulderSum <= 1e-8) continue;
        // Each shoulder is sampled from the currently available mass, including
        // earlier overlapping folds. Deposits and removals have equal integrals.
        const double transfer = weight * std::min(4.8 * p.seedDensity * coreSum, 0.78 * shoulderSum);
        const float deposit = float(transfer / coreSum), withdraw = float(transfer / shoulderSum);
        for (const auto& c : cells) optical[c.index] += deposit * c.core - withdraw * c.shoulder;
    }
}

bool SmokeVolumeField::Advance(double elapsedSeconds, std::string& error) {
    lastAdvanceUsedGpu_ = false;
    if (!initialized_ || !std::isfinite(elapsedSeconds) || elapsedSeconds < 0.0 ||
        elapsedSeconds > kMaximumAdvanceSeconds) {
        error = "Invalid or unstable smoke volume elapsed time";
        return false;
    }
    const double total = accumulatorSeconds_+elapsedSeconds;
    const auto steps = unsigned(std::floor((total+1e-10)/kFixedStepSeconds));
    if (steps > 8) {
        error = "Smoke volume catch-up exceeds eight 30 Hz steps";
        return false;
    }
    for (unsigned i=0; i<steps; ++i) {
        if (!Step(float(kFixedStepSeconds),error)) return false;
    }
    accumulatorSeconds_ = std::max(0.0,total-double(steps)*kFixedStepSeconds);
    return true;
}

bool SmokeVolumeField::AdvanceGpu(graphics::rhi::RHIDeviceBase& device,
                                  double elapsedSeconds, std::string& error) {
    lastAdvanceUsedGpu_ = false;
    if (!initialized_ || !std::isfinite(elapsedSeconds) || elapsedSeconds < 0.0 ||
        elapsedSeconds > kMaximumAdvanceSeconds) {
        error = "Invalid or unstable smoke volume elapsed time";
        return false;
    }
#if defined(PRIMAL_FLUID_SERIAL)
    (void)device;
    error = "GPU smoke volume is unavailable in the serial WebAssembly solver";
    return false;
#else
    if (!config_.highFidelity) {
        error = "GPU smoke volume currently requires the high-fidelity field configuration";
        return false;
    }
    const double total = accumulatorSeconds_ + elapsedSeconds;
    const auto steps = unsigned(std::floor((total + 1e-10) / kFixedStepSeconds));
    if (steps > 8) {
        error = "Smoke volume catch-up exceeds eight 30 Hz steps";
        return false;
    }
    if (steps == 0) {
        accumulatorSeconds_ = total;
        return true;
    }
    if (!gpuCompute_) gpuCompute_ = std::make_shared<GpuCompute>();
    Snapshot savedCurrent;
    std::vector<FoldParcel> savedFolds;
    const auto savedGeneration = generation_;
    if (steps > 1) {
        savedCurrent = current_;
        savedFolds = folds_;
    }
    for (unsigned i=0; i<steps; ++i) {
        const float effectTime = float(current_.timeSeconds) -
            (config_.style == Style::TrailBurst ? 1.10f : 0.0f);
        const float headHeight = 0.52f + 0.90f*effectTime + 0.03f*effectTime*effectTime;
        const float headRadius = 0.08f + 0.72f*smooth(0.72f,1.65f,effectTime) +
            0.18f*std::max(0.0f,effectTime-1.65f);
        Snapshot next;
        if (!gpuCompute_->Step(device, config_, current_, next,
                               float(kFixedStepSeconds), error)) {
            // Drop all cached handles after a failed initialization, map, or
            // dispatch. A poisoned command buffer/device must not keep the
            // large volume allocations alive while the caller falls back.
            gpuCompute_.reset();
            if (steps > 1) {
                current_ = std::move(savedCurrent);
                folds_ = std::move(savedFolds);
                generation_ = savedGeneration;
            }
            return false;
        }
        current_ = std::move(next);
        if (config_.style != Style::ClusterBloom)
            AdvanceFolds(float(kFixedStepSeconds), headHeight, headRadius);
        ++generation_;
    }
    accumulatorSeconds_ = std::max(0.0, total - double(steps) * kFixedStepSeconds);
    lastAdvanceUsedGpu_ = true;
    return true;
#endif
}

void SmokeVolumeField::Reset() noexcept {
    folds_.clear();
    current_ = {};
    next_ = {};
    config_ = {};
    accumulatorSeconds_ = 0.0;
    generation_ = 0;
    lastAdvanceUsedGpu_ = false;
    gpuCompute_.reset();
    initialized_ = false;
}

} // namespace prism::fluid
