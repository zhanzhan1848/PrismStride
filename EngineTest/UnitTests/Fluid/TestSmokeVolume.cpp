#include "Engine/Fluid/SmokeVolume.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (condition) return;
    std::fprintf(stderr, "SmokeVolumeField: %s\n", message);
    std::exit(1);
}

double weightedHeight(const prism::fluid::SmokeVolumeField::Snapshot& field) {
    const double cellHeight = double(field.extentMeters[1]) / field.resolutionY;
    double mass = 0.0;
    double height = 0.0;
    for (std::uint32_t z=0; z<field.resolutionZ; ++z) {
        for (std::uint32_t y=0; y<field.resolutionY; ++y) {
            const double centerY = field.originMeters[1] + (double(y)+0.5)*cellHeight;
            for (std::uint32_t x=0; x<field.resolutionX; ++x) {
                const std::size_t i = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                mass += field.densityKgPerM3[i];
                height += centerY*field.densityKgPerM3[i];
            }
        }
    }
    return mass > 0.0 ? height/mass : 0.0;
}

std::size_t activeCells(const prism::fluid::SmokeVolumeField::Snapshot& field) {
    std::size_t result = 0;
    for (float value : field.densityKgPerM3) if (value > 0.005f) ++result;
    return result;
}

std::size_t localDensityPeaks(const prism::fluid::SmokeVolumeField::Snapshot& field) {
    std::size_t peaks = 0;
    for (std::uint32_t z=1; z+1<field.resolutionZ; ++z) {
        for (std::uint32_t y=1; y+1<field.resolutionY; ++y) {
            for (std::uint32_t x=1; x+1<field.resolutionX; ++x) {
                const std::size_t i = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                const float value = field.densityKgPerM3[i];
                if (value < 0.12f) continue;
                const std::size_t strideX = 1;
                const std::size_t strideY = field.resolutionX;
                const std::size_t strideZ = std::size_t(field.resolutionX)*field.resolutionY;
                if (value >= field.densityKgPerM3[i-strideX] && value >= field.densityKgPerM3[i+strideX] &&
                    value >= field.densityKgPerM3[i-strideY] && value >= field.densityKgPerM3[i+strideY] &&
                    value >= field.densityKgPerM3[i-strideZ] && value >= field.densityKgPerM3[i+strideZ])
                    ++peaks;
            }
        }
    }
    return peaks;
}

std::size_t connectedDensityComponents(const prism::fluid::SmokeVolumeField::Snapshot& field,
                                       float threshold) {
    std::vector<unsigned char> visited(field.densityKgPerM3.size(),0);
    std::vector<std::size_t> pending;
    std::size_t components = 0;
    const std::size_t strideY = field.resolutionX;
    const std::size_t strideZ = std::size_t(field.resolutionX)*field.resolutionY;
    for (std::size_t seed=0; seed<field.densityKgPerM3.size(); ++seed) {
        if (visited[seed] || field.densityKgPerM3[seed] < threshold) continue;
        ++components;
        visited[seed] = 1;
        pending.push_back(seed);
        while (!pending.empty()) {
            const std::size_t index = pending.back();
            pending.pop_back();
            const std::uint32_t x = std::uint32_t(index%field.resolutionX);
            const std::uint32_t y = std::uint32_t((index/field.resolutionX)%field.resolutionY);
            const std::uint32_t z = std::uint32_t(index/strideZ);
            const std::size_t neighbors[] = {
                x>0 ? index-1 : index, x+1<field.resolutionX ? index+1 : index,
                y>0 ? index-strideY : index, y+1<field.resolutionY ? index+strideY : index,
                z>0 ? index-strideZ : index, z+1<field.resolutionZ ? index+strideZ : index};
            for (std::size_t neighbor : neighbors) {
                if (neighbor==index || visited[neighbor] || field.densityKgPerM3[neighbor] < threshold) continue;
                visited[neighbor] = 1;
                pending.push_back(neighbor);
            }
        }
    }
    return components;
}

std::uint32_t highestActiveRow(const prism::fluid::SmokeVolumeField::Snapshot& field) {
    for (std::uint32_t y=field.resolutionY; y-->0;) {
        for (std::uint32_t z=0; z<field.resolutionZ; ++z) {
            for (std::uint32_t x=0; x<field.resolutionX; ++x) {
                const std::size_t i = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                if (field.densityKgPerM3[i]>0.005f) return y;
            }
        }
    }
    return 0;
}

std::uint32_t horizontalActiveMargin(const prism::fluid::SmokeVolumeField::Snapshot& field,
                                    float threshold) {
    std::uint32_t minX = field.resolutionX, minZ = field.resolutionZ;
    std::uint32_t maxX = 0, maxZ = 0;
    for (std::uint32_t z=0; z<field.resolutionZ; ++z) {
        for (std::uint32_t y=0; y<field.resolutionY; ++y) {
            for (std::uint32_t x=0; x<field.resolutionX; ++x) {
                const std::size_t i = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                if (field.densityKgPerM3[i] < threshold) continue;
                minX = std::min(minX,x);
                maxX = std::max(maxX,x);
                minZ = std::min(minZ,z);
                maxZ = std::max(maxZ,z);
            }
        }
    }
    return std::min({minX,minZ,field.resolutionX-1-maxX,field.resolutionZ-1-maxZ});
}

double densitySum(const prism::fluid::SmokeVolumeField::Snapshot& field) {
    double result = 0.0;
    for (float value : field.densityKgPerM3) result += value;
    return result;
}

prism::fluid::Vec3 referenceRestAt(
        const prism::fluid::SmokeVolumeField::Snapshot& field,
        prism::fluid::Vec3 position) {
    const float spacing[3] = {
        field.extentMeters[0]/float(field.resolutionX),
        field.extentMeters[1]/float(field.resolutionY),
        field.extentMeters[2]/float(field.resolutionZ)};
    const std::uint32_t dimensions[3] = {field.resolutionX,field.resolutionY,field.resolutionZ};
    std::uint32_t lower[3], upper[3];
    float fraction[3];
    for (std::size_t axis=0; axis<3; ++axis) {
        const float grid = std::clamp((position[axis]-field.originMeters[axis])/spacing[axis]-0.5f,
                                      0.0f,float(dimensions[axis]-1));
        lower[axis] = std::uint32_t(grid);
        upper[axis] = std::min(lower[axis]+1,dimensions[axis]-1);
        fraction[axis] = grid-float(lower[axis]);
    }
    prism::fluid::Vec3 weightedOffset{};
    float totalWeight = 0.0f;
    for (std::uint32_t iz=0; iz<2; ++iz)
        for (std::uint32_t iy=0; iy<2; ++iy)
            for (std::uint32_t ix=0; ix<2; ++ix) {
                const std::uint32_t x = ix ? upper[0] : lower[0];
                const std::uint32_t y = iy ? upper[1] : lower[1];
                const std::uint32_t z = iz ? upper[2] : lower[2];
                const float weight = field.densityKgPerM3[
                    (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x]*
                    (ix ? fraction[0] : 1.0f-fraction[0])*
                    (iy ? fraction[1] : 1.0f-fraction[1])*
                    (iz ? fraction[2] : 1.0f-fraction[2]);
                const std::size_t index = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                totalWeight += weight;
                weightedOffset[0] += weight*field.materialOffsetMeters[index][0];
                weightedOffset[1] += weight*field.materialOffsetMeters[index][1];
                weightedOffset[2] += weight*field.materialOffsetMeters[index][2];
            }
    prism::fluid::Vec3 rest{};
    for (std::size_t axis=0; axis<3; ++axis) {
        rest[axis] = field.originMeters[axis]+
            (float(lower[axis])+fraction[axis]+0.5f)*spacing[axis];
        if (totalWeight > 1e-6f) rest[axis] += weightedOffset[axis]/totalWeight;
    }
    return rest;
}

prism::fluid::Vec3 sampleVelocityAt(
        const prism::fluid::SmokeVolumeField::Snapshot& field,
        prism::fluid::Vec3 position) {
    const float spacing[3] = {
        field.extentMeters[0]/float(field.resolutionX),
        field.extentMeters[1]/float(field.resolutionY),
        field.extentMeters[2]/float(field.resolutionZ)};
    const std::uint32_t dimensions[3] = {field.resolutionX,field.resolutionY,field.resolutionZ};
    std::uint32_t lower[3], upper[3];
    float fraction[3];
    for (std::size_t axis=0; axis<3; ++axis) {
        const float grid = std::clamp((position[axis]-field.originMeters[axis])/spacing[axis]-0.5f,
                                      0.0f,float(dimensions[axis]-1));
        lower[axis] = std::uint32_t(grid);
        upper[axis] = std::min(lower[axis]+1,dimensions[axis]-1);
        fraction[axis] = grid-float(lower[axis]);
    }
    prism::fluid::Vec3 result{};
    for (std::uint32_t iz=0; iz<2; ++iz)
        for (std::uint32_t iy=0; iy<2; ++iy)
            for (std::uint32_t ix=0; ix<2; ++ix) {
                const std::uint32_t x = ix ? upper[0] : lower[0];
                const std::uint32_t y = iy ? upper[1] : lower[1];
                const std::uint32_t z = iz ? upper[2] : lower[2];
                const std::size_t index = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                const float weight = (ix ? fraction[0] : 1.0f-fraction[0])*
                    (iy ? fraction[1] : 1.0f-fraction[1])*
                    (iz ? fraction[2] : 1.0f-fraction[2]);
                for (std::size_t axis=0; axis<3; ++axis)
                    result[axis] += field.velocityMetersPerSecond[index][axis]*weight;
            }
    return result;
}

float sampleDensityAt(const prism::fluid::SmokeVolumeField::Snapshot& field,
                      prism::fluid::Vec3 position) {
    const float spacing[3] = {
        field.extentMeters[0]/float(field.resolutionX),
        field.extentMeters[1]/float(field.resolutionY),
        field.extentMeters[2]/float(field.resolutionZ)};
    const std::uint32_t dimensions[3] = {field.resolutionX,field.resolutionY,field.resolutionZ};
    std::uint32_t lower[3], upper[3];
    float fraction[3];
    for (std::size_t axis=0; axis<3; ++axis) {
        const float grid = std::clamp((position[axis]-field.originMeters[axis])/spacing[axis]-0.5f,
                                      0.0f,float(dimensions[axis]-1));
        lower[axis] = std::uint32_t(grid);
        upper[axis] = std::min(lower[axis]+1,dimensions[axis]-1);
        fraction[axis] = grid-float(lower[axis]);
    }
    float result = 0.0f;
    for (std::uint32_t iz=0; iz<2; ++iz)
        for (std::uint32_t iy=0; iy<2; ++iy)
            for (std::uint32_t ix=0; ix<2; ++ix) {
                const std::uint32_t x = ix ? upper[0] : lower[0];
                const std::uint32_t y = iy ? upper[1] : lower[1];
                const std::uint32_t z = iz ? upper[2] : lower[2];
                const std::size_t index = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                result += field.densityKgPerM3[index]*
                    (ix ? fraction[0] : 1.0f-fraction[0])*
                    (iy ? fraction[1] : 1.0f-fraction[1])*
                    (iz ? fraction[2] : 1.0f-fraction[2]);
            }
    return result;
}

// Check both legs of the roll in each azimuthal section. Bulk ascent and
// radial expansion alone would carry the two sample points together.
void requireCrownCirculation(const prism::fluid::SmokeVolumeField::Snapshot& field,
                             float crownRadius, float crownHeight, float expansionSpeed) {
    constexpr int sectors = 12;
    constexpr float crossSectionRadius = 0.46f;
    for (int sector=0; sector<sectors; ++sector) {
        const float angle = 2.0f*std::numbers::pi_v<float>*float(sector)/float(sectors);
        const float dx = std::cos(angle), dz = std::sin(angle);
        const prism::fluid::Vec3 top{0.02f+dx*crownRadius, crownHeight+crossSectionRadius,
                                      -0.03f+dz*crownRadius};
        const prism::fluid::Vec3 outer{top[0]+dx*crossSectionRadius, crownHeight,
                                        top[2]+dz*crossSectionRadius};
        const auto topVelocity = sampleVelocityAt(field,top);
        const auto outerVelocity = sampleVelocityAt(field,outer);
        const float outward = dx*topVelocity[0]+dz*topVelocity[2]-expansionSpeed;
        const float density = std::min(sampleDensityAt(field,top),sampleDensityAt(field,outer));
        if (density > 0.001f && outward > 0.05f && outerVelocity[1] < -0.02f) continue;
        std::fprintf(stderr,"crown t=%.3f azimuth=%d deg density=%.5f kg/m3 "
                     "outward above expansion=%.3f m/s outer vertical=%.3f m/s\n",
                     field.timeSeconds,360*sector/sectors,density,outward,outerVelocity[1]);
        require(false,"smoke moves outward across the top and downward on every outer flank");
    }
}

double radialRms(const prism::fluid::SmokeVolumeField::Snapshot& field, float y,
                 float bandHalfWidth = 0.18f, float threshold = 0.005f) {
    const float dx = field.extentMeters[0]/float(field.resolutionX);
    const float dy = field.extentMeters[1]/float(field.resolutionY);
    const float dz = field.extentMeters[2]/float(field.resolutionZ);
    double weightedRadius2=0.0, weight=0.0;
    for (std::uint32_t z=0; z<field.resolutionZ; ++z)
        for (std::uint32_t j=0; j<field.resolutionY; ++j) {
            const float cy=field.originMeters[1]+(float(j)+0.5f)*dy;
            if (std::abs(cy-y)>bandHalfWidth) continue;
            for (std::uint32_t x=0; x<field.resolutionX; ++x) {
                const std::size_t i=(std::size_t(z)*field.resolutionY+j)*field.resolutionX+x;
                const double d=field.densityKgPerM3[i];
                if (d<threshold) continue;
                const double px=field.originMeters[0]+(float(x)+0.5f)*dx-0.02;
                const double pz=field.originMeters[2]+(float(z)+0.5f)*dz+0.03;
                weightedRadius2+=(px*px+pz*pz)*d;
                weight+=d;
            }
        }
    return weight>0.0 ? std::sqrt(weightedRadius2/weight) : 0.0;
}

double highestDensityY(const prism::fluid::SmokeVolumeField::Snapshot& field, float threshold=0.005f) {
    const float dy=field.extentMeters[1]/float(field.resolutionY);
    for (std::uint32_t y=field.resolutionY; y-->0;)
        for (std::uint32_t z=0; z<field.resolutionZ; ++z)
            for (std::uint32_t x=0; x<field.resolutionX; ++x) {
                const std::size_t i=(std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                if (field.densityKgPerM3[i]>=threshold)
                    return field.originMeters[1]+(float(y)+0.5f)*dy;
            }
    return field.originMeters[1];
}

double zIntegratedOpacity(const prism::fluid::SmokeVolumeField::Snapshot& field,
                          std::uint32_t x, std::uint32_t y) {
    const double dz=double(field.extentMeters[2])/field.resolutionZ;
    double opticalDepth=0.0;
    for (std::uint32_t z=0; z<field.resolutionZ; ++z) {
        const std::size_t i=(std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
        opticalDepth += 22.0*dz*std::max(0.0,double(field.densityKgPerM3[i]));
    }
    return 1.0-std::exp(-opticalDepth);
}

double opacityRadiusAtHeight(const prism::fluid::SmokeVolumeField::Snapshot& field,
                             float worldY, float threshold=0.30f, float band=0.10f) {
    const float dx=field.extentMeters[0]/float(field.resolutionX);
    const float dy=field.extentMeters[1]/float(field.resolutionY);
    std::uint32_t minX=field.resolutionX,maxX=0;
    bool any=false;
    for (std::uint32_t y=0; y<field.resolutionY; ++y) {
        const float cy=field.originMeters[1]+(float(y)+0.5f)*dy;
        if (std::abs(cy-worldY)>band) continue;
        for (std::uint32_t x=0; x<field.resolutionX; ++x) {
            if (zIntegratedOpacity(field,x,y)<threshold) continue;
            minX=std::min(minX,x); maxX=std::max(maxX,x); any=true;
        }
    }
    return any ? 0.5*double(maxX-minX+1)*dx : 0.0;
}

double centerlineTopOpacityY(const prism::fluid::SmokeVolumeField::Snapshot& field,
                             float threshold=0.30f) {
    const float dx=field.extentMeters[0]/float(field.resolutionX);
    const float dy=field.extentMeters[1]/float(field.resolutionY);
    const std::uint32_t cx=std::uint32_t(std::clamp(
        std::floor((0.02f-field.originMeters[0])/dx),0.0f,float(field.resolutionX-1)));
    for (std::uint32_t y=field.resolutionY; y-->0;)
        if (zIntegratedOpacity(field,cx,y)>=threshold)
            return field.originMeters[1]+(float(y)+0.5f)*dy;
    return field.originMeters[1];
}

double connectedCenterlineHeight(const prism::fluid::SmokeVolumeField::Snapshot& field,
                                float baseY=0.08f, float threshold=0.30f) {
    const float dx=field.extentMeters[0]/float(field.resolutionX);
    const float dy=field.extentMeters[1]/float(field.resolutionY);
    const std::uint32_t cx=std::uint32_t(std::clamp(
        std::floor((0.02f-field.originMeters[0])/dx),0.0f,float(field.resolutionX-1)));
    const std::uint32_t first=std::uint32_t(std::clamp(
        std::ceil((baseY-field.originMeters[1])/dy),0.0f,float(field.resolutionY-1)));
    double last=baseY;
    for (std::uint32_t y=first; y<field.resolutionY; ++y) {
        if (zIntegratedOpacity(field,cx,y)<threshold) break;
        last=field.originMeters[1]+(float(y)+0.5f)*dy;
    }
    return last;
}

void printShape(const char* label, const prism::fluid::SmokeVolumeField::Snapshot& field) {
    std::fprintf(stderr,"%s t=%.2f centroidY=%.2f topY=%.2f mass=%.1f",label,field.timeSeconds,
                 weightedHeight(field),highestDensityY(field),densitySum(field));
    for (float y : {0.6f,1.0f,1.5f,2.0f,2.5f,3.0f,3.5f,4.0f,5.0f})
        std::fprintf(stderr," r%.1f=%.2f",y,radialRms(field,y));
    std::fputc('\n',stderr);
}

void printOpticalShape(const char* label, const prism::fluid::SmokeVolumeField::Snapshot& field,
                       float expectedCrownY) {
    std::fprintf(stderr,"optical %s t=%.2f crownR=%.2f stemR@0.5=%.2f connectedTop=%.2f axisTop=%.2f\n",
        label,field.timeSeconds,opacityRadiusAtHeight(field,expectedCrownY),
        opacityRadiusAtHeight(field,0.5f),connectedCenterlineHeight(field),centerlineTopOpacityY(field));
}

void requireFiniteNonnegative(const prism::fluid::SmokeVolumeField::Snapshot& field) {
    for (std::size_t i=0; i<field.densityKgPerM3.size(); ++i) {
        require(std::isfinite(field.densityKgPerM3[i]) && field.densityKgPerM3[i] >= 0.0f,
                "density stays finite and nonnegative");
        require(std::isfinite(field.temperatureKelvin[i]) && field.temperatureKelvin[i] >= 293.15f,
                "temperature stays finite and above ambient");
        for (float component : field.velocityMetersPerSecond[i])
            require(std::isfinite(component), "velocity stays finite");
        for (float component : field.materialOffsetMeters[i])
            require(std::isfinite(component), "transported detail coordinates stay finite");
    }
}
}

int main() {
    using namespace prism::fluid;
    SmokeVolumeField::Config config;
    config.originMeters = {-2.8f,-0.4f,-2.8f};
    config.extentMeters = {5.6f,8.5f,5.6f};
    config.resolutionX = 56;
    config.resolutionY = 85;
    config.resolutionZ = 56;
    config.seed = 19;

    SmokeVolumeField a, b;
    std::string error;
    require(a.Initialize(config,error), "valid isotropic field initializes");
    require(b.Initialize(config,error), "identical field initializes");
    const auto initial = a.snapshot();
    require(initial.densityKgPerM3.size()==std::size_t(56)*85*56,
            "dense density grid allocated at expected resolution");
    require(initial.temperatureKelvin.size()==initial.densityKgPerM3.size() &&
            initial.velocityMetersPerSecond.size()==initial.densityKgPerM3.size() &&
            initial.materialOffsetMeters.size()==initial.densityKgPerM3.size(),
            "temperature, velocity, and detail coordinates align with density cells");
    require(a.generation()==1 && initial.timeSeconds==0.0,
            "finite blast is seeded once at frame zero");
    require(config.highFidelity,
            "native smoke configuration defaults to high-fidelity transport");
    SmokeVolumeField::Config standardConfig = config;
    standardConfig.highFidelity = false;
    SmokeVolumeField standard;
    require(standard.Initialize(standardConfig,error),
            "legacy standard smoke configuration initializes");
    const std::size_t clearCorner = 0;
    require(std::abs(standard.snapshot().velocityMetersPerSecond[clearCorner][1]-0.30f)<1e-5f,
            "standard mode preserves the historical clear-air updraft");
    require(initial.velocityMetersPerSecond[clearCorner][1]<0.01f,
            "high-fidelity ignition keeps its updraft compact without a source halo");
    const std::size_t center = (std::size_t(28)*85+9)*56+28;
    require(initial.densityKgPerM3[center]>0.0f,
            "the field contains a volumetric center");
    requireFiniteNonnegative(initial);
    for (const auto& offset : initial.materialOffsetMeters)
        require(offset==Vec3{0.0f,0.0f,0.0f},
                "initial material detail coordinates match the seeded world grid");
    float ignitionMinimumTemperature = std::numeric_limits<float>::max();
    float ignitionMaximumTemperature = 293.15f;
    for (std::size_t i=0; i<initial.densityKgPerM3.size(); ++i) {
        if (initial.densityKgPerM3[i]>0.012f) {
            require(initial.temperatureKelvin[i]>=293.15f+840.0f,
                    "the tapered visible ignition stays hot through its edge");
            ignitionMinimumTemperature = std::min(ignitionMinimumTemperature,initial.temperatureKelvin[i]);
            ignitionMaximumTemperature = std::max(ignitionMaximumTemperature,initial.temperatureKelvin[i]);
        }
    }
    require(ignitionMaximumTemperature-ignitionMinimumTemperature>300.0f,
            "the ignition core stays hotter than the orange tapered edge");
    const double initialDensity = densitySum(initial);
    const auto initialActiveCells = activeCells(initial);
    const double initialHeight = weightedHeight(initial);
    SmokeVolumeField referenceField;
    require(referenceField.Initialize(config,error), "source-free material reference field initializes");
    const auto beforeTransport = referenceField.snapshot();
    require(referenceField.Advance(1.0/30.0,error), "source-free initial field step succeeds");
    const auto afterTransport = referenceField.snapshot();
    bool checkedSourceFreeRest = false;
    const float spacingX = config.extentMeters[0]/float(config.resolutionX);
    const float spacingY = config.extentMeters[1]/float(config.resolutionY);
    const float spacingZ = config.extentMeters[2]/float(config.resolutionZ);
    for (std::uint32_t z=0; z<config.resolutionZ && !checkedSourceFreeRest; ++z)
        for (std::uint32_t y=0; y<config.resolutionY && !checkedSourceFreeRest; ++y) {
            const float worldY = config.originMeters[1]+(float(y)+0.5f)*spacingY;
            if (worldY < 0.42f || worldY > 1.10f) continue;
            for (std::uint32_t x=0; x<config.resolutionX; ++x) {
                const std::size_t index = (std::size_t(z)*config.resolutionY+y)*config.resolutionX+x;
                if (afterTransport.densityKgPerM3[index] < 0.01f) continue;
                const Vec3 currentPosition{
                    config.originMeters[0]+(float(x)+0.5f)*spacingX,
                    worldY,
                    config.originMeters[2]+(float(z)+0.5f)*spacingZ};
                const auto& velocity = beforeTransport.velocityMetersPerSecond[index];
                const Vec3 backtrace{
                    currentPosition[0]-velocity[0]/30.0f,
                    currentPosition[1]-velocity[1]/30.0f,
                    currentPosition[2]-velocity[2]/30.0f};
                const auto referenceRest = referenceRestAt(beforeTransport,backtrace);
                for (std::size_t axis=0; axis<3; ++axis)
                    require(std::abs(currentPosition[axis]+afterTransport.materialOffsetMeters[index][axis]-
                                     referenceRest[axis])<2e-5f,
                            "source-free material coordinate matches the density-weighted trilinear backtrace");
                checkedSourceFreeRest = true;
                break;
            }
        }
    require(checkedSourceFreeRest,
            "a nonempty source-free region is available for the material backtrace check");
    printShape("initial",initial);
    printOpticalShape("initial",initial,0.45f);
    require(radialRms(initial,1.75f)==0.0 && radialRms(initial,0.6f)<0.5,
            "the initial density is a compact hot kernel without a prebuilt crown");
    require(localDensityPeaks(initial)>=3,
            "finite explosion starts with several spatially separated hot lobes");
    require(connectedDensityComponents(initial,0.05f)==1,
            "hot lobes sit on one connected volumetric smoke core");

    require(!a.Advance(0.251,error), "unstable long frame is rejected");
    require(a.generation()==1 && a.snapshot().timeSeconds==0.0,
            "invalid time input leaves published field unchanged");
    for (int frame=0; frame<36; ++frame) {
        require(a.Advance(1.0/60.0,error), "fixed 60 Hz host step succeeds");
        require(b.Advance(1.0/60.0,error), "deterministic paired host step succeeds");
    }
    const auto forming = a.snapshot();
    require(std::any_of(forming.materialOffsetMeters.begin(),forming.materialOffsetMeters.end(),
                [](const Vec3& offset) {
                    return std::abs(offset[0])+std::abs(offset[1])+std::abs(offset[2])>1e-4f;
                }),
            "detail coordinates follow smoke transported by the evolving velocity field");
    printShape("forming",forming);
    printOpticalShape("0.6s",forming,1.04f);
    require(radialRms(forming,1.0f)<0.40 &&
            radialRms(forming,1.0f)>radialRms(initial,0.6f)*1.10 &&
            highestDensityY(forming)>highestDensityY(initial)+0.20 &&
            opacityRadiusAtHeight(forming,1.04f)<0.75,
            "the first six tenths lift a compact hot bulb before the crown opens");
    for (int frame=0; frame<24; ++frame) {
        require(a.Advance(1.0/60.0,error), "one-second smoke host step succeeds");
        require(b.Advance(1.0/60.0,error), "one-second deterministic paired host step succeeds");
    }
    const auto oneSecond = a.snapshot();
    printShape("1.0",oneSecond);
    printOpticalShape("1s",oneSecond,1.44f);
    for (int frame=0; frame<30; ++frame) {
        require(a.Advance(1.0/60.0,error), "one-and-a-half-second smoke host step succeeds");
        require(b.Advance(1.0/60.0,error), "one-and-a-half-second deterministic paired host step succeeds");
    }
    const auto earlyPlume = a.snapshot();
    require(a.generation()==46 && b.generation()==46,
            "one-and-a-half seconds advance at the internal 30 Hz field cadence");
    require(std::abs(earlyPlume.timeSeconds-1.5)<1e-9,
            "early plume simulation time matches the source host time");
    printShape("early",earlyPlume);
    printOpticalShape("1.5s",earlyPlume,1.94f);
    require(radialRms(earlyPlume,1.3f)>0.50 &&
            highestDensityY(earlyPlume)>highestDensityY(forming)+0.10 && highestDensityY(earlyPlume)<3.6,
            "the first crown has grown broad without forming an over-height spike");
    require(opacityRadiusAtHeight(earlyPlume,1.94f)>0.90 && opacityRadiusAtHeight(earlyPlume,1.94f)<2.10 &&
            opacityRadiusAtHeight(earlyPlume,0.5f)>=0.22 &&
            opacityRadiusAtHeight(earlyPlume,1.94f)>=1.45*opacityRadiusAtHeight(earlyPlume,0.5f) &&
            connectedCenterlineHeight(earlyPlume)>=1.35,
            "at 1.5 seconds the optical crown is wide over a thick, connected stem");
    require(densitySum(earlyPlume)>initialDensity*0.4,
            "a connected smoke body retains density through its initial rise");
    require(weightedHeight(earlyPlume)>initialHeight+0.5 &&
            weightedHeight(earlyPlume)<initialHeight+2.5,
            "the hot volume rises gradually while leaving a trailing column");
    require(activeCells(earlyPlume)>initialActiveCells,
            "the initial smoke body grows beyond its seeded core");
    const auto headHeightAt = [](float time) { return 0.52f+0.90f*time+0.03f*time*time; };
    const auto headRadiusAt = [](float time) {
        const float t = std::clamp((time-0.72f)/0.93f,0.0f,1.0f);
        return 0.08f+0.72f*t*t*(3.0f-2.0f*t)+0.18f*std::max(0.0f,time-1.65f);
    };
    const auto checkCrown = [&](const SmokeVolumeField::Snapshot& field) {
        const float time = float(field.timeSeconds);
        constexpr float fieldStep = 1.0f/30.0f;
        const float expansion = (headRadiusAt(time+fieldStep)-headRadiusAt(time-fieldStep))/(2.0f*fieldStep);
        requireCrownCirculation(field,headRadiusAt(time),headHeightAt(time),expansion);
    };
    checkCrown(earlyPlume);
    Vec3 tracer{0.02f+headRadiusAt(1.5f),headHeightAt(1.5f)+0.22f,-0.03f};
    float tracerTime = 1.5f;
    float previousAngle = 1.5707963f;
    float accumulatedTurn = 0.0f;
    float maximumOuterU = 0.0f;
    float minimumLowerV = 0.0f;
    float minimumReturnU = 0.0f;
    float minimumTracerDensity = sampleDensityAt(earlyPlume,tracer);
    const auto advanceTracedFrame = [&] {
        const auto velocity = sampleVelocityAt(a.snapshot(),tracer);
        for (std::size_t axis=0; axis<3; ++axis) tracer[axis] += velocity[axis]/60.0f;
        tracerTime += 1.0f/60.0f;
        const auto previousGeneration = a.generation();
        require(a.Advance(1.0/60.0,error), "flow-guided smoke step succeeds");
        require(b.Advance(1.0/60.0,error), "paired flow-guided smoke step succeeds");
        const auto& field = a.snapshot();
        if (a.generation()!=previousGeneration) checkCrown(field);
        const float radial = std::sqrt((tracer[0]-0.02f)*(tracer[0]-0.02f)+
                                       (tracer[2]+0.03f)*(tracer[2]+0.03f));
        const float u = (radial-headRadiusAt(tracerTime))/0.47f;
        const float v = (tracer[1]-headHeightAt(tracerTime))/0.58f;
        const float angle = std::atan2(v,u);
        float delta = angle-previousAngle;
        while (delta>3.14159265f) delta-=6.2831853f;
        while (delta<-3.14159265f) delta+=6.2831853f;
        accumulatedTurn += delta;
        previousAngle = angle;
        maximumOuterU = std::max(maximumOuterU,u);
        minimumLowerV = std::min(minimumLowerV,v);
        if (v < -0.20f) minimumReturnU = std::min(minimumReturnU,u);
        minimumTracerDensity = std::min(minimumTracerDensity,sampleDensityAt(field,tracer));
    };
    for (int frame=0; frame<30; ++frame) {
        advanceTracedFrame();
    }
    const auto midpoint = a.snapshot();
    require(midpoint.opticalDensity().size()==midpoint.densityKgPerM3.size(),
            "rendered folds cover the native volume grid");
    double renderedSum=0.0, redistributed=0.0;
    for (std::size_t i=0; i<midpoint.densityKgPerM3.size(); ++i) {
        const float rendered=midpoint.opticalDensity()[i];
        require(std::isfinite(rendered) && rendered>=0.f,"optical density stays finite and nonnegative");
        renderedSum+=rendered;
        redistributed+=std::abs(rendered-midpoint.densityKgPerM3[i]);
    }
    const double transportedSum=densitySum(midpoint);
    require(std::abs(renderedSum-transportedSum)<1e-5*transportedSum &&
            redistributed>0.001*transportedSum,
            "resolved folds redistribute a measurable amount of smoke and conserve its mass");
    printShape("mid",midpoint);
    printOpticalShape("2s",midpoint,2.43f);
    require(a.generation()==61 && b.generation()==61,
            "two seconds advance at the internal 30 Hz field cadence");
    require(std::abs(midpoint.timeSeconds-2.0)<1e-9,
            "volume simulation time matches the source host time");
    require(weightedHeight(midpoint)>initialHeight+0.18,
            "heated smoke rises under buoyancy");
    require(opacityRadiusAtHeight(midpoint,2.43f)>opacityRadiusAtHeight(earlyPlume,1.94f) &&
            highestDensityY(midpoint)>highestDensityY(earlyPlume)+0.10 && highestDensityY(midpoint)<3.8,
            "the two-second crown continues widening while its apex stays rounded");
    require(opacityRadiusAtHeight(midpoint,2.43f)>1.0 && opacityRadiusAtHeight(midpoint,2.43f)<2.00 &&
            opacityRadiusAtHeight(midpoint,0.5f)>=0.22 &&
            opacityRadiusAtHeight(midpoint,2.43f)>=1.8*opacityRadiusAtHeight(midpoint,0.5f) &&
            connectedCenterlineHeight(midpoint)>=1.85,
            "at two seconds the broad crown remains optically connected to a visible stem");
    std::fprintf(stderr,"smoke metrics t=0 active=%zu y=%.2f; t=2 active=%zu y=%.2f\n",
                 initialActiveCells,initialHeight,activeCells(midpoint),weightedHeight(midpoint));
    require(activeCells(midpoint)>initialActiveCells,
            "advected density expands beyond its finite initial blast radius");
    for (int frame=0; frame<30; ++frame) {
        advanceTracedFrame();
    }
    const auto twoAndHalf = a.snapshot();
    printShape("2.5",twoAndHalf);
    printOpticalShape("2.5s",twoAndHalf,2.93f);
    require(opacityRadiusAtHeight(twoAndHalf,2.93f)>=1.05 && opacityRadiusAtHeight(twoAndHalf,2.93f)<=2.05 &&
            opacityRadiusAtHeight(twoAndHalf,0.5f)>=0.22 &&
            opacityRadiusAtHeight(twoAndHalf,2.93f)>=1.8*opacityRadiusAtHeight(twoAndHalf,0.5f) &&
            connectedCenterlineHeight(twoAndHalf)>=2.30,
            "at two-and-a-half seconds the broad crown rides above the continuous stem");
    for (int frame=0; frame<30; ++frame) {
        advanceTracedFrame();
    }
    const auto latePlume = a.snapshot();
    printShape("late",latePlume);
    printOpticalShape("3s",latePlume,3.42f);
    require(std::abs(latePlume.timeSeconds-3.0)<1e-9 &&
            opacityRadiusAtHeight(latePlume,3.42f)>1.0 &&
            highestDensityY(latePlume)>highestDensityY(midpoint)+0.10 && highestDensityY(latePlume)<4.8,
            "the three-second cap keeps expanding horizontally without a needle-like top");
    require(opacityRadiusAtHeight(latePlume,0.5f)>=0.22 &&
            opacityRadiusAtHeight(latePlume,3.42f)>=1.8*opacityRadiusAtHeight(latePlume,0.5f) &&
            connectedCenterlineHeight(latePlume)>=2.70,
            "the three-second optical plume has a long, unbroken central column");
    for (int frame=0; frame<60; ++frame) {
        advanceTracedFrame();
    }
    const auto final = a.snapshot();
    std::fprintf(stderr,"passive roll t=%.2f turn=%.0fdeg outerU=%.2f lowerV=%.2f returnU=%.2f minDensity=%.3f\n",
        tracerTime,accumulatedTurn*57.29578f,maximumOuterU,minimumLowerV,minimumReturnU,minimumTracerDensity);
    require(accumulatedTurn < -2.0944f && maximumOuterU>0.25f && minimumLowerV<-0.25f &&
            minimumReturnU<maximumOuterU-0.20f && minimumTracerDensity>0.001f,
            "a smoke parcel completes an outward, descending, inward rolling arc in the simulated density");
    printShape("final",final);
    require(a.generation()==121 && b.generation()==121,
            "four seconds advance at the exact internal 30 Hz cadence");
    require(std::abs(final.timeSeconds-4.0)<1e-9,
            "four-second volume time has no skipped field step");
    require(densitySum(final)>initialDensity*0.04,
            "the advected plume remains visible while it disperses");
    std::fprintf(stderr,"smoke metrics t=4 active=%zu y=%.2f highestRow=%u/%u\n",
                 activeCells(final),weightedHeight(final),highestActiveRow(final),final.resolutionY);
    std::fprintf(stderr,"smoke horizontal margin=%u/%u threshold=0.005\n",
                 horizontalActiveMargin(final,0.005f),final.resolutionX);
    require(highestActiveRow(final)+10<final.resolutionY,
            "the density plume fades smoothly before the top of its volume bounds");
    require(horizontalActiveMargin(final,0.005f)>=5,
            "the late plume has horizontal room to taper before the volume bounds");
    requireFiniteNonnegative(final);
    require(a.snapshot().opticalDensity()==b.snapshot().opticalDensity() &&
            a.snapshot().densityKgPerM3==b.snapshot().densityKgPerM3 &&
            a.snapshot().temperatureKelvin==b.snapshot().temperatureKelvin &&
            a.snapshot().velocityMetersPerSecond==b.snapshot().velocityMetersPerSecond &&
            a.snapshot().materialOffsetMeters==b.snapshot().materialOffsetMeters,
            "same seed and fixed cadence produce identical field snapshots");

    SmokeVolumeField::Config anisotropic = config;
    anisotropic.extentMeters[1] = 1.7f;
    SmokeVolumeField rejected;
    require(!rejected.Initialize(anisotropic,error) && !rejected.initialized(),
            "anisotropic cells are rejected instead of silently misinterpreted");

    const auto configureStyle = [&](SmokeVolumeField::Style style, bool highFidelity) {
        SmokeVolumeField::Config styledConfig = config;
        styledConfig.style = style;
        styledConfig.highFidelity = highFidelity;
        return styledConfig;
    };
    const auto advanceTo = [&](SmokeVolumeField& field, float seconds) {
        const int frames = int(std::round(seconds * 30.0f));
        for (int frame = 0; frame < frames; ++frame)
            require(field.Advance(1.0 / 30.0, error), "styled smoke fixed step succeeds");
    };
    const auto angularTrailSectors = [](const SmokeVolumeField::Snapshot& field) {
        std::array<std::size_t,8> sectors{};
        const float dx = field.extentMeters[0] / float(field.resolutionX);
        const float dy = field.extentMeters[1] / float(field.resolutionY);
        const float dz = field.extentMeters[2] / float(field.resolutionZ);
        for (std::uint32_t z = 0; z < field.resolutionZ; ++z)
            for (std::uint32_t y = 0; y < field.resolutionY; ++y)
                for (std::uint32_t x = 0; x < field.resolutionX; ++x) {
                    const std::size_t index = (std::size_t(z)*field.resolutionY+y)*field.resolutionX+x;
                    if (field.densityKgPerM3[index] < 0.035f) continue;
                    const float worldX = field.originMeters[0] + (float(x)+0.5f)*dx - 0.02f;
                    const float worldY = field.originMeters[1] + (float(y)+0.5f)*dy;
                    const float worldZ = field.originMeters[2] + (float(z)+0.5f)*dz + 0.03f;
                    if (std::hypot(worldX,worldZ) < 0.55f || worldY < -0.05f || worldY > 2.0f) continue;
                    float angle = std::atan2(worldZ,worldX);
                    if (angle < 0.0f) angle += 2.0f*std::numbers::pi_v<float>;
                    const std::size_t sector = std::min<std::size_t>(7,
                        std::size_t(angle*(8.0f/(2.0f*std::numbers::pi_v<float>))));
                    ++sectors[sector];
                }
        return std::count_if(sectors.begin(),sectors.end(),[](std::size_t count) {
            return count > 8;
        });
    };
    SmokeVolumeField trailBurst, trailBurstRepeat;
    const auto trailConfig = configureStyle(SmokeVolumeField::Style::TrailBurst,true);
    require(trailBurst.Initialize(trailConfig,error) && trailBurstRepeat.Initialize(trailConfig,error),
            "high-fidelity multi-direction trail smoke initializes deterministically");
    advanceTo(trailBurst,0.90f);
    advanceTo(trailBurstRepeat,0.90f);
    const auto trailsBeforeBloom = trailBurst.snapshot();
    require(angularTrailSectors(trailsBeforeBloom) >= 6,
            "the first phase leaves smoke in at least six distinct directions");
    double earlyCoreDensity = 0.0;
    const float trailDx = trailConfig.extentMeters[0] / float(trailConfig.resolutionX);
    const float trailDy = trailConfig.extentMeters[1] / float(trailConfig.resolutionY);
    const float trailDz = trailConfig.extentMeters[2] / float(trailConfig.resolutionZ);
    for (std::uint32_t z = 0; z < trailConfig.resolutionZ; ++z)
        for (std::uint32_t y = 0; y < trailConfig.resolutionY; ++y)
            for (std::uint32_t x = 0; x < trailConfig.resolutionX; ++x) {
                const float worldX = trailConfig.originMeters[0] + (float(x)+0.5f)*trailDx - 0.02f;
                const float worldY = trailConfig.originMeters[1] + (float(y)+0.5f)*trailDy - 0.52f;
                const float worldZ = trailConfig.originMeters[2] + (float(z)+0.5f)*trailDz + 0.03f;
                if (worldX*worldX+worldY*worldY+worldZ*worldZ > 0.31f*0.31f) continue;
                earlyCoreDensity += trailsBeforeBloom.densityKgPerM3[
                    (std::size_t(z)*trailConfig.resolutionY+y)*trailConfig.resolutionX+x];
            }
    advanceTo(trailBurst,1.55f);
    const auto trailsAfterBloom = trailBurst.snapshot();
    double lateCoreDensity = 0.0;
    for (std::uint32_t z = 0; z < trailConfig.resolutionZ; ++z)
        for (std::uint32_t y = 0; y < trailConfig.resolutionY; ++y)
            for (std::uint32_t x = 0; x < trailConfig.resolutionX; ++x) {
                const float worldX = trailConfig.originMeters[0] + (float(x)+0.5f)*trailDx - 0.02f;
                const float worldY = trailConfig.originMeters[1] + (float(y)+0.5f)*trailDy - 0.52f;
                const float worldZ = trailConfig.originMeters[2] + (float(z)+0.5f)*trailDz + 0.03f;
                if (worldX*worldX+worldY*worldY+worldZ*worldZ > 0.31f*0.31f) continue;
                lateCoreDensity += trailsAfterBloom.densityKgPerM3[
                    (std::size_t(z)*trailConfig.resolutionY+y)*trailConfig.resolutionX+x];
            }
    std::fprintf(stderr,"trail burst sectors=%zu earlyCore=%.4f lateCore=%.4f peaks=%zu\n",
        angularTrailSectors(trailsBeforeBloom),earlyCoreDensity,lateCoreDensity,
        localDensityPeaks(trailsAfterBloom));
    require(lateCoreDensity > earlyCoreDensity * 1.35,
            "the compact trails precede a denser expanding center bloom");
    require(trailBurstRepeat.snapshot().densityKgPerM3 == trailsBeforeBloom.densityKgPerM3 &&
            trailBurstRepeat.snapshot().velocityMetersPerSecond == trailsBeforeBloom.velocityMetersPerSecond &&
            trailBurstRepeat.snapshot().temperatureKelvin == trailsBeforeBloom.temperatureKelvin,
            "identical trail-burst seeds and fixed ticks produce identical fields");

    SmokeVolumeField cluster, clusterRepeat;
    const auto clusterConfig = configureStyle(SmokeVolumeField::Style::ClusterBloom,true);
    require(cluster.Initialize(clusterConfig,error) && clusterRepeat.Initialize(clusterConfig,error),
            "staggered cluster-bloom smoke initializes");
    advanceTo(cluster,1.55f);
    advanceTo(clusterRepeat,1.55f);
    const auto clusters = cluster.snapshot();
    const std::size_t clusterPeaks = localDensityPeaks(clusters);
    std::fprintf(stderr,"cluster bloom peaks=%zu trail sectors=%zu\n",clusterPeaks,
                 angularTrailSectors(clusters));
    require(clusterPeaks >= 3,
            "staggered bloom maintains several distinct density lobes");
    require(clusterRepeat.snapshot().densityKgPerM3 == clusters.densityKgPerM3 &&
            clusterRepeat.snapshot().temperatureKelvin == clusters.temperatureKelvin &&
            clusterRepeat.snapshot().velocityMetersPerSecond == clusters.velocityMetersPerSecond,
            "cluster-bloom transport remains deterministic across fixed ticks");
    require(clusters.densityKgPerM3 != trailsAfterBloom.densityKgPerM3,
            "the cluster bloom has a distinct advected volume from the trail burst");
    for (SmokeVolumeField::Style style : {SmokeVolumeField::Style::TrailBurst,
                                          SmokeVolumeField::Style::ClusterBloom}) {
        SmokeVolumeField::Config standardStyleConfig = configureStyle(style,false);
        standardStyleConfig.extentMeters = {5.4f,8.4f,5.4f};
        standardStyleConfig.resolutionX = standardStyleConfig.resolutionZ = 45;
        standardStyleConfig.resolutionY = 70;
        SmokeVolumeField standardStyle;
        require(standardStyle.Initialize(standardStyleConfig,error),
                "the new smoke style initializes on the standard 45 by 70 by 45 grid");
        advanceTo(standardStyle,1.55f);
        require(activeCells(standardStyle.snapshot())>0,
                "the standard-tier emitter keeps advecting visible smoke");
        if (style == SmokeVolumeField::Style::ClusterBloom)
            require(localDensityPeaks(standardStyle.snapshot())>=2,
                    "the standard-tier cluster retains a multi-puff silhouette");

        SmokeVolumeField::Config compactDesktopConfig = configureStyle(style,true);
        compactDesktopConfig.originMeters = {-2.7f,-0.45f,-2.7f};
        compactDesktopConfig.extentMeters = {5.4f,6.3f,5.4f};
        compactDesktopConfig.resolutionX = compactDesktopConfig.resolutionZ = 60;
        compactDesktopConfig.resolutionY = 70;
        SmokeVolumeField compactDesktop;
        require(compactDesktop.Initialize(compactDesktopConfig,error),
                "the compact high-detail desktop smoke bounds initialize");
        advanceTo(compactDesktop,4.0f);
        const auto desktopTail = compactDesktop.snapshot();
        const float tailTop = desktopTail.originMeters[1]+
            (float(highestActiveRow(desktopTail))+0.5f)*
            (desktopTail.extentMeters[1]/float(desktopTail.resolutionY));
        require(tailTop < 5.85f,
                "the four-second compact desktop plume remains below its volume ceiling");
    }
    SmokeVolumeField::Config invalidStyle = config;
    invalidStyle.style = static_cast<SmokeVolumeField::Style>(255);
    SmokeVolumeField invalidStyleField;
    require(!invalidStyleField.Initialize(invalidStyle,error) && !invalidStyleField.initialized(),
            "unsupported smoke style values are rejected");

    SmokeVolumeField::Config productionConfig;
    require(productionConfig.resolutionX==108 && productionConfig.resolutionY==168 &&
            productionConfig.resolutionZ==108,
            "the explosion preset defaults to the higher-resolution isotropic grid");
    SmokeVolumeField production;
    require(production.Initialize(productionConfig,error),"production-resolution smoke initializes");
    require(production.Advance(1.0/30.0,error),"production-resolution CPU smoke step succeeds");
    require(production.snapshot().densityKgPerM3.size()==std::size_t(108)*168*108 &&
            production.generation()==2,
            "production-resolution density and fixed clock advance together");
    std::puts("SmokeVolumeField checks passed");
    return 0;
}
