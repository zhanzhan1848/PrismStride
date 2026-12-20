#include "Fluid/OceanSurface.h"
#include <cmath>
#include <numbers>
using namespace prism::fluid;
int main() {
    OceanWave w{4.f, .25f, 1.f, 0.f, .5f, 0.f};
    OceanSample s{};
    if (!SampleOcean({&w,1}, 2, 0, 0, 1, 0, 0, s) || std::abs(s.position[1]-.25f)>1e-5f ||
        s.normal[1]<.99999f) return 1;
    if (!SampleOcean({&w,1},2,.25f,0,0,0,.5,s)) return 2;
    const double k=std::numbers::pi/2;
    const double omega=std::sqrt(9.81*k*std::tanh(2*k))+.25*k;
    if (std::abs(s.position[1]-.25*std::sin(-omega*.5))>1e-5 ||
        std::abs(std::hypot(s.normal[0],s.normal[1],s.normal[2])-1)>1e-5) return 3;
    OceanFlowMap map{-1, 1, -1, 1, {{{0,0}, {.2f,0}, {.3f,0}, {.5f,0}}}};
    OceanSample left, right, front, back;
    constexpr float h=.001f;
    auto mapped = [&](float x, float z, OceanSample& result) {
        return SampleOcean({&w,1},2,0,0,x,z,.5,result,&map);
    };
    if (!mapped(0,0,s) || std::abs(s.position[1]-.25*std::sin(-omega*.5))>1e-5 ||
        !mapped(-h,0,left) || !mapped(h,0,right) || !mapped(0,-h,front) || !mapped(0,h,back)) return 4;
    // Both numerical tangents must be perpendicular to the analytic normal
    // even where current gradients change the local phase in both directions.
    double tangentX=0, tangentZ=0;
    for (int i=0; i<3; ++i) {
        tangentX += s.normal[i]*(right.position[i]-left.position[i])/(2*h);
        tangentZ += s.normal[i]*(back.position[i]-front.position[i])/(2*h);
    }
    if (std::abs(tangentX)>1e-4 || std::abs(tangentZ)>1e-4) return 5;
    map.maxX=map.minX;
    if (mapped(0,0,s)) return 6;
    const auto previous=s.position;
    w.steepness=5;
    return SampleOcean({&w,1},2,0,0,0,0,0,s) || previous!=s.position;
}
