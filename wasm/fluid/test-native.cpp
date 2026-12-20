#include "Fluid/LiquidSurfaceMesh.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <initializer_list>

extern "C" {
int fluid_reset(int kind);
int fluid_step();
int fluid_push();
double fluid_time();
const float* fluid_stats();
float fluid_floor_clearance();
const prism::fluid::LiquidSurfaceVertex* fluid_vertices();
unsigned fluid_vertex_count();
unsigned fluid_index_count();
unsigned fluid_nx();
}
// Sample the actual water mesh in an annulus beyond the ball at matching times.
std::array<float,256> surfaceHeights() {
    std::array<float,256> bins;
    bins.fill(-1.f);
    for (unsigned i=0; i<fluid_vertex_count(); ++i) {
        const auto& v=fluid_vertices()[i];
        const auto& p=v.positionMeters;
        const float radius=std::hypot(p[0],p[2]);
        if (radius<0.18f || radius>0.53f || v.normal[1]<0.3f) continue;
        const int x=int((p[0]+0.64f)/0.08f), z=int((p[2]+0.64f)/0.08f);
        bins[x+16*z]=std::max(bins[x+16*z],p[1]);
    }
    return bins;
}

int main() {
    // Launch and switch the same singleton used by the WASM worker. A reset
    // releases the old renderer's data and restores the initial state and clock.
    for (int example : {0, 1, 2, 3, 4, 5, 6, 7, 0}) {
        assert(fluid_reset(example));
        assert(fluid_time() == 0.0);
        const bool volumetric = example == 1 || example == 6 || example == 7;
        assert((fluid_index_count() > 0) == !volumetric);
        assert((fluid_nx() > 0) == volumetric);
        assert(fluid_step());
        assert(std::abs(fluid_time() - 1.0/30.0) < 1.e-9);
    }
    assert(fluid_reset(2));
    bool interaction = false;
    for (int i=0; i<40; ++i) {
        assert(fluid_step());
        const float* stats = fluid_stats();
        assert(std::isfinite(stats[1]));
        assert(std::abs(stats[4]+stats[5]) < 1.e-3f);
        interaction |= std::abs(stats[4]) > 0.05f;
    }
    assert(interaction);
    for (int i=0;i<8;++i) assert(fluid_step());
    const auto undisturbed = surfaceHeights();
    assert(fluid_reset(2));
    for (int i=0;i<40;++i) assert(fluid_step());
    assert(fluid_push());
    for (int i=0;i<8;++i) assert(fluid_step());
    const auto disturbed = surfaceHeights();
    float maximumChange=0.0f;
    for (unsigned i=0;i<disturbed.size();++i) {
        if (disturbed[i]>=0.0f && undisturbed[i]>=0.0f)
            maximumChange=std::max(maximumChange,std::abs(disturbed[i]-undisturbed[i]));
    }
    assert(maximumChange>0.002f);
    for (int i=48;i<150;++i) {
        assert(fluid_step());
        if (i>=135) assert(fluid_floor_clearance()>0.005f);
    }
    const float* floating=fluid_stats();
    assert(std::abs(fluid_time()-5.0)<1e-8);
    assert(floating[1]>floating[3]+0.022f && floating[1]-floating[3]<floating[6]);
}
