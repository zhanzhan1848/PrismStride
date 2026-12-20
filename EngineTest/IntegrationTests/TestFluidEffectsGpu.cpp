#include "FluidTestDevices.h"
#include "Engine/Fluid/FluidSession.h"
#include "Engine/Fluid/SmokeVolumePresets.h"
#include "Graphics/Fluid/FluidCompute.h"
#include "Graphics/Fluid/FluidExtrasCompute.h"
#include "Engine/JobSystem/JobSystem.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

namespace {
using namespace prism::fluid;
using Device = prism::graphics::rhi::RHIDeviceBase;
using Clock = std::chrono::steady_clock;

struct Metrics {
    double squaredDistance{}, maxDistance{}, massError{}, densityError{}, opticalError{};
    double sphereDistance{}, momentumResidual{}, maxCenterDistance{};
    double maxOceanNormalError{}, maxOceanVelocityError{};
    std::size_t positions{}, cells{}, finalCount{};
    std::vector<double> cpuMs, gpuMs;
};

double distance(const Vec3& a, const Vec3& b) {
    return std::hypot(double(a[0])-b[0], double(a[1])-b[1], double(a[2])-b[2]);
}

bool withinTolerance(float actual, float expected, float tolerance) {
    const float error = std::abs(actual - expected);
    return std::isfinite(error) && error <= tolerance;
}

bool comparePositions(const Vec3& a, const Vec3& b, Metrics& m) {
    const double d = distance(a,b);
    if (!std::isfinite(d)) return false;
    m.maxDistance = std::max(m.maxDistance, d);
    m.squaredDistance += d*d;
    ++m.positions;
    return true;
}

bool compareDensity(const std::vector<float>& cpu, const std::vector<float>& gpu, double& maximum) {
    if (cpu.empty() || cpu.size()!=gpu.size()) return false;
    double difference=0, total=0;
    for (std::size_t i=0; i<cpu.size(); ++i) {
        if (!std::isfinite(cpu[i]) || !std::isfinite(gpu[i]) || cpu[i]<0 || gpu[i]<0) return false;
        difference += std::abs(double(cpu[i])-gpu[i]);
        total += cpu[i];
    }
    maximum = std::max(maximum,difference/std::max(total, 1e-10));
    return true;
}

bool advance(FluidSession& session, SessionSnapshot& snapshot, double& ms, std::string& error) {
    const auto start = Clock::now();
    if (!session.Advance(1.0/30.0,error) || !session.Sample(snapshot,error)) return false;
    ms = std::chrono::duration<double,std::milli>(Clock::now()-start).count();
    return true;
}

double percentile(std::vector<double> values, double q) {
    std::sort(values.begin(), values.end());
    return values[std::size_t(std::ceil(q * values.size()))-1];
}

std::size_t waterSurfaceSector(float dx,float dz) {
    constexpr float tan30=0.57735026919f,tan60=1.73205080757f;
    if(dz==0.0f)return dx<0.0f?6u:0u;
    if(dx==0.0f)return dz>0.0f?3u:9u;
    const float ax=std::abs(dx),az=std::abs(dz);
    if(dx>0.0f&&dz>0.0f)return az<ax*tan30?0u:(az<ax*tan60?1u:2u);
    if(dx<0.0f&&dz>0.0f)return ax<az*tan30?3u:(ax<az*tan60?4u:5u);
    if(dx<0.0f&&dz<0.0f)return az<ax*tan30?6u:(az<ax*tan60?7u:8u);
    return ax<az*tan30?9u:(ax<az*tan60?10u:11u);
}

float oneMinusExpNeg(float x) {
    if(x<=0.125f)return x*(1.0f+x*(-0.5f+x*(1.0f/6.0f+x*(-1.0f/24.0f+
        x*(1.0f/120.0f-x*(1.0f/720.0f))))));
    return -std::expm1(-x);
}
float quantizeCouplingImpulse(float value) {
    const float scaled=value*65536.0f;
    const float rounded=scaled>=0.0f?std::floor(scaled+0.5f):-std::floor(-scaled+0.5f);
    return rounded*(1.0f/65536.0f);
}
float quantizeCouplingDeltaVelocity(float value) {
    const float scaled=value*262144.0f;
    const float rounded=scaled>=0.0f?std::floor(scaled+0.5f):-std::floor(-scaled+0.5f);
    return rounded*(1.0f/262144.0f);
}
std::uint32_t couplingDistanceKey(float distanceSquared) {
    const float scaled=distanceSquared*1048576.0f;
    const auto base=static_cast<std::uint32_t>(scaled);
    return base+(scaled-float(base)>=0.5f?1u:0u);
}

bool compareCouplingOnly(Device& device, std::string& error) {
    // Run the exact same PBF output through the GPU coupling kernel and an
    // independent CPU coupling reference. This isolates sphere/free-surface,
    // drag, and equal/opposite impulse drift from divergent PBF trajectories.
    CoupledWaterSphere seed;
    CoupledWaterSphereConfig config;
    if (!seed.Configure(config, error)) return false;
    config = seed.config();
    const auto& liquidConfig = seed.config().liquid;
    auto body = seed.state();
    const auto previousBody = body;
    const float dt = static_cast<float>(CoupledWaterSphere::FixedTimeStepSeconds());
    Vec3 predictedVelocity = body.sphereVelocityMetersPerSecond;
    predictedVelocity[1] += liquidConfig.gravityMetersPerSecond2[1] * dt;
    Vec3 predictedPosition{
        body.spherePositionMeters[0] + predictedVelocity[0] * dt,
        body.spherePositionMeters[1] + predictedVelocity[1] * dt,
        body.spherePositionMeters[2] + predictedVelocity[2] * dt};
    const SphereObstacle obstacle{predictedPosition, body.sphereRadiusMeters,
        {(body.sphereVelocityMetersPerSecond[0]+predictedVelocity[0])*0.5f,
         (body.sphereVelocityMetersPerSecond[1]+predictedVelocity[1])*0.5f,
         (body.sphereVelocityMetersPerSecond[2]+predictedVelocity[2])*0.5f}, true};
    prism::graphics::fluid::FluidComputeSession liquidGpu;
    std::vector<Particle> solvedWater;
    std::vector<Vec3> contactImpulses;
    auto pbf = liquidGpu.DispatchLiquidStep(device, liquidConfig, {obstacle}, seed.waterParticles(),
                                             solvedWater, &contactImpulses);
    if (pbf.status != prism::graphics::fluid::FluidComputeStatus::success ||
        solvedWater.size() != seed.waterParticles().size() || contactImpulses.size() != 1) {
        error = "Coupling-only PBF setup failed: " + pbf.detail;
        return false;
    }
    Vec3 contactImpulse = contactImpulses.front();
    body.spherePositionMeters = predictedPosition;
    body.sphereVelocityMetersPerSecond = predictedVelocity;

    constexpr std::size_t sectorCount = 12;
    std::array<float,sectorCount> sectorHeights;
    sectorHeights.fill(-std::numeric_limits<float>::infinity());
    const float spacing = config.particleSpacingMeters;
    const float particleRadius = liquidConfig.particleRadiusMeters;
    const float inner = body.sphereRadiusMeters + 0.5f*spacing;
    const float outer = 2.5f*body.sphereRadiusMeters + spacing;
    for (const auto& particle : solvedWater) {
        const float dx=particle.position[0]-predictedPosition[0], dz=particle.position[2]-predictedPosition[2];
        const float d2=dx*dx+dz*dz;
        if(d2<inner*inner || d2>outer*outer ||
           particle.position[1]>seed.state().localWaterSurfaceYMeters+0.20f) continue;
        const auto sector=waterSurfaceSector(dx,dz);
        sectorHeights[sector]=std::max(sectorHeights[sector],particle.position[1]);
    }
    std::vector<float> valid;
    for(float y:sectorHeights)if(std::isfinite(y))valid.push_back(y+particleRadius);
    if(valid.size()<4){error="Coupling-only reference had too few free-surface sectors";return false;}
    std::sort(valid.begin(),valid.end());
    const float surface=std::clamp(valid[valid.size()/2],particleRadius,
        seed.state().localWaterSurfaceYMeters+0.20f);
    const auto buoyancy=ComputeSphereBuoyancy(predictedPosition,body.sphereRadiusMeters,surface,
        liquidConfig.restDensityKgPerM3,body.sphereMassKg,liquidConfig.gravityMetersPerSecond2,dt);

    Vec3 waterVelocity{};float velocityWeight=0;
    const float velocityReach=body.sphereRadiusMeters+2.0f*spacing;
    for(const auto& particle:solvedWater){
        const Vec3 delta{particle.position[0]-predictedPosition[0],particle.position[1]-predictedPosition[1],
                         particle.position[2]-predictedPosition[2]};
        const float d2=delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2];
        if(d2>velocityReach*velocityReach)continue;
        const float w=particle.massKg*std::exp(-d2/(0.5f*velocityReach*velocityReach));
        for(int axis=0;axis<3;++axis)waterVelocity[axis]+=particle.velocity[axis]*w;
        velocityWeight+=w;
    }
    if(velocityWeight>1.0e-8f)for(float& v:waterVelocity)v*=1.0f/velocityWeight;
    const float dragFraction=oneMinusExpNeg(config.sphereDragPerSecond*dt*buoyancy.submergedFraction);
    Vec3 bodyImpulse{0,buoyancy.upwardImpulseNewtonSeconds,0};
    for(int axis=0;axis<3;++axis)
        bodyImpulse[axis]+=(waterVelocity[axis]-predictedVelocity[axis])*body.sphereMassKg*dragFraction;
    for(float& component:bodyImpulse)component=quantizeCouplingImpulse(component);

    const float reach=body.sphereRadiusMeters+2.5f*spacing;
    const auto reachKey=couplingDistanceKey(reach*reach);
    std::vector<std::pair<std::uint32_t,std::size_t>> participants;
    for(std::size_t i=0;i<solvedWater.size();++i){
        const auto& p=solvedWater[i];const Vec3 d{p.position[0]-previousBody.spherePositionMeters[0],
            p.position[1]-previousBody.spherePositionMeters[1],p.position[2]-previousBody.spherePositionMeters[2]};
        const float d2=d[0]*d[0]+d[1]*d[1]+d[2]*d[2];
        const auto distanceKey=couplingDistanceKey(d2);
        if(distanceKey>reachKey||p.position[1]>previousBody.localWaterSurfaceYMeters+particleRadius)continue;
        participants.emplace_back(distanceKey,i);
    }
    std::sort(participants.begin(),participants.end());
    if(participants.size()>64)participants.resize(64);
    std::vector<float> weights;float weightSum=0;
    for(const auto& [distanceKey,i]:participants){const float d2=float(distanceKey)*(1.0f/1048576.0f);
        const float w=solvedWater[i].massKg*std::max(0.02f,1.0f-std::sqrt(d2)/reach);
        weights.push_back(w);weightSum+=w;}
    std::vector<Particle> cpuWater=solvedWater;
    Vec3 waterImpulse{};
    if(weightSum>1.0e-8f)for(std::size_t j=0;j<participants.size();++j){
        const auto i=participants[j].second;const float impulseScale=-weights[j]/weightSum;
        for(int axis=0;axis<3;++axis){const float impulse=bodyImpulse[axis]*impulseScale;
            const float deltaVelocity=quantizeCouplingDeltaVelocity(impulse*(1.0f/cpuWater[i].massKg));
            cpuWater[i].velocity[axis]+=deltaVelocity;
            waterImpulse[axis]+=deltaVelocity*cpuWater[i].massKg;}}

    prism::graphics::fluid::FluidExtrasComputeSession couplingGpu;
    std::vector<Particle> gpuWater;
    CoupledWaterSphereState gpuBody;
    auto gpu=couplingGpu.DispatchCoupledSphereStep(device,config,body,
        seed.state().localWaterSurfaceYMeters,solvedWater,dt,gpuWater,gpuBody,previousBody,contactImpulse);
    if(!gpu.success){error="Coupling-only GPU dispatch failed: "+gpu.detail;return false;}
    float maxSphereQuantizationError=0.0f;
    for(int axis=0;axis<3;++axis){
        const float expectedTotalImpulse=contactImpulse[axis]+(-1.0f*waterImpulse[axis]);
        const float rawExpectedVelocity=predictedVelocity[axis]+expectedTotalImpulse*(1.0f/body.sphereMassKg);
        const float expectedVelocity=quantizeCouplingDeltaVelocity(rawExpectedVelocity);
        const float quantizationError=std::abs(expectedVelocity-rawExpectedVelocity);
        if(!std::isfinite(quantizationError)){error="Coupling-only sphere quantization is non-finite";return false;}
        maxSphereQuantizationError=std::max(maxSphereQuantizationError,quantizationError);
        const float appliedTotalImpulse=(expectedVelocity-predictedVelocity[axis])*body.sphereMassKg;
        const float expectedForce=appliedTotalImpulse*(1.0f/dt);
        const float expectedReaction=waterImpulse[axis]-contactImpulse[axis];
        if(!withinTolerance(gpuBody.sphereVelocityMetersPerSecond[axis],expectedVelocity,2.0e-4f) ||
           !withinTolerance(gpuBody.sphereHydrodynamicForceNewtons[axis],expectedForce,2.0e-3f) ||
           !withinTolerance(gpuBody.waterReactionImpulseNewtonSeconds[axis],expectedReaction,2.0e-3f)){
            std::fprintf(stderr,"coupling-only axis=%d bodyV expected=%.9g got=%.9g hydroForce expected=%.9g got=%.9g waterReaction expected=%.9g got=%.9g impulse=%.9g submerged=%.9g surface=%.9g\\n",
                axis,expectedVelocity,gpuBody.sphereVelocityMetersPerSecond[axis],
                expectedForce,gpuBody.sphereHydrodynamicForceNewtons[axis],expectedReaction,
                gpuBody.waterReactionImpulseNewtonSeconds[axis],contactImpulse[axis],buoyancy.submergedFraction,surface);
            error="Coupling-only GPU body/momentum differs from CPU reference";return false;}}
    if(!withinTolerance(gpuBody.localWaterSurfaceYMeters,surface,2.0e-4f) ||
       !withinTolerance(gpuBody.submergedFraction,buoyancy.submergedFraction,2.0e-4f)){
        error="Coupling-only GPU free surface or buoyancy differs from CPU reference";return false;}
    if(gpuWater.size()!=solvedWater.size()){error="Coupling-only GPU water size mismatch";return false;}
    double velocitySquared=0;std::size_t velocityComponents=0;
    for(std::size_t i=0;i<gpuWater.size();++i)for(int axis=0;axis<3;++axis){
        if(gpuWater[i].position[axis]!=solvedWater[i].position[axis] ||
           gpuWater[i].massKg!=solvedWater[i].massKg){error="Coupling-only GPU changed water position or mass";return false;}
        const double d=double(gpuWater[i].velocity[axis])-cpuWater[i].velocity[axis];velocitySquared+=d*d;++velocityComponents;}
    const double velocityRms=std::sqrt(velocitySquared/std::max<std::size_t>(1,velocityComponents));
    const double contactRms=std::sqrt(double(contactImpulse[0]*contactImpulse[0]+
        contactImpulse[1]*contactImpulse[1]+contactImpulse[2]*contactImpulse[2]));
    std::printf("[FluidCouplingOnly] device=\"%s\" particles=%zu waterVelocityRms=%.9g contactImpulseNs=%.9g sphereQuantErrorMaxMps=%.9g\n",
        device.GetDeviceInfo().deviceName,gpuWater.size(),velocityRms,contactRms,maxSphereQuantizationError);
    if(!std::isfinite(contactRms)){error="Coupling-only contact impulse is non-finite";return false;}
    if(!std::isfinite(velocityRms) || velocityRms>2.0e-4){error="Coupling-only GPU water reaction differs from CPU reference";return false;}
    return true;
}

bool compareSmokeDirectCatchUp(Device& device, std::string& error) {
    SmokeVolumeField::Config config;
    // Keep physical cell spacing at 5 cm while reducing the test volume to a
    // quick deterministic smoke plume. Both implementations receive identical
    // seed fields and the same 2/30 + 0 second clock sequence.
    config.originMeters={-0.6f,-0.45f,-0.6f};
    config.extentMeters={1.2f,1.6f,1.2f};
    config.resolutionX=24;config.resolutionY=32;config.resolutionZ=24;
    config.highFidelity=true;
    SmokeVolumeField cpu,gpu;
    if(!cpu.Initialize(config,error)||!gpu.Initialize(config,error))return false;
    constexpr double twoSteps=2.0/30.0;
    if(!cpu.Advance(twoSteps,error)||!gpu.AdvanceGpu(device,twoSteps,error)){
        error="Direct smoke 2/30-second advance failed: "+error;return false;}
    if(!gpu.lastAdvanceUsedGpu()||cpu.generation()!=3||gpu.generation()!=3||
       std::abs(cpu.snapshot().timeSeconds-gpu.snapshot().timeSeconds)>1.0e-9){
        error="Direct smoke catch-up did not execute exactly two GPU/CPU steps";return false;}
    const auto cpuGeneration=cpu.generation(),gpuGeneration=gpu.generation();
    const double cpuTime=cpu.snapshot().timeSeconds,gpuTime=gpu.snapshot().timeSeconds;
    if(!cpu.Advance(0.0,error)||!gpu.AdvanceGpu(device,0.0,error)){
        error="Direct smoke zero-time advance failed: "+error;return false;}
    if(cpu.generation()!=cpuGeneration||gpu.generation()!=gpuGeneration||
       cpu.snapshot().timeSeconds!=cpuTime||gpu.snapshot().timeSeconds!=gpuTime){
        error="Direct smoke zero-time advance consumed an extra fixed step";return false;}
    double densityError=0;
    if(!compareDensity(cpu.snapshot().densityKgPerM3,gpu.snapshot().densityKgPerM3,densityError)||
       densityError>0.15){
        error="Direct smoke CPU/GPU fields diverged after the same two fixed steps";return false;}
    std::printf("[SmokeAdvanceDirect] device=\"%s\" cpuSteps=%llu gpuSteps=%llu zeroStepStable=true densityL1Rel=%.9g\n",
        device.GetDeviceInfo().deviceName,static_cast<unsigned long long>(cpu.generation()-1),
        static_cast<unsigned long long>(gpu.generation()-1),densityError);
    return true;
}

bool runCase(Device& device, const std::string& name, int frames) {
    if(name=="coupled"){
        std::string couplingError;
        if(!compareCouplingOnly(device,couplingError)){
            std::fprintf(stderr,"coupling-only: %s\n",couplingError.c_str());return false;}}
    std::string error;
    SessionConfig config;
    const auto path = "Testing/Fluid/cases/"+name+".fluid";
    if (!ParseFluidSessionCase(path.c_str(),config,error)) {
        std::fprintf(stderr,"%s: %s\n", path.c_str(), error.c_str());
        return false;
    }
    FluidSession cpu, gpu;
    config.solverBackend="cpu";
    if (!cpu.Configure(config,false,error)) return false;
    config.solverBackend="gpu";
    if (!gpu.Configure(config,false,error,&device)) return false;
    Metrics m;
    for (int frame=1; frame<=frames; ++frame) {
        SessionSnapshot a,b;
        double cpuMs=0,gpuMs=0;
        if (!advance(cpu,a,cpuMs,error) || !advance(gpu,b,gpuMs,error)) {
            std::fprintf(stderr,"%s frame %d: %s\n",name.c_str(),frame,error.c_str());
            return false;
        }
        if (a.solverBackend!="cpu" || b.solverBackend!="gpu" || !b.solverFallbackReason.empty() ||
            b.solverDeviceName.empty() || a.seconds!=b.seconds || a.positions.size()!=b.positions.size()) {
            std::fprintf(stderr,"%s frame %d backend=%s device=%s fallback=%s cpuTime=%.9f gpuTime=%.9f\n",name.c_str(),frame,
                b.solverBackend.c_str(),b.solverDeviceName.c_str(),b.solverFallbackReason.c_str(),a.seconds,b.seconds);
            return false;
        }
        // Exclude pipeline creation from steady-state quantiles; include fence/readback and snapshot creation.
        if (frame>1) { m.cpuMs.push_back(cpuMs); m.gpuMs.push_back(gpuMs); }
        m.finalCount=a.positions.size();
        std::array<double,3> centerDifference{};
        for (std::size_t i=0;i<a.positions.size();++i) {
            if (!comparePositions(a.positions[i],b.positions[i],m)) return false;
            for (int axis=0; axis<3; ++axis) centerDifference[axis] += double(a.positions[i][axis])-b.positions[i][axis];
        }
        if (HasLiquidSurface(config.preset) && !a.positions.empty()) {
            const double centerError = std::hypot(centerDifference[0],centerDifference[1],centerDifference[2])/a.positions.size();
            m.maxCenterDistance=std::max(m.maxCenterDistance,centerError);
        }
        if (config.preset == SessionPreset::ocean) {
            const auto left=cpu.oceanSurface(), right=gpu.oceanSurface();
            if (left.size()!=right.size() || left.empty()) return false;
            for (std::size_t i=0; i<left.size(); ++i) {
                if (!comparePositions(left[i].position,right[i].position,m)) return false;
                const double normalError = distance(left[i].normal, right[i].normal);
                const double velocityError = distance(left[i].velocity, right[i].velocity);
                if (!std::isfinite(normalError) || !std::isfinite(velocityError)) return false;
                m.maxOceanNormalError = std::max(m.maxOceanNormalError, normalError);
                m.maxOceanVelocityError = std::max(m.maxOceanVelocityError, velocityError);
            }
            m.finalCount=left.size();
        }
        if (!std::isfinite(a.totalMassKg) || !std::isfinite(b.totalMassKg)) return false;
        const double massError=std::abs(double(a.totalMassKg)-b.totalMassKg)/std::max(1e-10,double(a.totalMassKg));
        m.massError=std::max(m.massError,massError);
        if (config.preset==SessionPreset::explosion) {
            const auto* left=cpu.smokeVolume(); const auto* right=gpu.smokeVolume();
            if (!left || !right || !compareDensity(left->densityKgPerM3,right->densityKgPerM3,m.densityError) ||
                !compareDensity(left->opticalDensity(),right->opticalDensity(),m.opticalError)) return false;
            m.cells=left->densityKgPerM3.size();
        }
        if (config.preset==SessionPreset::coupled) {
            if (!a.coupledBody || !b.coupledBody) return false;
            const double sphereError=distance(a.coupledBody->spherePositionMeters,b.coupledBody->spherePositionMeters);
            if (!std::isfinite(sphereError)) return false;
            m.sphereDistance=std::max(m.sphereDistance,sphereError);
            for (const auto* body : {&*a.coupledBody,&*b.coupledBody}) {
                Vec3 residual{};
                for (int axis=0;axis<3;++axis) residual[axis]=body->sphereHydrodynamicForceNewtons[axis]/120.0f
                    + body->waterReactionImpulseNewtonSeconds[axis];
                const double impulseError=distance(residual,{});
                if (!std::isfinite(impulseError)) return false;
                m.momentumResidual=std::max(m.momentumResidual,impulseError);
            }
        }
    }
    const double rms=std::sqrt(m.squaredDistance/std::max(std::size_t(1),m.positions));
    std::printf("[FluidEffects] case=%s device=\"%s\" frames=%d count=%zu cells=%zu  "
            "positionRmsM=%.9g maxM=%.9g oceanNormalMax=%.9g oceanVelocityMaxMps=%.9g centerMaxM=%.9g massRel=%.9g densityL1Rel=%.9g opticalL1Rel=%.9g sphereM=%.9g impulseResidualNs=%.9g  "
            "cpuP50ms=%.4f cpuP95ms=%.4f gpuP50ms=%.4f gpuP95ms=%.4f\n",
            name.c_str(),device.GetDeviceInfo().deviceName,frames,m.finalCount,m.cells,
            rms,m.maxDistance,m.maxOceanNormalError,m.maxOceanVelocityError,m.maxCenterDistance,m.massError,m.densityError,m.opticalError,m.sphereDistance,m.momentumResidual,
            percentile(m.cpuMs,.5),percentile(m.cpuMs,.95),percentile(m.gpuMs,.5),percentile(m.gpuMs,.95));
    std::fflush(stdout);
    // Analytic waves must agree pointwise. Particle flows have chaotic individual paths;
    // compare RMS to the source spacing as well as reporting the worst individual sample.
    const double spacing = config.preset==SessionPreset::pour ? config.liquidParticleSpacingMeters : .070;
    const bool positionsOK=config.preset==SessionPreset::ocean ? m.maxDistance<1e-4 : rms<spacing;
    return positionsOK && m.maxOceanNormalError < 1e-4 && m.maxOceanVelocityError < 1e-4 && m.massError < .05 && m.densityError < .10 && m.opticalError < .10 &&
        m.sphereDistance < .02 && m.momentumResidual < 1e-4;
}

bool run(Device& device) {
    using prism::graphics::rhi::AdapterKind;
    const char* adapter = "unknown";
    switch (device.GetDeviceInfo().adapterKind) {
    case AdapterKind::Hardware: adapter = "hardware"; break;
    case AdapterKind::Software: adapter = "software"; break;
    case AdapterKind::Virtual: adapter = "virtual"; break;
    case AdapterKind::Unknown: break;
    }
    std::printf("[FluidEffects] adapter=%s\n", adapter);
    std::fflush(stdout);
    const char* selected=std::getenv("PRIMAL_FLUID_TEST_CASE");
    const char* limit=std::getenv("PRIMAL_FLUID_TEST_FRAMES");
    const int frames=limit ? std::atoi(limit) : 30;
    if (frames<2 || frames>1800) return false;
    std::string directSmokeError;
    if ((!selected || std::string(selected) == "explosion") && !compareSmokeDirectCatchUp(device,directSmokeError)){
        std::fprintf(stderr,"smoke direct catch-up: %s\n",directSmokeError.c_str());return false;}
    bool matched=false, ok=true;
    for (const char* name : {"water-release","explosion","explosion-trails","explosion-cluster","fountain","ocean","coupled","dam-break"}) {
        if (selected && std::string(selected)!=name) continue;
        matched=true;
        ok=runCase(device,name,frames) && ok;
    }
    return matched && ok;
}
}
int main() {
    // Use the engine scheduler for both sessions, just as the desktop Player does.
    if (!prism::jobsystem::JobSystem::Initialize()) return 1;
    std::printf("[FluidEffects] CPU workers=%u\n",prism::jobsystem::JobSystem::GetWorkerCount());
    const char* backend = std::getenv("PRIMAL_FLUID_TEST_RHI");
    const int result = RunFluidDevices(run, backend ? backend : "");
    prism::jobsystem::JobSystem::Shutdown();
    return result;
}
