#include "Fluid/FluidSession.h"
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Fluid/LiquidSurfaceMesh.h"
#include "Fluid/SmokeVolume.h"
#include "JobSystem/JobSystem.h"
#include "ParticleFX/core/FieldSystem.h"
#include "ParticleFX/interop/GeometryCache.h"
#include "ParticleFX/interop/CacheFileIO.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string_view>

namespace fs = std::filesystem;
using namespace prism;
using namespace prism::fluid;
namespace {

std::string quoted_json(std::string_view s) {
    std::ostringstream text;
    text << '"';
    for (unsigned char c : s) {
        if (c == '"' || c == '\\') text << '\\' << c;
        else if (c < 32) text << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << int(c);
        else text << c;
    }
    return text.str() + '"';
}

int fail(const char* code, const std::string& message, int status=2) {
    std::printf("{\"ok\":false,\"error\":{\"code\":\"%s\",\"message\":%s}}\n",
                code, quoted_json(message).c_str());
    return status;
}

#ifndef DISABLE_PARTICLE_FX
const char* preset_name(SessionPreset preset) {
    switch (preset) {
        case SessionPreset::smoke: return "smoke";
        case SessionPreset::explosion: return "explosion";
        case SessionPreset::pour: return "pour";
        case SessionPreset::floating_sphere: return "float";
        case SessionPreset::fountain: return "fountain";
        case SessionPreset::dam_break: return "dam-break";
        case SessionPreset::coupled: return "coupled";
        case SessionPreset::ocean: return "ocean";
        case SessionPreset::points: return "points";
        case SessionPreset::grid: return "grid";
    }
    return "";
}

struct Frame {
    std::vector<Vec3> points;
    std::vector<float> values;
    std::string extra;
    size_t total=0;
};

Vec3 convert(math::v3 p,const SessionConfig& c) {
    const float s=c.metersPerUnit;
    return c.upAxis=="Y" ? Vec3{p.x*s,p.y*s,p.z*s} : Vec3{p.x*s,p.z*s,-p.y*s};
}

bool sample_grid(const SessionConfig& c, const pfx::volume_grid& grid, Frame& result, std::string& error) {
    const bool vector=grid.get_kind()==pfx::volume_grid::kind::vector3;
    const auto origin=grid.origin();
    const unsigned z=grid.dim(2)/2;
    const unsigned strideX=1+(grid.dim(0)-1)/64, strideY=1+(grid.dim(1)-1)/64;
    for (unsigned y=0;y<grid.dim(1);y+=strideY) for (unsigned x=0;x<grid.dim(0);x+=strideX) {
        const math::v3 p{origin.x+x*grid.cell(),origin.y+y*grid.cell(),origin.z+z*grid.cell()};
        result.points.push_back(convert(p,c));
        math::v3 v;
        if (!grid.voxel(x,y,z,v)) { error="Invalid grid sample"; return false; }
        result.values.push_back(vector ? std::hypot(v.x,v.y,v.z) : v.x);
    }
    result.total=size_t(grid.dim(0))*grid.dim(1)*grid.dim(2);
    result.extra=",\"frames\":1,\"fieldName\":"+quoted_json(c.fieldName)+",\"fieldUnit\":"+quoted_json(c.fieldUnit)+
        ",\"sampling\":\"voxel-center\",\"component\":"+quoted_json(vector?"magnitude":"scalar")+
        ",\"sliceIndex\":"+std::to_string(z)+",\"sliceWidth\":"+std::to_string(1+(grid.dim(0)-1)/strideX);
    return true;
}

bool write_surface(const fs::path& output, const LiquidSurfaceMeshData& mesh, std::string& error) {
    if (!ValidateClosedLiquidSurface(mesh, &error)) return false;
    const auto path = pfx::cache_file::utf8(output);
    const auto temp = pfx::cache_file::temporary_path(path.c_str());
    FILE* file = pfx::cache_file::open(temp.c_str(), true);
    if (!file) { error = "Cannot open surface mesh output"; return false; }
    std::fputs("# Primal liquid isosurface, metres, right-handed Y up\no Liquid\n", file);
    for (const auto& vertex : mesh.vertices) {
        const auto& p = vertex.positionMeters;
        std::fprintf(file, "v %.9g %.9g %.9g\n", p[0],p[1],p[2]);
    }
    for (const auto& vertex : mesh.vertices) {
        const auto& n = vertex.normal;
        std::fprintf(file, "vn %.9g %.9g %.9g\n", n[0],n[1],n[2]);
    }
    for (size_t i = 0; i < mesh.indices.size(); i += 3) {
        const unsigned a=mesh.indices[i]+1, b=mesh.indices[i+1]+1, c=mesh.indices[i+2]+1;
        std::fprintf(file, "f %u//%u %u//%u %u//%u\n", a,a,b,b,c,c);
    }
    const bool wrote = std::ferror(file) == 0;
    if (std::fclose(file) != 0 || !wrote || !pfx::cache_file::replace_file(temp, path.c_str())) {
        pfx::cache_file::remove_incomplete(temp);
        error = "Could not publish surface mesh";
        return false;
    }
    return true;
}

bool sample_volume(const SmokeVolumeField::Snapshot& volume, const fs::path& output,
                   Frame& frame, std::string& error) {
    const auto nx=volume.resolutionX, ny=volume.resolutionY, nz=volume.resolutionZ;
    const auto& opticalDensity = volume.opticalDensity();
    const float cell = volume.extentMeters[0] / float(nx);
    const auto& corner = volume.originMeters;
    const math::v3 firstCenter{corner[0]+cell*.5f,corner[1]+cell*.5f,corner[2]+cell*.5f};
    pfx::volume_grid grid;
    if (!grid.init_scalar(nx, ny, nz, firstCenter, cell, 0.f)) { error="Invalid volume dimensions"; return false; }
    float peak=0.f;
    for (unsigned z=0; z<nz; ++z) for (unsigned y=0; y<ny; ++y) for (unsigned x=0; x<nx; ++x) {
        const float density=opticalDensity[(size_t(z)*ny+y)*nx+x];
        grid.set_scalar(x,y,z,density);
        peak=std::max(peak,density);
    }
    SessionConfig binding;
    binding.fieldName="density";
    binding.fieldUnit="kg/m3";
    if (!sample_grid(binding,grid,frame,error)) return false;
    frame.extra+=",\"resolution\":["+std::to_string(nx)+","+std::to_string(ny)+","+std::to_string(nz)+
        "],\"peakDensityKgPerM3\":"+std::to_string(peak);
    return output.empty() || grid.write_pgrid(pfx::cache_file::utf8(output).c_str(),error);
}

bool read_frame(const SessionConfig& c, const fs::path& cachePath, unsigned number, Frame& result,std::string& error) {
    if (c.preset==SessionPreset::points) {
        pfx::interop::geometry_cache cache;
        if (!cache.load(pfx::cache_file::utf8(cachePath).c_str(),error)) return false;
        std::vector<math::v3> raw(cache.point_count());
        if (!cache.sample_frame(number,raw.data(),cache.point_count(),error)) return false;
        result.total=raw.size();
        for (size_t i=0; i<std::min<size_t>(4096,raw.size()); ++i) result.points.push_back(convert(raw[i],c));
        result.extra=",\"frames\":"+std::to_string(cache.frame_count());
    } else {
        if (number!=0) { error="A single PGRD file has only frame 0"; return false; }
        pfx::volume_grid grid;
        if (!grid.read_pgrid(pfx::cache_file::utf8(cachePath).c_str(),error)) return false;
        if (!sample_grid(c, grid, result, error)) return false;
    }
    for (const auto& p:result.points) for (float x:p) if (!std::isfinite(x)) { error="Scaled position overflow"; return false; }
    for (float x:result.values) if (!std::isfinite(x)) { error="Field value overflow"; return false; }
    return true;
}

bool simulate(const SessionConfig& c,unsigned last,const fs::path& output,Frame& frame,std::string& error) {
    // The Player already owns a scheduler. Standalone frame runs use the same CPU solver workers.
    struct SolverWorkers {
        bool ownsScheduler = !jobsystem::JobSystem::IsRunning() && jobsystem::JobSystem::Initialize();
        ~SolverWorkers() { if (ownsScheduler) jobsystem::JobSystem::Shutdown(); }
    } workers;
    namespace rhi = prism::graphics::rhi;
    std::unique_ptr<rhi::RHIDeviceBase, decltype(&rhi::DestroyRHIDevice)> device(nullptr, &rhi::DestroyRHIDevice);
    if (c.solverBackend == "gpu" && c.preset != SessionPreset::floating_sphere) {
        rhi::DeviceDesc desc{};
#if defined(__APPLE__)
        desc.platform = rhi::RHIPlatform::Metal;
#elif defined(_WIN32)
        desc.platform = rhi::RHIPlatform::D3D12;
#else
        desc.platform = rhi::RHIPlatform::Vulkan;
#endif
        device.reset(rhi::CreateRHIDevice(desc));
    }
    FluidSession session;
    if (!session.Configure(c, c.preset==SessionPreset::floating_sphere, error, device.get())) return false;
    pfx::interop::geometry_cache baked;
    const bool bakePoints = output.extension()==".pcache";
    for (unsigned f=0;f<=last;++f) {
        if (f>0) for (unsigned step=0;step<120/unsigned(c.fps);++step)
            if (!session.AdvanceFixedStep(error)) return false;
        if (f!=last && !bakePoints) continue;
        SessionSnapshot snapshot;
        if (!session.Sample(snapshot,error)) return false;
        frame.extra.clear();
        frame.points = snapshot.positions;
        frame.total = frame.points.size();
        if (c.preset==SessionPreset::smoke || HasLiquidSurface(c.preset))
            frame.extra=",\"massKg\":"+std::to_string(snapshot.totalMassKg)+
                ",\"massErrorFraction\":"+std::to_string(snapshot.massErrorFraction);
        else if (c.preset==SessionPreset::floating_sphere)
            frame.extra=",\"bodyRadiusM\":0.15,\"waterlineM\":0.4,\"densityRatio\":"+
                std::to_string(c.densityRatio)+",\"submergedFraction\":"+
                std::to_string(snapshot.submergedFraction);
        if (HasLiquidSurface(c.preset) && f==last && !bakePoints) {
            LiquidSurfaceMeshData surface;
            if (!BuildLiquidSurfaceMesh(session.liquidParticles(), snapshot.liquidSurfaceMesh,
                                        surface, &error)) return false;
            frame.extra += ",\"surfaceVertices\":"+std::to_string(surface.vertices.size())+
                ",\"surfaceTriangles\":"+std::to_string(surface.indices.size()/3);
            if (!output.empty() && !write_surface(output,surface,error)) return false;
        }
        if (snapshot.coupledBody) {
            const auto& body = *snapshot.coupledBody;
            const auto xyz = [](const Vec3& v) {
                return "[" + std::to_string(v[0]) + "," + std::to_string(v[1]) + "," + std::to_string(v[2]) + "]";
            };
            frame.extra += ",\"submergedFraction\":" + std::to_string(body.submergedFraction) +
                ",\"spherePositionM\":" + xyz(body.spherePositionMeters) +
                ",\"sphereHydrodynamicForceN\":" + xyz(body.sphereHydrodynamicForceNewtons) +
                ",\"waterReactionImpulseNs\":" + xyz(body.waterReactionImpulseNewtonSeconds);
        }
        if (c.preset==SessionPreset::explosion) {
            const auto* volume=session.smokeVolume();
            if (!volume || !sample_volume(*volume,output,frame,error)) return false;
        }
        frame.extra += ",\"solverBackend\":"+quoted_json(snapshot.solverBackend);
        frame.extra += ",\"simulationSeconds\":"+std::to_string(snapshot.seconds);
        if (!snapshot.solverDeviceName.empty())
            frame.extra += ",\"solverDevice\":"+quoted_json(snapshot.solverDeviceName);
        if (!snapshot.solverFallbackReason.empty())
            frame.extra += ",\"solverFallbackReason\":"+quoted_json(snapshot.solverFallbackReason);
        if (bakePoints) {
            std::vector<float> xyz;
            for (const auto& p:frame.points) xyz.insert(xyz.end(),p.begin(),p.end());
            if (baked.add_frame(xyz.data(),u32(frame.points.size()))==u32_invalid_id) { error="Topology changed during bake"; return false; }
        }
    }
    return !bakePoints || baked.save(pfx::cache_file::utf8(output).c_str(),error);
}
#endif
} // namespace

int RunFluidCommand(int argc,char** argv) {
#ifdef DISABLE_PARTICLE_FX
    return fail("NOT_SUPPORTED","This build disables PFX cache support",4);
#else
    fs::path file, output;
    unsigned frame=0;
    for (int i=0;i<argc;i+=2) {
        if (i+1>=argc) return fail("INVALID_PARAMS","Expected --case FILE [--frame N] [--out FILE]");
        const std::string_view key=argv[i],value=argv[i+1];
        if (key=="--case") file=fs::u8path(value);
        else if (key=="--out") output=fs::u8path(value);
        else if (key=="--frame") {
            auto parsed=std::from_chars(value.data(),value.data()+value.size(),frame);
            if (parsed.ec!=std::errc() || parsed.ptr!=value.data()+value.size()) return fail("INVALID_PARAMS","Expected unsigned frame ID");
        } else return fail("INVALID_PARAMS","Unknown fluid argument");
    }
    SessionConfig c;
    const auto casePath = pfx::cache_file::utf8(file);
    std::string error;
    if (file.empty() || !ParseFluidSessionCase(casePath.c_str(), c, error)) return fail("INVALID_CASE",error.empty()?"Choose --case FILE":error);
    const bool cached=c.preset==SessionPreset::points || c.preset==SessionPreset::grid;
    if (!output.empty()) {
        const bool pointCache = !cached && c.preset!=SessionPreset::explosion && c.preset!=SessionPreset::fountain && output.extension()==".pcache";
        const bool surface = HasLiquidSurface(c.preset) && output.extension()==".obj";
        const bool density = c.preset==SessionPreset::explosion && output.extension()==".pgrid";
        if (!pointCache && !surface && !density)
            return fail("INVALID_PARAMS","Choose .obj for a water surface, .pgrid for explosion density, or .pcache for native points");
    }
    std::error_code ec;
    if (!output.empty() && fs::equivalent(file,output,ec)) return fail("INVALID_PARAMS","Output aliases the case file");
    if (!cached && frame>unsigned(c.fps)*60) return fail("INVALID_PARAMS","Maximum simulation duration is 60 seconds");
    Frame result;
    if (cached && !read_frame(c,file.parent_path() / fs::u8path(c.cachePath),frame,result,error)) return fail("CACHE_ERROR",error,4);
    if (!cached && !simulate(c,frame,output,result,error)) return fail("SOLVER_ERROR",error,4);
    std::ostringstream data;
    data << std::setprecision(std::numeric_limits<float>::max_digits10)
         << "{\"ok\":true,\"data\":{\"schemaVersion\":1,\"id\":"<<quoted_json(c.id)
         <<",\"preset\":"<<quoted_json(preset_name(c.preset))<<",\"frame\":"<<frame<<",\"fps\":"<<c.fps
         <<",\"seconds\":"<<double(frame)/c.fps<<",\"coordinateSystem\":\"RH_Y_UP\",\"unit\":\"m\",\"count\":"<<result.total
         <<result.extra<<",\"points\":[";
    for (size_t i=0;i<result.points.size();++i) {
        const auto& p=result.points[i];
        if (i) data<<',';
        data<<'['<<p[0]<<','<<p[1]<<','<<p[2]<<']';
    }
    data<<"],\"values\":[";
    for (size_t i=0;i<result.values.size();++i) { if (i) data<<','; data<<result.values[i]; }
    data<<"]}}";
    std::puts(data.str().c_str());
    return 0;
#endif
}
