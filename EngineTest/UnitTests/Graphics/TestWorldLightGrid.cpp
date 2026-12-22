// CPU reference for the existing WLG1 ABI. No device, upload or shader execution.
// The measured interval surrounds the production BuildWorldLightGrid call only.
#include "Graphics/Scene/WorldLightGrid.h"
#include "Graphics/Scene/WorldLightSampling.h"
#include "EngineTest/IntegrationTests/DawnSponzaLightFile.h"
#include "Graphics/RHI/Core/CardSurfaceIdentity.h"

#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstring>
#include <string_view>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
using namespace primal;
using namespace primal::graphics;
namespace fs = std::filesystem;
using Words = std::vector<u32>;                 // BuildWorldLightGrid return type
using Records = std::vector<WorldLightRecord>;  // PackWorldLights return type
using Lights = utl::vector<RenderLight>;
using Point = std::array<float, 3>;
constexpr u32 side = 8, cells = side * side * side, header = 20, start = header + 2 * cells;
constexpr u32 overflow = ~u32(0), marker = id::new_generation(7002);
constexpr Point panel{-1.5f, 1.5f, 1.9f};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class T>
u64 digest(const std::vector<T>& data) {
    return rhi::card_surface_identity::Hash(data.data(), data.size() * sizeof(T));
}

// Match CaptureWorldLights' canonical ordering, including the entity generation.
// The validation fixture requires unique IDs. PackWorldLights itself does not.
Records snapshot(const Lights& lights) {
    auto records = PackWorldLights({lights.data(), lights.size()}, 1.f);
    require(records.size() == lights.size(), "a fixture record was rejected by PackWorldLights");
    std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
        if (a.identity[0] != b.identity[0]) return a.identity[0] < b.identity[0];
        return std::memcmp(&a, &b, sizeof(a)) < 0;
    });
    for (size_t i = 0; i < records.size(); ++i)
        require(id::is_valid(records[i].identity[0]) && (!i || records[i-1].identity[0] != records[i].identity[0]),
                "invalid or duplicate fixture UID");
    return records;
}

struct Scenario {
    u32 count;
    bool dense, moving, multi;
};

Lights lamps(Scenario s, u32 frame) {
    // Same point-light pattern as Testing/DynamicGI/light_scale.py. Give the marker
    // a real generation so it sorts last in production as well as in the fixture.
    Lights result;
    result.reserve(s.count);
    const auto tick = frame - u32(frame >= 4);  // Frame 4 cuts the camera without moving any lights.
    for (u32 i = 0; i < s.count; ++i) {
        const bool last = i + 1 == s.count;
        RenderLight light{};
        light.type = LightType::Point;
        light.entityId = last ? marker : 8000 + i;
        light.photometric = true;
        light.direction = {0.f, 0.f, 1.f};
        light.innerCone = 1.f;
        light.outerCone = 0.f;
        light.color = {float(last), float(!last && !(i%2)), float(!last && i%2)};
        light.intensity = last ? 100.f : 100.f / (s.count - 1);
        light.castShadow = last || (s.multi && i % 4 == 0);
        if (s.dense || last) {
            light.position = {-1.5f, 1.5f, -.1f};
            light.range = 8.f;
        } else {
            light.position = {float(20 + i%16 * 2), float(1 + (i/16)%4), -.5f + (i/64)*2.f};
            light.range = .6f;
        }
        if (s.moving && i % 4 == 0) light.position.x += float(tick) * .25f;
        result.push_back(light);
    }
    return result;
}

std::array<InstanceData,2> bounds(u32 n) {
    std::array<InstanceData,2> instances{};
    instances[0].bounds_center = {-6.f, -3.f, -6.f};
    instances[1].bounds_center = {54.f, 7.f, 6.f + 2.f * (n / 64)};
    return instances;
}

// Validate the producer before interpreting any offsets. These checks belong to
// the test. In particular they do not imply corrupt tables are safe in shaders.
void validate(const Words& w, u32 n, u32 cap) {
    require(w.size() >= start && w[0] == 0x574c4731u && w[1] == side && w[2] == cap &&
            w[3] == n && cap >= 1 && cap <= 256, "invalid WLG1 header");
    for (u32 axis=0; axis<3; ++axis)
        require(std::isfinite(std::bit_cast<float>(w[4+axis])) && std::isfinite(std::bit_cast<float>(w[8+axis])) &&
                std::bit_cast<float>(w[8+axis]) > 0, "invalid grid extent");
    u32 cursor=start, peak=0, failures=0;
    for (u32 cell=0; cell<cells; ++cell) {
        const u32 offset=w[header+2*cell], count=w[header+2*cell+1];
        require(offset == cursor, "invalid cell offset");
        if (count == overflow) { ++failures; continue; }
        require(count <= cap && count <= w.size() - cursor, "invalid cell length");
        for (u32 i=0; i<count; ++i)
            require(w[cursor+i]<n && (!i || w[cursor+i-1] < w[cursor+i]), "out-of-range or duplicate candidate");
        cursor += count;
        peak = std::max(peak, count);
    }
    require(cursor == w.size() && w[11] == failures && w[12] == peak && w[13] == cursor-start,
            "inconsistent WLG1 statistics");
}

enum class Route { Grid, Overflow, Outside, NoTable };
struct Candidates {
    Route route;
    u32 first, count;
    u32 index(const Words& w, u32 i) const { return route == Route::Grid ? w[first+i] : i; }
};

// Analytic-only decoding of WorldLightGrid.glsl with the same binary32 arithmetic.
Candidates lookup(const Words& w, u32 count, const Point& p) {
    if (w.size() < header || w[0] != 0x574c4731u || w[3] != count)
        return {Route::NoTable, 0, count};
    u32 cell=0;
    for (u32 axis=0, stride=1; axis<3; ++axis, stride*=side) {
        const float q=std::floor((p[axis]-std::bit_cast<float>(w[4+axis])) *
                                 std::bit_cast<float>(w[8+axis]));
        if (!(q >= 0 && q < side)) return {Route::Outside, 0, count};
        cell += u32(q) * stride;
    }
    const auto i=header+2*cell;
    return w[i+1] == overflow ? Candidates{Route::Overflow, 0, count}
                              : Candidates{Route::Grid, w[i], w[i+1]};
}

// A conservative support oracle, independent of the cell-intersection test.
// Spots keep their whole sphere. Rectangles use the closest point on the emitter.
bool supports(const WorldLightRecord& light, const Point& p) {
    if (light.color_intensity.w <= 0) return false;
    if (light.identity[1] == 0) return true;
    const auto& v = light.position_range;
    if (v.w <= 0) return light.identity[3] != 0;
    double x=double(p[0])-v.x, y=double(p[1])-v.y, z=double(p[2])-v.z;
    if (light.identity[1] == 3) {
        for (auto axis : {light.half_right_area,light.half_up_sides}) {
            const double length2=axis.x*axis.x+axis.y*axis.y+axis.z*axis.z;
            const double s=std::clamp((x*axis.x+y*axis.y+z*axis.z)/length2, -1., 1.);
            x-=s*axis.x; y-=s*axis.y; z-=s*axis.z;
        }
    }
    return x*x+y*y+z*z < double(v.w)*v.w;
}

// Execute both CPU loops, including each fallback. Compare ordered full UIDs,
// not only cardinalities, and preserve false positives in the work counters.
u32 compare(const Records& records, const Words& w, const Point& p, Candidates list) {
    u32 next=0, hits=0;
    for (u32 i=0; i<records.size(); ++i) {
        if (!supports(records[i],p)) continue;
        while (next < list.count && !supports(records[list.index(w,next)],p)) ++next;
        require(next < list.count && records[list.index(w,next)].identity[0] == records[i].identity[0],
                "missing, duplicated or reordered light UID");
        ++next; ++hits;
    }
    for (; next < list.count; ++next)
        require(!supports(records[list.index(w,next)],p), "extra light UID");
    return hits;
}

template<class F>
void rejected(F fn) {
    try { fn(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid input passed the audit");
}

void dawnLightFileCases() {
    using namespace primal::tests::dawn_sponza;
    std::vector<RenderLight> lights;
    auto parse = [&](const std::string& text) {
        std::istringstream input(text);
        return ReadWorldLightFile(input, lights);
    };
    const std::string header = "world-lights-v1\n";
    const std::string spot = "8000 2 1 2 3 0 0 1 0 1 0 40 8 .99 .9 0\n";
    require(parse("") == LightFileStatus::Invalid && parse(header + "1 2") == LightFileStatus::Invalid &&
            parse(header + spot + spot) == LightFileStatus::Invalid, "Dawn accepted invalid light input");
    require(parse(header) == LightFileStatus::Loaded && lights.empty(), "Dawn replaced explicit darkness");
    require(parse("spot 1 2 3 0 0 1 0 1 0 40 8 0 60 1 0 # degrees\n") == LightFileStatus::Loaded &&
            lights[0].entityId == 1001 && !lights[0].photometric && std::abs(lights[0].outerCone-.5f)<1e-6f,
            "Dawn named spot compatibility");

    std::string fixture = header + std::to_string(marker) + " 1 -1.5 1.5 -.1 0 0 1 1 0 0 100 8 1 0 1\n" + spot;
    for (u32 i = 2; i <= 256; ++i) {
        fixture += std::to_string(8000+i) + " 1 20 0 1 0 0 1 0 0 1 1 .6 1 0 0\n";
        if (i == 64 || i == 255) {
            require(parse(fixture) == LightFileStatus::Loaded, "Dawn rejected supported fixture");
            const auto packed = PackWorldLights(lights, 50.f);
            require(packed.size() == i+1 && packed[i].identity[0] == marker && packed[i].identity[3] == 1 &&
                    packed[0].identity[1] == 2 && packed[0].cone_bias.x == .99f && packed[0].direction_outer.w == .9f,
                    "Dawn lost marker, photometry or spot cosines");
        }
    }
    require(parse(fixture) == LightFileStatus::Unsupported, "Dawn silently truncated the 257th light");
}

void samplingCases() {
    Records records(13);
    for (u32 i=0; i<records.size(); ++i) {
        records[i].identity[0] = 100 - i;
        records[i].identity[1] = 1;
        records[i].color_intensity = {1.f, 1.f, 1.f, float(i)};
    }
    records[1].identity[1] = 2; // exact spot
    records[7].color_intensity.w = 12; // strongest tie, smaller UID wins
    Words grid{42};
    AppendWorldLightSampling(grid, std::span(records).first(9), 13);
    require(grid.size() == 1, "small lists stay exact");
    AppendWorldLightSampling(grid, records, 13);
    require(grid.size() == 28 && grid[0] == 42 && grid[1] == 0x574c5331u && grid[2] == 2 &&
            grid[3] == 13 && grid[4] == 1 && grid[5] == 12, "exact sampling prefix");
    std::set<u32> covered{grid[4], grid[5]};
    // Point 0 has no power but still owns its 10% uniform share.
    require(grid[6] == u32(double(8u << 24) * 0.1 / 11) && grid[7] == 0, "uniform mixture");
    u32 end = 0;
    for (u32 i=6; i<grid.size(); i+=2) {
        require(grid[i] > end && grid[i+1] < records.size(), "positive sampling mass and valid index");
        end = grid[i];
        covered.insert(grid[i+1]);
    }
    require(covered.size() == records.size() && end == (8u << 24), "CDF covers all remaining records once");

    // Reorder a line of points with two collapsed axes and verify the table
    // still references the original light snapshot, including the exact set.
    for (u32 i=0; i<records.size(); ++i) records[i].position_range.x = 5.f - float(i);
    Words spatial{42};
    AppendWorldLightSampling(spatial, records, 13);
    require(std::equal(grid.begin(), grid.begin()+6, spatial.begin()) && spatial.back()==0 &&
            spatial[7]==11 && spatial[spatial.size()-2]==(8u<<24), "spatial proposal order and endpoints");

    for (auto& r : records) {
        r.identity[3] = 1;
        r.color_intensity.w = 2.f;
    }
    records[12].color_intensity.w = 12.f;
    records[12].identity[2] = 1;
    Words simple{42};
    auto group = AppendWorldLightSampling(simple, records, 13);
    require(group.common_power == 2.f && group.unshadowed, "exclude the shadowed hero from the proposal");
    require(group.uniform_step != 0, "uniform proposal uses direct lookup");
    const u32 step = group.uniform_step - 1u;
    u32 previous = 0;
    for (u32 k = 1; k <= 11; ++k) {
        const u32 width = simple[6] + u32(((k * step) & 0xffffffu) < step);
        const u32 end = simple[6 + (k - 1u) * 2u];
        require(end - previous == width, "uniform proposal preserves quantized interval weights");
        previous = end;
    }
    records[3].identity[2] = 1;
    records[4].identity[3] = 0;
    Words mixed{42};
    group = AppendWorldLightSampling(mixed, records, 13);
    require(group.common_power == 0.f && !group.unshadowed && group.uniform_step == 0, "mixed units and shadow owners use general lighting");
}

void edgeCases() {
    auto lights=lamps({65,false,false,true},0);
    const auto original=snapshot(lights);
    const auto box=bounds(65);
    const auto w=BuildWorldLightGrid(box,original,32);
    validate(w,65,32);
    const auto markerQuery=lookup(w,65,panel);
    require(original[64].identity[0]==marker && compare(original,w,panel,markerQuery)==1 &&
            supports(original.back(),panel), "the 65th record must be the only supported lamp");
    for (u32 seed : {17u,31u,53u}) {
        std::mt19937 gen(seed);
        std::shuffle(lights.begin(),lights.end(),gen);
        auto reordered=snapshot(lights);
        require(digest(original)==digest(reordered) && BuildWorldLightGrid(box,reordered,32)==w,
                "canonical input order changed");
    }
    lights=lamps({65,true,false,true},0);
    for (u32 i=0; i<64; ++i) lights[i].intensity=0;
    auto sole=snapshot(lights);
    auto tiny=BuildWorldLightGrid(box,sole,1);
    validate(tiny,65,1);
    const auto q=lookup(tiny,65,panel);
    require(q.route==Route::Overflow && q.count==65 && compare(sole,tiny,panel,q)==1,
            "capacity-one overflow lost the sole active light");
    lights[64].intensity=0;
    const auto dark=snapshot(lights);
    require(compare(dark,tiny,panel,q)==0,"extinguished light still active");
    lights[64].intensity=100;
    lights[64].entityId=id::new_generation(marker);
    const auto reused=snapshot(lights);
    require(id::index(reused.back().identity[0])==id::index(marker) &&
            reused.back().identity[0]!=marker && digest(reused)!=digest(sole), "recycled entity lost generation");
    const auto replaced=BuildWorldLightGrid(box,reused,1);
    require(compare(reused,replaced,panel,lookup(replaced,65,panel))==1,"new generation missing");
    lights[64].entityId=lights[0].entityId;
    rejected([&]{snapshot(lights);});
    lights[64].entityId=id::invalid_id;
    rejected([&]{snapshot(lights);});

    auto invalid=lamps({2,false,false,false},0);
    invalid[0].type=LightType::Area;
    invalid[0].widthMeters=0.f;
    invalid[1].type=static_cast<LightType>(99);
    require(PackWorldLights({invalid.data(),invalid.size()},1.f).empty(), "invalid emitter survived packing");
    require(PackWorldLights({},1.f).empty(), "empty snapshot contains lights");

    for (u32 n : {1u,2u,32u,33u,256u,257u}) {
        const auto packed=snapshot(lamps({n,true,false,false},0));
        for (u32 cap : {1u,32u,256u}) {
            const auto table=BuildWorldLightGrid(bounds(n),packed,cap);
            validate(table,n,cap);
            const auto selected=lookup(table,n,panel);
            require(selected.route==(n>cap ? Route::Overflow : Route::Grid) &&
                    compare(packed,table,panel,selected)==n,"wrong capacity boundary");
        }
    }

    auto mixed=lamps({5,true,false,false},0);
    mixed[0].type=LightType::Directional;
    mixed[1].range=0;
    mixed[2].range=-1;
    mixed[3].type=LightType::Area;
    mixed[3].widthMeters=24.f;
    mixed[3].heightMeters=1.f;
    mixed[3].range=.5f;
    mixed[4].type=LightType::Spot;
    mixed[4].range=2.f;
    mixed[4].position={0.f,0.f,0.f};
    const auto m=snapshot(mixed);
    const auto table=BuildWorldLightGrid(box,m,32);
    validate(table,5,32);
    const Point edge{10.25f,1.5f,.1f};
    require(compare(m,table,edge,lookup(table,5,edge))==4,"rectangle edge or unbounded source missed");
    require(!supports(m.back(),{2.f,0,0}) && supports(m.back(),{std::nextafter(2.f,0.f),0,0}),
            "range must be half-open");
    require(lookup({},5,panel).route==Route::NoTable && lookup(table,6,panel).route==Route::NoTable,
            "missing or stale table did not choose exhaustive lookup");
    auto damaged=table; damaged[0]=0;
    require(lookup(damaged,5,panel).route==Route::NoTable &&
            compare(m,damaged,edge,lookup(damaged,5,edge))==4 &&
            compare(m,{},edge,lookup({},5,edge))==4,"bad or missing table must execute the full scan");
    damaged=table; damaged[header]=~0u;
    rejected([&]{validate(damaged,5,32);});
    damaged=table; damaged[start]=5;
    rejected([&]{validate(damaged,5,32);});
    damaged=table; damaged[start+1]=damaged[start];
    rejected([&]{validate(damaged,5,32);});
    damaged=table; damaged.pop_back();
    rejected([&]{validate(damaged,5,32);});

    auto distantBounds=box;
    distantBounds[0].bounds_center={121.221146f,0,0};
    distantBounds[1].bounds_center={53549.36f,0,0};
    auto one=lamps({1,false,false,false},0);
    one[0].position={46870.84765625f,.001f,0.f};
    one[0].range=.002f;
    auto distant=snapshot(one);
    const auto big=BuildWorldLightGrid(distantBounds,distant,32);
    validate(big,1,32);
    const Point receiver{46870.84765625f,0,0};
    require(compare(distant,big,receiver,lookup(big,1,receiver))==1,"rounded large coordinate missed");
    distantBounds[0].bounds_radius=-1.f;
    require(BuildWorldLightGrid(distantBounds,distant,32).empty(),"negative radius must reject grid");
    distantBounds[0].bounds_radius=0.f;
    distantBounds[0].bounds_center.x=std::bit_cast<float>(0x7fc00000u);
    require(BuildWorldLightGrid(distantBounds,distant,32).empty() && BuildWorldLightGrid({},distant,32).empty(),
            "invalid receiver geometry must reject grid");
}

template<class Values>
u32 percentile(Values& v, u32 percent) {
    std::sort(v.begin(),v.end());
    return v[(v.size()*percent+99)/100-1];
}

struct Observations {
    Words candidates, overlap;
    u32 inGridOverflow{}, outside{}, fullTests{}, tested{}, supported{};
    void probe(const Records& records, const Words& w, Point p) {
        const auto list=lookup(w,u32(records.size()),p);
        require(list.route!=Route::NoTable,"unexpected missing grid");
        const auto hits=compare(records,w,p,list);
        if (list.route==Route::Outside) {
            ++outside;
            require(list.count==records.size(),"outside receiver truncated");
        } else {
            candidates.push_back(list.count);
            overlap.push_back(hits);
            inGridOverflow+=u32(list.route==Route::Overflow);
        }
        fullTests+=u32(records.size());
        tested+=list.count;
        supported+=hits;
    }
};

Observations observe(const Records& records, const Words& w, bool cut, bool thorough) {
    Observations stats;
    // Both named panel positions remain receivers, even when the view changes.
    stats.probe(records,w,panel);
    stats.probe(records,w,{20.f,1.f,-.2f});
    stats.probe(records,w,cut ? Point{20.25f,1.f,-.2f} : Point{-1.25f,1.5f,1.9f});
    stats.probe(records,w,{-100.f,-100.f,0.f});
    stats.probe(records,w,{200.f,20.f,800.f});
    require(stats.outside==2,"outside fallback was not taken twice");
    if (!thorough) return stats;
    // Query one interior point per cell, and a known in-range point near 32
    // uniformly spaced sources. Counts describe these probes, never GPU pixels.
    for (u32 cell=0; cell<cells; ++cell) {
        Point p{};
        for (u32 axis=0, stride=1; axis<3; ++axis,stride*=side)
            p[axis]=std::bit_cast<float>(w[4+axis]) + (float((cell/stride)%side)+.5f) /
                    std::bit_cast<float>(w[8+axis]);
        stats.probe(records,w,p);
    }
    require(stats.inGridOverflow>=w[11],"not all overflowing cells executed a full scan");
    for (size_t i=0; i<std::min<size_t>(32,records.size()); ++i) {
        const auto& v=records[(i*records.size())/std::min<size_t>(32,records.size())].position_range;
        stats.probe(records,w,{v.x,v.y,v.z+.25f});
    }
    require(stats.outside==2,"unexpected probe outside fixture bounds");
    return stats;
}

// A file accepted by TestVulkanSponzaRenderGraph / run_room.py. Only point
// lights are emitted. The JSONL also records the synthetic receiver bounds.
void writeFixture(const fs::path& file, const Lights& lights) {
    std::ofstream out(file);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    out << "world-lights-v1\n" << std::setprecision(std::numeric_limits<float>::max_digits10);
    for (const auto& l : lights)
        out << l.entityId << " 1 " << l.position.x << ' ' << l.position.y << ' ' << l.position.z
            << " 0 0 1 " << l.color.x << ' ' << l.color.y << ' ' << l.color.z << ' '
            << l.intensity << ' ' << l.range << " 1 0 " << int(l.castShadow) << '\n';
    out.close();
}

void run(Scenario scene, u32 samples, const fs::path& folder, bool exportLights, std::ostream& trace) {
    const auto box=bounds(scene.count);
    Records previous;
    Words priorTable;
    std::string fixture;
    for (u32 frame=0; frame<(samples ? 8u : 2u); ++frame) {
        const auto lights=lamps(scene,frame);
        const auto records=snapshot(lights);
        u32 shadows=0, moved=0;
        for (size_t i=0; i<records.size(); ++i) {
            const auto& l=records[i];
            require(l.identity[0]==lights[i].entityId && l.identity[1]==1 &&
                    l.identity[2]==u32(lights[i].castShadow) && l.identity[3]==1 &&
                    l.position_range.w==lights[i].range, "packed light differs from fixture");
            shadows+=l.identity[2];
            if (frame) moved+=u32(l.position_range.x!=previous[i].position_range.x);
        }
        require(shadows==(scene.multi ? 1+(scene.count+2)/4 : 1),"unexpected authored shadow count");
        require(moved==(scene.moving && frame && frame!=4 ? (scene.count+3)/4 : 0),"incorrect motion");
        const bool changed=!frame || std::memcmp(previous.data(),records.data(),records.size()*sizeof(WorldLightRecord));
        require(changed==(!frame || moved!=0),"camera cut changed the light snapshot");
        auto w=BuildWorldLightGrid(box,records,32);
        validate(w,scene.count,32);
        if (!changed) require(w==priorTable,"unchanged scene produced different WLG1 table");
        auto stats=observe(records,w,frame>=4,samples!=0);
        if (scene.dense && scene.count>32) require(stats.inGridOverflow>0,"missing dense overflow");
        if (!samples) { previous=records; priorTable=std::move(w); continue; }
        if (changed && exportLights) {
            fixture=std::to_string(digest(records))+".txt";
            if (!fs::exists(folder/fixture)) writeFixture(folder/fixture, lights);
        }
        std::vector<std::int64_t> ns;
        ns.reserve(samples);
        for (u32 repeat=0; repeat<samples; ++repeat) {
            const auto before=std::chrono::steady_clock::now();
            const auto measured=BuildWorldLightGrid(box,records,32);
            const auto after=std::chrono::steady_clock::now();
            const auto elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(after-before).count();
            require(elapsed>0 && measured==w,"invalid build measurement or nondeterministic WLG1 bytes");
            ns.push_back(elapsed);
        }
        trace << "{\"frame\":" << frame << ",\"count\":" << scene.count
              << ",\"layout\":\"" << (scene.dense ? "dense" : "sparse") << "\",\"motion\":\""
              << (scene.moving ? "moving" : "static") << "\",\"shadow_mode\":\"" << (scene.multi ? "multi" : "single")
              << "\",\"shadow_flags\":" << shadows << ",\"moved\":" << moved
              << ",\"camera\":" << (frame>=4 ? "[20,1,-1.3,0,90]" : "[-1.5,1.5,-1.3,0,90]")
              << ",\"camera_cut\":" << (frame==4) << ",\"records_changed\":" << changed
              << ",\"grid_default_enabled_by_count\":" << (scene.count>=8)
              << ",\"range_m\":[" << (scene.dense || scene.count==1 ? 8.f : .6f) << ",8]"
              << ",\"instance_centres\":[[-6,-3,-6],[54,7," << box[1].bounds_center.z << "]]"
              << ",\"fixture\":\"" << fixture << "\",\"record_fnv64\":\"" << digest(records)
              << "\",\"grid_fnv64\":\"" << digest(w) << "\",\"record_bytes\":" << records.size()*sizeof(WorldLightRecord)
              << ",\"grid_bytes\":" << w.size()*sizeof(u32) << ",\"capacity\":32,\"cells\":512"
              << ",\"overflow_cells\":" << w[11] << ",\"max_stored\":" << w[12] << ",\"entries\":" << w[13]
              << ",\"in_grid_queries\":" << stats.candidates.size() << ",\"overflow_queries\":" << stats.inGridOverflow
              << ",\"outside_queries\":" << stats.outside << ",\"full_tests\":" << stats.fullTests
              << ",\"candidate_tests\":" << stats.tested << ",\"supported\":" << stats.supported
              << ",\"candidate_p50\":" << percentile(stats.candidates,50) << ",\"candidate_p95\":" << percentile(stats.candidates,95)
              << ",\"candidate_max\":" << stats.candidates.back() << ",\"overlap_p50\":" << percentile(stats.overlap,50)
              << ",\"overlap_p95\":" << percentile(stats.overlap,95) << ",\"overlap_max\":" << stats.overlap.back()
              << ",\"build_ns\":[";
        for (size_t i=0; i<ns.size(); ++i) trace << (i ? "," : "") << ns[i];
        trace << "]}\n";
        trace.flush();
        previous=records;
        priorTable=std::move(w);
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        u32 samples=0;
        fs::path folder;
        std::ofstream trace;
        if (argc!=1) {
            require((argc==3 || (argc==4 && std::string_view(argv[3])=="--fixtures")),
                    "usage: TestWorldLightGrid [new-output-directory samples-per-frame [--fixtures]]");
            const auto* end=argv[2]+std::strlen(argv[2]);
            const auto parsed=std::from_chars(argv[2],end,samples);
            require(parsed.ec==std::errc{} && parsed.ptr==end && samples>=1 && samples<=256,
                    "samples must be 1..256");
            folder=argv[1];
            require(fs::create_directories(folder),"use a new output directory");
            trace.exceptions(std::ios::badbit|std::ios::failbit);
            trace.open(folder/"frames.jsonl");
            trace << std::boolalpha;
        }
        dawnLightFileCases();
        edgeCases();
        samplingCases();
        for (u32 count : {1u,8u,64u,65u,256u,1000u,10000u})
            for (bool dense : {false,true})
                for (bool moving : {false,true})
                    for (bool multi : {false,true}) {
                        if ((multi && count==1) || (!samples && (multi || !moving))) continue;
                        run({count,dense,moving,multi},samples,folder,argc==4,trace);
                    }
        if (samples) trace.close();
        std::cout << "PASS CPU WLG1 coverage and fallback\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL CPU WLG1: " << e.what() << '\n';
        return 1;
    }
}
