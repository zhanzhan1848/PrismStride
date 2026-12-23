// Real SVT feedback replay. Read every mip entry (including missing ones)
// on the GPU and compare the texel to the independently addressed host tile.
#include "Graphics/RHI/Core/RHIDeviceFactory.h"
#include "Graphics/VirtualTexture/PagedAtlas.h"
#include "Content/VTEXAsset.h"
#include "VTPageBacking.h"
#include "VTPageSample.h"
#include "VTBudgetProbe.h"
#include "Graphics/VirtualTexture/MemoryPressure.h"
#include <thread>
#include <algorithm>
#include <bit>
#include <chrono>
#include <fstream>
#include <numeric>
#include <string_view>

namespace p6 {
using namespace primal;
using graphics::vt::PagedAtlas;
using Clock = std::chrono::steady_clock;
constexpr u32 side = 136, root = 84, uploads = 8;
constexpr u32 origins[] = {0,64,80,84};

#define CHECK_VT(test) do { if (!(test)) { PRIMAL_LOG_STREAM(Error,"VT") << "[P6] failed " #test " at " << __LINE__; return false; } } while (false)

struct Arch {
    std::vector<u8> bytes;
    content::vtex_asset asset;
    std::vector<u32> tile = std::vector<u32>(side * side);

    bool open(const char* path) {
        std::ifstream f(path, std::ios::ate | std::ios::binary);
        CHECK_VT(f && f.tellg() > 0);
        bytes.resize(size_t(f.tellg()));
        CHECK_VT(f.seekg(0).read(reinterpret_cast<char*>(bytes.data()), bytes.size()));
        CHECK_VT(asset.initialize(bytes.data(), bytes.size()));
        const auto& h = asset.header();
        CHECK_VT(h.width == 1024 && h.height == 1024 && h.tile_size == 128 && h.border == 4 &&
                 h.avg_color == 0xff5d6a73u && asset.page_count() == 85 && !asset.uses_zlib() &&
                 h.bcn_format == content::vt::bcn_format::BC1_UNorm);
        for (u32 p = 0; p <= root; ++p) {
            const auto* page = asset.page(p);
            u64 size;
            CHECK_VT(page->mip < 4 && origins[page->mip] + (8u >> page->mip)*page->v_page_y + page->v_page_x == p);
            CHECK_VT(asset.tile_data(*page, false, size) && size == (side/4)*(side/4)*8);
        }
        return true;
    }

    // Decode the baker's BC1 segment to one common RGBA8 upload footprint.
    // This is not an ASTC-vs-BC memory or performance comparison.
    const u8* block(u32 page, u32 x, u32 y) const {
        u64 size;
        return asset.tile_data(*asset.page(page), false, size) + 8*((y/4)*(side/4)+x/4);
    }
    static u32 texel(const u8* b, u32 x, u32 y) {
        const u32 lo = b[0] | (u32(b[1]) << 8), hi = b[2] | (u32(b[3]) << 8);
        const u32 i = (b[4 + (y & 3)] >> (2*(x & 3))) & 3;
        if (lo <= hi && i == 3) return 0;
        auto channel = [&](u32 shift, u32 mask) {
            const u32 a = ((lo >> shift) & mask) * 255 / mask;
            const u32 c = ((hi >> shift) & mask) * 255 / mask;
            return i == 0 ? a : i == 1 ? c : lo <= hi ? (a+c)/2 :
                   i == 2 ? (2*a+c)/3 : (a+2*c)/3;
        };
        return 0xff000000u | channel(11,31) | (channel(5,63)<<8) | (channel(0,31)<<16);
    }
    const u32* load(u32 page) {
        for (u32 y=0; y<side; ++y)
            for (u32 x=0; x<side; ++x)
                tile[y*side+x] = texel(block(page,x,y), x, y);
        return tile.data();
    }
};

PageSample::Table snapshot(const PagedAtlas& pool) {
    PageSample::Table copy{};
    std::copy(pool.table().begin(), pool.table().end(), copy.begin());
    return copy;
}

bool verify(PageSample& gpu, const Arch& asset, const PageSample::Table& table, u64& checksum) {
    PageSample::Results result{};
    CHECK_VT(gpu.finish(result));
    CHECK_VT(table[2*root] == 1 && table[2*root+1] == 1);
    checksum = 14695981039346656037ull;
    for (u32 p=0; p<=root; ++p) {
        const auto& v = *asset.asset.page(p);
        // Independent global virtual texel coordinate, divided by the mip ratio.
        const u32 x = v.v_page_x*128 + 37, y = v.v_page_y*128 + 83;
        u32 m = v.mip, q = p;
        while (!table[2*q]) {
            ++m;
            const u32 shift = 7 + m - v.mip;
            q = origins[m] + (y >> shift)*(8 >> m) + (x >> shift);
        }
        const u32 u = 4 + ((x >> (m-v.mip)) % 128), w = 4 + ((y >> (m-v.mip)) % 128);
        const u32 color = Arch::texel(asset.block(q,u,w),u,w);
        const auto* out = result.data() + p*4;
        if (out[0] != color || out[1] != q || out[2]+1 != table[2*q] || out[3] != table[2*q+1]) {
            PRIMAL_LOG_STREAM(Error,"VT") << "[P6] page=" << p << " expected=" << color << "/" << q
                << "/" << table[2*q]-1 << "/" << table[2*q+1] << " actual=" << out[0] << "/" << out[1]
                << "/" << out[2] << "/" << out[3];
            return false;
        }
        checksum = (checksum ^ out[0]) * 1099511628211ull;
    }
    return true;
}

struct Frame {
    u32 pose{};
    std::vector<u32> requests;
};
bool trajectory(const char* trace, std::vector<Frame>& frames) {
    std::ifstream f(trace);
    u32 pose, mask[3];
    while (f >> std::dec >> pose >> std::hex >> mask[0] >> mask[1] >> mask[2]) {
        Frame frame{pose,{}};
        for (u32 p=0; p<=root; ++p)
            if (mask[p/32] & (1u << (p%32))) frame.requests.push_back(p);
        frames.push_back(std::move(frame));
    }
    CHECK_VT(frames.size() == 240);
    return true;
}

// Scope transient native references to the completed batch, not the process.
struct Batch {
#ifdef __APPLE__
    NS::AutoreleasePool* ns = NS::AutoreleasePool::alloc()->init();
    ~Batch() { ns->release(); }
#endif
};
bool replay(RHIDeviceBase* device, Arch& arch, const std::vector<Frame>& frames,
            PageSample& gpu, std::string_view route, std::ostream& csv) {
    const bool elastic = route != "fixed";
    PagedAtlas pool(*device, root+1, side, [&](u32 p){ return arch.load(p); });
    CHECK_VT(pool.initialize(elastic ? 30 : 0,device->GetDesc().enableSparse2D));
    const u64 bytes = blockBytes(device, pool.bindings()[0]);
    CHECK_VT(bytes);
    u32 peak = 0, releases = 0, observed = 0;
    u64 ticket = 0;
    for (const Frame& frame : frames) {
        const auto start = Clock::now();
        u64 checksum;
        u32 fallback = 0, published = 0;
        {
            Batch refs;
            CHECK_VT(pool.update(frame.requests, uploads));
            if (pool.counts().allocated) {
                for (auto handle : pool.bindings()) CHECK_VT(blockBytes(device, handle) == bytes);
            }
            auto table = snapshot(pool);
            for (u32 p : frame.requests) fallback += table[p*2] == 0;
            for (u32 p=0; p<=root; ++p) published = std::max(published,table[p*2+1]);
            CHECK_VT(gpu.submit(pool.bindings(), table));
            pool.submitted(++ticket);
            CHECK_VT(verify(gpu,arch,table,checksum));
        }
        const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
        const auto& c = pool.counts();
        CHECK_VT(c.uploads <= uploads);
        const u32 mask = pool.blockMask();
        peak = std::max(peak, u32(std::popcount(mask)));
        const auto before = heapBytes(device);
        const auto retireStart = Clock::now();
        const u32 freed = pool.collect(ticket);
        const auto retire = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-retireStart).count();
        const auto after = heapBytes(device);
        if (freed) {
            releases += c.returned;
            if (before >= after + c.returned * bytes) observed += c.returned;
            PRIMAL_LOG_STREAM(Info,"VT") << "[P6Return] completed=" << ticket << " freed_mask=" << freed
                << " bytes=" << c.returned*bytes << " heap_before=" << before << " heap_after=" << after;
        }
        const u32 live = std::popcount(pool.blockMask());
        csv << route << ',' << ticket << ',' << frame.pose << ',' << frame.requests.size()
            << ',' << c.hits << ',' << c.uploads << ',' << c.evictions << ',' << c.reloads << ',' << c.migrations
            << ',' << fallback << ',' << pool.resident() << ',' << live << ',' << published << ',' << checksum
            << ',' << live*bytes << ',' << c.returned*bytes << ',' << elapsed << ',' << c.allocated << ',' << retire << ',';
        for (u32 p : frame.requests) if (!pool.table()[2*p]) csv << p << ' ';
        csv << '\n';
    }
    const u32 low = std::popcount(pool.blockMask());
    PRIMAL_LOG_STREAM(Info,"VT") << "[P6Route] elastic=" << elastic << " frames=" << ticket
        << " block_bytes=" << bytes << " peak=" << peak << " low=" << low << " released=" << releases
        << " heap_confirmed=" << observed;
    if (route == "cycle") CHECK_VT(releases >= 4);
    if (elastic) CHECK_VT(peak >= 3 && low < peak && releases && observed == releases);
    else CHECK_VT(peak == 4 && low == 4 && !releases);
    return true;
}

bool overlap(RHIDeviceBase* device, Arch& arch, PageSample& a, PageSample& b) {
    PagedAtlas pool(*device, root+1, side, [&](u32 p){ return arch.load(p); });
    CHECK_VT(pool.initialize(30,device->GetDesc().enableSparse2D));
    std::vector<u32> all(85);
    std::iota(all.begin(),all.end(),0);
    for (int i=0; i<8; ++i) CHECK_VT(pool.update(all, uploads));
    constexpr u32 victim = 16; // distinct payload, ancestor and replacement texels
    CHECK_VT(pool.resident()==64 && pool.table()[2*victim] && !pool.table()[2*63]);

    // A remains outstanding from the owner's perspective. Revoke page 16
    // and a complete block, attempt a conflicting upload, then submit B.
    const auto old = snapshot(pool);
    CHECK_VT(a.submit(pool.bindings(),old));
    pool.submitted(1);
    pool.unmap(victim);
    for (u32 p=47; p<=62; ++p) pool.unmap(p);
    pool.unmap(root);
    CHECK_VT(!pool.collect(0) && pool.blockMask()==15);
    CHECK_VT(pool.update({63},1) && !pool.counts().uploads);
    const auto missing = snapshot(pool);
    CHECK_VT(!missing[2*victim] && !missing[126] && missing[168]);
    CHECK_VT(b.submit(pool.bindings(),missing));
    pool.submitted(2);
    u64 first, absent, second, again;
    CHECK_VT(verify(a,arch,old,first));
    CHECK_VT(pool.collect(1)==8);
    CHECK_VT(verify(b,arch,missing,absent));
    pool.collect(2);
    CHECK_VT(pool.update({63},1));
    auto changed = snapshot(pool);
    CHECK_VT(changed[126]==old[2*victim] && changed[127]>old[2*victim+1]);
    CHECK_VT(a.submit(pool.bindings(),changed));
    pool.submitted(3);
    CHECK_VT(verify(a,arch,changed,second));
    pool.collect(3);
    pool.unmap(63);
    CHECK_VT(pool.update({victim},1) && pool.counts().reloads==1);
    auto revisit = snapshot(pool);
    CHECK_VT(revisit[2*victim]==old[2*victim] && revisit[2*victim+1]>changed[127]);
    CHECK_VT(b.submit(pool.bindings(),revisit));
    pool.submitted(4);
    CHECK_VT(verify(b,arch,revisit,again));
    pool.collect(4);
    CHECK_VT(absent != again && absent != second);
    PRIMAL_LOG_STREAM(Info,"VT") << "[P6Overlap] oldest=1 revoke_completed=0 release_completed=1 slot=" << old[2*victim]-1
        << " generations=" << old[2*victim+1] << "," << changed[127] << "," << revisit[2*victim+1]
        << " checksums=" << first << "," << absent << "," << second << "," << again
        << " requests=85 capacity=64 pinned=1";
    return true;
}

// Re-enter the largest pose after collecting whole blocks. Retain the same
// upload budget and retirement age while alternating two short view windows.
bool cycle(RHIDeviceBase* device, Arch& arch, const std::vector<Frame>& frames,
           PageSample& gpu, std::ostream& csv) {
    std::vector<Frame> path;
    for (int i=0; i<2; ++i) {
        path.insert(path.end(),frames.begin()+90,frames.begin()+100);
        path.insert(path.end(),frames.begin()+150,frames.begin()+185);
    }
    return replay(device,arch,path,gpu,"cycle",csv);
}

bool run(RHIDeviceBase* device, char** argv, bool cycleOnly) {
    Arch arch;
    std::vector<Frame> frames;
    CHECK_VT(arch.open(argv[2]) && trajectory(argv[3],frames));
    std::ofstream csv(argv[5]);
    CHECK_VT(csv.good());
    csv << "route,ticket,pose,requests,hits,uploads,evictions,reloads,migrations,fallback,resident,blocks,"
           "generation,checksum,committed,returned,read_us,allocations,retire_us,missing\n";
    PRIMAL_LOG_STREAM(Info,"VT") << "[P6Device] " << device->GetDeviceInfo().deviceName;
    const bool eligible = capabilities(device);
    const bool tiled = device->GetDesc().enableSparse2D;
    CHECK_VT(!tiled || eligible);
    PageSample a,b;
    const bool passed = a.init(device,argv[4]) && b.init(device,argv[4]) &&
        (cycleOnly || tiled || replay(device,arch,frames,a,"fixed",csv)) &&
        (cycleOnly || replay(device,arch,frames,a,"elastic",csv)) &&
        (!(cycleOnly || tiled) || cycle(device,arch,frames,a,csv)) &&
        overlap(device,arch,a,b);
    a.shutdown();
    b.shutdown();
    return passed && csv.good();
}
} // namespace p6

#include "../../Tools/PrimalPlayer/PlayerActivity.h"
#include "VTPressure.inl"

int main(int argc, char** argv) {
    using namespace primal::graphics::rhi;
    const bool cycleOnly = argc == 7 && std::string_view(argv[6]) == "--cycle";
    const bool tiled = argc == 7 && std::string_view(argv[6]) == "--tiled";
    const std::string_view option = argc == 7 ? argv[6] : "";
    const bool pressure = option == "--pressure" || option == "--walk" || option == "--pool";
    if (argc != 6 && !cycleOnly && !tiled && !pressure && option != "--resume") return 2;
    p6::Batch refs;
    DeviceDesc desc{};
    std::string_view api = argv[1];
    if (api == "vulkan") desc.platform = RHIPlatform::Vulkan;
    else if (api == "metal") desc.platform = RHIPlatform::Metal;
    else if (api == "d3d12") desc.platform = RHIPlatform::D3D12;
    else return 2;
    desc.enableSparse2D = tiled;
    desc.enableDebug = desc.enableValidation = true;
    if (option == "--resume") return p7::lifecycle(desc,argv) ? 0 : 1;
    auto* device = CreateRHIDevice(desc);
    if (!device) return 2;
    const bool ok = pressure ? p7::run(device,argv) : p6::run(device,argv,cycleOnly);
    DestroyRHIDevice(device);
    return ok ? 0 : 1;
}
