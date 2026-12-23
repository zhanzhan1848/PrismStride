// Included by TestVTPagePool after the P6 VTEX reader and GPU oracle.
namespace p7 {
using namespace p6;
using graphics::vt::MemoryPressure;
constexpr std::string_view curves[] = {
    "gradual", "sudden", "oscillating", "recovery", "unsatisfiable", "no_budget"
};

// Keep integer rounding identical to Tools/RenderBaseline/p0_pressure.py.
// The analyzer independently reconstructs all inputs from that frozen source.
u64 budgetAt(std::string_view name, u32 i, u64 full) {
    const u64 high = full * 3 / 2, tight = full * 9 / 10;
    if (name == "no_budget") return 0;
    if (i < 60) return high;
    if (name == "gradual") return high - (high-tight) * std::min(i-60,240u) / 240;
    if (name == "oscillating") return full * 100 / (((i-60)/30)%2 ? 84 : 86);
    if (name == "unsatisfiable") return full / 2;
    if (name == "recovery" && i >= 240) return high;
    return tight;
}

struct Workload {
    RHIDeviceBase* device;
    Arch& arch;
    const std::vector<Frame>& path;
    PageSample& gpu;
    std::ostream& csv;
    u64 ticket = 0, block = 0;

    bool sample(PagedAtlas& pool, u64& checksum) {
        const auto table = snapshot(pool);
        const bool dx = device->GetPlatform() == RHIPlatform::D3D12;
        // Region uploads above are blocking, outside frame recording. Rotate
        // the D3D12 descriptor slots for this read only, after the previous fence.
        if (dx) CHECK_VT(device->TryBeginFrame());
        CHECK_VT(gpu.submit(pool.bindings(),table));
        pool.submitted(++ticket);
        CHECK_VT(verify(gpu,arch,table,checksum));
        if (dx) device->EndFrame();
        return true;
    }

    bool warm(PagedAtlas& pool) {
        CHECK_VT(pool.initialize(0));
        u64 sum;
        for (u32 i=0; i<10; ++i) {
            Batch batch;
            CHECK_VT(pool.update(path[90+i].requests,uploads));
            CHECK_VT(sample(pool,sum));
            pool.collect(ticket);
        }
        if (!block) block = blockBytes(device,pool.bindings()[0]);
        CHECK_VT(block && pool.resident() > 48 && pool.blockMask() == 15);
        for (auto h : pool.bindings()) CHECK_VT(blockBytes(device,h) == block);
        return true;
    }

    // One real A run feeds all six independent shadow states. B executes
    // only the selected curve. The second, immutable four-block pool forms
    // the critical working set and is sampled again after all actions.
    bool window(std::string_view mode, std::string_view name, u32 frames) {
        PagedAtlas pool(*device,root+1,side,[&](u32 p){ return arch.load(p); });
        CHECK_VT(warm(pool));
        BudgetProbe probe(device,pool.bindings()[0]);
        const bool shadow = mode == "shadow", walk = mode == "walk", live = mode == "live";
        MemoryPressure controller(4);
        std::array<MemoryPressure,6> observers{MemoryPressure(4),MemoryPressure(4),MemoryPressure(4),
                                               MemoryPressure(4),MemoryPressure(4),MemoryPressure(4)};
        const auto start = Clock::now();
        const u64 full = 8*block;
        for (u32 i=0; i<frames; ++i) {
            if (walk) std::this_thread::sleep_until(start+std::chrono::milliseconds(100*i));
            Batch refs;
            const auto tickStart = Clock::now();
            const auto os = probe.read();
            const u32 before = std::popcount(pool.blockMask());
            const u64 bytes = (4+before)*block;
            const u64 budget = live ? os.budget : budgetAt(name,i%600,full);
            const auto action = controller.step(live ? os.usage : bytes,budget,block,before);
            const u32 limit = shadow ? 4 : action.limit;
            const auto& frame = path[walk ? i%path.size() : 90+i%10];
            CHECK_VT(pool.update(frame.requests,uploads,limit));
            u64 checksum;
            CHECK_VT(sample(pool,checksum));
            const u64 last = pool.lastReadBeyond(limit);
            const u64 heapBefore = heapBytes(device);
            const u32 freed = std::popcount(pool.collect(ticket));
            const u64 heapAfter = heapBytes(device);
            const u64 returned = freed*block;
            CHECK_VT(!freed || (last && last <= ticket && heapBefore >= heapAfter + returned));
            const u32 blocks = std::popcount(pool.blockMask());
            const auto& c = pool.counts();
            CHECK_VT(blocks <= limit && c.uploads <= uploads);
            const u32 missing = std::count_if(frame.requests.begin(),frame.requests.end(),
                [&](u32 p){return !pool.table()[2*p];});
            u32 generation = 0;
            for (u32 p=0; p<=root; ++p) generation = std::max(generation,pool.table()[2*p+1]);
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-tickStart).count();
            auto emit = [&](std::string_view curve, u64 input, MemoryPressure::Decision d) {
                csv << mode << ',' << curve << ',' << i << ',' << ticket << ',' << frame.pose << ','
                    << os.source << ',' << os.heap << ',' << os.usage << ',' << os.budget << ','
                    << os.nonLocalUsage << ',' << os.nonLocalBudget << ',' << block << ',' << input << ','
                    << bytes << ',' << (4+blocks)*block << ',' << limit << ',' << d.limit << ',' << d.expected
                    << ',' << returned << ',' << last << ',' << ticket << ',' << blocks << ',' << c.uploads
                    << ',' << c.reloads << ',' << c.migrations << ',' << frame.requests.size() << ','
                    << missing << ',' << checksum << ',' << generation << ',' << elapsed
                    << ',' << heapBefore << ',' << heapAfter << '\n';
            };
            if (shadow) {
                CHECK_VT(!freed && blocks == 4 && !missing);
                for (u32 j=0; j<std::size(curves); ++j) {
                    const auto b = budgetAt(curves[j],i,full);
                    emit(curves[j],b,observers[j].step(bytes,b,block,before));
                }
            } else emit(name,budget,action);
            if (i%30==0) csv.flush();
        }
        if (walk) std::this_thread::sleep_until(start+std::chrono::seconds(600));
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now()-start).count();
        PRIMAL_LOG_STREAM(Info,"VT") << "[P7Window] mode=" << mode.data() << " curve=" << name.data() << " frames=" << frames
            << " wall_ms=" << elapsed << " block_bytes=" << block;
        return true;
    }

    bool run(std::string_view option) {
        PagedAtlas fixed(*device,root+1,side,[&](u32 p){ return arch.load(p); });
        CHECK_VT(warm(fixed));
        u64 first, after;
        CHECK_VT(sample(fixed,first));
        if (option == "--pool") {
            CHECK_VT(window("pool","recovery",600));
        } else if (option == "--walk") {
            CHECK_VT(window("walk","recovery",6000));
        } else {
            CHECK_VT(window("live","observed",120));
            CHECK_VT(window("shadow","no_budget",600));
            for (auto name : curves) CHECK_VT(window("active",name,600));
        }
        CHECK_VT(sample(fixed,after) && after == first);
        PRIMAL_LOG_STREAM(Info,"VT") << "[P7Done] critical_checksum=" << after
            << " completed=" << ticket << " option=" << option.data();
        return csv.good();
    }
};

// A suspended host must not spend its recovery cooldown. Drain and retire
// the old device normally, then recreate from the immutable asset. This test
// does not inject a driver fault or simulate recovery from a failed fence.
bool resume(Workload& w, bool fresh, u64& rootHash, u64& fullHash) {
    PagedAtlas pool(*w.device, root+1, side, [&](u32 p){ return w.arch.load(p); });
    CHECK_VT(pool.initialize(0));
    BudgetProbe probe(w.device, pool.bindings()[0]);
    const auto b = blockBytes(w.device, pool.bindings()[0]);
    CHECK_VT(b && pool.blockMask() == 15);
    if (fresh) {
        CHECK_VT(w.sample(pool, rootHash));
        pool.collect(w.ticket);
        for (u32 i=0; i<8; ++i) {
            CHECK_VT(pool.update(w.path[90].requests, uploads));
            CHECK_VT(w.sample(pool, fullHash));
            pool.collect(w.ticket);
        }
        w.csv << "resume,rebuild,8," << w.ticket << ',' << fullHash << ",0\n";
        PRIMAL_LOG_STREAM(Info,"VT") << "[P7Rebuilt] source=" << probe.read().source
            << " root=" << rootHash << " full=" << fullHash;
        return true;
    }
    const u64 high = 6*b;
    MemoryPressure gate(4);
    gate.step(4*b, high, b, 4);
    auto decision = gate.step(4*b, b/2, b, 4);
    CHECK_VT(decision.limit == 1 && decision.expected == 3*b);
    CHECK_VT(pool.update({}, uploads, decision.limit));
    CHECK_VT(w.sample(pool, rootHash));
    const auto before = heapBytes(w.device);
    CHECK_VT(pool.collect(0) == 0 && pool.collect(w.ticket) == 14);
    const auto after = heapBytes(w.device);
    CHECK_VT(before >= after + decision.expected && pool.blockMask() == 1);
    w.csv << "resume,cold,0," << w.ticket << ',' << rootHash << ',' << before-after << '\n';
    PlayerActivity activity;
    const auto pinned = snapshot(pool);
    CHECK_VT(activity.Set(PlayerActivity::Background, true));
    const auto advance = [&]() -> bool {
        if (PlayerActivity::Suspended(activity.Snapshot())) return true;
        const u32 n = std::popcount(pool.blockMask());
        decision = gate.step(n*b, high, b, n);
        CHECK_VT(pool.update(w.path[90].requests, uploads, decision.limit));
        CHECK_VT(w.sample(pool, fullHash));
        pool.collect(w.ticket);
        return true;
    };
    for (u32 i=0; i<300; ++i) CHECK_VT(advance());
    CHECK_VT(w.ticket == 1 && snapshot(pool) == pinned && activity.Set(PlayerActivity::Background, false));
    u64 restored;
    CHECK_VT(w.sample(pool, restored) && restored == rootHash);
    for (u32 i=1; i<=608; ++i) {
        Batch refs;
        CHECK_VT(advance());
        CHECK_VT(decision.limit == (i < 300 ? 1u : i < 600 ? 2u : 4u));
        if (i == 300 || i == 600 || i == 608)
            w.csv << "resume,foreground," << i << ',' << w.ticket << ',' << fullHash << ",0\n";
    }
    for (auto p : w.path[90].requests) CHECK_VT(pool.table()[2*p]);
    CHECK_VT(fullHash != rootHash);
    PRIMAL_LOG_STREAM(Info,"VT") << "[P7Resume] source=" << probe.read().source
        << " expected=" << 3*b << " returned=" << before-after
        << " root=" << rootHash << " full=" << fullHash << " recovery=300,600";
    return true;
}

bool lifecycle(const DeviceDesc& desc, char** argv) {
    Arch arch;
    std::vector<Frame> path;
    CHECK_VT(arch.open(argv[2]) && trajectory(argv[3],path));
    std::ofstream csv(argv[5]);
    csv << "mode,curve,frame,ticket,checksum,returned\n";
    u32 previous = 0;
    u64 firstRoot=0, firstFull=0;
    for (u32 i=0; i<2; ++i) {
        Batch refs;
        auto* device = CreateRHIDevice(desc);
        CHECK_VT(device);
        const u32 id = g_deviceManager.GetRegistrationId(device);
        PRIMAL_LOG_STREAM(Info,"VT") << "[P7Device] " << device->GetDeviceInfo().deviceName;
        PageSample gpu;
        Workload load{device,arch,path,gpu,csv};
        u64 base=0, full=0;
        const bool ok = id && id != previous && gpu.init(device,argv[4]) &&
                        resume(load, i != 0, base, full) && device->WaitIdleConfirmed() && !device->IsDeviceRemoved();
        gpu.shutdown();
        DestroyRHIDevice(device);
        CHECK_VT(ok && !g_deviceManager.GetDevice(id));
        if (i) CHECK_VT(base == firstRoot && full == firstFull);
        previous = id;
        firstRoot = base;
        firstFull = full;
        PRIMAL_LOG_STREAM(Info,"VT") << "[P7Drained] registration=" << id;
    }
    PRIMAL_LOG_STREAM(Info,"VT") << "[P7Done] option=--resume full=" << firstFull;
    return csv.good();
}

bool run(RHIDeviceBase* device, char** argv) {
    Arch arch;
    std::vector<Frame> frames;
    CHECK_VT(arch.open(argv[2]) && trajectory(argv[3],frames));
    std::ofstream csv(argv[5]);
    CHECK_VT(csv.good());
    csv << "mode,curve,frame,ticket,pose,source,heap,os_used,os_budget,nonlocal_used,nonlocal_budget,"
           "block_bytes,budget,usage,post,limit,proposal,expected,returned,last_read,completed,blocks,"
           "uploads,reloads,migrations,requests,fallback,checksum,generation,us,heap_before,heap_after\n";
    PRIMAL_LOG_STREAM(Info,"VT") << "[P7Device] " << device->GetDeviceInfo().deviceName;
    PageSample gpu;
    Workload load{device,arch,frames,gpu,csv};
    const bool passed = gpu.init(device,argv[4]) && load.run(argv[6]);
    gpu.shutdown();
    return passed;
}
} // namespace p7
