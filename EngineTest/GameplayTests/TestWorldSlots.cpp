#include "../../Tools/PrimalPlayer/WorldSession.h"
#include <chrono>
#include <cstdio>
#include <thread>
#ifndef _WIN32
#include <sys/wait.h>
#endif

namespace w = prism::player::world;
namespace fs = std::filesystem;

void require(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr,"TestWorldSlots failed: %s\n",what); std::exit(1); }
}

int main() {
    float motor[] = {2,0,3, 1,0,0,0,0};
    require(w::canCapturePhysics(false, false), "static world");
    require(!w::canCapturePhysics(false, true), "ordinary box character is not reconstructible");
    require(!w::canCapturePhysics(true, true, motor), "solver state still blocks capsule capture");
    require(w::canCapturePhysics(false, true, motor, true), "stationary checkpoint");
    motor[6] = 1;
    require(!w::canCapturePhysics(false, true, motor, true), "pressing against a wall is not stationary");
    require(w::canCapturePhysics(false, true, motor), "portal accepts walking");
    motor[3] = 0;
    require(!w::canCapturePhysics(false, true, motor), "airborne transfer cannot be reconstructed");

    const auto nonce=std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path dir=fs::temp_directory_path()/("primal-world-slots-"+std::to_string(nonce));
    fs::create_directories(dir);
    const auto file=dir/"one.sav";
    w::Package pkg; pkg.project="P"; pkg.entry="A"; pkg.scenes["A"]="a.scene";
    auto session=[&](uint64_t step) {
        w::Session s; s.project="P"; s.active="A"; s.step=step;
        auto& scene=s.scenes["A"]; scene.steps=step; scene.native="native"; scene.instances="prefabs";
        scene.poses["actor"]={1,2,3,0,0,0,1,1,1};
        return s;
    };
    auto revision=[](const std::string& bytes) { return w::SlotRevision{true,w::checksum(bytes)}; };
    auto read=[&](bool prev) {
        w::Session out; std::string err;
        require(w::readSlot(file,pkg,out,err,prev),"read requested revision");
        return out.step;
    };
    const auto a=w::encode(session(1)), b=w::encode(session(2)), c=w::encode(session(3)), d=w::encode(session(4));
    std::string err;
    require(w::writeSlot(file,pkg,a,{},err),"first commit");
    require(w::writeSlot(file,pkg,b,revision(a),err),"second commit");
    require(read(false)==2 && read(true)==1,"current and previous");

    // Failure before primary rename: even after backup preparation, both of the
    // user-visible committed revisions remain unchanged.
    auto tmp=file; tmp+=".tmp";
    fs::create_directory(tmp);
    require(!w::writeSlot(file,pkg,c,revision(b),err),"injected temporary write failure");
    require(read(false)==2 && read(true)==1,"interrupted save preserved previous and current");
    fs::remove(tmp);

    // Simulate process death immediately after the primary commit, before the
    // final backup rotation. The prepared backup already matches that revision.
    require(w::replaceSlotFile(file,c,err),"simulate primary rename");
    require(read(false)==3 && read(true)==2,"recover previous from prepared backup");

    auto compete=[&](uint64_t step) {
        std::string error;
        return w::writeSlot(file,pkg,w::encode(session(step)),revision(c),error);
    };
#ifndef _WIN32
    const auto pid=fork();
    require(pid>=0,"fork competing player");
    if (pid==0) _exit(compete(4) ? 0 : 1);
    bool won=compete(5);
    int status{};
    require(waitpid(pid,&status,0)==pid && WIFEXITED(status),"writer process completed");
    require(won != (WEXITSTATUS(status)==0),"one process won compare-and-replace");
#else
    bool other=false;
    std::thread competitor([&] { other=compete(4); });
    bool won=compete(5); competitor.join();
    require(won!=other,"one writer won compare-and-replace");
#endif
    require(read(true)==3,"winner retained previous revision");
    w::Session out;
    const std::string damaged="truncated slot";
    require(w::replaceSlotFile(file,damaged,err),"inject damaged primary");
    require(!w::readSlot(file,pkg,out,err),"refuse damaged primary");
    require(read(true)==3,"last valid backup available");
    require(w::writeSlot(file,pkg,d,revision(damaged),err),"repair from recovered game");
    require(read(false)==4 && read(true)==3,"repair preserved valid backup");
    // A structurally valid container may fail project-specific migration. The
    // first save after an explicit backup recovery preserves the playable backup.
    auto incompatible=session(5);
    incompatible.scenes.at("A").native="incompatible-native-schema";
    auto incompatibleBytes=w::encode(incompatible);
    require(w::replaceSlotFile(file,incompatibleBytes,err),"inject incompatible native schema");
    require(w::writeSlot(file,pkg,d,revision(incompatibleBytes),err,true),"repair incompatible primary");
    require(read(true)==3,"repair retained explicitly chosen backup");
    fs::resize_file(file,w::MaxSlotBytes+1);
    w::SlotRevision oversized;
    require(!w::readSlot(file,pkg,out,err),"oversized primary rejected");
    require(w::readSlot(file,pkg,out,err,true,&oversized) && out.step==3,"recover oversized primary");
    require(w::writeSlot(file,pkg,d,oversized,err,true),"repair oversized primary");
    auto nan=session(9);
    nan.scenes.at("A").poses.at("actor")[0]=std::bit_cast<float>(0x7fc00000u);
    require(!w::writeSlot(file,pkg,w::encode(nan),revision(d),err),"reject nonfinite pose");
    require(read(false)==4,"failed validation retained slot");
    fs::remove_all(dir);
    std::puts("TestWorldSlots passed");
}
