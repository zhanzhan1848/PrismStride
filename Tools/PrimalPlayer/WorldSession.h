#pragma once

#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <cerrno>
#include <unistd.h>
#endif

namespace prism::player::world {
namespace fs = std::filesystem;

inline bool safeKey(const std::string& key) {
    return !key.empty() && key.size() <= 128 && key.find_first_not_of(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_") == key.npos;
}

struct Package {
    std::string project, entry;
    std::map<std::string, std::string> scenes, prefabs, prefabNames;
    bool read(const fs::path& file, std::string& error) {
        std::ifstream input(file);
        std::string line;
        if (!std::getline(input, line) || (line != "# primal-runtime-world v1" && line != "# primal-runtime-world v1\r")) {
            error = "unsupported or missing world manifest: " + file.string(); return false;
        }
        while (std::getline(input, line)) {
            std::istringstream row(line);
            std::string kind, id, path, name, extra;
            if (!(row >> kind) || kind[0] == '#') continue;
            if (!(row >> id) || !safeKey(id)) { error = "invalid world identity: " + line; return false; }
            if (kind == "project" && project.empty()) project = id;
            else if (kind == "entry" && entry.empty()) entry = id;
            else if (kind == "scene" || kind == "prefab") {
                if (!(row >> std::quoted(path))) { error = "missing package path: " + line; return false; }
                fs::path rel = fs::u8path(path).lexically_normal();
                if (rel.empty() || rel.has_root_path() || *rel.begin() == "..") { error = "invalid package path: " + path; return false; }
                auto& table = kind == "scene" ? scenes : prefabs;
                if (!table.emplace(id, (file.parent_path() / rel).string()).second) { error = "duplicate identity: " + id; return false; }
                if (kind == "prefab" && row >> std::quoted(name)) {
                    if (!prefabNames.emplace(name, id).second) prefabNames[name].clear(); // ambiguous aliases require the GUID
                }
            } else { error = "unexpected manifest row: " + line; return false; }
            if (row >> extra) { error = "unexpected manifest field: " + line; return false; }
        }
        if (input.bad() || project.empty() || !scenes.count(entry)) { error = "invalid project or entry scene"; return false; }
        return true;
    }
};

// Only a grounded, foot-anchored motor has a reconstruction contract. The
// packaged Player's dynamic box still requires its unsaved solver state.
inline bool canCapturePhysics(bool requiresSolver, bool hasCharacter, const float* motor = nullptr,
                              bool checkpoint = false) {
    if (requiresSolver) return false;
    if (!hasCharacter) return true;
    if (!motor || !motor[3]) return false; // PhysicsCharacterGetEntityState: grounded
    return !checkpoint || (motor[4] < 0.01f && motor[6] == 0 && motor[7] == 0);
}

struct Snapshot {
    uint64_t steps{};
    int sequenceFrame{-1};
    std::map<std::string, std::array<float,9>> poses;
    std::string native, instances;
};
struct Session {
    std::string project, active;
    uint64_t step{};
    std::map<std::string, Snapshot> scenes;
};

// Length-prefixed little-endian fields keep script bytes opaque, including embedded NULs.
constexpr size_t MaxSlotBytes = 64u << 20;
inline void number(std::string& out, uint64_t n) {
    for (int i=0; i<8; ++i) { out.push_back(static_cast<char>(n & 255)); n >>= 8; }
}
inline void field(std::string& out, const std::string& value) { number(out, value.size()); out += value; }
inline uint64_t checksum(std::string_view bytes) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char b : bytes) { h ^= b; h *= 1099511628211ull; }
    return h;
}
class Reader {
    std::string_view remaining;
public:
    explicit Reader(std::string_view bytes) : remaining(bytes) {}
    bool integer(uint64_t& out) {
        if (remaining.size()<8) return false;
        out=0;
        for (unsigned i=0;i<8;++i) out |= uint64_t(static_cast<unsigned char>(remaining[i])) << (8*i);
        remaining.remove_prefix(8); return true;
    }
    bool string(std::string& out, size_t max = MaxSlotBytes) {
        uint64_t n;
        if (!integer(n) || n>remaining.size() || n>max) return false;
        out.assign(remaining.substr(0,n)); remaining.remove_prefix(n); return true;
    }
    bool done() const { return remaining.empty(); }
};
inline std::string encode(const Session& s) {
    std::string data = "PRIMALS1";
    field(data,s.project); field(data,s.active); number(data,s.step); number(data,s.scenes.size());
    for (const auto& [id, snap] : s.scenes) {
        field(data,id); number(data,snap.steps); number(data,static_cast<uint64_t>(int64_t(snap.sequenceFrame)+1));
        field(data,snap.native); field(data,snap.instances); number(data,snap.poses.size());
        for (const auto& [entity,trs] : snap.poses) {
            field(data,entity);
            for (float v : trs) number(data,std::bit_cast<uint32_t>(v));
        }
    }
    number(data,checksum(data)); return data;
}
inline bool decode(std::string_view bytes, const Package& package, Session& out) {
    if (bytes.size()<16 || !bytes.starts_with("PRIMALS1")) return false;
    uint64_t sum;
    Reader tail(bytes.substr(bytes.size()-8));
    if (!tail.integer(sum) || sum!=checksum(bytes.substr(0,bytes.size()-8))) return false;
    Reader reader(bytes.substr(8,bytes.size()-16)); Session candidate;
    uint64_t count;
    if (!reader.string(candidate.project,128) || candidate.project!=package.project || !reader.string(candidate.active,128)
        || !reader.integer(candidate.step) || !reader.integer(count) || count>package.scenes.size()) return false;
    for (uint64_t i=0;i<count;++i) {
        std::string id; Snapshot snap; uint64_t frame, entities;
        if (!reader.string(id,128) || !package.scenes.count(id) || !reader.integer(snap.steps) || snap.steps>candidate.step
            || !reader.integer(frame) || frame>uint64_t(INT32_MAX)+1 || !reader.string(snap.native) || snap.native.empty()
            || !reader.string(snap.instances) || !reader.integer(entities) || entities>1000000) return false;
        snap.sequenceFrame=static_cast<int>(int64_t(frame)-1);
        for (uint64_t e=0;e<entities;++e) {
            std::string key; std::array<float,9> trs{};
            if (!reader.string(key,512) || key.empty()) return false;
            for (auto& v : trs) {
                uint64_t bits;
                if (!reader.integer(bits) || bits>UINT32_MAX) return false;
                if ((bits & 0x7f800000u) == 0x7f800000u) return false;
                v=std::bit_cast<float>(uint32_t(bits));
            }
            if (!snap.poses.emplace(key,trs).second) return false;
        }
        if (!candidate.scenes.emplace(id,std::move(snap)).second) return false;
    }
    if (!reader.done() || !candidate.scenes.count(candidate.active)) return false;
    out=std::move(candidate); return true;
}

// The expected revision is the digest of the last primary that this session
// observed. An OS lock serializes the compare-and-replace across processes.
struct SlotRevision {
    bool present{};
    uint64_t digest{};
    uintmax_t oversizedLength{};
    fs::file_time_type modified{};
    bool operator==(const SlotRevision&) const = default;
};
inline fs::path previousPath(fs::path file) { file += ".previous"; return file; }
inline fs::path pendingBackup(fs::path file) { file += ".previous.pending"; return file; }
inline bool slotBytes(const fs::path& file, std::string& bytes, SlotRevision& rev, std::string& error,
                      size_t limit=MaxSlotBytes) {
    rev={}; bytes.clear();
    std::ifstream in(file,std::ios::binary | std::ios::ate);
    if (!in) {
        std::error_code ec;
        if (!fs::exists(file,ec) && !ec) return true;
        error="cannot open save slot: "+file.string(); return false;
    }
    auto size=in.tellg();
    if (size<0) {
        error="invalid save slot length: "+file.string(); return false;
    }
    if (size>static_cast<std::streamoff>(limit)) {
        // An invalid primary must not block loading its good backup. Record its
        // metadata for conditional repair without allocating or hashing it.
        std::error_code ec;
        auto modified=fs::last_write_time(file,ec);
        if (ec) { error="cannot inspect oversized slot: "+file.string(); return false; }
        rev={true,0,static_cast<uintmax_t>(size),modified};
        return true;
    }
    bytes.resize(static_cast<size_t>(size));
    in.seekg(0);
    if (!in.read(bytes.data(),size)) { error="cannot read save slot: "+file.string(); return false; }
    rev={true,checksum(bytes)}; return true;
}
// A crash between publishing the primary and rotating .previous leaves a
// prepared backup. Its first word names the primary revision it accompanies.
inline bool stagedPrevious(const fs::path& file,SlotRevision primary,const Package& package,
                           std::string& previous,std::string& error) {
    previous.clear();
    std::string envelope;
    SlotRevision staged;
    if (!slotBytes(pendingBackup(file),envelope,staged,error,MaxSlotBytes+8)) return false;
    if (staged.present && primary.present && envelope.size()>=8) {
        Reader reader(envelope);
        uint64_t target{};
        Session check;
        if (reader.integer(target) && target==primary.digest && decode(std::string_view(envelope).substr(8),package,check))
            previous.assign(envelope,8,std::string::npos);
    }
    return true;
}
inline bool readSlot(const fs::path& file,const Package& package,Session& out,std::string& error,
                     bool previous=false,SlotRevision* primary=nullptr) {
    SlotRevision revision;
    std::string bytes;
    if (!slotBytes(file,bytes,revision,error)) return false;
    if (primary) *primary=revision;
    const auto selected=previous ? previousPath(file) : file;
    if (previous) {
        std::string staged;
        if (!stagedPrevious(file,revision,package,staged,error)) return false;
        if (!staged.empty()) return decode(staged,package,out);
        if (!slotBytes(selected,bytes,revision,error)) return false;
    }
    if (!revision.present) { error="missing slot: "+selected.string(); return false; }
    if (!decode(bytes,package,out)) { error="corrupt, incompatible or foreign slot: "+selected.string(); return false; }
    return true;
}

class SlotLock {
public:
    SlotLock()=default;
    SlotLock(const SlotLock&)=delete;
    SlotLock& operator=(const SlotLock&)=delete;
    bool acquire(fs::path file) {
        file += ".lock";
#ifdef _WIN32
        handle=CreateFileW(file.c_str(),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,
                           nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
        return handle!=INVALID_HANDLE_VALUE && LockFileEx(handle,LOCKFILE_EXCLUSIVE_LOCK,0,1,0,&range);
#else
        fd=open(file.c_str(),O_CREAT|O_RDWR,0600);
        if (fd<0) return false;
        int result;
        do { result=flock(fd,LOCK_EX); } while (result<0 && errno==EINTR);
        return result==0;
#endif
    }
    ~SlotLock() {
#ifdef _WIN32
        if (handle!=INVALID_HANDLE_VALUE) CloseHandle(handle);
#else
        if (fd>=0) close(fd);
#endif
    }
private:
#ifdef _WIN32
    HANDLE handle{INVALID_HANDLE_VALUE}; OVERLAPPED range{};
#else
    int fd{-1};
#endif
};

// The writer holds the slot lock. A stale temp left by interruption is never
// read as a save or a backup. Publish each file only after its bytes are durable.
inline bool replaceSlotFile(const fs::path& file,const std::string& bytes,std::string& error) {
    auto tmp=file; tmp += ".tmp";
    std::error_code ec;
#ifdef _WIN32
    auto* fp=_wfopen(tmp.c_str(),L"wb");
#else
    auto* fp=std::fopen(tmp.c_str(),"wb");
#endif
    if (!fp) { error="cannot create temporary slot: "+tmp.string(); return false; }
    bool ok=std::fwrite(bytes.data(),1,bytes.size(),fp)==bytes.size() && !std::fflush(fp);
#ifdef _WIN32
    if (ok) ok=_commit(_fileno(fp))==0;
#else
    if (ok) ok=fsync(fileno(fp))==0;
#endif
    if (std::fclose(fp)) ok=false;
#ifdef _WIN32
    if (ok) ok=MoveFileExW(tmp.c_str(),file.c_str(),MOVEFILE_REPLACE_EXISTING|MOVEFILE_WRITE_THROUGH)!=0;
#else
    if (ok) { fs::rename(tmp,file,ec); ok=!ec; }
    if (ok) {
        int directory=open(file.parent_path().c_str(),O_RDONLY);
        ok=directory>=0 && fsync(directory)==0;
        if (directory>=0) close(directory);
    }
#endif
    if (!ok) { fs::remove(tmp,ec); error="cannot commit save slot: "+file.string(); }
    return ok;
}

inline bool writeSlot(const fs::path& file,const Package& package,const std::string& bytes,
                      SlotRevision expected,std::string& error,bool retainPrevious=false) {
    Session validation;
    if (bytes.size()>MaxSlotBytes || !decode(bytes,package,validation)) {
        error="invalid save candidate or slot size limit exceeded"; return false;
    }
    std::error_code ec;
    fs::create_directories(file.parent_path(),ec);
    SlotLock lock;
    if (ec || !lock.acquire(file)) { error="cannot lock save slot: "+file.string(); return false; }
    std::string old;
    SlotRevision current;
    if (!slotBytes(file,old,current,error)) return false;
    if (current!=expected) { error="save slot changed in another session; reload it before saving"; return false; }
    // Finish an earlier successful commit before reusing the staging path.
    std::string recovered;
    if (!stagedPrevious(file,current,package,recovered,error)) return false;
    if (!recovered.empty() && !replaceSlotFile(previousPath(file),recovered,error)) return false;
    if (old==bytes) return true;
    // Loading the backup is also how the player repairs a current revision
    // whose outer container is valid but whose project data cannot restore.
    const bool keepOld=!retainPrevious && current.present && decode(old,package,validation);
    if (keepOld) {
        std::string staged;
        number(staged,checksum(bytes));
        staged+=old;
        if (!replaceSlotFile(pendingBackup(file),staged,error)) return false;
    }
    if (!replaceSlotFile(file,bytes,error)) return false;
    if (keepOld) {
        // If rotation fails here, the durable, revision-matched staging copy is
        // already a readable previous save. A subsequent writer will rotate it.
        std::string rotationError;
        if (!replaceSlotFile(previousPath(file),old,rotationError)) return true;
    }
    fs::remove(pendingBackup(file),ec);
    return true;
}
inline fs::path saveDirectory(const std::string& project) {
#ifdef _WIN32
    if (auto base=std::getenv("LOCALAPPDATA")) return fs::path(base)/"Primal"/"Saves"/project;
#else
    if (auto xdg=std::getenv("XDG_DATA_HOME")) return fs::path(xdg)/"Primal"/"Saves"/project;
    if (auto base=std::getenv("HOME")) {
#ifdef __APPLE__
        return fs::path(base)/"Library"/"Application Support"/"Primal"/"Saves"/project;
#else
        return fs::path(base)/".local"/"share"/"Primal"/"Saves"/project;
#endif
    }
#endif
    return {};
}
} // namespace prism::player::world
