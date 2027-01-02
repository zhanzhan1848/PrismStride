#pragma once
// macOS integration-test instrumentation, opt-in on a private model copy.
// Invalidate only that file. Do not change system-wide file cache policy.
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <libproc.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
#include <string>

namespace dag_probe {
inline std::string model;
inline struct stat original{};
inline bool measureCut = false, active = false;
inline uint64_t startBytes = 0;

inline void Fail(const char* operation) {
    PRIMAL_LOG_STREAM(Error, "Render") << "[DagCold] failed operation=" << operation;
    std::exit(2);
}

inline uint64_t BytesRead() {
    rusage_info_v4 info{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&info))) Fail("rusage");
    return info.ri_diskio_bytesread;
}

inline void Invalidate(const char* stage) {
    const auto begin = std::chrono::steady_clock::now();
    int fd = open(model.c_str(), O_RDONLY | O_NOFOLLOW);
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_nlink != 1 || st.st_size <= 0) Fail("file");
    if (!original.st_size) original = st;
    if (st.st_dev != original.st_dev || st.st_ino != original.st_ino || st.st_size != original.st_size)
        Fail("model_replaced");
    const size_t n = size_t(st.st_size);
    auto* p = static_cast<char*>(mmap(nullptr, n, PROT_READ, MAP_SHARED, fd, 0));
    if (p == MAP_FAILED) Fail("map");
    std::vector<char> state((n + getpagesize() - 1) / getpagesize());
    const auto resident = [&] {
        if (mincore(p, n, state.data())) Fail("mincore");
        size_t count = 0;
        for (char flag : state) if (flag & MINCORE_INCORE) ++count;
        return count;
    };
    const auto before = resident();
    if (msync(p, n, MS_SYNC | MS_INVALIDATE)) Fail("invalidate");
    const auto after = resident();
    if (munmap(p, n) || close(fd)) Fail("unmap");
    PRIMAL_LOG_STREAM(Info, "Render") << "[DagCold] stage=" << stage << " pages=" << state.size()
        << " before=" << before << " resident=" << after << " bytes=" << n
        << " prepare_ms=" << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-begin).count();
    if (after) Fail("cached");
    startBytes = BytesRead();
    active = true;
}

inline void Start(const std::string& path) {
    const char* copy = std::getenv("SPONZA_DAG_COLD_COPY");
    const char* cut = std::getenv("SPONZA_DAG_EVICT_AT_CUT");
    measureCut = cut && std::strcmp(cut, "1") == 0;
    if (!copy && measureCut) Fail("missing_private_copy");
    if (!copy) return;
    // Explicit double opt-in: the path must be the selected fixture itself.
    if (path != copy) Fail("unexpected_model");
    model = path;
    Invalidate("load");
}

inline void BeforeCut() {
    if (measureCut) Invalidate("cut");
}

inline void Finish(const char* stage) {
    if (!active) return;
    const uint64_t bytes = BytesRead() - startBytes;
    active = false;
    PRIMAL_LOG_STREAM(Info, "Render") << "[DagColdRead] stage=" << stage << " disk_bytes=" << bytes;
}
} // namespace dag_probe
