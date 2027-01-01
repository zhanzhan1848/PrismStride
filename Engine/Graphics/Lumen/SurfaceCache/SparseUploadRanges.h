#pragma once
#include <cstddef>
#include <cstring>
#include <vector>

namespace prism::graphics::lumen {
// The caller owns a successful per-slot copy and has checked GPU capacity.
// Newly exposed rows must be written even if their payload is all zero.
// A smaller logical descriptor range hides the old tail on removal.
// Discard that copy on failure, since earlier ranges may have been written.
template<class Record, class Upload>
bool UploadChangedRecords(const std::vector<Record>& source, std::vector<Record>& previous, Upload&& upload) {
    const auto retained = previous.size();
    const auto changed = [&](std::size_t i) {
        return i >= retained || std::memcmp(&source[i], &previous[i], sizeof(Record)) != 0;
    };
    std::size_t begin = 0;
    while (begin < source.size()) {
        if (!changed(begin)) {
            ++begin;
            continue;
        }
        std::size_t end = begin + 1;
        while (end < source.size() && changed(end)) ++end;
        const std::size_t bytes = (end - begin) * sizeof(Record);
        if (!upload(&source[begin], bytes, begin * sizeof(Record))) return false;
        if (end > retained) previous.resize(end);
        std::memcpy(&previous[begin], &source[begin], bytes);
        begin = end;
    }
    if (source.size() < retained) previous.resize(source.size());
    return true;
}
}
