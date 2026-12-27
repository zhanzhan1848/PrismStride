#pragma once
#include <cstddef>
#include <cstring>
#include <vector>

namespace prism::graphics::lumen {
// The caller owns a successful per-slot copy of the same-sized records.
// Discard that copy on failure, since earlier ranges may have been written.
template<class Record, class Upload>
bool UploadChangedRecords(const std::vector<Record>& source, std::vector<Record>& previous, Upload&& upload) {
    std::size_t begin = 0;
    while (begin < source.size()) {
        if (std::memcmp(&source[begin], &previous[begin], sizeof(Record)) == 0) {
            ++begin;
            continue;
        }
        std::size_t end = begin + 1;
        while (end < source.size() && std::memcmp(&source[end], &previous[end], sizeof(Record)) != 0) ++end;
        const std::size_t bytes = (end - begin) * sizeof(Record);
        if (!upload(&source[begin], bytes, begin * sizeof(Record))) return false;
        std::memcpy(&previous[begin], &source[begin], bytes);
        begin = end;
    }
    return true;
}
}
