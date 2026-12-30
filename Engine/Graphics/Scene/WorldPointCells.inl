// A cubemap of static BLAS leaves for one finite point source. The caller
// certifies identity transforms and excludes the moving and emitter meshes.
std::vector<u32> BuildWorldPointCells(const ray_geometry::SceneBVH& geometry,
    std::span<const u32> slots, math::v3 position, float radius,
    void (*run)(u32, const std::function<void(u32)>&), std::vector<u32> data, bool* overBudget) {
    if (overBudget) *overBudget = false;
    constexpr u32 side = 128, faces = 6, count = faces * side * side, primary = 30, capacity = 54;
    if (slots.size() > 256 || geometry.bottom.size() > (1u << 24)) return {};
    struct Entry { float nearDepth; u32 id; };
    struct Cell {
        u32 used;
        float omitted;
        Entry entries[capacity];
        // Only the sorted prefix [0, used) is read. Leave spare entries untouched.
        Cell() : used(0), omitted(std::numeric_limits<float>::max()) {}
        void add(Entry e) {
            if (e.nearDepth >= omitted) return;
            u32 i = used;
            if (used == capacity) {
                if (e.nearDepth >= entries[capacity-1].nearDepth) {
                    omitted = e.nearDepth;
                    return;
                }
                omitted = entries[--i].nearDepth;
            } else ++used;
            while (i && entries[i-1].nearDepth > e.nearDepth) {
                entries[i] = entries[i-1];
                --i;
            }
            entries[i] = e;
        }
    };
    const double p[] = {position.x, position.y, position.z};
    if (!(radius > 0) || !finite(radius) || !finite(p[0]) || !finite(p[1]) || !finite(p[2])) return {};
    // Include rounded world-space segment endpoints, including the small
    // extension past the source. A box enclosing it participates in all faces.
    const double scale = std::max({1., double(radius), std::abs(p[0]), std::abs(p[1]), std::abs(p[2])});
    const double pad = .0001 + 128 * std::numeric_limits<float>::epsilon() * scale;
    constexpr int half = side/2;
    double inverse[half+1]{};
    for (int i=1; i<=half; ++i) inverse[i] = double(half)/i;
    // Split dense faces between workers. Schedule across faces, then join
    // in face/row order so cell indices and depth tie breaks stay identical.
    constexpr u32 strips=8, bands=faces*strips;
    constexpr int rows=side/strips;
    // Pack each band locally. Workers write disjoint header ranges and
    // release the sorted scratch before the next band.
    std::array<std::vector<u32>,bands> ids;
    // Reuse the allocation only. Every header and candidate is written for this position.
    data.reserve(count * (2 + primary));
    data.resize(count * 2);
    const double units = 255. / radius;
    auto bound = [&](float depth) {
        return depth == std::numeric_limits<float>::max() ? 255u : u32(std::min(254.,depth*units));
    };
    std::array<u32,bands> sizes{};
    constexpr u32 visitLimit=16u * 1024u * 1024u;
    std::atomic<u32> visits{};
    auto projectBand = [&](u32 task) {
        const u32 f=task%faces, strip=task/faces, band=f*strips+strip;
        const int first=strip*rows, last=first+rows-1;
        const u32 z = f / 2, x = (z+1)%3, y = (z+2)%3;
        std::vector<Cell> block(side*rows);
        // Charge the shared budget in batches rather than bouncing a
        // single cache line between workers for every tiny leaf.
        u32 batch=0;
        auto charge=[&] {
            const u32 total=visits.fetch_add(batch,std::memory_order_relaxed)+batch;
            batch=0;
            return total<=visitLimit;
        };
        std::vector<u32> stack;
        for (u32 owner = 0; owner < slots.size(); ++owner) {
            if (slots[owner] == ~0u) continue;
            if (slots[owner] >= geometry.instances.size()) return;
            stack.assign(1, geometry.instances[slots[owner]].root);
            while (!stack.empty()) {
                u32 at = stack.back();
                stack.pop_back();
                if (at >= geometry.bottom.size()) return;
                const auto& node = geometry.bottom[at];
                double lo[3], hi[3], distance2 = 0;
                for (u32 k = 0; k < 3; ++k) {
                    lo[k] = double(node.lo[k]) - p[k] - pad;
                    hi[k] = double(node.hi[k]) - p[k] + pad;
                    const double gap = std::max({lo[k], -hi[k], 0.});
                    distance2 += gap * gap;
                }
                if (distance2 > double(radius) * radius) continue;
                const double back = std::min(double(radius), (f & 1) ? -lo[z] : hi[z]);
                const double front = (f & 1) ? -hi[z] : lo[z];
                // On this face positive depth dominates both other coordinates.
                const double nearZ = std::max({0., front, lo[x], -hi[x], lo[y], -hi[y]});
                if (back <= 0 || nearZ > back) continue;
                // Reject interior boxes outside the strip's signed slope interval.
                const double a=double(first-half)/half, b=double(last+1-half)/half;
                if (hi[y] < a*(a<0 ? back : nearZ) || lo[y] > b*(b>0 ? back : nearZ)) continue;
                const bool pair = !node.links[3];
                if (pair) {
                    if (node.links[0] >= geometry.bottom.size() || node.links[1] >= geometry.bottom.size()) return;
                    if (!geometry.bottom[node.links[0]].links[3] || !geometry.bottom[node.links[1]].links[3]) {
                        stack.push_back(node.links[0]);
                        stack.push_back(node.links[1]);
                        continue;
                    }
                }
                auto lower = [&](double v) {
                    if (v >= 0) return v / back;
                    return nearZ > 0 ? v / nearZ : -1.;
                };
                auto pixel = [](double v) {
                    return int(std::clamp((v+1.) * (side/2), 0., double(side-1)));
                };
                const int x0 = pixel(lower(lo[x])), x1 = pixel(-lower(-hi[x]));
                const int y0 = pixel(lower(lo[y])), y1 = pixel(-lower(-hi[y]));
                // For small sibling pairs the parent is a conservative cone
                // and near-depth bound. Large spans are tighter as two leaves.
                if (pair && (x1-x0 >= 8 || y1-y0 >= 8)) {
                    stack.push_back(node.links[0]);
                    stack.push_back(node.links[1]);
                    continue;
                }
                const int begin=std::max(y0,first), end=std::min(y1,last);
                if (begin>end) continue;
                const u32 area = (x1-x0+1) * (end-begin+1);
                batch+=area;
                if (batch>=4096 && !charge()) return;
                // Mirror each signed slope interval to [k,k+1]/half. The
                // box must overlap its entire cone at some common depth.
                auto slab = [&](u32 axis, int pixelIndex) {
                    const bool neg = pixelIndex < half;
                    const int k = neg ? half-1-pixelIndex : pixelIndex-half;
                    const double a = neg ? -hi[axis] : lo[axis];
                    const double b = neg ? -lo[axis] : hi[axis];
                    return std::array{a*inverse[k+1], k ? b*inverse[k] : (b<0 ? -1. : back)};
                };
                for (int j = begin; j <= end; ++j) {
                    const auto sy = slab(y,j);
                    const double low = std::max(nearZ,sy[0]), high = std::min(back,sy[1]);
                    if (low > high) continue;
                    for (int i = x0; i <= x1; ++i) {
                        const auto sx = slab(x,i);
                        const double depth = std::max(low,sx[0]);
                        if (depth <= std::min(high,sx[1]))
                            block[(j-first)*side+i].add({float(depth), (owner<<24)|at});
                    }
                }
            }
        }
        if (batch && !charge()) return;
        auto& list = ids[band];
        u32 words = 0;
        for (const auto& cell : block) words += cell.used + (cell.used > primary);
        list.reserve(words);
        u32 i = 2 * side * rows * band;
        for (const auto& cell : block) {
            auto group = [&](u32 k) { return k < cell.used ? bound(cell.entries[k].nearDepth) : 255u; };
            const u32 n = cell.used;
            if (n > primary) {
                // The continuation header precedes the contiguous IDs. A legacy
                // reader tests 30 entries, then falls back at the first extra depth.
                list.push_back(n | (group(38)<<8) | (group(46)<<16) | (bound(cell.omitted)<<24));
            }
            data[i++] = (u32(list.size()) << 5) | std::min(n, primary + 1);
            const u32 next = n > primary ? group(primary) : bound(cell.omitted);
            data[i++] = group(8) | (group(16)<<8) | (group(24)<<16) | (next<<24);
            for (u32 k = 0; k < n; ++k) list.push_back(cell.entries[k].id);
        }
        sizes[band] = 2 * side * rows + words;
    };
    if (run) run(bands,projectBand);
    else for (u32 task=0; task<bands; ++task) projectBand(task);
    if (overBudget) *overBudget = visits.load(std::memory_order_relaxed) > visitLimit;
    u32 words = 0;
    for (u32 size : sizes) {
        if (!size) return {};
        words += size;
    }
    // Keep the existing storage budget. If the extensions do not fit,
    // the first header already describes the nearest 30 and their cutoff.
    const bool extend = words <= count * (2 + primary);
    for (u32 band = 0; band < bands; ++band) {
        const u32 first = 2 * side * rows * band;
        const u32 end = first + 2 * side * rows;
        const auto& list = ids[band];
        if (extend) {
            const u32 base = u32(data.size()) << 5;
            for (u32 i = first; i < end; i += 2) data[i] += base;
            data.insert(data.end(), list.begin(), list.end());
        } else {
            for (u32 i = first; i < end; i += 2) {
                const u32 n = std::min(data[i] & 31u, primary);
                auto at = list.begin() + (data[i] >> 5);
                data[i] = (u32(data.size()) << 5) | n;
                data.insert(data.end(), at, at + n);
            }
        }
    }
    return data;
}
