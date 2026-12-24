#pragma once

// Diagnostic-only CPU mirror. No D3D ABI, descriptor writes, readbacks or synchronization
// changes. Keep skipped writes visible even if the normal per-call-site log is capped.
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

namespace prism::graphics::rhi::d3d12::twin_audit {
using Id = std::uint64_t;
struct Region {
    Id base, count, owner, epoch;
    bool operator==(const Region&) const = default;
};
struct Shader { const char* stage; Id bytes, hash; };
struct View {
    Id request, binding, element, count, offset;
    bool uav, twin, image, written;
    bool stale{}, seen{};
    Id peer{}, peerMatches{}, peerRevision{};
    bool cbv{};
};

class Audit {
    struct Table {
        Id generation{};
        Region region{};
        std::set<Id> skipped;
        std::map<Id, std::pair<Id, bool>> exact; // expected offset -> (t register, image)
        std::map<Id, View> views; // key = relative descriptor offset, not allocator address
    };
    struct Bound { Id set, generation; Region region; bool layoutMatch; Id samplers{}; };
    struct PageDispatch { Id set, generation, revision; Region region; std::string record; };
    using ExactKey = std::tuple<Id, Id, Id, Id, bool>; // PSO, space, binding, offset, image
    struct ExactSample { Id uses{}, firstFence{}, lastFence{}; };
    struct ReadTable { Bound binding; Id pso; Id space; Id revision; };
    struct List {
        std::vector<ReadTable> exact;
        std::vector<PageDispatch> page;
        std::map<Id, Bound> sets[2]; // graphics and compute have separate root arguments
        std::map<Id, Id> reads;     // generation -> table revision until submission
    };
    struct Program { Id serial; std::vector<Shader> stages; };
    struct Sample {
        Id uses{}, firstReads{}, set{}, generation{}, base{}, owner{}, epoch{};
    };
    // Program, space, binding, element, array length, offset, peer offset, uav, twin, image,
    // paired opposite write, old contents, compatible set layout. Never merge unlike proofs.
    using Key = std::tuple<Id,Id,Id,Id,Id,Id,Id,bool,bool,bool,bool,bool,bool>;
    bool pageAudit_{}, exactAudit_{};
    std::map<ExactKey, ExactSample> exact_;
    Id exactUses_{};
    std::vector<std::string> submittedPage_;
    std::mutex mutex_;
    std::map<Id, Table> tables_;
    std::map<Id, Id> revisions_;
    std::map<Id, bool> occupied_;
    std::map<const void*, List> lists_;
    std::map<const void*, Program> programs_;
    std::map<Id, std::vector<Shader>> used_;
    std::map<Key, Sample> rows_;
    Id nextSet_{}, nextPSO_{}, request_{}, missing_{}, seen_{}, accesses_{}, submitted_{}, invalid_{};

    Table* Touch(Id set, Region region) {
        auto it = tables_.find(set);
        if (it == tables_.end() || it->second.region.count != region.count) {
            ++invalid_;
            return nullptr;
        }
        auto& t = it->second;
        if (t.region != region) {
            // A real shadow/limbo copy carries the old set's contents, not the
            // previous occupant of the freshly allocated physical range.
            for (const auto& [offset, v] : t.views)
                occupied_[region.base + offset] = v.written || v.stale;
            t.region = region;
        }
        return &t;
    }

public:
    explicit Audit(bool pageAudit = false, bool exactAudit = false)
        : pageAudit_(pageAudit), exactAudit_(exactAudit && !pageAudit) {}
    bool ExactEnabled() const { return exactAudit_; }
    void ExpectRead(Id set, Id binding, Id offset, bool image) {
        std::lock_guard guard(mutex_);
        auto it = tables_.find(set);
        if (it == tables_.end() || offset >= it->second.region.count ||
            !it->second.exact.emplace(offset, std::make_pair(binding, image)).second) ++invalid_;
    }
    bool PageEnabled() const { return pageAudit_; }

    void Unknown() { std::lock_guard guard(mutex_); ++invalid_; }
    void ProgramCreated(const void* pso, std::initializer_list<Shader> stages) {
        std::lock_guard guard(mutex_);
        auto& p = programs_[pso];
        p = {++nextPSO_, {}};
        for (auto s : stages) if (s.bytes) p.stages.push_back(s);
    }
    void Create(Id set, Region region) {
        std::lock_guard guard(mutex_);
        if (!tables_.emplace(set, Table{++nextSet_, region, {}, {}, {}}).second) ++invalid_;
    }
    void Free(Id set) {
        std::lock_guard guard(mutex_);
        if (!tables_.erase(set)) ++invalid_;
    }
    Id Request() { std::lock_guard guard(mutex_); return ++request_; }
    void Write(Id set, Region r, View v) {
        std::lock_guard guard(mutex_);
        auto* t = Touch(set, r);
        if (!t || v.offset >= r.count || v.element >= v.count) { ++invalid_; return; }
        auto& physical = occupied_[r.base + v.offset];
        if (v.written) {
            physical = true;
            t->skipped.erase(v.offset);
        } else {
            ++missing_;
            v.stale = physical;
            t->skipped.insert(v.offset);
        }
        t->views[v.offset] = v;
        ++revisions_[t->generation];
    }
    void Reset(const void* list) {
        std::lock_guard guard(mutex_);
        const auto it = lists_.find(list);
        if (it != lists_.end() && (!it->second.reads.empty() || !it->second.page.empty() || !it->second.exact.empty())) ++invalid_;
        lists_.erase(list);
    }
    void Root(const void* list, bool compute) {
        std::lock_guard guard(mutex_);
        lists_[list].sets[compute].clear();
    }
    void Bind(const void* list, bool compute, Id space, Id set, Region r, bool layoutMatch) {
        std::lock_guard guard(mutex_);
        if (auto* table = Touch(set, r))
            lists_[list].sets[compute][space] = {set, table->generation, r, layoutMatch};
    }
    void PageSamplers(const void* list, Id space, Id set, Id count) {
        std::lock_guard guard(mutex_);
        auto& sets = lists_[list].sets[1];
        auto it = sets.find(space);
        if (it == sets.end() || it->second.set != set || !count) { ++invalid_; return; }
        it->second.samplers = count;
    }
    void Consume(const void* list, bool compute, const void* pso) {
        std::lock_guard guard(mutex_);
        auto& state = lists_[list];
        // The page fixture uses scalar compute views, one main table in space0.
        // Serialize the full table in physical offset order. Uppercase = image.
        const bool page = compute && pageAudit_;
        if (page && state.sets[compute].size() != 1) ++invalid_;
        for (const auto& [space, b] : state.sets[compute]) {
            auto it = tables_.find(b.set);
            if (it == tables_.end() || it->second.generation != b.generation ||
                it->second.region != b.region) { ++invalid_; continue; }
            auto& views = it->second.views;
            if (page) {
                const auto p = programs_.find(pso);
                if (!b.layoutMatch || space || views.empty() || views.size() != b.region.count ||
                    p == programs_.end() || p->second.stages.size() != 1 ||
                    std::strcmp(p->second.stages[0].stage, "CS") != 0) {
                    ++invalid_;
                } else {
                    const auto& cs = p->second.stages[0];
                    std::ostringstream line;
                    line << "cs pso=" << p->second.serial << " bytes=" << cs.bytes << " fnv64=" << cs.hash
                         << " generation=" << b.generation << " samplers=" << b.samplers << " views=";
                    Id cursor = 0;
                    for (const auto& [offset, v] : views) {
                        if (offset != cursor || v.count != 1 || v.element || v.twin || !v.written || v.stale)
                            ++invalid_;
                        if (cursor++) line << ',';
                        const char kind = v.cbv ? 'b' : v.image ? (v.uav ? 'U' : 'T') : (v.uav ? 'u' : 't');
                        line << kind << v.binding;
                    }
                    state.page.push_back({b.set, b.generation, revisions_[b.generation], b.region, line.str()});
                }
            }
            if (compute && exactAudit_ && !it->second.exact.empty()) {
                const auto p = programs_.find(pso);
                if (!b.layoutMatch || p == programs_.end() || p->second.stages.size() != 1 ||
                    std::strcmp(p->second.stages[0].stage, "CS") != 0) {
                    ++invalid_;
                } else {
                    used_.try_emplace(p->second.serial, p->second.stages);
                    const Id revision = revisions_[b.generation];
                    state.reads.try_emplace(b.generation, revision);
                    state.exact.push_back({b, p->second.serial, space, revision});
                }
            }
            if (it->second.skipped.empty()) continue;
            const Id revision = revisions_[b.generation];
            for (Id offset : it->second.skipped) {
                auto& v = views.at(offset);
                const auto p = programs_.find(pso);
                if (p == programs_.end() || p->second.stages.empty()) { ++invalid_; continue; }
                used_.try_emplace(p->second.serial, p->second.stages);
                // Match once per table revision, even for thousands of repeated draws.
                if (v.peerRevision != revision) {
                    v.peer = v.peerMatches = 0;
                    v.peerRevision = revision;
                    for (const auto& [at, other] : views) {
                        if (other.request == v.request && other.binding == v.binding &&
                            other.element == v.element && other.count == v.count && other.image == v.image &&
                            other.uav != v.uav && other.twin != v.twin && other.written) {
                            v.peer = at;
                            ++v.peerMatches;
                        }
                    }
                }
                Key key{p->second.serial, space, v.binding, v.element, v.count, offset, v.peer,
                        v.uav, v.twin, v.image, v.peerMatches == 1, v.stale, b.layoutMatch};
                if (rows_.size() >= 8192 && !rows_.count(key)) { ++invalid_; continue; }
                auto& sample = rows_[key];
                if (!sample.uses)
                    sample = {0, 0, b.set, b.generation, b.region.base, b.region.owner, b.region.epoch};
                ++sample.uses;
                ++accesses_;
                if (!v.seen) { ++sample.firstReads; ++seen_; v.seen = true; }
                state.reads.try_emplace(b.generation, revision);
            }
        }
    }
    void Submitted(const void* list, Id fence) {
        std::lock_guard guard(mutex_);
        auto& state = lists_[list];
        // Only publish dispatches that reached this list's real submit. A
        // different table, epoch or write after recording invalidates the run.
        for (const auto& d : state.page) {
            auto it = tables_.find(d.set);
            if (!fence || fence == ~Id(0) || it == tables_.end() ||
                it->second.generation != d.generation || it->second.region != d.region ||
                revisions_[d.generation] != d.revision) { ++invalid_; continue; }
            submittedPage_.push_back(d.record + " fence=" + std::to_string(fence));
        }
        state.page.clear();
        // Only count read views whose actual write, table and revision still
        // match the dispatch when the command list obtains a real queue fence.
        for (const auto& read : state.exact) {
            const auto& b = read.binding;
            auto it = tables_.find(b.set);
            if (!fence || fence == ~Id(0) || it == tables_.end() || it->second.region != b.region ||
                it->second.generation != b.generation || revisions_[b.generation] != read.revision) {
                ++invalid_;
                continue;
            }
            for (const auto& [offset, expected] : it->second.exact) {
                const auto row = it->second.views.find(offset);
                if (row == it->second.views.end()) { ++invalid_; continue; }
                const auto& v = row->second;
                if (v.binding != expected.first || v.image != expected.second || !v.written ||
                    v.cbv || v.uav || v.twin || v.stale || v.element || v.count != 1) {
                    ++invalid_;
                    continue;
                }
                auto& sample = exact_[{read.pso, read.space, v.binding, offset, v.image}];
                if (sample.uses && fence < sample.lastFence) ++invalid_;
                if (!sample.uses++) sample.firstFence = fence;
                sample.lastFence = fence;
                ++exactUses_;
            }
        }
        state.exact.clear();
        if (state.reads.empty()) return;
        if (!fence || fence == ~Id(0)) ++invalid_;
        for (const auto& [generation, revision] : state.reads)
            if (revisions_[generation] != revision) ++invalid_; // descriptors changed after encoding
        ++submitted_;
        state.reads.clear();
    }

    template<class Sink> void ReportPage(Sink emit) {
        if (!pageAudit_) return;
        std::lock_guard guard(mutex_);
        for (const auto& row : submittedPage_) emit(row);
        emit("end dispatches=" + std::to_string(submittedPage_.size()));
    }

    template<class Sink> void Report(Sink emit) {
        std::lock_guard guard(mutex_);
        Id stages = 0;
        for (const auto& [list, state] : lists_) if (!state.reads.empty() || !state.page.empty() || !state.exact.empty()) ++invalid_;
        for (const auto& [id, program] : used_) for (const auto& s : program) {
            std::ostringstream line;
            line << "shader pso=" << id << " stage=" << s.stage << " bytes=" << s.bytes << " fnv64=" << s.hash;
            emit(line.str());
            ++stages;
        }
        for (const auto& [key, sample] : exact_) {
            const auto& [pso, space, binding, offset, image] = key;
            std::ostringstream line;
            line << "exact pso=" << pso << " space=" << space << " binding=" << binding
                 << " offset=" << offset << " image=" << image << " uses=" << sample.uses
                 << " first_fence=" << sample.firstFence << " last_fence=" << sample.lastFence;
            emit(line.str());
        }
        for (const auto& [key, sample] : rows_) {
            const auto& [pso, space, binding, element, count, offset, peer, uav, twin, image, paired, stale, layout] = key;
            std::ostringstream line;
            line << "row pso=" << pso << " space=" << space << " binding=" << binding
                 << " element=" << element << " count=" << count << " offset=" << offset << " peer=" << peer
                 << " uav=" << uav << " twin=" << twin << " image=" << image << " paired=" << paired
                 << " stale=" << stale << " layout=" << layout << " uses=" << sample.uses
                 << " first=" << sample.firstReads << " set=" << sample.set << " generation=" << sample.generation
                 << " base=" << sample.base << " owner=" << sample.owner << " epoch=" << sample.epoch;
            emit(line.str());
        }
        std::ostringstream line;
        line << "end version=" << (exactAudit_ ? 2 : 1) << " stages=" << stages << " rows=" << rows_.size() << " missing=" << missing_
             << " observed=" << seen_ << " accesses=" << accesses_ << " submitted=" << submitted_
             << " invalid=" << invalid_;
        if (exactAudit_) line << " exact_rows=" << exact_.size() << " exact_uses=" << exactUses_;
        emit(line.str());
    }
};

inline Audit* Active() {
    static const bool enabled = [] {
        auto flag = [](const char* key) {
            const char* value = std::getenv(key);
            return value && std::strcmp(value, "1") == 0;
        };
        return flag("PRIMAL_P1_D3D12_TWIN_AUDIT") &&
               (flag("PRIMAL_P1_PLAYER") || flag("PRIMAL_P1_D3D12_SCENE"));
    }();
    if (!enabled) return nullptr;
    static Audit state([] {
        const auto* value = std::getenv("PRIMAL_P1_D3D12_PAGE_AUDIT");
        return value && std::strcmp(value, "1") == 0;
    }(), [] {
        const auto* value = std::getenv("PRIMAL_P1_D3D12_EXACT_GI");
        return value && std::strcmp(value, "1") == 0;
    }());
    return &state;
}

void Publish(); // Defined in D3D12Device.cpp, also called before the Sponza hard exit.

template<class Set> Region Location(const Set& set) {
    return {set.BaseSlot(), set.MainCount(), set.OwnerSlot(), set.OwnerEpoch()};
}
} // namespace prism::graphics::rhi::d3d12::twin_audit
