#pragma once
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cmath>
#include <queue>
#include <span>
#include <vector>

namespace prism::graphics::lumen {
struct CoverageCardRequest {
    uint32_t pool_index, rank, requested_resolution;
    float projected_area;
    float projected_span=0.f; // Longest world-space projected side; zero derives from area.
};
struct CoverageCardPlacement {
    uint32_t pool_index, resolution, atlas_offset_x, atlas_offset_y;
};
struct CoverageCardPlan {
    std::vector<CoverageCardPlacement> placements;
    uint32_t cursor_x=0, cursor_y=0, row_height=0;
};

// Keep only a permutation, never an old card, owner or atlas location.
// Motion often changes the priority of a small subset of the faces.
class CardIndexOrder {
public:
    template<class Less>
    void Sort(std::vector<uint32_t>& order, Less less) {
        if (previous_.size() != order.size()) {
            std::sort(order.begin(), order.end(), less);
        } else {
            // Compare this frame's keys. Keep an increasing subsequence and
            // sort the remainder in the unused tail before merging it back.
            auto kept = order.begin(), tail = order.end();
            for (uint32_t i : previous_) {
                if (kept == order.begin() || less(*(kept - 1), i)) *kept++ = i;
                else *--tail = i;
            }
            if (tail != order.end()) {
                std::sort(tail, order.end(), less);
                std::inplace_merge(order.begin(), tail, order.end(), less);
            }
        }
        previous_ = order;
    }
    const std::vector<uint32_t>& Indices() const { return previous_; }
private:
    std::vector<uint32_t> previous_;
};

// In the rank-based policy the sequence of caps in priority order determines
// every refinement and shelf coordinate. Equal caps can swap owners without
// changing any rectangle. Store priority ordinals, never old pool indices.
class CoverageCardOrder {
public:
    CardIndexOrder faces;

    bool Reuse(std::span<const CoverageCardRequest> requests, std::span<const uint32_t> caps,
               uint32_t atlas, uint32_t page, CoverageCardPlan& out) const {
        if (atlas_ != atlas || page_ != page || caps_.size() != caps.size()) return false;
        const auto& order = faces.Indices();
        for (std::size_t rank = 0; rank < order.size(); ++rank)
            if (caps_[rank] != caps[order[rank]]) return false;
        out = layout_;
        for (auto& placement : out.placements)
            placement.pool_index = requests[order[placement.pool_index]].pool_index;
        return true;
    }

    void Remember(std::span<const uint32_t> caps, std::span<const uint32_t> emitted,
                  uint32_t atlas, uint32_t page, const CoverageCardPlan& plan) {
        atlas_ = atlas;
        page_ = page;
        const auto& order = faces.Indices();
        std::vector<uint32_t> rank(order.size());
        caps_.resize(order.size());
        for (uint32_t i = 0; i < order.size(); ++i) {
            caps_[i] = caps[order[i]];
            rank[order[i]] = i;
        }
        layout_ = plan;
        for (std::size_t i = 0; i < emitted.size(); ++i)
            layout_.placements[i].pool_index = rank[emitted[i]];
    }
private:
    uint32_t atlas_ = 0, page_ = 0;
    std::vector<uint32_t> caps_;
    CoverageCardPlan layout_;
};

// Reserve one minimum page for EVERY candidate, then spend the remaining
// texel budget on rank/area refinement, or experimental world-pitch refinement.
// Power-of-two squares sorted
// largest-first on an aligned page grid avoid mixed-height shelf gaps.
inline bool PlanCoverageCards(std::span<const CoverageCardRequest> requests,
                               uint32_t atlas, uint32_t page, uint32_t max_cards,
                               CoverageCardPlan& out, bool density_refinement=false,
                               CoverageCardOrder* priority=nullptr) {
    out={};
    if(page<32 || !std::has_single_bit(page) || !std::has_single_bit(atlas) || page>atlas ||
       requests.size()>max_cards || uint64_t(requests.size())*page*page>uint64_t(atlas)*atlas) return false;
    if(requests.empty()) return true;
    std::vector<uint32_t> order(requests.size()), caps(requests.size());
    bool increasing = true;
    for(uint32_t i=0;i<requests.size();++i) {
        const auto& r=requests[i];
        volatile uint32_t bits=std::bit_cast<uint32_t>(r.projected_area);
        if((bits&0x7f800000u)==0x7f800000u || !(r.projected_area>0) || r.requested_resolution<page) return false;
        volatile uint32_t spanBits=std::bit_cast<uint32_t>(r.projected_span);
        if((spanBits&0x7f800000u)==0x7f800000u || r.projected_span<0) return false;
        if (i && r.pool_index <= requests[i-1].pool_index) increasing = false;
        order[i]=i;
        caps[i]=std::bit_floor(std::min(r.requested_resolution,atlas));
    }
    if (!increasing) {
        std::vector<uint32_t> ids;
        ids.reserve(requests.size());
        for (const auto& r : requests) ids.push_back(r.pool_index);
        std::sort(ids.begin(), ids.end());
        if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) return false;
    }
    // The unique pool index breaks every tie, even after reordering.
    auto lessPriority=[&](uint32_t a,uint32_t b) {
        if(requests[a].rank!=requests[b].rank) return requests[a].rank<requests[b].rank;
        if(requests[a].projected_area!=requests[b].projected_area)
            return requests[a].projected_area>requests[b].projected_area;
        return requests[a].pool_index<requests[b].pool_index;
    };
    if (priority) {
        priority->faces.Sort(order, lessPriority);
        if (!density_refinement && priority->Reuse(requests, caps, atlas, page, out)) return true;
    } else std::stable_sort(order.begin(), order.end(), lessPriority);
    std::vector<uint32_t> resolutions(requests.size(),page);
    uint64_t remaining=uint64_t(atlas)*atlas-uint64_t(requests.size())*page*page;
    uint32_t maximum=*std::max_element(caps.begin(),caps.end());
    if(density_refinement) {
        struct Refinement { double pitch;uint32_t index,resolution; };
        auto less=[&](const Refinement& a,const Refinement& b) {
            if(a.pitch!=b.pitch)return a.pitch<b.pitch;
            if(requests[a.index].rank!=requests[b.index].rank)return requests[a.index].rank>requests[b.index].rank;
            return requests[a.index].pool_index>requests[b.index].pool_index;
        };
        std::priority_queue<Refinement,std::vector<Refinement>,decltype(less)> pending(less);
        const auto span=[&](uint32_t i) {return requests[i].projected_span>0?double(requests[i].projected_span):std::sqrt(double(requests[i].projected_area));};
        for(uint32_t i=0;i<requests.size();++i)if(caps[i]>page)pending.push({span(i)/page,i,page});
        while(!pending.empty()) {
            const auto item=pending.top();pending.pop();
            const uint64_t extra=uint64_t(item.resolution)*item.resolution*3;
            if(extra>remaining)continue; // Remaining budget only decreases.
            remaining-=extra;resolutions[item.index]*=2;
            if(resolutions[item.index]<caps[item.index])pending.push({span(item.index)/resolutions[item.index],item.index,resolutions[item.index]});
        }
    } else for(uint32_t level=page;level<maximum;level*=2) {
        const uint64_t extra=uint64_t(level)*level*3;
        for(uint32_t i:order) if(resolutions[i]==level && caps[i]>=level*2 && remaining>=extra) {
            resolutions[i]*=2; remaining-=extra;
        }
    }
    auto larger=[&](uint32_t a,uint32_t b) {return resolutions[a]>resolutions[b];};
    if (!std::is_sorted(order.begin(),order.end(),larger)) std::stable_sort(order.begin(),order.end(),larger);
    const uint32_t side=atlas/page;
    std::vector<uint8_t> occupied(uint64_t(side)*side,0);
    // Equal-size squares visit the same grid in row-major order. No earlier
    // cell can become free. Smaller squares start over to fill the gaps.
    uint32_t previous_width=0;
    uint64_t next_cell=0;
    for(uint32_t i:order) {
        uint32_t res=resolutions[i], width=res/page;
        if(width!=previous_width) {previous_width=width;next_cell=0;}
        const uint32_t columns=side/width;
        bool placed=false;
        while(next_cell<uint64_t(columns)*columns && !placed) {
            const auto cell=next_cell++;
            const uint32_t x=uint32_t(cell%columns)*width, y=uint32_t(cell/columns)*width;
            bool free=true;
            for(uint32_t v=y;v<y+width && free;++v) for(uint32_t u=x;u<x+width;++u)
                if(occupied[uint64_t(v)*side+u]) {free=false;break;}
            if(!free) continue;
            for(uint32_t v=y;v<y+width;++v) for(uint32_t u=x;u<x+width;++u) occupied[uint64_t(v)*side+u]=1;
            out.placements.push_back({requests[i].pool_index,res,x*page,y*page});
            out.cursor_y=std::max(out.cursor_y,(y+width)*page);
            placed=true;
        }
        if(!placed) {out={};return false;}
    }
    // Legacy fallback emit may append only below the packed rectangles.
    // Holes in earlier rows are owned by this grid, not the shelf cursor.
    out.cursor_x=0;out.row_height=0;
    if (priority && !density_refinement) priority->Remember(caps, order, atlas, page, out);
    return true;
}
} // namespace prism::graphics::lumen
