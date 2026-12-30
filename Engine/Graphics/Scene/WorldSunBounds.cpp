#include "WorldSunBounds.h"
#include "Graphics/Utilities/GeometryFirstHit.h"
#include "Graphics/RHI/Core/RHIMath.h"
#include <algorithm>
#include <cmath>
#include <bit>
#include <limits>
#include <memory>

namespace prism::graphics {
namespace {
using Point = std::array<double,3>;
constexpr int side = kWorldSunGridSide;
constexpr float emptyDepth = -1e25f;
constexpr size_t tableBudget = 64u << 20;

bool finite(double value) {
    // Like GeometryFirstHit, preserve the IEEE-bit test under -ffast-math.
    volatile u64 bits=std::bit_cast<u64>(value);
    return (bits & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}
bool finite(float value) {
    volatile u32 bits=std::bit_cast<u32>(value);
    return (bits & 0x7f800000u) != 0x7f800000u;
}
double dot(const Point& a, const Point& b) {
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}
Point cross(const Point& a, const Point& b) {
    return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]};
}
Point normalized(Point p) {
    const double inv = 1 / std::sqrt(dot(p,p));
    for (auto& x:p) x = float(x*inv); // The shader must use these same axes.
    return p;
}

struct Grid {
    Point axes[3], origin;
    double low[2]{}, step[2]{}, epsilon{};
    WorldSunBounds data;
    struct ProjectedTriangle { std::array<float,4> origin,edge1,edge2; u32 instance,triangle; };
    std::vector<ProjectedTriangle> projected;
    std::vector<std::vector<u32>> candidates{side*side};
    size_t references{};
    size_t indexCapacity{};
    size_t remainingVisits = 16u * 1024u * 1024u;
    // Charge the replacement allocation before reserve(), while the old
    // allocation is still live. Shared BLAS instances can expand to many more
    // projected triangles than the original scene contains.
    bool canGrowTables(size_t extraBytes) const {
        const size_t allocated = data.capacity() * sizeof(WorldSunBounds::value_type)
            + candidates.capacity() * sizeof(std::vector<u32>) + projected.capacity() * sizeof(ProjectedTriangle)
            + indexCapacity * sizeof(u32);
        return allocated <= tableBudget && extraBytes <= tableBudget - allocated;
    }
    Point project(Point world) const {
        for (int k=0;k<3;++k) world[k]-=origin[k];
        return {(dot(axes[0],world)-low[0])/step[0],
                (dot(axes[1],world)-low[1])/step[1],dot(axes[2],world)};
    }
    bool triangle(Point a,Point b,Point c,u32 instanceIndex,u32 triangleIndex) {
        for (int k=0;k<3;++k) if (!finite(a[k]) || !finite(b[k]) || !finite(c[k])) return false;
        double ax=b[0]-a[0], ay=b[1]-a[1], bx=c[0]-a[0], by=c[1]-a[1];
        double det=ax*by-ay*bx;
        if (det<0) {std::swap(b,c);std::swap(ax,bx);std::swap(ay,by);det=-det;}
        const double gx = det>1e-12 ? ((b[2]-a[2])*by-(c[2]-a[2])*ay)/det : 0;
        const double gy = det>1e-12 ? (ax*(c[2]-a[2])-bx*(b[2]-a[2]))/det : 0;
        const double highZ=std::max({a[2],b[2],c[2]});
        const double uvError=epsilon/std::min(step[0],step[1]);
        const double planeError=epsilon+uvError*(std::abs(gx)+std::abs(gy));
        const auto cellRange=[](double lo,double hi,int& begin,int& end) {
            if (!finite(lo) || !finite(hi) || lo>hi || lo>=side || hi<0) return false;
            begin=static_cast<int>(std::floor(std::clamp(lo,0.,double(side-1))));
            end=static_cast<int>(std::floor(std::clamp(hi,0.,double(side-1))));
            return true;
        };
        int x0,x1,y0,y1;
        if (!cellRange(std::min({a[0],b[0],c[0]})-uvError,std::max({a[0],b[0],c[0]})+uvError,x0,x1) ||
            !cellRange(std::min({a[1],b[1],c[1]})-uvError,std::max({a[1],b[1],c[1]})+uvError,y0,y1)) return false;
        const size_t visits=size_t(x1-x0+1)*size_t(y1-y0+1);
        if(visits>remainingVisits) return false;
        remainingVisits-=visits;
        const Point corners[]{a,b,c};
        if (projected.size()==projected.capacity()) {
            const size_t capacity=std::max<size_t>(1,2*projected.capacity());
            if (!canGrowTables(capacity*sizeof(ProjectedTriangle))) return false;
            projected.reserve(capacity);
        }
        const u32 id=u32(projected.size());
        projected.push_back({{float(a[0]),float(a[1]),float(a[2]),float(highZ+epsilon)},
                             {float(ax),float(ay),float(gx),float(planeError)},
                             {float(bx),float(by),float(gy),float(det)},instanceIndex,triangleIndex});
        for (int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
            bool outside=false, covered=det>1e-12;
            for(int edge=0;edge<3;++edge) {
                const auto& start=corners[edge];const auto& end=corners[(edge+1)%3];
                const double dx=end[0]-start[0],dy=end[1]-start[1];
                const double middle=dx*(y+.5-start[1])-dy*(x+.5-start[0]);
                const double radius=(.5+uvError)*(std::abs(dx)+std::abs(dy));
                if(middle < -radius){outside=true;break;}
                if(middle <= radius) covered=false;
            }
            if(outside) continue;
            auto& list=candidates[y*side+x];
            if(list.size()<129) {
                if (list.size()==list.capacity()) {
                    const size_t old=list.capacity();
                    const size_t capacity=std::min<size_t>(129,std::max<size_t>(1,2*old));
                    if (!canGrowTables(capacity*sizeof(u32))) return false;
                    list.reserve(capacity);
                    indexCapacity+=list.capacity()-old;
                }
                list.push_back(id);
                ++references;
            }
            const double center=a[2]+gx*(x+.5-a[0])+gy*(y+.5-a[1]);
            // Both the true plane and the global vertex maximum bound depth
            // from above. Choose one affine bound for the entire square.
            const bool usePlane=det>1e-12 && center+planeError<highZ+epsilon;
            std::array<float,4>& upper=data[5+2*(y*side+x)];
            std::array<float,4>& lower=data[6+2*(y*side+x)];
            const bool replace=covered && 4*(center-planeError)>double(lower[0])+lower[1]+lower[2]+lower[3];
            for(int i=0;i<4;++i) {
                const double z=center+gx*((i&1)-.5)+gy*((i>>1)-.5);
                upper[i]=std::max(upper[i],float(usePlane ? z+planeError : highZ+epsilon));
                if(replace) lower[i]=float(z-planeError);
            }
        }
        return true;
    }
};
}


#include "WorldPointCells.inl"

namespace {
// A sun ray has a fixed projection. Each edge defines a half-plane in
// light space. Inflate it by the support radius of the entire cell, plus
// the same rounding envelope as the original prism/box test. This only
// removes candidates. Hits are still decided by environmentTriangleHit.
struct SunFootprint {
    struct Edge { double x, y, constant; };
    Edge edges[3];
    double dx, dy, upper;

    bool project(const ray_geometry::Triangle& t, const Point& center,
                 const Point& u, const Point& v, const Point& axis, double radius, double pad) {
        const Point a{t.a[0]-center[0], t.a[1]-center[1], t.a[2]-center[2]};
        const Point b{t.e1[0],t.e1[1],t.e1[2]}, c{t.e2[0],t.e2[1],t.e2[2]};
        const double ax=dot(a,u), ay=dot(a,v), bx=dot(b,u), by=dot(b,v), cx=dot(c,u), cy=dot(c,v);
        const double det=bx*cy-by*cx;
        // Needles and grazing faces retain their original box. Never
        // derive a plane or a separating edge from an unstable projection.
        if (!finite(det) || std::abs(det)<=std::max(1e-12, .001*std::max(dot(b,b),dot(c,c)))) return false;
        const double sign=det>0 ? 1.0 : -1.0;
        auto edge = [&](double x,double y,double ex,double ey) -> Edge {
            return {-sign*ey,sign*ex,sign*(ey*x-ex*y)+radius*(std::abs(ex)+std::abs(ey))};
        };
        edges[0]=edge(ax,ay,bx,by);
        edges[1]=edge(ax+bx,ay+by,cx-bx,cy-by);
        edges[2]=edge(ax+cx,ay+cy,-cx,-cy);
        const double bz=dot(b,axis), cz=dot(c,axis);
        dx=(bz*cy-by*cz)/det;
        dy=(bx*cz-bz*cx)/det;
        upper=dot(a,axis)-dx*ax-dy*ay+radius*(std::abs(dx)+std::abs(dy))+pad;
        return finite(upper);
    }

    double depth(double x, double y) const {
        for (const auto& e : edges)
            if (e.x*x+e.y*y+e.constant<0) return emptyDepth;
        return upper+dx*x+dy*y;
    }
};

struct SunLeaf {
    SunFootprint faces[2];
    u32 count{};
    u32 id{};
    float depth(double x, double y, float box) const {
        if (!count || box==emptyDepth) return box;
        double z=faces[0].depth(x,y);
        if (count==2) z=std::max(z,faces[1].depth(x,y));
        return std::min(box,float(z));
    }
};
} // namespace

// Each cell stores the nearest static subtrees along the sun
// direction, plus an upper bound for every omitted leaf. A cell is never
// sampled as a visibility bit. The fragment tests the current segment.
template<int side, int units, int innerRadius = 0>
static std::vector<u32> buildSunLevel(const ray_geometry::SceneBVH& geometry,
    std::span<const u32> slots, math::v3 towardSun, math::v3 anchor,
    void (*run)(u32, const std::function<void(u32)>&), size_t tailWords=0) {
    constexpr int bands=8, rows=side/bands;
    constexpr double step=1.0/units;
    Point dir{towardSun.x,towardSun.y,towardSun.z};
    if (!finite(dot(dir,dir)) || dot(dir,dir)<1e-10 || geometry.top.empty()) return {};
    Point axis=normalized(dir);
    const Point u=normalized(cross(std::abs(axis[1])<.9?Point{0,1,0}:Point{1,0,0},axis));
    const Point v=normalized(cross(axis,u));
    const Point center{anchor.x,anchor.y,anchor.z};
    double extent=1;
    for (int k=0;k<3;++k)
        extent=std::max({extent,std::abs(center[k]),std::abs(double(geometry.top[0].lo[k])),
                         std::abs(double(geometry.top[0].hi[k]))});
    if (extent>10000 || !finite(extent)) return {};
    // Cover float projection, normalization and ray/slab rounding. Restrict
    // receivers and future poses to the same coordinate envelope in GLSL.
    const float envelope=float(2*extent);
    const double pad=std::max(.00015,double(envelope)*128*std::numeric_limits<float>::epsilon());
    // Stable identity BLAS owners fit in one high byte on the fast path.
    if (slots.size()>256 || geometry.bottom.size()>(1u<<24)) return {};
    constexpr int primary=63, keep=2*primary;
    struct Entry { float depth; u32 id; };
    struct Cell {
        Entry entries[primary];
        int count;
        float omitted;
        std::unique_ptr<Entry[]> tail;
        // Leave unused entries untouched. Only dense cells allocate the
        // second span, rather than reserving it for all 512 x 512 cells.
        Cell() : count(0), omitted(emptyDepth) {}
        void add(Entry e) {
            if (e.depth<=omitted) return;
            if (count==primary) tail=std::make_unique_for_overwrite<Entry[]>(primary);
            auto insert=[](Entry* list,int n,Entry e) {
                while (n && list[n-1].depth<e.depth) {
                    list[n]=list[n-1];
                    --n;
                }
                list[n]=e;
            };
            if (count<primary) {
                insert(entries,count++,e);
                return;
            }
            if (e.depth>entries[primary-1].depth) {
                Entry displaced=entries[primary-1];
                insert(entries,primary-1,e);
                e=displaced;
            }
            if (count==keep) {
                if (e.depth<=tail[primary-1].depth) {
                    omitted=e.depth;
                    return;
                }
                omitted=tail[primary-1].depth;
                --count;
            }
            insert(tail.get(),count-primary,e);
            ++count;
        }
    };
    std::array<std::vector<Cell>,bands> cells;
    std::vector<u32> result(16+side*side*2);
    const auto bits=[](float x){return std::bit_cast<u32>(x);};
    for (int k=0;k<3;++k) {
        result[k]=bits(float(center[k])); result[3+k]=bits(float(u[k]));
        result[6+k]=bits(float(v[k])); result[9+k]=bits(float(axis[k]));
    }
    result[12]=bits(envelope);
    result[13]=bits(float(1/step));
    // Project the cell along the ray. Precompute
    // the half width of that prism on each world axis for both children.
    Point radius{};
    for (int k=0;k<3;++k)
        radius[k]=(.5*step+pad)*(std::abs(u[k])+std::abs(v[k]))+pad;
    // Each band touches only its own rows and prunes unrelated subtrees.
    // Prefix sums after the join give deterministic offsets in one buffer.
    std::array<size_t,bands> sizes{};
    auto projectBand=[&](u32 band) {
        const int y0=band*rows, y1=y0+rows;
        auto& block=cells[band];
        block.resize(side*rows);
        std::vector<u32> stack;
        for(u32 owner=0;owner<slots.size();++owner) {
            const u32 slot=slots[owner];
            if (slot==~0u) continue;
            if (slot>=geometry.instances.size()) return;
            stack.assign(1,geometry.instances[slot].root);
            size_t visited=0;
            while (!stack.empty()) {
                const u32 at=stack.back(); stack.pop_back();
                if (at>=geometry.bottom.size() || ++visited>geometry.bottom.size()) return;
                const auto& b=geometry.bottom[at];
                Point mid{}, half{};
                for(int k=0;k<3;++k) {
                    mid[k]=.5*(double(b.lo[k])+b.hi[k])-center[k];
                    half[k]=.5*(double(b.hi[k])-b.lo[k]);
                }
                const auto span=[&](Point a) {
                    return std::abs(a[0])*half[0]+std::abs(a[1])*half[1]+std::abs(a[2])*half[2]+pad;
                };
                const double x=dot(mid,u)/step+side/2, y=dot(mid,v)/step+side/2;
                const double rx=span(u)/step, ry=span(v)/step;
                if(x+rx<0 || y+ry<y0 || x-rx>=side || y-ry>=y1) continue;
                if constexpr (innerRadius>0) {
                    // A subtree wholly inside the finer grid is never queried here.
                    if (std::abs(x-side/2)+rx<innerRadius*units && std::abs(y-side/2)+ry<innerRadius*units) continue;
                }
                // Each candidate may cover at most two internal levels.
                // Deeper subtrees are split here, before rasterization.
                if (!b.links[3]) {
                    bool split=false;
                    for (int k=0;k<2;++k) {
                        if (b.links[k]>=geometry.bottom.size()) return;
                        const auto& child=geometry.bottom[b.links[k]];
                        if (child.links[3]) continue;
                        for (int l=0;l<2;++l) {
                            if (child.links[l]>=geometry.bottom.size()) return;
                            split |= !geometry.bottom[child.links[l]].links[3];
                        }
                    }
                    if (split) {
                        stack.push_back(b.links[0]);
                        stack.push_back(b.links[1]);
                        continue;
                    }
                }
                // A retained subtree covers at most four leaves. Project
                // once per band, not once per texel in a large triangle.
                SunLeaf leaves[4];
                auto prepareLeaf = [&](u32 id, int which) {
                    const auto& node=geometry.bottom[id];
                    auto& leaf=leaves[which];
                    leaf.id=id;
                    if (!node.links[3] || u64(node.links[2])+node.links[3]>geometry.triangles.size()) return false;
                    if (node.links[3]>2) return true;
                    for (u32 i=0; i<node.links[3]; ++i)
                        if (!leaf.faces[i].project(geometry.triangles[node.links[2]+i],
                                center,u,v,axis,.5*step+pad,pad)) return true;
                    leaf.count=node.links[3];
                    return true;
                };
                if (b.links[3]) {
                    if (!prepareLeaf(at,0)) return;
                } else {
                    for (int child=0;child<2;++child) {
                        const u32 id=b.links[child];
                        const auto& node=geometry.bottom[id];
                        if (node.links[3]) {
                            if (!prepareLeaf(id,2*child)) return;
                        } else if (!prepareLeaf(node.links[0],2*child) ||
                                   !prepareLeaf(node.links[1],2*child+1)) return;
                    }
                }
                const int left=int(std::max(0.,x-rx)), right=int(std::min(double(side-1),x+rx));
                const int low=int(std::max(double(y0),y-ry)), high=int(std::min(double(y1-1),y+ry));
                const double maxZ=dot(mid,axis)+span(axis);
                for (int j=low;j<=high;++j) for (int i=left;i<=right;++i) {
                    Point origin{};
                    for (int k=0;k<3;++k)
                        origin[k]=center[k]+(i+.5-side/2)*step*u[k]+(j+.5-side/2)*step*v[k];
                    auto upper=[&](const ray_geometry::Node& node) {
                        double front=maxZ, back=emptyDepth;
                        for(int k=0;k<3;++k) {
                            if (std::abs(axis[k])<1e-6) {
                                if (axis[k]==0 && (node.lo[k]>origin[k]+radius[k] ||
                                                  node.hi[k]<origin[k]-radius[k])) return emptyDepth;
                                continue;
                            }
                            const double a=(node.lo[k]-origin[k]-radius[k])/axis[k];
                            const double c=(node.hi[k]-origin[k]+radius[k])/axis[k];
                            front=std::min(front,std::max(a,c)); back=std::max(back,std::min(a,c));
                        }
                        return front<back ? emptyDepth : float(front+pad);
                    };
                    // Collapse only overlapping projections. Keep the deepest
                    // occupied branch if its sibling misses this cell entirely.
                    auto merge=[](u32 parent, Entry a, Entry b) {
                        if (a.depth==emptyDepth) return b;
                        if (b.depth==emptyDepth) return a;
                        return Entry{std::max(a.depth,b.depth),parent};
                    };
                    const double px=(i+.5-side/2)*step, py=(j+.5-side/2)*step;
                    auto leaf=[&](int which) {
                        const auto& entry=leaves[which];
                        return Entry{entry.depth(px,py,upper(geometry.bottom[entry.id])),entry.id};
                    };
                    auto branch=[&](int child) {
                        const u32 n=b.links[child];
                        return geometry.bottom[n].links[3] ? leaf(2*child) :
                            merge(n,leaf(2*child),leaf(2*child+1));
                    };
                    const auto [z,id]=b.links[3] ? leaf(0) : merge(at,branch(0),branch(1));
                    block[(j-y0)*side+i].add({z,(owner<<24)|id});
                }
            }
        }
        size_t words=0;
        for (const Cell& cell:block) {
            const int first=std::min(cell.count,primary), rest=cell.count-first;
            words+=first+(first+7)/8;
            if (first==primary) words+=2+rest+(rest+7)/8;
        }
        sizes[band]=words+1;
    };
    if (run) run(bands,projectBand);
    else for (int i=0;i<bands;++i) projectBand(i);
    size_t words=result.size();
    for (size_t size:sizes) {
        if (size==0) return {};
        words+=size-1;
    }
    // A six-bit primary count and the old cutoff stay readable by
    // existing shaders. On unusually dense scenes omit the extensions
    // for this level to bound total storage (three levels + 12 MiB point
    // reserve fit within 128 MiB). The first omitted depth remains valid.
    const bool extend=words<=size_t(side)*side*76;
    result[15]=extend ? 1u : 0u;
    result.reserve((extend ? words : size_t(side)*side*74)+tailWords);
    u32 at=16;
    for (const auto& block:cells) for (const auto& cell:block) {
        const int first=std::min(cell.count,primary);
        const bool hasHeader=extend && first==primary;
        if (hasHeader) {
            result.push_back(u32(cell.count-first));
            result.push_back(bits(cell.omitted));
        }
        result[at++]=(u32(result.size())<<6)|u32(first);
        result[at++]=bits(cell.count>first ? cell.tail[0].depth : cell.omitted);
        // Each span starts its own group of eight, including the tail.
        auto append=[&](const Entry* entries,int count) {
            for (int j=0;j<count;++j) {
                if ((j&7)==0) result.push_back(bits(entries[j].depth));
                result.push_back(entries[j].id);
            }
        };
        append(cell.entries,first);
        if (hasHeader) append(cell.tail.get(),cell.count-first);
    }
    return result;
}

std::vector<u32> BuildWorldSunCells(const ray_geometry::SceneBVH& geometry,
    std::span<const u32> slots, math::v3 towardSun, math::v3 anchor,
    void (*run)(u32, const std::function<void(u32)>&)) {
    // Each level has its own candidate budget and relative offsets. Round
    // the inner exclusion down so the coarse grid overlaps the finer grid.
    constexpr int nearSide=512, nearUnits=16, side=256, units=3;
    const auto farCells=buildSunLevel<side,1,side/(2*units)>(geometry,slots,towardSun,anchor,run);
    const auto outer=buildSunLevel<side,units,nearSide/(2*nearUnits)>(geometry,slots,towardSun,anchor,run);
    auto cells=buildSunLevel<nearSide,nearUnits>(geometry,slots,towardSun,anchor,run,outer.size()+farCells.size());
    if (cells.empty()) return {};
    if (!outer.empty()) {
        const u32 outerStart=u32(cells.size());
        cells[14]=outerStart;
        cells.insert(cells.end(),outer.begin(),outer.end());
        if (!farCells.empty()) {
            cells[outerStart+14]=u32(outer.size());
            cells.insert(cells.end(),farCells.begin(),farCells.end());
        }
    }
    return cells;
}

std::vector<u32> BuildSunBlockerWitness(const ray_geometry::SceneBVH& geometry,
    std::span<const math::m4x4> transforms, math::v3 towardSun, u32 sunIndex, u32 sunId, u32 lightCount) {
    constexpr u32 n=512, header=36;
    if (geometry.top.empty() || geometry.instances.empty() || transforms.empty()) return {};
    Point dir{towardSun.x,towardSun.y,towardSun.z};
    if (!finite(dot(dir,dir)) || dot(dir,dir)<1e-10) return {};
    Point axis=normalized(dir);
    Point u=normalized(cross(std::abs(axis[1])<.9?Point{0,1,0}:Point{1,0,0},axis));
    Point v=normalized(cross(axis,u));
    const auto& box=geometry.top.front();
    Point center{};
    for(int k=0;k<3;++k) {
        if(!finite(box.lo[k]) || !finite(box.hi[k]) || box.lo[k]>box.hi[k]) return {};
        center[k]=float((double(box.lo[k])+box.hi[k])*.5);
    }
    double lo[2]{},hi[2]{};
    for(int k=0;k<2;++k) {
        const Point& a=k==0?u:v;
        for(int j=0;j<3;++j) {
            double a0=(box.lo[j]-center[j])*a[j],a1=(box.hi[j]-center[j])*a[j];
            lo[k]+=std::min(a0,a1); hi[k]+=std::max(a0,a1);
        }
        if(hi[k]-lo[k]<1e-5) return {};
    }
    auto bits=[](float x){return std::bit_cast<u32>(x);};
    std::vector<u32> result(header+2*n*n);
    result[0]=0x53425731u; result[1]=n; result[3]=lightCount;
    result[11]=sunIndex; result[12]=sunId;
    for(int j=0;j<3;++j) {
        result[20+j]=bits(float(center[j])); result[27+j]=bits(float(u[j])); result[30+j]=bits(float(v[j]));
    }
    result[23]=bits(float(lo[0])); result[24]=bits(float(lo[1]));
    result[25]=bits(float(n/(hi[0]-lo[0]))); result[26]=bits(float(n/(hi[1]-lo[1])));
    std::vector<float> depth(n*n,-std::numeric_limits<float>::infinity());
    std::vector<u32> stack;
    for(u32 i=0;i<geometry.instances.size();++i) {
        const auto& inst=geometry.instances[i];
        if(inst.instance_id>=transforms.size()) return {};
        const auto& world=transforms[inst.instance_id];
        stack.assign(1,inst.root);
        size_t visits=0;
        while(!stack.empty()) {
            u32 at=stack.back();stack.pop_back();
            if(at>=geometry.bottom.size() || ++visits>geometry.bottom.size()) return {};
            const auto& node=geometry.bottom[at];
            if(!node.links[3]) {stack.push_back(node.links[0]);stack.push_back(node.links[1]);continue;}
            if(u64(node.links[2])+node.links[3]>geometry.triangles.size()) return {};
            for(u32 t=node.links[2];t<node.links[2]+node.links[3];++t) {
                const auto& tri=geometry.triangles[t];
                Point p[3]{};
                for(int corner=0;corner<3;++corner) {
                    Point w{};
                    for(int r=0;r<3;++r) {
                        w[r]=math::elem(world,3,r)-center[r];
                        for(int c=0;c<3;++c)
                            w[r]+=double(math::elem(world,c,r))*(double(tri.a[c])+(corner==1?tri.e1[c]:corner==2?tri.e2[c]:0));
                    }
                    p[corner]={(dot(w,u)-lo[0])*n/(hi[0]-lo[0]),(dot(w,v)-lo[1])*n/(hi[1]-lo[1]),dot(w,axis)};
                }
                double ax=p[1][0]-p[0][0],ay=p[1][1]-p[0][1],bx=p[2][0]-p[0][0],by=p[2][1]-p[0][1];
                double det=ax*by-ay*bx;
                double area=std::abs(det)*(hi[0]-lo[0])*(hi[1]-lo[1])/(n*n);
                if(!finite(det) || area<=.25) continue;
                int x0=std::clamp(int(std::floor(std::min({p[0][0],p[1][0],p[2][0]}))),0,int(n)-1);
                int x1=std::clamp(int(std::floor(std::max({p[0][0],p[1][0],p[2][0]}))),0,int(n)-1);
                int y0=std::clamp(int(std::floor(std::min({p[0][1],p[1][1],p[2][1]}))),0,int(n)-1);
                int y1=std::clamp(int(std::floor(std::max({p[0][1],p[1][1],p[2][1]}))),0,int(n)-1);
                for(int y=y0;y<=y1;++y) for(int x=x0;x<=x1;++x) {
                    double dx=x+.5-p[0][0],dy=y+.5-p[0][1];
                    double a=(dx*by-dy*bx)/det,b=(ax*dy-ay*dx)/det;
                    if(a<0 || b<0 || a+b>1) continue;
                    float z=float(p[0][2]+a*(p[1][2]-p[0][2])+b*(p[2][2]-p[0][2]));
                    u32 cell=y*n+x;
                    if(z>depth[cell]) {
                        depth[cell]=z;
                        result[header+2*cell]=i+1; result[header+2*cell+1]=t;
                    }
                }
            }
        }
    }
    return result;
}

WorldSunBounds BuildWorldSunBounds(const ray_geometry::SceneBVH& geometry,
                                  std::span<const math::m4x4> transforms, math::v3 towardSun, const std::atomic_bool* cancel) {
    if(geometry.top.empty() || geometry.instances.empty() || transforms.empty()) return {};
    if(geometry.instances.size()>std::numeric_limits<u32>::max()) return {};
    const auto& box=geometry.top.front();
    for (int k=0;k<3;++k)
        if (!finite(box.lo[k]) || !finite(box.hi[k]) || box.lo[k]>box.hi[k]) return {};
    Point direction{towardSun.x,towardSun.y,towardSun.z};
    if(!finite(dot(direction,direction)) || dot(direction,direction)<1e-10) return {};
    Grid grid{};
    grid.axes[2]=normalized(direction);
    grid.axes[0]=normalized(cross(std::abs(grid.axes[2][1])<.9?Point{0,1,0}:Point{1,0,0},grid.axes[2]));
    grid.axes[1]=normalized(cross(grid.axes[2],grid.axes[0]));
    double magnitude=1,extent[3]{};
    for(int k=0;k<3;++k) {
        grid.origin[k]=float((double(box.lo[k])+box.hi[k])*.5);
        extent[k]=std::max(box.hi[k]-grid.origin[k],grid.origin[k]-box.lo[k]);
        magnitude=std::max({magnitude,std::abs(double(box.lo[k])),std::abs(double(box.hi[k]))});
    }
    if(magnitude>10000) return {}; // Large-coordinate error needs independent certification.
    grid.epsilon=std::max(.00015,magnitude*64*std::numeric_limits<float>::epsilon());
    for(int k=0;k<2;++k) {
        double span=grid.epsilon;
        for(int j=0;j<3;++j) span+=extent[j]*std::abs(grid.axes[k][j]);
        grid.low[k]=float(-span);
        grid.step[k]=float((span-grid.low[k])/side);
    }
    grid.data.assign(kWorldSunGridRecords,{emptyDepth,emptyDepth,emptyDepth,emptyDepth});
    for(int k=0;k<3;++k) grid.data[k]={float(grid.axes[k][0]),float(grid.axes[k][1]),float(grid.axes[k][2]),float(k<2?grid.low[k]:0)};
    grid.data[3]={float(grid.step[0]),float(grid.step[1]),float(side),float(grid.epsilon)};
    grid.data[4]={float(grid.origin[0]),float(grid.origin[1]),float(grid.origin[2]),0};
    std::vector<u32> stack;
    // Shared mesh BLASes may be revisited by another instance. Within a single
    // traversal each node may be visited once, bounding even cyclic input.
    std::vector<u32> lastInstance(geometry.bottom.size(), std::numeric_limits<u32>::max());
    for(u32 idx=0;idx<geometry.instances.size();++idx) {
        const auto& instance=geometry.instances[idx];
        if(instance.instance_id>=transforms.size()) return {};
        const auto& world=transforms[instance.instance_id];
        // Refuse numerically ill-conditioned transforms. The exact-scene ray
        // works in the original instance frame and stays available for them.
        double worldNorm=0,inverseNorm=0;
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) {
            worldNorm=std::max(worldNorm,std::abs(double(math::elem(world,c,r))));
            inverseNorm=std::max(inverseNorm,std::abs(double(instance.inverse_rows[r][c])));
        }
        if(worldNorm*inverseNorm>4 || worldNorm*inverseNorm<.01) return {};
        stack.assign(1,instance.root);
        while(!stack.empty()) {
            if(cancel && cancel->load(std::memory_order_relaxed)) return {};
            const auto at=stack.back();stack.pop_back();
            if(at>=geometry.bottom.size() || lastInstance[at]==idx)return {};
            lastInstance[at]=idx;
            const auto& n=geometry.bottom[at];
            if(n.links[3]==0) {stack.push_back(n.links[0]);stack.push_back(n.links[1]);continue;}
            if(u64(n.links[2])+n.links[3]>geometry.triangles.size())return {};
            for(u32 i=0;i<n.links[3];++i) {
                const auto& triangle=geometry.triangles[n.links[2]+i];
                Point projected[3];
                for(int v=0;v<3;++v) {
                    Point p{};for(int r=0;r<3;++r) {
                        p[r]=math::elem(world,3,r);
                        for(int c=0;c<3;++c) p[r]+=double(math::elem(world,c,r))*(double(triangle.a[c])+
                            (v==1?triangle.e1[c]:(v==2?triangle.e2[c]:0)));
                        if(!finite(p[r]) || p[r]<box.lo[r]-grid.epsilon || p[r]>box.hi[r]+grid.epsilon)return {};
                    }
                    projected[v]=grid.project(p);
                }
                if(!grid.triangle(projected[0],projected[1],projected[2],idx,n.links[2]+i)) return {};
            }
        }
    }
    // Every uncertain cell either has its complete conservative triangle list
    // or requests the existing scene traversal. Store densely packed indices.
    const size_t cells=grid.data.size(), tris=cells+side*side;
    const size_t maxRecords=tris+3*grid.projected.size()+(grid.references+3)/4+(grid.projected.size()+1)/2;
    if (maxRecords>tableBudget/sizeof(WorldSunBounds::value_type) ||
        !grid.canGrowTables(maxRecords*sizeof(WorldSunBounds::value_type))) return std::move(grid.data);
    grid.data.reserve(maxRecords);
    grid.data.resize(tris);
    for(const auto& t:grid.projected) {
        grid.data.push_back(t.origin);grid.data.push_back(t.edge1);grid.data.push_back(t.edge2);
    }
    grid.data[4][3]=std::bit_cast<float>(u32(grid.data.size()));
    u32 packedCount=0;
    for(size_t cell=0;cell<grid.candidates.size();++cell) {
        auto& list=grid.candidates[cell];
        auto& range=grid.data[cells+cell];
        if(list.size()>128) {range={-1,0,0,0};continue;}
        std::sort(list.begin(),list.end(),[&](u32 a,u32 b){return grid.projected[a].origin[3]>grid.projected[b].origin[3];});
        range={std::bit_cast<float>(packedCount),float(list.size()),0,0};
        for (u32 id:list) {
            if ((packedCount%4)==0) grid.data.emplace_back();
            grid.data.back()[packedCount%4]=std::bit_cast<float>(id);
            ++packedCount;
        }
    }
    grid.data[2][3]=std::bit_cast<float>(u32(grid.data.size()));
    for(size_t i=0;i<grid.projected.size();i+=2) {
        std::array<float,4> packed{};
        for(size_t j=0;j<2 && i+j<grid.projected.size();++j) {
            const auto& t=grid.projected[i+j];packed[2*j]=std::bit_cast<float>(t.instance);
            packed[2*j+1]=std::bit_cast<float>(t.triangle);
        }
        grid.data.push_back(packed);
    }
    return std::move(grid.data);
}
}
