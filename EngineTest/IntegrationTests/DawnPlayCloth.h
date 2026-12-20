#pragma once

#include "Engine/Graphics/RHI/Core/RHIMeshAsset.h"
#include "Engine/Simulation/SoftBodyCook.h"
#include "Engine/Simulation/SimulationAPI.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

namespace prism::tests::dawn_sponza {

// Display binding for an engine cloth body in the Play physics world.
// Each Sponza curtain/valance is a separate mesh aligned with the XY plane.
// Preserve the original folds and UV seams using rest-space grid weights.
class DawnPlayCloth {
    using Vec = prism::math::v3;
public:
    // Same layout as SceneDataAdapter's interleaved RenderMesh.
    struct Vertex {
        float x, y, z;
        u32 colorSigns, normal, tangent;
        float u, v;
    };
    static_assert(sizeof(Vertex) == 32);

    static bool IsCloth(std::string_view path) {
        return path.find("Sponza_Curtain_") != path.npos || path.find("Sponza_Fabric_") != path.npos;
    }

    bool Initialize(const graphics::rhi::RHIMeshAsset& asset) {
        *this = {};
        const u32 n = asset.num_vertices;
        if (!n || !asset.num_indices || asset.num_indices % 3 ||
            (asset.index_size != 2 && asset.index_size != 4) ||
            asset.position_buffer.size() != size_t(n) * 12 ||
            asset.index_buffer.size() != size_t(asset.num_indices) * asset.index_size ||
            asset.element_buffer.size() % n) return false;
        const size_t stride = asset.element_buffer.size() / n;
        if (stride != 20 && stride != 24) return false;
        vertices_.resize(n);
        skin_.resize(n);
        Vec low{1e6f, 1e6f, 1e6f}, high{-1e6f, -1e6f, -1e6f};
        for (u32 i = 0; i < n; ++i) {
            Vertex& v = vertices_[i];
            const auto* element = asset.element_buffer.data() + i * stride;
            std::memcpy(&v.x, asset.position_buffer.data() + i * 12, 12);
            std::memcpy(&v.colorSigns, element, 12);
            std::memcpy(&v.u, element + stride - 8, 8);
            const Vec p{v.x, v.y, v.z};
            skin_[i].rest = p;
            for (int k = 0; k < 3; ++k) {
                if (!std::isfinite(p[k])) return false;
                low[k] = std::min(low[k], p[k]);
                high[k] = std::max(high[k], p[k]);
            }
        }
        // Cache the coefficients of dP/du for the original triangles.
        for (u32 i = 0; i < asset.num_indices; i += 3) {
            Face face{};
            for (u32 j = 0; j < 3; ++j) {
                std::memcpy(&face.index[j], asset.index_buffer.data() + (i+j)*asset.index_size, asset.index_size);
                if (face.index[j] >= n) return false;
            }
            const auto& a = vertices_[face.index[0]];
            const auto& b = vertices_[face.index[1]];
            const auto& c = vertices_[face.index[2]];
            const float det = (b.u-a.u)*(c.v-a.v) - (c.u-a.u)*(b.v-a.v);
            if (std::abs(det) > 1e-10f) {
                face.du1 = (c.v-a.v) / det;
                face.du2 = (a.v-b.v) / det;
            }
            faces_.push_back(face);
        }

        // The attachment band contains the folds wrapped around the support.
        simulation::soft_cloth_cook_desc desc;
        desc.width_m = high.x - low.x;
        desc.height_m = high.y - low.y - .10f;
        if (desc.width_m < .1f || desc.height_m < .1f || desc.width_m > 20 || desc.height_m > 20) return false;
        desc.origin_x = low.x;
        desc.origin_y = low.y;
        desc.origin_z = (low.z + high.z) * .5f;
        // The upper valances loop over a balcony. Their AABB centers sit
        // inside the railing, so locate the sheet on the free-hanging hem.
        if (high.z - low.z > .5f) {
            float sum = 0;
            u32 count = 0;
            for (const auto& v : vertices_) if (v.y < low.y + desc.height_m * .25f) {
                sum += v.z;
                ++count;
            }
            if (count) desc.origin_z = sum / count;
        }
        // At rest the farthest point from a node is <= 0.160 m. This is
        // within the orb radius (0.12 m) plus the Jolt vertex radius.
        constexpr float spacing = .225f;
        nx_ = desc.nx = 1 + u32(std::ceil(desc.width_m / spacing));
        desc.ny = 1 + u32(std::ceil(desc.height_m / spacing));
        std::vector<u32> pinned(nx_);
        for (u32 i = 0; i < nx_; ++i) pinned[i] = nx_ * (desc.ny - 1) + i;
        desc.fixed_vertices = pinned.data();
        desc.fixed_count = nx_;
        if (simulation::soft_cook_cloth(desc, cooked_) != simulation::soft_cook_error::ok) return false;
        positions_.resize(cooked_.positions_xyz_m.size());
        offsets_.resize(cooked_.vertex_count);
        for (auto& s : skin_) {
            const float u = (s.rest.x-low.x) * (nx_-1) / desc.width_m;
            const float v = std::min(float(desc.ny-1), (s.rest.y-low.y) * (desc.ny-1) / desc.height_m);
            const u32 x = std::min(nx_-2, u32(u)), y = std::min(desc.ny-2, u32(v));
            s.cell = x + nx_ * y;
            s.u = u-x;
            s.v = v-y;
        }
        return true;
    }

    std::span<const Vertex> Vertices() const { return vertices_; }

    // The asset is loaded before the physics world exists. Reset drops only
    // the live body, so the same display binding can be used in a new world.
    bool Start() {
        if (body_ || !cooked_.vertex_count) return false;
        simulation::soft_cloth_create_desc create;
        create.cooked = &cooked_;
        create.vertex_radius_m = .045f;
        create.damping_per_s = .35f;
        auto body = std::make_unique<Body>();
        if (simulation::soft_create_cloth(create, body->id) != simulation::soft_result::ok ||
            simulation::soft_set_wind_world_mps(body->id, Vec{0,0,.55f}) != simulation::soft_result::ok)
            return false;
        body_ = std::move(body);
        if (Update()) return true;
        Stop();
        return false;
    }

    void Stop() { body_.reset(); }

    bool Update() {
        if (!body_) return false;
        const auto step = simulation::completed_fixed_steps();
        if (body_->lastStep == step) return true;
        // Only the authored display mesh needs normals and tangents. Avoid
        // building a second packed vertex stream for the simulation grid.
        u32 count = 0;
        if (simulation::soft_copy_positions(body_->id, positions_.data(), cooked_.vertex_count, &count)
                != simulation::soft_result::ok || count != cooked_.vertex_count)
            return false;
        Deform();
        body_->lastStep = step;
        return true;
    }

private:
    struct Body {
        simulation::soft_id id{};
        u64 lastStep{u64_invalid_id};
        ~Body() { if (id.value) simulation::soft_remove(id); }
    };
    struct Binding { Vec rest, normal, tangent; u32 cell; float u, v; };
    struct Face { u32 index[3]; float du1, du2; };
    u32 nx_{};
    simulation::soft_cooked_cloth cooked_;
    std::unique_ptr<Body> body_;
    std::vector<float> positions_;
    std::vector<Vec> offsets_;
    std::vector<Binding> skin_;
    std::vector<Face> faces_;
    std::vector<Vertex> vertices_;

    static float Dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
    static Vec Cross(Vec a, Vec b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
    Vec Position(u32 i) const {
        const auto& v = vertices_[i];
        return {v.x, v.y, v.z};
    }
    static Vec Unit(Vec v, Vec fallback) {
        const float sq = Dot(v,v);
        return sq > 1e-16f ? v / std::sqrt(sq) : fallback;
    }
    // ForwardPBR.wgsl reads XY as UNORM16 and reconstructs Z. Keep the
    // rounded pair inside the unit disk even for grazing normals.
    static u32 PackXY(Vec v) {
        auto pack = [](float f) { return prism::math::pack_unit_float<16>(.5f + f * .49998f); };
        return pack(v.x) | (pack(v.y) << 16);
    }
    void Deform() {
        for (u32 i = 0; i < cooked_.vertex_count; ++i) {
            const float* p = positions_.data() + i*3;
            const float* rest = cooked_.positions_xyz_m.data() + i*3;
            offsets_[i] = Vec{p[0]-rest[0], p[1]-rest[1], p[2]-rest[2]};
        }
        for (u32 i = 0; i < skin_.size(); ++i) {
            auto& s = skin_[i];
            auto row = [&](u32 j) { return offsets_[j]*(1-s.u) + offsets_[j+1]*s.u; };
            Vec p = s.rest + row(s.cell)*(1-s.v) + row(s.cell+nx_)*s.v;
            auto& v = vertices_[i];
            v.x = p.x; v.y = p.y; v.z = p.z;
            s.normal = s.tangent = Vec{};
        }
        for (const auto& face : faces_) {
            const Vec a = Position(face.index[0]);
            const Vec b = Position(face.index[1])-a, c = Position(face.index[2])-a;
            const Vec normal = Cross(b,c);
            const Vec tangent = b*face.du1 + c*face.du2;
            for (u32 i : face.index) {
                skin_[i].normal += normal;
                skin_[i].tangent += tangent;
            }
        }
        for (u32 i = 0; i < skin_.size(); ++i) {
            auto& v = vertices_[i];
            const auto& s = skin_[i];
            const Vec n = Unit(s.normal, {0,0,1});
            const Vec t = Unit(s.tangent - n*Dot(n,s.tangent), {1,0,0});
            v.normal = PackXY(n);
            v.tangent = PackXY(t);
            v.colorSigns = (v.colorSigns & ~0x06000000u) | (n.z >= 0 ? 0x02000000u : 0u)
                                                          | (t.z >= 0 ? 0x04000000u : 0u);
        }
    }
};

} // namespace prism::tests::dawn_sponza
