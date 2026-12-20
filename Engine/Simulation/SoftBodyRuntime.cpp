#include "SoftBodyRuntime.h"
#include "SoftBodyCook.h"

#include <cfloat>
#include <cmath>
#include <unordered_map>
#include <vector>

#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
#include <Jolt/Jolt.h>
#include <Jolt/Core/TempAllocator.h>
#include <Jolt/Physics/PhysicsSystem.h>
#include <Jolt/Physics/Body/BodyLock.h>
#include <Jolt/Physics/SoftBody/SoftBodyCreationSettings.h>
#include <Jolt/Physics/SoftBody/SoftBodyMotionProperties.h>
#include <Jolt/Physics/SoftBody/SoftBodySharedSettings.h>
#endif

namespace prism::simulation {

soft_caps soft_capabilities()
{
    soft_caps caps{};
#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY
    caps.flags = 1u;
    caps.backend = 1u; // jolt_cpu_xpbd
    caps.modes = 1u | 2u | 4u | 8u | 16u; // cloth|pressure|tet|skinned|rope (SB7)
    caps.contact_support = 1u;
    caps.abi_version = 0;
    caps.format_version = 0;
    caps.max_instances = 64;
    caps.max_vertices = 65536;
    caps.max_constraints = 1u << 20;
#else
    caps.flags = 0u;
#endif
    return caps;
}

#if defined(PRIMAL_ENABLE_SOFT_BODY) && PRIMAL_ENABLE_SOFT_BODY

namespace {

struct soft_instance {
    JPH::BodyID     body{};
    JPH::RefConst<JPH::SoftBodySharedSettings> settings;
    soft_cloth_create_desc create_desc{};
    soft_cooked_cloth cooked{};
    u64             reset_epoch{ 1 };
    u64             completed_step{ 0 };
    u32             vertex_count{ 0 };
    u32             triangle_count{ 0 };
    math::v3        wind_mps{ 0.f, 0.f, 0.f };
    std::vector<f32> rest_mass;
    // SB5 V02 tet cells (4 indices + rest six-volume per cell).
    u32              tet_count{ 0 };
    std::vector<u32> tet_indices;     // 4 * tet_count
    std::vector<f32> tet_rest_six_vol; // tet_count
    // SB6 C01 skinned cloth.
    bool             skinned{ false };
    u32              joint_count{ 0 };
    // SB7 X01 rope: centerline vertex indices (one rail).
    bool             is_rope{ false };
    std::vector<u32> rope_centerline;
};

struct soft_registry {
    JPH::PhysicsSystem* system{ nullptr };
    std::unordered_map<u64, soft_instance> instances;
    u64 next_id{ 1 };
};

soft_registry& reg()
{
    static soft_registry r;
    return r;
}

JPH::Ref<JPH::SoftBodySharedSettings> build_shared(const soft_cooked_cloth& cooked, bool pressure_shell)
{
    auto settings = JPH::Ref(new JPH::SoftBodySharedSettings);
    settings->mVertices.resize(cooked.vertex_count);
    for (u32 i = 0; i < cooked.vertex_count; ++i) {
        JPH::SoftBodySharedSettings::Vertex& v = settings->mVertices[i];
        v.mPosition = JPH::Float3(
            cooked.positions_xyz_m[i * 3 + 0],
            cooked.positions_xyz_m[i * 3 + 1],
            cooked.positions_xyz_m[i * 3 + 2]);
        v.mInvMass = cooked.inv_mass[i];
    }
    for (u32 t = 0; t < cooked.triangle_count; ++t) {
        JPH::SoftBodySharedSettings::Face f;
        f.mVertex[0] = cooked.triangles[t * 3 + 0];
        f.mVertex[1] = cooked.triangles[t * 3 + 1];
        f.mVertex[2] = cooked.triangles[t * 3 + 2];
        settings->AddFace(f);
    }
    if (pressure_shell) {
        // Match Jolt SoftBodyCreator::CreateSphere defaults so nRT can expand the shell.
        JPH::SoftBodySharedSettings::VertexAttributes attrs(1.0e-4f, 1.0e-4f, 1.0e-3f);
        settings->CreateConstraints(&attrs, 1, JPH::SoftBodySharedSettings::EBendType::None);
    } else {
        // Plan §8.2: stretch/shear compliance 0, bend distance compliance 0.001
        JPH::SoftBodySharedSettings::VertexAttributes attrs(
            /*compliance*/ 0.f,
            /*shear*/ 0.f,
            /*bend*/ 0.001f);
        settings->CreateConstraints(&attrs, 1, JPH::SoftBodySharedSettings::EBendType::Distance);
    }
    settings->Optimize();
    return settings;
}

void apply_wind(soft_instance& inst, f32 fixed_dt)
{
    if (!reg().system) return;
    const math::v3 wind = inst.wind_mps;
    const f32 wind_len2 = wind.x * wind.x + wind.y * wind.y + wind.z * wind.z;
    if (wind_len2 <= 0.f) return;

    JPH::BodyLockWrite lock(reg().system->GetBodyLockInterface(), inst.body);
    if (!lock.Succeeded()) return;
    JPH::Body& body = lock.GetBody();
    auto* mp = static_cast<JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    if (!mp) return;

    auto& verts = mp->GetVertices();
    const JPH::SoftBodySharedSettings* settings = mp->GetSettings();
    if (!settings) return;

    constexpr f32 rho = 1.2f;
    constexpr f32 Cd = 1.f;
    const JPH::RMat44 com = body.GetCenterOfMassTransform();

    for (const JPH::SoftBodySharedSettings::Face& face : settings->mFaces) {
        const u32 i0 = face.mVertex[0];
        const u32 i1 = face.mVertex[1];
        const u32 i2 = face.mVertex[2];
        if (i0 >= verts.size() || i1 >= verts.size() || i2 >= verts.size()) continue;

        const JPH::RVec3 p0 = com * JPH::RVec3(verts[i0].mPosition);
        const JPH::RVec3 p1 = com * JPH::RVec3(verts[i1].mPosition);
        const JPH::RVec3 p2 = com * JPH::RVec3(verts[i2].mPosition);
        const JPH::Vec3 e1 = JPH::Vec3(p1 - p0);
        const JPH::Vec3 e2 = JPH::Vec3(p2 - p0);
        JPH::Vec3 n = e1.Cross(e2);
        const f32 twice_area = n.Length();
        if (twice_area <= 1e-8f) continue;
        n /= twice_area;
        const f32 area = 0.5f * twice_area;

        const JPH::Vec3 v0 = verts[i0].mVelocity;
        const JPH::Vec3 v1 = verts[i1].mVelocity;
        const JPH::Vec3 v2 = verts[i2].mVelocity;
        const JPH::Vec3 v_avg = (v0 + v1 + v2) * (1.f / 3.f);
        const JPH::Vec3 u = JPH::Vec3(wind.x, wind.y, wind.z) - v_avg;
        const f32 un = u.Dot(n);
        const JPH::Vec3 F = n * (0.5f * rho * Cd * area * un * std::fabs(un));
        const JPH::Vec3 F_third = F * (1.f / 3.f);
        const JPH::Vec3 F_local = com.GetRotation().Multiply3x3Transposed(F_third);

        auto add_impulse = [&](u32 idx) {
            if (verts[idx].mInvMass <= 0.f) return;
            const f32 m = 1.f / verts[idx].mInvMass;
            verts[idx].mVelocity += F_local * (fixed_dt / m);
        };
        add_impulse(i0);
        add_impulse(i1);
        add_impulse(i2);
    }
}

} // namespace

namespace soft_internal {

void on_world_init(JPH::PhysicsSystem* system)
{
    reg() = soft_registry{};
    reg().system = system;
}

void on_world_shutdown()
{
    if (reg().system) {
        auto& bi = reg().system->GetBodyInterface();
        for (auto& kv : reg().instances) {
            if (!kv.second.body.IsInvalid()) {
                bi.RemoveBody(kv.second.body);
                bi.DestroyBody(kv.second.body);
            }
        }
    }
    reg() = soft_registry{};
}

void on_fixed_step_begin(f32 fixed_dt)
{
    for (auto& kv : reg().instances) {
        apply_wind(kv.second, fixed_dt);
    }
}

void on_fixed_step_end()
{
    for (auto& kv : reg().instances) {
        ++kv.second.completed_step;
    }
}

} // namespace soft_internal

soft_result soft_create_cloth(const soft_cloth_create_desc& desc, soft_id& out)
{
    out = {};
    if (!reg().system) return soft_result::unavailable;
    if (!desc.cooked || desc.cooked->vertex_count == 0) return soft_result::invalid_argument;
    if (desc.iterations == 0) return soft_result::invalid_argument;
    if (!(desc.pressure_nrt >= 0.f) || !std::isfinite(desc.pressure_nrt)) {
        return soft_result::invalid_argument;
    }

    const soft_caps caps = soft_capabilities();
    if (reg().instances.size() >= caps.max_instances) return soft_result::quota_exceeded;
    if (desc.cooked->vertex_count > caps.max_vertices) return soft_result::quota_exceeded;

    // Pressure shells must be closed manifolds with positive volume before create.
    if (desc.pressure_nrt > 0.f) {
        f32 vol = 0.f;
        soft_cook_issue issue{};
        const soft_cook_error rc = soft_validate_closed_shell(
            desc.cooked->positions_xyz_m.data(), desc.cooked->vertex_count,
            desc.cooked->triangles.data(), desc.cooked->triangle_count,
            &vol, &issue);
        if (rc != soft_cook_error::ok) return soft_result::bad_asset;
    }

    JPH::RefConst<JPH::SoftBodySharedSettings> shared =
        build_shared(*desc.cooked, desc.pressure_nrt > 0.f);
    JPH::Quat rot(
        desc.rotation_xyzw[0], desc.rotation_xyzw[1],
        desc.rotation_xyzw[2], desc.rotation_xyzw[3]);
    if (!rot.IsNormalized()) {
        rot = rot.Normalized();
    }
    JPH::SoftBodyCreationSettings create(
        shared,
        JPH::RVec3(desc.position_m.x, desc.position_m.y, desc.position_m.z),
        rot,
        layers::kSoftBody);
    create.mNumIterations = desc.iterations;
    create.mLinearDamping = desc.damping_per_s;
    create.mFriction = desc.friction;
    create.mVertexRadius = desc.vertex_radius_m;
    create.mGravityFactor = desc.gravity_factor;
    create.mUpdatePosition = desc.update_com_position;
    create.mAllowSleeping = false; // deterministic baselines
    create.mMakeRotationIdentity = true;
    create.mPressure = desc.pressure_nrt;

    const JPH::BodyID bid = reg().system->GetBodyInterface().CreateAndAddSoftBody(
        create, JPH::EActivation::Activate);
    if (bid.IsInvalid()) return soft_result::solver_error;

    soft_instance inst{};
    inst.body = bid;
    inst.settings = shared;
    inst.create_desc = desc;
    inst.create_desc.cooked = nullptr; // owned copy below
    inst.cooked = *desc.cooked;
    inst.vertex_count = desc.cooked->vertex_count;
    inst.triangle_count = desc.cooked->triangle_count;
    inst.rest_mass = desc.cooked->mass_kg;
    const u64 id = reg().next_id++;
    reg().system->GetBodyInterface().SetUserData(bid, id);
    reg().instances.emplace(id, std::move(inst));
    out.value = id;
    return soft_result::ok;
}

soft_result soft_remove(soft_id id)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (reg().system && !it->second.body.IsInvalid()) {
        auto& bi = reg().system->GetBodyInterface();
        bi.RemoveBody(it->second.body);
        bi.DestroyBody(it->second.body);
    }
    reg().instances.erase(it);
    return soft_result::ok;
}

soft_result soft_reset(soft_id id, const soft_pose* world_pose_or_null)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (!reg().system) return soft_result::unavailable;

    soft_cloth_create_desc desc = it->second.create_desc;
    desc.cooked = &it->second.cooked;
    if (world_pose_or_null) {
        desc.position_m = world_pose_or_null->position_m;
        for (int i = 0; i < 4; ++i) desc.rotation_xyzw[i] = world_pose_or_null->rotation_xyzw[i];
    }
    const u64 epoch = it->second.reset_epoch + 1;
    const math::v3 wind = it->second.wind_mps;

    // Destroy body but keep slot identity by re-inserting under same id.
    soft_cooked_cloth cooked = it->second.cooked;
    soft_cloth_create_desc saved = it->second.create_desc;
    {
        auto& bi = reg().system->GetBodyInterface();
        bi.RemoveBody(it->second.body);
        bi.DestroyBody(it->second.body);
    }
    reg().instances.erase(it);

    desc.cooked = &cooked;
    soft_id created{};
    const soft_result rc = soft_create_cloth(desc, created);
    if (rc != soft_result::ok) return rc;

    // soft_create_cloth allocated a new id; move into the caller's id slot.
    auto created_it = reg().instances.find(created.value);
    if (created_it == reg().instances.end()) return soft_result::solver_error;
    soft_instance moved = std::move(created_it->second);
    reg().instances.erase(created_it);
    moved.reset_epoch = epoch;
    moved.completed_step = 0;
    moved.wind_mps = wind;
    moved.create_desc = saved;
    moved.create_desc.cooked = nullptr;
    moved.cooked = std::move(cooked);
    reg().system->GetBodyInterface().SetUserData(moved.body, id.value);
    reg().instances.emplace(id.value, std::move(moved));
    return soft_result::ok;
}

soft_result soft_set_wind_world_mps(soft_id id, const math::v3& wind_mps)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    it->second.wind_mps = wind_mps;
    return soft_result::ok;
}

soft_result soft_get_state(soft_id id, soft_state& out)
{
    out = {};
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (!reg().system) return soft_result::unavailable;

    JPH::BodyLockRead lock(reg().system->GetBodyLockInterface(), it->second.body);
    if (!lock.Succeeded()) return soft_result::busy;
    const JPH::Body& body = lock.GetBody();
    const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    if (!mp) return soft_result::solver_error;

    out.reset_epoch = it->second.reset_epoch;
    out.completed_step = it->second.completed_step;
    out.vertex_count = it->second.vertex_count;
    out.triangle_count = it->second.triangle_count;
    out.flags = body.IsActive() ? 0u : 1u;

    const JPH::RMat44 com = body.GetCenterOfMassTransform();
    math::v3 bmin{ 1e30f, 1e30f, 1e30f };
    math::v3 bmax{ -1e30f, -1e30f, -1e30f };
    for (const auto& v : mp->GetVertices()) {
        const JPH::RVec3 p = com * JPH::RVec3(v.mPosition);
        bmin.x = std::min(bmin.x, f32(p.GetX()));
        bmin.y = std::min(bmin.y, f32(p.GetY()));
        bmin.z = std::min(bmin.z, f32(p.GetZ()));
        bmax.x = std::max(bmax.x, f32(p.GetX()));
        bmax.y = std::max(bmax.y, f32(p.GetY()));
        bmax.z = std::max(bmax.z, f32(p.GetZ()));
    }
    out.aabb_min_m = bmin;
    out.aabb_max_m = bmax;
    return soft_result::ok;
}

soft_result soft_copy_positions(soft_id id, f32* xyz_world_m, u32 capacity_vertices,
                                u32* required_vertices)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (required_vertices) *required_vertices = it->second.vertex_count;
    if (!xyz_world_m || capacity_vertices == 0) {
        return soft_result::ok;
    }
    if (capacity_vertices < it->second.vertex_count) return soft_result::buffer_too_small;
    if (!reg().system) return soft_result::unavailable;

    JPH::BodyLockRead lock(reg().system->GetBodyLockInterface(), it->second.body);
    if (!lock.Succeeded()) return soft_result::busy;
    const JPH::Body& body = lock.GetBody();
    const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    if (!mp) return soft_result::solver_error;

    const JPH::RMat44 com = body.GetCenterOfMassTransform();
    const auto& verts = mp->GetVertices();
    for (u32 i = 0; i < it->second.vertex_count; ++i) {
        const JPH::RVec3 p = com * JPH::RVec3(verts[i].mPosition);
        xyz_world_m[i * 3 + 0] = f32(p.GetX());
        xyz_world_m[i * 3 + 1] = f32(p.GetY());
        xyz_world_m[i * 3 + 2] = f32(p.GetZ());
    }
    return soft_result::ok;
}

soft_result soft_get_pressure_volume(soft_id id, f32* out_nrt, f32* out_volume_m3)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (!reg().system) return soft_result::unavailable;

    JPH::BodyLockRead lock(reg().system->GetBodyLockInterface(), it->second.body);
    if (!lock.Succeeded()) return soft_result::busy;
    const JPH::Body& body = lock.GetBody();
    const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    if (!mp) return soft_result::solver_error;

    if (out_nrt) *out_nrt = it->second.create_desc.pressure_nrt;
    if (out_volume_m3) *out_volume_m3 = mp->GetVolume();
    return soft_result::ok;
}

soft_result soft_create_tet_cube(const soft_tet_cube_desc& desc, soft_id& out)
{
    out = {};
    if (!reg().system) return soft_result::unavailable;
    if (desc.grid_size < 2 || !(desc.spacing_m > 0.f) || desc.iterations == 0) {
        return soft_result::invalid_argument;
    }

    const soft_caps caps = soft_capabilities();
    if (reg().instances.size() >= caps.max_instances) return soft_result::quota_exceeded;
    const u32 vc = desc.grid_size * desc.grid_size * desc.grid_size;
    if (vc > caps.max_vertices) return soft_result::quota_exceeded;

    JPH::RefConst<JPH::SoftBodySharedSettings> shared =
        JPH::SoftBodySharedSettings::sCreateCube(desc.grid_size, desc.spacing_m);

    JPH::Quat rot(
        desc.rotation_xyzw[0], desc.rotation_xyzw[1],
        desc.rotation_xyzw[2], desc.rotation_xyzw[3]);
    if (!rot.IsNormalized()) rot = rot.Normalized();

    JPH::SoftBodyCreationSettings create(
        shared,
        JPH::RVec3(desc.position_m.x, desc.position_m.y, desc.position_m.z),
        rot,
        layers::kSoftBody);
    create.mNumIterations = desc.iterations;
    create.mLinearDamping = desc.damping_per_s;
    create.mFriction = desc.friction;
    create.mVertexRadius = desc.vertex_radius_m;
    create.mGravityFactor = desc.gravity_factor;
    create.mUpdatePosition = true;
    create.mAllowSleeping = false;
    create.mMakeRotationIdentity = true;

    const JPH::BodyID bid = reg().system->GetBodyInterface().CreateAndAddSoftBody(
        create, JPH::EActivation::Activate);
    if (bid.IsInvalid()) return soft_result::solver_error;

    soft_instance inst{};
    inst.body = bid;
    inst.settings = shared;
    inst.vertex_count = u32(shared->mVertices.size());
    inst.triangle_count = u32(shared->mFaces.size());
    inst.tet_count = u32(shared->mVolumeConstraints.size());
    inst.tet_indices.resize(size_t(inst.tet_count) * 4u);
    inst.tet_rest_six_vol.resize(inst.tet_count);
    for (u32 t = 0; t < inst.tet_count; ++t) {
        const auto& vol = shared->mVolumeConstraints[t];
        inst.tet_indices[t * 4 + 0] = vol.mVertex[0];
        inst.tet_indices[t * 4 + 1] = vol.mVertex[1];
        inst.tet_indices[t * 4 + 2] = vol.mVertex[2];
        inst.tet_indices[t * 4 + 3] = vol.mVertex[3];
        inst.tet_rest_six_vol[t] = vol.mSixRestVolume;
    }

    const u64 id = reg().next_id++;
    reg().system->GetBodyInterface().SetUserData(bid, id);
    reg().instances.emplace(id, std::move(inst));
    out.value = id;
    return soft_result::ok;
}

soft_result soft_copy_tet_signed_volumes(soft_id id, f32* out_signed_vol_m3, u32 capacity,
                                         u32* required_tets)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (required_tets) *required_tets = it->second.tet_count;
    if (it->second.tet_count == 0) return soft_result::unsupported;
    if (!out_signed_vol_m3 || capacity == 0) return soft_result::ok;
    if (capacity < it->second.tet_count) return soft_result::buffer_too_small;
    if (!reg().system) return soft_result::unavailable;

    JPH::BodyLockRead lock(reg().system->GetBodyLockInterface(), it->second.body);
    if (!lock.Succeeded()) return soft_result::busy;
    const JPH::Body& body = lock.GetBody();
    const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    if (!mp) return soft_result::solver_error;

    const JPH::RMat44 com = body.GetCenterOfMassTransform();
    const auto& verts = mp->GetVertices();
    auto pos = [&](u32 vi) -> math::v3 {
        const JPH::RVec3 p = com * JPH::RVec3(verts[vi].mPosition);
        return math::v3{ f32(p.GetX()), f32(p.GetY()), f32(p.GetZ()) };
    };

    for (u32 t = 0; t < it->second.tet_count; ++t) {
        const u32 ia = it->second.tet_indices[t * 4 + 0];
        const u32 ib = it->second.tet_indices[t * 4 + 1];
        const u32 ic = it->second.tet_indices[t * 4 + 2];
        const u32 idv = it->second.tet_indices[t * 4 + 3];
        const math::v3 a = pos(ia);
        const math::v3 b = pos(ib);
        const math::v3 c = pos(ic);
        const math::v3 d = pos(idv);
        const math::v3 ab{ b.x - a.x, b.y - a.y, b.z - a.z };
        const math::v3 ac{ c.x - a.x, c.y - a.y, c.z - a.z };
        const math::v3 ad{ d.x - a.x, d.y - a.y, d.z - a.z };
        // Independent det(b−a,c−a,d−a)/6
        const f32 six = ab.x * (ac.y * ad.z - ac.z * ad.y)
                      - ab.y * (ac.x * ad.z - ac.z * ad.x)
                      + ab.z * (ac.x * ad.y - ac.y * ad.x);
        out_signed_vol_m3[t] = six / 6.f;
    }
    return soft_result::ok;
}

static JPH::Mat44 load_mat44_col_major(const f32* m)
{
    JPH::Float4 cols[4] = {
        { m[0], m[1], m[2], m[3] },
        { m[4], m[5], m[6], m[7] },
        { m[8], m[9], m[10], m[11] },
        { m[12], m[13], m[14], m[15] },
    };
    return JPH::Mat44::sLoadFloat4x4(cols);
}

soft_result soft_set_joint_matrices_world(soft_id id, f32 const* joint_world_4x4, u32 joint_count,
                                          bool hard_skin_all);

soft_result soft_create_skinned_cloth(const soft_skinned_cloth_desc& desc, soft_id& out)
{
    out = {};
    if (!reg().system) return soft_result::unavailable;
    if (!desc.cooked || desc.cooked->vertex_count == 0) return soft_result::invalid_argument;
    if (desc.joint_count == 0 || !desc.bind_joint_world_4x4) return soft_result::invalid_argument;
    if (desc.iterations == 0) return soft_result::invalid_argument;
    if (!(desc.free_max_distance_m >= 0.f) || !std::isfinite(desc.free_max_distance_m)) {
        return soft_result::invalid_argument;
    }

    const soft_caps caps = soft_capabilities();
    if (reg().instances.size() >= caps.max_instances) return soft_result::quota_exceeded;
    if (desc.cooked->vertex_count > caps.max_vertices) return soft_result::quota_exceeded;

    JPH::Ref<JPH::SoftBodySharedSettings> shared = build_shared(*desc.cooked, false);
    // Softer stretch for cape hem lag (C01).
    for (auto& e : shared->mEdgeConstraints) e.mCompliance = 1.0e-3f;

    // Bind pose → body-local (subtract create translation) for InvBind.
    std::vector<JPH::Mat44> bind_pose(desc.joint_count);
    const JPH::Mat44 offset = JPH::Mat44::sTranslation(JPH::Vec3(
        -desc.position_m.x, -desc.position_m.y, -desc.position_m.z));
    for (u32 j = 0; j < desc.joint_count; ++j) {
        bind_pose[j] = offset * load_mat44_col_major(desc.bind_joint_world_4x4 + j * 16u);
        shared->mInvBindMatrices.push_back(
            JPH::SoftBodySharedSettings::InvBind(j, bind_pose[j].Inversed()));
    }

    for (u32 vi = 0; vi < desc.cooked->vertex_count; ++vi) {
        const JPH::Float3& vp = shared->mVertices[vi].mPosition;
        const f32 inv_mass = shared->mVertices[vi].mInvMass;
        const f32 max_dist = (inv_mass > 0.f) ? desc.free_max_distance_m : 0.f;
        JPH::SoftBodySharedSettings::Skinned skinned(
            vi, max_dist, desc.backstop_distance_m, desc.backstop_radius_m);

        int closest = -1, prev = -1;
        f32 closest_d = FLT_MAX, prev_d = FLT_MAX;
        for (u32 j = 0; j < desc.joint_count; ++j) {
            const JPH::Vec3 jt = bind_pose[j].GetTranslation();
            const f32 dx = vp.x - jt.GetX();
            const f32 dy = vp.y - jt.GetY();
            const f32 dz = vp.z - jt.GetZ();
            const f32 dist = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (dist < closest_d) {
                prev = closest;
                prev_d = closest_d;
                closest = int(j);
                closest_d = dist;
            } else if (dist < prev_d) {
                prev = int(j);
                prev_d = dist;
            }
        }
        if (closest < 0) return soft_result::invalid_argument;
        if (closest_d <= 1e-8f || prev < 0) {
            skinned.mWeights[0] = JPH::SoftBodySharedSettings::SkinWeight(u32(closest), 1.f);
        } else {
            skinned.mWeights[0] = JPH::SoftBodySharedSettings::SkinWeight(u32(closest), 1.f / closest_d);
            skinned.mWeights[1] = JPH::SoftBodySharedSettings::SkinWeight(u32(prev), 1.f / prev_d);
            skinned.NormalizeWeights();
        }
        shared->mSkinnedConstraints.push_back(skinned);
    }

    shared->CalculateSkinnedConstraintNormals();
    shared->Optimize();

    JPH::Quat rot(
        desc.rotation_xyzw[0], desc.rotation_xyzw[1],
        desc.rotation_xyzw[2], desc.rotation_xyzw[3]);
    if (!rot.IsNormalized()) rot = rot.Normalized();

    JPH::SoftBodyCreationSettings create(
        shared,
        JPH::RVec3(desc.position_m.x, desc.position_m.y, desc.position_m.z),
        rot,
        layers::kSoftBody);
    create.mNumIterations = desc.iterations;
    create.mLinearDamping = desc.damping_per_s;
    create.mFriction = desc.friction;
    create.mVertexRadius = desc.vertex_radius_m;
    create.mGravityFactor = desc.gravity_factor;
    create.mUpdatePosition = true;
    create.mAllowSleeping = false;
    create.mMakeRotationIdentity = true;

    const JPH::BodyID bid = reg().system->GetBodyInterface().CreateAndAddSoftBody(
        create, JPH::EActivation::Activate);
    if (bid.IsInvalid()) return soft_result::solver_error;

    soft_instance inst{};
    inst.body = bid;
    inst.settings = shared;
    inst.vertex_count = desc.cooked->vertex_count;
    inst.triangle_count = desc.cooked->triangle_count;
    inst.skinned = true;
    inst.joint_count = desc.joint_count;
    inst.rest_mass = desc.cooked->mass_kg;

    const u64 id = reg().next_id++;
    reg().system->GetBodyInterface().SetUserData(bid, id);
    reg().instances.emplace(id, std::move(inst));
    out.value = id;

    // Initial hard skin to bind pose.
    const soft_result skin_rc =
        soft_set_joint_matrices_world(out, desc.bind_joint_world_4x4, desc.joint_count, true);
    if (skin_rc != soft_result::ok) {
        soft_remove(out);
        out = {};
        return skin_rc;
    }
    return soft_result::ok;
}

soft_result soft_set_joint_matrices_world(soft_id id, f32 const* joint_world_4x4, u32 joint_count,
                                          bool hard_skin_all)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (!it->second.skinned) return soft_result::unsupported;
    if (!joint_world_4x4 || joint_count != it->second.joint_count) return soft_result::invalid_argument;
    if (!reg().system) return soft_result::unavailable;

    JPH::BodyLockWrite lock(reg().system->GetBodyLockInterface(), it->second.body);
    if (!lock.Succeeded()) return soft_result::busy;
    JPH::Body& body = lock.GetBody();
    auto* mp = static_cast<JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    if (!mp) return soft_result::solver_error;

    const JPH::RMat44 com = body.GetCenterOfMassTransform();
    const JPH::Mat44 offset = com.InversedRotationTranslation().ToMat44();
    std::vector<JPH::Mat44> pose(joint_count);
    for (u32 j = 0; j < joint_count; ++j) {
        pose[j] = offset * load_mat44_col_major(joint_world_4x4 + j * 16u);
    }

    mp->SetEnableSkinConstraints(true);
    JPH::TempAllocatorMalloc temp;
    mp->SkinVertices(com, pose.data(), joint_count, hard_skin_all, temp);
    return soft_result::ok;
}

soft_result soft_create_rope(const soft_rope_desc& desc, soft_id& out)
{
    out = {};
    if (!reg().system) return soft_result::unavailable;
    if (desc.segment_count < 2 || !(desc.length_m > 0.f) || !(desc.width_m > 0.f)) {
        return soft_result::invalid_argument;
    }
    if (!(desc.mass_per_m > 0.f) || desc.iterations == 0) return soft_result::invalid_argument;

    const soft_caps caps = soft_capabilities();
    if (reg().instances.size() >= caps.max_instances) return soft_result::quota_exceeded;
    const u32 n_along = desc.segment_count + 1u;
    const u32 n_vert = n_along * 2u;
    if (n_vert > caps.max_vertices) return soft_result::quota_exceeded;

    const math::v3 ab{
        desc.anchor_b_m.x - desc.anchor_a_m.x,
        desc.anchor_b_m.y - desc.anchor_a_m.y,
        desc.anchor_b_m.z - desc.anchor_a_m.z,
    };
    const f32 ab_len = std::sqrt(ab.x * ab.x + ab.y * ab.y + ab.z * ab.z);
    if (!(ab_len > 1e-5f)) return soft_result::invalid_argument;
    const math::v3 dir{ ab.x / ab_len, ab.y / ab_len, ab.z / ab_len };
    // Side axis ≈ cross(dir, up) with fallback.
    math::v3 side{ -dir.z, 0.f, dir.x };
    f32 side_len = std::sqrt(side.x * side.x + side.y * side.y + side.z * side.z);
    if (side_len < 1e-4f) side = math::v3{ 0.f, 0.f, 1.f }, side_len = 1.f;
    side.x /= side_len; side.y /= side_len; side.z /= side_len;
    side.x *= desc.width_m; side.y *= desc.width_m; side.z *= desc.width_m;

    // Initial V-hang so rest edge lengths sum ≈ length_m when length_m > span.
    const f32 half_span = 0.5f * ab_len;
    const f32 half_rope = 0.5f * desc.length_m;
    f32 sag = 0.f;
    if (half_rope > half_span + 1e-4f) {
        sag = std::sqrt(half_rope * half_rope - half_span * half_span);
    }
    const math::v3 mid{
        0.5f * (desc.anchor_a_m.x + desc.anchor_b_m.x),
        0.5f * (desc.anchor_a_m.y + desc.anchor_b_m.y) - sag,
        0.5f * (desc.anchor_a_m.z + desc.anchor_b_m.z),
    };

    soft_cooked_cloth mesh{};
    mesh.vertex_count = n_vert;
    mesh.positions_xyz_m.resize(n_vert * 3u);
    mesh.mass_kg.resize(n_vert);
    mesh.inv_mass.resize(n_vert);
    const f32 mass_v = (desc.mass_per_m * desc.length_m) / f32(n_along);
    for (u32 i = 0; i < n_along; ++i) {
        const f32 t = f32(i) / f32(desc.segment_count);
        math::v3 c{};
        if (t <= 0.5f) {
            const f32 u = t * 2.f;
            c.x = desc.anchor_a_m.x + (mid.x - desc.anchor_a_m.x) * u;
            c.y = desc.anchor_a_m.y + (mid.y - desc.anchor_a_m.y) * u;
            c.z = desc.anchor_a_m.z + (mid.z - desc.anchor_a_m.z) * u;
        } else {
            const f32 u = (t - 0.5f) * 2.f;
            c.x = mid.x + (desc.anchor_b_m.x - mid.x) * u;
            c.y = mid.y + (desc.anchor_b_m.y - mid.y) * u;
            c.z = mid.z + (desc.anchor_b_m.z - mid.z) * u;
        }
        const bool end = (i == 0) || (i + 1 == n_along);
        const bool fix = (i == 0 && desc.fix_anchor_a) || (i + 1 == n_along && desc.fix_anchor_b);
        for (u32 r = 0; r < 2; ++r) {
            const u32 vi = i * 2u + r;
            // Collapse strip width at fixed anchors so endpoints match anchor points.
            const f32 s = fix ? 0.f : ((r == 0) ? -1.f : 1.f);
            mesh.positions_xyz_m[vi * 3 + 0] = c.x + side.x * s;
            mesh.positions_xyz_m[vi * 3 + 1] = c.y + side.y * s;
            mesh.positions_xyz_m[vi * 3 + 2] = c.z + side.z * s;
            if (fix) {
                mesh.mass_kg[vi] = 0.f;
                mesh.inv_mass[vi] = 0.f;
            } else {
                mesh.mass_kg[vi] = mass_v * 0.5f;
                mesh.inv_mass[vi] = 1.f / (mass_v * 0.5f);
            }
            (void)end;
        }
    }
    mesh.rest_mass_kg = desc.mass_per_m * desc.length_m;
    for (u32 i = 0; i < desc.segment_count; ++i) {
        const u32 a0 = i * 2u, a1 = a0 + 1u;
        const u32 b0 = (i + 1u) * 2u, b1 = b0 + 1u;
        mesh.triangles.push_back(a0); mesh.triangles.push_back(b0); mesh.triangles.push_back(a1);
        mesh.triangles.push_back(a1); mesh.triangles.push_back(b0); mesh.triangles.push_back(b1);
    }
    mesh.triangle_count = u32(mesh.triangles.size() / 3);

    JPH::Ref<JPH::SoftBodySharedSettings> shared = build_shared(mesh, false);
    for (auto& e : shared->mEdgeConstraints) e.mCompliance = 0.f; // inextensible lite
    shared->Optimize();

    JPH::SoftBodyCreationSettings create(
        shared,
        JPH::RVec3(0, 0, 0),
        JPH::Quat::sIdentity(),
        layers::kSoftBody);
    create.mNumIterations = desc.iterations;
    create.mLinearDamping = desc.damping_per_s;
    create.mFriction = desc.friction;
    create.mVertexRadius = desc.vertex_radius_m;
    create.mGravityFactor = desc.gravity_factor;
    create.mUpdatePosition = true;
    create.mAllowSleeping = false;
    create.mMakeRotationIdentity = true;

    const JPH::BodyID bid = reg().system->GetBodyInterface().CreateAndAddSoftBody(
        create, JPH::EActivation::Activate);
    if (bid.IsInvalid()) return soft_result::solver_error;

    soft_instance inst{};
    inst.body = bid;
    inst.settings = shared;
    inst.vertex_count = n_vert;
    inst.triangle_count = mesh.triangle_count;
    inst.is_rope = true;
    inst.rope_centerline.resize(n_along);
    for (u32 i = 0; i < n_along; ++i) inst.rope_centerline[i] = i * 2u; // rail 0
    inst.rest_mass = mesh.mass_kg;

    const u64 id = reg().next_id++;
    reg().system->GetBodyInterface().SetUserData(bid, id);
    reg().instances.emplace(id, std::move(inst));
    out.value = id;
    return soft_result::ok;
}

soft_result soft_get_rope_length(soft_id id, f32* out_length_m)
{
    auto it = reg().instances.find(id.value);
    if (it == reg().instances.end()) return soft_result::stale_handle;
    if (!it->second.is_rope || it->second.rope_centerline.size() < 2) return soft_result::unsupported;
    if (!reg().system) return soft_result::unavailable;

    JPH::BodyLockRead lock(reg().system->GetBodyLockInterface(), it->second.body);
    if (!lock.Succeeded()) return soft_result::busy;
    const JPH::Body& body = lock.GetBody();
    const auto* mp = static_cast<const JPH::SoftBodyMotionProperties*>(body.GetMotionProperties());
    if (!mp) return soft_result::solver_error;

    const JPH::RMat44 com = body.GetCenterOfMassTransform();
    const auto& verts = mp->GetVertices();
    f32 len = 0.f;
    JPH::RVec3 prev = com * JPH::RVec3(verts[it->second.rope_centerline[0]].mPosition);
    for (size_t i = 1; i < it->second.rope_centerline.size(); ++i) {
        const JPH::RVec3 cur = com * JPH::RVec3(verts[it->second.rope_centerline[i]].mPosition);
        const JPH::Vec3 d = JPH::Vec3(cur - prev);
        len += d.Length();
        prev = cur;
    }
    if (out_length_m) *out_length_m = len;
    return soft_result::ok;
}

#else // !PRIMAL_ENABLE_SOFT_BODY

namespace soft_internal {
void on_world_init(JPH::PhysicsSystem*) {}
void on_world_shutdown() {}
void on_fixed_step_begin(f32) {}
void on_fixed_step_end() {}
} // namespace soft_internal

soft_result soft_create_cloth(const soft_cloth_create_desc&, soft_id& out)
{
    out = {};
    return soft_result::unavailable;
}
soft_result soft_remove(soft_id) { return soft_result::unavailable; }
soft_result soft_reset(soft_id, const soft_pose*) { return soft_result::unavailable; }
soft_result soft_set_wind_world_mps(soft_id, const math::v3&) { return soft_result::unavailable; }
soft_result soft_get_state(soft_id, soft_state&) { return soft_result::unavailable; }
soft_result soft_get_pressure_volume(soft_id, f32*, f32*) { return soft_result::unavailable; }
soft_result soft_create_tet_cube(const soft_tet_cube_desc&, soft_id& out)
{
    out = {};
    return soft_result::unavailable;
}
soft_result soft_copy_tet_signed_volumes(soft_id, f32*, u32, u32*) { return soft_result::unavailable; }
soft_result soft_copy_positions(soft_id, f32*, u32, u32*) { return soft_result::unavailable; }
soft_result soft_create_skinned_cloth(const soft_skinned_cloth_desc&, soft_id& out)
{
    out = {};
    return soft_result::unavailable;
}
soft_result soft_set_joint_matrices_world(soft_id, f32 const*, u32, bool) { return soft_result::unavailable; }
soft_result soft_create_rope(const soft_rope_desc&, soft_id& out)
{
    out = {};
    return soft_result::unavailable;
}
soft_result soft_get_rope_length(soft_id, f32*) { return soft_result::unavailable; }

#endif

} // namespace prism::simulation
