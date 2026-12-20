#include "DawnPlayWorld.h"
#include "Engine/Graphics/Utilities/GeometryFirstHit.h"
#include "Engine/Graphics/RHI/Core/RHIMath.h"

#include <algorithm>
#include <cmath>

namespace prism::tests::dawn_sponza {
namespace {
namespace sim = prism::simulation;
using prism::math::v3;
using graphics::rhi::math::Dot;
using graphics::rhi::math::Length;
using graphics::ray_geometry::MeshBLAS;

v3 Up(float y) { return {0, y, 0}; }
v3 Forward(float yaw) { return {std::sin(yaw), 0, std::cos(yaw)}; }
v3 Right(float yaw) { return {-std::cos(yaw), 0, std::sin(yaw)}; }
v3 XYZ(const float* p) { return {p[0], p[1], p[2]}; }

float CameraClearance(v3 origin, v3 offset) {
    const float length = Length(offset);
    float distance{};
    if (length > .001f && sim::sphere_cast_static(origin, offset / length, length, .2f, distance))
        return std::max(0.f, distance - .005f) / length;
    return 1;
}
}

DawnPlayWorld::~DawnPlayWorld() {
    if (initialized_) sim::shutdown();
}

void DawnPlayWorld::AddMesh(std::shared_ptr<const MeshBLAS> mesh, std::string_view diffusePath) {
    // Keep the exact floor, masonry and ground-level columns in the cloth
    // contact set. Upper ornament, fixtures, vegetation and props retain all
    // their triangles for character, camera and rigid-body collisions.
    const auto name = diffusePath.substr(diffusePath.find_last_of("/\\") + 1);
    const bool structure = name.empty() || name.starts_with("Sponza_Floor_") ||
                           name.starts_with("Sponza_Bricks_") || name.starts_with("Sponza_Column_a_");
    meshes_.push_back({std::move(mesh), structure ? sim::layers::kStatic : sim::layers::kStaticDetail});
}

bool DawnPlayWorld::CreateScene() {
    // Same world-space triangle stream as PipelineCreatePlayMeshBody. The
    // reference Sponza instances have identity transforms. Soft meshes are
    // registered through soft_create_cloth and never enter the static shape.
    sim::body_desc solid{};
    solid.m = sim::body_desc::mode::static_body;
    solid.layer = sim::layers::kStatic;
    solid.debug_draw_proxy = false;
    float area = 0;
    v3 lo{}, hi{};
    for (const auto& [mesh, layer] : meshes_) {
        if (!mesh || mesh->nodes.empty() || mesh->triangles.empty()) return false;
        if (layer == sim::layers::kStaticDetail) continue;
        const auto& box = mesh->nodes[0];
        const v3 a = XYZ(box.lo), b = XYZ(box.hi);
        // Sponza's courtyard floor is the largest flat mesh at the spawn.
        const float footprint = (b.x - a.x) * (b.z - a.z);
        if (footprint > area && a.x < 0 && b.x > 0 && a.z < 0 && b.z > 0 &&
            b.y - a.y < .001f && a.y > -.75f && b.y < .35f) {
            lo = a;
            hi = b;
            area = footprint;
        }
    }
    if (!area) return false;
    // A single MeshShape per layer keeps the number of Jolt mesh queries
    // per cloth vertex independent of the source's many material submeshes.
    for (const auto layer : {sim::layers::kStaticDetail, sim::layers::kStatic}) {
        size_t corners = 0;
        for (const auto& source : meshes_)
            if (source.layer == layer) corners += source.mesh->triangles.size() * 3;
        if (!corners) continue;
        std::vector<v3> vertices;
        std::vector<u32> indices;
        vertices.reserve(corners);
        indices.reserve(corners);
        for (const auto& source : meshes_) {
            if (source.layer != layer) continue;
            for (const auto& t : source.mesh->triangles) {
                const v3 a = XYZ(t.a);
                const u32 first = u32(vertices.size());
                vertices.push_back(a);
                vertices.push_back(a + XYZ(t.e1));
                vertices.push_back(a + XYZ(t.e2));
                indices.insert(indices.end(), {first, first + 1, first + 2});
            }
        }
        solid.layer = layer;
        if (!sim::body_create_mesh(solid, vertices.data(), u32(vertices.size()),
                                   indices.data(), u32(indices.size()))) return false;
    }

    // As in the editor's default Play project, close the exposed edges with
    // static colliders. They do not modify the render mesh or teleport bodies.
    const v3 center = (lo + hi) * .5f + Up(5);
    const v3 half = (hi - lo) * .5f;
    solid.layer = sim::layers::kStatic;
    for (float sign : {-1.f, 1.f}) {
        solid.position = center + v3{sign * (half.x + .1f), 0, 0};
        solid.half_extents = {.1f, 5.5f, half.z + .2f};
        if (!sim::body_create(solid)) return false;
        solid.position = center + v3{0, 0, sign * (half.z + .1f)};
        solid.half_extents = {half.x + .2f, 5.5f, .1f};
        if (!sim::body_create(solid)) return false;
    }
    return true;
}

bool DawnPlayWorld::Start(u32 seed) {
    if (!initialized_) {
        if (meshes_.empty() || sim::is_initialized()) return false;
        sim::settings settings{};
        settings.fixed_dt = clock_.fixed_dt;
        settings.max_sub_steps = clock_.max_sub_steps;
        if (!sim::initialize(settings)) return false;
        if (!CreateScene()) {
            sim::shutdown();
            return false;
        }
        meshes_.clear();
        initialized_ = true;
    }
    if (character_ && !sim::character_remove(character_)) return false;
    for (auto& id : bodies_) {
        if (id && !sim::body_remove(id)) return false;
        id = 0;
    }
    sim::character_desc player{};
    player.height = kHeight;
    player.radius = kRadius;
    player.walk_speed = 2.4f; // PlayRobotAnimation.WalkSpeed
    player.create_inner_body = true;
    if (sim::character_create_on_floor(player, character_) != sim::character_spawn_result::ready)
        return false;
    state_ = {};
    aimPitch_ = state_.pitch;
    random_ = seed ? seed : 0xba5eba11u;
    clock_.reset();
    jumpPending_ = false;
    sim::set_running(true);
    return ReadPoses();
}

bool DawnPlayWorld::ReadPoses() {
    sim::character_state player{};
    if (!sim::character_get_state(character_, player)) return false;
    state_.feet = player.position;
    state_.grounded = player.grounded;
    state_.speed = player.horizontal_speed;
    for (int i = 0; i < state_.orbCount; ++i) {
        sim::body_transform transform{};
        if (!sim::body_get_transform(bodies_[i], transform)) return false;
        state_.orbs[i].position = transform.position;
        state_.orbs[i].velocity = transform.linear_velocity;
    }
    AimCamera();
    return true;
}

void DawnPlayWorld::AimCamera() {
    auto& s = state_;
    const v3 pivot = s.feet + Up(1.22f);
    const v3 view = Forward(s.yaw) * std::cos(aimPitch_) + Up(std::sin(aimPitch_));
    const v3 arm = Right(s.yaw) * .52f - view * 2.9f;
    const float fraction = CameraClearance(pivot, arm);
    v3 offset = arm * fraction;
    s.pitch = aimPitch_;
    if (fraction < .7f) {
        // Raise the camera above the head when backed into a wall. Preserve
        // the user's aim independently of the temporary change in pitch.
        const v3 lift = Up(3.4f * (.7f - fraction));
        offset += lift * CameraClearance(pivot + offset, lift);
        offset = offset * CameraClearance(pivot, offset);
        s.pitch = std::atan2(-offset.y, -Dot(offset, Forward(s.yaw)));
    }
    s.camera = pivot + offset;
}

bool DawnPlayWorld::Throw() {
    auto& s = state_;
    if (s.orbCount == kMaxOrbs) return true;
    const v3 forward = Forward(s.yaw), side = Right(s.yaw);
    const v3 chest = s.feet + Up(1.28f);
    sim::body_desc ball{};
    ball.s = sim::body_desc::shape::sphere;
    ball.half_extents = {kOrbRadius, kOrbRadius, kOrbRadius};
    ball.mass = .25f;
    ball.friction = .55f;
    ball.restitution = .56f;
    ball.debug_draw_proxy = false;
    // Find a free launch socket outside the character's inner collider.
    // Near a wall the hand may be blocked, so try the other side or overhead.
    for (v3 offset : {forward * .58f + side * .2f, side * .58f, -side * .58f, Up(.72f)}) {
        float hit{};
        const float distance = Length(offset);
        if (sim::sphere_cast_static(chest, offset / distance, distance, kOrbRadius, hit)) continue;
        ball.position = chest + offset;
        const u64 body = sim::body_create(ball);
        if (!body) return false;
        const float angle = std::clamp(aimPitch_ + .45f, -.55f, .95f);
        const v3 velocity = (forward * std::cos(angle) + Up(std::sin(angle))) * 8.f;
        if (!sim::body_set_linear_velocity(body, velocity)) {
            sim::body_remove(body);
            return false;
        }
        s.facing = s.yaw;
        bodies_[s.orbCount] = body;
        auto& orb = s.orbs[s.orbCount++];
        s.mana = 100 - s.orbCount * (100 / kMaxOrbs);
        random_ ^= random_ << 13;
        random_ ^= random_ >> 17;
        random_ ^= random_ << 5;
        const float hue = float(random_ & 0xffffffu) * (6.f / 16777216.f);
        for (int i = 0; i < 3; ++i) {
            const float d = std::abs(hue - 2 * i);
            orb.color[i] = .05f + .95f * std::clamp(2.f - std::min(d, 6.f - d), 0.f, 1.f);
        }
        break;
    }
    return true;
}

bool DawnPlayWorld::Update(float seconds, const Input& input) {
    if (!initialized_ || !character_) return false;
    auto& s = state_;
    s.yaw = std::remainder(s.yaw + input.yawDelta, prism::math::two_pi);
    aimPitch_ = std::clamp(aimPitch_ + input.pitchDelta, -.9f, .4f);
    const v3 intent = Forward(s.yaw) * input.forward + Right(s.yaw) * input.right;
    if (input.forward || input.right) s.facing = std::atan2(intent.x, intent.z);
    if (input.light) s.lamp = (s.lamp + 1) % 3;
    if (input.throwOrb && !Throw()) return false;
    jumpPending_ |= input.jump;
    const u32 steps = clock_.advance(seconds);
    for (u32 i = 0; i < steps; ++i) {
        if (!sim::character_step(character_, clock_.fixed_dt, intent.x, intent.z, jumpPending_))
            return false;
        jumpPending_ = false;
        sim::step(clock_.fixed_dt);
    }
    return ReadPoses();
}
}
