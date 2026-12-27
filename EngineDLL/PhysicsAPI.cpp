// PhysicsAPI.cpp — 物理模拟（Engine/Simulation × Jolt）的 C ABI 门面，M0 第一批导出。
//
// 设计文档：Docs/2026-09-11-physics-simulation-design.md §5
// 纪律：导出只增不改；POD 镜像用 static_assert 锁尺寸（沿 AssetAPI.h 惯例），
//       C# 侧镜像在 PrimalEditor_Avalonia/Native/PhysicsApi.cs（M2 落地）。
// 单位：米、秒、弧度；右手系 Y 向上（与 Transform 一致）。

#include "Common.h"
#include "EngineAPIInternal.h"
#include "NeuralObservation.h"
#include "CommonHeaders.h"
#include "Simulation/SimulationAPI.h"
#include "Simulation/SoftBodyAbiV1.h"
#include "Simulation/SoftBodyCook.h"
#include "Navigation/NavigationRuntime.h"
#include "Gameplay/GameplayRuntime.h"
#include "ParticleFX/core/PfxSystem.h"
#include "ParticleFX/interop/PhysicsQuery.h"
#include "ParticleFX/interop/PhysicsBindings.h"
#include "ParticleFX/host/BudgetManager.h"
#include "Components/Collider.h"
#include "Components/RigidBody.h"
#include "Components/SoftBody.h"
#include "Components/Entity.h"
#include "Components/Transform.h"
#include "Components/AnimationPlayer.h"
#include <algorithm>
#include <cmath>
#include "Components/Script.h"
#include "EngineAPI/GameEntity.h"
#include "EngineAPI/GameEntity_impl.h"
#include "Id.h"

#include <unordered_map>

namespace simulation = prism::simulation;
namespace pfx = prism::pfx;
namespace math = prism::math;
namespace id = prism::id;
namespace game_entity = prism::game_entity;
namespace collider = prism::collider;
namespace rigidbody = prism::rigidbody;
namespace softbody = prism::softbody;

// ---------------------------------------------------------------------------
// POD ABI 镜像（只许用 C 标量数组，不用 math::v3 —— 后者按 SIMD 对齐）
// ---------------------------------------------------------------------------

namespace {

struct PhysicsSettingsPod
{
    f32 gravity[3];
    u32 max_bodies;
    u32 max_worker_threads;   // 0 = 单线程确定性
    f32 fixed_dt;
    u32 max_sub_steps;
};
static_assert(sizeof(PhysicsSettingsPod) == 28,
              "PhysicsSettingsPod ABI must match PrimalEditor_Avalonia mirror (PhysicsApi.cs)");

struct PhysicsBodyDescPod
{
    u32 shape;                // 0=box 1=sphere (simulation::body_desc::shape)
    u32 mode;                 // 0=static 1=dynamic 2=kinematic (simulation::body_desc::mode)
    f32 half_extents[3];      // box 半尺寸 / sphere x=半径
    f32 position[3];
    f32 orientation_euler[3]; // 弧度 XYZ
    f32 mass;
    f32 restitution;
    f32 friction;
    u32 layer;                // simulation::layers 常量
    u32 debug_draw_proxy;     // 0/1
};
static_assert(sizeof(PhysicsBodyDescPod) == 64,
              "PhysicsBodyDescPod ABI must match PrimalEditor_Avalonia mirror (PhysicsApi.cs)");

struct PhysicsBodyTransformPod
{
    f32 position[3];
    f32 orientation_euler[3];
    f32 linear_velocity[3];
    u32 sleeping;             // 0/1
};
static_assert(sizeof(PhysicsBodyTransformPod) == 40,
              "PhysicsBodyTransformPod ABI must match PrimalEditor_Avalonia mirror (PhysicsApi.cs)");

simulation::settings to_settings(const PhysicsSettingsPod* p)
{
    simulation::settings s{};
    s.gravity = math::v3{ p->gravity[0], p->gravity[1], p->gravity[2] };
    s.max_bodies = p->max_bodies;
    s.max_worker_threads = p->max_worker_threads;
    s.fixed_dt = p->fixed_dt;
    s.max_sub_steps = p->max_sub_steps;
    return s;
}

simulation::body_desc to_body_desc(const PhysicsBodyDescPod* p)
{
    simulation::body_desc d{};
    d.s = static_cast<simulation::body_desc::shape>(p->shape);
    d.m = static_cast<simulation::body_desc::mode>(p->mode);
    d.half_extents = math::v3{ p->half_extents[0], p->half_extents[1], p->half_extents[2] };
    d.position = math::v3{ p->position[0], p->position[1], p->position[2] };
    d.orientation_euler = math::v3{ p->orientation_euler[0], p->orientation_euler[1], p->orientation_euler[2] };
    d.mass = p->mass;
    d.restitution = p->restitution;
    d.friction = p->friction;
    d.layer = p->layer;
    d.debug_draw_proxy = p->debug_draw_proxy != 0;
    return d;
}

// --- 组件物化（Collider/RigidBody → 物理 body）--------------------------------
// owner 绑定后由 simulation::step 自动回写 ECS transform。实体 id → body id 映射
// 由本层持有，RemoveGameEntity 在释放实体槽位前先注销物理组件。
// 键 = id::index(entity_id)（槽位索引，无代数位）——MaterializeAll（遍历索引）
// 与 C# 查询（完整 id）两条路径必须一致
std::unordered_map<id::id_type, u64> g_materialized_bodies;
std::unordered_map<id::id_type, u64> g_entity_characters;

game_entity::entity entity_from_raw(id::id_type id)
{
    return game_entity::entity{ game_entity::entity_id{ id } };
}

bool entity_has_component_raw(id::id_type entity, u8 bit)
{
    return game_entity::has_component_bit(game_entity::entity_id{ entity }, bit);
}

math::v3 body_euler(game_entity::entity e)
{
    const auto q = e.rotation();
    return {std::atan2(2.f*(q.w*q.x+q.y*q.z),1.f-2.f*(q.x*q.x+q.y*q.y)),
            std::asin(std::clamp(2.f*(q.w*q.y-q.z*q.x),-1.f,1.f)),
            std::atan2(2.f*(q.w*q.z+q.x*q.y),1.f-2.f*(q.y*q.y+q.z*q.z))};
}

u64 materialize_body(id::id_type entity_id, game_entity::entity entity,
                     u32 shape, u32 mode, const math::v3& half,
                     f32 mass, f32 restitution, f32 friction,
                     u32 layer, const math::v3& velocity)
{
    simulation::body_desc d{};
    d.s = static_cast<simulation::body_desc::shape>(shape);
    d.m = static_cast<simulation::body_desc::mode>(mode);
    d.half_extents = half;
    d.is_sensor = collider::is_trigger(collider::component{collider::collider_component_id{entity_id}});
    // 初始位姿取实体当前 transform（M2 简化：offset 不参与，M3 补）
    if (entity.is_valid()) {
        d.owner = entity;
        d.position = entity.position();
        if (d.m == simulation::body_desc::mode::kinematic || prism::transform::participates_in_hierarchy(entity.transform()))
            d.orientation_euler = body_euler(entity);
    }
    d.mass = mass;
    d.restitution = restitution;
    d.friction = friction;
    d.layer = layer;
    const u64 body_id = simulation::body_create(d);
    if (body_id != 0) {
        g_materialized_bodies[id::index(entity_id)] = body_id;
        if (velocity.x != 0.f || velocity.y != 0.f || velocity.z != 0.f) {
            simulation::body_set_linear_velocity(body_id, velocity);
        }
    }
    return body_id;
}

void dematerialize_body(id::id_type entity_id)
{
    auto it = g_materialized_bodies.find(id::index(entity_id));
    if (it == g_materialized_bodies.end()) return;
    simulation::body_remove(it->second);
    g_materialized_bodies.erase(it);
}

struct soft_asset_table
{
    std::unordered_map<u64, simulation::soft_cooked_cloth> assets;
    u64 next{ 1 };
};

soft_asset_table& soft_assets()
{
    static soft_asset_table t;
    return t;
}

} // anonymous namespace

void prism::engine_dll::SyncKinematicPose(u32 entityId)
{
    const auto it = g_materialized_bodies.find(id::index(entityId));
    if (it == g_materialized_bodies.end()) return;
    const rigidbody::component rb{rigidbody::rigidbody_component_id{entityId}};
    if (rigidbody::mode(rb) != static_cast<u32>(simulation::body_desc::mode::kinematic)) return;
    // Hierarchy and velocity-driven bodies already have their own step integration.
    const auto entity = entity_from_raw(entityId);
    const auto v = rigidbody::linear_velocity(rb);
    if (v.x || v.y || v.z || transform::participates_in_hierarchy(entity.transform())) return;
    simulation::body_set_transform(it->second, entity.position(), body_euler(entity));
}

extern "C" {

// --- 生命周期 -----------------------------------------------------------

EDITOR_INTERFACE u32 PhysicsInitialize(const PhysicsSettingsPod* in_settings)
{
    if (!in_settings) return 0;
    // PFX 碰撞模块（PhysicsCollision）经 physics_query 门面查世界；适配器只装一次。
    pfx::interop::install_simulation_adapter();
    // P2.5:刚体化粒子全局预算与 budget_config 单一口径
    pfx::interop::physics_bindings::get().set_global_body_budget(
        pfx::host::budget_config{}.max_live_rigid_bodies);
    return simulation::initialize(to_settings(in_settings)) ? 1u : 0u;
}

EDITOR_INTERFACE void PhysicsShutdown(void)
{
    pfx::interop::physics_bindings::get().clear();   // 刚体化粒子的绑定连带处置
    simulation::shutdown();
    g_entity_characters.clear();
    g_materialized_bodies.clear();
}

EDITOR_INTERFACE u32 PhysicsSetRunning(u32 running)
{
    if (!simulation::is_initialized()) return 0;
    simulation::set_running(running != 0);
    return 1;
}

static bool emitter_owner_position(u32 owner, math::v3& position)
{
    const game_entity::entity_id id{owner};
    if (!game_entity::entity_exists(id) || !game_entity::has_component_bit(id,
            static_cast<u8>(prism::component_bit::Transform))) return false;
    position = game_entity::entity{id}.position();
    return true;
}

// UINT32_MAX detaches while retaining the last world-space emission point.
EDITOR_INTERFACE u32 PfxBindEmitterEntity(u32 emitter_id, u32 owner)
{
    auto* emitter = pfx::emitter_get(emitter_id);
    if (!emitter) return 0;
    if (owner != ~0u) {
        math::v3 position{};
        if (!emitter_owner_position(owner, position)) return 0;
        emitter->set_position(position);
    }
    emitter->set_position_owner(owner);
    return 1;
}

// 宿主每帧在渲染前调用（PrimalPlayer / 编辑器视口 / 测试）。
// 帧内顺序契约（scripting S1 冻结 + navigation S1 扩展 + gameplay S1 冻结项）：
// script → gameplay → nav → physics → pfx → bindings——脚本先产出意图
//（entity.set_position/rotation 写变换、nav.move_to 建任务、事件发射并 drain），
// gameplay 解释器随后按契约求值（触发器/自动转移在本 tick 发射的事件下帧
// drain 被脚本消费——一帧确定性延迟是契约）；导航推进并把步进结果回写实体
// transform，物理步进与粒子消费其后；到期回收产生的 death 事件下帧被消费者
// 拉取。nav/gameplay 段无实例时零成本；navagent 实体不应再挂 dynamic
// rigidbody（两个驱动源写同一 transform，编辑器侧约束）。
// gameplay 段的插入位置是 gameplay-rules.md S1 冻结项（script frame_tick 之后、
// 物理步进之前），它直接决定确定性回放语义——勿动。
// script 段有 is_initialized 守卫：编辑器进程无脚本组件时从不调
// ScriptEnsureSystems，而 frame_tick 入口的 check_main_thread 断言
// g_initialized——无守卫时编辑器视口首帧即 SIGABRT（2026-10-12 实测）。
EDITOR_INTERFACE void PipelineTick(f32 dt_seconds)
{
    if (prism::script::is_initialized())
        prism::script::frame_tick(dt_seconds);
    prism::gameplay::runtime::tick(dt_seconds);
    prism::navigation::runtime::tick(dt_seconds);
    // character-animation S1：动画播放器推进固定逻辑步（相位累计；求值在
    // 消费端按需做——蒙皮矩阵写 GPU 或 headless trace）。编辑器预览 / Player
    // / --headless 共用这一个入口，跨帧率同逻辑步可复现。
    prism::animation_player::tick(dt_seconds);
    // character-animation S2：有刚体绑定的播放器做 FK→IK 求值并把关节世界
    // TRS 写回绑定实体（InheritParentTransform 链；物理 step 之前——运动学
    // 刚体读到解算后位姿，与 S1 门厅父子回写同构）。
    prism::animation_player::evaluate_all_writebacks();
    simulation::step(dt_seconds);
    pfx::tick(dt_seconds, emitter_owner_position);
    // P2:逐粒子刚体绑定——drain 事件一次、路由、物理 transform 回写
    pfx::interop::physics_bindings_tick();
}

EDITOR_INTERFACE void PhysicsStepOnce(void)
{
    simulation::step_once();
}

// --- body 管理 -----------------------------------------------------------

EDITOR_INTERFACE u64 PhysicsBodyCreate(const PhysicsBodyDescPod* in_desc)
{
    if (!in_desc) return 0;
    return simulation::body_create(to_body_desc(in_desc));
}

// --- 基础角色移动（physics S2 收尾，2026-10-16）：实体绑定 + Lua 接线 --------
// characterParams 8 浮数：[posX, posY, posZ, radius, height, walkSpeed, mass, pad]。
// 创建时把 owner 实体绑进 body（step 自动回写 transform——同 collider/rigid
// body 路径）；实体→角色映射由本层持有（Lua 的 character 表按当前实体解析）。

namespace {
simulation::character_desc to_character_desc(id::id_type entity_id, const f32* p)
{
    simulation::character_desc d{};
    d.position = math::v3{ p[0], p[1], p[2] };
    d.radius = p[3];
    d.height = p[4];
    d.walk_speed = p[5];
    d.mass = p[6];
    d.owner = game_entity::entity{ game_entity::entity_id{ entity_id } };
    return d;
}
} // anonymous namespace

EDITOR_INTERFACE u64 PhysicsCharacterCreateEntity(id::id_type entity_id, const f32* characterParams)
{
    if (!characterParams || !prism::id::is_valid(entity_id)) return 0;
    if (!simulation::is_initialized()) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid()) return 0;
    if (g_entity_characters.count(id::index(entity_id))) return 0;   // 已有角色（重复拒绝）

    auto d = to_character_desc(entity_id, characterParams);
    const u64 cid = simulation::character_create(d);
    if (cid == 0) return 0;
    g_entity_characters[id::index(entity_id)] = cid;
    return cid;
}

EDITOR_INTERFACE u32 PhysicsCharacterMoveEntity(id::id_type entity_id, f32 dir_x, f32 dir_z)
{
    const auto it = g_entity_characters.find(id::index(entity_id));
    if (it == g_entity_characters.end()) return 0;
    return simulation::character_move_intent(it->second, dir_x, dir_z) ? 1u : 0u;
}

// Same metre-based parameter array as PhysicsCharacterCreateEntity, with XYZ
// interpreted as a spawn foot position. Returns unavailable/ready/no floor/blocked (0..3).
EDITOR_INTERFACE u32 PhysicsCharacterSpawnEntity(id::id_type entity_id, const f32* characterParams)
{
    if (!characterParams || !prism::id::is_valid(entity_id) ||
        !game_entity::entity{ game_entity::entity_id{ entity_id } }.is_valid() ||
        g_entity_characters.count(id::index(entity_id))) return 0;
    u64 cid{};
    const auto result = simulation::character_create_on_floor(to_character_desc(entity_id, characterParams), cid);
    if (cid) g_entity_characters[id::index(entity_id)] = cid;
    return static_cast<u32>(result);
}

EDITOR_INTERFACE u32 PhysicsCharacterStepEntity(id::id_type entity_id, f32 seconds, f32 dir_x, f32 dir_z, u32 jump)
{
    const auto it = g_entity_characters.find(id::index(entity_id));
    return it != g_entity_characters.end() && simulation::character_step(it->second, seconds, dir_x, dir_z, jump != 0);
}

// One swept step with a horizontal speed override (m/s). The spawn speed and
// vertical integration are unchanged when the next step returns to walking.
EDITOR_INTERFACE u32 PhysicsCharacterStepEntityAtSpeed(id::id_type entity_id, f32 seconds,
    f32 dir_x, f32 dir_z, u32 jump, f32 speed)
{
    const auto it = g_entity_characters.find(id::index(entity_id));
    return it != g_entity_characters.end() && speed > 0.f &&
        simulation::character_step(it->second, seconds, dir_x, dir_z, jump != 0, speed);
}

// outState 8 浮数：[posX, posY, posZ, grounded(0/1), hSpeed, stuck(0/1), intentX, intentZ]
EDITOR_INTERFACE u32 PhysicsCharacterGetEntityState(id::id_type entity_id, f32* outState)
{
    if (!outState) return 0;
    const auto it = g_entity_characters.find(id::index(entity_id));
    if (it == g_entity_characters.end()) return 0;
    simulation::character_state st{};
    if (!simulation::character_get_state(it->second, st)) return 0;
    outState[0] = st.position.x; outState[1] = st.position.y; outState[2] = st.position.z;
    outState[3] = st.grounded ? 1.f : 0.f;
    outState[4] = st.horizontal_speed;
    outState[5] = st.stuck ? 1.f : 0.f;
    outState[6] = st.intent.x; outState[7] = st.intent.z;
    return 1u;
}

EDITOR_INTERFACE void PhysicsCharacterRemoveEntity(id::id_type entity_id)
{
    const auto it = g_entity_characters.find(id::index(entity_id));
    if (it == g_entity_characters.end()) return;
    simulation::character_remove(it->second);
    g_entity_characters.erase(it);
}

// --- 关节（physics S2，2026-10-15）：实体对铰链 ----------------------------
// jointParams 11 浮数：[anchor_xyz, axis_xyz, limitMin_deg, limitMax_deg,
// motor(0/1 用非零浮), motorSpeed_deg_s, motorTorque, pad0, pad1]——字段序即
// ABI 契约（Player/编辑器两端镜像同布局）。
// 返回引擎关节 id（1 起；0=失败——未初始化/实体无 body/轴退化/世界固定端）。
EDITOR_INTERFACE u64 PhysicsJointCreateEntities(u32 entity_a, u32 entity_b, const f32* jointParams)
{
    if (!jointParams || !simulation::is_initialized()) return 0;
    const auto find_a = g_materialized_bodies.find(id::index(entity_a));
    const auto find_b = g_materialized_bodies.find(id::index(entity_b));
    if (find_a == g_materialized_bodies.end() || find_b == g_materialized_bodies.end()) return 0;

    simulation::joint_desc d{};
    d.body_a = find_a->second;
    d.body_b = find_b->second;
    d.world_anchor = math::v3{ jointParams[0], jointParams[1], jointParams[2] };
    d.axis = math::v3{ jointParams[3], jointParams[4], jointParams[5] };
    d.limit_min_deg = jointParams[6];
    d.limit_max_deg = jointParams[7];
    d.motor = jointParams[8] != 0.f;
    d.motor_speed_deg_sec = jointParams[9];
    d.motor_torque = jointParams[10];
    return simulation::joint_create(d);
}

EDITOR_INTERFACE u32 PhysicsJointRemove(u64 joint_id)
{
    return simulation::joint_remove(joint_id) ? 1u : 0u;
}

// 状态查询：out[0]=角度（度），out[1]=锚点分离（米）。关节不存在返回 0。
EDITOR_INTERFACE u32 PhysicsJointGetState(u64 joint_id, f32* out2)
{
    if (!out2) return 0;
    return simulation::joint_get_state(joint_id, out2[0], out2[1]) ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsBodyRemove(u64 body_id)
{
    return simulation::body_remove(body_id) ? 1u : 0u;
}

// World-space origin and unit direction. The result is XYZ position in metres, then XYZ normal.
EDITOR_INTERFACE u32 PhysicsRaycast(const f32* origin, const f32* direction, f32 distance, f32* hit)
{
    if (!origin || !direction || !hit) return 0;
    math::v3 point{}, normal{};
    if (!simulation::raycast({ origin[0], origin[1], origin[2] },
                             { direction[0], direction[1], direction[2] }, distance, point, normal)) return 0;
    hit[0] = point.x;  hit[1] = point.y;  hit[2] = point.z;
    hit[3] = normal.x; hit[4] = normal.y; hit[5] = normal.z;
    return 1;
}

EDITOR_INTERFACE u32 PhysicsBodySetTransform(u64 body_id, const f32* position, const f32* euler)
{
    if (!position || !euler) return 0;
    if (!simulation::is_initialized()) return 0;

    // teleport 语义：瞬移并唤醒（velocity 保留）。组件联动的回写路径不经过这里。
    return simulation::body_set_transform(
               body_id,
               math::v3{ position[0], position[1], position[2] },
               math::v3{ euler[0], euler[1], euler[2] }) ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsBodySetLinearVelocity(u64 body_id, const f32* velocity)
{
    if (!velocity) return 0;
    return simulation::body_set_linear_velocity(
               body_id, math::v3{ velocity[0], velocity[1], velocity[2] }) ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsBodyApplyImpulse(u64 body_id, const f32* impulse)
{
    if (!impulse) return 0;
    return simulation::body_apply_impulse(
               body_id, math::v3{ impulse[0], impulse[1], impulse[2] }) ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsBodyGetTransform(u64 body_id, PhysicsBodyTransformPod* out)
{
    if (!out) return 0;
    simulation::body_transform t{};
    if (!simulation::body_get_transform(body_id, t)) return 0;
    out->position[0] = t.position.x;  out->position[1] = t.position.y;  out->position[2] = t.position.z;
    out->orientation_euler[0] = t.orientation_euler.x;
    out->orientation_euler[1] = t.orientation_euler.y;
    out->orientation_euler[2] = t.orientation_euler.z;
    out->linear_velocity[0] = t.linear_velocity.x;
    out->linear_velocity[1] = t.linear_velocity.y;
    out->linear_velocity[2] = t.linear_velocity.z;
    out->sleeping = t.sleeping ? 1u : 0u;
    return 1;
}

EDITOR_INTERFACE u32 PhysicsBodyIsSleeping(u64 body_id)
{
    simulation::body_transform t{};
    if (!simulation::body_get_transform(body_id, t)) return 0;
    return t.sleeping ? 1u : 0u;
}

// --- 门禁 / 可视化 ---------------------------------------------------------

EDITOR_INTERFACE u64 PhysicsDeterminismHash(void)
{
    return simulation::determinism_hash();
}

EDITOR_INTERFACE u32 PhysicsDebugDrawBodies(void)
{
    return simulation::debug_draw_bodies();
}

// --- M4：接触事件 + 扩展碰撞体 ----------------------------------------------
// contact_event POD 镜像（SimulationAPI.h：body_a u64 / body_b u64 / point[3] f32 / added u32 = 32B）
struct PhysicsContactEventPod
{
    u64 body_a, body_b;
    f32 point[3];
    u32 added;
};
static_assert(sizeof(PhysicsContactEventPod) == 32,
              "PhysicsContactEventPod ABI mismatch vs SimulationAPI.h contact_event");

EDITOR_INTERFACE u32 PhysicsDrainContacts(PhysicsContactEventPod* out, u32 max_count)
{
    if (!out || max_count == 0) return 0;
    return simulation::drain_contacts(reinterpret_cast<simulation::contact_event*>(out), max_count);
}

EDITOR_INTERFACE u64 PhysicsBodyCreateConvex(PhysicsBodyDescPod* desc, const f32* points, u32 point_count)
{
    if (!desc || !points || point_count < 4) return 0;
    simulation::body_desc d = to_body_desc(desc);
    return simulation::body_create_convex(d, reinterpret_cast<const math::v3*>(points), point_count);
}

EDITOR_INTERFACE u64 PhysicsBodyCreateMesh(PhysicsBodyDescPod* desc, const f32* vertices, u32 vertex_count,
                                            const u32* indices, u32 index_count)
{
    if (!desc || !vertices || !indices) return 0;
    simulation::body_desc d = to_body_desc(desc);
    // The ABI passes tightly packed XYZ triples. Native v3 can have SIMD padding.
    std::vector<math::v3> positions;
    positions.reserve(vertex_count);
    for (u32 i = 0; i < vertex_count; ++i) {
        const auto* xyz = vertices + 3ull * i;
        positions.push_back(math::v3{xyz[0], xyz[1], xyz[2]});
    }
    return simulation::body_create_mesh(d, positions.data(), vertex_count, indices, index_count);
}

// --- 组件导出（M2-D）---------------------------------------------------------
// 坐标/单位：米、弧度，右手系 Y 上。失败返回 0；成功返回 1（body id 经查询接口取）。

EDITOR_INTERFACE u32 NeuralReadRigidObservationV1(u32 entity_id, NeuralRigidObservationV1* out)
{
    if (!out || !id::is_valid(entity_id)) return 0;
    game_entity::entity entity{game_entity::entity_id{entity_id}};
    if (!entity.is_valid() || !entity.Has<prism::component::RigidBody>()) return 0;
    const auto body = g_materialized_bodies.find(id::index(entity_id));
    simulation::body_transform transform;
    if (body == g_materialized_bodies.end() || !simulation::body_get_transform(body->second, transform)) return 0;
    const auto step = simulation::completed_fixed_steps();
    *out = {body->second, step, step * simulation::fixed_step_seconds(),
            {transform.position.x, transform.position.y, transform.position.z}, 0};
    return 1;
}

EDITOR_INTERFACE u32 AddEntityCollider(id::id_type entity_id, u32 shape,
                                       const f32* half_extents, const f32* offset,
                                       u32 is_trigger, u32 layer)
{
    if (!half_extents || !offset || !prism::id::is_valid(entity_id)) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid() || e.Has<prism::component::Collider>()) return 0;

    collider::init_info info{};
    info.shape = shape;
    info.half_extents = math::v3{ half_extents[0], half_extents[1], half_extents[2] };
    info.offset = math::v3{ offset[0], offset[1], offset[2] };
    info.is_trigger = is_trigger != 0;
    info.layer = layer;
    e.Add<prism::component::Collider>(info);

    // 无 RigidBody 的 Collider = 静态体，立即物化（编辑态即有碰撞；M3 引入 play 态后调整）
    if (!e.Has<prism::component::RigidBody>() && simulation::is_initialized()) {
        const collider::component cc{ collider::collider_component_id{ entity_id } };
        materialize_body(entity_id, e, collider::shape(cc), 0 /*static*/,
                         collider::half_extents(cc), 1.f, 0.05f, 0.5f, collider::layer(cc),
                         math::v3{});
    }
    return 1;
}

EDITOR_INTERFACE u32 RemoveEntityCollider(id::id_type entity_id)
{
    if (!prism::id::is_valid(entity_id)) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid() || !e.Has<prism::component::Collider>()) return 0;

    e.Remove<prism::component::Collider>();
    dematerialize_body(entity_id);
    return 1;
}

EDITOR_INTERFACE u32 AddEntityRigidBody(id::id_type entity_id, u32 mode, f32 mass,
                                        f32 restitution, f32 friction, const f32* velocity)
{
    if (!velocity || !prism::id::is_valid(entity_id)) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid() || e.Has<prism::component::RigidBody>()) return 0;
    if (!e.Has<prism::component::Collider>()) return 0;   // RigidBody 依赖 Collider

    rigidbody::init_info info{};
    info.mode = mode;
    info.mass = mass;
    info.restitution = restitution;
    info.friction = friction;
    info.linear_velocity = math::v3{ velocity[0], velocity[1], velocity[2] };
    e.Add<prism::component::RigidBody>(info);

    if (simulation::is_initialized()) {
        const collider::component cc{ collider::collider_component_id{ entity_id } };
        const rigidbody::component rc{ rigidbody::rigidbody_component_id{ entity_id } };
        dematerialize_body(entity_id);   // 静态体（若有）升级为动态体
        materialize_body(entity_id, e, collider::shape(cc), rigidbody::mode(rc),
                         collider::half_extents(cc), rigidbody::mass(rc),
                         rigidbody::restitution(rc), rigidbody::friction(rc),
                         collider::layer(cc), rigidbody::linear_velocity(rc));
    }
    return 1;
}

EDITOR_INTERFACE u32 RemoveEntityRigidBody(id::id_type entity_id)
{
    if (!prism::id::is_valid(entity_id)) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid() || !e.Has<prism::component::RigidBody>()) return 0;

    e.Remove<prism::component::RigidBody>();
    dematerialize_body(entity_id);
    return 1;
}

EDITOR_INTERFACE u32 EntityHasCollider(id::id_type entity_id)
{
    return entity_has_component_raw(entity_id, static_cast<u8>(prism::component_bit::Collider)) ? 1u : 0u;
}

EDITOR_INTERFACE u32 EntityHasRigidBody(id::id_type entity_id)
{
    return entity_has_component_raw(entity_id, static_cast<u8>(prism::component_bit::RigidBody)) ? 1u : 0u;
}

EDITOR_INTERFACE u64 PhysicsEntityBody(id::id_type entity_id)
{
    auto it = g_materialized_bodies.find(id::index(entity_id));
    return it != g_materialized_bodies.end() ? it->second : 0ull;
}

// 补物化：遍历所有存活原生实体，对带 Collider 且尚未物化的补建物理体
//（sim.play 时调用——sim.body.add 可能发生在物理世界初始化之前）。
// 已物化的实体跳过（幂等）；RigidBody 无 Collider 的实体跳过（依赖前置）。
EDITOR_INTERFACE u32 PhysicsMaterializeAll(void)
{
    if (!simulation::is_initialized()) return 0;
    u32 created = 0;
    const u32 count = game_entity::entity_count();
    for (u32 i = 0; i < count; ++i)
    {
        const game_entity::entity_id eid = game_entity::entity_id_from_index(i);
        if (!game_entity::is_alive(eid)) continue;
        if (!entity_has_component_raw(i, static_cast<u8>(prism::component_bit::Collider))) continue;
        if (g_materialized_bodies.count(i)) continue;

        game_entity::entity e{ eid };
        const collider::component cc{ collider::collider_component_id{ i } };
        const bool has_rb = entity_has_component_raw(i, static_cast<u8>(prism::component_bit::RigidBody));
        const rigidbody::component rc{ rigidbody::rigidbody_component_id{ i } };

        simulation::body_desc d{};
        d.s = static_cast<simulation::body_desc::shape>(collider::shape(cc));
        d.m = has_rb ? static_cast<simulation::body_desc::mode>(rigidbody::mode(rc))
                     : simulation::body_desc::mode::static_body;
        d.half_extents = collider::half_extents(cc);
        d.position = e.position();
        if (d.m == simulation::body_desc::mode::kinematic || prism::transform::participates_in_hierarchy(e.transform()))
            d.orientation_euler = body_euler(e);
        d.layer = collider::layer(cc);
        d.is_sensor = collider::is_trigger(cc);
        d.restitution = has_rb ? rigidbody::restitution(rc) : 0.05f;
        d.friction = has_rb ? rigidbody::friction(rc) : 0.5f;
        d.mass = has_rb ? rigidbody::mass(rc) : 1.f;
        d.owner = e;

        const u64 body_id = simulation::body_create(d);
        if (body_id != 0)
        {
            g_materialized_bodies[id::index(i)] = body_id;
            ++created;
        }
    }
    return created;
}

EDITOR_INTERFACE u32 PhysicsIsRunning(void)
{
    return simulation::running() ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsIsInitialized(void)
{
    return simulation::is_initialized() ? 1u : 0u;
}

// ---------------------------------------------------------------------------
// Soft-body SB3 ABI (additive). POD layouts: SoftBodyAbiV1.h
// ---------------------------------------------------------------------------

using SoftBodyCapsV1 = simulation::soft_abi_v1::SoftBodyCapsV1;
using SoftBodyStateV1 = simulation::soft_abi_v1::SoftBodyStateV1;
using SoftBodyDescV1 = simulation::soft_abi_v1::SoftBodyDescV1;
using SoftBodyClothGridV1 = simulation::soft_abi_v1::SoftBodyClothGridV1;

EDITOR_INTERFACE u32 PhysicsSoftGetCapsV1(SoftBodyCapsV1* out)
{
    if (!out) return 0;
    const simulation::soft_caps caps = simulation::soft_capabilities();
    out->abi_version = caps.abi_version;
    out->format_version = caps.format_version;
    out->backend = caps.backend;
    out->modes = caps.modes;
    out->contact_support = caps.contact_support;
    out->max_instances = caps.max_instances;
    out->max_vertices = caps.max_vertices;
    out->max_constraints = caps.max_constraints;
    out->flags = caps.flags;
    out->reserved = caps.reserved;
    return 1;
}

EDITOR_INTERFACE u32 PhysicsSoftLoadClothGridV1(const SoftBodyClothGridV1* cook, u64* out_asset)
{
    if (!cook || !out_asset) return 0;
    *out_asset = 0;
    if (cook->size != sizeof(SoftBodyClothGridV1) || cook->version != 1) return 0;
    if (cook->nx < 2 || cook->ny < 2) return 0;
    if (!(cook->uniform_scale > 0.f)) return 0;

    simulation::soft_cloth_cook_desc desc{};
    desc.nx = cook->nx;
    desc.ny = cook->ny;
    desc.width_m = cook->width_m;
    desc.height_m = cook->height_m;
    desc.area_density_kg_m2 = cook->area_density_kg_m2;
    desc.rest_plane = cook->rest_plane;
    desc.origin_x = cook->origin_m[0];
    desc.origin_y = cook->origin_m[1];
    desc.origin_z = cook->origin_m[2];
    desc.uniform_scale = cook->uniform_scale;

    std::vector<u32> fixed;
    if (cook->fix_flags & 1u)
    {
        if (cook->rest_plane == 0)
        {
            // XY hanging sheet: top row y = ny-1
            for (u32 x = 0; x < cook->nx; ++x)
                fixed.push_back((cook->ny - 1) * cook->nx + x);
        }
        else
        {
            // XZ net: far edge z = ny-1
            for (u32 x = 0; x < cook->nx; ++x)
                fixed.push_back((cook->ny - 1) * cook->nx + x);
        }
        desc.fixed_vertices = fixed.data();
        desc.fixed_count = static_cast<u32>(fixed.size());
    }

    simulation::soft_cooked_cloth mesh{};
    if (simulation::soft_cook_cloth(desc, mesh) != simulation::soft_cook_error::ok)
        return 0;

    auto& table = soft_assets();
    const u64 id = table.next++;
    table.assets.emplace(id, std::move(mesh));
    *out_asset = id;
    return 1;
}

EDITOR_INTERFACE u32 PhysicsSoftReleaseAssetV1(u64 asset)
{
    if (asset == 0) return 0;
    auto& table = soft_assets();
    return table.assets.erase(asset) ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsSoftCreateV1(const SoftBodyDescV1* desc, u64* out_handle)
{
    if (!desc || !out_handle) return 0;
    *out_handle = 0;
    if (desc->size != sizeof(SoftBodyDescV1) || desc->version != 1) return 0;
    if (desc->asset == 0 || desc->iterations == 0) return 0;
    // mode bit0 = cloth (only mode in SB3)
    if ((desc->mode & 1u) == 0) return 0;

    auto& table = soft_assets();
    const auto it = table.assets.find(desc->asset);
    if (it == table.assets.end()) return 0;

    simulation::soft_cloth_create_desc create{};
    create.cooked = &it->second;
    create.position_m = math::v3{ desc->position_m[0], desc->position_m[1], desc->position_m[2] };
    for (int i = 0; i < 4; ++i) create.rotation_xyzw[i] = desc->rotation_xyzw[i];
    create.damping_per_s = desc->damping_per_s;
    create.friction = desc->friction;
    create.vertex_radius_m = desc->vertex_radius_m;
    create.gravity_factor = desc->gravity_factor;
    create.iterations = desc->iterations;
    create.update_com_position = false;

    simulation::soft_id id{};
    const auto rc = simulation::soft_create_cloth(create, id);
    if (rc != simulation::soft_result::ok) return 0;
    *out_handle = id.value;
    return 1;
}

EDITOR_INTERFACE u32 PhysicsSoftGetStateV1(u64 soft_id, SoftBodyStateV1* out)
{
    if (!out) return 0;
    simulation::soft_state st{};
    const auto rc = simulation::soft_get_state(simulation::soft_id{ soft_id }, st);
    if (rc != simulation::soft_result::ok) return 0;
    out->soft_id = soft_id;
    out->reset_epoch = st.reset_epoch;
    out->completed_step = st.completed_step;
    out->vertex_count = st.vertex_count;
    out->triangle_count = st.triangle_count;
    out->aabb_min[0] = st.aabb_min_m.x;
    out->aabb_min[1] = st.aabb_min_m.y;
    out->aabb_min[2] = st.aabb_min_m.z;
    out->aabb_max[0] = st.aabb_max_m.x;
    out->aabb_max[1] = st.aabb_max_m.y;
    out->aabb_max[2] = st.aabb_max_m.z;
    out->flags = st.flags;
    out->reserved = 0;
    return 1;
}

EDITOR_INTERFACE u32 PhysicsSoftCopyPositionsV1(u64 soft_id, f32* xyz_world_m,
                                               u32 capacity_vertices, u32* required_vertices)
{
    const auto rc = simulation::soft_copy_positions(
        simulation::soft_id{ soft_id }, xyz_world_m, capacity_vertices, required_vertices);
    return rc == simulation::soft_result::ok ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsSoftRemoveV1(u64 soft_id)
{
    return simulation::soft_remove(simulation::soft_id{ soft_id }) == simulation::soft_result::ok
        ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsSoftResetV1(u64 soft_id)
{
    return simulation::soft_reset(simulation::soft_id{ soft_id }, nullptr) == simulation::soft_result::ok
        ? 1u : 0u;
}

EDITOR_INTERFACE u32 PhysicsSoftSetWindWorldMpsV1(u64 soft_id, const f32* wind_xyz)
{
    if (!wind_xyz) return 0;
    const math::v3 w{ wind_xyz[0], wind_xyz[1], wind_xyz[2] };
    return simulation::soft_set_wind_world_mps(simulation::soft_id{ soft_id }, w)
        == simulation::soft_result::ok ? 1u : 0u;
}

// Bind / create soft on an entity (single path vs free PhysicsSoftCreateV1).
EDITOR_INTERFACE u32 AddEntitySoftBodyV1(id::id_type entity_id, u64 soft_id, u64 asset_id, u32 mode)
{
    if (!prism::id::is_valid(entity_id) || soft_id == 0) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid() || e.Has<prism::component::SoftBody>()) return 0;

    softbody::init_info info{};
    info.soft_id = soft_id;
    info.asset_id = asset_id;
    info.mode = mode == 0 ? 1u : mode;
    e.Add<prism::component::SoftBody>(info);
    return 1;
}

EDITOR_INTERFACE u32 RemoveEntitySoftBodyV1(id::id_type entity_id)
{
    if (!prism::id::is_valid(entity_id)) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid() || !e.Has<prism::component::SoftBody>()) return 0;
    e.Remove<prism::component::SoftBody>();
    return 1;
}

EDITOR_INTERFACE u32 AddEntitySoftBodyFromGridV1(id::id_type entity_id,
                                                const SoftBodyClothGridV1* cook,
                                                SoftBodyDescV1* desc)
{
    if (!cook || !desc || !prism::id::is_valid(entity_id)) return 0;
    game_entity::entity e{ game_entity::entity_id{ entity_id } };
    if (!e.is_valid() || e.Has<prism::component::SoftBody>()) return 0;

    u64 asset = 0;
    if (!PhysicsSoftLoadClothGridV1(cook, &asset) || asset == 0) return 0;
    desc->asset = asset;
    if (desc->size != sizeof(SoftBodyDescV1)) desc->size = sizeof(SoftBodyDescV1);
    if (desc->version == 0) desc->version = 1;
    if ((desc->mode & 1u) == 0) desc->mode = 1;
    if (desc->iterations == 0) desc->iterations = 5;

    u64 soft = 0;
    if (!PhysicsSoftCreateV1(desc, &soft) || soft == 0)
    {
        PhysicsSoftReleaseAssetV1(asset);
        return 0;
    }
    if (!AddEntitySoftBodyV1(entity_id, soft, asset, desc->mode))
    {
        PhysicsSoftRemoveV1(soft);
        PhysicsSoftReleaseAssetV1(asset);
        return 0;
    }
    return 1;
}

} // extern "C"
