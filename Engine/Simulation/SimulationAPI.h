#pragma once

// SimulationAPI.h — 引擎物理模拟层的唯一对外头文件。
//
// 纪律：Jolt 头文件不允许出现在 Engine/Simulation/ 之外
// （Docs/2026-09-11-physics-simulation-design.md §0），本头文件只使用引擎类型，
// 可被 EngineDLL / 测试 / 组件层安全包含。单位约定：米、秒、弧度，右手系 Y 向上，
// 与引擎 Transform 组件一致。

#include "CommonHeaders.h"
#include "EngineAPI/GameEntity.h"
#include <functional>
#include <span>
#include <vector>

namespace prism::simulation {

// ---- 对象层（碰撞过滤策略的引擎侧事实源；Jolt 侧过滤表在 Initialize 时按 can_collide 逐对启用）----
namespace layers {
constexpr u32 kStatic   = 0;
constexpr u32 kDynamic  = 1;
constexpr u32 kDebris   = 2;
constexpr u32 kTrigger  = 3;
constexpr u32 kParticle = 4;   // 刚体化粒子(P2):碰世界、不碰同类(自碰关,路线图 P3+)
constexpr u32 kSoftBody = 5;   // SB1: cloth/volume; collide static/dynamic only
constexpr u32 kStaticDetail = 6; // Rigid scenery omitted from soft-body contacts (e.g. curtain fixtures).
constexpr u32 kCount    = 7;

// broadphase 层数：static 类（static/trigger 归 0）与 moving 类（dynamic/debris 归 1）
constexpr u32 kBroadPhaseStatic = 0;
constexpr u32 kBroadPhaseMoving = 1;
constexpr u32 kBroadPhaseCount  = 2;

// 纯函数：两对象层是否互相碰撞。L0 单测直接测它；
// body 的 broadphase 归属见 broad_phase_layer_for()。
bool can_collide(u32 a, u32 b);
u32  broad_phase_layer_for(u32 object_layer);
} // namespace layers

// ---- 固定步长累加器（纯逻辑，L0 单测覆盖；Gaffer on Games "Fix Your Timestep" 变体）----
struct fixed_step_accumulator {
    f32 fixed_dt     { 1.f / 60.f };
    u32 max_sub_steps{ 5 };
    f32 accumulator  { 0.f };

    // 推进 host_dt，返回本次应执行的物理子步数。
    // host_dt 先被钳到 0.25s（防死亡螺旋）；连续追不上时清零余量，不让误差跨帧累积。
    u32 advance(f32 host_dt);
    void reset() { accumulator = 0.f; }
};

struct settings {
    math::v3 gravity          { 0.f, -9.81f, 0.f };
    u32      max_bodies       { 4096 };
    u32      max_worker_threads{ 0 };   // 0 = 单线程（M0/M1 确定性基线；M2 接 JobSystem 适配器）
    f32      fixed_dt         { 1.f / 60.f };
    u32      max_sub_steps    { 5 };
};

struct body_desc {
    enum class shape : u32 { box = 0, sphere = 1 };
    enum class mode  : u32 { static_body = 0, dynamic = 1, kinematic = 2 };

    shape    s{ shape::box };
    mode     m{ mode::dynamic };
    math::v3 half_extents{ 0.5f, 0.5f, 0.5f };   // box：半尺寸；sphere：x 分量为半径
    math::v3 position{ 0.f, 0.f, 0.f };
    math::v3 orientation_euler{ 0.f, 0.f, 0.f }; // 弧度，XYZ 顺序
    f32      mass      { 1.f };
    f32      restitution{ 0.1f };
    f32      friction  { 0.5f };
    u32      layer     { layers::kDynamic };
    game_entity::entity owner{};                 // M1：绑定 ECS 实体后由物理 tick 回写 transform
    bool     debug_draw_proxy{ true };            // 是否画线框 proxy（可视化测试）
    bool     is_sensor{ false };
};

struct body_transform {
    math::v3 position{};
    math::v3 orientation_euler{};
    math::v3 linear_velocity{};
    bool     sleeping{ false };
};

// ---- world 门面（自由函数；实现持全局单例于 PhysicsWorld.cpp）----
bool     initialize(const settings& s);
void     shutdown();
bool     is_initialized();
void     set_running(bool running);
bool     running();
void     step(f32 host_dt);          // 固定步长 accumulator 在内部分派 0..N 个子步
void     step_once();                // 暂停态单步（编辑器/调试用）
u64      completed_fixed_steps();    // read at a host step boundary
double   fixed_step_seconds();

u64      body_create(const body_desc& d);    // 返回 engine body id（从 1 起），0 = 失败
bool     body_remove(u64 id);
bool     body_get_transform(u64 id, body_transform& out);
bool     body_set_transform(u64 id, const math::v3& position, const math::v3& euler); // teleport + 唤醒
void     sync_kinematic_owner_pose(u64 id);
bool     body_set_linear_velocity(u64 id, const math::v3& v);
bool     body_apply_impulse(u64 id, const math::v3& impulse);

// Bind a Y-up, horizontal water surface to a dynamic spherical body. The physics
// world applies buoyancy and submerged drag at every fixed substep until removal.
bool body_set_water_surface(u64 id, f32 waterline_m, f32 density_kg_m3, f32 drag_per_second);
void body_clear_water_surface(u64 id);

// ---- 场景查询（N3：PFX IPhysicsQuery 适配后端）----
// 从 from 沿 dir 发射长 max_dist 的射线，取最近命中。命中返回 true 并写点/法线（世界空间）。
bool     raycast(const math::v3& from, const math::v3& dir, f32 max_dist,
                 math::v3& out_point, math::v3& out_normal);
// Sweep a sphere along a unit direction against solid static geometry.
bool     sphere_cast_static(const math::v3& from, const math::v3& dir, f32 max_dist,
                            f32 radius, f32& out_distance);
// Clip a Play camera ray (world metres, unit direction) against moving obstacles
// omitted from the editor's static scene BVH. Returns max_dist on a miss.
f32      clip_play_camera_kinematic(const math::v3& from, const math::v3& dir, f32 max_dist);

// 全体 body 位姿的稳定哈希（单线程模式下同平台 bit 级确定，回归门禁用）
u64      determinism_hash();

// 可视化：把所有 debug_draw_proxy body 的线框写入 graphics::debug_draw 队列。返回写入线段数。
u32      debug_draw_bodies();
u64      debug_lines_forwarded();            // 累计线段数（测试断言用）

// ---- 碰撞事件（M4-17：ContactListener 收集，步末入队；drain 取走后清空）----
struct contact_event
{
    u64 body_a;                   // 引擎 body id（body_create 返回值）
    u64 body_b;
    f32 point[3];                 // 世界空间接触点（取 manifold 首点）
    u32 added;                    // 1=新增接触（OnContactAdded）0=持续接触
};

// 取走至多 max 条接触事件，返回实际条数。每帧调用一次为宜。
// Soft-body contacts are excluded (see soft_drain_contacts) so rigid consumers stay unchanged.
u32  drain_contacts(contact_event* out, u32 max);

// ---- 扩展碰撞体（M4-19：凸包 / 三角网）----
// 凸包：points 为 count 个世界空间点（xyz 连续），由 Jolt 生成凸包壳
// 三角网：仅支持静态体（Jolt MeshShape 不可动）；顶点 + 三角索引
u64  body_create_convex(const body_desc& d, const math::v3* points, u32 count);

// ---- 关节（physics S2，2026-10-15：铰链 + 限位 + 驱动）----
struct joint_desc
{
    enum class kind : u32 { hinge = 0 };

    kind       k{ kind::hinge };
    u64        body_a{};              // 引擎 body id（body_create 返回；0=世界固定）
    u64        body_b{};              // 从动体（动态）
    math::v3   world_anchor{};        // 世界空间锚点（米）
    math::v3   axis{};                // 旋转轴（世界空间，自动归一化）
    f32        limit_min_deg{};       // 限位（度；min>=max = 不限位）
    f32        limit_max_deg{};
    bool       motor{};               // 驱动（角速度目标）
    f32        motor_speed_deg_sec{}; // 目标角速度
    f32        motor_torque{};        // 最大扭矩（N·m；0 = 无驱动效果）
};

/// <summary>创建关节。返回引擎关节 id（1 起；0=失败——未初始化/刚体不存在/
/// 轴退化）。限位语义：limit_min_deg < limit_max_deg 才启用；motor 需要
/// torque > 0。</summary>
u64  joint_create(const joint_desc& d);
bool joint_remove(u64 joint_id);

/// <summary>关节状态查询（诊断/验收）：out_angle_deg = 相对初始位形的角度；
/// out_anchor_separation = 两锚点世界距离（米——约束误差的直接度量）。
/// 返回 false = 关节不存在。</summary>
bool joint_get_state(u64 joint_id, f32& out_angle_deg, f32& out_anchor_separation);

// ---- 基础角色移动（physics S2，2026-10-15）----
// 动态盒体角色（半径×高×半径）+ 意图驱动（每步把水平速度设为意图×速度，
// 垂直速度保留——重力/跳跃语义不被覆盖）+ 诊断（grounded / 水平速率 /
// 卡住检测：意图非零但采样位移持续低于期望的 30%）。
struct character_desc
{
    math::v3 position{};      // 胶囊中心（脚底 + height/2 由调用方换算或直给中心）
    f32      radius{ 0.4f };
    f32      height{ 1.8f };
    f32      walk_speed{ 4.f };   // 米/秒
    f32      mass{ 80.f };
    game_entity::entity owner{};  // 绑定实体（step 自动回写 transform；可空）
    bool create_inner_body{false}; // Give a virtual character a collider for rigid and soft bodies.
};

struct character_state
{
    math::v3 position{};
    bool     grounded{ false };     // 脚底向下 raycast 命中（radius 内）
    f32      horizontal_speed{};    // 米/秒
    bool     stuck{ false };        // 意图非零但 0.5s 窗口位移 < 期望 30%
    math::v3 intent{};              // 当前意图（归一化后）
};

u64  character_create(const character_desc& d);
// Play's swept capsule uses a foot anchor and advances with the viewport clock.
enum class character_spawn_result : u32 { unavailable, ready, no_floor, obstructed };
character_spawn_result character_create_on_floor(const character_desc& d, u64& id);
// Optional horizontal speed in m/s applies for one step. Zero uses the spawn speed.
bool character_step(u64 id, f32 dt, f32 dir_x, f32 dir_z, bool jump, f32 speed_override = 0.f);
bool character_remove(u64 id);
/// <summary>设置移动意图（世界空间 XZ 方向；零向量=停止）。自动归一化。</summary>
bool character_move_intent(u64 id, f32 dir_x, f32 dir_z);
bool character_get_state(u64 id, character_state& out);
// The viewport reconstructs a single swept capsule on static geometry.
bool can_rebuild_play_world(game_entity::entity_id player);
// Only Play supplies a key. A hit reuses geometry, never a previous body ID.
struct play_mesh_source {
    u64 key{};
    const char* trusted_directory{};
};
// Supply world-space corners on a local-cache miss only. The callback is
// consumed synchronously and never retained by the physics world.
struct play_mesh_partition {
    u64 key;
    std::function<bool(std::vector<math::v3>&)> read_triangles;
};
// With no body output, persist all partitions without publishing a collider.
bool prepare_play_partitions(std::span<const play_mesh_partition> parts, const char* directory, u64* body);
bool try_create_cached_play_body(const body_desc& d, play_mesh_source source, u64& body);
void clear_play_shape_cache();
u64  body_create_mesh(const body_desc& d, const math::v3* vertices, u32 vcount,
                      const u32* indices, u32 icount, play_mesh_source source = {});


// ---- Soft-body capability query (SB0; no world required) ----
// ABI/format versions freeze in SB3. Until PRIMAL_ENABLE_SOFT_BODY=1 and SB1
// lands, soft_capabilities().enabled is false and mode bits are zero.
struct soft_caps {
    u32 abi_version{ 0 };
    u32 format_version{ 0 };
    u32 backend{ 0 };          // 0=none, 1=jolt_cpu_xpbd
    u32 modes{ 0 };            // bit0 cloth, bit1 pressure, bit2 tet, bit3 skinned_cloth, bit4 rope
    u32 contact_support{ 0 };  // bit0 rigid-soft
    u32 max_instances{ 0 };
    u32 max_vertices{ 0 };
    u32 max_constraints{ 0 };
    u32 flags{ 0 };            // bit0 compile_enabled
    u32 reserved{ 0 };
};

soft_caps soft_capabilities();

// ---- Soft-body runtime (SB1; requires initialized world + PRIMAL_ENABLE_SOFT_BODY) ----
enum class soft_result : u32 {
    ok = 0,
    unavailable,
    unsupported,
    invalid_argument,
    bad_asset,
    stale_handle,
    busy,
    buffer_too_small,
    not_ready,
    solver_error,
    quota_exceeded, // L02: max_instances / vertex caps
};

struct soft_id { u64 value{ 0 }; };

struct soft_cooked_cloth; // SoftBodyCook.h

struct soft_cloth_create_desc {
    soft_cooked_cloth const* cooked{ nullptr }; // SoftBodyCook.h
    math::v3 position_m{ 0.f, 0.f, 0.f };
    f32 rotation_xyzw[4]{ 0.f, 0.f, 0.f, 1.f };
    f32 damping_per_s{ 0.1f };
    f32 friction{ 0.2f };
    f32 vertex_radius_m{ 0.005f };
    f32 gravity_factor{ 1.f };
    u32 iterations{ 5 };
    bool update_com_position{ false }; // fixed cloth: false (plan §5.1)
    // SB5 V01: n*R*T (Pa·m³). >0 requires a closed manifold shell (soft_validate_closed_shell).
    f32 pressure_nrt{ 0.f };
};

struct soft_state {
    u64 reset_epoch{ 0 };
    u64 completed_step{ 0 };
    u32 vertex_count{ 0 };
    u32 triangle_count{ 0 };
    math::v3 aabb_min_m{};
    math::v3 aabb_max_m{};
    u32 flags{ 0 }; // bit0 sleeping
};

struct soft_pose {
    math::v3 position_m{ 0.f, 0.f, 0.f };
    f32 rotation_xyzw[4]{ 0.f, 0.f, 0.f, 1.f };
};

soft_result soft_create_cloth(const soft_cloth_create_desc& desc, soft_id& out);
soft_result soft_remove(soft_id id);
soft_result soft_reset(soft_id id, const soft_pose* world_pose_or_null);
soft_result soft_set_wind_world_mps(soft_id id, const math::v3& wind_mps);
soft_result soft_get_state(soft_id id, soft_state& out);
// SB5 V01: current closed-shell volume (m³) and create-time nRT. Cloth/pressure-off may report ~0.
soft_result soft_get_pressure_volume(soft_id id, f32* out_nrt, f32* out_volume_m3);

// SB5 V02: regular hex→tet cube (Jolt sCreateCube topology). grid_size≥2.
struct soft_tet_cube_desc {
    u32 grid_size{ 4 };
    f32 spacing_m{ 0.1f };
    math::v3 position_m{ 0.f, 0.f, 0.f };
    f32 rotation_xyzw[4]{ 0.f, 0.f, 0.f, 1.f };
    f32 damping_per_s{ 0.1f };
    f32 friction{ 0.2f };
    f32 vertex_radius_m{ 0.005f };
    f32 gravity_factor{ 1.f };
    u32 iterations{ 5 };
};
soft_result soft_create_tet_cube(const soft_tet_cube_desc& desc, soft_id& out);
// Independent signed tet volumes V=det(b−a,c−a,d−a)/6 (m³). Pass out=nullptr, capacity=0 to query count.
soft_result soft_copy_tet_signed_volumes(soft_id id, f32* out_signed_vol_m3, u32 capacity,
                                         u32* required_tets);

// Copy world-space xyz. Pass xyz=nullptr, capacity=0 to query required vertex count.
soft_result soft_copy_positions(soft_id id, f32* xyz_world_m, u32 capacity_vertices,
                                u32* required_vertices);

// SB6 C01: skinned cloth (Jolt Skinned + InvBind). bind_joint_world_4x4 is column-major 4×4 × joint_count.
struct soft_skinned_cloth_desc {
    soft_cooked_cloth const* cooked{ nullptr };
    math::v3 position_m{ 0.f, 0.f, 0.f };
    f32 rotation_xyzw[4]{ 0.f, 0.f, 0.f, 1.f };
    u32 joint_count{ 0 };
    f32 const* bind_joint_world_4x4{ nullptr }; // 16 * joint_count, column-major
    f32 free_max_distance_m{ 0.15f };           // MaxDistance for inv_mass>0 verts; 0 → hard skin
    f32 backstop_distance_m{ 0.05f };
    f32 backstop_radius_m{ 40.f };
    f32 damping_per_s{ 0.1f };
    f32 friction{ 0.2f };
    f32 vertex_radius_m{ 0.005f };
    f32 gravity_factor{ 1.f };
    u32 iterations{ 5 };
};
soft_result soft_create_skinned_cloth(const soft_skinned_cloth_desc& desc, soft_id& out);
// Apply world joint matrices (column-major). Converts to COM-relative and calls SkinVertices.
soft_result soft_set_joint_matrices_world(soft_id id, f32 const* joint_world_4x4, u32 joint_count,
                                          bool hard_skin_all);

// SB7 X01: thin 2×N rope strip (faces for soft↔rigid). Ends with inv_mass=0 are fixed anchors.
struct soft_rope_desc {
    u32 segment_count{ 16 }; // number of spans along length; verts = segment_count+1 per rail
    f32 length_m{ 1.0f };
    f32 width_m{ 0.02f }; // strip half-width across (2 rails)
    math::v3 anchor_a_m{ 0.f, 1.5f, 0.f };
    math::v3 anchor_b_m{ 1.0f, 1.5f, 0.f };
    bool fix_anchor_a{ true };
    bool fix_anchor_b{ true };
    f32 mass_per_m{ 0.05f };
    f32 damping_per_s{ 0.1f };
    f32 friction{ 0.3f };
    f32 vertex_radius_m{ 0.008f };
    f32 gravity_factor{ 1.f };
    u32 iterations{ 8 };
};
soft_result soft_create_rope(const soft_rope_desc& desc, soft_id& out);
// Sum of consecutive centerline segment lengths (m). Pass out=nullptr to skip write.
soft_result soft_get_rope_length(soft_id id, f32* out_length_m);

// Soft↔rigid contacts (K06). soft.value is soft_id; rigid_body is body_create id.
struct soft_contact_event {
    soft_id soft{};
    u64     rigid_body{ 0 };
    f32     point[3]{ 0.f, 0.f, 0.f };
    f32     normal[3]{ 0.f, 1.f, 0.f };
    u32     added{ 0 };       // 1=added, 0=persisted
    u32     vertex_hint{ ~0u }; // optional; ~0 if unknown
};

u32 soft_drain_contacts(soft_contact_event* out, u32 max);

} // namespace prism::simulation
