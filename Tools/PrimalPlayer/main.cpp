// =============================================================================
// PrimalPlayer — 运行时宿主（规划 §Run/Stop，2026-09-03）
//
//   PrimalPlayer --scene <active.primalrun> [--width W] [--height H] [--fixed]
//                 [--debug] [--record <dir>] [--record-frames N] [--record-every N]
//                 [--record-metrics <file.csv>]
//
// 编辑器 Run 按钮导出运行时场景包（Content/RuntimeSceneExporter.cs，行式
// "primal-runtime-scene v1"）后启动本进程。本宿主是 EngineDLL 的 C ABI 消费
// 者（与编辑器/primal-engine 平级），装配序列抄自 Tools/PrimalEngineCli 的
// render verb（InitializeEngine → CreateStandardRenderPipeline → 注入 →
// 渲染 → 逆序清理），差异有三：
//   1. 场景来自运行时包而非硬编码测试场景；
//   2. PipelineSetEditorMode(0)——真 runtime 路径，不是编辑器轻量前向；
//   3. 有窗口 + 每帧 Blit 到 surface（编辑器同款 RenderFrame→Blit 顺序）。
//
// 分图形API/分 debug/release = 启动不同构建树/配置的本宿主二进制，由编辑器
// 的 Run 下拉决定；本进程内不切换（引擎单例决定一进程一份 EngineDLL）。
// =============================================================================

#include "player_window.h"
#include "PlayerInputStep.h"
#include "VisualWorkBudget.h"
#include "../../Engine/Common/CoreLogStream.h"
#include "PlayerActivity.h"
#include "WorldSession.h"
#include "PrefabInstances.h"
#include "../../EngineDLL/WorldScriptHost.h"
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <functional>
#include <future>
#include "PlayerContentUI.h"
#include "PlayerNeuralObserver.h"
#include "../../Engine/Simulation/RuntimeClock.h"
#include "../../Engine/Neural/Assets/RuntimePackage.h"
#include "../../Engine/Neural/Backends/CPU/Backend.h"
#include "../../EngineDLL/FluidClockSample.h"

#if defined(PRIMAL_SCAN_LIDAR)
#include "live_scan_mesh.h"
extern "C" void PlayerIOSPresentLightMarkers(std::uint32_t cameraId);
#endif
#if defined(PRIMAL_SCAN_TRACKING)
// M3 ARKit 追踪桥（宿主 target 按能力编译，PRIMAL_SCAN_TRACKING 见
// host/CMakeLists.txt 的 target_compile_definitions；头文件在宿主目录
// include 路径上）。
#include "ar_session_bridge.h"
#endif


#include <optional>
#include <unordered_set>
#include <array>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cfloat>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#ifndef _WIN32
#include <sys/stat.h>
#endif
#include <fstream>
#include <iomanip>
#include <map>
#include <string>
#include <string_view>
#include <thread>
#include <sstream>
#include <unordered_map>
#include <vector>

// R16-B（Windows 十六测预备）：原 #else 分支的 unistd.h 同时覆盖 Linux 与
// Windows——后者无此头（十五测 Player 编译失败点之一）。平台块细分后：
// Apple=AppKit 窗口（player_window.mm，仅 Apple 编译）；Linux=无窗口 Vulkan
// （readlink 需要 unistd.h）；Windows=无窗口 D3D12（exe 路径走
// GetModuleFileNameA，cwd 切换走 std::filesystem::current_path）。
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#include <time.h>
#include <TargetConditionals.h>
#define PRIMAL_PLAYER_WINDOW 1
#elif defined(_WIN32)
#include <Windows.h>
// runtime-ui S1：Win32 PlayerWindowHost 经 player_window_desktop.cpp 提供同名 C API。
#ifndef PRIMAL_PLAYER_WINDOW
#define PRIMAL_PLAYER_WINDOW 1
#endif
#elif defined(__linux__)
#include <unistd.h>
#ifndef PRIMAL_PLAYER_WINDOW
#define PRIMAL_PLAYER_WINDOW 1
#endif
#endif

// audio S1：EngineDLL AudioAPI 的 POD 镜像（32B，static_assert 锁尺寸——
// 宿主不依赖引擎头；字段语义见 EngineDLL/AudioAPI.cpp）。
struct PlayerWavInfo {
    std::uint16_t format_tag, channels, bits_per_sample, block_align;
    std::uint32_t sample_rate;
    std::uint64_t data_bytes, frame_count;
};
static_assert(sizeof(PlayerWavInfo) == 32, "PlayerWavInfo 布局锁");

// gameplay S1：谓词 POD 镜像（140B，static_assert 锁尺寸——宿主不依赖引擎头；
// 字段语义/枚举值见 EngineDLL/GameplayAPI.h：kind 0 prop/1 dist/2 timer/3 count，
// op 0 lt/1 lte/2 gt/3 gte/4 eq/5 neq；entity_a==""或"self"=所属实体）。
struct PlayerGameplayPredicate {
    std::uint8_t  kind, op;
    std::uint16_t reserved;
    char          entity_a[32];
    char          entity_b[32];
    char          key[64];
    float         value;
    float         spare;
};
static_assert(sizeof(PlayerGameplayPredicate) == 140, "PlayerGameplayPredicate 布局锁");

// gameplay S2：trace 记录 POD 镜像（120B；语义见 EngineDLL/GameplayAPI.h——
// detail 为 NUL 结尾 "k=v|k=v"，entity 已含在 detail 的 entity=<名> 里）。
struct PlayerGameplayTraceRecord {
    std::uint32_t frame, kind;
    unsigned long long entity;
    char detail[104];
};
static_assert(sizeof(PlayerGameplayTraceRecord) == 120, "PlayerGameplayTraceRecord 布局锁");

// ----------------------------------------------------------------------------
// EngineDLL C ABI —— 函数声明镜像（非 POD 内存镜像，与 primal-engine 同纪律；
// 符号存在性由链接期 dyld 校验）。
// ----------------------------------------------------------------------------
extern "C" {
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
std::uint64_t PlayerIOSViewportPixels();
void PlayerIOSApplyRenderPipelineRequest();
void PlayerIOSSetCameraProjection(std::uint32_t id, float aspect, const float* up, float fov);
#endif
#if defined(__APPLE__)
void ResizeRenderSurface(std::uint32_t id, std::uint32_t width, std::uint32_t height);
#endif
void FlushGPU();
std::uint32_t InitializeEngine(std::uint32_t rhi_platform, std::uint32_t enable_debug);
void          ShutdownEngine();
std::uint32_t GetEngineRHIPlatform();
#ifdef PRIMAL_PLAYER_VULKAN_SURFACE
std::uint32_t PlayerVulkanSurfaceOpen(void* window, std::uint32_t width, std::uint32_t height);
std::uint32_t PlayerVulkanSurfacePresent(std::uint64_t target);
void PlayerVulkanSurfaceResize(std::uint32_t width, std::uint32_t height);
std::uint32_t PlayerVulkanSurfacePresentOutOfDate();
void PlayerVulkanSurfaceClose();
#endif
#ifdef _WIN32
std::uint32_t PlayerD3D12SurfaceOpen(void* window, std::uint32_t width, std::uint32_t height);
std::uint32_t PlayerD3D12SurfacePresent(std::uint64_t target);
void PlayerD3D12SurfaceClose();
#endif
std::uint64_t GetEngineDeviceHandle();
void          SetPipelineViewportSize(std::uint32_t width, std::uint32_t height);
std::uint32_t CreateStandardRenderPipeline(std::uint64_t device_handle);
void PipelineSetSceneAssetContext(const char* scene_dir, const char* scene_name);
std::uint32_t CreateVulkanWorldGIPipeline(std::uint64_t device_handle);
void          DestroyStandardRenderPipeline();
void          PipelineSetEditorMode(std::uint32_t enabled);
void          PipelineApplyModePreset(std::uint32_t mode);

std::uint32_t CreateEntity(float pos_x, float pos_y, float pos_z);
void          DestroyEntity(std::uint32_t entity_id);
void          SetEntityLocalTransform(std::uint32_t id, const float* pos, const float* rot, const float* scale);
void          SetEntityTransform(std::uint32_t id, const float* position,
                                 const float* rotation, const float* scale);
std::uint32_t SetEntityTransformParent(std::uint32_t child, std::uint32_t parent, std::uint32_t keep_world);
void RemoveCamera(std::uint32_t id);
std::uint32_t GetEntityLocalTransform(std::uint32_t id, float* values);
int WorldCaptureState(const std::uint32_t*, const char* const*, std::uint32_t, void*, std::uint32_t);
int WorldRestoreState(const std::uint32_t*, const char* const*, std::uint32_t, const void*, std::uint32_t);
const char* WorldStateLastError();
int WorldValidateState(const char* const* ids, std::uint32_t count, const void* bytes, std::uint32_t size);
void AudioResetMixer();
void WorldDiscardPendingState();
void ScriptEndPlaySession();
void WorldSetRestoringScripts(int);
void          GetEntityTransform(std::uint32_t id, float* position, float* rotation, float* scale);
std::uint32_t GetEntityOrientation(std::uint32_t id, float* forward);
std::uint32_t AddEntityLightV2(std::uint32_t entity_id, std::uint32_t light_type,
                               float intensity, const float* color_rgb, float range,
                               float inner_half_rad, float outer_half_rad, std::uint32_t is_enabled,
                               std::uint32_t cast_shadow, std::uint32_t photometric);
std::uint32_t SetEntityRectangleMeshEmitter(std::uint32_t entity, std::uint32_t enabled);
std::uint32_t AddEntityRectangleLight(std::uint32_t entity, float intensity, const float* rgb, float range,
                                      std::uint32_t enabled, std::uint32_t shadow, float width, float height,
                                      std::uint32_t two_sided, std::uint32_t nits);
// sequence S1：属性轨驱动 light.intensity（EngineDLL LightAPI 导出）。
void          SetEntityLightIntensity(std::uint32_t entity_id, float value);
// pfx Player 接通（2026-10-15）：ParticleFXAPI——惰性 Ensure + 从 .pfx_emitter
// JSON 建发射器 + 位置绑定（创建时定一次位；逐帧跟随实体是后续阶段）。
std::uint32_t PfxSystemEnsure(void);
std::uint32_t PfxEmitterCreateFromAsset(const char* json_path);
std::uint32_t PfxEmitterRemove(std::uint32_t emitter_id);
std::uint32_t PfxBindEmitterEntity(std::uint32_t emitter_id, std::uint32_t owner);
std::uint32_t PfxSetEmitterPosition(std::uint32_t emitter_id, float x, float y, float z);
std::uint32_t PfxGetEmitterStats(std::uint32_t emitter_id, std::uint32_t* out_active, std::uint32_t* out_capacity);
// audio S2：空间声/混音/事件播放（EngineDLL AudioAPI）+ 平台声源更新
std::uint32_t AudioComputeSpatial(const float* listener_pos, float listener_yaw,
                                  const float* source_pos, const float* params5,
                                  float* out_gain, float* out_pan);
std::uint32_t AudioSetMasterGain(float gain);
std::uint32_t AudioSetGroupGain(const char* group, float gain);
std::uint32_t AudioResolveGain(const char* group, float voice_gain, float* out);
void AudioSetHostPlay(void* callback);
std::uint32_t AudioPlay(const char* path, const char* group, float voice_gain,
                        float pan, std::uint32_t loop);
// physics S2：实体对铰链（EngineDLL PhysicsAPI——参数 11 浮数镜像见导出注释）
std::uint64_t PhysicsJointCreateEntities(std::uint32_t entity_a, std::uint32_t entity_b,
                                         const float* joint_params);
std::uint32_t PhysicsJointRemove(std::uint64_t joint_id);
std::uint32_t PhysicsJointGetState(std::uint64_t joint_id, float* out2);
// physics S2 收尾：角色移动（参数 8 浮数见 PhysicsAPI 注释）
std::uint64_t PhysicsCharacterCreateEntity(std::uint32_t entity, const float* params);
std::uint32_t PhysicsCharacterMoveEntity(std::uint32_t entity, float x, float z);
std::uint32_t PhysicsCharacterGetEntityState(std::uint32_t entity, float* out8);
std::uint32_t AddEntityCamera(std::uint32_t entity_id, std::uint32_t projection_type,
                              float field_of_view, float aspect_ratio, float near_z,
                              float far_z, const float* up_vector);
std::uint32_t SetEntityCameraAspectRatio(std::uint32_t entity_id, float aspect);
std::uint32_t CreateCamera(std::uint32_t entity_id, float fov, float aspect,
                           float near_z, float far_z);

std::uint32_t InitializeAssetSystem();
void          ShutdownAssetSystem();
std::uint64_t PlayerImportCookedMesh(const char* path, std::uint32_t timeout_ms);
std::uint32_t PipelineReleaseCookedTexture(std::uint64_t textureId);
std::uint32_t PipelineAssignMeshTextureBatch(const std::uint32_t* entities, const std::uint64_t* textureIds, std::uint32_t count);
void PipelineSetCosmeticSpriteLimit(std::uint32_t limit);
std::uint32_t PipelineOmittedCosmeticSprites();
std::uint64_t PipelineImportCookedTexture(const char* path);

std::uint64_t PipelineRegisterMeshEntity(std::uint64_t geometry_content_id,
                                         const std::uint64_t* texture_ids,
                                         std::uint32_t texture_count);
std::uint32_t PipelineBeginWorldMaterials(std::uint32_t albedo, std::uint32_t normal, std::uint32_t orm);
std::uint32_t PipelinePublishPlayerWorld();
std::uint64_t PipelineRegisterMeshEntityMaterials(std::uint64_t geometry_content_id,
                                                 const std::uint32_t* slots,
                                                 const std::uint64_t* texture_ids,
                                                 std::uint32_t count);
void          PipelineUnregisterMeshEntity(std::uint64_t entity_id);
std::uint64_t ProceduralMeshCreate(std::uint32_t mesh_type, const float* params,
                                   std::uint32_t param_count);
void          PipelineTick(float dt_seconds);
std::uint64_t ScriptCreateForEntity(std::uint32_t entity_id, const char* lua_path,
                                    const char** param_keys, const char** param_values,
                                    std::uint32_t param_count);
void          ScriptDestroyForEntity(std::uint64_t script_id);
std::uint32_t ScriptPrepareWorldType(const char* path);
void          ScriptSetInputState(const char* action, std::uint32_t down);
std::uint32_t AddEntityCollider(std::uint32_t entity_id, std::uint32_t shape,
                                const float* half_extents, const float* offset,
                                std::uint32_t is_trigger, std::uint32_t layer);
std::uint32_t AddEntityRigidBody(std::uint32_t entity_id, std::uint32_t mode, float mass,
                                 float restitution, float friction, const float* velocity);
// character-animation S1（EngineDLL/AnimationAPI）：
std::uint64_t CreateSkeletonResourceFromFile(const char* path);
std::uint64_t CreateAnimationResourceFromFile(const char* path, std::uint32_t* out_clip_count);
std::uint32_t AddEntityAnimationPlayer(std::uint64_t entity_id, std::uint64_t skeleton_id,
                                       std::uint64_t clip_id, std::uint32_t clip_index,
                                       float speed, float start_time,
                                       std::uint32_t playing, std::uint32_t loop);
std::uint32_t GetEntityAnimationState(std::uint64_t entity_id, float* out_time, float* out_speed,
                                      std::uint32_t* out_playing, std::uint32_t* out_loop);
std::uint32_t EvaluateEntityAnimation(std::uint64_t entity_id, float time, float* out_matrices,
                                      std::uint32_t capacity_f32);
std::uint32_t GetSkeletonJointCount(std::uint64_t skeleton_id);
// character-animation S2 T2.2（EngineDLL/AnimationAPI 同名导出）
std::uint32_t BindEntityJointEntity(std::uint64_t entity_id, std::uint32_t joint_index,
                                    std::uint64_t bound_entity_id);
std::uint32_t SetEntityRigProfile(std::uint64_t entity_id, std::uint64_t rig_id);
std::uint32_t SetEntityIkTarget(std::uint64_t entity_id, std::uint32_t chain_index,
                                const float* target, const float* pole, float weight,
                                std::uint32_t active);
std::uint32_t SetEntitySequenceJointPose(std::uint64_t entity_id, std::uint32_t joint_index,
                                         const float* rotation_euler_deg,
                                         const float* translation, std::uint32_t update_translation);
void          ClearEntitySequencePoses(std::uint64_t entity_id);
std::uint32_t EntityEvaluateSequencePose(std::uint64_t entity_id, std::uint32_t writeback);
std::uint32_t GetEntityJointIndex(std::uint64_t entity_id, const char* name);
std::uint32_t GetEntityRigChainIndex(std::uint64_t entity_id, const char* name);
std::uint64_t CreateRigProfileFromFile(const char* path, std::uint64_t skeleton_id);

// runtime-ui S1（EngineDLL/UiAPI）
std::uint32_t UiLoadDocumentFile(const char* path);
void          UiUnloadDocument(void);
std::uint32_t UiHasDocument(void);
void          UiLayout(std::uint32_t width_px, std::uint32_t height_px, float content_scale);
std::uint32_t UiProcessPointer(float x_px, float y_px, std::uint32_t phase, std::uint32_t button);
std::uint32_t UiConsumeClicked(char* dst, std::uint32_t capacity);
std::uint32_t UiPushOverlay(void);
std::uint32_t UiDumpSoftwareRaster(const char* tga_path);
std::uint32_t UiDumpSoftwareRasterPng(const char* png_path);
std::uint32_t UiSetBindingValue(const char* path, const char* utf8_value);
void          UiClearBindings(void);
std::uint32_t UiConsumeEvent(char* type_dst, std::uint32_t type_cap,
                             char* id_dst, std::uint32_t id_cap);
std::uint32_t UiMoveFocus(std::uint32_t dir);
std::uint32_t UiProcessTextInput(std::uint32_t codepoint);
std::uint32_t UiProcessBackspace(void);

// character-animation S1：--animation-trace 缓冲（文件级：InjectScene 与主循环
// 共用；trace 目标 = 注入时解析出的首个动画实体）。
namespace {
struct AnimTraceRow {
    std::uint64_t step;
    std::uint32_t phase_bits;
    std::uint32_t tx[2], ty[2], tz[2];
    std::uint32_t joints;
};
std::vector<AnimTraceRow> g_anim_trace_rows;
std::vector<float> g_anim_trace_matrices;
std::uint32_t g_anim_trace_entity = 0xFFFFFFFFu;
std::uint32_t anim_trace_bit_cast(float v)
{
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    return b;
}
} // anonymous namespace
struct PlayerBodyPose {
    float position[3];
    float euler[3];
    float velocity[3];
    std::uint32_t sleeping;
};
static_assert(sizeof(PlayerBodyPose) == 40, "PhysicsBodyTransformPod ABI");
std::uint64_t PhysicsEntityBody(std::uint32_t entity);
std::uint32_t PhysicsBodyGetTransform(std::uint64_t body, PlayerBodyPose* pose);
std::uint32_t PhysicsInitialize(const void* settings_pod);
std::uint32_t PhysicsSetRunning(std::uint32_t running);
std::uint32_t PhysicsIsInitialized();
// SoftBody SB3 ABI (Engine/Simulation/SoftBodyAbiV1.h) — POD mirrors for C ABI.
struct SoftBodyClothGridV1 {
    std::uint32_t size, version, nx, ny;
    float width_m, height_m, area_density_kg_m2;
    std::uint32_t rest_plane;
    float origin_m[3];
    float uniform_scale;
    std::uint32_t fix_flags, reserved;
};
static_assert(sizeof(SoftBodyClothGridV1) == 56, "SoftBodyClothGridV1 ABI");
struct SoftBodyDescV1 {
    std::uint32_t size, version;
    std::uint64_t asset;
    std::uint32_t mode, flags;
    float position_m[3];
    float rotation_xyzw[4];
    float damping_per_s, friction, vertex_radius_m, gravity_factor;
    std::uint32_t iterations;
};
static_assert(sizeof(SoftBodyDescV1) == 72, "SoftBodyDescV1 ABI");
std::uint32_t PhysicsSoftLoadClothGridV1(const SoftBodyClothGridV1* cook, std::uint64_t* out_asset);
std::uint32_t PhysicsSoftReleaseAssetV1(std::uint64_t asset);
std::uint32_t PhysicsSoftCreateV1(const SoftBodyDescV1* desc, std::uint64_t* out_handle);
std::uint32_t PhysicsSoftRemoveV1(std::uint64_t soft_id);
std::uint32_t PhysicsSoftSetWindWorldMpsV1(std::uint64_t soft_id, const float* wind_xyz);
std::uint32_t NavigationHasAsset();
void NavigationRemoveEntity(std::uint64_t entity);
void GameplayRemoveEntity(std::uint32_t entity);
std::uint32_t PlayerWaitForSceneIdle();
void PlayerReleaseMeshAfterIdle(std::uint64_t content_id, std::uint32_t registration);
void          PhysicsShutdown(void);
void          PhysicsCharacterRemoveEntity(std::uint32_t entity_id);
std::uint32_t RemoveEntityCollider(std::uint32_t entity_id);
std::uint32_t RemoveEntityRigidBody(std::uint32_t entity_id);
void          NavigationClear(void);
// ai-navigation S1：EngineDLL NavigationAPI（烘焙三角汤 → 内存资产；移动由
// Lua nav 表经同一运行态驱动，Player 只负责惰性烘焙）。
std::uint32_t NavigationBake(const float* positions, std::uint32_t position_count,
                             const std::uint32_t* indices, std::uint32_t index_count,
                             const float* profile4);
// gameplay S1：EngineDLL GameplayAPI——玩法规则骨架（状态机/触发器；行协议
// 构建器语义见 EngineDLL/GameplayAPI.h，格式契约见 RuntimeSceneExporter.cs）。
void          GameplayClear(void);
const char*   GameplayLastError(void);
std::uint32_t GameplayRegisterNamedEntity(unsigned long long entity, const char* name);
std::uint32_t GameplayMachineBegin(unsigned long long entity, const char* initial_state);
std::uint32_t GameplayMachineAddState(const char* name);
std::uint32_t GameplayMachineAddTransition(const char* from, const char* to,
                                           const char* event_or_null, std::uint32_t manual);
std::uint32_t GameplayMachineAddGuard(std::uint32_t transition_index,
                                      const void* predicate_pod);
std::uint32_t GameplayMachineEnd(void);
std::uint32_t GameplayTriggerAdd(unsigned long long entity, const void* predicate_pod,
                                 const char* event_name, std::uint32_t mode);
std::uint32_t GameplayGetState(unsigned long long entity, char* out_state, std::uint32_t cap);
std::uint32_t GameplayTaskBegin(unsigned long long entity, const char* task_id);
std::uint32_t GameplayTaskAddCondition(std::uint32_t kind, const void* predicate_pod);
std::uint32_t GameplayTaskEnd(void);
std::uint32_t GameplayTaskGetState(unsigned long long entity, const char* task_id,
                                   std::uint32_t* out_state);
std::uint32_t GameplayFrameCount(void);
std::uint32_t GameplayTraceRecordCount(void);
std::uint32_t GameplayTraceGetRecord(std::uint32_t index, void* out_record_pod);
std::uint32_t AudioParseWavHeader(const void* data, std::uint64_t size, PlayerWavInfo* out);

std::uint64_t CreateRenderTarget(std::uint32_t width, std::uint32_t height, std::uint32_t format);
void          DestroyRenderTarget(std::uint64_t handle);
std::uint32_t DebugReadRenderTarget(std::uint64_t target_handle, void* out_buffer,
                                    std::uint64_t buffer_size);
int           SaveRenderTargetAsPng(std::uint64_t target_handle, const char* path);
std::uint32_t PipelineFrameRetryable(void);
std::uint32_t PipelineRenderFrame(std::uint64_t target_handle, std::uint32_t camera_id,
                                  std::uint32_t surface_id);
std::uint32_t PipelineRenderFrameRWCB(std::uint64_t target_handle, std::uint32_t camera_id,
                                      std::uint32_t surface_id);
std::uint32_t PipelineRenderFrameForSceneCamera(std::uint64_t target_handle, std::uint32_t camera_id,
                                               std::uint32_t surface_id, std::uint32_t scene_camera_entity_id);
std::uint32_t BlitRenderTargetToSurface(std::uint64_t target_handle, std::uint32_t surface_id);
std::uint32_t CreateRenderSurface(void* host, std::int32_t width, std::int32_t height);
#if defined(__APPLE__) && !TARGET_OS_IPHONE
std::uint32_t CreateEmbeddedRenderSurface(void* host, std::int32_t width, std::int32_t height);
#endif
void          RemoveRenderSurface(std::uint32_t id);
std::uint32_t PipelineSetEnvironmentMaps(const char* display, const char* diffuse);
void          PipelineClearEnvironmentMap();
void          PipelineSetSkyboxEnabled(std::uint32_t enabled);
void          UpdateSceneEnvironment(const float* params);
std::uint32_t FluidSessionStartCase(const char* case_file);
std::uint32_t FluidSessionAdvanceLogic(double elapsed_seconds);
std::uint32_t FluidSessionSetTimeScales(float smoke, float water);
std::uint32_t FluidSessionPublish();
std::uint32_t FluidSessionReadClockSample(FluidClockSample* sample);
std::uint32_t FluidSessionSetPreviewStudio(std::uint32_t enabled);
std::uint32_t FluidSessionGetPreviewBounds(float* minimum, float* maximum);
void          FluidSessionStop();
#if defined(PRIMAL_SCAN_LIDAR)
std::uint32_t PipelineSetEnvironmentMap(const char* path);
void          PipelineSetFallbackDirectionalRadiance(float r, float g, float b);
void          PlayerIOSScanFinished(bool hasMesh);
void          RemoveEntityLight(std::uint32_t entity);
#endif
}

#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
// iOS M1（LiveScanRelighting）：单指拖动点光源的累计像素增量。
// 只在 player_window_ios.mm 提供（macOS 构建不引用本符号，链接面不变）：
//   *out_dx/out_dy = 自上次 poll 的拖动增量（像素，右/下为正）
//   *out_active    = 当前是否按住单指拖动
bool PlayerIOSBeginMetalCapture();
void PlayerIOSEndMetalCapture();
void PlayerIOSPollLightDrag(float* out_dx, float* out_dy, int* out_active);
#endif

namespace {

constexpr std::uint32_t kPlatformD3D12  = 1;
constexpr std::uint32_t kPlatformVulkan = 2;
constexpr std::uint32_t kPlatformMetal  = 3;
constexpr std::uint32_t kRtFormatRgba16F = 1;
constexpr std::uint32_t kInvalidSurfaceId = 0xFFFFFFFFu;
constexpr std::uint32_t kInvalidEntityId  = 0xFFFFFFFFu;

enum class LightKind : std::uint32_t { Directional = 0, Point = 1, Spot = 2, Rectangle = 3 };
enum class CameraProjection : std::uint32_t { Perspective = 0, Orthographic = 1 };

// 引擎 PipelineRegisterMeshEntity 的纹理槽契约：[albedo, normal, orm]
// （RenderPipelineAPI "typically [albedo, normal, orm]"，最多 8 槽）。
constexpr std::uint32_t kMaxTextureSlots = 3;
using MaterialPaths = std::array<std::string, kMaxTextureSlots>;

struct RuntimeEntity {
    std::string prefab_instance;
    std::uint64_t script_handle = ~std::uint64_t{0};
    int prefab_voice = -1;
    std::string name;
    std::string identity, transform_parent, reference_scene, reference_entity;
    float pos[3]{0.f, 0.f, 0.f};
    float rot[3]{0.f, 0.f, 0.f};
    float scl[3]{1.f, 1.f, 1.f};
    std::string mesh_path;
    std::string builtin;                      // v2：内置几何名（与 mesh_path 互斥）
    unsigned materialAttempts{};
    MaterialPaths tex_paths; // 槽位空洞 = 空串
    std::map<std::uint32_t, MaterialPaths> material_textures; // .mesh header slot → [albedo, normal, ORM]
    std::string script_path;                 // v2：实体挂的 .lua（相对包根或绝对）
    std::vector<std::pair<std::string, std::string>> script_params; // param <k> "<v>"
    std::uint32_t engine_entity = 0xFFFFFFFFu; // 注入期回填（脚本挂载用）
    bool has_light = false;
    std::uint32_t light_type = 0;
    float light_intensity = 1.f;
    float light_color[3]{1.f, 1.f, 1.f};
    float light_range = 0.f;
    float light_umbra = 0.f;
    float light_penumbra = 0.f;
    bool light_enabled = true;
    bool light_cast_shadow = false;
    bool light_photometric = false;
    float light_width = 1.f, light_height = 1.f;
    bool light_two_sided = false, light_nits = false, light_uses_entity_mesh = false;
    // physics S1：collider/rigidbody（字段序同 AddEntity* 导出）。
    bool has_collider = false;
    std::uint32_t collider_shape = 0;   // 0=Box 1=Sphere（Sphere 用 half[0] 当半径）
    float collider_half[3]{0.5f, 0.5f, 0.5f};
    bool collider_trigger = false;
    std::uint32_t collider_layer = 0;
    bool has_rigidbody = false;
    std::uint32_t rb_mode = 1;          // 0=Static 1=Dynamic 2=Kinematic
    float rb_mass = 1.f, rb_restitution = 0.f, rb_friction = 0.5f;
    float rb_velocity[3]{0.f, 0.f, 0.f};
    // SB3 softbody cloth grid + create params (see RuntimeSceneExporter softbody line).
    bool has_softbody = false;
    std::uint32_t soft_nx = 9, soft_ny = 9, soft_rest_plane = 0, soft_fix_flags = 1, soft_iterations = 5;
    float soft_width = 0.8f, soft_height = 0.8f, soft_density = 0.3f;
    float soft_damping = 0.1f, soft_friction = 0.2f, soft_vradius = 0.005f, soft_gfactor = 1.f;
    float soft_wind[3]{0.f, 0.f, 0.f};
    // A04: soft_fallback <policy> — 0=strict fail, 1=static pose, 2=cached replay.
    std::uint32_t soft_fallback_policy = 0;
    bool soft_realtime_solve = false;
    std::uint64_t soft_id = 0;
    std::uint64_t soft_asset = 0;
    bool has_camera = false;
    bool player_init = false;
    std::uint32_t camera_projection = 0;
    float camera_fov_deg = 60.f;
    float camera_near = 0.1f;
    float camera_far = 1000.f;
    bool camera_is_main = false;
    // character-animation S1：`animation "<skel>" "<clip>" <clipIndex> <speed> <loop>`
    // （路径相对包根或绝对；loop 1 时相位按 clip 时长 wrap）
    std::string anim_skeleton_path;
    std::string anim_clip_path;
    std::uint32_t anim_clip_index = 0;
    float anim_speed = 1.f;
    float anim_start_time = 0.f;
    bool anim_playing = true;
    bool anim_loop = true;
    bool has_animation = false;
    std::uint64_t anim_skeleton_resource = 0;
    std::uint64_t anim_clip_resource = 0;
    // audio S1：`audio "<path>" <volume 0..1> <loop 0|1> <autoplay 0|1>`
    std::string audio_path;
    float audio_volume = 1.f;
    bool audio_loop = false;
    bool audio_autoplay = true;
    // audio S2：行尾可选第 5 值 spatial 0|1（缺省 0——不破坏 S1 包）；
    // 可选第 6 值 group 名（引号；缺省无分组）。空间声源随实体位姿更新。
    bool audio_spatial = false;
    std::string audio_group;
    // ai-navigation S1：`navagent <radius> <height> <speed>`——首个 navagent
    // 的 radius/height 作烘焙 profile；speed 是缺省移动速度。
    bool has_navagent = false;
    float nav_radius = 0.4f, nav_height = 1.8f, nav_speed = 2.f;
    // pfx：`pfx "<.pfx_emitter json>"`（与 script/audio 同一包内相对解析）。
    std::string pfx_path;
    // physics S2：`character <radius> <height> <speed> <mass>`——Lua character 表驱动
    bool has_character = false;
    float char_radius = 0.4f, char_height = 1.8f, char_speed = 4.f, char_mass = 80.f;
    // gameplay S1：状态机+触发器行协议（statemachine/smstate/smtrans/smguard/
    // smtrigger/smend）。机器在 smend 原子提交；触发器独立于机器存在。
    bool has_machine = false;
    bool sm_open = false;      // 解析期：statemachine..smend 块状态
    std::string sm_initial;
    std::vector<std::string> sm_states;
    std::vector<std::array<std::string, 4>> sm_trans;   // from, to, event（""=不发）, manual?
    std::vector<std::pair<std::uint32_t, PlayerGameplayPredicate>> sm_guards; // (转移下标, 谓词)
    std::vector<std::pair<PlayerGameplayPredicate, std::pair<std::string, std::uint32_t>>> sm_triggers; // (谓词, (事件, mode))
    // gameplay S2：任务块（task/taskcond/taskend；条件复用封闭谓词文法）
    struct SmTaskCond { std::uint8_t kind; PlayerGameplayPredicate pred; };  // 0 complete 1 fail
    struct SmTask { std::string id; std::vector<SmTaskCond> conds; };
    std::vector<SmTask> sm_tasks;
    bool task_open = false;
    SmTask task_cur;
};

// 渲染相机最终选择：主相机 > 第一个场景相机 > 玩家起点 > 旧包默认机位。
struct ChosenCamera {
    std::uint32_t entity_id = kInvalidEntityId;
    float fov_deg = 60.f;
    float near_z = 0.1f;
    float far_z = 1000.f;
    float pos[3]{0.f, 0.f, -8.f};
    float rot[3]{0.f, 0.f, 0.f}; // Euler radians
};

static bool UsesSceneCameraEntry() {
    const char* entry = std::getenv("PRIMAL_TEST_PLAYER_GRAPH_ENTRY");
    return entry && std::strcmp(entry, "scene-camera") == 0;
}

// Match the initial, unobstructed Play framing. This is an independent
// observer, not a camera component on the gameplay spawn entity.
static void FramePlayerStart(ChosenCamera& camera, const RuntimeEntity& start) {
    constexpr float height = 1.8f, pitch = 0.065f, pi = 3.14159265f;
    const float frameSlope = 0.76f * std::tan(pi / 6.f);
    const float distance = height / frameSlope - 1.f;
    const float yaw = start.rot[1];
    camera.pos[0] = start.pos[0] - std::cos(pitch) * std::sin(yaw) * distance;
    camera.pos[1] = start.pos[1] + height * 1.11f + std::sin(pitch) * distance;
    camera.pos[2] = start.pos[2] - std::cos(pitch) * std::cos(yaw) * distance;
    // ECS looks along local -Z. The ordinary Player camera looks along +Z.
    const bool ecs = UsesSceneCameraEntry();
    // ECS projects with w = depth + 1. The ordinary lens uses w = depth.
    // Keep the same eye and tilt down to frame the feet without backing into props.
    const float rise = height * 1.11f + std::sin(pitch) * distance;
    camera.rot[0] = ecs ? -pitch : std::atan2(rise, std::cos(pitch) * distance) - std::atan(frameSlope);
    camera.rot[1] = ecs ? yaw + pi : yaw;
    camera.near_z = 0.05f;
    camera.far_z = 500.f;
}

// ---- sequence S1（2026-10-15）：运行包序列行（seqmeta/seqprop+seqkey/
// seqpos+seqposkey）。求值语义与编辑器 SequenceEvaluator 逐位一致：区间外
// clamp 首/末关键帧；interp 0=linear（与右邻线性）1=constant（保持左值）。
struct RuntimeSeqKey { int frame = 0; float value = 0.f; int interp = 0; };
struct RuntimeSeqPosKey { int frame = 0; float v[9] = {0,0,0, 0,0,0, 1,1,1}; int interp = 0; };
struct RuntimeSeqPropTrack {
    std::string entity_name, component, property;
    std::vector<RuntimeSeqKey> keys;
};
struct RuntimeSeqPosTrack {
    std::string entity_name;
    std::vector<RuntimeSeqPosKey> keys;
};
// physics S2：`joint "A" "B" <axis xyz> <anchor xyz> <limMin> <limMax>
// <motor> <motorSpeed> <motorTorque>` 顶层行——实体对按名引用
struct RuntimeJointRow
{
    std::string entity_a, entity_b;
    std::string prefab_instance;
    std::uint64_t joint_handle{};
    float axis[3]{0, 1, 0};
    float anchor[3]{0, 0, 0};
    float limit_min = 0, limit_max = 0;
    float motor = 0, motor_speed = 0, motor_torque = 0;
};

// audio S2：`audiomix "<group>" <gain>` 顶层行——混音分组注册
struct AudioMixRow { std::string group; float gain = 1.f; };

// sequence S2：事件轨（frame, name）
struct RuntimeSeqEvent { int frame = 0; std::string name; };

// character-animation T2.2：FK 关节轨 / IK 目标轨（行格式契约见编辑器
// SequenceRows.cs——两端逐字段一致）。求值语义与 SequenceEvaluator 逐位
// 一致：区间外 clamp；Bezier = 固定 32 次二分（同一浮点运算序）。
struct RuntimeSeqFkKey {
    int frame = 0;
    float r[3]{}, t[3]{};
    int interp = 0, anim_trans = 0;
    float out_df = 0, out_dv = 0, in_df = 0, in_dv = 0;   // Bezier 句柄（interp=2）
};
struct RuntimeSeqFkTrack { std::string entity_name, joint; std::vector<RuntimeSeqFkKey> keys; };
struct RuntimeSeqIkKey {
    int frame = 0;
    float target[3]{}, rot[3]{}, pole[3]{0, 1, 0};
    float weight = 1.f;
    int interp = 0;
    float out_df = 0, out_dv = 0, in_df = 0, in_dv = 0;
};
struct RuntimeSeqIkTrack { std::string entity_name, chain; std::vector<RuntimeSeqIkKey> keys; };

// animbind：关节 → 实体（刚体层级写回绑定；joint 用别名或骨名，由引擎解析）
struct RuntimeSeqBindRow { std::string rig_entity, joint, bound_entity; };
// animrig：RigProfile 挂载（"<entity>" "<prig.json 相对路径>"）
struct RuntimeSeqRigRow { std::string entity, profile_path; };

struct RuntimeSequence {
    int fps = 60;
    int duration = 0;
    std::vector<RuntimeSeqPropTrack> props;
    std::vector<RuntimeSeqPosTrack> positions;
    std::vector<RuntimeSeqEvent> events;   // Frame order, then package declaration order.
    std::vector<RuntimeSeqFkTrack> fk;     // character-animation T2.2
    std::vector<RuntimeSeqIkTrack> ik;
    std::vector<RuntimeSeqBindRow> binds;
    std::vector<RuntimeSeqRigRow> rigs;
    bool empty() const
    {
        return props.empty() && positions.empty() && events.empty()
            && fk.empty() && ik.empty() && binds.empty() && rigs.empty();
    }
};

struct FileStamp {
    std::uint64_t bytes, identity;
    std::int64_t changed, fraction;
    bool operator==(const FileStamp&) const = default;

    // A package replacement may preserve length and modification time.
    // Check the filesystem's identity and change time instead.
    static std::optional<FileStamp> read(const std::string& path) {
#if defined(_WIN32)
        auto file = CreateFileA(path.c_str(), FILE_READ_ATTRIBUTES,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, 0, nullptr);
        if (file == INVALID_HANDLE_VALUE) return {};
        BY_HANDLE_FILE_INFORMATION info{};
        FILE_BASIC_INFO basic{};
        const bool valid = GetFileInformationByHandle(file, &info) &&
            GetFileInformationByHandleEx(file, FileBasicInfo, &basic, sizeof(basic));
        CloseHandle(file);
        if (!valid || (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY)) return {};
        return FileStamp{(std::uint64_t(info.nFileSizeHigh)<<32) | info.nFileSizeLow,
                         (std::uint64_t(info.nFileIndexHigh)<<32) | info.nFileIndexLow,
                         basic.ChangeTime.QuadPart, info.dwVolumeSerialNumber};
#else
        struct stat info{};
        if (::stat(path.c_str(), &info) || !S_ISREG(info.st_mode)) return {};
#if defined(__APPLE__)
        const auto change = info.st_ctimespec;
#else
        const auto change = info.st_ctim;
#endif
        return FileStamp{std::uint64_t(info.st_size), std::uint64_t(info.st_ino), change.tv_sec, change.tv_nsec};
#endif
    }
};

struct ImportedAsset {
    std::uint64_t id{kInvalidEntityId};
    std::optional<FileStamp> source;
};
using ImportedAssets = std::unordered_map<std::string, ImportedAsset>;

struct RuntimeScene {
    const RuntimeScene* mounting_prefab{}; // Visible to synchronous begin_play reference queries.
    ImportedAssets geometry_assets;
    prism::player::VisualWorkPolicy visual_budget;
    std::deque<std::size_t> pending_materials;
    RuntimeSequence sequence;   // sequence S1：顶层序列行
    std::string ui_catalog;
    std::string ui_doc;                   // runtime-ui S1：.pui.json 相对包路径
    std::vector<AudioMixRow> audio_mix;   // audio S2：顶层混音分组行
    std::vector<RuntimeJointRow> joints;  // physics S2：顶层关节行
    std::string scene_name = "Scene";
    float env[24]{};
    std::string display_sky, diffuse_sky;
    std::vector<RuntimeEntity> entities;
    std::shared_ptr<const prism::neural::DenseModel> neural_model;
};

// --- 行式解析器（格式契约见 Content/RuntimeSceneExporter.cs 头注释） ---

std::string Trim(const std::string& s)
{
    std::size_t a = s.find_first_not_of(" \t\r\n");
    if (a == std::string::npos) return {};
    std::size_t b = s.find_last_not_of(" \t\r\n");
    return s.substr(a, b - a + 1);
}

bool ParseFloats(const std::string& rest, float* out, std::uint32_t count)
{
    std::size_t i = 0;
    for (std::uint32_t k = 0; k < count; ++k) {
        while (i < rest.size() && (rest[i] == ' ' || rest[i] == '\t')) ++i;
        if (i >= rest.size()) return false;
        out[k] = std::strtof(rest.c_str() + i, nullptr);
        while (i < rest.size() && rest[i] != ' ' && rest[i] != '\t') ++i;
    }
    return true;
}

std::string ParseQuoted(const std::string& rest)
{
    auto a = rest.find('"');
    if (a == std::string::npos) return Trim(rest);
    auto b = rest.find('"', a + 1);
    if (b == std::string::npos) return rest.substr(a + 1);
    return rest.substr(a + 1, b - a - 1);
}

// 行内全部引号段（多字段引号行的单一解析事实源——连用 ParseQuoted 会
// 因 substr(+1) 吃掉闭引号而串位，T2.2 e2e 实证）
std::vector<std::string> ParseAllQuoted(const std::string& rest)
{
    std::vector<std::string> out;
    size_t p = 0;
    while (true) {
        const auto a = rest.find('"', p);
        if (a == std::string::npos) break;
        const auto b = rest.find('"', a + 1);
        if (b == std::string::npos) break;
        out.emplace_back(rest.substr(a + 1, b - a - 1));
        p = b + 1;
    }
    return out;
}

// --- gameplay S1 谓词行解析 ---
// 封闭文法（空格切 token；实体名/键/事件名不含空格——与 script param 键同款约束）：
//   prop <entity|self> <key> <op> <value>      属性比较（state.entities.<id>.<key>）
//   dist <entityA|self> <entityB|self> <op> <meters>   两实体距离
//   timer <op> <seconds>                        机器=当前状态停留；独立触发器=创建以来
//   count <event> <op> <n>                      事件计数（机器按状态进入以来）
//   op ∈ lt lte gt gte eq neq
bool ParseGameplayPredicate(const std::string& rest, PlayerGameplayPredicate& out,
                            std::string& err)
{
    std::vector<std::string> tok;
    {
        std::istringstream iss(rest);
        std::string t;
        while (iss >> t) tok.push_back(t);
    }
    auto op_of = [](const std::string& o, std::uint8_t& code) {
        if (o == "lt") code = 0; else if (o == "lte") code = 1;
        else if (o == "gt") code = 2; else if (o == "gte") code = 3;
        else if (o == "eq") code = 4; else if (o == "neq") code = 5;
        else return false;
        return true;
    };
    auto copy_str = [](const std::string& v, char* dst, size_t cap) {
        std::snprintf(dst, cap, "%s", v.c_str());
    };
    out = PlayerGameplayPredicate{};

    if (tok.empty()) { err = "empty predicate"; return false; }
    if (tok[0] == "prop" && tok.size() == 5) {
        out.kind = 0;
        if (!op_of(tok[3], out.op)) { err = "bad op '" + tok[3] + "'"; return false; }
        copy_str(tok[1], out.entity_a, sizeof(out.entity_a));
        copy_str(tok[2], out.key, sizeof(out.key));
        out.value = std::strtof(tok[4].c_str(), nullptr);
        return true;
    }
    if (tok[0] == "dist" && tok.size() == 5) {
        out.kind = 1;
        if (!op_of(tok[3], out.op)) { err = "bad op '" + tok[3] + "'"; return false; }
        copy_str(tok[1], out.entity_a, sizeof(out.entity_a));
        copy_str(tok[2], out.entity_b, sizeof(out.entity_b));
        out.value = std::strtof(tok[4].c_str(), nullptr);
        return true;
    }
    if (tok[0] == "timer" && tok.size() == 3) {
        out.kind = 2;
        if (!op_of(tok[1], out.op)) { err = "bad op '" + tok[1] + "'"; return false; }
        out.value = std::strtof(tok[2].c_str(), nullptr);
        return true;
    }
    if (tok[0] == "count" && tok.size() == 4) {
        out.kind = 3;
        if (!op_of(tok[2], out.op)) { err = "bad op '" + tok[2] + "'"; return false; }
        copy_str(tok[1], out.key, sizeof(out.key));
        out.value = std::strtof(tok[3].c_str(), nullptr);
        return true;
    }
    err = "unknown predicate form '" + rest + "'";
    return false;
}

bool LoadRuntimeScene(const std::string& path, RuntimeScene& out, const std::atomic_bool* cancelled=nullptr)
{
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        std::fprintf(stderr, "[player] cannot open scene package: %s\n", path.c_str());
        return false;
    }
    std::string header;
    {
        char buf[64]{};
        if (!std::fgets(buf, sizeof(buf), f)) { std::fclose(f); return false; }
        header = Trim(buf);
    }
    if (header.rfind("# primal-runtime-scene v", 0) != 0) {
        std::fprintf(stderr, "[player] unsupported package header: %s\n", header.c_str());
        std::fclose(f);
        return false;
    }
    const int format_version = std::atoi(header.c_str() + header.rfind('v') + 1);
    if (format_version < 1 || format_version > 3) {
        std::fprintf(stderr, "[player] unsupported package version: %d\n", format_version);
        std::fclose(f);
        return false;
    }

    char line[4096];
    bool in_entity = false;
    bool has_tex = false;
    bool neural_row_seen = false;
    RuntimeEntity current;
    int line_no = 1;   // gameplay：错误定位到契约行（其他行型不用）
    while (std::fgets(line, sizeof(line), f)) {
        if (cancelled && *cancelled) { std::fclose(f); return false; }
        ++line_no;
        std::string text = Trim(line);
        if (text.empty() || text[0] == '#') continue;
        auto space = text.find(' ');
        const std::string key = space == std::string::npos ? text : text.substr(0, space);
        const std::string rest = space == std::string::npos ? "" : Trim(text.substr(space + 1));

        if (key == "neural_model" && !in_entity) {
            std::istringstream row(rest);
            std::string index, digest, policy, extra;
            if (neural_row_seen || !(row >> std::quoted(index) >> digest >> policy) ||
                policy != (format_version == 3 ? "required" : "optional") || row >> extra) {
                std::fprintf(stderr, "[player] invalid neural model dependency at line %d\n", line_no);
                std::fclose(f);
                return false;
            }
            neural_row_seen = true;
            auto status = prism::neural::LoadRuntimeModel(
                std::filesystem::u8path(path).parent_path(), std::filesystem::u8path(index),
                digest, format_version == 3, out.neural_model);
            if (status) {
                using namespace prism::neural;
                Session probe(out.neural_model->identity().project);
                status = probe.Prepare(out.neural_model, kCpuDenseBackend);
                if (status) {
                    const auto& ports = out.neural_model->signature();
                    const std::array features{0.5f, 0.5f};
                    std::array<float, 3> result{};
                    status = probe.Run({features, ports.input.name, ports.input.schema, 1, 2, 2 * sizeof(float)},
                                       {result, ports.output.name, ports.output.schema, 1, 3, 3 * sizeof(float)});
                }
            }
            if (!status) {
                out.neural_model.reset();
                std::fprintf(stderr, "[player] %s neural model: %s\n", policy.c_str(), status.reason.c_str());
                if (format_version == 3) {
                    std::fclose(f);
                    return false;
                }
            } else {
                const auto& id = out.neural_model->identity();
                std::fprintf(stderr, "[player] neural model loaded: project=%s asset=%s revision=%llu backend=CPU\n",
                             id.project.c_str(), id.asset.c_str(), static_cast<unsigned long long>(id.revision));
            }
            continue;
        }

        if (key == "entity") {
            in_entity = true;
            has_tex = false;
            current = RuntimeEntity{};
            continue;
        }
        if (key == "end") {
            if (in_entity) {
                if (!current.material_textures.empty() && (has_tex || current.mesh_path.empty() || !current.builtin.empty())) {
                    std::fprintf(stderr, "[player] line %d: tex_material requires a cooked mesh without tex ('%s')\n",
                                 line_no, current.name.c_str());
                    std::fclose(f);
                    return false;
                }
                if (current.sm_open) {
                    std::fprintf(stderr, "[player] line %d: statemachine block not closed "
                                 "by smend — machine discarded (entity '%s')\n",
                                 line_no, current.name.c_str());
                    current.sm_open = false;
                }
                if (current.task_open) {
                    std::fprintf(stderr, "[player] line %d: task block not closed "
                                 "by taskend — task discarded (entity '%s')\n",
                                 line_no, current.name.c_str());
                    current.task_open = false;
                }
                out.entities.push_back(current);
            }
            in_entity = false;
            continue;
        }
        if (key == "visual_budget") {
            auto& policy = out.visual_budget;
            std::array<std::uint32_t, 4> fields{};
            std::istringstream tokens(rest);
            std::string token;
            bool valid = !in_entity && !policy.targetWorkUs;
            for (auto& field : fields) {
                if (!(tokens >> token)) { valid = false; break; }
                auto parsed = std::from_chars(token.data(), token.data() + token.size(), field);
                if (parsed.ec != std::errc{} || parsed.ptr != token.data() + token.size()) valid = false;
            }
            if (!valid || (tokens >> token) || !fields[0] || !fields[1]) {
                std::fprintf(stderr, "[player] line %d: invalid visual_budget (work_us recovery_frames material_batches sprite_limit)\n", line_no);
                std::fclose(f);
                return false;
            }
            policy = {fields[0], fields[1], fields[2], fields[3]};
            continue;
        }
        if (key == "scene") { out.scene_name = ParseQuoted(rest); continue; }
        if (key == "player_ui") { out.ui_catalog = ParseQuoted(rest); if (out.ui_catalog.empty()) return false; continue; }
        if (key == "ui_doc") { out.ui_doc = ParseQuoted(rest); if (out.ui_doc.empty()) return false; continue; }
        if (key == "env_display" || key == "env_diffuse") {
            auto& path = key == "env_display" ? out.display_sky : out.diffuse_sky;
            if (in_entity || !path.empty() || (path = ParseQuoted(rest)).empty()) {
                std::fprintf(stderr,"[player] line %d: invalid HDR environment path\n",line_no);
                std::fclose(f); return false;
            }
            continue;
        }
        if (key == "env") { ParseFloats(rest, out.env, 24); continue; }

        // physics S2：`joint "A" "B" <axis...> <anchor...> <limits> <motor>`
        if (key == "joint") {
            RuntimeJointRow jr;
            const auto a = ParseQuoted(rest);
            const auto closeA = rest.find('"', 1);
            const auto afterA = rest.substr(closeA + 1);
            jr.entity_b = ParseQuoted(afterA);
            jr.entity_a = a;
            const auto closeB = afterA.rfind('"');   // 闭引号（find(,1) 会命中开引号——数值错位坑）
            if (closeB != std::string::npos) {
                float v[11];
                if (ParseFloats(afterA.substr(closeB + 1), v, 11)) {
                    jr.axis[0] = v[0]; jr.axis[1] = v[1]; jr.axis[2] = v[2];
                    jr.anchor[0] = v[3]; jr.anchor[1] = v[4]; jr.anchor[2] = v[5];
                    jr.limit_min = v[6]; jr.limit_max = v[7];
                    jr.motor = v[8]; jr.motor_speed = v[9]; jr.motor_torque = v[10];
                    out.joints.push_back(jr);
                }
            }
            continue;
        }
        // audio S2：`audiomix "<group>" <gain>`
        if (key == "audiomix") {
            const std::string group = ParseQuoted(rest);
            const auto close = rest.rfind('"');
            float gain = 1.f;
            if (close != std::string::npos && close + 1 < rest.length()) {
                std::istringstream iss(rest.substr(close + 1));
                iss >> gain;
            }
            if (!group.empty())
                out.audio_mix.push_back({ group, gain });
            continue;
        }
        // sequence S1：顶层序列行（实体按名引用，出现在所有实体块之后）
        if (key == "seqmeta") {
            float v[2];
            if (ParseFloats(rest, v, 2)) {
                out.sequence.fps = static_cast<int>(v[0]);
                out.sequence.duration = static_cast<int>(v[1]);
            }
            continue;
        }
        if (key == "seqprop") {
            // "seqprop \"<name>\" <component> <property> <keyCount>"
            RuntimeSeqPropTrack t;
            t.entity_name = ParseQuoted(rest);
            const auto close = rest.rfind('"');
            if (close != std::string::npos && close + 1 < rest.length()) {
                std::istringstream iss(rest.substr(close + 1));
                std::string comp, prop;
                iss >> comp >> prop;
                t.component = comp;
                t.property = prop;
            }
            out.sequence.props.push_back(std::move(t));
            continue;
        }
        if (key == "seqkey") {
            // "seqkey <frame> <value> <interp>"
            if (!out.sequence.props.empty()) {
                float v[3];
                if (ParseFloats(rest, v, 3))
                    out.sequence.props.back().keys.push_back(
                        RuntimeSeqKey{ static_cast<int>(v[0]), v[1], static_cast<int>(v[2]) });
            }
            continue;
        }
        if (key == "seqevent") {
            // sequence S2：`seqevent <count>`——事件轨计数（键随后续 seqeventkey 行）
            continue;
        }
        if (key == "seqeventkey") {
            // "seqeventkey <frame> \"<事件名>\""
            float v[1];
            if (ParseFloats(rest, v, 1)) {
                const auto name = ParseQuoted(rest.substr(rest.find('"')));
                if (!name.empty())
                    out.sequence.events.push_back(
                        RuntimeSeqEvent{ static_cast<int>(v[0]), name });
            }
            continue;
        }
        if (key == "seqpos") {
            RuntimeSeqPosTrack t;
            t.entity_name = ParseQuoted(rest);
            const auto close = rest.rfind('"');
            if (close == std::string::npos) {
                std::fprintf(stderr, "[player] seqpos row missing quoted name\n");
                continue;
            }
            out.sequence.positions.push_back(std::move(t));
            continue;
        }
        if (key == "seqposkey") {
            // "seqposkey <frame> <p3> <r3> <s3> <interp>"
            if (!out.sequence.positions.empty()) {
                float v[11];
                if (ParseFloats(rest, v, 11)) {
                    RuntimeSeqPosKey k;
                    k.frame = static_cast<int>(v[0]);
                    for (int i = 0; i < 9; ++i) k.v[i] = v[1 + i];
                    k.interp = static_cast<int>(v[10]);
                    out.sequence.positions.back().keys.push_back(k);
                }
            }
            continue;
        }
        // ---- character-animation T2.2：FK/IK 轨 + 绑定/RigProfile 行 ----
        if (key == "seqfk") {
            // "seqfk \"<entity>\" \"<joint>\" <keyCount>"
            const auto q = ParseAllQuoted(rest);
            RuntimeSeqFkTrack t;
            if (q.size() >= 2) {
                t.entity_name = q[0];
                t.joint = q[1];
            }
            out.sequence.fk.push_back(std::move(t));
            continue;
        }
        if (key == "seqfkkey") {
            // "seqfkkey <frame> <rx ry rz> <tx ty tz> <interp> <animTrans> [handles 4]"
            if (!out.sequence.fk.empty()) {
                float v[9];
                if (ParseFloats(rest, v, 9)) {
                    RuntimeSeqFkKey k;
                    k.frame = static_cast<int>(v[0]);
                    for (int i = 0; i < 3; ++i) k.r[i] = v[1 + i];
                    for (int i = 0; i < 3; ++i) k.t[i] = v[4 + i];
                    k.interp = static_cast<int>(v[7]);
                    k.anim_trans = static_cast<int>(v[8]);
                    if (k.interp == 2) {
                        float h[4];
                        if (ParseFloats(rest, h, 4)) {
                            k.out_df = h[0]; k.out_dv = h[1];
                            k.in_df = h[2]; k.in_dv = h[3];
                        }
                    }
                    out.sequence.fk.back().keys.push_back(k);
                }
            }
            continue;
        }
        if (key == "seqik") {
            // "seqik \"<entity>\" \"<chain>\" <keyCount>"
            const auto q = ParseAllQuoted(rest);
            RuntimeSeqIkTrack t;
            if (q.size() >= 2) {
                t.entity_name = q[0];
                t.chain = q[1];
            }
            out.sequence.ik.push_back(std::move(t));
            continue;
        }
        if (key == "seqikkey") {
            // "seqikkey <frame> <tx ty tz> <rx ry rz> <px py pz> <weight> <interp> [handles 4]"
            if (!out.sequence.ik.empty()) {
                float v[12];
                if (ParseFloats(rest, v, 12)) {
                    RuntimeSeqIkKey k;
                    k.frame = static_cast<int>(v[0]);
                    for (int i = 0; i < 3; ++i) k.target[i] = v[1 + i];
                    for (int i = 0; i < 3; ++i) k.rot[i] = v[4 + i];
                    for (int i = 0; i < 3; ++i) k.pole[i] = v[7 + i];
                    k.weight = v[10];
                    k.interp = static_cast<int>(v[11]);
                    if (k.interp == 2) {
                        float h[4];
                        if (ParseFloats(rest, h, 4)) {
                            k.out_df = h[0]; k.out_dv = h[1];
                            k.in_df = h[2]; k.in_dv = h[3];
                        }
                    }
                    out.sequence.ik.back().keys.push_back(k);
                }
            }
            continue;
        }
        if (key == "animbind") {
            // "animbind \"<rigEntity>\" \"<joint|alias>\" \"<boundEntity>\""
            const auto q = ParseAllQuoted(rest);
            RuntimeSeqBindRow r;
            if (q.size() >= 3) {
                r.rig_entity = q[0];
                r.joint = q[1];
                r.bound_entity = q[2];
            }
            if (r.rig_entity.empty() || r.joint.empty() || r.bound_entity.empty()) {
                std::fprintf(stderr, "[player] animbind row missing quoted fields\n");
                continue;
            }
            out.sequence.binds.push_back(std::move(r));
            continue;
        }
        if (key == "animrig") {
            // "animrig \"<entity>\" \"<prig.json 相对路径>\""
            const auto q = ParseAllQuoted(rest);
            RuntimeSeqRigRow r;
            if (q.size() >= 2) {
                r.entity = q[0];
                r.profile_path = q[1];
            }
            if (r.entity.empty() || r.profile_path.empty()) {
                std::fprintf(stderr, "[player] animrig row missing quoted fields\n");
                continue;
            }
            out.sequence.rigs.push_back(std::move(r));
            continue;
        }

        if (key == "tex_material") {
            std::istringstream row(rest);
            std::int64_t material;
            int role;
            std::string raw, extra;
            if (!in_entity || !(row >> material >> role >> std::ws) || material < 0 || material >= kInvalidEntityId ||
                role < 0 || role >= int(kMaxTextureSlots) || row.peek() != '"' ||
                !(row >> std::quoted(raw)) || raw.empty() || row >> extra ||
                !current.material_textures[std::uint32_t(material)][role].empty()) {
                std::fprintf(stderr, "[player] line %d: invalid or duplicate tex_material for '%s'\n",
                             line_no, current.name.c_str());
                std::fclose(f);
                return false;
            }
            // Portable dependencies stay relative to their own package, even when a prefab
            // is expanded into another scene. Never substitute a same-named project asset.
            const auto relative = std::filesystem::u8path(raw).lexically_normal();
            std::error_code ec;
            const auto file = std::filesystem::absolute(std::filesystem::path(path).parent_path() / relative, ec);
            if (ec || relative.has_root_path() || *relative.begin() == ".." || !std::filesystem::is_regular_file(file, ec)) {
                std::fprintf(stderr, "[player] line %d: missing or invalid tex_material dependency: %s\n", line_no, raw.c_str());
                std::fclose(f);
                return false;
            }
            current.material_textures[std::uint32_t(material)][role] = file.string();
            continue;
        }
        if (!in_entity) continue;
        if (key == "name") current.name = ParseQuoted(rest);
        else if (key == "identity") current.identity = Trim(rest);
        else if (key == "cross_ref") {
            std::istringstream tokens(rest);
            std::string extra;
            if (!(tokens >> current.reference_scene >> current.reference_entity) || tokens >> extra) {
                std::fclose(f); return false;
            }
        }
        else if (key == "transform_parent") current.transform_parent = Trim(rest);
        else if (key == "pos") ParseFloats(rest, current.pos, 3);
        else if (key == "rot") ParseFloats(rest, current.rot, 3);
        else if (key == "scl") ParseFloats(rest, current.scl, 3);
        else if (key == "mesh") current.mesh_path = ParseQuoted(rest);
        else if (key == "tex") {
            has_tex = true;
            // "tex <slot> \"<path>\"" — v2 材质槽位行；槽位越界静默忽略
            // （未来扩展槽位对旧 player 无害）。
            const long slot = std::strtol(rest.c_str(), nullptr, 10);
            const auto quote = rest.find('"');
            if (slot >= 0 && slot < static_cast<long>(kMaxTextureSlots) &&
                quote != std::string::npos) {
                current.tex_paths[slot] = ParseQuoted(rest.substr(quote));
            }
        }
        else if (key == "builtin") {
            // v2：`builtin <sphere|box|plane|capsule>` — 内置几何（无资产），
            // 注入期 ProceduralMeshCreate 现场生成（release S1）。
            current.builtin = Trim(rest);
        }
        else if (key == "script") {
            // v2：`script "<路径>"` — 实体挂的 .lua（scripting S1）。
            current.script_path = ParseQuoted(rest);
        }
        else if (key == "param") {
            // v2：`param <key> "<value>"` — 键为无引号 token，值为引号串。
            const auto key_end = rest.find(' ');
            if (key_end != std::string::npos) {
                current.script_params.emplace_back(
                    rest.substr(0, key_end), ParseQuoted(rest.substr(key_end + 1)));
            }
        }
        else if (key == "collider") {
            // "collider <shape> <hx hy hz> <ox oy oz> <trigger> <layer>"（9 值；offset 恒 0 预留）
            float v[9];
            if (ParseFloats(rest, v, 9)) {
                current.has_collider = true;
                current.collider_shape = static_cast<std::uint32_t>(v[0]);
                current.collider_half[0] = v[1]; current.collider_half[1] = v[2]; current.collider_half[2] = v[3];
                current.collider_trigger = v[7] != 0.f;
                current.collider_layer = static_cast<std::uint32_t>(v[8]);
            }
        }
        else if (key == "rigidbody") {
            // "rigidbody <mode> <mass> <restitution> <friction> <vx vy vz>"
            float v[7];
            if (ParseFloats(rest, v, 7)) {
                current.has_rigidbody = true;
                current.rb_mode = static_cast<std::uint32_t>(v[0]);
                current.rb_mass = v[1]; current.rb_restitution = v[2]; current.rb_friction = v[3];
                current.rb_velocity[0] = v[4]; current.rb_velocity[1] = v[5]; current.rb_velocity[2] = v[6];
            }
        }
        else if (key == "softbody") {
            // softbody <nx ny width height density rest_plane fix_flags
            //          damping friction vradius gfactor iters wx wy wz>
            float v[15];
            if (ParseFloats(rest, v, 15)) {
                current.has_softbody = true;
                current.soft_nx = static_cast<std::uint32_t>(v[0]);
                current.soft_ny = static_cast<std::uint32_t>(v[1]);
                current.soft_width = v[2]; current.soft_height = v[3];
                current.soft_density = v[4];
                current.soft_rest_plane = static_cast<std::uint32_t>(v[5]);
                current.soft_fix_flags = static_cast<std::uint32_t>(v[6]);
                current.soft_damping = v[7]; current.soft_friction = v[8];
                current.soft_vradius = v[9]; current.soft_gfactor = v[10];
                current.soft_iterations = static_cast<std::uint32_t>(v[11]);
                current.soft_wind[0] = v[12]; current.soft_wind[1] = v[13]; current.soft_wind[2] = v[14];
            }
        }
        else if (key == "soft_fallback") {
            // soft_fallback <policy> — A04 explicit marker; optional after softbody.
            float v[1];
            if (ParseFloats(rest, v, 1))
                current.soft_fallback_policy = static_cast<std::uint32_t>(v[0]);
        }
        else if (key == "audio") {
            // "audio \"<路径>\" <volume> <loop> <autoplay>"——缺省 1/0/1。
            current.audio_path = ParseQuoted(rest);
            const auto close = rest.rfind('"');
            float v[4] = {1.f, 0.f, 1.f, 0.f};
            if (close != std::string::npos && close + 1 < rest.length()) {
                // S1 三值 + S2 可选第 4 值 spatial（按实际个数解析）
                const auto tail = rest.substr(close + 1);
                float tmp[4] = {1.f, 0.f, 1.f, 0.f};
                int got = 0;
                std::istringstream iss(tail);
                for (int k = 0; k < 4; ++k)
                    if (iss >> tmp[k]) ++got; else break;
                for (int k = 0; k < 4; ++k) v[k] = tmp[k];
            }
            current.audio_volume = v[0];
            current.audio_loop = v[1] != 0.f;
            current.audio_autoplay = v[2] != 0.f;
            current.audio_spatial = v[3] != 0.f;
        }
        else if (key == "audiogroup") {
            // audio S2：`audiogroup "<name>"`——该实体音源所属混音分组
            current.audio_group = ParseQuoted(rest);
        }
        else if (key == "pfx") {
            // "pfx \"<路径>\""——ParticleFX 发射器资产
            current.pfx_path = ParseQuoted(rest);
        }
        else if (key == "character") {
            // "character <radius> <height> <speed> <mass>"（缺省质量 80）
            float v[4];
            if (ParseFloats(rest, v, 4)) {
                current.has_character = v[0] > 0.f && v[1] > 0.f && v[2] > 0.f && v[3] > 0.f;
                current.char_radius = v[0]; current.char_height = v[1];
                current.char_speed = v[2]; current.char_mass = v[3];
            }
        }
        else if (key == "navagent") {
            // ai-navigation S1："navagent <radius> <height> <speed>"
            float v[3];
            if (ParseFloats(rest, v, 3) && v[0] > 0.f && v[1] > 0.f) {
                current.has_navagent = true;
                current.nav_radius = v[0];
                current.nav_height = v[1];
                current.nav_speed = v[2] > 0.f ? v[2] : 2.f;
            }
        }
        else if (key == "animation") {
            // character-animation S1：`animation "<skel>" "<clip>" <clipIndex> <speed> <loop>`
            // 路径支持引号形式（与 script 行一致）或裸 token；引号时走 ParseQuoted。
            std::string skel, clip;
            std::uint32_t clip_index{};
            float speed{};
            int loop{};
            bool ok = false;
            if (!rest.empty() && rest.front() == '"') {
                // 第一个引号段 = skel 路径；数值流从第二个引号段之后开始
                //（此前直接对整行 >> 会让 clip 吃掉 skel token、clip_index
                // 解析到第二个引号路径而失败）。
                const size_t first_q{ rest.find('"') };
                const size_t second_q{ rest.find('"', first_q + 1) };
                if (first_q != std::string::npos && second_q != std::string::npos) {
                    skel = rest.substr(first_q + 1, second_q - first_q - 1);
                    const std::string remainder{ Trim(rest.substr(second_q + 1)) };
                    std::istringstream row(remainder);
                    ok = bool(row >> clip >> clip_index >> speed >> loop);
                    if (ok && !clip.empty() && clip.front() == '"') {
                        clip = ParseQuoted(remainder);
                    }
                }
            } else {
                std::istringstream row(rest);
                ok = bool(row >> skel >> clip >> clip_index >> speed >> loop);
            }
            if (ok && !skel.empty() && !clip.empty() && (loop == 0 || loop == 1)) {
                current.anim_skeleton_path = skel;
                current.anim_clip_path = clip;
                current.anim_clip_index = clip_index;
                current.anim_speed = speed;
                current.anim_loop = loop != 0;
                current.has_animation = true;
            } else {
                std::fprintf(stderr, "[player] line %d: invalid animation record for '%s'\n",
                             line_no, current.name.c_str());
                std::fclose(f);
                return false;
            }
        }
        else if (key == "light") {
            std::istringstream row(rest);
            int enabled{};
            bool valid = bool(row >> current.light_type >> current.light_intensity
                >> current.light_color[0] >> current.light_color[1] >> current.light_color[2]
                >> current.light_range >> current.light_umbra >> current.light_penumbra >> enabled)
                && current.light_type <= static_cast<std::uint32_t>(LightKind::Rectangle);
            std::string version;
            int cast_shadow{}, photometric{};
            if (valid && current.light_type == static_cast<std::uint32_t>(LightKind::Rectangle)) {
                int two_sided{}, nits{};
                valid = bool(row >> version >> cast_shadow >> current.light_width >> current.light_height >> two_sided >> nits)
                    && (version == "v3_rect" || version == "v4_rect_mesh") && std::isfinite(current.light_width) && current.light_width > 0.f
                    && std::isfinite(current.light_height) && current.light_height > 0.f
                    && (two_sided == 0 || two_sided == 1) && (nits == 0 || nits == 1);
                current.light_uses_entity_mesh = version == "v4_rect_mesh";
                current.light_two_sided = two_sided != 0;
                current.light_nits = nits != 0;
                photometric = 1;
            } else if (valid && row >> version) {
                current.light_uses_entity_mesh = version == "v5_point_mesh" &&
                    current.light_type == static_cast<std::uint32_t>(LightKind::Point);
                valid = (version == "v2_rad_half" || current.light_uses_entity_mesh) && bool(row >> cast_shadow >> photometric)
                    && (photometric == 0 || photometric == 1);
            }
            std::string extra;
            valid = valid && (cast_shadow == 0 || cast_shadow == 1) && !(row >> extra);
            if (!valid) {
                std::fprintf(stderr, "[player] line %d: invalid light record for '%s'\n", line_no, current.name.c_str());
                std::fclose(f);
                return false;
            }
            current.has_light = true;
            current.light_enabled = enabled != 0;
            current.light_cast_shadow = cast_shadow != 0;
            current.light_photometric = photometric != 0;
        } else if (key == "player_init") {
            current.player_init = true;
        } else if (key == "camera") {
            float v[5];
            if (ParseFloats(rest, v, 5)) {
                current.has_camera = true;
                current.camera_projection = static_cast<std::uint32_t>(v[0]);
                current.camera_fov_deg = v[1];
                current.camera_near = v[2];
                current.camera_far = v[3];
                current.camera_is_main = v[4] != 0.f;
            }
        }
        // ---- gameplay S1：状态机/触发器行（错误定位到契约行）----
        else if (key == "statemachine") {
            if (current.sm_open) {
                std::fprintf(stderr, "[player] line %d: statemachine already open (entity '%s')\n",
                             line_no, current.name.c_str());
            } else if (current.has_machine) {
                std::fprintf(stderr, "[player] line %d: duplicate statemachine (entity '%s')\n",
                             line_no, current.name.c_str());
            } else {
                current.sm_open = true;
                current.sm_initial = Trim(rest);
            }
        } else if (key == "smstate") {
            if (!current.sm_open) {
                std::fprintf(stderr, "[player] line %d: smstate outside statemachine block\n", line_no);
            } else {
                current.sm_states.push_back(Trim(rest));
            }
        } else if (key == "smtrans") {
            if (!current.sm_open) {
                std::fprintf(stderr, "[player] line %d: smtrans outside statemachine block\n", line_no);
            } else {
                std::istringstream iss(rest);
                std::string from, to, event, manual_tok;
                iss >> from >> to >> event >> manual_tok;   // event/manual 可缺省；"-" = 不发事件
                if (from.empty() || to.empty()) {
                    std::fprintf(stderr, "[player] line %d: smtrans needs <from> <to> [event|-] [manual]\n", line_no);
                } else {
                    current.sm_trans.push_back({ from, to, event == "-" ? "" : event,
                                                 manual_tok == "manual" ? "manual" : "" });
                }
            }
        } else if (key == "smguard") {
            if (!current.sm_open) {
                std::fprintf(stderr, "[player] line %d: smguard outside statemachine block\n", line_no);
            } else {
                std::istringstream iss(rest);
                std::uint32_t idx = 0;
                std::string idx_tok, pred_text;
                iss >> idx_tok >> pred_text;
                if (idx_tok.empty() || pred_text.empty()) {
                    std::fprintf(stderr, "[player] line %d: smguard needs <transIdx> <predicate...>\n", line_no);
                } else {
                    idx = static_cast<std::uint32_t>(std::strtoul(idx_tok.c_str(), nullptr, 10));
                    pred_text = Trim(rest.substr(rest.find(pred_text, idx_tok.size())));
                    PlayerGameplayPredicate pred;
                    std::string err;
                    if (!ParseGameplayPredicate(pred_text, pred, err))
                        std::fprintf(stderr, "[player] line %d: smguard %s\n", line_no, err.c_str());
                    else
                        current.sm_guards.push_back({ idx, pred });
                }
            }
        } else if (key == "smtrigger") {
            // `smtrigger <once|refire> <event> <predicate...>`（机器块外）
            if (current.sm_open) {
                std::fprintf(stderr, "[player] line %d: smtrigger inside statemachine block "
                             "(triggers are standalone)\n", line_no);
            } else {
                std::istringstream iss(rest);
                std::string mode_tok, event, first;
                iss >> mode_tok >> event >> first;
                if (mode_tok.empty() || event.empty() || first.empty()) {
                    std::fprintf(stderr, "[player] line %d: smtrigger needs <once|refire> <event> <predicate...>\n", line_no);
                } else {
                    const std::uint32_t mode = mode_tok == "refire" ? 1u : 0u;
                    const std::string pred_text = Trim(rest.substr(rest.find(first, mode_tok.size() + event.size())));
                    PlayerGameplayPredicate pred;
                    std::string err;
                    if (!ParseGameplayPredicate(pred_text, pred, err))
                        std::fprintf(stderr, "[player] line %d: smtrigger %s\n", line_no, err.c_str());
                    else
                        current.sm_triggers.push_back({ pred, { event, mode } });
                }
            }
        } else if (key == "smend") {
            if (!current.sm_open) {
                std::fprintf(stderr, "[player] line %d: smend without statemachine\n", line_no);
            } else {
                current.sm_open = false;
                current.has_machine = true;
            }
        }
        // ---- gameplay S2：任务块 ----
        else if (key == "task") {
            if (current.task_open) {
                std::fprintf(stderr, "[player] line %d: task block already open\n", line_no);
            } else {
                current.task_open = true;
                current.task_cur = RuntimeEntity::SmTask{};
                current.task_cur.id = Trim(rest);
            }
        } else if (key == "taskcond") {
            // `taskcond <complete|fail> <predicate...>`
            if (!current.task_open) {
                std::fprintf(stderr, "[player] line %d: taskcond outside task block\n", line_no);
            } else {
                std::istringstream iss(rest);
                std::string kind_tok, first;
                iss >> kind_tok >> first;
                if (kind_tok.empty() || first.empty()) {
                    std::fprintf(stderr, "[player] line %d: taskcond needs <complete|fail> <predicate...>\n", line_no);
                } else {
                    const std::uint8_t kind = kind_tok == "fail" ? 1u : 0u;
                    const std::string pred_text = Trim(rest.substr(rest.find(first, kind_tok.size())));
                    PlayerGameplayPredicate pred;
                    std::string err;
                    if (!ParseGameplayPredicate(pred_text, pred, err))
                        std::fprintf(stderr, "[player] line %d: taskcond %s\n", line_no, err.c_str());
                    else
                        current.task_cur.conds.push_back({ kind, pred });
                }
            }
        } else if (key == "taskend") {
            if (!current.task_open) {
                std::fprintf(stderr, "[player] line %d: taskend without task\n", line_no);
            } else {
                current.task_open = false;
                current.sm_tasks.push_back(current.task_cur);
                current.task_cur = RuntimeEntity::SmTask{};
            }
        }
    }
    std::fclose(f);

    if (format_version == 3 && !out.neural_model) {
        std::fprintf(stderr, "[player] scene v3 requires a validated neural model dependency\n");
        return false;
    }

    std::stable_sort(out.sequence.events.begin(), out.sequence.events.end(),
        [](const RuntimeSeqEvent& a, const RuntimeSeqEvent& b) { return a.frame < b.frame; });
    if (out.entities.empty()) {
        // 空场景也允许运行（用户可能想看 GI 环境光/天空盒），但留痕。
        std::fprintf(stderr, "[player] scene package has no entities: %s\n", path.c_str());
    }
    return true;
}

// v2 包内路径规则：绝对路径直用；相对路径先按包文件所在目录解析（portable
// 包的 _assets/… 即此形态，目录整体可搬移），不存在再按包位置反推项目根
// （包位于 <proj>/.Primal/runtime/…，三级上溯）。v1 包的 mesh 行本就是
// 绝对路径，同样命中"绝对直用"分支。
std::string ResolveAssetPath(const std::string& raw, const std::string& package_path)
{
    if (raw.empty() || raw.front() == '/') return raw;
    std::filesystem::path pkg(package_path);
    const auto beside = (pkg.parent_path() / std::filesystem::path(raw)).lexically_normal();
    std::error_code ec;
    if (std::filesystem::exists(beside, ec) || ec) return beside.string();
    const auto root = pkg.parent_path().parent_path().parent_path();
    return (root / std::filesystem::path(raw)).lexically_normal().string();
}

// builtin <name> → ProceduralMeshCreate 类型码 + 参数（与编辑器
// SceneRuntimeSynchronizer.EnsureBuiltinGeometry 同一张表；mesh type 枚举
// 见 EngineDLL/ProceduralMeshAPI.cpp：0=Sphere 3=Box 9=Plane 5=Capsule）。
bool ResolveBuiltinMesh(const std::string& name, std::uint32_t& out_type,
                        float (&out_params)[4], std::uint32_t& out_count)
{
    if (name == "sphere") {
        out_type = 0; out_params[0]=0.5f; out_params[1]=24.f; out_params[2]=16.f; out_count=3;
    } else if (name == "box") {
        out_type = 3; out_params[0]=1.f; out_params[1]=1.f; out_params[2]=1.f; out_count=3;
    } else if (name == "plane") {
        out_type = 9; out_params[0]=2.f; out_params[1]=2.f; out_params[2]=1.f; out_params[3]=1.f; out_count=4;
    } else if (name == "capsule") {
        out_type = 5; out_params[0]=0.5f; out_params[1]=1.f; out_params[2]=20.f; out_params[3]=8.f; out_count=4;
    } else {
        return false;
    }
    return true;
}

// deg 单位契约与编辑器 SceneRuntimeSynchronizer 一致：CreateCamera 的 fov 传
// degrees/180；灯光半角沿用包内弧度。
// 实体分两路：带网格的走 PipelineRegisterMeshEntity（注册即建实体），灯光/
// 相机/空实体走 CreateEntity + AddEntityLight。相机组件不在此挂——由调用方
// 对最终选中的相机实体调一次 CreateCamera 拿渲染用 camera slot。
// sequence S1：序列轨 → 引擎实体绑定结果（InjectScene 填，主循环消费；
// 0xFFFFFFFF = 目标不在场景，该轨跳过）。
static std::vector<std::uint32_t> g_seq_prop_entity;
// pfx：（引擎实体 id, 发射器 id）——主循环定期打印首个发射器统计
static std::vector<std::pair<std::uint32_t, std::uint32_t>> g_pfx_emitters;

// physics S2：活动关节（id + 显示名）——主循环定期打印状态（E2E 断言用）
static std::vector<std::pair<std::uint64_t, std::string>> g_scene_joints;

// audio S2：空间声源登记（voice_index 对应 PlayerAudioPlaySpatial 的注册序）
struct AudioVoiceInfo
{
    int voice_index = -1;
    std::uint32_t entity = kInvalidEntityId;
    float x = 0, y = 0, z = 0;
    float volume = 1.f;
    std::string group;
    float last_gain = 0.f;
    float last_pan = 0.f;
};
static std::vector<AudioVoiceInfo> g_audio_voices_info;

// audio S2：宿主播放回调（AudioPlay → 此处 → 平台 AVAudioPlayer 桥）。
// 捕获式 lambda 不能转 C 函数指针——用全局包路径。
// R16-B：播放桥（player_window.mm）只在 Apple 编译——无窗口平台回调
// 返回 0（"只解码不发声"，与下方 autoplay 注释的无窗口语义一致，fail-closed）。
static std::string g_audio_scene_path;
static std::uint32_t PlayerHostAudioPlay(const char* raw_path, float gain, float pan,
                                         std::uint32_t loop)
{
#if defined(PRIMAL_PLAYER_WINDOW)
    const std::string abs = ResolveAssetPath(raw_path, g_audio_scene_path);
    return PlayerAudioPlaySpatial(abs.c_str(), gain, pan, loop ? 1 : 0) ? 1u : 0u;
#else
    (void)raw_path; (void)gain; (void)pan; (void)loop;
    return 0u;
#endif
}
static std::vector<std::uint32_t> g_seq_pos_entity;

// character-animation T2.2：FK/IK 轨目标（rig 实体 + 解析后的关节/链索引）
static std::vector<std::uint32_t> g_seq_fk_entity;
static std::vector<std::uint32_t> g_seq_fk_joint;
static std::vector<std::uint32_t> g_seq_ik_entity;
static std::vector<std::uint32_t> g_seq_ik_chain;
// 首个 animbind 目标实体（E2E 断言打印用）
static std::uint32_t g_fk_trace_entity = 0xFFFFFFFFu;

// 实体名（或 @identity）→ RuntimeEntity（与既有 seq 轨解析同语义）
static const RuntimeEntity* FindPlayerEntity(const RuntimeScene& scene, const std::string& name)
{
    for (const auto& e : scene.entities)
        if (e.name == name || (!e.identity.empty() && name == "@" + e.identity)) return &e;
    return nullptr;
}

// The first committed step samples frame zero. Authored frame rate and
// duration determine later samples even when a presentation covers several steps.
void ApplySequenceStep(const RuntimeScene& scene, std::uint64_t logic_index, int& previous_frame)
{
    if (scene.sequence.empty()) return;
    constexpr auto hz = prism::simulation::RuntimeClock::Frequency;
    const auto fps = static_cast<std::uint64_t>((std::max)(1, scene.sequence.fps));
    const auto last_frame = static_cast<std::uint64_t>((std::max)(1, scene.sequence.duration) - 1);
    const auto end_step = (last_frame * hz + fps - 1) / fps;
    const int seq_f = static_cast<int>(logic_index >= end_step ? last_frame : logic_index * fps / hz);
    if (previous_frame >= 0 && seq_f > previous_frame) {
        for (const auto& event : scene.sequence.events) {
            if (event.frame > previous_frame && event.frame <= seq_f)
                std::printf("seq event %s@%d\n", event.name.c_str(), event.frame);
        }
    }
    const auto eval_scalar = [seq_f](const std::vector<RuntimeSeqKey>& keys) -> float {
        if (keys.empty()) return 0.f;
        std::size_t lo = 0;
        while (lo + 1 < keys.size() && keys[lo + 1].frame <= seq_f) ++lo;
        const RuntimeSeqKey& left = keys[lo];
        if (lo == keys.size() - 1 || seq_f < keys[0].frame || left.interp == 1)
            return left.value;
        const RuntimeSeqKey& right = keys[lo + 1];
        if (right.frame == left.frame) return left.value;
        const float t = static_cast<float>(seq_f - left.frame)
                      / static_cast<float>(right.frame - left.frame);
        return left.value + (right.value - left.value) * t;
    };
    for (std::size_t i = 0; i < scene.sequence.props.size(); ++i) {
        const auto& t = scene.sequence.props[i];
        if (i >= g_seq_prop_entity.size()
            || g_seq_prop_entity[i] == 0xFFFFFFFFu || t.keys.empty()) continue;
        const float v = eval_scalar(t.keys);
        if (t.component == "light" && t.property == "intensity")
            SetEntityLightIntensity(g_seq_prop_entity[i], v);
    }
    const auto eval_pos9 = [&scene](std::size_t i, int f, float (&out9)[9]) {
        const auto& keys = scene.sequence.positions[i].keys;
        std::size_t lo = 0;
        while (lo + 1 < keys.size() && keys[lo + 1].frame <= f) ++lo;
        const RuntimeSeqPosKey& left = keys[lo];
        for (int k = 0; k < 9; ++k) out9[k] = left.v[k];
        if (lo + 1 < keys.size() && f >= keys[0].frame && left.interp == 0
            && keys[lo + 1].frame > left.frame) {
            const RuntimeSeqPosKey& right = keys[lo + 1];
            const float tt = static_cast<float>(f - left.frame)
                           / static_cast<float>(right.frame - left.frame);
            for (int k = 0; k < 9; ++k)
                out9[k] = left.v[k] + (right.v[k] - left.v[k]) * tt;
        }
    };
    for (std::size_t i = 0; i < scene.sequence.positions.size(); ++i) {
        const auto& t = scene.sequence.positions[i];
        if (i >= g_seq_pos_entity.size()
            || g_seq_pos_entity[i] == 0xFFFFFFFFu || t.keys.empty()) continue;
        float out9[9];
        eval_pos9(i, seq_f, out9);
        SetEntityLocalTransform(g_seq_pos_entity[i], &out9[0], &out9[3], &out9[6]);
    }

    // ---- character-animation T2.2：FK/IK 姿态直通（逐帧绝对态：清槽 →
    // 下发 → 求值写回；与编辑器 SequenceDriver.ApplyFrame 同序）。Bezier
    // 与 SequenceEvaluator 同一浮点运算序（固定 32 次二分）。 ----
    const auto bezier_t = [](int f0, int f1, float out_df, float in_df, int f) -> float {
        const float span = static_cast<float>(f1 - f0);
        if (span <= 0.f) return 0.f;
        float c1x = static_cast<float>(f0) + out_df;
        float c2x = static_cast<float>(f1) + in_df;
        c1x = (std::min)((std::max)(c1x, static_cast<float>(f0)), static_cast<float>(f1));
        c2x = (std::min)((std::max)(c2x, static_cast<float>(f0)), static_cast<float>(f1));
        const float target = static_cast<float>(f);
        float lo = 0.f, hi = 1.f, t = 0.5f;
        for (int i = 0; i < 32; ++i) {
            t = (lo + hi) * 0.5f;
            const float u = 1.f - t;
            const float x = u * u * u * static_cast<float>(f0)
                          + 3.f * u * u * t * c1x
                          + 3.f * u * t * t * c2x
                          + t * t * t * static_cast<float>(f1);
            if (x < target) lo = t; else hi = t;
        }
        return t;
    };
    const auto bezier_v = [](float v0, float v1, float c1v, float c2v, float t) -> float {
        const float u = 1.f - t;
        return u * u * u * v0 + 3.f * u * u * t * c1v + 3.f * u * t * t * c2v + t * t * t * v1;
    };
    const auto sample_comp = [&](const RuntimeSeqFkKey& left, const RuntimeSeqFkKey& right,
                                 const float* lv, const float* rv, int idx,
                                 float (&out)[3], int (&at)[3]) {
        // interp: 0=linear 1=constant 2=bezier；每分量共享同一段参数
        if (left.interp == 1) {
            for (int k = 0; k < 3; ++k) { out[k] = lv[k]; at[k] = left.anim_trans; }
            return;
        }
        if (left.interp == 2) {
            const float t = bezier_t(left.frame, right.frame, left.out_df, right.in_df, seq_f);
            for (int k = 0; k < 3; ++k) {
                const float c1v = lv[k] + left.out_dv;
                const float c2v = rv[k] + right.in_dv;
                out[k] = bezier_v(lv[k], rv[k], c1v, c2v, t);
                at[k] = left.anim_trans;
            }
            return;
        }
        if (right.frame == left.frame) {
            for (int k = 0; k < 3; ++k) { out[k] = lv[k]; at[k] = left.anim_trans; }
            return;
        }
        const float tt = static_cast<float>(seq_f - left.frame)
                       / static_cast<float>(right.frame - left.frame);
        for (int k = 0; k < 3; ++k) {
            out[k] = lv[k] + (rv[k] - lv[k]) * tt;
            at[k] = left.anim_trans;
        }
    };
    const std::size_t fk_count = scene.sequence.fk.size();
    if (fk_count > 0) {
        // 清槽（去重实体；姿态是逐帧绝对态，残留槽污染下一帧）
        for (std::size_t i = 0; i < fk_count; ++i) {
            if (i >= g_seq_fk_entity.size() || g_seq_fk_entity[i] == 0xFFFFFFFFu) continue;
            bool seen = false;
            for (std::size_t j = 0; j < i; ++j)
                if (g_seq_fk_entity[j] == g_seq_fk_entity[i]) { seen = true; break; }
            if (!seen) ClearEntitySequencePoses(g_seq_fk_entity[i]);
        }
        for (std::size_t i = 0; i < fk_count; ++i) {
            const auto& t = scene.sequence.fk[i];
            if (i >= g_seq_fk_entity.size() || g_seq_fk_entity[i] == 0xFFFFFFFFu
                || t.keys.empty() || i >= g_seq_fk_joint.size()
                || g_seq_fk_joint[i] == 0xFFFFFFFFu) continue;
            std::size_t lo = 0;
            while (lo + 1 < t.keys.size() && t.keys[lo + 1].frame <= seq_f) ++lo;
            const RuntimeSeqFkKey& left = t.keys[lo];
            const RuntimeSeqFkKey* right = lo + 1 < t.keys.size() ? &t.keys[lo + 1] : &t.keys[lo];
            float r[3], tr[3];
            int at_r[3] = {0, 0, 0}, at_t[3] = {0, 0, 0};
            sample_comp(left, *right, left.r, right->r, 0, r, at_r);
            sample_comp(left, *right, left.t, right->t, 0, tr, at_t);
            // 旋转/平移分别按各自键的 anim_trans 下发（update_translation
            // = 两槽任一动画平移即覆盖——单槽接口按或语义）
            const std::uint32_t ut = (at_r[0] || at_t[0]) ? 1u : 0u;
            SetEntitySequenceJointPose(g_seq_fk_entity[i], g_seq_fk_joint[i], r, tr, ut);
        }
        std::vector<std::uint32_t> evaluated;
        for (std::size_t i = 0; i < fk_count; ++i) {
            if (i >= g_seq_fk_entity.size() || g_seq_fk_entity[i] == 0xFFFFFFFFu) continue;
            if (std::find(evaluated.begin(), evaluated.end(), g_seq_fk_entity[i]) != evaluated.end()) continue;
            evaluated.push_back(g_seq_fk_entity[i]);
            EntityEvaluateSequencePose(g_seq_fk_entity[i], 1);
        }
    }
    const std::size_t ik_count = scene.sequence.ik.size();
    if (ik_count > 0) {
        for (std::size_t i = 0; i < ik_count; ++i) {
            const auto& t = scene.sequence.ik[i];
            if (i >= g_seq_ik_entity.size() || g_seq_ik_entity[i] == 0xFFFFFFFFu
                || t.keys.empty() || i >= g_seq_ik_chain.size()
                || g_seq_ik_chain[i] == 0xFFFFFFFFu) continue;
            std::size_t lo = 0;
            while (lo + 1 < t.keys.size() && t.keys[lo + 1].frame <= seq_f) ++lo;
            const RuntimeSeqIkKey& left = t.keys[lo];
            const RuntimeSeqIkKey* right = lo + 1 < t.keys.size() ? &t.keys[lo + 1] : &t.keys[lo];
            float target[3], pole[3], weight;
            const bool blend = left.interp == 0 && right->frame > left.frame
                             && seq_f >= t.keys[0].frame;
            if (blend) {
                const float tt = static_cast<float>(seq_f - left.frame)
                               / static_cast<float>(right->frame - left.frame);
                for (int k = 0; k < 3; ++k) {
                    target[k] = left.target[k] + (right->target[k] - left.target[k]) * tt;
                    pole[k] = left.pole[k] + (right->pole[k] - left.pole[k]) * tt;
                }
                weight = left.weight + (right->weight - left.weight) * tt;
            } else {
                for (int k = 0; k < 3; ++k) { target[k] = left.target[k]; pole[k] = left.pole[k]; }
                weight = left.weight;
            }
            weight = (std::min)(1.f, (std::max)(0.f, weight));
            SetEntityIkTarget(g_seq_ik_entity[i], g_seq_ik_chain[i], target, pole, weight,
                              weight > 0.f ? 1u : 0u);
            EntityEvaluateSequencePose(g_seq_ik_entity[i], 1);
        }
    }
    if (seq_f != previous_frame && seq_f % 15 == 0) {
        std::string sample;
        for (std::size_t i = 0; i < scene.sequence.props.size(); ++i) {
            const auto& t = scene.sequence.props[i];
            if (i >= g_seq_prop_entity.size()
                || g_seq_prop_entity[i] == 0xFFFFFFFFu || t.keys.empty()) continue;
            sample += " " + t.component + "." + t.property + "="
                    + std::to_string(eval_scalar(t.keys));
        }
        for (std::size_t i = 0; i < scene.sequence.positions.size(); ++i) {
            const auto& t = scene.sequence.positions[i];
            if (i >= g_seq_pos_entity.size()
                || g_seq_pos_entity[i] == 0xFFFFFFFFu || t.keys.empty()) continue;
            // 采样插值后的 y（E2E 断言位移用——与实际写入实体的值同源）
            float out9[9];
            eval_pos9(i, seq_f, out9);
            sample += " pos.y=" + std::to_string(out9[1]);
        }
        std::printf("seq f=%d%s\n", seq_f, sample.c_str());
        // character-animation T2.2：首个 animbind 目标实体的世界位置
        //（FK/IK 求值写回结果——E2E 断言与解析 oracle 对账用）
        if (g_fk_trace_entity != 0xFFFFFFFFu) {
            float p[3], rr[3], sc[3];
            GetEntityTransform(g_fk_trace_entity, p, rr, sc);
            std::printf("seq fk pos=%f,%f,%f\n", p[0], p[1], p[2]);
        }
    }
    previous_frame = seq_f;
}

#if defined(PRIMAL_PLAYER_WINDOW)
struct FlyCameraControls {
    float speed = 4.f;
    float yaw = 0.f;

    void Apply(std::uint32_t entity, const PlayerInputState& input, float dt,
               int forward, int right, int up, bool fast)
    {
        if (input.scroll_dy)
            speed = std::clamp(speed * std::exp(-input.scroll_dy * 0.05f), 0.5f, 50.f);

        constexpr float radians = 3.14159265f / 180.f;
        const auto held = [&](unsigned key) { return int((input.keys & key) != 0); };
        const float yaw_delta = radians * (0.15f * input.look_dx
            + 120.f * dt * (held(kPlayerKeyRightArrow) - held(kPlayerKeyLeftArrow)));
        const float pitch_delta = radians * (0.15f * input.look_dy
            + 120.f * dt * (held(kPlayerKeyUpArrow) - held(kPlayerKeyDownArrow)));
        const bool looking = yaw_delta != 0.f || pitch_delta != 0.f;
        const bool moving = dt > 0.f && (forward || right || up);
        if (!moving && !looking) return;

        // The runtime camera may also be authored or scripted. Begin each
        // manipulation from the current world pose and write only changed fields.
        float pos[3]{}, rotation[3]{}, direction[3]{};
        if (!GetEntityOrientation(entity, direction)) return;
        yaw = std::atan2(direction[0], direction[2]) + yaw_delta;
        if (looking) {
            const float pitch = std::atan2(-direction[1], std::hypot(direction[0], direction[2]));
            rotation[0] = std::clamp(pitch + pitch_delta, -89.f * radians, 89.f * radians);
            rotation[1] = yaw;
        }
        if (moving) {
            GetEntityTransform(entity, pos, nullptr, nullptr);
            const float distance = dt * speed * (fast ? 3.f : 1.f);
            const float fx = std::sin(yaw), fz = std::cos(yaw);
            pos[0] += distance * (forward * fx + right * fz);
            pos[1] += distance * up;
            pos[2] += distance * (forward * fz - right * fx);
        }
        SetEntityTransform(entity, moving ? pos : nullptr, looking ? rotation : nullptr, nullptr);
    }
};
#endif

std::uint32_t ReadMaterialTextures(const MaterialPaths& paths, const std::string& package_path,
                                   ImportedAssets& texture_cache,
                                   std::array<std::uint64_t, kMaxTextureSlots>& ids, bool* complete = nullptr) {
    if (complete) *complete = true;
    ids.fill(kInvalidEntityId);
    std::uint32_t count = 0;
    for (std::uint32_t slot = 0; slot < kMaxTextureSlots; ++slot) {
        if (paths[slot].empty()) continue;
        count = slot + 1;
        const auto path = ResolveAssetPath(paths[slot], package_path);
        auto [entry, fresh] = texture_cache.try_emplace(path);
        if (fresh) {
            entry->second.source = FileStamp::read(path);
            entry->second.id = PipelineImportCookedTexture(path.c_str());
            if (static_cast<std::uint32_t>(entry->second.id) == kInvalidEntityId)
                std::fprintf(stderr, "[player] texture import failed: %s\n", path.c_str());
            else
                std::fprintf(stderr, "[player] bound world texture '%s' (content=%llu)\n", path.c_str(),
                             static_cast<unsigned long long>(entry->second.id));
        }
        ids[slot] = entry->second.id;
        if (complete && static_cast<std::uint32_t>(entry->second.id) == kInvalidEntityId) {
            *complete = false;
            texture_cache.erase(entry);  // An asset streaming into the package may be readable next frame.
        }
    }
    return count;
}

std::uint32_t InjectScene(RuntimeScene& scene,
                          const std::string& package_path,
                          ImportedAssets& texture_cache,
                          ChosenCamera& out_camera,
                          std::vector<std::uint64_t>& out_mesh_entities,
                          std::vector<std::uint64_t>& out_script_handles,
                          bool simulation_only = false, bool append = false,
                          RuntimeScene* resident = nullptr, bool strict = false)
{
    // gameplay S1：清空上一场景的玩法规则运行态（机器/触发器/名字表/trace）。
    // 与"同 guid scene.load 不重建原生实体"的编辑器语义无关——这里是 Player
    // 的一次性注入，包级原子重置。
    if (strict) {
        for (const auto& e : scene.entities) {
            if (!e.script_path.empty() && !ScriptPrepareWorldType(ResolveAssetPath(e.script_path, package_path).c_str()))
                return 0;
        }
    }
    if (!append) {
        GameplayClear();
        if (!simulation_only) {
            UpdateSceneEnvironment(scene.env);
            const auto display = scene.display_sky.empty() ? std::string{} : ResolveAssetPath(scene.display_sky, package_path);
            const auto diffuse = scene.diffuse_sky.empty() ? std::string{} : ResolveAssetPath(scene.diffuse_sky, package_path);
            if ((!display.empty() || !diffuse.empty()) && !PipelineSetEnvironmentMaps(display.c_str(),diffuse.c_str())) {
                PRIMAL_LOG_STREAM(Error,"Player") << "Cannot load authored HDR environment " << display << " / " << diffuse;
                return 0;
            }
            if (display.empty() && diffuse.empty()) PipelineClearEnvironmentMap();
            PipelineSetSkyboxEnabled(!display.empty() && scene.env[14] > .5f);
        }
    }

    ChosenCamera chosen{};

    scene.pending_materials.clear();

    // builtin 几何缓存（名称 → content id）：一次生成，多实体复用（同编辑器
    // EnsureBuiltinGeometry 的 per-kind 缓存语义）。
    auto& geometries = resident ? resident->geometry_assets : scene.geometry_assets;

    for (auto& e : scene.entities) {
        if (e.mesh_path.empty() && e.builtin.empty()) continue;
        // The deferred batch ABI replaces the entire entity with one texture triple.
        if (!e.material_textures.empty() && scene.visual_budget.materialBatchesPerFrame) {
            PRIMAL_LOG_STREAM(Error, "Player") << "tex_material is incompatible with deferred material batches for " << e.name;
            return 0;
        }

        if (simulation_only) {
            // Meshes still participate in scripts, triggers, transforms and physics.
            e.engine_entity = CreateEntity(e.pos[0], e.pos[1], e.pos[2]);
            if (e.engine_entity == kInvalidEntityId) return 0;
            SetEntityTransform(e.engine_entity, e.pos, e.rot, e.scl);
            continue;
        }

        // 网格 content id 两路：内置几何现场生成；资产走 cooked 导入。
        std::uint64_t mesh_id = 0;
        const std::string geometry_key = e.builtin.empty() ? ResolveAssetPath(e.mesh_path, package_path)
                                                            : "builtin:" + e.builtin;
        if (const auto it = geometries.find(geometry_key); it != geometries.end()) {
            mesh_id = it->second.id;
        } else if (!e.builtin.empty()) {
            std::uint32_t type = 0, count = 0;
            float params[4]{};
            if (!ResolveBuiltinMesh(e.builtin, type, params, count)) {
                PRIMAL_LOG_STREAM(Error, "Player") << "Unknown builtin mesh " << e.builtin << std::endl;
                if (strict) return 0;
                continue;
            }
            mesh_id = ProceduralMeshCreate(type, params, count);
            if (static_cast<std::uint32_t>(mesh_id) == kInvalidEntityId) {
                PRIMAL_LOG_STREAM(Error, "Player") << "Cannot create builtin mesh " << e.builtin << std::endl;
                if (strict) return 0;
                continue;
            }
            geometries.emplace(geometry_key, ImportedAsset{mesh_id, {}});
            std::fprintf(stderr, "[player] builtin geometry '%s' created (content=%llu)\n",
                         e.builtin.c_str(), static_cast<unsigned long long>(mesh_id));
        } else {
            const auto version = FileStamp::read(geometry_key);
            mesh_id = PlayerImportCookedMesh(geometry_key.c_str(), 60'000);
            if (static_cast<std::uint32_t>(mesh_id) == kInvalidEntityId) {
                std::fprintf(stderr, "[player] mesh import failed or timed out: %s\n", geometry_key.c_str());
                if (strict || !e.material_textures.empty()) return 0;
                continue;
            }
            geometries.emplace(geometry_key, ImportedAsset{mesh_id, version});
        }
        std::uint64_t entity;
        bool delay_material = false;
        bool textures_loaded = true;
        std::array<std::uint64_t, kMaxTextureSlots> texture_ids{};
        if (e.material_textures.empty()) {
            delay_material = scene.visual_budget.materialBatchesPerFrame &&
                std::any_of(e.tex_paths.begin(), e.tex_paths.end(), [](const auto& path) { return !path.empty(); });
            const auto texture_count = delay_material ? 0u : ReadMaterialTextures(e.tex_paths, package_path, texture_cache,
                texture_ids, strict ? &textures_loaded : nullptr);
            if (!textures_loaded) return 0;
            entity = PipelineRegisterMeshEntity(mesh_id, texture_ids.data(), texture_count);
        } else {
            std::vector<std::uint32_t> slots;
            std::vector<std::uint64_t> textures;
            slots.reserve(e.material_textures.size());
            textures.reserve(e.material_textures.size() * kMaxTextureSlots);
            for (const auto& [slot, paths] : e.material_textures) {
                ReadMaterialTextures(paths, package_path, texture_cache, texture_ids, &textures_loaded);
                if (!textures_loaded) {
                    PRIMAL_LOG_STREAM(Error, "Player") << "Failed to import material slot " << slot << " for " << e.name;
                    return 0;
                }
                slots.push_back(slot);
                textures.insert(textures.end(), texture_ids.begin(), texture_ids.end());
            }
            entity = PipelineRegisterMeshEntityMaterials(mesh_id, slots.data(), textures.data(), std::uint32_t(slots.size()));
        }
        if (static_cast<std::uint32_t>(entity) == kInvalidEntityId) {
            std::fprintf(stderr, "[player] PipelineRegisterMeshEntity failed: %s\n",
                         e.builtin.empty() ? e.mesh_path.c_str() : e.builtin.c_str());
            if (strict || !e.material_textures.empty()) return 0;
            continue;
        }
        SetEntityTransform(static_cast<std::uint32_t>(entity), e.pos, e.rot, e.scl);
        e.engine_entity = static_cast<std::uint32_t>(entity);
        out_mesh_entities.push_back(entity);
        if (delay_material) scene.pending_materials.push_back(static_cast<std::size_t>(&e - scene.entities.data()));
    }

    for (auto& e : scene.entities) {
        // 灯光/相机/纯脚本实体走 CreateEntity（带网格的已在上一循环建过）。
        // Pure transforms also own a runtime entity, including hierarchy pivots.
        const std::uint32_t entity = e.engine_entity == kInvalidEntityId
            ? CreateEntity(e.pos[0], e.pos[1], e.pos[2]) : e.engine_entity;
        if (entity == kInvalidEntityId) {  // 只认哨兵——slot 0 是合法分配（primal-engine 同约定）
            std::fprintf(stderr, "[player] CreateEntity failed: %s\n", e.name.c_str());
            if (strict) return 0;
            continue;
        }
        SetEntityTransform(entity, e.pos, e.rot, e.scl);
        e.engine_entity = entity;
        if (e.has_light) {
            const auto attached = e.light_type == static_cast<std::uint32_t>(LightKind::Rectangle)
                ? AddEntityRectangleLight(entity, e.light_intensity, e.light_color, e.light_range, e.light_enabled,
                                          e.light_cast_shadow, e.light_width, e.light_height, e.light_two_sided, e.light_nits)
                : AddEntityLightV2(entity, e.light_type, e.light_intensity, e.light_color, e.light_range,
                                   e.light_umbra, e.light_penumbra, e.light_enabled, e.light_cast_shadow, e.light_photometric);
            if (!attached && strict) return 0;
            if (attached && e.light_uses_entity_mesh && !SetEntityRectangleMeshEmitter(entity, 1) && strict) return 0;
        }
        if (e.has_camera && e.prefab_instance.empty() &&
            (e.camera_is_main || chosen.entity_id == kInvalidEntityId)) {
            chosen.entity_id = entity;
            chosen.fov_deg = e.camera_fov_deg;
            chosen.near_z = e.camera_near;
            chosen.far_z = e.camera_far;
            chosen.pos[0] = e.pos[0]; chosen.pos[1] = e.pos[1]; chosen.pos[2] = e.pos[2];
            chosen.rot[0] = e.rot[0]; chosen.rot[1] = e.rot[1]; chosen.rot[2] = e.rot[2];
        }
    }

    std::unordered_map<std::string,const RuntimeEntity*> identities;
    for (const auto& e : scene.entities) {
        if (!e.identity.empty() && !identities.emplace(e.identity,&e).second) {
            std::fprintf(stderr,"[player] duplicate entity identity '%s'\n",e.identity.c_str());
            return 0;
        }
    }
    bool hierarchy_has_collider = false;
    for (const auto& e : scene.entities) {
        if (e.transform_parent.empty()) continue;
        const auto p = identities.find(e.transform_parent);
        if (p == identities.end() || p->second->engine_entity == kInvalidEntityId || e.engine_entity == kInvalidEntityId ||
            !SetEntityTransformParent(e.engine_entity,p->second->engine_entity,0)) {
            std::fprintf(stderr,"[player] invalid transform parent '%s' for '%s'\n",e.transform_parent.c_str(),e.name.c_str());
            return 0;
        }
        hierarchy_has_collider |= e.has_collider || p->second->has_collider;
    }
    if (chosen.entity_id != kInvalidEntityId)
        GetEntityTransform(chosen.entity_id,chosen.pos,chosen.rot,nullptr);

    // Only a tagged root can seed the observer. Old packages retain their
    // original view even if an entity happens to have the marker's old name.
    if (!append && !simulation_only && chosen.entity_id == kInvalidEntityId) {
        for (const auto& e : scene.entities) {
            if (e.player_init && e.prefab_instance.empty() && e.transform_parent.empty()) {
                FramePlayerStart(chosen, e);
                break;
            }
        }
        const std::uint32_t entity = CreateEntity(chosen.pos[0], chosen.pos[1], chosen.pos[2]);
        if (entity == kInvalidEntityId) {  // 只认哨兵——slot 0 是合法分配（primal-engine 同约定）
            std::fprintf(stderr, "[player] default camera CreateEntity failed\n");
            return 0;
        }
        const float scl[3]{1.f, 1.f, 1.f};
        SetEntityTransform(entity, chosen.pos, chosen.rot, scl);
        chosen.entity_id = entity;
    }
    // A fallback camera has no scene row. Make it reachable by rollback
    // even if attaching scripts or physics below fails.
    out_camera = chosen;
    // gameplay S1：名字表登记（谓词按名惰性解析；在全部实体创建后统一登记，
    // 与实体在包中的出现顺序解耦）。无名实体不参与名字引用。
    for (const auto& e : scene.entities) {
        if (e.name.empty() || e.engine_entity == kInvalidEntityId) continue;
        if (GameplayRegisterNamedEntity(e.engine_entity, e.name.c_str()) != 0 && strict) return 0;
    }
    // v2：脚本挂载（scripting S1）。mesh 实体用注册时的引擎 id，其余用上一
    // 循环回填的 id；坏脚本/缺文件由 ScriptAPI 报 stderr 并返回哨兵，宿主继续。
    const auto attach_scripts = [&](bool dynamic) {
        for (auto& e : scene.entities) {
            if (e.script_path.empty() || e.engine_entity == kInvalidEntityId) continue;
            if (e.prefab_instance.empty() == dynamic) continue;
            const auto lua_path = ResolveAssetPath(e.script_path, package_path);
            std::vector<const char*> keys, values;
            keys.reserve(e.script_params.size());
            values.reserve(e.script_params.size());
            for (const auto& kv : e.script_params) {
                keys.push_back(kv.first.c_str());
                values.push_back(kv.second.c_str());
            }
            const std::uint64_t handle = ScriptCreateForEntity(
                e.engine_entity, lua_path.c_str(),
                keys.empty() ? nullptr : keys.data(),
                values.empty() ? nullptr : values.data(),
                static_cast<std::uint32_t>(keys.size()));
            if (static_cast<std::uint32_t>(handle) == kInvalidEntityId) {
                std::fprintf(stderr, "[player] script attach failed: %s (entity '%s')\n",
                             lua_path.c_str(), e.name.c_str());
                if (strict) return false;
                continue;
            }
            e.script_handle = handle;
            std::fprintf(stderr, "[player] script attached '%s' → entity '%s' (handle=%llu)\n",
                             lua_path.c_str(), e.name.c_str(),
                             static_cast<unsigned long long>(handle));
            out_script_handles.push_back(handle);
        }
        return true;
    };
    if (!attach_scripts(false)) return 0;

    // physics S1（2026-10-14）：collider 先挂（RigidBody 依赖 Collider——
    // AddEntityRigidBody 无 Collider 直接拒）。字段序与导出行一一对应；
    // owner 绑定后 simulation::step 自动回写 ECS transform（PhysicsAPI:104
    // 契约）——渲染与脚本 entity.position() 都能看到下落。
    bool any_physics = false;
    for (const auto& e : scene.entities)
        any_physics = any_physics || e.has_collider || e.has_rigidbody || e.has_character || e.has_softbody;
    if (any_physics && (!append || !PhysicsIsInitialized())) {
        // 惰性初始化（编辑器同款缺省 POD：gravity(0,-9.81,0)/4096 体/单线程
        // 确定性/固定步长 1:60/子步 5——28 字节，布局与 PhysicsAPI 一致）。
        struct PlayerPhysicsSettings {
            float gravity[3];
            std::uint32_t max_bodies;
            std::uint32_t workers;
            float fixed_dt;
            std::uint32_t sub_steps;
        };
        static_assert(sizeof(PlayerPhysicsSettings) == 28, "PhysicsSettingsPod 布局");
        const PlayerPhysicsSettings settings{
            {0.f, -9.81f, 0.f}, 4096u, 0u, 1.f / 60.f, 5u};
        if (PhysicsInitialize(&settings) == 0) {
            std::fprintf(stderr, "[player] PhysicsInitialize failed — physics disabled\n");
            if (strict) return 0;
        }
    }
    bool run_physics = hierarchy_has_collider;
    for (auto& e : scene.entities) {
        if (e.engine_entity == kInvalidEntityId) continue;
        if (e.has_collider) {
            const float offset[3] = {0.f, 0.f, 0.f};
            if (AddEntityCollider(e.engine_entity, e.collider_shape,
                                  e.collider_half, offset,
                                  e.collider_trigger ? 1u : 0u, e.collider_layer) == 0) {
                std::fprintf(stderr, "[player] collider attach failed (entity '%s')\n",
                             e.name.c_str());
                if (strict) return 0;
            }
        }
        if (e.has_rigidbody) {
            if (AddEntityRigidBody(e.engine_entity, e.rb_mode, e.rb_mass,
                                   e.rb_restitution, e.rb_friction, e.rb_velocity) == 0) {
                std::fprintf(stderr, "[player] rigidbody attach failed (entity '%s')\n",
                             e.name.c_str());
                if (strict) return 0;
            } else
                run_physics = true;
        }
        if (e.has_softbody) {
            SoftBodyClothGridV1 cook{};
            cook.size = static_cast<std::uint32_t>(sizeof(SoftBodyClothGridV1));
            cook.version = 1;
            cook.nx = e.soft_nx; cook.ny = e.soft_ny;
            cook.width_m = e.soft_width; cook.height_m = e.soft_height;
            cook.area_density_kg_m2 = e.soft_density;
            cook.rest_plane = e.soft_rest_plane;
            cook.origin_m[0] = cook.origin_m[1] = cook.origin_m[2] = 0.f;
            cook.uniform_scale = 1.f;
            cook.fix_flags = e.soft_fix_flags;
            std::uint64_t asset = 0;
            auto soft_fallback_mark = [&](const char* why) {
                e.soft_realtime_solve = false;
                const char* mode = "strict_failed";
                if (e.soft_fallback_policy == 1) mode = "static_pose";
                else if (e.soft_fallback_policy == 2) mode = "cached_replay";
                std::fprintf(stderr,
                             "[player] softbody fallback mode=%s realtime_solve=0 policy=%u entity='%s' (%s)\n",
                             mode, e.soft_fallback_policy, e.name.c_str(), why);
            };
            if (PhysicsSoftLoadClothGridV1(&cook, &asset) == 0 || asset == 0) {
                soft_fallback_mark("cook failed");
                if (strict || e.soft_fallback_policy == 0) return 0;
            } else {
                SoftBodyDescV1 desc{};
                desc.size = static_cast<std::uint32_t>(sizeof(SoftBodyDescV1));
                desc.version = 1;
                desc.asset = asset;
                desc.mode = 1; // cloth
                desc.position_m[0] = e.pos[0];
                desc.position_m[1] = e.pos[1];
                desc.position_m[2] = e.pos[2];
                desc.rotation_xyzw[0] = 0.f; desc.rotation_xyzw[1] = 0.f;
                desc.rotation_xyzw[2] = 0.f; desc.rotation_xyzw[3] = 1.f;
                desc.damping_per_s = e.soft_damping;
                desc.friction = e.soft_friction;
                desc.vertex_radius_m = e.soft_vradius;
                desc.gravity_factor = e.soft_gfactor;
                desc.iterations = e.soft_iterations == 0 ? 5u : e.soft_iterations;
                std::uint64_t soft = 0;
                if (PhysicsSoftCreateV1(&desc, &soft) == 0 || soft == 0) {
                    PhysicsSoftReleaseAssetV1(asset);
                    soft_fallback_mark("create failed");
                    if (strict || e.soft_fallback_policy == 0) return 0;
                } else {
                    e.soft_asset = asset;
                    e.soft_id = soft;
                    e.soft_realtime_solve = true;
                    PhysicsSoftSetWindWorldMpsV1(soft, e.soft_wind);
                    run_physics = true;
                    std::fprintf(stderr,
                                 "[player] softbody created mode=live realtime_solve=1 entity='%s' soft=%llu\n",
                                 e.name.c_str(), static_cast<unsigned long long>(soft));
                }
            }
        }
        // character-animation S1：骨架/动画资源装载 + 播放组件挂载。
        // 资源 id 记回 RuntimeEntity（关闭场景时销毁）；蒙皮顶点数与 mesh 的
        // 一致性由编辑器导入端保证（契约 §2.1），Player 只校验骨架可读。
        if (e.has_animation) {
            const auto skel_path = ResolveAssetPath(e.anim_skeleton_path, package_path);
            const auto clip_path = ResolveAssetPath(e.anim_clip_path, package_path);
            e.anim_skeleton_resource = CreateSkeletonResourceFromFile(skel_path.c_str());
            std::uint32_t clip_count = 0;
            e.anim_clip_resource = CreateAnimationResourceFromFile(clip_path.c_str(), &clip_count);
            const bool ok = e.anim_skeleton_resource != 0 && e.anim_clip_resource != 0
                && e.anim_clip_index < clip_count
                && AddEntityAnimationPlayer(e.engine_entity, e.anim_skeleton_resource,
                                            e.anim_clip_resource, e.anim_clip_index,
                                            e.anim_speed, e.anim_start_time,
                                            e.anim_playing ? 1u : 0u,
                                            e.anim_loop ? 1u : 0u) != 0;
            if (!ok) {
                std::fprintf(stderr, "[player] animation attach failed (entity '%s' skel='%s' clip='%s')\n",
                             e.name.c_str(), e.anim_skeleton_path.c_str(), e.anim_clip_path.c_str());
                if (strict) return 0;
                e.has_animation = false;
            }
        }
    }
    // ai-navigation S1：场景含 navagent → 从静态 collider 几何惰性烘焙导航网格。
    // 三角源 = 非 trigger、且自身不是 navagent 的实体 collider（盒/球按盒近似，
    // 用 half 外接盒）；首个 navagent 的 radius/height 作烘焙 profile（S1 单
    // profile，多代理尺寸是后续阶段）。nav 段在 PipelineTick 内推进，脚本经
    // Lua nav 表建任务——Player 本身不再有逐帧导航代码。
    bool any_navagent = false;
    for (const auto& e : scene.entities)
        any_navagent = any_navagent || e.has_navagent;
    // character-animation S1：trace 目标 = 首个动画实体（确定性 E2E 用）
    for (const auto& e : scene.entities) {
        if (e.has_animation && e.engine_entity != kInvalidEntityId) {
            g_anim_trace_entity = e.engine_entity;
            break;
        }
    }
    if (any_navagent && (!append || !NavigationHasAsset())) {
        std::vector<float> nav_pos;
        std::vector<std::uint32_t> nav_idx;
        const auto add_box = [&](const PlayerBodyPose& pose, const float half[3]) {
            // Use the actual Jolt world pose and its unscaled collider half extents.
            // Rotate the local box corners in X/Y/Z order, as in JPH::Quat::sEulerAngles.
            const float cx = std::cos(pose.euler[0]), sx = std::sin(pose.euler[0]);
            const float cy = std::cos(pose.euler[1]), sy = std::sin(pose.euler[1]);
            const float cz = std::cos(pose.euler[2]), sz = std::sin(pose.euler[2]);
            static constexpr int signs[][3] = {
                {-1,-1,-1},{1,-1,-1},{1,-1,1},{-1,-1,1},
                {-1,1,-1},{1,1,-1},{1,1,1},{-1,1,1}
            };
            float v[8][3];
            for (unsigned i = 0; i < 8; ++i) {
                const float x = half[0] * signs[i][0];
                const float y = half[1] * signs[i][1];
                const float z = half[2] * signs[i][2];
                const float y1 = cx*y - sx*z, z1 = sx*y + cx*z;
                const float x2 = cy*x + sy*z1;
                v[i][0] = pose.position[0] + cz*x2 - sz*y1;
                v[i][1] = pose.position[1] + sz*x2 + cz*y1;
                v[i][2] = pose.position[2] - sy*x + cy*z1;
            }
            static const std::uint32_t faces[6][4] = {
                {0,1,2,3}, {5,4,7,6}, {4,0,3,7}, {1,5,6,2}, {4,5,1,0}, {3,2,6,7},
            };
            for (const auto& f : faces) {
                const std::uint32_t base = static_cast<std::uint32_t>(nav_pos.size() / 3);
                for (const std::uint32_t vi : f) {
                    nav_pos.push_back(v[vi][0]);
                    nav_pos.push_back(v[vi][1]);
                    nav_pos.push_back(v[vi][2]);
                }
                nav_idx.push_back(base);     nav_idx.push_back(base + 1); nav_idx.push_back(base + 2);
                nav_idx.push_back(base);     nav_idx.push_back(base + 2); nav_idx.push_back(base + 3);
            }
        };
        const auto gather_geometry = [&](const RuntimeScene& source) {
          for (const auto& e : source.entities) {
            // 只烘静态碰撞几何：带 rigidbody 的实体（dynamic/kinematic）会移动，
            // 一次性烘焙会把它们的瞬时脚印焊死进网格（动态障碍策略是 S2）。
            if (!e.has_collider || e.collider_trigger || e.has_navagent || e.has_rigidbody) continue;
            float half[3] = { e.collider_half[0], e.collider_half[1], e.collider_half[2] };
            if (e.collider_shape == 1)   // Sphere：half[0]=半径 → 外接立方
                half[0] = half[1] = half[2] = e.collider_half[0];
            if (e.engine_entity == kInvalidEntityId) continue;
            PlayerBodyPose pose{};
            if (!PhysicsBodyGetTransform(PhysicsEntityBody(e.engine_entity), &pose)) continue;
            add_box(pose, half);
          }
        };
        if (resident) gather_geometry(*resident);
        gather_geometry(scene);
        float profile[4] = { 0.4f, 1.8f, 45.f, 0.35f };
        for (const auto& e : scene.entities) {
            if (e.has_navagent) {
                profile[0] = e.nav_radius;
                profile[1] = e.nav_height;
                break;
            }
        }
        const std::uint32_t nav_err = NavigationBake(
            nav_pos.data(), static_cast<std::uint32_t>(nav_pos.size() / 3),
            nav_idx.data(), static_cast<std::uint32_t>(nav_idx.size()), profile);
        std::fprintf(stderr, "[player] navigation baked from %zu tris, err=%u "
                             "(scene has nav agents)\n", nav_idx.size() / 3, nav_err);
        if (strict && nav_err) return 0;
    }

    // pfx：惰性 Ensure + 从资产建发射器 + 创建时定位（逐帧跟随是后续阶段）
    if (!append) g_pfx_emitters.clear();
    {
        bool any_pfx = false;
        for (const auto& e : scene.entities) any_pfx = any_pfx || !e.pfx_path.empty();
        if (any_pfx) {
            if (PfxSystemEnsure() == 0) {
                std::fprintf(stderr, "[player] PfxSystemEnsure failed — pfx disabled\n");
                if (strict) return 0;
            }
            for (const auto& e : scene.entities) {
                if (e.pfx_path.empty() || e.engine_entity == 0xFFFFFFFFu) continue;
                const auto abs = ResolveAssetPath(e.pfx_path, package_path);
                const std::uint32_t emitter = PfxEmitterCreateFromAsset(abs.c_str());
                if (emitter == 0) {
                    std::fprintf(stderr, "[player] pfx emitter create failed (entity '%s', %s)\n",
                                 e.name.c_str(), abs.c_str());
                    if (strict) return 0;
                    continue;
                }
                if (e.transform_parent.empty()) {
                    PfxSetEmitterPosition(emitter, e.pos[0], e.pos[1], e.pos[2]);
                } else if (!PfxBindEmitterEntity(emitter, e.engine_entity)) {
                    PfxEmitterRemove(emitter);
                    std::fprintf(stderr, "[player] cannot bind emitter to entity '%s'\n", e.name.c_str());
                    return 0;
                }
                g_pfx_emitters.push_back({ e.engine_entity, emitter });
                std::fprintf(stderr, "[player] pfx emitter %u created (entity '%s')\n",
                             emitter, e.name.c_str());
            }
        }
    }

    // physics S2 收尾：角色创建（Lua character 表驱动；owner 绑实体→
    // step 自动回写 transform）
    for (const auto& e : scene.entities) {
        if (!e.has_character || e.engine_entity == 0xFFFFFFFFu) continue;
        float world_position[3]{};
        GetEntityTransform(e.engine_entity, world_position, nullptr, nullptr);
        const float params[8] = {
            world_position[0], world_position[1], world_position[2],
            e.char_radius, e.char_height, e.char_speed, e.char_mass, 0.f,
        };
        if (PhysicsCharacterCreateEntity(e.engine_entity, params) == 0) {
            std::fprintf(stderr, "[player] character create failed (entity '%s')\n",
                         e.name.c_str());
            if (strict) return 0;
        } else {
            run_physics = true;
            std::fprintf(stderr, "[player] character created (entity '%s', speed %.1f)\n",
                         e.name.c_str(), e.char_speed);
        }
    }
    if (run_physics) {
        const auto running = PhysicsSetRunning(1);
        std::fprintf(stderr, "[player] physics running=%u\n", running);
        if (!running && strict) return 0;
    }

    // physics S2：关节注入（实体对按名解析引擎实体；物化 body 表驱动）
    if (!append) g_scene_joints.clear();
    for (auto& jr : scene.joints) {
        const RuntimeEntity* ea = nullptr;
        const RuntimeEntity* eb = nullptr;
        for (const auto& e : scene.entities) {
            if (e.name == jr.entity_a) ea = &e;
            if (e.name == jr.entity_b) eb = &e;
        }
        if (!ea || !eb || ea->engine_entity == 0xFFFFFFFFu || eb->engine_entity == 0xFFFFFFFFu) {
            std::fprintf(stderr, "[player] joint '%s'-'%s' target not found — skipped\n",
                         jr.entity_a.c_str(), jr.entity_b.c_str());
            if (strict) return 0;
            continue;
        }
        // PhysicsAPI 契约字段序：[anchor_xyz, axis_xyz, limits, motor, speed, torque]
        float params[11] = {
            jr.anchor[0], jr.anchor[1], jr.anchor[2],
            jr.axis[0], jr.axis[1], jr.axis[2],
            jr.limit_min, jr.limit_max, jr.motor, jr.motor_speed, jr.motor_torque,
        };
        const std::uint64_t jid = PhysicsJointCreateEntities(
            ea->engine_entity, eb->engine_entity, params);
        if (jid == 0) {
            std::fprintf(stderr, "[player] joint '%s'-'%s' create failed\n",
                         jr.entity_a.c_str(), jr.entity_b.c_str());
            if (strict) return 0;
            continue;
        }
        jr.joint_handle = jid;
        g_scene_joints.push_back({ jid, jr.entity_a + "-" + jr.entity_b });
        std::fprintf(stderr, "[player] joint %llu created ('%s'-'%s')\n",
                     (unsigned long long)jid, jr.entity_a.c_str(), jr.entity_b.c_str());
    }

    // gameplay S1：玩法规则注入——机器原子提交（Begin..End，语义错误整组
    // 丢弃并报实体名+LastError）+ 独立触发器。构建顺序固定：先机器后触发器
    //（确定事件订阅序）；解释器在 PipelineTick 的 script 段之后推进。
    for (const auto& e : scene.entities) {
        if (e.engine_entity == kInvalidEntityId) continue;
        if (e.has_machine) {
            auto fail = [&](const char* stage) {
                std::fprintf(stderr, "[player] gameplay machine %s failed (entity '%s'): %s\n",
                             stage, e.name.c_str(), GameplayLastError());
            };
            bool ok = GameplayMachineBegin(e.engine_entity, e.sm_initial.c_str()) == 0;
            if (!ok) fail("begin");
            for (const auto& st : e.sm_states) {
                if (ok && GameplayMachineAddState(st.c_str()) != 0) { ok = false; fail("add_state"); }
            }
            for (const auto& tr : e.sm_trans) {
                if (ok && GameplayMachineAddTransition(
                        tr[0].c_str(), tr[1].c_str(),
                        tr[2].empty() ? nullptr : tr[2].c_str(),
                        tr[3] == "manual" ? 1u : 0u) != 0) { ok = false; fail("add_transition"); }
            }
            for (const auto& g : e.sm_guards) {
                if (ok && GameplayMachineAddGuard(g.first, &g.second) != 0) { ok = false; fail("add_guard"); }
            }
            if (ok && GameplayMachineEnd() != 0) { fail("end"); ok = false; }
            if (!ok && strict) return 0;
        }
        for (const auto& t : e.sm_triggers) {
            if (GameplayTriggerAdd(e.engine_entity, &t.first,
                                   t.second.first.c_str(), t.second.second) != 0) {
                std::fprintf(stderr, "[player] gameplay trigger add failed (entity '%s'): %s\n",
                             e.name.c_str(), GameplayLastError());
                if (strict) return 0;
            }
        }
        for (const auto& k : e.sm_tasks) {
            if (GameplayTaskBegin(e.engine_entity, k.id.c_str()) != 0) {
                std::fprintf(stderr, "[player] gameplay task begin failed (entity '%s'): %s\n",
                             e.name.c_str(), GameplayLastError());
                if (strict) return 0;
                continue;
            }
            for (const auto& c : k.conds) {
                if (GameplayTaskAddCondition(c.kind, &c.pred) != 0) {
                    std::fprintf(stderr, "[player] gameplay task cond failed (entity '%s'): %s\n",
                                 e.name.c_str(), GameplayLastError());
                    if (strict) return 0;
                }
            }
            if (GameplayTaskEnd() != 0) {
                std::fprintf(stderr, "[player] gameplay task end failed (entity '%s'): %s\n",
                             e.name.c_str(), GameplayLastError());
                if (strict) return 0;
            }
        }
    }

    // sequence S1：序列轨按实体名绑定引擎实体（目标不在场景 → 跳过并记日志）。
    if (!attach_scripts(true)) return 0;
    if (append) return 1; // Existing scene tracks remain bound.
    g_seq_prop_entity.clear();
    g_seq_prop_entity.reserve(scene.sequence.props.size());
    for (const auto& t : scene.sequence.props) {
        const RuntimeEntity* found = nullptr;
        for (const auto& e : scene.entities)
            if (e.name == t.entity_name || (!e.identity.empty() && t.entity_name == "@" + e.identity)) { found = &e; break; }
        if (!found || found->engine_entity == 0xFFFFFFFFu) {
            std::fprintf(stderr, "[player] seq prop track target '%s' not found — skipped\n",
                         t.entity_name.c_str());
            if (strict) return 0;
            g_seq_prop_entity.push_back(0xFFFFFFFFu);
            continue;
        }
        g_seq_prop_entity.push_back(found->engine_entity);
    }
    g_seq_pos_entity.clear();
    g_seq_pos_entity.reserve(scene.sequence.positions.size());
    for (const auto& t : scene.sequence.positions) {
        const RuntimeEntity* found = nullptr;
        for (const auto& e : scene.entities)
            if (e.name == t.entity_name || (!e.identity.empty() && t.entity_name == "@" + e.identity)) { found = &e; break; }
        if (!found || found->engine_entity == 0xFFFFFFFFu) {
            std::fprintf(stderr, "[player] seq pos track target '%s' not found — skipped\n",
                         t.entity_name.c_str());
            if (strict) return 0;
            g_seq_pos_entity.push_back(0xFFFFFFFFu);
            continue;
        }
        g_seq_pos_entity.push_back(found->engine_entity);
    }

    // character-animation T2.2：animrig 装载挂载 → animbind 关节-实体绑定
    //（joint 由引擎解析：语义别名优先、骨名回退）→ seqfk/seqik 轨解析。
    // 关节/链索引解析要求动画组件已挂载（实体阶段完成）——解析失败该轨跳过。
    for (const auto& r : scene.sequence.rigs) {
        const RuntimeEntity* rig = FindPlayerEntity(scene, r.entity);
        if (!rig || rig->engine_entity == 0xFFFFFFFFu || rig->anim_skeleton_resource == 0) {
            std::fprintf(stderr, "[player] animrig target '%s' lacks animation component — skipped\n",
                         r.entity.c_str());
            continue;
        }
        const auto rig_path = ResolveAssetPath(r.profile_path, package_path);
        const auto rig_id = CreateRigProfileFromFile(rig_path.c_str(), rig->anim_skeleton_resource);
        if (rig_id == 0 || SetEntityRigProfile(rig->engine_entity, rig_id) == 0)
            std::fprintf(stderr, "[player] animrig attach failed (entity '%s')\n", r.entity.c_str());
    }
    for (const auto& b : scene.sequence.binds) {
        const RuntimeEntity* rig = FindPlayerEntity(scene, b.rig_entity);
        const RuntimeEntity* bound = FindPlayerEntity(scene, b.bound_entity);
        if (!rig || !bound || rig->engine_entity == 0xFFFFFFFFu || bound->engine_entity == 0xFFFFFFFFu) {
            std::fprintf(stderr, "[player] animbind target missing (rig='%s' bound='%s')\n",
                         b.rig_entity.c_str(), b.bound_entity.c_str());
            continue;
        }
        const auto joint = GetEntityJointIndex(rig->engine_entity, b.joint.c_str());
        if (joint == 0xFFFFFFFFu) {
            std::fprintf(stderr, "[player] animbind joint '%s' unresolved — skipped\n",
                         b.joint.c_str());
            continue;
        }
        if (BindEntityJointEntity(rig->engine_entity, joint, bound->engine_entity) == 0) {
            std::fprintf(stderr, "[player] animbind failed (rig='%s' joint='%s')\n",
                         b.rig_entity.c_str(), b.joint.c_str());
            continue;
        }
        if (g_fk_trace_entity == 0xFFFFFFFFu) g_fk_trace_entity = bound->engine_entity;
    }
    g_seq_fk_entity.clear();
    g_seq_fk_joint.clear();
    g_seq_fk_entity.reserve(scene.sequence.fk.size());
    for (const auto& t : scene.sequence.fk) {
        const RuntimeEntity* found = FindPlayerEntity(scene, t.entity_name);
        if (!found || found->engine_entity == 0xFFFFFFFFu) {
            std::fprintf(stderr, "[player] seq fk track target '%s' not found — skipped\n",
                         t.entity_name.c_str());
            if (strict) return 0;
            g_seq_fk_entity.push_back(0xFFFFFFFFu);
            g_seq_fk_joint.push_back(0xFFFFFFFFu);
            continue;
        }
        g_seq_fk_entity.push_back(found->engine_entity);
        g_seq_fk_joint.push_back(GetEntityJointIndex(found->engine_entity, t.joint.c_str()));
    }
    g_seq_ik_entity.clear();
    g_seq_ik_chain.clear();
    g_seq_ik_entity.reserve(scene.sequence.ik.size());
    for (const auto& t : scene.sequence.ik) {
        const RuntimeEntity* found = FindPlayerEntity(scene, t.entity_name);
        if (!found || found->engine_entity == 0xFFFFFFFFu) {
            std::fprintf(stderr, "[player] seq ik track target '%s' not found — skipped\n",
                         t.entity_name.c_str());
            if (strict) return 0;
            g_seq_ik_entity.push_back(0xFFFFFFFFu);
            g_seq_ik_chain.push_back(0xFFFFFFFFu);
            continue;
        }
        g_seq_ik_entity.push_back(found->engine_entity);
        g_seq_ik_chain.push_back(GetEntityRigChainIndex(found->engine_entity, t.chain.c_str()));
    }

    return 1;
}

static void ReleaseSceneGeometry(RuntimeScene& scene, std::uint32_t idleDevice)
{
    for (const auto& [key, content] : scene.geometry_assets)
        if (static_cast<std::uint32_t>(content.id) != kInvalidEntityId) PlayerReleaseMeshAfterIdle(content.id, idleDevice);
    scene.geometry_assets.clear();
}

#include "PrefabRuntime.inl"

// Wall-clock diagnostics remain continuous when the simulation clock resets.
namespace player_stage {
using Clock = std::chrono::steady_clock;
static bool enabled() {
    static const bool value = [] {
        const char* env = std::getenv("PRIMAL_PLAYER_STAGE_TIMING");
        return env && std::strcmp(env, "1") == 0;
    }();
    return value;
}
static std::int64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
}
static std::uint64_t request = 0, next_request = 0, generation = 1;
// The input poll and drawable timestamp use host uptime on Apple.
static std::int64_t hostNow() {
#if defined(__APPLE__)
    return static_cast<std::int64_t>(clock_gettime_nsec_np(CLOCK_UPTIME_RAW));
#else
    return now();
#endif
}
static void event(const char* kind, const char* scene, bool ok = true, std::int64_t requestedAt = 0, int prefetched = -1) {
    if (!enabled()) return;
    PRIMAL_LOG_STREAM(Info, "Player") << "[Player.Stage] kind=" << kind << " ns=" << now()
        << " req=" << request << " gen=" << generation << " scene=" << (scene && *scene ? scene : "-")
        << " ok=" << int(ok) << " request_host_ns=" << requestedAt
        << " prefetch_ready=" << prefetched << std::endl;
}
struct Scope {
    const char* name;
    const std::string& scene;
    bool ok = false;
    Scope(const char* name, const std::string& scene) : name(name), scene(scene) {
        event(name, this->scene.c_str());
    }
    ~Scope() {
        if (!enabled()) return;
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.Stage] kind=" << name << "_end ns=" << now()
            << " req=" << request << " gen=" << generation << " scene=" << (scene.empty() ? "-" : scene)
            << " ok=" << int(ok) << std::endl;
    }
};
}
#include "WorldPlayback.inl"

// --- Run 录制（Part B，Docs/2026-09-05 规划）：渲染帧与捕获帧 1:1 ---
// 主循环每帧 PipelineRenderFrame 之后对离屏 RT 调 SaveRenderTargetAsPng，
// 一张 PNG 对应一次真实渲染、无丢帧（外部屏幕录制做不到）；读回 + PNG 编码
// 会拖慢循环，这是分析模式的可接受代价。视频编码不做在本进程——帧序列留给
// 编辑器侧用外部 ffmpeg 统一处理。

struct RecordConfig {
    bool enabled = false;
    std::string directory;     // frame_%04d.png 输出目录
    long max_frames = 0;       // 捕获帧上限（受 stride 影响计的是捕获数）；0 = 录到窗口关闭
    long stride = 1;           // 每 N 个渲染帧捕获 1 帧
    std::string metrics_path;  // 可选 CSV：frame,meanLuma,minLuma,maxLuma,captureMs
};

// IEEE 754 half → float（DebugReadRenderTarget 返回 RGBA16F）。不用
// _Float16——Linux x86 工具链支持不齐。
float HalfToFloat(std::uint16_t half)
{
    const std::uint32_t sign = static_cast<std::uint32_t>(half & 0x8000u) << 16;
    const std::uint32_t exp = (half >> 10) & 0x1Fu;
    const std::uint32_t man = half & 0x03FFu;
    std::uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // 半精度 subnormal → 规格化 float：左移找隐含位，指数同步回退。
            std::uint32_t e = 0;
            std::uint32_t m = man;
            while ((m & 0x0400u) == 0) { m <<= 1; ++e; }
            bits = sign | ((113u - e) << 23) | ((m & 0x03FFu) << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (man << 13); // inf/nan
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float out = 0.f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Rec.709 线性亮度统计，HDR 原值不截断（对齐 Primal.CliFramework/FrameMetrics
// 与 editor.metrics 的口径，两条通道的数字可直接对比）。
struct FrameLumaStats { double mean_luma; float min_luma; float max_luma; };

FrameLumaStats ComputeLumaStats(const std::uint16_t* rgba16f, std::size_t pixel_count)
{
    if (pixel_count == 0) return {0.0, 0.f, 0.f};
    double sum = 0.0;
    float mn = FLT_MAX, mx = -FLT_MAX;
    for (std::size_t i = 0; i < pixel_count; ++i) {
        const float r = HalfToFloat(rgba16f[i * 4 + 0]);
        const float g = HalfToFloat(rgba16f[i * 4 + 1]);
        const float b = HalfToFloat(rgba16f[i * 4 + 2]);
        const float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        sum += luma;
        mn = std::min(mn, luma);
        mx = std::max(mx, luma);
    }
    return {sum / static_cast<double>(pixel_count), mn, mx};
}

bool EnsureDirectory(const std::string& path)
{
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
    if (ec) {
        std::fprintf(stderr, "[player] cannot create record dir %s: %s\n",
                     path.c_str(), ec.message().c_str());
    }
    return !ec;
}

std::string ExeDir()
{
    std::vector<char> buf(4096, 0);
#if defined(__APPLE__)
    std::uint32_t size = static_cast<std::uint32_t>(buf.size());
    if (_NSGetExecutablePath(buf.data(), &size) != 0) return {};
#elif defined(_WIN32)
    const DWORD len = ::GetModuleFileNameA(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (len == 0 || len >= buf.size()) return {};
    buf[len] = '\0';
#else
    const ssize_t len = readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (len <= 0) return {};
    buf[len] = '\0';
#endif
    std::string exe(buf.data());
    auto slash = exe.find_last_of("/\\");
    return slash == std::string::npos ? std::string() : exe.substr(0, slash);
}

// Workbench replaces the two-number file atomically, including during Play.
// Commit both rates together before advancing the next batch of logic steps.
bool ApplyWorkbenchFluidRates(const std::filesystem::path& file, std::array<float, 2>& previous) {
#if defined(_WIN32)
    // Allow the editor to atomically replace this file while we read the old pair.
    HANDLE handle = CreateFileW(file.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) return false;
    char buffer[128];
    DWORD size = 0;
    const bool ok = ReadFile(handle, buffer, sizeof(buffer), &size, nullptr) != 0;
    CloseHandle(handle);
    if (!ok || size == sizeof(buffer)) return false;
    std::istringstream input{std::string(buffer, size)};
#else
    std::ifstream input(file);
#endif
    std::array<float, 2> rates{};
    char extra;
    if (!(input >> rates[0] >> rates[1]) || (input >> extra)) return false;
    if (rates == previous) return true;
    if (!FluidSessionSetTimeScales(rates[0], rates[1])) return false;
    previous = rates;
    return true;
}

} // namespace

#if !defined(TARGET_OS_IPHONE) || !TARGET_OS_IPHONE
int main(int argc, char** argv)
#else
// iOS 宿主（Samples/LiveScanRelighting/host）：UIApplicationMain 入口在
// player_ios_main.mm，didFinishLaunching 后台线程调本函数（同一装配/主循环
// 代码，单事实源）。签名 extern "C" 供 .mm 消费。
extern "C" int player_main(int argc, char** argv)
#endif
{
    if (argc == 2 && std::strcmp(argv[1], "--capabilities") == 0) {
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
        constexpr auto host = "ios";
        constexpr auto window = "true", audio = "false";
#elif defined(__APPLE__)
        constexpr auto host = "macos";
        constexpr auto window = "true", audio = "true";
#elif defined(_WIN32)
        constexpr auto host = "windows";
#if defined(PRIMAL_PLAYER_WINDOW)
        constexpr auto window = "true", audio = "false";
#else
        constexpr auto window = "false", audio = "false";
#endif
#else
        constexpr auto host = "linux";
#if defined(PRIMAL_PLAYER_WINDOW)
        constexpr auto window = "true", audio = "false";
#else
        constexpr auto window = "false", audio = "false";
#endif
#endif
#ifdef PRIMAL_PLAYER_WITH_VULKAN
        constexpr auto world_gi_built = "true";
#else
        constexpr auto world_gi_built = "false";
#endif
        std::printf("{\"host\":\"%s\",\"window\":%s,\"focusPause\":%s,\"contentMenu\":%s,"
                    "\"audioPlayback\":%s,\"headlessSimulation\":true,\"deviceRecreation\":false,\"vulkanWorldGIBuilt\":%s}\n",
                    host, window, window, window, audio, world_gi_built);
        return 0;
    }
    std::string scene_path, world_path, save_directory, load_slot;
    bool previous_revision=false;
    std::string fluid_case_path;
    float fluid_view_yaw_offset = 0.0f;
    std::optional<float> fluid_view_elevation;
    std::filesystem::path fluid_rates_file;
    bool mode_selected = false;
    bool world_gi = false;
    bool backend_selected = false;
    std::uint32_t width = 1280, height = 720;
#if defined(__APPLE__)
    std::uint32_t platform = kPlatformMetal;
#elif defined(_WIN32)
    std::uint32_t platform = kPlatformD3D12; // 无 Vulkan 树时由启动参数/能力覆盖
#else
    std::uint32_t platform = kPlatformVulkan;
#endif
    bool headless = false;
    std::string incompatible_headless_option;
    bool offscreen = false;
    bool debug_backend = false;
    bool fixed_size = false; // --fixed：窗口不可缩放（显示分辨率=渲染分辨率）
#if defined(PRIMAL_IOS)
    std::uint32_t render_mode = 0; // Mobile starts in Forward, including after scan finalization.
#else
    std::uint32_t render_mode = 3; // Deferred+Shadow+AO+GI（编辑器默认档一致）
#endif
    std::uint32_t editor_mode = 0; // 0=真 runtime 路径；1=编辑器路径（--editor-mode 诊断旗标）
    std::string input_bindings_path; // --input-bindings：显式映射文件（默认包旁 input.bindings）
    std::string ui_doc_cli;          // runtime-ui S1：--ui-doc <path.pui.json>
    std::string ui_dump_tga;         // --ui-dump-tga <path>：首帧布局后写软件栅格 TGA
    std::string ui_dump_png;         // --ui-dump-png <path>：同上写 PNG（Gate A / editor.diff）
    // gameplay S2：dry-run 固定步长模式（--dryrun N --trace-out <csv>）。
    long dryrun_frames = 0;
    std::string trace_out_path;
    unsigned render_hz = 0;
    std::uint64_t logic_limit = 0;
    std::string clock_trace_path, fluid_trace_path, neural_observation_path;
    std::string animation_trace_path;	// character-animation S1：逐逻辑步关节位姿 CSV
    RecordConfig record;

    for (int i = 1; i < argc; ++i) {
        const std::string_view option_name(argv[i]);
        if (option_name == "--world-gi" || option_name == "--backend" || option_name == "--debug" || option_name == "--dryrun" ||
            option_name == "--render-hz" || option_name == "--clock-trace" || option_name == "--fixed" ||
            option_name == "--input-bindings" || option_name == "--mode" || option_name == "--editor-mode" ||
            option_name == "--offscreen" || option_name == "--width" || option_name == "--height" ||
            option_name.starts_with("--record") || option_name.starts_with("--fluid-"))
            incompatible_headless_option = argv[i];
        const auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (std::strcmp(argv[i], "--scene") == 0 && next()) scene_path = argv[i];
        else if (option_name == "--world" && next()) world_path = argv[i];
        else if (option_name == "--save-dir" && next()) save_directory = argv[i];
        else if ((option_name == "--load-slot" || option_name == "--load-previous") && next()) {
            load_slot=argv[i];
            previous_revision=option_name=="--load-previous";
        }
        else if (std::strcmp(argv[i], "--width") == 0 && next()) width = static_cast<std::uint32_t>(std::atoi(argv[i]));
        else if (std::strcmp(argv[i], "--height") == 0 && next()) height = static_cast<std::uint32_t>(std::atoi(argv[i]));
        else if (std::strcmp(argv[i], "--headless") == 0) headless = true;
        else if (std::strcmp(argv[i], "--offscreen") == 0) offscreen = true;
        else if (std::strcmp(argv[i], "--world-gi") == 0) world_gi = true;
        else if (std::strcmp(argv[i], "--backend") == 0) {
            backend_selected = true;
            const char* name = next();
            if (name && std::strcmp(name, "vulkan") == 0) platform = kPlatformVulkan;
            else if (name && std::strcmp(name, "metal") == 0) platform = kPlatformMetal;
            else if (name && std::strcmp(name, "d3d12") == 0) platform = kPlatformD3D12;
            else { std::fprintf(stderr, "[player] --backend expects vulkan, metal, or d3d12\n"); return 2; }
        }
        else if (std::strcmp(argv[i], "--debug") == 0) debug_backend = true;
        else if (std::strcmp(argv[i], "--fixed") == 0) fixed_size = true;
        else if (std::strcmp(argv[i], "--mode") == 0 && next()) {
            mode_selected = true;
            render_mode = static_cast<std::uint32_t>(std::atoi(argv[i]));
        }
        else if (std::strcmp(argv[i], "--editor-mode") == 0 && next()) editor_mode = static_cast<std::uint32_t>(std::atoi(argv[i]));
        else if (std::strcmp(argv[i], "--input-bindings") == 0 && next()) input_bindings_path = argv[i];
        else if (std::strcmp(argv[i], "--ui-doc") == 0 && next()) ui_doc_cli = argv[i];
        else if (std::strcmp(argv[i], "--ui-dump-tga") == 0 && next()) ui_dump_tga = argv[i];
        else if (std::strcmp(argv[i], "--ui-dump-png") == 0 && next()) ui_dump_png = argv[i];
        else if (std::strcmp(argv[i], "--fluid-case") == 0 && next()) fluid_case_path = argv[i];
        else if (std::strcmp(argv[i], "--fluid-view-degrees") == 0 ||
                 std::strcmp(argv[i], "--fluid-elevation-degrees") == 0) {
            const char* option = argv[i];
            const bool elevation = std::strcmp(option, "--fluid-elevation-degrees") == 0;
            if (!next()) {
                std::fprintf(stderr, "[player] %s requires an angle in degrees\n", option);
                return 2;
            }
            char* end = nullptr;
            const float degrees = std::strtof(argv[i], &end);
            if (end == argv[i] || *end || !std::isfinite(degrees) ||
                (elevation && (degrees < 0.0f || degrees >= 90.0f))) {
                std::fprintf(stderr, "[player] %s expects %s\n", option,
                    elevation ? "an elevation in [0, 90) degrees" : "a finite azimuth offset in degrees");
                return 2;
            }
            if (elevation) fluid_view_elevation = degrees * 0.01745329252f;
            else fluid_view_yaw_offset = std::remainder(degrees, 360.0f) * 0.01745329252f;
        }
        else if (std::strcmp(argv[i], "--fluid-rates-file") == 0 && next())
            fluid_rates_file = std::filesystem::u8path(argv[i]);
        else if (std::strcmp(argv[i], "--record") == 0 && next()) {
            record.enabled = true;
            record.directory = argv[i];
        }
        else if (std::strcmp(argv[i], "--record-frames") == 0 && next()) record.max_frames = std::atol(argv[i]);
        else if (std::strcmp(argv[i], "--record-every") == 0 && next()) record.stride = std::atol(argv[i]);
        else if (std::strcmp(argv[i], "--record-metrics") == 0 && next()) record.metrics_path = argv[i];
        // gameplay S2：dry-run——固定 dt=1/60 跑 N 帧后落 trace CSV 并正常退出
        //（确定性：同包同帧数两轮 CSV 逐位一致；供 gameplay.dryrun 命令消费）。
        else if (std::strcmp(argv[i], "--dryrun") == 0 && next()) dryrun_frames = std::atol(argv[i]);
        else if (std::strcmp(argv[i], "--trace-out") == 0 && next()) trace_out_path = argv[i];
        else if (std::strcmp(argv[i], "--clock-trace") == 0 && next()) clock_trace_path = argv[i];
        else if (std::strcmp(argv[i], "--fluid-trace") == 0 && next()) fluid_trace_path = argv[i];
        else if (std::strcmp(argv[i], "--neural-observation") == 0 && next()) neural_observation_path = argv[i];
        else if (std::strcmp(argv[i], "--animation-trace") == 0 && next()) animation_trace_path = argv[i];
        else if (std::strcmp(argv[i], "--render-hz") == 0 || std::strcmp(argv[i], "--logic-steps") == 0) {
            const char* option = argv[i];
            const char* value = next();
            std::uint64_t parsed{};
            const char* end = value ? value + std::strlen(value) : nullptr;
            if (!value || !*value) { std::fprintf(stderr, "[player] missing %s value\n", option); return 2; }
            const auto result = std::from_chars(value, end, parsed);
            if (result.ec != std::errc{} || result.ptr != end || parsed == 0) {
                std::fprintf(stderr, "[player] %s needs a positive integer\n", option);
                return 2;
            }
            if (std::strcmp(option, "--logic-steps") == 0) logic_limit = parsed;
            else if (parsed <= 1000) render_hz = static_cast<unsigned>(parsed);
            else { std::fprintf(stderr, "[player] --render-hz exceeds 1000 Hz\n"); return 2; }
        }
        else {
            std::fprintf(stderr, "[player] unknown arg: %s\n", argv[i]);
            std::fprintf(stderr, "usage: PrimalPlayer --scene <pkg> [--fluid-case <file>] [--width W] [--height H] [--backend metal|vulkan|d3d12] [--world-gi] [--offscreen] [--fixed] [--debug] [--mode 0..3] [--editor-mode 0|1]\n");
            std::fprintf(stderr, "                   [--record <dir>] [--record-frames N] [--record-every N] [--record-metrics <file.csv>]\n");
            std::fprintf(stderr, "                   [--dryrun N] [--trace-out <file.csv>]\n");
            std::fprintf(stderr, "                   [--render-hz H] [--logic-steps N] [--clock-trace <file.csv>] [--fluid-trace <file.csv>]\n");
            std::fprintf(stderr, "                   [--neural-observation <file.csv>]\n");
            std::fprintf(stderr, "                   [--fluid-rates-file <workbench live smoke and water rates file>]\n");
            std::fprintf(stderr, "                   [--fluid-view-degrees <preview azimuth offset>] [--fluid-elevation-degrees <angle in [0,90)>]\n");
            std::fprintf(stderr, "       PrimalPlayer --headless --scene <pkg> --logic-steps N [--trace-out <file.csv>]\n");
            std::fprintf(stderr, "       PrimalPlayer --world <project.primalworld> [--save-dir <directory>] [--load-slot <slot> | --load-previous <slot>] [--headless --logic-steps N]\n");
            std::fprintf(stderr, "       PrimalPlayer --capabilities\n");
            return 2;
        }
    }
    if (world_gi) {
        const bool allowedBackend = !backend_selected || platform == kPlatformVulkan ||
                                    platform == kPlatformMetal || platform == kPlatformD3D12;
        if (!allowedBackend || editor_mode != 0 ||
            (mode_selected && render_mode != 3) || !fluid_case_path.empty()) {
            std::fprintf(stderr, "[player] --world-gi requires a Vulkan, Metal, or D3D12 scene, runtime pipeline and mode 3\n");
            return 2;
        }
        if (!backend_selected) {
#ifdef PRIMAL_PLAYER_WITH_VULKAN
            platform = kPlatformVulkan;
#else
            platform = kPlatformMetal;
#endif
        }
        render_mode = 3;
    }
    if (headless && (!logic_limit || (scene_path.empty() && world_path.empty()) || !incompatible_headless_option.empty())) {
        std::fprintf(stderr, "[player] --headless requires --scene and positive --logic-steps");
        if (!incompatible_headless_option.empty())
            std::fprintf(stderr, " and cannot use %s", incompatible_headless_option.c_str());
        std::fputc('\n', stderr);
        return 2;
    }
    if (dryrun_frames > 0 && (logic_limit || render_hz)) {
        std::fprintf(stderr, "[player] --dryrun uses one fixed update per rendered frame; use --logic-steps with --render-hz for real-time scheduling\n");
        return 2;
    }
    if (!fluid_trace_path.empty() && fluid_case_path.empty()) {
        std::fprintf(stderr, "[player] --fluid-trace requires --fluid-case\n");
        return 2;
    }
    if (!fluid_rates_file.empty()) {
        std::error_code ec;
        fluid_rates_file = std::filesystem::absolute(fluid_rates_file, ec);
        if (ec || fluid_case_path.empty()) {
            std::fprintf(stderr, "[player] --fluid-rates-file requires a valid path and --fluid-case\n");
            return 2;
        }
    }
    std::ofstream clock_trace, fluid_trace;
    std::optional<PlayerNeuralObserver> neural_observer;
    if (!neural_observation_path.empty()) {
        neural_observer.emplace(neural_observation_path);
        if (!neural_observer->ready()) {
            std::fprintf(stderr, "[player] cannot open neural observation trace %s\n", neural_observation_path.c_str());
            return 2;
        }
    }
    if (!clock_trace_path.empty()) {
        clock_trace.open(clock_trace_path);
        if (!clock_trace) { std::fprintf(stderr, "[player] cannot open clock trace %s\n", clock_trace_path.c_str()); return 2; }
        clock_trace << "render_frame,elapsed_ns,first_step,step_count,last_step,render_ok,blit_ok,dropped_steps\n";
    }
    if (!fluid_trace_path.empty()) {
        fluid_trace.open(fluid_trace_path);
        if (!fluid_trace) { std::fprintf(stderr, "[player] cannot open fluid trace %s\n", fluid_trace_path.c_str()); return 2; }
        fluid_trace << std::setprecision(17) << "step,seconds,count,state_hash,x,y,z,vx,vy,vz\n";
    }
    // Resolve CLI paths while the caller's working directory is still active.
    // Older graphical launchers also pass inputs relative to the engine executable.
    const std::string dir = ExeDir();
    auto resolvePath = [&](std::string& arg, bool input) {
        if (arg.empty()) return true;
        std::error_code ec;
        auto path = std::filesystem::u8path(arg);
        if (path.is_absolute()) return true;
        auto resolved = std::filesystem::absolute(path, ec);
        if (ec) return false;
        if (input && !headless && !dir.empty() && !std::filesystem::exists(resolved, ec)) {
            auto bundled = std::filesystem::u8path(dir) / path;
            if (std::filesystem::exists(bundled, ec)) resolved = bundled;
        }
        auto utf8 = resolved.u8string();
        arg.assign(reinterpret_cast<const char*>(utf8.data()), utf8.size());
        return true;
    };
    if (!resolvePath(world_path,true) || !resolvePath(save_directory,false) || !resolvePath(scene_path, true) || !resolvePath(fluid_case_path, true) ||
        !resolvePath(input_bindings_path, true) || !resolvePath(trace_out_path, false) ||
        !resolvePath(animation_trace_path, false) ||
        !resolvePath(record.directory, false) || !resolvePath(record.metrics_path, false)) {
        std::fprintf(stderr, "[player] cannot resolve argument paths from the working directory\n");
        return 2;
    }
    player_stage::event("startup_load", "-");
    WorldPlayback worldPlayer;
    const bool hasWorld = !world_path.empty();
    std::string worldError;
    if (hasWorld) {
        if (!scene_path.empty() || !fluid_case_path.empty() || !worldPlayer.loadPackage(world_path,worldError)) {
            PRIMAL_LOG_STREAM(Error,"World") << "invalid world launch " << worldError << std::endl;
            return 2;
        }
        auto& session=worldPlayer.session;
        session.project=worldPlayer.package.project;
        session.active=worldPlayer.package.entry;
        worldPlayer.slotDirectory=save_directory.empty() ? world::saveDirectory(session.project) : std::filesystem::path(save_directory);
        if (worldPlayer.slotDirectory.empty() || (!load_slot.empty() &&
            (!world::safeKey(load_slot) || !worldPlayer.load(load_slot,session,worldError,previous_revision)))) {
            PRIMAL_LOG_STREAM(Error,"World") << "invalid save directory or slot " << worldError << std::endl;
            return 2;
        }
        if (!load_slot.empty() && !worldPlayer.validateSuspended(session,worldError)) {
            PRIMAL_LOG_STREAM(Error,"World") << worldError << std::endl; return 2;
        }
        scene_path=worldPlayer.package.scenes.at(session.active);
    } else if (!load_slot.empty() || !save_directory.empty()) {
        PRIMAL_LOG_STREAM(Error,"World") << "save options require --world" << std::endl;
        return 2;
    }
    if ((scene_path.empty() && fluid_case_path.empty()) || width == 0 || height == 0) {
        std::fprintf(stderr, "usage: PrimalPlayer [--scene <pkg>] [--fluid-case <file>] [--width W] [--height H]\n");
        return 2;
    }
    if (record.enabled) {
        if (record.directory.empty()) {
            std::fprintf(stderr, "[player] --record requires a directory\n");
            return 2;
        }
        if (record.stride < 1) record.stride = 1;
        if (record.max_frames < 0) record.max_frames = 0;
        if (!EnsureDirectory(record.directory)) return 2;
    }

    // 引擎 shader blob 按 cwd 相对路径解析——切到 exe 目录（Darwin/<config>）。
    // R16-B：chdir 换 std::filesystem::current_path（POSIX-only 符号，Windows 无）。
    if (!headless && !dir.empty()) {
        std::error_code cwdEc;
        std::filesystem::current_path(std::filesystem::path(dir), cwdEc);
        if (cwdEc)
            std::fprintf(stderr, "[player] chdir(%s) failed — shader blob may not load\n", dir.c_str());
    }

    player_stage::event("startup_prepare", hasWorld ? worldPlayer.session.active.c_str() : "-");
    RuntimeScene scene;
    const world::Snapshot* initialSnapshot = load_slot.empty() ? nullptr : &worldPlayer.session.scenes.at(worldPlayer.session.active);
    if (hasWorld) {
        if (!worldPlayer.prepare(worldPlayer.session.active,initialSnapshot,scene,worldPlayer.instances,worldError)) {
            PRIMAL_LOG_STREAM(Error,"World") << worldError << std::endl;
            return 2;
        }
    } else if (!scene_path.empty()) {
        if (!LoadRuntimeScene(scene_path, scene)) return 2;
    } else {
        scene.scene_name = "Native Fluid";
        if (!mode_selected) render_mode = 1;
        scene.env[0] = 0.72f;
        scene.env[1] = 0.81f;
        scene.env[2] = 0.93f;
        scene.env[3] = 0.45f;
        RuntimeEntity camera;
        camera.name = "Fluid preview camera";
        camera.has_camera = camera.camera_is_main = true;
        camera.pos[1] = 1.32f;
        camera.pos[2] = -1.85f;
        camera.rot[0] = 0.43f;
        scene.entities.push_back(camera);
        RuntimeEntity floor;
        floor.name = "Fluid basin floor";
        floor.builtin = "box";
        floor.pos[1] = -0.06f;
        floor.scl[0] = floor.scl[2] = 3.5f;
        floor.scl[1] = 0.10f;
        scene.entities.push_back(floor);
        RuntimeEntity light;
        light.name = "Fluid preview key light";
        light.has_light = true;
        light.pos[0] = -1.0f;
        light.pos[1] = 2.0f;
        light.pos[2] = -1.0f;
        light.light_type = 1;
        light.light_range = 8.0f;
        light.light_intensity = 6.0f;
        scene.entities.push_back(light);
        std::fprintf(stderr, "[player] running native fluid preview scene\n");
    }

    void* host_view = nullptr;
    if (!headless) {
#if defined(__APPLE__) && defined(PRIMAL_PLAYER_WINDOW) && !defined(PRIMAL_PLAYER_VULKAN_SURFACE)
        if (platform == kPlatformVulkan) {
            std::fprintf(stderr, "[player] Vulkan needs a desktop build configured with ENABLE_VULKAN=ON\n");
            return 3;
        }
#endif
        if (InitializeEngine(platform, debug_backend ? 1u : 0u) == 0) {
            std::fprintf(stderr, "[player] InitializeEngine failed (cwd=%s)\n", dir.c_str());
            return 3;
        }

        if (GetEngineRHIPlatform() != platform) {
            std::fprintf(stderr, "[player] active RHI differs from the requested backend\n");
            ShutdownEngine();
            return 3;
        }
        std::fprintf(stderr, "[player] active RHI backend=%s\n",
                     platform == kPlatformVulkan ? "vulkan" : (platform == kPlatformD3D12 ? "d3d12" : "metal"));

        // PlayerImportCookedMesh 依赖 JobSystem/AsyncResourceLoader（LoadMeshAsync 在
        // JobSystem 未运行时直接拒绝请求）——编辑器在启动序列里调
        // InitializeAssetSystem，宿主此前漏调导致所有 mesh 实体被拒（存量问题③）。
        if (InitializeAssetSystem() == 0) {
            std::fprintf(stderr, "[player] InitializeAssetSystem failed — mesh import unavailable\n");
            return 3;
        }

#if defined(PRIMAL_PLAYER_WINDOW)
        if (!offscreen) {
            host_view = PlayerWindowCreate(static_cast<int>(width), static_cast<int>(height),
                                           ("Prism Player — " + scene.scene_name).c_str(),
                                           fixed_size ? 0 : 1);
            if (!host_view) { std::fprintf(stderr, "[player] window create failed\n"); return 3; }
        }
#endif

        SetPipelineViewportSize(width, height);
        const std::uint64_t device = GetEngineDeviceHandle();
        if (device == 0 || !(world_gi ? CreateVulkanWorldGIPipeline(device) : CreateStandardRenderPipeline(device))) {
            std::fprintf(stderr, "[player] CreateStandardRenderPipeline failed\n");
            return 3;
        }
        if (world_gi) {
            const char* api = (platform == kPlatformMetal) ? "Metal" : (platform == kPlatformD3D12 ? "D3D12" : "Vulkan");
            std::fprintf(stderr, "[player] world GI ready: %s deferred, surface cache, software BVH and bounce GI\n", api);
        }
        PipelineSetEditorMode(editor_mode); // 0=runtime；1=编辑器路径（诊断对照用）
#if defined(PRIMAL_SCAN_LIDAR)
        PipelineApplyModePreset(0); // Lightweight preview until scan finalization.
#else
        PipelineApplyModePreset(render_mode);
#endif
    }

    ChosenCamera camera{};
    std::vector<std::uint64_t> mesh_entities;
    std::vector<std::uint64_t> script_handles;
    ImportedAssets texture_cache;
    const auto shutdown_scene = [&]() {
        if (neural_observer) neural_observer->NewScene();
        if (headless) {
            for (const auto handle : script_handles) ScriptDestroyForEntity(handle);
            for (const auto& emitter : g_pfx_emitters) PfxEmitterRemove(emitter.second);
            GameplayClear();
            NavigationClear();
            for (const auto& joint : g_scene_joints) PhysicsJointRemove(joint.first);
            for (const auto& e : scene.entities) {
                if (e.engine_entity == kInvalidEntityId) continue;
                if (e.has_character) PhysicsCharacterRemoveEntity(e.engine_entity);
                if (e.has_rigidbody) RemoveEntityRigidBody(e.engine_entity);
                if (e.has_collider) RemoveEntityCollider(e.engine_entity);
                if (e.soft_id != 0) PhysicsSoftRemoveV1(e.soft_id);
                if (e.soft_asset != 0) PhysicsSoftReleaseAssetV1(e.soft_asset);
                DestroyEntity(e.engine_entity);
            }
            PhysicsShutdown();
            return;
        }
        FluidSessionStop();
        DestroyStandardRenderPipeline();  // WaitIdle and release all borrowing descriptors first.
        ReleaseSceneGeometry(scene, PlayerWaitForSceneIdle());
        std::size_t owned = 0, released = 0;
        for (const auto& entry : texture_cache) {
            if (static_cast<std::uint32_t>(entry.second.id) == kInvalidEntityId) continue;
            ++owned;
            released += PipelineReleaseCookedTexture(entry.second.id);
        }
        if (scene.visual_budget.targetWorkUs || released != owned)
            PRIMAL_LOG_STREAM(Info, "Player") << "[VisualBudget] owned_textures=" << owned
                << " released_textures=" << released << std::endl;
        texture_cache.clear();
        for (const auto handle : script_handles) ScriptDestroyForEntity(handle);
        ShutdownAssetSystem();
        ShutdownEngine();
#if defined(PRIMAL_PLAYER_WINDOW)
        PlayerWindowDestroy();
#endif
    };
    using WorldCallback = std::function<int(const char*,const char*,const float*,char*,unsigned)>;
    WorldCallback callback=[&](const char* op,const char* key,const float* position,char* result,unsigned capacity) {
        std::string message;
        const bool ok=worldPlayer.request(scene,op,key,position,message);
        if (capacity) std::snprintf(result,capacity,"%s",message.c_str());
        return ok ? 1 : 0;
    };
    struct ClearWorldCallback {
        bool active;
        ~ClearWorldCallback() { if (active) WorldSetScriptHost(nullptr,nullptr); }
    } clearWorldCallback{hasWorld};
    if (hasWorld) WorldSetScriptHost([](void* ctx,const char* op,const char* key,const float* pos,char* result,unsigned cap) {
        return (*static_cast<WorldCallback*>(ctx))(op,key,pos,result,cap);
    },&callback);
    bool hadSlotMaterials = false;
    auto beginWorldMaterials = [&] {
        const bool keyed = std::any_of(scene.entities.begin(), scene.entities.end(),
                                       [](const auto& e) { return !e.material_textures.empty(); });
        if (!keyed) {
            if (!hadSlotMaterials) return true;
            hadSlotMaterials = false;
            return PipelineBeginWorldMaterials(0, 0, 0) != 0;
        }
        hadSlotMaterials = true;
        std::array<std::unordered_set<std::string>, kMaxTextureSlots> unique;
        auto collect = [&](const MaterialPaths& paths) {
            for (size_t role = 0; role < paths.size(); ++role)
                if (!paths[role].empty()) unique[role].insert(ResolveAssetPath(paths[role], scene_path));
        };
        for (const auto& e : scene.entities) {
            collect(e.tex_paths);
            for (const auto& entry : e.material_textures) collect(entry.second);
        }
        const auto albedo = std::uint32_t(unique[0].size());
        const auto normal = std::uint32_t(unique[1].size());
        const auto orm = std::uint32_t(unique[2].size());
        PRIMAL_LOG_STREAM(Info, "Player") << "Material textures albedo=" << albedo << " normal=" << normal << " orm=" << orm;
        return PipelineBeginWorldMaterials(albedo, normal, orm) != 0;
    };
    auto injectWorldScene = [&](const world::Snapshot* saved) {
        player_stage::Scope injection("inject", worldPlayer.session.active);
        if (!headless && !beginWorldMaterials()) {
            worldError = "cannot prepare material arrays for world";
            PRIMAL_LOG_STREAM(Error,"Player") << worldError;
            return false;
        }
        WorldSetRestoringScripts(saved!=nullptr);
        if (!headless) PipelineSetSceneAssetContext(std::filesystem::path(scene_path).parent_path().string().c_str(), scene.scene_name.c_str());
        const auto ok=InjectScene(scene,scene_path,texture_cache,camera,mesh_entities,script_handles,headless,false,nullptr,hasWorld);
        WorldSetRestoringScripts(0);
        if (!ok) { worldError="scene injection failed"; return false; }
        injection.ok = !saved || worldPlayer.restore(scene,*saved,worldError);
        return injection.ok;
    };
    if (!injectWorldScene(initialSnapshot) ||
        (!headless && camera.entity_id == kInvalidEntityId)) {
        std::fprintf(stderr, "[player] scene injection failed\n");
        shutdown_scene();
        return 3;
    }
    if (!fluid_case_path.empty() && !FluidSessionStartCase(fluid_case_path.c_str())) {
        std::fprintf(stderr, "[player] fluid case failed to start: %s\n", fluid_case_path.c_str());
        shutdown_scene();
        return 3;
    }
    if (scene_path.empty() && !fluid_case_path.empty()) {
        float minimum[3]{}, maximum[3]{};
        const auto kind = FluidSessionGetPreviewBounds(minimum, maximum);
        if (kind) {
            if (!FluidSessionSetPreviewStudio(1)) {
                std::fprintf(stderr, "[player] fluid preview lighting could not initialize\n");
                shutdown_scene();
                return 3;
            }
            const bool liquidBasin = kind == 1;
            const float aspect = static_cast<float>(width) / height;
            // Frame the whole burst once. A fixed ground reference makes lateral
            // growth and the returning smoke at the rim visible throughout the shot.
            const float heightMeters = liquidBasin ? maximum[1] - minimum[1] : 6.35f;
            const float depthMeters = liquidBasin ? maximum[2] - minimum[2] : 3.5f;
            const float subjectWidth = liquidBasin ? maximum[0] - minimum[0] : 4.8f;
            const float frameHeight = std::max(heightMeters, subjectWidth / aspect);
            const float distance = frameHeight * (liquidBasin ? 0.86f : 0.97f) +
                depthMeters * (liquidBasin ? 0.38f : 0.18f);
            camera.rot[0] = fluid_view_elevation.value_or(liquidBasin ? 0.35f : 0.07f);
            camera.rot[1] = (liquidBasin ? 0.60f : 0.18f) + fluid_view_yaw_offset;
            const float center[] = {(minimum[0] + maximum[0]) * 0.5f,
                liquidBasin ? minimum[1] + heightMeters * 0.23f : heightMeters * 0.47f,
                (minimum[2] + maximum[2]) * 0.5f};
            const float offset[] = {-std::sin(camera.rot[1]) * std::cos(camera.rot[0]),
                std::sin(camera.rot[0]), -std::cos(camera.rot[1]) * std::cos(camera.rot[0])};
            for (int i = 0; i < 3; ++i) camera.pos[i] = center[i] + distance * offset[i];
            const float scale[] = {1.f, 1.f, 1.f};
            SetEntityTransform(camera.entity_id, camera.pos, camera.rot, scale);
        }
    }

    // iOS M1（LiveScanRelighting）：捕获场景第一个点光源作为拖灯对象
    //（InjectScene 已回填 engine_entity）。拖动增量在主循环里按相机基向量
    // 投影到世界（见下方 windowed 输入块的 iOS 分支）。
#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE && !defined(PRIMAL_SCAN_LIDAR)
    std::uint32_t drag_light_entity = kInvalidEntityId;
    float drag_light_pos[3] = {0.f, 0.f, 0.f};
    for (const auto& e : scene.entities) {
        if (e.has_light && e.light_type == 1 /* Point */ &&
            e.engine_entity != kInvalidEntityId) {
            drag_light_entity = e.engine_entity;
            GetEntityTransform(drag_light_entity, drag_light_pos, nullptr, nullptr);
            std::fprintf(stderr, "[player] drag light entity=%u '%s' pos=(%.2f,%.2f,%.2f)\n",
                         drag_light_entity, e.name.c_str(),
                         drag_light_pos[0], drag_light_pos[1], drag_light_pos[2]);
            break;
        }
    }
#endif
    const char* graphEntry = std::getenv("PRIMAL_TEST_PLAYER_GRAPH_ENTRY");
    const bool useSceneCamera = !headless && UsesSceneCameraEntry();
    std::uint32_t camera_id = kInvalidEntityId;
    const auto activateCamera = [&] {
        if (headless) return true;
        const float aspect = static_cast<float>(width) / height;
        // The render slot takes degrees / 180. The ECS projection takes radians.
        camera_id = ::CreateCamera(camera.entity_id, camera.fov_deg / 180.f, aspect, camera.near_z, camera.far_z);
        if (camera_id == kInvalidEntityId) {
            worldError = "could not create scene camera";
            return false;
        }
        if (useSceneCamera && !AddEntityCamera(camera.entity_id, 0, camera.fov_deg * 3.14159265f / 180.f,
                                              aspect, camera.near_z, camera.far_z, nullptr)) {
            RemoveCamera(camera_id);
            camera_id = kInvalidEntityId;
            worldError = "failed to attach the scene camera component";
            return false;
        }
        return true;
    };
    if (!activateCamera()) {
        PRIMAL_LOG_STREAM(Error, "Player") << worldError << std::endl;
        return 3;
    }

    // audio S2：场景混音行注册（master/分组——未列出的分组 play 时会被拒，
    // 配置拼错要暴露；S2 场景级就是事实源）
    bool uses_scene_hierarchy=false;
    const auto startSceneAudio = [&] {
    if (hasWorld) AudioResetMixer();
    if (!scene.audio_mix.empty()) {
        float master = -1.f;
        // master 行：group 名 "master" 保留
        for (const auto& m : scene.audio_mix) {
            if (m.group == "master") master = m.gain;
            else AudioSetGroupGain(m.group.c_str(), m.gain);
        }
        if (master >= 0.f) AudioSetMasterGain(master);
    }

    // audio S2：宿主播放回调（Lua audio.play → AudioPlay → 此处 → 平台）。
    // 路径走包内相对解析（与 script/audio 行同源）；分组混音在引擎侧完成。
    g_audio_scene_path = scene_path;
    uses_scene_hierarchy = std::any_of(scene.entities.begin(), scene.entities.end(),
        [](const RuntimeEntity& e) { return !e.transform_parent.empty(); });
    AudioSetHostPlay(headless ? nullptr : reinterpret_cast<void*>(&PlayerHostAudioPlay));

    // audio S1（2026-10-14）：autoplay 音源注入后即播。解码层先过 WAV 头解析
    // （确定性元信息 + 坏文件早失败）；播放交平台（macOS AVAudioPlayer），
    // 无窗口平台只解码不发声（E2E/CI 路径仍可断言元信息）。
    for (auto& e : scene.entities) {
        if (!e.prefab_instance.empty()) { StartPrefabAudio(e, headless); continue; }
        if (headless || e.audio_path.empty() || !e.audio_autoplay) continue;
        const auto audio_abs = ResolveAssetPath(e.audio_path, scene_path);
        PlayerWavInfo info{};
        bool wav_parsed = false;
        if (std::FILE* f = std::fopen(audio_abs.c_str(), "rb")) {
            std::vector<unsigned char> header(4096, 0);
            const std::size_t got = std::fread(header.data(), 1, header.size(), f);
            std::fclose(f);
            wav_parsed = AudioParseWavHeader(header.data(), got, &info) != 0;
        }
        int playing = 0;
#if defined(PRIMAL_PLAYER_WINDOW)
{
            if (e.audio_spatial) {
                // audio S2：空间声源（voice 登记供主循环求值）
                AudioVoiceInfo info{};
                info.entity = e.engine_entity;
                info.x = e.pos[0]; info.y = e.pos[1]; info.z = e.pos[2];
                info.volume = e.audio_volume;
                info.group = e.audio_group;
                if (PlayerAudioPlaySpatial(audio_abs.c_str(), e.audio_volume, 0.f,
                                           e.audio_loop ? 1 : 0)) {
                    info.voice_index = PlayerAudioVoiceCount() - 1;
                    g_audio_voices_info.push_back(info);
                    std::fprintf(stderr, "[player] audio spatial source '%s' (entity '%s'%.0s%s)\n",
                                 audio_abs.c_str(), e.name.c_str(),
                                 "", e.audio_group.empty() ? "" : (" group=" + e.audio_group).c_str());
                }
                playing = g_audio_voices_info.empty() ? 0 : 1;
            } else {
                playing = PlayerAudioPlayFile(audio_abs.c_str(), e.audio_volume,
                                              e.audio_loop ? 1 : 0);
            }
        }
#endif
        if (wav_parsed) {
            const char* fmt = info.format_tag == 1 ? "PCM"
                            : info.format_tag == 3 ? "IEEE-float" : "unknown";
            std::fprintf(stderr,
                         "[player] audio %s '%s' (%s %uHz %uch %.2fs, vol=%.2f, loop=%d)\n",
                         playing ? "playing" : "decoded-only",
                         audio_abs.c_str(), fmt, info.sample_rate,
                         info.channels,
                         info.sample_rate ? static_cast<double>(info.frame_count) / info.sample_rate : 0.0,
                         e.audio_volume, e.audio_loop ? 1 : 0);
        } else
            std::fprintf(stderr, "[player] audio %s '%s' (not WAV; vol=%.2f, loop=%d)\n",
                         playing ? "playing" : "failed",
                         audio_abs.c_str(), e.audio_volume, e.audio_loop ? 1 : 0);
    }
    };
    startSceneAudio();

    std::uint64_t target = headless ? 0 : CreateRenderTarget(width, height, kRtFormatRgba16F);
    if (!headless && target == 0) { std::fprintf(stderr, "[player] CreateRenderTarget failed\n"); return 3; }

    std::uint32_t surface_id = kInvalidSurfaceId;
    std::uint32_t (*presentWindow)(std::uint64_t) = nullptr;
    void (*closeWindowSurface)() = nullptr;
#if defined(PRIMAL_PLAYER_WINDOW)
    if (host_view) {
        bool opened = false;
#ifdef PRIMAL_PLAYER_VULKAN_SURFACE
        if (platform == kPlatformVulkan) {
            opened = PlayerVulkanSurfaceOpen(PlayerWindowNativeWindow(), width, height) != 0;
            presentWindow = PlayerVulkanSurfacePresent;
            closeWindowSurface = PlayerVulkanSurfaceClose;
        } else
#endif
#ifdef _WIN32
        if (platform == kPlatformD3D12) {
            opened = PlayerD3D12SurfaceOpen(PlayerWindowNativeWindow(), width, height) != 0;
            presentWindow = PlayerD3D12SurfacePresent;
            closeWindowSurface = PlayerD3D12SurfaceClose;
        }
#else
        {
#if defined(__APPLE__) && !TARGET_OS_IPHONE
            // Present inside the PlayerInputView. A second NSWindow steals key
            // focus and routes movement away from the Player's first responder.
            surface_id = CreateEmbeddedRenderSurface(host_view, static_cast<std::int32_t>(width),
                                                       static_cast<std::int32_t>(height));
#else
            surface_id = CreateRenderSurface(host_view, static_cast<std::int32_t>(width),
                                              static_cast<std::int32_t>(height));
#endif
            opened = surface_id != kInvalidSurfaceId;
        }
#endif
        if (!opened) {
            PRIMAL_LOG_STREAM(Error, "Player") << "Window surface initialization failed for backend " << platform;
            DestroyRenderTarget(target);
            shutdown_scene();
            return 3;
        }
    }
#endif

    if (headless)
        std::fprintf(stderr, "[player] headless scene '%s', fixed logic 60 Hz\n", scene.scene_name.c_str());
    else std::fprintf(stderr,
                 "[player] running '%s' (%u entities, %ux%u, mode %u, pipeline %s) — "
                 "WASD/QE 移动 · 拖拽/方向键视角 · 滚轮调速 · Shift 加速 · Esc 退出\n",
                 scene.scene_name.c_str(), static_cast<unsigned>(scene.entities.size()),
                 width, height, render_mode, editor_mode == 0 ? "runtime" : "editor-path");

    // 主循环：事件泵 + 渲染都在主线程（编辑器 DispatcherTimer 同款约束，
    // 规避 PipelineRenderFrame 内部互斥锁的双线程崩溃）。无窗口平台跑固定
    // 帧数即退（CI/冒烟用）。
    const bool windowed = host_view != nullptr;
    bool traceCameraFrames = offscreen && player_stage::enabled();
#if defined(PRIMAL_PLAYER_WINDOW) && !TARGET_OS_IPHONE
    const char* timingEnv = std::getenv("PRIMAL_PLAYER_PRESENT_TIMING");
    if (windowed) traceCameraFrames = timingEnv && std::strcmp(timingEnv, "1") == 0;
#endif
    int remaining_frames = windowed ? -1 : 120;

#if defined(PRIMAL_PLAYER_WINDOW)
    FlyCameraControls fly;
    fly.yaw = camera.rot[1];
#endif

    bool run_failed = false;

    // ---- input-camera S1：动作映射（键位→语义动作名）----
    // 行式文件 `# primal-input-bindings v1` + `action <名> <键> [<键>…]`；
    // 缺文件/解析失败回退内置默认（与历史 WASD/QE/Shift 行为一致）。
    // 消费方：飞行相机与 Lua input.is_down（经 ScriptSetInputState 每帧推送）。
    // 键名与 PlayerInputKey 位一一对应；方向键保留给视角步进（模拟量语义）。
    struct ActionMap {
        std::vector<std::pair<std::string, unsigned>> bindings;
        bool is_down(const char* action, unsigned keys) const {
            for (const auto& [name, mask] : bindings)
                if (name == action) return (keys & mask) != 0;
            return false;
        }
    };
    const auto key_bit = [](const std::string& name) -> unsigned {
        if (name == "W") return kPlayerKeyW;
        if (name == "A") return kPlayerKeyA;
        if (name == "S") return kPlayerKeyS;
        if (name == "D") return kPlayerKeyD;
        if (name == "Q") return kPlayerKeyQ;
        if (name == "E") return kPlayerKeyE;
        if (name == "Shift") return kPlayerKeyShift;
        if (name == "UpArrow") return kPlayerKeyUpArrow;
        if (name == "DownArrow") return kPlayerKeyDownArrow;
        if (name == "LeftArrow") return kPlayerKeyLeftArrow;
        if (name == "RightArrow") return kPlayerKeyRightArrow;
        return 0;
    };
    const auto default_actions = [&]() {
        ActionMap m;
        m.bindings = {
            {"MoveForward", kPlayerKeyW}, {"MoveBack", kPlayerKeyS},
            {"MoveLeft", kPlayerKeyA}, {"MoveRight", kPlayerKeyD},
            {"MoveUp", kPlayerKeyE}, {"MoveDown", kPlayerKeyQ},
            {"Fast", kPlayerKeyShift},
        };
        return m;
    };
    const auto load_actions = [&](const std::string& file) {
        ActionMap fallback = default_actions();
        FILE* f = std::fopen(file.c_str(), "r");
        if (!f) return fallback;
        char line[512];
        bool header_ok = false;
        ActionMap parsed;
        while (std::fgets(line, sizeof(line), f)) {
            const std::string l = Trim(line);
            if (l.empty() || l[0] == '#') continue;
            if (l.rfind("action ", 0) != 0) continue;
            header_ok = true;
            std::istringstream iss(l.substr(7));
            std::string name, key;
            if (!(iss >> name)) continue;
            unsigned mask = 0;
            while (iss >> key) mask |= key_bit(key);
            if (mask == 0) {
                std::fprintf(stderr, "[player] input bindings: action '%s' has no valid key — dropped\n",
                             name.c_str());
                continue;
            }
            // 同名多次出现 = 追加键位（重绑定增量写法）。
            bool merged = false;
            for (auto& [n, msk] : parsed.bindings)
                if (n == name) { msk |= mask; merged = true; break; }
            if (!merged) parsed.bindings.push_back({name, mask});
        }
        std::fclose(f);
        if (!header_ok || parsed.bindings.empty()) {
            std::fprintf(stderr, "[player] input bindings: '%s' malformed — using defaults\n",
                         file.c_str());
            return fallback;
        }
        std::fprintf(stderr, "[player] input bindings loaded: %s (%zu actions)\n",
                     file.c_str(), parsed.bindings.size());
        return parsed;
    };
    const ActionMap actions = load_actions(input_bindings_path.empty()
        ? (std::filesystem::path(scene_path).parent_path() / "input.bindings").string()
        : input_bindings_path);

    // 录制状态：rendered 计渲染帧，captured 计已捕获帧（第 1、1+stride、…
    // 渲染帧落盘，文件名按捕获序号）。录满 max_frames 即退出进程——编辑器侧
    // 依赖"进程退出 = 录制完成"的契约做后续编码/通知。
    // Replay a package through the editor's caller-command-buffer entry for GPU capture.
    const auto render = graphEntry && std::strcmp(graphEntry, "external") == 0
        ? PipelineRenderFrameRWCB : PipelineRenderFrame;
    long rendered_frames = 0;
    // Offscreen regression only. The render pipeline sees the new transform
    // for the first time on the cut frame, with no prefetch or history hint.
    const auto* cutView = dryrun_frames && !windowed ? std::getenv("PRIMAL_TEST_DAG_CUT_VIEW") : nullptr;
    float cutPos[3]{}, cutRot[3]{};
    const bool replayCuts = cutView && std::sscanf(cutView, "%f,%f,%f,%f,%f,%f",
        &cutPos[0], &cutPos[1], &cutPos[2], &cutRot[0], &cutRot[1], &cutRot[2]) == 6;
    long captured_frames = 0;
    double total_capture_ms = 0.0;
    FILE* metrics_file = nullptr;
    if (record.enabled && !record.metrics_path.empty()) {
        metrics_file = std::fopen(record.metrics_path.c_str(), "w");
        if (!metrics_file) {
            std::fprintf(stderr, "[player] metrics csv open failed: %s（继续录制，仅无遥测）\n",
                         record.metrics_path.c_str());
        } else {
            std::fprintf(metrics_file, "frame,meanLuma,minLuma,maxLuma,captureMs\n");
        }
    }

    int previous_seq_frame = initialSnapshot ? initialSnapshot->sequenceFrame : -1;
    worldPlayer.localStep=initialSnapshot ? initialSnapshot->steps : 0;
#if defined(PRIMAL_IOS)
    const char* capture_env = std::getenv("PRIMAL_IOS_CAPTURE_FRAME");
    const long capture_frame = capture_env ? std::atol(capture_env) : 0;
#endif
    prism::player::VisualWorkBudget visualBudget(scene.visual_budget);
    std::uint64_t previousWorkUs = 0;
    long frame_counter = 0;
    const char* fluid_timing = std::getenv("PRIMAL_FLUID_FRAME_TIMING");
    const bool measure_fluid_frames = fluid_timing && std::strcmp(fluid_timing, "1") == 0;

    using Clock = std::chrono::steady_clock;
    using Nanoseconds = std::chrono::nanoseconds;
    bool measureVisualWork = !headless && scene.visual_budget.targetWorkUs;
    const auto budgetStamp = [&] { return measureVisualWork ? Clock::now() : Clock::time_point{}; };
    const auto micros = [](Clock::duration duration) {
        return std::chrono::duration_cast<std::chrono::microseconds>(duration).count();
    };
    struct {
        long frame{};
        Clock::duration total{};
        std::int64_t logicUs{}, materialUs{}, renderUs{};
        std::uint32_t materialBatches{}, omittedSprites{};
        std::size_t deferredBatches{};
    } slowestFrame;
    using LogicClock = prism::simulation::RuntimeClock;
    LogicClock logic_clock;
    PlayerDrawableTimeout drawable_timeout;
    std::uint64_t committed_steps = 0;
#if defined(PRIMAL_PLAYER_WINDOW)
    bool has_content_ui = windowed && !scene.ui_catalog.empty();
    if (has_content_ui && !PlayerContentUIOpen(host_view, ResolveAssetPath(scene.ui_catalog,scene_path).c_str())) {
        std::fprintf(stderr, "[player] invalid or missing UI catalog: %s\n", scene.ui_catalog.c_str());
        run_failed = true;
    }
#endif
    // runtime-ui S1：Engine/UI 文档（CLI 优先于场景包 ui_doc 行）。
    bool has_runtime_ui = false;
    {
        std::string ui_path = ui_doc_cli;
        if (ui_path.empty() && !scene.ui_doc.empty())
            ui_path = ResolveAssetPath(scene.ui_doc, scene_path);
        if (!ui_path.empty())
        {
            if (!UiLoadDocumentFile(ui_path.c_str()))
            {
                std::fprintf(stderr, "[player] invalid or missing ui_doc: %s\n", ui_path.c_str());
                run_failed = true;
            }
            else
            {
                has_runtime_ui = true;
                UiLayout(width, height, 1.f);
                UiPushOverlay();
                if (!ui_dump_tga.empty())
                {
                    if (!UiDumpSoftwareRaster(ui_dump_tga.c_str()))
                        std::fprintf(stderr, "[player] UiDumpSoftwareRaster failed: %s\n", ui_dump_tga.c_str());
                    else
                        std::fprintf(stderr, "[player] ui dump written: %s\n", ui_dump_tga.c_str());
                }
                if (!ui_dump_png.empty())
                {
                    if (!UiDumpSoftwareRasterPng(ui_dump_png.c_str()))
                        std::fprintf(stderr, "[player] UiDumpSoftwareRasterPng failed: %s\n", ui_dump_png.c_str());
                    else
                        std::fprintf(stderr, "[player] ui png dump written: %s\n", ui_dump_png.c_str());
                }
                std::fprintf(stderr, "[player] runtime ui loaded: %s\n", ui_path.c_str());
            }
        }
    }
    player_stage::event("startup_ready", hasWorld ? worldPlayer.session.active.c_str() : "-");
    auto last_frame_time = Clock::now();
    auto next_presentation = last_frame_time;
    auto next_rates_poll = last_frame_time;
    std::array<float, 2> applied_rates{-1.0f, -1.0f};
    bool rate_read_failed = false;
#if defined(PRIMAL_PLAYER_WINDOW)
    std::uint64_t observed_activity = 0;
#endif
    const auto render_period = render_hz ? Nanoseconds(1'000'000'000 / render_hz) : Nanoseconds::zero();
    const auto worldStatus = [&](const std::string& message) {
        PRIMAL_LOG_STREAM(Info,"World") << message << std::endl;
#if defined(PRIMAL_PLAYER_WINDOW) && !TARGET_OS_IPHONE
        if (windowed) PlayerWorldMenuStatus(message.c_str());
#endif
    };
#if defined(PRIMAL_PLAYER_WINDOW) && !TARGET_OS_IPHONE
    if (windowed && hasWorld) {
        std::vector<std::string> labels;
        std::vector<const char*> ids,names;
        for (const auto& [id,file] : worldPlayer.package.scenes) {
            std::ifstream input(file);
            std::string line,name=id;
            while (std::getline(input,line)) {
                std::istringstream row(line); std::string kind;
                if (row>>kind && kind=="scene" && row>>std::quoted(name)) break;
            }
            ids.push_back(id.c_str()); labels.push_back(std::move(name));
        }
        for (const auto& name : labels) names.push_back(name.c_str());
        PlayerWorldMenuInstall(ids.data(),names.data(),static_cast<unsigned>(ids.size()),
            [](void* ctx,const char* op,const char* key) {
                char message[512]{};
                if (!(*static_cast<WorldCallback*>(ctx))(op,key,nullptr,message,sizeof message)) PlayerWorldMenuStatus(message);
            },&callback);
    }
#endif
#if defined(_WIN32) || (defined(__APPLE__) && !TARGET_OS_IPHONE)
    const auto resizeViewport = [&](std::uint32_t nextWidth, std::uint32_t nextHeight) {
        if (!nextWidth || !nextHeight || (nextWidth == width && nextHeight == height)) return true;
        const auto resized = CreateRenderTarget(nextWidth, nextHeight, kRtFormatRgba16F);
        const float aspect = static_cast<float>(nextWidth) / nextHeight;
        const auto nextCamera = resized ? ::CreateCamera(camera.entity_id, camera.fov_deg / 180.f,
            aspect, camera.near_z, camera.far_z) : kInvalidEntityId;
        if (nextCamera == kInvalidEntityId ||
            (useSceneCamera && !SetEntityCameraAspectRatio(camera.entity_id, aspect))) {
            if (nextCamera != kInvalidEntityId) RemoveCamera(nextCamera);
            if (resized) DestroyRenderTarget(resized);
            PRIMAL_LOG_STREAM(Error, "Player") << "Window resize failed " << nextWidth << "x" << nextHeight;
            return false;
        }
        DestroyRenderTarget(target);
        RemoveCamera(camera_id);
        target = resized;
        camera_id = nextCamera;
        width = nextWidth;
        height = nextHeight;
        SetPipelineViewportSize(width, height);
#if defined(__APPLE__)
        if (surface_id != kInvalidSurfaceId) ResizeRenderSurface(surface_id, width, height);
#ifdef PRIMAL_PLAYER_VULKAN_SURFACE
        if (presentWindow == PlayerVulkanSurfacePresent) PlayerVulkanSurfaceResize(width, height);
#endif
#endif
        if (has_runtime_ui) UiLayout(width, height, 1.f);
        PRIMAL_LOG_STREAM(Info, "Player") << "[Player.Window] resize=" << width << "x" << height;
        return true;
    };
#endif
    #include "WorldCommands.inl"
    while (!run_failed) {
#if defined(__APPLE__) && !TARGET_OS_IPHONE
        PlayerFramePool framePool;
#endif
        if (hasWorld && worldPlayer.saveReady()) {
            if (!worldPlayer.waitSave(worldError)) { worldPlayer.lastError=worldError; worldStatus(worldError); }
            else worldStatus(scene.scene_name+" — saved "+worldPlayer.lastSavedSlot);
        }
        if (render_hz) {
            next_presentation += render_period;
            const auto now = Clock::now();
            if (now < next_presentation) std::this_thread::sleep_until(next_presentation);
            else if (now - next_presentation >= render_period) next_presentation = now;
        }
        const auto dispatchStart = player_stage::enabled() ? player_stage::now() : 0;
        auto workStart = budgetStamp(); // Exclude the intentional render-rate sleep.
        std::uint64_t pollGeneration = 0;
        bool windowActive = false;
#if defined(PRIMAL_PLAYER_WINDOW)
        if (windowed && !PlayerWindowPump()) {
            if (dryrun_frames > rendered_frames) {
                PRIMAL_LOG_STREAM(Error, "Player") << "Window closed before requested frame " << dryrun_frames;
                run_failed = true;
            }
            break;
        }
        if (windowed) {
            const auto activity = PlayerWindowActivity();
            if (activity != observed_activity) {
                observed_activity = activity;
                for (const auto& binding : actions.bindings) ScriptSetInputState(binding.first.c_str(), 0u);
                last_frame_time = next_presentation = Clock::now();
                workStart = last_frame_time; // The event pump may have blocked during suspension.
                drawable_timeout.Expired(false, last_frame_time);
                const char* state = PlayerActivity::Suspended(activity) ? "suspended" : "active";
#if defined(__APPLE__) && !TARGET_OS_IPHONE
                // Distinguish the first wait for focus from losing it during play.
                if (!rendered_frames && PlayerActivity::Suspended(activity) && (activity >> 1) == 1)
                    state = "awaiting_activation";
#endif
                std::fprintf(stderr, "[player] activity=%s logic_step=%llu generation=%llu\n",
                             state,
                             static_cast<unsigned long long>(committed_steps),
                             static_cast<unsigned long long>(activity >> 1));
            }
            // Desktop dryrun is an explicit deterministic rendering replay, including unattended runs.
#if TARGET_OS_IPHONE
            const bool pauseOnFocusLoss = true;
#else
            const bool pauseOnFocusLoss = dryrun_frames == 0;
#endif
            const bool paused = pauseOnFocusLoss && PlayerActivity::Suspended(activity);
#ifdef _WIN32
            // A minimized HWND has no drawable client area, even during a replay.
            const bool minimized = IsIconic(static_cast<HWND>(host_view)) != FALSE;
#else
            constexpr bool minimized = false;
#endif
            if (paused || minimized) {
                std::this_thread::sleep_for(std::chrono::milliseconds(12));
                continue;
            }
#if defined(__APPLE__) && !TARGET_OS_IPHONE
            // Activation restarts the clock. Wait for an actual fixed step
            // before the first interactive submission, then pump input again.
            if (!dryrun_frames && !rendered_frames) {
                using Tick = std::chrono::duration<int, std::ratio<1, LogicClock::Frequency>>;
                const auto firstTick = last_frame_time + std::chrono::ceil<Nanoseconds>(Tick{1});
                if (Clock::now() < firstTick) {
                    std::this_thread::sleep_until(firstTick);
                    continue;
                }
            }
#endif
#ifdef _WIN32
            // GetClientRect and WM_MOUSE coordinates are in the same coordinate
            // space. Applying the DPI scale here again would offset HUD hits.
            RECT client{};
            if (!GetClientRect(static_cast<HWND>(host_view), &client)) {
                run_failed = true;
                break;
            }
            if (!fixed_size && !resizeViewport(static_cast<std::uint32_t>(client.right),
                                               static_cast<std::uint32_t>(client.bottom))) {
                run_failed = true;
                break;
            }
#elif defined(__APPLE__) && !TARGET_OS_IPHONE
            if (!fixed_size && world_gi) {
                std::uint32_t nextWidth, nextHeight;
                PlayerWindowContentSize(&nextWidth, &nextHeight);
                if (!resizeViewport(nextWidth, nextHeight)) {
                    run_failed = true;
                    break;
                }
            }
#endif
        }
        PlayerInputState input{};
        if (windowed) {
            pollGeneration = player_stage::generation;
            windowActive = !PlayerActivity::Suspended(observed_activity);
#if defined(__APPLE__) && !TARGET_OS_IPHONE
            if (windowActive && !headless && !dryrun_frames && !logic_limit)
                PlayerWindowWaitForMovementStep(logic_clock, last_frame_time);
#endif
            PlayerWindowPollInput(&input);
        }
        if (has_runtime_ui && windowed) {
            // 指针 → UiAPI；命中控件时清零 look/拖拽，避免穿透到飞行相机。
            std::uint32_t consumed = 0;
            if (input.pointer_pressed)
                consumed |= UiProcessPointer(input.pointer_x, input.pointer_y, 1u, 0u);
            consumed |= UiProcessPointer(input.pointer_x, input.pointer_y, 0u, 0u);
            if (input.pointer_released)
                consumed |= UiProcessPointer(input.pointer_x, input.pointer_y, 2u, 0u);
            // S2 焦点：Tab / Shift+Tab / 方向键上升沿；TextInput 码点与退格。
            static unsigned s_ui_prev_keys = 0;
            const unsigned arrowMask = kPlayerKeyLeftArrow | kPlayerKeyRightArrow
                | kPlayerKeyUpArrow | kPlayerKeyDownArrow;
            const unsigned arrowEdge = (input.keys & ~s_ui_prev_keys) & arrowMask;
            s_ui_prev_keys = input.keys;
            if (input.ui_tab_pressed)
                consumed |= UiMoveFocus(0u);
            if (input.ui_shift_tab_pressed)
                consumed |= UiMoveFocus(1u);
            if (arrowEdge & kPlayerKeyLeftArrow) consumed |= UiMoveFocus(2u);
            if (arrowEdge & kPlayerKeyRightArrow) consumed |= UiMoveFocus(3u);
            if (arrowEdge & kPlayerKeyUpArrow) consumed |= UiMoveFocus(4u);
            if (arrowEdge & kPlayerKeyDownArrow) consumed |= UiMoveFocus(5u);
            if (input.ui_backspace_pressed)
                consumed |= UiProcessBackspace();
            if (input.ui_text_codepoint)
                consumed |= UiProcessTextInput(input.ui_text_codepoint);
            if (consumed || (input.pointer_buttons & 1)) {
                char clicked[128]{};
                if (UiConsumeClicked(clicked, sizeof clicked) && clicked[0])
                    std::fprintf(stderr, "[player] ui click id=%s\n", clicked);
                char evType[32]{}, evId[128]{};
                while (UiConsumeEvent(evType, sizeof evType, evId, sizeof evId))
                    std::fprintf(stderr, "[player] ui event type=%s id=%s\n", evType, evId);
                if (consumed) {
                    input.look_dx = 0.f;
                    input.look_dy = 0.f;
                    input.dragging = 0;
                }
            }
            // S2：每帧可注入宿主 context；默认把逻辑步写入 engine.step 供绑定演示。
            {
                char stepBuf[32];
                std::snprintf(stepBuf, sizeof stepBuf, "%llu",
                              static_cast<unsigned long long>(committed_steps));
                UiSetBindingValue("engine.step", stepBuf);
            }
            UiLayout(width, height, 1.f);
            UiPushOverlay();
        }
#endif
        if (has_runtime_ui
#if defined(PRIMAL_PLAYER_WINDOW)
            && !windowed
#endif
            ) {
            UiLayout(width, height, 1.f);
            UiPushOverlay();
        }

        const auto frame_now = Clock::now();
        const auto elapsed = std::chrono::duration_cast<Nanoseconds>(frame_now - last_frame_time);
        last_frame_time = frame_now;
        // Recorded dryrun inputs advance one committed step per requested frame.
        const auto due_steps = (headless || dryrun_frames > 0) ? 1u : logic_clock.Advance(elapsed);
        // A switch at the end of a step resets the clock before this frame is logged.
        const auto droppedSteps = logic_clock.DroppedSteps();
        auto step_count = due_steps;
        if (logic_limit)
            step_count = static_cast<unsigned>((std::min<std::uint64_t>)(step_count, logic_limit - committed_steps));
        const auto steps_before = committed_steps;
        if (step_count && !fluid_rates_file.empty() && frame_now >= next_rates_poll) {
            const bool ok = ApplyWorkbenchFluidRates(fluid_rates_file, applied_rates);
            if (!ok && !rate_read_failed)
                std::fprintf(stderr, "[player] invalid or unavailable live fluid rates; keeping current rates\n");
            rate_read_failed = !ok;
            next_rates_poll = frame_now + std::chrono::milliseconds(100);
        }
        const auto firstTickGeneration = player_stage::generation;
        for (unsigned index = 0; index < step_count; ++index) {
#if defined(PRIMAL_PLAYER_WINDOW)
            if (windowed) {
                unsigned keys = input.keys;
#if !TARGET_OS_IPHONE
                const auto later_steps = due_steps - index - 1;
                const auto boundary = std::chrono::duration_cast<Nanoseconds>(frame_now.time_since_epoch())
                    - logic_clock.Remainder() - Nanoseconds(1'000'000'000LL * later_steps / LogicClock::Frequency);
                keys = PlayerWindowKeysAtTime(boundary.count());
#endif
                for (const auto& [name, mask] : actions.bindings)
                    ScriptSetInputState(name.c_str(), (keys & mask) ? 1u : 0u);
            }
#endif
            PipelineTick(static_cast<float>(LogicClock::StepSeconds));
            if (!fluid_case_path.empty() && !FluidSessionAdvanceLogic(LogicClock::StepSeconds)) {
                std::fprintf(stderr, "[player] native fluid session advance failed\n");
                run_failed = true;
                break;
            }
            ApplySequenceStep(scene, hasWorld ? worldPlayer.localStep : committed_steps, previous_seq_frame);
            ++committed_steps;
            if (neural_observer) {
                for (const auto& entity : scene.entities) {
                    if (entity.has_rigidbody && entity.engine_entity != kInvalidEntityId)
                        neural_observer->Rigid(committed_steps, entity.engine_entity);
                    if (entity.soft_id)
                        neural_observer->Cloth(committed_steps, entity.soft_id, LogicClock::StepSeconds);
                }
                if (!fluid_case_path.empty()) neural_observer->Fluid(committed_steps);
                neural_observer->FinishStep(committed_steps);
            }
            // character-animation S1：--animation-trace 逐逻辑步捕获（首个动画
            // 实体的关节平移；float 以 u32 位型十六进制落盘，逐位比对口径）。
            if (!animation_trace_path.empty() && g_anim_trace_entity != 0xFFFFFFFFu) {
                float phase{ 0.f }, speed{ 0.f };
                std::uint32_t playing{ 0 }, loop{ 0 };
                if (GetEntityAnimationState(g_anim_trace_entity, &phase, &speed, &playing, &loop)) {
                    g_anim_trace_matrices.resize(64 * 16);
                    const std::uint32_t joints = EvaluateEntityAnimation(
                        g_anim_trace_entity, phase, g_anim_trace_matrices.data(),
                        static_cast<std::uint32_t>(g_anim_trace_matrices.size()));
                    AnimTraceRow row{};
                    row.step = committed_steps;
                    row.phase_bits = anim_trace_bit_cast(phase);
                    const std::uint32_t traced = joints < 2 ? joints : 2;
                    for (std::uint32_t j = 0; j < traced; ++j) {
                        row.tx[j] = anim_trace_bit_cast(g_anim_trace_matrices[j * 16 + 12]);
                        row.ty[j] = anim_trace_bit_cast(g_anim_trace_matrices[j * 16 + 13]);
                        row.tz[j] = anim_trace_bit_cast(g_anim_trace_matrices[j * 16 + 14]);
                    }
                    row.joints = traced;
                    g_anim_trace_rows.emplace_back(row);
                }
            }
#if defined(PRIMAL_PLAYER_WINDOW)
            if (has_content_ui) PlayerContentUIStep(hasWorld ? worldPlayer.localStep+1 : committed_steps);
#endif
            if (hasWorld) {
                ++worldPlayer.localStep;
                ++worldPlayer.session.step;
                if (commitWorldRequests()) break;
            }
            if (fluid_trace.is_open()) {
                FluidClockSample sample{};
                if (!FluidSessionReadClockSample(&sample)) {
                    std::fprintf(stderr, "[player] cannot sample fluid state after committed step\n");
                    run_failed = true;
                    break;
                }
                fluid_trace << committed_steps << ',' << sample.seconds << ',' << sample.count << ',' << sample.state_hash;
                for (float value : sample.position) fluid_trace << ',' << value;
                for (float value : sample.velocity) fluid_trace << ',' << value;
                fluid_trace << '\n';
            }
        }
        if (run_failed) break;
        if (headless) {
            if (committed_steps >= logic_limit) break;
            continue;
        }
        const auto stageLogicEnd = player_stage::enabled() ? player_stage::now() : 0;
        const auto logicEnd = budgetStamp();
        std::int64_t transitionPumpStart{}, transitionPumpEnd{};
#if defined(PRIMAL_PLAYER_WINDOW) && !TARGET_OS_IPHONE
        // Service the window once the new world (or rollback) owns the UI.
        // Input stays queued until the next poll, after its first submission.
        if (windowed && firstTickGeneration != player_stage::generation) {
            if (player_stage::enabled()) transitionPumpStart = player_stage::now();
            if (!PlayerWindowPump()) break;
            if (player_stage::enabled()) transitionPumpEnd = player_stage::now();
        }
#endif
        if (step_count && !fluid_case_path.empty() && !FluidSessionPublish()) {
            std::fprintf(stderr, "[player] native fluid session publication failed\n");
            run_failed = true;
            break;
        }

        // Hierarchical scenes use the current world source/listener poses. Earlier
        // packages retain their authored positions and the historical +Z listener.
#if defined(PRIMAL_PLAYER_WINDOW)
        if (!g_audio_voices_info.empty()) {
            float listener_pos[3] = {camera.pos[0], camera.pos[1], camera.pos[2]};
            float listener_yaw_degrees = 0.f;
            if (uses_scene_hierarchy) {
                GetEntityTransform(camera.entity_id, listener_pos, nullptr, nullptr);
                float forward[3]{};
                if (GetEntityOrientation(camera.entity_id, forward))
                    listener_yaw_degrees = -std::atan2(forward[0], forward[2]) * (180.f / 3.14159265f);
            }
            const float params5[5] = { 1.f, 1.f, 500.f, 1.f, 0.f };
            for (auto& v : g_audio_voices_info) {
                float src[3] = { v.x, v.y, v.z };
                if (uses_scene_hierarchy && v.entity != kInvalidEntityId)
                    GetEntityTransform(v.entity, src, nullptr, nullptr);
                float gain = 0.f, pan = 0.f;
                if (AudioComputeSpatial(listener_pos, listener_yaw_degrees, src, params5, &gain, &pan)) {
                    float mixed = 0.f;
                    if (v.group.empty()) mixed = gain * v.volume;
                    else if (!AudioResolveGain(v.group.c_str(), gain * v.volume, &mixed))
                        mixed = gain * v.volume;   // 分组未注册（audiomix 行缺）→ 不挡播
                    PlayerAudioUpdateVoice(v.voice_index, mixed, pan);
                    v.last_gain = mixed;
                    v.last_pan = pan;
                }
            }
            if (frame_counter % 15 == 0 && !g_audio_voices_info.empty()) {
                std::printf("audio spatial gain=%.3f pan=%.3f\n",
                            g_audio_voices_info.front().last_gain,
                            g_audio_voices_info.front().last_pan);
            }
        }
#endif // PRIMAL_PLAYER_WINDOW

        // pfx：周期性统计（E2E 冒烟断言粒子系统真正在跑）
        if (!g_pfx_emitters.empty() && frame_counter % 30 == 0) {
            std::uint32_t active = 0, capacity = 0;
            if (PfxGetEmitterStats(g_pfx_emitters.front().second, &active, &capacity))
                std::printf("pfx active=%u capacity=%u\n", active, capacity);
        }
        // physics S2：关节状态采样（每 15 帧）
        if (!g_scene_joints.empty() && frame_counter % 15 == 0) {
            for (const auto& [jid, name] : g_scene_joints) {
                float st[2] = { 0.f, 0.f };
                if (PhysicsJointGetState(jid, st))
                    std::printf("joint %s angle=%.2f sep=%.4f\n", name.c_str(), st[0], st[1]);
            }
        }
        ++frame_counter;

#if defined(PRIMAL_PLAYER_WINDOW)
        if (windowed) {
            const auto axis = [&](const char* positive, const char* negative) {
                return int(actions.is_down(positive, input.keys)) - int(actions.is_down(negative, input.keys));
            };
            const float view_dt = (std::min)(0.1f, std::chrono::duration<float>(elapsed).count());
            // A switch or rollback can replace the camera after polling input.
            if (pollGeneration == player_stage::generation)
                fly.Apply(camera.entity_id, input, view_dt, axis("MoveForward", "MoveBack"),
                          axis("MoveRight", "MoveLeft"), axis("MoveUp", "MoveDown"),
                          actions.is_down("Fast", input.keys));

#if defined(TARGET_OS_IPHONE) && TARGET_OS_IPHONE
            PlayerIOSApplyRenderPipelineRequest();
            const auto viewport = PlayerIOSViewportPixels();
            const auto nextWidth = static_cast<std::uint32_t>(viewport >> 32);
            const auto nextHeight = static_cast<std::uint32_t>(viewport);
            if (nextWidth && nextHeight && (nextWidth != width || nextHeight != height)) {
                FlushGPU();
                auto resized = CreateRenderTarget(nextWidth, nextHeight, kRtFormatRgba16F);
                if (resized) {
                    DestroyRenderTarget(target);
                    target = resized;
                    width = nextWidth;
                    height = nextHeight;
                    ResizeRenderSurface(surface_id, width, height);
                    SetPipelineViewportSize(width, height);
                    PlayerIOSSetCameraProjection(camera_id, float(width)/height, nullptr, 0.f);
                }
            }
#if defined(PRIMAL_SCAN_LIDAR)
            if (prism::scan::ApplyScanMeshes(mesh_entities)) {
                // The bundled desk and its lights serve only the pre-scan preview.
                for (const auto& e : scene.entities)
                    if (e.has_light && e.engine_entity != kInvalidEntityId) RemoveEntityLight(e.engine_entity);
                PipelineApplyModePreset(render_mode);
                // Captured photo colors already include room lighting. Keep the
                // preview sun a gentle fill after the demo lights are removed.
                PipelineSetFallbackDirectionalRadiance(.65f,.65f,.65f);
                const auto environment = std::filesystem::path(dir) / "ScanStudio.hdr";
                if (PipelineSetEnvironmentMap(environment.c_str())) PipelineSetSkyboxEnabled(1);
                else std::fprintf(stderr, "[scan] Could not load studio HDR: %s\n", environment.c_str());
                PlayerIOSScanFinished(true);
            }
#else
            // iOS M1 拖灯：单指拖动 → 点光源在相机屏幕平面移动（固定操作
            // 深度，fov 定像素→世界换算；竖直分量直接世界 Y，与飞行相机的
            // yaw-only 水平基向量一致）。拖动中每帧回写 SetEntityTransform，
            // 松手保留位置——验收项「边扫边打灯」的宿主侧实现。
            if (drag_light_entity != kInvalidEntityId) {
                float ldx = 0.f, ldy = 0.f;
                int lactive = 0;
                PlayerIOSPollLightDrag(&ldx, &ldy, &lactive);
                if (lactive && (ldx != 0.f || ldy != 0.f)) {
                    GetEntityTransform(drag_light_entity, drag_light_pos, nullptr, nullptr);
                    const float op_depth = 3.0f; // 相机前方操作深度（米）
                    const float rx = std::cos(fly.yaw), rz = -std::sin(fly.yaw);
                    const float fov_rad = camera.fov_deg / 180.f * 3.14159265f;
                    const float world_per_px =
                        (2.f * op_depth * std::tan(fov_rad * 0.5f)) /
                        static_cast<float>(height > 0 ? height : 720u);
                    drag_light_pos[0] += rx * (ldx * world_per_px);
                    drag_light_pos[2] += rz * (ldx * world_per_px);
                    drag_light_pos[1] -= ldy * world_per_px; // 屏幕 y 向下为正
                    SetEntityTransform(drag_light_entity, drag_light_pos, nullptr, nullptr);
                    // 诊断：每 30 次拖动事件打一条（确认事件到达+位置推进）。
                    static int drag_log_count = 0;
                    if ((++drag_log_count % 30) == 1) {
                        std::fprintf(stderr,
                                     "[player] drag light #%d pos=(%.2f,%.2f,%.2f) dx=%.0f dy=%.0f\n",
                                     drag_log_count, drag_light_pos[0], drag_light_pos[1],
                                     drag_light_pos[2], ldx, ldy);
                    }
                }
            }

#endif // PRIMAL_SCAN_LIDAR
#if defined(PRIMAL_SCAN_TRACKING)
            // M3 追踪：消费 ARKit 相机位姿汇 → 相机实体 SetEntityTransform。
            // ARKit 世界 = 米制 Y-up 右手，欧拉角弧度，与引擎场景同约定
            // （基变换细化留 M3 后续；初始方位差由首次扫描对齐吸收）。
            if (prism::scan::TrackingPoseAvailable()) {
                prism::scan::CameraPose tp{};
                if (prism::scan::TryConsumeTrackingPose(&tp)) {
                    const float tpos[3] = { tp.px, tp.py, tp.pz };
                    const float trot[3] = { tp.pitch, tp.yaw, tp.roll };
                    const float tscl[3] = { 1.f, 1.f, 1.f };
                    SetEntityTransform(camera.entity_id, tpos, trot, tscl);
                    if (tp.verticalFov > 0.f)
                        PlayerIOSSetCameraProjection(camera_id, float(width)/height, tp.up, tp.verticalFov);
                }
            }
            #endif // PRIMAL_SCAN_TRACKING
#endif // TARGET_OS_IPHONE 拖灯/追踪块
        }
#endif // PRIMAL_PLAYER_WINDOW
#if defined(PRIMAL_IOS)
        const bool capturing = capture_frame == rendered_frames + 1 && PlayerIOSBeginMetalCapture();
#endif
        const bool previouslyPressured = visualBudget.Pressured();
        const auto pendingBefore = scene.pending_materials.size();
        const auto materialCount = visualBudget.MaterialAllowance(pendingBefore);
        std::uint32_t assignedMaterials = 0;
        Clock::duration materialWork{};
        if (scene.visual_budget.targetWorkUs) {
            visualBudget.BeginFrame(pendingBefore, previousWorkUs);
            PipelineSetCosmeticSpriteLimit(visualBudget.SpriteLimit());
            if (materialCount) {
                const auto materialStart = Clock::now();
                std::vector<std::uint32_t> owners;
                owners.reserve(materialCount);
                std::vector<std::uint64_t> textures;
                textures.reserve(materialCount * kMaxTextureSlots);
                // Snapshot the allowance before requeueing. A failed material
                // gets at most one attempt per frame and cannot block its peers.
                for (std::size_t i = 0; i < materialCount; ++i) {
                    const auto index = scene.pending_materials.front();
                    scene.pending_materials.pop_front();
                    auto& e = scene.entities[index];
                    std::array<std::uint64_t, kMaxTextureSlots> ids{};
                    bool complete = false;
                    ReadMaterialTextures(e.tex_paths, scene_path, texture_cache, ids, &complete);
                    ++e.materialAttempts;
                    if (!complete && e.materialAttempts < 3) {
                        scene.pending_materials.push_back(index);
                        continue;
                    }
                    if (!complete)
                        PRIMAL_LOG_STREAM(Warn, "Player") << "[VisualBudget] fallback entity=" << e.engine_entity
                            << " after " << e.materialAttempts << " attempts" << std::endl;
                    owners.push_back(e.engine_entity);
                    textures.insert(textures.end(), ids.begin(), ids.end());
                }
                if (!owners.empty()) {
                    assignedMaterials = PipelineAssignMeshTextureBatch(owners.data(), textures.data(),
                                                                         static_cast<std::uint32_t>(owners.size()));
                    if (assignedMaterials != owners.size()) {
                        PRIMAL_LOG_STREAM(Error, "Player") << "Could not bind deferred material for entity "
                            << owners[assignedMaterials] << std::endl;
                        run_failed = true;
                    }
                }
                materialWork = Clock::now() - materialStart;
            }
            if (run_failed) break;
        }
        if (replayCuts && rendered_frames && rendered_frames % 12 == 0) {
            const bool away = (rendered_frames / 12) % 2;
            const float scale[3]{1.f, 1.f, 1.f};
            SetEntityTransform(camera.entity_id, away ? cutPos : camera.pos, away ? cutRot : camera.rot, scale);
            PRIMAL_LOG_STREAM(Info, "Player") << "[DagPlayerCut] frame=" << rendered_frames + 1
                << " away=" << int(away);
        }
        const auto renderStart = budgetStamp();
        const auto stageRenderStart = player_stage::enabled() ? player_stage::now() : 0;
        const auto renderFrame = [&] {
            return (useSceneCamera
                ? PipelineRenderFrameForSceneCamera(target, camera_id, surface_id, camera.entity_id)
                : render(target, camera_id, surface_id)) != 0;
        };
        bool rendered = renderFrame();
        // One retry before presentation, without advancing input or simulation.
        // A persistent preparation failure still fails the frame.
        if (!rendered && PipelineFrameRetryable()) {
            PRIMAL_LOG_STREAM(Warn, "Player") << "Retrying deferred frame " << rendered_frames + 1;
            rendered = renderFrame();
        }
        const auto stageRenderEnd = player_stage::enabled() ? player_stage::now() : 0;
        int blit_ok = -1;
        if (rendered && windowed) {
            blit_ok = presentWindow ? int(presentWindow(target)) : int(BlitRenderTargetToSurface(target, surface_id));
        }
        const auto stagePresentEnd = player_stage::enabled() && rendered && windowed
            ? player_stage::now() : stageRenderEnd;
#if defined(PRIMAL_IOS)
        if (capturing) PlayerIOSEndMetalCapture();
#endif
        if (player_stage::enabled()) {
            const auto frameStart = std::chrono::duration_cast<Nanoseconds>(frame_now.time_since_epoch()).count();
            PRIMAL_LOG_STREAM(Info, "Player") << "[Player.Stage] kind=frame ns=" << stagePresentEnd
                << " start_ns=" << frameStart << " dispatch_start_ns=" << dispatchStart
                << " transition_pump_start_ns=" << transitionPumpStart
                << " transition_pump_end_ns=" << transitionPumpEnd
                << " gen=" << player_stage::generation
                << " scene=" << (hasWorld ? worldPlayer.session.active : "-")
                << " frame=" << rendered_frames + 1 << " step=" << committed_steps
                << " poll_gen=" << pollGeneration << " active=" << int(windowActive)
                << " first_tick_gen=" << (committed_steps > steps_before ? firstTickGeneration : 0)
                << " steps=" << committed_steps - steps_before << " scheduled=" << step_count
                << " local_step=" << (hasWorld ? worldPlayer.localStep : committed_steps)
                << " camera=" << camera.entity_id << " pending_materials=" << scene.pending_materials.size()
                << " logic_ns=" << stageLogicEnd - frameStart
                << " pre_render_ns=" << stageRenderStart - stageLogicEnd
                << " render_call_ns=" << stageRenderEnd - stageRenderStart
                << " present_call_ns=" << stagePresentEnd - stageRenderEnd
                << " render_ok=" << int(rendered) << " blit_ok=" << blit_ok << std::endl;
        }
        const auto renderEnd = budgetStamp();
        if (measureVisualWork) {
            previousWorkUs = static_cast<std::uint64_t>(micros(renderEnd - frame_now));
            if (pendingBefore || previouslyPressured != visualBudget.Pressured() || rendered_frames % 60 == 0)
                PRIMAL_LOG_STREAM(Info, "Player") << "[VisualBudget] frame=" << rendered_frames + 1
                    << " pressure=" << int(visualBudget.Pressured()) << " work_us=" << previousWorkUs
                    << " material_batches=" << assignedMaterials << " queued=" << scene.pending_materials.size()
                    << " sprite_limit=" << visualBudget.SpriteLimit()
                    << " sprites_omitted=" << PipelineOmittedCosmeticSprites() << std::endl;
        }
        // Offline timings need the same pose receipt, with blit_ok=-1.
        if (traceCameraFrames && rendered && (offscreen || blit_ok == 1)) {
            float eye[3]{}, rotation[3]{};
            GetEntityTransform(camera.entity_id, eye, rotation, nullptr);
            PRIMAL_LOG_STREAM(Info, "Player") << "[Player.InputFrame] render_frame=" << rendered_frames + 1
                << " logic_step=" << committed_steps << " camera=" << camera.entity_id
                << " x=" << eye[0] << " y=" << eye[1] << " z=" << eye[2]
                << " render_ok=" << int(rendered) << " blit_ok=" << blit_ok
                << " rx=" << rotation[0] << " ry=" << rotation[1] << " rz=" << rotation[2] << std::endl;
        }
        if (clock_trace.is_open()) {
            const auto committed_this_frame = committed_steps - steps_before;
            clock_trace << rendered_frames + 1 << ',' << elapsed.count() << ','
                        << (committed_this_frame ? steps_before + 1 : 0) << ',' << committed_this_frame << ','
                        << committed_steps << ',' << int(rendered) << ',' << blit_ok << ','
                        << droppedSteps << '\n';
        }
        const bool drawable_timed_out = drawable_timeout.Expired(blit_ok == 0, Clock::now());
#ifdef PRIMAL_PLAYER_VULKAN_SURFACE
        // Let the next acquire rebuild after a resize race. A missed present
        // never advances the frame counter or qualifies for a recording.
        if (blit_ok == 0 && presentWindow == PlayerVulkanSurfacePresent &&
            !logic_limit && dryrun_frames <= 0 && !record.enabled && !drawable_timed_out &&
            PlayerVulkanSurfacePresentOutOfDate()) continue;
#endif
        if (!rendered || (blit_ok == 0 && (logic_limit || dryrun_frames > 0 || presentWindow || drawable_timed_out))) {
            std::fprintf(stderr, "[player] rendering failed (render=%d blit=%d)\n", int(rendered), blit_ok);
            run_failed = true;
            break;
        }
#if defined(PRIMAL_SCAN_LIDAR)
        if (windowed) PlayerIOSPresentLightMarkers(camera_id);
#endif
        // A transiently missing drawable has no accepted presentation yet.
        if (!windowed || blit_ok == 1) switchCheckpoint.reset();
        ++rendered_frames;
        if (measure_fluid_frames) {
            FlushGPU();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - frame_now).count();
            std::fprintf(stderr, "[FluidFrameTiming] frame=%ld completedMs=%.4f\n",
                         rendered_frames, elapsed_ms);
        }

        if (record.enabled && ((rendered_frames - 1) % record.stride) == 0) {
            // PNG readback submits on a separate transfer queue. Finish the
            // producer's graphics submission before copying this exact frame.
            if (!measure_fluid_frames) FlushGPU();
            const auto capture_start = std::chrono::steady_clock::now();
            char frame_name[32];
            std::snprintf(frame_name, sizeof(frame_name), "frame_%04d.png",
                          static_cast<int>(captured_frames));
            const std::string png_path = record.directory + "/" + frame_name;
            if (!SaveRenderTargetAsPng(target, png_path.c_str())) {
                std::fprintf(stderr, "[player] record: SaveRenderTargetAsPng failed at rendered frame %ld\n",
                             rendered_frames);
                run_failed = true;
                break;
            }
            if (metrics_file) {
                // PNG 落盘后二次读回做遥测（SaveRenderTargetAsPng 内部读回不外露
                // 数据）。逐帧 fflush：分析场景常伴随崩溃取证，不能丢尾部样本。
                std::vector<std::uint16_t> pixels(static_cast<std::size_t>(width) * height * 4);
                if (DebugReadRenderTarget(target, pixels.data(),
                                          static_cast<std::uint64_t>(pixels.size()) * 2) == 1) {
                    const auto stats = ComputeLumaStats(
                        pixels.data(), static_cast<std::size_t>(width) * height);
                    std::fprintf(metrics_file, "%ld,%.6f,%.6f,%.6f,",
                                 captured_frames, stats.mean_luma,
                                 static_cast<double>(stats.min_luma),
                                 static_cast<double>(stats.max_luma));
                } else {
                    std::fprintf(metrics_file, "%ld,,,", captured_frames);
                }
            }
            const double capture_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - capture_start).count();
            total_capture_ms += capture_ms;
            if (metrics_file) {
                std::fprintf(metrics_file, "%.2f\n", capture_ms);
                std::fflush(metrics_file);
            }
            ++captured_frames;
            if (captured_frames % 60 == 0) {
                std::fprintf(stderr, "[player] recorded %ld frames → %s\n",
                             captured_frames, record.directory.c_str());
            }
            if (record.max_frames > 0 && captured_frames >= record.max_frames) {
                std::fprintf(stderr, "[player] record complete: %ld frames → %s\n",
                             captured_frames, record.directory.c_str());
            }
        }

        if (measureVisualWork) {
            const auto total = Clock::now() - workStart;
            if (!slowestFrame.frame || total > slowestFrame.total) {
                slowestFrame = {rendered_frames, total, micros(logicEnd - frame_now), micros(materialWork),
                                micros(renderEnd - renderStart), assignedMaterials, PipelineOmittedCosmeticSprites(),
                                scene.pending_materials.size()};
            }
        }
        if (record.enabled && record.max_frames > 0 && captured_frames >= record.max_frames) break;
        if (logic_limit && committed_steps >= logic_limit) break;
        if (!logic_limit && dryrun_frames <= 0 && !windowed && --remaining_frames <= 0) break;
        if (dryrun_frames > 0 && rendered_frames >= dryrun_frames) {
            std::fprintf(stderr, "[player] dryrun complete: %ld frames\n", rendered_frames);
            break;
        }
    }

    if (hasWorld && !worldPlayer.waitSave(worldError)) {
        PRIMAL_LOG_STREAM(Error,"World") << worldError << std::endl; run_failed=true;
    }
    if (run_failed && switchCheckpoint) {
        // A fresh slot and an absent expected revision protect user saves.
        const auto stamp = std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        const auto slot = "recovery-" + std::to_string(stamp);
        const auto file = worldPlayer.slotDirectory / (slot + ".sav");
        if (world::writeSlot(file, worldPlayer.package, world::encode(*switchCheckpoint), {}, worldError))
            PRIMAL_LOG_STREAM(Info,"World") << "recovery checkpoint for world " << switchCheckpoint->active
                << ", resume with --load-slot " << slot << std::endl;
        else
            PRIMAL_LOG_STREAM(Error,"World") << "could not save previous world: " << worldError << std::endl;
    }
#if defined(PRIMAL_PLAYER_WINDOW) && !TARGET_OS_IPHONE
    if (windowed && hasWorld) PlayerWorldMenuClose();
#endif
    if (slowestFrame.frame) {
        const auto totalUs = micros(slowestFrame.total);
        const auto hostUs = totalUs - slowestFrame.logicUs - slowestFrame.materialUs - slowestFrame.renderUs;
        PRIMAL_LOG_STREAM(Info, "Player") << "[VisualBudget] slowest_frame=" << slowestFrame.frame
            << " cpu_work_us=" << totalUs << " logic_us=" << slowestFrame.logicUs
            << " material_us=" << slowestFrame.materialUs << " render_present_us=" << slowestFrame.renderUs
            << " host_us=" << hostUs << " material_batches=" << slowestFrame.materialBatches
            << " deferred_batches=" << slowestFrame.deferredBatches << " sprites_omitted=" << slowestFrame.omittedSprites
            << std::endl;
    }
#if defined(PRIMAL_PLAYER_WINDOW)
    if (has_content_ui) PlayerContentUIClose();
#endif
    if (has_runtime_ui) UiUnloadDocument();
    if (logic_limit && committed_steps != logic_limit) {
        std::fprintf(stderr, "[player] stopped before requested logic step\n");
        run_failed = true;
    }
    for (auto* trace : {&fluid_trace, &clock_trace}) {
        if (trace->is_open()) {
            trace->close();
            if (trace->fail()) {
                std::fprintf(stderr, "[player] clock trace write failed\n");
                run_failed = true;
            }
        }
    }

    // gameplay S2：trace CSV（确定性回放比对口径：index/frame/kind/detail——
    // detail 已含 entity=<稳定名>，不含数值 id）。
    if ((headless || dryrun_frames > 0) && !trace_out_path.empty()) {
        FILE* tf = std::fopen(trace_out_path.c_str(), "w");
        if (!tf) {
            std::fprintf(stderr, "[player] trace-out open failed: %s\n", trace_out_path.c_str());
            if (headless) run_failed = true;
        } else {
            const std::uint32_t n = GameplayTraceRecordCount();
            std::fprintf(tf, "# gameplay trace v1 frames=%u records=%u\n",
                         GameplayFrameCount(), n);
            for (std::uint32_t i = 0; i < n; ++i) {
                PlayerGameplayTraceRecord rec{};
                if (GameplayTraceGetRecord(i, &rec) != 0u) break;
                std::fprintf(tf, "%u,%u,%u,%s\n", i, rec.frame, rec.kind, rec.detail);
            }
            if (std::fclose(tf) != 0 && headless) run_failed = true;
            std::fprintf(stderr, "[player] trace-out: %u records → %s\n", n, trace_out_path.c_str());
        }
    }

    // character-animation S1：动画 trace CSV（float 位型十六进制 → 逐位比对）。
    if ((headless || dryrun_frames > 0) && !animation_trace_path.empty()) {
        FILE* atf = std::fopen(animation_trace_path.c_str(), "w");
        if (!atf) {
            std::fprintf(stderr, "[player] animation-trace open failed: %s\n", animation_trace_path.c_str());
            if (headless) run_failed = true;
        } else {
            std::fprintf(atf, "# animation trace v1 rows=%zu joints<=2\n", g_anim_trace_rows.size());
            for (const AnimTraceRow& r : g_anim_trace_rows) {
                std::fprintf(atf, "%llu,%08x,%08x,%08x,%08x,%08x,%08x,%08x,%u\n",
                    static_cast<unsigned long long>(r.step), r.phase_bits,
                    r.tx[0], r.ty[0], r.tz[0], r.tx[1], r.ty[1], r.tz[1], r.joints);
            }
            std::fclose(atf);
            std::fprintf(stderr, "[player] animation-trace: %zu rows → %s\n",
                         g_anim_trace_rows.size(), animation_trace_path.c_str());
        }
    }

    if (metrics_file) std::fclose(metrics_file);
    if (record.enabled && captured_frames > 0) {
        std::fprintf(stderr,
                     "[player] record summary: frames=%ld rendered=%ld avgCaptureMs=%.2f dir=%s\n",
                     captured_frames, rendered_frames,
                     total_capture_ms / static_cast<double>(captured_frames),
                     record.directory.c_str());
    }

#if defined(PRIMAL_SCAN_LIDAR)
    prism::scan::ReleaseScanMeshes();
#endif
    if (closeWindowSurface) closeWindowSurface();
    if (!headless) {
        // Destroy pipeline (WaitIdle + release borrowing descriptors/framebuffers)
        // BEFORE destroying the render target / surface it rendered into.
        FluidSessionStop();
        DestroyStandardRenderPipeline();
    }
    if (surface_id != kInvalidSurfaceId)
        RemoveRenderSurface(surface_id);
    if (target) DestroyRenderTarget(target);
    if (headless) {
        const auto device = GetEngineDeviceHandle();
        std::fprintf(stderr, "[player] headless complete: logic_steps=%llu rendered_frames=%ld rhi_device=%llu\n",
            static_cast<unsigned long long>(committed_steps), rendered_frames,
            static_cast<unsigned long long>(device));
        if (device || rendered_frames) run_failed = true;
    }
    shutdown_scene();
    std::fputs(run_failed ? "[player] run failed\n" : "[player] clean exit\n", stderr);
    return run_failed ? 4 : 0;
}
