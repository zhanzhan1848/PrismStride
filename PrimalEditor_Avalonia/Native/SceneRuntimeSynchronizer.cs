using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using System.Text.Json;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Components;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.Content.Prefabs;
using PrimalEditor_Avalonia.Entities;
using PrimalEditor_Avalonia.GameProject;
using PrimalEditor_Avalonia.GameProject.Identifiers;
using PrimalEditor_Avalonia.Native;
using PrimalEditor_Avalonia.Native.MaterialGraph;
using PrimalEditor_Avalonia.Sequence;

namespace PrimalEditor_Avalonia.Native;

// The viewport allocates new arrays only when its orbit changes. Never
// serialize these transient poses or apply them to a document camera.
internal readonly record struct EditorCameraPose(float[] Position, float[] Rotation)
{
    public void Apply(uint entity) => NativeEngineBridge.SetEntityTransform(entity, Position, Rotation, null);
}

public sealed class SceneRuntimeSynchronizer
{
    /// <summary>
    /// Raised when an asset editor persists new content for a material
    /// asset (sidecar rewritten on disk). The owning world editor
    /// subscribes so entities that already reference the material pick up
    /// the change without an app restart. Static because asset editors
    /// are free-floating windows with no path back to their
    /// <see cref="ViewModels.WorldEditorViewModel"/>.
    /// </summary>
    public static event Action<AssetGuid>? MaterialSavedOnDisk;

    /// <summary>Publish a "material file was re-saved on disk" notification.</summary>
    public static void NotifyMaterialSaved(AssetGuid guid) => MaterialSavedOnDisk?.Invoke(guid);

    private readonly INativeEngineBridgeLike _bridge;
    private static readonly Transform IdentityTransform = new();
    private readonly RuntimeEntityMap _entities;
    private readonly RuntimeAssetMap _assets;
    private readonly RuntimeMaterialMap _materials;
    private readonly List<GameEntity> _live = new();
    private Scene? _nativeScene;
    private ulong _nativeWorldGeneration;
    private (int Depth, uint SceneCamera, CameraSample Older, CameraSample Latest) _editorHistory;
    private int _rebuildingHistory;
    private uint _pendingSample = uint.MaxValue;
    internal bool IsRebuildingEditorHistory => _rebuildingHistory > 0;

    internal void ResetEditorHistory()
    {
        _editorHistory = default;
        _rebuildingHistory = 0;
        _pendingSample = uint.MaxValue;
    }

    // A scene camera may be parented. Preserve its local TRS independently
    // of the editor orbit, which continues to move underneath Look Through.
    private readonly record struct CameraSample(EditorCameraPose? Orbit, float[]? Local, uint RasterSample = uint.MaxValue)
    {
        public static CameraSample Read(EditorCameraPose? orbit, uint sceneCamera) =>
            sceneCamera == 0 ? new(orbit, null) : new(null, NativeEngineBridge.GetEntityLocalTransform(sceneCamera));

        public bool Valid => Orbit.HasValue || Local != null;

        public void Apply(uint host, CameraSample current)
        {
            if (Local is not { } trs) { Orbit?.Apply(host); return; }
            // Avoid an Euler round trip for a dolly or a stationary camera.
            var rotation = current.Local is { } old && old.AsSpan(3, 3).SequenceEqual(trs.AsSpan(3, 3))
                ? null : trs[3..6];
            NativeEngineBridge.SetEntityLocalTransform(host, trs[..3], rotation, trs[6..]);
        }
    }

    private sealed class RestoreCamera(uint host, CameraSample live, CameraSample saved) : IDisposable
    {
        public void Dispose() => live.Apply(host, saved);
    }

    internal IDisposable? ReplayEditorCamera(uint host, EditorCameraPose? orbit, uint sceneCamera = 0)
    {
        if (_editorHistory.Depth != 0 && _editorHistory.SceneCamera != sceneCamera) ResetEditorHistory();
        if (_rebuildingHistory == 0)
        {
            // Explicit captures can also advance this pipeline. Read its next
            // sample and save it with the pose only if this submission succeeds.
            _pendingSample = NativeEngineBridge.PipelineEditorRasterSample(_nativeWorldGeneration);
            return null;
        }
        var live = CameraSample.Read(orbit, sceneCamera);
        if (!live.Valid) { ResetEditorHistory(); return null; }
        var saved = _rebuildingHistory == 2 ? _editorHistory.Older : _editorHistory.Latest;
        var entity = sceneCamera == 0 ? host : sceneCamera;
        NativeEngineBridge.PipelineEditorRasterSample(_nativeWorldGeneration, saved.RasterSample);
        saved.Apply(entity, live);
        return new RestoreCamera(entity, live, saved);
    }

    // A three-slot frame ring has at most two preceding frames. Refill
    // only the history we had, at one real offscreen submission per tick.
    // A rejected draw never reaches this method or consumes a slot.
    internal bool AcceptEditorSubmission(EditorCameraPose? orbit, uint sceneCamera = 0)
    {
        if (_rebuildingHistory > 0)
        {
            --_rebuildingHistory;
            return false;
        }
        var sample = CameraSample.Read(orbit, sceneCamera) with { RasterSample = _pendingSample };
        if (!sample.Valid) { ResetEditorHistory(); return true; }
        if (_editorHistory.SceneCamera != sceneCamera) ResetEditorHistory();
        _editorHistory = (Math.Min(2, _editorHistory.Depth + 1), sceneCamera, _editorHistory.Latest, sample);
        return true;
    }

    internal ulong NativeWorldGeneration(Scene? scene) =>
        ReferenceEquals(_nativeScene, scene) ? _nativeWorldGeneration : 0;

    internal HashSet<string> BoundMeshKeys() =>
        BuildIdentitySnapshot(_entities, _bridge).Select(row => row.StableKey).ToHashSet();

    // Only the owner of the authoring document may rebuild its native entities.
    // The caller holds the viewport render lock through this entire operation.
    internal bool TryRecoverEditorPipeline(Scene scene, int width, int height, ref ulong target,
        ref uint sceneCamera, Action applyPreset)
    {
        var generation = NativeWorldGeneration(scene);
        if (IsPlaying || generation == 0 || NativeEngineBridge.PhysicsIsRunning() ||
            NativeEngineBridge.PipelinePrepareEditorRebuild(generation) == 0) return false;

        var history = _editorHistory;
        var previous = sceneCamera;
        var cameraGuid = previous == 0 ? default : _entities.Enumerate().First(p => p.Value == previous).Key;
        var pose = CameraSample.Read(null, previous);
        var keys = BoundMeshKeys();
        var mode = NativeEngineBridge.PipelineGetViewMode();
        var pass = NativeEngineBridge.PipelineGetPassDebugView();
        if (history.SceneCamera != (pass != 0 ? 0 : previous)) history = default;

        // Unregister the old mesh proxies while their pipeline still exists.
        // A discarded command can also leave the output image's layout stale.
        Teardown();
        NativeEngineBridge.DestroyStandardRenderPipeline();
        NativeEngineBridge.DestroyRenderTarget(target);
        target = 0;
        NativeEngineBridge.SetPipelineViewportSize(width, height);
        if (NativeEngineBridge.CreateEditorRenderPipeline(NativeEngineBridge.GetEngineDeviceHandle()) == 0)
            throw new InvalidOperationException("Cannot recreate the editor pipeline");
        applyPreset();
        NativeEngineBridge.PipelineSetViewMode(mode);
        NativeEngineBridge.PipelineSetPassDebugView(pass);
        Sync(scene);
        if (NativeWorldGeneration(scene) <= generation || !keys.SetEquals(BoundMeshKeys()))
            throw new InvalidOperationException("Editor recovery did not restore all mesh bindings");
        if (previous != 0)
        {
            sceneCamera = _entities.GetEntityId(cameraGuid) ??
                throw new InvalidOperationException("Editor recovery lost the selected camera");
            if (pose.Valid) pose.Apply(sceneCamera, CameraSample.Read(null, sceneCamera));
            if (history.SceneCamera != 0) history.SceneCamera = sceneCamera;
            NativeEngineBridge.SetEntityCameraAspectRatio(sceneCamera, (float)width / height);
        }
        target = NativeEngineBridge.CreateRenderTarget(width, height, NativeEngineBridge.RenderTargetFormat.RGBA16F);
        if (target == 0) throw new InvalidOperationException("Cannot recreate the editor output");
        _editorHistory = history;
        _rebuildingHistory = history.Depth;
        return true;
    }

    private readonly Dictionary<AssetGuid, uint> _materialGraphIds = new();
    private readonly Dictionary<string, ulong> _worldTextureIds = new(StringComparer.OrdinalIgnoreCase);
    private EditorModelMaterials? _modelMaterials;
    private ulong _defaultMaterialId;
    private readonly Dictionary<BuiltinMeshKind, ulong> _builtinGeometryIds = new();
    private readonly Dictionary<EditorHelperKind, ulong> _editorHelperGeometryIds = new();
    // scripting S1：实体 GUID → 引擎脚本 handle（Teardown/参数热改时销毁重建）。
    private readonly Dictionary<Guid, ulong> _scriptHandles = new();
    // SB3：实体 GUID → soft instance / cooked asset（Teardown / RemoveEntity 拆除）。
    private readonly Dictionary<Guid, ulong> _softHandles = new();
    private readonly Dictionary<Guid, ulong> _softAssets = new();
    // Document ConfigVersion that was last successfully materialized (A02 rematerialize).
    private readonly Dictionary<Guid, uint> _softConfigVersions = new();
    internal bool IsPlaying { get; private set; }
    internal uint PlayPlayer { get; private set; } = NativeEngineBridge.InvalidEntityId;
    internal uint PlayCamera { get; private set; } = NativeEngineBridge.InvalidEntityId;
    internal uint PlayMesh => _bridge.TryGetRenderMeshEntityId(PlayPlayer) ?? NativeEngineBridge.InvalidEntityId;
    internal bool PlayHasCharacter { get; private set; }
    internal string? PlaySpawnWarning { get; private set; }
    internal uint PlayAnimationClip { get; private set; }
    internal bool PlayGrounded => PlayHasCharacter && _playCharacterState[3] != 0;
    internal float PlayHorizontalSpeed => _playCharacterState[4];
    internal int PlayMana => PlayHasCharacter ? GameplayNative.PlayerInteger(PlayPlayer, "mana") : 0;
    private string? _playLightMessage;
    internal long PlayLightMessageTick { get; private set; }
    internal string? PlayLightMessage
    {
        get => _playLightMessage;
        private set
        {
            _playLightMessage = value;
            PlayLightMessageTick = Environment.TickCount64;
        }
    }
    internal IReadOnlyList<PlayLightOrb> PlayLights => _playLights;
    private readonly List<PlayLightOrb> _playLights = new();
    private bool _playLightQueued;
    private const int PlayLightSteps = 480;
    private const float PlayLightSpeed = 12f;
    private GameEntity? _playOrbPrefab;
    private bool _reservedPlayMesh;

    internal Scene? PlayScene { get; private set; }
    internal ulong PlaySceneStep { get; private set; }
    internal float PlayFacing => _playFacing;
    // One persistent local player per project. Never persist the current ECS handle.
    internal Guid PlayPlayerIdentity { get; } = new("cc2c7016-790c-449a-b6ec-bad035318d09");
    private Project? _playProject;
    private Scene? _authorScene;
    private string _playRoot = "";
    private IntPtr _playSession;
    private GameEntity[] _portals = [];
    private GameEntity? _enteredPortal;
    private sealed record SavedOrb(Vector3 Position, Vector3 Target, Vector3 Color, int StepsRemaining);
    private sealed record SavedPlayState(float Facing, float LandingTime, uint AnimationClip, SavedOrb[] Orbs,
        float GestureRemaining = 0);
    private static readonly JsonSerializerOptions PlayStateJson = new() { IncludeFields = true };

    internal sealed class PlayLightOrb(uint entity, Vector3 position, Vector3 target, Vector3 color)
    {
        internal uint Entity { get; } = entity;
        internal Vector3 Position { get; set; } = position;
        internal Vector3 Target { get; } = target;
        internal Vector3 Color { get; } = color;
        internal int StepsRemaining { get; set; } = PlayLightSteps;
        internal bool Landed => Position == Target;
    }
    private readonly float[] _playCharacterState = new float[8];
    private ulong _playCollisionBody;
    private float _playFacing;
    private float _playCameraLowering;
    private bool _referenceProjection;
    private bool _fixedPlayCamera;
    private SceneEnvironment? _restorePlayEnvironment;
    // AddEntityCamera mode 2 is the standard right-handed perspective (clip.w = -view.z).
    private const uint StandardPerspective = 2;
    private const float ReferenceFov = 75f * (MathF.PI / 180f);
    internal PlayRobotAnimation PlayAnimation { get; } = new();
    private (string AssetRoot, ulong Mesh, ulong[] Textures)? _defaultRobot;
    private readonly List<GameEntity> _hiddenPlayHelpers = new();
    internal const float PlayCameraFov = 60f * MathF.PI / 180f;
    private const float PlayCapsuleRadius = 0.29f;

    private enum EditorHelperKind
    {
        Light,
        Camera,
    }

    public SceneRuntimeSynchronizer(
        INativeEngineBridgeLike bridge,
        RuntimeEntityMap entities,
        RuntimeAssetMap assets,
        RuntimeMaterialMap materials)
    {
        _bridge = bridge;
        _entities = entities;
        _assets = assets;
        _materials = materials;
    }

    /// <summary>Target platform whose Cooked directory the synchronizer should resolve to. Defaults to "Editor".</summary>
    public string CookedPlatform { get; set; } = "Editor";
    /// <summary>Build configuration whose Cooked directory the synchronizer should resolve to. Defaults to "DebugEditor".</summary>
    public string CookedConfiguration { get; set; } = "DebugEditor";
    /// <summary>
    /// Set true to fall back to the source asset path when no cooked
    /// artifact exists yet. Useful for editor sessions where the user
    /// is iterating on assets without rebuilding the Cooked folder
    /// each time; production builds should set this false.
    /// </summary>
    public bool UseSourceAsFallback { get; set; } = true;

    public bool IsBridgeAvailable => _bridge.IsLoaded;

    /// <summary>
    /// Pushes editor-side transform changes through the same bridge instance
    /// that registered the entity's render resources. The production adapter
    /// mirrors this update to the separate pipeline mesh entity created by
    /// PipelineRegisterMeshEntity; calling NativeEngineBridge directly would
    /// update only the source ECS entity and leave the visible mesh at its old
    /// transform.
    /// </summary>
    public void PushTransforms(IEnumerable<GameEntity> entities)
    {
        if (!_bridge.IsLoaded) return;
        foreach (var entity in entities)
        {
            if (_entities.GetEntityId(entity.EntityGuid) is not { } runtimeId) continue;
            var transform = entity.GetTransform() ?? IdentityTransform;
            PushAuthoredTransform(entity, runtimeId, transform);

            // PFX 发射器跟随实体位置（拖拽 gizmo / 属性面板改位置即生效）
            if (entity.GetComponent<PrimalEditor_Avalonia.Components.ParticleFXComponent>() != null
                && PfxEmitterByRuntime.TryGetValue(runtimeId, out var pfxId))
            {
                PushEmitterPosition(entity, runtimeId, pfxId, transform);
            }
        }
        RefreshParentedEmitters();
    }

    private void PushEmitterPosition(GameEntity entity, uint runtimeId, uint emitter, Transform authored)
    {
        var attached = entity.InheritParentTransform && entity.Parent is not null;
        _bridge.PfxBindEmitterEntity(emitter, attached ? runtimeId : NativeEngineBridge.InvalidEntityId);
        if (attached)
        {
            var world = _bridge.GetWorldPosition(runtimeId);
            _bridge.PfxSetEmitterPosition(emitter, world.x, world.y, world.z);
        }
        else
            _bridge.PfxSetEmitterPosition(emitter, authored.PositionX, authored.PositionY, authored.PositionZ);
    }

    internal void RefreshParentedEmitters()
    {
        if (PfxEmitterByRuntime.Count == 0) return;
        foreach (var e in _live)
            if (e.InheritParentTransform && e.Parent is not null
                && _entities.GetEntityId(e.EntityGuid) is { } id && PfxEmitterByRuntime.TryGetValue(id, out var emitter))
                PushEmitterPosition(e,id,emitter,e.GetTransform() ?? IdentityTransform);
    }

    private void PushAuthoredTransform(GameEntity entity, uint id, Transform t)
    {
        uint parentId = NativeEngineBridge.InvalidEntityId;
        if (entity.InheritParentTransform && entity.Parent is { } parent)
        {
            if (_entities.GetEntityId(parent.EntityGuid) is not { } mapped)
                throw new InvalidOperationException($"Unresolved transform parent for {entity.Name}");
            parentId = mapped;
        }
        if (!_bridge.SetTransformParent(id, parentId))
            throw new InvalidOperationException($"Invalid transform parent for {entity.Name}");
        _bridge.SetRenderProxyInheritance(id, parentId != NativeEngineBridge.InvalidEntityId ||
            entity.Children.Any(child => child.InheritParentTransform));
        _bridge.SetLocalTransform(id,
            new[] {t.PositionX,t.PositionY,t.PositionZ}, new[] {t.RotationX,t.RotationY,t.RotationZ},
            new[] {t.ScaleX,t.ScaleY,t.ScaleZ});
    }

    public void Teardown(bool keepProjectAssets = false)
    {
        TeardownEntities(keepProjectAssets);
        if (_modelMaterials != null && _bridge.BeginWorldMaterials(0, 0, 0))
        {
            _modelMaterials.Dispose();
            _modelMaterials = null;
        }
    }

    private void TeardownEntities(bool keepProjectAssets)
    {
        if (_nativeWorldGeneration != 0) _bridge.ReleaseEditorWorld(_nativeWorldGeneration);
        _nativeWorldGeneration = 0;
        ResetEditorHistory();
        _nativeScene = null;
        EndPlay();

        ClearAllSoftBodies();

        foreach (var entity in _live)
        {
            var id = _entities.GetEntityId(entity.EntityGuid);
            if (id is { } runtimeId) _bridge.DestroyEntity(runtimeId);
            _entities.Unregister(entity.EntityGuid);
        }
        _live.Clear();
        // Play swaps the live entities in a single project. Their imported
        // resources remain valid until the editor releases the project.
        if (!keepProjectAssets)
        {
            _bridge.ClearPlayShapeCache();
            _assets.Clear();
            _materials.Clear();
            foreach (var graphId in _materialGraphIds.Values)
            {
                if (graphId == 0) continue;
                try { MaterialGraphNative.Destroy(graphId); }
                catch { /* engine might be torn down already */ }
            }
            _materialGraphIds.Clear();
            _worldTextureIds.Clear();
            _defaultMaterialId = 0;
        }
        foreach (var geometryId in _builtinGeometryIds.Values)
        {
            if (geometryId == NativeEngineBridge.InvalidContentId) continue;
            try { _bridge.ProceduralMeshDestroy(geometryId); }
            catch { /* ignore: engine might be torn down already */ }
        }
        _builtinGeometryIds.Clear();
        foreach (var geometryId in _editorHelperGeometryIds.Values)
        {
            if (geometryId == NativeEngineBridge.InvalidContentId) continue;
            try { _bridge.ProceduralMeshDestroy(geometryId); }
            catch { /* ignore: engine might be torn down already */ }
        }
        _editorHelperGeometryIds.Clear();

        // 稳定键注册表随场景拆除清空（场景关闭；Sync 重同步前亦经此清空，
        // 随后 Sync 尾部以新快照重推）。
        _bridge.ClearEntityIdentities();
    }

	/// <summary>
	/// Remove one managed entity and its descendants from the live native
	/// scene. The production bridge also unregisters the pipeline mesh that
	/// belongs to each source entity.
	/// </summary>
	public void RemoveEntity(GameEntity entity)
	{
		ArgumentNullException.ThrowIfNull(entity);
		foreach (var child in entity.Children.ToArray()) RemoveEntity(child);

		if (_scriptHandles.Remove(entity.EntityGuid.Value, out var scriptHandle))
		{
			try { _bridge.ScriptDestroyForEntity(scriptHandle); }
			catch { /* ignore: engine might be torn down already */ }
		}
		RemoveSoftBody(entity.EntityGuid.Value);
		if (_entities.GetEntityId(entity.EntityGuid) is { } runtimeId)
		{
			_bridge.DestroyEntity(runtimeId);
			_entities.Unregister(entity.EntityGuid);
		}
		_live.Remove(entity);

		// 映射已变（实体注销）：重推全量快照（幂等）。
		PushEntityIdentities();
	}

    internal void AdoptReloadedScene(Scene staged, Scene document)
    {
        if (_nativeScene == staged) _nativeScene = document;
    }

    internal string LastSyncError { get; private set; } = string.Empty;

    public bool Sync(Scene scene, bool keepProjectAssets = false)
    {
        ArgumentNullException.ThrowIfNull(scene);
        LastSyncError = string.Empty;
        if (!_bridge.IsLoaded) return false;
        EditorModelMaterials? next;
        try
        {
            next = EditorModelMaterials.Prepare(_bridge, scene, ResolveCookedArtifactPath);
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException or JsonException)
        {
            LastSyncError = ex.Message;
            Logger.Warning(LastSyncError);
            return false;
        }

        // Keep the previous plan alive until registration succeeds. A missing
        // image or failed upload above leaves all current native IDs untouched.
        var previous = _nativeScene;
        var old = _modelMaterials;
        TeardownEntities(keepProjectAssets);
        if (BindPrepared(scene, next))
        {
            old?.Dispose();
            return true;
        }

        LastSyncError = "Cannot bind model materials for " + scene.Name;
        TeardownEntities(keepProjectAssets);
        if (previous != null && keepProjectAssets && !BindPrepared(previous, old))
        {
            TeardownEntities(keepProjectAssets);
            LastSyncError += ". Could not restore the previous scene";
        }
        if (_nativeScene == null && _modelMaterials != null && _bridge.BeginWorldMaterials(0, 0, 0))
            _modelMaterials = null;
        if (_modelMaterials != next) next?.Dispose();
        if (_modelMaterials != old) old?.Dispose();
        Logger.Warning(LastSyncError);
        return false;
    }

    private bool BindPrepared(Scene scene, EditorModelMaterials? plan)
    {
        if (plan != null ? !plan.Begin() : _modelMaterials != null && !_bridge.BeginWorldMaterials(0, 0, 0))
            return false;
        _modelMaterials = plan;

        // Pre-create the editor's default white PBR material once per
        // scene activation. Entities whose MeshRendererComponent has
        // an empty MeshGuid (Character placeholder, future "use
        // default" props) bind this material; the procedural sphere
        // geometry below stands in for the missing mesh. Caching
        // avoids leaking a material id per toolbar click.
        if (_defaultMaterialId == 0) _defaultMaterialId = _bridge.CreateDefaultMaterial();

        bool createdAll = true;
        foreach (var entity in RuntimeSceneExporter.Enumerate(scene.Entities))
        {
            if (entity.EntityGuid.Value == Guid.Empty) { createdAll = false; continue; }
            var position = entity.GetTransform();
            var entityId = _bridge.CreateEntity(
                position?.PositionX ?? 0f,
                position?.PositionY ?? 0f,
                position?.PositionZ ?? 0f);
            if (entityId == NativeEngineBridge.InvalidEntityId) { createdAll = false; continue; }
            _entities.Register(entity.EntityGuid, entityId);
            _live.Add(entity);
        }

        // Resolve all parent IDs before creating physics bodies from their world pose.
        PushTransforms(_live);
        foreach (var entity in _live)
        {
            var meshRenderer = entity.GetComponent<MeshRendererComponent>();
            if (meshRenderer is null) continue;
            if (_entities.GetEntityId(entity.EntityGuid) is { } runtimeId)
                createdAll &= BindSceneMesh(runtimeId, meshRenderer);
        }

        foreach (var entity in _live)
        {
            if (_entities.GetEntityId(entity.EntityGuid) is not { } runtimeId) continue;
            SyncAnimation(entity, runtimeId);

            foreach (var light in entity.Components.OfType<LightComponent>())
            {
                _bridge.AddEntityLight(runtimeId, light);
            }

            foreach (var camera in entity.Components.OfType<CameraComponent>())
            {
                _bridge.AddEntityCamera(runtimeId,
                    (uint)camera.Projection,
                    // Graphics backends store FOV as a fraction of PI.
                    camera.FieldOfViewDegrees / 180f,
                    aspectRatio: 1.0f,
                    nearZ: camera.NearPlane,
                    farZ: camera.FarPlane,
                    upVector: new[] { 0f, 1f, 0f });
            }

            // 物理组件（M2-D）：collider 必须先于 rigidbody（EngineDLL 语义：
            // RigidBody 物化依赖同实体已存在的 Collider）
            foreach (var collider in entity.Components.OfType<ColliderComponent>())
            {
                _bridge.AddEntityCollider(runtimeId,
                    (uint)collider.Shape,
                    new[] { collider.HalfX, collider.HalfY, collider.HalfZ },
                    new[] { 0f, 0f, 0f },
                    collider.IsTrigger,
                    (uint)collider.Layer);
            }

            foreach (var rigidBody in entity.Components.OfType<RigidBodyComponent>())
            {
                _bridge.AddEntityRigidBody(runtimeId,
                    (uint)rigidBody.Mode,
                    rigidBody.Mass,
                    rigidBody.Restitution,
                    rigidBody.Friction,
                    new[] { rigidBody.VelocityX, rigidBody.VelocityY, rigidBody.VelocityZ });
            }

            TryMaterializeSoftBody(entity);

            // 粒子发射器（plan §6.3 B4 P1）：预设标量场填默认 config，
            // 覆盖 SpawnRate（blob offset 8 = emitter_config.spawn_rate），
            // 再为实体创建发射器。曲线字段由引擎侧 SanitizeConfig 置空。
            foreach (var emitter in entity.Components.OfType<ParticleEmitterComponent>())
            {
                if (!emitter.IsEnabled) continue;
                if (!_bridge.ParticleEnsureSystems()) break;
                var size = (int)_bridge.ParticleEmitterConfigSize();
                if (size <= 0) break;
                var config = new byte[size];
                // preset_manager::get_preset 是精确匹配，且引擎内置名首字母
                // 大写（"Fire"/"Dust"/…）。历史场景里可能存着小写 "fire"，
                // 先按不区分大小写对齐到引擎列表里的规范名再应用。
                var presetName = ResolvePresetName(emitter.PresetName);
                if (!_bridge.ParticlePresetApplyToConfig(presetName, config) &&
                    !_bridge.ParticlePresetApplyToConfig("Fire", config))
                {
                    Logger.Warning($"[Particle] preset '{presetName}' unavailable, entity '{entity.Name}' skipped");
                    break;
                }
                BitConverter.GetBytes(emitter.SpawnRate).CopyTo(config, 8);
                var emitterId = _bridge.EmitterCreateForEntity(runtimeId, config);
                if (emitterId == 0)
                    Logger.Warning($"[Particle] emitter creation failed for '{entity.Name}'");
                else
                    Logger.Info($"[Particle] emitter {emitterId} created for '{entity.Name}' (preset={presetName})");
            }

            // PFX 可编程粒子框架（N1 基础接线）：按资产路径创建发射器并应用暴露参数。
            foreach (var pfx in entity.Components.OfType<ParticleFXComponent>())
            {
                if (!pfx.IsEnabled) continue;
                if (string.IsNullOrWhiteSpace(pfx.AssetPath))
                {
                    Logger.Warning($"[ParticleFX] entity '{entity.Name}' has no AssetPath, skipped");
                    continue;
                }
                if (!_bridge.PfxSystemEnsure()) break;
                var pfxEmitterId = _bridge.PfxEmitterCreateFromAsset(pfx.AssetPath);
                if (pfxEmitterId == 0)
                {
                    Logger.Warning($"[ParticleFX] asset '{pfx.AssetPath}' failed to load for '{entity.Name}'");
                    continue;
                }
                RegisterPfxRuntimeEmitter(runtimeId, pfx.AssetPath, pfxEmitterId);
                PushEmitterPosition(entity, runtimeId, pfxEmitterId, entity.GetTransform() ?? IdentityTransform);
                foreach (var (paramName, paramValue) in pfx.ExposedParams)
                {
                    _bridge.PfxSetExposedParam(pfxEmitterId, PfxHash.HashName(paramName), paramValue);
                }
                Logger.Info($"[ParticleFX] emitter {pfxEmitterId} created for '{entity.Name}' (asset={pfx.AssetPath})");
            }

            BindEditorHelperMesh(entity, runtimeId);

            var transform = entity.GetTransform() ?? IdentityTransform;
            PushAuthoredTransform(entity, runtimeId, transform);

            // PFX 发射器跟随实体位置（拖拽 gizmo / 属性面板改位置即生效）
            if (entity.GetComponent<PrimalEditor_Avalonia.Components.ParticleFXComponent>() != null
                && PfxEmitterByRuntime.TryGetValue(runtimeId, out var pfxId))
            {
                PushEmitterPosition(entity, runtimeId, pfxId, transform);
            }
        }

        // 稳定键注册表（2026-11-05 lightmap 稳定键计划）：场景激活/加载完成
        //（全部实体创建、网格绑定后）全量推送。
        if (PushEntityIdentities() && createdAll)
        {
            var ids = _entities.Enumerate().Select(pair => pair.Value).ToArray();
            if (ids.Length == _live.Count)
            {
                _nativeWorldGeneration = _bridge.PublishEditorWorld(ids);
                ResetEditorHistory();
                _nativeScene = scene;
                NativeEngineBridge.PipelineSetSceneAssetContext(
                    AssetRegistry.ProjectRoot is { } root ? Path.Combine(root, "Scenes") : "", scene.Name);
            }
        }
        // Existing authoring scenes allow a material dependency to arrive late.
        return plan == null || _nativeWorldGeneration != 0;
    }

    // ---- 实体稳定键注册表推送（2026-11-05 lightmap 稳定键计划） ----
    // lightmap bake 的 per-instance 键烧的是易失 runtime id（mesh_<h>_e<id>），
    // 产物 lightmap.lmap 跨会话失配。修复：编辑器把 runtime native entity id →
    // 实体 GUID 稳定键的全量快照批量推给引擎（引擎侧按 native id upsert，全量
    // 推送天然幂等）。推送时机 = 实体/网格生命周期节点：Sync（场景激活）、
    // SyncEntity（实体创建）、RemoveEntity（实体删除）、RefreshEntityMaterials/
    // RefreshEntityMesh（网格重绑会更换管线 mesh 实体 id）、Teardown（清空）。

    /// <summary>稳定键 = "e" + 实体 GUID 的 N 格式（32 小写 hex，总 33 字符）。</summary>
    internal static string BuildEntityStableKey(EntityGuid guid) => "e" + guid.Value.ToString("N");

    /// <summary>
    /// 构造稳定键注册表全量快照（纯函数，测试直测）：遍历
    /// <see cref="RuntimeEntityMap"/> 的全部 guid → runtime id 映射，经桥解析
    /// 出管线 mesh 实体 id（bake 键 e&lt;id&gt; 里的 id 即它，而非 source ECS
    /// id）。只有 mesh 实体才有管线侧实体——无 id 的实体跳过。
    /// </summary>
    internal static NativeEngineBridge.EntityIdentityC[] BuildIdentitySnapshot(
        RuntimeEntityMap entities, INativeEngineBridgeLike bridge)
    {
        var snapshot = new List<NativeEngineBridge.EntityIdentityC>();
        foreach (var (guid, nativeId) in entities.Enumerate())
        {
            // Slot zero is valid when the scene is created before the viewport.
            if (nativeId == NativeEngineBridge.InvalidEntityId) continue;
            // 只有 mesh 实体才有管线侧实体（PipelineRegisterMeshEntity 路径）；
            // 灯光/相机等纯组件实体不参与 bake，跳过。
            if (bridge.TryGetRenderMeshEntityId(nativeId) is not { } meshEntityId) continue;
            snapshot.Add(new NativeEngineBridge.EntityIdentityC
            {
                NativeEntityId = meshEntityId,
                StableKey = BuildEntityStableKey(guid),
            });
        }
        return snapshot.ToArray();
    }

    /// <summary>
    /// 推送全量快照（幂等）。失败仅记日志不抛异常——引擎注册表保持旧态时
    /// bake 回退易失 runtime id 键（现行为），不阻塞场景同步。
    /// </summary>
    private bool PushEntityIdentities()
    {
        if (!_bridge.IsLoaded) return false;
        try
        {
            var snapshot = BuildIdentitySnapshot(_entities, _bridge);
            if (_bridge.SetEntityIdentities(snapshot)) return true;
            Logger.Warning(
                $"SceneRuntimeSynchronizer: identity push rejected ({snapshot.Length} entries) — engine registry stale");
        }
        catch (Exception ex)
        {
            Logger.Error("SceneRuntimeSynchronizer: identity push failed", ex);
        }
        return false;
    }

    private bool BindSceneMesh(uint runtimeId, MeshRendererComponent meshRenderer)
    {
        bool required = meshRenderer.MaterialGuids.Count == 0 && _modelMaterials?.HasSlots(meshRenderer.MeshGuid) == true;
        if (meshRenderer.MeshGuid.Value != Guid.Empty &&
            _assets.GetContentId(meshRenderer.MeshGuid) is null)
        {
            // Mesh GUID → AssetInfo (AssetRegistry) → ProjectRelativePath
            // → absolute cooked artifact path → ImportMesh. The .meta
            // file is the authority for the GUID; ProjectRelativePath
            // is the authority for the on-disk location; the cooked
            // artifact is what the engine actually loads.
            //
            // Legacy Sync callers can run before the asset registry is initialized.
            var info = AssetRegistry.GetByGuid(meshRenderer.MeshGuid.Value);
            string? cookedPath = null;
            if (info != null)
            {
                cookedPath = ResolveCookedArtifactPath(info);
                if (string.IsNullOrEmpty(cookedPath))
                {
                    Logger.Warning($"SceneRuntimeSynchronizer: cooked artifact missing for {info.FullPath}");
                    return !required;
                }
            }
            else if (UseSourceAsFallback)
            {
                // Lazy registration: register on-demand so the test
                // path that ships a guid-without-asset-registration
                // still walks the bridge.
                cookedPath = meshRenderer.MeshGuid.Value.ToString("D");
            }
            else
            {
                Logger.Warning($"SceneRuntimeSynchronizer: mesh asset not registered (guid={meshRenderer.MeshGuid})");
                return !required;
            }
            var contentId = _bridge.ImportMesh(_modelMaterials?.ResolveMesh(meshRenderer.MeshGuid, cookedPath!) ?? cookedPath!);
            if (contentId != NativeEngineBridge.InvalidContentId)
                _assets.Register(meshRenderer.MeshGuid, contentId);
        }

        var meshContentId = _assets.GetContentId(meshRenderer.MeshGuid);
        ulong? finalMeshContentId = null;
        if (meshContentId.HasValue && meshContentId.Value != NativeEngineBridge.InvalidContentId)
        {
            finalMeshContentId = meshContentId.Value;
        }
        else if (meshRenderer.MeshGuid.Value == Guid.Empty &&
                 meshRenderer.BuiltinMesh != BuiltinMeshKind.None)
        {
            // Built-in toolbar entities intentionally have no asset
            // GUID; resolve their persisted procedural mesh kind.
            finalMeshContentId = EnsureBuiltinGeometry(meshRenderer.BuiltinMesh);
        }
        if (!finalMeshContentId.HasValue ||
            finalMeshContentId.Value == NativeEngineBridge.InvalidContentId) return !required;

        // Keep the editor-side material runtime map populated for
        // material lifecycle/state tracking. Forward rendering binds the
        // resolved texture content IDs below; these runtime IDs must not
        // be passed as texture IDs.
        foreach (var materialGuid in meshRenderer.MaterialGuids)
            EnsureMaterial(materialGuid);

        if (!BindMeshTextures(runtimeId, finalMeshContentId.Value, meshRenderer, out var bySlot)) return !required;
        if (!bySlot) ApplyEntityMaterialGraphs(runtimeId, meshRenderer);
        return true;
    }

    // A compiled graph is an entity-wide override. Applying any one graph after
    // per-slot registration would replace the other primitives' texture choices.
    private bool ApplyEntityMaterialGraphs(uint runtimeId, MeshRendererComponent renderer)
    {
        var applied = false;
        foreach (var materialGuid in renderer.MaterialGuids)
        {
            var graphId = EnsureMaterialGraph(materialGuid);
            if (graphId == 0) continue;
            _bridge.ApplyMaterialGraph(runtimeId, graphId);
            applied = true;
        }
        return applied;
    }

    internal static string PlayAssetPath(string projectRoot, string name)
    {
        var project = Path.Combine(projectRoot, "Content", "DefaultPlay", name);
        if (File.Exists(project)) return project;
        var shared = Environment.GetEnvironmentVariable("PRIMAL_DEFAULT_PLAY_CONTENT");
        if (shared != null && File.Exists(Path.Combine(shared, name))) return Path.Combine(shared, name);
        return Path.Combine(AppContext.BaseDirectory, "Content", "DefaultPlay", name);
    }

    internal void BeginPlaySession(Scene scene, Project project, string projectRoot, float aspectRatio)
    {
        _playProject = project;
        _authorScene = PlayScene = scene;
        _playRoot = projectRoot;
        PlaySceneStep = 0;
        BeginPlay(scene, projectRoot, aspectRatio);
        if (PlayHasCharacter) _playSession = OpenPlayWorld(false);
    }

    private IntPtr OpenPlayWorld(bool load)
    {
        var project = _playProject!;
        var scenes = project.Scenes.Select(s => s.Guid.Value.ToString("N")).ToArray();
        var slot = Path.Combine(_playRoot, ".Primal", "Saves", "play.slot");
        var session = GameplayNative.WorldPlayOpen(project.Guid.Value.ToString("N"), scenes, (uint)scenes.Length,
            slot, load ? 1 : 0);
        if (session == IntPtr.Zero) throw new InvalidDataException(GameplayNative.WorldError);
        return session;
    }

    internal bool EndPlaySession(bool restoreAuthor = true)
    {
        EndPlay();
        if (_playSession != IntPtr.Zero)
        {
            GameplayNative.WorldPlayClose(_playSession);
            _playSession = IntPtr.Zero;
            GameplayNative.WorldDiscardPendingState();
        }
        var restored = !restoreAuthor || _authorScene == null || PlayScene == _authorScene ||
                       Sync(_authorScene, keepProjectAssets: true);
        // A failed preflight retains the current world. On Stop, it belongs
        // to Play and must never be exposed to the authoring tools.
        if (!restored) Teardown(keepProjectAssets: true);
        _authorScene = PlayScene = null;
        _playProject = null;
        _portals = [];
        _enteredPortal = null;
        return restored;
    }

    private (uint[] Handles, string[] Ids) PlayIdentities()
    {
        var handles = new uint[_live.Count + 1];
        var ids = new string[handles.Length];
        handles[0] = PlayPlayer;
        ids[0] = PlayPlayerIdentity.ToString("N");
        for (int i = 0; i < _live.Count; ++i)
        {
            var guid = _live[i].EntityGuid;
            handles[i + 1] = _entities.GetEntityId(guid)!.Value;
            ids[i + 1] = guid.Value.ToString("N");
        }
        return (handles, ids);
    }

    private void CapturePlayScene(bool checkpoint)
    {
        if (_live.Any(e => e.GetComponent<RigidBodyComponent>() is { Mode: not RigidBodyMode.Static }))
            throw new InvalidOperationException("场景含不可保存的动态刚体");
        var state = new SavedPlayState(_playFacing, PlayAnimation.LandingTime, PlayAnimationClip,
            _playLights.Select(o => new SavedOrb(o.Position, o.Target, o.Color, o.StepsRemaining)).ToArray(),
            PlayAnimation.GestureRemaining);
        var (handles, ids) = PlayIdentities();
        if (GameplayNative.WorldPlayCapture(_playSession, PlayScene!.Guid.Value.ToString("N"), handles, ids,
                (uint)handles.Length, PlaySceneStep, JsonSerializer.Serialize(state, PlayStateJson), checkpoint ? 1 : 0) == 0)
            throw new InvalidOperationException(GameplayNative.WorldError switch
            {
                "player must be grounded" => "角色着地后才能操作",
                "player must be stationary" => "请先让角色静止",
                var error => error
            });
    }

    // Only the runtime binding changes. The authoring VM retains its document,
    // selection, camera settings and undo stack throughout the session.
    private void BindPlayScene(IntPtr session, Scene scene, Transform? arrival, int mana, float aspectRatio)
    {
        var key = scene.Guid.Value.ToString("N");
        var trs = new float[9];
        var data = GameplayNative.WorldPlaySnapshot(session, key, PlayPlayerIdentity.ToString("N"), trs, out ulong steps);
        SavedPlayState? saved = null;
        if (data != IntPtr.Zero)
        {
            saved = JsonSerializer.Deserialize<SavedPlayState>(Marshal.PtrToStringUTF8(data)!, PlayStateJson);
            if (saved?.Orbs == null || saved.Orbs.Any(o => o.StepsRemaining is <= 0 or > PlayLightSteps))
                throw new InvalidDataException("光球存档损坏");
            arrival ??= new Transform { PositionX = trs[0], PositionY = trs[1], PositionZ = trs[2], RotationY = saved.Facing };
        }
        else if (GameplayNative.WorldError is { Length: > 0 } error) throw new InvalidDataException(error);
        else if (arrival == null) throw new InvalidDataException("缺少玩家检查点");
        NativeEngineBridge.FlushGPU();
        if (!Sync(scene, keepProjectAssets: true)) throw new InvalidOperationException(LastSyncError);
        GameplayNative.WorldDiscardPendingState();
        GameplayNative.WorldSetRestoringScripts(saved == null ? 0 : 1);
        try { BeginPlay(scene, _playRoot, aspectRatio, arrival); }
        finally { GameplayNative.WorldSetRestoringScripts(0); }
        if (!PlayHasCharacter) throw new InvalidOperationException("目标场景没有可站立的地面");
        var (handles, ids) = PlayIdentities();
        if (GameplayNative.WorldPlayRestore(session, key, handles, ids, (uint)handles.Length, mana) == 0)
            throw new InvalidDataException(GameplayNative.WorldError);
        if (saved != null)
        {
            PlayAnimation.Reset(_bridge.AnimationClipCount(PlayPlayer), saved.LandingTime,
                (RobotClip)saved.AnimationClip, saved.GestureRemaining);
            PlayAnimationClip = saved.AnimationClip;
            foreach (var orb in saved.Orbs)
            {
                if (CreatePlayLight(orb.Position, orb.Target, orb.Color, orb.StepsRemaining) is { } error)
                    throw new InvalidOperationException(error);
            }
        }
        PlayScene = scene;
        PlaySceneStep = saved == null ? 0 : steps;
    }

    private void ChangePlayScene(IntPtr session, Scene target, Transform? arrival, float aspectRatio)
    {
        if (RuntimeSceneExporter.Enumerate(target.Entities).Any(e =>
                e.GetComponent<RigidBodyComponent>() is { Mode: not RigidBodyMode.Static }))
            throw new InvalidOperationException("目标场景含不可保存的动态刚体");
        var source = PlayScene!;
        var camera = PlayCamera;
        CapturePlayScene(false);
        try
        {
            // The current player's balance follows the stable identity. Only
            // Continue reads it from the checkpoint's active scene.
            BindPlayScene(session, target, arrival, session == _playSession ? PlayMana : -1, aspectRatio);
            _enteredPortal = null;
        }
        catch
        {
            if (!IsPlaying || PlayCamera != camera)
                BindPlayScene(_playSession, source, null, -1, aspectRatio);
            throw;
        }
    }

    internal bool PlayCheckpoint(bool resume, float aspectRatio)
    {
        if (!PlayHasCharacter) return false;
        var candidate = IntPtr.Zero;
        try
        {
            if (resume)
            {
                candidate = OpenPlayWorld(true);
                var active = Guid.Parse(Marshal.PtrToStringUTF8(GameplayNative.WorldPlayActive(candidate))!);
                var scene = _playProject!.Scenes.FirstOrDefault(s => s.Guid.Value == active && !s.AwaitingPayload)
                    ?? throw new InvalidDataException("找不到存档场景");
                ChangePlayScene(candidate, scene, null, aspectRatio);
                GameplayNative.WorldPlayClose(_playSession);
                _playSession = candidate;
                candidate = IntPtr.Zero;
                PlayLightMessage = "已继续试玩";
            }
            else
            {
                CapturePlayScene(true);
                if (GameplayNative.WorldPlaySave(_playSession) == 0)
                    throw new IOException(GameplayNative.WorldError);
                PlayLightMessage = "检查点已保存";
            }
            return true;
        }
        catch (Exception ex)
        {
            PlayLightMessage = resume ? $"继续失败：{ex.Message}" : $"保存失败：{ex.Message}";
            return false;
        }
        finally
        {
            if (candidate != IntPtr.Zero) GameplayNative.WorldPlayClose(candidate);
        }
    }

    internal bool StepPlaySession(float aspectRatio)
    {
        ++PlaySceneStep;
        if (!PlayGrounded || _portals.Length == 0) return false;
        GameEntity? entered = null;
        foreach (var portal in _portals)
        {
            var region = portal.GetTransform()!;
            if (MathF.Abs(_playCharacterState[0] - region.PositionX) <= region.ScaleX * .5f &&
                MathF.Abs(_playCharacterState[2] - region.PositionZ) <= region.ScaleZ * .5f &&
                MathF.Abs(_playCharacterState[1] - region.PositionY) < 1f)
            {
                entered = portal;
                break;
            }
        }
        if (_enteredPortal == entered) return false;
        _enteredPortal = entered;
        if (entered == null) return false;
        var camera = PlayCamera;
        var target = entered.GetComponent<CrossSceneReferenceComponent>()?.Target.Value;
        try
        {
            var destination = _playProject!.Scenes.Where(s => s != PlayScene && !s.AwaitingPayload)
                .SelectMany(s => RuntimeSceneExporter.Enumerate(s.Entities)
                    .Where(e => e.IsEnabled && e.EntityGuid.Value == target).Select(e => (Scene: s, Anchor: e)))
                .SingleOrDefault();
            if (destination.Anchor?.GetTransform() is not { } anchor)
                throw new InvalidOperationException("传送区缺少有效的目标落点");
            ChangePlayScene(_playSession, destination.Scene, anchor, aspectRatio);
            PlayLightMessage = $"已到达 {destination.Scene.Name}";
        }
        catch (Exception ex)
        {
            PlayLightMessage = $"传送失败：{ex.Message}";
        }
        return PlayCamera != camera;
    }

    // A moving mesh baked into the static queries would remain at its starting pose.
    internal static bool IsStaticPlayObstacle(GameEntity entity)
    {
        for (GameEntity? node = entity; node != null; node = node.InheritParentTransform ? node.Parent : null)
            if (node.GetComponent<ColliderComponent>()?.IsTrigger == true ||
                node.GetComponent<RigidBodyComponent>() is { Mode: not RigidBodyMode.Static })
                return false;
        return true;
    }

    // Play owns the Lua instances. begin_play runs synchronously inside creation, so
    // editing, scene activation and viewport re-sync must never attach a script.
    internal void BeginPlay(Scene scene, string projectRoot, float aspectRatio, Transform? arrival = null)
    {
        if (IsPlaying) throw new InvalidOperationException("The scene is already playing");
        NativeEngineBridge.PipelineSetSceneAssetContext(Path.Combine(projectRoot, "Scenes"), scene.Name);
        var meshPath = PlayAssetPath(projectRoot, "robot_v1_play.mesh");
        var assetRoot = Path.GetDirectoryName(meshPath)!;
        string[] texturePaths = [Path.Combine(assetRoot, "albedo.texture"),
            Path.Combine(assetRoot, "normal.texture"), Path.Combine(assetRoot, "orm.texture")];
        if (_modelMaterials?.CanFitPlayRobot(texturePaths) == false)
            throw new InvalidOperationException("No free texture layer for the Play character");
        IsPlaying = true;
        try
        {
            GameplayNative.GameplayClear();
            PushTransforms(_live);
            var spawn = scene.Entities.FirstOrDefault(e => e.IsEnabled &&
                e.GetComponent<EntityMetadata>()?.Tags.Contains(SceneDefaults.PlayerInitTag) == true);
            var pose = arrival ?? spawn?.GetTransform() ?? IdentityTransform;
            _portals = _live.Where(e => e.IsEnabled && e.GetComponent<EntityMetadata>()?.Tags
                .Contains("primal.play-portal") == true && e.GetTransform() != null).ToArray();
            var skeleton = Path.Combine(assetRoot, "robot_v1_play.skel");
            var clips = Path.Combine(assetRoot, "robot_v1_play.anims");
            if (_defaultRobot is { } cached && cached.AssetRoot == assetRoot)
            {
                // A fresh project sync can import the same paths with new content IDs.
                // Use the active scene's IDs so full arrays really reuse their layers.
                if (_modelMaterials != null)
                    for (int i = 0; i < texturePaths.Length; ++i)
                        if (_worldTextureIds.TryGetValue(texturePaths[i], out var shared))
                            cached.Textures[i] = shared;
            }
            else
            {
                if (!File.Exists(meshPath)) throw new FileNotFoundException("Missing default Play robot", meshPath);
                var textures = new ulong[3];
                for (int i = 0; i < textures.Length; ++i)
                {
                    var texturePath = texturePaths[i];
                    if (!_worldTextureIds.TryGetValue(texturePath, out textures[i]))
                    {
                        textures[i] = _bridge.ImportCookedTexture(texturePath);
                        if (textures[i] == NativeEngineBridge.InvalidContentId)
                            throw new IOException($"Cannot import Play robot texture '{texturePath}'");
                        _worldTextureIds.Add(texturePath, textures[i]);
                    }
                }
                var mesh = _bridge.ImportMesh(meshPath);
                if (mesh == NativeEngineBridge.InvalidContentId)
                    throw new IOException($"Cannot import Play robot mesh '{meshPath}'");
                _defaultRobot = (assetRoot, mesh, textures);
            }
            var robot = _defaultRobot.Value;
            PlayPlayer = _bridge.CreateEntity(pose.PositionX, pose.PositionY, pose.PositionZ);
            if (PlayPlayer == NativeEngineBridge.InvalidEntityId)
                throw new InvalidOperationException("Cannot create the Play player");
            _bridge.SetEntityMeshTextures(PlayPlayer, robot.Mesh, robot.Textures);
            if (_bridge.TryGetRenderMeshEntityId(PlayPlayer) == null)
                throw new InvalidOperationException("Cannot register the Play robot mesh");
            _bridge.SetRenderProxyInheritance(PlayPlayer, true);
            _bridge.SetLocalTransform(PlayPlayer, [pose.PositionX, pose.PositionY, pose.PositionZ],
                [0, pose.RotationY, 0], [1, 1, 1]);
            if (!_bridge.AddEntityAnimation(PlayPlayer, new AnimationPlayerComponent { ClipIndex = (int)RobotClip.Idle }, skeleton, clips))
                throw new IOException($"Cannot play the robot idle clip from '{clips}' with '{skeleton}'");
            PlayAnimation.Reset(_bridge.AnimationClipCount(PlayPlayer));
            PlayAnimationClip = (uint)RobotClip.Idle;
            _playFacing = pose.RotationY;

            if (!NativeEngineBridge.PhysicsIsInitialized())
            {
                if (!NativeEngineBridge.PhysicsInitialize())
                    throw new InvalidOperationException("无法初始化试玩碰撞");
                NativeEngineBridge.PhysicsMaterializeAll();
            }

            var collisionMeshes = _live.Where(e => IsStaticPlayObstacle(e) && e.GetComponent<EntityMetadata>()?.Tags
                    .Contains(SceneDefaults.PlayMeshCollisionTag) == true)
                .Select(e => _entities.GetEntityId(e.EntityGuid) is { } id ? _bridge.TryGetRenderMeshEntityId(id) : null)
                .ToArray();
            if (collisionMeshes.Length > 0)
            {
                if (collisionMeshes.Any(id => id == null) || (_playCollisionBody = NativeEngineBridge.PipelineCreatePlayMeshBody(
                        collisionMeshes.OfType<uint>().ToArray(), (uint)collisionMeshes.Length)) == 0)
                    throw new InvalidOperationException("无法从已标记的场景网格建立试玩碰撞");
            }
            var spawnResult = NativeEngineBridge.PhysicsCharacterSpawnEntity(PlayPlayer,
                [pose.PositionX, pose.PositionY, pose.PositionZ, PlayCapsuleRadius, 1.8f, PlayRobotAnimation.WalkSpeed, 80f, 0f]);
            var anchor = $"{spawn?.Name ?? "Player Init Point"} ({pose.PositionX:F2}, {pose.PositionY:F2}, {pose.PositionZ:F2})";
            switch (spawnResult)
            {
                case NativeEngineBridge.PlayerSpawnResult.Ready:
                    PlayHasCharacter = true;
                    NativeEngineBridge.PhysicsCharacterGetEntityState(PlayPlayer, _playCharacterState);
                    break;
                case NativeEngineBridge.PlayerSpawnResult.NoFloor when collisionMeshes.Length == 0:
                    PlaySpawnWarning = $"{anchor} 附近缺少地面碰撞。当前可预览场景和镜头。";
                    break;
                case NativeEngineBridge.PlayerSpawnResult.NoFloor:
                    throw new InvalidOperationException($"{anchor} 附近没有可站立的落脚面");
                case NativeEngineBridge.PlayerSpawnResult.Obstructed:
                    throw new InvalidOperationException($"{anchor} 的四周或头顶净空不足");
                default:
                    throw new InvalidOperationException($"无法在 {anchor} 创建试玩角色控制器");
            }

            // Opt in per Play camera. Document cameras and other scenes in the same
            // project keep their own projection, including after a portal transition.
            var cameraTag = Environment.GetEnvironmentVariable("PRIMAL_PLAY_CAMERA_TAG");
            _referenceProjection = !string.IsNullOrEmpty(cameraTag) &&
                spawn?.GetComponent<EntityMetadata>()?.Tags.Contains(cameraTag) == true;
            _fixedPlayCamera = _referenceProjection && Environment.GetEnvironmentVariable("PRIMAL_PLAY_CAMERA_FOLLOW") != "1";
            if (_referenceProjection)
            {
                var environment = Environment.GetEnvironmentVariable("PRIMAL_HDR_NO_VERTICAL_FLIP_PATH");
                if (!File.Exists(environment) || !NativeEngineBridge.PipelineSetEnvironmentMap(environment))
                    throw new IOException($"Cannot bake the Play environment '{environment}'");
                _restorePlayEnvironment = (_authorScene ?? scene).Environment;
                NativeEngineBridge.PipelineSetSkyboxEnabled(true);
                Logger.Info($"[Play.Camera] camera={(_fixedPlayCamera ? "reference" : "follow")} fov=75 near=0.1 far=1000 skybox=on");
            }
            PlayCamera = _bridge.CreateEntity(0, 0, 0);
            if (PlayCamera == NativeEngineBridge.InvalidEntityId ||
                _bridge.AddEntityCamera(PlayCamera, _referenceProjection ? StandardPerspective : 0u,
                    _referenceProjection ? ReferenceFov : PlayCameraFov, aspectRatio,
                    _referenceProjection ? 0.1f : 0.05f, _referenceProjection ? 1000f : 500f, [0, 1, 0]) == 0)
                throw new InvalidOperationException("Cannot create the Play camera");
            if (_fixedPlayCamera)
            {
                var poseValues = (Environment.GetEnvironmentVariable("PRIMAL_PLAY_CAMERA_POSE") ?? "")
                    .Split(',').Select(x => float.Parse(x, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
                if (poseValues.Length != 6 || !poseValues.All(float.IsFinite))
                    throw new InvalidDataException("Expected Play camera position and Euler angles in degrees");
                const float degrees = MathF.PI / 180f;
                _bridge.SetLocalTransform(PlayCamera, poseValues[..3],
                    [poseValues[3] * degrees, poseValues[4] * degrees, poseValues[5] * degrees], [1, 1, 1]);
            }

            var cameraObstacles = _live.Where(e => e.GetComponent<MeshRendererComponent>() != null &&
                    e.GetComponent<AnimationPlayerComponent>() == null && IsStaticPlayObstacle(e))
                .Select(e => _entities.GetEntityId(e.EntityGuid) is { } id ? _bridge.TryGetRenderMeshEntityId(id) : null)
                .OfType<uint>().ToArray();
            if (!NativeEngineBridge.SetPlayCameraCollision(cameraObstacles))
                throw new InvalidOperationException("Cannot prepare static geometry for the Play follow camera");

            HideEditorHelpersForPlay();

            foreach (var entity in _live)
                if (_entities.GetEntityId(entity.EntityGuid) is { } id)
                    GameplayNative.RegisterName(id, entity.Name);
            GameplayNative.RegisterName(PlayPlayer, "Default Play Player");
            if (PlayHasCharacter)
            {
                var prefabPath = PlayAssetPath(projectRoot, "LightOrb.prefab");
                var prefab = PrefabSerializer.Read(prefabPath) ?? throw new IOException($"无法读取光球 Prefab {prefabPath}");
                _playOrbPrefab = Serializer.InstantiateEntityDocuments(prefab.Entities, reassignGuids: true).Single();
                if (_playOrbPrefab.Children.Count != 0 || _playOrbPrefab.GetTransform() == null ||
                    _playOrbPrefab.GetComponent<LightComponent>()?.LightType != LightType.Point ||
                    _playOrbPrefab.GetComponent<MeshRendererComponent>() == null)
                    throw new InvalidDataException($"光球 Prefab 需要单个带变换、网格和点光源的实体 {prefabPath}");
                var rules = PlayAssetPath(projectRoot, "DefaultPlay.lua");
                if (_bridge.ScriptCreateForEntity(PlayPlayer, rules, null, null) == NativeEngineBridge.InvalidContentId)
                    throw new IOException($"无法载入试玩 Lua 规则 {rules}");
                var mana = PlayMana;
                var cost = GameplayNative.PlayerInteger(PlayPlayer, "castCost");
                var renderer = _playOrbPrefab.GetComponent<MeshRendererComponent>()!;
                // Only the untextured built-in has a known single-part draw layout.
                // This is a warm capacity hint. Lua still decides every cast.
                if (_bridge is NativeEngineBridgeAdapter && OperatingSystem.IsMacOS() &&
                    NativeEngineBridge.GetEngineRHIPlatform() == NativeEngineBridge.RHIPlatformVulkan &&
                    renderer.BuiltinMesh == BuiltinMeshKind.Sphere && renderer.MeshGuid.Value == Guid.Empty &&
                    renderer.MaterialGuids.Count == 0 && cost > 0 && mana >= cost)
                {
                    var geometry = EnsureBuiltinGeometry(renderer.BuiltinMesh);
                    if (geometry != NativeEngineBridge.InvalidContentId)
                    {
                        NativeEngineBridge.PipelineReserveTransientMesh(geometry, (uint)Math.Min(8, mana / cost));
                        _reservedPlayMesh = true;
                    }
                }
            }
            foreach (var entity in _live)
                if (_entities.GetEntityId(entity.EntityGuid) is { } id)
                    AttachPlayScript(entity, id);
            foreach (var entity in _live)
                if (_entities.GetEntityId(entity.EntityGuid) is { } id)
                    GameplayNative.RegisterRules(id, entity);
        }
        catch
        {
            EndPlay();
            throw;
        }
    }

    private static readonly (float Yaw, float Pitch, bool Shoulder)[] PlayCameraAlternatives =
        [(0, 0, false), (0, 0, true), (0, 0.24f, false), (0.36f, 0, false), (-0.36f, 0, false),
         (0.65f, 0.18f, false), (-0.65f, 0.18f, false)];

    internal float UpdatePlayCamera(float aspect, float bodyHeight, float bodyWidth, float viewYaw, float viewPitch)
    {
        if (_fixedPlayCamera) return viewYaw;
        var player = NativeEngineBridge.GetEntityPosition(PlayPlayer);
        var vertical = MathF.Tan((_referenceProjection ? ReferenceFov : PlayCameraFov) * 0.5f);
        // Keep the reticle above the shoulders and show the full stride for
        // both clip.w = depth and the legacy clip.w = depth + 1.
        var clipOffset = _referenceProjection ? 0f : 1f;
        var frameSlope = 0.76f * vertical;
        var distance = MathF.Max(bodyHeight / frameSlope, bodyWidth / (1.6f * vertical * aspect)) - clipOffset;
        // The ECS camera looks down its local -Z. Its +Z points from the
        // target back to the eye, opposite the player's +Z at startup.
        var targetY = player.y + bodyHeight * 1.11f;
        var shoulderY = player.y + bodyHeight - PlayCapsuleRadius;
        var bestTargetY = targetY;
        float bestDistance = 0;
        float bestYaw = viewYaw, bestPitch = viewPitch;
        float[] bestDirection = [-MathF.Sin(bestYaw), 0, -MathF.Cos(bestYaw)];
        float[] target = [player.x, targetY, player.z];
        float[] lower = [player.x, player.y + PlayCapsuleRadius, player.z];
        var lowerDirection = new float[3];
        // Allow aiming within the capsule under a canopy. When the pitch
        // reverses, discard any extra lowering from the previous angle.
        var shoulderPitch = MathF.Min(viewPitch, MathF.Atan2(shoulderY - lower[1], distance));
        var shoulderTarget = shoulderY - MathF.Max(0, distance * MathF.Sin(shoulderPitch));
        foreach (var (side, rise, shoulder) in PlayCameraAlternatives)
        {
            var yaw = viewYaw + side;
            var pitch = shoulder ? shoulderPitch : viewPitch + rise;
            target[1] = shoulder ? shoulderTarget : MathF.Max(shoulderTarget, targetY - _playCameraLowering);
            var horizontal = MathF.Cos(pitch);
            float[] direction = [-horizontal * MathF.Sin(yaw), MathF.Sin(pitch), -horizontal * MathF.Cos(yaw)];
            const float clearance = PlayCapsuleRadius;
            var hit = NativeEngineBridge.PipelineTracePlayCameraCollision(target, direction, distance + clearance);
            var usable = MathF.Max(0.07f, hit - clearance);
            if (usable <= bestDistance) continue;
            // A raised sightline can clear a wall while the body stays hidden.
            // Project the lower ray's hit fraction back onto the camera path.
            var ray = new Vector3(direction) * usable;
            ray.Y += target[1] - lower[1];
            var length = ray.Length();
            (ray / length).CopyTo(lowerDirection);
            var lowerHit = NativeEngineBridge.PipelineTracePlayCameraCollision(lower, lowerDirection, length);
            if (lowerHit < length)
            {
                usable = MathF.Max(0.07f, usable * (lowerHit / length) - clearance);
                if (usable <= bestDistance) continue;
            }
            // Check the unlowered eye so recovery cannot lift through a roof
            // even when both sightlines already clear its edge.
            var drop = targetY + direction[1] * usable - shoulderY;
            if (!shoulder && drop > 0)
            {
                float[] eye = [player.x + direction[0] * usable, shoulderY + drop, player.z + direction[2] * usable];
                if (NativeEngineBridge.PipelineTracePlayCameraCollision(eye, [0, -1, 0], drop) < drop) continue;
            }
            (bestYaw, bestPitch, bestDirection, bestDistance, bestTargetY) = (yaw, pitch, direction, usable, target[1]);
            if (hit >= distance + clearance && lowerHit >= length) break;
        }
        _playCameraLowering = targetY - bestTargetY;
        var eyeY = bestTargetY + bestDirection[1] * bestDistance;
        if (bestDistance < distance)
        {
            // Solve y = frameSlope * (depth + clipOffset) for minimum downward pitch.
            var height = eyeY - player.y;
            var run = bestDistance * MathF.Cos(bestPitch);
            var range = MathF.Sqrt(height * height + run * run);
            var edge = MathF.Atan(frameSlope);
            var pitch = MathF.Atan2(height, run) - edge - MathF.Asin(MathF.Min(1, clipOffset * MathF.Sin(edge) / range));
            bestPitch = MathF.Max(bestPitch, pitch);
        }
        NativeEngineBridge.SetEntityLocalTransform(PlayCamera,
            [player.x + bestDirection[0] * bestDistance, eyeY,
             player.z + bestDirection[2] * bestDistance],
            [-bestPitch, bestYaw + MathF.PI, 0], [1, 1, 1]);
        return bestYaw;
    }

    internal void StepPlayCharacter(float seconds, float worldX, float worldZ, bool jump, bool run = false)
    {
        // Raise at most one sprint stride per simulation step, independent of redraws.
        _playCameraLowering = MathF.Max(0, _playCameraLowering - seconds * PlayRobotAnimation.RunSpeed);
        if (!PlayHasCharacter) return;
        var wasGrounded = PlayGrounded;
        var moving = worldX != 0f || worldZ != 0f;
        if (run && moving && PlayAnimation.HasActions)
            NativeEngineBridge.PhysicsCharacterStepEntityAtSpeed(PlayPlayer, seconds, worldX, worldZ,
                jump ? 1u : 0u, PlayRobotAnimation.RunSpeed);
        else
            NativeEngineBridge.PhysicsCharacterStepEntity(PlayPlayer, seconds, worldX, worldZ, jump ? 1u : 0u);
        NativeEngineBridge.PhysicsCharacterGetEntityState(PlayPlayer, _playCharacterState);
        var clip = PlayAnimation.Step(seconds, wasGrounded, PlayGrounded, PlayHorizontalSpeed, moving);
        if (((uint)clip != PlayAnimationClip || PlayAnimation.GestureStarted) && NativeEngineBridge.SetEntityAnimationClip(
                PlayPlayer, (uint)clip, PlayRobotAnimation.Loops(clip) ? 1u : 0u) != 0)
            PlayAnimationClip = (uint)clip;
        if (PlayHorizontalSpeed < PlayRobotAnimation.MovingThreshold || !moving) return;
        var facing = MathF.Atan2(worldX, worldZ);
        if (facing == _playFacing) return;
        _playFacing = facing;
        NativeEngineBridge.SetEntityTransform(PlayPlayer, null, [0f, facing, 0f], null);
    }

    internal bool QueuePlayLight()
    {
        if (!PlayHasCharacter || _playLightQueued) return false;
        _playLightQueued = true;
        return true;
    }

    internal void StepPlayLights(float seconds)
    {
        for (int i = _playLights.Count - 1; i >= 0; --i)
        {
            var orb = _playLights[i];
            if (orb.Landed)
            {
                if (--orb.StepsRemaining > 0) continue;
                _bridge.DestroyEntity(orb.Entity);
                _playLights.RemoveAt(i);
                continue;
            }
            var travel = orb.Target - orb.Position;
            var distance = travel.Length();
            var step = seconds * PlayLightSpeed;
            orb.Position = distance <= step ? orb.Target : orb.Position + travel * (step / distance);
            NativeEngineBridge.SetEntityTransform(orb.Entity, [orb.Position.X, orb.Position.Y, orb.Position.Z], null, null);
        }
        if (!_playLightQueued) return;
        _playLightQueued = false;
        PlayLightMessage = PlayMana < GameplayNative.PlayerInteger(PlayPlayer, "castCost") ? "蓝量不足" : CastPlayLight();
        if (PlayLightMessage == null)
        {
            PlayAnimation.Request(RobotClip.Cast);
            GameplayNative.ScriptEmitEntityEvent("play.lightCreated", PlayPlayer);
        }
    }

    private string? CastPlayLight()
    {
        var eye = NativeEngineBridge.GetEntityPosition(PlayCamera);
        var back = NativeEngineBridge.GetEntityOrientation(PlayCamera);
        var aim = new Vector3(-back.x, -back.y, -back.z);
        var hit = new float[6];
        if (NativeEngineBridge.PhysicsRaycast([eye.x, eye.y, eye.z], [aim.X, aim.Y, aim.Z], 24f, hit) == 0)
            return "请瞄准可碰撞的建筑表面";

        var player = NativeEngineBridge.GetEntityPosition(PlayPlayer);
        var chest = new Vector3(player.x, player.y + 1.12f, player.z);
        var surface = new Vector3(hit[0], hit[1], hit[2]);
        var flight = surface - chest;
        if (flight.LengthSquared() < 0.25f) return "投放距离过近";
        flight = Vector3.Normalize(flight);
        var start = chest + flight * 0.48f;
        if (NativeEngineBridge.PhysicsRaycast([chest.X, chest.Y, chest.Z], [flight.X, flight.Y, flight.Z],
                Vector3.Distance(chest, surface) + 0.02f, hit) != 0)
            surface = new Vector3(hit[0], hit[1], hit[2]);
        if (Vector3.Dot(surface - start, flight) <= 0.15f) return "投放空间不足";
        var normal = new Vector3(hit[3], hit[4], hit[5]);
        if (Vector3.Dot(normal, flight) > 0f) normal = -normal;

        var light = _playOrbPrefab!.GetComponent<LightComponent>()!;
        return CreatePlayLight(start, surface + normal * 0.28f, new(light.ColorR, light.ColorG, light.ColorB), PlayLightSteps);
    }

    private string? CreatePlayLight(Vector3 start, Vector3 target, Vector3 color, int remaining)
    {
        uint entity = _bridge.CreateEntity(start.X, start.Y, start.Z);
        if (entity == NativeEngineBridge.InvalidEntityId) return "无法创建光球";
        var prefab = _playOrbPrefab!;
        BindSceneMesh(entity, prefab.GetComponent<MeshRendererComponent>()!);
        // The native renderer resolves an emitter by the mesh's full ECS identity.
        // Its proxy inherits the orb transform throughout flight.
        var light = prefab.GetComponent<LightComponent>()!;
        var instance = new LightComponent
        {
            LightType = LightType.Point, ColorR = color.X, ColorG = color.Y, ColorB = color.Z,
            Range = light.Range, Intensity = light.Intensity, CastShadow = light.CastShadow,
            Photometric = light.Photometric, UseEntityMeshAsEmitter = light.UseEntityMeshAsEmitter
        };
        if (_bridge.TryGetRenderMeshEntityId(entity) is not { } mesh ||
            _bridge.AddEntityLight(mesh, instance) == 0)
        {
            _bridge.DestroyEntity(entity);
            return "无法创建光球或点光源";
        }
        _bridge.SetRenderProxyInheritance(entity, true);
        var pose = prefab.GetTransform()!;
        _bridge.SetLocalTransform(entity, [start.X, start.Y, start.Z], [pose.RotationX, pose.RotationY, pose.RotationZ],
            [pose.ScaleX, pose.ScaleY, pose.ScaleZ]);
        _playLights.Add(new PlayLightOrb(entity, start, target, color) { StepsRemaining = remaining });
        return null;
    }

    internal void EndPlay()
    {
        if (!IsPlaying) return;
        IsPlaying = false;
        if (_restorePlayEnvironment is { } env)
        {
            // EndPlay also runs on portal transitions and failed Play startup.
            _restorePlayEnvironment = null;
            bool hasDisplay = !string.IsNullOrWhiteSpace(env.EnvMapPath);
            if (!hasDisplay && string.IsNullOrWhiteSpace(env.DiffuseEnvMapPath))
                NativeEngineBridge.PipelineClearEnvironmentMap();
            else if (!NativeEngineBridge.PipelineSetEnvironmentMaps(env.EnvMapPath, env.DiffuseEnvMapPath))
            {
                NativeEngineBridge.PipelineClearEnvironmentMap();
                Logger.Warning("Failed to restore the authored HDR environment after Play");
                hasDisplay = false;
            }
            NativeEngineBridge.PipelineSetSkyboxEnabled(hasDisplay && env.SkyboxEnabled);
        }
        foreach (var handle in _scriptHandles.Values)
            _bridge.ScriptDestroyForEntity(handle);
        _scriptHandles.Clear();
        GameplayNative.GameplayClear();
        GameplayNative.ScriptEndPlaySession();
        foreach (var orb in _playLights) _bridge.DestroyEntity(orb.Entity);
        _playLights.Clear();
        if (_reservedPlayMesh)
        {
            NativeEngineBridge.PipelineReserveTransientMesh(NativeEngineBridge.InvalidContentId, 0);
            _reservedPlayMesh = false;
        }
        _playLightQueued = false;
        _playOrbPrefab = null;
        PlayLightMessage = null;
        NativeEngineBridge.SetPlayCameraCollision([]);
        if (PlayHasCharacter) NativeEngineBridge.PhysicsCharacterRemoveEntity(PlayPlayer);
        if (_playCollisionBody != 0) NativeEngineBridge.PhysicsBodyRemove(_playCollisionBody);
        _playCollisionBody = 0;
        PlayHasCharacter = false;
        _playCameraLowering = 0;
        _referenceProjection = _fixedPlayCamera = false;
        PlaySpawnWarning = null;
        Array.Clear(_playCharacterState);
        PlayAnimation.Reset(0);
        if (PlayCamera != NativeEngineBridge.InvalidEntityId) _bridge.DestroyEntity(PlayCamera);
        if (PlayPlayer != NativeEngineBridge.InvalidEntityId) _bridge.DestroyEntity(PlayPlayer);
        PlayCamera = PlayPlayer = NativeEngineBridge.InvalidEntityId;
        foreach (var entity in _hiddenPlayHelpers)
            if (_entities.GetEntityId(entity.EntityGuid) is { } id) BindEditorHelperMesh(entity, id);
        _hiddenPlayHelpers.Clear();
        PushTransforms(_live);
        PushEntityIdentities();
        foreach (var entity in _live)
            if (entity.GetComponent<LightComponent>() is { } light && _entities.GetEntityId(entity.EntityGuid) is { } id)
                NativeEngineBridge.SetEntityLightIntensity(id, light.Intensity);
    }

    internal void ApplyPlaySequence(SequenceFrame frame)
    {
        // Write the transient runtime pose (and its registered mesh). Saving the
        // editor document during Play must still serialize the authored transform.
        foreach (var (guid, data) in frame.Transforms)
            if (guid != Guid.Empty && _entities.GetEntityId(new EntityGuid(guid)) is { } id)
                _bridge.SetLocalTransform(id,
                    new[] { data.PositionX, data.PositionY, data.PositionZ },
                    new[] { data.RotationX, data.RotationY, data.RotationZ },
                    new[] { data.ScaleX, data.ScaleY, data.ScaleZ });
        foreach (var sample in frame.Properties)
            if (sample.Component == "light" && sample.Property == "intensity" && sample.EntityGuid != Guid.Empty
                && _entities.GetEntityId(new EntityGuid(sample.EntityGuid)) is { } id)
                NativeEngineBridge.SetEntityLightIntensity(id, sample.Value);
    }

    private void AttachPlayScript(GameEntity entity, uint runtimeId)
    {
        var script = entity.GetComponent<LuaScriptComponent>();
        if (script == null || script.ScriptAssetGuid.Value == Guid.Empty) return;
        var info = AssetRegistry.GetByGuid(script.ScriptAssetGuid.Value);
        if (info == null || string.IsNullOrEmpty(info.FullPath))
        {
            Logger.Warning($"[Script] Lua asset for '{entity.Name}' is unavailable ({script.ScriptAssetGuid}); skipping this script");
            return;
        }

        var keys = script.Parameters.Keys.ToArray();
        var handle = _bridge.ScriptCreateForEntity(runtimeId, info.FullPath, keys, script.Parameters.Values.ToArray());
        if (handle == NativeEngineBridge.InvalidContentId)
        {
            Logger.Warning($"[Script] Could not attach Lua to '{entity.Name}' ({info.FullPath}); see the engine log");
            return;
        }
        _scriptHandles.Add(entity.EntityGuid.Value, handle);
    }

    private uint EnsureMaterial(AssetGuid guid)
    {
        if (guid.Value == Guid.Empty) return 0;
        var existing = _materials.GetRuntimeId(guid);
        if (existing is { } already) return already;
        if (!_bridge.IsLoaded) return 0;
        try
        {
            var runtime = _bridge.CreateMaterial(guid);
            if (runtime != 0) _materials.Register(guid, runtime);
            return runtime;
        }
        catch (NotSupportedException)
        {
            return 0;
        }
    }

    /// <summary>
    /// If <paramref name="materialGuid"/> resolves to a material file with
    /// a sibling <c>.material.graph.json</c> sidecar, load it into a fresh
    /// native graph and remember the handle. Returns the cached handle on
    /// repeat calls; returns 0 when no sidecar is present or the engine
    /// isn't loaded.
    /// </summary>
    private uint EnsureMaterialGraph(AssetGuid materialGuid)
    {
        if (materialGuid.Value == Guid.Empty) return 0;
        if (!_bridge.IsLoaded) return 0;

        if (_materialGraphIds.TryGetValue(materialGuid, out var cached))
            return cached;

        var info = AssetRegistry.GetByGuid(materialGuid.Value);
        if (info is null) return 0;

        var sidecar = Path.ChangeExtension(info.FullPath, ".material.graph.json");
        if (!File.Exists(sidecar)) return 0;

        var graphId = MaterialGraphLoaderHook?.Invoke(sidecar) ?? MaterialGraphNative.LoadFromFile(sidecar);
        if (graphId == 0) return 0;

        _materialGraphIds[materialGuid] = graphId;
        return graphId;
    }

    /// <summary>
    /// Test seam over <see cref="MaterialGraphNative.LoadFromFile"/> so
    /// graph-cache invalidation can be exercised without the engine dylib.
    /// Null in production; only tests assign it.
    /// </summary>
    internal Func<string, uint>? MaterialGraphLoaderHook { get; set; }

    /// <summary>
    /// Drop the cached native graph for an already-referenced material and
    /// re-apply it to every live entity that uses it. Called after the
    /// material editor rewrites the sidecar so open scenes render the new
    /// graph without the app restart a full <see cref="Sync"/> used to
    /// require. Eviction must happen before any reload:
    /// <see cref="EnsureMaterialGraph"/> would otherwise hand back the
    /// pre-save topology still held by the cached native handle.
    /// </summary>
    public void ReloadMaterial(AssetGuid materialGuid)
    {
        if (materialGuid.Value == Guid.Empty) return;
        if (!_bridge.IsLoaded) return;

        if (_materialGraphIds.Remove(materialGuid, out var stale) && stale != 0)
        {
            try { MaterialGraphNative.Destroy(stale); }
            catch { /* engine might be torn down already */ }
        }

        // A saved graph can reference entirely new images under the same GUID.
        if (!IsPlaying && _nativeScene != null && _modelMaterials?.HasOverride(materialGuid) == true)
        {
            Sync(_nativeScene, keepProjectAssets: true);
            return;
        }

        foreach (var entity in _live)
        {
            var renderer = entity.GetComponent<MeshRendererComponent>();
            if (renderer == null || !renderer.MaterialGuids.Contains(materialGuid)) continue;
            RefreshEntityMaterials(entity);
        }
    }

    /// <summary>
    /// 按实体当前的 ParticleFX 组件状态重建其原生发射器（销毁旧的 → 依 AssetPath
    /// 重新编译创建 → 恢复位置/暴露参数）。资产换绑 / 保存热更新共用。
    /// </summary>
    public void ResyncPfxEmitter(GameEntity entity)
    {
        if (!_bridge.IsLoaded) return;
        var pfx = entity.GetComponent<PrimalEditor_Avalonia.Components.ParticleFXComponent>();
        if (pfx == null) return;
        if (_entities.GetEntityId(entity.EntityGuid) is not { } runtimeId) return;

        // 组件禁用/清空资产 → 只销毁旧发射器（无资产可重建）
        if (!pfx.IsEnabled || string.IsNullOrWhiteSpace(pfx.AssetPath))
        {
            if (PfxEmitterByRuntime.Remove(runtimeId, out var stale) && stale != 0)
                _bridge.PfxEmitterRemove(stale);
            PfxRuntimeEmitters.Remove(runtimeId);
            return;
        }

        if (PfxEmitterByRuntime.TryGetValue(runtimeId, out var oldId))
        {
            if (oldId != 0) _bridge.PfxEmitterRemove(oldId);
            PfxEmitterByRuntime.Remove(runtimeId);
            PfxRuntimeEmitters.Remove(runtimeId);
        }

        var newId = _bridge.PfxEmitterCreateFromAsset(pfx.AssetPath);
        if (newId == 0 || newId == uint.MaxValue)
        {
            Logger.Warning($"[ParticleFX] emitter (re)create failed for '{entity.Name}' (asset={pfx.AssetPath})");
            return;
        }
        RegisterPfxRuntimeEmitter(runtimeId, pfx.AssetPath, newId);

        var transform = entity.GetTransform();
        if (transform is not null)
            PushEmitterPosition(entity, runtimeId, newId, transform);
        foreach (var (paramName, paramValue) in pfx.ExposedParams)
            _bridge.PfxSetExposedParam(newId, PfxHash.HashName(paramName), paramValue);

        Logger.Info($"[ParticleFX] emitter hot-reloaded for '{entity.Name}' " +
                    $"(asset={System.IO.Path.GetFileName(pfx.AssetPath)}, id={newId})");
    }

    /// <summary>
    /// .pfx_emitter 资产保存后的热更新：销毁所有使用该资产的活发射器，
    /// 按当前磁盘内容重新编译创建（位置/暴露参数沿用组件当前值）。
    /// 与 <see cref="ReloadMaterial"/> 同思路——PFX 编辑器 Save 后场景里的
    /// 发射器立即生效，无需重载场景或重新同步实体。
    /// </summary>
    public void ReloadPfxEmittersForAsset(string assetPath)
    {
        if (string.IsNullOrWhiteSpace(assetPath) || !_bridge.IsLoaded) return;
        string full;
        try { full = System.IO.Path.GetFullPath(assetPath); }
        catch (Exception ex)
        {
            Logger.Warning($"[ParticleFX] hot-reload: bad asset path '{assetPath}': {ex.Message}");
            return;
        }

        foreach (var entity in _live)
        {
            var pfx = entity.GetComponent<PrimalEditor_Avalonia.Components.ParticleFXComponent>();
            if (pfx == null || !pfx.IsEnabled || string.IsNullOrWhiteSpace(pfx.AssetPath)) continue;

            string entityAssetFull;
            try { entityAssetFull = System.IO.Path.GetFullPath(pfx.AssetPath); }
            catch { continue; }
            if (!string.Equals(entityAssetFull, full, StringComparison.OrdinalIgnoreCase)) continue;

            ResyncPfxEmitter(entity);
        }
    }

    internal void HideEditorHelpersForPlay()
    {
        foreach (var entity in _live)
        {
            if (entity.GetComponent<MeshRendererComponent>() != null ||
                _entities.GetEntityId(entity.EntityGuid) is not { } id || _bridge.TryGetRenderMeshEntityId(id) == null)
                continue;
            _bridge.UnbindEntityMesh(id);
            _hiddenPlayHelpers.Add(entity);
        }
        PushEntityIdentities();
    }

    private bool BindMeshTextures(uint runtimeId, ulong geometry, MeshRendererComponent renderer, out bool bySlot)
    {
        var materials = renderer.MaterialGuids;
        if (materials.Count == 0 && _modelMaterials?.HasSlots(renderer.MeshGuid) == true)
        {
            bySlot = true;
            return _modelMaterials.Bind(runtimeId, geometry, renderer.MeshGuid);
        }
        bySlot = renderer.MeshGuid.Value != Guid.Empty && materials.Count > 1 &&
            ModelSidecar.UseSlots(AssetRegistry.GetByGuid(renderer.MeshGuid.Value)?.FullPath);
        if (!bySlot)
        {
            var ids = materials.Count == 0 ? null : ResolveWorldTextureIds(materials[0]);
            _bridge.SetEntityMeshTextures(runtimeId, geometry, ids ?? Array.Empty<ulong>());
            return true;
        }

        var slots = new List<uint>();
        var textures = new List<ulong>();
        for (var index = 0; index < materials.Count; ++index)
        {
            if (materials[index].Value == Guid.Empty) continue;
            var ids = ResolveWorldTextureIds(materials[index], preserveMissing: true);
            if (ids == null) return false; // Retry the complete assignment when the dependency arrives.
            if (ids.Length == 0) continue;
            slots.Add((uint)index);
            for (var role = 0; role < 3; ++role)
                textures.Add(role < ids.Length ? ids[role] : NativeEngineBridge.InvalidContentId);
        }
        if (slots.Count == 0)
        {
            _bridge.SetEntityMeshTextures(runtimeId, geometry, Array.Empty<ulong>());
            return true;
        }
        if (_bridge.SetEntityMeshMaterialTextures(runtimeId, geometry, slots.ToArray(), textures.ToArray()))
            return true;
        Logger.Warning($"SceneRuntimeSynchronizer: could not bind material slots for entity={runtimeId}");
        return false;
    }

    private ulong[]? ResolveWorldTextureIds(AssetGuid materialGuid, bool preserveMissing = false)
    {
        var material = AssetRegistry.GetByGuid(materialGuid.Value);
        if (material == null) return null;

        var paths = MaterialWorldTextureResolver.Resolve(material.FullPath, preserveMissing);
        var last = -1;
        for (var i = 0; i < paths.Length; i++)
            if (!string.IsNullOrWhiteSpace(paths[i])) last = i;
        if (last < 0) return Array.Empty<ulong>();

        var ids = new ulong[last + 1];
        Array.Fill(ids, NativeEngineBridge.InvalidContentId);
        for (var i = 0; i <= last; i++)
        {
            var path = paths[i];
            if (string.IsNullOrWhiteSpace(path)) continue;
            if (!_worldTextureIds.TryGetValue(path, out var id))
            {
                // 材质图 asset_path 为项目根相对路径；引擎侧
                // PipelineImportCookedTexture 用 ifstream 按进程 cwd 解析——
                // .app 启动的编辑器 cwd 钉在 .app/Contents/MacOS/ 内，相对路径
                // 必打不开（2026-12-09 机器人白模根因）→ 先按项目根解析为
                // 绝对路径再导入。
                var importPath = path;
                if (!System.IO.Path.IsPathRooted(importPath))
                    importPath = AssetRegistry.ResolveAssetPath(
                        new ProjectRelativePath(importPath)) ?? importPath;
                id = _bridge.ImportCookedTexture(importPath);
                if (id != NativeEngineBridge.InvalidContentId)
                {
                    _worldTextureIds[path] = id;
                    Logger.Info($"SceneRuntimeSynchronizer: bound world texture '{path}' (content={id})");
                }
                else
                {
                    Logger.Warning($"SceneRuntimeSynchronizer: failed to import world texture '{path}'");
                    if (preserveMissing) return null;
                }
            }
            ids[i] = id;
        }
        return ids;
    }

    private string? ResolveCookedArtifactPath(AssetInfo info) =>
        // 实现提取至 CookedArtifactResolver（PFX 发射器编辑器选 mesh 资产共用）
        CookedArtifactResolver.ResolveCookedPath(
            info, CookedPlatform, CookedConfiguration, UseSourceAsFallback);

    /// <summary>
    /// Lazily create and cache one native procedural geometry resource per
    /// built-in kind. These resources live at the RHI content system level
    /// (not on disk) and are recreated on every
    /// <see cref="Sync"/> / scene activation.
    /// </summary>
    private ulong EnsureBuiltinGeometry(BuiltinMeshKind kind)
    {
        if (kind == BuiltinMeshKind.None) return 0;
        if (_builtinGeometryIds.TryGetValue(kind, out var existing) &&
            existing != NativeEngineBridge.InvalidContentId)
            return existing;

        var (meshType, parameters) = kind switch
        {
            BuiltinMeshKind.Sphere => (0u, new float[] { 0.5f, 24f, 16f }),
            BuiltinMeshKind.Box => (3u, new float[] { 1f, 1f, 1f }),
            BuiltinMeshKind.Plane => (9u, new float[] { 2f, 2f, 1f, 1f }),
            BuiltinMeshKind.Capsule => (5u, new float[] { 0.5f, 1f, 20f, 8f }),
            _ => (uint.MaxValue, System.Array.Empty<float>()),
        };
        if (meshType == uint.MaxValue) return 0;

        var geometryId = _bridge.ProceduralMeshCreate(meshType, parameters);
        _builtinGeometryIds[kind] = geometryId;
        return geometryId;
    }

    /// <summary>
    /// Light and Camera entities need a dependable native-surface glyph.
    /// The managed overlay sits behind NSView-backed Metal surfaces on macOS,
    /// so a small editor-only mesh is registered in addition to the wire icon.
    /// It is mapped to the source runtime entity by the bridge and therefore
    /// receives every subsequent position/rotation/scale update.
    /// </summary>
    private void BindEditorHelperMesh(GameEntity entity, uint runtimeId)
    {
        // Do not replace a real renderer attached to a multi-component entity.
        if (entity.GetComponent<MeshRendererComponent>() != null) return;

        EditorHelperKind? kind = entity.GetComponent<CameraComponent>() != null
            ? EditorHelperKind.Camera
            : entity.GetComponent<LightComponent>() != null || entity.GetComponent<EnvironmentComponent>() != null
                ? EditorHelperKind.Light
                : null;
        if (!kind.HasValue) return;

        if (!_editorHelperGeometryIds.TryGetValue(kind.Value, out var geometryId) ||
            geometryId == NativeEngineBridge.InvalidContentId)
        {
            // Light: compact sphere glyph. Camera: a rectangular camera body.
            var (meshType, parameters) = kind.Value switch
            {
                EditorHelperKind.Light => (0u, new float[] { 0.36f, 16f, 12f }),
                EditorHelperKind.Camera => (3u, new float[] { 0.62f, 0.42f, 0.78f }),
                _ => (uint.MaxValue, System.Array.Empty<float>()),
            };
            if (meshType == uint.MaxValue) return;
            geometryId = _bridge.ProceduralMeshCreate(meshType, parameters);
            _editorHelperGeometryIds[kind.Value] = geometryId;
        }

        if (geometryId == NativeEngineBridge.InvalidContentId) return;
        var materials = _defaultMaterialId != 0
            ? new uint[] { (uint)_defaultMaterialId }
            : System.Array.Empty<uint>();
        _bridge.SetEntityMesh(runtimeId, geometryId, materials, (uint)materials.Length);
    }

    /// <summary>
    /// Rebind the selected mesh's persisted material slots without rebuilding
    /// the scene. The production bridge replaces the pipeline render entity,
    /// so its transform and material graph are restored immediately.
    /// </summary>
    public void RefreshEntityMaterials(GameEntity entity)
    {
        ArgumentNullException.ThrowIfNull(entity);
        if (!_bridge.IsLoaded) return;
        if (_entities.GetEntityId(entity.EntityGuid) is not { } runtimeId) return;
        var renderer = entity.GetComponent<MeshRendererComponent>();
        if (renderer == null || ReplanIfNeeded(renderer)) return;

        ulong geometryId;
        if (_assets.GetContentId(renderer.MeshGuid) is { } imported
            && imported != NativeEngineBridge.InvalidContentId)
        {
            geometryId = imported;
        }
        else if (renderer.MeshGuid.Value == Guid.Empty
                 && renderer.BuiltinMesh != BuiltinMeshKind.None)
        {
            geometryId = EnsureBuiltinGeometry(renderer.BuiltinMesh);
        }
        else
        {
            return;
        }
        if (geometryId == NativeEngineBridge.InvalidContentId) return;

        if (!BindMeshTextures(runtimeId, geometryId, renderer, out var bySlot)) return;

        var transform = entity.GetTransform();
        if (transform != null)
        {
            PushAuthoredTransform(entity, runtimeId, transform);
        }

        // All slots lost their graphs (e.g. the inspector swapped to a
        // material without a sidecar) — drop a previously compiled variant so
        // the entity falls back to the fixed material path immediately.
        if (!bySlot && !ApplyEntityMaterialGraphs(runtimeId, renderer))
        {
            try { _bridge.ClearEntityMaterialGraph(runtimeId); }
            catch (NotSupportedException) { /* older bridge without graph support */ }
        }

        // 网格/材质重绑会更换管线 mesh 实体 id（SetEntityMeshTextures 内
        // unregister+register）——重推快照防 bake 键失配。
        PushEntityIdentities();
    }

    // Switching from an override to model slots (or adding a new image)
    // may change the array sizes. Never keep using pre-resync entity IDs.
    private bool ReplanIfNeeded(MeshRendererComponent mesh)
    {
        if (IsPlaying || _nativeScene == null ||
            !ModelSidecar.UseSlots(AssetRegistry.GetByGuid(mesh.MeshGuid.Value)?.FullPath))
            return false;
        if (mesh.MaterialGuids.Count != 0)
        {
            if (_modelMaterials == null
                ? !EditorModelMaterials.NeedsManualReservation(_nativeScene)
                : mesh.MaterialGuids.All(g => g.Value == Guid.Empty || _modelMaterials.HasOverride(g)))
                return false;
        }
        else if (mesh.MeshGuid.Value == Guid.Empty || _modelMaterials?.HasModel(mesh.MeshGuid) == true ||
                 AssetRegistry.GetByGuid(mesh.MeshGuid.Value)?.FullPath.EndsWith(".model.json", StringComparison.OrdinalIgnoreCase) != true)
            return false;
        Sync(_nativeScene, keepProjectAssets: true);
        return true;
    }

    /// <summary>Import and rebind geometry after the Inspector replaces a Mesh asset.</summary>
    public void RefreshEntityMesh(GameEntity entity)
    {
        ArgumentNullException.ThrowIfNull(entity);
        if (!_bridge.IsLoaded) return;
        if (_entities.GetEntityId(entity.EntityGuid) is not { } runtimeId) return;
        var renderer = entity.GetComponent<MeshRendererComponent>();
        if (renderer == null || ReplanIfNeeded(renderer)) return;

        if (renderer.MeshGuid.Value == Guid.Empty && renderer.BuiltinMesh == BuiltinMeshKind.None)
        {
            _bridge.UnbindEntityMesh(runtimeId);
            // 网格解除后该实体退出稳定键快照：重推。
            PushEntityIdentities();
            return;
        }

        if (renderer.MeshGuid.Value != Guid.Empty && _assets.GetContentId(renderer.MeshGuid) is null)
        {
            var info = AssetRegistry.GetByGuid(renderer.MeshGuid.Value);
            var path = info == null ? null : ResolveCookedArtifactPath(info);
            if (string.IsNullOrWhiteSpace(path))
            {
                Logger.Warning($"SceneRuntimeSynchronizer: cannot resolve replacement mesh {renderer.MeshGuid}");
                return;
            }
            var contentId = _bridge.ImportMesh(path);
            if (contentId == NativeEngineBridge.InvalidContentId) return;
            _assets.Register(renderer.MeshGuid, contentId);
        }

        RefreshEntityMaterials(entity);
    }

    /// <summary>
    /// <summary>
    /// 把组件里的预设名（可能为空或历史小写 "fire"）对齐到引擎预设管理器
    /// 里的规范名。内置名首字母大写（Engine/Particles/ParticlePreset.cpp
    /// default_presets），get_preset 是精确匹配。
    /// </summary>
    private string ResolvePresetName(string? name)
    {
        if (string.IsNullOrWhiteSpace(name)) name = "Fire";
        return _bridge.ParticlePresetList()?.Split('\n', StringSplitOptions.RemoveEmptyEntries)
                   .FirstOrDefault(p => string.Equals(p, name, StringComparison.OrdinalIgnoreCase))
               ?? name;
    }

    // ---- PFX 运行时发射器登记（编辑器热预览 / 实体位置同步用） ----------------
    // 按实体 runtime id 登记（同一资产可挂多个实体，各自独立发射器）；
    // 资产路径一并保存，供编辑器按资产查找"任意活发射器"做热预览。
    private static readonly System.Collections.Generic.Dictionary<uint, (string AssetPath, uint EmitterId)>
        PfxRuntimeEmitters = new();

    // runtimeId → emitterId 快速别名（PushTransforms 位置回填用）
    private static readonly System.Collections.Generic.Dictionary<uint, uint> PfxEmitterByRuntime = new();

    private void RegisterPfxRuntimeEmitter(uint runtimeId, string assetPath, uint emitterId)
    {
        if (runtimeId == 0 || emitterId == 0 || string.IsNullOrEmpty(assetPath)) return;
        PfxRuntimeEmitters[runtimeId] = (System.IO.Path.GetFullPath(assetPath), emitterId);
        PfxEmitterByRuntime[runtimeId] = emitterId;
    }

    /// <summary>某实体的 PFX 发射器 id（0 = 无）。</summary>
    public uint TryGetPfxEmitterIdForEntity(uint runtimeId) =>
        runtimeId != 0 && PfxRuntimeEmitters.TryGetValue(runtimeId, out var e) ? e.EmitterId : 0u;

    /// <summary>使用某 .pfx_emitter 资产的任意活发射器 id（0 = 无；多实体取首个）。</summary>
    public static uint TryGetPfxRuntimeEmitterId(string assetPath)
    {
        if (string.IsNullOrEmpty(assetPath)) return 0;
        try
        {
            var full = System.IO.Path.GetFullPath(assetPath);
            foreach (var (_, (path, emitterId)) in PfxRuntimeEmitters)
                if (string.Equals(path, full, StringComparison.OrdinalIgnoreCase) && emitterId != 0)
                    return emitterId;
            return 0u;
        }
        catch { return 0; }
    }

    /// <summary>
    /// Push a single entity (created via the toolbar / drag-drop) without
    /// re-syncing the rest of the scene. Cheap enough for the "add one
    /// entity" interactive flow; full Sync() is still used on scene
    /// activation.
    /// </summary>
    public void SyncEntity(GameEntity entity)
    {
        ArgumentNullException.ThrowIfNull(entity);
        if (!_bridge.IsLoaded) return;
        if (entity.EntityGuid.Value == Guid.Empty) return;
        if (_entities.GetEntityId(entity.EntityGuid) is not null) return;
        if (entity.GetComponent<MeshRendererComponent>() is { } mesh && ReplanIfNeeded(mesh)) return;

        if (_defaultMaterialId == 0)
        {
            _defaultMaterialId = _bridge.CreateDefaultMaterial();
        }

        var position = entity.GetTransform();
        var entityId = _bridge.CreateEntity(
            position?.PositionX ?? 0f,
            position?.PositionY ?? 0f,
            position?.PositionZ ?? 0f);
        if (entityId == NativeEngineBridge.InvalidEntityId) return;
        _entities.Register(entity.EntityGuid, entityId);
        if (!_live.Contains(entity)) _live.Add(entity);
        PushAuthoredTransform(entity, entityId, position ?? IdentityTransform);

        var meshRenderer = entity.GetComponent<MeshRendererComponent>();
        if (meshRenderer != null
            && meshRenderer.MeshGuid.Value != Guid.Empty
            && _assets.GetContentId(meshRenderer.MeshGuid) is null)
        {
            var info = AssetRegistry.GetByGuid(meshRenderer.MeshGuid.Value);
            if (info != null)
            {
                var cookedPath = ResolveCookedArtifactPath(info);
                if (!string.IsNullOrEmpty(cookedPath))
                {
                    var contentId = _bridge.ImportMesh(cookedPath!);
					if (contentId != NativeEngineBridge.InvalidContentId)
						_assets.Register(meshRenderer.MeshGuid, contentId);
                }
            }
        }

        if (_entities.GetEntityId(entity.EntityGuid) is { } runtimeId)
        {
            RefreshEntityMaterials(entity);
            SyncAnimation(entity, runtimeId);

            foreach (var light in entity.Components.OfType<LightComponent>())
            {
                _bridge.AddEntityLight(runtimeId, light);
            }

            foreach (var camera in entity.Components.OfType<CameraComponent>())
            {
                _bridge.AddEntityCamera(runtimeId,
                    (uint)camera.Projection,
                    camera.FieldOfViewDegrees / 180f,
                    aspectRatio: 1.0f,
                    nearZ: camera.NearPlane,
                    farZ: camera.FarPlane,
                    upVector: new[] { 0f, 1f, 0f });
            }

            // 物理组件（M2-D）：collider 先于 rigidbody
            foreach (var collider in entity.Components.OfType<ColliderComponent>())
            {
                _bridge.AddEntityCollider(runtimeId,
                    (uint)collider.Shape,
                    new[] { collider.HalfX, collider.HalfY, collider.HalfZ },
                    new[] { 0f, 0f, 0f },
                    collider.IsTrigger,
                    (uint)collider.Layer);
            }

            foreach (var rigidBody in entity.Components.OfType<RigidBodyComponent>())
            {
                _bridge.AddEntityRigidBody(runtimeId,
                    (uint)rigidBody.Mode,
                    rigidBody.Mass,
                    rigidBody.Restitution,
                    rigidBody.Friction,
                    new[] { rigidBody.VelocityX, rigidBody.VelocityY, rigidBody.VelocityZ });
            }

            TryMaterializeSoftBody(entity);

            BindEditorHelperMesh(entity, runtimeId);

            PushAuthoredTransform(entity, runtimeId, position ?? IdentityTransform);
        }

        // 新实体注册后全量重推（幂等；BindEditorHelperMesh 同样会产生管线
        // mesh，故在方法尾而非 RefreshEntityMaterials 一处收口）。
        PushEntityIdentities();
    }

    /// <summary>
    /// Materialize every live SoftBody after physics world init (sim.play).
    /// Idempotent for matching ConfigVersion; rematerializes when document config is stale.
    /// Returns number of soft instances created in this call (new or rematerialized).
    /// </summary>
    public int MaterializeSoftBodies()
    {
        var (_, created, _) = RematerializeStaleSoftBodies();
        return created;
    }

    /// <summary>
    /// Rematerialize SoftBodies whose document <see cref="SoftBodyComponent.ConfigVersion"/>
    /// differs from the last applied version. Returns removed/created instance counts
    /// (A02: 同 GUID 刷新后实例数量仍为 1 per entity).
    /// </summary>
    public (int removed, int created, int instanceCount) RematerializeStaleSoftBodies()
    {
        if (!CanMaterializeSoftBodies()) return (0, 0, SoftInstanceCount);
        var removed = 0;
        var created = 0;
        foreach (var entity in _live)
        {
            var soft = entity.GetComponent<SoftBodyComponent>();
            if (soft is null || !soft.IsEnabled) continue;
            var guid = entity.EntityGuid.Value;
            var has = _softHandles.ContainsKey(guid);
            var stale = !has
                || !_softConfigVersions.TryGetValue(guid, out var applied)
                || applied != soft.ConfigVersion;
            if (!stale) continue;
            if (has)
            {
                RemoveSoftBody(guid);
                ++removed;
            }
            if (TryMaterializeSoftBody(entity)) ++created;
        }
        return (removed, created, SoftInstanceCount);
    }

    public int SoftInstanceCount => _softHandles.Count;

    public bool TryGetSoftConfigVersion(Guid entityGuid, out uint configVersion) =>
        _softConfigVersions.TryGetValue(entityGuid, out configVersion);

    public bool TryGetSoftHandle(Guid entityGuid, out ulong softId) =>
        _softHandles.TryGetValue(entityGuid, out softId);

    public void DematerializeSoftBody(Guid entityGuid) => RemoveSoftBody(entityGuid);

    private bool CanMaterializeSoftBodies() =>
        SoftBodyNative.HasMaterializeHook
        || (_bridge.IsLoaded && NativeEngineBridge.PhysicsIsInitialized());

    private bool TryMaterializeSoftBody(GameEntity entity)
    {
        var soft = entity.GetComponent<SoftBodyComponent>();
        if (soft is null || !soft.IsEnabled) return false;
        if (!SoftBodyNative.HasMaterializeHook && !NativeEngineBridge.PhysicsIsInitialized()) return false;
        if (_softHandles.ContainsKey(entity.EntityGuid.Value)) return false;

        var runtimeId = _entities.GetEntityId(entity.EntityGuid) ?? 0u;
        var t = entity.GetTransform() ?? IdentityTransform;
        if (!SoftBodyNative.TryMaterializeFromComponent(
                soft, t.PositionX, t.PositionY, t.PositionZ,
                out var softId, out var assetId, runtimeId))
        {
            Logger.Warning($"[SoftBody] materialize failed for '{entity.Name}' (preset={soft.Preset})");
            return false;
        }

        var guid = entity.EntityGuid.Value;
        _softHandles[guid] = softId;
        _softAssets[guid] = assetId;
        _softConfigVersions[guid] = soft.ConfigVersion;
        Logger.Info($"[SoftBody] soft {softId} created for '{entity.Name}' (preset={soft.Preset}" +
                    (runtimeId != 0 ? $", entity={runtimeId}" : "") +
                    $", config={soft.ConfigVersion})");
        return true;
    }

    private void RemoveSoftBody(Guid entityGuid)
    {
        // Prefer entity SoftBody remove (destroys soft via ECS); free TryRemove only
        // when no native SoftBody component was bound.
        var removedViaEntity = false;
        try
        {
            var eg = new EntityGuid(entityGuid);
            if (_entities.GetEntityId(eg) is { } runtimeId)
                removedViaEntity = SoftBodyNative.TryRemoveEntitySoftBody(runtimeId);
        }
        catch (ArgumentException) { /* empty guid */ }

        if (_softHandles.Remove(entityGuid, out var softId) && !removedViaEntity)
            SoftBodyNative.TryRemove(softId);
        if (_softAssets.Remove(entityGuid, out var assetId))
            SoftBodyNative.TryReleaseAsset(assetId);
        _softConfigVersions.Remove(entityGuid);
    }

    private void ClearAllSoftBodies()
    {
        foreach (var guid in _softHandles.Keys.ToList())
            RemoveSoftBody(guid);
        _softHandles.Clear();
        _softAssets.Clear();
        _softConfigVersions.Clear();
    }

    private void SyncAnimation(GameEntity entity, uint runtimeId)
    {
        if (entity.GetComponent<AnimationPlayerComponent>() is not { IsEnabled: true } player) return;
        var skeletonPath = ResolvePath(player.SkeletonPath);
        var clipPath = ResolvePath(player.ClipPath);
        if (skeletonPath == null || clipPath == null ||
            !_bridge.AddEntityAnimation(runtimeId, player, skeletonPath, clipPath))
            Logger.Warning($"SceneRuntimeSynchronizer: animation unavailable on '{entity.Name}' ({player.SkeletonPath}, {player.ClipPath})");

        static string? ResolvePath(string path)
        {
            if (string.IsNullOrWhiteSpace(path)) return null;
            if (Path.IsPathFullyQualified(path)) return path;
            return AssetRegistry.ProjectRoot is { } root ? Path.GetFullPath(path, root) : null;
        }
    }

    /// <summary>
    /// Register a content id against an AssetGuid without re-importing.
    /// Used by the drag-drop / "Add Prop" flows which already drove
    /// the async ImportMesh themselves and want to avoid paying the
    /// import cost twice when <see cref="SyncEntity"/> runs.
    /// </summary>
    public void RegisterPreImportedMesh(AssetGuid guid, ulong contentId)
    {
		if (guid.Value == Guid.Empty) return;
        if (contentId == NativeEngineBridge.InvalidContentId) return;
        _assets.Register(guid, contentId);
    }
}
