using System;
using System.Collections.Generic;
using System.Threading;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.GameProject.Identifiers;
using PrimalEditor_Avalonia.Native;
using PrimalEditor_Avalonia.Native.MaterialGraph;

namespace PrimalEditor_Avalonia.Native;

/// <summary>
/// In-process bridge that lets the editor synchronise source scene data
/// with the engine without leaking NativeEngineBridge P/Invoke calls into
/// tests. The default implementation forwards to the static bridge; tests
/// can substitute their own implementation.
/// </summary>
public interface INativeEngineBridgeLike
{
    bool IsLoaded { get; }
    uint CreateEntity(float x, float y, float z);
    void DestroyEntity(uint entityId);
    void SetEntityTransform(uint entityId, float[] position, float[] rotation, float[] scale);
    (float x, float y, float z) GetWorldPosition(uint id) => NativeEngineBridge.GetEntityPosition(id);
    void SetRenderProxyInheritance(uint id, bool enabled) { }
    bool SetTransformParent(uint child, uint parent) => parent == NativeEngineBridge.InvalidEntityId;
    void SetLocalTransform(uint id, float[] position, float[] rotation, float[] scale) =>
        SetEntityTransform(id, position, rotation, scale);
    uint AddEntityLight(uint entityId, Components.LightComponent light);
    bool ParticleEnsureSystems();
    uint ParticleEmitterConfigSize();
    uint EmitterCreateForEntity(uint entityId, byte[] config);
    bool EmitterRemoveFromEntity(uint entityId);
    bool EmitterSetSpawnRate(uint entityId, float rate);
    string? ParticlePresetList();
    bool ParticlePresetApplyToConfig(string name, byte[] config);

    /// <summary>
    /// Push the full light state for live Inspector edits (no scene resync).
    /// Default no-op preserves compatibility with test bridges.
    /// </summary>
    void SetEntityLight(uint entityId, uint lightType, float intensity, float[] colorRgb, float range, float umbraRad, float penumbraRad, bool isEnabled) { }

    // ---- PFX（可编程粒子框架）；默认实现保持测试替身兼容 ----

    bool PfxSystemEnsure() => false;
    uint PfxEmitterCreateFromAsset(string path) => 0u;
    uint PfxBindEmitterEntity(uint emitterId, uint entityId) => 0;
    uint PfxSetEmitterPosition(uint emitterId, float x, float y, float z) => 0u;
    uint PfxSetEditorPreview(uint emitterId, bool preview) => 0u;
    uint PfxEmitterRemove(uint emitterId) => 0u;
    uint PfxEmitterReloadFromMemory(uint emitterId, byte[] text) => 0u;
    uint PfxSetExposedParam(uint emitterId, uint nameHash, float value) => 0u;
    uint PfxGetEmitterStats(uint emitterId, out uint active, out uint capacity) { active = 0; capacity = 0; return 0u; }

    uint AddEntityCamera(uint entityId, uint projectionType, float fieldOfView, float aspectRatio, float nearZ, float farZ, float[] upVector);
    bool AddEntityAnimation(uint entityId, Components.AnimationPlayerComponent player, string skeletonPath, string clipPath) => false;
    uint AnimationClipCount(uint entityId) => 0;

    // === 物理组件（M2-D） ===
    uint AddEntityCollider(uint entityId, uint shape, float[] halfExtents, float[] offset, bool isTrigger, uint layer);
    uint RemoveEntityCollider(uint entityId);
    uint AddEntityRigidBody(uint entityId, uint mode, float mass, float restitution, float friction, float[] velocity);
    uint RemoveEntityRigidBody(uint entityId);
    bool EntityHasCollider(uint entityId);
    bool EntityHasRigidBody(uint entityId);

    /// <summary>
    /// Synchronously resolve a mesh import. Returns the native geometry
	/// content id on success or <see cref="NativeEngineBridge.InvalidContentId"/>
	/// on failure / timeout. Content id zero is valid. Implementations
    /// may poll the engine's async import pipeline until the request
    /// completes.
    /// </summary>
    ulong ImportMesh(string cookedPath);

    /// <summary>Load an engine-cooked .texture/TEXR artifact.</summary>
    ulong ImportCookedTexture(string cookedPath) => NativeEngineBridge.InvalidContentId;

    /// <summary>Upload one uncompressed, single-mip RGBA8 model texture on the active pipeline device.</summary>
    ulong ImportEditorRgba8(NativeEngineBridge.CookedTexturePayload payload, bool srgb) =>
        NativeEngineBridge.InvalidContentId;

    /// <summary>Reserve distinct images per role after draining the old world and removing its proxies.</summary>
    bool BeginWorldMaterials(uint albedo, uint normal, uint orm) => false;

    /// <summary>Release an imported texture once all consumers have retired. Content id zero is valid.</summary>
    bool ReleaseCookedTexture(ulong id) => false;

    /// <summary>
    /// Allocate a runtime material handle for the given shader Guid.
    /// Returns 0 when the engine cannot satisfy the request (e.g. shader
    /// is not registered yet, or the asset system is uninitialised).
    /// </summary>
    uint CreateMaterial(AssetGuid shaderGuid);

    /// <summary>
    /// Attach a cooked mesh geometry plus its per-submesh materials to
    /// an already-created entity. The geometry content id comes from
    /// <see cref="ImportMesh"/>; each material id comes from
    /// <see cref="CreateMaterial"/>.
    /// </summary>
    void SetEntityMesh(uint entityId, ulong geometryContentId, uint[] materialRuntimeIds, uint materialCount);

    /// <summary>
    /// Bind real texture content ids in Albedo/Normal/ORM order. The default
    /// implementation preserves compatibility with test bridges.
    /// </summary>
    void SetEntityMeshTextures(uint entityId, ulong geometryContentId, ulong[] textureContentIds)
    {
        var narrowed = new uint[textureContentIds.Length];
        for (var i = 0; i < textureContentIds.Length; i++) narrowed[i] = (uint)textureContentIds[i];
        SetEntityMesh(entityId, geometryContentId, narrowed, (uint)narrowed.Length);
    }

    /// <summary>Bind one albedo/normal/ORM triple per explicit cooked material index.</summary>
    bool SetEntityMeshMaterialTextures(uint entityId, ulong geometryContentId, uint[] slots, ulong[] textureIds) => false;

    /// <summary>Remove only the render-pipeline mesh bound to an editor entity.</summary>
    void UnbindEntityMesh(uint entityId) { }

    /// <summary>
    /// Allocate the engine's built-in default white PBR material. Used
    /// as a fallback when the user hasn't picked a shader — the editor
    /// has no Material system yet, so every unbound mesh renders with
    /// this. Returns 0 / invalid id when the engine cannot satisfy.
    /// </summary>
    ulong CreateDefaultMaterial();

    /// <summary>
    /// Apply the evaluated outputs of a material graph to the material
    /// already attached to <paramref name="entityId"/>. The graph is
    /// evaluated server-side; the resulting technique, scalars, base
    /// colour and texture bindings are pushed through the
    /// <c>SetMaterial*</c> setters exposed by the engine's
    /// <c>MaterialAPI</c>. No-op when the engine isn't loaded, when the
    /// graph id is invalid, or when evaluation fails.
    /// </summary>
    void ApplyMaterialGraph(uint entityId, uint graphId);

    /// <summary>
    /// Compile <paramref name="expandedGraphJson"/> (editor serialization with
    /// absolute texture paths) into a GBuffer fragment shader and attach it to
    /// the entity's world rendering. Returns false when compilation fails or
    /// the backend does not support graph materials; callers keep rendering
    /// through the fixed three-slot path in that case.
    /// Default implementation preserves compatibility with test bridges.
    /// </summary>
    bool SetEntityMaterialGraph(uint entityId, string expandedGraphJson) => false;

    /// <summary>Detach any previously registered compiled graph material.</summary>
    void ClearEntityMaterialGraph(uint entityId) { }

    /// <summary>
    /// Procedurally cook a primitive mesh (sphere, cube, capsule, …)
    /// and return its RHI content id. The id is valid until
    /// <see cref="ProceduralMeshDestroy"/> is called. Used by the
    /// editor to ship placeholder geometry for entities the user
    /// has created but hasn't assigned a real mesh yet.
    /// </summary>
    ulong ProceduralMeshCreate(uint meshType, float[] parameters);

    void ProceduralMeshDestroy(ulong contentId);

    /// <summary>
    /// scripting S1：给引擎实体挂 Lua 脚本实例（EngineDLL ScriptAPI）。
    /// 返回脚本 handle；失败返回 <see cref="NativeEngineBridge.InvalidContentId"/>
    /// （坏脚本/缺文件由引擎 stderr 定位，宿主继续）。默认实现保持测试桥兼容。
    /// </summary>
    ulong ScriptCreateForEntity(uint entityId, string luaPath, string[]? paramKeys, string[]? paramValues)
        => NativeEngineBridge.InvalidContentId;

    /// <summary>scripting S1：销毁脚本实例（幂等；invalid 容忍）。</summary>
    void ScriptDestroyForEntity(ulong scriptHandle) { }

    // ---- 实体稳定键注册表（2026-11-05 lightmap 稳定键计划）；默认实现保持测试桥兼容 ----

    /// <summary>
    /// 解析实体在渲染管线侧的 mesh 实体 id（PipelineRegisterMeshEntity 返回
    /// 值——lightmap bake 的 per-instance 键 e&lt;id&gt; 用的就是它，而非 source
    /// ECS id）。返回 null = 该实体没有已注册的管线 mesh（非 mesh 实体，
    /// 稳定键快照跳过）。默认 null。
    /// </summary>
    uint? TryGetRenderMeshEntityId(uint entityId) => null;

    /// <summary>
    /// 推送实体稳定键注册表全量快照（runtime native entity id → "e"+guid N
    /// 格式稳定键）。引擎侧按 native id upsert，全量推送天然幂等。返回
    /// false = 引擎拒绝（推送方记日志，不中断同步）。默认 true（no-op）。
    /// </summary>
    bool SetEntityIdentities(NativeEngineBridge.EntityIdentityC[] identities) => true;

    /// <summary>清空引擎侧稳定键注册表（场景关闭/重同步前）。默认 no-op。</summary>
    void ClearEntityIdentities() { }

    ulong PublishEditorWorld(uint[] entities) => 0;
    void ReleaseEditorWorld(ulong generation) { }
    void ClearPlayShapeCache() { }
}

public sealed class NativeEngineBridgeAdapter : INativeEngineBridgeLike
{
    private readonly Dictionary<uint, ulong> _pipelineMeshEntities = new();
    private readonly Dictionary<uint, (ulong Skeleton, ulong Clips, uint Count)> _animationAssets = new();
    public uint AnimationClipCount(uint entityId) => _animationAssets.GetValueOrDefault(entityId).Count;
    private readonly HashSet<uint> _hierarchyMeshOwners = new();
    /// <summary>How long ImportMesh waits for an async cook to land before
    /// giving up and returning 0. Editor scenes tolerate a few seconds
    /// here; gameplay pre-warm runs should pre-import.</summary>
    public TimeSpan ImportMeshTimeout { get; set; } = TimeSpan.FromSeconds(8);

    /// <summary>How often we poll the engine during ImportMesh.</summary>
    public TimeSpan ImportMeshPollInterval { get; set; } = TimeSpan.FromMilliseconds(50);

    public bool IsLoaded => NativeEngineBridge.IsLoaded;

    public uint CreateEntity(float x, float y, float z) => NativeEngineBridge.CreateEntity(x, y, z);

    public void DestroyEntity(uint entityId)
    {
        if (_pipelineMeshEntities.Remove(entityId, out var meshEntityId))
            NativeEngineBridge.PipelineUnregisterMeshEntity(meshEntityId);
        _hierarchyMeshOwners.Remove(entityId);
        NativeEngineBridge.RemoveGameEntity(entityId);
        if (_animationAssets.Remove(entityId, out var animation))
        {
            NativeEngineBridge.DestroyAnimationResource(animation.Skeleton, 1);
            NativeEngineBridge.DestroyAnimationResource(animation.Clips, 0);
        }
    }

    public void SetEntityTransform(uint entityId, float[] position, float[] rotation, float[] scale)
    {
        NativeEngineBridge.SetEntityTransform(entityId, position, rotation, scale);
        if (!_hierarchyMeshOwners.Contains(entityId) && _pipelineMeshEntities.TryGetValue(entityId, out var mesh))
            NativeEngineBridge.SetEntityTransform((uint)mesh,position,rotation,scale);
    }

    public bool SetTransformParent(uint child, uint parent) => NativeEngineBridge.SetEntityTransformParent(child,parent);
    public void SetLocalTransform(uint id, float[] position, float[] rotation, float[] scale)
    {
        NativeEngineBridge.SetEntityLocalTransform(id,position,rotation,scale);
        if (!_hierarchyMeshOwners.Contains(id) && _pipelineMeshEntities.TryGetValue(id, out var mesh))
            NativeEngineBridge.SetEntityTransform((uint)mesh,position,rotation,scale);
    }

    public void SetRenderProxyInheritance(uint id, bool enabled)
    {
        bool changed = enabled ? _hierarchyMeshOwners.Add(id) : _hierarchyMeshOwners.Remove(id);
        if (!changed || !_pipelineMeshEntities.TryGetValue(id, out var mesh)) return;
        if (enabled) AttachRenderProxy(id, mesh);
        else NativeEngineBridge.SetEntityTransformParent((uint)mesh, NativeEngineBridge.InvalidEntityId);
    }

    private static void AttachRenderProxy(uint source, ulong mesh)
    {
        NativeEngineBridge.SetEntityLocalTransform((uint)mesh,new float[3],new float[3],new[] {1f,1f,1f});
        NativeEngineBridge.SetEntityTransformParent((uint)mesh, source);
    }

    public uint AddEntityLight(uint entityId, Components.LightComponent light) =>
        NativeEngineBridge.AddEntityLightV2(entityId, light);

    public ulong ScriptCreateForEntity(uint entityId, string luaPath, string[]? paramKeys, string[]? paramValues) =>
        NativeEngineBridge.ScriptCreateForEntity(entityId, luaPath, paramKeys, paramValues);

    public void ScriptDestroyForEntity(ulong scriptHandle) =>
        NativeEngineBridge.ScriptDestroyForEntity(scriptHandle);

    public bool ParticleEnsureSystems() => NativeEngineBridge.ParticleEnsureSystems();
    public uint ParticleEmitterConfigSize() => NativeEngineBridge.ParticleEmitterConfigSize();
    public uint EmitterCreateForEntity(uint entityId, byte[] config) => NativeEngineBridge.EmitterCreateForEntity(entityId, config);
    public bool EmitterRemoveFromEntity(uint entityId) => NativeEngineBridge.EmitterRemoveFromEntity(entityId);
    public bool EmitterSetSpawnRate(uint entityId, float rate) => NativeEngineBridge.EmitterSetSpawnRate(entityId, rate);
    public string? ParticlePresetList() => NativeEngineBridge.ParticlePresetList();
    public bool ParticlePresetApplyToConfig(string name, byte[] config) => NativeEngineBridge.ParticlePresetApplyToConfig(name, config);

    public bool PfxSystemEnsure() => NativeEngineBridge.PfxSystemEnsure();
    public uint PfxEmitterCreateFromAsset(string path) => NativeEngineBridge.PfxEmitterCreateFromAsset(path);
    public uint PfxBindEmitterEntity(uint emitterId, uint entityId) => NativeEngineBridge.PfxBindEmitterEntity(emitterId, entityId);
    public uint PfxSetEmitterPosition(uint emitterId, float x, float y, float z) => NativeEngineBridge.PfxSetEmitterPosition(emitterId, x, y, z);
    public uint PfxSetEditorPreview(uint emitterId, bool preview) => NativeEngineBridge.PfxSetEditorPreview(emitterId, preview);
    public uint PfxEmitterRemove(uint emitterId) => NativeEngineBridge.PfxEmitterRemove(emitterId);
    public uint PfxEmitterReloadFromMemory(uint emitterId, byte[] text) => NativeEngineBridge.PfxEmitterReloadFromMemory(emitterId, text);
    public uint PfxSetExposedParam(uint emitterId, uint nameHash, float value) => NativeEngineBridge.PfxSetExposedParam(emitterId, nameHash, value);
    public uint PfxGetEmitterStats(uint emitterId, out uint active, out uint capacity) => NativeEngineBridge.PfxGetEmitterStats(emitterId, out active, out capacity);

    public void SetEntityLight(uint entityId, uint lightType, float intensity, float[] colorRgb, float range, float umbraRad, float penumbraRad, bool isEnabled) =>
        NativeEngineBridge.SetEntityLight(entityId, lightType, intensity, colorRgb, range, umbraRad, penumbraRad, isEnabled);

    public uint AddEntityCamera(uint entityId, uint projectionType, float fieldOfView, float aspectRatio, float nearZ, float farZ, float[] upVector) =>
        NativeEngineBridge.AddEntityCamera(entityId, projectionType, fieldOfView, aspectRatio, nearZ, farZ, upVector);

    public bool AddEntityAnimation(uint entityId, Components.AnimationPlayerComponent player, string skeletonPath, string clipPath)
    {
        var skeleton = NativeEngineBridge.CreateSkeletonResourceFromFile(skeletonPath);
        if (skeleton == 0) return false;
        var clips = NativeEngineBridge.CreateAnimationResourceFromFile(clipPath, out var clipCount);
        if (clips == 0 || (uint)player.ClipIndex >= clipCount ||
            NativeEngineBridge.AddEntityAnimationPlayer(entityId, skeleton, clips, (uint)player.ClipIndex,
                player.Speed, player.StartTime, player.Playing ? 1u : 0u, player.Loop ? 1u : 0u) == 0)
        {
            if (clips != 0) NativeEngineBridge.DestroyAnimationResource(clips, 0);
            NativeEngineBridge.DestroyAnimationResource(skeleton, 1);
            return false;
        }
        if (_animationAssets.Remove(entityId, out var previous))
        {
            NativeEngineBridge.DestroyAnimationResource(previous.Skeleton, 1);
            NativeEngineBridge.DestroyAnimationResource(previous.Clips, 0);
        }
        _animationAssets.Add(entityId, (skeleton, clips, clipCount));
        if (_pipelineMeshEntities.TryGetValue(entityId, out var mesh))
            NativeEngineBridge.SetRenderMeshAnimationSource(mesh, entityId);
        return true;
    }

    // === 物理组件（M2-D） ===
    public uint AddEntityCollider(uint entityId, uint shape, float[] halfExtents, float[] offset, bool isTrigger, uint layer) =>
        NativeEngineBridge.AddEntityCollider(entityId, shape, halfExtents, offset, isTrigger, layer);
    public uint RemoveEntityCollider(uint entityId) =>
        NativeEngineBridge.RemoveEntityCollider(entityId);
    public uint AddEntityRigidBody(uint entityId, uint mode, float mass, float restitution, float friction, float[] velocity) =>
        NativeEngineBridge.AddEntityRigidBody(entityId, mode, mass, restitution, friction, velocity);
    public uint RemoveEntityRigidBody(uint entityId) =>
        NativeEngineBridge.RemoveEntityRigidBody(entityId);
    public bool EntityHasCollider(uint entityId) =>
        NativeEngineBridge.EntityHasCollider(entityId);
    public bool EntityHasRigidBody(uint entityId) =>
        NativeEngineBridge.EntityHasRigidBody(entityId);

    public ulong ImportMesh(string cookedPath)
    {
		if (!NativeEngineBridge.IsLoaded) return NativeEngineBridge.InvalidContentId;
        // The native ImportMesh path is asynchronous: it returns a
        // request id and the geometry content id lands later via
        // TryGetMeshImportResult. SceneRuntimeSynchronizer expects a
        // synchronous content id, so we drive the pump here.
        var requestId = NativeEngineBridge.ImportMesh(cookedPath);
		if (requestId == 0) return NativeEngineBridge.InvalidContentId;
        var deadline = DateTime.UtcNow + ImportMeshTimeout;
        while (DateTime.UtcNow < deadline)
        {
            NativeEngineBridge.TickMainThreadJobs();
            var (meshId, status) = NativeEngineBridge.TryGetMeshImportResult(requestId);
            if (status != NativeEngineBridge.MeshImportResultStatus.Pending)
            {
				return status == NativeEngineBridge.MeshImportResultStatus.Success
					? meshId
					: NativeEngineBridge.InvalidContentId;
            }
            Thread.Sleep(ImportMeshPollInterval);
        }
        Logger.Warning($"NativeEngineBridgeAdapter: ImportMesh timed out for {cookedPath}");
		return NativeEngineBridge.InvalidContentId;
    }

    public ulong ImportCookedTexture(string cookedPath) =>
        NativeEngineBridge.PipelineImportCookedTexture(cookedPath);

    public ulong ImportEditorRgba8(NativeEngineBridge.CookedTexturePayload payload, bool srgb) =>
        NativeEngineBridge.PipelineImportEditorRgba8(payload, srgb);

    public bool BeginWorldMaterials(uint albedo, uint normal, uint orm) =>
        NativeEngineBridge.PipelineBeginEditorMaterials(albedo, normal, orm);

    public bool ReleaseCookedTexture(ulong id) =>
        NativeEngineBridge.PipelineReleaseCookedTexture(id);

    public uint CreateMaterial(AssetGuid shaderGuid)
    {
        var materialId = CreateDefaultMaterial();
        if (materialId == 0) return 0;
        if (shaderGuid.Value != Guid.Empty)
        {
            Logger.Info($"NativeEngineBridgeAdapter: binding default material to shader {shaderGuid}");
        }
        return (uint)materialId;
    }

    public void SetEntityMesh(uint entityId, ulong geometryContentId, uint[] materialRuntimeIds, uint materialCount)
    {
        if (!NativeEngineBridge.IsLoaded) return;
        if (entityId == NativeEngineBridge.InvalidEntityId ||
            geometryContentId == NativeEngineBridge.InvalidContentId) return;

        // PipelineRegisterMeshEntity takes the texture/material runtime
        // ids as ulong[]. The interface exposes uint[] for symmetry
        // with material handles elsewhere; we widen here.
        ulong[]? textures = null;
        if (materialRuntimeIds != null && materialRuntimeIds.Length > 0)
        {
            textures = new ulong[materialRuntimeIds.Length];
            for (int i = 0; i < materialRuntimeIds.Length; i++)
                textures[i] = materialRuntimeIds[i];
        }

        // v1 artifact: PipelineRegisterMeshEntity returns a new mesh-entity
        // id rather than re-using the editor-side handle — the C++ side
        // matches geometry id, not entity tag. Register and log so the
        // caller can store the result for teardown.
        if (_pipelineMeshEntities.Remove(entityId, out var oldMeshEntityId))
            NativeEngineBridge.PipelineUnregisterMeshEntity(oldMeshEntityId);

        var meshEntityId = textures != null && textures.Length > 0
            ? NativeEngineBridge.PipelineRegisterMeshEntity(geometryContentId, textures)
            : NativeEngineBridge.PipelineRegisterMeshEntity(geometryContentId, null);
        if (meshEntityId == NativeEngineBridge.InvalidEntityId)
        {
            Logger.Warning($"NativeEngineBridgeAdapter: PipelineRegisterMeshEntity returned invalid id for entity={entityId}");
            return;
        }
        TrackMeshEntity(entityId, meshEntityId);
    }

    public void SetEntityMeshTextures(uint entityId, ulong geometryContentId, ulong[] textureContentIds)
    {
        if (!NativeEngineBridge.IsLoaded) return;
        if (entityId == NativeEngineBridge.InvalidEntityId ||
            geometryContentId == NativeEngineBridge.InvalidContentId) return;

        if (_pipelineMeshEntities.Remove(entityId, out var oldMeshEntityId))
            NativeEngineBridge.PipelineUnregisterMeshEntity(oldMeshEntityId);

        var meshEntityId = NativeEngineBridge.PipelineRegisterMeshEntity(
            geometryContentId,
            textureContentIds.Length == 0 ? null : textureContentIds);
        if (meshEntityId == NativeEngineBridge.InvalidEntityId) return;
        TrackMeshEntity(entityId, meshEntityId);
    }

    public bool SetEntityMeshMaterialTextures(uint entityId, ulong geometryContentId, uint[] slots, ulong[] textureIds)
    {
        if (entityId == NativeEngineBridge.InvalidEntityId || geometryContentId == NativeEngineBridge.InvalidContentId) return false;
        var meshEntityId = NativeEngineBridge.PipelineRegisterMeshEntityMaterials(geometryContentId, slots, textureIds);
        if (meshEntityId == NativeEngineBridge.InvalidEntityId) return false;
        // A failed slot registration must leave the previous render proxy intact.
        UnbindEntityMesh(entityId);
        TrackMeshEntity(entityId, meshEntityId);
        return true;
    }

    private void TrackMeshEntity(uint entityId, ulong meshEntityId)
    {
        _pipelineMeshEntities[entityId] = meshEntityId;
        if (_animationAssets.ContainsKey(entityId)) NativeEngineBridge.SetRenderMeshAnimationSource(meshEntityId, entityId);
        if (_hierarchyMeshOwners.Contains(entityId)) AttachRenderProxy(entityId,meshEntityId);
    }

    public void UnbindEntityMesh(uint entityId)
    {
        if (_pipelineMeshEntities.Remove(entityId, out var meshEntityId))
            NativeEngineBridge.PipelineUnregisterMeshEntity(meshEntityId);
    }

    public ulong CreateDefaultMaterial()
    {
        // InitializeEngine only installs the legacy material allocator on Metal.
        // Fixed texture slots are registered separately on every backend.
        if (!NativeEngineBridge.IsLoaded ||
            NativeEngineBridge.GetEngineRHIPlatform() != NativeEngineBridge.RHIPlatformMetal) return 0;
        var material = NativeEngineBridge.CreateDefaultMaterial();
        return material == NativeEngineBridge.InvalidContentId ? 0 : material;
    }

    public void ApplyMaterialGraph(uint entityId, uint graphId)
    {
        if (!NativeEngineBridge.IsLoaded) return;
        if (entityId == NativeEngineBridge.InvalidEntityId || graphId == 0) return;

        // The synchronizer owns the cached graph across all mesh bindings.
        // Read the handle directly so the first binding cannot dispose it.
        var materialEntityId = _pipelineMeshEntities.TryGetValue(entityId, out var pipelineEntityId)
            ? (uint)pipelineEntityId
            : entityId;

        // ForwardSceneRenderer loads the graph vertex shader only on Metal.
        // All backends still need the evaluated texture and scalar values below.
        var platform = NativeEngineBridge.GetEngineRHIPlatform();
        if (platform == NativeEngineBridge.RHIPlatformMetal)
            AttachWorldGraph(entityId, materialEntityId, graphId);
        else
            Logger.Warning($"ApplyMaterialGraph: entity {entityId} keeps fixed material (world graph shaders unavailable on RHI {platform})");

        if (!MaterialGraphNative.TryEvaluate(graphId, out var info)) return;

        if (info.Technique != 0)
            NativeEngineBridge.SetMaterialTechnique(materialEntityId, info.Technique);
        NativeEngineBridge.SetMaterialRoughness(materialEntityId, info.Roughness);
        NativeEngineBridge.SetMaterialMetallic(materialEntityId, info.Metallic);
        NativeEngineBridge.SetMaterialAlphaCutoff(materialEntityId, info.AlphaCutoff);
        NativeEngineBridge.SetMaterialBaseColor(materialEntityId,
            info.BaseColorR, info.BaseColorG, info.BaseColorB, info.BaseColorA);
        if (info.AlbedoTexture != 0)
            NativeEngineBridge.SetMaterialAlbedoTexture(materialEntityId, info.AlbedoTexture);
        if (info.NormalTexture != 0)
            NativeEngineBridge.SetMaterialNormalTexture(materialEntityId, info.NormalTexture);
        if (info.OrmTexture != 0)
            NativeEngineBridge.SetMaterialOrmTexture(materialEntityId, info.OrmTexture);
    }

    private static void AttachWorldGraph(uint entityId, uint materialEntityId, uint graphId)
    {
        try
        {
            var json = MaterialGraphNative.SerializeJson(graphId);
            var expanded = PrimalEditor_Avalonia.Editors.Material.MaterialGraphSessionLocator
                .PreparePreviewJson(json ?? string.Empty);
            if (!string.IsNullOrEmpty(expanded) &&
                !NativeEngineBridge.PipelineSetEntityMaterialGraph(materialEntityId, expanded))
            {
                Logger.Warning($"ApplyMaterialGraph: entity {entityId} keeps fixed material (graph compile failed)");
            }
        }
        catch (Exception ex)
        {
            Logger.Warning($"ApplyMaterialGraph: world push skipped ({ex.Message})");
        }
    }

    public bool SetEntityMaterialGraph(uint entityId, string expandedGraphJson) =>
        NativeEngineBridge.PipelineSetEntityMaterialGraph(entityId, expandedGraphJson);

    public void ClearEntityMaterialGraph(uint entityId) =>
        NativeEngineBridge.PipelineClearEntityMaterialGraph(entityId);

    public ulong ProceduralMeshCreate(uint meshType, float[] parameters)
    {
        if (!NativeEngineBridge.IsLoaded) return 0;
        return NativeEngineBridge.ProceduralMeshCreate(meshType, parameters);
    }

    public void ProceduralMeshDestroy(ulong contentId)
    {
        if (!NativeEngineBridge.IsLoaded) return;
        if (contentId == NativeEngineBridge.InvalidContentId) return;
        NativeEngineBridge.ProceduralMeshDestroy(contentId);
    }

    // ---- 实体稳定键注册表（2026-11-05 lightmap 稳定键计划） ----
    // _pipelineMeshEntities 记录 source ECS id → PipelineRegisterMeshEntity
    // 返回的 mesh 实体 id；bake 键 e<id> 用的正是后者，故在此解析（唯一
    // 同时知道两张映射的层）。u64 → u32 收窄同 ApplyMaterialGraph：引擎侧
    // id::id_type 为 u32，导出时才扩成 u64（invalid 不会入表）。
    public uint? TryGetRenderMeshEntityId(uint entityId) =>
        _pipelineMeshEntities.TryGetValue(entityId, out var meshEntityId) ? (uint)meshEntityId : null;

    public bool SetEntityIdentities(NativeEngineBridge.EntityIdentityC[] identities) =>
        NativeEngineBridge.PipelineSetEntityIdentities(identities);

    public void ClearEntityIdentities() => NativeEngineBridge.PipelineClearEntityIdentities();
    public ulong PublishEditorWorld(uint[] entities) => NativeEngineBridge.PipelinePublishEditorWorld(entities);
    public void ReleaseEditorWorld(ulong generation) => NativeEngineBridge.PipelineReleaseEditorWorld(generation);
    public void ClearPlayShapeCache()
    {
        if (NativeEngineBridge.IsLoaded) NativeEngineBridge.PipelineClearPlayShapeCache();
    }
}
