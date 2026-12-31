using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using PrimalEditor_Avalonia.Components;
using PrimalEditor_Avalonia.Entities;
using PrimalEditor_Avalonia.GameProject;
using PrimalEditor_Avalonia.Native;

namespace PrimalEditor_Avalonia.Content;

/// <summary>
/// Exports the live scene as a "Primal Runtime Scene v2" package for the
/// PrimalPlayer host (plan §Run/Stop, 2026-09-03; v2 材质注入 2026-10-09，
/// 原规划留痕②). Line-based format — the player parses it with a
/// dependency-free scanner; keep the two sides in sync
/// (Tools/PrimalPlayer/main.cpp RuntimeScene::Load).
///
///   # primal-runtime-scene v2
///   env <24 floats — UpdateSceneEnvironment layout verbatim>
///   entity
///   name "Name"
///   pos x y z                    / rot x y z / scl x y z
///   player_init                  (无相机、非模板场景中首个启用的非预制体顶层出生点，使用本实体变换)
///   mesh "<cooked .mesh path>"
///   builtin <sphere|box|plane|capsule>        (内置几何——player 用 ProceduralMeshCreate 现场生成)
///   tex <slot> "<cooked .texture path>"     (slot 0=albedo 1=normal 2=orm)
///   tex_material <material index> <slot> "<portable .texture path>"   (按 .mesh 材质头顺序，拆分的单材质单子网格使用局部索引 0)
///   light type intensity r g b range inner_half_rad outer_half_rad enabled v2_rad_half cast_shadow photometric
///   camera projection fov_deg near far is_main
///   end
///
/// v2 与 v1 的差异（player 两者都接受，未知键本来就被忽略）：
///   - mesh 不再写源资产/sidecar 路径，写 CookedArtifactResolver 解析后的
///     cooked .mesh（与 SceneRuntimeSynchronizer 同一事实源；引擎
///     ImportMeshAsync 拒绝 .model.json）。
///   - 新增 tex 槽位行：MaterialGuids[0] 经 MaterialWorldTextureResolver
///     解析出的世界纹理三元组（与编辑器视口绑定同一条链），槽位空洞省行。
///   - 新增 builtin 行：BuiltinMesh 内置几何实体（MeshGuid 为空）不落资产，
///     player 端 ProceduralMeshCreate 同参数生成（2026-10-14，release S1）。
///   - 新增 navagent 行（2026-10-15，ai-navigation S1）：导航代理实体声明；
///     player 从静态 collider 几何惰性烘焙导航网格，Lua nav 表驱动移动。
///   - 路径优先项目相对（'/' 分隔，相对项目根）；越出项目根的回退绝对路径。
///     player 按包位置（&lt;project&gt;/.Primal/runtime/）反推项目根解析相对路径。
///   - portable=true：所有被引用文件复制进包目录 _assets/，行内路径改写为
///     包相对（_assets/…）；player 解析顺序 = 包内相对 → 项目根。整个目录
///     可搬移/压缩分发（release S1 可搬移资源包）。
///
/// The editor is the single source of truth for the schema (文档模型优先) —
/// the player never reads .primal/scene JSON or the migration logic.
/// </summary>
/// <summary>physics S2：待导出关节描述（编辑器命令/UI 填充；导出后清空）。</summary>
public sealed class PendingJointRow
{
    public string EntityA = "";
    public string EntityB = "";
    public float AxisX, AxisY, AxisZ;
    public float AnchorX, AnchorY, AnchorZ;
    public float LimitMinDeg, LimitMaxDeg;
    public bool Motor;
    public float MotorSpeedDegSec, MotorTorque;
}

public static class RuntimeSceneExporter
{
    /// <summary>physics S2：joint 行注入队列（run.export 消费后清空）。</summary>
    public static readonly System.Collections.Generic.List<PendingJointRow> PendingJointRows = new();

    public const string FormatHeader = "# primal-runtime-scene v2";

    /// <summary>portable 模式资产落地子目录（包文件旁）。</summary>
    public const string PortableAssetsDirName = "_assets";

    /// <summary>
    /// Export <paramref name="scene"/> to
    /// <c>&lt;projectDir&gt;/.Primal/runtime/active.primalrun</c>.
    /// Returns the written path, or null when the scene/project is missing.
    /// </summary>
    public static string? Export(Scene? scene, string? projectDir) => Export(scene, projectDir, portable: false);

    /// <summary>
    /// portable=true：包写到 <c>runtime/portable/&lt;scene&gt;.primalrun</c>，
    /// 引用的 cooked mesh/纹理/脚本复制进包旁 <c>_assets/</c>，行内路径改写为
    /// 包相对，目录整体可搬移。已引用资源复制失败会中止发布并保留既有场景包。
    /// </summary>
    public static string? Export(Scene? scene, string? projectDir, bool portable,
        Sequence.SequenceDocument? sequence = null, string? portableOutputDirectory = null,
        Project? project = null) =>
        Export(scene, projectDir, portable, out _, sequence, portableOutputDirectory, project);

    internal static string? Export(Scene? scene, string? projectDir, bool portable,
        out NeuralRuntimeDependency? neural, Sequence.SequenceDocument? sequence = null,
        string? portableOutputDirectory = null, Project? project = null)
    {
        neural = null;
        if (scene == null || string.IsNullOrEmpty(projectDir)) return null;

        var runtimeDir = Path.Combine(projectDir, ".Primal", "runtime");
        string path;
        ExportContext ctx;
        if (portable)
        {
            var packageDir = portableOutputDirectory ?? Path.Combine(runtimeDir, "portable");
            Directory.CreateDirectory(packageDir);
            path = Path.Combine(packageDir, $"{SanitizeFileName(scene.Name)}.primalrun");
            ctx = new ExportContext(portable: true, Path.Combine(packageDir, PortableAssetsDirName));
        }
        else
        {
            Directory.CreateDirectory(runtimeDir);
            path = Path.Combine(runtimeDir, "active.primalrun");
            ctx = new ExportContext(portable: false, Path.Combine(runtimeDir, PortableAssetsDirName));
        }

        neural = project == null ? null : NeuralModelStore.Publish(project, Path.GetDirectoryName(path)!);
        return WriteScene(scene, projectDir, path, ctx, sequence, neural: neural);
    }

    internal static void ExportWorldMember(Scene scene, string projectDir, string path,
        IReadOnlyDictionary<Guid, Guid> entityOwners, Sequence.SequenceDocument? sequence, bool isTemplate = false,
        NeuralRuntimeDependency? neural = null)
    {
        var assets = Path.Combine(Path.GetDirectoryName(path)!, PortableAssetsDirName);
        WriteScene(scene, projectDir, path, new ExportContext(true, assets, entityOwners), sequence, isTemplate, neural);
    }

    private static string WriteScene(Scene scene, string projectDir, string path, ExportContext ctx,
        Sequence.SequenceDocument? sequence, bool isTemplate = false, NeuralRuntimeDependency? neural = null)
    {
        // A04: refuse SoftBody topology before any package write so a bad export
        // never overwrites an existing primalrun.
        foreach (var entity in Enumerate(scene.Entities))
        {
            var soft = entity.GetComponent<SoftBodyComponent>();
            if (soft is null || !soft.IsEnabled) continue;
            if (!soft.TryValidateTopology(out var reason))
                throw new InvalidDataException(
                    $"SoftBody export refused for entity '{entity.Name}': {reason}");
        }

        var sb = ctx.Sb;
        sb.AppendLine(neural is { Required: true } ? "# primal-runtime-scene v3" : FormatHeader);
        if (neural != null)
            sb.AppendLine($"neural_model \"{neural.IndexPath}\" {neural.IndexSha256} {(neural.Required ? "required" : "optional")}");
        var budgetFile = Path.Combine(projectDir, "Settings", "VisualBudget.json");
        if (!isTemplate && File.Exists(budgetFile))
        {
            using var config = System.Text.Json.JsonDocument.Parse(File.ReadAllText(budgetFile));
            var budget = config.RootElement;
            var work = budget.GetProperty("TargetWorkUs").GetUInt32();
            var recovery = budget.GetProperty("RecoveryFrames").GetUInt32();
            var materials = budget.GetProperty("MaterialBatchesPerFrame").GetUInt32();
            var sprites = budget.GetProperty("PressureSpriteLimit").GetUInt32();
            if (work == 0 || recovery == 0)
                throw new InvalidDataException("TargetWorkUs and RecoveryFrames must be positive in " + budgetFile);
            sb.AppendLine(FormattableString.Invariant($"visual_budget {work} {recovery} {materials} {sprites}"));
        }
        sb.AppendLine($"scene \"{scene.Name.Replace("\"", "'")}\"");
        var catalog = Path.Combine(projectDir, "Content", "Localization", "player-ui.json");
        if (!isTemplate && File.Exists(catalog))
            sb.AppendLine($"player_ui \"{ToPackagePath(ctx, Path.GetFullPath(catalog), scene.Name)}\"");
        // runtime-ui S1：场景级 .pui.json（Content/UI/<scene>.pui.json 或 Content/UI/hud.pui.json）
        if (!isTemplate)
        {
            var uiCandidates = new[]
            {
                Path.Combine(projectDir, "Content", "UI", $"{scene.Name}.pui.json"),
                Path.Combine(projectDir, "Content", "UI", "hud.pui.json"),
            };
            foreach (var uiPath in uiCandidates)
            {
                if (!File.Exists(uiPath)) continue;
                sb.AppendLine($"ui_doc \"{ToPackagePath(ctx, Path.GetFullPath(uiPath), scene.Name)}\"");
                break;
            }
        }
        AppendEnvironment(sb, scene);
        if (!isTemplate) {
            foreach (var (field, value) in new[] { ("env_display", scene.Environment.EnvMapPath),
                                                  ("env_diffuse", scene.Environment.DiffuseEnvMapPath) }) {
                if (string.IsNullOrWhiteSpace(value)) continue;
                var source = Path.GetFullPath(value, Path.GetFullPath(projectDir));
                if (!File.Exists(source)) throw new FileNotFoundException($"Missing HDR environment for {scene.Name}", source);
                sb.AppendLine($"{field} \"{ToPackagePath(ctx, source, scene.Name)}\"");
            }
        }

        var mainCameraGuid = scene.Environment.MainCameraEntityGuid;
        var sceneEntities = Enumerate(scene.Entities).ToArray();
        var playerInit = isTemplate || sceneEntities.Any(e => e.GetComponent<CameraComponent>() != null)
            ? null
            : scene.Entities.FirstOrDefault(e => e.IsEnabled && e.Parent is null &&
                e.GetComponent<EntityMetadata>()?.Tags.Contains(SceneDefaults.PlayerInitTag) == true &&
                e.GetComponent<PrefabInstanceComponent>() is null);
        bool hasTransformEdges = sceneEntities.Any(e => e.InheritParentTransform && e.Parent is not null);
        foreach (var entity in sceneEntities)
        {
            sb.AppendLine("entity");
            if (hasTransformEdges || ctx.EntityOwners != null)
                sb.AppendLine($"identity {entity.EntityGuid.Value:D}");
            if (ctx.EntityOwners != null && entity.GetComponent<CrossSceneReferenceComponent>() is { } reference)
            {
                var target = reference.Target.Value;
                if (!ctx.EntityOwners.TryGetValue(target, out var owner))
                    throw new InvalidDataException($"Scene '{scene.Name}', entity '{entity.Name}' references missing entity {target:D}");
                sb.AppendLine($"cross_ref {owner:D} {target:D}");
            }
            if (entity.InheritParentTransform && entity.Parent is { } parent)
                sb.AppendLine($"transform_parent {parent.EntityGuid.Value:D}");
            sb.AppendLine($"name \"{entity.Name.Replace("\"", "'")}\"");
            AppendTransform(sb, entity);
            if (ReferenceEquals(entity, playerInit)) sb.AppendLine("player_init");
            AppendMesh(sb, ctx, entity);
            AppendTextures(sb, ctx, entity);
            AppendScript(sb, ctx, entity);
            AppendPhysics(sb, entity);
            AppendAnimation(sb, ctx, entity, projectDir);
            AppendAudio(sb, ctx, entity);
            AppendNavigation(sb, entity);
            AppendGameplay(sb, entity);
            // pfx Player 接通（2026-10-15）：.pfx_emitter JSON 资产行（portable 复制进
            // _assets/）。暴露参数覆盖不随行（名字→Murmur3 哈希在引擎侧）——S1 声明。
            var pfxComponent = entity.GetComponent<Components.ParticleFXComponent>();
            if (pfxComponent != null && pfxComponent.IsEnabled
                && !string.IsNullOrEmpty(pfxComponent.AssetPath))
            {
                var pfxPath = System.IO.Path.IsPathRooted(pfxComponent.AssetPath)
                    ? pfxComponent.AssetPath
                    : System.IO.Path.Combine(projectDir ?? "", pfxComponent.AssetPath);
                if (System.IO.File.Exists(pfxPath))
                    sb.AppendLine($"pfx \"{ToPackagePath(ctx, pfxPath, entity.Name)}\"");
                else
                    ctx.MissingResource(
                        $"[Run] pfx asset missing, entity '{entity.Name}' skipped ({pfxComponent.AssetPath})");
            }
            foreach (var light in entity.Components.OfType<LightComponent>())
            {
                var rectangleVersion = light.UseEntityMeshAsEmitter ? "v4_rect_mesh" : "v3_rect";
                var localVersion = light.LightType == LightType.Point && light.UseEntityMeshAsEmitter
                    ? "v5_point_mesh" : "v2_rad_half";
                var options = light.LightType == LightType.Rectangle
                    ? $"{rectangleVersion} {(light.CastShadow ? 1 : 0)} {Fmt(light.WidthMeters)} {Fmt(light.HeightMeters)} {(light.TwoSided ? 1 : 0)} {(light.LuminanceNits ? 1 : 0)}"
                    : $"{localVersion} {(light.CastShadow ? 1 : 0)} {(light.Photometric ? 1 : 0)}";
                // The numeric prefix also replays on older players, which consume the first nine fields.
                sb.AppendLine(
                    $"light {(uint)light.LightType} {Fmt(light.Intensity)} {Fmt(light.ColorR)} {Fmt(light.ColorG)} {Fmt(light.ColorB)} " +
                    $"{Fmt(light.Range)} {Fmt(light.UmbraAngle)} {Fmt(light.PenumbraAngle)} {(light.IsEnabled ? 1 : 0)} " +
                    options);
            }
            foreach (var camera in entity.Components.OfType<CameraComponent>())
            {
                var isMain = mainCameraGuid.HasValue && mainCameraGuid.Value == entity.EntityGuid.Value;
                sb.AppendLine(
                    $"camera {(uint)camera.Projection} {Fmt(camera.FieldOfViewDegrees)} {Fmt(camera.NearPlane)} {Fmt(camera.FarPlane)} {(isMain ? 1 : 0)}");
            }
            sb.AppendLine("end");
        }

        // sequence S1（2026-10-15）：序列行（实体按名引用；CameraCut 不导出——
        // Player 相机切换是后续切片）。轨道目标不在场景 → 跳过并记 warning。
        if (sequence != null)
        {
            var (lines, skipped) = Sequence.SequenceRows.Build(sequence, guid =>
                sceneEntities.FirstOrDefault(e => e.EntityGuid.Value == guid) is { } target
                    ? ctx.EntityOwners == null ? target.Name : $"@{guid:D}"
                    : null);
            foreach (var line in lines) sb.AppendLine(line);
            foreach (var sk in skipped)
                PrimalEditor_Avalonia.Common.Logger.Warning($"[Run] sequence track skipped (target not in scene): {sk}");
        }

        // World bundles hash the exact scene and prefab bytes, including line endings.
        File.WriteAllText(path, sb.ToString().Replace("\r\n", "\n"));
        PrimalEditor_Avalonia.Common.Logger.Info(
            $"[Run] runtime scene exported: {path}{(ctx.Portable ? $"（portable，{ctx.CopiedFiles.Count} 个资产复制进 {ctx.AssetsDir}）" : "")}");
        return path;
    }

    /// <summary>包内路径规则：项目相对优先（GetRelativePath，'/' 分隔）；
    /// 越出项目根回退绝对路径并留痕——player 两种都接受。</summary>
    private static string ToPackagePath(ExportContext ctx, string absolutePath, string entityName, bool materialSlot = false, bool skeleton = false)
    {
        // Player resolves tex_material only beside its own .primalrun, even
        // for a direct editor Run whose mesh stays in the project.
        if (ctx.Portable || materialSlot)
        {
            if (ctx.CopiedFiles.TryGetValue(absolutePath, out var cached)) return cached;
            try
            {
                Directory.CreateDirectory(ctx.AssetsDir);
                var fileName = SanitizeFileName(Path.GetFileName(absolutePath));
                var target = Path.Combine(ctx.AssetsDir, fileName);
                var poses = skeleton && File.Exists(absolutePath + ".poses");
                // 同名不同源：追加全路径短哈希，副本互不覆盖（原件永不改写）。
                if (File.Exists(target))
                {
                    var existing = System.Security.Cryptography.SHA1.HashData(File.ReadAllBytes(target));
                    var incoming = System.Security.Cryptography.SHA1.HashData(File.ReadAllBytes(absolutePath));
                    // Two rigs can share skeleton bytes but have different bind meshes.
                    // Keep their optional digest tables paired with the packaged name.
                    var differentBake = skeleton && (poses != File.Exists(target + ".poses") ||
                        (poses && !File.ReadAllBytes(absolutePath + ".poses").SequenceEqual(File.ReadAllBytes(target + ".poses"))));
                    if (!existing.SequenceEqual(incoming) || differentBake)
                    {
                        var hash = Convert.ToHexString(System.Security.Cryptography.SHA1.HashData(
                            System.Text.Encoding.UTF8.GetBytes(absolutePath)))[..6];
                        var stem = Path.GetFileNameWithoutExtension(fileName);
                        fileName = $"{stem}_{hash}{Path.GetExtension(fileName)}";
                        target = Path.Combine(ctx.AssetsDir, fileName);
                    }
                }
                File.Copy(absolutePath, target, overwrite: true);
                if (poses) File.Copy(absolutePath + ".poses", target + ".poses", overwrite: true);
                var packageRelative = $"{PortableAssetsDirName}/{fileName}";
                ctx.CopiedFiles[absolutePath] = packageRelative;
                return packageRelative;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                throw new IOException(
                    $"Cannot package '{absolutePath}' for '{entityName}' in '{ctx.AssetsDir}': {ex.Message}", ex);
            }
        }
        var rel = AssetRegistry.GetRelativePath(absolutePath);
        if (rel is { } r) return r.Value;
        PrimalEditor_Avalonia.Common.Logger.Warning(
            $"[Run] asset outside project root, entity '{entityName}' — absolute path exported: {absolutePath}");
        return absolutePath;
    }

    private static string SanitizeFileName(string name)
    {
        foreach (var c in System.IO.Path.GetInvalidFileNameChars())
            name = name.Replace(c, '_');
        name = name.Replace('"', '_').Replace('\\', '_').Replace('\r', '_').Replace('\n', '_');
        return string.IsNullOrEmpty(name) ? "asset" : name;
    }

    private static void AppendEnvironment(StringBuilder sb, Scene scene)
    {
        var env = scene.Environment;
        // 24 floats in the UpdateSceneEnvironment layout — copied verbatim
        // from SceneEnvironmentViewModel.ApplyToNative so the two push
        // paths can never drift.
        var p = new float[24];
        p[0] = env.AmbientR; p[1] = env.AmbientG; p[2] = env.AmbientB; p[3] = env.AmbientIntensity;
        p[4] = env.FogR; p[5] = env.FogG; p[6] = env.FogB;
        p[7] = env.FogNear; p[8] = env.FogFar; p[9] = env.FogDensity;
        p[10] = env.FogEnabled ? 1f : 0f;
        p[11] = env.SkyR; p[12] = env.SkyG; p[13] = env.SkyB;
        p[14] = env.SkyboxEnabled ? 1f : 0f;
        p[15] = (float)(int)env.ToneMapping;
        p[16] = env.Exposure;
        sb.Append("env");
        foreach (var f in p) sb.Append(' ').Append(Fmt(f));
        sb.AppendLine();
    }

    private static void AppendTransform(StringBuilder sb, GameEntity entity)
    {
        var t = entity.GetTransform();
        float px = 0, py = 0, pz = 0, rx = 0, ry = 0, rz = 0, sx = 1, sy = 1, sz = 1;
        if (t != null)
        {
            px = t.PositionX; py = t.PositionY; pz = t.PositionZ;
            rx = t.RotationX; ry = t.RotationY; rz = t.RotationZ;
            sx = t.ScaleX; sy = t.ScaleY; sz = t.ScaleZ;
        }
        sb.AppendLine($"pos {Fmt(px)} {Fmt(py)} {Fmt(pz)}");
        sb.AppendLine($"rot {Fmt(rx)} {Fmt(ry)} {Fmt(rz)}");
        sb.AppendLine($"scl {Fmt(sx)} {Fmt(sy)} {Fmt(sz)}");
    }

    private static void AppendMesh(StringBuilder sb, ExportContext ctx, GameEntity entity)
    {
        var mesh = entity.GetComponent<MeshRendererComponent>();
        if (mesh == null) return;

        // 内置几何（release S1）：无资产 GUID，player 端 ProceduralMeshCreate
        // 同参数生成（参数表与 SceneRuntimeSynchronizer.EnsureBuiltinGeometry 一致）。
        if (mesh.MeshGuid.Value == Guid.Empty)
        {
            if (mesh.BuiltinMesh == BuiltinMeshKind.None) return;
            sb.AppendLine($"builtin {BuiltinMeshName(mesh.BuiltinMesh)}");
            return;
        }
        var info = AssetRegistry.GetByGuid(mesh.MeshGuid.Value);
        if (info == null || string.IsNullOrEmpty(info.FullPath))
        {
            ctx.MissingResource(
                $"[Run] mesh asset not registered, entity '{entity.Name}' (guid={mesh.MeshGuid}) skipped");
            return;
        }
        // 与 SceneRuntimeSynchronizer 同一解析链：cooked .mesh 优先，
        // sidecar 旁同名 .mesh 回退。直接写 sidecar 会被引擎
        // ImportMeshAsync 拒绝（2026-10-09 实测，存量问题③）。
        var cooked = CookedArtifactResolver.ResolveCookedPath(info);
        if (string.IsNullOrEmpty(cooked))
        {
            ctx.MissingResource(
                $"[Run] cooked mesh not found for entity '{entity.Name}' (source={info.FullPath}) skipped");
            return;
        }
        if (mesh.MaterialGuids.Count == 0 &&
            info.FullPath.EndsWith(".model.json", StringComparison.OrdinalIgnoreCase) && ctx.UseSlots(info))
        {
            var (packed, rows) = ctx.ModelTextures.Package(cooked, info.FullPath);
            if (packed != null) ctx.CopiedFiles[cooked] = packed;
            sb.AppendLine($"mesh \"{ToPackagePath(ctx, cooked, entity.Name)}\"");
            foreach (var row in rows)
                sb.AppendLine($"tex_material {row.Slot} {row.Role} \"{row.Texture.RelativePath}\"");
            return;
        }
        if (ctx.Portable && !ctx.CopiedFiles.ContainsKey(cooked))
        {
            var packed = CookedSurfacePackage.Package(cooked, info.FullPath, ctx.AssetsDir);
            if (packed != null) ctx.CopiedFiles[cooked] = packed;
        }
        sb.AppendLine($"mesh \"{ToPackagePath(ctx, cooked, entity.Name)}\"");
    }

    /// <summary>内置几何包内名（player 侧同名映射到 ProceduralMeshCreate 类型码）。</summary>
    internal static string BuiltinMeshName(BuiltinMeshKind kind) => kind switch
    {
        BuiltinMeshKind.Sphere => "sphere",
        BuiltinMeshKind.Box => "box",
        BuiltinMeshKind.Plane => "plane",
        BuiltinMeshKind.Capsule => "capsule",
        _ => "unknown",
    };

    /// <summary>
    /// physics S1（2026-10-14）：collider/rigidbody 行——字段序与
    /// AddEntityCollider/AddEntityRigidBody 一一对应（PhysicsAPI 同契约；
    /// RigidBody 依赖 Collider，player 侧先挂 collider）。形状 0=Box 1=Sphere
    ///（Sphere 用 half[0] 当半径，同编辑器推送）；模式 0=Static 1=Dynamic
    /// 2=Kinematic。场景含任一 rigidbody → player 开 PhysicsSetRunning。
    /// </summary>
    private static void AppendPhysics(StringBuilder sb, GameEntity entity)
    {
        var collider = entity.GetComponent<ColliderComponent>();
        if (collider != null)
        {
            sb.AppendLine(
                $"collider {(uint)collider.Shape} {Fmt(collider.HalfX)} {Fmt(collider.HalfY)} {Fmt(collider.HalfZ)} " +
                $"0 0 0 {(collider.IsTrigger ? 1 : 0)} {collider.Layer}");
        }
        var body = entity.GetComponent<RigidBodyComponent>();
        if (body != null)
        {
            sb.AppendLine(
                $"rigidbody {(uint)body.Mode} {Fmt(body.Mass)} {Fmt(body.Restitution)} {Fmt(body.Friction)} " +
                $"{Fmt(body.VelocityX)} {Fmt(body.VelocityY)} {Fmt(body.VelocityZ)}");
        }

        // SB3 softbody: cloth grid + create params (no asset GUID in package yet).
        // softbody <nx> <ny> <width> <height> <density> <rest_plane> <fix_flags>
        //         <damping> <friction> <vradius> <gfactor> <iters> <wx> <wy> <wz>
        var soft = entity.GetComponent<SoftBodyComponent>();
        if (soft != null && soft.IsEnabled)
        {
            sb.AppendLine(
                $"softbody {soft.Nx} {soft.Ny} {Fmt(soft.WidthM)} {Fmt(soft.HeightM)} " +
                $"{Fmt(soft.AreaDensityKgM2)} {soft.RestPlane} {soft.FixFlags} " +
                $"{Fmt(soft.DampingPerS)} {Fmt(soft.Friction)} {Fmt(soft.VertexRadiusM)} " +
                $"{Fmt(soft.GravityFactor)} {soft.Iterations} " +
                $"{Fmt(soft.WindWorldMpsX)} {Fmt(soft.WindWorldMpsY)} {Fmt(soft.WindWorldMpsZ)}");
            // A04: explicit fallback marker (0=strict 1=static_pose 2=cached_replay).
            sb.AppendLine($"soft_fallback {soft.FallbackPolicy}");
        }
    }

    /// <summary>
    /// character-animation S1（2026-12-07）：`animation "&lt;skel&gt;" "&lt;anims&gt;"
    /// &lt;clipIndex&gt; &lt;speed&gt; &lt;loop 0|1&gt;`——骨骼/片段路径为项目根相对
    ///（CookCharacter 产出的 .skel/.anims；解析惯例同 pfx 行：绝对路径原样，
    /// 否则按项目根拼接）。portable 打包经 ToPackagePath 复制进 _assets/。
    /// Playing/StartTime 不随行（S1 契约只覆盖这五个字段）。路径缺失/文件不存在
    /// 时跳过并留痕（pfx 同款 MissingResource 语义）。
    /// </summary>
    private static void AppendAnimation(StringBuilder sb, ExportContext ctx, GameEntity entity, string projectDir)
    {
        var player = entity.GetComponent<Components.AnimationPlayerComponent>();
        if (player == null) return;
        if (string.IsNullOrWhiteSpace(player.SkeletonPath) || string.IsNullOrWhiteSpace(player.ClipPath))
        {
            ctx.MissingResource(
                $"[Run] animationplayer skeleton/clip path empty, entity '{entity.Name}' skipped");
            return;
        }

        ResolveProjectPath(player.SkeletonPath, projectDir, out var skeletonAbs);
        ResolveProjectPath(player.ClipPath, projectDir, out var clipsAbs);
        if (!File.Exists(skeletonAbs) || !File.Exists(clipsAbs))
        {
            ctx.MissingResource(
                $"[Run] animationplayer asset missing, entity '{entity.Name}' skipped " +
                $"({player.SkeletonPath} / {player.ClipPath})");
            return;
        }

        sb.AppendLine(
            $"animation \"{ToPackagePath(ctx, skeletonAbs, entity.Name, skeleton: true)}\" \"{ToPackagePath(ctx, clipsAbs, entity.Name)}\" " +
            $"{player.ClipIndex} {Fmt(player.Speed)} {(player.Loop ? 1 : 0)}");
    }

    /// <summary>项目根相对路径 → 绝对路径（绝对路径原样返回；惯例同 pfx 行）。</summary>
    private static void ResolveProjectPath(string path, string projectDir, out string absolute)
        => absolute = Path.IsPathRooted(path) ? path : Path.Combine(projectDir ?? "", path);

    private static void AppendTextures(StringBuilder sb, ExportContext ctx, GameEntity entity)
    {
        var mesh = entity.GetComponent<MeshRendererComponent>();
        if (mesh == null || mesh.MaterialGuids.Count == 0) return;

        // Builtins and single materials keep the legacy whole-entity override.
        var bySlot = mesh.MeshGuid.Value != Guid.Empty && mesh.MaterialGuids.Count > 1 &&
            AssetRegistry.GetByGuid(mesh.MeshGuid.Value) is { } info && ctx.UseSlots(info);
        for (var index = 0; index < (bySlot ? mesh.MaterialGuids.Count : 1); ++index)
        {
            var guid = mesh.MaterialGuids[index].Value;
            if (bySlot && guid == Guid.Empty) continue;
            var material = AssetRegistry.GetByGuid(guid);
            if (material == null || string.IsNullOrEmpty(material.FullPath))
            {
                ctx.MissingResource(
                    $"[Run] material asset not registered, entity '{entity.Name}', slot {index} — textures skipped");
                continue;
            }
            var paths = MaterialWorldTextureResolver.Resolve(material.FullPath, preserveMissing: bySlot);
            var key = bySlot ? $"tex_material {index}" : "tex";
            for (var slot = 0; slot < paths.Length; slot++)
            {
                if (string.IsNullOrWhiteSpace(paths[slot])) continue;
                sb.AppendLine($"{key} {slot} \"{ToPackagePath(ctx, paths[slot]!, entity.Name, materialSlot: bySlot)}\"");
            }
        }
    }

    /// <summary>包内路径规则：项目相对优先（GetRelativePath，'/' 分隔）；
    /// 越出项目根回退绝对路径并留痕——player 两种都接受。</summary>
    private static string ToPackagePath(string absolutePath, string entityName)
    {
        var rel = AssetRegistry.GetRelativePath(absolutePath);
        if (rel is { } r) return r.Value;
        PrimalEditor_Avalonia.Common.Logger.Warning(
            $"[Run] asset outside project root, entity '{entityName}' — absolute path exported: {absolutePath}");
        return absolutePath;
    }

    /// <summary>
    /// scripting S1：script 行写 .lua 资产路径（项目相对优先），param 行写
    /// 字符串 KV。param 键不得含空格（player 行式解析按空格切键）——含空格
    /// 键跳过并警告。
    /// </summary>
    private static void AppendScript(StringBuilder sb, ExportContext ctx, GameEntity entity)
    {
        var script = entity.GetComponent<Components.LuaScriptComponent>();
        if (script == null || script.ScriptAssetGuid.Value == Guid.Empty) return;
        var info = AssetRegistry.GetByGuid(script.ScriptAssetGuid.Value);
        if (info == null || string.IsNullOrEmpty(info.FullPath))
        {
            ctx.MissingResource(
                $"[Run] script asset not registered, entity '{entity.Name}' (guid={script.ScriptAssetGuid}) skipped");
            return;
        }
        sb.AppendLine($"script \"{ToPackagePath(ctx, info.FullPath, entity.Name)}\"");
        foreach (var (key, value) in script.Parameters)
        {
            if (string.IsNullOrWhiteSpace(key) || key.Contains(' '))
            {
                PrimalEditor_Avalonia.Common.Logger.Warning(
                    $"[Run] param key '{key}' invalid (empty/contains space), entity '{entity.Name}' skipped");
                continue;
            }
            sb.AppendLine($"param {key} \"{value.Replace("\"", "'")}\"");
        }
    }

    /// <summary>
    /// audio S1（2026-10-14）：`audio "&lt;path&gt;" &lt;volume 0..1&gt; &lt;loop 0|1&gt;
    /// &lt;autoplay 0|1&gt;`——Player 注入后经 WAV 头解析 + 平台播放（macOS
    /// AVAudioPlayer）。非空间声（音量全局）。
    /// </summary>
    private static void AppendAudio(StringBuilder sb, ExportContext ctx, GameEntity entity)
    {
        var audio = entity.GetComponent<AudioSourceComponent>();
        if (audio == null || audio.AudioAssetGuid.Value == Guid.Empty) return;
        var info = AssetRegistry.GetByGuid(audio.AudioAssetGuid.Value);
        if (info == null || string.IsNullOrEmpty(info.FullPath))
        {
            ctx.MissingResource(
                $"[Run] audio asset not registered, entity '{entity.Name}' (guid={audio.AudioAssetGuid}) skipped");
            return;
        }
        sb.AppendLine(
            $"audio \"{ToPackagePath(ctx, info.FullPath, entity.Name)}\" " +
            $"{Fmt(audio.Volume)} {(audio.Loop ? 1 : 0)} {(audio.AutoPlay ? 1 : 0)}");
    }

    private static string Fmt(float v) => v.ToString("R", System.Globalization.CultureInfo.InvariantCulture);

    /// <summary>
    /// ai-navigation S1（2026-10-15）：`navagent &lt;radius&gt; &lt;height&gt; &lt;speed&gt;`
    /// ——Player 见到任一 navagent 即从静态 collider 几何惰性烘焙导航网格
    /// （首个 navagent 的 radius/height 作烘焙 profile；S1 单 profile），
    /// 脚本经 Lua nav 表（nav.move_to/stop/state）驱动移动。约束：navagent
    /// 实体不要再挂 dynamic rigidbody（双驱动源冲突）。
    /// </summary>
    private static void AppendNavigation(StringBuilder sb, GameEntity entity)
    {
        var nav = entity.GetComponent<NavAgentComponent>();
        if (nav == null) return;
        if (nav.Radius <= 0f || nav.Height <= 0f)
        {
            PrimalEditor_Avalonia.Common.Logger.Warning(
                $"[Run] navagent radius/height invalid, entity '{entity.Name}' skipped");
            return;
        }
        sb.AppendLine($"navagent {Fmt(nav.Radius)} {Fmt(nav.Height)} {Fmt(nav.Speed)}");
    }

    /// <summary>
    /// gameplay S1（gameplay-rules.md）：玩法规则行——状态机块（statemachine/
    /// smstate/smtrans/smguard/smend，机器在 Player 侧原子提交）+ 独立触发器
    /// （smtrigger）。谓词封闭文法与 Player ParseGameplayPredicate 一致：
    ///   prop &lt;entity|self&gt; &lt;key&gt; &lt;op&gt; &lt;value&gt;
    ///   dist &lt;a|self&gt; &lt;b|self&gt; &lt;op&gt; &lt;meters&gt;
    ///   timer &lt;op&gt; &lt;seconds&gt;
    ///   count &lt;event&gt; &lt;op&gt; &lt;n&gt;
    /// 名字/键/事件名含空格时跳过该条并警告（行协议按空格切 token）。
    /// </summary>
    private static void AppendGameplay(StringBuilder sb, GameEntity entity)
    {
        var rules = entity.GetComponent<GameplayRulesComponent>();
        if (rules == null) return;

        var bad = false;
        System.Action<string> warn = (what) =>
        {
            PrimalEditor_Avalonia.Common.Logger.Warning(
                $"[Run] gameplay {what}, entity '{entity.Name}' skipped");
        };

        if (rules.States.Count > 0)
        {
            foreach (var st in rules.States)
                if (string.IsNullOrWhiteSpace(st) || st.Contains(' ')) { warn($"state name '{st}'"); bad = true; }
            if (string.IsNullOrWhiteSpace(rules.InitialState) ||
                !rules.States.Contains(rules.InitialState))
            { warn("initial state missing from States"); bad = true; }
            if (!bad)
            {
                sb.AppendLine($"statemachine {rules.InitialState}");
                foreach (var st in rules.States) sb.AppendLine($"smstate {st}");
                int writtenTransitions = 0;   // 包内转移下标（跳过非法行时不递增——guard 引用包内序号）
                for (int i = 0; i < rules.Transitions.Count; i++)
                {
                    var t = rules.Transitions[i];
                    if (string.IsNullOrWhiteSpace(t.From) || string.IsNullOrWhiteSpace(t.To) ||
                        t.From.Contains(' ') || t.To.Contains(' ') ||
                        (!string.IsNullOrEmpty(t.Event) && t.Event.Contains(' ')))
                    { warn($"transition #{i} name invalid"); continue; }
                    var ev = string.IsNullOrEmpty(t.Event) ? "-" : t.Event;
                    var manualTok = t.Manual ? " manual" : "";
                    sb.AppendLine($"smtrans {t.From} {t.To} {ev}{manualTok}");
                    var transIdx = writtenTransitions++;
                    foreach (var g in t.Guards)
                    {
                        var tokens = PredicateTokens(g);
                        if (tokens == null) { warn($"guard of transition #{i} invalid"); continue; }
                        sb.AppendLine($"smguard {transIdx} {tokens}");
                    }
                }
                sb.AppendLine("smend");
            }
        }
        else if (!string.IsNullOrWhiteSpace(rules.InitialState))
        {
            warn("InitialState set but States empty — machine section skipped");
        }

        foreach (var tr in rules.Triggers)
        {
            if (string.IsNullOrWhiteSpace(tr.Event) || tr.Event.Contains(' '))
            { warn($"trigger event '{tr.Event}' invalid"); continue; }
            var tokens = PredicateTokens(tr.Predicate);
            if (tokens == null) { warn($"trigger '{tr.Event}' predicate invalid"); continue; }
            var mode = tr.Mode == "refire" ? "refire" : "once";
            sb.AppendLine($"smtrigger {mode} {tr.Event} {tokens}");
        }

        // 任务块（S2）：task/taskcond/taskend。timer/count 作用域=任务创建以来。
        foreach (var task in rules.Tasks)
        {
            if (string.IsNullOrWhiteSpace(task.Id) || task.Id.Contains(' '))
            { warn($"task id '{task.Id}' invalid"); continue; }
            if (task.Complete.Count == 0 && task.Fail.Count == 0)
            { warn($"task '{task.Id}' has no conditions"); continue; }
            sb.AppendLine($"task {task.Id}");
            foreach (var g in task.Complete)
            {
                var tokens = PredicateTokens(g);
                if (tokens == null) { warn($"task '{task.Id}' complete condition invalid"); continue; }
                sb.AppendLine($"taskcond complete {tokens}");
            }
            foreach (var g in task.Fail)
            {
                var tokens = PredicateTokens(g);
                if (tokens == null) { warn($"task '{task.Id}' fail condition invalid"); continue; }
                sb.AppendLine($"taskcond fail {tokens}");
            }
            sb.AppendLine("taskend");
        }
    }

    /// <summary>谓词 → 行协议 token 串；封闭集外/名字含空格返回 null。</summary>
    private static string? PredicateTokens(GameplayPredicate p)
    {
        string op = p.Op is "lt" or "lte" or "gt" or "gte" or "eq" or "neq" ? p.Op : null!;
        if (op == null) return null;
        bool NameOk(string n) => !string.IsNullOrEmpty(n) && !n.Contains(' ');
        switch (p.Kind)
        {
            case "prop":
                if (!NameOk(p.Key)) return null;
                var a = string.IsNullOrEmpty(p.EntityA) || p.EntityA == "self" ? "self" : p.EntityA;
                if (a != "self" && !NameOk(a)) return null;
                return $"prop {a} {p.Key} {op} {Fmt(p.Value)}";
            case "dist":
                if (!NameOk(p.EntityA) || !NameOk(p.EntityB)) return null;
                return $"dist {p.EntityA} {p.EntityB} {op} {Fmt(p.Value)}";
            case "timer":
                return $"timer {op} {Fmt(p.Value)}";
            case "count":
                if (!NameOk(p.Key)) return null;
                return $"count {p.Key} {op} {Fmt(p.Value)}";
            default:
                return null;
        }
    }

    /// <summary>单次导出状态：普通导出只拼行；portable 导出同时收集要复制进
    /// 包目录的资产（abs → 包相对，去重）。</summary>
    private sealed class ExportContext
    {
        public readonly StringBuilder Sb = new(64 * 1024);
        public readonly bool Portable;
        public readonly string AssetsDir;
        public readonly ModelTexturePackage ModelTextures;
        private readonly Dictionary<Guid, bool> _slotModels = new();
        public bool UseSlots(AssetInfo info)
        {
            if (_slotModels.TryGetValue(info.Guid, out var result)) return result;
            return _slotModels[info.Guid] = ModelSidecar.UseSlots(info.FullPath, allowLegacy: Portable);
        }
        public readonly System.Collections.Generic.Dictionary<string, string> CopiedFiles = new();

        public readonly IReadOnlyDictionary<Guid, Guid>? EntityOwners;
        public void MissingResource(string message)
        {
            if (EntityOwners != null) throw new InvalidDataException(message);
            Common.Logger.Warning(message);
        }

        public ExportContext(bool portable, string assetsDir, IReadOnlyDictionary<Guid, Guid>? entityOwners = null)
        {
            EntityOwners = entityOwners;
            Portable = portable;
            AssetsDir = assetsDir;
            ModelTextures = new ModelTexturePackage(assetsDir);
        }
    }

    internal static IEnumerable<GameEntity> Enumerate(IEnumerable<GameEntity> roots)
    {
        // Some editor paths also list a child as a scene root. Visit each object once,
        // while preserving distinct objects for duplicate GUID validation during world export.
        var seen = new HashSet<GameEntity>();
        IEnumerable<GameEntity> Visit(IEnumerable<GameEntity> nodes)
        {
            foreach (var node in nodes)
            {
                if (!seen.Add(node)) continue;
                yield return node;
                foreach (var child in Visit(node.Children)) yield return child;
            }
        }
        foreach (var entity in Visit(roots)) yield return entity;
    }
}
