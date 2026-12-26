using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Components;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.GameProject;

namespace PrimalEditor_Avalonia.Native;

// A scene's model slots have their own native texture handles. They never own
// the editor's project material cache or the default Play character's textures.
internal sealed class EditorModelMaterials(INativeEngineBridgeLike bridge) : IDisposable
{
    private readonly DirectoryInfo _root = Directory.CreateTempSubdirectory("PrimalModelSlots-");
    private readonly Dictionary<AssetGuid, ModelTexturePackage.Result> _models = new();
    private readonly List<ulong> _ids = new();
    private readonly HashSet<AssetGuid> _manual = new();
    private const int MaxTexturesPerRole = 257;
    private readonly uint[] _counts = new uint[3];
    internal bool CanFitPlayRobot { get; private set; } = true;

    internal static EditorModelMaterials? Prepare(INativeEngineBridgeLike bridge, Scene scene, Func<AssetInfo, string?> resolve)
    {
        if (Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS") != "1") return null;

        EditorModelMaterials? plan = null;
        ModelTexturePackage? cook = null;
        var manual = new HashSet<AssetGuid>();
        try
        {
            foreach (var entity in RuntimeSceneExporter.Enumerate(scene.Entities))
            {
                var mesh = entity.GetComponent<MeshRendererComponent>();
                if (mesh == null) continue;
                if (mesh.MaterialGuids.Count != 0)
                {
                    foreach (var guid in mesh.MaterialGuids)
                        if (guid.Value != Guid.Empty) manual.Add(guid);
                    continue;
                }
                if (mesh.MeshGuid.Value == Guid.Empty || plan?._models.ContainsKey(mesh.MeshGuid) == true)
                    continue;
                var info = AssetRegistry.GetByGuid(mesh.MeshGuid.Value);
                if (info == null || !info.FullPath.EndsWith(".model.json", StringComparison.OrdinalIgnoreCase))
                    continue;
                var cooked = resolve(info);
                if (string.IsNullOrEmpty(cooked))
                    throw new InvalidDataException($"Missing cooked geometry for {info.FullPath}");
                plan ??= new EditorModelMaterials(bridge);
                cook ??= new ModelTexturePackage(Path.Combine(plan._root.FullName, RuntimeSceneExporter.PortableAssetsDirName), plan.Upload);
                plan._models.Add(mesh.MeshGuid, cook.Package(cooked, info.FullPath));
            }
            if (plan == null) return null;
            var rows = plan._models.Values.SelectMany(model => model.Rows).ToArray();
            if (rows.Length == 0)
            {
                plan.Dispose();
                return null;
            }
            plan._manual.UnionWith(manual);
            var overrides = manual.Select(guid => AssetRegistry.GetByGuid(guid.Value))
                .Where(info => info != null)
                .Select(info => MaterialWorldTextureResolver.Resolve(info!.FullPath, preserveMissing: true)).ToArray();
            for (int role = 0; role < 3; role++)
            {
                var count = rows.Where(r => r.Role == role).Select(r => r.Texture.ContentId).Distinct().Count();
                count += overrides.Select(paths => paths.ElementAtOrDefault(role))
                    .Where(path => !string.IsNullOrWhiteSpace(path)).Distinct(StringComparer.OrdinalIgnoreCase).Count();
                if (count > MaxTexturesPerRole)
                    throw new InvalidDataException($"Model texture role {role} needs {count} layers");
                // A full array can still preview an authored scene. Only Play
                // needs the extra albedo, normal and ORM of the default robot.
                if (count == MaxTexturesPerRole) plan.CanFitPlayRobot = false;
                else ++count;
                plan._counts[role] = (uint)count;
            }
            return plan;
        }
        catch
        {
            plan?.Dispose();
            throw;
        }
    }

    private ulong Upload(NativeEngineBridge.CookedTexturePayload payload, int role, string location)
    {
        var id = bridge.ImportEditorRgba8(payload, role == 0);
        if (id == NativeEngineBridge.InvalidContentId)
            throw new InvalidDataException($"Cannot upload {location}");
        _ids.Add(id);
        return id;
    }

    internal bool HasModel(AssetGuid guid) => _models.ContainsKey(guid);
    internal bool HasOverride(AssetGuid guid) => _manual.Contains(guid);

    internal string ResolveMesh(AssetGuid guid, string original) =>
        _models.TryGetValue(guid, out var model) && model.Mesh is { } path
            ? Path.Combine(_root.FullName, path) : original;

    internal bool Begin() =>
        bridge.BeginWorldMaterials(_counts[0], _counts[1], _counts[2]);

    internal bool HasSlots(AssetGuid guid) =>
        _models.TryGetValue(guid, out var model) && model.Rows.Count != 0;

    internal bool Bind(uint entity, ulong geometry, AssetGuid guid)
    {
        var groups = _models[guid].Rows.GroupBy(r => r.Slot).ToArray();
        var textures = new ulong[groups.Length * 3];
        Array.Fill(textures, NativeEngineBridge.InvalidContentId);
        for (int i = 0; i < groups.Length; i++)
        {
            foreach (var row in groups[i])
                textures[i * 3 + row.Role] = row.Texture.ContentId;
        }
        return bridge.SetEntityMeshMaterialTextures(entity, geometry, groups.Select(g => g.Key).ToArray(), textures);
    }

    public void Dispose()
    {
        foreach (var id in _ids)
            if (!bridge.ReleaseCookedTexture(id)) Logger.Warning($"Cannot release model texture {id}");
        _ids.Clear();
        try { _root.Delete(recursive: true); }
        catch (IOException ex) { Logger.Warning($"Cannot remove temporary model files: {ex.Message}"); }
    }
}
