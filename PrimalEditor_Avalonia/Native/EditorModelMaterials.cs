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
    private readonly HashSet<string>?[] _fullRoles = new HashSet<string>?[3];
    // The unreserved editor arrays have 32 layers including the fallback at zero.
    private const int DefaultUsableLayers = 31;

    internal static bool NeedsManualReservation(Scene scene) =>
        RuntimeSceneExporter.Enumerate(scene.Entities)
            .SelectMany(e => e.GetComponent<MeshRendererComponent>()?.MaterialGuids ?? [])
            .Where(guid => guid.Value != Guid.Empty).Distinct().Skip(DefaultUsableLayers - 1).Any();

    internal bool CanFitPlayRobot(string[] textures)
    {
        for (int role = 0; role < _fullRoles.Length; role++)
            if (_fullRoles[role] is { } paths && !paths.Contains(textures[role])) return false;
        return true;
    }

    internal static EditorModelMaterials? Prepare(INativeEngineBridgeLike bridge, Scene scene, Func<AssetInfo, string?> resolve)
    {
        var legacySlots = Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS") == "1";
        var visited = new HashSet<AssetGuid>();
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
                if (mesh.MeshGuid.Value == Guid.Empty || !visited.Add(mesh.MeshGuid))
                    continue;
                var info = AssetRegistry.GetByGuid(mesh.MeshGuid.Value);
                if (info == null || !info.FullPath.EndsWith(".model.json", StringComparison.OrdinalIgnoreCase))
                    continue;
                if (!ModelSidecar.UseSlots(info.FullPath)) continue;
                var cooked = resolve(info);
                if (string.IsNullOrEmpty(cooked))
                    throw new InvalidDataException($"Missing cooked geometry for {info.FullPath}");
                plan ??= new EditorModelMaterials(bridge);
                cook ??= new ModelTexturePackage(Path.Combine(plan._root.FullName, RuntimeSceneExporter.PortableAssetsDirName), plan.Upload);
                plan._models.Add(mesh.MeshGuid, cook.Package(cooked, info.FullPath));
            }
            var rows = plan?._models.Values.SelectMany(model => model.Rows).ToArray() ?? [];
            // Keep incremental edits on the ordinary path while all overrides
            // plus the Play character still fit without a reservation.
            if (rows.Length == 0 && (!legacySlots || manual.Count < DefaultUsableLayers))
            {
                plan?.Dispose();
                return null;
            }
            var overrides = manual.Select(guid => AssetRegistry.GetByGuid(guid.Value))
                .Where(info => info != null)
                .Select(info => MaterialWorldTextureResolver.Resolve(info!.FullPath, preserveMissing: true)).ToArray();
            plan ??= new EditorModelMaterials(bridge);
            plan._manual.UnionWith(manual);
            for (int role = 0; role < 3; role++)
            {
                var count = rows.Where(r => r.Role == role).Select(r => r.Texture.ContentId).Distinct().Count();
                var shared = overrides.Select(paths => paths[role]).OfType<string>()
                    .Where(path => !string.IsNullOrWhiteSpace(path)).ToHashSet(StringComparer.OrdinalIgnoreCase);
                count += shared.Count;
                if (count > MaxTexturesPerRole)
                    throw new InvalidDataException($"Model texture role {role} needs {count} layers");
                // Only manual slots share the editor's imported IDs with Play.
                // Model-package uploads have separate content IDs even for the same file.
                if (count == MaxTexturesPerRole) plan._fullRoles[role] = shared;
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
