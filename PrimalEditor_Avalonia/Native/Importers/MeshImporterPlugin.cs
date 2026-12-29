using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.ComponentModel;
using System.IO;
using System.Runtime.InteropServices;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using Avalonia.Controls;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.Content.Materials;
using PrimalEditor_Avalonia.Editors.Geometry;
using PrimalEditor_Avalonia.Import;
using PrimalEditor_Avalonia.Import.Settings;
using PrimalEditor_Avalonia.Native.MaterialGraph;

namespace PrimalEditor_Avalonia.Native.Importers;

public sealed class MeshImporterPlugin : IAssetImporterPlugin
{
    private const int MeshPollTimeoutMs = 300_000;   // 2026-12-09：AI 生成大模型（数十万面/
                                                   // 400MB 级 .mesh）运行时加载超 60s，超时即触发昂贵的静态重 cook 兜底——放宽到 5 分钟
    private const int MeshPollIntervalMs = 50;

    private static readonly HashSet<string> _exts = new(StringComparer.OrdinalIgnoreCase)
    {
        ".fbx", ".obj", ".gltf", ".glb", ".dae", ".blend"
    };

    static MeshImporterPlugin()
    {
        AssetImporterRegistry.Register(new MeshImporterPlugin());
    }

    public string DisplayName => "Model Importer";
    public IReadOnlyList<AssetType> HandledTypes { get; } = new[] { AssetType.Mesh };
    public Type SettingsType => typeof(GeometryImportSettings);
    public bool CanClaim(string filePath) => _exts.Contains(Path.GetExtension(filePath));
    public UserControl CreatePanel(IAssetImportSettings defaults)
    {
        var vm = new GeometryImportPanelViewModel(defaults);
        var panel = new GeometryImportPanel { DataContext = vm };
        return panel;
    }

    private static readonly object PublishLock = new();
    internal delegate string? MeshCook(string source, string mesh, ref AIAssetPipelineSettings settings);
    private readonly MeshCook _cook;

    public MeshImporterPlugin() : this(NativeEngineBridge.CookMeshToDisk) { }
    internal MeshImporterPlugin(MeshCook cook) => _cook = cook;

    public async Task<ImportedAsset> RunAsync(ImportRequest request, IProgress<double>? progress, CancellationToken ct)
    {
        ct.ThrowIfCancellationRequested();
        var stem = Path.GetFileNameWithoutExtension(request.SourcePath);
        var assetDir = Path.Combine(request.DestinationDir, stem);
        var result = new ImportedAsset
        {
            SourcePath = request.SourcePath,
            DestinationPath = Path.Combine(assetDir, stem + ".model.json"),
            Type = AssetType.Model,
        };
        if (request.LoadMeshIntoRuntime && !NativeEngineBridge.IsLoaded)
        {
            result.ErrorMessage = "Native engine not loaded; cannot load the imported mesh.";
            return result;
        }

        // Keep in-flight files out of ContentWatcher: registering a staged
        // sidecar would mint a fresh .meta before the old GUID is merged.
        var stageRoot = AssetRegistry.ProjectRoot is { } project && AssetRegistry.GetRelativePath(assetDir) != null
            ? Path.Combine(project, ".Primal") : request.DestinationDir;
        var stage = Path.Combine(stageRoot, ".mesh-import-" + Guid.NewGuid().ToString("N"));
        var mesh = Path.Combine(stage, stem + ".mesh");
        var sidecar = Path.Combine(stage, stem + ".model.json");
        var settings = (GeometryImportSettings)request.Settings;
        var pod = settings.ToPOD();
        try
        {
            if (stem is "" or "." or ".." || File.Exists(assetDir))
                throw new IOException($"Cannot create model folder '{assetDir}'.");
            Directory.CreateDirectory(request.DestinationDir);
            Directory.CreateDirectory(stage);
            // The native cook is synchronous. Always join it before removing
            // the stage, even when cancellation arrives during a large write.
            var textures = await Task.Run(() =>
            {
                var error = _cook(request.SourcePath, mesh, ref pod);
                ct.ThrowIfCancellationRequested();
                if (error != null || !File.Exists(mesh) || !File.Exists(sidecar))
                    throw new InvalidDataException(error ?? $"Incomplete cooked model '{stem}'.");
                if (pod.ValidationErrors > 0 || pod.ValidationWarnings > 0)
                    Logger.Warning($"Mesh import: {stem} has {pod.ValidationErrors} errors and {pod.ValidationWarnings} warnings.");
                return CookReferencedTextures(request.SourcePath, stage, stem, sidecar, ct);
            }, ct);
            ct.ThrowIfCancellationRequested();

            if (request.LoadMeshIntoRuntime)
            {
                var requestId = NativeEngineBridge.ImportMesh(mesh);
                if (requestId == 0) throw new InvalidDataException("Mesh loader rejected the request.");
                var deadline = DateTime.UtcNow.AddMilliseconds(MeshPollTimeoutMs);
                while (true)
                {
                    NativeEngineBridge.TickMainThreadJobs();
                    var (id, status) = NativeEngineBridge.TryGetMeshImportResult(requestId);
                    if (status == NativeEngineBridge.MeshImportResultStatus.Success)
                    {
                        result.NativeHandle = id;
                        break;
                    }
                    if (status != NativeEngineBridge.MeshImportResultStatus.Pending)
                        throw new InvalidDataException($"Mesh load failed ({status})");
                    if (DateTime.UtcNow >= deadline) throw new IOException("Mesh import timed out.");
                    await Task.Delay(MeshPollIntervalMs, ct);
                }
            }

            // Concurrent cooks do not share paths. Only the final merge and
            // publication are serialized, including two writers for one stem.
            lock (PublishLock)
            {
                ct.ThrowIfCancellationRequested();
                if (Directory.Exists(assetDir)) PreserveExisting(assetDir, stage, ct);
                if (!AssetImportSettingsStore.Save(sidecar, settings))
                    throw new IOException($"Cannot save import settings for {stem}.");
                CreateDefaultMaterial(stage, stem, sidecar, textures, assetDir);
                ct.ThrowIfCancellationRequested();
                Publish(stage, assetDir);
                result.Success = true;
                var material = DefaultMaterialPath(assetDir, stem);
                if (AssetRegistry.GetRelativePath(material) != null && File.Exists(material))
                {
                    AssetRegistry.Register(material);
                    var graph = Path.ChangeExtension(material, ".material.graph.json");
                    if (File.Exists(graph)) AssetRegistry.Register(graph);
                }
            }
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or InvalidDataException)
        {
            if (result.Success) Logger.Warning($"Model published but registry refresh failed: {ex.Message}");
            else result.ErrorMessage = ex.Message;
        }
        finally
        {
            try { if (Directory.Exists(stage)) Directory.Delete(stage, recursive: true); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            { Logger.Warning($"Cannot remove import stage {stage}: {ex.Message}"); }
        }
        return result;
    }

    private static void PreserveExisting(string source, string destination, CancellationToken ct)
    {
        // Keep GUID sidecars, author-edited material graphs and other project
        // files. Newly cooked data always wins over the previous generation.
        foreach (var file in Directory.EnumerateFiles(source))
        {
            ct.ThrowIfCancellationRequested();
            var target = Path.Combine(destination, Path.GetFileName(file));
            if (!File.Exists(target)) File.Copy(file, target);
        }
        foreach (var dir in Directory.EnumerateDirectories(source))
        {
            if ((File.GetAttributes(dir) & FileAttributes.ReparsePoint) != 0)
                throw new IOException("Cannot replace a model folder containing a linked directory: " + dir);
            var target = Path.Combine(destination, Path.GetFileName(dir));
            Directory.CreateDirectory(target);
            PreserveExisting(dir, target, ct);
        }
    }

    [DllImport("libSystem.B.dylib", EntryPoint = "renamex_np", SetLastError = true)]
    private static extern int SwapDirectories(string stage, string destination, uint flags);

    private static void Publish(string stage, string destination)
    {
        if (!Directory.Exists(destination)) Directory.Move(stage, destination);
        else if (OperatingSystem.IsMacOS())
        {
            const uint RenameSwap = 2;
            if (SwapDirectories(stage, destination, RenameSwap) != 0)
                throw new IOException("Cannot exchange model folders.", new Win32Exception(Marshal.GetLastPInvokeError()));
        }
        else
        {
            // Directory.Move cannot exchange two existing non-empty trees.
            var previous = stage + ".previous";
            Directory.Move(destination, previous);
            try { Directory.Move(stage, destination); }
            catch { Directory.Move(previous, destination); throw; }
            try { Directory.Delete(previous, recursive: true); }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            { Logger.Warning($"Cannot remove previous model generation {previous}: {ex.Message}"); }
        }
    }

    // Directory (relative to the mesh) that receives the cooked .texture
    // assets for this model. ForwardSceneRenderer additionally probes this
    // subdir for RAW texture files when loading EngineTest-style assets.
    internal static string TextureSubdir(string sourceStem) => sourceStem + "_textures";

    // Also used by the character cook. Only the static importer operates
    // on a private stage. The returned paths are indexed by slot and role.
    internal static IReadOnlyDictionary<string, string> CookReferencedTextures(
        string sourcePath, string destinationDir, string sourceStem, string sidecarPath, CancellationToken ct = default)
    {
        var model = ModelSidecar.Load(sidecarPath) ?? throw new InvalidDataException("Invalid sidecar " + sidecarPath);
        var mesh = ModelSidecar.SiblingMeshPath(sidecarPath);
        var sourceDir = Path.GetDirectoryName(Path.GetFullPath(sourcePath))!;
        var textureRoot = Path.Combine(destinationDir, TextureSubdir(sourceStem));
        var bindings = new List<ModelTextureBinding>();
        var cooked = new Dictionary<string, string>();
        var files = new Dictionary<(string File, int Role, bool Flip), string>();

        string Resolve(string uri, int slot, int role)
        {
            ct.ThrowIfCancellationRequested();
            var reference = Uri.UnescapeDataString(NormalizeRef(uri));
            var embedded = reference.StartsWith(sourceStem + "_extracted/", StringComparison.Ordinal);
            var file = Path.GetFullPath(reference, embedded ? Path.GetFullPath(destinationDir) : sourceDir);
            if (File.Exists(file)) return file;
            if (model.Scene == null && FindTextureFile(sourceDir, reference) is { } legacy) return legacy;
            throw new FileNotFoundException(
                $"Missing image for {sourceStem}, material {slot} '{model.Materials[slot].Name}', role {role}: {uri}. Restore it and reimport.", file);
        }

        for (int index = 0; index < model.Materials.Count; ++index)
        {
            var material = model.Materials[index];
            Add(0, material.Diffuse);
            Add(1, material.Normal);
            Add(2, material.Orm);

            void Add(int role, string reference)
            {
                if (string.IsNullOrEmpty(reference)) return;
                var file = Resolve(reference, index, role);
                var flip = role == 1 && model.IsDirectXNormal(index);
                if (!files.TryGetValue((file, role, flip), out var texture))
                {
                    var payload = ModelTexturePackage.Cook(file, role, $"{sourceStem}, material {index}, role {role}: {reference}", flip);
                    Directory.CreateDirectory(textureRoot);
                    // Stable names keep edited graph references alive on reimport.
                    // Include the URI to disambiguate flattened folders and extensions.
                    var key = Encoding.UTF8.GetBytes($"{role}/{flip}/{NormalizeRef(reference)}");
                    var name = Path.GetFileNameWithoutExtension(CookedTexturePath(textureRoot, sourceDir, reference));
                    var suffix = Convert.ToHexString(SHA256.HashData(key))[..16];
                    texture = Path.Combine(textureRoot, $"{name}_{role}_{suffix}.texture");
                    TextureTexrWriter.WritePortableRgba8(texture, payload, role == 0);
                    files.Add((file, role, flip), texture);
                }
                cooked.Add($"{index}:{role}", texture);
                bindings.Add(new(index, role, Path.GetRelativePath(destinationDir, texture).Replace('\\', '/')));
            }
        }

        // Surface emission and cutout images are read through stb, not TEXR.
        // Decode DDS with the native cooker before writing a supported format.
        var convertedImages = new List<string>();
        string Surface(int slot, int role, string uri)
        {
            var file = Resolve(uri, slot, role);
            if (Path.GetExtension(file).ToLowerInvariant() is ".png" or ".jpg" or ".jpeg" or ".tga" or ".bmp")
                return file;
            var payload = role == 3 ? ModelTexturePackage.Cook(file, role, uri, false) :
                TextureTexrReader.ReadPortableRgba8(cooked[$"{slot}:{role}"], role == 0);
            var raw = Path.Combine(destinationDir, $".surface-{Guid.NewGuid():N}.tga");
            convertedImages.Add(raw);
            WriteTga(raw, payload);
            return raw;
        }

        try
        {
            var packed = CookedSurfacePackage.Package(mesh, sourcePath, destinationDir, model, Surface);
            if (packed != null) File.Move(Path.Combine(destinationDir, Path.GetFileName(packed)), mesh, overwrite: true);
        }
        finally { foreach (var file in convertedImages) File.Delete(file); }
        model.Dependencies!.Textures.AddRange(bindings);
        model.Mesh = Path.GetFileName(mesh);
        model.Save(sidecarPath);
        return cooked;
    }

    private static void WriteTga(string path, NativeEngineBridge.CookedTexturePayload payload)
    {
        var stride = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slices.AsSpan(8));
        using var output = new BinaryWriter(File.Create(path));
        output.Write(new byte[] { 0, 0, 2 }); // uncompressed true-colour
        output.Write(new byte[9]);
        output.Write(checked((ushort)payload.Width));
        output.Write(checked((ushort)payload.Height));
        output.Write((byte)32);
        output.Write((byte)0x28); // top-left origin, eight alpha bits
        for (int y = 0; y < payload.Height; ++y)
        {
            var row = payload.Slices.AsSpan(16 + y * stride, (int)payload.Width * 4);
            for (var i = 0; i < row.Length; i += 4)
                (row[i], row[i + 2]) = (row[i + 2], row[i]);
            output.Write(row);
        }
    }

    // Sibling default-material convention ("<stem>.material.json" next to
    // the .model.json sidecar). WorldEditorViewModel's drop handler looks
    // this file up to auto-assign the material on placement.
    internal static string DefaultMaterialPath(string destinationDir, string sourceStem) =>
        Path.Combine(destinationDir, sourceStem + ".material.json");

    internal static void CreateDefaultMaterial(
        string destinationDir, string sourceStem, string sidecarPath,
        IReadOnlyDictionary<string, string> cookedTextures, string? publishDir = null)
    {
        var materialPath = DefaultMaterialPath(destinationDir, sourceStem);
        if (File.Exists(materialPath))
        {
            // Re-import must not clobber a material the user may already
            // have edited in the material editor.
            // 派生件补齐（asset-pipeline S1）：材质保留，但材质图缺失时（首次
            // 导入时引擎未加载被跳过/被误删）按“现有材质”解析的纹理三元组
            // 重建图——绝不按导入期首选材质覆盖用户改过的绑定。
            var missingGraph = Path.ChangeExtension(materialPath, ".material.graph.json");
            if (!File.Exists(missingGraph) && NativeEngineBridge.IsLoaded)
                TryRecoverGraphFromExistingMaterial(materialPath, missingGraph, sourceStem, publishDir == null);
            Logger.Debug($"Mesh import: default material '{Path.GetFileName(materialPath)}' already exists; keeping it.");
            return;
        }

        var sidecar = ModelSidecar.Load(sidecarPath);
        var primary = sidecar == null ? null : PickPrimaryMaterial(sidecar);
        if (primary == null)
        {
            Logger.Debug($"Mesh import: no material records for '{sourceStem}'; skipping default material.");
            return;
        }

        var slot = sidecar!.Materials.IndexOf(primary);
        string? Texture(int role)
        {
            if (!cookedTextures.TryGetValue($"{slot}:{role}", out var texture)) return null;
            return publishDir == null ? texture : Path.Combine(publishDir, Path.GetRelativePath(destinationDir, texture));
        }
        var albedo = Texture(0);
        var normal = Texture(1);
        var orm = Texture(2);
        if (albedo == null)
        {
            Logger.Warning($"Mesh import: diffuse texture '{primary.Diffuse}' was not cooked for '{sourceStem}'; skipping default material.");
            return;
        }

        MaterialSerializer.WriteNew(materialPath, sourceStem);
        if (publishDir == null) AssetRegistry.Register(materialPath);

        if (!NativeEngineBridge.IsLoaded)
        {
            Logger.Info($"Mesh import: default material '{Path.GetFileName(materialPath)}' created; graph sidecar skipped (engine not loaded).");
            return;
        }

        try
        {
            using var session = MaterialGraphSession.Create();
            var output = session.AddNode("MaterialOutput");
            session.SetNodePosition(output, 360f, 0f);
            ConnectTextureNode(session, output, outputPin: 4, albedo, y: -96f);
            if (normal != null) ConnectTextureNode(session, output, outputPin: 5, normal, y: 96f);
            // pin6 = ORM (MaterialWorldTextureResolver slot 2 → world renderer
            // texture[2] → shader .r/.g/.b roughness/metallic response).
            if (orm != null) ConnectTextureNode(session, output, outputPin: 6, orm, y: 288f);
            session.Execute();
            var json = output != 0 ? session.SerializeJson() : null;
            if (json == null)
            {
                Logger.Warning($"Mesh import: material graph build failed for '{sourceStem}' (material file kept, no graph).");
                return;
            }
            var graphPath = Path.ChangeExtension(materialPath, ".material.graph.json");
            File.WriteAllText(graphPath, json);
            if (publishDir == null) AssetRegistry.Register(graphPath);
            var slotSummary = "albedo" + (normal != null ? " + normal" : "") + (orm != null ? " + orm" : "");
            Logger.Info($"Mesh import: default material '{Path.GetFileName(materialPath)}' created with textured graph ({slotSummary}).");
        }
        catch (Exception ex)
        {
            Logger.Warning($"Mesh import: material graph creation failed for '{sourceStem}': {ex.Message}");
        }
    }

    /// <summary>
    /// 重导入补齐缺失的材质图（asset-pipeline S1）：以<b>现有</b>材质文件解析
    /// 出的纹理三元组重建图，不读 sidecar 首选材质——用户在材质编辑器改过的
    /// 绑定因此被尊重。全空材质（无纹理）只记 Debug 不建图。失败非致命：材质
    /// 原样保留，下次重导入再试。
    /// </summary>
    private static void TryRecoverGraphFromExistingMaterial(
        string materialPath, string graphPath, string sourceStem, bool register)
    {
        try
        {
            var slots = MaterialWorldTextureResolver.Resolve(materialPath);
            var albedo = slots.Length > 0 && !string.IsNullOrWhiteSpace(slots[0]) ? slots[0] : null;
            var normal = slots.Length > 1 && !string.IsNullOrWhiteSpace(slots[1]) ? slots[1] : null;
            var orm = slots.Length > 2 && !string.IsNullOrWhiteSpace(slots[2]) ? slots[2] : null;
            if (albedo == null)
            {
                Logger.Debug($"Mesh import: existing material '{Path.GetFileName(materialPath)}' has no textures — graph not recovered.");
                return;
            }
            using var session = MaterialGraphSession.Create();
            var output = session.AddNode("MaterialOutput");
            session.SetNodePosition(output, 360f, 0f);
            ConnectTextureNode(session, output, outputPin: 4, albedo, y: -96f);
            if (normal != null) ConnectTextureNode(session, output, outputPin: 5, normal, y: 96f);
            if (orm != null) ConnectTextureNode(session, output, outputPin: 6, orm, y: 288f);
            session.Execute();
            var json = session.SerializeJson();
            if (json == null)
            {
                Logger.Warning($"Mesh import: graph recovery for '{sourceStem}' failed (serialize) — material kept as-is.");
                return;
            }
            File.WriteAllText(graphPath, json);
            if (register) AssetRegistry.Register(graphPath);
            Logger.Info($"Mesh import: recovered missing material graph for '{Path.GetFileName(materialPath)}' from its current textures.");
        }
        catch (Exception ex)
        {
            Logger.Warning($"Mesh import: graph recovery failed for '{sourceStem}': {ex.Message} — material kept as-is.");
        }
    }

    // The engine session needs the engine loaded (native graph slot); callers
    // must check NativeEngineBridge.IsLoaded first.
    private static void ConnectTextureNode(
        MaterialGraphSession session, uint outputNode, uint outputPin, string texturePath, float y)
    {
        var textureNode = session.AddNode("ConstantTexture");
        session.SetNodePosition(textureNode, -120f, y);
        var projectRelative = AssetRegistry.GetRelativePath(texturePath)?.Value;
        session.SetParamString(textureNode, "asset_path",
            projectRelative ?? texturePath);
        session.Connect(textureNode, 0, outputNode, outputPin);
    }

    // "<stem>_textures/Textures/colormap.png"-style reference → flattened
    // cooked asset name ("Textures_colormap.texture"). Absolute references
    // (e.g. legacy sidecars or temp-dir fallback extraction) are relativized
    // against sourceDir when inside it, or reduced to the bare filename when
    // outside, so cooked names never flatten an entire filesystem path.
    internal static string CookedTexturePath(string textureRoot, string sourceDir, string reference)
    {
        var normalized = reference.Replace('\\', '/');
        string rel;
        if (Path.IsPathRooted(normalized))
        {
            var fullRef = Path.GetFullPath(normalized);
            var fullSource = Path.GetFullPath(sourceDir);
            var relative = Path.GetRelativePath(fullSource, fullRef);
            rel = relative.StartsWith("..", StringComparison.Ordinal) || Path.IsPathRooted(relative)
                ? Path.GetFileName(fullRef)
                : relative;
        }
        else
        {
            rel = normalized;
        }

        var flattened = rel.Replace('\\', '/').TrimStart('/').Replace('/', '_');
        return Path.Combine(textureRoot,
            Path.GetFileNameWithoutExtension(flattened) + TextureImporterPlugin.EngineAssetExtension);
    }

    // Canonical key for texture references: trimmed, forward slashes, no
    // URI query. Used for the cook map, the cooked file name, and source
    // lookup alike.
    private static string NormalizeRef(string reference)
    {
        var clean = reference.Trim().Replace('\\', '/');
        var queryStart = clean.IndexOf('?');
        return queryStart >= 0 ? clean[..queryStart] : clean;
    }

    // The editable sibling is a convenient preview of the most used slot.
    // It is not a per-instance override for a multi-material model.
    private static ModelMaterialEntry? PickPrimaryMaterial(ModelSidecar sidecar)
    {
        if (sidecar.Materials.Count == 0) return null;
        var bestIndex = 0u;
        var bestCount = -1;
        if (sidecar.Submeshes.Count > 0)
        {
            var counts = new Dictionary<uint, int>();
            foreach (var sub in sidecar.Submeshes)
                counts[sub.MaterialIndex] = counts.TryGetValue(sub.MaterialIndex, out var c) ? c + 1 : 1;
            foreach (var (index, count) in counts)
            {
                if (count <= bestCount || index >= sidecar.Materials.Count) continue;
                bestCount = count;
                bestIndex = index;
            }
        }
        return sidecar.Materials[(int)bestIndex];
    }

    // Resolves a texture reference from the source asset: first as a
    // source-relative path, then by filename anywhere under the source
    // directory (FBX only records relative filenames; glTF URIs may be
    // URL-encoded). Bounded so a huge tree cannot stall the import.
    private static string? FindTextureFile(string sourceDir, string reference)
    {
        var clean = Uri.UnescapeDataString(reference.Replace('\\', '/'));
        var queryStart = clean.IndexOf('?');
        if (queryStart >= 0) clean = clean[..queryStart];

        var direct = Path.Combine(sourceDir, clean);
        if (File.Exists(direct)) return direct;

        var fileName = Path.GetFileName(clean);
        return SearchFileBfs(sourceDir, fileName, maxDepth: 4, maxEntries: 4000);
    }

    private static string? SearchFileBfs(string root, string fileName, int maxDepth, int maxEntries)
    {
        var queue = new Queue<(string dir, int depth)>();
        queue.Enqueue((root, 0));
        var visited = 0;
        while (queue.Count > 0 && visited < maxEntries)
        {
            var (dir, depth) = queue.Dequeue();
            string[] files;
            try { files = Directory.GetFiles(dir); }
            catch (Exception) { continue; }
            foreach (var file in files)
            {
                if (++visited > maxEntries) return null;
                if (string.Equals(Path.GetFileName(file), fileName, StringComparison.OrdinalIgnoreCase))
                    return file;
            }
            if (depth >= maxDepth) continue;
            string[] subDirs;
            try { subDirs = Directory.GetDirectories(dir); }
            catch (Exception) { continue; }
            foreach (var sub in subDirs)
            {
                var name = Path.GetFileName(sub);
                if (name.StartsWith('.')) continue; // skip .git etc.
                queue.Enqueue((sub, depth + 1));
            }
        }
        return null;
    }
}
