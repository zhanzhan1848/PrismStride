using System;
using System.IO;
using System.Linq;
using System.Threading;
using System.Threading.Tasks;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.Content.Metadata;
using PrimalEditor_Avalonia.Editors.Geometry;
using PrimalEditor_Avalonia.Native;
using PrimalEditor_Avalonia.Native.Importers;
using PrimalEditor_Avalonia.Tests.TestInfrastructure;
using Xunit;

namespace PrimalEditor_Avalonia.Tests.Native;

/// <summary>
/// Contract: importing a model source file (.fbx / .obj / .gltf / ...)
/// must NOT copy the source into the project directory. Everything the
/// import produces (cooked .mesh, .model.json sidecar, default material,
/// cooked .texture assets) lives under a per-model asset folder
/// "&lt;Content&gt;/&lt;stem&gt;/"; the source stays at its original
/// location on disk. This is the regression guard for the no-copy import
/// feature and the per-model folder layout.
/// </summary>
[Collection("AssetRegistry")]
public sealed class MeshImporterNoCopyTests
{
    [Fact]
    public async Task RunAsync_ParallelCooksCancelAndRetryKeepOneCompleteGeneration()
    {
        using var temp = new TemporaryProject();
        using var cancellation = new CancellationTokenSource();
        using var writers = new Barrier(2);
        var stages = new System.Collections.Concurrent.ConcurrentBag<string>();
        string? Cook(string source, string path, ref AIAssetPipelineSettings settings)
        {
            var name = Path.GetDirectoryName(source)!;
            stages.Add(path);
            using var writer = new BinaryWriter(File.Create(path));
            writer.Write(0u); writer.Write(0u); writer.Write(name);
            new ModelSidecar { Source = source }.Save(Path.ChangeExtension(path, ".model.json"));
            if (name == "cancel") cancellation.Cancel();
            if (name is "red" or "blue") Assert.True(writers.SignalAndWait(TimeSpan.FromSeconds(10)));
            return name == "failed" ? "cook failed" : null;
        }
        var plugin = new MeshImporterPlugin(Cook);
        Task<ImportedAsset> Import(string name, CancellationToken ct = default) => plugin.RunAsync(new ImportRequest
        {
            SourcePath = Path.Combine(name, "panel.fbx"), DestinationDir = temp.ContentPath,
            LoadMeshIntoRuntime = false, Settings = new GeometryImportSettings(),
        }, null, ct);
        var first = await Import("original");
        Assert.True(first.Success, first.ErrorMessage);
        var sidecar = first.DestinationPath;
        var meta = new JsonAssetMetaStore();
        var guid = meta.Read(sidecar)!.Guid;
        var material = Path.Combine(Path.GetDirectoryName(sidecar)!, "panel.material.json");
        File.WriteAllText(material, "edited");
        var mesh = ModelSidecar.SiblingMeshPath(sidecar);
        var before = File.ReadAllBytes(mesh);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => Import("cancel", cancellation.Token));
        Assert.False((await Import("failed")).Success);
        Assert.Equal(before, File.ReadAllBytes(mesh));
        Assert.Equal("original", Path.GetDirectoryName(ModelSidecar.Load(sidecar)!.Source));
        var results = await Task.WhenAll(Import("red"), Import("blue"));
        Assert.All(results, r => Assert.True(r.Success, r.ErrorMessage));
        Assert.Equal(5, stages.Distinct().Count());
        Assert.Empty(Directory.GetDirectories(temp.ContentPath, ".mesh-import-*"));
        Assert.Equal(guid, meta.Read(sidecar)!.Guid);
        Assert.Equal("edited", File.ReadAllText(material));
        using var reader = new BinaryReader(File.OpenRead(mesh));
        reader.BaseStream.Position = 8;
        Assert.Equal(Path.GetDirectoryName(ModelSidecar.Load(sidecar)!.Source), reader.ReadString());
    }

    [Fact]
    public async System.Threading.Tasks.Task RunAsync_WhenEngineNotLoaded_DoesNotCopySourceFile()
    {
        using var temp = new TemporaryProject();
        var externalDir = Path.Combine(temp.Path, "_external_sources");
        Directory.CreateDirectory(externalDir);
        var sourcePath = Path.Combine(externalDir, "monster.fbx");
        var sourceBytes = new byte[] { 0x66, 0x61, 0x6B, 0x65, 0x2D, 0x66, 0x62, 0x78 };
        File.WriteAllBytes(sourcePath, sourceBytes);
        var sourceMtime = File.GetLastWriteTimeUtc(sourcePath);

        var plugin = new MeshImporterPlugin();
        var request = new ImportRequest
        {
            SourcePath = sourcePath,
            DestinationDir = temp.ContentPath,
            Settings = new GeometryImportSettings(),
        };

        var result = await plugin.RunAsync(request, progress: null, CancellationToken.None);

        // No engine in the test environment, so the cook fails. The
        // assertion of interest is the side-effect contract: the source
        // must remain untouched and no copy must exist in the project.
        Assert.False(result.Success);
        Assert.Equal(AssetType.Model, result.Type);
        Assert.Equal(sourcePath, result.SourcePath);
        Assert.Equal(Path.Combine(temp.ContentPath, "monster", "monster.model.json"), result.DestinationPath);

        Assert.True(File.Exists(sourcePath), "source must remain on disk");
        Assert.Equal(sourceBytes, File.ReadAllBytes(sourcePath));
        Assert.Equal(sourceMtime, File.GetLastWriteTimeUtc(sourcePath));

        var copiedSource = Path.Combine(temp.ContentPath, "monster.fbx");
        Assert.False(File.Exists(copiedSource), "source must NOT be copied into the project");

        // Engine-unavailable failure must not leave artifacts (or even the
        // asset folder) behind.
        Assert.False(Directory.Exists(Path.Combine(temp.ContentPath, "monster")),
            "failed import must not create the per-model asset folder");

        var assetDir = Path.Combine(temp.ContentPath, "monster");
        Assert.False(File.Exists(Path.Combine(assetDir, "monster.mesh")));
        Assert.False(File.Exists(Path.Combine(assetDir, "monster.model.json")));
    }

    [Fact]
    public void CookedTexturePath_NormalizesRelativeAndAbsoluteReferences()
    {
        var textureRoot = Path.Combine("/proj", "Content", "robot_textures");
        var sourceDir = Path.Combine("/proj", "Content", "robot");

        // Relative reference: preserves subfolder flattening.
        Assert.Equal(
            Path.Combine(textureRoot, "Textures_colormap.texture"),
            MeshImporterPlugin.CookedTexturePath(textureRoot, sourceDir, "Textures/colormap.png"));

        // Absolute reference inside sourceDir: relativized instead of flattening full filesystem path.
        var insideAbs = Path.Combine(sourceDir, "robot_extracted", "embedded_0.png");
        Assert.Equal(
            Path.Combine(textureRoot, "robot_extracted_embedded_0.texture"),
            MeshImporterPlugin.CookedTexturePath(textureRoot, sourceDir, insideAbs));

        // Absolute reference outside sourceDir (e.g. temp-dir extraction): reduced to bare filename.
        var outsideAbs = Path.Combine("/tmp", "primal_gltf_extract", "embedded_0.png");
        Assert.Equal(
            Path.Combine(textureRoot, "embedded_0.texture"),
            MeshImporterPlugin.CookedTexturePath(textureRoot, sourceDir, outsideAbs));
    }
}
