using System;
using System.IO;
using System.Linq;
using PrimalEditor_Avalonia.Components;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.Entities;
using PrimalEditor_Avalonia.GameProject;
using PrimalEditor_Avalonia.GameProject.Identifiers;
using PrimalEditor_Avalonia.Import;
using PrimalEditor_Avalonia.Native;
using PrimalEditor_Avalonia.ViewModels;
using Xunit;

namespace PrimalEditor_Avalonia.Tests.Content;

/// <summary>
/// RuntimeSceneExporter v2 契约测试：cooked mesh 路径（不再写 sidecar）、
/// tex 槽位行来自 MaterialGuids[0] 的材质图解析、路径项目相对化与越界回退。
/// </summary>
[Collection("AssetRegistry")]
public sealed class RuntimeSceneExporterTests
{
    [Fact]
    public void SurfacePlayCanLookUpActorAndPlayerInTheSameEntitySequence()
    {
        var actor = new GameEntity("Door");
        var player = new GameEntity("Player") { Parent = actor };
        actor.Children.Add(player);
        var entities = RuntimeSceneExporter.Enumerate(new[] { actor, player });

        Assert.Same(actor, entities.Single(e => e.Name == "Door"));
        Assert.Same(player, entities.Single(e => e.Name == "Player"));
    }

    [Fact]
    public void PlayerInit_UsesFirstEnabledTaggedSceneRootAfterRename()
    {
        using var fx = new Fixture();
        var scene = new Scene("Landing");
        var decoy = new GameEntity("Player Init Point");
        var child = SceneDefaults.CreatePlayerInitPoint();
        child.Parent = decoy;
        child.InheritParentTransform = true;
        decoy.Children.Add(child);
        scene.Entities.Add(decoy);
        var prefab = SceneDefaults.CreatePlayerInitPoint();
        prefab.Components.Add(new PrefabInstanceComponent());
        scene.Entities.Add(prefab);
        var disabled = SceneDefaults.CreatePlayerInitPoint();
        disabled.IsEnabled = false;
        scene.Entities.Add(disabled);
        var spawn = SceneDefaults.CreatePlayerInitPoint();
        spawn.Name = "Dock";
        spawn.GetTransform()!.PositionX = 7;
        scene.Entities.Add(spawn);
        scene.Entities.Add(SceneDefaults.CreatePlayerInitPoint());

        var output = fx.ExportScene(scene);
        Assert.Single(output.Split('\n'), line => line == "player_init");
        Assert.Contains($"identity {spawn.EntityGuid.Value:D}\nname \"Dock\"\npos 7 0 0\nrot 0 0 0\nscl 1 1 1\nplayer_init\nend\n", output);
    }

    [Fact]
    public void PlayerInit_ExplicitCameraOnChildTakesPrecedence()
    {
        using var fx = new Fixture();
        var scene = new Scene("Camera");
        var spawn = SceneDefaults.CreatePlayerInitPoint();
        var camera = new GameEntity("View") { Parent = spawn };
        camera.Components.Add(new CameraComponent());
        spawn.Children.Add(camera);
        scene.Entities.Add(spawn);

        var output = fx.ExportScene(scene);
        Assert.Contains("\ncamera ", output);
        Assert.DoesNotContain("\nplayer_init\n", output);
    }

    [Fact]
    public void ParentRelativeTransform_RoundTripsAndExportsOnlyOptedInEdges()
    {
        using var fx = new Fixture();
        var scene = new Scene {Name = "Door"};
        var door = new GameEntity("Door");
        var handle = new GameEntity("Handle") {Parent = door, InheritParentTransform = true};
        var group = new GameEntity("Grouped") {Parent = door};
        door.Children.Add(handle);
        door.Children.Add(group);
        scene.Entities.Add(door);
        var restored = Serializer.FromSceneDocument(Serializer.ToSceneDocument(scene));
        var children = restored.Entities.Single().Children;
        Assert.True(children.Single(x => x.Name == "Handle").InheritParentTransform);
        Assert.False(children.Single(x => x.Name == "Grouped").InheritParentTransform);
        var path = RuntimeSceneExporter.Export(restored, fx.ProjectDir, portable: true)!;
        var rows = File.ReadAllLines(path);
        Assert.Equal(3, rows.Count(line => line.StartsWith("identity ")));
        Assert.Equal($"transform_parent {door.EntityGuid.Value:D}", rows.Single(line => line.StartsWith("transform_parent ")));
    }

    [Fact]
    public void VisualBudgetIsOptInAndExportsProjectLimits()
    {
        using var f = new Fixture();
        var scene = new Scene();
        Assert.DoesNotContain("visual_budget ", f.ExportScene(scene));
        f.WriteAsset("Settings/VisualBudget.json",
            """{"TargetWorkUs":20000,"RecoveryFrames":5,"MaterialBatchesPerFrame":2,"PressureSpriteLimit":256}""");
        Assert.Contains("visual_budget 20000 5 2 256", f.ExportScene(scene));
    }

    [Fact]
    public void PortableEnvironmentRetainsDistinctMainAndDiffuseSourcesAfterMove()
    {
        using var fx = new Fixture();
        var main = fx.WriteAsset("Content/A/sky.hdr", "main with disk");
        var diffuse = fx.WriteAsset("Content/B/sky.hdr", "diskless diffuse");
        var scene = new Scene {Name = "Environment"};
        scene.Environment.EnvMapPath = main;
        scene.Environment.DiffuseEnvMapPath = diffuse;
        scene.Environment.SkyboxEnabled = false;
        var restored = Serializer.FromSceneDocument(Serializer.ToSceneDocument(scene));
        Assert.Equal(diffuse, restored.Environment.DiffuseEnvMapPath);
        var pkg = RuntimeSceneExporter.Export(restored, fx.ProjectDir, true)!;
        var moved = Path.Combine(fx.Root, "moved");
        Directory.Move(Path.GetDirectoryName(pkg)!, moved);
        var rows = File.ReadAllLines(Path.Combine(moved, Path.GetFileName(pkg)));
        foreach (var (key, expected) in new[] {("env_display", "main with disk"), ("env_diffuse", "diskless diffuse")})
        {
            var relative = rows.Single(r => r.StartsWith(key+" ")).Split('"')[1];
            Assert.StartsWith("_assets/", relative);
            Assert.Equal(expected, File.ReadAllText(Path.Combine(moved, relative)));
        }
        Assert.Equal("0", rows.Single(r => r.StartsWith("env ")).Split(' ')[15]);
    }

    [Fact]
    public void PortableExportPackagesOnlyDeclaredContentMenu()
    {
        using var fixture = new Fixture();
        var scene = new Scene { Name = "Courtyard" };
        Assert.DoesNotContain("player_ui ", fixture.ExportScene(scene));
        const string json = """{"version":1,"default":"en"}""";
        fixture.WriteAsset("Content/Localization/player-ui.json", json);
        var output = RuntimeSceneExporter.Export(scene, fixture.ProjectDir, portable: true)!;
        var row = File.ReadLines(output).Single(line => line.StartsWith("player_ui "));
        var relative = row.Split('"')[1];
        Assert.False(Path.IsPathRooted(relative));
        Assert.Equal(json, File.ReadAllText(Path.Combine(Path.GetDirectoryName(output)!, relative)));
    }

    [Fact]
    public void PortableExportPackagesUiDocPuiJson()
    {
        using var fixture = new Fixture();
        var scene = new Scene { Name = "Courtyard" };
        Assert.DoesNotContain("ui_doc ", fixture.ExportScene(scene));
        const string pui = """{"schemaVersion":2,"name":"hud","root":{"id":"root","type":"Panel","properties":{},"children":[]}}""";
        fixture.WriteAsset("Content/UI/Courtyard.pui.json", pui);
        var output = RuntimeSceneExporter.Export(scene, fixture.ProjectDir, portable: true)!;
        var row = File.ReadLines(output).Single(line => line.StartsWith("ui_doc "));
        var relative = row.Split('"')[1];
        Assert.StartsWith("_assets/", relative);
        Assert.Equal(pui, File.ReadAllText(Path.Combine(Path.GetDirectoryName(output)!, relative)));
    }

    [Fact]
    public void PortableExportRefusesUncopiedReferencedAssetAndCanRetry()
    {
        using var fixture = new Fixture();
        const string json = """{"version":1,"default":"en"}""";
        fixture.WriteAsset("Content/Localization/player-ui.json", json);
        var target = Path.Combine(fixture.Root, "distribution");
        Directory.CreateDirectory(target);
        var scene = new Scene {Name = "Courtyard"};
        var output = Path.Combine(target, "Courtyard.primalrun");
        File.WriteAllText(output, "previous package");
        var assets = Path.Combine(target, "_assets");
        File.WriteAllText(assets, "prevents directory creation");
        var failure = Assert.Throws<IOException>(() =>
            RuntimeSceneExporter.Export(scene, fixture.ProjectDir, portable: true, portableOutputDirectory: target));
        Assert.Contains("player-ui.json", failure.Message);
        Assert.Equal("previous package", File.ReadAllText(output));
        File.Delete(assets);
        Assert.Equal(output, RuntimeSceneExporter.Export(scene, fixture.ProjectDir, portable: true, portableOutputDirectory: target));
        Assert.Contains("player_ui \"_assets/player-ui.json\"", File.ReadAllText(output));
        Assert.Equal(json, File.ReadAllText(Path.Combine(assets, "player-ui.json")));
    }

    [Fact]
    public void ExportLight_PreservesRadianPrefixAndExplicitShadowAndUnits()
    {
        using var fx = new Fixture();
        var scene = new Scene("Lights");
        var entity = new GameEntity("Spot");
        entity.Components.Add(new LightComponent { LightType = LightType.Spot, UmbraAngle = 0.25f,
            PenumbraAngle = 0.5f, CastShadow = false, IsEnabled = true });
        scene.Entities.Add(entity);
        Assert.Contains("light 2 1 1 1 1 10 0.25 0.5 1 v2_rad_half 0 1", fx.ExportScene(scene));
    }

    [Fact]
    public void PointDisplayMeshIsOptIn()
    {
        using var fx = new Fixture();
        var scene = new Scene("Gallery");
        var entity = new GameEntity("Orb");
        var light = new LightComponent { LightType = LightType.Point, CastShadow = true, Photometric = true };
        entity.Components.Add(light);
        scene.Entities.Add(entity);
        Assert.Contains("v2_rad_half 1 1", fx.ExportScene(scene));
        light.UseEntityMeshAsEmitter = true;
        Assert.Contains("v5_point_mesh 1 1", fx.ExportScene(scene));
    }

    [Fact]
    public void RectangleExportsPhysicalShapeAndUnits()
    {
        using var fx = new Fixture();
        var scene = new Scene("Area");
        var entity = new GameEntity("Emitter");
        entity.Components.Add(new LightComponent { LightType = LightType.Rectangle, Intensity = 200,
            WidthMeters = 2.5f, HeightMeters = 1.25f, TwoSided = true, LuminanceNits = true, UseEntityMeshAsEmitter = true });
        scene.Entities.Add(entity);
        Assert.Contains("v4_rect_mesh 1 2.5 1.25 1 1", fx.ExportScene(scene));
    }

    private sealed class Fixture : IDisposable
    {
        public string Root { get; }
        public string ProjectDir { get; }

        public Fixture()
        {
            Root = Path.Combine(Path.GetTempPath(), "PrimalRunExport_" + Guid.NewGuid().ToString("N"));
            ProjectDir = Path.Combine(Root, "MyProject");
            Directory.CreateDirectory(Path.Combine(ProjectDir, "Content", "Assets"));
        }

        /// <summary>资产写完后重扫注册表（Initialize 是全量扫描，先于文件存在调用会得到空表）。</summary>
        public void Rescan() =>
            AssetRegistry.Initialize(Path.Combine(ProjectDir, "Content"), ProjectDir);

        public string WriteAsset(string relativePath, string contents)
        {
            var full = Path.Combine(ProjectDir, relativePath);
            Directory.CreateDirectory(Path.GetDirectoryName(full)!);
            File.WriteAllText(full, contents);
            return full;
        }

        public string WriteAssetBytes(string relativePath)
        {
            var full = Path.Combine(ProjectDir, relativePath);
            Directory.CreateDirectory(Path.GetDirectoryName(full)!);
            File.WriteAllBytes(full, new byte[] { 1, 2, 3, 4 });
            return full;
        }

        public string ExportScene(Scene scene) =>
            File.ReadAllText(RuntimeSceneExporter.Export(scene, ProjectDir)!);

        public void Dispose()
        {
            AssetRegistry.Reset();
            Directory.Delete(Root, recursive: true);
        }
    }

    private static Scene SceneWithMeshEntity(string name, AssetGuid meshGuid, AssetGuid? materialGuid)
    {
        var scene = new Scene("ExportTest");
        var entity = new GameEntity(name);
        entity.Components.Add(new Transform());
        var mesh = new MeshRendererComponent { MeshGuid = meshGuid };
        if (materialGuid.HasValue) mesh.MaterialGuids.Add(materialGuid.Value);
        entity.Components.Add(mesh);
        scene.Entities.Add(entity);
        return scene;
    }

    private static string MaterialGraphJson(string? albedoPath, string? normalPath)
    {
        var nodes = "{\"type\":\"MaterialOutput\",\"x\":360,\"y\":0}";
        var albedo = albedoPath == null
            ? string.Empty
            : $",{{\"type\":\"ConstantTexture\",\"x\":-120,\"y\":-96,\"params\":{{\"asset_path\":\"{albedoPath}\"}}}}";
        var normal = normalPath == null
            ? string.Empty
            : $",{{\"type\":\"ConstantTexture\",\"x\":-120,\"y\":96,\"params\":{{\"asset_path\":\"{normalPath}\"}}}}";
        var connections = "";
        var node = 1;
        if (albedoPath != null) { connections += $"{{\"from_node\":{node},\"from_pin\":0,\"to_node\":0,\"to_pin\":4}}"; node++; }
        if (normalPath != null)
        {
            if (connections.Length > 0) connections += ",";
            connections += $"{{\"from_node\":{node},\"from_pin\":0,\"to_node\":0,\"to_pin\":5}}";
        }
        return $"{{\"nodes\":[{nodes}{albedo}{normal}],\"connections\":[{connections}]}}";
    }

    [Fact]
    public void Export_WritesV2HeaderAndCookedMeshRelativePath()
    {
        using var fx = new Fixture();
        var sidecar = fx.WriteAsset("Content/Assets/lion.model.json", "{}");
        fx.WriteAssetBytes("Content/Assets/lion.mesh");
        fx.Rescan();
        var guid = new AssetGuid(AssetRegistry.Get(sidecar)!.Guid);

        var package = fx.ExportScene(SceneWithMeshEntity("lion", guid, materialGuid: null));

        Assert.StartsWith("# primal-runtime-scene v2", package);
        Assert.Contains("mesh \"Content/Assets/lion.mesh\"", package);
        Assert.DoesNotContain("model.json", package);
    }

    [Fact]
    public void Export_OmitsMeshLineWhenNoCookedArtifactExists()
    {
        using var fx = new Fixture();
        // 只有 sidecar，没有 sibling .mesh、没有 .Primal/Cooked 产物。
        var sidecar = fx.WriteAsset("Content/Assets/broken.model.json", "{}");
        fx.Rescan();
        var guid = new AssetGuid(AssetRegistry.Get(sidecar)!.Guid);

        var package = fx.ExportScene(SceneWithMeshEntity("broken", guid, materialGuid: null));

        Assert.DoesNotContain("mesh \"", package);
    }

    [Fact]
    public void Export_WritesTextureSlotsFromFirstMaterialGraph()
    {
        using var fx = new Fixture();
        fx.WriteAsset("Content/Assets/lion.model.json", "{}");
        fx.WriteAssetBytes("Content/Assets/lion.mesh");
        fx.WriteAssetBytes("Content/Assets/tex/albedo.texture");
        fx.WriteAssetBytes("Content/Assets/tex/normal.texture");
        var material = fx.WriteAsset(
            "Content/Assets/lion.material.json",
            "{\"SchemaVersion\":2,\"Name\":\"lion\",\"Textures\":{}}");
        // MaterialWorldTextureResolver 的图 sidecar 命名：ChangeExtension 到
        // .material.graph.json → "lion.material.material.graph.json"。
        fx.WriteAsset(
            "Content/Assets/lion.material.material.graph.json",
            MaterialGraphJson("Content/Assets/tex/albedo.texture", "Content/Assets/tex/normal.texture"));
        fx.Rescan();

        var scene = new Scene("TexTest");
        var entity = new GameEntity("lion");
        entity.Components.Add(new Transform());
        var meshGuid = new AssetGuid(AssetRegistry.Get(
            Path.Combine(fx.ProjectDir, "Content/Assets/lion.model.json"))!.Guid);
        entity.Components.Add(new MeshRendererComponent
        {
            MeshGuid = meshGuid,
        });
        ((MeshRendererComponent)entity.Components[^1]).MaterialGuids.Add(
            new AssetGuid(AssetRegistry.Get(material)!.Guid));
        scene.Entities.Add(entity);

        var package = fx.ExportScene(scene);

        Assert.Contains("tex 0 \"Content/Assets/tex/albedo.texture\"", package);
        Assert.Contains("tex 1 \"Content/Assets/tex/normal.texture\"", package);
        Assert.DoesNotContain("tex 2", package); // ORM 空洞省行
    }

    [Fact]
    public void PortableModelMaterials_UseProjectTexrAfterMoveAndKeepModelSlotsOnDrop()
    {
        using var fx = new Fixture();
        var sidecar = fx.WriteAsset("Content/panel.model.json", "{}");
        fx.WriteAsset("Content/panel.material.json", "{}");
        var model = new ModelSidecar
        {
            Source = Path.Combine(fx.Root, "removed", "panel.fbx"),
            Materials = [new() { Name = "red", Diffuse = "same.png" }, new() { Name = "blue", Normal = "same.png" }],
            Dependencies = new(1, 0, [new(0, 0, "base.texture"), new(1, 1, "data.texture")]),
        };
        model.Save(sidecar);
        var mesh = fx.WriteAssetBytes("Content/panel.mesh");
        using (var writer = new BinaryWriter(File.Create(mesh)))
        {
            writer.Write(0u); writer.Write(2u);
            foreach (var mat in model.Materials)
                foreach (var text in new[] { mat.Name, mat.Diffuse, mat.Normal })
                {
                    writer.Write(text.Length);
                    writer.Write(System.Text.Encoding.UTF8.GetBytes(text));
                }
        }
        var payload = new NativeEngineBridge.CookedTexturePayload("", [
            1,0,0,0, 1,0,0,0, 4,0,0,0, 4,0,0,0, 255,64,128,255
        ], [], 1,1,1,1,70,0,0,1,0,1,0,0,0,0);
        var albedo = fx.WriteAssetBytes("Content/base.texture");
        var normal = fx.WriteAssetBytes("Content/data.texture");
        TextureTexrWriter.WritePortableRgba8(albedo, payload, true);
        TextureTexrWriter.WritePortableRgba8(normal, payload, false);
        fx.Rescan();
        var scene = SceneWithMeshEntity("panels", new AssetGuid(AssetRegistry.Get(sidecar)!.Guid), null);
        var renderer = scene.Entities[0].GetComponent<MeshRendererComponent>()!;
        WorldEditorViewModel.TryAssignDefaultMaterial(renderer, sidecar);
        Assert.Empty(renderer.MaterialGuids);
        var export = RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true)!;
        var rows = File.ReadAllLines(export).Where(l => l.StartsWith("tex")).ToArray();
        Assert.Equal(2, rows.Length);
        Assert.StartsWith("tex_material 0 0 ", rows[0]);
        Assert.StartsWith("tex_material 1 1 ", rows[1]);
        var direct = RuntimeSceneExporter.Export(scene, fx.ProjectDir)!;
        Assert.Equal(rows, File.ReadAllLines(direct).Where(l => l.StartsWith("tex")));
        Assert.All(rows, row => Assert.True(File.Exists(Path.Combine(Path.GetDirectoryName(direct)!, row.Split('"')[1]))));
        var uploaded = new System.Collections.Generic.List<uint>();
        var editor = new ModelTexturePackage(fx.Root, (p, role, _) =>
        {
            uploaded.Add(p.Format);
            Assert.Equal(64, p.Slices[17]);
            return (ulong)role;
        });
        Assert.Equal(2, editor.Package(mesh, sidecar).Rows.Count);
        Assert.Equal(new uint[] { 29, 28 }, uploaded);
        File.Delete(normal);
        var missing = Assert.Throws<FileNotFoundException>(() => RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true));
        Assert.Equal(normal, missing.FileName);
        Assert.Equal(rows, File.ReadAllLines(export).Where(l => l.StartsWith("tex")));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    public void PortableModelMaterials_KeepLegacySmatAndRejectDamagedTrailer(int version)
    {
        using var fx = new Fixture();
        var mesh = fx.WriteAssetBytes("Content/panel.mesh");
        var model = new ModelSidecar
        {
            Materials = [new() { Name = "panel" }],
            Submeshes = [new() { VertexCount = 3, IndexCount = 3 }]
        };
        var sidecar = fx.WriteAsset("Content/panel.model.json", "{}");
        model.Save(sidecar);
        var material = fx.WriteAsset("Content/custom.material.json", "{}");
        int trailer;
        using (var writer = new BinaryWriter(File.Create(mesh)))
        {
            writer.Write(0u); writer.Write(1u); writer.Write(5u); writer.Write("panel"u8);
            writer.Write(0u); writer.Write(0u);
            writer.Write(1u); writer.Write(0u); writer.Write(1u); // one unnamed group
            WriteTriangle(writer, 0);
            trailer = (int)writer.BaseStream.Position;
            writer.Write(version); writer.Write(1u);
            writer.Write(new byte[32]);
            if (version == 2) writer.Write(0u);
            writer.Write("SMAT"u8); writer.Write(version == 1 ? 48 : 52);
        }
        Assert.Null(CookedSurfacePackage.Package(mesh, mesh, fx.Root, model));
        fx.Rescan();
        var scene = SceneWithMeshEntity("panel", new AssetGuid(AssetRegistry.Get(sidecar)!.Guid),
            new AssetGuid(AssetRegistry.Get(material)!.Guid));
        string Export() => RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true)!;
        var data = File.ReadAllBytes(mesh);
        File.WriteAllBytes(mesh, data[..trailer]); // genuinely bare legacy scene
        var exported = Export();
        var before = File.ReadAllBytes(exported);
        File.WriteAllBytes(mesh, data[..^1]);
        Assert.Throws<InvalidDataException>(() => CookedSurfacePackage.Package(mesh, mesh, fx.Root, model));
        Assert.Throws<InvalidDataException>(Export);
        Assert.Equal(before, File.ReadAllBytes(exported));
        data[trailer] = 3;
        File.WriteAllBytes(mesh, data);
        Assert.Throws<InvalidDataException>(() => CookedSurfacePackage.Package(mesh, mesh, fx.Root, model));
        model.Dependencies = new(1, version, []);
        File.WriteAllBytes(mesh, data[..^1]);
        Assert.Throws<InvalidDataException>(() => CookedSurfacePackage.Package(mesh, mesh, fx.Root, model));
    }

    private static void WriteTriangle(BinaryWriter w, uint materialIndex)
    {
        w.Write(0u); w.Write(0u); w.Write(materialIndex);
        w.Write(0u); w.Write(0u); w.Write(3u); w.Write(2u); w.Write(3u); w.Write(-1f);
        foreach (var v in new[] { 0f,0f,0f, 1f,0f,0f, 0f,1f,0f }) w.Write(v);
        w.Write((ushort)0); w.Write((ushort)1); w.Write((ushort)2);
        w.Write("MSHL"u8); w.Write(new byte[12]);
        w.Write("SDF "u8); w.Write(new byte[48]);
    }

    [Fact]
    public void PortableModelMaterials_KeepSparseOverridesAndSeparateSameNamedImages()
    {
        using var fx = new Fixture();
        var sidecar = fx.WriteAsset("Content/model.model.json", "{}");
        fx.WriteAssetBytes("Content/model.mesh");
        foreach (var name in new[] { "red", "blue" })
        {
            fx.WriteAsset($"Content/{name}.material.json", "{}");
            fx.WriteAsset($"Content/{name}.material.material.graph.json", MaterialGraphJson($"Content/{name}/paint.texture", null));
            fx.WriteAsset($"Content/{name}/paint.texture", name);
        }
        fx.Rescan();
        AssetGuid Material(string name) => new(AssetRegistry.Get(Path.Combine(fx.ProjectDir, $"Content/{name}.material.json"))!.Guid);
        var scene = SceneWithMeshEntity("panels", new AssetGuid(AssetRegistry.Get(sidecar)!.Guid), Material("red"));
        var mesh = scene.Entities[0].GetComponent<MeshRendererComponent>()!;
        mesh.MaterialGuids.Add(default);
        mesh.MaterialGuids.Add(Material("blue"));
        var old = Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS");
        try
        {
            Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", "1");
            var path = RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true)!;
            var rows = File.ReadAllLines(path).Where(l => l.StartsWith("tex")).ToArray();
            Assert.Equal(2, rows.Length);
            Assert.StartsWith("tex_material 0 0 \"_assets/", rows[0]);
            Assert.StartsWith("tex_material 2 0 \"_assets/", rows[1]);
            Assert.Equal(new[] { "red", "blue" }, rows.Select(row =>
                File.ReadAllText(Path.Combine(Path.GetDirectoryName(path)!, row.Split('"')[1]))));
            Assert.Contains("tex 0 \"Content/red/paint.texture\"", fx.ExportScene(scene));
        }
        finally { Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", old); }
    }

    [Fact]
    public void SplitPlayPrimitivePreservesItsOriginalMaterialKey()
    {
        using var fx = new Fixture();
        var path = fx.WriteAsset("Content/group.model.json", "{}");
        var model = new ModelSidecar { Source = "scene.model", Mesh = "group.mesh" };
        model.Materials.Add(new ModelMaterialEntry { Name = "plain" });
        model.Submeshes.Add(new ModelSubmeshEntry { MaterialIndex = 12, VertexCount = 3, IndexCount = 3 });
        model.Save(path);
        var mesh = fx.WriteAssetBytes("Content/group.mesh");
        using (var w = new BinaryWriter(File.Create(mesh)))
        {
            // Single LOD, one triangle, no meshlets or distance field.
            w.Write(1u); w.Write(-1f); w.Write(1u); w.Write(0u);
            WriteTriangle(w, 12);
            w.BaseStream.Position = 12;
            w.Write((uint)(w.BaseStream.Length - 16));
        }
        var result = new ModelTexturePackage(fx.ProjectDir).Package(mesh, path);
        Assert.Null(result.Mesh);
        Assert.Empty(result.Rows);

        // The keyed texture row is local to the split asset. The mesh still
        // carries the source index, which must agree with the sidecar.
        model.Materials[0].Diffuse = "base.png";
        var original = File.ReadAllBytes(mesh);
        Assert.Null(CookedSurfacePackage.Package(mesh, path, fx.ProjectDir, model));
        Assert.Equal(original, File.ReadAllBytes(mesh));
        model.Submeshes[0].MaterialIndex = 0;
        Assert.Throws<InvalidDataException>(() => CookedSurfacePackage.Package(mesh, path, fx.ProjectDir, model));
    }

    [Fact]
    public void PortableModelMaterials_RejectStaleSidecarAndMissingSourceWithoutReplacingScene()
    {
        using var fx = new Fixture();
        var sidecar = fx.WriteAsset("Content/model.model.json", "{}");
        var model = new ModelSidecar { Source = "source/model.fbx" };
        model.Materials.Add(new ModelMaterialEntry { Name = "stale", Normal = "maps\\n.dds" });
        model.Save(sidecar);
        var mesh = fx.WriteAssetBytes("Content/model.mesh");
        using (var writer = new BinaryWriter(File.Create(mesh)))
        {
            writer.Write(0u); // scene name
            writer.Write(1u); // one header material, no SMAT
            writer.Write(4u);
            writer.Write("wall"u8);
            writer.Write(0u);
            writer.Write(10u);
            writer.Write("maps\\n.dds"u8);
        }
        fx.Rescan();
        var scene = SceneWithMeshEntity("wall", new AssetGuid(AssetRegistry.Get(sidecar)!.Guid), null);
        string Export() => RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true)!;
        var old = Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS");
        try
        {
            Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", null);
            var path = Export();
            var before = File.ReadAllText(path);
            Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", "1");
            Assert.Contains("material 0", Assert.Throws<InvalidDataException>(Export).Message);
            model.Materials[0].Name = "wall";
            model.Save(sidecar);
            var error = Assert.Throws<FileNotFoundException>(Export);
            Assert.Equal(Path.Combine(fx.ProjectDir, "Content", "source", "maps", "n.dds"), error.FileName);
            Assert.Equal(before, File.ReadAllText(path));
        }
        finally { Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", old); }
    }

    [Fact]
    public void Export_WritesScriptAndParamLines()
    {
        using var fx = new Fixture();
        fx.WriteAsset("Content/Assets/plain.model.json", "{}");
        fx.WriteAssetBytes("Content/Assets/plain.mesh");
        var scriptPath = fx.WriteAsset("Content/Scripts/rotate.lua", "return {}");
        fx.Rescan();
        var meshGuid = new AssetGuid(AssetRegistry.Get(
            Path.Combine(fx.ProjectDir, "Content/Assets/plain.model.json"))!.Guid);
        var scriptGuid = new AssetGuid(AssetRegistry.Get(scriptPath)!.Guid);

        var scene = new Scene("ScriptTest");
        var entity = new GameEntity("spinner");
        entity.Components.Add(new Transform());
        entity.Components.Add(new MeshRendererComponent { MeshGuid = meshGuid });
        var lua = new PrimalEditor_Avalonia.Components.LuaScriptComponent
        {
            ScriptAssetGuid = scriptGuid,
            ScriptName = "rotate.lua",
        };
        lua.Parameters["speed"] = "0.8";
        lua.Parameters["bad key"] = "rejected";
        entity.Components.Add(lua);
        scene.Entities.Add(entity);

        var package = fx.ExportScene(scene);

        Assert.Contains("script \"Content/Scripts/rotate.lua\"", package);
        Assert.Contains("param speed \"0.8\"", package);
        Assert.DoesNotContain("param bad key", package); // 含空格键被拒
    }

    [Fact]
    public void Export_OmitsTexLinesWithoutMaterial()
    {
        using var fx = new Fixture();
        var sidecar = fx.WriteAsset("Content/Assets/plain.model.json", "{}");
        fx.WriteAssetBytes("Content/Assets/plain.mesh");
        fx.Rescan();
        var guid = new AssetGuid(AssetRegistry.Get(sidecar)!.Guid);

        var package = fx.ExportScene(SceneWithMeshEntity("plain", guid, materialGuid: null));

        Assert.DoesNotContain("tex ", package);
    }

    [Fact]
    public void Export_FallsBackToAbsolutePathForAssetsOutsideProjectRoot()
    {
        using var fx = new Fixture();
        // 材质图引用项目根之外的绝对纹理路径 → tex 行回退绝对路径。
        var outside = Path.Combine(Path.GetTempPath(), "PrimalRunOutside_" + Guid.NewGuid().ToString("N") + ".texture");
        File.WriteAllBytes(outside, new byte[] { 1 });
        try
        {
            fx.WriteAsset("Content/Assets/abs.model.json", "{}");
            fx.WriteAssetBytes("Content/Assets/abs.mesh");
            var material = fx.WriteAsset(
                "Content/Assets/abs.material.json",
                "{\"SchemaVersion\":2,\"Name\":\"abs\",\"Textures\":{}}");
            fx.WriteAsset(
                "Content/Assets/abs.material.material.graph.json",
                MaterialGraphJson(outside.Replace("\\", "/"), null));
            fx.Rescan();
            var meshGuid = new AssetGuid(AssetRegistry.Get(
                Path.Combine(fx.ProjectDir, "Content/Assets/abs.model.json"))!.Guid);
            var scene = new Scene("AbsTest");
            var entity = new GameEntity("abs");
            entity.Components.Add(new Transform());
            var mesh = new MeshRendererComponent { MeshGuid = meshGuid };
            mesh.MaterialGuids.Add(new AssetGuid(AssetRegistry.Get(material)!.Guid));
            entity.Components.Add(mesh);
            scene.Entities.Add(entity);

            var package = fx.ExportScene(scene);

            Assert.Contains($"tex 0 \"{outside.Replace("\\", "/")}\"", package);
        }
        finally
        {
            File.Delete(outside);
        }
    }

    // ---- release S1：builtin 行 + portable 可搬移包 ----

    [Fact]
    public void Export_WritesColliderAndRigidbodyLines()
    {
        using var fx = new Fixture();
        fx.Rescan();

        var scene = new Scene("PhysTest");
        var entity = new GameEntity("faller");
        entity.Components.Add(new Transform());
        entity.Components.Add(new MeshRendererComponent { BuiltinMesh = BuiltinMeshKind.Box });
        entity.Components.Add(new ColliderComponent
        {
            Shape = ColliderShape.Box,
            HalfX = 0.5f, HalfY = 0.5f, HalfZ = 0.5f,
            IsTrigger = false,
            Layer = 3,
        });
        entity.Components.Add(new RigidBodyComponent
        {
            Mode = RigidBodyMode.Dynamic,
            Mass = 2.5f, Restitution = 0.1f, Friction = 0.6f,
            VelocityX = 0f, VelocityY = -1f, VelocityZ = 0f,
        });
        scene.Entities.Add(entity);

        var package = fx.ExportScene(scene);

        Assert.Contains("collider 0 0.5 0.5 0.5 0 0 0 0 3", package);
        Assert.Contains("rigidbody 1 2.5 0.1 0.6 0 -1 0", package);
    }

    [Fact]
    public void Export_WritesSoftBodyLine()
    {
        using var fx = new Fixture();
        fx.Rescan();

        var scene = new Scene("SoftTest");
        var entity = new GameEntity("banner");
        entity.Components.Add(new Transform());
        entity.Components.Add(SoftBodyComponent.FromPreset("hanging_sheet"));
        var soft = entity.GetComponent<SoftBodyComponent>()!;
        soft.WindWorldMpsZ = 3f;
        soft.Iterations = 7;
        scene.Entities.Add(entity);

        var package = fx.ExportScene(scene);

        Assert.Contains("softbody 9 9 0.8 0.8 0.3 0 1 0.1 0.2 0.005 1 7 0 0 3", package);
        Assert.Contains("soft_fallback 0", package);
    }

    [Fact]
    public void Export_WritesSoftFallbackReplayMarker()
    {
        using var fx = new Fixture();
        var scene = new Scene("SoftReplay");
        var entity = new GameEntity("banner");
        entity.Components.Add(new Transform());
        entity.Components.Add(SoftBodyComponent.FromPreset("hanging_sheet"));
        entity.GetComponent<SoftBodyComponent>()!.FallbackPolicy = 2;
        scene.Entities.Add(entity);
        var package = fx.ExportScene(scene);
        Assert.Contains("soft_fallback 2", package);
    }

    [Fact]
    public void Export_BadSoftBodyTopology_DoesNotOverwriteExistingPackage()
    {
        // A04: bad SoftBody package must not overwrite the prior primalrun.
        using var fx = new Fixture();
        var scene = new Scene("SoftBad");
        var entity = new GameEntity("banner");
        entity.Components.Add(new Transform());
        entity.Components.Add(SoftBodyComponent.FromPreset("hanging_sheet"));
        scene.Entities.Add(entity);

        var good = fx.ExportScene(scene);
        var path = Path.Combine(fx.ProjectDir, ".Primal", "runtime", "active.primalrun");
        Assert.True(File.Exists(path));
        var previous = File.ReadAllText(path);
        Assert.Contains("softbody", previous);

        var soft = entity.GetComponent<SoftBodyComponent>()!;
        soft.Nx = 1;
        soft.Preset = "custom";
        var failure = Assert.Throws<InvalidDataException>(() => fx.ExportScene(scene));
        Assert.Contains("SoftBody export refused", failure.Message);
        Assert.Contains("nx/ny", failure.Message);
        Assert.Equal(previous, File.ReadAllText(path));
        Assert.Equal(good, previous);
    }

    [Fact]
    public void Export_WritesAudioLine()
    {
        using var fx = new Fixture();
        var audioPath = fx.WriteAssetBytes("Content/Audio/beep.wav");
        fx.Rescan();
        var audioGuid = new AssetGuid(AssetRegistry.Get(audioPath)!.Guid);

        var scene = new Scene("AudioTest");
        var entity = new GameEntity("speaker");
        entity.Components.Add(new Transform());
        entity.Components.Add(new AudioSourceComponent
        {
            AudioAssetGuid = audioGuid,
            Volume = 0.8f,
            Loop = true,
            AutoPlay = true,
        });
        scene.Entities.Add(entity);

        var package = fx.ExportScene(scene);

        Assert.Contains($"audio \"Content/Audio/beep.wav\" 0.8 1 1", package);
    }

    [Fact]
    public void Export_WritesBuiltinLineForBuiltinMeshEntity()
    {
        using var fx = new Fixture();
        fx.Rescan();

        var scene = new Scene("BuiltinTest");
        var entity = new GameEntity("cube");
        entity.Components.Add(new Transform());
        entity.Components.Add(new MeshRendererComponent { BuiltinMesh = BuiltinMeshKind.Box });
        scene.Entities.Add(entity);

        var package = fx.ExportScene(scene);

        Assert.Contains("builtin box", package);
        Assert.DoesNotContain("mesh \"", package); // 无资产行
    }

    [Fact]
    public void Export_Portable_CopiesAssetsAndRewritesPaths()
    {
        using var fx = new Fixture();
        var sidecar = fx.WriteAsset("Content/Assets/plain.model.json", "{}");
        fx.WriteAssetBytes("Content/Assets/plain.mesh");
        fx.WriteAsset("Content/Assets/tex/albedo.texture", new string('a', 16));
        var scriptPath = fx.WriteAsset("Content/Scripts/rotate.lua", "return {}");
        fx.WriteAsset(
            "Content/Assets/tex/plain.material.material.graph.json",
            MaterialGraphJson("Content/Assets/tex/albedo.texture", null));
        var material = fx.WriteAsset(
            "Content/Assets/tex/plain.material.json",
            "{\"SchemaVersion\":2,\"Name\":\"plain\",\"Textures\":{}}");
        fx.Rescan();
        var meshGuid = new AssetGuid(AssetRegistry.Get(sidecar)!.Guid);
        var scriptGuid = new AssetGuid(AssetRegistry.Get(scriptPath)!.Guid);

        var scene = new Scene("PortableTest");
        var entity = new GameEntity("spinner");
        entity.Components.Add(new Transform());
        var mesh = new MeshRendererComponent { MeshGuid = meshGuid };
        mesh.MaterialGuids.Add(new AssetGuid(AssetRegistry.Get(material)!.Guid));
        entity.Components.Add(mesh);
        var lua = new PrimalEditor_Avalonia.Components.LuaScriptComponent
        {
            ScriptAssetGuid = scriptGuid,
            ScriptName = "rotate.lua",
        };
        entity.Components.Add(lua);
        scene.Entities.Add(entity);

        var path = RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true)!;
        var package = File.ReadAllText(path);
        var packageDir = Path.GetDirectoryName(path)!;
        var assetsDir = Path.Combine(packageDir, RuntimeSceneExporter.PortableAssetsDirName);

        // 行内路径全部包相对（_assets/…），无项目相对/绝对残留
        Assert.Contains("mesh \"_assets/", package);
        Assert.Contains("tex 0 \"_assets/", package);
        Assert.Contains("script \"_assets/", package);
        Assert.DoesNotContain("Content/Assets", package);
        Assert.DoesNotContain("Content/Scripts", package);

        // 副本真实落地且内容一致；目录自包含（脚本+mesh+texture）
        var copied = Directory.GetFiles(assetsDir).Select(Path.GetFileName).ToArray();
        Assert.Contains("plain.mesh", copied);
        Assert.Contains("rotate.lua", copied);
        Assert.Contains("albedo.texture", copied);
        Assert.Equal(
            new string('a', 16),
            File.ReadAllText(Path.Combine(assetsDir, "albedo.texture")));

        // 同一资产二次导出复用副本（路径稳定，重跑可增量覆盖）
        var path2 = RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true)!;
        Assert.Equal(path, path2);
        Assert.Equal(package, File.ReadAllText(path2));
    }

    [Fact]
    public void Export_WritesGameplayStateMachineAndTriggerLines()
    {
        // gameplay S1：sm* 行契约——机器块（statemachine/smstate/smtrans/
        // smguard/smend）+ 独立触发器行；manual 边第 4 token；事件空写 "-"。
        using var fixture = new Fixture();
        var scene = new Scene("GameplayExport");
        var entity = new GameEntity("Door");
        entity.Components.Add(new Transform());
        entity.Components.Add(new GameplayRulesComponent
        {
            InitialState = "closed",
            States = { "closed", "open" },
            Transitions =
            {
                new GameplayTransition { From = "closed", To = "open", Event = "door.opened", Manual = true },
                new GameplayTransition
                {
                    From = "open", To = "closed", Event = "",
                    Guards = { new GameplayPredicate { Kind = "dist", Op = "gte", EntityA = "Player", EntityB = "Button", Value = 5f } },
                },
            },
            Triggers =
            {
                new GameplayTrigger
                {
                    Event = "button.near", Mode = "refire",
                    Predicate = new GameplayPredicate { Kind = "dist", Op = "lt", EntityA = "self", EntityB = "Player", Value = 2f },
                },
            },
        });
        scene.Entities.Add(entity);

        var pkg = fixture.ExportScene(scene);

        Assert.Contains("statemachine closed", pkg, StringComparison.Ordinal);
        Assert.Contains("smstate closed", pkg, StringComparison.Ordinal);
        Assert.Contains("smstate open", pkg, StringComparison.Ordinal);
        Assert.Contains("smtrans closed open door.opened manual", pkg, StringComparison.Ordinal);
        Assert.Contains("smtrans open closed -", pkg, StringComparison.Ordinal);
        Assert.Contains("smguard 1 dist Player Button gte 5", pkg, StringComparison.Ordinal);
        Assert.Contains("smend", pkg, StringComparison.Ordinal);
        Assert.Contains("smtrigger refire button.near dist self Player lt 2", pkg, StringComparison.Ordinal);
        // smtrigger 在机器块外（smend 之后）——Player 解析期块状态约束
        Assert.True(pkg.IndexOf("smend", StringComparison.Ordinal) < pkg.IndexOf("smtrigger", StringComparison.Ordinal));
    }

    [Fact]
    public void Export_GameplayInvalidNamesSkippedWithMachineBlockIntact()
    {
        // 含空格状态名跳过；初始态不在 States 时整段机器不导出（Player 侧
        // End 校验会拒绝——导出器提前挡）。
        using var fixture = new Fixture();
        var scene = new Scene("GameplayBad");
        var entity = new GameEntity("Odd");
        entity.Components.Add(new Transform());
        entity.Components.Add(new GameplayRulesComponent
        {
            InitialState = "nope",
            States = { "a", "b" },
            Triggers =
            {
                new GameplayTrigger
                {
                    Event = "still.there", Mode = "once",
                    Predicate = new GameplayPredicate { Kind = "timer", Op = "gte", Value = 1f },
                },
            },
        });
        scene.Entities.Add(entity);

        var pkg = fixture.ExportScene(scene);

        Assert.DoesNotContain("statemachine", pkg, StringComparison.Ordinal);
        Assert.Contains("smtrigger once still.there timer gte 1", pkg, StringComparison.Ordinal);
    }

    [Fact]
    public void Export_Portable_NameCollisionGetsDistinctCopies()
    {
        using var fx = new Fixture();
        // 两个不同内容的同名 albedo.texture（不同目录）
        fx.WriteAsset("Content/A/Plain.model.json", "{}");
        fx.WriteAssetBytes("Content/A/Plain.mesh");
        fx.WriteAsset("Content/A/m/albedo.texture", new string('x', 8));
        fx.WriteAsset("Content/B/m/albedo.texture", new string('y', 8));
        fx.WriteAsset("Content/A/t.material.json", "{\"SchemaVersion\":2,\"Name\":\"a\",\"Textures\":{}}");
        fx.WriteAsset("Content/B/t.material.json", "{\"SchemaVersion\":2,\"Name\":\"b\",\"Textures\":{}}");
        fx.WriteAsset("Content/A/t.material.material.graph.json", MaterialGraphJson("Content/A/m/albedo.texture", null));
        fx.WriteAsset("Content/B/t.material.material.graph.json", MaterialGraphJson("Content/B/m/albedo.texture", null));
        fx.Rescan();
        // 共用同一 cooked mesh（A），只有材质/纹理不同——碰撞场景只针对 texture。
        var meshGuid = new AssetGuid(AssetRegistry.Get(Path.Combine(fx.ProjectDir, "Content/A/Plain.model.json"))!.Guid);

        var scene = new Scene("CollisionTest");
        foreach (var dir in new[] { "A", "B" })
        {
            var entity = new GameEntity(dir);
            entity.Components.Add(new Transform());
            var mesh = new MeshRendererComponent { MeshGuid = meshGuid };
            mesh.MaterialGuids.Add(new AssetGuid(AssetRegistry.Get(Path.Combine(fx.ProjectDir, $"Content/{dir}/t.material.json"))!.Guid));
            entity.Components.Add(mesh);
            scene.Entities.Add(entity);
        }

        var path = RuntimeSceneExporter.Export(scene, fx.ProjectDir, portable: true)!;
        var package = File.ReadAllText(path);

        // 两个 tex 0 行指向不同的 _assets 副本（同名不互相覆盖）
        var texLines = package.Split('\n').Where(l => l.StartsWith("tex 0 ")).ToArray();
        Assert.Equal(2, texLines.Length);
        Assert.NotEqual(texLines[0], texLines[1]);
        var assetsDir = Path.Combine(Path.GetDirectoryName(path)!, RuntimeSceneExporter.PortableAssetsDirName);
        Assert.Equal(2, Directory.GetFiles(assetsDir, "albedo*.texture").Length);
    }
}
