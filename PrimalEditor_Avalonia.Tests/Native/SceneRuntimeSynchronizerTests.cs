using System;
using System.Collections.Generic;
using System.IO;
using System.Text.Json;
using System.Linq;
using PrimalEditor_Avalonia.Components;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Entities;
using PrimalEditor_Avalonia.Sequence;
using PrimalEditor_Avalonia.GameProject;
using PrimalEditor_Avalonia.GameProject.Identifiers;
using PrimalEditor_Avalonia.Native;
using Xunit;

namespace PrimalEditor_Avalonia.Tests.Native;

[Collection("AssetRegistry")]
public sealed class SceneRuntimeSynchronizerTests
{
    private sealed class FakeBridge : INativeEngineBridgeLike
    {
        public bool IsLoaded { get; init; }
        public uint NextEntityId { get; set; } = 1;
        public uint NextMaterialId { get; set; } = 100;
		public ulong MeshContentId { get; set; } = 0xABCDUL;
        public HashSet<uint> Alive { get; } = new();
        public List<string> Calls { get; } = new();
        public Func<string, ulong>? TextureImport { get; set; }
        public List<(uint[] Slots, ulong[] Ids)> MaterialBindings { get; } = new();
        public (uint Albedo, uint Normal, uint Orm) ReservedLayers { get; private set; }
        public ulong PublishEditorWorld(uint[] entities) => 1;
        public bool BeginWorldMaterials(uint albedo, uint normal, uint orm)
        {
            ReservedLayers = (albedo, normal, orm);
            return true;
        }
        public ulong ImportCookedTexture(string path) => TextureImport?.Invoke(path) ?? NativeEngineBridge.InvalidContentId;
        public bool SetEntityMeshMaterialTextures(uint entityId, ulong geometryContentId, uint[] slots, ulong[] textureIds)
        {
            MaterialBindings.Add((slots, textureIds));
            return true;
        }
        public List<(uint Entity, string Skeleton, string Clip, int Index)> Animations { get; } = new();

        public bool AddEntityAnimation(uint entityId, AnimationPlayerComponent player, string skeletonPath, string clipPath)
        {
            Animations.Add((entityId, skeletonPath, clipPath, player.ClipIndex));
            return true;
        }

        public uint CreateEntity(float x, float y, float z)
        {
            Calls.Add($"create({x:0.##},{y:0.##},{z:0.##})");
            var id = NextEntityId++;
            Alive.Add(id);
            return id;
        }

        public void DestroyEntity(uint entityId)
        {
            Calls.Add($"destroy({entityId})");
            Alive.Remove(entityId);
        }

        public void SetEntityTransform(uint entityId, float[] position, float[] rotation, float[] scale)
        {
            Calls.Add($"transform({entityId},{position[0]:0.##},{position[1]:0.##},{position[2]:0.##})");
        }

        public uint AddEntityLight(uint entityId, PrimalEditor_Avalonia.Components.LightComponent light)
        {
            Calls.Add($"light({entityId},{(uint)light.LightType})");
            return entityId;
        }
        public bool ParticleEnsureSystems() { Calls.Add("particle.ensure"); return true; }
        public uint ParticleEmitterConfigSize() { return 304; }
        public uint EmitterCreateForEntity(uint entityId, byte[] config) { Calls.Add($"particle.create({entityId})"); return 7; }
        public bool EmitterRemoveFromEntity(uint entityId) { Calls.Add($"particle.remove({entityId})"); return true; }
        public bool EmitterSetSpawnRate(uint entityId, float rate) { Calls.Add($"particle.spawn({entityId},{rate})"); return true; }
        public string? ParticlePresetList() { return "fire"; }
        public bool ParticlePresetApplyToConfig(string name, byte[] config) { Calls.Add($"particle.preset({name})"); return true; }

        public uint AddEntityCamera(uint entityId, uint projectionType, float fieldOfView, float aspectRatio, float nearZ, float farZ, float[] upVector)
        {
            Calls.Add($"camera({entityId})");
            return entityId;
        }

        // === 物理组件（M2-D，测试桩） ===
        public uint AddEntityCollider(uint entityId, uint shape, float[] halfExtents, float[] offset, bool isTrigger, uint layer)
        {
            Calls.Add($"collider({entityId})");
            return 1;
        }

        public uint RemoveEntityCollider(uint entityId)
        {
            Calls.Add($"collider-remove({entityId})");
            return 1;
        }

        public uint AddEntityRigidBody(uint entityId, uint mode, float mass, float restitution, float friction, float[] velocity)
        {
            Calls.Add($"rigidbody({entityId})");
            return 1;
        }

        public uint RemoveEntityRigidBody(uint entityId)
        {
            Calls.Add($"rigidbody-remove({entityId})");
            return 1;
        }

        public bool EntityHasCollider(uint entityId) => true;
        public bool EntityHasRigidBody(uint entityId) => true;

        public ulong ImportMesh(string cookedPath)
        {
            Calls.Add($"importMesh({cookedPath})");
			return MeshContentId;
        }

        public uint CreateMaterial(AssetGuid shaderGuid)
        {
            Calls.Add($"material({shaderGuid})");
            return NextMaterialId++;
        }

        public void SetEntityMesh(uint entityId, ulong geometryContentId, uint[] materialRuntimeIds, uint materialCount)
        {
            Calls.Add($"setMesh({entityId},{materialCount})");
        }

        public void UnbindEntityMesh(uint entityId) => Calls.Add($"unbindMesh({entityId})");

        public ulong CreateDefaultMaterial()
        {
            Calls.Add("createDefaultMaterial");
            return 0xFEEDFACEUL;
        }

        public ulong ProceduralMeshCreate(uint meshType, float[] parameters)
        {
            Calls.Add($"proceduralCreate({meshType})");
            return 0xBEEFCAFEUL;
        }

        public void ApplyMaterialGraph(uint entityId, uint graphId)
        {
            Calls.Add($"applyMaterialGraph({entityId},{graphId})");
        }

        public HashSet<uint> GraphClears { get; } = new();
        public bool SetEntityMaterialGraph(uint entityId, string json)
        {
            Calls.Add($"setEntityMaterialGraph({entityId},{json.Length})");
            return true;
        }
        void INativeEngineBridgeLike.ClearEntityMaterialGraph(uint entityId) => GraphClears.Add(entityId);

        public void ProceduralMeshDestroy(ulong contentId)
        {
            Calls.Add($"proceduralDestroy({contentId})");
        }
    }

    private static (SceneRuntimeSynchronizer synchronizer, RuntimeEntityMap entities, RuntimeAssetMap assets, RuntimeMaterialMap materials, FakeBridge bridge) Build(bool loaded = true)
    {
        var bridge = new FakeBridge { IsLoaded = loaded };
        var entities = new RuntimeEntityMap();
        var assets = new RuntimeAssetMap();
        var materials = new RuntimeMaterialMap();
        return (new SceneRuntimeSynchronizer(bridge, entities, assets, materials), entities, assets, materials, bridge);
    }

    private sealed class SponzaFactAttribute : FactAttribute
    {
        public SponzaFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_PROJECT") == null)
                Skip = "Requires a cooked Sponza project and an isolated native test process per backend.";
        }
    }

    private static void RunSponza(Action<SceneRuntimeSynchronizer, NativeEngineBridgeAdapter, Project> check,
        RuntimeEntityMap? entities = null) =>
        RunNativeProject(Path.Combine(Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_PROJECT")!, "Sponza.primal"),
            check, entities, Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_PHASE") is
                "route" or "passage" or "recovery" or "look-through-recovery" or "history-recovery" or "history-missing");

    private static void RunNativeProject(string projectFile,
        Action<SceneRuntimeSynchronizer, NativeEngineBridgeAdapter, Project> check, RuntimeEntityMap? entities, bool wide)
    {
        var project = Path.GetDirectoryName(Path.GetFullPath(projectFile))!;
        var engine = Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_ENGINE");
        Assert.True(File.Exists(engine), $"Missing PRIMAL_PLAY_TEST_ENGINE library: {engine}");
        var backend = Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_BACKEND") switch
        {
            "metal" => NativeEngineBridge.RHIPlatformMetal,
            "vulkan" => NativeEngineBridge.RHIPlatformVulkan,
            "d3d12" => NativeEngineBridge.RHIPlatformD3D12,
            _ => throw new ArgumentException("Set PRIMAL_PLAY_TEST_BACKEND to metal, vulkan or d3d12.")
        };
        var bridge = new NativeEngineBridgeAdapter();
        var sync = new SceneRuntimeSynchronizer(bridge, entities ?? new(), new(), new());
        Assert.True(NativeEngineBridge.LoadEngine(engine), NativeEngineBridge.LoadError);
        try
        {
            Assert.True(NativeEngineBridge.InitializeAssetSystem());
            Assert.True(NativeEngineBridge.InitializeEngine(backend));
            if (wide)
                NativeEngineBridge.SetPipelineViewportSize(RouteWidth, RouteHeight);
            else
                NativeEngineBridge.SetPipelineViewportSize(320, 240);
            Assert.NotEqual(0u, NativeEngineBridge.CreateEditorRenderPipeline(NativeEngineBridge.GetEngineDeviceHandle()));
            AssetRegistry.Initialize(Path.Combine(project, "Content"), project);
            var loaded = Serializer.LoadProject(projectFile);
            Assert.NotNull(loaded);
            Serializer.LoadProjectScenes(loaded);
            check(sync, bridge, loaded);
        }
        finally
        {
            sync.Teardown();
            NativeEngineBridge.FlushGPU();
            NativeEngineBridge.DestroyStandardRenderPipeline();
            NativeEngineBridge.ShutdownAssetSystem();
            NativeEngineBridge.ShutdownEngine();
            AssetRegistry.Reset();
        }
    }

    private sealed class ModelSlotsFactAttribute : FactAttribute
    {
        public ModelSlotsFactAttribute()
        {
            if (Environment.GetEnvironmentVariable("PRIMAL_EDITOR_MODEL_PROJECT") == null)
                Skip = "Requires an isolated copy of a model project and one native test process per backend.";
        }
    }

    [ModelSlotsFact]
    public void NativeEditorModelSlots()
    {
        Assert.Equal("1", Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS"));
        var checkPanel = Environment.GetEnvironmentVariable("PRIMAL_EDITOR_PANEL_CHECK") == "1";
        var output = Directory.CreateDirectory(Environment.GetEnvironmentVariable("PRIMAL_PLAY_ROUTE_OUTPUT")!).FullName;
        var entities = new RuntimeEntityMap();
        RunNativeProject(Environment.GetEnvironmentVariable("PRIMAL_EDITOR_MODEL_PROJECT")!, (sync, bridge, project) =>
        {
            var scene = project.ActiveScene!;
            NativeEngineBridge.PipelineApplyModePreset(3);
            NativeEngineBridge.PipelineSetEditorMode(false);
            Assert.True(sync.Sync(scene));
            var generation = sync.NativeWorldGeneration(scene);
            Assert.NotEqual(0ul, generation);
            var live = RuntimeSceneExporter.Enumerate(scene.Entities).Where(e => e.IsEnabled).ToArray();
            var models = live.Where(e => e.GetComponent<MeshRendererComponent>() is { } renderer &&
                AssetRegistry.GetByGuid(renderer.MeshGuid.Value)?.FullPath.EndsWith(".model.json",
                    StringComparison.OrdinalIgnoreCase) == true).ToArray();
            Assert.NotEmpty(models);
            foreach (var model in models)
            {
                Assert.Empty(model.GetComponent<MeshRendererComponent>()!.MaterialGuids);
                Assert.NotNull(bridge.TryGetRenderMeshEntityId(entities.GetEntityId(model.EntityGuid)!.Value));
            }

            // The viewport camera occupies the authored camera's position.
            // Hide editor-only helpers exactly as in Play, without hiding any model.
            sync.HideEditorHelpersForPlay();
            var observer = live.Where(e => e.GetComponent<CameraComponent>() != null)
                .OrderByDescending(e => e.EntityGuid.Value == scene.Environment.MainCameraEntityGuid).FirstOrDefault();
            var lens = observer?.GetComponent<CameraComponent>();
            var pose = observer?.GetTransform();
            if (observer == null)
            {
                // Camera-less worlds use the same framing as FramePlayerStart, looking along local +Z.
                var start = live.First(e => e.Parent == null && e.GetComponent<PrefabInstanceComponent>() == null &&
                    e.GetComponent<EntityMetadata>()?.Tags.Contains(SceneDefaults.PlayerInitTag) == true).GetTransform()!;
                const float pitch = .065f, height = 1.8f;
                var frameSlope = .76f * MathF.Tan(MathF.PI / 6f);
                var distance = height / frameSlope - 1f;
                var rise = height * 1.11f + MathF.Sin(pitch) * distance;
                pose = new Transform
                {
                    PositionX = start.PositionX - MathF.Cos(pitch) * MathF.Sin(start.RotationY) * distance,
                    PositionY = start.PositionY + height * 1.11f + MathF.Sin(pitch) * distance,
                    PositionZ = start.PositionZ - MathF.Cos(pitch) * MathF.Cos(start.RotationY) * distance,
                    RotationX = MathF.Atan2(rise, MathF.Cos(pitch) * distance) - MathF.Atan(frameSlope),
                    RotationY = start.RotationY
                };
            }
            Assert.NotNull(pose);
            var host = bridge.CreateEntity(pose.PositionX, pose.PositionY, pose.PositionZ);
            NativeEngineBridge.SetEntityTransform(host, null, [pose.RotationX, pose.RotationY, pose.RotationZ], null);
            var camera = NativeEngineBridge.CreateCamera(host, (lens?.FieldOfViewDegrees ?? 60f) / 180f,
                (float)RouteWidth / RouteHeight, lens?.NearPlane ?? .05f, lens?.FarPlane ?? 500f);
            Assert.True(NativeEngineBridge.IsValidCamera(camera));
            var target = NativeEngineBridge.CreateRenderTarget(RouteWidth, RouteHeight, NativeEngineBridge.RenderTargetFormat.RGBA16F);
            try
            {
                var receipts = new List<NativeEngineBridge.DebugFrameReceipt>();
                SixLabors.ImageSharp.PixelFormats.Rgb24[]? firstAlbedo = null;
                void Capture(uint view, string name)
                {
                    // Replay the same subpixel sample for the retained frame.
                    if (checkPanel && view == 1)
                        Assert.Equal(0u, NativeEngineBridge.PipelineEditorRasterSample(generation, 0));
                    NativeEngineBridge.PipelineSetPassDebugView(view);
                    Assert.True(NativeEngineBridge.PipelineRenderDebugFrameWithReceipt(target, camera, uint.MaxValue,
                        view, generation, out var receipt), name);
                    Assert.Equal((generation, camera, view), (receipt.WorldGeneration, receipt.CameraId, receipt.DebugView));
                    receipts.Add(receipt);
                    var path = Path.Combine(output, name + ".png");
                    Assert.True(NativeEngineBridge.SaveRenderTargetAsPng(target, path));
                    using var image = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(path);
                    Assert.Equal((RouteWidth, RouteHeight), (image.Width, image.Height));
                    if (view == 2) return;
                    if (!checkPanel)
                    {
                        Assert.True(Enumerable.Range(0, image.Height).Any(y => Enumerable.Range(0, image.Width)
                            .Any(x => !image[x, y].Equals(image[0, 0]))), $"Uniform {name} image");
                        return;
                    }

                    // The fixed panel fixture uses two distinct slots with a clear gap between them.
                    var left = image[410, 270];
                    var gap = image[480, 270];
                    var right = image[550, 270];
                    Assert.True(left.B > 200 && left.G < 30 && left.R is > 30 and < 110, $"{name} left {left}");
                    Assert.True(right.R > 200 && right.G < 30 && right.B is > 30 and < 110, $"{name} right {right}");
                    Assert.True(gap.Equals(image[300, 270]), $"{name} gap {gap}, background {image[300, 270]}");
                    if (view == 1)
                    {
                        var pixels = new SixLabors.ImageSharp.PixelFormats.Rgb24[image.Width * image.Height];
                        image.CopyPixelDataTo(pixels);
                        if (firstAlbedo == null) firstAlbedo = pixels;
                        else Assert.True(firstAlbedo.AsSpan().SequenceEqual(pixels), "Albedo changed after rejected sync");
                    }
                }

                Capture(1, "albedo");
                Capture(2, "normal");
                Capture(0, "final");
                if (checkPanel)
                {
                    var model = Assert.Single(models);
                    var renderer = model.GetComponent<MeshRendererComponent>()!;
                    var original = renderer.MeshGuid;
                    var asset = AssetRegistry.GetByGuid(original.Value)!;
                    var mapping = entities.Enumerate().ToArray();
                    var id = entities.GetEntityId(model.EntityGuid)!.Value;
                    var proxy = bridge.TryGetRenderMeshEntityId(id);
                    // Keep both geometry and sidecar intact, omitting only their relative images.
                    // The cooked resolver needs a project-relative path in the isolated test copy.
                    var scratch = Directory.CreateDirectory(Path.Combine(AssetRegistry.ProjectRoot!, $"missing-panel-{Guid.NewGuid():N}"));
                    var sidecar = Path.Combine(scratch.FullName, "panel.model.json");
                    try
                    {
                        File.Copy(asset.FullPath, sidecar);
                        File.Copy(CookedArtifactResolver.ResolveCookedPath(asset)!, Path.Combine(scratch.FullName, "panel.mesh"));
                        renderer.MeshGuid = new AssetGuid(AssetRegistry.Register(sidecar)!.Guid);
                        Assert.False(sync.Sync(scene));
                        Assert.Equal(generation, sync.NativeWorldGeneration(scene));
                        Assert.Equal(mapping, entities.Enumerate().ToArray());
                        Assert.Equal(proxy, bridge.TryGetRenderMeshEntityId(id));
                        Capture(1, "albedo-retained");
                    }
                    finally
                    {
                        renderer.MeshGuid = original;
                        AssetRegistry.Unregister(sidecar);
                        scratch.Delete(recursive: true);
                    }
                }
                File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(new
                {
                    models = models.Length, receipts
                }, new JsonSerializerOptions { IncludeFields = true }));
            }
            finally
            {
                NativeEngineBridge.DestroyRenderTarget(target);
                bridge.DestroyEntity(host);
            }
        }, entities, wide: true);
    }

    [Fact]
    public void PlayRobotAnimation_OnlyLoopsLocomotionAndCancelsGesturesOnMotion()
    {
        var animation = new PlayRobotAnimation();
        animation.Reset(8);
        RobotClip Tick(float speed = 0, bool input = false) => animation.Step(1f / 60, true, true, speed, input);
        foreach (var gesture in new[] { RobotClip.Wave, RobotClip.Scan, RobotClip.Cast })
        {
            animation.Request(gesture);
            Assert.Equal(gesture, Tick());
            Assert.True(animation.GestureStarted);
            Assert.Equal(gesture, Tick());
            Assert.False(animation.GestureStarted);
            animation.Request(gesture);
            Assert.Equal(gesture, Tick());
            Assert.True(animation.GestureStarted);
            Assert.False(PlayRobotAnimation.Loops(gesture));
            Assert.Equal(RobotClip.Idle, animation.Step(2.5f, true, true, 0, false));
        }
        animation.Request(RobotClip.Scan);
        Assert.Equal(RobotClip.Scan, Tick());
        Assert.Equal(RobotClip.Run, Tick(4.6f, true));
        Assert.True(PlayRobotAnimation.Loops(RobotClip.Run));
        Assert.Equal(RobotClip.Walk, Tick(2.4f, true));
        Assert.Equal(RobotClip.Idle, Tick(0, true)); // blocked at a wall
        Assert.Equal(RobotClip.Idle, Tick());
        animation.Request(RobotClip.Wave);
        Assert.Equal(RobotClip.Airborne, animation.Step(.01f, true, false, 4.6f, true));
        Assert.Equal(RobotClip.Land, animation.Step(.01f, false, true, 0, false));
        animation.Reset(8, animation.LandingTime, RobotClip.Land);
        Assert.Equal(RobotClip.Land, Tick());
        Assert.Equal(RobotClip.Idle, animation.Step(.33f, true, true, 0, false));
        animation.Request(RobotClip.Scan);
        animation.CancelGesture();
        Assert.Equal(RobotClip.Idle, Tick());
        animation.Reset(4);
        animation.Request(RobotClip.Wave);
        Assert.Equal(RobotClip.Idle, Tick());
        Assert.Equal(RobotClip.Walk, Tick(4.6f, true));
    }

    [SponzaFact]
    public void NativeSponzaCastLifecycle() => RunSponza((sync, bridge, loaded) =>
    {
        var project = loaded.Path;
        var scene = loaded.ActiveScene!;
        void Step()
        {
            const float dt = EditorSimulationClock.StepSeconds;
            sync.StepPlayLights(dt);
            NativeEngineBridge.PipelineTick(dt);
            sync.StepPlayCharacter(dt, 0, 0, false);
        }

        var spawn = scene.Entities.Single(e => e.Name == "Player Init Point").GetTransform()!;
        spawn.PositionX = 8;
        spawn.PositionZ = 0;
        spawn.RotationY = MathF.PI / 2;
        sync.Sync(scene);
        Assert.False(sync.QueuePlayLight());
        sync.BeginPlay(scene, project, 4f / 3f);
        Assert.True(sync.PlayHasCharacter);
        Assert.Equal(100, sync.PlayMana);
        // Same fixed gallery camera as the viewport and Player wall readbacks.
        NativeEngineBridge.SetEntityLocalTransform(sync.PlayCamera,
            [5.661204f, 1.288371f, 0], [-.16f, 1.5f * MathF.PI, 0], [1, 1, 1]);
        Assert.True(sync.QueuePlayLight());
        Assert.False(sync.QueuePlayLight());
        Step();
        Assert.Null(sync.PlayLightMessage);
        Assert.Equal((uint)RobotClip.Cast, sync.PlayAnimationClip);
        Assert.True(sync.PlayAnimation.GestureStarted);
        Assert.Equal(80, sync.PlayMana);
        var orb = Assert.Single(sync.PlayLights);
        Assert.False(orb.Landed);
        Assert.NotNull(bridge.TryGetRenderMeshEntityId(orb.Entity));
        for (int i = 0; i < 60 && !orb.Landed; ++i) Step();
        Assert.True(orb.Landed);
        Assert.InRange(orb.Position.X, 12.5f, 13f);
        Assert.InRange(orb.Position.Y, 0f, .25f);
        Assert.InRange(orb.Position.Z, -.01f, .01f);
        Assert.Equal(480, orb.StepsRemaining);
        for (int i = 0; i < 479; ++i) Step();
        Assert.Same(orb, Assert.Single(sync.PlayLights));
        Assert.Equal(1, orb.StepsRemaining);
        Step();
        Assert.Empty(sync.PlayLights);
        Assert.Null(bridge.TryGetRenderMeshEntityId(orb.Entity));
        Assert.Equal(80, sync.PlayMana);

        for (int i = 1; i <= 4; ++i)
        {
            Assert.True(sync.QueuePlayLight());
            Step();
            Assert.Equal(80 - i * 20, sync.PlayMana);
            Assert.Equal(i, sync.PlayLights.Count);
        }
        var live = sync.PlayLights.Select(light => light.Entity).ToArray();
        Assert.Equal(4, live.Distinct().Count());
        Assert.True(sync.QueuePlayLight());
        Step();
        Assert.Equal("蓝量不足", sync.PlayLightMessage);
        Assert.False(sync.PlayAnimation.GestureStarted);
        Assert.Equal(0, sync.PlayMana);
        Assert.Equal(live, sync.PlayLights.Select(light => light.Entity));
        sync.EndPlay();
        Assert.False(sync.QueuePlayLight());
        Assert.All(live, id => Assert.Null(bridge.TryGetRenderMeshEntityId(id)));
        sync.BeginPlay(scene, project, 4f / 3f);
        Assert.Equal(100, sync.PlayMana);
        Assert.Empty(sync.PlayLights);
        Assert.Null(sync.PlayLightMessage);
        Assert.Equal((uint)RobotClip.Idle, sync.PlayAnimationClip);
        sync.PlayAnimation.Request(RobotClip.Wave);
        Step();
        Assert.Equal((uint)RobotClip.Wave, sync.PlayAnimationClip);
        sync.PlayAnimation.Request(RobotClip.Scan);
        Step();
        Assert.Equal((uint)RobotClip.Scan, sync.PlayAnimationClip);
        sync.StepPlayCharacter(EditorSimulationClock.StepSeconds, 1, 0, false, run: true);
        Assert.InRange(sync.PlayHorizontalSpeed, 4.59f, 4.61f);
        Assert.Equal((uint)RobotClip.Run, sync.PlayAnimationClip);
        sync.StepPlayCharacter(EditorSimulationClock.StepSeconds, 1, 0, false);
        Assert.InRange(sync.PlayHorizontalSpeed, 2.39f, 2.41f);
        Assert.Equal((uint)RobotClip.Walk, sync.PlayAnimationClip);
    });

    [SponzaFact]
    public void NativeSponzaWorldSession()
    {
        var phase = Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_PHASE");
        // "recovery" and "look-through-recovery" exercise the rebuild fallback.
        // Start those isolated hosts with PRIMAL_EDITOR_RESUME_RECORDING=0.
        if (phase is "history-recovery" or "history-missing")
        {
            foreach (var discard in new[] { true, false })
                RunSponza((sync, bridge, project) =>
                    CheckHistoryRecovery(sync, bridge, project.ActiveScene!, discard, phase == "history-missing"));
            return;
        }
        if (phase == "look-through-recovery")
        {
            foreach (var discard in new[] { true, false })
            {
                var entities = new RuntimeEntityMap();
                RunSponza((sync, bridge, project) =>
                    CheckLookThroughRecovery(sync, bridge, project.ActiveScene!, entities, discard), entities);
            }
            return;
        }
        if (phase != "recovery")
        {
            RunSponza(CheckPlaySession);
            return;
        }
        // The second run creates a new RHI device in the same process. A
        // pipeline-only rebuild cannot expose stale device-global bindings.
        RecoveryState? previous = null;
        for (int run = 0; run < 2; ++run)
        {
            RunSponza((sync, bridge, project) =>
                previous = CheckEditorRecovery(sync, bridge, project.ActiveScene!, previous));
            Assert.False(NativeEngineBridge.IsEngineInitialized());
            Assert.Equal(0ul, NativeEngineBridge.GetEngineDeviceHandle());
        }
    }

    private static void CheckPlaySession(SceneRuntimeSynchronizer sync, NativeEngineBridgeAdapter bridge, Project project)
    {
        var phase = Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_PHASE");
        var scene = project.ActiveScene!;
        Assert.Contains(phase, new[] { "save", "resume1", "resume2", "route", "passage" });
        bool route = phase is "route" or "passage";
        var room = project.Scenes.Single(s => s.Name == "Test Room");
        var spawn = scene.Entities.Single(e => e.Name == "Player Init Point").GetTransform()!;
        if (phase == "passage")
        {
            void Box(string name, float x, float y, float z, float sx, float sy, float sz)
            {
                var obstacle = new GameEntity(name);
                obstacle.Components.Add(new Transform { PositionX = x, PositionY = y, PositionZ = z,
                    ScaleX = sx, ScaleY = sy, ScaleZ = sz });
                obstacle.Components.Add(new MeshRendererComponent { BuiltinMesh = BuiltinMeshKind.Box });
                obstacle.Components.Add(new EntityMetadata { Tags = { SceneDefaults.PlayMeshCollisionTag } });
                scene.Entities.Add(obstacle);
            }
            Box("Canopy", -1.25f, 1.92f, 0, 5.5f, .04f, 5);
            Box("Left", 4.3f, .65f, -.4f, 4.6f, 1.4f, .1f);
            Box("Right", 4.3f, .65f, .4f, 4.6f, 1.4f, .1f);
            Box("Step", 4.25f, .095f, 0, 1.9f, .24f, .7f);
            Box("Stop", 6.5f, .9f, 0, .02f, 2, .7f);
        }
        if (!route)
        {
            spawn.PositionX = 8;
            spawn.PositionZ = 0;
            spawn.RotationY = MathF.PI / 2;
            project.MarkDirty();
        }
        var authored = scene.Entities.Select(e => e.EntityGuid).ToArray();
        var slot = Path.Combine(project.Path, ".Primal", "Saves", "play.slot");
        var expected = slot + ".test.json";
        float aspect = route ? (float)RouteWidth / RouteHeight : 4f / 3f;
        void Step(float x = 0, float z = 0, bool jump = false)
        {
            const float dt = EditorSimulationClock.StepSeconds;
            sync.StepPlayLights(dt);
            NativeEngineBridge.PipelineTick(dt);
            sync.StepPlayCharacter(dt, x, z, jump, run: phase == "passage");
            sync.StepPlaySession(aspect);
        }

        void CheckRoomFrame()
        {
            var feet = NativeEngineBridge.GetEntityPosition(sync.PlayPlayer);
            NativeEngineBridge.SetEntityLocalTransform(sync.PlayCamera,
                [feet.x - 2.339f, feet.y + 1.3134f, feet.z], [-.16f, 1.5f * MathF.PI, 0], [1, 1, 1]);
            var host = bridge.CreateEntity(0, 0, 0);
            var camera = NativeEngineBridge.CreateCamera(host, 48f / 180f, aspect, .05f, 500f);
            Assert.True(NativeEngineBridge.IsValidCamera(camera));
            var target = NativeEngineBridge.CreateRenderTarget(320, 240, NativeEngineBridge.RenderTargetFormat.RGBA16F);
            Assert.NotEqual(0ul, target);
            try
            {
                NativeEngineBridge.PipelineApplyModePreset(0);
                NativeEngineBridge.PipelineSetEditorMode(true);
                var hud = SceneRuntimeSynchronizer.PlayAssetPath(project.Path, "DefaultPlay.pui.json");
                Assert.Equal(1u, UiRuntimeNative.PlayLoadDocumentFile(hud));
                UiRuntimeNative.PlaySetBinding("player.mana", sync.PlayMana.ToString());
                UiRuntimeNative.PlaySetBinding("player.manaText", $"蓝量 {sync.PlayMana}");
                UiRuntimeNative.PlayLayout(320, 240, 1);
                Assert.Equal(1u, UiRuntimeNative.PlayPushOverlay());
                Assert.True(NativeEngineBridge.PipelineRenderFrameForSceneCamera(target, camera, uint.MaxValue, sync.PlayCamera));
                NativeEngineBridge.FlushGPU();
                var path = slot + "." + phase + ".png";
                Assert.True(NativeEngineBridge.SaveRenderTargetAsPng(target, path));
                using var image = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(path);
                var width = Enumerable.Range(45, 73).Count(x =>
                    image[x, 33] is { R: >= 83 and <= 87, G: >= 231 and <= 235, B: >= 247 and <= 251 });
                Assert.Equal(52, width);
                // The HUD stays upright even if the 3D camera is inverted.
                var padPixels = 0;
                for (var y = 185; y < 240; ++y)
                for (var x = 15; x < 115; ++x)
                {
                    var pixel = image[x, y];
                    if (pixel.B > 100 && pixel.B > pixel.R + 60 && pixel.G > pixel.R + 35)
                        ++padPixels;
                }
                Assert.True(padPixels > 120, $"Expected the blue return pad below the player, got {padPixels} pixels.");
                // Read the pose used for skinning this draw before advancing the scene clock.
                var count = GameplayNative.GetEntityAnimationCachedMatrices(sync.PlayPlayer, out var data);
                Assert.Equal(25u * 16, count);
                var pose = new float[count];
                System.Runtime.InteropServices.Marshal.Copy(data, pose, 0, pose.Length);
                var reference = slot + ".pose.json";
                if (phase == "save") File.WriteAllText(reference, JsonSerializer.Serialize(pose));
                else Assert.Equal(JsonSerializer.Deserialize<float[]>(File.ReadAllText(reference)), pose);
            }
            finally
            {
                UiRuntimeNative.PlayUnloadDocument();
                NativeEngineBridge.DestroyRenderTarget(target);
                bridge.DestroyEntity(host);
            }
        }

        void Cast()
        {
            var p = NativeEngineBridge.GetEntityPosition(sync.PlayPlayer);
            NativeEngineBridge.SetEntityLocalTransform(sync.PlayCamera,
                [p.x - 2.339f, p.y + 1.3134f, p.z], [-.16f, 1.5f * MathF.PI, 0], [1, 1, 1]);
            Assert.True(sync.QueuePlayLight());
            Step();
            Assert.Null(sync.PlayLightMessage);
        }

        sync.Sync(scene);
        sync.BeginPlaySession(scene, project, project.Path, aspect);
        Assert.True(sync.PlayHasCharacter);
        Assert.Equal(100, sync.PlayMana);
        if (route)
        {
            CheckPlayRoute(sync, bridge, scene, room, (x, z) => Step(x, z), phase == "passage");
        }
        else if (phase == "save")
        {
            Cast();
            var orb = Assert.Single(sync.PlayLights);
            for (int i = 0; i < 60 && !orb.Landed; ++i) Step();
            Assert.True(orb.Landed);
            Assert.Equal(80, sync.PlayMana);
            Cross(sync, room, () => Step(z: -1));
            Assert.Empty(sync.PlayLights);
            Assert.Equal(80, sync.PlayMana);
            Assert.InRange(orb.StepsRemaining, 455, 465);
            for (int i = 0; i < 8; ++i) Step(1);
            Assert.False(sync.PlayCheckpoint(false, aspect));
            Assert.Contains("静止", sync.PlayLightMessage);
            Step();
            sync.PlayAnimation.Request(RobotClip.Scan);
            for (int i = 0; i < 8; ++i) Step();
            Assert.Equal((uint)RobotClip.Scan, sync.PlayAnimationClip);
            var scanRemaining = sync.PlayAnimation.GestureRemaining;
            Assert.Equal(1u, GameplayNative.GetEntityAnimationState(sync.PlayPlayer, out float scanTime, out _, out _, out uint scanLoop));
            Assert.True(scanTime > 0);
            Assert.Equal(0u, scanLoop);
            Assert.True(sync.PlayCheckpoint(false, aspect), sync.PlayLightMessage);
            Step();
            Assert.True(sync.PlayCheckpoint(true, aspect), sync.PlayLightMessage);
            Assert.Equal(scanRemaining, sync.PlayAnimation.GestureRemaining);
            Assert.Equal(1u, GameplayNative.GetEntityAnimationState(sync.PlayPlayer, out float resumedTime, out _, out _, out scanLoop));
            Assert.Equal(scanTime, resumedTime);
            Assert.Equal(0u, scanLoop);
            Step();
            Assert.Equal((uint)RobotClip.Scan, sync.PlayAnimationClip);
            Assert.False(sync.PlayAnimation.GestureStarted);
            Assert.True(sync.PlayAnimation.GestureRemaining < scanRemaining);
            sync.PlayAnimation.CancelGesture();
            for (int i = 0; i < 8; ++i) Step();
            Assert.Equal((uint)RobotClip.Idle, sync.PlayAnimationClip);
            Assert.Equal(1u, GameplayNative.GetEntityAnimationState(sync.PlayPlayer, out float idleTime, out _, out _, out _));
            Assert.True(idleTime > 0);
            Assert.True(sync.PlayCheckpoint(false, aspect), sync.PlayLightMessage);
            var saved = File.ReadAllBytes(slot);
            Assert.Equal("PRIMALS1", System.Text.Encoding.ASCII.GetString(saved, 0, 8));
            var feet = NativeEngineBridge.GetEntityPosition(sync.PlayPlayer);
            Assert.InRange(feet.x, .3f, .35f);
            File.WriteAllText(expected, JsonSerializer.Serialize(new
            {
                sync.PlayPlayerIdentity, sync.PlaySceneStep, feet.x, feet.y, feet.z, idleTime, orb.StepsRemaining,
                position = new[] { orb.Position.X, orb.Position.Y, orb.Position.Z },
                color = new[] { orb.Color.X, orb.Color.Y, orb.Color.Z }
            }));
            CheckRoomFrame();
            Step(jump: true);
            Assert.False(sync.PlayGrounded);
            Assert.False(sync.PlayCheckpoint(false, aspect));
            Assert.Contains("着地", sync.PlayLightMessage);
            Assert.Equal(saved, File.ReadAllBytes(slot));
        }
        else
        {
            var saved = File.ReadAllBytes(slot);
            using var doc = JsonDocument.Parse(File.ReadAllText(expected));
            var data = doc.RootElement;
            Assert.True(sync.PlayCheckpoint(true, aspect), sync.PlayLightMessage);
            Assert.Same(room, sync.PlayScene);
            Assert.NotEqual(sync.PlayCamera, sync.PlayPlayer);
            Assert.True(sync.PlayGrounded);
            Assert.Equal(data.GetProperty("PlayPlayerIdentity").GetGuid(), sync.PlayPlayerIdentity);
            Assert.Equal(data.GetProperty("PlaySceneStep").GetUInt64(), sync.PlaySceneStep);
            var feet = NativeEngineBridge.GetEntityPosition(sync.PlayPlayer);
            Assert.Equal(data.GetProperty("x").GetSingle(), feet.x, 4);
            Assert.Equal(data.GetProperty("y").GetSingle(), feet.y, 3);
            Assert.Equal(data.GetProperty("z").GetSingle(), feet.z, 4);
            Assert.Equal(MathF.PI / 2, sync.PlayFacing, 4);
            Assert.Equal(1u, sync.PlayAnimationClip);
            Assert.Equal(1u, GameplayNative.GetEntityAnimationState(sync.PlayPlayer, out float idleTime, out float speed,
                out uint playing, out uint loop));
            Assert.Equal(data.GetProperty("idleTime").GetSingle(), idleTime);
            Assert.Equal(1f, speed);
            Assert.Equal(1u, playing);
            Assert.Equal(1u, loop);
            Assert.Equal(80, sync.PlayMana);
            Assert.Empty(sync.PlayLights);
            CheckRoomFrame();
            Cast();
            Assert.Equal(60, sync.PlayMana);
            Assert.Single(sync.PlayLights);
            Cross(sync, scene, () => Step(z: -1));
            Assert.Equal(60, sync.PlayMana);
            var orb = Assert.Single(sync.PlayLights);
            Assert.True(orb.Landed);
            Assert.Equal(data.GetProperty("position").Deserialize<float[]>(), new[] { orb.Position.X, orb.Position.Y, orb.Position.Z });
            Assert.Equal(data.GetProperty("color").Deserialize<float[]>(), new[] { orb.Color.X, orb.Color.Y, orb.Color.Z });
            int remaining = data.GetProperty("StepsRemaining").GetInt32();
            Assert.Equal(remaining, orb.StepsRemaining);
            for (int i = 1; i < remaining; ++i) Step();
            Assert.Equal(1, Assert.Single(sync.PlayLights).StepsRemaining);
            Step();
            Assert.Empty(sync.PlayLights);
            Step(1, jump: true);
            Assert.False(sync.PlayGrounded);
            for (int i = 0; i < 90 && !sync.PlayGrounded; ++i) Step();
            Assert.True(sync.PlayGrounded);
            Cast();
            Assert.Equal(40, sync.PlayMana);
            Assert.Equal(saved, File.ReadAllBytes(slot));
            if (phase == "resume2")
            {
                // Missing links must leave even the current camera handle untouched.
                var link = scene.Entities.Single(e => e.Name == "Portal to Test Room")
                    .GetComponent<CrossSceneReferenceComponent>()!;
                var destination = link.Target;
                link.Target = new EntityGuid(Guid.NewGuid());
                var camera = sync.PlayCamera;
                for (int i = 0; i < 20; ++i) Step(z: -1);
                Assert.Contains("传送失败", sync.PlayLightMessage);
                Assert.Equal(camera, sync.PlayCamera);
                link.Target = destination;
                for (int i = 0; i < 20; ++i) Step(z: 1);
                // Reject a room that could not be captured on return, before switching.
                var anchorEntity = room.Entities.Single(e => e.EntityGuid == destination);
                var dynamicBody = new RigidBodyComponent { Mode = RigidBodyMode.Dynamic };
                anchorEntity.Components.Add(dynamicBody);
                for (int i = 0; i < 20; ++i) Step(z: -1);
                Assert.Contains("动态刚体", sync.PlayLightMessage);
                Assert.Same(scene, sync.PlayScene);
                Assert.Equal(camera, sync.PlayCamera);
                Assert.Equal(40, sync.PlayMana);
                anchorEntity.Components.Remove(dynamicBody);
                for (int i = 0; i < 20; ++i) Step(z: 1);
                // A destination without a floor fails after teardown and requires rollback.
                var anchor = anchorEntity.GetTransform()!;
                anchor.PositionX = 50;
                for (int i = 0; i < 20; ++i) Step(z: -1);
                Assert.Contains("传送失败", sync.PlayLightMessage);
                Assert.Same(scene, sync.PlayScene);
                Assert.True(sync.PlayGrounded);
                Assert.Equal(40, sync.PlayMana);
                Assert.Single(sync.PlayLights);
                Step(z: 1);
                Assert.True(sync.PlayHorizontalSpeed > 0);
                Assert.Equal(saved, File.ReadAllBytes(slot));
            }
        }
        sync.EndPlaySession();
        Assert.Same(scene, project.ActiveScene);
        Assert.Equal(authored, scene.Entities.Select(e => e.EntityGuid));
        if (!route) Assert.True(project.IsDirty);
        Assert.Equal(route ? 0 : 8, spawn.PositionX);
        Assert.Empty(sync.PlayLights);
        Assert.False(sync.IsPlaying);
    }

    private static void Cross(SceneRuntimeSynchronizer sync, Scene target, Action move)
    {
        var from = sync.PlayScene;
        var generation = sync.NativeWorldGeneration(from);
        var player = sync.PlayPlayer;
        var camera = sync.PlayCamera;
        for (int i = 0; i < 28 && sync.PlayScene == from; ++i) move();
        Assert.True(sync.PlayScene == target, sync.PlayLightMessage);
        Assert.True(sync.NativeWorldGeneration(target) > generation);
        Assert.NotEqual(player, sync.PlayPlayer);
        Assert.NotEqual(camera, sync.PlayCamera);
        Assert.NotEqual(sync.PlayCamera, sync.PlayPlayer);
        Assert.True(sync.PlayGrounded);
        Assert.Equal(MathF.PI / 2, sync.PlayFacing, 4);
    }

    private const int RouteWidth = 960, RouteHeight = 540;

    // Requires EngineDLL built with PRIMAL_EDITOR_RECOVERY_TEST_PROBE=ON.
    private static void CheckLookThroughRecovery(SceneRuntimeSynchronizer sync, NativeEngineBridgeAdapter bridge,
        Scene scene, RuntimeEntityMap entities, bool discard)
    {
        static void Preset()
        {
            NativeEngineBridge.PipelineApplyModePreset(3);
            NativeEngineBridge.PipelineSetEditorMode(false);
        }
        var output = Directory.CreateDirectory(Environment.GetEnvironmentVariable("PRIMAL_PLAY_ROUTE_OUTPUT")!).FullName;
        var authored = new Transform { PositionX = 12, PositionY = 7, RotationY = -1.52f };
        var selected = new GameEntity("Look Through") { Components = { authored, new CameraComponent() } };
        scene.Entities.Add(selected);
        Preset();
        sync.Sync(scene);
        uint entity = entities.GetEntityId(selected.EntityGuid)!.Value;
        // Reuse the same three draws to exercise nonzero phase and wraparound.
        // Both branches start at 14. The rebuilt pipeline must learn it from the saved poses.
        Assert.Equal(14u, NativeEngineBridge.PipelineEditorRasterSample(sync.NativeWorldGeneration(scene), 14));
        var aspect = (float)RouteWidth / RouteHeight;
        Assert.True(NativeEngineBridge.SetEntityCameraAspectRatio(entity, aspect));
        var host = bridge.CreateEntity(12, 7, 0);
        var camera = NativeEngineBridge.CreateCamera(host, 48f / 180f, aspect, .05f, 500f);
        var target = NativeEngineBridge.CreateRenderTarget(RouteWidth, RouteHeight, NativeEngineBridge.RenderTargetFormat.RGBA16F);
        void Move(float z) => NativeEngineBridge.SetEntityLocalTransform(entity, [-3.1f, 2.17f, z], null, [1, 1, 1]);
        void Draw(string name, float expectedZ, bool hidden = false)
        {
            using (sync.ReplayEditorCamera(host, null, entity))
            {
                Assert.Equal(expectedZ, NativeEngineBridge.GetEntityLocalTransform(entity)![2]);
                Assert.True(NativeEngineBridge.PipelineRenderFrameForSceneCamera(target, camera, uint.MaxValue, entity));
            }
            Assert.Equal(!hidden, sync.AcceptEditorSubmission(null, entity));
            if (hidden) Assert.Equal(.09f, NativeEngineBridge.GetEntityLocalTransform(entity)![2]);
            Assert.True(NativeEngineBridge.SaveRenderTargetAsPng(target, Path.Combine(output, name + ".png")));
        }
        try
        {
            Move(0);
            Draw(discard ? "reference" : "reinitialized", 0);
            Move(.04f);
            Draw(discard ? "last" : "before-skip", .04f);
            if (discard)
            {
                // The private after-End hook lives on RWCB. Only the failed draw
                // uses that entry. All successful images use the selected ECS camera.
                var generation = sync.NativeWorldGeneration(scene);
                Assert.Equal(1u, NativeEngineBridge.PipelineTestDiscardNextEditorFrame(generation));
                Move(7);
                Assert.False(NativeEngineBridge.PipelineRenderDebugFrameWithReceipt(target, camera, uint.MaxValue,
                    0, generation, out _));
                Move(.09f);
                Assert.True(sync.TryRecoverEditorPipeline(scene, RouteWidth, RouteHeight, ref target, ref entity, Preset));
                Assert.Equal(entities.GetEntityId(selected.EntityGuid), entity);
                Assert.Equal(uint.MaxValue, NativeEngineBridge.PipelineEditorRasterSample(generation, 5));
                Draw("recovered", 0, hidden: true);
                Assert.Equal(15u, NativeEngineBridge.PipelineEditorRasterSample(sync.NativeWorldGeneration(scene)));
                Draw("history", .04f, hidden: true);
                Assert.Equal(0u, NativeEngineBridge.PipelineEditorRasterSample(sync.NativeWorldGeneration(scene)));
                Draw("continued", .09f);
            }
            else
            {
                Move(.09f);
                Draw("skip", .09f);
                CompareRecoveryImages(output, checkMotion: true);
            }
            Assert.Equal(12f, authored.PositionX);
            Assert.Equal(0f, authored.PositionZ);
        }
        finally
        {
            NativeEngineBridge.DestroyRenderTarget(target);
            bridge.DestroyEntity(host);
        }
    }

    private static void CheckHistoryRecovery(SceneRuntimeSynchronizer sync, NativeEngineBridgeAdapter bridge,
        Scene scene, bool discard, bool missingSource)
    {
        static void Preset()
        {
            NativeEngineBridge.PipelineApplyModePreset(3);
            NativeEngineBridge.PipelineSetEditorMode(false);
        }
        var output = Directory.CreateDirectory(Environment.GetEnvironmentVariable("PRIMAL_PLAY_ROUTE_OUTPUT")!).FullName;
        var host = bridge.CreateEntity(-3.1f, 2.17f, 0);
        var camera = NativeEngineBridge.CreateCamera(host, 48f / 180f, (float)RouteWidth / RouteHeight, .05f, 500f);
        Assert.True(NativeEngineBridge.IsValidCamera(camera));
        var target = NativeEngineBridge.CreateRenderTarget(RouteWidth, RouteHeight, NativeEngineBridge.RenderTargetFormat.RGBA16F);
        EditorCameraPose live = default;
        void Move(float z)
        {
            live = new([-3.1f, 2.17f, z], [0, -MathF.PI / 2, 0]);
            live.Apply(host);
        }
        void Draw(string? name = null)
        {
            using (sync.ReplayEditorCamera(host, live))
                Assert.True(NativeEngineBridge.PipelineRenderFrameForEditorCamera(target, camera, uint.MaxValue), name);
            Assert.True(sync.AcceptEditorSubmission(live));
            if (name != null)
                Assert.True(NativeEngineBridge.SaveRenderTargetAsPng(target, Path.Combine(output, name + (discard ? "-test.png" : "-skip.png"))));
        }
        try
        {
            Preset();
            sync.Sync(scene);
            var generation = sync.NativeWorldGeneration(scene);
            var keys = sync.BoundMeshKeys();
            Assert.NotEmpty(keys);
            Move(0);
            for (int i = 0; i < 8; ++i) Draw(i == 7 ? "fixed" : null);
            Move(.04f);
            Draw("last");
            Assert.Equal(9u, NativeEngineBridge.PipelineEditorRasterSample(generation));
            Assert.Equal(2u, NativeEngineBridge.GIGetProbeDebugMeta()?.FrameSlot);
            if (discard)
            {
                // The cut is recorded only on this branch. Neither branch replays history.
                // Preset 3 has no screen probes. A strict request for this
                // missing source must reject the regular FinalBlit fallback.
                uint view = 0;
                if (missingSource)
                {
                    view = (uint)Enumerable.Range(0, (int)NativeEngineBridge.PipelineGetPassDebugViewCount())
                        .Single(i => NativeEngineBridge.PipelineGetPassDebugViewName((uint)i) == "spgi");
                    NativeEngineBridge.PipelineSetPassDebugView(view);
                    Assert.Equal(view, NativeEngineBridge.PipelineGetPassDebugView());
                }
                else
                    Assert.Equal(1u, NativeEngineBridge.PipelineTestDiscardNextEditorFrame(generation));
                Move(12f);
                // A second missing request must still have the same completed frame to retry.
                for (int attempt = 0; attempt < (missingSource ? 2 : 1); ++attempt)
                {
                    Assert.False(NativeEngineBridge.PipelineRenderDebugFrameWithReceipt(target, camera, uint.MaxValue,
                        view, generation, out var refused));
                    Assert.Equal(0ul, refused.WorldGeneration);
                    Assert.Equal(9u, NativeEngineBridge.PipelineEditorRasterSample(generation));
                    Assert.Null(NativeEngineBridge.GIGetProbeDebugMeta());
                }
                NativeEngineBridge.PipelineSetPassDebugView(0);
                uint sceneCamera = 0;
                Assert.False(sync.TryRecoverEditorPipeline(scene, RouteWidth, RouteHeight, ref target, ref sceneCamera, Preset));
                Assert.Equal(generation, sync.NativeWorldGeneration(scene));
                Assert.True(keys.SetEquals(sync.BoundMeshKeys()));
                Assert.False(sync.IsRebuildingEditorHistory);
            }
            Move(.09f);
            Draw("eligible-0");
            Assert.Equal(0u, NativeEngineBridge.GIGetProbeDebugMeta()?.FrameSlot);
            for (int i = 1; i <= 6; ++i) Draw(i is 1 or 3 or 6 ? $"eligible-{i}" : null);
            if (!discard)
                foreach (var pair in new[] { "fixed", "last", "eligible-0", "eligible-1", "eligible-3", "eligible-6" })
                    CompareRecoveryImages(output, pair: pair);
        }
        finally
        {
            NativeEngineBridge.DestroyRenderTarget(target);
            bridge.DestroyEntity(host);
        }
    }

    private static void CompareRecoveryImages(string output, bool checkMotion = false, string? pair = null)
    {
        // Compare matching submissions with and without the failed request.
        using var expected = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(
            Path.Combine(output, pair == null ? "skip.png" : pair + "-skip.png"));
        using var actual = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(
            Path.Combine(output, pair == null ? "continued.png" : pair + "-test.png"));
        using var before = checkMotion ? SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(
            Path.Combine(output, "before-skip.png")) : null;
        Assert.Equal((RouteWidth, RouteHeight), (actual.Width, actual.Height));
        Assert.Equal((RouteWidth, RouteHeight), (expected.Width, expected.Height));
        long difference = 0;
        int colored = 0, moved = 0;
        for (int y = 0; y < RouteHeight; ++y)
        for (int x = 0; x < RouteWidth; ++x)
        {
            var a = actual[x, y];
            var b = expected[x, y];
            difference += Math.Abs(a.R - b.R) + Math.Abs(a.G - b.G) + Math.Abs(a.B - b.B);
            if (Math.Abs(a.R - a.B) > 20) ++colored;
            if (before == null) continue;
            var c = before[x, y];
            if (Math.Abs(a.R - c.R) + Math.Abs(a.G - c.G) + Math.Abs(a.B - c.B) > 36) ++moved;
        }
        if (checkMotion)
            Assert.True(colored > 1000 && moved > 1000, $"Look Through failed: colored={colored}, moved={moved}");
        if (pair != null)
            Assert.True(colored > 1000, $"Missing gallery colors in {pair}");
        var tolerance = pair is "fixed" or "last" ? 0 : RouteWidth * RouteHeight * 3;
        Assert.True(difference <= tolerance, $"Recovery diverged from the skipped frame {pair}, RGB difference sum {difference}");
    }

    private sealed record RecoveryState(HashSet<string> Meshes, NativeEngineBridge.DebugFrameReceipt Frame,
        NativeEngineBridge.DebugFrameReceipt Continued);

    private static RecoveryState CheckEditorRecovery(SceneRuntimeSynchronizer sync, NativeEngineBridgeAdapter bridge,
        Scene scene, RecoveryState? previous)
    {
        static void Preset()
        {
            NativeEngineBridge.PipelineApplyModePreset(3);
            NativeEngineBridge.PipelineSetEditorMode(false);
        }
        var output = Directory.CreateDirectory(Environment.GetEnvironmentVariable("PRIMAL_PLAY_ROUTE_OUTPUT")!).FullName;
        var host = bridge.CreateEntity(-3.1f, 2.17f, 0);
        static EditorCameraPose Pose(float z) => new([-3.1f, 2.17f, z], [0, -MathF.PI / 2, 0]);
        var live = Pose(0);
        void Move(float z) { live = Pose(z); live.Apply(host); }
        var camera = NativeEngineBridge.CreateCamera(host, 48f / 180f, (float)RouteWidth / RouteHeight, .05f, 500f);
        Assert.True(NativeEngineBridge.IsValidCamera(camera));
        NativeEngineBridge.SetEntityTransform(host, null, [0, -MathF.PI / 2, 0], null);
        var target = NativeEngineBridge.CreateRenderTarget(RouteWidth, RouteHeight, NativeEngineBridge.RenderTargetFormat.RGBA16F);
        NativeEngineBridge.DebugFrameReceipt Capture(string name, ulong generation)
        {
            NativeEngineBridge.DebugFrameReceipt receipt;
            using (sync.ReplayEditorCamera(host, live))
                Assert.True(NativeEngineBridge.PipelineRenderDebugFrameWithReceipt(target, camera, uint.MaxValue,
                    0, generation, out receipt), name);
            Assert.Equal(generation, receipt.WorldGeneration);
            Assert.Equal(camera, receipt.CameraId);
            Assert.Equal(0u, receipt.DebugView);
            var path = Path.Combine(output, name + ".png");
            Assert.True(NativeEngineBridge.SaveRenderTargetAsPng(target, path));
            // A stale device binding can return a valid camera receipt and a
            // completely white target. Check the two curtains at this pose.
            using var image = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(path);
            int red = 0, green = 0;
            for (int y = 215; y < 245; ++y)
            for (int x = 0; x < 42; ++x)
            {
                var left = image[106 + x, y];
                var right = image[699 + x, y];
                red += left.R - left.G;
                green += right.G - right.R;
            }
            Assert.True(Math.Min(red, green) > 42 * 30 * 40, $"Missing gallery curtains in {name}");
            return receipt;
        }
        try
        {
            Preset();
            sync.Sync(scene);
            var generation = sync.NativeWorldGeneration(scene);
            var keys = sync.BoundMeshKeys();
            Assert.NotEmpty(keys);
            if (previous != null)
            {
                Assert.True(keys.SetEquals(previous.Meshes) && generation > previous.Frame.WorldGeneration);
                Assert.False(NativeEngineBridge.PipelineRenderDebugFrameWithReceipt(target, camera, uint.MaxValue,
                    0, previous.Frame.WorldGeneration, out _));
                var fresh = Capture("reinitialized", generation);
                Assert.Equal(previous.Frame.SourceFrame, fresh.SourceFrame);
                Assert.Equal(previous.Frame.View, fresh.View);
                Assert.Equal(previous.Frame.Projection, fresh.Projection);
                // Same successful poses, omitting the discarded pose entirely.
                // A match with a cold first frame alone does not prove continuity.
                Move(.04f);
                var before = Capture("before-skip", generation);
                Move(.09f);
                var skipped = Capture("skip", generation);
                Assert.Equal(fresh.SourceFrame + 1, before.SourceFrame);
                Assert.Equal(before.SourceFrame + 1, skipped.SourceFrame);
                Assert.NotEqual(fresh.View, before.View);
                Assert.NotEqual(before.View, skipped.View);
                Assert.Equal(previous.Continued.View, skipped.View);
                Assert.Equal(previous.Continued.Projection, skipped.Projection);
                CompareRecoveryImages(output);
                File.WriteAllText(Path.Combine(output, "reinitialized.json"), JsonSerializer.Serialize(
                    new { meshes = keys.Count, fresh, before, skipped }, new JsonSerializerOptions { IncludeFields = true }));
                return new(keys, fresh, skipped);
            }
            var reference = Capture("reference", generation);
            Assert.True(sync.AcceptEditorSubmission(live));
            Move(.04f);
            var last = Capture("last", generation);
            Assert.True(sync.AcceptEditorSubmission(live));
            Assert.Equal(0u, NativeEngineBridge.PipelinePrepareEditorRebuild(generation));
            Assert.Equal(1u, NativeEngineBridge.PipelineTestDiscardNextEditorFrame(generation));
            NativeEngineBridge.SetEntityTransform(host, [12, 7, 0], null, null);
            Assert.False(NativeEngineBridge.PipelineRenderDebugFrameWithReceipt(target, camera, uint.MaxValue,
                0, generation, out var refused));
            Assert.Equal(0ul, refused.WorldGeneration);
            Assert.Null(NativeEngineBridge.GIGetProbeDebugMeta());
            Assert.Empty(NativeEngineBridge.GIProbeIrradianceReadback(1));
            Assert.Equal(0u, NativeEngineBridge.PipelinePrepareEditorRebuild(generation + 1));
            Move(.09f);
            uint sceneCamera = 0;
            Assert.True(sync.TryRecoverEditorPipeline(scene, RouteWidth, RouteHeight, ref target, ref sceneCamera, Preset));
            Assert.True(sync.IsRebuildingEditorHistory);
            var next = sync.NativeWorldGeneration(scene);
            Assert.True(next > generation && keys.SetEquals(sync.BoundMeshKeys()));
            Assert.False(NativeEngineBridge.PipelineRenderDebugFrameWithReceipt(target, camera, uint.MaxValue,
                0, generation, out _));
            var recovered = Capture("recovered", next);
            Assert.False(sync.AcceptEditorSubmission(live));
            Assert.True(sync.IsRebuildingEditorHistory);
            Assert.Equal(reference.SourceFrame, recovered.SourceFrame);
            Assert.Equal(reference.View, recovered.View);
            Assert.Equal(reference.Projection, recovered.Projection);
            var history = Capture("history", next);
            Assert.Equal(last.View, history.View);
            Assert.False(sync.AcceptEditorSubmission(live));
            Assert.False(sync.IsRebuildingEditorHistory);
            var continued = Capture("continued", next);
            Assert.True(sync.AcceptEditorSubmission(live));
            Assert.Equal(last.SourceFrame + 1, continued.SourceFrame);
            Assert.True(NativeEngineBridge.IsRenderPassEnabled(NativeEngineBridge.RenderPassId.DDGI));
            var grid = NativeEngineBridge.GIGetProbeDebugMeta();
            Assert.NotNull(grid);
            Assert.True(grid.Total > 0);
            Assert.Equal((uint)(continued.SourceFrame % 3), grid.FrameSlot);
            // Direct inspector mapping is available on shared Metal and host-visible Vulkan buffers.
            if (Environment.GetEnvironmentVariable("PRIMAL_PLAY_TEST_BACKEND") is "metal" or "vulkan")
                Assert.Equal((int)grid.Total * 9 * 4, NativeEngineBridge.GIProbeIrradianceReadback((int)grid.Total).Length);
            File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(new
            {
                meshes = keys.Count, reference, last, refused, recovered, history, continued
            }, new JsonSerializerOptions { IncludeFields = true }));
            return new(keys, recovered, continued);
        }
        finally
        {
            NativeEngineBridge.DestroyRenderTarget(target);
            bridge.DestroyEntity(host);
        }
    }

    // At the two portal anchors the right edge is red cloth in the gallery and stone
    // in the room. Sample the wall beside the orb, excluding its bright mesh.
    private static (double WallBlue, double FarBlue, double FarRed, double FarGreen, double FoldRed, double NeighbourRed)
        ReadRouteImage(string path)
    {
        using var image = SixLabors.ImageSharp.Image.Load<SixLabors.ImageSharp.PixelFormats.Rgb24>(path);
        (double R, double G, double B) Mean(int left, int top, int width, int height)
        {
            double r = 0, g = 0, b = 0;
            for (int y = top; y < top + height; ++y)
            for (int x = left; x < left + width; ++x)
            {
                var pixel = image[x, y];
                r += pixel.R;
                g += pixel.G;
                b += pixel.B;
            }
            int area = width * height;
            return (r / area, g / area, b / area);
        }
        var far = Mean(825, 140, 88, 103);
        return (Mean(514, 240, 20, 54).B, far.B, far.R, far.G,
            Mean(865, 181, 18, 42).R, Mean(839, 181, 14, 42).R);
    }

    // One offscreen render per fixed step. No checkpoint reloads, HUD or display timing.
    private static void CheckPlayRoute(SceneRuntimeSynchronizer sync, NativeEngineBridgeAdapter bridge,
        Scene gallery, Scene room, Action<float, float> step, bool passage)
    {
        var output = Directory.CreateDirectory(Environment.GetEnvironmentVariable("PRIMAL_PLAY_ROUTE_OUTPUT")!).FullName;
        var samples = new List<object>();
        var response = new Dictionary<string, double>();
        double foldRed = 0, neighbourRed = 0;
        var host = bridge.CreateEntity(0, 0, 0);
        const float aspect = (float)RouteWidth / RouteHeight;
        var camera = NativeEngineBridge.CreateCamera(host, 48f / 180f, aspect, .05f, 500f);
        var target = NativeEngineBridge.CreateRenderTarget(RouteWidth, RouteHeight, NativeEngineBridge.RenderTargetFormat.RGBA16F);
        int drawCount = 0, logicStep = 0;
        float height = 1.8f, width = 1, viewYaw = MathF.PI / 2;
        void Draw()
        {
            var pitch = passage ? logicStep switch
            {
                > 20 and <= 24 => .36f,
                > 24 and <= 32 => -.12f,
                _ => .065f
            } : .065f;
            viewYaw = sync.UpdatePlayCamera(aspect, height, width, MathF.PI / 2, pitch);
            Assert.True(NativeEngineBridge.PipelineRenderFrameForSceneCamera(target, camera, uint.MaxValue, sync.PlayCamera));
            ++drawCount;
        }
        void Advance(float x = 0, float z = 0)
        {
            step(x, z);
            ++logicStep;
            Draw();
        }
        void Capture(string name)
        {
            var generation = sync.NativeWorldGeneration(sync.PlayScene);
            Assert.NotEqual(0ul, generation);
            Assert.Equal(logicStep + 3, drawCount); // Match BeginRuntimePreview's three pre-roll draws.
            var cameraTrs = NativeEngineBridge.GetEntityLocalTransform(sync.PlayCamera);
            Assert.NotNull(cameraTrs);
            Assert.False(NativeEngineBridge.PipelineIsEditorMode());
            foreach (var pass in new[] { NativeEngineBridge.RenderPassId.DeferredLighting, NativeEngineBridge.RenderPassId.Shadow,
                         NativeEngineBridge.RenderPassId.SSAO, NativeEngineBridge.RenderPassId.DDGI, NativeEngineBridge.RenderPassId.SSGI })
                Assert.True(NativeEngineBridge.IsRenderPassEnabled(pass), pass.ToString());
            NativeEngineBridge.FlushGPU();
            var path = Path.Combine(output, name + ".png");
            Assert.True(NativeEngineBridge.SaveRenderTargetAsPng(target, path));
            if (passage)
            {
                samples.Add(new { name, logicStep, drawCount, generation, camera = cameraTrs,
                    aimY = NativeEngineBridge.GetEntityOrientation(sync.PlayCamera).y });
                return;
            }
            var (wallBlue, farBlue, farRed, farGreen, fold, neighbour) = ReadRouteImage(path);
            if (name == "gallery") (foldRed, neighbourRed) = (fold, neighbour);
            response[name] = wallBlue - farBlue;
            if (name is "room-first" or "return-first")
                Assert.True(farGreen > 0 && (farRed > 2 * farGreen) == (sync.PlayScene == gallery),
                    $"{name}: unexpected right wall colour ({farRed}, {farGreen}, {farBlue})");
            var feet = NativeEngineBridge.GetEntityPosition(sync.PlayPlayer);
            samples.Add(new
            {
                name, logicStep, drawCount, generation, scene = sync.PlayScene!.Name, sync.PlaySceneStep,
                feet = new[] { feet.x, feet.y, feet.z }, sync.PlayAnimationClip, sync.PlayMana,
                camera = cameraTrs, wallBlue, farBlue,
                lights = sync.PlayLights.Select(o => new { position = new[] { o.Position.X, o.Position.Y, o.Position.Z },
                    o.Landed, o.StepsRemaining }).ToArray()
            });
        }
        void Wait(int count)
        {
            for (int i = 0; i < count; ++i) Advance();
        }
        SceneRuntimeSynchronizer.PlayLightOrb Cast(string prefix)
        {
            Assert.True(sync.QueuePlayLight());
            Wait(9);
            Assert.Null(sync.PlayLightMessage);
            var orb = Assert.Single(sync.PlayLights);
            Assert.False(orb.Landed);
            Capture(prefix + "-flight");
            for (int i = 0; i < 60 && !orb.Landed; ++i) Advance();
            Assert.True(orb.Landed);
            Wait(16);
            Capture(prefix + "-lit");
            return orb;
        }
        try
        {
            NativeEngineBridge.PipelineApplyModePreset(3);
            NativeEngineBridge.PipelineSetEditorMode(true);
            Draw();
            Assert.True(NativeEngineBridge.TryGetEntityWorldAABB(sync.PlayMesh, out var body));
            height = body.maxY - body.minY;
            width = MathF.Max(body.maxX - body.minX, body.maxZ - body.minZ);
            NativeEngineBridge.PipelineSetEditorMode(false);
            Draw();
            Draw();
            Wait(16);
            Capture("spawn");
            if (passage)
            {
                var generation = sync.NativeWorldGeneration(gallery);
                var path = new List<object>();
                var initialAim = NativeEngineBridge.GetEntityOrientation(sync.PlayCamera).y;
                float previousHeight = 0;
                for (int i = 1; i <= 100; ++i)
                {
                    // Hold forward + sprint, using the last camera heading as the viewport does.
                    var (x, z) = MathF.SinCos(viewYaw);
                    Advance(x, z);
                    var p = NativeEngineBridge.GetEntityPosition(sync.PlayPlayer);
                    var eye = NativeEngineBridge.GetEntityPosition(sync.PlayCamera);
                    path.Add(new { i, p.x, p.y, p.z, eyeX = eye.x, eyeY = eye.y, eyeZ = eye.z, viewYaw,
                        sync.PlayGrounded, sync.PlayHorizontalSpeed });
                    Assert.Equal(generation, sync.NativeWorldGeneration(sync.PlayScene));
                    Assert.InRange(MathF.Abs(p.z), 0, .06f); // 70 cm aisle, 58 cm capsule
                    Assert.True(p.x < 6.49f); // near face of the 2 cm wall
                    if (eye.x <= 1.5f) Assert.InRange(eye.y, p.y + 1, 1.89f);
                    if (i == 16)
                        Assert.True(MathF.Abs(NativeEngineBridge.GetEntityOrientation(sync.PlayCamera).y - initialAim) > .1f);
                    if (i == 55) Assert.InRange(p.y, .195f, .235f); // 24 cm above gallery floor
                    var eyeHeight = eye.y - p.y;
                    if (i > 55) Assert.True(eyeHeight - previousHeight < .1f, $"Camera popped at step {i}");
                    previousHeight = eyeHeight;
                    if (i is 8 or 9 or 16 or 32 or 55 or 62 or 66 or 76 or 100) Capture($"passage-{i}");
                }
                File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(new { samples, path }));
                var end = NativeEngineBridge.GetEntityPosition(sync.PlayPlayer);
                Assert.InRange(end.x, 6.16f, 6.21f);
                Assert.InRange(end.y, -.045f, -.005f);
                Assert.True(sync.PlayGrounded && sync.PlayHorizontalSpeed < .1f);
                Assert.True(previousHeight > height * 1.11f);
                return;
            }
            for (int i = 1; i <= 200; ++i)
            {
                Advance(1);
                if (i == 100) Capture("walk");
            }
            Wait(16);
            Assert.InRange(NativeEngineBridge.GetEntityPosition(sync.PlayPlayer).x, 7.99f, 8.01f);
            Capture("gallery");
            var original = Cast("gallery");
            Assert.InRange(original.Position.X, 12.5f, 13f);
            var expiry = sync.PlaySceneStep + (ulong)original.StepsRemaining;
            Cross(sync, room, () => Advance(z: -1));
            Assert.Empty(sync.PlayLights);
            Assert.Equal(80, sync.PlayMana);
            Capture("room-first");
            Wait(16);
            Capture("room");
            Assert.InRange(Cast("room").Position.X, 3.70f, 3.74f);
            Cross(sync, gallery, () => Advance(z: -1));
            Assert.Equal(60, sync.PlayMana);
            var restored = Assert.Single(sync.PlayLights);
            Assert.Equal(original.Position, restored.Position);
            Assert.Equal(original.Color, restored.Color);
            Assert.Equal(expiry, sync.PlaySceneStep + (ulong)restored.StepsRemaining);
            Capture("return-first");
            Wait(16);
            Capture("returned");
            Wait(restored.StepsRemaining);
            Assert.Empty(sync.PlayLights);
            Assert.Equal(expiry, sync.PlaySceneStep);
            Wait(16);
            Capture("expired");
            File.WriteAllText(Path.Combine(output, "summary.json"), JsonSerializer.Serialize(new { preset = 3, samples, foldRed, neighbourRed }));
            // Both patches face the eye on the same red curtain. Parallel rays incorrectly
            // flip the fold into shadow, while the neighbouring patch stays lit.
            Assert.True(foldRed * 2 > neighbourRed, $"Dark curtain fold at gallery stop: {foldRed} vs {neighbourRed}");
            var gain = response["gallery-lit"] - response["gallery"];
            Assert.True(gain > 2 && response["room-lit"] - response["room"] > 2, "Missing local light response");
            Assert.True(response["returned"] - response["gallery"] > 2, "Returned light is not visible");
            Assert.True(Math.Abs(response["expired"] - response["gallery"]) < .6 * gain, "Light persisted after expiry");
        }
        finally
        {
            NativeEngineBridge.DestroyRenderTarget(target);
            bridge.DestroyEntity(host);
        }
    }

    [Fact]
    public void SyncAnimation_ResolvesProjectPathsAndSkipsDisabledPlayers()
    {
        var root = Directory.CreateTempSubdirectory("primal-animation-sync-").FullName;
        try
        {
            AssetRegistry.Initialize(Directory.CreateDirectory(Path.Combine(root, "Content")).FullName, root);
            var (sync, entities, _, _, bridge) = Build();
            var animated = new GameEntity("Animated");
            animated.Components.Add(new AnimationPlayerComponent
            {
                SkeletonPath = "Content/robot.skel", ClipPath = "Content/robot.anims", ClipIndex = 2
            });
            var disabled = new GameEntity("Disabled");
            disabled.Components.Add(new AnimationPlayerComponent
            {
                SkeletonPath = "Content/robot.skel", ClipPath = "Content/robot.anims", IsEnabled = false
            });
            var scene = new Scene("Animation");
            scene.Entities.Add(animated);
            scene.Entities.Add(disabled);
            sync.Sync(scene);
            var attachment = Assert.Single(bridge.Animations);
            Assert.Equal(entities.GetEntityId(animated.EntityGuid), attachment.Entity);
            Assert.Equal(Path.Combine(root, "Content", "robot.skel"), attachment.Skeleton);
            Assert.Equal(Path.Combine(root, "Content", "robot.anims"), attachment.Clip);
            Assert.Equal(2, attachment.Index);
            sync.Teardown();
            Assert.Empty(bridge.Alive);
        }
        finally
        {
            AssetRegistry.Reset();
            Directory.Delete(root, recursive: true);
        }
    }

    [Fact]
    public void Sync_RegistersAllEntitiesAndClearsOnTeardown()
    {
        var (sync, entities, _, _, bridge) = Build();
        var scene = new Scene("Main");
        var a = new GameEntity("A");
        a.Components.Add(new Transform { PositionX = 1, PositionY = 2, PositionZ = 3 });
        var b = new GameEntity("B");
        b.Components.Add(new Transform());
        scene.Entities.Add(a);
        scene.Entities.Add(b);

        sync.Sync(scene);

        var aId = entities.GetEntityId(a.EntityGuid) ?? 0u;
        var bId = entities.GetEntityId(b.EntityGuid) ?? 0u;
        Assert.NotEqual(0u, aId);
        Assert.NotEqual(0u, bId);
        Assert.NotEqual(aId, bId);
        Assert.Contains(aId, bridge.Alive);
        Assert.Contains(bId, bridge.Alive);

        sync.Teardown();

        Assert.Null(entities.GetEntityId(a.EntityGuid));
        Assert.Empty(bridge.Alive);
    }

    [Fact]
    public void RefreshEntityMesh_AfterInspectorClear_UnbindsOnlyPipelineMesh()
    {
        var (sync, entities, _, _, bridge) = Build();
        var entity = new GameEntity("Plane");
        entity.Components.Add(new Transform());
        var renderer = new MeshRendererComponent { BuiltinMesh = BuiltinMeshKind.Plane };
        entity.Components.Add(renderer);
        sync.SyncEntity(entity);
        bridge.Calls.Clear();

        renderer.BuiltinMesh = BuiltinMeshKind.None;
        renderer.MeshGuid = new AssetGuid(Guid.Empty);
        sync.RefreshEntityMesh(entity);

        var runtimeId = entities.GetEntityId(entity.EntityGuid);
        Assert.NotNull(runtimeId);
        Assert.Contains($"unbindMesh({runtimeId})", bridge.Calls);
        Assert.DoesNotContain(bridge.Calls, call => call.StartsWith("destroy("));
    }

    [Fact]
    public void PlayTransfers_ReuseProjectAssetsAndRebindEntities()
    {
        var (sync, entities, assets, _, bridge) = Build();
        var scene = new Scene("Gallery");
        var room = new Scene("Room");
        var mesh = new AssetGuid(Guid.NewGuid());
        var wall = new GameEntity("Wall");
        wall.Components.Add(new MeshRendererComponent { MeshGuid = mesh });
        scene.Entities.Add(wall);
        sync.Sync(scene);
        for (int i = 0; i < 3; ++i)
        {
            var previous = entities.GetEntityId(wall.EntityGuid);
            sync.Sync(room, keepProjectAssets: true);
            Assert.Empty(bridge.Alive);
            sync.Sync(scene, keepProjectAssets: true);
            Assert.NotEqual(previous, entities.GetEntityId(wall.EntityGuid));
        }
        Assert.Single(bridge.Calls, c => c.StartsWith("importMesh("));
        Assert.Single(bridge.Calls, c => c == "createDefaultMaterial");
        sync.Teardown();
        Assert.Null(assets.GetContentId(mesh));
    }

    [Fact]
    public void Sync_BindsMeshMaterialsAndTransforms()
    {
        var (sync, entities, assets, materials, bridge) = Build();
        var scene = new Scene("Main");
        var entity = new GameEntity("Robot");
        var meshGuid = new AssetGuid(Guid.NewGuid());
        var mat1 = new AssetGuid(Guid.NewGuid());
        var mat2 = new AssetGuid(Guid.NewGuid());
        entity.Components.Add(new MeshRendererComponent
        {
            MeshGuid = meshGuid,
            MaterialGuids = { mat1, mat2 }
        });
        entity.Components.Add(new Transform { PositionY = 5 });
        entity.Components.Add(new LightComponent { Intensity = 1 });
        scene.Entities.Add(entity);

        sync.Sync(scene);

        var entityId = entities.GetEntityId(entity.EntityGuid);
        Assert.Equal(0xABCDUL, (ulong)(assets.GetContentId(meshGuid) ?? 0UL));
        Assert.NotNull(materials.GetRuntimeId(mat1));
        Assert.NotNull(materials.GetRuntimeId(mat2));
        var callList = bridge.Calls as IList<string> ?? bridge.Calls.ToList();
        Assert.True(callList.Any(c => c.StartsWith("setMesh(")));
        Assert.True(callList.Any(c => c.StartsWith("light(")));
        Assert.True(callList.Any(c => c.StartsWith("transform(")));
        Assert.NotEqual(0u, (uint)(entityId ?? 0u));
    }

    private static string WriteMaterial(string content, string name, int pin)
    {
        var path = Path.Combine(content, name + ".material.json");
        File.WriteAllText(path, "{}");
        File.WriteAllText(Path.ChangeExtension(path, ".material.graph.json"), JsonSerializer.Serialize(new
        {
            nodes = new object[] { new { type = "ConstantTexture", @params = new { asset_path = $"Content/{name}.texture" } },
                new { type = "MaterialOutput" } },
            connections = new[] { new { from_node = 0, from_pin = 0, to_node = 1, to_pin = pin } }
        }));
        return path;
    }

    [Fact]
    public void ManualMaterialSlots_FullRoleAcceptsOnlySharedPlayTexture()
    {
        var root = Directory.CreateTempSubdirectory("PrimalManualSlots-");
        var content = root.CreateSubdirectory("Content").FullName;
        var previous = Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS");
        try
        {
            Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", "1");
            AssetRegistry.Initialize(content, root.FullName);
            AssetGuid Add(string name) => new(AssetRegistry.Register(WriteMaterial(content, name, 4))!.Guid);
            var scene = new Scene("Manual");
            var entity = new GameEntity("Panels");
            var renderer = new MeshRendererComponent { MeshGuid = new AssetGuid(Guid.NewGuid()) };
            renderer.MaterialGuids.Add(Add("albedo"));
            for (int i = 1; i < 30; i++) renderer.MaterialGuids.Add(Add($"image{i}"));
            entity.Components.Add(renderer);
            scene.Entities.Add(entity);
            var (sync, _, _, _, bridge) = Build();
            bridge.TextureImport = _ => 1;
            Assert.True(sync.Sync(scene));
            Assert.Equal((0u, 0u, 0u), bridge.ReservedLayers);
            renderer.MaterialGuids.Add(Add("image30"));
            sync.RefreshEntityMaterials(entity);
            Assert.Equal((32u, 1u, 1u), bridge.ReservedLayers);
            sync.Teardown();

            for (int i = 31; i < 257; i++) renderer.MaterialGuids.Add(Add($"image{i}"));
            using var plan = EditorModelMaterials.Prepare(bridge, scene, _ => null);
            Assert.NotNull(plan);
            Assert.True(plan.Begin());
            Assert.Equal((257u, 1u, 1u), bridge.ReservedLayers);
            var shared = Path.Combine(content, "albedo.texture");
            Assert.True(plan.CanFitPlayRobot([shared, "normal", "orm"]));
            Assert.False(plan.CanFitPlayRobot(["new-albedo", shared, "orm"]));

            renderer.MaterialGuids.Add(Add("extra"));
            Assert.Throws<InvalidDataException>(() => EditorModelMaterials.Prepare(bridge, scene, _ => null));
        }
        finally
        {
            Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", previous);
            AssetRegistry.Reset();
            root.Delete(recursive: true);
        }
    }

    [Fact]
    public void MaterialSlots_RetryLateTextureWithoutPublishingPartialBindings()
    {
        var root = Path.Combine(Path.GetTempPath(), "PrimalSlots_" + Guid.NewGuid().ToString("N"));
        var content = Path.Combine(root, "Content");
        var previous = Environment.GetEnvironmentVariable("PRIMAL_MODEL_MATERIALS");
        Directory.CreateDirectory(content);
        try
        {
            Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", "1");
            var red = WriteMaterial(content, "red", 4);
            var normal = WriteMaterial(content, "normal", 5);
            var pending = WriteMaterial(content, "pending", 6);
            File.WriteAllText(Path.Combine(content, "red.texture"), "red");
            AssetRegistry.Initialize(content, root);
            AssetGuid Material(string path) => new(AssetRegistry.Get(path)!.Guid);
            var (sync, _, _, _, bridge) = Build();
            var redImports = 0;
            const ulong missing = NativeEngineBridge.InvalidContentId;
            bridge.TextureImport = path =>
            {
                if (!File.Exists(path)) return missing;
                if (Path.GetFileName(path) != "red.texture") return 72;
                ++redImports;
                return 0;
            };
            sync.MaterialGraphLoaderHook = _ => 500;
            var scene = new Scene("Main");
            var model = new GameEntity("Panels");
            var renderer = new MeshRendererComponent
            {
                MeshGuid = new AssetGuid(Guid.NewGuid()),
                MaterialGuids = { Material(red), default, Material(normal) }
            };
            model.Components.Add(renderer);
            scene.Entities.Add(model);
            sync.Sync(scene);
            Assert.Empty(bridge.MaterialBindings);

            File.WriteAllText(Path.Combine(content, "normal.texture"), "normal");
            sync.ReloadMaterial(Material(normal));
            var complete = Assert.Single(bridge.MaterialBindings);
            Assert.Equal(new uint[] { 0, 2 }, complete.Slots);
            Assert.Equal(new ulong[] { 0, missing, missing, missing, 72, missing }, complete.Ids);
            Assert.Equal(1, redImports);

            renderer.MaterialGuids[0] = Material(pending);
            sync.RefreshEntityMaterials(model);
            Assert.Single(bridge.MaterialBindings);
            Assert.DoesNotContain(bridge.Calls, c => c.StartsWith("setMesh(") || c.StartsWith("applyMaterialGraph("));
        }
        finally
        {
            Environment.SetEnvironmentVariable("PRIMAL_MODEL_MATERIALS", previous);
            AssetRegistry.Reset();
            Directory.Delete(root, recursive: true);
        }
    }

	[Fact]
    public void Sync_BindsFirstValidGeometryContentSlotZero()
	{
		var (sync, _, assets, _, bridge) = Build();
		bridge.MeshContentId = 0;
		var scene = new Scene("Reloaded");
		var meshGuid = new AssetGuid(Guid.NewGuid());
		var entity = new GameEntity("PersistedModel");
		entity.Components.Add(new Transform());
		entity.Components.Add(new MeshRendererComponent { MeshGuid = meshGuid });
		scene.Entities.Add(entity);

		sync.Sync(scene);

		Assert.Equal(0UL, assets.GetContentId(meshGuid));
        Assert.Contains(bridge.Calls, call => call.StartsWith("setMesh("));
    }

	[Fact]
	public void Sync_ReloadedModelSidecar_ImportsSiblingMeshAndBindsContentSlotZero()
	{
		var root = Path.Combine(Path.GetTempPath(), "PrimalReload_" + Guid.NewGuid().ToString("N"));
		var content = Path.Combine(root, "Content", "Assets");
		Directory.CreateDirectory(content);
		try
		{
			var sidecar = Path.Combine(content, "corridor-end.model.json");
			var mesh = Path.Combine(content, "corridor-end.mesh");
			File.WriteAllText(sidecar, "{}");
			File.WriteAllBytes(mesh, Array.Empty<byte>());
			AssetRegistry.Initialize(Path.Combine(root, "Content"), root);
			var info = AssetRegistry.Get(sidecar);
			Assert.NotNull(info);

			var (sync, _, assets, _, bridge) = Build();
			bridge.MeshContentId = 0;
			var scene = new Scene("Reloaded");
			var entity = new GameEntity("corridor-end");
			var meshGuid = new AssetGuid(info!.Guid);
			entity.Components.Add(new Transform());
			entity.Components.Add(new MeshRendererComponent { MeshGuid = meshGuid });
			scene.Entities.Add(entity);

			sync.Sync(scene);

			Assert.Contains($"importMesh({mesh})", bridge.Calls);
			Assert.Equal(0UL, assets.GetContentId(meshGuid));
			Assert.Contains(bridge.Calls, call => call.StartsWith("setMesh("));
		}
		finally
		{
			AssetRegistry.Reset();
			Directory.Delete(root, recursive: true);
		}
	}

    [Fact]
    public void Sync_BailsOutWhenBridgeNotLoaded()
    {
        var (sync, entities, assets, materials, bridge) = Build(loaded: false);
        var scene = new Scene("Main");
        var entity = new GameEntity("Only");
        entity.Components.Add(new Transform());
        scene.Entities.Add(entity);

        sync.Sync(scene);

        Assert.Null(entities.GetEntityId(entity.EntityGuid));
        Assert.Empty(bridge.Calls);
    }

    [Fact]
    public void SurfacePlay_StaticObstaclesExcludeTriggersAndMovingDoors()
    {
        var collider = new ColliderComponent();
        var door = new GameEntity("Door") { Components = { collider } };
        Assert.True(SceneRuntimeSynchronizer.IsStaticPlayObstacle(door));
        collider.IsTrigger = true;
        Assert.False(SceneRuntimeSynchronizer.IsStaticPlayObstacle(door));
        collider.IsTrigger = false;
        door.Components.Add(new RigidBodyComponent { Mode = RigidBodyMode.Kinematic });
        Assert.False(SceneRuntimeSynchronizer.IsStaticPlayObstacle(door));
        var panel = new GameEntity("Panel") { Parent = door, InheritParentTransform = true };
        Assert.False(SceneRuntimeSynchronizer.IsStaticPlayObstacle(panel));
        panel.InheritParentTransform = false;
        Assert.True(SceneRuntimeSynchronizer.IsStaticPlayObstacle(panel));
    }

    [Fact]
    public void SurfacePlay_SequenceWritesNativeChildPoseAndPreservesAuthoredValues()
    {
        var (sync, entities, _, _, bridge) = Build();
        var transform = new Transform { PositionX = 7 };
        var actor = new GameEntity("Player") { Components = { transform } };
        var parent = new GameEntity("Root") { Children = { actor } };
        sync.Sync(new Scene("Door") { Entities = { parent } });
        var runtimeId = entities.GetEntityId(actor.EntityGuid);
        Assert.NotNull(runtimeId);
        bridge.Calls.Clear();

        sync.ApplyPlaySequence(new SequenceFrame
        {
            Transforms = new Dictionary<Guid, TransformData>
            {
                [actor.EntityGuid.Value] = new TransformData { PositionX = 3 }
            }
        });

        Assert.Equal(new[] { $"transform({runtimeId},3,0,0)" }, bridge.Calls);
        Assert.Equal(7f, transform.PositionX);
    }

    [Fact]
    public void SurfacePlay_GameplayPredicateMatchesNativeLayoutAndFieldEncoding()
    {
        var p = GameplayNative.Predicate.From(new GameplayPredicate
        {
            Kind = "dist", Op = "gte", EntityA = "守卫", EntityB = "Player", Value = 5f
        });
        Assert.Equal(140, System.Runtime.InteropServices.Marshal.SizeOf<GameplayNative.Predicate>());
        Assert.Equal(132, System.Runtime.InteropServices.Marshal.OffsetOf<GameplayNative.Predicate>("Value").ToInt32());
        Assert.Equal(1, p.Kind);
        Assert.Equal(3, p.Op);
        Assert.Equal("守卫", System.Text.Encoding.UTF8.GetString(p.EntityA).TrimEnd('\0'));
        Assert.Equal(0, p.EntityA[^1]);
        Assert.Equal(5f, p.Value);
    }

    [Fact]
    public void PushTransforms_UsesOwningBridgeWithMappedRuntimeEntity()
    {
        var (sync, entities, _, _, bridge) = Build();
        var scene = new Scene("Main");
        var entity = new GameEntity("Plane");
        var transform = new Transform();
        entity.Components.Add(transform);
        scene.Entities.Add(entity);
        sync.Sync(scene);
        var runtimeId = entities.GetEntityId(entity.EntityGuid);
        Assert.NotNull(runtimeId);
        bridge.Calls.Clear();

        transform.PositionX = 2f;
        transform.PositionY = 3f;
        transform.PositionZ = 4f;
        sync.PushTransforms(new[] { entity });

        Assert.Equal(new[] { $"transform({runtimeId},2,3,4)" }, bridge.Calls);
    }

    [Fact]
    public void Teardown_DestroysAllLiveEntities()
    {
        var (sync, _, _, _, bridge) = Build();
        var scene = new Scene("Main");
        var a = new GameEntity("A");
        a.Components.Add(new Transform());
        var b = new GameEntity("B");
        b.Components.Add(new Transform());
        scene.Entities.Add(a);
        scene.Entities.Add(b);
        sync.Sync(scene);
        var beforeCount = bridge.Alive.Count;
        Assert.Equal(2, beforeCount);

        sync.Teardown();

        Assert.Empty(bridge.Alive);
    }

	[Fact]
	public void RemoveEntity_DestroysAndUnregistersRuntimeEntity()
	{
		var (sync, entities, _, _, bridge) = Build();
		var scene = new Scene("Main");
		var entity = new GameEntity("DeleteMe");
		entity.Components.Add(new Transform());
		scene.Entities.Add(entity);
		sync.Sync(scene);
		var runtimeId = entities.GetEntityId(entity.EntityGuid);
		Assert.NotNull(runtimeId);

		sync.RemoveEntity(entity);

		Assert.Null(entities.GetEntityId(entity.EntityGuid));
		Assert.DoesNotContain(runtimeId!.Value, bridge.Alive);
		Assert.Contains($"destroy({runtimeId.Value})", bridge.Calls);
	}

	[Fact]
	public void ReloadMaterial_EvictsCachedGraphAndReappliesToReferencingEntities()
	{
		var root = Path.Combine(Path.GetTempPath(), "PrimalMatReload_" + Guid.NewGuid().ToString("N"));
		var content = Path.Combine(root, "Content", "Assets");
		Directory.CreateDirectory(content);
		try
		{
			var materialPath = Path.Combine(content, "gold.material.json");
			File.WriteAllText(materialPath, "{}");
			File.WriteAllText(Path.ChangeExtension(materialPath, ".material.graph.json"), "{}");
			AssetRegistry.Initialize(content, root);
			var info = AssetRegistry.Get(materialPath);
			Assert.NotNull(info);

			var (sync, entities, _, _, bridge) = Build();
			var loads = 0;
			sync.MaterialGraphLoaderHook = _ => (uint)(500 + ++loads);

			var scene = new Scene("Main");
			var materialGuid = new AssetGuid(info!.Guid);
			var meshGuid = new AssetGuid(Guid.NewGuid());
			var entity = new GameEntity("Gold");
			entity.Components.Add(new Transform());
			entity.Components.Add(new MeshRendererComponent
			{
				MeshGuid = meshGuid,
				MaterialGuids = { materialGuid }
			});
			scene.Entities.Add(entity);
			// No material: a save of gold.material.json must not touch it.
			var bare = new GameEntity("Bare");
			bare.Components.Add(new Transform());
			entity.Children.Add(bare);
			scene.Entities.Add(bare);

			sync.Sync(scene);

			var runtimeId = entities.GetEntityId(entity.EntityGuid)!.Value;
			// Initial sync loads the sidecar once and binds its handle.
			Assert.Equal(1, loads);
			Assert.Contains($"applyMaterialGraph({runtimeId},501)", bridge.Calls);
			Assert.DoesNotContain(bridge.Calls, c => c.StartsWith("applyMaterialGraph(") && !c.EndsWith(",501)"));

			// Editor save → sidecar rewritten: the cached pre-save handle must
			// be evicted so the next bind reads the fresh file.
			File.WriteAllText(Path.ChangeExtension(materialPath, ".material.graph.json"), "{ \"changed\": true }");
			bridge.Calls.Clear();
			sync.ReloadMaterial(materialGuid);

			Assert.Equal(2, loads);
			Assert.Contains($"applyMaterialGraph({runtimeId},502)", bridge.Calls);
			var bareRuntimeId = entities.GetEntityId(bare.EntityGuid)!.Value;
			Assert.DoesNotContain(bridge.Calls, c => c.StartsWith($"applyMaterialGraph({bareRuntimeId},"));
		}
		finally
		{
			AssetRegistry.Reset();
			try { Directory.Delete(root, recursive: true); } catch { /* best effort */ }
		}
	}

	[Fact]
	public void RefreshEntityMaterials_ClearsStaleGraphBinding_WhenNoSlotResolvesAGraph()
	{
		// Material registered but no sidecar on disk: after the refresh no
		// slot yields a graph, so a previously attached compiled variant must
		// be dropped (the world render falls back to the fixed path).
		var root = Path.Combine(Path.GetTempPath(), "PrimalMatClear_" + Guid.NewGuid().ToString("N"));
		var content = Path.Combine(root, "Content", "Assets");
		Directory.CreateDirectory(content);
		try
		{
			var materialPath = Path.Combine(content, "plain.material.json");
			File.WriteAllText(materialPath, "{}");   // intentionally NO .material.graph.json sibling
			AssetRegistry.Initialize(content, root);
			var info = AssetRegistry.Get(materialPath);
			Assert.NotNull(info);

			var (sync, entities, _, _, bridge) = Build();

			var scene = new Scene("Main");
			var materialGuid = new AssetGuid(info!.Guid);
			var meshGuid = new AssetGuid(Guid.NewGuid());
			var entity = new GameEntity("Plain");
			entity.Components.Add(new Transform());
			entity.Components.Add(new MeshRendererComponent
			{
				MeshGuid = meshGuid,
				MaterialGuids = { materialGuid }
			});
			scene.Entities.Add(entity);

			sync.Sync(scene);

			var runtimeId = entities.GetEntityId(entity.EntityGuid)!.Value;
			Assert.Empty(bridge.GraphClears);   // initial sync never had a graph to clear

			sync.RefreshEntityMaterials(entity);

			Assert.Contains(runtimeId, bridge.GraphClears);
		}
		finally
		{
			AssetRegistry.Reset();
			try { Directory.Delete(root, recursive: true); } catch { /* best effort */ }
		}
	}
}
