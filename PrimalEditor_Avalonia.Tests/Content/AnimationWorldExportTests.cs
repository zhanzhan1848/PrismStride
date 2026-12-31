using System;
using System.IO;
using System.Linq;
using PrimalEditor_Avalonia.Components;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.GameProject;
using PrimalEditor_Avalonia.Tests.TestInfrastructure;
using Xunit;

namespace PrimalEditor_Avalonia.Tests.Content;

/// <summary>
/// character-animation S1（T1.4/A03 编辑器半边）：带 AnimationPlayerComponent
/// 的场景经 RuntimeWorldExporter 导出后，.primalrun 内含 `animation` 行
/// （引号路径 + clipIndex/speed/loop），骨骼/片段资产随包 staged。
/// 夹具 = Testing/CharacterAnimation/fixtures 的确定性 bar 产物（与 Player
/// E2E 同源）。
/// </summary>
public sealed class AnimationWorldExportTests
{
    private static string RepoFixturesDir()
    {
        // 测试程序集位于 <repo>/PrimalEditor_Avalonia.Tests/bin/...，向上找仓库根。
        var dir = new DirectoryInfo(AppContext.BaseDirectory);
        while (dir != null && !Directory.Exists(Path.Combine(dir.FullName, "Testing", "CharacterAnimation", "fixtures")))
        {
            dir = dir.Parent;
        }
        Assert.NotNull(dir);
        return Path.Combine(dir!.FullName, "Testing", "CharacterAnimation", "fixtures");
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void WorldExport_EmitsAnimationRowAndStagesAssets(bool withBake)
    {
        var fixtures = RepoFixturesDir();
        using var temp = new TemporaryProject();

        // 夹具资产入项目 Content/
        var content = Path.Combine(temp.Path, "Content");
        Directory.CreateDirectory(content);
        foreach (var ext in new[] { ".skel", ".anims" })
        {
            File.Copy(Path.Combine(fixtures, "bar" + ext), Path.Combine(content, "bar" + ext));
        }

        if (withBake) File.WriteAllBytes(Path.Combine(content, "bar.skel.poses"), [1, 3, 5]);

        var project = new Project
        {
            Name = "TestProject",
            Path = temp.Path,
            BuildConfig = 0,
        };
        var scene = new Scene("AnimWorld") { IsActive = true };
        var entity = new GameEntity("Bar");
        entity.Components.Add(new MeshRendererComponent { BuiltinMesh = BuiltinMeshKind.Box });
        entity.Components.Add(new AnimationPlayerComponent
        {
            SkeletonPath = "Content/bar.skel",
            ClipPath = "Content/bar.anims",
            ClipIndex = 0,
            Speed = 1f,
            Playing = true,
            Loop = true,
        });
        scene.Entities.Add(entity);
        project.Scenes.Add(scene);
        project.ActiveScene = scene;

        Serializer.SaveProject(project);
        Serializer.SaveScene(scene, Path.Combine(temp.ScenesPath, scene.Guid.Value + ".scene"));

        var output = Path.Combine(temp.Path, "_world");
        var manifestPath = RuntimeWorldExporter.Export(project, scene, output);

        // manifest：单场景引用
        Assert.True(File.Exists(manifestPath));
        var manifest = File.ReadAllLines(manifestPath);
        Assert.Contains(manifest, l => l.StartsWith("# primal-runtime-world"));
        Assert.Contains(manifest, l => l.StartsWith("scene "));

        // 导出的 .primalrun：含 animation 行（引号路径 + 5 字段契约）
        var sceneFile = manifest.First(l => l.StartsWith("scene ")).Split('"')[1];
        var runPath = Path.Combine(output, sceneFile);
        Assert.True(File.Exists(runPath));
        var run = File.ReadAllLines(runPath);
        var animationRow = run.SingleOrDefault(l => l.StartsWith("animation ", StringComparison.Ordinal));
        Assert.NotNull(animationRow);
        var parts = animationRow.Split('"');
        Assert.Equal(5, parts.Length);  // animation|"<skel>"|space|"<clips>"|tail
        Assert.EndsWith(".skel", parts[1]);
        Assert.EndsWith(".anims", parts[3]);
        var baked = Path.Combine(Path.GetDirectoryName(runPath)!, parts[1] + ".poses");
        Assert.Equal(withBake, File.Exists(baked));
        if (withBake) Assert.Equal(new byte[] { 1, 3, 5 }, File.ReadAllBytes(baked));
        var tail = parts[4].Trim().Split(' ', StringSplitOptions.RemoveEmptyEntries);
        Assert.Equal(new[] { "0", "1", "1" }, tail);  // clipIndex speed loop

        // 资产 staged（data/<bundle>/ 下含 .skel/.anims，行内路径指向包内）
        var dataDir = Path.Combine(output, "data");
        Assert.True(Directory.Exists(dataDir));
        Assert.NotEmpty(Directory.GetFiles(dataDir, "*.skel", SearchOption.AllDirectories));
        Assert.NotEmpty(Directory.GetFiles(dataDir, "*.anims", SearchOption.AllDirectories));
    }
}
