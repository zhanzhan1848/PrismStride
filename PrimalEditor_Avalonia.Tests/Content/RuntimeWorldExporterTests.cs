using System;
using System.IO;
using System.Linq;
using PrimalEditor_Avalonia.Components;
using PrimalEditor_Avalonia.Content;
using PrimalEditor_Avalonia.GameProject;
using PrimalEditor_Avalonia.Sequence;
using Xunit;

namespace PrimalEditor_Avalonia.Tests.Content;

[Collection("AssetRegistry")]
public sealed class RuntimeWorldExporterTests : IDisposable
{
    private readonly string _root = Directory.CreateTempSubdirectory("WorldExport-").FullName;

    [Fact]
    public void PortableProjectRetainsReferencesAndOldPublicationOnFailure()
    {
        var project = Project.CreateNew("Project", _root);
        var hall = new Scene("Same name");
        var yard = new Scene("Same name");
        var door = new GameEntity("Door");
        var handle = new GameEntity("Handle") { Parent = door, InheritParentTransform = true };
        door.Children.Add(handle);
        hall.Entities.Add(door);
        hall.Entities.Add(handle); // the editor may also list a child in the root collection
        var guard = new GameEntity("Guard");
        var reference = new CrossSceneReferenceComponent { Target = handle.EntityGuid };
        guard.Components.Add(reference);
        yard.Entities.Add(guard);
        project.Scenes.Add(hall);
        project.Scenes.Add(yard);
        var sequence = new SequenceDocument();
        sequence.Tracks.Add(new TransformTrack { EntityGuid = handle.EntityGuid.Value, Keys = { new TransformKey() } });

        var output = Path.Combine(_root, "ship");
        var manifest = RuntimeWorldExporter.Export(project, hall, output, sequence);
        var first = File.ReadAllText(manifest);
        var sceneRows = File.ReadLines(manifest).Where(x => x.StartsWith("scene ")).ToList();
        Assert.Contains($"entry {hall.Guid.Value:D}", first);
        Assert.Equal(2, sceneRows.Count);
        string Payload(string row) => File.ReadAllText(Path.Combine(output, row.Split('"')[1]));
        Assert.All(sceneRows, row => Assert.DoesNotContain("\r", Payload(row)));
        Assert.Contains($"seqpos \"@{handle.EntityGuid.Value:D}\"", Payload(sceneRows[0]));
        Assert.Contains($"cross_ref {hall.Guid.Value:D} {handle.EntityGuid.Value:D}", Payload(sceneRows[1]));
        Assert.Equal(2, Payload(sceneRows[0]).Split('\n').Count(x => x.StartsWith("identity ")));
        File.Delete(Path.Combine(output, sceneRows[0].Split('"')[1]));
        RuntimeWorldExporter.Export(project, hall, output, sequence);
        Assert.Contains("identity ", Payload(sceneRows[0]));
        Assert.Equal(first, File.ReadAllText(manifest));
        Assert.Single(Directory.GetDirectories(Path.Combine(output, "data")));

        reference.Target = new PrimalEditor_Avalonia.GameProject.Identifiers.EntityGuid(Guid.NewGuid());
        Assert.Throws<InvalidDataException>(() => RuntimeWorldExporter.Export(project, hall, output));
        Assert.Equal(first, File.ReadAllText(manifest));
        Assert.Empty(Directory.EnumerateDirectories(output, ".stage-*"));
        Assert.Contains("cross_ref ", Payload(sceneRows[1]));
    }

    [Fact]
    public void FailsOnDuplicateEntityIdsAndUnloadedScene()
    {
        var project = Project.CreateNew("Broken", _root);
        var scene = new Scene();
        var first = new GameEntity("One");
        scene.Entities.Add(first);
        scene.Entities.Add(new GameEntity("Two") { EntityGuid = first.EntityGuid });
        project.Scenes.Add(scene);
        Assert.Throws<InvalidDataException>(() => RuntimeWorldExporter.Export(project, scene));

        var document = Serializer.ToDocument(project);
        var reopened = Serializer.FromDocument(document, project.FullPath);
        Serializer.LoadProjectScenes(reopened);
        Assert.Throws<InvalidDataException>(() => RuntimeWorldExporter.Export(reopened, reopened.Scenes[0]));
    }

    public void Dispose() => Directory.Delete(_root, true);
}
