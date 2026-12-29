using System;
using System.Buffers.Binary;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using PrimalEditor_Avalonia.Editors.Texture;
using PrimalEditor_Avalonia.Import;
using PrimalEditor_Avalonia.Native;

namespace PrimalEditor_Avalonia.Content;

/// <summary>Convert explicit model references to relocatable, role-specific textures.</summary>
internal sealed class ModelTexturePackage(string assetsDir,
    Func<NativeEngineBridge.CookedTexturePayload, int, string, ulong>? upload = null)
{
    internal readonly record struct Texture(string? RelativePath, ulong ContentId);
    internal readonly record struct Row(uint Slot, int Role, Texture Texture);
    internal readonly record struct Result(string? Mesh, IReadOnlyList<Row> Rows);

    private readonly Dictionary<string, Result> _models = new();
    private readonly Dictionary<(string Path, int Role, bool FlipY), Texture> _textures = new();

    internal Result Package(string mesh, string sidecar)
    {
        if (_models.TryGetValue(sidecar, out var cached)) return cached;
        var model = ModelSidecar.Load(sidecar) ?? throw new InvalidDataException("Invalid model sidecar " + sidecar);
        var dependencies = model.Dependencies;
        if (dependencies != null && (dependencies.Version != 1 || dependencies.Textures == null))
            throw new InvalidDataException("Invalid model dependencies in " + sidecar);
        var local = new Dictionary<(int, int), string>();
        if (dependencies != null)
            foreach (var entry in dependencies.Textures)
                if (!local.TryAdd((entry.Slot, entry.Role), entry.Texture))
                    throw new InvalidDataException("Duplicate texture binding in " + sidecar);
        var source = dependencies != null || string.IsNullOrEmpty(model.Source) ? sidecar :
            Path.GetFullPath(model.Source.Replace('\\', Path.DirectorySeparatorChar), Path.GetDirectoryName(sidecar)!);
        var packed = CookedSurfacePackage.Package(mesh, source, assetsDir,
            model.Materials.Count == 0 && dependencies == null ? null : model);
        // glTF and OBJ use a zero key for unassigned primitives. A header
        // with unused definitions is not evidence of a binding to slot zero.
        if (Path.GetExtension(model.Source).ToLowerInvariant() is ".gltf" or ".glb" or ".obj" &&
            model.Submeshes.Count != 0 && model.Submeshes.All(part => part.MaterialIndex == 0))
            return _models[sidecar] = new Result(packed, Array.Empty<Row>());
        var rows = new List<Row>();
        for (var index = 0; index < model.Materials.Count; ++index)
        {
            var material = model.Materials[index];
            Append(0, material.Diffuse);
            Append(1, material.Normal);
            Append(2, material.Orm);

            void Append(int role, string reference)
            {
                if (reference.Length == 0) return;
                if (dependencies != null)
                {
                    if (!local.Remove((index, role), out var texture) || string.IsNullOrEmpty(texture) ||
                        Path.IsPathRooted(texture) || texture.Replace('\\', '/').Split('/').Contains(".."))
                        throw new InvalidDataException($"Invalid texture dependency for material {index}, role {role} in {sidecar}");
                    reference = texture;
                }
                var file = Path.GetFullPath(reference.Replace('\\', Path.DirectorySeparatorChar), Path.GetDirectoryName(source)!);
                var flipY = dependencies == null && role == 1 && model.IsDirectXNormal(index);
                if (!_textures.TryGetValue((file, role, flipY), out var path))
                {
                    var location = $"{sidecar}, material {index} '{material.Name}', texture {role} '{reference}'";
                    if (!File.Exists(file)) throw new FileNotFoundException("Missing model image in " + location, file);
                    var payload = dependencies == null ? Cook(file, role, location, flipY)
                        : TextureTexrReader.ReadPortableRgba8(file, role == 0);
                    path = Publish(payload, role, location, dependencies != null ? file : null);
                    _textures.Add((file, role, flipY), path);
                }
                rows.Add(new Row((uint)index, role, path));
            }
        }
        if (local.Count != 0) throw new InvalidDataException("Unused texture dependency in " + sidecar);
        return _models[sidecar] = new Result(packed, rows.AsReadOnly());
    }

    internal static NativeEngineBridge.CookedTexturePayload Cook(string file, int role, string location, bool flipY)
    {
        // The world renderer resamples mip zero into its own arrays. BC5 here
        // selects normal decoding for two-channel inputs, not block compression.
        var settings = new TextureImportSettings
        {
            Compress = false, MipLevels = 1, AlphaThreshold = 0, PreferBC7 = false,
            IsSRGB = role is 0 or 3, IsNormalMap = role == 1,
            OutputFormat = role == 1 ? TextureFormat.BC5_UNORM : TextureFormat.R8G8B8A8_UNORM
        };
        var (payload, status, error) = NativeEngineBridge.CookTexture(file, settings);
        if (payload == null) throw new InvalidDataException($"Cannot cook {location} ({status}, {error})");
        // A native two-channel or compressed payload cannot be read as RGBA8.
        if (payload.Format is not (70 or 28 or 29) || payload.ArraySize != 1 || payload.MipLevels != 1)
            throw new InvalidDataException($"Expected one RGBA8 mip for {location}, got format {payload.Format}");
        if (flipY)
        {
            var stride = (int)BinaryPrimitives.ReadUInt32LittleEndian(payload.Slices.AsSpan(8));
            for (int y = 0; y < payload.Height; ++y)
                for (int x = 0; x < payload.Width; ++x)
                    payload.Slices[16 + y * stride + 4 * x + 1] ^= 0xff;
        }
        return payload;
    }

    private Texture Publish(NativeEngineBridge.CookedTexturePayload payload, int role, string location, string? cooked)
    {
        if (upload != null) return new(null, upload(payload, role, location));
        Directory.CreateDirectory(assetsDir);
        var temp = Path.Combine(assetsDir, ".texture-" + Guid.NewGuid().ToString("N"));
        try
        {
            // Do not embed host paths in the portable TEXR header.
            if (cooked == null) TextureTexrWriter.WritePortableRgba8(temp, payload, role == 0);
            else File.Copy(cooked, temp);
            string name;
            using (var data = File.OpenRead(temp))
                name = Convert.ToHexString(SHA256.HashData(data)).ToLowerInvariant() + ".texture";
            File.Move(temp, Path.Combine(assetsDir, name), overwrite: true);
            return new($"{RuntimeSceneExporter.PortableAssetsDirName}/{name}", NativeEngineBridge.InvalidContentId);
        }
        finally { File.Delete(temp); }
    }
}
