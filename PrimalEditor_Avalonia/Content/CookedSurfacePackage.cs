using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Security.Cryptography;
using System.Text;

namespace PrimalEditor_Avalonia.Content;

/// <summary>Relocate the image references carried by an optional cooked SMAT trailer.</summary>
internal static class CookedSurfacePackage
{
    private const uint Magic = 0x54414d53;
    private static readonly UTF8Encoding Utf8 = new(false, true);

    // Preserve the mesh payload byte for byte. Patch only length-prefixed reference
    // strings and the trailer length. Content-derived names permit same-named source
    // images from different models to coexist in an independently movable package.
    internal static string? Package(string mesh, string source, string destination, ModelSidecar? model = null)
    {
        using var input = File.OpenRead(mesh);
        using var reader = new BinaryReader(input, Utf8, leaveOpen: true);
        input.Position = Math.Max(0, input.Length - 8);
        var hasTrailer = input.Length >= 8 && reader.ReadUInt32() == Magic;
        // Only a matching model sidecar identifies a bare scene container.
        // Old normalized geometry without a material header must still pass through.
        if (!hasTrailer && model == null) return null;
        var length = hasTrailer ? reader.ReadUInt32() : 0u;
        if (hasTrailer && (length < 16 || length > input.Length))
            throw new InvalidDataException("Invalid SMAT length in " + mesh);
        var start = input.Length - length;
        input.Position = start;
        var version = hasTrailer ? reader.ReadUInt32() : 0u;
        var count = hasTrailer ? reader.ReadUInt32() : (uint)model!.Materials.Count;
        // ModelSurfaceMaterial.h v2 appends a second length-prefixed path per record.
        if (hasTrailer && (version is not (1 or 2) || count > (length - 16) / (version == 2 ? 36u : 32u)))
            throw new InvalidDataException("Invalid SMAT header in " + mesh);
        if (model != null && model.Materials.Count != count)
            throw new InvalidDataException("Sidecar and SMAT material counts disagree in " + mesh);

        var patches = new List<(long Offset, long End, string Path)>();
        var masks = new bool[count];
        string ReadText(long limit)
        {
            var size = reader.ReadUInt32();
            if (size > 65535 || input.Position + size > limit)
                throw new InvalidDataException("Invalid cooked material string in " + mesh);
            return Utf8.GetString(reader.ReadBytes((int)size));
        }
        void ReadImage(bool needed, long limit, int slot, string? expected = null)
        {
            var offset = input.Position;
            var uri = ReadText(limit);
            if (expected != null && uri != expected)
                throw new InvalidDataException($"Sidecar image disagrees with material {slot} in {mesh}");
            var reference = uri.Replace('\\', Path.DirectorySeparatorChar);
            if (!needed || reference.Length == 0) return;
            var file = Path.GetFullPath(reference, Path.GetDirectoryName(model == null ? mesh : source)!);
            if (!File.Exists(file)) file = Path.GetFullPath(reference, Path.GetDirectoryName(model == null ? source : mesh)!);
            if (!File.Exists(file)) throw new FileNotFoundException($"Missing image for material {slot} in {mesh}", file);
            if (model != null && Path.GetExtension(file).Equals(".dds", StringComparison.OrdinalIgnoreCase) &&
                (expected == null || masks[slot] && expected == model.Materials[slot].Diffuse))
                throw new InvalidDataException($"DDS opacity or emission needs a decoded surface image for material {slot} in {mesh}");
            using var image = File.OpenRead(file);
            var name = Convert.ToHexString(SHA256.HashData(image)).ToLowerInvariant() + Path.GetExtension(file);
            var relative = "world-surfaces/" + name;
            Directory.CreateDirectory(Path.Combine(destination, "world-surfaces"));
            image.Position = 0;
            var tempImage = Path.Combine(destination, ".image-" + Guid.NewGuid().ToString("N"));
            try
            {
                using (var output = File.Create(tempImage)) image.CopyTo(output);
                File.Move(tempImage, Path.Combine(destination, relative), overwrite: true);
            }
            finally { File.Delete(tempImage); }
            patches.Add((offset, input.Position, relative));
        }
        for (var i = 0; hasTrailer && i < count; ++i)
        {
            input.Position += 24;
            var flags = reader.ReadUInt32();
            if (flags > 3) throw new InvalidDataException("Invalid SMAT flags in " + mesh);
            masks[i] = (flags & 1) != 0;
            ReadImage(true, input.Length - 8, i); // emission
            if (version == 2) ReadImage(true, input.Length - 8, i, model?.Materials[i].Orm);
        }
        if (hasTrailer && input.Position != input.Length - 8) throw new InvalidDataException("Invalid SMAT records in " + mesh);
        // prepare_default_play groups meshes by material in a single normalized
        // LOD. Its header has no material table. A single split primitive can
        // bind the sidecar's one local slot without rewriting the mesh body.
        input.Position = 0;
        if (!hasTrailer && model is { Materials: [var material], Submeshes.Count: > 0 }
            && start > 16 && reader.ReadUInt32() == 1 && reader.ReadSingle() == -1f
            && reader.ReadUInt32() == model.Submeshes.Count && reader.ReadUInt32() == start - 16)
        {
            if (material is { Diffuse: "", Normal: "", Orm: "" }) return null;
            if (model.Submeshes is not [{ LodId: 0, MaterialIndex: not uint.MaxValue } part] ||
                ReadText(start) != part.Name || reader.ReadUInt32() != part.LodId ||
                reader.ReadUInt32() != part.MaterialIndex)
                throw new InvalidDataException("Expected one matching split primitive in " + mesh);
            input.Position += 8; // element size and format
            if (reader.ReadUInt32() != part.VertexCount || reader.ReadUInt32() is not (2 or 4) ||
                reader.ReadUInt32() != part.IndexCount)
                throw new InvalidDataException("Split primitive counts disagree in " + mesh);
            return null;
        }
        input.Position = 0;
        ReadText(start);
        if (reader.ReadUInt32() != count) throw new InvalidDataException("Cooked material counts disagree in " + mesh);
        for (var i = 0; i < count; ++i)
        {
            var mat = model?.Materials[i];
            var name = ReadText(start);
            if (mat != null && (mat.Name != name || (version < 2 && mat.Orm.Length != 0)))
                throw new InvalidDataException($"Sidecar disagrees with material {i} in {mesh}");
            ReadImage(masks[i], start, i, mat?.Diffuse);
            ReadImage(false, start, i, mat?.Normal);
        }
        if (patches.Count == 0) return null;

        var buffer = new byte[65536];
        var temp = Path.Combine(destination, ".model-" + Guid.NewGuid().ToString("N"));
        try
        {
            input.Position = 0;
            using (var output = File.Create(temp))
            using (var writer = new BinaryWriter(output, Utf8))
            {
                void CopyUntil(long end)
                {
                    while (input.Position < end)
                    {
                        var n = (int)Math.Min(buffer.Length, end - input.Position);
                        input.ReadExactly(buffer.AsSpan(0,n));
                        writer.Write(buffer,0,n);
                    }
                }
                long newLength = length;
                foreach (var patch in patches.OrderBy(p => p.Offset))
                {
                    CopyUntil(patch.Offset);
                    var utf8 = Utf8.GetBytes(patch.Path);
                    writer.Write((uint)utf8.Length);
                    writer.Write(utf8);
                    if (patch.Offset >= start) newLength += utf8.Length + 4 - (patch.End - patch.Offset);
                    input.Position = patch.End;
                }
                CopyUntil(input.Length - 4);
                writer.Write(checked((uint)newLength));
            }
            using var packed = File.OpenRead(temp);
            var name = Convert.ToHexString(SHA256.HashData(packed)).ToLowerInvariant() + ".mesh";
            packed.Close();
            File.Move(temp, Path.Combine(destination, name), overwrite: true);
            return "_assets/" + name;
        }
        finally { File.Delete(temp); }
    }
}
