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
    internal static string? Package(string mesh, string source, string destination)
    {
        using var input = File.OpenRead(mesh);
        if (input.Length < 16) return null;
        using var reader = new BinaryReader(input, Utf8, leaveOpen: true);
        input.Position = input.Length - 8;
        if (reader.ReadUInt32() != Magic) return null;
        var length = reader.ReadUInt32();
        if (length < 16 || length > input.Length) throw new InvalidDataException("Invalid SMAT length in " + mesh);
        var start = input.Length - length;
        input.Position = start;
        var version = reader.ReadUInt32();
        var count = reader.ReadUInt32();
        // ModelSurfaceMaterial.h v2 appends a second length-prefixed path per record.
        if (version is not (1 or 2) || count > (length - 16) / (version == 2 ? 36u : 32u))
            throw new InvalidDataException("Invalid SMAT header in " + mesh);

        var patches = new List<(long Offset, long End, string Path)>();
        var masks = new bool[count];
        string ReadText(long limit)
        {
            var size = reader.ReadUInt32();
            if (size > 65535 || input.Position + size > limit)
                throw new InvalidDataException("Invalid cooked material string in " + mesh);
            return Utf8.GetString(reader.ReadBytes((int)size));
        }
        void ReadImage(bool needed, long limit)
        {
            var offset = input.Position;
            var reference = ReadText(limit).Replace('\\', Path.DirectorySeparatorChar);
            if (!needed || reference.Length == 0) return;
            var file = Path.GetFullPath(reference, Path.GetDirectoryName(mesh)!);
            if (!File.Exists(file)) file = Path.GetFullPath(reference, Path.GetDirectoryName(source)!);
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
        for (var i = 0; i < count; ++i)
        {
            input.Position += 24;
            var flags = reader.ReadUInt32();
            if (flags > 3) throw new InvalidDataException("Invalid SMAT flags in " + mesh);
            masks[i] = (flags & 1) != 0;
            ReadImage(true, input.Length - 8); // emission
            if (version == 2) ReadImage(true, input.Length - 8); // ORM
        }
        if (input.Position != input.Length - 8) throw new InvalidDataException("Invalid SMAT records in " + mesh);
        input.Position = 0;
        ReadText(start);
        if (reader.ReadUInt32() != count) throw new InvalidDataException("Cooked material counts disagree in " + mesh);
        foreach (var mask in masks)
        {
            ReadText(start);
            ReadImage(mask, start);
            ReadText(start);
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
