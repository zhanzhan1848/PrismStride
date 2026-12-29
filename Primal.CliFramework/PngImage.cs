using System;
using System.Buffers.Binary;
using System.IO;
using System.IO.Compression;

namespace Primal.CliFramework;

/// <summary>
/// 8-bit RGBA pixel used by <see cref="PngImage"/> and <see cref="ImageDiff"/>.
/// </summary>
public readonly record struct Rgba8(byte R, byte G, byte B, byte A = 255);

/// <summary>
/// Minimal, zero-dependency RFC 2083 PNG reader/writer backed by .NET's built-in
/// <see cref="ZLibStream"/>. Supports standard PNG color types (0/2/3/4/6), bit depths
/// (1/2/4/8/16), <c>PLTE</c>/<c>tRNS</c>, all 5 scanline filters, and Adam7 interlacing.
/// </summary>
public sealed class PngImage
{
    private const long MaxPixelCount = 268_435_456L; // 256M pixels (~1 GiB RGBA)
    private static ReadOnlySpan<byte> PngSignature => [137, 80, 78, 71, 13, 10, 26, 10];
    private static readonly uint[] CrcTable = BuildCrcTable();

    private static readonly int[] Adam7StartX = [0, 4, 0, 2, 0, 1, 0];
    private static readonly int[] Adam7StepX = [8, 8, 4, 4, 2, 2, 1];
    private static readonly int[] Adam7StartY = [0, 0, 4, 0, 2, 0, 1];
    private static readonly int[] Adam7StepY = [8, 8, 8, 4, 4, 2, 2];

    public int Width { get; }
    public int Height { get; }
    public Rgba8[] Pixels { get; }

    public PngImage(int width, int height)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        long total = (long)width * height;
        if (total > MaxPixelCount)
            throw new InvalidDataException($"PNG dimensions {width}x{height} exceed maximum supported pixel count.");

        Width = width;
        Height = height;
        Pixels = new Rgba8[total];
    }

    public PngImage(int width, int height, Rgba8[] pixels)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(width);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(height);
        ArgumentNullException.ThrowIfNull(pixels);
        long total = (long)width * height;
        if (pixels.Length != total)
            throw new ArgumentException($"Expected {total} pixels for {width}x{height}, got {pixels.Length}.", nameof(pixels));

        Width = width;
        Height = height;
        Pixels = pixels;
    }

    public Rgba8 this[int x, int y]
    {
        get
        {
            if ((uint)x >= (uint)Width || (uint)y >= (uint)Height)
                throw new ArgumentOutOfRangeException($"Pixel ({x}, {y}) is outside {Width}x{Height}.");
            return Pixels[y * Width + x];
        }
        set
        {
            if ((uint)x >= (uint)Width || (uint)y >= (uint)Height)
                throw new ArgumentOutOfRangeException($"Pixel ({x}, {y}) is outside {Width}x{Height}.");
            Pixels[y * Width + x] = value;
        }
    }

    public static PngImage Load(string path)
    {
        using var fs = File.OpenRead(path);
        return Load(fs);
    }

    public static PngImage Load(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        Span<byte> sig = stackalloc byte[8];
        ReadExact(stream, sig);
        if (!sig.SequenceEqual(PngSignature))
            throw new InvalidDataException("Invalid PNG signature.");

        bool hasIhdr = false;
        int width = 0, height = 0;
        byte bitDepth = 0, colorType = 0, interlace = 0;
        byte[]? palette = null;
        byte[]? trns = null;
        using var idat = new MemoryStream();
        Span<byte> header = stackalloc byte[8];
        Span<byte> crcBuf = stackalloc byte[4];

        while (true)
        {
            int read = ReadUpTo(stream, header);
            if (read == 0)
                throw new InvalidDataException("Unexpected end of PNG stream before IEND.");
            if (read < 8)
                throw new InvalidDataException("Truncated PNG chunk header.");

            uint length = BinaryPrimitives.ReadUInt32BigEndian(header[..4]);
            if (length > int.MaxValue)
                throw new InvalidDataException($"PNG chunk length {length} exceeds maximum supported size.");

            uint type = BinaryPrimitives.ReadUInt32BigEndian(header[4..8]);
            byte[] data = length == 0 ? [] : new byte[length];
            if (length > 0)
                ReadExact(stream, data);

            ReadExact(stream, crcBuf);
            uint expectedCrc = BinaryPrimitives.ReadUInt32BigEndian(crcBuf);
            uint actualCrc = ComputeCrc(header[4..8], data);
            if (actualCrc != expectedCrc)
                throw new InvalidDataException($"PNG chunk CRC mismatch (expected 0x{expectedCrc:X8}, got 0x{actualCrc:X8}).");

            switch (type)
            {
                case 0x49484452: // IHDR
                    if (hasIhdr || data.Length != 13)
                        throw new InvalidDataException("Invalid or duplicate IHDR chunk.");
                    width = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(0, 4));
                    height = BinaryPrimitives.ReadInt32BigEndian(data.AsSpan(4, 4));
                    bitDepth = data[8];
                    colorType = data[9];
                    byte compression = data[10];
                    byte filter = data[11];
                    interlace = data[12];
                    ValidateHeader(width, height, bitDepth, colorType, compression, filter, interlace);
                    hasIhdr = true;
                    break;

                case 0x504C5445: // PLTE
                    if (data.Length == 0 || data.Length % 3 != 0 || data.Length > 256 * 3)
                        throw new InvalidDataException("Invalid PLTE chunk.");
                    palette = data;
                    break;

                case 0x74524E53: // tRNS
                    trns = data;
                    break;

                case 0x49444154: // IDAT
                    if (!hasIhdr)
                        throw new InvalidDataException("IDAT encountered before IHDR.");
                    idat.Write(data, 0, data.Length);
                    break;

                case 0x49454E44: // IEND
                    if (!hasIhdr)
                        throw new InvalidDataException("IEND encountered before IHDR.");
                    return DecodePixels(width, height, bitDepth, colorType, interlace, palette, trns, idat);

                default:
                    // Ignore ancillary chunks (sRGB, gAMA, pHYs, tEXt, iCCP, etc.).
                    // Reject unknown critical chunks (bit 5 of first byte == 0).
                    if ((header[4] & 0x20) == 0)
                        throw new InvalidDataException($"Unsupported critical PNG chunk 0x{type:X8}.");
                    break;
            }
        }
    }

    public void Save(string path)
    {
        var dir = Path.GetDirectoryName(path);
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        using var fs = File.Create(path);
        Save(fs);
    }

    public void Save(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);

        stream.Write(PngSignature);

        Span<byte> ihdr = stackalloc byte[13];
        BinaryPrimitives.WriteInt32BigEndian(ihdr[0..4], Width);
        BinaryPrimitives.WriteInt32BigEndian(ihdr[4..8], Height);
        ihdr[8] = 8; // bit depth
        ihdr[9] = 6; // RGBA
        ihdr[10] = 0; // deflate
        ihdr[11] = 0; // adaptive filtering
        ihdr[12] = 0; // non-interlaced
        WriteChunk(stream, "IHDR"u8, ihdr);

        using var idat = new MemoryStream();
        using (var zlib = new ZLibStream(idat, CompressionLevel.Optimal, leaveOpen: true))
        {
            byte[] row = new byte[1 + Width * 4];
            row[0] = 0; // Filter: None
            for (int y = 0; y < Height; y++)
            {
                int rowStart = y * Width;
                int dst = 1;
                for (int x = 0; x < Width; x++)
                {
                    var p = Pixels[rowStart + x];
                    row[dst++] = p.R;
                    row[dst++] = p.G;
                    row[dst++] = p.B;
                    row[dst++] = p.A;
                }
                zlib.Write(row, 0, row.Length);
            }
        }

        WriteChunk(stream, "IDAT"u8, idat.GetBuffer().AsSpan(0, (int)idat.Length));
        WriteChunk(stream, "IEND"u8, ReadOnlySpan<byte>.Empty);
    }

    private static void ValidateHeader(int width, int height, byte bitDepth, byte colorType,
        byte compression, byte filter, byte interlace)
    {
        if (width <= 0 || height <= 0 || (long)width * height > MaxPixelCount)
            throw new InvalidDataException($"Invalid PNG dimensions: {width}x{height}.");
        if (compression != 0 || filter != 0 || (interlace != 0 && interlace != 1))
            throw new InvalidDataException($"Unsupported PNG compression={compression}, filter={filter}, interlace={interlace}.");

        bool validDepth = colorType switch
        {
            0 => bitDepth is 1 or 2 or 4 or 8 or 16,
            2 => bitDepth is 8 or 16,
            3 => bitDepth is 1 or 2 or 4 or 8,
            4 => bitDepth is 8 or 16,
            6 => bitDepth is 8 or 16,
            _ => false,
        };
        if (!validDepth)
            throw new InvalidDataException($"Invalid PNG colorType={colorType} / bitDepth={bitDepth}.");
    }

    private static PngImage DecodePixels(int width, int height, byte bitDepth, byte colorType,
        byte interlace, byte[]? palette, byte[]? trns, MemoryStream idat)
    {
        if (colorType == 3 && palette == null)
            throw new InvalidDataException("Indexed PNG is missing PLTE chunk.");

        int channels = colorType switch
        {
            0 => 1,
            2 => 3,
            3 => 1,
            4 => 2,
            6 => 4,
            _ => throw new InvalidDataException($"Unsupported PNG colorType={colorType}."),
        };

        int bitsPerPixel = channels * bitDepth;
        int filterBpp = Math.Max(1, (bitsPerPixel + 7) / 8);

        long expectedRawBytes = 0;
        if (interlace == 0)
        {
            expectedRawBytes = (long)height * (1L + (((long)width * bitsPerPixel + 7) / 8));
        }
        else
        {
            for (int p = 0; p < 7; p++)
            {
                int pw = (width - Adam7StartX[p] + Adam7StepX[p] - 1) / Adam7StepX[p];
                int ph = (height - Adam7StartY[p] + Adam7StepY[p] - 1) / Adam7StepY[p];
                if (pw > 0 && ph > 0)
                    expectedRawBytes += (long)ph * (1L + (((long)pw * bitsPerPixel + 7) / 8));
            }
        }

        if (expectedRawBytes > int.MaxValue)
            throw new InvalidDataException("Decompressed PNG scanline buffer exceeds supported size.");

        idat.Position = 0;
        byte[] raw = new byte[expectedRawBytes];
        using (var zlib = new ZLibStream(idat, CompressionMode.Decompress, leaveOpen: true))
            ReadExact(zlib, raw);

        var image = new PngImage(width, height);
        int rawOffset = 0;

        if (interlace == 0)
        {
            DecodePass(raw, ref rawOffset, width, height, 0, 1, 0, 1,
                bitDepth, colorType, bitsPerPixel, filterBpp, palette, trns, image);
        }
        else
        {
            for (int p = 0; p < 7; p++)
            {
                int pw = (width - Adam7StartX[p] + Adam7StepX[p] - 1) / Adam7StepX[p];
                int ph = (height - Adam7StartY[p] + Adam7StepY[p] - 1) / Adam7StepY[p];
                if (pw <= 0 || ph <= 0)
                    continue;
                DecodePass(raw, ref rawOffset, pw, ph, Adam7StartX[p], Adam7StepX[p], Adam7StartY[p], Adam7StepY[p],
                    bitDepth, colorType, bitsPerPixel, filterBpp, palette, trns, image);
            }
        }

        return image;
    }

    private static void DecodePass(byte[] raw, ref int rawOffset,
        int passWidth, int passHeight, int startX, int stepX, int startY, int stepY,
        byte bitDepth, byte colorType, int bitsPerPixel, int filterBpp,
        byte[]? palette, byte[]? trns, PngImage dest)
    {
        int stride = (int)(((long)passWidth * bitsPerPixel + 7) / 8);
        byte[] prev = new byte[stride];
        byte[] curr = new byte[stride];

        for (int py = 0; py < passHeight; py++)
        {
            byte filterType = raw[rawOffset++];
            UnfilterScanline(filterType, raw.AsSpan(rawOffset, stride), prev, curr, filterBpp);
            rawOffset += stride;

            int y = startY + py * stepY;
            int rowBase = y * dest.Width;

            for (int px = 0; px < passWidth; px++)
            {
                int x = startX + px * stepX;
                dest.Pixels[rowBase + x] = ReadPixel(curr, px, bitDepth, colorType, palette, trns);
            }

            (prev, curr) = (curr, prev);
        }
    }

    private static void UnfilterScanline(byte filterType, ReadOnlySpan<byte> src,
        ReadOnlySpan<byte> prev, Span<byte> dst, int bpp)
    {
        switch (filterType)
        {
            case 0: // None
                src.CopyTo(dst);
                break;

            case 1: // Sub
                for (int i = 0; i < src.Length; i++)
                {
                    byte left = i >= bpp ? dst[i - bpp] : (byte)0;
                    dst[i] = (byte)(src[i] + left);
                }
                break;

            case 2: // Up
                for (int i = 0; i < src.Length; i++)
                    dst[i] = (byte)(src[i] + prev[i]);
                break;

            case 3: // Average
                for (int i = 0; i < src.Length; i++)
                {
                    int left = i >= bpp ? dst[i - bpp] : 0;
                    int up = prev[i];
                    dst[i] = (byte)(src[i] + ((left + up) >> 1));
                }
                break;

            case 4: // Paeth
                for (int i = 0; i < src.Length; i++)
                {
                    int a = i >= bpp ? dst[i - bpp] : 0;
                    int b = prev[i];
                    int c = i >= bpp ? prev[i - bpp] : 0;
                    dst[i] = (byte)(src[i] + PaethPredictor(a, b, c));
                }
                break;

            default:
                throw new InvalidDataException($"Unknown PNG scanline filter type {filterType}.");
        }
    }

    private static int PaethPredictor(int a, int b, int c)
    {
        int p = a + b - c;
        int pa = Math.Abs(p - a);
        int pb = Math.Abs(p - b);
        int pc = Math.Abs(p - c);
        if (pa <= pb && pa <= pc) return a;
        return pb <= pc ? b : c;
    }

    private static Rgba8 ReadPixel(ReadOnlySpan<byte> row, int x, byte bitDepth, byte colorType,
        byte[]? palette, byte[]? trns)
    {
        switch (colorType)
        {
            case 6: // RGBA
                if (bitDepth == 8)
                {
                    int o = x * 4;
                    return new Rgba8(row[o], row[o + 1], row[o + 2], row[o + 3]);
                }
                else
                {
                    int o = x * 8;
                    return new Rgba8(row[o], row[o + 2], row[o + 4], row[o + 6]);
                }

            case 2: // RGB
                if (bitDepth == 8)
                {
                    int o = x * 3;
                    byte r = row[o], g = row[o + 1], b = row[o + 2];
                    byte a = (trns != null && trns.Length >= 6
                        && r == trns[1] && g == trns[3] && b == trns[5]) ? (byte)0 : (byte)255;
                    return new Rgba8(r, g, b, a);
                }
                else
                {
                    int o = x * 6;
                    ushort r16 = BinaryPrimitives.ReadUInt16BigEndian(row.Slice(o, 2));
                    ushort g16 = BinaryPrimitives.ReadUInt16BigEndian(row.Slice(o + 2, 2));
                    ushort b16 = BinaryPrimitives.ReadUInt16BigEndian(row.Slice(o + 4, 2));
                    byte a = (trns != null && trns.Length >= 6
                        && r16 == BinaryPrimitives.ReadUInt16BigEndian(trns.AsSpan(0, 2))
                        && g16 == BinaryPrimitives.ReadUInt16BigEndian(trns.AsSpan(2, 2))
                        && b16 == BinaryPrimitives.ReadUInt16BigEndian(trns.AsSpan(4, 2))) ? (byte)0 : (byte)255;
                    return new Rgba8((byte)(r16 >> 8), (byte)(g16 >> 8), (byte)(b16 >> 8), a);
                }

            case 4: // Grayscale + Alpha
                if (bitDepth == 8)
                {
                    int o = x * 2;
                    byte g = row[o];
                    return new Rgba8(g, g, g, row[o + 1]);
                }
                else
                {
                    int o = x * 4;
                    byte g = row[o];
                    return new Rgba8(g, g, g, row[o + 2]);
                }

            case 0: // Grayscale
            {
                ushort sample = ReadSubOrWideSample(row, x, bitDepth);
                byte a = (trns != null && trns.Length >= 2
                    && sample == BinaryPrimitives.ReadUInt16BigEndian(trns.AsSpan(0, 2))) ? (byte)0 : (byte)255;
                byte g = bitDepth switch
                {
                    16 => (byte)(sample >> 8),
                    8 => (byte)sample,
                    _ => (byte)(sample * 255 / ((1 << bitDepth) - 1)),
                };
                return new Rgba8(g, g, g, a);
            }

            case 3: // Indexed
            {
                int idx = ReadSubOrWideSample(row, x, bitDepth);
                int po = idx * 3;
                if (palette == null || po + 2 >= palette.Length)
                    throw new InvalidDataException($"PNG palette index {idx} out of range.");
                byte a = (trns != null && idx < trns.Length) ? trns[idx] : (byte)255;
                return new Rgba8(palette[po], palette[po + 1], palette[po + 2], a);
            }

            default:
                throw new InvalidDataException($"Unsupported PNG colorType={colorType}.");
        }
    }

    private static ushort ReadSubOrWideSample(ReadOnlySpan<byte> row, int x, byte bitDepth)
    {
        if (bitDepth == 8) return row[x];
        if (bitDepth == 16) return BinaryPrimitives.ReadUInt16BigEndian(row.Slice(x * 2, 2));

        int pixelsPerByte = 8 / bitDepth;
        int byteIdx = x / pixelsPerByte;
        int shift = 8 - bitDepth * ((x % pixelsPerByte) + 1);
        int mask = (1 << bitDepth) - 1;
        return (ushort)((row[byteIdx] >> shift) & mask);
    }

    private static void WriteChunk(Stream stream, ReadOnlySpan<byte> type, ReadOnlySpan<byte> data)
    {
        Span<byte> len = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(len, (uint)data.Length);
        stream.Write(len);
        stream.Write(type);
        if (!data.IsEmpty)
            stream.Write(data);

        Span<byte> crc = stackalloc byte[4];
        BinaryPrimitives.WriteUInt32BigEndian(crc, ComputeCrc(type, data));
        stream.Write(crc);
    }

    private static void ReadExact(Stream stream, Span<byte> buffer)
    {
        int total = 0;
        while (total < buffer.Length)
        {
            int n = stream.Read(buffer[total..]);
            if (n == 0)
                throw new InvalidDataException("Unexpected end of PNG stream.");
            total += n;
        }
    }

    private static int ReadUpTo(Stream stream, Span<byte> buffer)
    {
        int total = 0;
        while (total < buffer.Length)
        {
            int n = stream.Read(buffer[total..]);
            if (n == 0)
                break;
            total += n;
        }
        return total;
    }

    private static uint ComputeCrc(ReadOnlySpan<byte> type, ReadOnlySpan<byte> data)
    {
        uint crc = 0xFFFFFFFFu;
        foreach (byte b in type)
            crc = CrcTable[(crc ^ b) & 0xFF] ^ (crc >> 8);
        foreach (byte b in data)
            crc = CrcTable[(crc ^ b) & 0xFF] ^ (crc >> 8);
        return crc ^ 0xFFFFFFFFu;
    }

    private static uint[] BuildCrcTable()
    {
        var table = new uint[256];
        for (uint n = 0; n < 256; n++)
        {
            uint c = n;
            for (int k = 0; k < 8; k++)
                c = (c & 1) != 0 ? 0xEDB88320u ^ (c >> 1) : (c >> 1);
            table[n] = c;
        }
        return table;
    }
}
