using System;
using System.IO;
using System.Linq;
using Primal.CliFramework;
using Xunit;

namespace PrimalEditor_Avalonia.Tests.Cli;

public sealed class FrameCaptureInfrastructureTests : IDisposable
{
    private readonly string _dir = Path.Combine(Path.GetTempPath(), "primal_cli_tests_" + Guid.NewGuid().ToString("N"));

    public FrameCaptureInfrastructureTests() => Directory.CreateDirectory(_dir);

    public void Dispose()
    {
        try { Directory.Delete(_dir, true); } catch { }
    }

    [Theory]
    [InlineData(0x0000, 0f)]          // +0
    [InlineData(0x8000, -0f)]         // -0
    [InlineData(0x3C00, 1f)]          // 1.0
    [InlineData(0xC000, -2f)]         // -2.0
    [InlineData(0x4000, 2f)]          // 2.0
    [InlineData(0x3555, 0.33325195f)] // ≈1/3
    public void HalfToFloat_MatchesKnownBinary16Values(ushort half, float expected)
    {
        Assert.Equal(expected, FrameMetrics.HalfToFloat(half), 5);
    }

    [Fact]
    public void ComputeFromRgba16F_SolidGrayFrameHasZeroVariance()
    {
        // 2x1 像素，RGB 均 0.5：luma = 0.5，方差 0，通道均值一致。
        // 缓冲内容就是半浮点位型（0x3800 = 0.5），小端字节序。
        var rgba = new byte[2 * 8];
        ushort[] bits = { 0x3800, 0x3800, 0x3800, 0x3C00 }; // R G B A = 0.5,0.5,0.5,1.0
        for (int p = 0; p < 2; p++)
            for (int c = 0; c < 4; c++)
                BitConverter.GetBytes(bits[c]).CopyTo(rgba, p * 8 + c * 2);

        var stats = FrameMetrics.ComputeFromRgba16F(rgba, 2);

        Assert.Equal(0.5, stats.MeanLuma, 4);
        Assert.Equal(0, stats.VarianceLuma, 6);
        Assert.Equal(0.5, stats.MeanR, 4);
        Assert.Equal(0.5, stats.MeanG, 4);
        Assert.Equal(0.5, stats.MeanB, 4);
        Assert.InRange(stats.MaxLuma, 0.4999, 0.5001);
    }

    [Fact]
    public void ComputeFromRgba16F_ContrastingPixelsProduceVariance()
    {
        // 黑像素 + 白像素：luma 均值 0.5，方差 0.25。
        var black = new byte[] { 0, 0, 0, 0, 0, 0, 0, 0 };
        var white = new byte[] { 0, 0x3C, 0, 0x3C, 0, 0x3C, 0, 0x3C }; // 1.0 ×4（小端半浮点）
        var rgba = black.Concat(white).ToArray();

        var stats = FrameMetrics.ComputeFromRgba16F(rgba, 2);

        Assert.Equal(0.5, stats.MeanLuma, 4);
        Assert.Equal(0.25, stats.VarianceLuma, 4);
        Assert.Equal(0, stats.MinLuma, 4);
        Assert.Equal(1, stats.MaxLuma, 4);
    }

    [Fact]
    public void ImageDiff_IdenticalMaxDeltaAndMetrics()
    {
        var (aPath, bPath) = WritePair(
            new Rgba8(100, 100, 100, 255),
            new Rgba8(100, 100, 100, 255));

        var result = ImageDiff.Compare(aPath, bPath);

        Assert.True(result.Identical);
        Assert.Equal(0, result.MaxAbsDelta);
        Assert.Equal(0, result.ChangedPixelCount);
    }

    [Fact]
    public void ImageDiff_ChangedPixelsCountedAndHeatmapWritten()
    {
        // 2x1：像素0 全通道 +30（超默认阈值 8），像素1 不变。
        var (aPath, bPath) = WritePair(
            new Rgba8(100, 100, 100, 255),
            new Rgba8(100, 130, 100, 255),
            secondPixel: new Rgba8(70, 70, 70, 255));
        var heatmap = Path.Combine(_dir, "sub", "heat.png");

        var result = ImageDiff.Compare(aPath, bPath, heatmap);

        Assert.False(result.Identical);
        Assert.Equal(30, result.MaxAbsDelta);
        Assert.Equal(1, result.ChangedPixelCount);
        Assert.Equal(0.5, result.ChangedPixelRatio, 6);
        Assert.True(File.Exists(heatmap), "热图未写出");
        Assert.True(new FileInfo(heatmap).Length > 0);

        var loadedHeatmap = PngImage.Load(heatmap);
        Assert.Equal(2, loadedHeatmap.Width);
        Assert.Equal(1, loadedHeatmap.Height);
        Assert.True(loadedHeatmap[0, 0].R > 0);
        Assert.Equal(new Rgba8(0, 0, 0, 255), loadedHeatmap[1, 0]);
    }

    [Fact]
    public void ImageDiff_SizeMismatchReportsSameSizeFalse()
    {
        var aPath = Path.Combine(_dir, "a.png");
        var bPath = Path.Combine(_dir, "b.png");
        MakeImage(aPath, 2, 1, new Rgba8(1, 2, 3, 255));
        MakeImage(bPath, 1, 1, new Rgba8(1, 2, 3, 255));

        var result = ImageDiff.Compare(aPath, bPath);

        Assert.False(result.SameSize);
        Assert.Equal((2, 1), (result.WidthA, result.HeightA));
        Assert.Equal((1, 1), (result.WidthB, result.HeightB));
    }

    [Fact]
    public void PngImage_RoundTripPreservesAllPixels()
    {
        var path = Path.Combine(_dir, "roundtrip.png");
        var src = new PngImage(3, 2);
        src[0, 0] = new Rgba8(10, 20, 30, 255);
        src[1, 0] = new Rgba8(40, 50, 60, 128);
        src[2, 0] = new Rgba8(70, 80, 90, 0);
        src[0, 1] = new Rgba8(255, 0, 127, 200);
        src[1, 1] = new Rgba8(0, 255, 64, 255);
        src[2, 1] = new Rgba8(12, 34, 56, 78);
        src.Save(path);

        var dst = PngImage.Load(path);
        Assert.Equal(3, dst.Width);
        Assert.Equal(2, dst.Height);
        Assert.Equal(src.Pixels, dst.Pixels);
    }

    [Fact]
    public void PngImage_DecodesRgbAndPaethFilteredPng()
    {
        // 2x2 8-bit RGB PNG encoded with Sub + Up + Paeth filters via hand-built chunks.
        using var ms = new MemoryStream();
        ms.Write(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 });

        static void WriteChunk(Stream s, string type, byte[] data)
        {
            byte[] t = System.Text.Encoding.ASCII.GetBytes(type);
            byte[] len = BitConverter.GetBytes(System.Net.IPAddress.HostToNetworkOrder(data.Length));
            s.Write(len);
            s.Write(t);
            s.Write(data);
            uint crc = 0xFFFFFFFFu;
            foreach (byte b in t.Concat(data))
            {
                crc ^= b;
                for (int k = 0; k < 8; k++)
                    crc = (crc & 1) != 0 ? 0xEDB88320u ^ (crc >> 1) : (crc >> 1);
            }
            crc ^= 0xFFFFFFFFu;
            s.Write(BitConverter.GetBytes(System.Net.IPAddress.HostToNetworkOrder(unchecked((int)crc))));
        }

        // IHDR: 2x2, bitDepth=8, colorType=2 (RGB)
        WriteChunk(ms, "IHDR", [0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0]);

        // Row 0 (Sub filter=1): (10,20,30), (15,25,35) -> deltas (10,20,30), (5,5,5)
        // Row 1 (Paeth filter=4): (20,30,40), (30,40,50)
        //   pixel (0,1): a=0, b=(10,20,30), c=0 -> pred=(10,20,30) -> raw=(10,10,10)
        //   pixel (1,1): a=(20,30,40), b=(15,25,35), c=(10,20,30) -> p=(25,35,45), pa=5, pb=10, pc=15 -> pred=a=(20,30,40) -> raw=(10,10,10)
        byte[] rawRows =
        [
            1, 10, 20, 30, 5, 5, 5,
            4, 10, 10, 10, 10, 10, 10,
        ];
        using var compressed = new MemoryStream();
        using (var zlib = new System.IO.Compression.ZLibStream(compressed, System.IO.Compression.CompressionLevel.Fastest, true))
            zlib.Write(rawRows);
        WriteChunk(ms, "IDAT", compressed.ToArray());
        WriteChunk(ms, "IEND", []);

        ms.Position = 0;
        var img = PngImage.Load(ms);
        Assert.Equal(new Rgba8(10, 20, 30, 255), img[0, 0]);
        Assert.Equal(new Rgba8(15, 25, 35, 255), img[1, 0]);
        Assert.Equal(new Rgba8(20, 30, 40, 255), img[0, 1]);
        Assert.Equal(new Rgba8(30, 40, 50, 255), img[1, 1]);
    }

    private (string A, string B) WritePair(Rgba8 firstA, Rgba8 firstB, Rgba8? secondPixel = null)
    {
        var aPath = Path.Combine(_dir, "a.png");
        var bPath = Path.Combine(_dir, "b.png");
        MakeImage(aPath, 2, 1, firstA, secondPixel);
        MakeImage(bPath, 2, 1, firstB, secondPixel);
        return (aPath, bPath);
    }

    private static void MakeImage(string path, int width, int height, Rgba8 first, Rgba8? second = null)
    {
        var image = new PngImage(width, height);
        image[0, 0] = first;
        if (second.HasValue && width > 1)
            image[1, 0] = second.Value;
        image.Save(path);
    }
}
