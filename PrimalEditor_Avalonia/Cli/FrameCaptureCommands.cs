using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Primal.CliFramework;
using PrimalEditor_Avalonia.Native;
using PrimalEditor_Avalonia.Views.Engine3D;
using System.Threading.Tasks;

namespace PrimalEditor_Avalonia.Cli;

/// <summary>
/// 帧捕获三层（CLI 规划 §5.3）：metrics（标量遥测，成本最低，agent 排查
/// 多帧问题的首选入口）→ record（帧序列落盘）→ diff（基线/帧间对比，
/// 自动测试共用）。设计约束：帧数据走文件系统/回读缓冲，JSON 消息只带
/// 元数据与标量；全部帧操作持有视口互锁，不卡渲染主循环。
/// </summary>
public sealed class FrameCaptureCommands
{
    private const int MaxFrames = 240;

    [CliCommand("editor.record",
        Description = "连续渲染 N 帧并逐帧存 PNG 到目录（frame_0000.png 起）。用于多帧故障取证" +
                      "（闪烁/撕裂/渐黑）与「看→改→验证」的时域证据。帧间引擎由渲染 tick 正常推进，" +
                      "每帧真实耗时在 frameMs 中。frames ≤ 240；out 必须为绝对路径（目录自动创建）。" +
                      "可选 video=xx.mp4：录后用外部 ffmpeg 编码（可选依赖，缺失时 videoEncoded=false " +
                      "并保留 PNG 序列，不影响成功）。3D 视口未初始化返回 NOT_READY。",
        Example = """{"frames":30,"out":"/tmp/record"}""")]
    public object Record(int frames = 30, string @out = "", string? video = null)
    {
        if (frames is < 1 or > MaxFrames)
            throw CliError.InvalidParams($"frames 取值 1..{MaxFrames}", "诊断场景 30 帧通常足够定位闪烁");
        if (string.IsNullOrWhiteSpace(@out))
            throw CliError.InvalidParams("out 不能为空", @"示例: {""frames"":30,""out"":""/tmp/record""}");
        var dir = ResolveDirectory(@out);

        var viewport = RequireViewport();
        if (!viewport.TryRecordFrames(frames, dir, out var files, out var width, out var height, out var frameMs))
            throw new CliError(CliErrorCodes.EngineError,
                "帧序列捕获失败（视口未完成首次渲染或引擎忙）",
                "稍候重试；已写出的帧保留在输出目录可供取证");

        string? videoPath = null;
        bool videoEncoded = false;
        string? videoHint = null;
        if (!string.IsNullOrWhiteSpace(video))
        {
            videoPath = Path.IsPathRooted(video!) ? video : Path.GetFullPath(video!);
            var videoDir = Path.GetDirectoryName(videoPath);
            if (!string.IsNullOrEmpty(videoDir)) Directory.CreateDirectory(videoDir);
            (videoEncoded, videoHint) = EncodeVideo(dir, videoPath, width, height);
        }

        return new
        {
            dir = dir,
            frames = files.Count,
            width,
            height,
            avgFrameMs = Math.Round(frameMs.Count == 0 ? 0 : frameMs.Average(), 2),
            video = videoPath,
            videoEncoded,
            videoHint,
            files,
        };
    }

    /// <summary>
    /// 用外部 ffmpeg 把 PNG 帧序列编码成视频（规划 §5.3 第 2 层：视频是 record 的
    /// 输出选项，不是独立能力）。实现已抽取到 <see cref="Common.VideoEncoder"/>
    /// （sequence.render 与 Run 录制共用）；ffmpeg 缺失/失败不影响 PNG 主产物。
    /// </summary>
    private static (bool encoded, string? hint) EncodeVideo(string framesDir, string videoPath, int width, int height)
        => Common.VideoEncoder.EncodePngSequence(framesDir, videoPath, width, height, framerate: 30);

    [CliCommand("editor.metrics",
        Description = "连续渲染 N 帧并输出每帧标量遥测（Rec.709 均亮度/方差/min/max/通道均值，HDR 原值不截断）。" +
                      "排查闪烁/过曝/渐黑的首选入口——标量序列成本比图像回读低几个量级，" +
                      "先看它异常再 editor.record 拉帧序列。frames ≤ 240，耗时约 frames×(渲染+回读)。" +
                      "3D 视口未初始化返回 NOT_READY。",
        Example = """{"frames":60}""")]
    public async Task<object> Metrics(int frames = 30)
    {
        if (frames is < 1 or > MaxFrames)
            throw CliError.InvalidParams($"frames 取值 1..{MaxFrames}");
        var viewport = RequireViewport();

        var samples = new List<object>(frames);
        var captureMs = new List<double>(frames);
        int width = 0, height = 0;
        for (int i = 0; i < frames; i++)
        {
            var sw = System.Diagnostics.Stopwatch.StartNew();
            if (!viewport.TryReadFramePixels(out var rgba, out width, out height))
                throw new CliError(CliErrorCodes.EngineError,
                    $"第 {i} 帧读回失败（视口未就绪或引擎忙）",
                    "先 editor.ping 确认 engineInitialized，稍候重试");
            var stats = FrameMetrics.ComputeFromRgba16F(rgba, width * height);
            captureMs.Add(sw.Elapsed.TotalMilliseconds);
            samples.Add(new
            {
                index = i,
                captureMs = Math.Round(captureMs[^1], 2),
                meanLuma = stats.MeanLuma,
                varianceLuma = stats.VarianceLuma,
                minLuma = stats.MinLuma,
                maxLuma = stats.MaxLuma,
                meanR = stats.MeanR,
                meanG = stats.MeanG,
                meanB = stats.MeanB,
            });

            // 让出 UI 线程一拍：排空 socket 队列里等编组的编辑命令——
            // 否则整个采样循环独占主线程，"注入闪烁 → 遥测观察"的闭环
            // 会退化成"先编辑完再采样"（DoD #6 实验中发现）。
            await Avalonia.Threading.Dispatcher.UIThread.InvokeAsync(() => { });
        }

        return new
        {
            frames = samples.Count,
            width,
            height,
            totalMs = Math.Round(captureMs.Sum(), 1),
            samples,
        };
    }

    [CliCommand("editor.diff",
        Description = "逐像素对比两张 PNG（RGB 通道差），输出 meanAbsDelta/maxAbsDelta/changedPixelRatio" +
                      "（任一通道差 > threshold 的像素占比，threshold 默认 8/255）。" +
                      "out 可选：写出差异热图（黑=相同，亮度=差异，红黄白=幅度递增），" +
                      "把「哪里在变」直接可视化。尺寸不同时 sameSize=false。" +
                      "自动测试的基线对比与 agent 改前/改后对比共用本命令。",
        Example = """{"a":"/tmp/before.png","b":"/tmp/after.png","out":"/tmp/diff.png","threshold":8}""")]
    public object Diff(string a, string b, string? @out = null, int threshold = ImageDiff.DefaultThreshold)
    {
        if (string.IsNullOrWhiteSpace(a) || string.IsNullOrWhiteSpace(b))
            throw CliError.InvalidParams("a/b 两个图像路径都不能为空");
        if (threshold is < 0 or > 255)
            throw CliError.InvalidParams("threshold 取值 0..255");
        if (!File.Exists(a)) throw CliError.NotFound($"图像 {a}", "确认路径；截图用 editor.screenshot");
        if (!File.Exists(b)) throw CliError.NotFound($"图像 {b}", "确认路径；截图用 editor.screenshot");

        string? heatmap = null;
        if (!string.IsNullOrWhiteSpace(@out))
        {
            heatmap = Path.IsPathRooted(@out) ? @out : Path.GetFullPath(@out);
        }

        var result = ImageDiff.Compare(a, b, heatmap, threshold);
        return new
        {
            sameSize = result.SameSize,
            identical = result.Identical,
            sizeA = new[] { result.WidthA, result.HeightA },
            sizeB = new[] { result.WidthB, result.HeightB },
            meanAbsDelta = result.MeanAbsDelta,
            maxAbsDelta = result.MaxAbsDelta,
            changedPixelRatio = result.ChangedPixelRatio,
            changedPixelCount = result.ChangedPixelCount,
            threshold,
            heatmap,
            // 自动测试判定口径：identical=严格逐像素一致；changedPixelRatio ≤ 容差即通过
            verdict = result.Identical ? "identical"
                : !result.SameSize ? "different-size"
                : result.ChangedPixelRatio == 0 ? "within-threshold" : "different",
        };
    }

    // ---- Pass Debug View（视口实时 pass 可视化） ----------------------------

    /// <summary>按名解析引擎 pass 视图（引擎侧单一事实源，大小写不敏感）。</summary>
    private static int? ResolvePassDebugView(string view)
    {
        var count = NativeEngineBridge.PipelineGetPassDebugViewCount();
        for (uint i = 0; i < count; i++)
        {
            var name = NativeEngineBridge.PipelineGetPassDebugViewName(i);
            if (name != null && string.Equals(name, view.Trim(), StringComparison.OrdinalIgnoreCase))
                return (int)i;
        }
        return null;
    }

    [CliCommand("editor.pass-view",
        Description = "切换视口 pass 可视化视图（整屏显示该 pass 结果）。可选值由引擎枚举：off/albedo/normal/orm/" +
                      "depth/velocity/visibility/meshlet/cluster/mesh/ssao/deferred/gi_indirect/spgi/sc_atlas/" +
                      "sc_albedo/sc_normal/sc_depth/spgi_raw/sc_emissive/sc_shadow/sc_indirect/sc_tile/sc_tile_aux" +
                      "（editor.schema 返回的命令描述为准）。前置：选中非 off 视图会强制编辑器切到完整渲染图" +
                      "路径，off 恢复最新基础预设。可选 renderPreset=0..3 同步切换工具栏基础预设，需打开世界编辑器。失败语义：未知名返回 InvalidParams 并" +
                      "附合法名单；目标 pass 未启用/内容未就绪时引擎回退正常画面（日志提示），命令仍成功。" +
                      "返回 shadow、ssao、ddgi 三项原生配置开关，不代表本帧已绘制。editor.pass-capture 可一步切视图+截图。",
        Example = """{"view":"albedo"}""")]
    public object PassView(string view, int? renderPreset = null, CliRequest? request = null)
    {
        request?.ThrowIfCancelled();
        if (string.IsNullOrWhiteSpace(view))
            throw CliError.InvalidParams("view 不能为空", @"示例: {""view"":""albedo""}");
        var index = ResolvePassDebugView(view)
            ?? throw CliError.InvalidParams($"未知 pass 视图 '{view}'",
                "合法值见 editor.schema 的本命令描述；常用：off/albedo/normal/depth/visibility/meshlet/ssao/gi_indirect");
        var world = EditorServices.WorldEditor;
        if (renderPreset is int preset)
        {
            if (preset is < 0 or > 3) throw CliError.InvalidParams("renderPreset 必须为 0..3");
            if (world == null) throw CliError.NotReady("世界编辑器未就绪", "请先打开项目");
            if (world.EditorRenderModeIndex == preset) world.ApplyViewportPreset(explicitSelection: true);
            else world.EditorRenderModeIndex = preset;
        }
        if (world != null) world.PassDebugViewIndex = index;
        if (NativeEngineBridge.PipelineGetPassDebugView() != (uint)index)
            NativeEngineBridge.PipelineSetPassDebugView((uint)index);
        return new { view = view.ToLowerInvariant(), index,
            applied = NativeEngineBridge.PipelineGetPassDebugView() == (uint)index,
            shadow = NativeEngineBridge.IsRenderPassEnabled(NativeEngineBridge.RenderPassId.Shadow),
            ssao = NativeEngineBridge.IsRenderPassEnabled(NativeEngineBridge.RenderPassId.SSAO),
            ddgi = NativeEngineBridge.IsRenderPassEnabled(NativeEngineBridge.RenderPassId.DDGI),
            preset = world?.EditorRenderModeIndex, forward = NativeEngineBridge.PipelineIsEditorMode() };
    }

    [CliCommand("editor.pass-capture",
        Description = "以视口相机渲染一帧并保存 PNG。path 相对编辑器工作目录或为绝对路径，自动建目录。" +
                      "view 省略时沿用当前视图。restore=true 成功后恢复原视图，默认 false 保留所选视图，失败总是恢复。" +
                      "strict=true 仅限编辑器相机和 hdr（RGBA16F），要求本帧目标通道已绘制并完成，禁用 HUD。" +
                      "返回 sourceFrame（从 0 起的管线帧号）、capturedView、forward 和编辑器场景代次。" +
                      "兼容模式允许回退，ldr 沿用主 RT，通道与帧号未经验证。视图或格式无效返回 INVALID_PARAMS，" +
                      "视口未就绪返回 NOT_READY，严格源缺失、读取或写入失败返回 ENGINE_ERROR。",
        Example = """{"path":"/tmp/albedo.png","view":"albedo","restore":true,"strict":true}""")]
    public object PassCapture(string path, string? view = null, bool restore = false, string format = "hdr",
        bool strict = false, CliRequest? request = null)
    {
        if (string.IsNullOrWhiteSpace(path)) throw CliError.InvalidParams("path 不能为空");
        if (format is not ("hdr" or "ldr") || (strict && format != "hdr"))
            throw CliError.InvalidParams("format 取值 hdr|ldr，严格捕获仅支持 hdr");

        var viewport = RequireViewport();
        uint previous = NativeEngineBridge.PipelineGetPassDebugView();
        uint requested = string.IsNullOrWhiteSpace(view) ? previous :
            (uint)(ResolvePassDebugView(view) ?? throw CliError.InvalidParams($"未知 pass 视图 '{view}'"));
        var requestedName = NativeEngineBridge.PipelineGetPassDebugViewName(requested);
        if (strict && (requestedName == null || viewport.IsRuntimePreview || viewport.IsLookingThroughSceneCamera))
            throw new CliError(CliErrorCodes.EngineError, "严格捕获需要已就绪的编辑器相机和有效视图");

        var world = EditorServices.WorldEditor;
        var sceneGeneration = world?.SceneGeneration;
        var sceneGuid = world?.ActiveScene?.Guid.Value;
        var expectedWorld = world?.SceneSynchronizer.NativeWorldGeneration(world.ActiveScene) ?? 0;
        string resolved = Path.GetFullPath(path);
        try
        {
            var result = CaptureToFile(resolved, request, previous, requested, restore,
                NativeEngineBridge.PipelineSetPassDebugView, pending =>
            {
                if (!viewport.TryCaptureScreenshot(pending, strict ? requested : null, expectedWorld,
                        out int width, out int height, out var receipt))
                    throw new CliError(CliErrorCodes.EngineError, $"截图失败，视图 {requestedName}",
                        strict ? "检查目标通道是否启用、严格捕获接口和本帧提交是否可用" : "检查视口和文件写入权限");
                if (!ReferenceEquals(world, EditorServices.WorldEditor) || sceneGeneration != world?.SceneGeneration ||
                    (strict && receipt.WorldGeneration != world?.SceneSynchronizer.NativeWorldGeneration(world.ActiveScene)))
                    throw new CliError(CliErrorCodes.EngineError, "截图期间已切换场景");
#if DEBUGEDITOR
                // The isolated window test stalls a completed capture before publication.
                // Exercise the real deadline check in CaptureToFile, independent of GPU speed.
                if (strict && request?.DeadlineUptimeMs is long deadline &&
                    Environment.GetEnvironmentVariable("PRIMAL_CAPTURE_RECOVERY_DIR") is { Length: > 0 } dir &&
                    File.Exists(Path.Combine(dir, ".hold-publication")))
                {
                    long remaining = deadline - Environment.TickCount64;
                    if (remaining is > 0 and <= 1500)
                        System.Threading.Thread.Sleep((int)remaining + 25);
                }
#endif
                return new { width, height, receipt, bytes = new FileInfo(pending).Length,
                    forward = NativeEngineBridge.PipelineIsEditorMode() };
            });
            // Keep the original view/viewIndex fields as the post-command state for older clients.
            var active = NativeEngineBridge.PipelineGetPassDebugView();
            if (!restore && world != null && requested != previous)
                world.PassDebugViewIndex = (int)active;
            return new
            {
                path = resolved, result.width, result.height, result.bytes,
                view = NativeEngineBridge.PipelineGetPassDebugViewName(active),
                viewIndex = active,
                restored = restore && !string.IsNullOrWhiteSpace(view) && active == previous,
                requestedView = requestedName,
                capturedView = strict ? NativeEngineBridge.PipelineGetPassDebugViewName(result.receipt.DebugView) : null,
                sourceFrame = strict ? (ulong?)result.receipt.SourceFrame : null,
                nativeWorldGeneration = strict ? (ulong?)result.receipt.WorldGeneration : null,
                geometryRevision = strict ? (ulong?)result.receipt.GeometryRevision : null,
                camera = strict ? new
                {
                    id = result.receipt.CameraId,
                    viewColumnMajor = result.receipt.View,
                    projectionColumnMajor = result.receipt.Projection
                } : null,
                result.forward, strict,
                preset = world?.EditorRenderModeIndex,
                sceneGuid, sceneGeneration
            };
        }
        catch (Exception ex)
        {
            // The temporary override has unwound, before the UI thread can render again.
            if (strict) viewport.TraceCaptureRecovery();
            if (ex is IOException or UnauthorizedAccessException)
                throw new CliError(CliErrorCodes.EngineError, $"无法写入截图 {resolved}", ex.Message);
            throw;
        }
    }

    // Native rendering and PNG encoding are synchronous. Publish by same-directory
    // rename only after both finish, while failure can still unwind the view.
    internal static T CaptureToFile<T>(string path, CliRequest? request, uint previous, uint requested,
        bool restore, Action<uint> select, Func<string, T> capture)
    {
        request?.ThrowIfCancelled();
        var directory = Path.GetDirectoryName(path)!;
        Directory.CreateDirectory(directory);
        var pending = Path.Combine(directory, $".primal-{Guid.NewGuid():N}.tmp");
        return CaptureWithView(previous, requested, restore, select, () =>
        {
            try
            {
                request?.ThrowIfCancelled();
                var result = capture(pending);
                request?.ThrowIfCancelled();
                File.Move(pending, path, overwrite: true);
                return result;
            }
            catch
            {
                File.Delete(pending);
                throw;
            }
        });
    }

    // Commands run synchronously on the UI thread. Each nested call owns just its own override.
    internal static T CaptureWithView<T>(uint previous, uint requested, bool restore, Action<uint> select,
        Func<T> capture)
    {
        if (requested == previous) return capture();
        bool succeeded = false;
        try
        {
            select(requested);
            T result = capture();
            succeeded = true;
            return result;
        }
        finally
        {
            if (restore || !succeeded) select(previous);
        }
    }

    private static EngineViewport3D RequireViewport()
    {
        var viewport = EditorServices.FindViewport()
            ?? throw CliError.NotReady("3D 视口未就绪",
                "在编辑器中打开一个项目并切换到世界编辑器标签后再捕获");
        if (viewport.IsRebuildingEditorHistory)
            throw CliError.NotReady("视口正在恢复历史帧", "请等视口恢复绘制后再捕获");
        return viewport;
    }

    private static string ResolveDirectory(string path)
    {
        var dir = Path.IsPathRooted(path) ? path : Path.GetFullPath(path);
        Directory.CreateDirectory(dir);
        return dir;
    }
}
