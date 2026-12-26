using System;
using Avalonia;
using Avalonia.Controls;
using Avalonia.Controls.Primitives;
using Avalonia.Layout;
using Avalonia.Media;
using PrimalEditor_Avalonia.Native;

namespace PrimalEditor_Avalonia.Editors.Gi;

/// <summary>
/// B1 L2: DDGI probe inspector（非模态单例）。经共享内存直读 SH9 irradiance
/// 与 confidence 缓冲（Metal Dynamic 缓冲可 Map，无需帧内 stage-copy）。
/// 每个 probe 显示 confidence（convergenceAge 条）与 6 方向（±X±Y±Z）SH9
/// 评估色板。SH 数学逐行镜像 CommonFunction.metal::EvalSH9Irradiance。
/// </summary>
public sealed class ProbeInspectorWindow : Window
{
    private static ProbeInspectorWindow? _instance;

    private const int ProbeWidth = 60, ConfidenceWidth = 104, SwatchWidth = 64, PageSize = 512;
    private static readonly (string Label, float X, float Y, float Z)[] Directions =
    [
        ("+X", 1, 0, 0), ("−X", -1, 0, 0), ("+Y", 0, 1, 0),
        ("−Y", 0, -1, 0), ("+Z", 0, 0, 1), ("−Z", 0, 0, -1),
    ];
    private readonly StackPanel _rows = new() { Spacing = 6 };
    private readonly StackPanel _columns = NewRow();
    private readonly NumericUpDown _first = new()
    {
        Minimum = 0, Maximum = 0, Value = 0, Increment = PageSize, FormatString = "0", Width = 152,
    };
    private readonly TextBlock _status = new() { VerticalAlignment = VerticalAlignment.Center };

    private static StackPanel NewRow() => new() { Orientation = Orientation.Horizontal, Spacing = 12 };

    public static void ShowFor(Avalonia.Controls.Window? owner)
    {
        if (_instance == null)
        {
            _instance = new ProbeInspectorWindow();
            _instance.Closed += (_, _) => _instance = null;
        }
        if (owner != null && _instance.Owner == null)
            _instance.Show(owner);
        else
            _instance.Show();
        _instance.Activate();
        _instance.Refresh();
    }

    public ProbeInspectorWindow()
    {
        Title = "DDGI Probe Inspector";
        Width = 720;
        MinWidth = 700;
        Height = 560;

        var root = new Grid { RowDefinitions = new RowDefinitions("Auto,Auto,*"), Margin = new Thickness(16) };

        var top = new StackPanel { Orientation = Orientation.Horizontal, Spacing = 8 };
        top.Children.Add(new TextBlock { Text = "First probe", VerticalAlignment = VerticalAlignment.Center });
        top.Children.Add(_first);
        var refresh = new Button { Content = "Refresh" };
        refresh.Click += (_, _) => Refresh();
        top.Children.Add(refresh);
        top.Children.Add(_status);
        root.Children.Add(top);

        _columns.Margin = new Thickness(0, 16, 0, 8);
        _columns.Children.Add(new TextBlock { Text = "Probe", Width = ProbeWidth });
        _columns.Children.Add(new TextBlock { Text = "Confidence", Width = ConfidenceWidth });
        foreach (var direction in Directions)
            _columns.Children.Add(new TextBlock
                { Text = direction.Label, Width = SwatchWidth, TextAlignment = TextAlignment.Center });
        Grid.SetRow(_columns, 1);
        root.Children.Add(_columns);

        var scroll = new ScrollViewer { Content = _rows };
        Grid.SetRow(scroll, 2);
        root.Children.Add(scroll);

        Content = root;
    }

    public void Refresh()
    {
        _rows.Children.Clear();
        _columns.IsVisible = false;
        var meta = NativeEngineBridge.GIGetProbeDebugMeta();
        if (meta is not { Total: > 0 })
        {
            _status.Text = "No completed probe update. Enable GI and refresh.";
            return;
        }

        _first.Maximum = (int)meta.Total - 1;
        int first = (int)(_first.Value ?? 0);
        int end = Math.Min((int)meta.Total, first + PageSize);
        var confidence = NativeEngineBridge.GIProbeConfidenceReadback(end);
        var irradiance = NativeEngineBridge.GIProbeIrradianceReadback(end);
        if (confidence.Length != end * 4 || irradiance.Length != end * 9 * 4)
        {
            _status.Text = "Probe data unavailable for this frame.";
            return;
        }
        _columns.IsVisible = true;
        _status.Text = $"Snapshot {DateTime.Now:HH:mm:ss}  ·  {meta.CountX}×{meta.CountY}×{meta.CountZ} " +
                       $"({meta.Total:N0})  ·  {meta.Spacing:0.##} m  ·  Slot {meta.FrameSlot}";

        for (int p = first; p < end; ++p)
        {
            float conv = confidence[p * 4 + 3];
            float vis = confidence[p * 4 + 2];

            var row = NewRow();

            row.Children.Add(new TextBlock
            {
                Text = $"#{p}",
                Width = ProbeWidth,
                FontFamily = new FontFamily("Menlo,Consolas,monospace"),
                FontSize = 11,
                VerticalAlignment = VerticalAlignment.Center,
            });

            var confBar = new Border
            {
                Width = ConfidenceWidth,
                Height = 10,
                CornerRadius = new CornerRadius(2),
                Background = new SolidColorBrush(ConfidenceBrush(conv)),
                VerticalAlignment = VerticalAlignment.Center,
            };
            ToolTip.SetTip(confBar, $"convAge={conv:0.00} visConf={vis:0.00}");
            row.Children.Add(confBar);

            foreach (var dir in Directions)
            {
                var c = EvalSH9(irradiance, p * 9 * 4, dir.X, dir.Y, dir.Z);
                var swatch = new Border
                {
                    Width = SwatchWidth,
                    Height = 20,
                    CornerRadius = new CornerRadius(2),
                    Background = new SolidColorBrush(c),
                };
                ToolTip.SetTip(swatch, dir.Label);
                row.Children.Add(swatch);
            }

            _rows.Children.Add(row);
        }
    }

    /// <summary>SH9 → RGB，逐行镜像 CommonFunction.metal::EvalSH9Irradiance。</summary>
    private static Color EvalSH9(float[] irr, int baseFloat, float nx, float ny, float nz)
    {
        const float A0 = 3.14159265f, A1 = 2.09439510f, A2 = 0.78539816f;
        const float C0 = 0.28209479f, C1 = 0.48860251f;
        const float C2_0 = 1.09254843f, C2_1 = 0.31539156f, C2_2 = 0.54627421f;

        float r = 0, g = 0, b = 0;
        void Add(int i, float w)
        {
            r += irr[baseFloat + i * 4 + 0] * w;
            g += irr[baseFloat + i * 4 + 1] * w;
            b += irr[baseFloat + i * 4 + 2] * w;
        }

        Add(0, A0 * C0);
        Add(1, A1 * -C1 * ny);
        Add(2, A1 * C1 * nz);
        Add(3, A1 * -C1 * nx);
        Add(4, A2 * C2_0 * nx * ny);
        Add(5, A2 * -C2_0 * ny * nz);
        Add(6, A2 * C2_1 * (3f * nz * nz - 1f));
        Add(7, A2 * -C2_0 * nx * nz);
        Add(8, A2 * C2_2 * (nx * nx - ny * ny));

        float tone(float v) => v > 0f ? v / (1f + v) : 0f;
        byte sq(float v) => (byte)Math.Clamp((int)(MathF.Sqrt(tone(v)) * 255f), 0, 255);
        return Color.FromRgb(sq(r), sq(g), sq(b));
    }

    private static Color ConfidenceBrush(float convergenceAge) => convergenceAge switch
    {
        < 0.25f => Color.FromRgb(120, 220, 120),
        < 0.6f => Color.FromRgb(230, 200, 90),
        _ => Color.FromRgb(230, 120, 90),
    };
}
