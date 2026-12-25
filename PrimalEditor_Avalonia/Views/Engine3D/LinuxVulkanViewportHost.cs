using System;
using PrimalEditor_Avalonia.Common;

namespace PrimalEditor_Avalonia.Views.Engine3D;

/// <summary>
/// Linux/X11 placeholder. The native window ABI currently supports macOS and Windows.
/// </summary>
public sealed class LinuxVulkanViewportHost : IEditorViewportHost
{
    public string Name => "Vulkan";
    public IntPtr HostViewHandle => IntPtr.Zero;
    public bool IsReady => false;
    public uint SurfaceId => uint.MaxValue;
    public bool Present(ulong target) => false;

    public bool TryInitialize(int width, int height)
        => throw new NotImplementedException("Vulkan viewport not yet wired in Avalonia editor");

    public void Resize(int width, int height) { }
    public void Destroy() { }
    public event EventHandler? DeviceLost
    {
        add { }
        remove { }
    }
}
