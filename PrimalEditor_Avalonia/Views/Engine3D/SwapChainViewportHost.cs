using System;
using Avalonia.Controls;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Native;

namespace PrimalEditor_Avalonia.Views.Engine3D;

/// <summary>The single editor viewport owns the swap chain on the dispatcher thread.</summary>
internal sealed class SwapChainViewportHost(MTKViewHost host, uint rhi) : IEditorViewportHost
{
    private bool Vulkan => rhi == NativeEngineBridge.RHIPlatformVulkan;
    public string Name => Vulkan ? "Vulkan" : "D3D12";
    public IntPtr HostViewHandle => host.HostViewHandle;
    public bool IsReady { get; private set; }
    public uint SurfaceId => uint.MaxValue;
    public double RenderScaling => TopLevel.GetTopLevel(host)?.RenderScaling ?? 1;

    public bool TryInitialize(int width, int height)
    {
        if (IsReady) return true;
        if (HostViewHandle == IntPtr.Zero || width <= 0 || height <= 0) return false;
        if (!NativeEngineBridge.InitializeEngine(rhi)) return false;
        IsReady = (Vulkan
            ? NativeEngineBridge.PlayerVulkanSurfaceOpen(HostViewHandle, (uint)width, (uint)height)
            : NativeEngineBridge.PlayerD3D12SurfaceOpen(HostViewHandle, (uint)width, (uint)height)) != 0;
        return IsReady;
    }

    // Native Present checks the current extent before acquiring the next image.
    public void Resize(int width, int height) { }

    public bool Present(ulong target) => IsReady && (Vulkan
        ? NativeEngineBridge.PlayerVulkanSurfacePresent(target)
        : NativeEngineBridge.PlayerD3D12SurfacePresent(target)) != 0;

    public void Destroy()
    {
        if (!IsReady) return;
        if (Vulkan) NativeEngineBridge.PlayerVulkanSurfaceClose();
        else NativeEngineBridge.PlayerD3D12SurfaceClose();
        IsReady = false;
    }

    // Present reports submission failure. It does not identify device loss.
    public event EventHandler? DeviceLost
    {
        add { }
        remove { }
    }
}
