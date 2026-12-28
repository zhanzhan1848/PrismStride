using System;
using System.Runtime.CompilerServices;
using PrimalEditor_Avalonia.Common;
using PrimalEditor_Avalonia.Content;
using Xunit;

namespace PrimalEditor_Avalonia.Tests.Diagnostics;

/// <summary>
/// Reusable GC leak regression harness and baseline leak guards for PrimalEditor_Avalonia.
/// Add a test here whenever fixing a ViewModel/event/timer/native-handle retention leak so
/// regressions are caught automatically by CI (quality-gates.yml).
/// </summary>
public sealed class MemoryLeakGuardTests
{
    private const int MaxGcPasses = 8;

    /// <summary>
    /// Forces full Gen2 collections + finalizers and asserts that the object tracked by
    /// <paramref name="createAndForget"/> has no remaining strong GC roots.
    /// </summary>
    public static void AssertCollected(Func<WeakReference> createAndForget, string label)
    {
        var weak = createAndForget();
        for (int i = 0; i < MaxGcPasses && weak.IsAlive; i++)
        {
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
            GC.WaitForPendingFinalizers();
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        }

        Assert.False(weak.IsAlive, $"GC leak detected: '{label}' is still rooted after {MaxGcPasses} full Gen2 GC passes.");
    }

    [Fact]
    public void BitmapPinStore_ReleasesHostAndPinnedBuffer_WhenHostUnreferenced()
    {
        WeakReference? bufferWeak = null;

        [MethodImpl(MethodImplOptions.NoInlining)]
        WeakReference CreateHostAndPin()
        {
            var host = new object();
            var pixels = new byte[64 * 1024];
            var ptr = BitmapPinStore.PinAndAttach(host, pixels);
            Assert.NotEqual(IntPtr.Zero, ptr);
            bufferWeak = new WeakReference(pixels);
            return new WeakReference(host);
        }

        AssertCollected(CreateHostAndPin, "BitmapPinStore host");

        // After host is collected, its Pin finalizer frees the GCHandle so pixels can be collected too.
        Assert.NotNull(bufferWeak);
        for (int i = 0; i < MaxGcPasses && bufferWeak!.IsAlive; i++)
        {
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
            GC.WaitForPendingFinalizers();
            GC.Collect(GC.MaxGeneration, GCCollectionMode.Forced, blocking: true, compacting: true);
        }

        Assert.False(bufferWeak!.IsAlive, "BitmapPinStore leaked pinned byte[] buffer after host collection.");
    }

    [Fact]
    public void StaticEventSubscription_WhenUnsubscribed_DoesNotRootSubscriber()
    {
        [MethodImpl(MethodImplOptions.NoInlining)]
        WeakReference SubscribeAndDetach()
        {
            var subscriber = new DummyContentSubscriber();
            subscriber.Attach();
            subscriber.Dispose();
            return new WeakReference(subscriber);
        }

        AssertCollected(SubscribeAndDetach, nameof(DummyContentSubscriber));
    }

    [Fact]
    public void BitmapPinStore_ReattachingSameHost_DoesNotLeakPreviousBuffer()
    {
        var host = new object();

        [MethodImpl(MethodImplOptions.NoInlining)]
        WeakReference AttachFirstThenReplace(object owner)
        {
            var first = new byte[32 * 1024];
            var second = new byte[32 * 1024];
            BitmapPinStore.PinAndAttach(owner, first);
            BitmapPinStore.PinAndAttach(owner, second);
            return new WeakReference(first);
        }

        AssertCollected(() => AttachFirstThenReplace(host), "Replaced BitmapPinStore buffer");
        GC.KeepAlive(host);
    }

    private sealed class DummyContentSubscriber : IDisposable
    {
        private readonly byte[] _payload = new byte[16 * 1024];

        public void Attach() => ContentWatcher.ContentModified += OnModified;

        private void OnModified(object? sender, ContentModifiedEventArgs e)
        {
            _ = _payload.Length;
        }

        public void Dispose() => ContentWatcher.ContentModified -= OnModified;
    }
}
