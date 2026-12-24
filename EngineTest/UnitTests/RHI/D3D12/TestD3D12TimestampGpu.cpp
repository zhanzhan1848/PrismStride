// Windows-only real D3D12 GPU timestamp query smoke & adapter probe.
// Reuses primal::graphics::rhi::D3D12Device and d3d12::D3D12QueryPool to submit
// real GPU work, read resolved timestamp samples, and emit structured JSON.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#if defined(_WIN32) && defined(ENABLE_D3D12) && ENABLE_D3D12

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include "Engine/Graphics/RHI/Platforms/D3D12/D3D12Device.h"
#include "Engine/Graphics/RHI/Platforms/D3D12/D3D12Query.h"

namespace {

std::string WideToUtf8(const wchar_t* wstr) {
    if (!wstr || !wstr[0]) return "";
    const int needed = WideCharToMultiByte(CP_UTF8, 0, wstr, -1, nullptr, 0, nullptr, nullptr);
    if (needed <= 1) return "";
    std::string out(static_cast<size_t>(needed - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, wstr, -1, out.data(), needed, nullptr, nullptr);
    return out;
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: out += c; break;
        }
    }
    return out;
}

std::string QueryDriverVersion(IDXGIAdapter1* adapter) {
    if (!adapter) return "unknown";
    LARGE_INTEGER umdVersion{};
    if (FAILED(adapter->CheckInterfaceSupport(__uuidof(IDXGIDevice), &umdVersion))) {
        return "unknown";
    }
    const uint64_t v = static_cast<uint64_t>(umdVersion.QuadPart);
    const uint32_t a = static_cast<uint32_t>((v >> 48) & 0xFFFFu);
    const uint32_t b = static_cast<uint32_t>((v >> 32) & 0xFFFFu);
    const uint32_t c = static_cast<uint32_t>((v >> 16) & 0xFFFFu);
    const uint32_t d = static_cast<uint32_t>(v & 0xFFFFu);
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", a, b, c, d);
    return std::string(buf);
}

std::string FormatHex32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08X", static_cast<unsigned int>(v));
    return std::string(buf);
}

std::string FormatHex16(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%04x", static_cast<unsigned int>(v & 0xFFFFu));
    return std::string(buf);
}

std::string ToLowerAscii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

struct AdapterDiag {
    uint32_t index = 0;
    std::string description;
    uint32_t vendorId = 0;
    uint32_t deviceId = 0;
    uint32_t flags = 0;
    bool isSoftware = false;
    HRESULT createDeviceHr = E_FAIL;
    HRESULT createDeviceFl12Hr = E_FAIL;
};

struct D3D12Diagnostics {
    DWORD processId = 0;
    DWORD sessionId = 0;
    bool sessionIdOk = false;
    bool d3d12CoreLoaded = false;
    bool agilitySdkD3D12CoreLoaded = false;
    std::string d3d12CoreModulePath;
    HRESULT dxgiFactoryHr = E_FAIL;
    std::vector<AdapterDiag> adapters;
    bool rhiInitializeOk = false;
    bool rhiDeviceValid = false;
    bool rhiIsWarp = false;
    bool rhiDeviceCreated = false;
    bool rhiQueueCreated = false;
    bool hasTimestampFreqHr = false;
    HRESULT timestampFreqHr = E_FAIL;
    uint64_t timestampFreqHz = 0;
};

D3D12Diagnostics CollectDiagnostics(
    bool rhiInitializeOk,
    bool rhiDeviceValid,
    bool rhiIsWarp,
    ID3D12Device* rhiDevice,
    ID3D12CommandQueue* rhiQueue) {
    using Microsoft::WRL::ComPtr;
    D3D12Diagnostics diag{};
    diag.processId = GetCurrentProcessId();
    DWORD sid = 0;
    if (ProcessIdToSessionId(diag.processId, &sid) != FALSE) {
        diag.sessionId = sid;
        diag.sessionIdOk = true;
    }

    diag.rhiInitializeOk = rhiInitializeOk;
    diag.rhiDeviceValid = rhiDeviceValid;
    diag.rhiIsWarp = rhiIsWarp;
    diag.rhiDeviceCreated = (rhiDevice != nullptr);
    diag.rhiQueueCreated = (rhiQueue != nullptr);
    if (rhiQueue) {
        UINT64 freq = 0;
        diag.hasTimestampFreqHr = true;
        diag.timestampFreqHr = rhiQueue->GetTimestampFrequency(&freq);
        if (SUCCEEDED(diag.timestampFreqHr)) {
            diag.timestampFreqHz = static_cast<uint64_t>(freq);
        }
    }

    ComPtr<IDXGIFactory1> factory;
    diag.dxgiFactoryHr = CreateDXGIFactory1(IID_PPV_ARGS(&factory));
    if (SUCCEEDED(diag.dxgiFactoryHr) && factory) {
        for (UINT idx = 0;; ++idx) {
            ComPtr<IDXGIAdapter1> ad;
            const HRESULT enumHr = factory->EnumAdapters1(idx, &ad);
            if (enumHr == DXGI_ERROR_NOT_FOUND) break;
            if (FAILED(enumHr) || !ad) break;

            AdapterDiag item{};
            item.index = static_cast<uint32_t>(idx);
            DXGI_ADAPTER_DESC1 desc1{};
            if (SUCCEEDED(ad->GetDesc1(&desc1))) {
                item.description = WideToUtf8(desc1.Description);
                item.vendorId = static_cast<uint32_t>(desc1.VendorId);
                item.deviceId = static_cast<uint32_t>(desc1.DeviceId);
                item.flags = static_cast<uint32_t>(desc1.Flags);
                item.isSoftware = (desc1.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
            }
            ComPtr<ID3D12Device> probeDevice;
            item.createDeviceHr = D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&probeDevice));
            ComPtr<ID3D12Device> probeDeviceFl12;
            item.createDeviceFl12Hr = D3D12CreateDevice(ad.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&probeDeviceFl12));
            diag.adapters.push_back(std::move(item));
        }
    }

    HMODULE hCore = GetModuleHandleW(L"D3D12Core.dll");
    if (hCore) {
        diag.d3d12CoreLoaded = true;
        wchar_t modPath[MAX_PATH] = {};
        const DWORD len = GetModuleFileNameW(hCore, modPath, MAX_PATH);
        if (len > 0 && len < MAX_PATH) {
            diag.d3d12CoreModulePath = WideToUtf8(modPath);
            const std::string lower = ToLowerAscii(diag.d3d12CoreModulePath);
            const bool isSystemDll =
                (lower.find("\\windows\\system32\\") != std::string::npos) ||
                (lower.find("\\windows\\syswow64\\") != std::string::npos);
            diag.agilitySdkD3D12CoreLoaded = !isSystemDll;
        }
    }

    return diag;
}

std::string SerializeDiagnosticsJson(const D3D12Diagnostics& d) {
    std::string s = "{";
    s += "\"process_id\":" + std::to_string(static_cast<unsigned long>(d.processId));
    s += ",\"session_id\":" + (d.sessionIdOk ? std::to_string(static_cast<unsigned long>(d.sessionId)) : std::string("null"));
    s += ",\"session_id_ok\":" + std::string(d.sessionIdOk ? "true" : "false");
    s += ",\"d3d12core_loaded\":" + std::string(d.d3d12CoreLoaded ? "true" : "false");
    s += ",\"agility_sdk_d3d12core_loaded\":" + std::string(d.agilitySdkD3D12CoreLoaded ? "true" : "false");
    s += ",\"d3d12core_module_path\":\"" + EscapeJson(d.d3d12CoreModulePath) + "\"";
    s += ",\"dxgi_factory_hresult\":\"" + FormatHex32(static_cast<uint32_t>(d.dxgiFactoryHr)) + "\"";
    s += ",\"adapters\":[";
    for (size_t i = 0; i < d.adapters.size(); ++i) {
        const auto& a = d.adapters[i];
        if (i > 0) s += ",";
        s += "{\"index\":" + std::to_string(a.index);
        s += ",\"description\":\"" + EscapeJson(a.description) + "\"";
        s += ",\"vendor_id\":\"" + FormatHex16(a.vendorId) + "\"";
        s += ",\"device_id\":\"" + FormatHex16(a.deviceId) + "\"";
        s += ",\"flags\":" + std::to_string(a.flags);
        s += ",\"is_software\":" + std::string(a.isSoftware ? "true" : "false");
        s += ",\"d3d12_create_device_hresult\":\"" + FormatHex32(static_cast<uint32_t>(a.createDeviceHr)) + "\"";
        s += ",\"d3d12_create_device_fl12_hresult\":\"" + FormatHex32(static_cast<uint32_t>(a.createDeviceFl12Hr)) + "\"";
        s += "}";
    }
    s += "]";
    s += ",\"rhi_initialize_ok\":" + std::string(d.rhiInitializeOk ? "true" : "false");
    s += ",\"rhi_device_valid\":" + std::string(d.rhiDeviceValid ? "true" : "false");
    s += ",\"rhi_is_warp\":" + std::string(d.rhiIsWarp ? "true" : "false");
    s += ",\"rhi_device_created\":" + std::string(d.rhiDeviceCreated ? "true" : "false");
    s += ",\"rhi_queue_created\":" + std::string(d.rhiQueueCreated ? "true" : "false");
    if (d.hasTimestampFreqHr) {
        s += ",\"get_timestamp_frequency_hresult\":\"" + FormatHex32(static_cast<uint32_t>(d.timestampFreqHr)) + "\"";
    } else {
        s += ",\"get_timestamp_frequency_hresult\":null";
    }
    s += ",\"get_timestamp_frequency_hz\":" + std::to_string(static_cast<unsigned long long>(d.timestampFreqHz));
    s += "}";
    return s;
}

std::string BuildResultJson(
    const std::string& adapterName,
    const std::string& adapterKind,
    const std::string& driverVersion,
    uint64_t freqHz,
    size_t sampleCount,
    const std::string& samplesJson,
    const std::string& p95Json,
    bool pass,
    const std::string& reason,
    const std::string& diagJson) {
    std::string out = "{";
    out += "\"backend\":\"d3d12\"";
    out += ",\"adapter\":\"" + EscapeJson(adapterName) + "\"";
    out += ",\"adapter_kind\":\"" + EscapeJson(adapterKind) + "\"";
    out += ",\"driver\":\"" + EscapeJson(driverVersion) + "\"";
    out += ",\"queue_frequency_hz\":" + std::to_string(static_cast<unsigned long long>(freqHz));
    out += ",\"sample_count\":" + std::to_string(sampleCount);
    out += ",\"samples_ms\":" + samplesJson;
    out += ",\"p95_ms\":" + p95Json;
    out += ",\"pass\":" + std::string(pass ? "true" : "false");
    if (!reason.empty()) {
        out += ",\"reason\":\"" + EscapeJson(reason) + "\"";
    }
    out += ",\"diagnostics\":" + diagJson;
    out += "}";
    return out;
}

void EmitJson(const std::string& outPath, const std::string& json) {
    std::printf("%s\n", json.c_str());
    if (!outPath.empty()) {
        std::ofstream ofs(outPath, std::ios::binary | std::ios::trunc);
        if (ofs) {
            ofs << json << "\n";
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    using Microsoft::WRL::ComPtr;
    using namespace primal::graphics::rhi;

    std::string outPath;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPath = argv[++i];
        }
    }

    DeviceDesc desc{};
    desc.platform = RHIPlatform::D3D12;
    desc.enableDebug = false;
    desc.enableValidation = false;
    D3D12Device rhiDevice(desc);
    const bool rhiInitOk = rhiDevice.Initialize();

    ID3D12Device* device = rhiDevice.GetNativeDevice();
    ID3D12CommandQueue* queue = rhiDevice.GetGraphicsQueue();
    IDXGIAdapter4* adapter = rhiDevice.GetNativeAdapter();
    const uint64_t freqHz = rhiDevice.GetTimestampFrequencyHz();

    std::string adapterName = "unknown";
    std::string adapterKind = "unknown";
    std::string driverVersion = "unknown";
    if (adapter) {
        DXGI_ADAPTER_DESC1 ad{};
        if (SUCCEEDED(adapter->GetDesc1(&ad))) {
            adapterName = WideToUtf8(ad.Description);
            const bool isSw = ((ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0) || rhiDevice.IsWarp();
            adapterKind = isSw ? "software" : "hardware";
        }
        driverVersion = QueryDriverVersion(adapter);
    }

    const D3D12Diagnostics diag = CollectDiagnostics(
        rhiInitOk,
        rhiDevice.IsValid(),
        rhiDevice.IsWarp(),
        device,
        queue);
    const std::string diagJson = SerializeDiagnosticsJson(diag);

    if (!rhiInitOk || !device || !queue || freqHz == 0) {
        std::string reason;
        if (!rhiInitOk && !device) {
            reason = "D3D12Device::Initialize() failed (D3D12Device::GetNativeDevice returned null)";
        } else if (!rhiInitOk) {
            reason = "D3D12Device::Initialize() failed (partial device initialization)";
        } else if (!device) {
            reason = "D3D12 device unavailable (D3D12Device::GetNativeDevice returned null)";
        } else if (!queue) {
            reason = "D3D12 graphics queue unavailable (D3D12Device::GetGraphicsQueue returned null)";
        } else {
            reason = "D3D12 timestamp frequency unavailable (GetTimestampFrequency returned 0 or failed)";
        }
        EmitJson(outPath, BuildResultJson(adapterName, adapterKind, driverVersion, freqHz, 0, "[]", "null", false, reason, diagJson));
        return 1;
    }

    constexpr uint32_t kIterations = 8;
    d3d12::D3D12QueryPool queryPool;
    if (!queryPool.Initialize(device, QueryType::Timestamp, kIterations * 2, freqHz)) {
        EmitJson(outPath, BuildResultJson(adapterName, adapterKind, driverVersion, freqHz, 0, "[]", "null", false, "D3D12QueryPool::Initialize failed", diagJson));
        return 2;
    }

    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> cmdList;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&allocator))) ||
        FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator.Get(), nullptr, IID_PPV_ARGS(&cmdList))) ||
        FAILED(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence))) ||
        !fenceEvent) {
        if (fenceEvent) CloseHandle(fenceEvent);
        EmitJson(outPath, BuildResultJson(adapterName, adapterKind, driverVersion, freqHz, 0, "[]", "null", false, "D3D12 command/fence creation failed", diagJson));
        return 3;
    }
    cmdList->Close();

    // Create 4 MB src & dst GPU buffers for real copy workload inside timestamp brackets.
    constexpr uint64_t kCopyBytes = 4ull * 1024ull * 1024ull;
    D3D12_HEAP_PROPERTIES defaultHeap{};
    defaultHeap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC bufDesc{};
    bufDesc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bufDesc.Width = kCopyBytes;
    bufDesc.Height = 1;
    bufDesc.DepthOrArraySize = 1;
    bufDesc.MipLevels = 1;
    bufDesc.SampleDesc.Count = 1;
    bufDesc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;

    ComPtr<ID3D12Resource> srcBuf;
    ComPtr<ID3D12Resource> dstBuf;
    if (FAILED(device->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                               D3D12_RESOURCE_STATE_COPY_SOURCE, nullptr, IID_PPV_ARGS(&srcBuf))) ||
        FAILED(device->CreateCommittedResource(&defaultHeap, D3D12_HEAP_FLAG_NONE, &bufDesc,
                                               D3D12_RESOURCE_STATE_COPY_DEST, nullptr, IID_PPV_ARGS(&dstBuf)))) {
        CloseHandle(fenceEvent);
        EmitJson(outPath, BuildResultJson(adapterName, adapterKind, driverVersion, freqHz, 0, "[]", "null", false, "D3D12 buffer creation failed", diagJson));
        return 4;
    }

    std::vector<double> samplesMs;
    samplesMs.reserve(kIterations);
    uint64_t fenceValue = 0;

    for (uint32_t i = 0; i < kIterations; ++i) {
        const uint32_t qStart = i * 2;
        const uint32_t qEnd = i * 2 + 1;
        const uint64_t frameId = static_cast<uint64_t>(i + 1);
        const uint64_t targetFence = ++fenceValue;

        if (FAILED(allocator->Reset()) || FAILED(cmdList->Reset(allocator.Get(), nullptr))) {
            break;
        }
        queryPool.ResetRange(qStart, 2);
        queryPool.RecordTimestamp(cmdList.Get(), qStart);
        cmdList->CopyBufferRegion(dstBuf.Get(), 0, srcBuf.Get(), 0, kCopyBytes);
        queryPool.RecordTimestamp(cmdList.Get(), qEnd);
        queryPool.ResolvePending(cmdList.Get(), frameId, targetFence);
        if (FAILED(cmdList->Close())) {
            break;
        }

        ID3D12CommandList* lists[] = {cmdList.Get()};
        queue->ExecuteCommandLists(1, lists);
        if (FAILED(queue->Signal(fence.Get(), targetFence))) {
            break;
        }
        if (fence->GetCompletedValue() < targetFence) {
            fence->SetEventOnCompletion(targetFence, fenceEvent);
            WaitForSingleObject(fenceEvent, 10000);
        }

        const uint64_t completed = fence->GetCompletedValue();
        uint64_t ticks[2] = {0, 0};
        if (queryPool.GetResults(qStart, 2, ticks, sizeof(uint64_t), completed, frameId)) {
            if (ticks[1] >= ticks[0]) {
                const double ms = static_cast<double>(ticks[1] - ticks[0]) * 1000.0 / static_cast<double>(freqHz);
                if (std::isfinite(ms) && ms >= 0.0) {
                    samplesMs.push_back(ms);
                }
            }
        }
    }

    CloseHandle(fenceEvent);
    queryPool.Shutdown();

    const bool ok = !samplesMs.empty();
    double p95Ms = 0.0;
    if (ok) {
        std::vector<double> sorted = samplesMs;
        std::sort(sorted.begin(), sorted.end());
        const size_t idx = static_cast<size_t>(std::llround(0.95 * static_cast<double>(sorted.size() - 1)));
        p95Ms = sorted[std::min(idx, sorted.size() - 1)];
    }

    std::string samplesJson = "[";
    for (size_t i = 0; i < samplesMs.size(); ++i) {
        char num[64];
        std::snprintf(num, sizeof(num), "%.6f", samplesMs[i]);
        if (i > 0) samplesJson += ",";
        samplesJson += num;
    }
    samplesJson += "]";

    char p95Buf[64];
    if (ok) {
        std::snprintf(p95Buf, sizeof(p95Buf), "%.6f", p95Ms);
    } else {
        std::snprintf(p95Buf, sizeof(p95Buf), "null");
    }

    const std::string failReason = ok ? "" : "D3D12 timestamp query produced 0 valid samples";
    EmitJson(
        outPath,
        BuildResultJson(
            adapterName,
            adapterKind,
            driverVersion,
            freqHz,
            samplesMs.size(),
            samplesJson,
            p95Buf,
            ok,
            failReason,
            diagJson));
    return ok ? 0 : 5;
}

#else

int main() {
    std::printf("{\"backend\":\"d3d12\",\"pass\":false,\"sample_count\":0,\"p95_ms\":null,\"reason\":\"D3D12 unavailable on this platform\"}\n");
    return 1;
}

#endif
