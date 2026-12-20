#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "Runtime/AsyncQueue.h"

#include <array>
#include <chrono>
#include <iostream>

using namespace prism::neural;

namespace {

using Features = std::array<float, 2>;

struct Input {
    id<MTLBuffer> shared;
    bool staged;
};

AsyncResult Evaluate(id<MTLDevice> device, id<MTLCommandQueue> commands,
                     id<MTLComputePipelineState> pipeline, const std::shared_ptr<const void>& lease) {
    auto input = std::static_pointer_cast<const Input>(lease);
    id<MTLBuffer> features = input->shared;
    id<MTLBuffer> output = [device newBufferWithLength:sizeof(float) options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> command = [commands commandBuffer];
    if (!output || !command) return {{}, {Error::BackendFailure, "Metal allocation failed"}, {}};
    if (input->staged) {
        features = [device newBufferWithLength:sizeof(Features) options:MTLResourceStorageModePrivate];
        if (!features) return {{}, {Error::BackendFailure, "Metal private allocation failed"}, {}};
        id<MTLBlitCommandEncoder> transfer = [command blitCommandEncoder];
        [transfer copyFromBuffer:input->shared sourceOffset:0 toBuffer:features destinationOffset:0 size:sizeof(Features)];
        [transfer endEncoding];
    }
    id<MTLComputeCommandEncoder> encoder = [command computeCommandEncoder];
    [encoder setComputePipelineState:pipeline];
    [encoder setBuffer:features offset:0 atIndex:0];
    [encoder setBuffer:output offset:0 atIndex:1];
    [encoder dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [encoder endEncoding];
    [command commit];
    [command waitUntilCompleted];
    if (command.status != MTLCommandBufferStatusCompleted)
        return {{}, {Error::BackendFailure, "Metal command failed"}, {}};

    // The output is mapped here only to compare the two paths in this test.
    return {{}, {}, {*static_cast<const float*>(output.contents)}, input->staged ? sizeof(Features) : 0};
}

int Verify() {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) {
        std::cerr << "No Metal device for shared/private transfer qualification\n";
        return 1;
    }
    NSError* error = nil;
    NSString* source = @"#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void affine(device const float* x [[buffer(0)]], device float* out [[buffer(1)]])"
        " { out[0] = x[0] * 2 + x[1]; }";
    id<MTLLibrary> library = [device newLibraryWithSource:source options:nil error:&error];
    id<MTLFunction> function = [library newFunctionWithName:@"affine"];
    if (!function) {
        NSLog(@"Metal affine library failed: %@", error);
        return 1;
    }
    id<MTLComputePipelineState> pipeline = [device newComputePipelineStateWithFunction:function error:&error];
    id<MTLCommandQueue> commands = [device newCommandQueue];
    if (!pipeline || !commands) {
        NSLog(@"Metal affine pipeline failed: %@", error);
        return 1;
    }

    using clock = std::chrono::steady_clock;
    const auto begin = clock::now();
    double coldMs = 0;
    std::size_t uploadBytes = 0;
    for (u64 revision = 1; revision <= 20; ++revision) {
        AsyncQueue queue(3, 3 * sizeof(Features));
        const Features payload{static_cast<float>(revision), 5.f};
        std::array<Ticket, 3> tickets;
        const std::array domains{ClockDomain::Offline, ClockDomain::Simulation, ClockDomain::Render};
        for (std::size_t i = 0; i < domains.size(); ++i) {
            id<MTLBuffer> buffer = [device newBufferWithBytes:payload.data() length:sizeof(payload)
                                                    options:MTLResourceStorageModeShared];
            if (!buffer) return 1;
            const auto lease = std::make_shared<const Input>(Input{buffer, i == 0});
            const RequestKey key{domains[i], revision, 1 + i, revision, 10, 11, i + 1, revision, revision};
            if (!queue.Submit({key, i == 0 ? WorkClass::Background : WorkClass::Foreground,
                               lease, sizeof(payload),
                               [&](const auto& input) { return Evaluate(device, commands, pipeline, input); }},
                              tickets[i])) return 1;
        }
        AsyncResult result;
        if (!queue.RunOne() || queue.Poll(tickets[0], result) != PollState::Pending) return 1;
        if (!queue.RunOne() || !queue.RunOne()) return 1;
        for (std::size_t i = 0; i < domains.size(); ++i) {
            if (queue.Poll(tickets[i], result) != PollState::Complete || !result.status ||
                result.key.clock != domains[i] || result.key.modelRevision != revision ||
                result.output != std::vector{payload[0] * 2 + payload[1]} ||
                result.transferBytes != (i == 0 ? sizeof(payload) : 0)) {
                std::cerr << "Metal transfer mismatch at generation " << revision << '\n';
                return 1;
            }
            uploadBytes += result.transferBytes;
        }
        if (revision == 1) coldMs = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
    }
    const auto totalMs = std::chrono::duration<double, std::milli>(clock::now() - begin).count();
    std::cout << "device=" << device.name.UTF8String << " completions=60 explicit_staging_bytes=" << uploadBytes
              << " first_batch_ms=" << coldMs << " warm_batch_mean_ms=" << (totalMs - coldMs) / 19 << '\n';
    return 0;
}

} // namespace

int main() {
    @autoreleasepool {
        return Verify();
    }
}
