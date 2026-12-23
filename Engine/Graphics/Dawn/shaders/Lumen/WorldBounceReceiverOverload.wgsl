// Optional Dawn one-slot overload probe, appended to WorldBounceReference.
// Source and target are the same stationary phase, so a sample is reusable
// only at the same receiver AND the same ray-sequence address. This caches
// one-bounce irradiance only. It never contributes a second transport order.
struct ReceiverTable {
    requests: atomic<u32>,
    winner: atomic<u32>, // address + 1, zero is empty
    published: u32,
    hits: atomic<u32>,
    full: atomic<u32>,
    entry: ReceiverHistory,
}
@group(0) @binding(10) var<storage, read_write> receiverTable: ReceiverTable;

@compute @workgroup_size(64)
fn request_receiver(@builtin(global_invocation_id) id: vec3<u32>) {
    // Replay the first fine-field phase. Its history is densely packed.
    if (history[id.x].key.w != 0u) {
        atomicAdd(&receiverTable.requests, 1u);
        atomicMax(&receiverTable.winner, id.x + 1u);
    }
}

// A separate compute pass publishes the winner's complete key and value.
// No spinning on another workgroup or reading a partially written slot.
@compute @workgroup_size(1)
fn publish_receiver() {
    let winner = atomicLoad(&receiverTable.winner);
    if (winner != 0u) {
        receiverTable.entry = history[winner - 1u];
        receiverTable.published = 1u;
    }
}

fn lookupReceiver(at: u32, p: vec3<f32>, n: u32, depth: u32) -> bool {
    if (receiverTable.published == 1u && atomicLoad(&receiverTable.winner) == at + 1u &&
        all(receiverTable.entry.key == vec4<u32>(bitcast<vec3<u32>>(p), n)) &&
        receiverTable.entry.irradiance.w == depth) {
        history[at] = receiverTable.entry;
        atomicAdd(&receiverTable.hits, 1u);
        return true;
    }
    // All other distinct sample addresses contend for this one occupied slot.
    if (receiverTable.published == 1u) { atomicAdd(&receiverTable.full, 1u); }
    return false;
}
