// Engine/Graphics/WFC/WFCPropagator.h
//
// AC-4-style constraint propagation for the WFC solver.
//
// The Propagator maintains a dirty queue of cell coords that need their
// candidate sets re-evaluated after a collapse. OnCellCollapsed enqueues the
// 6 face-neighbors of the just-collapsed cell; RunPass drains the queue by
// pruning each neighbor's candidate mask against a TileAdjacencyTable.
//
// Candidate bits are decoded via WFCTileRegistry::TileForBit / VariantForBit
// so multi-tile registries work correctly (Phase A.3).
//
// Design notes:
//   * State is intentionally minimal — just a utl::vector<WFCGridCoord>.
//   * OOB and already-collapsed neighbors are filtered at enqueue time so
//     RunPass does not have to worry about them.
#pragma once

#include "../../Common/CommonHeaders.h"
#include "../../Utilities/Vector.h"
#include "WFCTypes.h"

namespace prism::graphics::wfc {

class WaveGrid;
class TileAdjacencyTable;
class WFCTileRegistry;

class WFCPropagator {
public:
    // Reset internal state. The grid is passed so future implementations can
    // pre-size auxiliary structures (e.g. an in-queue bitset sized to the
    // cell count); current implementation just clears the queue.
    void Initialize(const class WaveGrid& grid);

    // Called when (coord) just collapsed to (tile, variant). Queues the
    // 6 face-neighbors of coord for processing. Already-collapsed neighbors
    // and out-of-bounds coords are skipped.
    void OnCellCollapsed(const class WaveGrid& grid, WFCGridCoord coord,
                         wfc_tile_id tile, u32 variant);

    // Process all queued neighbors. Returns the number of cells whose
    // candidate sets changed.
    //   grid:      mutable wave grid (candidates will be pruned)
    //   adjacency: source of compatible (tile, variant) pairs
    //   registry:  tile registry — provides the bit <-> (tile, variant) packing
    //              (Phase A.3 multi-tile candidate space)
    //   out_contradiction: set true if any cell's candidate_count hits zero
    // face_count: 6 for 3D (default 3D path), 4 for 2D (skips ±Z entries in
    // kFaces[]). Use WFC_FACE_COUNT_3D / WFC_FACE_COUNT_2D from WFCTypes.h.
    u32 RunPass(class WaveGrid& grid, const class TileAdjacencyTable& adjacency,
                const class WFCTileRegistry& registry,
                u32 face_count, bool& out_contradiction);

    // For test access / solver introspection
    u32 DirtyQueueSize() const { return static_cast<u32>(dirty_queue_.size()); }
    bool HasDirty() const { return !dirty_queue_.empty(); }

private:
    utl::vector<WFCGridCoord> dirty_queue_;
};

} // namespace prism::graphics::wfc
