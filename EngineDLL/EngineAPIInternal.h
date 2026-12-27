// Internal header for sharing EngineDLL state between translation units.
// EngineAPI.cpp owns the surfaces vector; other API files access it via these accessors.
#pragma once

#include "CommonHeaders.h"

namespace prism::graphics { struct render_surface; }
namespace prism::graphics { class RenderTexture; class FinalBlitModule; }

namespace prism::engine_dll {

// The DLL owns the shared fallback material and both shader groups. Release
// them before shutting down either the legacy graphics backend or content.
void ReleaseDefaultMaterial();

// Apply an explicit editor pose before Play collision queries, even when paused.
void SyncKinematicPose(u32 entityIndex);

// Returns pointer to the render_surface at the given index, or nullptr if out of range.
graphics::render_surface* GetSurface(u32 id);

// Number of registered surfaces.
u32 GetSurfaceCount();

// Offscreen render target registry entry. Lookup via GetRenderTarget(handle).
struct RenderTargetEntry {
    graphics::RenderTexture* texture;
    u32 entity_id;
};

// 1-based handle → entry. nullptr if out-of-range or destroyed.
RenderTargetEntry* GetRenderTarget(u64 handle);
graphics::FinalBlitModule* GetWindowBlit();
bool SaveBgra8AsPng(const u8* bgra, u32 width, u32 height, const char* path);

} // namespace prism::engine_dll
