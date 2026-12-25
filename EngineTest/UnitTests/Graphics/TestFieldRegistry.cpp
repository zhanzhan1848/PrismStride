#include "Graphics/Field/FieldRegistry.h"
#include "Common/CoreLogStream.h"
#include <initializer_list>

using namespace prism::graphics::field;

#define CHECK(expr) do { if (!(expr)) { \
    PRIMAL_LOG_STREAM(Error, "Test") << "[FieldRegistry] line " << __LINE__ << " " << #expr; \
    return 1; \
} } while (false)

int main() {
    auto& registry = FieldRegistry::Get();
    constexpr auto sdf = FieldSemantic::GlobalSDF;
    constexpr auto primary = FieldResourceSlot::Primary;
    FieldDescriptor levels[3]{};
    for (u32 i : {2u, 0u, 1u}) {
        auto& d = levels[i];
        d.semantic = sdf;
        d.Set(FieldAttr::CascadeIndex, i);
        d.Set(FieldAttr::VoxelSize, float(1u << i));
        d.origin.x = -40.f * float(1u << i);
        d.SetResource(primary, 100u + i);
        registry.Register(d);
    }

    // A snapped middle cascade must not move either adjacent texture's origin.
    levels[1].origin.x = 80.f;
    registry.Update(sdf, levels[1]);
    FieldDescriptor result[3]{};
    CHECK(registry.FindCascaded(sdf, result, 3) == 3);
    CHECK(registry.Find(sdf) && registry.Find(sdf)->GetResource(primary) == 100);
    for (u32 i = 0; i < 3; ++i) {
        CHECK(result[i].GetUInt(FieldAttr::CascadeIndex, 3) == i);
        CHECK(result[i].GetResource(primary) == 100u + i);
        CHECK(result[i].GetFloat(FieldAttr::VoxelSize) == float(1u << i));
        CHECK(result[i].origin.x == levels[i].origin.x);
    }
    CHECK(registry.FindCascaded(sdf, result, 2) == 2);
    CHECK(result[0].GetResource(primary) == 100 && result[1].GetResource(primary) == 101);

    // Cross the 32-slot capacity with successive worlds, only three live at once.
    for (u32 world = 1; world <= 11; ++world) {
        registry.Unregister(sdf);
        CHECK(registry.FindCascaded(sdf, result, 3) == 0);
        levels[0].SetResource(primary, 100u + 3u * world);
        for (const auto& d : levels) registry.Register(d);
        CHECK(registry.FindCascaded(sdf, result, 3) == 3);
        CHECK(result[0].GetResource(primary) == 100u + 3u * world);
    }
    return 0;
}
