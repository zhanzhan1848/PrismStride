#pragma once

#include "Engine/Simulation/SimulationAPI.h"
#include <array>
#include <memory>
#include <string_view>
#include <vector>

namespace prism::graphics::ray_geometry { struct MeshBLAS; }

namespace prism::tests::dawn_sponza {

// Owns the Play page's Engine/Simulation session. The drapes and rigid bodies
// share this world and its clock. The renderer consumes published poses only.
class DawnPlayWorld {
    using Vec = prism::math::v3;
public:
    static constexpr float kHeight = 1.8f, kRadius = .4f, kOrbRadius = .12f;
    static constexpr int kMaxOrbs = 5;

    struct Input {
        float forward{}, right{};           // W-S, D-A
        float yawDelta{}, pitchDelta{};     // radians since the last update
        bool jump{}, light{}, throwOrb{};   // key-down edges, without auto-repeat
    };
    struct Orb {
        Vec position{}, velocity{}, color{};
    };
    struct State {
        Vec feet{}, camera{};
        float yaw{prism::math::half_pi}, pitch{-.16f}, facing{prism::math::half_pi};
        float speed{};
        bool grounded{true};
        int lamp{1}, health{100}, mana{100}, orbCount{};
        std::array<Orb, kMaxOrbs> orbs{};
    };

    DawnPlayWorld() = default;
    ~DawnPlayWorld();
    DawnPlayWorld(const DawnPlayWorld&) = delete;
    DawnPlayWorld& operator=(const DawnPlayWorld&) = delete;
    void AddMesh(std::shared_ptr<const graphics::ray_geometry::MeshBLAS> mesh, std::string_view diffusePath = {});
    // A restart preserves the static scene and existing soft-body handles.
    bool Start(u32 seed);
    bool Update(float seconds, const Input& input);
    const State& GetState() const { return state_; }

private:
    bool CreateScene();
    bool ReadPoses();
    void AimCamera();
    bool Throw();

    struct Source {
        std::shared_ptr<const graphics::ray_geometry::MeshBLAS> mesh;
        u32 layer;
    };
    std::vector<Source> meshes_;
    State state_;
    simulation::fixed_step_accumulator clock_{1.f / 60, 6};
    std::array<u64, kMaxOrbs> bodies_{};
    u64 character_{};
    bool initialized_{}, jumpPending_{};
    float aimPitch_{};
    u32 random_{};
};
}
