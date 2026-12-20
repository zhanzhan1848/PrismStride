#pragma once

#include <array>
#include <cstdint>
#include <vector>

namespace prism::tests::dawn_sponza {

// The same 1.8 m +Z-facing rig and clips as DefaultPlay. The browser cooks
// neither glTF nor textures at startup. See wasm/robot/cook.py for the format.
class DawnPlayRobot {
public:
    struct Vertex {
        float position[3], normal[3];
        std::uint32_t color;    // linear RGBA8, R in the least significant byte
        std::uint32_t emission; // linear RGB8, A is the integer HDR multiplier
    };
    static_assert(sizeof(Vertex) == 32);

    bool Load(const char* path = "/assets/robot.play");
    void ResetPose() { motion_ = Idle; time_ = 0; castTime_ = -1; posed_ = false; }
    // Origin is the feet. Yaw is in radians about +Y. Cast is a one-frame
    // event after spending mana, so holding Q cannot restart an animation.
    void Update(float dt, float x, float y, float z, float yaw, float speed,
                bool grounded, bool cast, int level);
    const std::vector<Vertex>& Vertices() const { return vertices_; }
    const std::vector<std::uint32_t>& Indices() const { return indices_; }
    const std::array<float, 3>& Eyes() const { return eyes_; }
    const std::array<float, 3>& Chest() const { return chest_; }

private:
    struct BindVertex {
        float position[3];
        std::int8_t normal[3];
        std::uint8_t lamp;
        std::uint8_t joints[4], weights[4];
        std::uint32_t color;
    };
    static_assert(sizeof(BindVertex) == 28);

    struct Transform {
        float row[3][4];
        void Apply(const float* src, float* dst, float w) const;
        Transform Compose(const Transform& child) const;
        void Blend(const Transform& target, float weight);
    };
    using Palette = std::array<Transform, 24>;
    static_assert(sizeof(Palette) == 24 * 12 * sizeof(float));

    struct Clip {
        float duration = 0;
        std::vector<Palette> frames;
        Palette Sample(float time) const;
    };
    enum Motion { Walk, Idle, Airborne, Land, Cast, Count };
    std::array<Clip, Count> clips_;
    std::vector<BindVertex> bind_;
    std::vector<Vertex> vertices_;
    std::vector<std::uint32_t> indices_;
    std::array<float, 3> eyes_{}, chest_{};

    Palette pose_{};
    Motion motion_ = Idle;
    float time_ = 0, castTime_ = -1;
    bool posed_ = false;
};

} // namespace prism::tests::dawn_sponza
