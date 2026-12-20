#ifdef NDEBUG
#undef NDEBUG
#endif
#include "EngineTest/IntegrationTests/DawnPlayRobot.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numbers>

using prism::tests::dawn_sponza::DawnPlayRobot;

static void CheckPose(const DawnPlayRobot& robot, float floor, bool grounded, unsigned power) {
    float sole = 10.f;
    unsigned glowing = 0, peak = 0;
    bool left = false, right = false, chest = false;
    for (const auto& v : robot.Vertices()) {
        for (float x : v.position) assert(std::isfinite(x));
        assert(std::abs(std::hypot(v.normal[0], v.normal[1], v.normal[2]) - 1) < .001f);
        sole = std::min(sole, v.position[1]);
        if (!v.emission) continue;
        ++glowing;
        peak = std::max(peak, v.emission >> 24);
        auto distance = [&](const auto& light) {
            return std::hypot(light[0] - v.position[0], light[1] - v.position[1], light[2] - v.position[2]);
        };
        // The emitter centres track the skinned slots even in a twisted pose.
        if (distance(robot.Eyes()) < .14f) {
            left |= v.position[0] < robot.Eyes()[0];
            right |= v.position[0] > robot.Eyes()[0];
        } else {
            assert(distance(robot.Chest()) < .14f);
            chest = true;
        }
    }
    assert(sole >= floor - .0001f && (!grounded || sole <= floor + .0001f));
    assert(peak == power);
    if (!power) assert(glowing == 0);
    else {
        assert(glowing > 30 && glowing < robot.Vertices().size() / 20);
        assert(chest);
        if (std::abs(robot.Eyes()[0]) < 1e-5f) assert(left && right);
    }
}

int main() {
    DawnPlayRobot robot;
    assert(robot.Load("wasm/robot/robot.play"));
    assert(!robot.Load("wasm/tests/play_robot.cpp")); // bad magic leaves loaded data intact
    assert(robot.Vertices().size() > 10000 && robot.Indices().size() % 3 == 0);
    assert(*std::max_element(robot.Indices().begin(), robot.Indices().end()) < robot.Vertices().size());
    CheckPose(robot, 0, true, 12);
    assert(robot.Eyes()[2] > .15f && robot.Chest()[2] > .18f);
    robot.Update(0, 1, 2, 3, std::numbers::pi_v<float> / 2, 0, true, false, 2);
    CheckPose(robot, 2, true, 32);
    assert(robot.Eyes()[0] > 1.15f && std::abs(robot.Eyes()[2] - 3.f) < .001f);
    robot.Update(0, 1, 2, 3, 0, 0, true, false, 0);
    CheckPose(robot, 2, true, 0);
    robot.Update(0, 0, 0, 0, 0, 0, true, false, 1);
    const auto rest = robot.Vertices();
    float stride = 0, reach = 0;
    for (int i = 0; i < 100; ++i) {
        bool grounded = i < 40 || i >= 62;
        float y = grounded ? 0.f : .75f;
        robot.Update(1.f / 30.f, 0, y, 0, 0, i < 40 ? 2.4f : 0, grounded, i == 75, 1);
        CheckPose(robot, y, grounded, 12);
        for (std::size_t j = 0; j < rest.size(); ++j) {
            float dz = robot.Vertices()[j].position[2] - rest[j].position[2];
            if (i < 40 && rest[j].position[1] < .25f) stride = std::max(stride, dz);
            if (i >= 75 && rest[j].position[1] > .6f) reach = std::max(reach, dz);
        }
    }
    assert(stride > .35f && reach > .45f);
}
