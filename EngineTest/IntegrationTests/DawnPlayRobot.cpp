#include "DawnPlayRobot.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <utility>

namespace prism::tests::dawn_sponza {

bool DawnPlayRobot::Load(const char* path) {
    std::ifstream file(path, std::ios::binary);
    auto read = [&](auto* data, std::size_t count = 1) {
        return bool(file.read(reinterpret_cast<char*>(data), sizeof(*data) * count));
    };
    char magic[4];
    std::uint32_t vertices, indices;
    if (!read(magic, 4) || std::memcmp(magic, "RBT1", 4) ||
        !read(&vertices) || !vertices || vertices > 65535 ||
        !read(&indices) || !indices || indices % 3 || indices > 600000)
        return false;

    DawnPlayRobot robot;
    robot.bind_.resize(vertices);
    if (!read(robot.bind_.data(), vertices)) return false;
    for (const auto& v : robot.bind_) {
        int total = 0;
        for (int j = 0; j < 4; ++j) {
            if (v.joints[j] >= robot.pose_.size()) return false;
            total += v.weights[j];
        }
        if (total != 255) return false;
        for (float p : v.position)
            if (!std::isfinite(p)) return false;
    }

    std::vector<std::uint16_t> packed(indices);
    if (!read(packed.data(), indices) ||
        *std::max_element(packed.begin(), packed.end()) >= vertices) return false;
    robot.indices_.assign(packed.begin(), packed.end());
    for (auto& clip : robot.clips_) {
        std::uint32_t count;
        if (!read(&clip.duration) || !std::isfinite(clip.duration) || clip.duration <= 0 ||
            !read(&count) || count < 2 || count > 256) return false;
        clip.frames.resize(count);
        if (!read(clip.frames.data(), count)) return false;
        for (const auto& frame : clip.frames)
            for (const auto& matrix : frame)
                for (const auto& row : matrix.row)
                    for (float v : row)
                        if (!std::isfinite(v)) return false;
    }
    if (file.peek() != std::char_traits<char>::eof()) return false;
    robot.vertices_.resize(vertices);
    *this = std::move(robot);
    Update(0, 0, 0, 0, 0, 0, true, false, 1);
    return true;
}

void DawnPlayRobot::Transform::Apply(const float* src, float* dst, float w) const {
    for (int i = 0; i < 3; ++i)
        dst[i] = row[i][0] * src[0] + row[i][1] * src[1] + row[i][2] * src[2] + row[i][3] * w;
}

DawnPlayRobot::Transform DawnPlayRobot::Transform::Compose(const Transform& child) const {
    Transform result;
    for (int i = 0; i < 3; ++i) {
        for (int k = 0; k < 4; ++k)
            result.row[i][k] = row[i][0] * child.row[0][k] + row[i][1] * child.row[1][k]
                             + row[i][2] * child.row[2][k];
        result.row[i][3] += row[i][3];
    }
    return result;
}

void DawnPlayRobot::Transform::Blend(const Transform& target, float weight) {
    for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 4; ++k)
            row[i][k] += weight * (target.row[i][k] - row[i][k]);
}

DawnPlayRobot::Palette DawnPlayRobot::Clip::Sample(float time) const {
    float f = std::clamp(time / duration, 0.f, 1.f) * float(frames.size() - 1);
    const auto i = std::min(std::size_t(f), frames.size() - 2);
    Palette pose = frames[i];
    for (std::size_t j = 0; j < pose.size(); ++j)
        pose[j].Blend(frames[i + 1][j], f - float(i));
    return pose;
}

void DawnPlayRobot::Update(float dt, float x, float y, float z, float yaw, float speed,
                           bool grounded, bool cast, int level) {
    if (bind_.empty()) return;
    dt = std::max(0.f, dt);
    Motion next = speed > .15f ? Walk : Idle;
    if (!grounded) next = Airborne;
    else if (motion_ == Airborne || (motion_ == Land && time_ < clips_[Land].duration)) next = Land;
    if (motion_ != next) time_ = 0;
    motion_ = next;
    time_ += dt * (motion_ == Walk ? std::clamp(speed / 2.4f, .35f, 1.8f) : 1.f);
    const Clip& clip = clips_[motion_];
    if (motion_ == Walk || motion_ == Idle) time_ = std::fmod(time_, clip.duration);
    Palette target = clip.Sample(time_);

    // The cast clip is authored on stationary hips. Retain locomotion in
    // both legs and move only the upper body's joints with the current hips.
    if (cast) castTime_ = 0;
    if (castTime_ >= 0) {
        const Palette gesture = clips_[Cast].Sample(castTime_);
        for (int j = 1; j < 16; ++j)
            target[j] = target[0].Compose(gesture[j]);
        castTime_ += dt;
        if (castTime_ >= clips_[Cast].duration) castTime_ = -1;
    }
    const float blend = posed_ ? 1.f - std::exp(-32.f * dt) : 1.f;
    posed_ = true;
    const float c = std::cos(yaw), s = std::sin(yaw);
    Transform root{{{c, 0, s, x}, {0, 1, 0, y}, {-s, 0, c, z}}};
    Palette world;
    for (std::size_t j = 0; j < world.size(); ++j) {
        pose_[j].Blend(target[j], blend);
        world[j] = root.Compose(pose_[j]);
    }

    const unsigned brightness = level == 2 ? 32 : level == 1 ? 12 : 0;
    float sole = std::numeric_limits<float>::max();
    for (std::size_t i = 0; i < bind_.size(); ++i) {
        const auto& v = bind_[i];
        auto& out = vertices_[i];
        Transform skin{};
        for (int k = 0; k < 4; ++k) {
            if (!v.weights[k]) continue;
            const auto& joint = world[v.joints[k]];
            float weight = float(v.weights[k]) / 255.f;
            for (int r = 0; r < 3; ++r)
                for (int col = 0; col < 4; ++col)
                    skin.row[r][col] += joint.row[r][col] * weight;
        }
        skin.Apply(v.position, out.position, 1);
        sole = std::min(sole, out.position[1]);
        float normal[]{float(v.normal[0]), float(v.normal[1]), float(v.normal[2])};
        skin.Apply(normal, out.normal, 0);
        float len2 = 0;
        for (float n : out.normal) len2 += n * n;
        float invLength = 1.f / std::sqrt(std::max(len2, 1e-8f));
        for (float& n : out.normal) n *= invLength;
        out.color = v.color;
        unsigned strength = (brightness * v.lamp + 127) / 255;
        out.emission = strength ? (strength << 24) | 0x00ffd020u : 0;
    }

    // The emitter centres sit just in front of the two eye slots and the
    // chest recess. The same head and spine matrices deform those vertices.
    const float eyes[]{0, 1.671f, .166f}, chest[]{0, 1.3934f, .202f};
    world[5].Apply(eyes, eyes_.data(), 1);
    world[2].Apply(chest, chest_.data(), 1);
    // The original walk's lowest foot is 2–4 cm above the authored plane.
    // Anchor it to the contact point, retaining leg tuck while airborne.
    const float offset = grounded ? y - sole : std::max(0.f, y - sole);
    for (auto& vertex : vertices_) vertex.position[1] += offset;
    eyes_[1] += offset;
    chest_[1] += offset;
}

} // namespace prism::tests::dawn_sponza
