#include "SceneImport.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <locale>
#include <set>
#include <sstream>

namespace prism::tools {
namespace fs = std::filesystem;

ImportedScene::ImportedScene(const char* output)
{
    const auto path = fs::u8path(output);
    extracted = path.parent_path() / (path.stem().string() + "_extracted");
}

void ImportedScene::Node::addPart(int slot, u32 triangles)
{
    const u32 start = parts.empty() ? 0 : parts.back().firstTriangle + parts.back().triangleCount;
    if (!parts.empty() && parts.back().slot == slot) parts.back().triangleCount += triangles;
    else parts.push_back({start, triangles, slot});
}

namespace {
template<size_t N>
std::ostream& operator<<(std::ostream& out, const std::array<float, N>& values)
{
    out << '[';
    for (size_t i = 0; i < N; ++i) out << (i ? "," : "") << values[i];
    return out << ']';
}

ImportedScene::Color forward(const ImportedScene::Matrix& m, int axis)
{
    const int i = 4 * axis;
    const float length = std::hypot(m[i], m[i+1], m[i+2]);
    if (length == 0) return {};
    return {-m[i]/length, -m[i+1]/length, -m[i+2]/length};
}
} // namespace

std::string ImportedScene::json(const char* source, const utl::vector<material_meta>& cooked) const
{
    std::ostringstream out, issues;
    out.imbue(std::locale::classic());
    out << std::setprecision(9) << std::boolalpha;
    const auto sourceDir = fs::u8path(source).parent_path();
    auto issue = [&](const char* code, int node, int slot, const std::string& uri,
                     const char* reason, const char* repair) {
        if (issues.tellp() > 0) issues << ',';
        issues << R"({"code":)" << quote_json(code) << R"(,"node":)" << node
               << R"(,"slot":)" << slot << R"(,"uri":)" << quote_json(uri)
               << R"(,"reason":)" << quote_json(reason) << R"(,"repair":)" << quote_json(repair) << '}';
    };

    const auto version = content::ModelSurfaceTrailerSize(cooked) ? content::kModelSurfaceVersion : 0;
    out << R"({"version":1,"format":)" << quote_json(format) << R"(,"smatVersion":)" << version
        << R"(,"metersPerUnit":)" << metersPerUnit << R"(,"environment":{"ambient":)" << ambient
        << R"(},"nodes":[)";
    size_t fixtures = 0, emitting = 0;
    std::vector<std::set<int>> users(materials.size());
    for (size_t i = 0; i < nodes.size(); ++i) {
        const auto& n = nodes[i];
        if (i) out << ',';
        if (n.fixture && !n.parts.empty()) ++fixtures;
        out << R"({"name":)" << quote_json(n.name) << R"(,"parent":)" << n.parent
            << R"(,"local":)" << n.local << R"(,"world":)" << n.world
            << R"(,"fixture":)" << n.fixture << R"(,"parts":[)";
        for (size_t j = 0; j < n.parts.size(); ++j) {
            const auto& p = n.parts[j];
            if (j) out << ',';
            out << R"({"firstTriangle":)" << p.firstTriangle << R"(,"triangleCount":)" << p.triangleCount
                << R"(,"slot":)" << p.slot << '}';
            if (p.slot >= 0 && size_t(p.slot) < users.size()) users[p.slot].insert(int(i));
        }
        out << "]}";
    }

    out << R"(],"materials":[)";
    for (size_t i = 0; i < materials.size(); ++i) {
        const auto& material = materials[i];
        const auto& surface = cooked[i].surface;
        if (surface.strength > 0 && std::any_of(surface.emission.begin(), surface.emission.end(),
                                                [](float v) { return v > 0; })) emitting += users[i].size();
        if (i) out << ',';
        out << R"({"slot":)" << i << R"(,"name":)" << quote_json(cooked[i].name)
            << R"(,"baseColor":)" << material.baseColor
            << R"(,"normalConvention":)" << quote_json(material.normalConvention)
            << R"(,"emission":)" << surface.emission << R"(,"strength":)" << surface.strength
            << R"(,"opacity":)" << surface.opacity << R"(,"cutoff":)" << surface.cutoff
            << R"(,"masked":)" << surface.masked << R"(,"twoSided":)" << surface.two_sided
            << R"(,"textures":[)";
        for (size_t j = 0; j < material.textures.size(); ++j) {
            const auto& t = material.textures[j];
            const bool srgb = t.role == "diffuse" || t.role == "emission" || t.role == "specular";
            if (j) out << ',';
            out << R"({"role":)" << quote_json(t.role) << R"(,"uri":)" << quote_json(t.uri)
                << R"(,"colorSpace":")" << (srgb ? "sRGB" : "linear")
                << R"(","channels":)" << quote_json(t.channels) << R"(,"uv":)" << t.uv
                << R"(,"embedded":)" << t.embedded;
            if (!t.uvSet.empty()) out << R"(,"uvSet":)" << quote_json(t.uvSet);
            out << '}';
            auto path = t.uri;
            std::replace(path.begin(), path.end(), '\\', '/');
            std::error_code ec;
            const bool missing = !fs::is_regular_file((t.embedded ? extracted.parent_path() : sourceDir)
                                                      / fs::u8path(path), ec);
            for (int node : users[i]) {
                if (missing) issue("missing_texture", node, int(i), t.uri,
                                   "Referenced image is unavailable", "Relink the image in this material slot and reimport");
                if (t.role == "specular") issue("specular_not_orm", node, int(i), t.uri,
                                   "Specular color is not packed ORM", "Only declare PrismSpecularChannels=ORM for packed data");
            }
        }
        out << "]}";
    }

    out << R"(],"lights":[)";
    for (size_t i = 0; i < lights.size(); ++i) {
        const auto& light = lights[i];
        if (i) out << ',';
        const bool known = light.unit == "lx" || light.unit == "cd" || light.unit == "lm";
        if (!known) issue("unknown_light_unit", light.node, -1, "",
                          "Intensity retained without photometric conversion", "Set PrismLightUnit on the light");
        out << R"({"node":)" << light.node << R"(,"type":)" << quote_json(light.type)
            << R"(,"color":)" << light.color << R"(,"intensity":)" << light.intensity
            << R"(,"unit":)" << quote_json(known ? light.unit : "unknown")
            << R"(,"sourceUnit":)" << quote_json(light.unit)
            << R"(,"range":)" << light.range << R"(,"innerCone":)" << light.innerCone
            << R"(,"outerCone":)" << light.outerCone
            << R"(,"direction":)" << forward(nodes[light.node].world, light.forwardAxis) << '}';
    }
    out << R"(],"counts":{"fixtures":)" << fixtures << R"(,"lights":)" << lights.size()
        << R"(,"emissiveSurfaces":)" << emitting << R"(},"diagnostics":[)" << issues.str()
        << R"(],"manualRepairs":[]})";
    return out.str();
}
} // namespace prism::tools
