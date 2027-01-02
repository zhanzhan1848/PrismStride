#pragma once

#include "Test.h"
#include "Engine/Geometry/Geometry.h"
#include "Engine/Geometry/GeometryFieldRasterizer.h"
#include "Engine/Geometry/GeometryTypes.h"
#include "Engine/Components/Entity.h"
#include "Engine/Components/Transform.h"
#include "Engine/Components/Geometry.h"

#ifdef __APPLE__
#include <AppKit/AppKit.hpp>
#endif

#include <iostream>
#include <cassert>
#include <cmath>
#include <ctime>

class Engine_Test : public Test
#ifdef __APPLE__
    , public NS::ApplicationDelegate
#endif
{
public:
    Engine_Test() = default;

    bool initialize() override {
        srand((u32)time(nullptr));
        prism::geometry::init();
        std::cout << "=== Geometry API Integration Test ===" << std::endl;
        run_all_tests();
        return true;
    }

    void run() override {}
    void shutdown() override {}

#ifdef __APPLE__
    void applicationDidFinishLaunching(NS::Notification* notification) override {
        NS::Application* pApp = reinterpret_cast<NS::Application*>(notification->object());
        pApp->activateIgnoringOtherApps(true);
        initialize();
        pApp->terminate(nullptr);
    }

    void applicationWillFinishLaunching(NS::Notification* notification) override {
        NS::Application* pApp = reinterpret_cast<NS::Application*>(notification->object());
        pApp->setActivationPolicy(NS::ActivationPolicy::ActivationPolicyRegular);
    }

    bool applicationShouldTerminateAfterLastWindowClosed(NS::Application*) override {
        return true;
    }
#endif

private:
    static constexpr f32 EPS = 1e-3f;

    void check(bool cond, const char* msg) {
        if (!cond) {
            std::cerr << "FAIL: " << msg << std::endl;
            assert(false);
        }
    }

    void approx(f32 a, f32 b, const char* msg) {
        check(std::abs(a - b) < EPS, msg);
    }

    void run_all_tests() {
        test_line();
        test_arc_three_point();
        test_arc_parametric();
        test_spline();
        test_polyline();
        test_control_point_modification();
        test_bounding_box();
        test_distance_to();
        test_tessellation_cache();
        test_field_rasterization();
        test_geometry_component();
        std::cout << "\n=== All Geometry API tests passed ===" << std::endl;
    }

    void test_line() {
        std::cout << "[Line] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,0,0});
        pts.push_back(prism::math::v3{1,1,0});
        auto h = prism::geometry::create(prism::geometry::GeometryType::Line, pts);
        check(h.is_valid(), "line handle valid");

        auto& cp = prism::geometry::get_control_points(h);
        check(cp.size() == 3, "line 3 control points");

        auto& tess = prism::geometry::tessellate(h, 0.01f);
        check(tess.size() >= 3, "line tessellation >= 3 points");

        f32 len = prism::geometry::compute_total_length(h);
        approx(len, 2.0f, "line total length == 2.0");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_arc_three_point() {
        std::cout << "[Arc3P] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{1,0,0});
        pts.push_back(prism::math::v3{0,1,0});
        pts.push_back(prism::math::v3{-1,0,0});
        auto h = prism::geometry::create_arc_three_point(pts);
        check(h.is_valid(), "arc3p handle valid");

        auto& tess = prism::geometry::tessellate(h, 0.01f);
        check(tess.size() >= 3, "arc3p tessellation >= 3 points");

        f32 len = prism::geometry::compute_total_length(h);
        check(len > 0.1f, "arc3p length > 0");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_arc_parametric() {
        std::cout << "[ArcParam] ";
        std::vector<prism::math::v3> endpoints;
        endpoints.push_back(prism::math::v3{1,0,0});
        endpoints.push_back(prism::math::v3{0,1,0});
        auto h = prism::geometry::create_arc_parametric(endpoints, 1.0f, 0.0f, 1.5707963f);
        check(h.is_valid(), "arc param handle valid");

        auto& tess = prism::geometry::tessellate(h, 0.01f);
        check(tess.size() >= 2, "arc param tessellation >= 2 points");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_spline() {
        std::cout << "[Spline] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,1,0});
        pts.push_back(prism::math::v3{2,0,0});
        pts.push_back(prism::math::v3{3,1,0});
        auto h = prism::geometry::create_spline(pts, false);
        check(h.is_valid(), "spline handle valid");

        auto& tess = prism::geometry::tessellate(h, 0.01f);
        check(tess.size() >= 4, "spline tessellation >= 4 points");

        auto p0 = prism::geometry::compute_point_at(h, 0.0f);
        approx(p0.x, 0.0f, "spline point_at(0).x == 0");
        approx(p0.y, 0.0f, "spline point_at(0).y == 0");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_polyline() {
        std::cout << "[Polyline] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,0,0});
        pts.push_back(prism::math::v3{1,1,0});
        pts.push_back(prism::math::v3{0,1,0});
        std::vector<prism::geometry::SegmentType> segs = {
            prism::geometry::SegmentType::Line,
            prism::geometry::SegmentType::Line,
            prism::geometry::SegmentType::Line
        };
        auto h = prism::geometry::create_polyline(pts, segs);
        check(h.is_valid(), "polyline handle valid");

        auto& tess = prism::geometry::tessellate(h, 0.01f);
        check(tess.size() >= 4, "polyline tessellation >= 4 points");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_control_point_modification() {
        std::cout << "[CtrlPtMod] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,0,0});
        auto h = prism::geometry::create(prism::geometry::GeometryType::Line, pts);

        prism::geometry::set_control_point(h, 0, prism::math::v3{5, 0, 0});
        auto& cp = prism::geometry::get_control_points(h);
        approx(cp[0].x, 5.0f, "set_control_point x == 5");

        std::vector<prism::math::v3> new_pts;
        new_pts.push_back(prism::math::v3{0,0,0});
        new_pts.push_back(prism::math::v3{2,0,0});
        new_pts.push_back(prism::math::v3{2,2,0});
        prism::geometry::set_control_points(h, new_pts);
        check(prism::geometry::get_control_point_count(h) == 3, "set_control_points count == 3");

        prism::geometry::append_point(h, prism::math::v3{2, 2, 2});
        check(prism::geometry::get_control_point_count(h) == 4, "append_point count == 4");

        prism::geometry::insert_point(h, 1, prism::math::v3{0.5f, 0, 0});
        check(prism::geometry::get_control_point_count(h) == 5, "insert_point count == 5");

        prism::geometry::remove_point(h, 1);
        check(prism::geometry::get_control_point_count(h) == 4, "remove_point count == 4");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_bounding_box() {
        std::cout << "[BBox] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{1,2,3});
        pts.push_back(prism::math::v3{4,5,6});
        auto h = prism::geometry::create(prism::geometry::GeometryType::Line, pts);
        auto bb = prism::geometry::compute_bounding_box(h);

        approx(bb.min.x, 1.0f, "bbox min.x");
        approx(bb.min.y, 2.0f, "bbox min.y");
        approx(bb.min.z, 3.0f, "bbox min.z");
        approx(bb.max.x, 4.0f, "bbox max.x");
        approx(bb.max.y, 5.0f, "bbox max.y");
        approx(bb.max.z, 6.0f, "bbox max.z");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_distance_to() {
        std::cout << "[DistTo] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,0,0});
        auto h = prism::geometry::create(prism::geometry::GeometryType::Line, pts);

        f32 d = prism::geometry::distance_to(h, prism::math::v3{0.5f, 1.0f, 0.0f});
        approx(d, 1.0f, "distance_to midpoint perpendicular");

        d = prism::geometry::distance_to(h, prism::math::v3{0.5f, 0.0f, 0.0f});
        approx(d, 0.0f, "distance_to on line");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_tessellation_cache() {
        std::cout << "[TessCache] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,0,0});
        auto h = prism::geometry::create(prism::geometry::GeometryType::Line, pts);

        auto& tess1 = prism::geometry::tessellate(h, 0.01f);
        auto& tess2 = prism::geometry::tessellate(h, 0.01f);
        check(&tess1 == &tess2, "tessellation cache returns same reference");

        prism::geometry::set_control_point(h, 0, prism::math::v3{0.5f, 0, 0});
        auto& tess3 = prism::geometry::tessellate(h, 0.01f);
        check(&tess1 != &tess3 || tess3[0].x != 0.0f, "tessellation invalidated on modify");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_field_rasterization() {
        std::cout << "[FieldRaster] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,0,0});
        auto h = prism::geometry::create(prism::geometry::GeometryType::Line, pts);

        prism::geometry::FieldRasterizeParams params;
        params.bounds_min = prism::math::v3{-1, -1, -1};
        params.bounds_max = prism::math::v3{2, 1, 1};
        params.resolution_x = 4;
        params.resolution_y = 2;
        params.resolution_z = 2;
        params.band_width = 1.0f;

        std::vector<prism::geometry::GeometryHandle> handles = {h};
        auto output = prism::geometry::rasterize(handles, params);

        check(output.data.size() == 4*2*2, "field rasterize output size");
        check(!output.data.empty(), "field rasterize non-empty");

        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }

    void test_geometry_component() {
        std::cout << "[GeomComponent] ";
        std::vector<prism::math::v3> pts;
        pts.push_back(prism::math::v3{0,0,0});
        pts.push_back(prism::math::v3{1,1,0});
        auto h = prism::geometry::create(prism::geometry::GeometryType::Line, pts);

        prism::transform::init_info tf{};
        tf.position[0] = 0; tf.position[1] = 0; tf.position[2] = 0;
        tf.rotation[0] = 0; tf.rotation[1] = 0;
        tf.rotation[2] = 0; tf.rotation[3] = 1;
        tf.scale[0] = 1; tf.scale[1] = 1; tf.scale[2] = 1;

        prism::geometry::component::init_info gi{};
        gi.handle = h;

        prism::game_entity::entity_info info{};
        info.transform = &tf;
        info.geometry = &gi;

        auto entity = prism::game_entity::create(info);
        check(entity.is_valid(), "geometry entity valid");

        auto geom = prism::geometry::component::get(entity.get_id());
        check(geom.is_valid(), "geometry component valid");
        check(geom.handle().is_valid(), "geometry component handle valid");

        const auto& tess = geom.tessellate();
        check(tess.size() >= 2, "geometry component tessellation");

        auto bb = geom.bounding_box();
        check(bb.min.x <= 0.0f && bb.max.x >= 1.0f, "geometry component bbox");

        prism::game_entity::remove(entity.get_id());
        prism::geometry::destroy(h);
        std::cout << "OK" << std::endl;
    }
};
