#include "../src/render/world/curve.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

using psycles::contract::CurveGeometryDesc;
using psycles::contract::CurveShape;
using psycles::contract::MaterialId;
using psycles::luisa_backend::detail::build_curve_geometry_bounds;
using psycles::luisa_backend::detail::build_curve_geometry_upload;
using psycles::luisa_backend::detail::curve_segment_curve_index;
using psycles::luisa_backend::detail::curve_segment_key_after;
using psycles::luisa_backend::detail::curve_segment_key_before;
using psycles::luisa_backend::detail::curve_segment_key_end;
using psycles::luisa_backend::detail::CurveSegmentGpu;

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error{message};
  }
}

void expect_segment(const CurveSegmentGpu &segment, std::uint32_t key_before,
                    std::uint32_t key_begin, std::uint32_t key_end,
                    std::uint32_t key_after, std::uint32_t curve_index,
                    std::uint32_t cycles_curve_index,
                    std::uint32_t cycles_segment_index) {
  static_cast<void>(cycles_curve_index);
  static_cast<void>(cycles_segment_index);
  expect(curve_segment_key_before(segment) == key_before,
         "wrong preceding key");
  expect(segment.key_begin == key_begin, "wrong segment-begin key");
  expect(curve_segment_key_end(segment) == key_end, "wrong segment-end key");
  expect(curve_segment_key_after(segment) == key_after, "wrong following key");
  expect(curve_segment_curve_index(segment) == curve_index,
         "wrong local curve index");
}

void test_typed_segments_and_cycles_identity() {
  const CurveGeometryDesc geometry{
      .name = "Two Curves",
      .shape = CurveShape::ribbon,
      .subdivisions = 3u,
      .keys = {{-8.0f, 0.0f, 0.0f, 0.0f},
               {0.0f, 0.0f, 0.0f, 0.2f},
               {0.0f, 0.0f, 0.0f, 0.2f},
               {-8.0f, 0.0f, 0.0f, 0.0f},
               {2.0f, 0.0f, 0.0f, 0.1f},
               {3.0f, 0.0f, 0.0f, 0.1f},
               {4.0f, 0.0f, 0.0f, 0.1f}},
      .curve_first_key = {0u, 4u},
      .material_slots = {MaterialId{41u}, MaterialId{43u}},
      .curve_material_slots = {1u, 0u},
      .default_uv_layer = "RootUV",
      .uv_layers = {{"DetailUV", {{0.6f, 0.7f}, {0.8f, 0.9f}}},
                    {"RootUV", {{0.1f, 0.2f}, {0.3f, 0.4f}}}},
      .color_attributes = {{"RootColor",
                            {{0.1f, 0.2f, 0.3f, 1.0f},
                             {0.4f, 0.5f, 0.6f, 1.0f}}}},
      .intercept = {0.0f, 0.25f, 0.75f, 1.0f, 0.0f, 0.5f, 1.0f},
      .length = {8.0f, 2.0f},
      .random = {}};

  const auto upload = build_curve_geometry_upload(geometry, 17u, 31u);
  expect(upload.keys.size() == 7u, "curve keys were not preserved");
  expect(upload.segments.size() == 5u, "wrong segment count");
  expect(upload.bounds.size() == 5u, "wrong AABB count");
  expect(upload.material_slots.size() == 2u, "wrong material-slot count");
  expect(upload.default_uv_layer == "RootUV", "default UV layer changed");
  expect(upload.uv_layers.size() == 2u, "named UV layers were dropped");
  const auto root_uv = upload.uv_layers.at("RootUV")[1u];
  expect(root_uv.x == 0.3f && root_uv.y == 0.4f,
         "curve-domain UV values changed");
  expect(upload.color_attributes.size() == 1u,
         "curve-domain colors were dropped");
  const auto root_color = upload.color_attributes.at("RootColor")[1u];
  expect(root_color.x == 0.4f && root_color.y == 0.5f && root_color.z == 0.6f &&
             root_color.w == 1.0f,
         "curve-domain color values changed");
  expect(upload.intercept.size() == 7u, "wrong Intercept domain");
  expect(upload.length.size() == 2u, "wrong Length domain");
  expect(upload.random.size() == 2u, "wrong Random domain");

  expect_segment(upload.segments[0u], 0u, 0u, 1u, 2u, 0u, 17u, 31u);
  expect_segment(upload.segments[1u], 0u, 1u, 2u, 3u, 0u, 17u, 32u);
  expect_segment(upload.segments[2u], 1u, 2u, 3u, 3u, 0u, 17u, 33u);
  expect_segment(upload.segments[3u], 4u, 4u, 5u, 6u, 1u, 18u, 34u);
  expect_segment(upload.segments[4u], 4u, 5u, 6u, 6u, 1u, 18u, 35u);

  expect(upload.material_slots[0u] == 1u, "first material slot changed");
  expect(upload.material_slots[1u] == 0u, "second material slot changed");
  expect(upload.intercept[2u] == 0.75f, "Intercept value changed");
  expect(upload.intercept[6u] == 1.0f, "final Intercept value changed");
  expect(upload.length[1u] == 2.0f, "Length value changed");
  expect(upload.random[0u] == 0.0f, "missing Random was not zero");
  expect(upload.random[1u] == 0.0f, "missing Random was not zero");
}

void test_independent_bezier_spans() {
  const CurveGeometryDesc geometry{
      .name = "Two span Bezier",
      .shape = CurveShape::thick,
      .basis = psycles::contract::CurveBasis::bezier_spans,
      .keys = {{1, 2, 1, .3f}, {0, 0, 1, 0}, {3, 0, 1, .1f}, {2, 2, 1, .4f},
               {4, -1, 0, .02f}, {3, 0, 1, .1f}, {6, 2, 3, 0}, {5, -1, 2, .05f}},
      .curve_first_key = {0u},
      .material_slots = {MaterialId{10u}},
      .curve_material_slots = {0u}};
  const auto upload = build_curve_geometry_upload(geometry, 4u, 17u);
  expect(upload.segments.size() == 2u && upload.keys.size() == 8u,
         "two Bezier spans must not get a connecting segment");
  expect_segment(upload.segments[0], 0, 1, 2, 3, 0, 4, 17);
  expect_segment(upload.segments[1], 4, 5, 6, 7, 0, 4, 18);
  for (unsigned span = 0; span < 2; ++span) {
    const auto base = 4u * span;
    const auto &box = upload.bounds[span];
    for (unsigned j = 0; j <= 64; ++j) {
      const double u = j / 64., v = 1. - u;
      const std::array<double, 4> bernstein{3. * v * v * u, v * v * v, u * u * u, 3. * u * u * v};
      const std::array<double, 4> cardinal{-.5 * u * v * v, 1. + .5 * u * u * (3. * u - 5.),
                                           .5 * u * (1. + u * (4. - 3. * u)), -.5 * u * u * v};
      std::array<double, 4> reference{}, decoded{};
      for (unsigned k = 0; k < 4; ++k) {
        const auto &p = geometry.keys[base + k];
        const std::array<float, 4> values{p.x, p.y, p.z, p.w};
        for (unsigned axis = 0; axis < 4; ++axis) {
          reference[axis] += bernstein[k] * values[axis];
          decoded[axis] += cardinal[k] * upload.keys[base + k][axis];
        }
      }
      for (unsigned axis = 0; axis < 4; ++axis) {
        expect(std::abs(reference[axis] - decoded[axis]) < 1.e-6,
               "Bezier position or radius changed in the upload");
        if (axis < 3) {
          expect(box.packed_min[axis] <= reference[axis] - reference[3] &&
                     box.packed_max[axis] >= reference[axis] + reference[3],
                 "Bezier hull omitted a tangent point");
        }
      }
    }
  }
}

void test_bounds_match_cycles_segment_radius_rule() {
  const CurveGeometryDesc geometry{.name = "Analytic Extremum",
                                   .shape = CurveShape::ribbon,
                                   .keys = {{-8.0f, 0.0f, 0.0f, 0.0f},
                                            {0.0f, 0.0f, 0.0f, 0.2f},
                                            {0.0f, 0.0f, 0.0f, 0.2f},
                                            {-8.0f, 0.0f, 0.0f, 0.0f}},
                                   .curve_first_key = {0u}};
  const auto upload = build_curve_geometry_upload(geometry, 0u, 0u);

  // The middle span is the degenerate quadratic x(u) = 4u(1-u). Cycles'
  // curvebounds only solves derivative roots when the cubic coefficient is
  // non-zero, so this exact source case retains the endpoint interval [0, 0]
  // even though the mathematical center reaches one. Hair::Curve::bounds_grow
  // then expands it by max(radius[key_begin], radius[key_end]) == 0.2; it also
  // deliberately does not spline the radius controls, whose cubic would peak
  // at 0.225 here.
  const auto &bounds = upload.bounds[1u];
  const auto is_near = [](float lhs, float rhs) noexcept {
    return std::abs(lhs - rhs) <= 1.0e-6f;
  };
  expect(is_near(bounds.packed_min[0u], -0.2f),
         "wrong Cycles segment AABB minimum");
  expect(is_near(bounds.packed_max[0u], 0.2f),
         "Cycles degenerate-quadratic bound changed");
  expect(is_near(bounds.packed_min[1u], -0.2f) &&
             is_near(bounds.packed_min[2u], -0.2f) &&
             is_near(bounds.packed_max[1u], 0.2f) &&
             is_near(bounds.packed_max[2u], 0.2f),
         "Cycles active-endpoint radius expansion changed");
}

void set_curve_bounds(const char *mode) {
#ifdef _WIN32
  const auto status = _putenv_s("PSYCLES_CURVE_BOUNDS", mode);
#else
  const auto status = *mode ? setenv("PSYCLES_CURVE_BOUNDS", mode, 1)
                            : unsetenv("PSYCLES_CURVE_BOUNDS");
#endif
  expect(status == 0, "cannot select curve bounds");
}

void test_bezier_bspline_envelopes() {
  using psycles::Vec4f;
  // Straight thin strand, changing width with an interior maximum, repeated
  // keys, and a translated span with very small relative differences.
  const CurveGeometryDesc geometry{
      .name = "B-spline ribbons",
      .shape = CurveShape::ribbon,
      .basis = psycles::contract::CurveBasis::bspline,
      .subdivisions = 4u,
      .keys = {{-1, 0, 0, 1e-7f}, {0, 0, 0, 1e-7f}, {1, 0, 0, 1e-7f}, {2, 0, 0, 1e-7f},
               {-7, 2, 1, 0}, {2, 4, 1, .8f}, {-3, -2, 1, .8f}, {6, 3, 1, 0},
               {0, 0, 0, 2}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0},
               {100000, 2, -3, 0}, {100001, 3, -2, .01f},
               {100002, 4, -1, .001f}, {100003, 5, 0, .2f}},
      .curve_first_key = {0u, 4u, 8u, 12u}};
  const auto *mode = std::getenv("PSYCLES_CURVE_BOUNDS");
  const std::string saved = mode ? mode : "";
  set_curve_bounds("");
  const auto default_upload = build_curve_geometry_upload(geometry, 11u, 37u);
  set_curve_bounds("control");
  const auto baseline = build_curve_geometry_upload(geometry, 11u, 37u);
  set_curve_bounds("bezier");
  const auto tight = build_curve_geometry_upload(geometry, 11u, 37u);
  set_curve_bounds("guarded");
  const auto guarded = build_curve_geometry_upload(geometry, 11u, 37u);
  const auto whole = build_curve_geometry_bounds(geometry);
  test_bounds_match_cycles_segment_radius_rule();
  set_curve_bounds(saved.c_str());
  expect(default_upload.bounds.size() == guarded.bounds.size(),
         "default curve bounds segment count changed");
  for (size_t i = 0; i < guarded.bounds.size(); ++i) {
    for (unsigned axis = 0; axis < 3u; ++axis) {
      expect(default_upload.bounds[i].packed_min[axis] == guarded.bounds[i].packed_min[axis] &&
                 default_upload.bounds[i].packed_max[axis] == guarded.bounds[i].packed_max[axis],
             "default B-spline bounds did not match guarded mode");
    }
  }
  expect(whole.valid && tight.bounds.size() == 4u && baseline.bounds.size() == 4u,
         "B-spline segment count changed");
  expect(guarded.bounds.size() == 4u && guarded.segments.size() == 4u &&
             guarded.keys.size() == baseline.keys.size() && guarded.bounds[0].packed_min[0] > -1.f &&
             guarded.bounds[0].packed_max[0] < 2.f, "invalid guarded B-spline upload");
  for (size_t i = 0; i < guarded.keys.size(); ++i) {
    const auto &a = guarded.keys[i], &b = baseline.keys[i];
    expect(a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w, "curve key changed");
  }
  expect(baseline.bounds[0].packed_min[0] <= -1 && baseline.bounds[0].packed_max[0] >= 2,
         "default control hull changed");
  expect(tight.bounds[0].packed_min[0] > -0.001f && tight.bounds[0].packed_max[0] < 1.001f,
         "straight B-spline envelope did not shrink");
  expect(tight.bounds[1].packed_max[2] >= 1.76666f,
         "interior radius extremum was clipped");
  std::array<float, 3> lo = baseline.bounds[0].packed_min, hi = baseline.bounds[0].packed_max;
  for (unsigned segment = 0; segment < 4; ++segment) {
    const auto &box = tight.bounds[segment];
    const auto first = segment * 4u;
    expect_segment(guarded.segments[segment], first, first + 1, first + 2, first + 3,
                   segment, 11 + segment, 37 + segment);
    expect_segment(tight.segments[segment], first, first + 1, first + 2, first + 3,
                   segment, 11 + segment, 37 + segment);
    for (unsigned axis = 0; axis < 3; ++axis) {
      expect(guarded.bounds[segment].packed_min[axis] <= box.packed_min[axis] &&
                 guarded.bounds[segment].packed_max[axis] >= box.packed_max[axis],
             "guarded bounds clipped the Bernstein hull");
      lo[axis] = std::min(lo[axis], baseline.bounds[segment].packed_min[axis]);
      hi[axis] = std::max(hi[axis], baseline.bounds[segment].packed_max[axis]);
    }
    // Independent uniform basis, including every subdivision endpoint used
    // in Ribbon at levels 0 through 4, plus the intervals between them.
    for (unsigned k = 0; k <= 1024; ++k) {
      const auto u = k / 1024.0, v = 1.0 - u;
      const auto eval = [&](float Vec4f::*coord) {
        const auto *p = geometry.keys.data() + first;
        return (v * v * v * (p[0].*coord) + (4 - 6 * u * u + 3 * u * u * u) * (p[1].*coord) +
                (4 - 6 * v * v + 3 * v * v * v) * (p[2].*coord) + u * u * u * (p[3].*coord)) / 6;
      };
      const std::array center{eval(&Vec4f::x), eval(&Vec4f::y), eval(&Vec4f::z)};
      const auto radius = eval(&Vec4f::w);
      // Test tangent support planes, including the rows of a reflected,
      // nonuniform affine transform. Translation cancels from both sides.
      constexpr double rows[][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1},
                                    {-2, .5, 0}, {.125, .25, 0}, {.1, 0, 4}};
      for (const auto &row : rows) {
        double lower{}, upper{}, position{}, norm2{};
        for (unsigned axis = 0; axis < 3; ++axis) {
          const auto a = row[axis] * box.packed_min[axis];
          const auto b = row[axis] * box.packed_max[axis];
          lower += std::min(a, b);
          upper += std::max(a, b);
          position += row[axis] * center[axis];
          norm2 += row[axis] * row[axis];
        }
        const auto extent = std::sqrt(norm2) * radius;
        expect(lower <= position - extent && upper >= position + extent,
               "B-spline AABB excludes a tangent point");
      }
    }
  }
  expect(whole.minimum == psycles::Vec3f{lo[0], lo[1], lo[2]} &&
             whole.maximum == psycles::Vec3f{hi[0], hi[1], hi[2]},
         "BLAS bounds optimization changed Cycles volume membership bounds");
}

} // namespace

int main() {
  try {
    test_typed_segments_and_cycles_identity();
    test_bounds_match_cycles_segment_radius_rule();
    test_bezier_bspline_envelopes();
    test_independent_bezier_spans();
    return EXIT_SUCCESS;
  } catch (const std::exception &error) {
    std::cerr << "curve geometry upload test failed: " << error.what() << '\n';
    return EXIT_FAILURE;
  }
}
