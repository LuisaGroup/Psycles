#include "curve_ribbon_component.h"
#include "cycles_shader_identity.h"
#include "detail/triangle_self_aliases.h"
#include "detail/triangle_self_map.h"
#include "path_kernel_curve_geometry.h"
#include "path_kernel_curve_primitive.h"
#include "path_kernel_scene_traversal.h"
#include "path_kernel_shadow_storage.h"
#include "path_kernel_subsurface_intersection.h"
#include "path_tracer_curve_scene.h"
#include "path_tracer_geometry.h"
#include "path_tracer_scene_geometry.h"
#include "scene/path_tracer_scene_upload.h"

#include <psycles/luisa/surface_ray.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/luisa-compute.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/dsl/coro_func.h>
#include <luisa/xir/instructions/if.h>
#include <luisa/xir/instructions/ray_query.h>
#include <luisa/xir/instructions/resource.h>
#include <luisa/xir/passes/dom_tree.h>
#include <luisa/xir/translators/ast2xir.h>

namespace {

using namespace luisa::compute;
using namespace psycles::luisa_backend::detail;
using psycles::luisa_backend::surface_ray::invalid_primitive;

inline constexpr std::size_t record_count = 23u;

[[nodiscard]] bool check_triangle_self_aliases() {
  const std::array<luisa::float3, 10> points{{
      {0.f, 0.f, 0.f}, {1.f, 0.f, 0.f}, {0.f, 1.f, 0.f},
      {-0.f, 0.f, 0.f}, {1.f, -0.f, 0.f}, {0.f, 1.f, -0.f},
      {std::nextafter(1.f, 2.f), 0.f, 0.f},
      {std::numeric_limits<float>::denorm_min(), 0.f, 0.f},
      {std::numeric_limits<float>::quiet_NaN(), 0.f, 0.f},
      {std::numeric_limits<float>::infinity(), 0.f, 0.f}}};
  constexpr std::array<Triangle, 16> faces{{
      {0, 1, 2}, {1, 2, 0}, {2, 0, 1}, // Both rotations of primitive 0.
      {0, 2, 1}, {4, 3, 5},            // Reverse winding shares its hash.
      {0, 1, 2}, {5, 3, 4}, {3, 4, 5}, // Two materials with independent representatives.
      {0, 6, 2}, {7, 1, 2},            // One ULP or a subnormal apart.
      {8, 1, 2}, {8, 1, 2}, {9, 1, 2}, {9, 1, 2},
      {0, 0, 1}, {0, 1, 0}}};
  constexpr std::array<luisa::uint, 16> slots{0, 0, 0, 0, 0, 1, 0, 1};
  const std::vector<TriangleSelfAlias> expected{
      {1, 0}, {2, 0}, {4, 3}, {6, 0}, {7, 5}, {15, 14}};
  const std::vector<TriangleSelfAlias> single_material{
      {1, 0}, {2, 0}, {4, 3}, {5, 0}, {6, 0}, {7, 0}, {15, 14}};
  return build_triangle_self_aliases(points, faces, slots) == expected &&
         build_triangle_self_aliases(points, faces, {}) == single_material &&
         build_triangle_self_aliases(points, faces, std::span{slots}.first(1u)).empty() &&
         build_triangle_self_aliases(points, {}, {}).empty();
}

[[nodiscard]] bool is_near(float actual, float expected,
                        float tolerance = 2.0e-6f) noexcept {
  return std::abs(actual - expected) <= tolerance;
}

[[nodiscard]] bool check_triangle_self_traversal(Device &device, Stream &stream,
                                                 bool split) {
  constexpr float gap = 0x1p-16f;
  constexpr std::array<luisa::float3, 9> points{{
      {-1, -1, 1}, {1, -1, 1}, {0, 1, 1},
      {-1, -1, 1}, {1, -1, 1}, {0, 1, 1},
      {-1, -1, 1 + gap}, {1, -1, 1 + gap}, {0, 1, 1 + gap}}};
  constexpr std::array faces{Triangle{0, 1, 2}, Triangle{4, 5, 3}, Triangle{6, 7, 8}};
  // Place the duplicate in the next page. The reference mesh contains just
  // the first face. The two other instances share the full three-face BLAS.
  constexpr auto base = TriangleSelfMap::page_size - 1u;
  auto aliases = build_triangle_self_aliases(points, faces, {});
  for (auto &a : aliases) {
    a.primitive += base;
    a.canonical += base;
  }
  auto map = std::make_shared<TriangleSelfMap>();
  const auto words = pack_triangle_self_map(aliases, map->page_count);
  if (words.empty()) { return false; }
  const auto upload = [&]<typename T>(const T &values) {
    auto buffer = device.create_buffer<typename T::value_type>(values.size());
    stream << buffer.copy_from(values.data());
    return buffer;
  };
  map->geometry_offsets = {base};
  map->deltas = upload(words);
  auto vertices = upload(points);
  auto triangles = upload(faces);
  auto single = device.create_mesh(vertices, triangles.view(0u, 1u));
  auto duplicated = device.create_mesh(vertices, triangles);
  auto scene = std::make_shared<LuisaSceneData>(device);
  scene->geometries.resize(2u);
  scene->triangle_self_map = map;
  scene->has_transparent_shadow_materials = false;
  scene->has_mixed_shadow_opacity_instances = false;
  const std::array instances{
      SceneTraversalInstanceGpu{.cycles_object_index = 3u, .cycles_primitive_offset = 17u},
      SceneTraversalInstanceGpu{.cycles_object_index = 5u, .cycles_primitive_offset = base},
      SceneTraversalInstanceGpu{.cycles_object_index = 7u, .cycles_primitive_offset = base}};
  std::array<luisa::uint2, 8> inverse{};
  inverse.fill(luisa::make_uint2(~0u));
  for (unsigned i = 0; i < instances.size(); ++i) {
    inverse[instances[i].cycles_object_index] = luisa::make_uint2(i, instances[i].cycles_primitive_offset);
  }
  constexpr std::array<luisa::uint, 3> opaque{};
  scene->traversal_instance_buffer = upload(instances);
  scene->traversal_shadow_opacity_buffer.emplace(upload(opaque));
  // Force one instance per TLAS in the second run. The same source/target
  // alias probes must then match using a global index in every callback.
  scene->accel.initialize(device, instances.size(), {},
                          split ? 1u : instance_buffer_limit());
  if (split && scene->accel.bank_count() != instances.size()) { return false; }
  const auto identity = luisa::make_float4x4(1.f);
  scene->accel.emplace_back(single, identity, 1u, false, 0u);
  scene->accel.emplace_back(duplicated, identity, 2u, false, 1u);
  scene->accel.emplace_back(duplicated, identity, 4u, false, 2u);
  stream << single.build() << duplicated.build();
  scene->accel.build_all(stream, Accel::BuildRequest::FORCE_BUILD);
  stream << synchronize();

  enum Expected { miss, reference, front, nearby, sibling };
  struct Probe {
    luisa::uint4 ray; // Visibility, source ID, light ID, extend past the nearby blocker.
    Expected closest, shadow;
  };
  constexpr auto none = invalid_primitive;
  constexpr Probe probes[]{
      {{1, none, none, 0}, reference, reference}, {{1, 17, none, 0}, miss, miss},
      {{2, none, none, 0}, front, front},
      {{2, base, none, 0}, miss, miss}, {{2, base + 1, none, 0}, miss, miss},
      {{2, none, base, 0}, front, miss}, {{2, none, base + 1, 0}, front, miss},
      {{2, base, none, 1}, nearby, nearby}, {{2, base + 1, none, 1}, nearby, nearby},
      {{6, base, none, 0}, sibling, sibling}, {{6, base + 1, none, 0}, sibling, sibling}};
  std::array<luisa::uint4, std::size(probes)> rays{};
  for (unsigned i = 0; i < rays.size(); ++i) { rays[i] = probes[i].ray; }
  auto inputs = upload(rays);
  std::array<luisa::float4, 2 * std::size(probes)> results{};
  auto output = device.create_buffer<luisa::float4>(results.size());
  const auto traversal = make_scene_traversal_component({.primitives = {.triangles = true}});
  for (const bool fast : {false, true}) {
    if (fast) {
      scene->traversal_object_instance_count = static_cast<unsigned>(inverse.size());
      scene->traversal_object_instance_buffer.emplace(upload(inverse));
    }
    Kernel1D trace = [scene, traversal](BufferUInt4 input, BufferFloat4 out) noexcept {
      const auto i = dispatch_x();
      const auto p = input.read(i);
      const auto ray = make_ray(make_float3(0.f), make_float3(0.f, 0.f, 1.f), 0.f,
                                select(1.f + gap * .5f, 2.f, p.w != 0u));
      const ScenePrimitiveIdentity src{select(5u, 3u, p.x == 1u), p.y};
      const ScenePrimitiveIdentity dst{5u, p.z};
      const auto main_hit = traversal->closest(scene, ray, p.x, src);
      const auto shadow_hit = traversal->closest_shadow(scene, ray, p.x, src, dst);
      const auto batch = traversal->collect_shadow(scene, ray, p.x, src, dst,
                                                    luisa::make_uint2(~0u), 8u);
      const auto record = [](const auto &hit, UInt blocked) {
        return make_float4(select(cast<float>(hit->inst), -1.f, hit->miss()),
                           cast<float>(hit->prim), hit->committed_ray_t, cast<float>(blocked));
      };
      out.write(i * 2u, record(main_hit, 0u));
      out.write(i * 2u + 1u, record(shadow_hit, batch->blocked));
    };
    auto shader = device.compile(trace);
    stream << shader(inputs, output).dispatch(static_cast<unsigned>(rays.size()))
           << output.copy_to(luisa::span{results}) << synchronize();
    for (unsigned i = 0; i < results.size(); ++i) {
      const auto &p = probes[i / 2u];
      const bool shadow = (i & 1u) != 0u;
      const auto expected = shadow ? p.shadow : p.closest;
      const auto v = results[i];
      const auto inst = expected == miss ? -1 : expected == reference ? 0 : expected == sibling ? 2 : 1;
      // Either native primitive may win the exact-distance tie.
      const auto prim_ok = expected == nearby ? v.y == 2.f :
                           v.y == 0.f || (expected != reference && v.y == 1.f);
      if (v.x != float(inst) || v.w != float(shadow && expected != miss) ||
          (expected != miss && (!prim_ok || !is_near(v.z, expected == nearby ? 1.f + gap : 1.f)))) {
        std::cerr << "Triangle exclusion probe=" << i / 2u << " fast=" << fast
                  << " shadow=" << shadow << " inst=" << v.x << " prim=" << v.y
                  << " t=" << v.z << " blocked=" << v.w << " expected_inst=" << inst << '\n';
        return false;
      }
    }
  }
  if (split) {
    // Move only the last bank. A candidate there can replace the first
    // commit, or be clipped by it. Probe the transform through its global ID.
    Kernel1D check = [scene](BufferFloat4 out) noexcept {
      const auto ray = make_ray(make_float3(0.f), make_float3(0.f, 0.f, 1.f), 0.f, 3.f);
      const auto nearest = scene->accel->intersect(ray, {.visibility_mask = 5u});
      const auto filtered = scene->accel->traverse(ray, {.visibility_mask = 5u})
          .on_surface_candidate([](auto &candidate) { candidate.commit(); }).trace();
      const auto p = scene->accel->instance_transform(2u) * make_float4(0.f, 0.f, 0.f, 1.f);
      out.write(0u, make_float4(cast<float>(nearest->inst), nearest->committed_ray_t,
                               cast<float>(filtered->inst), p.z));
      UInt visited = 0u;
      const auto stopped = scene->accel->traverse(ray, {.visibility_mask = 5u})
          .on_surface_candidate([&](auto &candidate) {
            visited += 1u;
            candidate.terminate();
          }).trace();
      static_cast<void>(stopped);
      out.write(1u, make_float4(cast<float>(visited), filtered->committed_ray_t, 0.f, 0.f));
    };
    auto shader = device.compile(check);
    for (const auto dz : {-0.5f, 0.5f}) {
      scene->accel.set_transform_on_update(2u, translation(luisa::make_float3(0.f, 0.f, dz)));
      scene->accel.build_all(stream, Accel::BuildRequest::PREFER_UPDATE);
      stream << shader(output).dispatch(1u) << output.copy_to(luisa::span{results}) << synchronize();
      const auto expect = dz < 0.f ? 2.f : 0.f;
      const auto distance = 1.f + std::min(0.f, dz);
      if (results[0].x != expect || results[0].z != expect ||
          !is_near(results[0].w, dz) || !is_near(results[0].y, distance) ||
          !is_near(results[1].y, distance) || results[1].x != 1.f) {
        std::cerr << "Segmented nearest-hit, termination or transform update failed\n";
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool equal_record(luisa::float4 actual,
                                luisa::float4 expected) noexcept {
  return is_near(actual.x, expected.x) && is_near(actual.y, expected.y) &&
         is_near(actual.z, expected.z) && is_near(actual.w, expected.w);
}

// Compare the two BLAS bounds with the same production shadow traversal and
// SVM key storage. The two instances differ only in bounds and visibility bit.
[[nodiscard]] bool check_bspline_shadows(Device &device, Stream &stream, const char *bounds_mode) {
  namespace abi = psycles::compiler::cycles_svm;
  constexpr float r = 0x1p-18f;
  const psycles::contract::CurveGeometryDesc geometry{
      .basis = psycles::contract::CurveBasis::bspline,
      .subdivisions = 4u,
      .keys = {{-1, 0, 0, r}, {0, 0, 0, 2*r}, {1, 0, 0, 3*r}, {2, 0, 0, 4*r},
               {-1, 3.5f, 0, 4*r}, {0, 2, 0, r}, {1, 2, 0, r}, {2, 3.5f, 0, 4*r}},
      .curve_first_key = {0u, 4u}};
  const auto set_bounds = [](const char *value) {
#ifdef _WIN32
    return _putenv_s("PSYCLES_CURVE_BOUNDS", value ? value : "");
#else
    return value ? setenv("PSYCLES_CURVE_BOUNDS", value, 1)
                 : unsetenv("PSYCLES_CURVE_BOUNDS");
#endif
  };
  const auto *env = std::getenv("PSYCLES_CURVE_BOUNDS");
  const bool had_env = env != nullptr;
  const std::string saved = env ? env : "";
  if (set_bounds("control")) { return false; }
  const auto wide = build_curve_geometry_upload(geometry, 17u, 0u);
  const bool changed = set_bounds(bounds_mode) == 0;
  const auto tight = build_curve_geometry_upload(geometry, 17u, 0u);
  if (set_bounds(had_env ? saved.c_str() : nullptr) || !changed ||
      wide.bounds.size() != 2u || tight.bounds.size() != 2u ||
      tight.bounds[0].packed_min[0] <= wide.bounds[0].packed_min[0]) {
    std::cerr << "B-spline bounds A/B control failed\n";
    return false;
  }

  // Straight span x=u, radius=(2+u)r. Probe both sides of each endpoint
  // and transverse edge. On an exact boundary only require agreement.
  constexpr int miss = -1, edge = -2;
  enum Mode { ordinary, source, light, sibling, grazing };
  struct Probe { float x, y, distance; Mode mode; int primitive; };
  constexpr float h = 0x1p-11f;
  constexpr Probe probes[]{
      {h, 1.9f*r, 4, ordinary, 0}, {-h, 0, 4, ordinary, miss},
      {1-h, -2.9f*r, 4, ordinary, 0}, {1+h, 0, 4, ordinary, miss},
      {0, 0, 4, ordinary, edge}, {1, 0, 4, ordinary, edge},
      {.5f, 2.49f*r, 4, ordinary, 0}, {.5f, 2.51f*r, 4, ordinary, miss},
      {.5f, 2.5f*r, 4, ordinary, edge}, {.5f, -2.5f*r, 4, ordinary, edge},
      {.5f, 0, 1, grazing, 0}, {.5f, 2.6f*r, 1, grazing, miss},
      // D_object=(0,0,1/4), so strict 2r/|D| exclusion at u=.5 is 20r.
      {.5f, 0, 19*r, ordinary, miss}, {.5f, 0, 20*r, ordinary, edge},
      {.5f, 0, 21*r, ordinary, 0}, {.5f, 0, 4, source, miss},
      {.5f, 0, 4, light, miss}, {.5f, 0, 4, sibling, 0},
      // Curved span has y(.5)=2.0625; the Catmull-Rom value is 1.8125.
      {.5f, 2.0625f, 4, source, 1}, {.5f, 1.8125f, 4, ordinary, miss}};
  constexpr auto n = std::size(probes);
  std::array<luisa::float4, n> inputs{};
  for (unsigned i = 0; i < n; ++i) {
    const auto &p = probes[i];
    const auto dx = p.mode == grazing ? 1.f : 0.f;
    const auto dz = p.mode == grazing ? 0x1p-10f : 1.f;
    inputs[i] = luisa::make_float4(2*p.x - dx*p.distance, .5f*p.y,
                                   -dz*p.distance, static_cast<float>(p.mode));
  }
  auto scene = std::make_shared<LuisaSceneData>();
  scene->curve_geometries.resize(1u);
  scene->cycles_svm = std::make_unique<CyclesSvmRuntime>();
  auto &svm = *scene->cycles_svm;
  svm.objects = std::make_unique<CyclesSvmObjectRuntime>();
  svm.geometry = std::make_unique<CyclesSvmGeometryRuntime>();
  const auto upload = [&]<typename T>(const T &values) {
    auto buffer = device.create_buffer<typename T::value_type>(values.size());
    stream << buffer.copy_from(values.data());
    return buffer;
  };
  std::array<abi::KernelObject, 2> objects{};
  objects[1].position_offset = 1;
  std::vector<abi::packed_float4> keys(1);
  for (auto k : wide.keys) { keys.push_back({k.x, k.y, k.z, k.w}); }
  svm.objects->object_buffer = upload(objects);
  svm.geometry->curve_key_buffer = upload(keys);
  const SceneTraversalInstanceGpu entry{
      .cycles_object_index = 1u, .cycles_primitive_offset = 17u,
      .primitive_kind_and_curve_subdivision = pack_scene_traversal_primitive(
          geometry_kind_curve, curve_basis_bspline_flag | geometry.subdivisions)};
  const std::array instances{entry, entry};
  scene->traversal_instance_buffer = upload(instances);
  auto segments = upload(wide.segments);
  scene->heap = device.create_bindless_array(geometry_bindless_stride);
  scene->heap.emplace_on_update(0u, segments);
  auto broad_boxes = upload(wide.bounds), tight_boxes = upload(tight.bounds);
  auto a = device.create_procedural_primitive(broad_boxes);
  auto b = device.create_procedural_primitive(tight_boxes);
  const auto tfm = luisa::make_float4x4(
      luisa::make_float4(2.f, 0.f, 0.f, 0.f), luisa::make_float4(0.f, .5f, 0.f, 0.f),
      luisa::make_float4(0.f, 0.f, 4.f, 0.f), luisa::make_float4(0.f, 0.f, 0.f, 1.f));
  scene->accel = device.create_accel();
  scene->accel.emplace_back(a, tfm, 1u, 0u);
  scene->accel.emplace_back(b, tfm, 2u, 1u);
  const auto traversal = make_scene_traversal_component({.primitives = {.curves = true}});
  Kernel1D trace = [scene, traversal](BufferFloat4 rays, BufferFloat4 out) noexcept {
    const auto i = dispatch_x();
    const auto p = rays.read(i / 2u);
    const auto d = select(make_float3(0.f, 0.f, 1.f), make_float3(1.f, 0.f, 0x1p-10f),
                          p.w == float(grazing));
    const auto hit = traversal->closest_shadow(
        scene, make_ray(p.xyz(), d, 0.f, 8.f), 1u << (i & 1u),
        {.object = select(1u, 0u, p.w == float(sibling)),
         .primitive = select(invalid_primitive, 17u,
                             (p.w == float(source)) | (p.w == float(sibling)))},
        {.object = 1u, .primitive = select(invalid_primitive, 17u, p.w == float(light))});
    out.write(i, make_float4(select(-1.f, cast<float>(hit->prim), hit->is_procedural()),
                             hit->committed_ray_t, cast<float>(hit->inst), 0.f));
  };
  auto shader = device.compile(trace);
  auto rays = upload(inputs);
  std::array<luisa::float4, 2*n> records{};
  auto output = device.create_buffer<luisa::float4>(records.size());
  stream << scene->heap.update() << a.build() << b.build() << scene->accel.build()
         << shader(rays, output).dispatch(2*n) << output.copy_to(luisa::span{records})
         << synchronize();
  for (unsigned i = 0; i < n; ++i) {
    const auto &p = probes[i];
    const auto ref = records[2*i], test = records[2*i+1];
    if (ref.x != test.x || !is_near(ref.y, test.y) ||
        (p.primitive != edge && ref.x != float(p.primitive)) ||
        (ref.x >= 0 && (ref.z != 0 || test.z != 1 ||
                       !is_near(ref.y, p.distance, 1.e-5f)))) {
      std::cerr << "B-spline shadow probe " << i << " wide/tight primitives "
                << ref.x << '/' << test.x << " distances " << ref.y << '/' << test.y << '\n';
      return false;
    }
  }
  std::cout << "B-spline shadow bounds: " << n << " wide/Bezier pairs passed\n";
  return true;
}

[[nodiscard]] bool
valid_backend_native_record(std::size_t index, luisa::float4 actual,
                            luisa::float4 expected) noexcept {
  constexpr auto coincident_forward = std::size_t{10u};
  constexpr auto coincident_endpoint = std::size_t{12u};
  constexpr auto filtered_coincident_endpoint = std::size_t{13u};
  constexpr auto coincident_truncated = std::size_t{14u};
  constexpr auto filtered_coincident_truncated = std::size_t{15u};
  constexpr auto curve_forward = std::size_t{0u};
  constexpr auto curve_wrong_source = std::size_t{2u};
  constexpr auto curve_triangle_source = std::size_t{4u};
  constexpr auto curve_unknown_source = std::size_t{5u};
  constexpr auto transformed_overlap = std::size_t{16u};
  constexpr auto near_overlap = std::size_t{20u};
  const auto miss = equal_record(actual, make_float4(0.0f)) ||
                    is_near(actual.y, static_cast<float>(invalid_primitive));
  if ((index == filtered_coincident_endpoint ||
       index == filtered_coincident_truncated) &&
      miss) {
    // These are the source-filtered variants of the endpoint probes below.
    // The non-endpoint probe at index 11 verifies that rejecting a candidate
    // continues traversal; an open interval may have no candidate to reject.
    return true;
  }
  if (index == curve_forward || index == curve_wrong_source ||
      index == curve_triangle_source || index == curve_unknown_source) {
    // Both procedural primitives are identical segments of the same Cycles
    // curve. Their local acceleration indices are not renderer identities.
    return is_near(actual.x, expected.x) && is_near(actual.y, expected.y) &&
           (is_near(actual.z, 0.0f) || is_near(actual.z, 1.0f)) &&
           is_near(actual.w, expected.w);
  }
  if (index == coincident_forward || index == coincident_endpoint ||
      index == coincident_truncated) {
    // RayQuery does not specify closed triangle-ray interval endpoints.
    // Vulkan's native query excludes t == tmin and t == tmax, while the HIP
    // and fallback implementations currently report them. Both behaviours
    // are valid here: production rays use an offset origin and candidate
    // filtering instead of relying on an endpoint intersection.
    if ((index == coincident_endpoint || index == coincident_truncated) &&
        miss) {
      return true;
    }
    // RayQuery deliberately leaves exact-distance candidate order to the
    // backend. Both identities describe the same accepted surface; the
    // adjacent odd-numbered cases separately prove that rejecting either
    // identity continues traversal to the other one.
    const auto first_identity = is_near(actual.y, 489.0f) && is_near(actual.w, 2.0f);
    const auto second_identity =
        is_near(actual.y, 1936.0f) && is_near(actual.w, 3.0f);
    return is_near(actual.x, expected.x) && is_near(actual.z, 100.0f) &&
           (first_identity || second_identity);
  }
  if (index == transformed_overlap) {
    const auto transform_applied = is_near(actual.y, 2131.0f) &&
                                   is_near(actual.z, 20474114.0f) &&
                                   is_near(actual.w, 4.0f);
    const auto object_space = is_near(actual.y, 2372.0f) &&
                              is_near(actual.z, 3396299.0f) &&
                              is_near(actual.w, 5.0f);
    return is_near(actual.x, expected.x) && (transform_applied || object_space);
  }
  if (index == near_overlap) {
    // The two nearly coincident Barbershop-floor instances are both valid
    // closest candidates at backend precision. The invariant needed by path
    // tracing is that the selected identity is filtered from the derived
    // shadow ray and the sibling does not create a false occluder.
    const auto valid_object =
        is_near(actual.x, 5011.0f) || is_near(actual.x, 5066.0f);
    return valid_object && is_near(actual.y, expected.y) &&
           is_near(actual.z, expected.z) && is_near(actual.w, expected.w);
  }
  return equal_record(actual, expected);
}

struct TraversalXirShape {
  std::size_t instructions{};
  std::size_t callable_definitions{};
  std::size_t ray_query_loops{};
  std::size_t triangle_candidate_reads{};
  std::size_t procedural_candidate_reads{};
  std::size_t instance_transform_queries{};
  std::size_t resource_reads{};
  std::size_t control_point_reads{};
  std::size_t minimum_control_point_true_guard_depth{
      std::numeric_limits<std::size_t>::max()};
  std::size_t candidate_ray_reads{};
  std::size_t world_ray_reads{};
  std::size_t minimum_candidate_ray_true_guard_depth{
      std::numeric_limits<std::size_t>::max()};
};

[[nodiscard]] TraversalXirShape
traversal_xir_shape(const std::shared_ptr<LuisaSceneData> &scene,
                    SceneTraversalStagePlan plan, bool collect_shadow = false) {
  const auto traversal = make_scene_traversal_component(plan);
  Kernel1D shape = [scene, traversal,
                    collect_shadow](BufferUInt output) noexcept {
    const auto ray =
        make_ray(make_float3(0.0f), make_float3(0.0f, 0.0f, 1.0f), 0.0f, 10.0f);
    if (collect_shadow) {
      const auto batch = traversal->collect_shadow(
          scene, ray, 0xffu, ScenePrimitiveIdentity::invalid(),
          ScenePrimitiveIdentity::invalid(), luisa::make_uint2(~0u), 8u);
      output.write(0u, batch->count);
    } else {
      const auto hit = traversal->closest(scene, ray, 0xffu,
                                          ScenePrimitiveIdentity::invalid());
      output.write(0u, hit->inst);
    }
  };
  TraversalXirShape result;
  result.callable_definitions =
      shape.function()->function().custom_callables().size();
  auto module = luisa::compute::xir::ast_to_xir_translate(
      shape.function()->function(), {});
  for (auto *function : module->function_list()) {
    if (auto *definition = function->definition()) {
      const auto dominators = luisa::compute::xir::compute_dom_tree(
          function, {.compute_dominance_frontiers = false});
      std::vector<luisa::compute::xir::IfInst *> selections;
      definition->traverse_instructions(
          [&](luisa::compute::xir::Instruction *instruction) noexcept {
            if (instruction->isa<luisa::compute::xir::IfInst>()) {
              selections.emplace_back(
                  static_cast<luisa::compute::xir::IfInst *>(instruction));
            }
          });
      definition->traverse_instructions([&](luisa::compute::xir::Instruction
                                                *instruction) noexcept {
        const auto true_guard_depth = [&]() noexcept {
          auto depth = std::size_t{0u};
          for (auto *selection : selections) {
            depth += dominators.dominates(selection->true_block(),
                                          instruction->parent_block());
          }
          return depth;
        };
        ++result.instructions;
        result.ray_query_loops +=
            instruction->isa<luisa::compute::xir::RayQueryLoopInst>() ? 1u : 0u;
        if (instruction->isa<luisa::compute::xir::RayQueryObjectReadInst>()) {
          const auto *read =
              static_cast<const luisa::compute::xir::RayQueryObjectReadInst *>(
                  instruction);
          result.triangle_candidate_reads +=
              read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_TRIANGLE_CANDIDATE_HIT
                  ? 1u
                  : 0u;
          result.procedural_candidate_reads +=
              read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_PROCEDURAL_CANDIDATE_HIT
                  ? 1u
                  : 0u;
          if (read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_CANDIDATE_OBJECT_SPACE_RAY) {
            ++result.candidate_ray_reads;
            result.minimum_candidate_ray_true_guard_depth =
                std::min(result.minimum_candidate_ray_true_guard_depth,
                         true_guard_depth());
          }
          result.world_ray_reads +=
              read->op() == luisa::compute::xir::RayQueryObjectReadOp::
                                RAY_QUERY_OBJECT_WORLD_SPACE_RAY
                  ? 1u
                  : 0u;
        }
        if (instruction->isa<luisa::compute::xir::ResourceQueryInst>()) {
          const auto *query =
              static_cast<const luisa::compute::xir::ResourceQueryInst *>(
                  instruction);
          result.instance_transform_queries +=
              query->op() == luisa::compute::xir::ResourceQueryOp::
                                 RAY_TRACING_INSTANCE_TRANSFORM
                  ? 1u
                  : 0u;
        }
        result.resource_reads +=
            instruction->isa<luisa::compute::xir::ResourceReadInst>() ? 1u : 0u;
        if (instruction->isa<luisa::compute::xir::ResourceReadInst>()) {
          const auto *read =
              static_cast<const luisa::compute::xir::ResourceReadInst *>(
                  instruction);
          if (read->op() ==
                  luisa::compute::xir::ResourceReadOp::BINDLESS_BUFFER_READ &&
              read->type() == Type::of<luisa::float4>()) {
            ++result.control_point_reads;
            result.minimum_control_point_true_guard_depth =
                std::min(result.minimum_control_point_true_guard_depth,
                         true_guard_depth());
          }
        }
      });
    }
  }
  return result;
}

} // namespace

int main(int argc, char **argv) {
  if (!check_triangle_self_aliases()) {
    std::cerr << "Incorrect exact triangle self-alias mapping.\n";
    return EXIT_FAILURE;
  }
  const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};
  const auto local_shadow_hits =
      argc > 2 && std::string_view{argv[2]} == "local";
  Context context{argv[0]};
  auto device = context.create_device(backend);
  auto stream = device.create_stream();
  if (!check_triangle_self_traversal(device, stream, false) ||
      !check_triangle_self_traversal(device, stream, true)) { return EXIT_FAILURE; }
  if (backend == "vk" && !local_shadow_hits &&
      (!check_bspline_shadows(device, stream, "bezier") ||
       !check_bspline_shadows(device, stream, "guarded"))) {
    return EXIT_FAILURE;
  }
  auto scene = std::make_shared<LuisaSceneData>();
  // Production traversal plans are derived from these host capability lists;
  // the synthetic test populates device buffers manually, so mirror the one
  // triangle and one curve resource represented below.
  scene->geometries.resize(1u);
  scene->curve_geometries.resize(1u);

  psycles::Mat4f bottle_transform;
  bottle_transform.elements[0u] = 0.5903866291046143f;
  bottle_transform.elements[5u] = 0.5903866291046143f;
  bottle_transform.elements[10u] = 0.5903866291046143f;
  bottle_transform.elements[12u] = 0.4168449342250824f;
  bottle_transform.elements[13u] = 8.169964790344238f;
  bottle_transform.elements[14u] = 1.4632248878479004f;
  psycles::Mat4f coincident_transform_source;
  coincident_transform_source.elements[12u] = 5.0f;
  const auto bottle_world_to_object =
      to_luisa(cycles_inverse_transform(bottle_transform));
  const auto coincident_world_to_object =
      to_luisa(cycles_inverse_transform(coincident_transform_source));
  psycles::Mat4f overlap_a_transform;
  overlap_a_transform.elements = {-4.013790899648484e-8f,
                                  -0.9182483553886414f,
                                  0.0f,
                                  0.0f,
                                  1.0184273719787598f,
                                  -4.4516873742850294e-8f,
                                  0.0f,
                                  0.0f,
                                  0.0f,
                                  0.0f,
                                  0.9999998807907104f,
                                  0.0f,
                                  1.6824010610580444f,
                                  4.567445755004883f,
                                  -0.0029841959476470947f,
                                  1.0f};
  psycles::Mat4f overlap_b_transform;
  overlap_b_transform.elements = {6.932582152785471e-8f,
                                  -0.9182483553886414f,
                                  0.0f,
                                  0.0f,
                                  1.0184273719787598f,
                                  7.688912972980688e-8f,
                                  0.0f,
                                  0.0f,
                                  0.0f,
                                  0.0f,
                                  0.9999998807907104f,
                                  0.0f,
                                  1.6824010610580444f,
                                  4.567445755004883f,
                                  -0.0029841959476470947f,
                                  1.0f};
  const auto overlap_a_world_to_object =
      to_luisa(cycles_inverse_transform(overlap_a_transform));
  const auto overlap_b_world_to_object =
      to_luisa(cycles_inverse_transform(overlap_b_transform));

  constexpr auto curve_bindless_base = geometry_bindless_stride;
  const std::array geometries{
      GeometryGpu{.bindless_base = 0u,
                  .material_offset = 0u,
                  .material_count = 1u,
                  .cycles_primitive_offset = 100u,
                  .primitive_kind = geometry_kind_triangle},
      GeometryGpu{.bindless_base = curve_bindless_base,
                  .material_offset = 1u,
                  .material_count = 1u,
                  .cycles_primitive_offset = 200u,
                  .cycles_segment_offset = 300u,
                  .primitive_kind = geometry_kind_curve,
                  .curve_subdivision_level = 2u},
      GeometryGpu{.bindless_base = 2u * geometry_bindless_stride,
                  .material_offset = 0u,
                  .material_count = 1u,
                  .cycles_primitive_offset = 20474114u,
                  .primitive_kind = geometry_kind_triangle},
      GeometryGpu{.bindless_base = 3u * geometry_bindless_stride,
                  .material_offset = 0u,
                  .material_count = 1u,
                  .cycles_primitive_offset = 3396299u,
                  .primitive_kind = geometry_kind_triangle},
      GeometryGpu{.bindless_base = 4u * geometry_bindless_stride,
                  .material_offset = 0u,
                  .material_count = 1u,
                  .cycles_primitive_offset = 700000u,
                  .primitive_kind = geometry_kind_triangle}};
  const auto identity_world_to_object = luisa::make_float4x4(1.0f);
  const std::array instances{
      InstanceGpu{.geometry_index = 0u,
                  .cycles_object_index = 11u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 1u,
                  .override_offset = 0u,
                  .override_count = 1u,
                  .cycles_object_index = 22u,
                  .cycles_primitive_offset = 200u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .cycles_object_index = 489u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = coincident_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .cycles_object_index = 1936u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = coincident_world_to_object},
      InstanceGpu{.geometry_index = 2u,
                  .cycles_object_index = 2131u,
                  .cycles_primitive_offset = 20474114u,
                  .cycles_transform_applied = 1u,
                  .cycles_world_to_object = bottle_world_to_object},
      InstanceGpu{.geometry_index = 3u,
                  .cycles_object_index = 2372u,
                  .cycles_primitive_offset = 3396299u,
                  .cycles_world_to_object = bottle_world_to_object},
      InstanceGpu{.geometry_index = 4u,
                  .cycles_object_index = 5011u,
                  .cycles_primitive_offset = 700000u,
                  .cycles_world_to_object = overlap_a_world_to_object},
      InstanceGpu{.geometry_index = 4u,
                  .cycles_object_index = 5066u,
                  .cycles_primitive_offset = 700000u,
                  .cycles_world_to_object = overlap_b_world_to_object},
      // Six transparent layers are inserted in far-to-near instance order.
      // The collector must therefore derive distance order from candidates,
      // never from TLAS construction or callback order.
      InstanceGpu{.geometry_index = 0u,
                  .override_offset = 1u,
                  .override_count = 1u,
                  .visibility_mask = 0x02u | shadow_visibility,
                  .cycles_object_index = 3006u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .override_offset = 1u,
                  .override_count = 1u,
                  .visibility_mask = 0x02u | shadow_visibility,
                  .cycles_object_index = 3005u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .override_offset = 1u,
                  .override_count = 1u,
                  .visibility_mask = 0x02u | shadow_visibility,
                  .cycles_object_index = 3004u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .override_offset = 1u,
                  .override_count = 1u,
                  .visibility_mask = 0x02u | shadow_visibility,
                  .cycles_object_index = 3003u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .override_offset = 1u,
                  .override_count = 1u,
                  .visibility_mask = 0x02u | shadow_visibility,
                  .cycles_object_index = 3002u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .override_offset = 1u,
                  .override_count = 1u,
                  .visibility_mask = 0x02u | shadow_visibility,
                  .cycles_object_index = 3001u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object},
      InstanceGpu{.geometry_index = 0u,
                  .override_offset = 2u,
                  .override_count = 1u,
                  .visibility_mask = 0x04u,
                  .cycles_object_index = 3007u,
                  .cycles_primitive_offset = 100u,
                  .cycles_world_to_object = identity_world_to_object}};
  constexpr std::array geometry_materials{
      MaterialBindingGpu{.surface_tag = 41u,
                         .cycles_shader_index = 5u,
                         .material_identity = 105u},
      MaterialBindingGpu{.surface_tag = 55u,
                         .cycles_shader_index = 7u,
                         .material_identity = 107u}};
  constexpr std::array override_materials{
      MaterialBindingGpu{.surface_tag = 77u,
                         .cycles_shader_index = 9u,
                         .material_identity = 109u},
      MaterialBindingGpu{.surface_tag = 78u,
                         .cycles_shader_index = 10u,
                         .material_identity = 110u,
                         .flags = material_flag_has_transparent_shadow},
      MaterialBindingGpu{.surface_tag = 79u,
                         .cycles_shader_index = 11u,
                         .material_identity = 111u}};
  const auto traversal_tables = build_scene_traversal_tables(
      {.geometries = geometries,
       .instances = instances,
       .geometry_materials = geometry_materials,
       .override_materials = override_materials});
  if (!traversal_tables.ok() ||
      traversal_tables.instances.size() != instances.size() ||
      traversal_tables.material_flags.size() !=
          geometry_materials.size() + override_materials.size() ||
      traversal_tables.instances[1u].bindless_base != curve_bindless_base ||
      traversal_tables.instances[1u].cycles_object_index != 22u ||
      traversal_tables.instances[1u]
              .primitive_kind_and_curve_subdivision !=
          pack_scene_traversal_primitive(geometry_kind_curve, 2u) ||
      traversal_tables.instances[8u].override_material_offset != 3u ||
      (traversal_tables.material_flags[3u] &
       material_flag_has_transparent_shadow) == 0u) {
    std::cerr << "scene traversal quotient construction failed\n";
    return EXIT_FAILURE;
  }
  auto invalid_instances = instances;
  invalid_instances[0u].geometry_index =
      static_cast<std::uint32_t>(geometries.size());
  if (build_scene_traversal_tables(
          {.geometries = geometries,
           .instances = invalid_instances,
           .geometry_materials = geometry_materials,
           .override_materials = override_materials})
          .ok()) {
    std::cerr << "scene traversal quotient accepted an invalid geometry\n";
    return EXIT_FAILURE;
  }
  invalid_instances = instances;
  invalid_instances[0u].cycles_primitive_offset += 1u;
  if (build_scene_traversal_tables(
          {.geometries = geometries,
           .instances = invalid_instances,
           .geometry_materials = geometry_materials,
           .override_materials = override_materials})
          .ok()) {
    std::cerr << "scene traversal quotient accepted inconsistent identity\n";
    return EXIT_FAILURE;
  }
  invalid_instances = instances;
  invalid_instances[0u].override_count =
      static_cast<std::uint32_t>(override_materials.size() + 1u);
  if (build_scene_traversal_tables(
          {.geometries = geometries,
           .instances = invalid_instances,
           .geometry_materials = geometry_materials,
           .override_materials = override_materials})
          .ok()) {
    std::cerr << "scene traversal quotient accepted an invalid override\n";
    return EXIT_FAILURE;
  }
  auto invalid_geometries = geometries;
  invalid_geometries[0u].curve_subdivision_level =
      scene_traversal_curve_subdivision_maximum + 1u;
  if (build_scene_traversal_tables(
          {.geometries = invalid_geometries,
           .instances = instances,
           .geometry_materials = geometry_materials,
           .override_materials = override_materials})
          .ok()) {
    std::cerr << "scene traversal quotient accepted lossy packed metadata\n";
    return EXIT_FAILURE;
  }
  constexpr std::array vertices{luisa::float3{-2.0f, -2.0f, 4.0f},
                                luisa::float3{2.0f, -2.0f, 4.0f},
                                luisa::float3{0.0f, 2.0f, 4.0f}};
  constexpr std::array triangles{Triangle{0u, 1u, 2u}};
  constexpr std::array overlap_vertices{
      luisa::float3{-0.12768065929412842f, -0.016480661928653717f,
                    -0.002021433785557747f},
      luisa::float3{-0.1807040125131607f, 0.0647093877196312f,
                    -0.002321503823623061f},
      luisa::float3{-0.18065254390239716f, -0.016480661928653717f,
                    -0.002021433785557747f}};
  constexpr std::array bottle_vertices{
      luisa::float3{0.04980994760990143f, -0.015110095962882042f,
                    0.0014796979958191514f},
      luisa::float3{0.047333888709545135f, -0.0196063332259655f,
                    0.0005811812588945031f},
      luisa::float3{0.04902583360671997f, -0.01487223245203495f,
                    0.0005811817827634513f}};
  std::array<luisa::float3, bottle_vertices.size()> bottle_world_vertices{};
  for (std::size_t i = 0u; i < bottle_vertices.size(); ++i) {
    const auto transformed = cycles_transform_point(
        bottle_transform,
        {bottle_vertices[i].x, bottle_vertices[i].y, bottle_vertices[i].z});
    bottle_world_vertices[i] =
        luisa::make_float3(transformed.x, transformed.y, transformed.z);
  }
  // The two segments are geometrically identical but have distinct Cycles
  // segment identities. Their device primitive order is deliberately opposite
  // to the Cycles order: Cycles packs the segment ordinal into prim_type, so
  // device primitive 0 must win the exact-distance tie on every backend.
  constexpr std::array curve_keys{luisa::float4{-2.0f, 0.0f, 2.0f, 0.4f},
                                  luisa::float4{-1.0f, 0.0f, 2.0f, 0.4f},
                                  luisa::float4{1.0f, 0.0f, 2.0f, 0.4f},
                                  luisa::float4{2.0f, 0.0f, 2.0f, 0.4f},
                                  luisa::float4{-2.0f, 0.0f, 2.0f, 0.4f},
                                  luisa::float4{-1.0f, 0.0f, 2.0f, 0.4f},
                                  luisa::float4{1.0f, 0.0f, 2.0f, 0.4f},
                                  luisa::float4{2.0f, 0.0f, 2.0f, 0.4f}};
  constexpr std::array curve_segments{
      CurveSegmentGpu{.key_begin = 1u, .curve_index_and_flags = 0u},
      CurveSegmentGpu{.key_begin = 5u, .curve_index_and_flags = 0u}};
  constexpr std::array curve_bounds{AABB{.packed_min = {-2.5f, -0.5f, 1.5f},
                                         .packed_max = {2.5f, 0.5f, 2.5f}},
                                    AABB{.packed_min = {-2.5f, -0.5f, 1.5f},
                                         .packed_max = {2.5f, 0.5f, 2.5f}}};
  constexpr std::array curve_material_slots{0u};
  constexpr std::array curve_intercepts{0.0f, 0.2f, 0.6f, 1.0f,
                                        0.0f, 0.2f, 0.6f, 1.0f};
  constexpr std::array curve_lengths{3.5f};
  constexpr std::array curve_randoms{0.25f};

  scene->geometry_buffer = device.create_buffer<GeometryGpu>(geometries.size());
  scene->instance_buffer = device.create_buffer<InstanceGpu>(instances.size());
  scene->geometry_material_buffer =
      device.create_buffer<MaterialBindingGpu>(geometry_materials.size());
  scene->override_material_buffer =
      device.create_buffer<MaterialBindingGpu>(override_materials.size());
  scene->traversal_instance_buffer =
      device.create_buffer<SceneTraversalInstanceGpu>(
          traversal_tables.instances.size());
  scene->traversal_material_flags_buffer =
      device.create_buffer<luisa::uint>(
          traversal_tables.material_flags.size());
  auto vertex_buffer = device.create_buffer<luisa::float3>(vertices.size());
  auto triangle_buffer = device.create_buffer<Triangle>(triangles.size());
  auto mesh = device.create_mesh(vertex_buffer, triangle_buffer);
  auto bottle_vertex_buffer =
      device.create_buffer<luisa::float3>(bottle_vertices.size());
  auto bottle_world_vertex_buffer =
      device.create_buffer<luisa::float3>(bottle_world_vertices.size());
  auto bottle_triangle_buffer =
      device.create_buffer<Triangle>(triangles.size());
  auto bottle_mesh =
      device.create_mesh(bottle_vertex_buffer, bottle_triangle_buffer);
  auto overlap_vertex_buffer =
      device.create_buffer<luisa::float3>(overlap_vertices.size());
  auto overlap_triangle_buffer =
      device.create_buffer<Triangle>(triangles.size());
  auto overlap_mesh =
      device.create_mesh(overlap_vertex_buffer, overlap_triangle_buffer);
  auto bounds_buffer = device.create_buffer<AABB>(curve_bounds.size());
  auto segment_buffer =
      device.create_buffer<CurveSegmentGpu>(curve_segments.size());
  auto key_buffer = device.create_buffer<luisa::float4>(curve_keys.size());
  auto curve_material_buffer =
      device.create_buffer<luisa::uint>(curve_material_slots.size());
  auto curve_intercept_buffer =
      device.create_buffer<float>(curve_intercepts.size());
  auto curve_length_buffer = device.create_buffer<float>(curve_lengths.size());
  auto curve_random_buffer = device.create_buffer<float>(curve_randoms.size());
  auto curves = device.create_procedural_primitive(bounds_buffer);

  scene->heap = device.create_bindless_array(5u * geometry_bindless_stride);
  scene->heap.emplace_on_update(0u, triangle_buffer);
  scene->heap.emplace_on_update(4u, curve_material_buffer);
  scene->heap.emplace_on_update(9u, vertex_buffer);
  scene->heap.emplace_on_update(curve_bindless_base, segment_buffer);
  scene->heap.emplace_on_update(curve_bindless_base + 1u, key_buffer);
  scene->heap.emplace_on_update(curve_bindless_base + 3u,
                                curve_intercept_buffer);
  scene->heap.emplace_on_update(curve_bindless_base + 4u,
                                curve_material_buffer);
  scene->heap.emplace_on_update(curve_bindless_base + 5u, curve_length_buffer);
  scene->heap.emplace_on_update(curve_bindless_base + 6u, curve_random_buffer);
  scene->heap.emplace_on_update(2u * geometry_bindless_stride,
                                bottle_triangle_buffer);
  scene->heap.emplace_on_update(2u * geometry_bindless_stride + 9u,
                                bottle_world_vertex_buffer);
  scene->heap.emplace_on_update(3u * geometry_bindless_stride,
                                bottle_triangle_buffer);
  scene->heap.emplace_on_update(3u * geometry_bindless_stride + 9u,
                                bottle_vertex_buffer);
  scene->heap.emplace_on_update(4u * geometry_bindless_stride,
                                overlap_triangle_buffer);
  scene->heap.emplace_on_update(4u * geometry_bindless_stride + 9u,
                                overlap_vertex_buffer);
  scene->accel = device.create_accel();
  scene->accel.emplace_back(mesh, make_float4x4(1.0f), 0xffu, false, 0u);
  scene->accel.emplace_back(curves, make_float4x4(1.0f), 0xffu, 1u);
  const auto coincident_transform = translation(make_float3(5.0f, 0.0f, 0.0f));
  scene->accel.emplace_back(mesh, coincident_transform, 0xffu, false, 2u);
  scene->accel.emplace_back(mesh, coincident_transform, 0xffu, false, 3u);
  const auto bottle_luisa_transform = to_luisa(bottle_transform);
  scene->accel.emplace_back(bottle_mesh, bottle_luisa_transform, 0xffu, false,
                            4u);
  scene->accel.emplace_back(bottle_mesh, bottle_luisa_transform, 0xffu, false,
                            5u);
  scene->accel.emplace_back(overlap_mesh, to_luisa(overlap_a_transform), 0xffu,
                            false, 6u);
  scene->accel.emplace_back(overlap_mesh, to_luisa(overlap_b_transform), 0xffu,
                            false, 7u);
  for (auto layer = std::uint32_t{0u}; layer < 6u; ++layer) {
    const auto distance = 6.0f - static_cast<float>(layer);
    scene->accel.emplace_back(
        mesh, translation(make_float3(10.0f, 0.0f, distance - 4.0f)),
        0x02u | shadow_visibility, false, 8u + layer);
  }
  scene->accel.emplace_back(mesh, translation(make_float3(10.0f, 0.0f, 3.0f)),
                            0x04u, false, 14u);
  // The compact local domain deliberately has a different ordinal space and
  // traversal order from the primary TLAS. User ids are the sole canonical
  // injection back into InstanceGpu/primary-TLAS identity.
  scene->subsurface_accel.emplace(device.create_accel());
  scene->subsurface_accel->emplace_back(mesh, coincident_transform, 0xffu,
                                        false, 3u);
  scene->subsurface_accel->emplace_back(mesh, make_float4x4(1.0f), 0xffu, false,
                                        0u);
  scene->subsurface_instance_count = 2u;
  scene->ambient_occlusion_local_accel.emplace(device.create_accel());
  scene->ambient_occlusion_local_accel->emplace_back(
      mesh, make_float4x4(1.0f), 0xffu, false, 0u);
  scene->ambient_occlusion_local_accel->emplace_back(
      mesh, coincident_transform, 0xffu, false, 2u);
  scene->ambient_occlusion_local_accel->emplace_back(
      mesh, coincident_transform, 0xffu, false, 3u);

  const auto empty_shape = traversal_xir_shape(scene, {});
  const auto triangle_shape =
      traversal_xir_shape(scene, {.primitives = {.triangles = true}});
  const auto curve_shape =
      traversal_xir_shape(scene, {.primitives = {.curves = true}});
  const auto mixed_shape = traversal_xir_shape(
      scene, {.primitives = {.triangles = true, .curves = true}});
  const auto shadow_batch_shape = traversal_xir_shape(
      scene, {.primitives = {.triangles = true, .curves = true}}, true);
  const auto report_shapes =
      std::getenv("PSYCLES_REPORT_SHADER_SHAPES") != nullptr;
  if (report_shapes) {
    std::cerr << "scene traversal XIR: empty=" << empty_shape.instructions
              << ", triangles=" << triangle_shape.instructions
              << ", curves=" << curve_shape.instructions
              << ", mixed=" << mixed_shape.instructions
              << ", shadow_batch=" << shadow_batch_shape.instructions
              << ", curve_control_reads=" << curve_shape.control_point_reads
              << ", curve_control_guard_depth="
              << curve_shape.minimum_control_point_true_guard_depth
              << ", curve_ray_guard_depth="
              << curve_shape.minimum_candidate_ray_true_guard_depth << '\n';
  }
  if (empty_shape.triangle_candidate_reads != 0u ||
      empty_shape.procedural_candidate_reads != 0u ||
      empty_shape.callable_definitions != 0u ||
      triangle_shape.triangle_candidate_reads == 0u ||
      triangle_shape.resource_reads != 1u ||
      triangle_shape.procedural_candidate_reads != 0u ||
      triangle_shape.callable_definitions != 0u ||
      curve_shape.triangle_candidate_reads != 0u ||
      curve_shape.procedural_candidate_reads == 0u ||
      curve_shape.control_point_reads != 4u ||
      curve_shape.minimum_control_point_true_guard_depth < 2u ||
      curve_shape.candidate_ray_reads != 1u ||
      curve_shape.world_ray_reads != 0u ||
      curve_shape.minimum_candidate_ray_true_guard_depth < 2u ||
      curve_shape.instance_transform_queries != 0u ||
      curve_shape.callable_definitions != 0u ||
      mixed_shape.triangle_candidate_reads == 0u ||
      mixed_shape.procedural_candidate_reads == 0u ||
      mixed_shape.control_point_reads != 4u ||
      mixed_shape.minimum_control_point_true_guard_depth < 2u ||
      mixed_shape.candidate_ray_reads != 1u ||
      mixed_shape.world_ray_reads != 0u ||
      mixed_shape.minimum_candidate_ray_true_guard_depth < 2u ||
      mixed_shape.instance_transform_queries != 0u ||
      mixed_shape.callable_definitions != 0u ||
      empty_shape.ray_query_loops != 0u ||
      triangle_shape.ray_query_loops != 1u ||
      curve_shape.ray_query_loops != 1u || mixed_shape.ray_query_loops != 1u ||
      shadow_batch_shape.ray_query_loops != 1u ||
      shadow_batch_shape.triangle_candidate_reads == 0u ||
      shadow_batch_shape.procedural_candidate_reads == 0u ||
      shadow_batch_shape.control_point_reads != 4u ||
      shadow_batch_shape.minimum_control_point_true_guard_depth < 2u ||
      shadow_batch_shape.candidate_ray_reads != 1u ||
      shadow_batch_shape.world_ray_reads != 0u ||
      shadow_batch_shape.minimum_candidate_ray_true_guard_depth < 2u ||
      shadow_batch_shape.callable_definitions != 0u ||
      !(empty_shape.instructions < triangle_shape.instructions &&
        empty_shape.instructions < curve_shape.instructions &&
        triangle_shape.instructions < mixed_shape.instructions &&
        curve_shape.instructions < mixed_shape.instructions)) {
    std::cerr << "FAILED: primitive capability did not bound scene-traversal "
                 "XIR\n";
    return EXIT_FAILURE;
  }

  auto output = device.create_buffer<luisa::float4>(record_count);
  const auto traversal = make_scene_traversal_component(
      {.primitives = {.triangles = true, .curves = true}});
  const auto curve_primitive = make_curve_primitive_component();
  const auto curve_geometry = make_curve_geometry_component();
  Kernel1D evaluate = [scene, traversal, curve_primitive,
                       curve_geometry](BufferFloat4 records) noexcept {
    const UInt test = dispatch_x();
    $if(test >= 21u) {
      const auto local_hit =
          (*scene->subsurface_accel)
              ->intersect(make_ray(make_float3(select(5.0f, 0.0f, test == 22u),
                                               0.0f, 0.0f),
                                   make_float3(0.0f, 0.0f, 1.0f), 0.0f, 10.0f),
                          {.visibility_mask = 0xffu});
      const auto primary_instance =
          subsurface_primary_instance(scene, select(0u, 1u, test == 22u));
      records.write(test, make_float4(cast<float>(primary_instance),
                                      cast<float>(local_hit->inst),
                                      cast<float>(local_hit->prim),
                                      local_hit->committed_ray_t));
      $return();
    };
    UInt source_object = invalid_primitive;
    UInt source_primitive = invalid_primitive;
    UInt light_object = invalid_primitive;
    UInt light_primitive = invalid_primitive;
    source_object = select(source_object, 22u, (test == 1u) | (test == 2u));
    source_primitive = select(source_primitive, select(200u, 201u, test == 2u),
                              (test == 1u) | (test == 2u));
    source_object = select(source_object, 11u, test == 4u);
    source_primitive = select(source_primitive, 100u, test == 4u);
    source_object = select(source_object, 1u, test == 5u);
    source_primitive = select(source_primitive, 0u, test == 5u);
    const auto exclude_later_coincident =
        (test == 11u) | (test == 13u) | (test == 15u);
    source_object = select(source_object, 1936u, exclude_later_coincident);
    source_primitive = select(source_primitive, 100u, exclude_later_coincident);
    light_object = select(light_object, 22u, test == 3u);
    light_primitive = select(light_primitive, 200u, test == 3u);
    source_object = select(source_object, 2131u, test == 17u);
    source_primitive = select(source_primitive, 20474114u, test == 17u);
    light_object = select(light_object, 2131u, test == 18u);
    light_primitive = select(light_primitive, 20474114u, test == 18u);
    source_object = select(source_object, 2372u, test == 19u);
    source_primitive = select(source_primitive, 3396299u, test == 19u);
    const auto ray_x = select(0.0f, 5.0f, test >= 10u);
    const auto ray_z = select(0.0f, 4.0f, (test == 12u) | (test == 13u));
    const auto ray_maximum = select(10.0f, 4.0f, test >= 14u);
    const auto bottle_test = (test >= 16u) & (test <= 19u);
    const auto overlap_test = test == 20u;
    const auto ray_origin =
        select(select(make_float3(ray_x, 0.0f, ray_z),
                      make_float3(1.8301146030426025f, 9.144867897033691f,
                                  1.5106611251831055f),
                      bottle_test),
               make_float3(2.7035441398620605f, 8.901592254638672f,
                           1.234214186668396f),
               overlap_test);
    const auto ray_direction =
        select(select(make_float3(0.0f, 0.0f, 1.0f),
                      make_float3(-0.8146389126777649f, -0.5793101787567139f,
                                  -0.02762461081147194f),
                      bottle_test),
               make_float3(-0.23053720593452454f, -0.9327327013015747f,
                           -0.27724069356918335f),
               overlap_test);
    const auto ray_maximum_for_test =
        select(select(ray_maximum, 125.67607116699219f, bottle_test),
               101.64700317382812f, overlap_test);
    const auto ray =
        make_ray(ray_origin, ray_direction, 0.0f, ray_maximum_for_test);
    const auto hit = traversal->closest_shadow(
        scene, ray, 0xffu,
        {.object = source_object, .primitive = source_primitive},
        {.object = light_object, .primitive = light_primitive});
    records.write(test,
                  make_float4(hit->committed_ray_t, cast<float>(hit->inst),
                              cast<float>(hit->prim),
                              select(0.0f, 1.0f, hit->is_procedural())));

    $if(overlap_test) {
      // This is the Barbershop floor configuration which exposed a false
      // self-shadow between two nearly coincident instances. Reconstruct the
      // selected backend-native hit, then prove that identity filtering never
      // reports that same source again. A backend may still report the nearly
      // coincident sibling; RayQuery does not impose a cross-backend tie or
      // coplanarity policy.
      const auto instance = scene->instance_buffer->read(hit->inst);
      const auto geometry =
          scene->geometry_buffer->read(instance.geometry_index);
      const auto triangle =
          scene->heap->buffer<Triangle>(geometry.bindless_base).read(hit->prim);
      const auto positions =
          scene->heap->buffer<luisa::float3>(geometry.bindless_base + 9u);
      const auto p0 = positions.read(triangle.i0);
      const auto p1 = positions.read(triangle.i1);
      const auto p2 = positions.read(triangle.i2);
      const auto object_position =
          p0 + hit->bary.x * (p1 - p0) + hit->bary.y * (p2 - p0);
      const auto world_position = (scene->accel->instance_transform(hit->inst) *
                                   make_float4(object_position, 1.0f))
                                      .xyz();
      const auto shadow_ray =
          make_ray(world_position,
                   make_float3(0.5150954127311707f, 0.6604911684989929f,
                               0.5462856888771057f),
                   0.0f, 3.6035547256469727f);
      const auto cycles_object = instance.cycles_object_index;
      const auto cycles_primitive =
          geometry.cycles_primitive_offset + hit->prim;
      const auto shadow_hit = traversal->closest_shadow(
          scene, shadow_ray, 0xffu,
          {.object = cycles_object, .primitive = cycles_primitive},
          ScenePrimitiveIdentity::invalid());
      UInt shadow_object = invalid_primitive;
      UInt shadow_primitive = invalid_primitive;
      $if(!shadow_hit->miss()) {
        const auto shadow_instance =
            scene->instance_buffer->read(shadow_hit->inst);
        const auto shadow_geometry =
            scene->geometry_buffer->read(shadow_instance.geometry_index);
        shadow_object = shadow_instance.cycles_object_index;
        shadow_primitive =
            shadow_geometry.cycles_primitive_offset + shadow_hit->prim;
      };
      const auto repeated_source = (shadow_object == cycles_object) &
                                   (shadow_primitive == cycles_primitive);
      records.write(test, make_float4(cast<float>(cycles_object),
                                      cast<float>(cycles_primitive),
                                      select(0.0f, 1.0f, repeated_source),
                                      hit->committed_ray_t));
    };

    $if((test >= 10u) & (test <= 19u)) {
      $if(!hit->miss()) {
        const auto instance = scene->instance_buffer->read(hit->inst);
        const auto geometry =
            scene->geometry_buffer->read(instance.geometry_index);
        records.write(
            test,
            make_float4(
                hit->committed_ray_t, cast<float>(instance.cycles_object_index),
                cast<float>(geometry.cycles_primitive_offset + hit->prim),
                cast<float>(hit->inst)));
      };
    };

    $if(test == 6u) {
      const auto primitive = curve_primitive->emit(scene, 1u, 0u);
      records.write(
          test, make_float4(cast<float>(primitive.material_binding.surface_tag),
                            cast<float>(primitive.cycles_object_index),
                            cast<float>(primitive.cycles_primitive_index),
                            cast<float>(primitive.cycles_surface_shader &
                                        cycles_shader_identity::shader_mask)));
    };
    $if(test == 7u) {
      const auto geometry = curve_geometry->emit(scene, 1u, 0u, ray, 2.0f);
      records.write(test, make_float4(geometry.intersection.u,
                                      geometry.intersection.v,
                                      geometry.intercept, geometry.length));
    };
    $if(test == 8u) {
      const auto geometry = curve_geometry->emit(scene, 1u, 0u, ray, 2.0f);
      records.write(test, make_float4(geometry.thickness, geometry.random,
                                      geometry.tangent_normal.z,
                                      geometry.shading_normal.z));
    };
    $if(test == 9u) {
      const auto geometry = curve_geometry->emit(scene, 1u, 0u, ray, 2.0f);
      records.write(test, make_float4(geometry.position.x, geometry.position.y,
                                      geometry.position.z, geometry.dpdu.x));
    };
  };
  // This is also a compiler-pipeline regression. Bypass persistent shader
  // cache so every run exercises RayQuery outlining and its handler-local
  // storage analysis instead of hiding an accidental complexity regression.
  auto shader = device.compile(
      evaluate, luisa::compute::ShaderOption{.enable_cache = false});

  constexpr auto ambient_occlusion_record_count = std::size_t{6u};
  auto ambient_occlusion_output =
      device.create_buffer<luisa::uint>(ambient_occlusion_record_count);
  const auto triangle_traversal = make_scene_traversal_component(
      {.primitives = {.triangles = true}});
  Kernel1D evaluate_ambient_occlusion =
      [scene, traversal, triangle_traversal](BufferUInt records) noexcept {
        const auto test = dispatch_x();
        const auto local = (test >= 1u) & (test <= 3u);
        const auto at_coincident_instances = (test == 3u) | (test == 4u);
        const auto short_curve_probe = test <= 1u;
        const auto origin = select(
            make_float3(0.0f), make_float3(5.0f, 0.0f, 0.0f),
            at_coincident_instances);
        const auto ray = make_ray(
            origin, make_float3(0.0f, 0.0f, 1.0f), 0.0f,
            select(10.0f, 3.0f, short_curve_probe));
        ScenePrimitiveIdentity source{
            .object = select(11u, 489u, at_coincident_instances),
            .primitive = select(999u, 100u, at_coincident_instances)};
        Bool occluded;
        $if(test == 5u) {
          source = {.object = 11u, .primitive = 100u};
          occluded = triangle_traversal->ambient_occluded(
              scene, ray, source, false);
        }
        $else {
          occluded = traversal->ambient_occluded(scene, ray, source, local);
        };
        records.write(test, select(0u, 1u, occluded));
      };
  auto ambient_occlusion_shader = device.compile(
      evaluate_ambient_occlusion,
      luisa::compute::ShaderOption{.enable_cache = false});

  constexpr auto shadow_batch_lane_count = std::size_t{257u};
  constexpr auto shadow_test_block_size = std::uint32_t{256u};
  constexpr auto shadow_batch_record_count = std::size_t{9u};
  constexpr auto shadow_batch_output_count =
      shadow_batch_lane_count * shadow_batch_record_count;
  auto shadow_batch_output =
      device.create_buffer<luisa::float4>(shadow_batch_output_count);
  auto shadow_batch_storage =
      std::make_shared<ShadowIntersectionBatchStorage>(
          device, static_cast<std::uint32_t>(shadow_batch_lane_count));
  Kernel1D evaluate_shadow_batches =
      [scene, traversal, shadow_batch_storage](
          BufferFloat4 records, UInt runtime_capacity,
          UInt runtime_block_size) noexcept {
    set_block_size(shadow_test_block_size);
    // Match the production coroutine mapping. Raw hardware lane registers are
    // continuation-local, unlike dispatch_id after coroutine splitting.
    const auto storage_invocation =
        shadow_storage_invocation(runtime_block_size);
    const auto record_base =
        dispatch_x() * static_cast<std::uint32_t>(shadow_batch_record_count);
    const auto collect =
        [&](const Var<luisa::compute::Ray> &query_ray,
            Expr<std::uint32_t> visibility,
            const ScenePrimitiveIdentity &source,
            const ScenePrimitiveIdentity &light,
            Expr<std::uint32_t> transparent_maximum,
            Expr<luisa::uint2> previous_triangle = luisa::make_uint2(~0u)) noexcept {
          const auto summary = traversal->collect_shadow_summary(
              scene, query_ray, visibility, source, light, previous_triangle,
              transparent_maximum, *shadow_batch_storage,
              storage_invocation, runtime_capacity);
          return shadow_batch_storage->materialize(
              storage_invocation, summary, query_ray->t_max(),
              runtime_capacity);
        };
    const auto ray = make_ray(make_float3(10.0f, 0.0f, 0.0f),
                              make_float3(0.0f, 0.0f, 1.0f), 0.0f, 10.0f);
    auto all = collect(ray, 0x02u, ScenePrimitiveIdentity::invalid(),
                       ScenePrimitiveIdentity::invalid(), 8u);
    sort_shadow_intersection_batch(all);
    for (auto index = std::size_t{0u};
         index < shadow_intersection_batch_capacity; ++index) {
      const auto &hit = all->hits[static_cast<luisa::uint>(index)];
      records.write(record_base + static_cast<std::uint32_t>(index),
                    make_float4(hit->distance, cast<float>(hit->instance),
                                cast<float>(hit->primitive),
                                cast<float>(hit->hit_type)));
    }
    records.write(record_base + 4u,
                  make_float4(cast<float>(all->count), cast<float>(all->total),
                              cast<float>(all->blocked), 0.0f));

    const auto continuation_ray =
        make_ray(ray->origin(), ray->direction(),
                 psycles::luisa_backend::surface_ray::intersection_t_offset(
                     all->hits[3u]->distance),
                 ray->t_max());
    auto continuation =
        collect(continuation_ray, 0x02u,
                ScenePrimitiveIdentity::invalid(),
                ScenePrimitiveIdentity::invalid(), 4u, shadow_continuation_triangle(all->hits[3u]));
    sort_shadow_intersection_batch(continuation);
    records.write(record_base + 5u,
                  make_float4(continuation->hits[0u]->distance,
                              continuation->hits[1u]->distance,
                              cast<float>(continuation->count),
                              cast<float>(continuation->total)));

    auto excluded =
        collect(ray, 0x02u, {.object = 3001u, .primitive = 100u},
                ScenePrimitiveIdentity::invalid(), 8u);
    sort_shadow_intersection_batch(excluded);
    records.write(record_base + 6u,
                  make_float4(excluded->hits[0u]->distance,
                              cast<float>(excluded->hits[0u]->instance),
                              cast<float>(excluded->count),
                              cast<float>(excluded->total)));

    const auto exhausted =
        collect(ray, 0x02u, ScenePrimitiveIdentity::invalid(),
                ScenePrimitiveIdentity::invalid(), 5u);
    records.write(record_base + 7u,
                  make_float4(cast<float>(exhausted->blocked),
                              cast<float>(exhausted->total),
                              cast<float>(exhausted->count), 0.0f));

    const auto opaque =
        collect(ray, 0x06u, ScenePrimitiveIdentity::invalid(),
                ScenePrimitiveIdentity::invalid(), 8u);
    records.write(record_base + 8u,
                  make_float4(cast<float>(opaque->blocked),
                              cast<float>(opaque->total),
                              cast<float>(opaque->count), 0.0f));
  };
  auto shadow_batch_shader =
      device.compile(evaluate_shadow_batches,
                     luisa::compute::ShaderOption{.enable_cache = false});

  // The ownership map must remain injective across block boundaries. Split
  // the unique write and read into separate dispatches so the old
  // thread_x-only alias is observed deterministically rather than as a race.
  auto shadow_storage_identity_output =
      device.create_buffer<luisa::float4>(shadow_batch_lane_count);
  Kernel1D write_shadow_storage_identity =
      [shadow_batch_storage](UInt runtime_capacity,
                             UInt runtime_block_size) noexcept {
        set_block_size(shadow_test_block_size);
        const auto logical = dispatch_x();
        Var<ShadowIntersectionCall> hit;
        hit->instance = logical;
        hit->primitive = logical * 3u + 1u;
        hit->hit_type = logical * 5u + 2u;
        hit->distance = cast<float>(logical) + 0.25f;
        hit->barycentric =
            make_float2(cast<float>(logical) + 0.5f,
                        cast<float>(logical) + 0.75f);
        shadow_batch_storage->write(
            shadow_storage_invocation(runtime_block_size), 0u, hit,
            runtime_capacity);
      };
  Kernel1D read_shadow_storage_identity =
      [shadow_batch_storage](BufferFloat4 output, UInt runtime_capacity,
                             UInt runtime_block_size) noexcept {
        set_block_size(shadow_test_block_size);
        const auto hit = shadow_batch_storage->read(
            shadow_storage_invocation(runtime_block_size), 0u,
            runtime_capacity);
        output.write(dispatch_x(),
                     make_float4(cast<float>(hit->instance),
                                 cast<float>(hit->primitive),
                                 hit->distance, hit->barycentric.x));
      };
  auto shadow_storage_identity_writer = device.compile(
      write_shadow_storage_identity,
      luisa::compute::ShaderOption{.enable_cache = false});
  auto shadow_storage_identity_reader = device.compile(
      read_shadow_storage_identity,
      luisa::compute::ShaderOption{.enable_cache = false});

  // Exercise the production ownership boundary, not merely the raw SoA:
  // candidate records are transient to one resumed physical kernel, while
  // the fully materialized batch crosses the following coroutine edge. Even
  // and odd logical instances first enter distinct queues, so the common
  // consumer cannot rely on physical-lane identity or queue order.
  constexpr auto shadow_coro_record_count = std::size_t{7u};
  constexpr auto shadow_coro_output_count =
      shadow_batch_lane_count * shadow_coro_record_count;
  auto shadow_coro_output =
      device.create_buffer<luisa::float4>(shadow_coro_output_count);
  // Use the same production INTERSECT_SHADOW factory, without constructing
  // a material evaluator: this fixture intentionally owns traversal only.
  const auto shadow_intersection = make_shadow_intersection_component(
      scene, local_shadow_hits ? nullptr : shadow_batch_storage);
  if (!shadow_intersection) {
    std::cerr << "split shadow traversal has no local intersection component on "
              << backend << '\n';
    return EXIT_FAILURE;
  }
  if (!local_shadow_hits) {
    const auto summary_function =
        shadow_intersection->summary_callable().function();
    const auto summary_has_batch_local = std::any_of(
        summary_function.local_variables().begin(),
        summary_function.local_variables().end(),
        [](const auto &variable) noexcept {
          return variable.type() == Type::of<ShadowIntersectionBatchCall>();
        });
    if (summary_function.return_type() !=
            Type::of<ShadowIntersectionSummaryCall>() ||
        summary_has_batch_local) {
      std::cerr << "stored shadow traversal leaked the four-hit batch into "
                   "its callable ABI on "
                << backend << '\n';
      return EXIT_FAILURE;
    }
  }
  auto shadow_callable_output =
      device.create_buffer<luisa::float4>(shadow_batch_lane_count);
  Kernel1D evaluate_shadow_callable =
      [stored_intersection = shadow_intersection](
          BufferFloat4 records, UInt runtime_capacity,
          UInt runtime_block_size) noexcept {
        set_block_size(shadow_test_block_size);
        const auto ray = make_ray(make_float3(10.0f, 0.0f, 0.0f),
                                  make_float3(0.0f, 0.0f, 1.0f),
                                  0.0f, 10.0f);
        const auto batch = stored_intersection->collect(
            ray, invalid_primitive, invalid_primitive,
            invalid_primitive, invalid_primitive, luisa::make_uint2(~0u), 8u, runtime_capacity,
            runtime_block_size);
        records.write(dispatch_x(),
                      make_float4(cast<float>(batch->count),
                                  cast<float>(batch->total),
                                  cast<float>(batch->blocked),
                                  batch->hits[0u]->distance));
      };
  auto shadow_callable_shader =
      device.compile(evaluate_shadow_callable,
                     luisa::compute::ShaderOption{.enable_cache = false});
  auto shadow_coro =
      Coroutine<void(Buffer<luisa::float4>, std::uint32_t, std::uint32_t)>{
      [stored_intersection = shadow_intersection](
          BufferFloat4 records, UInt runtime_capacity,
          UInt runtime_block_size) noexcept {
        $if((dispatch_x() & 1u) == 0u) {
          $suspend("shadow-query-even");
        }
        $else {
          $suspend("shadow-query-odd");
        };
        // Both queues contain empty, partial, full, and overflow batches.
        // Distinct logical rays make a physical-lane mix-up observable after
        // compaction. The offset avoids backend-dependent exact endpoints.
        const auto skipped = ((dispatch_x() / 2u) % 4u) * 2u;
        const auto ray = make_ray(make_float3(10.0f, 0.0f, 0.0f),
                                  make_float3(0.0f, 0.0f, 1.0f),
                                  cast<float>(skipped) + 0.125f, 10.0f);
        auto batch = stored_intersection->collect(
            ray, invalid_primitive, invalid_primitive,
            invalid_primitive, invalid_primitive, luisa::make_uint2(~0u), 8u, runtime_capacity,
            runtime_block_size);
        const auto record_base =
            dispatch_x() *
            static_cast<std::uint32_t>(shadow_coro_record_count);
        records.write(record_base + 6u,
                      make_float4(cast<float>(batch->count),
                                  cast<float>(batch->total),
                                  cast<float>(batch->blocked),
                                  batch->hits[0u]->distance));
        $suspend("after-intersect-shadow");
        sort_shadow_intersection_batch(batch);
        for (auto index = std::size_t{0u};
             index < shadow_intersection_batch_capacity; ++index) {
          const auto &hit = batch->hits[static_cast<luisa::uint>(index)];
          records.write(record_base + static_cast<std::uint32_t>(index),
                        make_float4(hit->distance,
                                    cast<float>(hit->instance),
                                    cast<float>(hit->primitive),
                                    cast<float>(hit->hit_type)));
        }
        records.write(record_base + 4u,
                      make_float4(cast<float>(batch->count),
                                  cast<float>(batch->total),
                                  cast<float>(batch->blocked), 0.0f));
        records.write(record_base + 5u,
                      make_float4(cast<float>(dispatch_x()),
                                  cast<float>(batch->count),
                                  cast<float>(batch->total),
                                  cast<float>(batch->blocked)));
      }};
  luisa::compute::coro::WavefrontCoroSchedulerConfig shadow_coro_config;
  shadow_coro_config.thread_count =
      static_cast<std::uint32_t>(shadow_batch_lane_count);
  shadow_coro_config.execution_block_size = shadow_test_block_size;
  shadow_coro_config.largest_continuation_first = true;
  shadow_coro_config.incremental_continuation_counts = true;
  shadow_coro_config.shader_option.enable_cache = false;
  luisa::compute::coro::WavefrontCoroScheduler shadow_coro_scheduler{
      device, shadow_coro, shadow_coro_config};

  std::array<luisa::float4, record_count> actual{};
  std::array<std::uint32_t, ambient_occlusion_record_count>
      ambient_occlusion_actual{};
  std::vector<luisa::float4> shadow_batch_actual(shadow_batch_output_count);
  std::vector<luisa::float4> shadow_storage_identity_actual(
      shadow_batch_lane_count);
  std::vector<luisa::float4> shadow_callable_actual(shadow_batch_lane_count);
  std::vector<luisa::float4> shadow_coro_actual(shadow_coro_output_count);
  stream << scene->geometry_buffer.copy_from(luisa::span{geometries})
         << scene->instance_buffer.copy_from(luisa::span{instances})
         << scene->geometry_material_buffer.copy_from(
                luisa::span{geometry_materials})
         << scene->override_material_buffer.copy_from(
                luisa::span{override_materials})
         << scene->traversal_instance_buffer.copy_from(
                luisa::span{traversal_tables.instances})
         << scene->traversal_material_flags_buffer.copy_from(
                luisa::span{traversal_tables.material_flags})
         << vertex_buffer.copy_from(luisa::span{vertices})
         << triangle_buffer.copy_from(luisa::span{triangles})
         << bottle_vertex_buffer.copy_from(luisa::span{bottle_vertices})
         << bottle_world_vertex_buffer.copy_from(
                luisa::span{bottle_world_vertices})
         << bottle_triangle_buffer.copy_from(luisa::span{triangles})
         << overlap_vertex_buffer.copy_from(luisa::span{overlap_vertices})
         << overlap_triangle_buffer.copy_from(luisa::span{triangles})
         << bounds_buffer.copy_from(luisa::span{curve_bounds})
         << segment_buffer.copy_from(luisa::span{curve_segments})
         << key_buffer.copy_from(luisa::span{curve_keys})
         << curve_material_buffer.copy_from(luisa::span{curve_material_slots})
         << curve_intercept_buffer.copy_from(luisa::span{curve_intercepts})
         << curve_length_buffer.copy_from(luisa::span{curve_lengths})
         << curve_random_buffer.copy_from(luisa::span{curve_randoms})
         << scene->heap.update() << mesh.build() << bottle_mesh.build()
         << overlap_mesh.build() << curves.build() << scene->accel.build()
         << scene->subsurface_accel->build()
         << scene->ambient_occlusion_local_accel->build()
         << shader(output).dispatch(record_count)
         << ambient_occlusion_shader(ambient_occlusion_output)
                .dispatch(static_cast<std::uint32_t>(
                    ambient_occlusion_record_count))
         << shadow_batch_shader(
                shadow_batch_output,
                static_cast<std::uint32_t>(shadow_batch_lane_count),
                shadow_test_block_size)
                .dispatch(static_cast<std::uint32_t>(shadow_batch_lane_count))
         << shadow_storage_identity_writer(
                static_cast<std::uint32_t>(shadow_batch_lane_count),
                shadow_test_block_size)
                .dispatch(static_cast<std::uint32_t>(shadow_batch_lane_count))
         << shadow_storage_identity_reader(
                shadow_storage_identity_output,
                static_cast<std::uint32_t>(shadow_batch_lane_count),
                shadow_test_block_size)
                .dispatch(static_cast<std::uint32_t>(shadow_batch_lane_count))
         << shadow_callable_shader(
                shadow_callable_output,
                static_cast<std::uint32_t>(shadow_batch_lane_count),
                shadow_test_block_size)
                .dispatch(static_cast<std::uint32_t>(shadow_batch_lane_count));
  stream << shadow_coro_scheduler(
      shadow_coro_output,
      static_cast<std::uint32_t>(shadow_batch_lane_count),
      shadow_test_block_size)
      .dispatch(static_cast<std::uint32_t>(shadow_batch_lane_count));
  stream << output.copy_to(luisa::span{actual})
         << ambient_occlusion_output.copy_to(
                luisa::span{ambient_occlusion_actual})
         << shadow_batch_output.copy_to(luisa::span{shadow_batch_actual})
         << shadow_storage_identity_output.copy_to(
                luisa::span{shadow_storage_identity_actual})
         << shadow_callable_output.copy_to(
                luisa::span{shadow_callable_actual})
         << shadow_coro_output.copy_to(luisa::span{shadow_coro_actual})
         << synchronize();

  constexpr std::array expected{
      luisa::float4{2.0f, 1.0f, 0.0f, 1.0f},
      luisa::float4{4.0f, 0.0f, 0.0f, 0.0f},
      luisa::float4{2.0f, 1.0f, 0.0f, 1.0f},
      luisa::float4{4.0f, 0.0f, 0.0f, 0.0f},
      luisa::float4{2.0f, 1.0f, 0.0f, 1.0f},
      luisa::float4{2.0f, 1.0f, 0.0f, 1.0f},
      luisa::float4{77.0f, 22.0f, 200.0f, 9.0f},
      luisa::float4{0.5f, 0.0f, 0.4f, 3.5f},
      luisa::float4{0.8f, 0.25f, -1.0f, -1.0f},
      luisa::float4{0.0f, 0.0f, 2.0f, 2.25f},
      luisa::float4{4.0f, 1936.0f, 100.0f, 3.0f},
      luisa::float4{4.0f, 489.0f, 100.0f, 2.0f},
      luisa::float4{0.0f, 1936.0f, 100.0f, 3.0f},
      luisa::float4{0.0f, 489.0f, 100.0f, 2.0f},
      luisa::float4{4.0f, 1936.0f, 100.0f, 3.0f},
      luisa::float4{4.0f, 489.0f, 100.0f, 2.0f},
      luisa::float4{1.6995198f, 2131.0f, 20474114.0f, 4.0f},
      luisa::float4{1.69952f, 2372.0f, 3396299.0f, 5.0f},
      luisa::float4{1.69952f, 2372.0f, 3396299.0f, 5.0f},
      luisa::float4{1.6995198f, 2131.0f, 20474114.0f, 4.0f},
      luisa::float4{5066.0f, 700000.0f, 0.0f, 4.4699316f},
      luisa::float4{3.0f, 0.0f, 0.0f, 4.0f},
      luisa::float4{0.0f, 1.0f, 0.0f, 4.0f}};
  auto failed = false;
  constexpr std::array<std::uint32_t, ambient_occlusion_record_count>
      ambient_occlusion_expected{1u, 0u, 1u, 0u, 1u, 0u};
  if (ambient_occlusion_actual != ambient_occlusion_expected) {
    std::cerr << "ambient-occlusion traversal semantics failed on " << backend
              << ": got";
    for (const auto value : ambient_occlusion_actual) {
      std::cerr << ' ' << value;
    }
    std::cerr << "\n";
    failed = true;
  }
  for (auto index = std::size_t{0u}; index < expected.size(); ++index) {
    if (!valid_backend_native_record(index, actual[index], expected[index])) {
      std::cerr << "scene traversal failed on " << backend << " at record "
                << index << ": got {" << actual[index].x << ", "
                << actual[index].y << ", " << actual[index].z << ", "
                << actual[index].w << "}, expected {" << expected[index].x
                << ", " << expected[index].y << ", " << expected[index].z
                << ", " << expected[index].w << "}\n";
      failed = true;
    }
  }
  const auto surface_hit = static_cast<float>(
      static_cast<std::uint32_t>(luisa::compute::HitType::Surface));
  const std::array shadow_batch_expected{
      luisa::float4{1.0f, 13.0f, 0.0f, surface_hit},
      luisa::float4{2.0f, 12.0f, 0.0f, surface_hit},
      luisa::float4{3.0f, 11.0f, 0.0f, surface_hit},
      luisa::float4{4.0f, 10.0f, 0.0f, surface_hit},
      luisa::float4{4.0f, 6.0f, 0.0f, 0.0f},
      luisa::float4{5.0f, 6.0f, 2.0f, 2.0f},
      luisa::float4{2.0f, 12.0f, 4.0f, 5.0f},
      luisa::float4{1.0f, 6.0f, 4.0f, 0.0f}};
  for (auto lane = std::size_t{0u}; lane < shadow_batch_lane_count; ++lane) {
    const auto record_base = lane * shadow_batch_record_count;
    for (auto index = std::size_t{0u}; index < shadow_batch_expected.size();
         ++index) {
      if (!equal_record(shadow_batch_actual[record_base + index],
                        shadow_batch_expected[index])) {
        const auto value = shadow_batch_actual[record_base + index];
        const auto wanted = shadow_batch_expected[index];
        std::cerr << "shadow batch failed on " << backend << " at lane "
                  << lane << ", record " << index << ": got {" << value.x
                  << ", " << value.y << ", " << value.z << ", " << value.w
                  << "}, expected {" << wanted.x << ", " << wanted.y << ", "
                  << wanted.z << ", " << wanted.w << "}\n";
        failed = true;
      }
    }
    if (!is_near(shadow_batch_actual[record_base + 8u].x, 1.0f)) {
      std::cerr << "opaque shadow candidate did not terminate collection on "
                << backend << " at lane " << lane << '\n';
      failed = true;
    }
  }
  for (auto lane = std::size_t{0u}; lane < shadow_batch_lane_count; ++lane) {
    const auto logical = static_cast<float>(lane);
    const auto identity = shadow_storage_identity_actual[lane];
    const auto expected_identity =
        make_float4(logical, logical * 3.0f + 1.0f,
                    logical + 0.25f, logical + 0.5f);
    if (!equal_record(identity, expected_identity)) {
      std::cerr << "shadow storage ownership failed on " << backend
                << " at lane " << lane << ": got {" << identity.x << ", "
                << identity.y << ", " << identity.z << ", " << identity.w
                << "}, expected {" << expected_identity.x << ", "
                << expected_identity.y << ", " << expected_identity.z << ", "
                << expected_identity.w << "}\n";
      failed = true;
    }
  }
  for (auto lane = std::size_t{0u}; lane < shadow_batch_lane_count; ++lane) {
    const auto value = shadow_callable_actual[lane];
    if (!is_near(value.x, 4.0f) || !is_near(value.y, 6.0f) ||
        !is_near(value.z, 0.0f) || !(value.w >= 1.0f && value.w <= 6.0f)) {
      std::cerr << "shadow callable failed on " << backend << " at lane "
                << lane << ": got {" << value.x << ", " << value.y << ", "
                << value.z << ", " << value.w << "}\n";
      failed = true;
    }
  }
  for (auto lane = std::size_t{0u}; lane < shadow_batch_lane_count; ++lane) {
    const auto record_base = lane * shadow_coro_record_count;
    const auto skipped = ((lane / 2u) % 4u) * 2u;
    const auto total = 6u - skipped;
    const auto count = std::min(total, shadow_intersection_batch_capacity);
    std::array<luisa::float4, 5u> expected_coro;
    for (auto index = std::size_t{0u}; index < 4u; ++index) {
      const auto distance = static_cast<float>(skipped + index + 1u);
      expected_coro[index] = index < count
          ? make_float4(distance, 14.0f - distance, 0.0f, surface_hit)
          : make_float4(10.0f, static_cast<float>(invalid_primitive),
                        static_cast<float>(invalid_primitive),
                        static_cast<float>(HitType::Miss));
    }
    expected_coro[4u] = make_float4(
        static_cast<float>(count), static_cast<float>(total), 0.0f, 0.0f);
    for (auto index = std::size_t{0u}; index < 5u; ++index) {
      if (!equal_record(shadow_coro_actual[record_base + index],
                        expected_coro[index])) {
        const auto value = shadow_coro_actual[record_base + index];
        const auto wanted = expected_coro[index];
        std::cerr << "shadow coroutine failed on " << backend << " at lane "
                  << lane << ", record " << index << ": got {" << value.x
                  << ", " << value.y << ", " << value.z << ", " << value.w
                  << "}, expected {" << wanted.x << ", " << wanted.y << ", "
                  << wanted.z << ", " << wanted.w << "}\n";
        failed = true;
      }
    }
    const auto identity = shadow_coro_actual[record_base + 5u];
    const auto expected_identity =
        make_float4(static_cast<float>(lane), static_cast<float>(count),
                    static_cast<float>(total), 0.0f);
    if (!equal_record(identity, expected_identity)) {
      std::cerr << "shadow coroutine identity failed on " << backend
                << " at lane " << lane << ": got {" << identity.x << ", "
                << identity.y << ", " << identity.z << ", " << identity.w
                << "}\n";
      failed = true;
    }
    const auto before_suspend = shadow_coro_actual[record_base + 6u];
    const auto valid_first = count == 0u
        ? is_near(before_suspend.w, 10.0f)
        : (before_suspend.w >= static_cast<float>(skipped + 1u) &&
           before_suspend.w <= 6.0f);
    if (!is_near(before_suspend.x, static_cast<float>(count)) ||
        !is_near(before_suspend.y, static_cast<float>(total)) ||
        !is_near(before_suspend.z, 0.0f) ||
        !valid_first) {
      std::cerr << "shadow coroutine pre-suspend result failed on " << backend
                << " at lane " << lane << ": got {" << before_suspend.x
                << ", " << before_suspend.y << ", " << before_suspend.z
                << ", " << before_suspend.w << "}\n";
      failed = true;
    }
  }
  failed |= ![&]() -> bool {
    // Verify trace_bevel_local preserves same-object multi-hit reservoir
    // sampling (> 4 hits without excluding primitive 0), suppresses exact
    // duplicate distances, isolates coincident instances, and works both with
    // and without traversal_object_instance_buffer.
    constexpr std::array bevel_vertices{
        luisa::float3{-2.0f, -2.0f, 1.0f}, luisa::float3{2.0f, -2.0f, 1.0f},
        luisa::float3{0.0f, 2.0f, 1.0f},   luisa::float3{-2.0f, -2.0f, 2.0f},
        luisa::float3{2.0f, -2.0f, 2.0f},  luisa::float3{0.0f, 2.0f, 2.0f},
        luisa::float3{-2.0f, -2.0f, 3.0f}, luisa::float3{2.0f, -2.0f, 3.0f},
        luisa::float3{0.0f, 2.0f, 3.0f},   luisa::float3{-2.0f, -2.0f, 4.0f},
        luisa::float3{2.0f, -2.0f, 4.0f},  luisa::float3{0.0f, 2.0f, 4.0f},
        luisa::float3{-2.0f, -2.0f, 5.0f}, luisa::float3{2.0f, -2.0f, 5.0f},
        luisa::float3{0.0f, 2.0f, 5.0f},   luisa::float3{-2.0f, -2.0f, 6.0f},
        luisa::float3{2.0f, -2.0f, 6.0f},  luisa::float3{0.0f, 2.0f, 6.0f},
        luisa::float3{-2.0f, -2.0f, 1.0f}, luisa::float3{2.0f, -2.0f, 1.0f},
        luisa::float3{0.0f, 2.0f, 1.0f}};
    constexpr std::array bevel_triangles{
        Triangle{0u, 1u, 2u},    Triangle{3u, 4u, 5u},
        Triangle{6u, 7u, 8u},    Triangle{9u, 10u, 11u},
        Triangle{12u, 13u, 14u}, Triangle{15u, 16u, 17u},
        Triangle{18u, 19u, 20u}};
    constexpr std::array bevel_materials{
        MaterialBindingGpu{.surface_tag = 0u,
                           .parameter_block = 0u,
                           .cycles_shader_index = 0u,
                           .material_identity = 0u,
                           .flags = 0u,
                           .volume_sampling = 0u}};
    constexpr std::array bevel_geometries{
        GeometryGpu{.bindless_base = 0u,
                    .material_offset = 0u,
                    .material_count = 1u,
                    .cycles_primitive_offset = 100u,
                    .primitive_kind = geometry_kind_triangle},
        GeometryGpu{.bindless_base = 0u,
                    .material_offset = 0u,
                    .material_count = 1u,
                    .cycles_primitive_offset = 200u,
                    .primitive_kind = geometry_kind_triangle}};
    const auto id = luisa::make_float4x4(1.0f);
    const std::array bevel_instances{
        InstanceGpu{.geometry_index = 0u,
                    .cycles_object_index = 10u,
                    .cycles_primitive_offset = 100u,
                    .cycles_world_to_object = id},
        InstanceGpu{.geometry_index = 1u,
                    .cycles_object_index = 20u,
                    .cycles_primitive_offset = 200u,
                    .cycles_world_to_object = id}};
    const auto tables = build_scene_traversal_tables(
        {.geometries = bevel_geometries,
         .instances = bevel_instances,
         .geometry_materials = bevel_materials,
         .override_materials = {}});
    if (!tables.ok()) {
      std::cerr << "bevel traversal table build failed on " << backend << '\n';
      return false;
    }

    auto b_scene = std::make_shared<LuisaSceneData>(device);
    b_scene->geometry_buffer =
        device.create_buffer<GeometryGpu>(bevel_geometries.size());
    b_scene->instance_buffer =
        device.create_buffer<InstanceGpu>(bevel_instances.size());
    b_scene->geometry_material_buffer =
        device.create_buffer<MaterialBindingGpu>(bevel_materials.size());
    b_scene->traversal_instance_buffer =
        device.create_buffer<SceneTraversalInstanceGpu>(
            tables.instances.size());
    b_scene->traversal_material_flags_buffer =
        device.create_buffer<luisa::uint>(tables.material_flags.size());
    b_scene->traversal_object_instance_count =
        static_cast<std::uint32_t>(tables.object_to_instance.size());
    b_scene->traversal_object_instance_buffer.emplace(
        device.create_buffer<luisa::uint2>(tables.object_to_instance.size()));
    auto b_verts =
        device.create_buffer<luisa::float3>(bevel_vertices.size());
    auto b_tris = device.create_buffer<Triangle>(bevel_triangles.size());
    auto b_mesh = device.create_mesh(b_verts, b_tris);
    b_scene->ambient_occlusion_local_accel.emplace(device.create_accel());
    b_scene->ambient_occlusion_local_accel->emplace_back(
        b_mesh, id, 0xffu, false, 0u);
    b_scene->ambient_occlusion_local_accel->emplace_back(
        b_mesh, id, 0xffu, false, 1u);

    stream << b_scene->geometry_buffer.copy_from(luisa::span{bevel_geometries})
           << b_scene->instance_buffer.copy_from(luisa::span{bevel_instances})
           << b_scene->geometry_material_buffer.copy_from(
                  luisa::span{bevel_materials})
           << b_scene->traversal_instance_buffer.copy_from(
                  luisa::span{tables.instances})
           << b_scene->traversal_material_flags_buffer.copy_from(
                  luisa::span{tables.material_flags})
           << b_scene->traversal_object_instance_buffer->copy_from(
                  luisa::span{tables.object_to_instance})
           << b_verts.copy_from(luisa::span{bevel_vertices})
           << b_tris.copy_from(luisa::span{bevel_triangles})
           << b_mesh.build()
           << b_scene->ambient_occlusion_local_accel->build();

    auto b_scene_no_table = std::make_shared<LuisaSceneData>(device);
    b_scene_no_table->geometry_buffer =
        device.create_buffer<GeometryGpu>(bevel_geometries.size());
    b_scene_no_table->instance_buffer =
        device.create_buffer<InstanceGpu>(bevel_instances.size());
    b_scene_no_table->geometry_material_buffer =
        device.create_buffer<MaterialBindingGpu>(bevel_materials.size());
    b_scene_no_table->traversal_instance_buffer =
        device.create_buffer<SceneTraversalInstanceGpu>(
            tables.instances.size());
    b_scene_no_table->traversal_material_flags_buffer =
        device.create_buffer<luisa::uint>(tables.material_flags.size());
    b_scene_no_table->ambient_occlusion_local_accel.emplace(
        device.create_accel());
    b_scene_no_table->ambient_occlusion_local_accel->emplace_back(
        b_mesh, id, 0xffu, false, 0u);
    b_scene_no_table->ambient_occlusion_local_accel->emplace_back(
        b_mesh, id, 0xffu, false, 1u);
    stream
        << b_scene_no_table->geometry_buffer.copy_from(
               luisa::span{bevel_geometries})
        << b_scene_no_table->instance_buffer.copy_from(
               luisa::span{bevel_instances})
        << b_scene_no_table->geometry_material_buffer.copy_from(
               luisa::span{bevel_materials})
        << b_scene_no_table->traversal_instance_buffer.copy_from(
               luisa::span{tables.instances})
        << b_scene_no_table->traversal_material_flags_buffer.copy_from(
               luisa::span{tables.material_flags})
        << b_scene_no_table->ambient_occlusion_local_accel->build();

    auto out_buf = device.create_buffer<luisa::uint>(4u * 6u);
    auto out_no_table = device.create_buffer<luisa::uint>(6u);
    const auto bevel_trav = make_scene_traversal_component(
        {.primitives = {.triangles = true}});
    Kernel1D eval_bevel_fast =
        [b_scene, bevel_trav](BufferUInt out) noexcept {
          const auto idx = dispatch_x();
          const auto obj = select(
              select(select(10u, 20u, idx == 1u), 999u, idx == 2u), 10u,
              idx == 3u);
          UInt lcg = 0x12345678u + idx;
          const auto origin_z = select(1.5f, 0.5f, idx == 3u);
          const auto tmax = select(6.0f, 1.0f, idx == 3u);
          const auto ray =
              make_ray(make_float3(0.0f, 0.0f, origin_z),
                       make_float3(0.0f, 0.0f, 1.0f), 0.0f, tmax);
          const auto r = bevel_trav->trace_bevel_local(b_scene, ray, obj, lcg);
          const auto base = idx * 6u;
          out.write(base + 0u, r.num_hits);
          out.write(base + 1u, r.prim[0u]);
          out.write(base + 2u, r.prim[1u]);
          out.write(base + 3u, r.prim[2u]);
          out.write(base + 4u, r.prim[3u]);
          out.write(base + 5u, lcg);
        };
    Kernel1D eval_bevel_slow =
        [b_scene_no_table, bevel_trav](BufferUInt out) noexcept {
          UInt lcg = 0x12345678u;
          const auto ray = make_ray(make_float3(0.0f, 0.0f, 1.5f),
                                    make_float3(0.0f, 0.0f, 1.0f), 0.0f, 6.0f);
          const auto r =
              bevel_trav->trace_bevel_local(b_scene_no_table, ray, 10u, lcg);
          out.write(0u, r.num_hits);
          out.write(1u, r.prim[0u]);
          out.write(2u, r.prim[1u]);
          out.write(3u, r.prim[2u]);
          out.write(4u, r.prim[3u]);
          out.write(5u, lcg);
        };
    auto fast_shader = device.compile(
        eval_bevel_fast, luisa::compute::ShaderOption{.enable_cache = false});
    auto slow_shader = device.compile(
        eval_bevel_slow, luisa::compute::ShaderOption{.enable_cache = false});
    std::array<std::uint32_t, 4u * 6u> fast_res{};
    std::array<std::uint32_t, 6u> slow_res{};
    stream << fast_shader(out_buf).dispatch(4u)
           << slow_shader(out_no_table).dispatch(1u)
           << out_buf.copy_to(luisa::span{fast_res})
           << out_no_table.copy_to(luisa::span{slow_res}) << synchronize();

    const auto check_reservoir = [&](std::span<const std::uint32_t> row,
                                     std::uint32_t expected_hits,
                                     std::uint32_t min_prim,
                                     std::uint32_t max_prim,
                                     std::string_view tag) -> bool {
      if (row[0u] != expected_hits) {
        std::cerr << "bevel local " << tag << " num_hits=" << row[0u]
                  << ", expected " << expected_hits << " on " << backend << '\n';
        return false;
      }
      if (expected_hits >= 4u) {
        for (std::size_t i = 1u; i <= 4u; ++i) {
          if (row[i] < min_prim || row[i] > max_prim) {
            std::cerr << "bevel local " << tag << " prim[" << (i - 1u)
                      << "]=" << row[i] << " out of [" << min_prim << ", "
                      << max_prim << "] on " << backend << '\n';
            return false;
          }
          for (std::size_t j = i + 1u; j <= 4u; ++j) {
            if (row[i] == row[j]) {
              std::cerr << "bevel local " << tag << " duplicate reservoir prim="
                        << row[i] << " on " << backend << '\n';
              return false;
            }
          }
        }
      }
      return true;
    };
    const auto dup_row = std::span{fast_res}.subspan(18u, 6u);
    const bool dup_ok =
        dup_row[0u] == 1u && (dup_row[1u] == 100u || dup_row[1u] == 106u);
    if (!dup_ok) {
      std::cerr << "bevel local fast-dup num_hits=" << dup_row[0u]
                << " prim0=" << dup_row[1u] << " on " << backend << '\n';
    }
    return check_reservoir(std::span{fast_res}.subspan(0u, 6u), 5u, 101u, 105u,
                           "fast-obj10") &&
           check_reservoir(std::span{fast_res}.subspan(6u, 6u), 5u, 201u, 205u,
                           "fast-obj20") &&
           check_reservoir(std::span{fast_res}.subspan(12u, 6u), 0u, 0u, 0u,
                           "fast-miss") &&
           dup_ok &&
           check_reservoir(slow_res, 5u, 101u, 105u, "metadata-obj10");
  }();
  return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
