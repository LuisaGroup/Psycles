#include "path_tracer_curve_scene.h"
#include <psycles/luisa/device_execution.h>

#include "../render/world/geometry/curve_intersection.h"
#include "../render/world/geometry/curve_bezier_controls.h"
#include "../render/world/geometry/curve_blas_stats.h"
#include "../render/world/geometry/curve_bspline_bounds.h"
#include "path_tracer_scene_geometry.h"

#include <luisa/core/logging.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>

namespace psycles::luisa_backend::detail {
namespace {

enum class CurveBounds { control, bezier, guarded };
[[nodiscard]] CurveBounds curve_bounds_mode() noexcept {
  const auto *mode = std::getenv("PSYCLES_CURVE_BOUNDS");
  if (mode && std::strcmp(mode, "control") == 0) return CurveBounds::control;
  if (mode && std::strcmp(mode, "bezier") == 0) return CurveBounds::bezier;
  return CurveBounds::guarded;
}

[[nodiscard]] double surface_area(const luisa::compute::AABB &box) noexcept {
  const auto extent = [&](std::size_t axis) {
    return static_cast<double>(box.packed_max[axis]) - box.packed_min[axis];
  };
  const auto x = extent(0), y = extent(1), z = extent(2);
  return 2.0 * (x * y + y * z + z * x);
}

struct ScalarBounds {
  float lower{};
  float upper{};
};

[[nodiscard]] ScalarBounds
catmull_rom_bounds(const std::array<float, 4u> &control) noexcept {
  const auto p0 = control[0u];
  const auto p1 = control[1u];
  const auto p2 = control[2u];
  const auto p3 = control[3u];
  const auto cubic = 0.5f * (-p0 + 3.0f * p1 - 3.0f * p2 + p3);
  const auto quadratic =
      0.5f * (2.0f * p0 - 5.0f * p1 + 4.0f * p2 - p3);
  const auto linear = 0.5f * (-p0 + p2);
  const auto evaluate = [&](float u) noexcept {
    return ((cubic * u + quadratic) * u + linear) * u + p1;
  };

  ScalarBounds bounds{.lower = std::min(p1, p2), .upper = std::max(p1, p2)};
  const auto include = [&](float u) noexcept {
    if (u >= 0.0f && u <= 1.0f) {
      const auto value = evaluate(u);
      bounds.lower = std::min(bounds.lower, value);
      bounds.upper = std::max(bounds.upper, value);
    }
  };
  if (cubic != 0.0f) {
    const auto discriminant =
        quadratic * quadratic - 3.0f * cubic * linear;
    if (discriminant >= 0.0f) {
      const auto root = std::sqrt(discriminant);
      include((-quadratic - root) / (3.0f * cubic));
      include((-quadratic + root) / (3.0f * cubic));
    }
  }
  return bounds;
}

[[nodiscard]] luisa::compute::AABB
segment_bounds(const contract::CurveGeometryDesc &geometry,
               const CurveSegmentGpu &segment, CurveBounds mode) noexcept {
  auto p0 = geometry.keys[curve_segment_key_before(segment)];
  const auto &p1 = geometry.keys[segment.key_begin];
  const auto &p2 = geometry.keys[curve_segment_key_end(segment)];
  auto p3 = geometry.keys[curve_segment_key_after(segment)];
  if (geometry.basis == contract::CurveBasis::bezier_spans) {
    p0 = cardinal_exterior(p0, p1, p2);
    p3 = cardinal_exterior(p3, p2, p1);
  }
  if (geometry.linear_radii) {
    p0.w = 2.f * p1.w - p2.w;
    p3.w = 2.f * p2.w - p1.w;
  }
  if (contract::curve_basis_is_bspline(geometry.basis)) {
    if (mode != CurveBounds::control) {
      return bspline_bezier_bounds(p0, p1, p2, p3, mode == CurveBounds::guarded);
    }
    // Cubic B-spline basis functions are non-negative and sum to 1, so both
    // position and radius stay within the 4-CV convex hull.
    const float extent = std::max(
        std::max(p0.w, p1.w), std::max(p2.w, p3.w));
    return {.packed_min =
                {std::min(std::min(p0.x, p1.x), std::min(p2.x, p3.x)) - extent,
                 std::min(std::min(p0.y, p1.y), std::min(p2.y, p3.y)) - extent,
                 std::min(std::min(p0.z, p1.z), std::min(p2.z, p3.z)) - extent},
            .packed_max =
                {std::max(std::max(p0.x, p1.x), std::max(p2.x, p3.x)) + extent,
                 std::max(std::max(p0.y, p1.y), std::max(p2.y, p3.y)) + extent,
                 std::max(std::max(p0.z, p1.z), std::max(p2.z, p3.z)) + extent}};
  }
  if (geometry.shape == contract::CurveShape::thick_linear ||
      geometry.basis == contract::CurveBasis::linear) {
    // A swept sphere with linear radius fits in the endpoint sphere bounds.
    return curve_bezier_bounds(p1, p1, p2, p2, [](double, double a, double b, double) {
      return std::array{a, a, b, b};
    }, false);
  }
  if (geometry.shape == contract::CurveShape::thick || !geometry.orientation_normals.empty() ||
      geometry.basis == contract::CurveBasis::bezier_spans) {
    // Include interior radius extrema and quadratic centerline extrema too.
    return curve_bezier_bounds(p0, p1, p2, p3, [](double a, double b, double c, double d) {
      return std::array{b, b + (c - a) / 6., c - (d - b) / 6., c};
    }, false);
  }
  const auto x = catmull_rom_bounds({p0.x, p1.x, p2.x, p3.x});
  const auto y = catmull_rom_bounds({p0.y, p1.y, p2.y, p3.y});
  const auto z = catmull_rom_bounds({p0.z, p1.z, p2.z, p3.z});
  // Cycles Hair::Curve::bounds_grow expands a segment by the maximum radius
  // of its two active endpoints. It does not spline the radius controls.
  const auto extent = std::max(p1.w, p2.w);
  return {.packed_min = {x.lower - extent, y.lower - extent,
                         z.lower - extent},
          .packed_max = {x.upper + extent, y.upper + extent,
                         z.upper + extent}};
}

template<typename F>
void for_each_curve_segment(const contract::CurveGeometryDesc &geometry,
                            std::uint32_t cycles_curve_offset,
                            std::uint32_t cycles_segment_offset,
                            F &&callback) {
  static_cast<void>(cycles_curve_offset);
  static_cast<void>(cycles_segment_offset);
  const bool exterior_controls = contract::curve_uses_four_controls(geometry.basis);
  for (auto curve = std::size_t{};
       curve < geometry.curve_first_key.size(); ++curve) {
    const auto first =
        static_cast<std::size_t>(geometry.curve_first_key[curve]);
    const auto end =
        curve + 1u < geometry.curve_first_key.size()
            ? static_cast<std::size_t>(geometry.curve_first_key[curve + 1u])
            : geometry.keys.size();
    if (exterior_controls) {
      const auto step = contract::curve_uses_independent_spans(geometry.basis) ? 4u : 1u;
      for (auto key = first; key + 3u < end; key += step) {
        const CurveSegmentGpu segment{
            .key_begin = static_cast<std::uint32_t>(key + 1u),
            .curve_index_and_flags = static_cast<std::uint32_t>(curve)};
        callback(segment);
      }
    } else {
      for (auto key = first; key + 1u < end; ++key) {
        const std::uint32_t flags =
            ((key == first) ? curve_segment_clamp_before_flag : 0u) |
            ((key + 2u >= end) ? curve_segment_clamp_after_flag : 0u);
        const CurveSegmentGpu segment{
            .key_begin = static_cast<std::uint32_t>(key),
            .curve_index_and_flags =
                static_cast<std::uint32_t>(curve) | flags};
        callback(segment);
      }
    }
  }
}

} // namespace

CurveGeometryBounds
build_curve_geometry_bounds(const contract::CurveGeometryDesc &geometry) {
  CurveGeometryBounds result;
  // Object bounds decide Cycles volume membership. The tighter procedural
  // boxes are a BLAS-only choice and must not affect those shader flags.
  for_each_curve_segment(
      geometry, 0u, 0u, [&](const CurveSegmentGpu &segment) noexcept {
        const auto bounds = segment_bounds(geometry, segment, CurveBounds::control);
        const auto minimum = Vec3f{bounds.packed_min[0u],
                                   bounds.packed_min[1u],
                                   bounds.packed_min[2u]};
        const auto maximum = Vec3f{bounds.packed_max[0u],
                                   bounds.packed_max[1u],
                                   bounds.packed_max[2u]};
        if (!result.valid) {
          result.valid = true;
          result.minimum = minimum;
          result.maximum = maximum;
          return;
        }
        result.minimum.x = std::min(result.minimum.x, minimum.x);
        result.minimum.y = std::min(result.minimum.y, minimum.y);
        result.minimum.z = std::min(result.minimum.z, minimum.z);
        result.maximum.x = std::max(result.maximum.x, maximum.x);
        result.maximum.y = std::max(result.maximum.y, maximum.y);
        result.maximum.z = std::max(result.maximum.z, maximum.z);
      });
  return result;
}

CurveGeometryUpload
build_curve_geometry_upload(const contract::CurveGeometryDesc &geometry,
                            std::uint32_t cycles_curve_offset,
                            std::uint32_t cycles_segment_offset) {
  CurveGeometryUpload upload;
  upload.orientation.reserve(geometry.orientation_normals.size());
  for (const auto n : geometry.orientation_normals) {
    upload.orientation.emplace_back(luisa::make_float4(n.x, n.y, n.z, 0.f));
  }
  upload.keys.reserve(geometry.keys.size());
  for (const auto key : geometry.keys) {
    upload.keys.emplace_back(luisa::make_float4(key.x, key.y, key.z, key.w));
  }
  if (geometry.basis == contract::CurveBasis::bezier_spans) {
    bezier_to_cardinal(upload.keys);
    if (!geometry.linear_normals) { bezier_to_cardinal(upload.orientation); }
  }
  upload.material_slots.reserve(geometry.curve_first_key.size());
  upload.default_uv_layer = geometry.default_uv_layer;
  for (const auto &[name, source] : geometry.uv_layers) {
    auto &destination = upload.uv_layers[name];
    destination.reserve(source.size());
    for (const auto value : source) {
      destination.emplace_back(luisa::make_float2(value.x, value.y));
    }
  }
  for (const auto &[name, source] : geometry.color_attributes) {
    auto &destination = upload.color_attributes[name];
    destination.reserve(source.size());
    for (const auto value : source) {
      destination.emplace_back(
          luisa::make_float4(value.x, value.y, value.z, value.w));
    }
  }
  upload.length.reserve(geometry.curve_first_key.size());
  upload.random.reserve(geometry.curve_first_key.size());
  upload.intercept.reserve(geometry.keys.size());
  for (std::size_t key = 0u; key < geometry.keys.size(); ++key) {
    upload.intercept.emplace_back(
        key < geometry.intercept.size() ? geometry.intercept[key] : 0.0f);
  }

  for (std::size_t curve = 0u; curve < geometry.curve_first_key.size();
       ++curve) {
    upload.material_slots.emplace_back(
        curve < geometry.curve_material_slots.size()
            ? geometry.curve_material_slots[curve]
            : 0u);
    upload.length.emplace_back(
        curve < geometry.length.size() ? geometry.length[curve] : 0.0f);
    upload.random.emplace_back(
        curve < geometry.random.size() ? geometry.random[curve] : 0.0f);
  }
  const auto mode = curve_bounds_mode();
  for_each_curve_segment(
      geometry, cycles_curve_offset, cycles_segment_offset,
      [&](const CurveSegmentGpu &segment) {
        upload.segments.emplace_back(segment);
        upload.bounds.emplace_back(segment_bounds(geometry, segment, mode));
      });
  return upload;
}

CurveSceneUploadResult CurveSceneUploadComponent::upload(
    const std::shared_ptr<LuisaSceneData> &data, const SceneSnapshot &snapshot,
    Stream &stream,
    std::map<contract::GeometryId, std::uint32_t> &geometry_indices,
    luisa::vector<GeometryGpu> &geometry_gpu,
    luisa::vector<MaterialBindingGpu> &geometry_materials,
    const SceneAttributeResidencyPlan &attribute_residency,
    std::uint32_t &next_attribute_slot) const {
  CurveSceneUploadResult result;
  CyclesPrimitiveIntervalResolver curve_intervals;
  CyclesPrimitiveIntervalResolver segment_intervals;
  data->curve_geometries.reserve(snapshot.curve_geometries.size());
  if (!snapshot.curve_geometries.empty()) {
    stream << luisa::compute::synchronize();
  }
  const auto *trace = std::getenv("PSYCLES_CURVE_PROFILE");
  const bool profile = trace && std::strcmp(trace, "1") == 0;
  using Clock = std::chrono::steady_clock;
  const auto elapsed_ms = [](Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  };
  const auto phase_begin = Clock::now();
  double prepare_ms{}, submit_ms{}, sync_ms{}, profile_ms{};
  double total_area{}, bspline_area{};
  std::uint64_t bspline_segments{}, batches{}, max_bounds_bytes{}, max_copy_bytes{};
  std::uint64_t queued_segments{}, queued_copy_bytes{};
  CurveBlasStats blas{};
  std::uint64_t max_build_bytes{}, max_scratch_bytes{};
  std::optional<luisa::compute::Stream> batch_stream;
  std::vector<std::size_t> batch_resource_indices;
  // A synchronized immutable build can discard its inputs only when
  // traversal no longer references the original procedural bounds.
  const bool release_bounds =
      execution_policy(data->device).can_release_procedural_bounds();
  auto flush_batch_stream = [&]() {
    if (batch_stream) {
      const auto sync_begin = Clock::now();
      *batch_stream << luisa::compute::synchronize();
      sync_ms += elapsed_ms(sync_begin);
      batch_stream.reset();
      if (profile) {
        const auto stats_begin = Clock::now();
        ++batches;
        max_bounds_bytes = std::max<std::uint64_t>(max_bounds_bytes, queued_segments * sizeof(luisa::compute::AABB));
        max_copy_bytes = std::max(max_copy_bytes, queued_copy_bytes);
        CurveBlasStats batch{};
        for (const auto idx : batch_resource_indices) {
          batch.observe(data->device, data->curve_geometries[idx].primitive);
        }
        blas.estimated += batch.estimated;
        blas.count += batch.count;
        blas.compacted += batch.compacted;
        blas.buffer_bytes += batch.buffer_bytes;
        blas.build_buffer_bytes += batch.build_buffer_bytes;
        max_build_bytes = std::max(max_build_bytes, batch.build_buffer_bytes);
        max_scratch_bytes = std::max(max_scratch_bytes, batch.scratch_bytes);
        profile_ms += elapsed_ms(stats_begin);
      }
    }
    if (release_bounds) {
      for (const auto idx : batch_resource_indices) {
        data->curve_geometries[idx].bounds = {};
      }
    }
    batch_resource_indices.clear();
  };
  std::uint64_t total_curve_geoms = 0ull;
  std::uint64_t total_curves = 0ull;
  std::uint64_t total_keys = 0ull;
  std::uint64_t total_segments = 0ull;
  std::uint64_t total_mat_slot_elems = 0ull;
  constexpr std::uint64_t kMaxCurveSegmentsPerBuildBatch = 4'000'000ull;
  constexpr std::uint64_t kMaxCurveQueuedCopyBytes = 256ull * 1024ull * 1024ull;

  data->curve_models = 0u;
  std::uint64_t ribbons{}, oriented{}, cubics{}, lines{};
  for (const auto &[geometry_id, geometry] : snapshot.curve_geometries) {
    const bool is_bspline = contract::curve_basis_is_bspline(geometry.basis);
    std::uint32_t shape_flags{};
    switch (geometry.shape) {
    case contract::CurveShape::ribbon:
      if (geometry.orientation_normals.empty()) {
        data->curve_models |= curve_ribbons;
        ribbons += geometry.curve_first_key.size();
      } else {
        data->curve_models |= curve_oriented_strips;
        shape_flags = curve_oriented_flag;
        if (geometry.linear_normals) { shape_flags |= curve_linear_normals_flag; }
        if (geometry.basis == contract::CurveBasis::linear) { shape_flags |= curve_linear_flag; }
        oriented += geometry.curve_first_key.size();
      }
      break;
    case contract::CurveShape::thick:
      data->curve_models |= curve_round_cubics;
      shape_flags = curve_round_flag;
      cubics += geometry.curve_first_key.size();
      break;
    case contract::CurveShape::thick_linear:
      if (contract::curve_uses_four_controls(geometry.basis)) {
        flush_batch_stream();
        result.diagnostic = "Linear curve '" + geometry.name +
                            "' requires adjacent point keys, not cubic spans.";
        return result;
      }
      data->curve_models |= curve_round_lines;
      shape_flags = curve_round_flag | curve_linear_flag;
      lines += geometry.curve_first_key.size();
      break;
    default:
      flush_batch_stream();
      result.diagnostic = "Unknown curve shape for '" + geometry.name + "'.";
      return result;
    }
    if (geometry.linear_radii) {
      data->curve_models |= curve_varying_widths;
      shape_flags |= curve_linear_radii_flag;
    }
    if (geometry.ribbon_profile != contract::CurveRibbonProfile::standard) {
      data->curve_models |= curve_profiled_ribbons;
      shape_flags |= curve_profile_flag;
      if (geometry.ribbon_profile == contract::CurveRibbonProfile::cylindrical) {
        shape_flags |= curve_cylindrical_flag;
      }
    }
    if (geometry.ray_facing_normals) {
      data->curve_models |= curve_ray_facing_normals;
      shape_flags |= curve_ray_facing_flag;
    }
    if (geometry.keys.size() > std::numeric_limits<std::uint32_t>::max() ||
        geometry.curve_first_key.size() >
            static_cast<std::size_t>(curve_segment_curve_index_mask + 1u)) {
      flush_batch_stream();
      result.diagnostic = "Curve geometry '" + geometry.name +
                          "' exceeds the packed Cycles curve index address space.";
      return result;
    }
    std::size_t segment_count = 0u;
    const bool exterior_controls = contract::curve_uses_four_controls(geometry.basis);
    for (std::size_t curve = 0u; curve < geometry.curve_first_key.size();
         ++curve) {
      const auto first =
          static_cast<std::size_t>(geometry.curve_first_key[curve]);
      const auto end =
          curve + 1u < geometry.curve_first_key.size()
              ? static_cast<std::size_t>(geometry.curve_first_key[curve + 1u])
              : geometry.keys.size();
      if (exterior_controls) {
        if (end > first + 3u) {
          segment_count += contract::curve_uses_independent_spans(geometry.basis)
              ? (end - first) / 4u : end - first - 3u;
        }
      } else {
        if (end > first + 1u) {
          segment_count += end - first - 1u;
        }
      }
    }
    const auto curve_interval = curve_intervals.resolve(
        geometry.curve_first_key.size(),
        contract::cycles_curve_offset_of(geometry));
    const auto segment_interval = segment_intervals.resolve(
        segment_count, contract::cycles_segment_offset_of(geometry));
    if (!curve_interval.offset || !segment_interval.offset) {
      flush_batch_stream();
      result.diagnostic = "Curve geometry '" + geometry.name +
                          "' has overlapping or out-of-range Cycles curve "
                          "or segment intervals.";
      return result;
    }

    const auto prepare_begin = Clock::now();
    auto upload = build_curve_geometry_upload(geometry, *curve_interval.offset,
                                              *segment_interval.offset);
    prepare_ms += elapsed_ms(prepare_begin);
    if (profile) {
      const auto stats_begin = Clock::now();
      double area{};
      for (const auto &box : upload.bounds) { area += surface_area(box); }
      total_area += area;
      if (is_bspline) {
        bspline_area += area;
        bspline_segments += upload.segments.size();
      }
      profile_ms += elapsed_ms(stats_begin);
    }
    const auto geometry_index = static_cast<std::uint32_t>(geometry_gpu.size());
    const auto bindless_base = geometry_index * geometry_bindless_stride;
    const auto material_offset =
        static_cast<std::uint32_t>(geometry_materials.size());
    for (const auto material_id : geometry.material_slots) {
      const auto material = data->material_bindings.find(material_id);
      geometry_materials.emplace_back(
          material != data->material_bindings.end()
              ? to_luisa(material->second)
              : inert_material_binding());
    }
    if (geometry.material_slots.empty()) {
      geometry_materials.emplace_back(inert_material_binding());
    }

    static_cast<void>(attribute_residency);
    static_cast<void>(next_attribute_slot);
    const bool share_cycles_svm_curve_keys = (data->cycles_svm != nullptr);
    const auto resource_index =
        static_cast<std::uint32_t>(data->curve_geometries.size());
    auto &resource = data->curve_geometries.emplace_back();
    resource.bounds =
        data->device.create_buffer<luisa::compute::AABB>(upload.bounds.size());
    resource.segments =
        data->device.create_buffer<CurveSegmentGpu>(upload.segments.size());
    if (!share_cycles_svm_curve_keys) {
      resource.keys =
          data->device.create_buffer<luisa::float4>(upload.keys.size());
    }
    if (!upload.orientation.empty()) {
      static_assert(curve_orientation_slot < geometry_bindless_stride);
      resource.orientation = data->device.create_buffer<luisa::float4>(upload.orientation.size());
      data->heap.emplace_on_update(bindless_base + curve_orientation_slot, resource.orientation);
    }
    resource.material_slots =
        data->device.create_buffer<luisa::uint>(upload.material_slots.size());
    resource.primitive = data->device.create_procedural_primitive(
        resource.bounds, static_scene_accel_option());

    data->heap.emplace_on_update(bindless_base, resource.segments);
    if (!share_cycles_svm_curve_keys) {
      data->heap.emplace_on_update(bindless_base + 1u, resource.keys);
    }
    data->heap.emplace_on_update(bindless_base + 4u, resource.material_slots);
    const bool default_uv_available =
        upload.default_uv_layer &&
        upload.uv_layers.contains(*upload.default_uv_layer);
    if (!batch_stream) {
      batch_stream.emplace(data->device.create_stream());
    }
    const auto submit_begin = Clock::now();
    *batch_stream << resource.bounds.copy_from(luisa::span{upload.bounds})
                  << resource.segments.copy_from(luisa::span{upload.segments});
    if (!share_cycles_svm_curve_keys) {
      *batch_stream << resource.keys.copy_from(luisa::span{upload.keys});
    }
    if (!upload.orientation.empty()) {
      *batch_stream << resource.orientation.copy_from(luisa::span{upload.orientation});
    }
    *batch_stream << resource.material_slots.copy_from(
                         luisa::span{upload.material_slots})
                  << resource.primitive.build();
    submit_ms += elapsed_ms(submit_begin);
    batch_resource_indices.push_back(resource_index);
    queued_segments += static_cast<std::uint64_t>(upload.segments.size());
    ++total_curve_geoms;
    total_curves += static_cast<std::uint64_t>(geometry.curve_first_key.size());
    total_keys += static_cast<std::uint64_t>(geometry.keys.size());
    total_segments += static_cast<std::uint64_t>(upload.segments.size());
    total_mat_slot_elems += static_cast<std::uint64_t>(upload.material_slots.size());
    queued_copy_bytes +=
        static_cast<std::uint64_t>(upload.orientation.size()) * sizeof(luisa::float4) +
        static_cast<std::uint64_t>(upload.bounds.size()) *
            sizeof(luisa::compute::AABB) +
        static_cast<std::uint64_t>(upload.segments.size()) *
            sizeof(CurveSegmentGpu) +
        (share_cycles_svm_curve_keys
             ? 0ull
             : static_cast<std::uint64_t>(upload.keys.size()) *
                   sizeof(luisa::float4)) +
        static_cast<std::uint64_t>(upload.material_slots.size()) *
            sizeof(luisa::uint);
    if (queued_segments >= kMaxCurveSegmentsPerBuildBatch ||
        queued_copy_bytes >= kMaxCurveQueuedCopyBytes) {
      flush_batch_stream();
      queued_segments = 0ull;
      queued_copy_bytes = 0ull;
    }

    geometry_indices.emplace(geometry_id, geometry_index);
    result.resource_indices.emplace(geometry_id, resource_index);
    result.cycles_curve_offsets.emplace(geometry_id, *curve_interval.offset);
    result.cycles_segment_offsets.emplace(geometry_id,
                                          *segment_interval.offset);
    geometry_gpu.emplace_back(GeometryGpu{
        .bindless_base = bindless_base,
        .material_offset = material_offset,
        .material_count = static_cast<std::uint32_t>(
            std::max<std::size_t>(geometry.material_slots.size(), 1u)),
        .attribute_domains = default_uv_available
                                 ? geometry_curve_default_uv
                                 : 0u,
        .cycles_primitive_offset = *curve_interval.offset,
        .cycles_segment_offset = *segment_interval.offset,
        .primitive_kind = geometry_kind_curve,
        .curve_shape = static_cast<std::uint32_t>(geometry.shape),
        .curve_subdivision_level =
            std::min(geometry.subdivisions, curve_subdivision_level_mask) |
            (is_bspline ? curve_basis_bspline_flag : 0u) | shape_flags,
        .generated_transform = luisa::make_float4x4(1.0f)});
  }
  flush_batch_stream();
  // These are the actual uploaded basis/subdivision tags. Mixed scenes
  // retain the per-instance lookup. The tag belongs to the scene image,
  // so a structural recompile also invalidates the specialization.
  data->uniform_curve_tag.reset();
  const auto *specialize = std::getenv("PSYCLES_CURVE_SPECIALIZE");
  if (total_curve_geoms && specialize && std::strcmp(specialize, "1") == 0) {
    const auto first = geometry_gpu.end() - total_curve_geoms;
    const auto tag = first->curve_subdivision_level;
    if (std::all_of(first, geometry_gpu.end(), [tag](const GeometryGpu &g) {
          return g.primitive_kind == geometry_kind_curve && g.curve_subdivision_level == tag;
        })) {
      data->uniform_curve_tag = tag;
      LUISA_INFO("Specializing curve traversal: geometries={} tag={}", total_curve_geoms, tag);
    }
  }
  if (profile && total_curve_geoms) {
    // Host submit and waits overlap other CPU/GPU work. Scratch and initial
    // BLAS sizes are per-batch prebuild estimates, separate from live storage.
    LUISA_INFO("[CURVE] bounds={} geoms={} curves={} keys={} segments={} bspline_segments={} "
               "aabb_surface_sum={:.12g} bspline_surface_sum={:.12g} batches={} "
               "upload_build_wall_ms={:.3f} prepare_cpu_ms={:.3f} submit_cpu_ms={:.3f} "
               "batch_sync_ms={:.3f} profile_cpu_ms={:.3f}",
               curve_bounds_mode() == CurveBounds::guarded ? "guarded" :
                   curve_bounds_mode() == CurveBounds::bezier ? "bezier" : "control",
               total_curve_geoms, total_curves,
               total_keys, total_segments, bspline_segments, total_area, bspline_area, batches,
               elapsed_ms(phase_begin), prepare_ms, submit_ms, sync_ms, profile_ms);
    LUISA_INFO("[CURVE] blas_measured={} compacted={} live_buffer_bytes={} prebuild_estimates={} "
               "queried_build_buffer_bytes={} max_batch_build_buffer_bytes={} "
               "max_batch_scratch_requested_bytes={} max_batch_aabb_bytes={} max_batch_copy_bytes={}",
               blas.count, blas.compacted, blas.buffer_bytes, blas.estimated, blas.build_buffer_bytes,
               max_build_bytes, max_scratch_bytes, max_bounds_bytes, max_copy_bytes);
  }
  if (const char *vram_trace = std::getenv("PSYCLES_VRAM_TRACE");
      vram_trace != nullptr && std::strcmp(vram_trace, "1") == 0) {
    LUISA_INFO("[CURVE] strands ribbon={} oriented={} thick={} thick_linear={} acceleration=procedural",
               ribbons, oriented, cubics, lines);
    constexpr double kMiB = 1024.0 * 1024.0;
    LUISA_INFO(
        "[VRAM] curve_upload_stats geoms={} curves={} keys={} segments={} "
        "seg_mib={:.1f} mat_slot_mib={:.1f}",
        total_curve_geoms, total_curves, total_keys, total_segments,
        static_cast<double>(total_segments * sizeof(CurveSegmentGpu)) / kMiB,
        static_cast<double>(total_mat_slot_elems * sizeof(luisa::uint)) / kMiB);
  }
  return result;
}

} // namespace psycles::luisa_backend::detail
