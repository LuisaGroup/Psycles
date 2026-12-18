#include "detail/indexed_quad_access.h"
#include "path_kernel_builder.h"
#include "path_kernel_surface_primitive.h"
#include "cycles_svm_internal.h"

#include <psycles/luisa/cycles_transform.h>

#include <tuple>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

class SurfaceGeometryStageImpl final : public SurfaceGeometryStage {

private:
  ScenePrimitiveStagePlan _primitive_plan;
  std::shared_ptr<const SurfacePrimitiveGeometryComponent> _geometry;

public:
  explicit SurfaceGeometryStageImpl(
      ScenePrimitiveStagePlan primitive_plan)
      : _primitive_plan{primitive_plan},
        _geometry{make_surface_primitive_geometry_component(
            primitive_plan)} {}

  SurfaceGeometryContext
  emit(PathBounceContext &bounce) const noexcept override {
    auto &sample = bounce.sample;
    auto &invocation = sample.invocation;
    const auto &config = invocation.config;
    const auto &scene = config.scene;
    auto &hit = bounce.hit;
    auto &ray = sample.ray;
    auto &ray_dP = sample.ray_dP;
    auto &ray_dD = sample.ray_dD;
    const auto shader_ray_visibility = sample.shader_ray_visibility();
    auto &ray_events = sample.ray_events;
    auto &path_depth = sample.path_depth;
    auto &diffuse_depth = sample.diffuse_depth;
    auto &glossy_depth = sample.glossy_depth;
    auto &transparent_depth = sample.transparent_depth;
    auto &transmission_depth = sample.transmission_depth;
    const auto terminate_after_transparent =
        sample.terminate_after_transparent_requested();
    auto &minimum_bsdf_pdf = sample.minimum_bsdf_pdf;
    const auto &surface_query = invocation.surface_query;
    const auto &kernel_parameters = invocation.parameters;
    const auto &safe_normalize = config.light_transport.safe_normalize;
    const auto reflective_caustics = config.reflective_caustics;
    const auto refractive_caustics = config.refractive_caustics;

    if (config.project_secondary_footprint) {
    // A delta chain still transports the camera footprint. Once scattering
    // breaks that mapping use an isotropic tangent-plane footprint at this
    // hit. Angular lobe width describes sampling directions, and can cover
    // unrelated UV islands when used as a texture filter.
    namespace path = cycles_path_state;
    const Bool scattered = (path_depth > 0u) & ((sample.path_flags & path::flag_singular) == 0u);
    sample.path_flags |= select(0u, path::flag_uncorrelated_footprint, scattered);
    $if ((sample.path_flags & path::flag_uncorrelated_footprint) != 0u) {
      const auto &p = kernel_parameters;
      const Float scale = config.camera_model == contract::CameraModelKind::standard
                              ? Float{p.camera_differential_scale}
                              : Float{1.0f};
      if (config.camera_projection == CameraProjection::orthographic) {
        ray_dP = 0.5f * (length(p.camera_dx) + length(p.camera_dy)) * scale;
      } else {
        const Float3 world_hit = ray->origin() + hit->committed_ray_t * ray->direction();
        const Float distance = length(world_hit - p.camera_transform[3u].xyz());
        const Float width = cast<float>(p.full_width);
        const Float height = cast<float>(p.full_height);
        // Use a unit projection plane. Changing the near clip or world units
        // must not change the relative size of the texture filter.
        const Float angle = config.camera_projection == CameraProjection::perspective
                                ? Float{p.camera_horizontal_tangent / width +
                                        p.camera_vertical_tangent / height}
                                : Float{pi / width + (0.5f * pi) / height};
        ray_dP = distance * angle * scale;
      }
      ray_dD = 0.0f;
    };
  }

  // Cycles camera_sample: shuttertime == -1 gives time 0.5 for the
    // currently admitted non-motion production path.
    auto primitive =
        _geometry->emit(scene, hit, ray, ray_dP, ray_dD, 0.5f,
                        kernel_parameters, safe_normalize,
                        bounce.partition_hit ? &*bounce.partition_hit
                                             : nullptr);
    auto point = std::move(primitive.point);
    point.ray_visibility = shader_ray_visibility;
    point.ray_events = ray_events;
    point.ray_depth = path_depth;
    point.diffuse_depth = diffuse_depth;
    point.glossy_depth = glossy_depth;
    point.transparent_depth = transparent_depth;
    point.transmission_depth = transmission_depth;

    Float3 shadow_shading_normal = point.shading_normal;

    UInt path_lobe_mask = surface_query.lobe_mask;
    const Bool previous_ray_was_diffuse =
        (sample.cycles_path_visibility & cycles_path_state::visibility_diffuse) != 0u;
    const auto path_reflective_caustics =
        Bool{reflective_caustics} | !previous_ray_was_diffuse;
    const auto path_refractive_caustics =
        Bool{refractive_caustics} | !previous_ray_was_diffuse;
    if (!reflective_caustics) {
      path_lobe_mask = select(
          path_lobe_mask,
          path_lobe_mask &
              ~static_cast<std::uint32_t>(contract::event_glossy),
          previous_ray_was_diffuse);
    }
    if (!refractive_caustics) {
      path_lobe_mask = select(
          path_lobe_mask,
          path_lobe_mask &
              ~static_cast<std::uint32_t>(contract::event_transmission),
          previous_ray_was_diffuse);
    }
    path_lobe_mask = select(
        path_lobe_mask,
        static_cast<std::uint32_t>(contract::event_transparent),
        terminate_after_transparent);
    Float3 subsurface_normal = point.shading_normal;
    SurfaceQuery path_surface_query{
        .lobe_mask = path_lobe_mask,
        .transport_mode = surface_query.transport_mode,
        .glossy_filter_roughness = 0.0f,
        .reflective_caustics = path_reflective_caustics,
        .refractive_caustics = path_refractive_caustics,
        .subsurface_exit = bounce.subsurface_exit,
        .subsurface_normal = subsurface_normal};
    if (config.has_filter_glossy) {
      const auto blur_pdf = kernel_parameters.filter_glossy * minimum_bsdf_pdf;
      const auto filter_glossy_enabled =
          kernel_parameters.filter_glossy < std::numeric_limits<float>::max();
      path_surface_query.glossy_filter_roughness = select(
          0.0f, sqrt(max(1.0f - blur_pdf, 0.0f)) * 0.5f,
          filter_glossy_enabled & (blur_pdf < 1.0f));
    }

    return {.bounce = bounce,
            .primitive_plan = _primitive_plan,
            .emission_sampling = std::move(primitive.emission_sampling),
            .geometric_normal = point.geometric_normal,
            .hit_position = std::move(primitive.hit_position),
            .differential_radius = primitive.differential_radius,
            .is_curve = primitive.is_curve,
            .cycles_primitive_type = primitive.cycles_primitive_type,
            .cycles_transform_applied =
                primitive.cycles_transform_applied,
            .triangle_smooth = std::move(primitive.triangle_smooth),
            .shadow_shading_normal = std::move(shadow_shading_normal),
            .surface_tag = std::move(primitive.surface_tag),
            .cycles_surface_shader =
                std::move(primitive.cycles_surface_shader),
            .cycles_object_index = std::move(primitive.cycles_object_index),
            .cycles_primitive_index =
                std::move(primitive.cycles_primitive_index),
            .cycles_shader_flags = std::move(primitive.cycles_shader_flags),
            .cycles_object_flags = std::move(primitive.cycles_object_flags),
            .volume_stack_entry = std::move(primitive.volume_stack_entry),
            .surface_has_volume = std::move(primitive.surface_has_volume),
            .point = std::move(point),
            .path_surface_query = std::move(path_surface_query),
            .shadow_terminator_geometry_offset =
                std::move(primitive.shadow_terminator_geometry_offset)};
  }
};

namespace svm_abi = compiler::cycles_svm;

[[nodiscard]] luisa::compute::Float4x4 unpack_packed_transform(
    Var<svm_abi::PackedTransform> t) noexcept {
  return cycles_svm::detail::transform_from_rows(
      make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
      make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
      make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
}

[[nodiscard]] std::tuple<Float3, Float3, Float3> fetch_cycles_triangle_vertices(
    const LuisaSceneData &scene, Expr<std::uint32_t> object_index,
    Expr<std::uint32_t> prim_index) noexcept {
  const auto object =
      scene.cycles_svm->objects->read_object(object_index);
  const auto base = object.position_offset.cast<std::uint32_t>();
  const auto tri = indexed::triangle(scene, prim_index);
  return {indexed::position(scene, base + tri.x), indexed::position(scene, base + tri.y),
          indexed::position(scene, base + tri.z)};
}

[[nodiscard]] bool scene_has_shadow_terminator_geometry_offset(
    const LuisaSceneData &scene) noexcept {
  if (!scene.cycles_svm || !scene.cycles_svm->objects ||
      !scene.cycles_svm->objects->image.valid) {
    return true;
  }
  const auto &objects = scene.cycles_svm->objects->image.objects;
  for (std::size_t i = 0u; i < objects.size(); ++i) {
    if (i == static_cast<std::size_t>(scene.cycles_background_object_index)) {
      continue;
    }
    const float offset = objects[i].shadow_terminator_geometry_offset;
    if (!std::isfinite(offset) || offset > 0.0f) {
      return true;
    }
  }
  return false;
}

} // namespace

std::tuple<Float3, Float3, Float3>
SurfaceGeometryContext::resolve_world_triangle_vertices() noexcept {
  const auto &scene = *bounce.sample.invocation.config.scene;
  if (!scene.cycles_svm || !scene.cycles_svm->objects ||
      !scene.cycles_svm->geometry) {
    return {wp0, wp1, wp2};
  }
  auto [v0, v1, v2] = fetch_cycles_triangle_vertices(
      scene, cycles_object_index, cycles_primitive_index);
  $if(!cycles_transform_applied) {
    const auto o2w = fetch_object_to_world();
    v0 = cycles_transform::point(o2w, v0);
    v1 = cycles_transform::point(o2w, v1);
    v2 = cycles_transform::point(o2w, v2);
  };
  return {std::move(v0), std::move(v1), std::move(v2)};
}

luisa::compute::Float4x4
SurfaceGeometryContext::fetch_object_to_world() const noexcept {
  const auto &scene = *bounce.sample.invocation.config.scene;
  const auto buf_o2w = unpack_packed_transform(
      scene.cycles_svm->objects->read_object(cycles_object_index).tfm);
  if (bounce.partition_hit.has_value()) {
    return partition_select_float4x4(
        buf_o2w,
        partition_o2w_from_rows(bounce.partition_hit->o2w_r0,
                                bounce.partition_hit->o2w_r1,
                                bounce.partition_hit->o2w_r2),
        bounce.partition_hit->is_partitioned());
  }
  return buf_o2w;
}

luisa::compute::Float4x4
SurfaceGeometryContext::fetch_world_to_object() const noexcept {
  const auto &scene = *bounce.sample.invocation.config.scene;
  const auto buf_w2o = unpack_packed_transform(
      scene.cycles_svm->objects->read_object(cycles_object_index).itfm);
  if (bounce.partition_hit.has_value()) {
    const auto part_inv = partition_w2o_and_neg_scale(
        bounce.partition_hit->o2w_r0, bounce.partition_hit->o2w_r1,
        bounce.partition_hit->o2w_r2);
    return partition_select_float4x4(
        buf_w2o, part_inv.w2o, bounce.partition_hit->is_partitioned());
  }
  return buf_w2o;
}

void SurfaceGeometryContext::set_evaluated_shadow_shading_normal(
    Float3 evaluated_normal) noexcept {
  if (!scene_has_shadow_terminator_geometry_offset(
          *bounce.sample.invocation.config.scene)) {
    return;
  }
  const Float geom_offset = shadow_terminator_geometry_offset;
  const auto record_shadow_terminator = [&] {
    $if((!bounce.subsurface_exit) & triangle_smooth & (geom_offset > 0.0f)) {
      shadow_shading_normal = evaluated_normal;
    };
  };
  if (primitive_plan.triangles) {
    if (primitive_plan.curves) {
      $if(!is_curve) {
        record_shadow_terminator();
      };
    } else {
      record_shadow_terminator();
    }
  }
}

Float3 SurfaceGeometryContext::make_ray_origin(Float3 direction) const noexcept {
  Float3 origin = hit_position;
  const auto resolve_triangle_origin = [&] {
    const auto &scene = *bounce.sample.invocation.config.scene;
    const auto [v0, v1, v2] = fetch_cycles_triangle_vertices(
        scene, cycles_object_index, cycles_primitive_index);
    Float3 cycles_origin = hit_position;
    Float3 cycles_direction = direction;
    $if(!cycles_transform_applied) {
      const auto w2o = fetch_world_to_object();
      cycles_origin = cycles_transform::point(w2o, hit_position);
      cycles_direction = cycles_transform::direction(w2o, direction);
    };
    origin = surface_ray::origin_with_explicit_self_exclusion(
        hit_position, geometric_normal, cycles_origin, cycles_direction,
        v0, v1, v2);
  };
  if (primitive_plan.triangles) {
    if (primitive_plan.curves) {
      $if(!is_curve) {
        resolve_triangle_origin();
      };
    } else {
      resolve_triangle_origin();
    }
  }
  return origin;
}

surface_ray::ShadowOrigin
SurfaceGeometryContext::make_shadow_origin(Float3 direction) const noexcept {
  auto origin = make_shadow_terminator_origin(direction);
  origin.position =
      apply_shadow_certificate(origin.position, direction, origin.skip_self);
  return origin;
}

surface_ray::ShadowOrigin
SurfaceGeometryContext::make_shadow_terminator_origin(
    Float3 direction) const noexcept {
  Float3 position = hit_position;
  Bool skip_self = true;
  const auto resolve_triangle_origin = [&] {
    if (!scene_has_shadow_terminator_geometry_offset(
            *bounce.sample.invocation.config.scene)) {
      return;
    }
    $if(triangle_smooth & (shadow_terminator_geometry_offset > 0.0f)) {
      auto normal_light = dot(shadow_shading_normal, direction);
      const auto transmit = normal_light < 0.0f;
      normal_light = abs(normal_light);
      const auto offset_normal =
          select(geometric_normal, -geometric_normal, transmit);
      const auto geometric_light = dot(offset_normal, direction);
      const auto near_terminator = clamp(
          2.0f - (geometric_light + normal_light) /
                     shadow_terminator_geometry_offset,
          0.0f, 1.0f);
      const auto regular = clamp(
          1.0f - geometric_light / shadow_terminator_geometry_offset,
          0.0f, 1.0f);
      const auto amount = select(
          regular, near_terminator,
          normal_light < shadow_terminator_geometry_offset);
      $if(amount > 0.0f) {
        const auto &scene = *bounce.sample.invocation.config.scene;
        const auto object =
            scene.cycles_svm->objects->read_object(
                cycles_object_index);
        const auto tri = indexed::triangle(scene, cycles_primitive_index);
        const auto base = object.position_offset.cast<std::uint32_t>();
        const auto v0 = indexed::position(scene, base + tri.x);
        const auto v1 = indexed::position(scene, base + tri.y);
        const auto v2 = indexed::position(scene, base + tri.z);
        const UInt obj_flags =
            cycles_object_flags
                ? UInt{*cycles_object_flags}
                : scene.cycles_svm->objects->object_flag_buffer->read(
                      cycles_object_index);
        const Bool corner_normals =
            (obj_flags &
             cycles_svm::shader_data_object_has_corner_normals) != 0u;
        const UInt ni0 =
            select(tri.x, cycles_primitive_index * 3u, corner_normals);
        const UInt ni1 =
            select(tri.y, cycles_primitive_index * 3u + 1u, corner_normals);
        const UInt ni2 =
            select(tri.z, cycles_primitive_index * 3u + 2u, corner_normals);
        const auto norm_base = object.normal_offset;
        const auto vn0 = cycles_svm::decode_packed_normal(
            indexed::normal(scene,
                (norm_base + ni0.cast<std::int32_t>()).cast<std::uint32_t>()));
        const auto vn1 = cycles_svm::decode_packed_normal(
            indexed::normal(scene,
                (norm_base + ni1.cast<std::int32_t>()).cast<std::uint32_t>()));
        const auto vn2 = cycles_svm::decode_packed_normal(
            indexed::normal(scene,
                (norm_base + ni2.cast<std::int32_t>()).cast<std::uint32_t>()));
        luisa::compute::Float4x4 o2w = make_float4x4(1.0f);
        $if(!cycles_transform_applied) {
          o2w = fetch_object_to_world();
        };
        const auto offset = surface_ray::smooth_surface_offset(
            o2w, cycles_transform_applied, bounce.hit->bary,
            v0, v1, v2, vn0, vn1, vn2, offset_normal);
        position = hit_position + offset * amount;
        skip_self = geometric_light > 0.0f;
      };
    };
  };
  if (primitive_plan.triangles) {
    if (primitive_plan.curves) {
      $if(!is_curve) { resolve_triangle_origin(); };
    } else {
      resolve_triangle_origin();
    }
  }
  return {.position = std::move(position), .skip_self = std::move(skip_self)};
}

Float3 SurfaceGeometryContext::apply_shadow_certificate(
    Float3 position, Float3 direction, Bool skip_self) const noexcept {
  auto result = position;
  const auto resolve_triangle_certificate = [&] {
    $if(skip_self) {
      const auto &scene = *bounce.sample.invocation.config.scene;
      const auto [v0, v1, v2] = fetch_cycles_triangle_vertices(
          scene, cycles_object_index, cycles_primitive_index);
      Float3 object_origin = position;
      Float3 object_direction = direction;
      $if(!cycles_transform_applied) {
        const auto w2o = fetch_world_to_object();
        object_origin = cycles_transform::point(w2o, position);
        object_direction = cycles_transform::direction(w2o, direction);
      };
      result = surface_ray::origin_with_explicit_self_exclusion(
          position, geometric_normal, object_origin, object_direction,
          v0, v1, v2);
    };
  };
  if (primitive_plan.triangles) {
    if (primitive_plan.curves) {
      $if(!is_curve) { resolve_triangle_certificate(); };
    } else {
      resolve_triangle_certificate();
    }
  }
  return result;
}

std::unique_ptr<SurfaceGeometryStage> make_surface_geometry_stage(
    ScenePrimitiveStagePlan plan) {
  return std::make_unique<SurfaceGeometryStageImpl>(plan);
}

} // namespace psycles::luisa_backend::detail
