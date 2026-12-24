#include "path_tracer_analytic_light_scene.h"

#include "../render/lights/cylinder_light_geometry.h"
#include "../render/shaders/context/shader_identity.h"
#include <stdexcept>
#include "path_tracer_cycles_svm_scene.h"

#include <cmath>
#include <exception>
#include <limits>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

[[nodiscard]] std::pair<Vec3f, float> normalized_axis(Vec3f axis) noexcept {
  const auto length =
      std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
  if (length <= 1.0e-20f) {
    return {Vec3f{}, 0.0f};
  }
  return {Vec3f{axis.x / length, axis.y / length, axis.z / length}, length};
}

[[nodiscard]] Vec3f shader_emission_estimate(const LuisaSceneData &scene,
                                             const contract::LightDesc &light) {
  if (!light.shader) {
    return {1.0f, 1.0f, 1.0f};
  }
  return cycles_svm_material_metadata(scene, *light.shader).emission_estimate;
}

[[nodiscard]] LightGpu make_device_light(contract::LightId light_id,
                                         const contract::LightDesc &light,
                                         const LuisaSceneData &scene) {
  const auto [axis_x, axis_x_length] =
      normalized_axis(matrix_axis(light.transform, 0u));
  const auto [axis_y, axis_y_length] =
      normalized_axis(matrix_axis(light.transform, 1u));
  auto [axis_z, axis_z_length] =
      normalized_axis(matrix_axis(light.transform, 2u));
  if (axis_z == Vec3f{}) {
    axis_z = {0.0f, 0.0f, 1.0f};
  }

  std::uint32_t flags = 0u;
  flags |= light.normalize ? light_flag_normalize : 0u;
  flags |= light.ellipse ? light_flag_ellipse : 0u;
  flags |= light.is_sphere ? light_flag_sphere : 0u;

  MaterialBinding binding{.surface_tag = ~std::uint32_t{0u},
                          .parameter_block = 0u,
                          .cycles_shader_index =
                              cycles_shader_identity::invalid_index};
  if (light.shader) {
    if (const auto iter = scene.material_bindings.find(*light.shader);
        iter != scene.material_bindings.end()) {
      binding = iter->second;
    }
  }

  const auto effective_mis =
      light.use_mis &&
      (light.type == contract::LightType::point ||
               light.type == contract::LightType::spot
           ? light.size > 0.0f
       : light.type == contract::LightType::area
           ? light.size * axis_x_length != 0.0f &&
                 (light.size_y > 0.0f ? light.size_y : light.size) *
                         axis_y_length !=
                     0.0f &&
                 light.spread > 0.0f
       : light.type == contract::LightType::distant ? light.angle > 0.0f
                                                    : true);
  // A graph-bearing lamp uses the compiled material's shader coordinate.
  // A non-node lamp has unit shader emission, but retains its exported
  // Cycles default-light shader identity for flags, MIS and tracing.
  const auto shader_index = light.shader
      ? binding.cycles_shader_index
      : contract::cycles_shader_index_of(light).value_or(
            cycles_shader_identity::invalid_index);
  const auto cycles_shader_id =
      shader_index != cycles_shader_identity::invalid_index
          ? cycles_shader_identity::analytic_light(
                shader_index, light.cast_shadow,
                light.visibility_mask, light.is_shadow_catcher, effective_mis)
          : cycles_shader_identity::invalid_index;
  const auto cycles_shader_flags = cycles_shader_identity::analytic_light_flags(
      light.cast_shadow, light.visibility_mask, light.is_shadow_catcher,
      effective_mis);
  flags |= effective_mis ? light_flag_use_mis : 0u;
  flags |= effective_mis && (light.type == contract::LightType::area ||
                             light.type == contract::LightType::cylinder ||
                             light.type == contract::LightType::point ||
                             light.type == contract::LightType::spot)
               ? light_flag_forward_intersectable
               : 0u;
  flags |= (binding.surface_tag == ~std::uint32_t{0u} ||
            (binding.flags & material_flag_constant_emission) != 0u)
               ? light_flag_constant_emission
               : 0u;
  flags |= light.is_caustics_light ? light_flag_caustics : 0u;
  flags |= light.opaque_to_camera ? light_flag_opaque_to_camera : 0u;

  const auto position = to_luisa(matrix_translation(light.transform));
  const auto color = to_luisa(light.color);
  const auto size_v =
      (light.size_y > 0.0f ? light.size_y : light.size) * axis_y_length;
  LightGpu result{
      .position_power = luisa::make_float4(position.x, position.y, position.z,
                                            light.power),
      .axis_x_size_u = luisa::make_float4(axis_x.x, axis_x.y, axis_x.z,
                                         light.size * axis_x_length),
      .axis_y_size_v = luisa::make_float4(axis_y.x, axis_y.y, axis_y.z,
                                         size_v),
      .axis_z_radius = luisa::make_float4(axis_z.x, axis_z.y, axis_z.z,
                                         light.size),
      .axis_scale_angle = luisa::make_float4(axis_x_length, axis_y_length,
                                            axis_z_length, light.angle),
      .color_pad = luisa::make_float4(color.x, color.y, color.z, 0.0f),
      .area = light.type == contract::LightType::area && !light.is_portal
                  ? make_area_light_parameters(light.spread,
                        light.angular_cone ? 0.5f * light.spot_angle : -1.f,
                        light.spot_smooth)
                  : AreaLightParameters{},
      .spot = light.type == contract::LightType::spot
                  ? make_spot_light_parameters(light.spot_angle,
                        light.spot_smooth, light.size,
                        matrix_axis(light.transform, 0u),
                        matrix_axis(light.transform, 1u),
                        matrix_axis(light.transform, 2u),
                        light.angular_cone)
                  : SpotLightParameters{},
      .type = static_cast<std::uint32_t>(light.type),
      .flags = flags,
      .surface_tag = binding.surface_tag,
      .parameter_block = binding.parameter_block,
      .cycles_object_index =
          scene.cycles_svm->object_identities.light_indices.at(light_id),
      .cycles_light_group = contract::cycles_light_group_of(light),
      .cycles_shader_id = cycles_shader_id,
      .cycles_shader_flags = cycles_shader_flags,
      .cycles_type = cycles_shader_identity::light_type(light.type),
      .visibility_mask = light.visibility_mask,
      .max_bounces = light.max_bounces};
  if (light.type == contract::LightType::cylinder) {
    result.axis_y_size_v.w = light.size_y * axis_y_length;
    result.axis_z_radius.w = light.size_y * axis_z_length;
    const auto area = cylinder_light::side_area(result);
    if (!(area > 0.0f && std::isfinite(area))) {
      throw std::invalid_argument("Degenerate cylinder light: " + light.name);
    }
    // Normalize once in world space for both estimators and the light tree.
    result.flags &= ~(light_flag_sphere | light_flag_normalize);
    if (light.normalize) result.position_power.w /= area;
  }
  return result;
}

} // namespace

AnalyticLightRole
classify_analytic_light(const contract::LightDesc &light,
                        Vec3f shader_emission_estimate) noexcept {
  if (light.type == contract::LightType::background) {
    return AnalyticLightRole::background;
  }
  // Portals are copied independently of Light::has_contribution(). Their
  // radiometric fields do not make them ordinary direct-light emitters.
  if (light.is_portal) {
    return AnalyticLightRole::portal;
  }
  const auto strength =
      Vec3f{light.color.x * light.power, light.color.y * light.power,
            light.color.z * light.power};
  if (strength == Vec3f{} || shader_emission_estimate == Vec3f{}) {
    return AnalyticLightRole::disabled;
  }
  if (light.type == contract::LightType::area) {
    const auto axis_x = matrix_axis(light.transform, 0u);
    const auto axis_y = matrix_axis(light.transform, 1u);
    const auto size_y = light.size_y > 0.0f ? light.size_y : light.size;
    if (light.size * size_y == 0.0f || axis_x == Vec3f{} || axis_y == Vec3f{}) {
      return AnalyticLightRole::disabled;
    }
  }
  return AnalyticLightRole::regular;
}

AnalyticLightSceneUpload
AnalyticLightSceneComponent::build(const contract::SceneSnapshot &snapshot,
                                   const LuisaSceneData &scene) const noexcept {
  AnalyticLightSceneUpload result;
  try {
    luisa::vector<LightGpu> regular;
    luisa::vector<LightGpu> portals;
    luisa::vector<LightGpu> photon_only;
    regular.reserve(snapshot.lights.size());
    portals.reserve(snapshot.lights.size());
    result.regular_shader_emission_estimates.reserve(snapshot.lights.size());
    result.regular_light_ids.reserve(snapshot.lights.size());

    for (const auto &[light_id, light] : snapshot.lights) {
      static_cast<void>(light_id);
      const auto estimate = shader_emission_estimate(scene, light);
      const auto role = classify_analytic_light(light, estimate);
      // Keep one logical ID, link mask, shader and UV frame. Each oriented
      // face has disjoint directional support and its own entry in the tree.
      // Forward hits and NEE can therefore use the same one-sided PDF.
      const auto emit_faces = [&](auto &list) {
        auto face = make_device_light(light_id, light, scene);
        const bool both = light.type == contract::LightType::area && light.two_sided;
        if (both) { face.flags |= light_flag_two_sided; }
        list.emplace_back(face);
      if (both) {
        face.axis_z_radius.x = -face.axis_z_radius.x;
        face.axis_z_radius.y = -face.axis_z_radius.y;
        face.axis_z_radius.z = -face.axis_z_radius.z;
        list.emplace_back(face);
      }
      };
      if (light.photon_only && role != AnalyticLightRole::disabled) {
        if (role != AnalyticLightRole::regular ||
            (light.type != contract::LightType::area &&
             light.type != contract::LightType::distant)) {
          result.diagnostic = "Photon-only emitters must be area or distant lights";
          return result;
        }
        emit_faces(photon_only);
        continue;
      }
      switch (role) {
      case AnalyticLightRole::disabled:
        break;
      case AnalyticLightRole::background:
        result.background.x += light.color.x * light.power;
        result.background.y += light.color.y * light.power;
        result.background.z += light.color.z * light.power;
        break;
      case AnalyticLightRole::portal:
        if (light.type != contract::LightType::area) {
          result.diagnostic = "Cycles portal light is not an area light";
          return result;
        }
        portals.emplace_back(make_device_light(light_id, light, scene));
        break;
      case AnalyticLightRole::regular:
        emit_faces(regular);
        result.regular_light_ids.resize(regular.size(), light_id);
        result.regular_shader_emission_estimates.resize(regular.size(), estimate);
        break;
      }
    }

    constexpr auto maximum =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if (regular.size() > maximum || portals.size() > maximum ||
        regular.size() + portals.size() + photon_only.size() > maximum) {
      result.diagnostic =
          "analytic light population exceeds the 32-bit device ABI";
      return result;
    }
    result.regular_count = static_cast<std::uint32_t>(regular.size());
    result.portal_count = static_cast<std::uint32_t>(portals.size());
    result.photon_only_count = static_cast<std::uint32_t>(photon_only.size());
    result.device_lights.reserve(regular.size() + portals.size() + photon_only.size());
    result.device_lights.insert(result.device_lights.end(), regular.begin(),
                                regular.end());
    result.device_lights.insert(result.device_lights.end(), portals.begin(),
                                portals.end());
    result.device_lights.insert(result.device_lights.end(), photon_only.begin(),
                                photon_only.end());
  } catch (const std::exception &error) {
    result.diagnostic = error.what();
  } catch (...) {
    result.diagnostic = "unknown analytic-light scene construction error";
  }
  return result;
}

void mark_caustics_shadow_lights(AnalyticLightSceneUpload &upload,
                                 const LuisaSceneData &scene) noexcept {
  const auto photon_begin = upload.regular_count + upload.portal_count;
  const auto photon_end = photon_begin + upload.photon_only_count;
  const auto is_directional_caustic = [](std::uint32_t type) noexcept {
    return type == static_cast<std::uint32_t>(contract::LightType::distant) ||
           type == static_cast<std::uint32_t>(contract::LightType::area);
  };
  for (std::uint32_t i = 0u; i < upload.regular_count; ++i) {
    auto &light = upload.device_lights[i];
    if ((light.flags & light_flag_caustics) != 0u) {
      light.flags |= light_flag_caustics_shadow;
      continue;
    }
    if (!scene.has_caustics_casters || upload.photon_only_count == 0u ||
        !is_directional_caustic(light.type)) {
      continue;
    }
    for (std::uint32_t p = photon_begin; p < photon_end; ++p) {
      const auto &pl = upload.device_lights[p];
      if (!is_directional_caustic(pl.type)) {
        continue;
      }
        const auto alignment =
            light_gpu_axis_z(light).x * light_gpu_axis_z(pl).x +
            light_gpu_axis_z(light).y * light_gpu_axis_z(pl).y +
            light_gpu_axis_z(light).z * light_gpu_axis_z(pl).z;
      if (alignment > 0.999f) {
        light.flags |= light_flag_caustics_shadow;
        break;
      }
    }
  }
}

} // namespace psycles::luisa_backend::detail
