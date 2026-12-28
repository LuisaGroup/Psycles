#pragma once

#include "common.h"
#include "history.h"
#include "traversal.h"
#include "../lighting/links.h"
#include "../lighting/visibility.h"
#include "../../../world/scene_data.h"
#include "../../../world/types.h"

#include <psycles/render/integrators/transport/lighting/limits.h>
#include <psycles/render/path_flags.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/closures/pool.h>
#include <psycles/render/shaders/context/shader.h>

#include <luisa/dsl/syntax.h>

#include <cstdint>
#include <memory>

namespace psycles::render::detail::bidir {

struct BidirLightReceiverContext {
  luisa::compute::Bool valid_origin{false};
  luisa::compute::Float3 origin{luisa::compute::make_float3(0.0f)};
  luisa::compute::Float3 shading_normal{luisa::compute::make_float3(0.0f, 0.0f, 1.0f)};
  luisa::compute::Bool has_transmission{false};
  luisa::compute::UInt receiver_object{kInvalidId};
  luisa::compute::UInt traversal_visibility{0xffu};
  luisa::compute::Bool is_first_hit{true};
  luisa::compute::UInt bounce{0u};
  luisa::compute::UInt diffuse_bounce{0u};
  luisa::compute::UInt glossy_bounce{0u};
  luisa::compute::UInt transmission_bounce{0u};
  luisa::compute::UInt transparent_bounce{0u};
  luisa::compute::UInt portal_bounce{0u};

  [[nodiscard]] BidirLightReceiverContext with_history(
      const SurfaceHistory &history) const noexcept {
    auto out = *this;
    out.bounce = history.bounce();
    out.diffuse_bounce = history.diffuse_bounce();
    out.glossy_bounce = history.glossy_bounce();
    out.transmission_bounce = history.transmission_bounce();
    out.transparent_bounce = history.transparent_bounce();
    out.portal_bounce = history.portal_bounce();
    return out;
  }
};

[[nodiscard]] inline BidirLightReceiverContext make_shading_receiver_context(
    luisa::compute::Float3 origin,
    luisa::compute::Float3 shading_normal,
    luisa::compute::Bool has_transmission,
    luisa::compute::UInt receiver_object,
    luisa::compute::UInt traversal_visibility = luisa::compute::UInt{0xffu},
    luisa::compute::Bool valid_origin = luisa::compute::Bool{true},
    luisa::compute::Bool is_first_hit = luisa::compute::Bool{true},
    luisa::compute::UInt bounce = luisa::compute::UInt{0u}) noexcept {
  return {.valid_origin = std::move(valid_origin),
          .origin = std::move(origin),
          .shading_normal = std::move(shading_normal),
          .has_transmission = std::move(has_transmission),
          .receiver_object = std::move(receiver_object),
          .traversal_visibility = std::move(traversal_visibility),
          .is_first_hit = std::move(is_first_hit),
          .bounce = std::move(bounce)};
}

[[nodiscard]] inline BidirLightReceiverContext make_forward_receiver_context(
    luisa::compute::Bool valid_origin,
    luisa::compute::Float3 origin,
    luisa::compute::Float3 shading_normal,
    luisa::compute::Bool has_transmission,
    luisa::compute::UInt receiver_object,
    luisa::compute::UInt traversal_visibility,
    luisa::compute::Bool is_first_hit = luisa::compute::Bool{true}) noexcept {
  return {.valid_origin = std::move(valid_origin),
          .origin = std::move(origin),
          .shading_normal = std::move(shading_normal),
          .has_transmission = std::move(has_transmission),
          .receiver_object = std::move(receiver_object),
          .traversal_visibility = std::move(traversal_visibility),
          .is_first_hit = std::move(is_first_hit),
          .bounce = luisa::compute::UInt{0u}};
}

[[nodiscard]] inline luisa::compute::UInt bidir_pack_octahedral_normal(
    const luisa::compute::Float3 &n_in) noexcept {
  using namespace luisa::compute;
  const Float len2 = dot(n_in, n_in);
  const Float3 n = select(make_float3(0.0f, 0.0f, 1.0f),
                          n_in * rsqrt(max(len2, 1.0e-20f)),
                          len2 > 1.0e-20f);
  const Float inv_l1 = 1.0f / max(abs(n.x) + abs(n.y) + abs(n.z), 1.0e-20f);
  Float2 p = make_float2(n.x, n.y) * inv_l1;
  $if(n.z < 0.0f) {
    const Float px = p.x;
    const Float py = p.y;
    p.x = (1.0f - abs(py)) * select(-1.0f, 1.0f, px >= 0.0f);
    p.y = (1.0f - abs(px)) * select(-1.0f, 1.0f, py >= 0.0f);
  };
  const UInt qx = clamp(
      cast<luisa::uint>(round(clamp(p.x * 0.5f + 0.5f, 0.0f, 1.0f) * 65535.0f)),
      0u, 65535u);
  const UInt qy = clamp(
      cast<luisa::uint>(round(clamp(p.y * 0.5f + 0.5f, 0.0f, 1.0f) * 65535.0f)),
      0u, 65535u);
  return (qy << 16u) | qx;
}

[[nodiscard]] inline luisa::compute::Float3 bidir_unpack_octahedral_normal(
    const luisa::compute::UInt &packed) noexcept {
  using namespace luisa::compute;
  const Float x = (cast<float>(packed & 0xffffu) * (1.0f / 65535.0f)) * 2.0f - 1.0f;
  const Float y = (cast<float>(packed >> 16u) * (1.0f / 65535.0f)) * 2.0f - 1.0f;
  Float3 n = make_float3(x, y, 1.0f - abs(x) - abs(y));
  const Float t = max(-n.z, 0.0f);
  n.x += select(t, -t, n.x >= 0.0f);
  n.y += select(t, -t, n.y >= 0.0f);
  const Float len2 = dot(n, n);
  return select(make_float3(0.0f, 0.0f, 1.0f),
                n * rsqrt(max(len2, 1.0e-20f)),
                len2 > 1.0e-20f);
}

[[nodiscard]] inline luisa::compute::UInt bidir_instance_source_object(
    const SceneData &scene,
    const luisa::compute::UInt &inst_id) noexcept {
  using namespace luisa::compute;
  const auto inst_count = static_cast<luisa::uint>(scene.instance_buffer.size());
  if (!scene.instance_buffer || inst_count == 0u) {
    return UInt{kInvalidId};
  }
  const UInt safe = min(inst_id, inst_count - 1u);
  const auto inst = scene.instance_buffer->read(safe);
  return select(UInt{kInvalidId}, inst.source_object_index,
                (inst_id != kInvalidId) & (inst_id < inst_count));
}

[[nodiscard]] inline luisa::compute::UInt bidir_instance_source_object(
    const std::shared_ptr<SceneData> &scene,
    const luisa::compute::UInt &inst_id) noexcept {
  if (!scene) {
    return luisa::compute::UInt{kInvalidId};
  }
  if (scene->ooc_instance_partition_cache != nullptr) {
    return bidir_endpoint_object_prim(scene, inst_id, luisa::compute::UInt{0u}).x;
  }
  return bidir_instance_source_object(*scene, inst_id);
}

[[nodiscard]] inline luisa::compute::UInt bidir_instance_visibility_shader_flags(
    const luisa::compute::UInt &vis_mask,
    const luisa::compute::Bool &use_mis) noexcept {
  using namespace luisa::compute;
  UInt flags = select(0u, UInt{shaders::shader_use_mis}, use_mis);
  flags |= select(UInt{shaders::shader_exclude_camera}, 0u,
                  (vis_mask & UInt{scene::visibility_bit(scene::RayVisibility::camera)}) != 0u);
  flags |= select(UInt{shaders::shader_exclude_diffuse}, 0u,
                  (vis_mask & UInt{scene::visibility_bit(scene::RayVisibility::diffuse)}) != 0u);
  flags |= select(UInt{shaders::shader_exclude_glossy}, 0u,
                  (vis_mask & UInt{scene::visibility_bit(scene::RayVisibility::glossy)}) != 0u);
  flags |= select(UInt{shaders::shader_exclude_transmit}, 0u,
                  (vis_mask & UInt{scene::visibility_bit(scene::RayVisibility::transmission)}) != 0u);
  flags |= select(UInt{shaders::shader_exclude_scatter}, 0u,
                  (vis_mask & UInt{scene::visibility_bit(scene::RayVisibility::volume_scatter)}) != 0u);
  return flags;
}

[[nodiscard]] inline luisa::compute::UInt bidir_surface_emissive_shader_flags(
    const SceneData &scene,
    const luisa::compute::UInt &inst_id,
    const luisa::compute::UInt &raw_sd_shader,
    const luisa::compute::Bool &use_mis) noexcept {
  using namespace luisa::compute;
  const auto inst_count = static_cast<luisa::uint>(scene.instance_buffer.size());
  UInt vis_mask = UInt{scene::all_ray_visibility};
  if (scene.instance_buffer && inst_count > 0u) {
    const UInt safe = min(inst_id, inst_count - 1u);
    const auto inst = scene.instance_buffer->read(safe);
    vis_mask = select(UInt{scene::all_ray_visibility}, inst.visibility_mask,
                      (inst_id != kInvalidId) & (inst_id < inst_count));
  }
  return (raw_sd_shader & UInt{shaders::shader_mask}) |
         bidir_instance_visibility_shader_flags(vis_mask, use_mis);
}

[[nodiscard]] luisa::compute::UInt bidir_surface_emissive_shader_flags(
    const std::shared_ptr<SceneData> &scene,
    const luisa::compute::UInt &inst_id,
    const luisa::compute::UInt &raw_sd_shader,
    const luisa::compute::Bool &use_mis) noexcept;

struct BidirLightVertexMeta {
  luisa::compute::UInt shader_flags{shaders::shader_use_mis};
  luisa::compute::UInt light_obj{kInvalidId};
  luisa::compute::UInt max_bounces{1024u};
  luisa::compute::Bool is_analytic{false};
  luisa::compute::Bool is_environment{false};
};

[[nodiscard]] inline BidirLightVertexMeta bidir_light_vertex_meta(
    const SceneData &scene,
    const luisa::compute::UInt &packed_type_flags,
    const luisa::compute::UInt &inst_id,
    const luisa::compute::UInt &prim_id,
    const luisa::compute::UInt &light_dist_idx = luisa::compute::UInt{kInvalidId}) noexcept {
  using namespace luisa::compute;
  BidirLightVertexMeta out{};
  out.shader_flags = UInt{shaders::shader_use_mis};
  out.light_obj = UInt{kInvalidId};
  out.max_bounces = 1024u;
  out.is_analytic = false;
  out.is_environment = false;

  const UInt vtype = unpack_type(packed_type_flags);
  const UInt vflags = unpack_flags(packed_type_flags);
  $if(vtype == kVertLight) {
    $if((inst_id == kInvalidId) & (prim_id != kInvalidId) & ((prim_id & kAnalyticLightTag) != 0u)) {
      if (scene.light_buffer && scene.light_count > 0u) {
        const UInt lidx = prim_id & 0x7fffffffu;
        $if(lidx < scene.light_count) {
          const auto light = scene.light_buffer->read(min(lidx, scene.light_count - 1u));
          out.shader_flags = light.source_shader_flags;
          out.light_obj = light.source_object_index;
          out.max_bounces = light.max_bounces;
          out.is_analytic = true;
        };
      }
    }
    $elif((inst_id == kInvalidId) & (prim_id == kInvalidId) & ((vflags & kFlagInfiniteLight) != 0u)) {
      out.shader_flags = UInt{scene.background_shader_flags};
      out.light_obj = UInt{scene.source_background_object_index};
      out.max_bounces = UInt{scene.world_max_bounces};
      out.is_environment = true;
    }
    $else {
      out.shader_flags = select(UInt{shaders::shader_use_mis}, light_dist_idx, light_dist_idx != kInvalidId);
      out.light_obj = bidir_instance_source_object(scene, inst_id);
    };
  }
  $elif((vtype == kVertSurface) & ((vflags & kFlagEmissive) != 0u)) {
    out.shader_flags = select(UInt{shaders::shader_use_mis}, light_dist_idx, light_dist_idx != kInvalidId);
    out.light_obj = bidir_instance_source_object(scene, inst_id);
  };
  return out;
}

[[nodiscard]] inline BidirLightVertexMeta bidir_light_vertex_meta(
    const SceneData &scene,
    const luisa::compute::Var<BidirVertexGpu> &v) noexcept {
  return bidir_light_vertex_meta(scene, v.packed_type_flags, v.inst_id, v.prim_id, v.light_dist_idx);
}

[[nodiscard]] inline BidirLightVertexMeta bidir_light_vertex_meta(
    const std::shared_ptr<SceneData> &scene,
    const luisa::compute::UInt &packed_type_flags,
    const luisa::compute::UInt &inst_id,
    const luisa::compute::UInt &prim_id,
    const luisa::compute::UInt &light_dist_idx = luisa::compute::UInt{kInvalidId}) noexcept {
  if (!scene) {
    return {};
  }
  auto out = bidir_light_vertex_meta(*scene, packed_type_flags, inst_id, prim_id, light_dist_idx);
  if (scene->ooc_instance_partition_cache != nullptr) {
    const auto obj = bidir_instance_source_object(scene, inst_id);
    out.light_obj = luisa::compute::select(out.light_obj, obj, inst_id != kInvalidId);
  }
  return out;
}

[[nodiscard]] inline BidirLightVertexMeta bidir_light_vertex_meta(
    const std::shared_ptr<SceneData> &scene,
    const luisa::compute::Var<BidirVertexGpu> &v) noexcept {
  return bidir_light_vertex_meta(scene, v.packed_type_flags, v.inst_id, v.prim_id, v.light_dist_idx);
}

[[nodiscard]] inline luisa::compute::Bool bidir_pool_has_transmission(
    const shaders::ClosurePool &pool) noexcept {
  using namespace luisa::compute;
  namespace cc = shaders::closure;
  Bool has_trans = false;
  UInt ci = 0u;
  $while(ci < pool.count()) {
    const auto c = pool.common(ci);
    $if(c.sample_weight > 0.0f) {
      const UInt t = c.type;
      $if(cc::is_bsdf_transmission(t) | cc::is_glass(t) | cc::is_scattering_glass(t) |
          (t == cc::type_translucent) | (t == cc::type_thin_glass_transmission) |
          (t == cc::type_scattering_diffuse_transmission) | (t == cc::type_hair_chiang) |
          (t == cc::type_hair_huang) | (t == cc::type_scattering_fiber) |
          (t == cc::type_frame_diffuse)) {
        has_trans = true;
      };
    };
    ci += 1u;
  };
  return has_trans;
}

[[nodiscard]] inline luisa::compute::Float bidir_diffuse_light_scale(
    const SceneData &scene,
    const luisa::compute::UInt &light_shader_flags,
    const luisa::compute::UInt &light_obj) noexcept {
  using namespace luisa::compute;
  Float s = 1.0f;
  if (scene.light_contributions) {
    s = select(Float{1.0f}, light_contribution_weights(scene, light_obj).x, light_obj != kInvalidId);
  }
  return select(s, Float{0.0f}, (light_shader_flags & shaders::shader_exclude_diffuse) != 0u);
}

[[nodiscard]] inline luisa::compute::Bool bidir_competing_non_delta_suppressed(
    const SceneData &scene,
    const luisa::compute::UInt &light_obj,
    const luisa::compute::UInt &ray_visibility,
    const luisa::compute::UInt &path_flags) noexcept {
  if (!scene.has_shadow_links) {
    return luisa::compute::Bool{false};
  }
  return (light_obj != kInvalidId) &
         uses_linked_shadows(scene, light_obj) &
         ((ray_visibility & integrators::transport::state::visibility_camera) == 0u) &
         ((path_flags & path_flag::singular) == 0u);
}

[[nodiscard]] inline luisa::compute::Bool bidir_receiver_allows_light(
    const SceneData &scene,
    const luisa::compute::UInt &light_obj,
    const BidirLightReceiverContext *receiver) noexcept {
  using namespace luisa::compute;
  if (!scene.has_receiver_links || receiver == nullptr) {
    return Bool{true};
  }
  return select(
      Bool{true},
      !excludes_light_path(scene, light_obj, receiver->receiver_object, false),
      receiver->valid_origin & (receiver->receiver_object != kInvalidId) & (light_obj != kInvalidId));
}

[[nodiscard]] inline luisa::compute::Bool bidir_forward_emission_visible(
    const SceneData &scene,
    const luisa::compute::UInt &shader_flags,
    const luisa::compute::UInt &light_obj,
    const luisa::compute::UInt &ray_visibility,
    const luisa::compute::UInt &path_flags,
    const BidirLightReceiverContext *receiver) noexcept {
  return light_shader_visible(shader_flags, ray_visibility, path_flags) &
         !bidir_competing_non_delta_suppressed(scene, light_obj, ray_visibility, path_flags) &
         bidir_receiver_allows_light(scene, light_obj, receiver);
}

[[nodiscard]] inline luisa::compute::Float bidir_apply_forward_light_contribution(
    const SceneData &scene,
    const luisa::compute::UInt &light_obj,
    const luisa::compute::UInt &ray_visibility,
    const luisa::compute::UInt &path_flags) noexcept {
  if (!scene.light_contributions) {
    return luisa::compute::Float{1.0f};
  }
  return select(
      luisa::compute::Float{1.0f},
      forward_light_contribution(scene, light_obj, ray_visibility, path_flags),
      light_obj != kInvalidId);
}

[[nodiscard]] inline luisa::compute::Bool bidir_exclude_shadow_ray_hit(
    const SceneData &scene,
    const luisa::compute::UInt &light_obj,
    const luisa::compute::UInt &instance_or_obj,
    bool is_instance) noexcept {
  if (!scene.has_shadow_links) {
    return luisa::compute::Bool{false};
  }
  if (is_instance) {
    return (light_obj != kInvalidId) & excluded_shadow_instance(scene, light_obj, instance_or_obj);
  }
  return (light_obj != kInvalidId) & excludes_light_path(scene, light_obj, instance_or_obj, true);
}

} // namespace psycles::render::detail::bidir
