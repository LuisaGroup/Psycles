#include "binding.h"

#include "../../../../shaders/context/shader_identity.h"

#include <utility>

namespace psycles::render::detail {
namespace {

Var<MaterialBindingGpu> resolve_binding(
    const std::shared_ptr<SceneData> &scene,
    const Var<InstanceGpu> &instance,
    const Var<GeometryGpu> &geometry,
    Expr<std::uint32_t> material_slot) noexcept {
  UInt resolved_material_slot = material_slot;
  Var<MaterialBindingGpu> binding = scene->geometry_material_buffer->read(
      geometry.material_offset +
      min(resolved_material_slot, max(geometry.material_count, 1u) - 1u));
  $if(resolved_material_slot < instance.override_count) {
    binding = scene->override_material_buffer->read(instance.override_offset +
                                                    resolved_material_slot);
  };
  return binding;
}

} // namespace

UInt primitive_material_slot(const std::shared_ptr<SceneData> &scene,
                             const Var<GeometryGpu> &geometry,
                             Expr<std::uint32_t> primitive_id) noexcept {
  return scene->heap->buffer<luisa::uint>(geometry.bindless_base + 4u)
      .read(primitive_id);
}

UInt primitive_source_object(Expr<std::uint32_t> instance_id,
                             const Var<InstanceGpu> &instance) noexcept {
  return select(instance_id, instance.source_object_index,
                instance.source_object_index != shaders::identity::invalid_index);
}

PrimitiveBinding bind_primitive(
    const std::shared_ptr<SceneData> &scene, Expr<std::uint32_t> instance_id,
    const Var<InstanceGpu> &instance, const Var<GeometryGpu> &geometry,
    Expr<std::uint32_t> material_slot, Expr<bool> smooth) noexcept {
  auto binding = resolve_binding(scene, instance, geometry, material_slot);

  const auto has_source_shader_id =
      binding.source_shader_index != shaders::identity::invalid_index;
  const auto base_shader_identity =
      select(binding.material_identity, binding.source_shader_index,
             has_source_shader_id);
  UInt packed_surface_shader =
      base_shader_identity | shaders::identity::cast_shadow |
      select(0u, shaders::identity::smooth_normal, smooth);
  UInt object_index = primitive_source_object(instance_id, instance);
  Bool has_volume = (binding.flags & material_flag_has_volume) != 0u;
  const Bool may_emit = (binding.flags & material_flag_may_emit) != 0u;
  const Bool has_transparent_shadow =
      (binding.flags & material_flag_has_transparent_shadow) != 0u;
  const UInt emission_sampling =
      (binding.flags & material_emission_sampling_mask) >> material_emission_sampling_shift;
  const Bool light_visible =
      (instance.visibility_mask & mesh_light_sampling_visibility) != 0u;
  const Bool is_triangle = geometry.primitive_kind == geometry_kind_triangle;
  const Bool participates_in_triangle_sampling =
      may_emit & light_visible & is_triangle &
      (emission_sampling !=
       static_cast<std::uint32_t>(scene::EmissionSampling::none));
  UInt triangle_emission_sampling =
      select(static_cast<std::uint32_t>(scene::EmissionSampling::none),
             emission_sampling, participates_in_triangle_sampling);
  return {.binding = std::move(binding),
          .packed_surface_shader = std::move(packed_surface_shader),
          .source_object_index = std::move(object_index),
          .has_volume = std::move(has_volume),
          .may_emit = std::move(may_emit),
          .has_transparent_shadow =
              std::move(has_transparent_shadow),
          .triangle_emission_sampling =
              std::move(triangle_emission_sampling)};
}

VolumeStackEntry PrimitiveBinding::volume_stack_entry(
    Expr<std::uint32_t> instance_id) const noexcept {
  const auto valid =
      has_volume & ((binding.source_shader_index != shaders::identity::invalid_index) |
                    (binding.material_identity != shaders::identity::invalid_index));
  return {.object = source_object_index,
          .shader = packed_surface_shader,
          .surface_tag = binding.surface_tag,
          .parameter_block = binding.parameter_block,
          .instance_id = instance_id,
          .sample_method = binding.volume_sampling,
          .valid = valid};
}

} // namespace psycles::render::detail
