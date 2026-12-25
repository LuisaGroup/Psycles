#pragma once

#include "../../../../world/scene_data.h"

#include <psycles/render/integrators/transport/volume/stack.h>

#include <memory>

namespace psycles::render::detail {

struct PrimitiveBinding {
  Var<MaterialBindingGpu> binding;
  UInt packed_surface_shader;
  UInt source_object_index;
  Bool has_volume;
  // These are deliberately distinct. may_emit controls whether a visible
  // closure can contribute at the endpoint; triangle_emission_sampling is
  // non-NONE only when this exact primitive belongs to the sampled mesh-light
  // population and therefore competes in forward-hit MIS.
  Bool may_emit;
  Bool has_transparent_shadow;
  UInt triangle_emission_sampling;

  [[nodiscard]] VolumeStackEntry volume_stack_entry(
      Expr<std::uint32_t> instance_id) const noexcept;
};

// Faces use the triangle ID. Segments use the ID of the containing curve.
[[nodiscard]] UInt primitive_material_slot(
    const std::shared_ptr<SceneData> &scene, const Var<GeometryGpu> &geometry,
    Expr<std::uint32_t> primitive_id) noexcept;

[[nodiscard]] UInt primitive_source_object(
    Expr<std::uint32_t> instance_id, const Var<InstanceGpu> &instance) noexcept;

// Apply the per-instance override and assemble the identity for shader evaluation.
[[nodiscard]] PrimitiveBinding bind_primitive(
    const std::shared_ptr<SceneData> &scene, Expr<std::uint32_t> instance_id,
    const Var<InstanceGpu> &instance, const Var<GeometryGpu> &geometry,
    Expr<std::uint32_t> material_slot, Expr<bool> smooth) noexcept;

} // namespace psycles::render::detail
