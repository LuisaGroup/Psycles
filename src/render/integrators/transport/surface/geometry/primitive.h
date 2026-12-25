#pragma once

#include "../../traversal/plan.h"
#include "../../../../world/scene_data.h"
#include "../../../../schedule/memory/ooc/instance_partition_cache.h"

#include <memory>
#include <optional>

namespace psycles::render::detail {

struct SurfacePrimitiveGeometryContext {
  Float3 hit_position;
  Float differential_radius;
  Bool is_curve;
  UInt shader_primitive_type;
  Bool static_transform_applied;
  Bool triangle_smooth;
  UInt emission_sampling;
  UInt surface_tag;
  UInt packed_surface_shader;
  UInt source_object_index;
  UInt source_primitive_index;
  std::optional<UInt> source_shader_flags;
  std::optional<UInt> source_object_flags;
  VolumeStackEntry volume_stack_entry;
  Bool surface_has_volume;
  Bool surface_has_bssrdf_bump;
  SurfacePoint point;
  Float shadow_terminator_geometry_offset{0.0f};
};

// Runtime primitive dispatch assembled at the host/JIT stage. Each dynamic
// branch expands a strongly typed triangle or curve component; no weak
// float4 payload or device virtual dispatch is introduced.
class SurfacePrimitiveGeometryComponent {

public:
  virtual ~SurfacePrimitiveGeometryComponent() noexcept = default;

  [[nodiscard]] virtual SurfacePrimitiveGeometryContext
  emit(const std::shared_ptr<SceneData> &scene,
       const Var<luisa::compute::CommittedHit> &hit,
       const Var<luisa::compute::Ray> &ray, Expr<float> ray_dP,
       Expr<float> ray_dD, Expr<float> ray_time,
       const Var<RenderKernelParameters> &parameters,
       const PartitionHitPayload *partition_hit = nullptr) const noexcept = 0;
};

[[nodiscard]] std::shared_ptr<const SurfacePrimitiveGeometryComponent>
make_surface_primitive_geometry_component(
    ScenePrimitiveStagePlan plan);

} // namespace psycles::render::detail
