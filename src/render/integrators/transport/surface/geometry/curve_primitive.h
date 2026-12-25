#pragma once

#include "../../../../world/geometry/curve_ribbon_component.h"
#include "binding.h"

#include <memory>

namespace psycles::render::detail {

struct CurveSegmentMetadata {
  UInt instance_id;
  UInt segment_id;
  Var<InstanceGpu> instance;
  Var<GeometryGpu> geometry;
  Var<CurveSegmentGpu> segment;
};

struct CurveSegmentContext {
  CurveSegmentMetadata metadata;
  CurveControlPoints control_points;
};

struct CurvePrimitiveContext {
  CurveSegmentContext curve;
  UInt material_slot;
  PrimitiveBinding material;
  UInt source_primitive_index;

  [[nodiscard]] VolumeStackEntry volume_stack_entry() const noexcept {
    return material.volume_stack_entry(curve.metadata.instance_id);
  }
};

// Curves use a segment AABB as the acceleration primitive while Cycles uses
// the containing curve as its shading and self-intersection primitive. This
// component is the single typed mapping between those two address spaces.
class CurvePrimitiveComponent {

public:
  virtual ~CurvePrimitiveComponent() noexcept = default;

  // Candidate identity is substantially cheaper than exact ribbon geometry.
  // Keeping these stages explicit lets traversal reject self/light candidates
  // before loading four control points and evaluating the ribbon polynomial.
  [[nodiscard]] virtual CurveSegmentMetadata
  emit_metadata(const std::shared_ptr<SceneData> &scene,
                Expr<std::uint32_t> instance_id,
                Expr<std::uint32_t> segment_id) const noexcept = 0;

  [[nodiscard]] virtual CurveControlPoints
  emit_control_points(const std::shared_ptr<SceneData> &scene,
                      const CurveSegmentMetadata &metadata) const noexcept = 0;

  [[nodiscard]] CurveSegmentContext
  emit_segment(const std::shared_ptr<SceneData> &scene,
               Expr<std::uint32_t> instance_id,
               Expr<std::uint32_t> segment_id) const noexcept;

  [[nodiscard]] virtual CurvePrimitiveContext
  emit(const std::shared_ptr<SceneData> &scene,
       Expr<std::uint32_t> instance_id,
       Expr<std::uint32_t> segment_id) const noexcept = 0;
};

[[nodiscard]] std::optional<CurveNormalKeys> load_curve_normals(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> bindless_base, Expr<std::uint32_t> tag,
    const Var<CurveSegmentGpu> &segment) noexcept;

[[nodiscard]] CurveControlPoints load_curve_control_points(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> bindless_base,
    Expr<std::uint32_t> source_object_index, Expr<std::uint32_t> tag,
    const Var<CurveSegmentGpu> &segment) noexcept;

[[nodiscard]] std::shared_ptr<const CurvePrimitiveComponent>
make_curve_primitive_component();

} // namespace psycles::render::detail
