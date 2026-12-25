#include "curve_primitive.h"

#include "../../../../world/geometry/curve_access.h"

#include <utility>

namespace psycles::render::detail {
namespace {

class BindlessCurvePrimitiveComponent final : public CurvePrimitiveComponent {

public:
  CurveSegmentMetadata
  emit_metadata(const std::shared_ptr<SceneData> &scene,
                Expr<std::uint32_t> instance_id,
                Expr<std::uint32_t> segment_id) const noexcept override {
    UInt resolved_instance_id = instance_id;
    UInt resolved_segment_id = segment_id;
    Var<InstanceGpu> instance =
        scene->instance_buffer->read(resolved_instance_id);
    Var<GeometryGpu> geometry =
        scene->geometry_buffer->read(instance.geometry_index);
    Var<CurveSegmentGpu> segment =
        scene->heap->buffer<CurveSegmentGpu>(geometry.bindless_base)
            .read(resolved_segment_id);
    return {.instance_id = std::move(resolved_instance_id),
            .segment_id = std::move(resolved_segment_id),
            .instance = std::move(instance),
            .geometry = std::move(geometry),
            .segment = std::move(segment)};
  }

  CurveControlPoints emit_control_points(
      const std::shared_ptr<SceneData> &scene,
      const CurveSegmentMetadata &metadata) const noexcept override {
    const auto cobj =
        primitive_source_object(metadata.instance_id, metadata.instance);
    return load_curve_control_points(
        scene, metadata.geometry.bindless_base, cobj,
        metadata.geometry.curve_subdivision_level, metadata.segment);
  }

  CurvePrimitiveContext
  emit(const std::shared_ptr<SceneData> &scene,
       Expr<std::uint32_t> instance_id,
       Expr<std::uint32_t> segment_id) const noexcept override {
    auto curve = emit_segment(scene, instance_id, segment_id);
    const auto curve_index = curve_segment_curve_index(curve.metadata.segment);
    UInt material_slot =
        primitive_material_slot(scene, curve.metadata.geometry, curve_index);
    // Cycles curve shader IDs do not carry SHADER_SMOOTH_NORMAL; ribbon
    // smoothing is reconstructed geometrically from u/v at the hit.
    auto material = bind_primitive(
        scene, curve.metadata.instance_id, curve.metadata.instance,
        curve.metadata.geometry, material_slot, false);
    UInt source_primitive_index =
        curve.metadata.geometry.source_primitive_offset + curve_index;
    return {.curve = std::move(curve),
            .material_slot = std::move(material_slot),
            .material = std::move(material),
            .source_primitive_index = std::move(source_primitive_index)};
  }
};

} // namespace

CurveSegmentContext CurvePrimitiveComponent::emit_segment(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> instance_id,
    Expr<std::uint32_t> segment_id) const noexcept {
  auto metadata = emit_metadata(scene, instance_id, segment_id);
  auto control_points = emit_control_points(scene, metadata);
  return {.metadata = std::move(metadata),
          .control_points = std::move(control_points)};
}

std::shared_ptr<const CurvePrimitiveComponent>
make_curve_primitive_component() {
  return std::make_shared<BindlessCurvePrimitiveComponent>();
}

} // namespace psycles::render::detail
