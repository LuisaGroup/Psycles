#include "path_kernel_curve_primitive.h"

#include "../render/shaders/context/shader_identity.h"
#include "../render/world/geometry/curve_intersection.h"
#include "path_kernel_primitive_material.h"

#include <psycles/luisa/cycles_svm.h>

#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

class BindlessCurvePrimitiveComponent final : public CurvePrimitiveComponent {

private:
  std::shared_ptr<const PrimitiveMaterialComponent> _material;

public:
  BindlessCurvePrimitiveComponent()
      : _material{make_primitive_material_component()} {}

  CurveSegmentMetadata
  emit_metadata(const std::shared_ptr<LuisaSceneData> &scene,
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
      const std::shared_ptr<LuisaSceneData> &scene,
      const CurveSegmentMetadata &metadata) const noexcept override {
    const auto cobj = select(
        metadata.instance_id, metadata.instance.cycles_object_index,
        metadata.instance.cycles_object_index !=
            cycles_shader_identity::invalid_index);
    return load_curve_control_points(
        scene, metadata.geometry.bindless_base, cobj,
        metadata.geometry.curve_subdivision_level, metadata.segment);
  }

  CurvePrimitiveContext
  emit(const std::shared_ptr<LuisaSceneData> &scene,
       Expr<std::uint32_t> instance_id,
       Expr<std::uint32_t> segment_id) const noexcept override {
    auto curve = emit_segment(scene, instance_id, segment_id);
    UInt material_slot = _material->curve_material_slot(
        scene, curve.metadata.geometry, curve.metadata.segment);
    // Cycles curve shader IDs do not carry SHADER_SMOOTH_NORMAL; ribbon
    // smoothing is reconstructed geometrically from u/v at the hit.
    auto material = _material->emit(
        scene, curve.metadata.instance_id, curve.metadata.instance,
        curve.metadata.geometry, material_slot, false);
    UInt cycles_primitive_index =
        curve.metadata.geometry.cycles_primitive_offset +
        curve_segment_curve_index(curve.metadata.segment);
    return {.curve = std::move(curve),
            .material_slot = std::move(material_slot),
            .material_binding = std::move(material.binding),
            .cycles_surface_shader = std::move(material.cycles_surface_shader),
            .cycles_object_index = std::move(material.cycles_object_index),
            .cycles_primitive_index = std::move(cycles_primitive_index),
            .has_volume = std::move(material.has_volume),
            .may_emit = std::move(material.may_emit),
            .has_transparent_shadow =
                std::move(material.has_transparent_shadow),
            .triangle_emission_sampling =
                std::move(material.triangle_emission_sampling)};
  }
};

} // namespace

CurveSegmentContext CurvePrimitiveComponent::emit_segment(
    const std::shared_ptr<LuisaSceneData> &scene,
    Expr<std::uint32_t> instance_id,
    Expr<std::uint32_t> segment_id) const noexcept {
  auto metadata = emit_metadata(scene, instance_id, segment_id);
  auto control_points = emit_control_points(scene, metadata);
  return {.metadata = std::move(metadata),
          .control_points = std::move(control_points)};
}

VolumeStackEntry CurvePrimitiveContext::volume_stack_entry() const noexcept {
  const auto valid = has_volume & ((material_binding.cycles_shader_index !=
                                    cycles_shader_identity::invalid_index) |
                                   (material_binding.material_identity !=
                                    cycles_shader_identity::invalid_index));
  return {.object = cycles_object_index,
          .shader = cycles_surface_shader,
          .surface_tag = material_binding.surface_tag,
          .parameter_block = material_binding.parameter_block,
          .instance_id = curve.metadata.instance_id,
          .sample_method = material_binding.volume_sampling,
          .valid = valid};
}

std::optional<CurveNormalKeys> load_curve_normals(
    const std::shared_ptr<LuisaSceneData> &scene,
    Expr<std::uint32_t> bindless_base, Expr<std::uint32_t> tag,
    const Var<CurveSegmentGpu> &segment) noexcept {
  if (!(scene->curve_models & curve_oriented_strips)) { return std::nullopt; }
  CurveNormalKeys n{};
  $if((tag & curve_oriented_flag) != 0u) {
    const auto buf = scene->heap->buffer<luisa::float4>(bindless_base + curve_orientation_slot);
    n.before = buf.read(curve_segment_key_before(segment));
    n.begin = buf.read(segment.key_begin);
    n.end = buf.read(curve_segment_key_end(segment));
    n.after = buf.read(curve_segment_key_after(segment));
  };
  return n;
}

CurveControlPoints load_curve_control_points(
    const std::shared_ptr<LuisaSceneData> &scene,
    Expr<std::uint32_t> bindless_base,
    Expr<std::uint32_t> cycles_object_index, Expr<std::uint32_t> tag,
    const Var<CurveSegmentGpu> &segment) noexcept {
  const auto key_before = curve_segment_key_before(segment);
  const auto key_end = curve_segment_key_end(segment);
  const auto key_after = curve_segment_key_after(segment);
  if (scene != nullptr && scene->cycles_svm != nullptr &&
      scene->cycles_svm->geometry != nullptr &&
      scene->cycles_svm->objects != nullptr) {
    const auto pos_offset =
        scene->cycles_svm->objects->read_object(cycles_object_index)
            .position_offset.cast<luisa::uint>();
    const auto load_key = [&](Expr<luisa::uint> k) noexcept -> Float4 {
      const auto p =
          scene->cycles_svm->geometry->curve_key_buffer.read(pos_offset + k);
      return make_float4(p.x, p.y, p.z, p.w);
    };
    return {.before = load_key(key_before),
            .begin = load_key(segment.key_begin),
            .end = load_key(key_end),
            .after = load_key(key_after),
            .orientation = load_curve_normals(scene, bindless_base, tag, segment)};
  }
  const auto keys = scene->heap->buffer<luisa::float4>(bindless_base + 1u);
  return {.before = keys.read(key_before),
          .begin = keys.read(segment.key_begin),
          .end = keys.read(key_end),
          .after = keys.read(key_after),
          .orientation = load_curve_normals(scene, bindless_base, tag, segment)};
}

std::shared_ptr<const CurvePrimitiveComponent>
make_curve_primitive_component() {
  return std::make_shared<BindlessCurvePrimitiveComponent>();
}

} // namespace psycles::luisa_backend::detail
