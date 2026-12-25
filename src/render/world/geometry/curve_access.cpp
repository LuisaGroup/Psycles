#include "curve_access.h"
#include "curve_intersection.h"

#include <psycles/render/shaders/context/shader.h>

namespace psycles::render::detail {

std::optional<CurveNormalKeys> load_curve_normals(
    const std::shared_ptr<SceneData> &scene,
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
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> bindless_base,
    Expr<std::uint32_t> source_object_index, Expr<std::uint32_t> tag,
    const Var<CurveSegmentGpu> &segment) noexcept {
  const auto key_before = curve_segment_key_before(segment);
  const auto key_end = curve_segment_key_end(segment);
  const auto key_after = curve_segment_key_after(segment);
  if (scene != nullptr && scene->shader_runtime != nullptr &&
      scene->shader_runtime->geometry != nullptr &&
      scene->shader_runtime->objects != nullptr) {
    const auto pos_offset =
        scene->shader_runtime->objects->read_object(source_object_index)
            .position_offset.cast<luisa::uint>();
    const auto load_key = [&](Expr<luisa::uint> k) noexcept -> Float4 {
      const auto p =
          scene->shader_runtime->geometry->curve_key_buffer.read(pos_offset + k);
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

} // namespace psycles::render::detail
