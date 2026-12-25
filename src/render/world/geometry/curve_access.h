#pragma once

#include "../scene_data.h"
#include "curve_ribbon_component.h"

namespace psycles::render::detail {

[[nodiscard]] std::optional<CurveNormalKeys> load_curve_normals(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> bindless_base, Expr<std::uint32_t> tag,
    const Var<CurveSegmentGpu> &segment) noexcept;

[[nodiscard]] CurveControlPoints load_curve_control_points(
    const std::shared_ptr<SceneData> &scene,
    Expr<std::uint32_t> bindless_base,
    Expr<std::uint32_t> source_object_index, Expr<std::uint32_t> tag,
    const Var<CurveSegmentGpu> &segment) noexcept;

} // namespace psycles::render::detail
