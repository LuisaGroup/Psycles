/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "../context/evaluation.h"
#include "../context/transform.h"
#include <psycles/platform/vector_math.h>

#include <psycles/platform/transform.h>
#include <psycles/render/lights/portal.h>

#include <bit>

#include <luisa/dsl/sugar.h>

#define PSYCLES_SVM_CASE(node) \
  $case(static_cast<std::uint32_t>(node))

namespace psycles::render::shaders::detail {

using namespace luisa::compute;
using namespace compiler::svm;

namespace {

using platform::vector_math::is_zero;

[[nodiscard]] Float3 safe_normalize_or(
    Expr<luisa::float3> value, Expr<luisa::float3> fallback) noexcept {
  const auto normalized = platform::vector_math::normalize_with_length_floor(value);
  return select(normalized, fallback, is_zero(normalized));
}

[[nodiscard]] Dual3 shading_position(const ShaderData &shader_data) noexcept {
  return {.val = shader_data.P,
          .dx = shader_data.dPdu * shader_data.du.dx +
                shader_data.dPdv * shader_data.dv.dx,
          .dy = shader_data.dPdu * shader_data.du.dy +
                shader_data.dPdv * shader_data.dv.dy};
}

[[nodiscard]] Dual3 shading_incoming(const ShaderData &shader_data) noexcept {
  const auto differential =
      differential_from_compact(shader_data.wi, shader_data.dI);
  return {.val = shader_data.wi,
          .dx = differential.dx,
          .dy = differential.dy};
}

[[nodiscard]] Float3 camera_position(
    const TransformState &transform_state) noexcept {
  return transform_state.camera_to_world[3u].xyz();
}

[[nodiscard]] Float3 texco_camera(const TransformState &transform_state,
                                  const ShaderData &shader_data,
                                  Expr<luisa::float3> position) noexcept {
  Float3 data = position;
  $if(shader_data.object == object_none) {
    data += camera_position(transform_state);
  };
  return platform::transform::point(transform_state.world_to_camera, data);
}

[[nodiscard]] Dual3 texco_camera(const TransformState &transform_state,
                                 const ShaderData &shader_data,
                                 const Dual3 &position) noexcept {
  Dual3 data{.val = position.val, .dx = position.dx, .dy = position.dy};
  $if(shader_data.object == object_none) {
    data.val += camera_position(transform_state);
  };
  return transform_point(transform_state.world_to_camera, data);
}

[[nodiscard]] Float3 texco_reflection(
    const ShaderData &shader_data) noexcept {
  Float3 data = shader_data.wi;
  $if(shader_data.object != object_none) {
    data = -reflect(data, shader_data.N);
  };
  return data;
}

[[nodiscard]] Dual3 texco_reflection_derivative(
    const ShaderData &shader_data) noexcept {
  auto data = shading_incoming(shader_data);
  $if(shader_data.object != object_none) {
    data.val = -reflect(data.val, shader_data.N);
    data.dx = -reflect(data.dx, shader_data.N);
    data.dy = -reflect(data.dy, shader_data.N);
  };
  return data;
}

[[nodiscard]] Int motion_normal_step_offset(
    const KernelGlobals &kernel_globals,
    const ShaderData &shader_data,
    Expr<std::int32_t> step,
    Expr<std::int32_t> num_steps) noexcept {
  Int offset = kernel_globals.object_normal_offset(shader_data.object);
  const Int center_step = (num_steps - 1) / 2;
  $if(step != center_step) {
    Int storage_step = step;
    $if(storage_step < center_step) { storage_step += 1; };
    const Int stride = select(
        kernel_globals.object_num_vertices(shader_data.object),
        kernel_globals.object_num_primitives(shader_data.object) * 3,
        (shader_data.object_flag &
         shader_data_object_has_corner_normals) != 0u);
    offset += storage_step * stride;
  };
  return offset;
}

[[nodiscard]] TriangleNormals motion_normals_at_step(
    const KernelGlobals &kernel_globals,
    const ShaderData &shader_data,
    Expr<std::int32_t> step,
    Expr<std::int32_t> num_steps) noexcept {
  UInt i0;
  UInt i1;
  UInt i2;
  $if((shader_data.object_flag &
       shader_data_object_has_corner_normals) != 0u) {
    i0 = shader_data.prim * 3u;
    i1 = i0 + 1u;
    i2 = i0 + 2u;
  }
  $else {
    const auto indices =
        kernel_globals.triangle_vertex_indices(shader_data.prim);
    i0 = indices.x;
    i1 = indices.y;
    i2 = indices.z;
  };
  const auto offset = motion_normal_step_offset(
      kernel_globals, shader_data, step, num_steps);
  return {
      .n0 = decode_packed_normal(
          kernel_globals.attribute_normal(offset + i0.cast<std::int32_t>())),
      .n1 = decode_packed_normal(
          kernel_globals.attribute_normal(offset + i1.cast<std::int32_t>())),
      .n2 = decode_packed_normal(
          kernel_globals.attribute_normal(offset + i2.cast<std::int32_t>()))};
}

[[nodiscard]] TriangleNormals motion_triangle_normals(
    const KernelGlobals &kernel_globals,
    const ShaderData &shader_data) noexcept {
  const Int num_steps = kernel_globals
                            .object_num_geom_steps(shader_data.object)
                            .cast<std::int32_t>();
  const Int max_step = num_steps - 1;
  const Int step = min((shader_data.time * max_step.cast<float>())
                           .cast<std::int32_t>(),
                       max_step - 1);
  const Float t = shader_data.time * max_step.cast<float>() -
                  step.cast<float>();
  const auto current =
      motion_normals_at_step(kernel_globals, shader_data, step, num_steps);
  const auto next =
      motion_normals_at_step(kernel_globals, shader_data, step + 1, num_steps);
  return {
      .n0 = platform::vector_math::normalize_unchecked((1.0f - t) * current.n0 + t * next.n0),
      .n1 = platform::vector_math::normalize_unchecked((1.0f - t) * current.n1 + t * next.n1),
      .n2 = platform::vector_math::normalize_unchecked((1.0f - t) * current.n2 + t * next.n2)};
}

[[nodiscard]] Float3 interpolate_normal(
    const TriangleNormals &normal, Expr<float> u, Expr<float> v,
    Expr<luisa::float3> fallback) noexcept {
  return safe_normalize_or((1.0f - u - v) * normal.n0 + u * normal.n1 +
                               v * normal.n2,
                           fallback);
}

[[nodiscard]] constexpr bool has_texco(std::uint32_t mask,
                                       NodeTexCoord coord) noexcept {
  return (mask & (1u << static_cast<std::uint32_t>(coord))) != 0u;
}

[[nodiscard]] Dual3 smooth_normal(
    const KernelGlobals &kernel_globals,
    const TransformState &transform_state,
    const ShaderData &shader_data,
    bool object_motion_enabled) noexcept {
  Dual3 result{.val = shader_data.N,
               .dx = make_float3(0.0f),
               .dy = make_float3(0.0f)};
  const Bool smooth_triangle =
      ((shader_data.type & primitive_triangle) != 0u) &
      ((shader_data.shader & shader_smooth_normal) != 0u);
  $if(smooth_triangle) {
    TriangleNormals normal;
    if (object_motion_enabled) {
      $if(shader_data.type == primitive_triangle) {
        normal = triangle_normals(kernel_globals, shader_data);
      }
      $else {
        normal = motion_triangle_normals(kernel_globals, shader_data);
      };
    } else {
      normal = triangle_normals(kernel_globals, shader_data);
    }
    auto center = interpolate_normal(normal, shader_data.u, shader_data.v,
                                     shader_data.Ng);
    auto x = interpolate_normal(normal, shader_data.u + shader_data.du.dx,
                                shader_data.v + shader_data.dv.dx,
                                shader_data.Ng);
    auto y = interpolate_normal(normal, shader_data.u + shader_data.du.dy,
                                shader_data.v + shader_data.dv.dy,
                                shader_data.Ng);
    $if((shader_data.flag & shader_data_backfacing) != 0u) {
      center = -center;
      x = -x;
      y = -y;
    };
    $if((shader_data.object_flag &
         shader_data_object_transform_applied) != 0u) {
      object_inverse_normal_transform(center, transform_state, shader_data,
                                      object_motion_enabled);
      object_inverse_normal_transform(x, transform_state, shader_data,
                                      object_motion_enabled);
      object_inverse_normal_transform(y, transform_state, shader_data,
                                      object_motion_enabled);
    };
    result.val = center;
    result.dx = x - center;
    result.dy = y - center;
  }
  $else {
    object_inverse_normal_transform(result.val, transform_state, shader_data,
                                    object_motion_enabled);
  };
  return result;
}

[[nodiscard]] Float4x4 generated_transform(
    const KernelGlobals &kernel_globals,
    const AttributeDescriptor &descriptor) noexcept {
  const auto x = kernel_globals.attribute_float4(descriptor.offset);
  const auto y = kernel_globals.attribute_float4(descriptor.offset + 1);
  const auto z = kernel_globals.attribute_float4(descriptor.offset + 2);
  return transform_from_rows(x, y, z);
}

[[nodiscard]] Float3 volume_normalized_position(
    const KernelGlobals &kernel_globals,
    const ShaderData &shader_data,
    Expr<luisa::float3> position) noexcept {
  const auto descriptor = find_attribute(
      kernel_globals, shader_data,
      static_cast<luisa::ulong>(ATTR_STD_GENERATED_TRANSFORM));
  Float3 result = kernel_globals.object_inverse_position_transform_if_object(
      shader_data, position);
  $if(descriptor.offset !=
      static_cast<std::int32_t>(ATTR_STD_NOT_FOUND)) {
    result = platform::transform::point(
        generated_transform(kernel_globals, descriptor), result);
  };
  return result;
}

[[nodiscard]] Dual3 volume_normalized_position(
    const KernelGlobals &kernel_globals,
    const ShaderData &shader_data,
    const Dual3 &position) noexcept {
  const auto descriptor = find_attribute(
      kernel_globals, shader_data,
      static_cast<luisa::ulong>(ATTR_STD_GENERATED_TRANSFORM));
  auto result =
      kernel_globals.object_inverse_position_transform_if_object_derivative(
          shader_data, position);
  $if(descriptor.offset !=
      static_cast<std::int32_t>(ATTR_STD_NOT_FOUND)) {
    result = transform_point(generated_transform(kernel_globals, descriptor),
                             result);
  };
  return result;
}

[[nodiscard]] Float3 dupli_generated(
    const KernelGlobals &kernel_globals,
    const ShaderData &shader_data) noexcept {
  Float3 result = make_float3(0.0f);
  $if(shader_data.object != object_none) {
    result = kernel_globals.object_dupli_generated(shader_data.object);
  };
  return result;
}

[[nodiscard]] Float3 dupli_uv(const KernelGlobals &kernel_globals,
                              const ShaderData &shader_data) noexcept {
  Float3 result = make_float3(0.0f);
  $if(shader_data.object != object_none) {
    result = kernel_globals.object_dupli_uv(shader_data.object);
  };
  return result;
}

[[nodiscard]] Float3 portal_mask(Cursor &cursor, const ShaderData &sd) noexcept {
  const auto matrix = packed_transform(cursor);
  // The global proposal covers all portal directions. The actual light and
  // background evaluations below both use their own ray origins.
  if (sd.background_importance_bake) { return make_float3(1.0f); }
  const auto origin = platform::transform::point(matrix, sd.ray_P);
  const auto direction = platform::transform::direction(matrix, sd.P);
  return make_float3(select(0.0f, 1.0f,
      psycles::render::lights::environment_portal_visible(origin, direction)));
}

[[nodiscard]] Float3 evaluate_plain_case(
    NodeTexCoord coord, Cursor &cursor, const KernelGlobals &kernel_globals,
    const TransformState &transform_state, const ShaderData &shader_data,
    const PathState &path_state, bool volume_enabled,
    bool object_motion_enabled) noexcept {
  switch (coord) {
  case NODE_TEXCO_OBJECT:
    return kernel_globals.object_inverse_position_transform_if_object(
        shader_data, shader_data.P);
  case NODE_TEXCO_PORTAL_MASK:
    return portal_mask(cursor, shader_data);
  case NODE_TEXCO_OBJECT_WITH_TRANSFORM:
    return platform::transform::point(packed_transform(cursor), shader_data.P);
  case NODE_TEXCO_NORMAL: {
    Float3 data = shader_data.N;
    object_inverse_normal_transform(data, transform_state, shader_data,
                                    object_motion_enabled);
    return data;
  }
  case NODE_TEXCO_CAMERA:
    return texco_camera(transform_state, shader_data, shader_data.P);
  case NODE_TEXCO_WINDOW: {
    const Bool orthographic_background_camera =
        ((path_state.visibility & path_ray_visibility_camera) != 0u) &
        (shader_data.object == object_none) &
        (kernel_globals.camera_type() == camera_orthographic);
    Float3 data = kernel_globals.camera_world_to_ndc(
        shader_data, select(shader_data.P, shader_data.ray_P,
                            orthographic_background_camera));
    data.z = 0.0f;
    return data;
  }
  case NODE_TEXCO_REFLECTION:
    return texco_reflection(shader_data);
  case NODE_TEXCO_DUPLI_GENERATED:
    return dupli_generated(kernel_globals, shader_data);
  case NODE_TEXCO_DUPLI_UV:
    return dupli_uv(kernel_globals, shader_data);
  case NODE_TEXCO_VOLUME_GENERATED: {
    Float3 data = shader_data.P;
    if (volume_enabled) {
      $if(shader_data.object != object_none) {
        data = volume_normalized_position(kernel_globals, shader_data, data);
      };
    }
    return data;
  }
  }
  return make_float3(0.0f);
}

[[nodiscard]] Float3 evaluate_plain(
    Cursor &cursor, Expr<std::uint32_t> type,
    const KernelGlobals &kernel_globals,
    const TransformState &transform_state,
    const ShaderData &shader_data,
    const PathState &path_state,
    bool volume_enabled,
    bool object_motion_enabled,
    std::uint32_t tex_coord_mask) noexcept {
  constexpr NodeTexCoord all_coords[] = {
      NODE_TEXCO_OBJECT,          NODE_TEXCO_OBJECT_WITH_TRANSFORM,
      NODE_TEXCO_NORMAL,          NODE_TEXCO_CAMERA,
      NODE_TEXCO_WINDOW,          NODE_TEXCO_REFLECTION,
      NODE_TEXCO_DUPLI_GENERATED, NODE_TEXCO_DUPLI_UV,
      NODE_TEXCO_VOLUME_GENERATED, NODE_TEXCO_PORTAL_MASK};
  if (tex_coord_mask != ~0u && std::has_single_bit(tex_coord_mask)) {
    for (const auto coord : all_coords) {
      if (has_texco(tex_coord_mask, coord)) {
        return evaluate_plain_case(coord, cursor, kernel_globals,
                                   transform_state, shader_data, path_state,
                                   volume_enabled, object_motion_enabled);
      }
    }
    return make_float3(0.0f);
  }
  Float3 data = make_float3(0.0f);
  $switch(type) {
    for (const auto coord : all_coords) {
      if (has_texco(tex_coord_mask, coord)) {
        PSYCLES_SVM_CASE(coord) {
          data = evaluate_plain_case(coord, cursor, kernel_globals,
                                     transform_state, shader_data, path_state,
                                     volume_enabled, object_motion_enabled);
        };
      }
    }
    $default { data = make_float3(0.0f); };
  };
  return data;
}

[[nodiscard]] Dual3 evaluate_derivative_case(
    NodeTexCoord coord, Cursor &cursor, const KernelGlobals &kernel_globals,
    const TransformState &transform_state, const ShaderData &shader_data,
    const PathState &path_state, bool volume_enabled,
    bool object_motion_enabled) noexcept {
  Dual3 data{.val = make_float3(0.0f),
             .dx = make_float3(0.0f),
             .dy = make_float3(0.0f)};
  switch (coord) {
  case NODE_TEXCO_OBJECT:
    return kernel_globals.object_inverse_position_transform_if_object_derivative(
        shader_data, shading_position(shader_data));
  case NODE_TEXCO_PORTAL_MASK:
    data.val = portal_mask(cursor, shader_data);
    return data;
  case NODE_TEXCO_OBJECT_WITH_TRANSFORM:
    return transform_point(packed_transform(cursor),
                           shading_position(shader_data));
  case NODE_TEXCO_NORMAL:
    return smooth_normal(kernel_globals, transform_state, shader_data,
                         object_motion_enabled);
  case NODE_TEXCO_CAMERA:
    return texco_camera(transform_state, shader_data,
                        shading_position(shader_data));
  case NODE_TEXCO_WINDOW: {
    const Bool orthographic_background_camera =
        ((path_state.visibility & path_ray_visibility_camera) != 0u) &
        (shader_data.object == object_none) &
        (kernel_globals.camera_type() == camera_orthographic);
    $if(orthographic_background_camera) {
      data.val =
          kernel_globals.camera_world_to_ndc(shader_data, shader_data.ray_P);
    }
    $else {
      data.val = kernel_globals.camera_world_to_ndc(shader_data, shader_data.P);
      data.dx = make_float3(1.0f / kernel_globals.camera_width(), 0.0f, 0.0f);
      data.dy = make_float3(0.0f, 1.0f / kernel_globals.camera_height(), 0.0f);
    };
    data.val.z = 0.0f;
    return data;
  }
  case NODE_TEXCO_REFLECTION:
    return texco_reflection_derivative(shader_data);
  case NODE_TEXCO_DUPLI_GENERATED:
    data.val = dupli_generated(kernel_globals, shader_data);
    return data;
  case NODE_TEXCO_DUPLI_UV:
    data.val = dupli_uv(kernel_globals, shader_data);
    return data;
  case NODE_TEXCO_VOLUME_GENERATED:
    data = shading_position(shader_data);
    if (volume_enabled) {
      $if(shader_data.object != object_none) {
        data = volume_normalized_position(kernel_globals, shader_data, data);
      };
    }
    return data;
  }
  return data;
}

[[nodiscard]] Dual3 evaluate_derivative(
    Cursor &cursor, Expr<std::uint32_t> type,
    const KernelGlobals &kernel_globals,
    const TransformState &transform_state,
    const ShaderData &shader_data,
    const PathState &path_state,
    bool volume_enabled,
    bool object_motion_enabled,
    std::uint32_t tex_coord_mask) noexcept {
  constexpr NodeTexCoord all_coords[] = {
      NODE_TEXCO_OBJECT,          NODE_TEXCO_OBJECT_WITH_TRANSFORM,
      NODE_TEXCO_NORMAL,          NODE_TEXCO_CAMERA,
      NODE_TEXCO_WINDOW,          NODE_TEXCO_REFLECTION,
      NODE_TEXCO_DUPLI_GENERATED, NODE_TEXCO_DUPLI_UV,
      NODE_TEXCO_VOLUME_GENERATED, NODE_TEXCO_PORTAL_MASK};
  if (tex_coord_mask != ~0u && std::has_single_bit(tex_coord_mask)) {
    for (const auto coord : all_coords) {
      if (has_texco(tex_coord_mask, coord)) {
        return evaluate_derivative_case(
            coord, cursor, kernel_globals, transform_state, shader_data,
            path_state, volume_enabled, object_motion_enabled);
      }
    }
    return {.val = make_float3(0.0f),
            .dx = make_float3(0.0f),
            .dy = make_float3(0.0f)};
  }
  Dual3 data{.val = make_float3(0.0f),
             .dx = make_float3(0.0f),
             .dy = make_float3(0.0f)};
  $switch(type) {
    for (const auto coord : all_coords) {
      if (has_texco(tex_coord_mask, coord)) {
        PSYCLES_SVM_CASE(coord) {
          data = evaluate_derivative_case(
              coord, cursor, kernel_globals, transform_state, shader_data,
              path_state, volume_enabled, object_motion_enabled);
        };
      }
    }
    $default {
      data.val = make_float3(0.0f);
      data.dx = make_float3(0.0f);
      data.dy = make_float3(0.0f);
    };
  };
  return data;
}

} // namespace

void node_tex_coord(Cursor &cursor, Stack &stack,
                    const KernelGlobals &kernel_globals,
                    const TransformState &transform_state,
                    const ShaderData &shader_data,
                    const PathState &path_state,
                    bool use_derivatives,
                    bool volume_enabled,
                    bool object_motion_enabled,
                    std::uint32_t tex_coord_mask) noexcept {
  const auto packed = cursor.word();
  const auto type = cursor.byte(packed, 0u);
  const auto bump_offset = cursor.byte(packed, 1u);
  const auto store_derivatives = cursor.byte(packed, 2u);
  const auto output_offset = cursor.byte(packed, 3u);
  const auto bump_filter_width = cursor.floating();

  if (use_derivatives) {
    auto data = evaluate_derivative(
        cursor, type, kernel_globals, transform_state, shader_data, path_state,
        volume_enabled, object_motion_enabled, tex_coord_mask);
    if (const auto cbo = platform::try_const_uint(bump_offset)) {
      if (*cbo == static_cast<std::uint32_t>(NODE_BUMP_OFFSET_DX)) {
        data.val += data.dx * bump_filter_width;
      } else if (*cbo == static_cast<std::uint32_t>(NODE_BUMP_OFFSET_DY)) {
        data.val += data.dy * bump_filter_width;
      }
    } else {
      $if(bump_offset == static_cast<std::uint32_t>(NODE_BUMP_OFFSET_DX)) {
        data.val += data.dx * bump_filter_width;
      }
      $elif(bump_offset == static_cast<std::uint32_t>(NODE_BUMP_OFFSET_DY)) {
        data.val += data.dy * bump_filter_width;
      };
    }
    if (has_texco(tex_coord_mask, NODE_TEXCO_NORMAL)) {
      if (tex_coord_mask ==
          (1u << static_cast<std::uint32_t>(NODE_TEXCO_NORMAL))) {
        data = safe_normalize_dual(data);
      } else {
        $if(type == static_cast<std::uint32_t>(NODE_TEXCO_NORMAL)) {
          data = safe_normalize_dual(data);
        };
      }
    }
    if (const auto csd = platform::try_const_uint(store_derivatives)) {
      if (*csd != 0u) {
        stack_store_dual3(stack, output_offset, data);
      } else {
        stack_store_float3(stack, output_offset, data.val);
      }
    } else {
      $if(store_derivatives != 0u) {
        stack_store_dual3(stack, output_offset, data);
      }
      $else { stack_store_float3(stack, output_offset, data.val); };
    }
  } else {
    stack_store_float3(
        stack, output_offset,
        evaluate_plain(cursor, type, kernel_globals, transform_state,
                       shader_data, path_state, volume_enabled,
                       object_motion_enabled, tex_coord_mask));
  }
}

} // namespace psycles::render::shaders::detail

#undef PSYCLES_SVM_CASE
