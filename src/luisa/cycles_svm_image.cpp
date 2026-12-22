/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "cycles_svm_internal.h"

#include "surface_image_sampling.h"

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::cycles_svm::detail {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

namespace {

constexpr auto pi = 3.14159265358979323846f;
constexpr auto inverse_pi = 1.0f / pi;
constexpr auto inverse_two_pi = 0.5f / pi;

[[nodiscard]] Bool is_zero(Expr<luisa::float3> value) noexcept {
  return (value.x == 0.0f) & (value.y == 0.0f) & (value.z == 0.0f);
}

[[nodiscard]] Dual3 load_coordinate(Stack &stack,
                                    Expr<std::uint32_t> offset,
                                    bool use_derivatives) noexcept {
  Dual3 result{.val = stack_load_float3(stack, offset),
               .dx = make_float3(0.0f),
               .dy = make_float3(0.0f)};
  if (use_derivatives) {
    result.dx = stack_load_float3(stack, stack_offset_add(offset, 3u));
    result.dy = stack_load_float3(stack, stack_offset_add(offset, 6u));
  }
  return result;
}

[[nodiscard]] Dual1 component(const Dual3 &value,
                              std::uint32_t index) noexcept {
  if (index == 0u) {
    return {.val = value.val.x, .dx = value.dx.x, .dy = value.dy.x};
  }
  if (index == 1u) {
    return {.val = value.val.y, .dx = value.dx.y, .dy = value.dy.y};
  }
  return {.val = value.val.z, .dx = value.dx.z, .dy = value.dy.z};
}

[[nodiscard]] Dual1 add(const Dual1 &lhs, const Dual1 &rhs) noexcept {
  return {.val = lhs.val + rhs.val,
          .dx = lhs.dx + rhs.dx,
          .dy = lhs.dy + rhs.dy};
}

[[nodiscard]] Dual1 add(const Dual1 &value, float scalar) noexcept {
  return {.val = value.val + scalar, .dx = value.dx, .dy = value.dy};
}

[[nodiscard]] Dual1 subtract(const Dual1 &lhs,
                             const Dual1 &rhs) noexcept {
  return {.val = lhs.val - rhs.val,
          .dx = lhs.dx - rhs.dx,
          .dy = lhs.dy - rhs.dy};
}

[[nodiscard]] Dual1 scale(const Dual1 &value, float scalar) noexcept {
  return {.val = value.val * scalar,
          .dx = value.dx * scalar,
          .dy = value.dy * scalar};
}

[[nodiscard]] Dual1 multiply(const Dual1 &lhs,
                             const Dual1 &rhs) noexcept {
  return {.val = lhs.val * rhs.val,
          .dx = lhs.dx * rhs.val + lhs.val * rhs.dx,
          .dy = lhs.dy * rhs.val + lhs.val * rhs.dy};
}

[[nodiscard]] Dual1 divide(const Dual1 &lhs, const Dual1 &rhs) noexcept {
  const auto inverse = 1.0f / rhs.val;
  const auto value = lhs.val * inverse;
  return {.val = value,
          .dx = (lhs.dx - value * rhs.dx) * inverse,
          .dy = (lhs.dy - value * rhs.dy) * inverse};
}

[[nodiscard]] Dual1 inverse_sqrt(const Dual1 &value) noexcept {
  const auto result = rsqrt(value.val);
  // Cycles dual inversesqrt uses safe_divide for df/du. This is observable at
  // mirror-ball poles as a finite/invalid derivative distinction, not merely
  // a last-bit arithmetic choice.
  const auto derivative = select(
      0.0f, -0.5f * result / value.val, value.val != 0.0f);
  return {.val = result,
          .dx = derivative * value.dx,
          .dy = derivative * value.dy};
}

[[nodiscard]] Dual1 square_root(const Dual1 &value) noexcept {
  const auto result = sqrt(value.val);
  const auto derivative = 0.5f / result;
  return {.val = result,
          .dx = derivative * value.dx,
          .dy = derivative * value.dy};
}

[[nodiscard]] Dual1 safe_square_root(const Dual1 &value) noexcept {
  const auto result = sqrt(value.val);
  const auto derivative = select(0.0f, 0.5f / result, result > 0.0f);
  return {.val = result,
          .dx = derivative * value.dx,
          .dy = derivative * value.dy};
}

[[nodiscard]] Dual1 atan2_dual(const Dual1 &y, const Dual1 &x) noexcept {
  const auto denominator = x.val * x.val + y.val * y.val;
  const auto nonzero = denominator != 0.0f;
  const auto inverse = select(0.0f, 1.0f / denominator, nonzero);
  Float value = 0.0f;
  $if(nonzero) { value = atan2(y.val, x.val); };
  const auto derivative_x = -y.val * inverse;
  const auto derivative_y = x.val * inverse;
  return {.val = value,
          .dx = derivative_x * x.dx + derivative_y * y.dx,
          .dy = derivative_x * x.dy + derivative_y * y.dy};
}

[[nodiscard]] Dual1 select_dual(Bool condition,
                                const Dual1 &when_true,
                                const Dual1 &when_false) noexcept {
  return {.val = select(when_false.val, when_true.val, condition),
          .dx = select(when_false.dx, when_true.dx, condition),
          .dy = select(when_false.dy, when_true.dy, condition)};
}

[[nodiscard]] Dual2 make_dual2(const Dual1 &x, const Dual1 &y) noexcept {
  return {.val = make_float2(x.val, y.val),
          .dx = make_float2(x.dx, y.dx),
          .dy = make_float2(x.dy, y.dy)};
}

[[nodiscard]] Dual3 remap_square(const Dual3 &coordinate) noexcept {
  return {.val = (coordinate.val - 0.5f) * 2.0f,
          .dx = coordinate.dx * 2.0f,
          .dy = coordinate.dy * 2.0f};
}

[[nodiscard]] Float compatible_atan2(Float y, Float x) noexcept {
  Float result = 0.0f;
  $if((x != 0.0f) | (y != 0.0f)) { result = atan2(y, x); };
  return result;
}

[[nodiscard]] Float2 map_to_sphere(Float3 coordinate) noexcept {
  const auto l = dot(coordinate, coordinate);
  Float2 result = make_float2(0.0f);
  $if(l > 0.0f) {
    const auto u =
        0.5f - compatible_atan2(coordinate.x, coordinate.y) * inverse_two_pi;
    const auto radial = sqrt(coordinate.x * coordinate.x +
                             coordinate.y * coordinate.y);
    const auto v = 1.0f - atan2(radial, coordinate.z) * inverse_pi;
    result = make_float2(u, v);
  };
  return result;
}

[[nodiscard]] Dual2 map_to_sphere(const Dual3 &coordinate) noexcept {
  const auto l = dot(coordinate.val, coordinate.val);
  Dual1 u{.val = 0.0f, .dx = 0.0f, .dy = 0.0f};
  Dual1 v{.val = 0.0f, .dx = 0.0f, .dy = 0.0f};
  $if(l > 0.0f) {
    const auto x = component(coordinate, 0u);
    const auto y = component(coordinate, 1u);
    const auto z = component(coordinate, 2u);
    u = add(scale(atan2_dual(x, y), -inverse_two_pi), 0.5f);
    const auto radial =
        safe_square_root(add(multiply(x, x), multiply(y, y)));
    v = add(scale(atan2_dual(radial, z), -inverse_pi), 1.0f);
  };
  return make_dual2(u, v);
}

[[nodiscard]] Float2 map_to_tube(Float3 coordinate) noexcept {
  const auto length =
      sqrt(coordinate.x * coordinate.x + coordinate.y * coordinate.y);
  Float2 result = make_float2(0.0f);
  $if(length > 0.0f) {
    result = make_float2(
        (1.0f - atan2(coordinate.x / length, coordinate.y / length) *
                    inverse_pi) *
            0.5f,
        (coordinate.z + 1.0f) * 0.5f);
  };
  return result;
}

[[nodiscard]] Dual2 map_to_tube(const Dual3 &coordinate) noexcept {
  const auto x = component(coordinate, 0u);
  const auto y = component(coordinate, 1u);
  const auto z = component(coordinate, 2u);
  const auto radial_squared = add(multiply(x, x), multiply(y, y));
  Dual1 u{.val = 0.0f, .dx = 0.0f, .dy = 0.0f};
  Dual1 v{.val = 0.0f, .dx = 0.0f, .dy = 0.0f};
  $if(radial_squared.val > 0.0f) {
    const auto radial = square_root(radial_squared);
    u = scale(
        add(scale(atan2_dual(divide(x, radial), divide(y, radial)),
                  -inverse_pi),
            1.0f),
        0.5f);
    v = scale(add(z, 1.0f), 0.5f);
  };
  return make_dual2(u, v);
}

[[nodiscard]] Float2 image_mapping(Float3 coordinate,
                                   Expr<std::uint32_t> projection) noexcept {
  if (const auto cp = try_const_uint(projection)) {
    if (*cp == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_SPHERE)) {
      return map_to_sphere((coordinate - 0.5f) * 2.0f);
    }
    if (*cp == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_TUBE)) {
      return map_to_tube((coordinate - 0.5f) * 2.0f);
    }
    return coordinate.xy();
  }
  Float2 result = coordinate.xy();
  const auto mapped = (coordinate - 0.5f) * 2.0f;
  $if(projection == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_SPHERE)) {
    result = map_to_sphere(mapped);
  }
  $elif(projection == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_TUBE)) {
    result = map_to_tube(mapped);
  };
  return result;
}

[[nodiscard]] Dual2 image_mapping(const Dual3 &coordinate,
                                  Expr<std::uint32_t> projection) noexcept {
  if (const auto cp = try_const_uint(projection)) {
    if (*cp == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_SPHERE)) {
      return map_to_sphere(remap_square(coordinate));
    }
    if (*cp == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_TUBE)) {
      return map_to_tube(remap_square(coordinate));
    }
    return {.val = coordinate.val.xy(),
            .dx = coordinate.dx.xy(),
            .dy = coordinate.dy.xy()};
  }
  Dual2 result{.val = coordinate.val.xy(),
               .dx = coordinate.dx.xy(),
               .dy = coordinate.dy.xy()};
  const auto mapped = remap_square(coordinate);
  $if(projection == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_SPHERE)) {
    result = map_to_sphere(mapped);
  }
  $elif(projection == static_cast<std::uint32_t>(NODE_IMAGE_PROJ_TUBE)) {
    result = map_to_tube(mapped);
  };
  return result;
}

[[nodiscard]] Float2 direction_to_equirectangular(Float3 direction) noexcept {
  Float2 result = make_float2(0.0f);
  $if(!is_zero(direction)) {
    const auto u =
        (compatible_atan2(direction.y, direction.x) - pi) / (-2.0f * pi);
    const auto radial = sqrt(direction.x * direction.x +
                             direction.y * direction.y);
    const auto v = (atan2(radial, direction.z) - pi) / -pi;
    result = make_float2(u, v);
  };
  return result;
}

[[nodiscard]] Dual2 direction_to_equirectangular(
    const Dual3 &direction) noexcept {
  Dual1 u{.val = 0.0f, .dx = 0.0f, .dy = 0.0f};
  Dual1 v{.val = 0.0f, .dx = 0.0f, .dy = 0.0f};
  $if(!is_zero(direction.val)) {
    const auto x = component(direction, 0u);
    const auto y = component(direction, 1u);
    const auto z = component(direction, 2u);
    u = scale(add(atan2_dual(y, x), -pi), -inverse_two_pi);
    const auto radial =
        safe_square_root(add(multiply(x, x), multiply(y, y)));
    v = scale(add(atan2_dual(radial, z), -pi), -inverse_pi);
  };
  return make_dual2(u, v);
}

// Equal-area octahedral map (Clarberg). V is reversed here because SVM
// textures use bottom-left coordinates while the map is defined in row order.
[[nodiscard]] Float2 direction_to_equal_area(Float3 d) noexcept {
  const Float r = sqrt(max(0.0f, 1.0f - abs(d.z)));
  const Float v = r * (2.0f * inverse_pi) * compatible_atan2(abs(d.y), abs(d.x));
  const Float u = r - v;
  const auto x = copysign(select(u, 1.0f - v, d.z < 0.0f), d.x);
  const auto y = copysign(select(v, 1.0f - u, d.z < 0.0f), d.y);
  return make_float2(0.5f + 0.5f * x, 0.5f - 0.5f * y);
}

[[nodiscard]] Dual2 direction_to_equal_area(const Dual3 &d) noexcept {
  const auto uv = direction_to_equal_area(d.val);
  return {.val = uv,
          .dx = direction_to_equal_area(safe_normalize_cycles(d.val + d.dx)) - uv,
          .dy = direction_to_equal_area(safe_normalize_cycles(d.val + d.dy)) - uv};
}

[[nodiscard]] Float2 direction_to_mirrorball(Float3 direction) noexcept {
  direction.y -= 1.0f;
  const auto divisor =
      2.0f * sqrt(max(-0.5f * direction.y, 0.0f));
  $if(divisor > 0.0f) { direction /= divisor; };
  return 0.5f * (direction.xz() + 1.0f);
}

[[nodiscard]] Dual2 direction_to_mirrorball(const Dual3 &input) noexcept {
  auto direction = input;
  direction.val.y -= 1.0f;
  const auto factor =
      scale(inverse_sqrt(scale(component(direction, 1u), -0.5f)), 0.5f);
  const auto x = add(multiply(component(direction, 0u), factor), 1.0f);
  const auto z = add(multiply(component(direction, 2u), factor), 1.0f);
  return make_dual2(scale(x, 0.5f), scale(z, 0.5f));
}

[[nodiscard]] Float4 decode_image_sample_flags(
    Float4 sampled,
    Expr<std::uint32_t> flags) noexcept {
  if (const auto cf = try_const_uint(flags)) {
    const bool unassociate =
        (*cf & static_cast<std::uint32_t>(NODE_IMAGE_ALPHA_UNASSOCIATE)) != 0u;
    const bool srgb =
        (*cf & static_cast<std::uint32_t>(NODE_IMAGE_COMPRESS_AS_SRGB)) != 0u;
    if (!unassociate && !srgb) {
      return sampled;
    }
    return ::psycles::luisa_backend::detail::decode_surface_image_sample(
        sampled, unassociate, srgb);
  }
  return ::psycles::luisa_backend::detail::decode_surface_image_sample(
      sampled,
      (flags & static_cast<std::uint32_t>(NODE_IMAGE_ALPHA_UNASSOCIATE)) != 0u,
      (flags & static_cast<std::uint32_t>(NODE_IMAGE_COMPRESS_AS_SRGB)) != 0u);
}

[[nodiscard]] Float4 sample_image(const KernelGlobals &kernel_globals,
                                  ShaderData &shader_data,
                                  Expr<std::int32_t> image_id,
                                  const Dual2 &uv,
                                  Expr<std::uint32_t> flags) noexcept {
  return decode_image_sample_flags(
      kernel_globals.kernel_image_interp_with_udim(shader_data, image_id, uv),
      flags);
}

[[nodiscard]] UInt
box_projection_single_axis(Expr<luisa::float3> signed_normal,
                           Expr<float> blend) noexcept {
  static auto callable = []() noexcept {
    Callable result{[](Float3 signed_n, Float b) noexcept {
      Float3 normal = abs(signed_n);
      const Float normal_sum = normal.x + normal.y + normal.z;
      normal /= select(1.0f, normal_sum, normal_sum > 0.0f);
      const Float limit = 0.5f * (1.0f + b);
      UInt axis = 0u;
      $if((normal.x > limit * (normal.x + normal.y)) &
          (normal.x > limit * (normal.x + normal.z))) {
        axis = 0u;
      }
      $elif((normal.y > limit * (normal.x + normal.y)) &
            (normal.y > limit * (normal.y + normal.z))) {
        axis = 1u;
      }
      $elif((normal.z > limit * (normal.x + normal.z)) &
            (normal.z > limit * (normal.y + normal.z))) {
        axis = 2u;
      }
      $else { axis = 0u; };
      return axis;
    }};
    result.set_name("cycles_box_proj_single_axis");
    return result;
  }();
  return callable(signed_normal, blend);
}

[[nodiscard]] Float3
box_projection_weights(Expr<luisa::float3> signed_normal,
                       Expr<float> blend) noexcept {
  static auto callable = []() noexcept {
    Callable result{[](Float3 signed_n, Float b) noexcept {
      Float3 normal = abs(signed_n);
      const Float normal_sum = normal.x + normal.y + normal.z;
      normal /= select(1.0f, normal_sum, normal_sum > 0.0f);

      Float3 weight = make_float3(0.0f);
      const Float limit = 0.5f * (1.0f + b);
      $if((normal.x > limit * (normal.x + normal.y)) &
          (normal.x > limit * (normal.x + normal.z))) {
        weight.x = 1.0f;
      }
      $elif((normal.y > limit * (normal.x + normal.y)) &
            (normal.y > limit * (normal.y + normal.z))) {
        weight.y = 1.0f;
      }
      $elif((normal.z > limit * (normal.x + normal.z)) &
            (normal.z > limit * (normal.y + normal.z))) {
        weight.z = 1.0f;
      }
      $elif(b > 0.0f) {
        $if(normal.z < (1.0f - limit) * (normal.y + normal.x)) {
          weight.x = normal.x / (normal.x + normal.y);
          weight.x = clamp((weight.x - 0.5f * (1.0f - b)) / b, 0.0f, 1.0f);
          weight.y = 1.0f - weight.x;
        }
        $elif(normal.x < (1.0f - limit) * (normal.y + normal.z)) {
          weight.y = normal.y / (normal.y + normal.z);
          weight.y = clamp((weight.y - 0.5f * (1.0f - b)) / b, 0.0f, 1.0f);
          weight.z = 1.0f - weight.y;
        }
        $elif(normal.y < (1.0f - limit) * (normal.x + normal.z)) {
          weight.x = normal.x / (normal.x + normal.z);
          weight.x = clamp((weight.x - 0.5f * (1.0f - b)) / b, 0.0f, 1.0f);
          weight.z = 1.0f - weight.x;
        }
        $else {
          weight.x = ((2.0f - limit) * normal.x + (limit - 1.0f)) /
                     (2.0f * limit - 1.0f);
          weight.y = ((2.0f - limit) * normal.y + (limit - 1.0f)) /
                     (2.0f * limit - 1.0f);
          weight.z = ((2.0f - limit) * normal.z + (limit - 1.0f)) /
                     (2.0f * limit - 1.0f);
        };
      }
      $else { weight.x = 1.0f; };
      return weight;
    }};
    result.set_name("cycles_box_proj_weights");
    return result;
  }();
  return callable(signed_normal, blend);
}

void store_image_sample(Stack &stack, Expr<std::uint32_t> color_offset,
                        Expr<std::uint32_t> alpha_offset,
                        Expr<luisa::float4> value) noexcept {
  if (const auto co = try_const_uint(color_offset)) {
    if (*co != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float3(stack, *co, value.xyz());
    }
  } else {
    $if(color_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float3(stack, color_offset, value.xyz());
    };
  }
  if (const auto ao = try_const_uint(alpha_offset)) {
    if (*ao != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float(stack, *ao, value.w);
    }
  } else {
    $if(alpha_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      stack_store_float(stack, alpha_offset, value.w);
    };
  }
}

[[nodiscard]] Dual2 apply_bump_sample_derivatives(
    const Dual2 &uv, Expr<std::uint32_t> flags,
    const PathState &path_state) noexcept {
  constexpr float bump_derivative_scale = 0.25f;
  if (const auto cf = try_const_uint(flags)) {
    if ((*cf & static_cast<std::uint32_t>(NODE_IMAGE_BUMP_SAMPLE)) == 0u) {
      return uv;
    }
    const Bool sharpen_bump =
        (path_state.visibility & path_ray_visibility_diffuse) == 0u;
    return {.val = uv.val,
            .dx = select(uv.dx, uv.dx * bump_derivative_scale, sharpen_bump),
            .dy = select(uv.dy, uv.dy * bump_derivative_scale, sharpen_bump)};
  }
  const Bool sharpen_bump =
      ((flags & static_cast<std::uint32_t>(NODE_IMAGE_BUMP_SAMPLE)) != 0u) &
      ((path_state.visibility & path_ray_visibility_diffuse) == 0u);
  return {.val = uv.val,
          .dx = select(uv.dx, uv.dx * bump_derivative_scale, sharpen_bump),
          .dy = select(uv.dy, uv.dy * bump_derivative_scale, sharpen_bump)};
}

} // namespace

void node_tex_image(Cursor &cursor, Stack &stack,
                    const KernelGlobals &kernel_globals,
                    ShaderData &shader_data, const PathState &path_state,
                    bool use_derivatives, bool sobel_enabled) noexcept {
  const auto direct_ch_mode = cursor.direct_image_slot_channel_mode();
  const auto image_w = cursor.word();
  const auto projection = cursor.word();
  const auto packed = cursor.word();
  const auto flags = cursor.byte(packed, 0u);
  const auto coordinate_offset = cursor.byte(packed, 1u);
  const auto color_offset = cursor.byte(packed, 2u);
  const auto alpha_offset = cursor.byte(packed, 3u);
  const auto coordinate =
      load_coordinate(stack, coordinate_offset, use_derivatives);
  const Dual2 uv =
      use_derivatives
          ? apply_bump_sample_derivatives(
                image_mapping(coordinate, projection), flags, path_state)
          : Dual2{.val = image_mapping(coordinate.val, projection),
                  .dx = make_float2(0.0f),
                  .dy = make_float2(0.0f)};
  const auto image_id = [&]() noexcept -> Expr<std::int32_t> {
    if (const auto cw = try_const_uint(image_w)) {
      return Expr<std::int32_t>{std::bit_cast<std::int32_t>(*cw)};
    }
    return image_w.bitcast<std::int32_t>();
  }();
  // Keep both the direct-slot and UDIM/VT fetch paths. Every tap must
  // participate in the normal texture fault and replay protocol.
  const auto lookup = [&](const Dual2 &coord) {
    if (direct_ch_mode.has_value()) {
      const auto value = kernel_globals.kernel_image_interp_direct_slot(
          shader_data, image_w, *direct_ch_mode, coord);
      return decode_image_sample_flags(value, flags);
    }
    return sample_image(kernel_globals, shader_data, image_id, coord, flags);
  };
  const auto single = [&]() -> Float4 {
    if (direct_ch_mode.has_value()) { return lookup(uv); }
    constexpr auto dx = static_cast<std::uint32_t>(NODE_IMAGE_PTEX_BUMP_DX);
    constexpr auto dy = static_cast<std::uint32_t>(NODE_IMAGE_PTEX_BUMP_DY);
    if (const auto f = try_const_uint(flags); f && !(*f & (dx | dy))) {
      return lookup(uv);
    }

    // Offset the same barycentric differentials as the bump basis. Keep
    // the center's projected UV footprint for texture filtering. Save only
    // u and v: the lookup must still update VT demand and LOD statistics.
    const Float center_u = shader_data.u;
    const Float center_v = shader_data.v;
    const auto width = projection.bitcast<float>();
    const auto shift = [&](Expr<float> value, const Differential &d) {
      return select(value,
                    value + width * select(d.dy, d.dx, (flags & dx) != 0u),
                    (flags & (dx | dy)) != 0u);
    };
    shader_data.u = shift(center_u, shader_data.du);
    shader_data.v = shift(center_v, shader_data.dv);
    const auto value = lookup(uv);
    shader_data.u = center_u;
    shader_data.v = center_v;
    return value;
  };

  // MaterialX heighttonormal uses the UV footprint (not world meters).
  // The center of the 3x3 Sobel stencil has zero weight. Reference each
  // tap to the first one to make a constant height exactly flat.
  const auto sobel = [&]() -> Float4 {
    const auto step = max(abs(uv.dx) + abs(uv.dy), make_float2(1.0e-5f));
    Float2 gradient = make_float2(0.0f);
    Float baseline = 0.0f;
    $for(tap, 8u) {
      const UInt index = select(tap, tap + 1u, tap >= 4u);
      const Float2 offset = make_float2(cast<float>(index % 3u),
                                         cast<float>(index / 3u)) - 1.0f;
      const Dual2 coord{.val = uv.val + step * offset, .dx = uv.dx, .dy = uv.dy};
      const Float h = lookup(coord).x;
      $if(tap == 0u) { baseline = h; };
      gradient -= (h - baseline) * offset * (2.0f - abs(offset.yx()));
    };
    const auto z = projection.bitcast<float>() *
                   sqrt(max(1.0f - dot(gradient, gradient), 1.0e-8f));
    const auto dir = normalize(make_float3(gradient, z));
    return make_float4(0.5f * dir + 0.5f, 1.0f);
  };
  constexpr auto filter = static_cast<std::uint32_t>(NODE_IMAGE_HEIGHT_TO_NORMAL);
  const auto constant = try_const_uint(flags);
  if (!sobel_enabled || constant) {
    const bool filtered = constant && (*constant & filter) != 0u;
    store_image_sample(stack, color_offset, alpha_offset,
                       filtered ? sobel() : single());
    return;
  }
  Float4 value;
  $if((flags & filter) != 0u) { value = sobel(); }
  $else { value = single(); };
  store_image_sample(stack, color_offset, alpha_offset, value);
}

void node_tex_image_box(Cursor &cursor, Stack &stack,
                        const KernelGlobals &kernel_globals,
                        const TransformState &transform_state,
                        ShaderData &shader_data, const PathState &path_state,
                        bool use_derivatives,
                        bool object_motion_enabled) noexcept {
  const auto image_w = cursor.word();
  const auto image_id = [&]() noexcept -> Expr<std::int32_t> {
    if (const auto cw = try_const_uint(image_w)) {
      return Expr<std::int32_t>{std::bit_cast<std::int32_t>(*cw)};
    }
    return image_w.bitcast<std::int32_t>();
  }();
  const auto blend_w = cursor.word();
  const auto const_blend = try_const_uint(blend_w);
  const Float blend = const_blend
                          ? Float{std::bit_cast<float>(*const_blend)}
                          : blend_w.bitcast<float>();
  const bool single_tap_box =
      const_blend.has_value() && std::bit_cast<float>(*const_blend) <= 0.0f;
  const auto packed = cursor.word();
  const auto flags = cursor.byte(packed, 0u);
  const auto coordinate_offset = cursor.byte(packed, 1u);
  const auto color_offset = cursor.byte(packed, 2u);
  const auto alpha_offset = cursor.byte(packed, 3u);

  Float3 normal = shader_data.N;
  object_inverse_normal_transform(normal, transform_state, shader_data,
                                  object_motion_enabled);
  const Float3 signed_normal = normal;

  if (single_tap_box) {
    const UInt axis = box_projection_single_axis(signed_normal, blend);
    if (!use_derivatives) {
      const Float3 p = stack_load_float3(stack, coordinate_offset);
      const Float2 uv_x =
          make_float2(select(p.y, 1.0f - p.y, signed_normal.x < 0.0f), p.z);
      const Float2 uv_y =
          make_float2(select(p.x, 1.0f - p.x, signed_normal.y > 0.0f), p.z);
      const Float2 uv_z =
          make_float2(select(p.y, 1.0f - p.y, signed_normal.z > 0.0f), p.x);
      const Float2 tap_uv_val =
          select(select(uv_x, uv_y, axis == 1u), uv_z, axis == 2u);
      const Dual2 tap_uv{.val = tap_uv_val,
                         .dx = make_float2(0.0f),
                         .dy = make_float2(0.0f)};
      store_image_sample(
          stack, color_offset, alpha_offset,
          sample_image(kernel_globals, shader_data, image_id, tap_uv, flags));
      return;
    }
    const auto coordinate = load_coordinate(stack, coordinate_offset, true);
    const auto x = component(coordinate, 0u);
    const auto y = component(coordinate, 1u);
    const auto z = component(coordinate, 2u);
    const Dual1 one{.val = 1.0f, .dx = 0.0f, .dy = 0.0f};
    const auto ux = select_dual(signed_normal.x < 0.0f, subtract(one, y), y);
    const auto uy = select_dual(signed_normal.y > 0.0f, subtract(one, x), x);
    const auto uz = select_dual(signed_normal.z > 0.0f, subtract(one, y), y);
    const auto uv_x = make_dual2(ux, z);
    const auto uv_y = make_dual2(uy, z);
    const auto uv_z = make_dual2(uz, x);
    const Bool is_y = axis == 1u;
    const Bool is_z = axis == 2u;
    const Dual2 tap_uv = apply_bump_sample_derivatives(
        Dual2{.val = select(select(uv_x.val, uv_y.val, is_y), uv_z.val, is_z),
              .dx = select(select(uv_x.dx, uv_y.dx, is_y), uv_z.dx, is_z),
              .dy = select(select(uv_x.dy, uv_y.dy, is_y), uv_z.dy, is_z)},
        flags, path_state);
    store_image_sample(
        stack, color_offset, alpha_offset,
        sample_image(kernel_globals, shader_data, image_id, tap_uv, flags));
    return;
  }

  const Float3 weight = box_projection_weights(signed_normal, blend);
  const auto has_x = weight.x > 0.0f;
  const auto has_y = weight.y > 0.0f;
  const auto has_z = weight.z > 0.0f;
  const UInt tap_count =
      select(0u, 1u, has_x) + select(0u, 1u, has_y) + select(0u, 1u, has_z);

  Float4 sampled = make_float4(0.0f);
  if (!use_derivatives) {
    const Float3 p = stack_load_float3(stack, coordinate_offset);
    const Float2 uv_x =
        make_float2(select(p.y, 1.0f - p.y, signed_normal.x < 0.0f), p.z);
    const Float2 uv_y =
        make_float2(select(p.x, 1.0f - p.x, signed_normal.y > 0.0f), p.z);
    const Float2 uv_z =
        make_float2(select(p.y, 1.0f - p.y, signed_normal.z > 0.0f), p.x);
    $outline_when_with_name(kernel_globals.prefers_outlined_loops(),
                            "svm_tex_image_box_taps") {
      $for(tap, tap_count) {
        Float2 tap_uv_val = uv_z;
        Float tap_w = weight.z;
        $if(tap == 0u) {
          $if(has_x) {
            tap_uv_val = uv_x;
            tap_w = weight.x;
          }
          $elif(has_y) {
            tap_uv_val = uv_y;
            tap_w = weight.y;
          };
        }
        $elif(tap == 1u) {
          $if(has_x & has_y) {
            tap_uv_val = uv_y;
            tap_w = weight.y;
          };
        };
        const Dual2 tap_uv{.val = tap_uv_val,
                           .dx = make_float2(0.0f),
                           .dy = make_float2(0.0f)};
        sampled += tap_w * sample_image(kernel_globals, shader_data, image_id,
                                        tap_uv, flags);
      };
    };
  } else {
    const auto coordinate = load_coordinate(stack, coordinate_offset, true);
    const auto x = component(coordinate, 0u);
    const auto y = component(coordinate, 1u);
    const auto z = component(coordinate, 2u);
    const Dual1 one{.val = 1.0f, .dx = 0.0f, .dy = 0.0f};
    const auto ux = select_dual(signed_normal.x < 0.0f, subtract(one, y), y);
    const auto uy = select_dual(signed_normal.y > 0.0f, subtract(one, x), x);
    const auto uz = select_dual(signed_normal.z > 0.0f, subtract(one, y), y);
    const auto uv_x = make_dual2(ux, z);
    const auto uv_y = make_dual2(uy, z);
    const auto uv_z = make_dual2(uz, x);
    $outline_when_with_name(kernel_globals.prefers_outlined_loops(),
                            "svm_tex_image_box_taps") {
      $for(tap, tap_count) {
        Dual2 tap_uv = uv_z;
        Float tap_w = weight.z;
        $if(tap == 0u) {
          $if(has_x) {
            tap_uv = uv_x;
            tap_w = weight.x;
          }
          $elif(has_y) {
            tap_uv = uv_y;
            tap_w = weight.y;
          };
        }
        $elif(tap == 1u) {
          $if(has_x & has_y) {
            tap_uv = uv_y;
            tap_w = weight.y;
          };
        };
        sampled += tap_w * sample_image(
                               kernel_globals, shader_data, image_id,
                               apply_bump_sample_derivatives(
                                   tap_uv, flags, path_state),
                               flags);
      };
    };
  }
  store_image_sample(stack, color_offset, alpha_offset, sampled);
}

void node_tex_environment(Cursor &cursor, Stack &stack,
                          const KernelGlobals &kernel_globals,
                          ShaderData &shader_data,
                          bool use_derivatives) noexcept {
  const auto image_w = cursor.word();
  const auto image_id = [&]() noexcept -> Expr<std::int32_t> {
    if (const auto cw = try_const_uint(image_w)) {
      return Expr<std::int32_t>{std::bit_cast<std::int32_t>(*cw)};
    }
    return image_w.bitcast<std::int32_t>();
  }();
  const auto projection = cursor.word();
  const auto packed = cursor.word();
  const auto flags = cursor.byte(packed, 0u);
  const auto coordinate_offset = cursor.byte(packed, 1u);
  const auto color_offset = cursor.byte(packed, 2u);
  const auto alpha_offset = cursor.byte(packed, 3u);
  const auto coordinate =
      load_coordinate(stack, coordinate_offset, use_derivatives);

  Dual2 uv;
  if (const auto cp = try_const_uint(projection)) {
    const bool mirror_ball =
        *cp == static_cast<std::uint32_t>(NODE_ENVIRONMENT_MIRROR_BALL);
    const bool equal_area =
        *cp == static_cast<std::uint32_t>(NODE_ENVIRONMENT_EQUAL_AREA);
    if (use_derivatives) {
      const auto direction = safe_normalize_dual(coordinate);
      uv = equal_area ? direction_to_equal_area(direction)
           : mirror_ball ? direction_to_mirrorball(direction)
                         : direction_to_equirectangular(direction);
    } else {
      const auto direction = safe_normalize_cycles(coordinate.val);
      uv = {.val = equal_area ? direction_to_equal_area(direction)
                  : mirror_ball ? direction_to_mirrorball(direction)
                                : direction_to_equirectangular(direction),
            .dx = make_float2(0.0f),
            .dy = make_float2(0.0f)};
    }
  } else if (use_derivatives) {
    const auto direction = safe_normalize_dual(coordinate);
    uv = direction_to_equirectangular(direction);
    $if(projection ==
        static_cast<std::uint32_t>(NODE_ENVIRONMENT_MIRROR_BALL)) {
      uv = direction_to_mirrorball(direction);
    };
    $if(projection ==
        static_cast<std::uint32_t>(NODE_ENVIRONMENT_EQUAL_AREA)) {
      uv = direction_to_equal_area(direction);
    };
  } else {
    const auto direction = safe_normalize_cycles(coordinate.val);
    uv = {.val = direction_to_equirectangular(direction),
          .dx = make_float2(0.0f),
          .dy = make_float2(0.0f)};
    $if(projection ==
        static_cast<std::uint32_t>(NODE_ENVIRONMENT_MIRROR_BALL)) {
      uv.val = direction_to_mirrorball(direction);
    };
    $if(projection ==
        static_cast<std::uint32_t>(NODE_ENVIRONMENT_EQUAL_AREA)) {
      uv.val = direction_to_equal_area(direction);
    };
  }
  store_image_sample(
      stack, color_offset, alpha_offset,
      sample_image(kernel_globals, shader_data, image_id, uv, flags));
}

} // namespace psycles::luisa_backend::cycles_svm::detail
