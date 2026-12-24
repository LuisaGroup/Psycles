/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "../context/evaluation.h"

#include <psycles/render/shaders/nodes/noise.h>

#include <type_traits>
#include <map>
#include <memory>
#include <mutex>
#include <utility>

#include <luisa/dsl/sugar.h>

namespace psycles::render::cycles_svm::detail {
namespace {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

static_assert(static_cast<std::uint32_t>(NODE_NOISE_MULTIFRACTAL) ==
              static_cast<std::uint32_t>(shaders::noise::Type::multifractal));
static_assert(static_cast<std::uint32_t>(NODE_NOISE_FBM) ==
              static_cast<std::uint32_t>(shaders::noise::Type::fbm));
static_assert(
    static_cast<std::uint32_t>(NODE_NOISE_HYBRID_MULTIFRACTAL) ==
    static_cast<std::uint32_t>(shaders::noise::Type::hybrid_multifractal));
static_assert(
    static_cast<std::uint32_t>(NODE_NOISE_RIDGED_MULTIFRACTAL) ==
    static_cast<std::uint32_t>(shaders::noise::Type::ridged_multifractal));
static_assert(static_cast<std::uint32_t>(NODE_NOISE_HETERO_TERRAIN) ==
              static_cast<std::uint32_t>(shaders::noise::Type::hetero_terrain));

// The only key is the immutable set of admitted noise types for this
// coordinate dimension. Lambda type separates select and texture callables.
template<typename Body>
[[nodiscard]] const auto &cached_noise_callable(std::uint32_t type_mask,
                                               Body &&body) noexcept {
  using Recorded = decltype(Callable{std::forward<Body>(body)});
  static std::mutex mutex;
  static std::map<std::uint32_t, std::unique_ptr<Recorded>> cache;
  std::lock_guard lock{mutex};
  auto &recorded = cache[type_mask];
  if (!recorded) {
    recorded = std::make_unique<Recorded>(std::forward<Body>(body));
  }
  return *recorded;
}

template<typename Coordinate>
[[nodiscard]] const auto &noise_select_callable(std::uint32_t type_mask) noexcept {
  return cached_noise_callable(type_mask,
      [type_mask](Coordinate coordinate, Float detail, Float roughness,
         Float lacunarity, Float offset, Float gain, UInt type,
         Bool normalize) noexcept {
        Float result = 0.0f;
        $switch (type) {
          if ((type_mask & (1u << NODE_NOISE_MULTIFRACTAL)) != 0u) {
            $case(static_cast<std::uint32_t>(NODE_NOISE_MULTIFRACTAL)) {
              result = shaders::noise::multifractal(
                  coordinate, detail, roughness, lacunarity);
            };
          }
          if ((type_mask & (1u << NODE_NOISE_FBM)) != 0u) {
            $case(static_cast<std::uint32_t>(NODE_NOISE_FBM)) {
              result = shaders::noise::fbm(
                  coordinate, detail, roughness, lacunarity, normalize);
            };
          }
          if ((type_mask & (1u << NODE_NOISE_HYBRID_MULTIFRACTAL)) != 0u) {
            $case(static_cast<std::uint32_t>(
                NODE_NOISE_HYBRID_MULTIFRACTAL)) {
              result = shaders::noise::hybrid_multifractal(
                  coordinate, detail, roughness, lacunarity, offset, gain);
            };
          }
          if ((type_mask & (1u << NODE_NOISE_RIDGED_MULTIFRACTAL)) != 0u) {
            $case(static_cast<std::uint32_t>(
                NODE_NOISE_RIDGED_MULTIFRACTAL)) {
              result = shaders::noise::ridged_multifractal(
                  coordinate, detail, roughness, lacunarity, offset, gain);
            };
          }
          if ((type_mask & (1u << NODE_NOISE_HETERO_TERRAIN)) != 0u) {
            $case(static_cast<std::uint32_t>(NODE_NOISE_HETERO_TERRAIN)) {
              result = shaders::noise::hetero_terrain(
                  coordinate, detail, roughness, lacunarity, offset);
            };
          }
          $default {
            luisa::compute::dsl::unreachable(
                "invalid Cycles SVM Noise type");
          };
        };
        return result;
      });
}

template<typename Coordinate>
[[nodiscard]] auto random_offset(Float seed) noexcept {
  if constexpr (std::is_same_v<Coordinate, Float>) {
    return shaders::noise::random_offset(seed);
  } else if constexpr (std::is_same_v<Coordinate, Float2>) {
    return shaders::noise::random_offset2(seed);
  } else if constexpr (std::is_same_v<Coordinate, Float3>) {
    return shaders::noise::random_offset3(seed);
  } else {
    return shaders::noise::random_offset4(seed);
  }
}

template<typename Coordinate>
[[nodiscard]] constexpr float first_color_seed() noexcept {
  if constexpr (std::is_same_v<Coordinate, Float>) {
    return 1.0f;
  } else if constexpr (std::is_same_v<Coordinate, Float2>) {
    return 2.0f;
  } else if constexpr (std::is_same_v<Coordinate, Float3>) {
    return 3.0f;
  } else {
    return 4.0f;
  }
}

template<typename Coordinate>
[[nodiscard]] const auto &noise_texture_callable(
    std::uint32_t type_mask, NoiseStaticOptions options) noexcept {
  const std::uint32_t key =
      type_mask |
      (options.may_have_distortion ? (1u << 8u) : 0u) |
      (options.may_need_color ? (1u << 9u) : 0u);
  return cached_noise_callable(
      key,
      [type_mask, options](Coordinate coordinate, Float detail, Float roughness,
                           Float lacunarity, Float offset, Float gain,
                           Float distortion, UInt type, Bool normalize,
                           Bool color_needed) noexcept {
        if (options.may_have_distortion) {
          $if (distortion != 0.0f) {
            if constexpr (std::is_same_v<Coordinate, Float>) {
              coordinate +=
                  shaders::noise::signed_noise(
                      coordinate + random_offset<Coordinate>(0.0f)) *
                  distortion;
            } else if constexpr (std::is_same_v<Coordinate, Float2>) {
              coordinate +=
                  make_float2(
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(0.0f)),
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(1.0f))) *
                  distortion;
            } else if constexpr (std::is_same_v<Coordinate, Float3>) {
              coordinate +=
                  make_float3(
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(0.0f)),
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(1.0f)),
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(2.0f))) *
                  distortion;
            } else {
              coordinate +=
                  make_float4(
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(0.0f)),
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(1.0f)),
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(2.0f)),
                      shaders::noise::signed_noise(
                          coordinate + random_offset<Coordinate>(3.0f))) *
                  distortion;
            }
          };
        } else {
          static_cast<void>(distortion);
        }

        const auto &select_noise = noise_select_callable<Coordinate>(type_mask);
        const Float value = select_noise(
            coordinate, detail, roughness, lacunarity, offset, gain, type,
            normalize);
        if (!options.may_need_color) {
          static_cast<void>(color_needed);
          return make_float4(make_float3(value), value);
        }
        Float3 color = make_float3(value);
        $if (color_needed) {
          constexpr auto seed = first_color_seed<Coordinate>();
          color.y = select_noise(
              coordinate + random_offset<Coordinate>(seed), detail,
              roughness, lacunarity, offset, gain, type, normalize);
          color.z = select_noise(
              coordinate + random_offset<Coordinate>(seed + 1.0f), detail,
              roughness, lacunarity, offset, gain, type, normalize);
        };
        return make_float4(color, value);
      });
}

[[nodiscard]] std::uint32_t noise_types_for(NoiseUsage usage,
                                           std::uint32_t dimensions) noexcept {
  auto mask = std::uint32_t{};
  for (auto type = 0u; type < 5u; ++type) {
    if (usage.contains(dimensions, type)) { mask |= 1u << type; }
  }
  return mask;
}

[[nodiscard]] Float4 evaluate_noise(
    Expr<std::uint32_t> dimensions, Float3 vector, Float w, Float detail,
    Float roughness, Float lacunarity, Float offset, Float gain,
    Float distortion, Expr<std::uint32_t> type, Bool normalize,
    Bool color_needed, NoiseUsage usage, NoiseStaticOptions options) noexcept {
  Float4 result = make_float4(0.0f);
  $switch (dimensions) {
    if (noise_types_for(usage, 1u) != 0u) {
      $case(1u) {
        result = noise_texture_callable<Float>(
            noise_types_for(usage, 1u), options)(
            w, detail, roughness, lacunarity, offset, gain, distortion, type,
            normalize, color_needed);
      };
    }
    if (noise_types_for(usage, 2u) != 0u) {
      $case(2u) {
        result = noise_texture_callable<Float2>(
            noise_types_for(usage, 2u), options)(
            vector.xy(), detail, roughness, lacunarity, offset, gain,
            distortion, type, normalize, color_needed);
      };
    }
    if (noise_types_for(usage, 3u) != 0u) {
      $case(3u) {
        result = noise_texture_callable<Float3>(
            noise_types_for(usage, 3u), options)(
            vector, detail, roughness, lacunarity, offset, gain, distortion,
            type, normalize, color_needed);
      };
    }
    if (noise_types_for(usage, 4u) != 0u) {
      $case(4u) {
        result = noise_texture_callable<Float4>(
            noise_types_for(usage, 4u), options)(
            make_float4(vector, w), detail, roughness, lacunarity, offset, gain,
            distortion, type, normalize, color_needed);
      };
    }
    $default {
      luisa::compute::dsl::unreachable(
          "invalid Cycles SVM Noise dimensions");
    };
  };
  return result;
}

} // namespace

void node_tex_noise(Cursor &cursor, Stack &stack, NoiseUsage usage,
                    NoiseStaticOptions options) noexcept {
  const auto dimensions = cursor.word();
  const auto noise_type = cursor.word();
  const auto normalize = cursor.word() != 0u;
  const auto w_bits = cursor.word();
  const auto scale_bits = cursor.word();
  const auto detail_bits = cursor.word();
  const auto roughness_bits = cursor.word();
  const auto lacunarity_bits = cursor.word();
  const auto offset_bits = cursor.word();
  const auto gain_bits = cursor.word();
  const auto distortion_bits = cursor.word();
  const auto packed = cursor.word();
  const auto vector_offset = cursor.byte(packed, 0u);
  const auto value_offset = cursor.byte(packed, 1u);
  const auto color_offset = cursor.byte(packed, 2u);

  auto vector = stack_load_float3(stack, vector_offset);
  auto w = stack_load_input_float(stack, w_bits);
  const auto scale = stack_load_input_float(stack, scale_bits);
  auto detail = stack_load_input_float(stack, detail_bits);
  auto roughness = stack_load_input_float(stack, roughness_bits);
  const auto lacunarity = stack_load_input_float(stack, lacunarity_bits);
  const auto offset = stack_load_input_float(stack, offset_bits);
  const auto gain = stack_load_input_float(stack, gain_bits);
  const auto distortion = stack_load_input_float(stack, distortion_bits);

  detail = clamp(detail, 0.0f, 15.0f);
  roughness = max(roughness, 0.0f);
  vector *= scale;
  w *= scale;

  const Bool color_needed =
      color_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID);
  const auto result = evaluate_noise(
      dimensions, vector, w, detail, roughness, lacunarity, offset, gain,
      distortion, noise_type, normalize, color_needed, usage, options);
  stack_store_float_if_valid(stack, value_offset, result.w);
  stack_store_float3_if_valid(stack, color_offset, result.xyz());
}

void node_tex_white_noise(Cursor &cursor, Stack &stack) noexcept {
  const auto dimensions = cursor.word();
  const auto vector_x = cursor.word();
  const auto vector_y = cursor.word();
  const auto vector_z = cursor.word();
  const auto w_bits = cursor.word();
  const auto packed_outputs = cursor.word();
  const auto value_offset = cursor.byte(packed_outputs, 0u);
  const auto color_offset = cursor.byte(packed_outputs, 1u);
  const auto vector =
      stack_load_input_float3(stack, vector_x, vector_y, vector_z);
  const auto w = stack_load_input_float(stack, w_bits);

  const auto emit_white_color = [&](Expr<std::uint32_t> co) noexcept {
    Float3 color = make_float3(1.0f, 0.0f, 1.0f);
    if (const auto cd = platform::try_const_uint(dimensions)) {
      switch (*cd) {
        case 1u: color = shaders::noise::hash_float_to_color(w); break;
        case 2u: color = shaders::noise::hash_float2_to_color(vector.xy()); break;
        case 3u: color = shaders::noise::hash_float3_to_color(vector); break;
        case 4u: color = shaders::noise::hash_float4_to_color(make_float4(vector, w)); break;
        default: break;
      }
    } else {
      $switch (dimensions) {
        $case(1u) { color = shaders::noise::hash_float_to_color(w); };
        $case(2u) {
          color = shaders::noise::hash_float2_to_color(vector.xy());
        };
        $case(3u) { color = shaders::noise::hash_float3_to_color(vector); };
        $case(4u) {
          color = shaders::noise::hash_float4_to_color(make_float4(vector, w));
        };
        // Cycles keeps the magenta initializer after its debug kernel_assert.
        $default {};
      };
    }
    stack_store_float3(stack, co, color);
  };
  if (const auto cco = platform::try_const_uint(color_offset)) {
    if (*cco != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      emit_white_color(*cco);
    }
  } else {
    $if (color_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      emit_white_color(color_offset);
    };
  }

  const auto emit_white_value = [&](Expr<std::uint32_t> vo) noexcept {
    Float value = 0.0f;
    if (const auto cd = platform::try_const_uint(dimensions)) {
      switch (*cd) {
        case 1u: value = shaders::noise::hash_float(w); break;
        case 2u: value = shaders::noise::hash_float2(vector.xy()); break;
        case 3u: value = shaders::noise::hash_float3(vector); break;
        case 4u: value = shaders::noise::hash_float4(make_float4(vector, w)); break;
        default: break;
      }
    } else {
      $switch (dimensions) {
        $case(1u) { value = shaders::noise::hash_float(w); };
        $case(2u) { value = shaders::noise::hash_float2(vector.xy()); };
        $case(3u) { value = shaders::noise::hash_float3(vector); };
        $case(4u) {
          value = shaders::noise::hash_float4(make_float4(vector, w));
        };
        // Cycles keeps the zero initializer after its debug kernel_assert.
        $default {};
      };
    }
    stack_store_float(stack, vo, value);
  };
  if (const auto cvo = platform::try_const_uint(value_offset)) {
    if (*cvo != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      emit_white_value(*cvo);
    }
  } else {
    $if (value_offset != static_cast<std::uint32_t>(SVM_STACK_INVALID)) {
      emit_white_value(value_offset);
    };
  }
}

void node_tex_gradient(Cursor &cursor, Stack &stack) noexcept {
  const auto gradient_type = cursor.word();
  const auto packed = cursor.word();
  const auto coordinate_offset = cursor.byte(packed, 0u);
  const auto factor_offset = cursor.byte(packed, 1u);
  const auto color_offset = cursor.byte(packed, 2u);
  const auto point = stack_load_float3(stack, coordinate_offset);

  Float factor = 0.0f;
  if (const auto cg = platform::try_const_uint(gradient_type)) {
    switch (*cg) {
      case NODE_BLEND_LINEAR:
        factor = point.x;
        break;
      case NODE_BLEND_QUADRATIC: {
        const auto r = max(point.x, 0.0f);
        factor = r * r;
        break;
      }
      case NODE_BLEND_EASING: {
        const auto r = clamp(point.x, 0.0f, 1.0f);
        const auto t = r * r;
        factor = 3.0f * t - 2.0f * t * r;
        break;
      }
      case NODE_BLEND_DIAGONAL:
        factor = (point.x + point.y) * 0.5f;
        break;
      case NODE_BLEND_RADIAL:
        factor = atan2(point.y, point.x) / 6.2831853071795864f + 0.5f;
        break;
      case NODE_BLEND_QUADRATIC_SPHERE: {
        const auto r = max(
            0.999999f -
                sqrt(point.x * point.x + point.y * point.y + point.z * point.z),
            0.0f);
        factor = r * r;
        break;
      }
      case NODE_BLEND_SPHERICAL:
        factor = max(
            0.999999f -
                sqrt(point.x * point.x + point.y * point.y + point.z * point.z),
            0.0f);
        break;
      default:
        break;
    }
  } else {
    $if(gradient_type == static_cast<std::uint32_t>(NODE_BLEND_LINEAR)) {
      factor = point.x;
    }
    $elif(gradient_type ==
          static_cast<std::uint32_t>(NODE_BLEND_QUADRATIC)) {
      const auto r = max(point.x, 0.0f);
      factor = r * r;
    }
    $elif(gradient_type == static_cast<std::uint32_t>(NODE_BLEND_EASING)) {
      const auto r = clamp(point.x, 0.0f, 1.0f);
      const auto t = r * r;
      factor = 3.0f * t - 2.0f * t * r;
    }
    $elif(gradient_type == static_cast<std::uint32_t>(NODE_BLEND_DIAGONAL)) {
      factor = (point.x + point.y) * 0.5f;
    }
    $elif(gradient_type == static_cast<std::uint32_t>(NODE_BLEND_RADIAL)) {
      factor = atan2(point.y, point.x) / 6.2831853071795864f + 0.5f;
    }
    $else {
      const auto r = max(
          0.999999f -
              sqrt(point.x * point.x + point.y * point.y + point.z * point.z),
          0.0f);
      $if(gradient_type ==
          static_cast<std::uint32_t>(NODE_BLEND_QUADRATIC_SPHERE)) {
        factor = r * r;
      }
      $elif(gradient_type ==
            static_cast<std::uint32_t>(NODE_BLEND_SPHERICAL)) {
        factor = r;
      };
    };
  }
  factor = clamp(factor, 0.0f, 1.0f);

  stack_store_float_if_valid(stack, factor_offset, factor);
  stack_store_float3_if_valid(stack, color_offset, make_float3(factor));
}

} // namespace psycles::render::cycles_svm::detail
