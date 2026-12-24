/* SPDX-FileCopyrightText: 2011-2025 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "../context/evaluation.h"

#include <psycles/platform/native_vector_math.h>

#include <luisa/dsl/sugar.h>

#define PSYCLES_VECTOR_MATH_CASE(node) \
  $case(static_cast<std::uint32_t>(node))

namespace psycles::luisa_backend::cycles_svm::detail {
namespace {

using namespace luisa::compute;
using namespace compiler::cycles_svm;

struct VectorMathResult {
  Float value;
  Float3 vector;
};

struct DualVectorMathResult {
  Dual1 value;
  Dual3 vector;
};

[[nodiscard]] Dual1 zero_dual1() noexcept {
  return {.val = 0.0f, .dx = 0.0f, .dy = 0.0f};
}

[[nodiscard]] Dual3 zero_dual3() noexcept {
  return {.val = make_float3(0.0f),
          .dx = make_float3(0.0f),
          .dy = make_float3(0.0f)};
}

[[nodiscard]] Dual1 constant_dual1(Float value) noexcept {
  return {.val = value, .dx = 0.0f, .dy = 0.0f};
}

[[nodiscard]] Dual3 constant_dual3(Float3 value) noexcept {
  return {.val = value,
          .dx = make_float3(0.0f),
          .dy = make_float3(0.0f)};
}

[[nodiscard]] Dual3 select_dual3_components(Bool3 condition,
                                            const Dual3 &if_true,
                                            const Dual3 &if_false) noexcept {
  return {.val = select(if_false.val, if_true.val, condition),
          .dx = select(if_false.dx, if_true.dx, condition),
          .dy = select(if_false.dy, if_true.dy, condition)};
}

[[nodiscard]] Dual3 select_dual3(Bool condition, const Dual3 &if_true,
                                 const Dual3 &if_false) noexcept {
  return {.val = select(if_false.val, if_true.val, condition),
          .dx = select(if_false.dx, if_true.dx, condition),
          .dy = select(if_false.dy, if_true.dy, condition)};
}

[[nodiscard]] Dual3 dual_negate(const Dual3 &value) noexcept {
  return {.val = -value.val, .dx = -value.dx, .dy = -value.dy};
}

[[nodiscard]] Dual1 dual_add(const Dual1 &a, const Dual1 &b) noexcept {
  return {.val = a.val + b.val, .dx = a.dx + b.dx, .dy = a.dy + b.dy};
}

[[nodiscard]] Dual3 dual_add(const Dual3 &a, const Dual3 &b) noexcept {
  return {.val = a.val + b.val, .dx = a.dx + b.dx, .dy = a.dy + b.dy};
}

[[nodiscard]] Dual1 dual_subtract(const Dual1 &a,
                                  const Dual1 &b) noexcept {
  return {.val = a.val - b.val, .dx = a.dx - b.dx, .dy = a.dy - b.dy};
}

[[nodiscard]] Dual3 dual_subtract(const Dual3 &a,
                                  const Dual3 &b) noexcept {
  return {.val = a.val - b.val, .dx = a.dx - b.dx, .dy = a.dy - b.dy};
}

[[nodiscard]] Dual1 dual_multiply(const Dual1 &a,
                                  const Dual1 &b) noexcept {
  return {.val = a.val * b.val,
          .dx = a.val * b.dx + a.dx * b.val,
          .dy = a.val * b.dy + a.dy * b.val};
}

[[nodiscard]] Dual3 dual_multiply(const Dual3 &a,
                                  const Dual3 &b) noexcept {
  return {.val = a.val * b.val,
          .dx = a.val * b.dx + a.dx * b.val,
          .dy = a.val * b.dy + a.dy * b.val};
}

[[nodiscard]] Dual3 dual_multiply(const Dual3 &a,
                                  const Dual1 &b) noexcept {
  return {.val = a.val * b.val,
          .dx = a.val * b.dx + a.dx * b.val,
          .dy = a.val * b.dy + a.dy * b.val};
}

[[nodiscard]] Dual3 dual_scale_components(const Dual3 &a,
                                          Float3 b) noexcept {
  return {.val = a.val * b, .dx = a.dx * b, .dy = a.dy * b};
}

[[nodiscard]] Dual3 dual_scale(const Dual3 &a, Float b) noexcept {
  return {.val = a.val * b, .dx = a.dx * b, .dy = a.dy * b};
}

[[nodiscard]] Dual1 dual_divide_unchecked(const Dual1 &numerator,
                                          const Dual1 &denominator) noexcept {
  const Float inverse = 1.0f / denominator.val;
  const Float quotient = numerator.val / denominator.val;
  return {.val = quotient,
          .dx = (numerator.dx - quotient * denominator.dx) * inverse,
          .dy = (numerator.dy - quotient * denominator.dy) * inverse};
}

[[nodiscard]] Dual3 dual_divide_unchecked(const Dual3 &numerator,
                                          const Dual3 &denominator) noexcept {
  const Float3 inverse = 1.0f / denominator.val;
  const Float3 quotient = numerator.val / denominator.val;
  return {.val = quotient,
          .dx = (numerator.dx - quotient * denominator.dx) * inverse,
          .dy = (numerator.dy - quotient * denominator.dy) * inverse};
}

[[nodiscard]] Dual3 safe_dual_divide(const Dual3 &numerator,
                                     const Dual3 &denominator) noexcept {
  const Bool3 nonzero = denominator.val != make_float3(0.0f);
  const Dual3 safe_denominator{
      .val = select(make_float3(1.0f), denominator.val, nonzero),
      .dx = denominator.dx,
      .dy = denominator.dy};
  return select_dual3_components(
      nonzero, dual_divide_unchecked(numerator, safe_denominator),
      zero_dual3());
}

[[nodiscard]] Dual1 dual_dot(const Dual3 &a, const Dual3 &b) noexcept {
  return {.val = dot(a.val, b.val),
          .dx = dot(a.val, b.dx) + dot(a.dx, b.val),
          .dy = dot(a.val, b.dy) + dot(a.dy, b.val)};
}

[[nodiscard]] Dual1 dual_sqrt(const Dual1 &value) noexcept {
  const Float result = sqrt(value.val);
  const Float derivative = 0.5f / result;
  return {.val = result,
          .dx = derivative * value.dx,
          .dy = derivative * value.dy};
}

[[nodiscard]] Dual1 dual_length(const Dual3 &value) noexcept {
  return dual_sqrt(dual_dot(value, value));
}

[[nodiscard]] Dual3 dual_cross(const Dual3 &a, const Dual3 &b) noexcept {
  return {.val = cross(a.val, b.val),
          .dx = cross(a.val, b.dx) + cross(a.dx, b.val),
          .dy = cross(a.val, b.dy) + cross(a.dy, b.val)};
}

[[nodiscard]] Dual3 dual_floor(const Dual3 &value) noexcept {
  return constant_dual3(floor(value.val));
}

[[nodiscard]] Dual3 dual_ceil(const Dual3 &value) noexcept {
  return constant_dual3(ceil(value.val));
}

[[nodiscard]] Float3 safe_fmod_vector(Float3 a, Float3 b) noexcept {
  const Bool3 nonzero = b != make_float3(0.0f);
  const Float3 safe_b = select(make_float3(1.0f), b, nonzero);
  return select(make_float3(0.0f), fmod(a, safe_b), nonzero);
}

[[nodiscard]] Dual3 dual_safe_fmod(const Dual3 &a,
                                   const Dual3 &b) noexcept {
  // Cycles intentionally treats modulo's derivatives as a passthrough from
  // the dividend; the divisor derivatives do not participate.
  return {.val = safe_fmod_vector(a.val, b.val), .dx = a.dx, .dy = a.dy};
}

[[nodiscard]] Dual3 dual_safe_floored_fmod(const Dual3 &a,
                                           const Dual3 &b) noexcept {
  const Bool3 nonzero = b.val != make_float3(0.0f);
  const Float3 safe_b = select(make_float3(1.0f), b.val, nonzero);
  const Float3 quotient_floor = floor(a.val / safe_b);
  const auto candidate =
      dual_subtract(a, dual_scale_components(b, quotient_floor));
  return select_dual3_components(nonzero, candidate, zero_dual3());
}

[[nodiscard]] Dual3 dual_wrap(const Dual3 &value, const Dual3 &maximum,
                              const Dual3 &minimum) noexcept {
  return dual_add(
      dual_safe_floored_fmod(dual_subtract(value, minimum),
                             dual_subtract(maximum, minimum)),
      minimum);
}

[[nodiscard]] Dual3 dual_minimum(const Dual3 &a, const Dual3 &b) noexcept {
  return select_dual3_components(a.val < b.val, a, b);
}

[[nodiscard]] Dual3 dual_maximum(const Dual3 &a, const Dual3 &b) noexcept {
  return select_dual3_components(a.val > b.val, a, b);
}

[[nodiscard]] Dual3 dual_absolute(const Dual3 &value) noexcept {
  return select_dual3_components(value.val > make_float3(0.0f), value,
                                 dual_negate(value));
}

[[nodiscard]] Dual3 dual_project(const Dual3 &value,
                                 const Dual3 &onto) noexcept {
  const Dual1 length_squared = dual_dot(onto, onto);
  const Bool nonzero = length_squared.val != 0.0f;
  const Dual1 safe_length_squared{
      .val = select(1.0f, length_squared.val, nonzero),
      .dx = length_squared.dx,
      .dy = length_squared.dy};
  const auto projected = dual_multiply(
      onto, dual_divide_unchecked(dual_dot(value, onto),
                                  safe_length_squared));
  return select_dual3(nonzero, projected, zero_dual3());
}

[[nodiscard]] Dual3 dual_reflect(const Dual3 &incident,
                                 const Dual3 &normal) noexcept {
  const Dual3 unit_normal = safe_normalize_dual(normal);
  return dual_subtract(
      incident,
      dual_scale(dual_multiply(unit_normal,
                               dual_dot(incident, unit_normal)),
                 Float{2.0f}));
}

[[nodiscard]] Dual3 dual_refract(const Dual3 &incident,
                                 const Dual3 &normal,
                                 const Dual1 &eta) noexcept {
  const Dual3 unit_normal = safe_normalize_dual(normal);
  const Dual1 normal_incident = dual_dot(incident, unit_normal);
  const Dual1 k = dual_subtract(
      constant_dual1(1.0f),
      dual_multiply(dual_multiply(eta, eta),
                    dual_subtract(constant_dual1(1.0f),
                                  dual_multiply(normal_incident,
                                                normal_incident))));
  Dual3 result = zero_dual3();
  $if (k.val >= 0.0f) {
    result = dual_subtract(
        dual_multiply(incident, eta),
        dual_multiply(
            unit_normal,
            dual_add(dual_multiply(eta, normal_incident), dual_sqrt(k))));
  };
  return result;
}

[[nodiscard]] Dual3 dual_faceforward(const Dual3 &vector,
                                     const Dual3 &incident,
                                     const Dual3 &reference) noexcept {
  return select_dual3(dual_dot(reference, incident).val < 0.0f, vector,
                      dual_negate(vector));
}

[[nodiscard]] Dual3 dual_sine(const Dual3 &value) noexcept {
  const Float3 sine = sin(value.val);
  const Float3 derivative = cos(value.val);
  return {.val = sine,
          .dx = derivative * value.dx,
          .dy = derivative * value.dy};
}

[[nodiscard]] Dual3 dual_cosine(const Dual3 &value) noexcept {
  const Float3 cosine = cos(value.val);
  const Float3 derivative = -sin(value.val);
  return {.val = cosine,
          .dx = derivative * value.dx,
          .dy = derivative * value.dy};
}

[[nodiscard]] Dual3 dual_tangent(const Dual3 &value) noexcept {
  const Float3 cosine = cos(value.val);
  const Bool3 nonzero = cosine != make_float3(0.0f);
  const Float3 safe_cosine = select(make_float3(1.0f), cosine, nonzero);
  const Float3 secant =
      select(make_float3(0.0f), 1.0f / safe_cosine, nonzero);
  const Float3 derivative = secant * secant;
  return {.val = tan(value.val),
          .dx = derivative * value.dx,
          .dy = derivative * value.dy};
}

[[nodiscard]] Float safe_power(Float base, Float exponent) noexcept {
  const auto base_is_zero = base == 0.0f;
  const auto exponent_is_zero = exponent == 0.0f;
  const auto integer_exponent = exponent == trunc(exponent);

  // Cycles returns before powf for a zero base. Selecting a benign operand
  // models that total control-flow semantics without recording an invalid
  // 0^negative operation into a branchless backend AST.
  const auto magnitude = pow(select(abs(base), 1.0f, base_is_zero), exponent);
  const auto odd_exponent = fmod(abs(exponent), 2.0f) != 0.0f;
  const auto signed_magnitude = select(
      magnitude,
      -magnitude,
      (base < 0.0f) & odd_exponent);
  auto result = select(
      0.0f,
      signed_magnitude,
      (base >= 0.0f) | integer_exponent);
  result = select(
      result,
      0.0f,
      base_is_zero & (exponent != 0.0f));
  return select(result, 1.0f, exponent_is_zero);
}

[[nodiscard]] Float3 safe_power_vector(Float3 base, Float3 exponent) noexcept {
  return make_float3(safe_power(base.x, exponent.x),
                     safe_power(base.y, exponent.y),
                     safe_power(base.z, exponent.z));
}

[[nodiscard]] Float3 safe_log_vector(Float3 value) noexcept {
  const Bool3 positive = value > make_float3(0.0f);
  const Float3 safe_value = select(make_float3(1.0f), value, positive);
  return select(make_float3(0.0f), log(safe_value), positive);
}

[[nodiscard]] Dual3 dual_safe_power(const Dual3 &base,
                                    const Dual3 &exponent) noexcept {
  const Float3 base_to_exponent_minus_one =
      safe_power_vector(base.val, exponent.val - 1.0f);
  const Float3 result = base.val * base_to_exponent_minus_one;
  const Float3 derivative_base =
      exponent.val * base_to_exponent_minus_one;
  const Float3 derivative_exponent = result * safe_log_vector(base.val);
  return {.val = result,
          .dx = derivative_base * base.dx +
                derivative_exponent * exponent.dx,
          .dy = derivative_base * base.dy +
                derivative_exponent * exponent.dy};
}

[[nodiscard]] constexpr bool vector_math_enabled(std::uint64_t mask,
                                                 NodeVectorMathType op) noexcept {
  const auto idx = static_cast<std::uint32_t>(op);
  return idx < 64u && (mask & (1ull << idx)) != 0ull;
}

// Filter both primal and derivative cases with the same recorded SVM op mask.
#define PSYCLES_VECTOR_OP(node) \
  if (vector_math_enabled(type_mask, node)) PSYCLES_VECTOR_MATH_CASE(node)

[[nodiscard]] VectorMathResult evaluate_primal(
    UInt type, Float3 a, Float3 b, Float3 c, Float scale,
    std::uint64_t type_mask) noexcept {
  const auto safe_divide = [](Float numerator, Float denominator) noexcept {
    const auto valid = denominator != 0.0f;
    return select(0.0f,
                  numerator / select(1.0f, denominator, valid),
                  valid);
  };
  const auto safe_divide_vector = [&](Float3 numerator,
                                    Float3 denominator) noexcept {
    return make_float3(safe_divide(numerator.x, denominator.x),
                       safe_divide(numerator.y, denominator.y),
                       safe_divide(numerator.z, denominator.z));
  };
  const auto safe_normalize_zero = [](Float3 input) noexcept {
    return native_vector_math::safe_normalize_nonzero(input);
  };
  const auto wrap_component = [](Float input,
                               Float maximum,
                               Float minimum) noexcept {
    const auto range = maximum - minimum;
    const auto valid = range != 0.0f;
    return select(minimum,
                  input - range *
                              floor((input - minimum) /
                                    select(1.0f, range, valid)),
                  valid);
  };

  VectorMathResult result{.value = 0.0f, .vector = make_float3(0.0f)};
  $switch (type) {
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_ADD) {
      result.vector = a + b;
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SUBTRACT) {
      result.vector = a - b;
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MULTIPLY) {
      result.vector = a * b;
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_DIVIDE) {
      result.vector = safe_divide_vector(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_CROSS_PRODUCT) {
      result.vector = cross(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_PROJECT) {
      const auto length_squared = dot(b, b);
      const auto valid = length_squared != 0.0f;
      result.vector = select(make_float3(0.0f),
                             safe_divide(dot(a, b), length_squared) * b,
                             valid);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_REFLECT) {
      const auto normal = safe_normalize_zero(b);
      result.vector = a - 2.0f * normal * dot(a, normal);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_DOT_PRODUCT) {
      result.value = dot(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_DISTANCE) {
      const auto delta = a - b;
      result.value = sqrt(dot(delta, delta));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_LENGTH) {
      result.value = sqrt(dot(a, a));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SCALE) {
      result.vector = a * scale;
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_NORMALIZE) {
      result.vector = safe_normalize_zero(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SNAP) {
      result.vector = floor(safe_divide_vector(a, b)) * b;
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_FLOOR) {
      result.vector = floor(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_CEIL) {
      result.vector = ceil(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MODULO) {
      result.vector = make_float3(
          select(0.0f, fmod(a.x, b.x), b.x != 0.0f),
          select(0.0f, fmod(a.y, b.y), b.y != 0.0f),
          select(0.0f, fmod(a.z, b.z), b.z != 0.0f));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_FRACTION) {
      result.vector = a - floor(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_ABSOLUTE) {
      result.vector = abs(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MINIMUM) {
      result.vector = min(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MAXIMUM) {
      result.vector = max(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_WRAP) {
      result.vector = make_float3(wrap_component(a.x, b.x, c.x),
                                  wrap_component(a.y, b.y, c.y),
                                  wrap_component(a.z, b.z, c.z));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SINE) {
      result.vector = make_float3(sin(a.x), sin(a.y), sin(a.z));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_COSINE) {
      result.vector = make_float3(cos(a.x), cos(a.y), cos(a.z));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_TANGENT) {
      result.vector = make_float3(tan(a.x), tan(a.y), tan(a.z));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_REFRACT) {
      const auto normal = safe_normalize_zero(b);
      const auto cosine = dot(normal, a);
      const auto k =
          1.0f - scale * scale * (1.0f - cosine * cosine);
      result.vector = select(
          make_float3(0.0f),
          scale * a -
              (scale * cosine + sqrt(max(k, 0.0f))) * normal,
          k >= 0.0f);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_FACEFORWARD) {
      result.vector = select(-a, a, dot(c, b) < 0.0f);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MULTIPLY_ADD) {
      result.vector = a * b + c;
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_POWER) {
      result.vector = safe_power_vector(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SIGN) {
      const auto sign_component = [](Float input) noexcept {
          return select(select(1.0f, -1.0f, input < 0.0f),
                        0.0f,
                        input == 0.0f);
      };
      result.vector = make_float3(sign_component(a.x),
                                  sign_component(a.y),
                                  sign_component(a.z));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_ROUND) {
      result.vector = floor(a + 0.5f);
    };
    $default {};
  };
  return result;
}

[[nodiscard]] DualVectorMathResult evaluate_dual(
    UInt type, const Dual3 &a, const Dual3 &b, const Dual3 &c,
    const Dual1 &param1, std::uint64_t type_mask) noexcept {
  DualVectorMathResult result{.value = zero_dual1(),
                              .vector = zero_dual3()};
  $switch (type) {
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_ADD) {
      result.vector = dual_add(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SUBTRACT) {
      result.vector = dual_subtract(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MULTIPLY) {
      result.vector = dual_multiply(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_DIVIDE) {
      result.vector = safe_dual_divide(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_CROSS_PRODUCT) {
      result.vector = dual_cross(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_PROJECT) {
      result.vector = dual_project(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_REFLECT) {
      result.vector = dual_reflect(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_DOT_PRODUCT) {
      result.value = dual_dot(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_DISTANCE) {
      result.value = dual_length(dual_subtract(a, b));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_LENGTH) {
      result.value = dual_length(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SCALE) {
      result.vector = dual_multiply(a, param1);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_NORMALIZE) {
      result.vector = safe_normalize_dual(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SNAP) {
      result.vector = dual_multiply(dual_floor(safe_dual_divide(a, b)), b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_FLOOR) {
      result.vector = dual_floor(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_CEIL) {
      result.vector = dual_ceil(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MODULO) {
      result.vector = dual_safe_fmod(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_FRACTION) {
      result.vector = dual_subtract(a, dual_floor(a));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_ABSOLUTE) {
      result.vector = dual_absolute(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MINIMUM) {
      result.vector = dual_minimum(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MAXIMUM) {
      result.vector = dual_maximum(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_WRAP) {
      result.vector = dual_wrap(a, b, c);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SINE) {
      result.vector = dual_sine(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_COSINE) {
      result.vector = dual_cosine(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_TANGENT) {
      result.vector = dual_tangent(a);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_REFRACT) {
      result.vector = dual_refract(a, b, param1);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_FACEFORWARD) {
      result.vector = dual_faceforward(a, b, c);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_MULTIPLY_ADD) {
      result.vector = dual_add(dual_multiply(a, b), c);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_POWER) {
      result.vector = dual_safe_power(a, b);
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_SIGN) {
      result.vector = constant_dual3(
          make_float3(select(select(1.0f, -1.0f, a.val.x < 0.0f), 0.0f,
                             a.val.x == 0.0f),
                      select(select(1.0f, -1.0f, a.val.y < 0.0f), 0.0f,
                             a.val.y == 0.0f),
                      select(select(1.0f, -1.0f, a.val.z < 0.0f), 0.0f,
                             a.val.z == 0.0f)));
    };
    PSYCLES_VECTOR_OP(NODE_VECTOR_MATH_ROUND) {
      result.vector = dual_floor(
          dual_add(a, constant_dual3(make_float3(0.5f))));
    };
    $default {};
  };
#undef PSYCLES_VECTOR_OP
  return result;
}

} // namespace

void node_vector_math(Cursor &cursor, Stack &stack, bool use_derivatives,
                      std::uint64_t type_mask) noexcept {
  const auto math_type = cursor.word();
  const auto a_x = cursor.word();
  const auto a_y = cursor.word();
  const auto a_z = cursor.word();
  const auto b_x = cursor.word();
  const auto b_y = cursor.word();
  const auto b_z = cursor.word();
  const auto c_x = cursor.word();
  const auto c_y = cursor.word();
  const auto c_z = cursor.word();
  const auto param1_bits = cursor.word();
  const auto packed_outputs = cursor.word();
  const auto value_offset = cursor.byte(packed_outputs, 0u);
  const auto vector_offset = cursor.byte(packed_outputs, 1u);

  static constexpr std::uint64_t uses_c_mask =
      (1ull << NODE_VECTOR_MATH_WRAP) |
      (1ull << NODE_VECTOR_MATH_FACEFORWARD) |
      (1ull << NODE_VECTOR_MATH_MULTIPLY_ADD);
  static constexpr std::uint64_t uses_param1_mask =
      (1ull << NODE_VECTOR_MATH_SCALE) |
      (1ull << NODE_VECTOR_MATH_REFRACT);
  static constexpr std::uint64_t unary_or_scale_mask =
      (1ull << NODE_VECTOR_MATH_LENGTH) |
      (1ull << NODE_VECTOR_MATH_SCALE) |
      (1ull << NODE_VECTOR_MATH_NORMALIZE) |
      (1ull << NODE_VECTOR_MATH_FLOOR) |
      (1ull << NODE_VECTOR_MATH_CEIL) |
      (1ull << NODE_VECTOR_MATH_FRACTION) |
      (1ull << NODE_VECTOR_MATH_ABSOLUTE) |
      (1ull << NODE_VECTOR_MATH_SINE) |
      (1ull << NODE_VECTOR_MATH_COSINE) |
      (1ull << NODE_VECTOR_MATH_TANGENT) |
      (1ull << NODE_VECTOR_MATH_SIGN) |
      (1ull << NODE_VECTOR_MATH_ROUND);
  const bool needs_b = (type_mask & ~unary_or_scale_mask) != 0ull;
  const bool needs_c = (type_mask & uses_c_mask) != 0ull;
  const bool needs_param1 = (type_mask & uses_param1_mask) != 0ull;
  static constexpr std::uint64_t scalar_out_mask =
      (1ull << NODE_VECTOR_MATH_DOT_PRODUCT) |
      (1ull << NODE_VECTOR_MATH_DISTANCE) |
      (1ull << NODE_VECTOR_MATH_LENGTH);
  const bool may_write_value = (type_mask & scalar_out_mask) != 0ull;
  const bool may_write_vector = (type_mask & ~scalar_out_mask) != 0ull;

  if (use_derivatives) {
    const auto a = stack_load_input_dual_float3(stack, a_x, a_y, a_z);
    const auto b = needs_b ? stack_load_input_dual_float3(stack, b_x, b_y, b_z)
                           : zero_dual3();
    const auto c = needs_c ? stack_load_input_dual_float3(stack, c_x, c_y, c_z)
                           : zero_dual3();
    const auto p1 = needs_param1 ? stack_load_input_dual_float(stack, param1_bits)
                                 : zero_dual1();
    const auto result = evaluate_dual(math_type, a, b, c, p1, type_mask);
    if (may_write_value) {
      stack_store_dual1_if_valid(stack, value_offset, result.value);
    }
    if (may_write_vector) {
      stack_store_dual3_if_valid(stack, vector_offset, result.vector);
    }
  } else {
    const auto a = stack_load_input_float3(stack, a_x, a_y, a_z);
    const Float3 b = needs_b ? stack_load_input_float3(stack, b_x, b_y, b_z)
                             : Float3{make_float3(0.0f)};
    const Float3 c = needs_c ? stack_load_input_float3(stack, c_x, c_y, c_z)
                             : Float3{make_float3(0.0f)};
    const Float p1 = needs_param1 ? stack_load_input_float(stack, param1_bits)
                                  : Float{0.0f};
    const auto result = evaluate_primal(math_type, a, b, c, p1, type_mask);
    if (may_write_value) {
      stack_store_float_if_valid(stack, value_offset, result.value);
    }
    if (may_write_vector) {
      stack_store_float3_if_valid(stack, vector_offset, result.vector);
    }
  }
}

} // namespace psycles::luisa_backend::cycles_svm::detail

#undef PSYCLES_VECTOR_MATH_CASE
