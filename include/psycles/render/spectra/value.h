#pragma once

#include <luisa/core/stl/vector.h>
#include <luisa/dsl/sugar.h>

#include <array>
#include <cstdint>
#include <optional>
#include <source_location>
#include <utility>
#include <variant>

namespace psycles::render {

// Register-friendly spectral storage: never uses GPU Local<float>, matching
// scalar (dim=1), vec3 (dim=3: srgb & xyz3), vec4 (dim=4: hero_4), vec8
// (dim=8: 2x Float4 for hero_8), or chunked Float4 vector (custom dim > 8).
class SampledSpectrum final {
public:
  using Storage = std::variant<
      luisa::compute::Float,
      luisa::compute::Float3,
      luisa::compute::Float4,
      std::array<luisa::compute::Float4, 2u>,
      luisa::vector<luisa::compute::Float4>>;

private:
  std::uint32_t _dim{3u};
  Storage _data{luisa::compute::Float3{}};

  SampledSpectrum(std::uint32_t dim, Storage data) noexcept
      : _dim{dim}, _data{std::move(data)} {}

public:
  // Default construction uses 3-lane Float3 (zero-overhead default profile).
  SampledSpectrum() noexcept = default;
  SampledSpectrum(const SampledSpectrum &other) noexcept;
  SampledSpectrum(SampledSpectrum &&) noexcept = default;
  SampledSpectrum &operator=(const SampledSpectrum &other) noexcept;
  SampledSpectrum &operator=(SampledSpectrum &&other) noexcept;

  // Assigns into existing DSL storage if matching representation, otherwise
  // rebinds host variant metadata + DSL Vars (used when initializing fields
  // constructed before active dimension was known).
  void assign_or_rebind(const SampledSpectrum &other) noexcept;

  [[nodiscard]] static SampledSpectrum zero(std::uint32_t dim) noexcept;
  [[nodiscard]] static SampledSpectrum one(std::uint32_t dim) noexcept;
  [[nodiscard]] static SampledSpectrum constant(
      std::uint32_t dim, luisa::compute::Expr<float> scalar) noexcept;
  [[nodiscard]] static SampledSpectrum from_scalar(
      luisa::compute::Expr<float> value) noexcept;
  [[nodiscard]] static SampledSpectrum from_vec3(
      luisa::compute::Expr<luisa::float3> value) noexcept;
  [[nodiscard]] static SampledSpectrum from_vec4(
      luisa::compute::Expr<luisa::float4> value) noexcept;
  [[nodiscard]] static SampledSpectrum from_vec8(
      luisa::compute::Expr<luisa::float4> lo,
      luisa::compute::Expr<luisa::float4> hi) noexcept;
  [[nodiscard]] static SampledSpectrum from_chunks(
      std::uint32_t dim,
      luisa::vector<luisa::compute::Float4> chunks) noexcept;

  [[nodiscard]] std::uint32_t dim() const noexcept { return _dim; }
  [[nodiscard]] std::uint32_t chunk_count() const noexcept;

  [[nodiscard]] bool is_scalar() const noexcept {
    return std::holds_alternative<luisa::compute::Float>(_data);
  }
  [[nodiscard]] bool is_vec3() const noexcept {
    return std::holds_alternative<luisa::compute::Float3>(_data);
  }
  [[nodiscard]] bool is_vec4() const noexcept {
    return std::holds_alternative<luisa::compute::Float4>(_data);
  }
  [[nodiscard]] bool is_vec8() const noexcept {
    return std::holds_alternative<std::array<luisa::compute::Float4, 2u>>(_data);
  }
  [[nodiscard]] bool is_chunked() const noexcept {
    return std::holds_alternative<luisa::vector<luisa::compute::Float4>>(_data);
  }

  [[nodiscard]] const luisa::compute::Float &scalar(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::compute::Float &scalar(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const luisa::compute::Float3 &vec3(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::compute::Float3 &vec3(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const luisa::compute::Float4 &vec4(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::compute::Float4 &vec4(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const std::array<luisa::compute::Float4, 2u> &vec8(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] std::array<luisa::compute::Float4, 2u> &vec8(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] const luisa::vector<luisa::compute::Float4> &chunks(
      std::source_location loc = std::source_location::current()) const noexcept;
  [[nodiscard]] luisa::vector<luisa::compute::Float4> &chunks(
      std::source_location loc = std::source_location::current()) noexcept;

  [[nodiscard]] luisa::compute::Float hero() const noexcept;
  [[nodiscard]] luisa::compute::Float lane(std::uint32_t idx) const noexcept;
  void set_lane(std::uint32_t idx, luisa::compute::Expr<float> value) noexcept;

  // Returns first 4 lanes padded with lane(0) or 0 for legacy 4-lane interop.
  [[nodiscard]] luisa::compute::Float4 chunk_at(std::uint32_t chunk_idx) const noexcept;

  void terminate_secondary() noexcept;

  SampledSpectrum &operator+=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator-=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator*=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator/=(const SampledSpectrum &rhs) noexcept;
  SampledSpectrum &operator*=(luisa::compute::Expr<float> s) noexcept;
  SampledSpectrum &operator/=(luisa::compute::Expr<float> s) noexcept;

private:
  [[nodiscard]] static SampledSpectrum add_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum sub_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum mul_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum div_impl(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
  [[nodiscard]] static SampledSpectrum scale_impl(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept;
  [[nodiscard]] static SampledSpectrum div_scale_impl(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept;
  [[nodiscard]] static SampledSpectrum select_impl(
      const SampledSpectrum &false_val, const SampledSpectrum &true_val,
      luisa::compute::Expr<bool> predicate) noexcept;
  [[nodiscard]] static SampledSpectrum exp_impl(
      const SampledSpectrum &s) noexcept;
  [[nodiscard]] static SampledSpectrum sqrt_impl(
      const SampledSpectrum &s) noexcept;

public:
  // Hidden friends ensure ADL-only lookup on SampledSpectrum and never hide
  // LuisaCompute DSL global operators/functions inside psycles::render.
  [[nodiscard]] friend SampledSpectrum operator+(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return add_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator-(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return sub_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator*(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return mul_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator/(
      const SampledSpectrum &a, const SampledSpectrum &b) noexcept {
    return div_impl(a, b);
  }
  [[nodiscard]] friend SampledSpectrum operator*(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept {
    return scale_impl(a, s);
  }
  [[nodiscard]] friend SampledSpectrum operator*(
      luisa::compute::Expr<float> s, const SampledSpectrum &a) noexcept {
    return scale_impl(a, s);
  }
  [[nodiscard]] friend SampledSpectrum operator/(
      const SampledSpectrum &a, luisa::compute::Expr<float> s) noexcept {
    return div_scale_impl(a, s);
  }
  [[nodiscard]] friend SampledSpectrum select(
      const SampledSpectrum &false_val, const SampledSpectrum &true_val,
      luisa::compute::Expr<bool> predicate) noexcept {
    return select_impl(false_val, true_val, predicate);
  }
  friend SampledSpectrum spec_select(
      const SampledSpectrum &false_val, const SampledSpectrum &true_val,
      luisa::compute::Expr<bool> predicate) noexcept;
  [[nodiscard]] friend SampledSpectrum exp(
      const SampledSpectrum &s) noexcept {
    return exp_impl(s);
  }
  [[nodiscard]] friend SampledSpectrum sqrt(
      const SampledSpectrum &s) noexcept {
    return sqrt_impl(s);
  }
};
[[nodiscard]] luisa::compute::Float max_component(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Float max_abs_component(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Float min_component(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Float average(
    const SampledSpectrum &s,
    luisa::compute::Expr<bool> secondary_terminated = false) noexcept;
[[nodiscard]] luisa::compute::Bool any_nonzero(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] luisa::compute::Bool all_zero(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] luisa::compute::Bool all_finite(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] SampledSpectrum clamp_nonnegative(
    const SampledSpectrum &s) noexcept;
[[nodiscard]] SampledSpectrum safe_div(
    const SampledSpectrum &num, const SampledSpectrum &den) noexcept;
[[nodiscard]] SampledSpectrum spec_max(
    const SampledSpectrum &a, const SampledSpectrum &b) noexcept;
[[nodiscard]] SampledSpectrum spec_max(
    const SampledSpectrum &a, luisa::compute::Expr<float> scalar) noexcept;
[[nodiscard]] SampledSpectrum spec_clamp(
    const SampledSpectrum &a, luisa::compute::Expr<float> lo,
    luisa::compute::Expr<float> hi) noexcept;
[[nodiscard]] SampledSpectrum spec_lerp(
    const SampledSpectrum &a, const SampledSpectrum &b,
    const SampledSpectrum &t) noexcept;
[[nodiscard]] SampledSpectrum spec_select(
    const SampledSpectrum &false_val, const SampledSpectrum &true_val,
    luisa::compute::Expr<bool> predicate) noexcept;
[[nodiscard]] SampledSpectrum spec_pow(
    const SampledSpectrum &a, luisa::compute::Expr<float> exponent) noexcept;
[[nodiscard]] SampledSpectrum spec_square(
    const SampledSpectrum &a) noexcept;
[[nodiscard]] luisa::compute::Bool spec_any_greater(
    const SampledSpectrum &a, luisa::compute::Expr<float> threshold) noexcept;
[[nodiscard]] luisa::compute::Float3 spec_component_ratio(
    const SampledSpectrum &num, const SampledSpectrum &den,
    luisa::compute::Expr<bool> secondary_terminated) noexcept;

struct SampledWavelengths {
  SampledSpectrum lambdas;
  SampledSpectrum pdfs;
  luisa::compute::Bool secondary_terminated{false};
  // Canonical xyz3 coordinates & hero index (nullopt on non-xyz3 plugins).
  std::optional<luisa::compute::UInt> hero_index{};
  std::optional<luisa::compute::Float3> raw_lambdas_xyz{};
};

} // namespace psycles::render

namespace psycles::render::spectra {

[[nodiscard]] inline luisa::compute::Float avg_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated,
    std::uint32_t lane_count) noexcept {
  if (lane_count == 3u) {
    return luisa::compute::select(
        (v.x + v.y + v.z) * (1.0f / 3.0f), v.x, secondary_terminated);
  }
  return luisa::compute::select(
      (v.x + v.y + v.z + v.w) * 0.25f, v.x, secondary_terminated);
}

[[nodiscard]] inline luisa::compute::Float max_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated) noexcept {
  return luisa::compute::select(
      luisa::compute::max(luisa::compute::max(v.x, v.y),
                          luisa::compute::max(v.z, v.w)),
      v.x, secondary_terminated);
}

[[nodiscard]] inline luisa::compute::Float max_abs_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated) noexcept {
  const auto a = luisa::compute::abs(v);
  return luisa::compute::select(
      luisa::compute::max(luisa::compute::max(a.x, a.y),
                          luisa::compute::max(a.z, a.w)),
      a.x, secondary_terminated);
}

[[nodiscard]] inline luisa::compute::Float min_active(
    luisa::compute::Expr<luisa::float4> v,
    luisa::compute::Expr<bool> secondary_terminated) noexcept {
  return luisa::compute::select(
      luisa::compute::min(luisa::compute::min(v.x, v.y),
                          luisa::compute::min(v.z, v.w)),
      v.x, secondary_terminated);
}

} // namespace psycles::render::spectra
