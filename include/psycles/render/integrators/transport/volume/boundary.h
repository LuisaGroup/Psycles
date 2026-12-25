#pragma once

#include <psycles/render/path_flags.h>
#include <psycles/render/integrators/transport/state.h>
#include <psycles/render/spectra/value.h>
#include <psycles/render/integrators/transport/surface/ray.h>

#include <type_traits>

namespace psycles::render::volume::boundary {

template<typename Value>
struct Continuation {
  Value throughput;
  luisa::compute::UInt bounds_bounce;
  luisa::compute::UInt rng_offset;
  luisa::compute::Float ray_tmin;
  luisa::compute::Bool valid;
};

// Cycles integrate_surface_terminate + integrate_surface_volume_only_bounce.
// No surface/transparent bounce counters, visibility, MIS state, differential,
// or ray origin/direction change at a pure volume boundary; the caller commits
// the boundary hit as the next ray.self identity (matching Cycles' isect).
template<typename Throughput>
[[nodiscard]] inline auto advance(
    const Throughput &throughput,
    luisa::compute::Expr<std::uint32_t> bounds_bounce,
    luisa::compute::Expr<std::uint32_t> rng_offset,
    luisa::compute::Expr<float> ray_tmin,
    luisa::compute::Expr<float> ray_length,
    luisa::compute::Expr<float> continuation_probability,
    luisa::compute::Expr<std::uint32_t> path_flag) noexcept {
  using namespace luisa::compute;
  const Float probability = select(continuation_probability, 0.0f,
      (path_flag & path_flag::terminate_on_next_surface) != 0u);
  using Value = std::conditional_t<std::is_same_v<Throughput, SampledSpectrum>,
                                   SampledSpectrum, Float3>;
  Continuation<Value> result{
      .throughput = Value{throughput},
      .bounds_bounce = UInt{bounds_bounce},
      .rng_offset = UInt{rng_offset},
      .ray_tmin = Float{ray_tmin},
      .valid = probability != 0.0f};
  $if(result.valid) {
    $if(probability != 1.0f) { result.throughput /= probability; };
    result.bounds_bounce += 1u;
    result.valid = result.bounds_bounce <= 1024u; // VOLUME_BOUNDS_MAX
    $if(result.valid) {
      result.rng_offset += integrators::transport::state::bounce_dimension_count;
      result.ray_tmin = surface_ray::intersection_t_offset(ray_length);
    };
  };
  return result;
}

} // namespace psycles::render::volume::boundary
