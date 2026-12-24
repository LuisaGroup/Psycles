#pragma once

#include "../../../sensors/pixel_index.h"

#include <cstdint>

namespace psycles::render::detail::nrc {

// The camera uses top-down coordinates in the full raster. Temporary records
// and film use the local lane. Only the full-raster key may seed the path.
template<typename UInt>
struct NrcRasterKey {
  UInt pixel;

  [[nodiscard]] auto path_input(const UInt &pass_seed) const noexcept {
    return pixel ^ pass_seed ^ 0xbb67ae85u;
  }

  [[nodiscard]] auto filter_input(const UInt &seed) const noexcept {
    return pixel ^ (seed * 0x9e3779b9u) ^ 0x13579bdfu;
  }
};

template<typename Window, typename UInt>
[[nodiscard]] inline NrcRasterKey<UInt> nrc_raster_key(
    const Window &cam, const UInt &x, const UInt &y) noexcept {
  return {sensors::full_raster_pixel(cam, x, y)};
}

// Called only for a scattering surface below the bounce limit, after the
// analytic emission term. A hit replaces *both* local NEE and continuation.
// The branch callback records device control flow or runs ordinary host code.
template<typename Mode, typename Ready, typename Delta, typename Spread,
         typename Branch, typename Query, typename Direct, typename Scatter>
inline void visit_nrc_surface(const Mode &mode, const Ready &ready,
                              const Delta &delta_only, const Spread &spread,
                              Branch branch, Query query, Direct nee, Scatter scatter) {
  const auto requested = (mode == 1u) | ((mode == 0u) & spread);
  branch(ready & !delta_only & requested, query, [&] {
    branch(!delta_only, nee, [] {});
    scatter();
  });
}

// Both networks predict radiance divided by reflectance. Keep the original
// multiplication order and allow the portable path to compute this before
// the cooperative block loads its network parameters.
template<typename Beta, typename Reflectance>
[[nodiscard]] inline auto nrc_suffix_weight(const Beta &beta, const Reflectance &rho) {
  return beta * rho;
}

template<typename Prefix, typename Weight, typename Prediction, typename Sanitize>
[[nodiscard]] inline auto nrc_add_suffix(const Prefix &prefix, const Weight &weight,
                                         const Prediction &prediction, Sanitize sanitize) {
  return prefix + sanitize(weight * prediction);
}

// Each in-bounds lane reaches the same delayed commit, even with no query.
// The trace stage writes only its temporary records.
template<typename Film, typename Counts, typename Index, typename Value>
inline void nrc_commit_sample(Film &film, Counts &counts, const Index &id, const Value &value) {
  const auto previous = film.read(id);
  film.write(id, previous + value);
  counts.write(id, counts.read(id) + 1u);
}

// Keep the override lazy. A forced FP32 comparison never probes a backend.
template<typename Supports>
[[nodiscard]] inline bool nrc_use_cooperative(std::uint32_t mode, Supports supports) {
  return (mode & 0x200u) == 0u && supports();
}

struct NrcTrainingSchedule {
  std::uint32_t steps;
  std::uint32_t rounds;

  [[nodiscard]] constexpr std::uint32_t steps_in_round(std::uint32_t round) const noexcept {
    const auto each = steps / rounds;
    return round + 1u == rounds ? steps - round * each : each;
  }

  template<typename TraceAndFinalize, typename TrainStep>
  void record(TraceAndFinalize prepare, TrainStep train) const {
    for (std::uint32_t round = 0u; round < rounds; ++round) {
      const auto seed = prepare(round);
      const auto count = steps_in_round(round);
      for (std::uint32_t i = 0u; i < count; ++i) {
        train(seed);
      }
    }
  }
};

// The last round absorbs the remainder. Every round traces fresh training
// paths, builds targets against the previous EMA and then publishes updates.
[[nodiscard]] constexpr NrcTrainingSchedule nrc_training_schedule(
    bool ready, std::uint32_t warmup_steps, std::uint32_t steps_per_pass) noexcept {
  const auto steps = !ready && warmup_steps > steps_per_pass ? warmup_steps : steps_per_pass;
  const auto rounds = !ready && steps >= 4u ? (steps >= 8u ? 4u : steps / 2u) : 1u;
  return {steps, rounds};
}

} // namespace psycles::render::detail::nrc
