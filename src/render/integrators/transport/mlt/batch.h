#pragma once

#include "../bidir/depth.h"

#include <psycles/scene/render.h>

#include <algorithm>
#include <cstdint>

namespace psycles::render::detail::mlt {

// The chain count and bootstrap tile are part of the sampling sequence.
// Frame capacity may throttle execution but cannot change either count.
// Bootstrap addresses are absolute path indices. Mutations use the global
// iteration modulo 2^32, including when one chain spans multiple dispatches.
struct Range {
  static constexpr std::uint32_t bootstrap = 0u;
  static constexpr std::uint32_t replay = 1u;
  static constexpr std::uint32_t mutate = 2u;

  std::uint32_t lanes;
  std::uint32_t phase;
  std::uint32_t offset;
  std::uint32_t steps;
  float normalization;
};

struct Batch {
  std::uint32_t pixels;
  std::uint32_t bootstrap;
  std::uint32_t tile;
  std::uint32_t chains;
  std::uint32_t depth;

  [[nodiscard]] static constexpr Batch for_render(
      const scene::IntegratorConfig &cfg, bool scalar, std::uint32_t pixels,
      std::uint32_t samples, std::uint32_t bounces) noexcept {
    return make(cfg.mlt_bootstrap_samples, cfg.mlt_num_chains, scalar ? 256u : 32768u,
                scalar ? 4096u : 65536u, pixels, samples, bounces);
  }

  // Staged traversal uses the parallel layout. Bootstrap and mutations
  // reuse the same slots. The session can grow beyond its first crop.
  [[nodiscard]] static constexpr std::uint32_t staged_lane_limit(
      const scene::IntegratorConfig &cfg) noexcept {
    return for_render(cfg, false, UINT32_MAX, 0u, 1u).lanes();
  }

  [[nodiscard]] static constexpr Batch make(
      std::uint32_t bootstrap, std::uint32_t requested, std::uint32_t chain_limit,
      std::uint32_t tile_limit, std::uint32_t pixels, std::uint32_t samples,
      std::uint32_t bounces) noexcept {
    const auto n = std::max(1u, bootstrap);
    const auto desired = requested ? requested : std::min(pixels, chain_limit);
    // A zero sample count is a progressive memory query, so cover any
    // future batch up to the configured chain limit.
    const auto available = samples ? std::uint64_t{pixels} * samples : UINT64_MAX;
    const auto chains = static_cast<std::uint32_t>(std::min<std::uint64_t>(desired, available));
    return {pixels, n, std::min(n, tile_limit),
            std::max(1u, chains), bidir::subpath_depth(bounces)};
  }

  [[nodiscard]] constexpr std::uint32_t lanes() const noexcept {
    return std::max(tile, chains);
  }

  [[nodiscard]] constexpr std::uint64_t mutations_per_chain(std::uint32_t samples) const noexcept {
    const auto total = std::uint64_t{pixels} * samples;
    return std::max<std::uint64_t>(1u, (total + chains - 1u) / chains);
  }

  // A device kernel and its normalization counters may consume at most
  // UINT32_MAX mutations per chain before the host must drain the counters.
  template<typename Dispatch>
  constexpr void record_mutations(std::uint32_t samples, Dispatch &&dispatch) const {
    auto remaining = mutations_per_chain(samples);
    while (remaining) {
      const auto count = static_cast<std::uint32_t>(std::min<std::uint64_t>(remaining, UINT32_MAX));
      remaining -= count;
      dispatch(count, remaining == 0u);
    }
  }

  template<typename Dispatch>
  constexpr void record_bootstrap(Dispatch &&dispatch) const {
    for (std::uint32_t offset = 0u; offset < bootstrap;) {
      const auto count = std::min(tile, bootstrap - offset);
      dispatch(Range{count, Range::bootstrap, offset, 1u, 0.f});
      offset += count;
    }
  }

  template<typename Dispatch>
  constexpr void record_chains(std::uint32_t samples, float normalization, Dispatch &&dispatch) const {
    dispatch(Range{chains, Range::replay, 0u, 1u, 0.f});
    std::uint32_t first = 1u;
    record_mutations(samples, [&](std::uint32_t count, bool) {
      dispatch(Range{chains, Range::mutate, first, count, normalization});
      first += count;
    });
  }

  [[nodiscard]] constexpr float splat_scale(std::uint32_t samples) const noexcept {
    const auto actual = mutations_per_chain(samples) * chains;
    return static_cast<float>((static_cast<double>(pixels) / static_cast<double>(actual)) * samples);
  }
};

} // namespace psycles::render::detail::mlt
