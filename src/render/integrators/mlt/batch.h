#pragma once

#include <psycles/scene/render.h>

#include <algorithm>
#include <cstdint>

namespace psycles::luisa_backend::detail::mlt {

// The chain count and bootstrap tile are part of the sampling sequence.
// Frame capacity may throttle execution but cannot change either count.
struct Batch {
  std::uint32_t pixels;
  std::uint32_t bootstrap;
  std::uint32_t tile;
  std::uint32_t chains;
  std::uint32_t depth;

  [[nodiscard]] static constexpr Batch for_render(
      const contract::IntegratorConfig &cfg, bool scalar, std::uint32_t pixels,
      std::uint32_t samples, std::uint32_t bounces) noexcept {
    const auto n = std::max(1u, cfg.mlt_bootstrap_samples);
    const auto desired = cfg.mlt_num_chains ? cfg.mlt_num_chains :
                         std::min(pixels, scalar ? 256u : 32768u);
    // A zero sample count is a progressive memory query, so cover any
    // future batch up to the configured chain limit.
    const auto available = samples ? std::uint64_t{pixels} * samples : UINT64_MAX;
    const auto chains = static_cast<std::uint32_t>(std::min<std::uint64_t>(desired, available));
    return {pixels, n, std::min(n, scalar ? 4096u : 65536u),
            std::max(1u, chains), std::clamp(bounces, 1u, 10u)};
  }

  [[nodiscard]] constexpr std::uint32_t lanes() const noexcept {
    return std::max(tile, chains);
  }

  [[nodiscard]] constexpr std::uint64_t mutations_per_chain(std::uint32_t samples) const noexcept {
    const auto total = std::uint64_t{pixels} * samples;
    return std::max<std::uint64_t>(1u, (total + chains - 1u) / chains);
  }

  [[nodiscard]] constexpr float splat_scale(std::uint32_t samples) const noexcept {
    const auto actual = mutations_per_chain(samples) * chains;
    return static_cast<float>((static_cast<double>(pixels) / static_cast<double>(actual)) * samples);
  }
};

} // namespace psycles::luisa_backend::detail::mlt
