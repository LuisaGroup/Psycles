#include "../src/render/integrators/transport/mlt/batch.h"

#include <algorithm>
#include <cstdint>
#include <iostream>

int main() {
  using psycles::render::detail::mlt::Batch;
  psycles::scene::IntegratorConfig config{};
  config.mlt_bootstrap_samples = 90000u;
  const auto cpu = Batch::for_render(config, true, 100000u, 3u, 14u);
  const auto gpu = Batch::for_render(config, false, 100000u, 3u, 0u);
  if (cpu.tile != 4096u || cpu.chains != 256u || cpu.depth != 10u ||
      gpu.tile != 65536u || gpu.chains != 32768u || gpu.depth != 1u ||
      cpu.bootstrap != 90000u || gpu.bootstrap != cpu.bootstrap ||
      Batch::staged_lane_limit(config) != gpu.tile) {
    std::cerr << "Unexpected default MLT batch limits\n";
    return 1;
  }

  config.mlt_bootstrap_samples = 0u;
  config.mlt_num_chains = 17u;
  const auto first = Batch::for_render(config, true, 3u, 4u, 6u);
  const auto progressive = Batch::for_render(config, true, 3u, 0u, 6u);
  if (first.lanes() != 12u || first.bootstrap != 1u || first.chains != 12u ||
      first.mutations_per_chain(4u) != 1u || progressive.lanes() != 17u ||
      progressive.chains != 17u || progressive.mutations_per_chain(10u) != 2u ||
      progressive.splat_scale(10u) != 30.f / 34.f) {
    std::cerr << "Bootstrap, chain growth or rounded normalization mismatch\n";
    return 2;
  }

  // The smallest first crop cannot fix capacity for a progressive session.
  if (Batch::staged_lane_limit(config) != 17u) { return 5; }
  config.mlt_bootstrap_samples = 8192u;
  for (const auto chains : {0u, 2048u, 8193u, 70001u, UINT32_MAX}) {
    config.mlt_num_chains = chains;
    const auto limit = Batch::staged_lane_limit(config);
    if (limit != (chains ? std::max(8192u, chains) : 32768u)) { return 6; }
    for (const auto pixels : {1u, 1111u, 1048576u, UINT32_MAX}) {
      for (const auto samples : {0u, 1u, 16u, UINT32_MAX}) {
        if (Batch::for_render(config, false, pixels, samples, 4u).lanes() > limit) {
          std::cerr << "Staged MLT dispatch exceeds the session lane bound\n";
          return 7;
        }
      }
    }
  }

  // A small user-selected chain count can exceed 32-bit mutation counts.
  config.mlt_bootstrap_samples = 0u;
  config.mlt_num_chains = 1u;
  const auto large = Batch::for_render(config, false, 1u << 24u, 512u, 5u);
  if (large.mutations_per_chain(512u) != (std::uint64_t{1} << 33u) ||
      large.splat_scale(512u) != 1.f) {
    std::cerr << "Mutation count overflow\n";
    return 3;
  }
  std::uint32_t chunks = 0u;
  std::uint64_t counted = 0u;
  bool invalid = false;
  large.record_mutations(512u, [&](std::uint32_t steps, bool last) {
    ++chunks;
    counted += steps;
    invalid |= steps != (last ? 2u : UINT32_MAX) || last != (chunks == 3u);
  });
  if (invalid || chunks != 3u || counted != large.mutations_per_chain(512u)) {
    std::cerr << "Device counter range does not cover the requested chain\n";
    return 4;
  }
  return 0;
}
