#include "../src/render/integrators/transport/mlt/batch.h"

#include <cstdint>
#include <iostream>

int main() {
  using psycles::luisa_backend::detail::mlt::Batch;
  psycles::contract::IntegratorConfig config{};
  config.mlt_bootstrap_samples = 90000u;
  const auto cpu = Batch::for_render(config, true, 100000u, 3u, 14u);
  const auto gpu = Batch::for_render(config, false, 100000u, 3u, 0u);
  if (cpu.tile != 4096u || cpu.chains != 256u || cpu.depth != 10u ||
      gpu.tile != 65536u || gpu.chains != 32768u || gpu.depth != 1u ||
      cpu.bootstrap != 90000u || gpu.bootstrap != cpu.bootstrap) {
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

  // A small user-selected chain count can exceed 32-bit mutation counts.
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
