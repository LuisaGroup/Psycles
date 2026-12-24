#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace psycles::render {

inline constexpr auto luisa_wavefront_auto_tail_threshold =
    std::numeric_limits<std::uint32_t>::max();

enum class LuisaPathScheduler : std::uint8_t {
  megakernel,
  megakernel_per_sample,
  wavefront,
  wavefront_graph,
  wavefront_staged,
  persistent,
};

[[nodiscard]] constexpr std::string_view
luisa_path_scheduler_name(LuisaPathScheduler scheduler) noexcept {
  switch (scheduler) {
  case LuisaPathScheduler::megakernel:
    return "megakernel";
  case LuisaPathScheduler::megakernel_per_sample:
    return "megakernel-per-sample";
  case LuisaPathScheduler::wavefront:
    return "wavefront";
  case LuisaPathScheduler::wavefront_graph:
    return "wavefront-graph";
  case LuisaPathScheduler::wavefront_staged:
    return "wavefront-staged";
  case LuisaPathScheduler::persistent:
    return "persistent";
  }
  return {};
}

[[nodiscard]] constexpr std::optional<LuisaPathScheduler>
parse_luisa_path_scheduler(std::string_view name) noexcept {
  if (name == "megakernel") {
    return LuisaPathScheduler::megakernel;
  }
  if (name == "megakernel-per-sample") {
    return LuisaPathScheduler::megakernel_per_sample;
  }
  if (name == "wavefront") {
    return LuisaPathScheduler::wavefront;
  }
  if (name == "wavefront-graph") {
    return LuisaPathScheduler::wavefront_graph;
  }
  if (name == "wavefront-staged") {
    return LuisaPathScheduler::wavefront_staged;
  }
  if (name == "persistent") {
    return LuisaPathScheduler::persistent;
  }
  return std::nullopt;
}

[[nodiscard]] constexpr bool
valid_luisa_execution_block_size(std::uint32_t size) noexcept {
  // Mirrors the Luisa DSL workgroup contract, so invalid scheduler options
  // are rejected before shader AST construction reaches set_block_size().
  return size >= 32u && size <= 1024u && size % 32u == 0u;
}

[[nodiscard]] constexpr bool
valid_luisa_wavefront_execution_block_size(std::uint32_t size) noexcept {
  return valid_luisa_execution_block_size(size);
}

[[nodiscard]] constexpr bool
valid_luisa_persistent_scheduler_shape(std::uint32_t worker_count,
                                       std::uint32_t block_size,
                                       std::uint32_t fetch_size) noexcept {
  return worker_count != 0u && valid_luisa_execution_block_size(block_size) &&
         fetch_size != 0u &&
         static_cast<std::uint64_t>(block_size) * fetch_size <=
             std::numeric_limits<std::uint32_t>::max();
}

// The serial megakernel gives one invocation exclusive ownership of a pixel
// and loops over its sample batch. Every other mode launches the Cartesian
// product of pixels and samples and therefore requires race-free film writes.
[[nodiscard]] constexpr bool luisa_path_scheduler_uses_per_sample_dispatch(
    LuisaPathScheduler scheduler) noexcept {
  return scheduler != LuisaPathScheduler::megakernel;
}

// Scheduler policy and coroutine partitioning are orthogonal. Every
// coroutine scheduler consumes the same Cycles-stage CoroGraph so measured
// differences describe scheduling alone; the two megakernels contain no
// suspension points and remain the unsplit baselines.
[[nodiscard]] constexpr bool luisa_path_scheduler_uses_cycles_stage_partition(
    LuisaPathScheduler scheduler) noexcept {
  switch (scheduler) {
  case LuisaPathScheduler::wavefront:
  case LuisaPathScheduler::wavefront_graph:
  case LuisaPathScheduler::wavefront_staged:
  case LuisaPathScheduler::persistent:
    return true;
  case LuisaPathScheduler::megakernel:
  case LuisaPathScheduler::megakernel_per_sample:
    return false;
  }
  return false;
}

} // namespace psycles::render
