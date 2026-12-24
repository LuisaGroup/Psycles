#pragma once

#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace psycles::render {

inline constexpr auto wavefront_auto_tail_threshold =
    std::numeric_limits<std::uint32_t>::max();

enum class PathScheduler : std::uint8_t {
  megakernel,
  megakernel_per_sample,
  wavefront,
  wavefront_graph,
  wavefront_staged,
  persistent,
};

[[nodiscard]] constexpr std::string_view
path_scheduler_name(PathScheduler scheduler) noexcept {
  switch (scheduler) {
  case PathScheduler::megakernel:
    return "megakernel";
  case PathScheduler::megakernel_per_sample:
    return "megakernel-per-sample";
  case PathScheduler::wavefront:
    return "wavefront";
  case PathScheduler::wavefront_graph:
    return "wavefront-graph";
  case PathScheduler::wavefront_staged:
    return "wavefront-staged";
  case PathScheduler::persistent:
    return "persistent";
  }
  return {};
}

[[nodiscard]] constexpr std::optional<PathScheduler>
parse_path_scheduler(std::string_view name) noexcept {
  if (name == "megakernel") {
    return PathScheduler::megakernel;
  }
  if (name == "megakernel-per-sample") {
    return PathScheduler::megakernel_per_sample;
  }
  if (name == "wavefront") {
    return PathScheduler::wavefront;
  }
  if (name == "wavefront-graph") {
    return PathScheduler::wavefront_graph;
  }
  if (name == "wavefront-staged") {
    return PathScheduler::wavefront_staged;
  }
  if (name == "persistent") {
    return PathScheduler::persistent;
  }
  return std::nullopt;
}

[[nodiscard]] constexpr bool
valid_execution_block_size(std::uint32_t size) noexcept {
  // Mirrors the Luisa DSL workgroup contract, so invalid scheduler options
  // are rejected before shader AST construction reaches set_block_size().
  return size >= 32u && size <= 1024u && size % 32u == 0u;
}

[[nodiscard]] constexpr bool
valid_persistent_scheduler_shape(std::uint32_t worker_count,
                                       std::uint32_t block_size,
                                       std::uint32_t fetch_size) noexcept {
  return worker_count != 0u && valid_execution_block_size(block_size) &&
         fetch_size != 0u &&
         static_cast<std::uint64_t>(block_size) * fetch_size <=
             std::numeric_limits<std::uint32_t>::max();
}

// The serial megakernel gives one invocation exclusive ownership of a pixel
// and loops over its sample batch. Every other mode launches the Cartesian
// product of pixels and samples and therefore requires race-free film writes.
[[nodiscard]] constexpr bool uses_per_sample_dispatch(
    PathScheduler scheduler) noexcept {
  return scheduler != PathScheduler::megakernel;
}

// Scheduler policy and coroutine partitioning are orthogonal. Every
// coroutine scheduler consumes the same Cycles-stage CoroGraph so measured
// differences describe scheduling alone; the two megakernels contain no
// suspension points and remain the unsplit baselines.
[[nodiscard]] constexpr bool uses_coro_stages(
    PathScheduler scheduler) noexcept {
  switch (scheduler) {
  case PathScheduler::wavefront:
  case PathScheduler::wavefront_graph:
  case PathScheduler::wavefront_staged:
  case PathScheduler::persistent:
    return true;
  case PathScheduler::megakernel:
  case PathScheduler::megakernel_per_sample:
    return false;
  }
  return false;
}

} // namespace psycles::render
