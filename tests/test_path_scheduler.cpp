#include <psycles/render/schedule/engine_config.h>

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>

int main() {
  using psycles::render::path_scheduler_name;
  using psycles::render::uses_coro_stages;
  using psycles::render::uses_per_sample_dispatch;
  using psycles::render::PathScheduler;
  using psycles::render::EngineConfig;
  using psycles::render::parse_path_scheduler;
  using psycles::render::valid_persistent_scheduler_shape;
  using psycles::render::valid_execution_block_size;
  constexpr std::array schedulers{PathScheduler::megakernel,
                                  PathScheduler::megakernel_per_sample,
                                  PathScheduler::wavefront,
                                  PathScheduler::wavefront_graph,
                                  PathScheduler::wavefront_staged,
                                  PathScheduler::persistent};
  for (const auto scheduler : schedulers) {
    const auto name = path_scheduler_name(scheduler);
    if (name.empty() || parse_path_scheduler(name) != scheduler) {
      return EXIT_FAILURE;
    }
  }
  if (parse_path_scheduler("state-machine") ||
      parse_path_scheduler("") ||
      !path_scheduler_name(static_cast<PathScheduler>(255u))
           .empty()) {
    return EXIT_FAILURE;
  }
  static_assert(!uses_per_sample_dispatch(
      PathScheduler::megakernel));
  static_assert(uses_per_sample_dispatch(
      PathScheduler::megakernel_per_sample));
  static_assert(uses_per_sample_dispatch(
      PathScheduler::wavefront));
  static_assert(uses_per_sample_dispatch(
      PathScheduler::wavefront_graph));
  static_assert(uses_per_sample_dispatch(
      PathScheduler::wavefront_staged));
  static_assert(uses_per_sample_dispatch(
      PathScheduler::persistent));
  static_assert(!uses_coro_stages(
      PathScheduler::megakernel));
  static_assert(!uses_coro_stages(
      PathScheduler::megakernel_per_sample));
  static_assert(uses_coro_stages(
      PathScheduler::wavefront));
  static_assert(uses_coro_stages(
      PathScheduler::wavefront_graph));
  static_assert(uses_coro_stages(
      PathScheduler::wavefront_staged));
  static_assert(uses_coro_stages(
      PathScheduler::persistent));
  static_assert(!uses_coro_stages(
      static_cast<PathScheduler>(255u)));

  // The production wavefront capacity matches Cycles' 2^20 maximum path
  // states. Persistent defaults retain the scheduler experiment's 2^15
  // workers with SoA and global-memory extension enabled.
  constexpr psycles::render::RecordingOptions defaults{};
  static_assert(defaults.for_pixel_order(false).film_warp_aggregation == 0u);
  static_assert(defaults.for_pixel_order(true).film_warp_aggregation == 2u);
  constexpr psycles::render::RecordingOptions manual{.film_warp_aggregation = 1u};
  static_assert(manual.for_pixel_order(true).film_warp_aggregation == 1u);
  static_assert(manual.for_pixel_order(false).film_warp_aggregation == 1u);
  static_assert(!defaults.optional_light_passes && defaults.closure_ssa_slots == 1u &&
                defaults.compact_closure_ssa_slots == 2u && defaults.volume_stack_ssa_entries == 2u);
  const EngineConfig options;
  if (!options.enable_fast_math ||
      options.scheduler != PathScheduler::megakernel ||
      options.wavefront_frame_capacity != (1u << 20u) ||
      options.wavefront_execution_block_size != 32u ||
      options.wavefront_graph_worker_count != 0u ||
      options.wavefront_graph_selective_scheduling ||
      options.wavefront_graph_refill_threshold != 0u ||
      options.wavefront_counter_readback_batch_size != 4u ||
      options.wavefront_counter_readback_pipeline_depth != 2u ||
      options.wavefront_tail_megakernel_threshold !=
          psycles::render::wavefront_auto_tail_threshold ||
      !options.staged_surface_sorting ||
      !options.staged_direct_light_queue ||
      options.persistent_worker_count != (1u << 15u) ||
      options.persistent_block_size != 32u ||
      options.persistent_fetch_size != 1u ||
      !options.persistent_shared_memory_soa ||
      !options.persistent_global_memory_extension) {
    return EXIT_FAILURE;
  }
  static_assert(!valid_execution_block_size(0u));
  static_assert(!valid_execution_block_size(16u));
  static_assert(valid_execution_block_size(32u));
  static_assert(valid_execution_block_size(64u));
  static_assert(valid_execution_block_size(1024u));
  static_assert(!valid_execution_block_size(1056u));
  static_assert(valid_persistent_scheduler_shape(1u, 32u, 1u));
  static_assert(!valid_persistent_scheduler_shape(0u, 32u, 1u));
  static_assert(!valid_persistent_scheduler_shape(1u, 16u, 1u));
  static_assert(!valid_persistent_scheduler_shape(1u, 32u, 0u));
  static_assert(!valid_persistent_scheduler_shape(
      1u, 1024u, std::numeric_limits<std::uint32_t>::max()));
  return EXIT_SUCCESS;
}
