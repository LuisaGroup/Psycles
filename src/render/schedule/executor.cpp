#include <psycles/platform/host_profiler.h>
#include <psycles/core/device/recording.h>
#include "../sensors/film/light_pass.h"
#include "executor.h"

#include "builder.h"
#include "../integrators/transport/traversal/shadow_intersection.h"
#include "subpath_policy.h"
#include "../sensors/film/film.h"
#include "sorting/surface_buckets.h"
#include "sorting/resume.h"
#include "transitions.h"
#include "backend_policy.h"
#include <psycles/core/fast_div.h>
#include <psycles/platform/device_execution.h>
#include <psycles/platform/cost_model.h>
#include "scheduler_tiling.h"
#include "wavefront_config.h"
#include "coro/frame_io.h"
#include "coro/residency.h"
#include "coro/scheduler_factory.h"
#include "memory/subpath_frames.h"
#include "memory/ooc/accel_cache.h"
#include "memory/geometry_replay.h"
#include "memory/ooc/instance_partition_cache.h"
#include "memory/vt/cache.h"
#include "memory/vt/cache_profile.h"

#include <psycles/platform/fast_math.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>
#if defined(_M_X64) || defined(__x86_64__)
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif

#include <luisa/core/logging.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/graph_wavefront.h>
#include <luisa/coro/schedulers/persistent_threads.h>
#include <luisa/coro/schedulers/state_machine.h>
#include <luisa/coro/schedulers/wavefront.h>

namespace psycles::render::detail {
namespace {

static_assert(
    wavefront_auto_tail_threshold ==
    luisa::compute::coro::graph_wavefront_auto_tail_threshold);

using RenderSchedulers = scheduler::SchedulerTypes<RenderKernelSignature>;

void log_coroutine_frame_if_requested(
    const RenderCoroutine &coroutine, bool dump_coroutine_frame) noexcept {
  if (dump_coroutine_frame) {
    LUISA_INFO("Psycles coroutine frame layout:\n{}",
               coroutine.frame().dump());
    for (std::size_t i = 0u; i < coroutine.subroutine_count(); ++i) {
      const auto &node = coroutine.graph().node(i);
      const auto fn = coroutine[i].function();
      LUISA_INFO("Psycles coroutine subroutine[{}]: domain={} name='{}' requires_raytracing={}.",
                 i, node.domain_id, node.name, fn.requires_raytracing());
    }
  }
}

[[nodiscard]] PathKernelConfig make_local_shadow_path(
    const PathKernelConfig &path, bool enable_vt = false,
    bool enable_ooc = false) {
    auto scheduled_path = path;
    // The traversal returns a complete bounded batch. Coro lowering owns its
    // cross-stage lifetime; no second invocation-indexed hit buffer is needed.
    auto shadow = make_shadow_trace_callables(
        scheduled_path.scene,
        enable_vt, enable_ooc);
    scheduled_path.intersect_shadow = std::move(shadow.intersect);
    scheduled_path.shade_shadow_surface = std::move(shadow.shade_surface);
    scheduled_path.trace_shadow = std::move(shadow.trace);
    return scheduled_path;
}

template<typename Program>
[[nodiscard]] auto
bind_path_program(Program &program,
    const PathKernelDispatch &dispatch) noexcept {
  auto parameters = dispatch.parameters;
  auto set_div = [](std::uint32_t divisor, std::uint32_t &mul,
                    std::uint32_t &shift) noexcept {
    const auto fd = core::make_fast_div_u32(std::max(divisor, 1u));
    mul = fd.mul;
    shift = fd.shift;
  };
  set_div(parameters.window_width, parameters.window_width_div_mul,
          parameters.window_width_div_shift);
  const auto edge = soft_tile_edge_host();
  const auto tile_h_nom = std::min(edge, std::max(dispatch.height, 1u));
  const auto band_size64 =
      static_cast<std::uint64_t>(dispatch.width) * tile_h_nom *
      std::max(dispatch.samples, 1u);
  const auto band_size =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(
          band_size64, std::numeric_limits<std::uint32_t>::max()));
  set_div(band_size, parameters.soft_band_div_mul,
          parameters.soft_band_div_shift);
  set_div(std::max(dispatch.samples, 1u), parameters.soft_samples_div_mul,
          parameters.soft_samples_div_shift);
  return program(dispatch.combined, dispatch.normal, dispatch.albedo,
                 dispatch.light_passes, dispatch.sample_count,
                 dispatch.volume_guiding_raw, dispatch.volume_guiding_denoised,
                 dispatch.path_trace, dispatch.diagnostic_aovs,
                 dispatch.sample_first, dispatch.samples, dispatch.filter_table,
                 parameters);
}

[[nodiscard]] PathKernelDispatch slice_dispatch_for_tile(
    const PathKernelDispatch &base, const SchedulerTile &tile) noexcept {
  auto tiled = base;
  tiled.parameters.window_y += tile.first_row;
  const auto px_off = static_cast<std::size_t>(tile.first_pixel);
  const auto px_cnt = static_cast<std::size_t>(tile.pixel_count);
  tiled.combined = base.combined.subview(px_off, px_cnt);
  if (base.normal.size() == base.combined.size()) {
    tiled.normal = base.normal.subview(px_off, px_cnt);
  }
  if (base.albedo.size() == base.combined.size()) {
    tiled.albedo = base.albedo.subview(px_off, px_cnt);
  }
  const auto light_off = px_off * light_pass_buffer_count;
  const auto light_cnt = px_cnt * light_pass_buffer_count;
  if (base.light_passes.size() >= light_off + light_cnt) {
    tiled.light_passes = base.light_passes.subview(light_off, light_cnt);
  }
  tiled.sample_count = base.sample_count.subview(px_off, px_cnt);
  const auto vg_raw_off = px_off * volume::guiding::raw_pixel_stride;
  const auto vg_raw_cnt = px_cnt * volume::guiding::raw_pixel_stride;
  if (base.volume_guiding_raw.size() >= vg_raw_off + vg_raw_cnt) {
    tiled.volume_guiding_raw =
        base.volume_guiding_raw.subview(vg_raw_off, vg_raw_cnt);
  }
  const auto vg_den_off = px_off * volume::guiding::denoised_pixel_stride;
  const auto vg_den_cnt = px_cnt * volume::guiding::denoised_pixel_stride;
  if (base.volume_guiding_denoised.size() >= vg_den_off + vg_den_cnt) {
    tiled.volume_guiding_denoised =
        base.volume_guiding_denoised.subview(vg_den_off, vg_den_cnt);
  }
  // Packed depth and the single-slot sentinel have no per-pixel stride.
  const auto stride = base.combined.size() ?
                          base.diagnostic_aovs.size() / base.combined.size() : 0u;
  if (stride && base.diagnostic_aovs.size() == base.combined.size() * stride) {
    tiled.diagnostic_aovs =
        base.diagnostic_aovs.subview(px_off * stride, px_cnt * stride);
  }
  tiled.sample_first = tile.sample_first;
  tiled.samples = tile.sample_count;
  tiled.height = tile.row_count;
  tiled.pixel_count = tile.pixel_count;
  return tiled;
}

template <typename SchedulerConfig>
void populate_common_wavefront_scheduler_config(
    SchedulerConfig &scheduler_config, const PathKernelConfig &path,
    const PathKernelExecutorConfig &config,
    std::uint32_t execution_block_size, bool vt_active) noexcept {
  scheduler::configure_wavefront(scheduler_config, config, execution_block_size);
  if (vt_active && path.scene->virtual_texture_cache->async_worker_enabled()) {
    scheduler_config.max_async_in_flight_batches =
        path.scene->virtual_texture_cache->async_batch_slots();
  }
}

[[nodiscard]] scheduler::WavefrontPoolPlan plan_path_wavefront(
    const luisa::compute::Device &device, const RenderCoroutine &coroutine,
    luisa::compute::coro::WavefrontCoroSchedulerConfig &config,
    const PathKernelExecutorConfig &execution,
    const scheduler::ReplayBindings &bindings) noexcept {
  const auto requested = config.thread_count;
  auto configure = [&](std::uint32_t capacity) {
    config.thread_count = capacity;
    if (execution.scheduler == PathScheduler::wavefront_staged) {
      scheduler::configure_staged_frames(config, execution);
    }
    if (config.hint_range != 0u) {
      config.hint_partition_size = surface_sort_partition_size(capacity, config.hint_range);
    }
  };
  auto plan = scheduler::plan_wavefront_pool(
      requested, 1u << 15u, execution.scheduler_budget, [&](std::uint32_t capacity) {
        configure(capacity);
        return scheduler::quote_coro_scheduler_memory<RenderSchedulers::Wavefront>(
            device, coroutine, config, bindings);
      });
  configure(plan.capacity);
  LUISA_INFO("Psycles wavefront allocation: requested={} capacity={} frames={} "
             "queues_and_indices={} transient_peak={} peak={}.",
             requested, plan.capacity, plan.memory.frame_bytes,
             plan.memory.other_resident_bytes,
             plan.memory.dispatch_transient_peak_bytes, plan.memory.peak_bytes());
  if (plan.memory.peak_bytes() > execution.scheduler_budget) {
    LUISA_WARNING("Wavefront allocation at minimum capacity needs {} bytes, "
                  "device budget reports {} bytes available.",
                  plan.memory.peak_bytes(), execution.scheduler_budget);
  }
  return plan;
}

void verify_path_wavefront(
    const RenderSchedulers::Wavefront &scheduler,
    const scheduler::WavefrontPoolPlan &plan) noexcept {
  const auto live = scheduler.device_memory_usage();
  LUISA_ASSERT(live == plan.memory,
               "Wavefront pre-allocation mismatch: planned=({}, {}, {}), "
               "live=({}, {}, {}).",
               plan.memory.frame_bytes, plan.memory.other_resident_bytes,
               plan.memory.dispatch_transient_peak_bytes, live.frame_bytes,
               live.other_resident_bytes, live.dispatch_transient_peak_bytes);
}

void validate_surface_sort_hint_abi(
    const RenderCoroutine &coroutine) noexcept {
    const auto *surface_node =
      coroutine.graph().node_by_name(path_transition::shade_surface);
  LUISA_ASSERT(surface_node != nullptr && surface_node->index != 0u &&
            surface_node->index < coroutine.subroutine_count(),
        "Staged path pipeline did not materialize '{}' as a "
        "non-entry continuation.",
        path_transition::shade_surface);
    const auto *hint_field =
      coroutine.frame().field(path_transition::scheduler_hint);
  LUISA_ASSERT(hint_field != nullptr &&
            hint_field->type == luisa::compute::Type::of<luisa::uint>(),
        "Staged path pipeline must explicitly export a uint '{}' frame "
        "field at the surface queue boundary.",
        path_transition::scheduler_hint);
}

template<typename SchedulerConfig>
[[nodiscard]] bool configure_surface_sort_hint(
    const PathKernelConfig &path, const RenderCoroutine &coroutine,
    SchedulerConfig &scheduler_config) noexcept {
    const auto surface_count = surface_key_range(*path.scene);
    const auto enabled = path.staged_surface_sorting &&
                         surface_count != 0u &&
                         (!path.scene->geometries.empty() ||
                          !path.scene->curve_geometries.empty());
    if (!enabled) { return false; }
    validate_surface_sort_hint_abi(coroutine);
    scheduler_config.hint_range = surface_count;
    scheduler_config.hint_fields = {path_transition::shade_surface};
    scheduler_config.hint_partition_size = surface_sort_partition_size(
        scheduler_config.thread_count, surface_count);
    return true;
}

void validate_path_stage_partition(
    const RenderCoroutine &coroutine,
    const PathKernelSceneStagePlan &plan,
    const PathSurfaceBucketPlan &surface_buckets,
    bool has_volume,
    bool has_subsurface,
    bool has_split_shadow_path,
    bool shared_visibility,
    bool texture_replay,
    bool occlusion_only,
    bool has_partition_trace,
    bool has_shade_background) noexcept {
    const auto require = [&](luisa::string_view name,
                             bool reachable) noexcept {
        const auto *node = coroutine.graph().node_by_name(name);
        LUISA_ASSERT(
            !reachable ||
                (node != nullptr && node->index != 0u &&
                 node->index < coroutine.subroutine_count()),
            "Cycles-wavefront path pipeline did not materialize reachable "
            "stage '{}' as a non-entry continuation.",
            name);
        LUISA_ASSERT(
            reachable || node == nullptr,
            "Cycles-wavefront path pipeline materialized unreachable stage "
            "{}'. Host-stage reachability and the coroutine graph disagree.",
            name);
    };
    const bool has_surfaces = !plan.traversal.primitives.empty();
    require(path_transition::intersect_closest, true);
    require(path_transition::intersect_partitions, has_partition_trace);
    require(path_transition::shade_volume, has_volume);
    require(path_transition::shade_light_forward,
            plan.analytic_light_endpoints);
    require(path_transition::shade_background, has_shade_background);
    for (unsigned b = 0u; b < path_transition::max_surface_buckets; ++b) {
        require(path_transition::shade_surface_bucket_name(b),
                has_surfaces && b < surface_buckets.buckets.size());
    }
    require(path_transition::shade_surface_post,
            has_surfaces && surface_buckets.post_closure_substage);
    require(path_transition::shade_light_nee,
            has_split_shadow_path &&
                stage_emitter_evaluation(shared_visibility, occlusion_only, texture_replay));
    require(path_transition::intersect_shadow,
            has_split_shadow_path && !occlusion_only);
    require(path_transition::shade_shadow,
            has_split_shadow_path && !occlusion_only);
    require(path_transition::intersect_subsurface,
            has_subsurface && has_surfaces &&
                (!surface_buckets.native_specialized ||
                 surface_buckets.any_may_have_bssrdf()));
    LUISA_ASSERT(
        coroutine.graph().node_by_name(path_transition::path_bounce) == nullptr &&
            coroutine.graph().node_by_name(
                path_transition::surface_shading) == nullptr,
        "Cycles-stage graph must not retain legacy compact transitions.");
}

[[nodiscard]] RenderCoroutine build_stage_coroutine(
    const PathKernelConfig &path,
    PathScheduler scheduler, WavefrontPixelOrder order = {}) {
    LUISA_ASSERT(
        uses_coro_stages(scheduler),
        "Scheduler '{}' does not own a Cycles-stage coroutine partition.",
        path_scheduler_name(scheduler));
    const auto stage_plan = make_path_kernel_scene_stage_plan(
        *path.scene, path.next_event_estimation, path.enable_ooc_accel_cache);
    const auto surface_buckets = make_path_surface_bucket_plan(path);
    auto coroutine = build_path_coroutine(
        path, PathCoroutineCutPolicy::staged, order);
    const auto caps =
        path.integrator ? path.integrator->capabilities() : IntegratorCapabilities{};
    if (caps.uses_path_stage_partition) {
      validate_path_stage_partition(
          coroutine, stage_plan, surface_buckets, path.volume_state != nullptr,
          path.has_subsurface,
          (!path.path_trace_enabled || path.is_spectral() || path.photon_map) &&
              stage_plan.direct_lighting.transport_stage_count() != 0u,
          surface_buckets.share_visibility(path), path.has_paged_textures(),
          path.intersect_shadow && path.intersect_shadow->occlusion_only(),
          path.scene->ooc_instance_partition_cache &&
              path.scene->ooc_instance_partition_cache->split_partition_trace(),
          !path.inline_constant_background());
    }
    return coroutine;
}

}// namespace

class PathKernelExecutorImpl {

public:
    virtual ~PathKernelExecutorImpl() noexcept = default;
  [[nodiscard]] virtual PathScheduler scheduler() const noexcept = 0;
  [[nodiscard]] virtual scheduler::ReplayStages bound_residency() const noexcept {
    return {};
  }
  [[nodiscard]] virtual luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  device_memory_usage() const noexcept {
    return {};
  }
  virtual void dispatch(luisa::compute::Stream &stream,
        const PathKernelDispatch &dispatch) noexcept = 0;
};

namespace {

class SerialMegakernelExecutor final : public PathKernelExecutorImpl {

private:
    RenderSerialCompiledShader _shader;
    std::optional<luisa::compute::Buffer<luisa::ulong>> _profile_buffer;
    bool _simd_sample_parallel{false};
    std::uint32_t _max_pixel_samples{
        std::numeric_limits<std::uint32_t>::max()};

public:
  SerialMegakernelExecutor(
      RenderSerialCompiledShader shader,
      std::optional<luisa::compute::Buffer<luisa::ulong>> profile_buffer =
          std::nullopt,
      bool simd_sample_parallel = false,
      std::uint32_t max_pixel_samples =
          std::numeric_limits<std::uint32_t>::max()) noexcept
      : _shader{std::move(shader)},
        _profile_buffer{std::move(profile_buffer)},
        _simd_sample_parallel{simd_sample_parallel},
        _max_pixel_samples{std::max(1u, max_pixel_samples)} {}

  [[nodiscard]] PathScheduler scheduler() const noexcept override {
        return PathScheduler::megakernel;
    }

  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  device_memory_usage() const noexcept override {
        return {
            .frame_bytes = 0ull,
            .other_resident_bytes =
                _profile_buffer ? static_cast<std::uint64_t>(_profile_buffer->size_bytes()) : 0ull,
            .dispatch_transient_peak_bytes = 0ull};
    }

  void dispatch(luisa::compute::Stream &stream,
        const PathKernelDispatch &dispatch) noexcept override {
    const auto tiles = SchedulerTilePlan::make_megakernel(
        dispatch.width, dispatch.height, dispatch.sample_first, dispatch.samples,
        _max_pixel_samples);
    LUISA_ASSERT(!tiles.empty(), "Invalid serial megakernel dispatch tile plan.");
    auto launch_tiles = [&](bool sync_final) noexcept {
      [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.schedule.megakernel");
      for (std::size_t ti = 0u; ti < tiles.size(); ++ti) {
        const auto tile_dispatch =
            tiles.size() == 1u ? dispatch
                               : slice_dispatch_for_tile(dispatch, tiles[ti]);
        const auto dispatch_w =
            _simd_sample_parallel ? tile_dispatch.width * 8u
                                  : tile_dispatch.width;
        stream << bind_path_program(_shader, tile_dispatch)
                      .dispatch(dispatch_w, tile_dispatch.height);
        if ((tiles.size() > 1u && ti + 1u < tiles.size()) || sync_final) {
          stream << luisa::compute::synchronize();
        }
      }
    };
    if (!_profile_buffer.has_value()) {
      launch_tiles(/*sync_final=*/false);
      return;
    }
    constexpr std::size_t total_words =
        MegakernelStageProfileState::stripe_count *
        MegakernelStageProfileState::stripe_stride;
    std::vector<luisa::ulong> zeros(total_words, 0ull);
    std::vector<luisa::ulong> host_words(total_words, 0ull);
    stream << _profile_buffer->copy_from(zeros.data())
           << luisa::compute::synchronize();
    const auto wall_t0 = std::chrono::steady_clock::now();
#if defined(_M_X64) || defined(__x86_64__)
    const std::uint64_t tsc_t0 = __rdtsc();
#else
    const std::uint64_t tsc_t0 = 0ull;
#endif
    launch_tiles(/*sync_final=*/true);
#if defined(_M_X64) || defined(__x86_64__)
    const std::uint64_t tsc_t1 = __rdtsc();
#else
    const std::uint64_t tsc_t1 = 0ull;
#endif
    const auto wall_t1 = std::chrono::steady_clock::now();
    stream << _profile_buffer->copy_to(host_words.data())
           << luisa::compute::synchronize();

    std::array<std::uint64_t, MegakernelStageProfileState::stage_count>
        stage_cycles{};
    std::array<std::uint64_t, MegakernelStageProfileState::counter_count>
        stage_counts{};
    for (std::uint32_t s = 0u; s < MegakernelStageProfileState::stripe_count;
         ++s) {
      const std::size_t base =
          static_cast<std::size_t>(s) *
          MegakernelStageProfileState::stripe_stride;
      for (std::uint32_t i = 0u; i < MegakernelStageProfileState::stage_count;
           ++i) {
        stage_cycles[i] += host_words[base + i];
      }
      for (std::uint32_t i = 0u; i < MegakernelStageProfileState::counter_count;
           ++i) {
        stage_counts[i] +=
            host_words[base + MegakernelStageProfileState::stage_count + i];
      }
    }
    const double wall_sec =
        std::chrono::duration<double>(wall_t1 - wall_t0).count();
    const std::uint64_t wall_tsc = tsc_t1 - tsc_t0;
    const double tsc_hz = wall_sec > 0.0 ? static_cast<double>(wall_tsc) / wall_sec : 0.0;
    std::uint64_t sum_cycles = 0ull;
    for (const auto c : stage_cycles) { sum_cycles += c; }
    std::printf(
        "PSYCLES_MEGAKERNEL_STAGE_PROFILE_JSON: "
        "{\"width\":%u,\"height\":%u,\"samples\":%u,"
        "\"dispatch_wall_seconds\":%.9f,\"host_wall_tsc\":%llu,\"tsc_hz\":%.3f,"
        "\"sum_thread_cycles\":%llu,"
        "\"stages_cycles\":{"
        "\"setup_and_film\":%llu,"
        "\"closest_trace\":%llu,"
        "\"volume_and_background\":%llu,"
        "\"surface_geometry\":%llu,"
        "\"surface_svm_shading\":%llu,"
        "\"nee_light_and_bsdf_eval\":%llu,"
        "\"bsdf_scatter\":%llu,"
        "\"shadow_trace\":%llu,"
        "\"subsurface_trace\":%llu,"
        "\"shadow_light_nee\":%llu},"
        "\"counts\":{"
        "\"closest_traces\":%llu,"
        "\"surface_shades\":%llu,"
        "\"nee_evals\":%llu,"
        "\"shadow_traces\":%llu,"
        "\"subsurface_traces\":%llu}}\n",
        dispatch.width, dispatch.height, dispatch.samples, wall_sec,
        static_cast<unsigned long long>(wall_tsc), tsc_hz,
        static_cast<unsigned long long>(sum_cycles),
        static_cast<unsigned long long>(stage_cycles[0]),
        static_cast<unsigned long long>(stage_cycles[1]),
        static_cast<unsigned long long>(stage_cycles[2]),
        static_cast<unsigned long long>(stage_cycles[3]),
        static_cast<unsigned long long>(stage_cycles[4]),
        static_cast<unsigned long long>(stage_cycles[5]),
        static_cast<unsigned long long>(stage_cycles[6]),
        static_cast<unsigned long long>(stage_cycles[7]),
        static_cast<unsigned long long>(stage_cycles[8]),
        static_cast<unsigned long long>(stage_cycles[9]),
        static_cast<unsigned long long>(stage_counts[0]),
        static_cast<unsigned long long>(stage_counts[1]),
        static_cast<unsigned long long>(stage_counts[2]),
        static_cast<unsigned long long>(stage_counts[3]),
        static_cast<unsigned long long>(stage_counts[4]));
    std::fflush(stdout);
  }
};

class SampleMegakernelExecutor final : public PathKernelExecutorImpl {

private:
    RenderSampleCompiledShader _shader;
    std::uint32_t _max_pixel_samples{
        std::numeric_limits<std::uint32_t>::max()};

public:
  SampleMegakernelExecutor(
      RenderSampleCompiledShader shader,
      std::uint32_t max_pixel_samples =
          std::numeric_limits<std::uint32_t>::max()) noexcept
      : _shader{std::move(shader)},
        _max_pixel_samples{std::max(1u, max_pixel_samples)} {}

  [[nodiscard]] PathScheduler scheduler() const noexcept override {
        return PathScheduler::megakernel_per_sample;
    }

  void dispatch(luisa::compute::Stream &stream,
        const PathKernelDispatch &dispatch) noexcept override {
        const auto tiles = SchedulerTilePlan::make_megakernel(
            dispatch.width, dispatch.height, dispatch.sample_first,
            dispatch.samples, _max_pixel_samples);
        LUISA_ASSERT(!tiles.empty(),
                     "Invalid per-sample megakernel dispatch tile plan.");
        [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.schedule.megakernel_per_sample");
        for (std::size_t ti = 0u; ti < tiles.size(); ++ti) {
          const auto tile_dispatch =
              tiles.size() == 1u ? dispatch
                                 : slice_dispatch_for_tile(dispatch, tiles[ti]);
          stream << bind_path_program(_shader, tile_dispatch)
                        .dispatch(tile_dispatch.width, tile_dispatch.height,
                                  tile_dispatch.samples);
          if (tiles.size() > 1u && ti + 1u < tiles.size()) {
            stream << luisa::compute::synchronize();
          }
        }
    }
};

// Luisa updates the per-stage counters on the dispatch thread. Sample them
// alongside the already-read shadow counts, including during an idle scheduler
// loop. The dispatch-wide totals only become available after the tile finishes.
class CoroutineExecutor final : public PathKernelExecutorImpl {

private:
    PathScheduler _scheduler_kind;
    std::unique_ptr<RenderSchedulers::Base> _scheduler;
    WavefrontPixelOrder _order;
    scheduler::ReplayStages _bound_residency{};

    [[nodiscard]] const char *dispatch_zone() const noexcept {
      if constexpr (!platform::host_profiler::enabled) { return nullptr; }
      switch (_scheduler_kind) {
        case PathScheduler::wavefront_staged: return "psycles.schedule.wavefront_staged";
        case PathScheduler::wavefront_graph: return "psycles.schedule.wavefront_graph";
        case PathScheduler::persistent:
          return dynamic_cast<RenderSchedulers::StateMachine *>(_scheduler.get())
                     ? "psycles.schedule.state_machine" : "psycles.schedule.persistent";
        default: return "psycles.schedule.wavefront";
      }
    }

public:
  CoroutineExecutor(PathScheduler scheduler_kind,
                    std::unique_ptr<RenderSchedulers::Base> scheduler,
                    WavefrontPixelOrder order = {},
                    scheduler::ReplayStages bound_residency = {}) noexcept
      : _scheduler_kind{scheduler_kind},
        _scheduler{std::move(scheduler)},
        _order{order}, _bound_residency{bound_residency} {}

  [[nodiscard]] PathScheduler scheduler() const noexcept override {
        return _scheduler_kind;
    }

  [[nodiscard]] scheduler::ReplayStages bound_residency() const noexcept override {
        return _bound_residency;
    }

  [[nodiscard]] luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
  device_memory_usage() const noexcept override {
        return _scheduler ? _scheduler->device_memory_usage()
                          : luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{};
    }

  void dispatch(luisa::compute::Stream &stream,
        const PathKernelDispatch &dispatch) noexcept override {
        auto run = [&](const PathKernelDispatch &tile_dispatch) {
          [[maybe_unused]] auto zone = platform::host_profiler::zone(dispatch_zone());
          stream << bind_path_program(*_scheduler, tile_dispatch)
                        .dispatch(tile_dispatch.width, tile_dispatch.height,
                                  tile_dispatch.samples);
        };
        if (_order.edge) {
          const auto mode = _order.mode == WavefrontPixelOrder::drain_spp ? "drain-spp" : "drain";
          const auto cols = 1u + (dispatch.width - 1u) / _order.edge;
          const auto rows = 1u + (dispatch.height - 1u) / _order.edge;
          const auto tile_count = cols * rows;
          LUISA_INFO("Wavefront pixel order={} edge={} grid={}x{} tiles={} sample_first={} samples={}.",
                     mode, _order.edge, cols, rows, tile_count, dispatch.sample_first, dispatch.samples);
          std::uint32_t completed{};
          for_each_wavefront_screen_tile(dispatch.width, dispatch.height, _order.edge,
              [&](WavefrontScreenTile tile) {
                auto tile_dispatch = dispatch;
                // All film and aux views keep the full render-window origin and stride.
                tile_dispatch.parameters.wavefront_tile_first_pixel = tile.y * dispatch.width + tile.x;
                tile_dispatch.parameters.wavefront_tile_origin_x = tile.x;
                tile_dispatch.parameters.wavefront_tile_origin_y = tile.y;
                tile_dispatch.parameters.wavefront_tile_reverse =
                    ((tile.y / _order.edge) & 1u) != 0u ? 1u : 0u;
                {
                  const auto width_div = core::make_fast_div_u32(std::max(tile.width, 1u));
                  tile_dispatch.parameters.wavefront_tile_width_div_mul = width_div.mul;
                  tile_dispatch.parameters.wavefront_tile_width_div_shift = width_div.shift;
                }
                tile_dispatch.width = tile.width;
                tile_dispatch.height = tile.height;
                tile_dispatch.pixel_count = tile.width * tile.height;
                const auto begin = std::chrono::steady_clock::now();
                run(tile_dispatch);
                // Luisa's wavefront invocation stops only when all primary, auxiliary
                // and async work has drained. Fence its final submission before timing.
                stream << luisa::compute::synchronize();
                const auto ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - begin).count();
                LUISA_INFO("Wavefront tile drained mode={} sample_first={} samples={} tile={}/{} "
                           "x={} y={} width={} height={} wall_ms={:.3f}.", mode,
                           dispatch.sample_first, dispatch.samples, ++completed, tile_count,
                           tile.x, tile.y, tile.width, tile.height, ms);
              });
          return;
        }
        const auto tiles = SchedulerTilePlan::make_wavefront(
            dispatch.width, dispatch.height, dispatch.sample_first, dispatch.samples);
        LUISA_ASSERT(!tiles.empty(), "Invalid coroutine dispatch tile plan.");
        const auto mode = _order.mode == WavefrontPixelOrder::plane ? "plane" :
                          _order.mode == WavefrontPixelOrder::tile_spp ? "tile-spp" : "current";
        LUISA_INFO("Wavefront pixel order={} sample_first={} samples={} scheduler_invocations={}.",
                   mode, dispatch.sample_first, dispatch.samples, tiles.size());
        for (std::size_t ti = 0u; ti < tiles.size(); ++ti) {
          run(tiles.size() == 1u ? dispatch : slice_dispatch_for_tile(dispatch, tiles[ti]));
          if (ti + 1u < tiles.size()) { stream << luisa::compute::synchronize(); }
        }
    }
};

}// namespace

PathKernelExecutor::PathKernelExecutor() noexcept = default;

PathKernelExecutor::PathKernelExecutor(
    std::unique_ptr<PathKernelExecutorImpl> impl) noexcept
    : _impl{std::move(impl)} {}

PathKernelExecutor::~PathKernelExecutor() noexcept = default;
PathKernelExecutor::PathKernelExecutor(PathKernelExecutor &&) noexcept =
    default;
PathKernelExecutor &
PathKernelExecutor::operator=(PathKernelExecutor &&) noexcept = default;

PathKernelExecutor::operator bool() const noexcept { return _impl != nullptr; }

PathScheduler PathKernelExecutor::scheduler() const noexcept {
  return _impl == nullptr ? PathScheduler::megakernel : _impl->scheduler();
}

scheduler::ReplayStages PathKernelExecutor::bound_residency() const noexcept {
  return _impl == nullptr ? scheduler::ReplayStages{} : _impl->bound_residency();
}

luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
PathKernelExecutor::device_memory_usage() const noexcept {
  return _impl == nullptr
             ? luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{}
             : _impl->device_memory_usage();
}

void PathKernelExecutor::dispatch(
    luisa::compute::Stream &stream,
    const PathKernelDispatch &dispatch) const noexcept {
  LUISA_ASSERT(_impl != nullptr, "Invalid path-kernel executor.");
  [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.schedule.dispatch");
    LUISA_ASSERT(dispatch.pixel_count != 0u,
                 "A path-kernel dispatch must contain pixels.");
    LUISA_ASSERT(dispatch.width != 0u && dispatch.height != 0u,
                 "A path-kernel dispatch must have a nonempty 2D shape.");
    LUISA_ASSERT(dispatch.samples != 0u,
                 "A path-kernel dispatch must contain samples.");
  LUISA_ASSERT(static_cast<std::uint64_t>(dispatch.width) *
                static_cast<std::uint64_t>(dispatch.height) ==
            dispatch.pixel_count,
        "Path-kernel shape {} x {} does not cover {} pixels.",
               dispatch.width, dispatch.height, dispatch.pixel_count);
    LUISA_ASSERT(
      PixelSampleDispatchPlan::make(dispatch.pixel_count, dispatch.samples)
            .has_value(),
        "Path-kernel pixel/sample product {} x {} exceeds the "
        "32-bit logical dispatch domain.",
      dispatch.pixel_count, dispatch.samples);
    _impl->dispatch(stream, dispatch);
}

namespace {

void prepare_path_inputs(luisa::compute::Device &device,
                         const PathKernelConfig &path,
                         const PathKernelExecutorConfig &config,
                         scheduler::ReplayStages replay) {
  if (!replay.partitions && path.enable_ooc_instance_partition && path.scene &&
      path.scene->ooc_instance_partition_cache != nullptr &&
      !path.scene->ooc_instance_partition_cache->all_cells_resident_eager()) {
      const auto msg = std::string{luisa::format(
          "Scheduler '{}' requires all partitioned cells resident "
          "(cells={} > slots={}); choose a traversal with partition replay.",
          path_scheduler_name(config.scheduler),
          path.scene->ooc_instance_partition_cache->cell_count(),
          path.scene->ooc_instance_partition_cache->active_slots())};
      LUISA_WARNING("{}", msg);
      throw std::runtime_error{msg};
  }

  const std::uint64_t need_vt_bytes =
      (!replay.textures && path.scene && path.scene->virtual_texture_cache &&
       path.scene->virtual_texture_cache->has_virtual_images() &&
       !path.scene->virtual_texture_cache->eager_fallback_active())
          ? path.scene->virtual_texture_cache->estimated_eager_direct_bytes()
          : 0ull;
  std::uint64_t need_ooc_bytes = 0ull;
  if (!replay.geometry && path.scene && path.scene->ooc_accel_cache &&
      path.scene->ooc_accel_cache->has_ooc_geometries()) {
      const auto &st = path.scene->ooc_accel_cache->stats();
      need_ooc_bytes = saturating_sub_u64(st.total_charged_blas_bytes,
                                          st.resident_blas_bytes);
  }
  const std::uint64_t total_eager_need =
      saturating_add_u64(need_vt_bytes, need_ooc_bytes);
  if (total_eager_need > 0ull &&
      config.tuning.non_replay_max_eager_bytes.has_value() &&
      total_eager_need > *config.tuning.non_replay_max_eager_bytes) {
      constexpr double mib_scale = 1.0 / (1024.0 * 1024.0);
      const auto msg = std::string{luisa::format(
          "Non-replay path traversal (scheduler='{}') requires {:.1f} MiB eager "
          "resident textures and {:.1f} MiB eager OOC BLAS ({:.1f} MiB total), "
          "exceeding configured non_replay_max_eager_bytes={:.1f} MiB; use a "
          "replay-capable wavefront integrator/scheduler.",
          path_scheduler_name(config.scheduler),
          static_cast<double>(need_vt_bytes) * mib_scale,
          static_cast<double>(need_ooc_bytes) * mib_scale,
          static_cast<double>(total_eager_need) * mib_scale,
          static_cast<double>(*config.tuning.non_replay_max_eager_bytes) * mib_scale)};
      LUISA_WARNING("{}", msg);
      throw std::runtime_error{msg};
  }
  if (total_eager_need > 0ull &&
      !platform::execution_policy(device).is_cpu()) {
      const auto limits = query_non_replay_memory_limits(device);
      if (exceeds_non_replay_eager_memory_budget(
              need_vt_bytes, need_ooc_bytes, limits)) {
          constexpr double mib_scale = 1.0 / (1024.0 * 1024.0);
          const auto fmt_opt_mib =
              [mib_scale](const std::optional<std::uint64_t> &v) {
                return v.has_value()
                           ? std::string{luisa::format(
                                 "{:.1f} MiB",
                                 static_cast<double>(*v) * mib_scale)}
                           : std::string{"unknown"};
              };
          const auto msg = std::string{luisa::format(
              "Non-replay path traversal (scheduler='{}') requires {:.1f} MiB eager "
              "resident textures and {:.1f} MiB eager OOC BLAS ({:.1f} MiB total), "
              "exceeding safe device/host memory budget (device_avail={}, "
              "device_usage={}/{}, host_avail={}); use a "
              "replay-capable wavefront integrator/scheduler.",
              path_scheduler_name(config.scheduler),
              static_cast<double>(need_vt_bytes) * mib_scale,
              static_cast<double>(need_ooc_bytes) * mib_scale,
              static_cast<double>(total_eager_need) * mib_scale,
              fmt_opt_mib(limits.local_available_bytes),
              fmt_opt_mib(limits.local_usage_bytes),
              fmt_opt_mib(limits.local_budget_bytes),
              fmt_opt_mib(limits.host_available_bytes))};
          LUISA_WARNING("{}", msg);
          throw std::runtime_error{msg};
      }
  }

  if (!replay.textures && path.scene &&
      path.scene->virtual_texture_cache &&
      path.scene->virtual_texture_cache->has_virtual_images()) {
      path.scene->virtual_texture_cache->ensure_eager_direct_textures_uploaded(
          *path.scene);
  }
  if (!replay.geometry && path.scene && path.scene->ooc_accel_cache &&
      path.scene->ooc_accel_cache->has_ooc_geometries()) {
      trace_vram(device, "pre_ensure_all_resident_eager", nullptr);
      path.scene->ooc_accel_cache->ensure_all_resident_eager(*path.scene);
      trace_vram(device, "post_ensure_all_resident_eager", nullptr);
  }
}

} // namespace

scheduler::ReplayStages custom_runner_replay_stages(
    const PathKernelConfig &path,
    const PathKernelExecutorConfig &config) noexcept {
  if (!path.scene ||
      platform::execution_policy(path.scene->device).is_scalar_cpu() ||
      !scheduler::uses_staged_subpath(config.scheduler)) {
    return {};
  }
  const bool vt_active =
      path.has_paged_textures() && !path.scene->virtual_texture_cache->eager_fallback_active();
  const bool ooc_active =
      path.enable_ooc_accel_cache &&
      path.scene->ooc_accel_cache &&
      path.scene->ooc_accel_cache->has_ooc_geometries();
  const bool ooc_part_active =
      path.enable_ooc_instance_partition &&
      path.scene->ooc_instance_partition_cache != nullptr;
  return {.textures = vt_active,
          .geometry = ooc_active,
          .partitions = ooc_part_active};
}

void prepare_resident_subpath(const PathKernelConfig &path,
                              const PathKernelExecutorConfig &config,
                              scheduler::ReplayStages replay) {
  // A VT preflight worker may still be reading the original image bindings.
  if (config.on_before_register_extensions) { config.on_before_register_extensions(); }
  prepare_path_inputs(path.scene->device, path, config, replay);
}

PathKernelExecutor
build_path_kernel_executor(luisa::compute::Device &device,
    const PathKernelConfig &path,
    const PathKernelExecutorConfig &config) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.schedule.build");
    const auto caps =
        path.integrator ? path.integrator->capabilities() : IntegratorCapabilities{};
    const bool vt_supported_scheduler =
        config.scheduler == PathScheduler::wavefront ||
        config.scheduler == PathScheduler::wavefront_staged;
    WavefrontPixelOrder order{};
    if (vt_supported_scheduler) {
      if (const auto *setting = std::getenv("PSYCLES_WAVEFRONT_PIXEL_ORDER")) {
        const auto parsed = WavefrontPixelOrder::parse(setting);
        LUISA_ASSERT(parsed, "Invalid PSYCLES_WAVEFRONT_PIXEL_ORDER '{}'. Expected "
                     "current, plane, tile-spp, drain:<positive edge>, or drain-spp:<positive edge>.", setting);
        order = *parsed;
      }
    }
    const bool same_pixel_adjacent =
        order.mode == WavefrontPixelOrder::tile_spp ||
        order.mode == WavefrontPixelOrder::drain_spp;
    const core::device::RecordingScope recording{
        path.device_features, config.tuning.native_sfu_fast_math,
        config.tuning.recording.for_pixel_order(same_pixel_adjacent)};
    const bool vt_active =
        vt_supported_scheduler && path.scene &&
        path.scene->virtual_texture_cache &&
        path.scene->virtual_texture_cache->has_virtual_images();
    const bool ooc_supported_scheduler =
        supports_geometry_replay(config.scheduler, caps);
    const bool ooc_active =
        ooc_supported_scheduler && path.enable_ooc_accel_cache &&
        path.scene && path.scene->ooc_accel_cache &&
        path.scene->ooc_accel_cache->has_ooc_geometries();
    const bool ooc_part_active =
        ooc_supported_scheduler && path.enable_ooc_instance_partition &&
        path.scene && path.scene->ooc_instance_partition_cache != nullptr;
    const scheduler::ReplayStages extensions{vt_active, ooc_active, ooc_part_active};
    prepare_path_inputs(device, path, config, {.textures = vt_supported_scheduler,
                                               .geometry = ooc_active,
                                               .partitions = ooc_part_active});
    const auto watchdog_limit =
        backend_watchdog_max_pixel_samples(!platform::execution_policy(device).is_cpu());
    switch (config.scheduler) {
        case PathScheduler::megakernel: {
            std::optional<luisa::compute::Buffer<luisa::ulong>> profile_buffer;
            auto profiled_path = path;
            if (config.tuning.megakernel_stage_profile) {
              profile_buffer = device.create_buffer<luisa::ulong>(
                  MegakernelStageProfileState::stripe_count *
                  MegakernelStageProfileState::stripe_stride);
              profiled_path.megakernel_stage_profile_buffer =
                  &(*profile_buffer);
            }
            const bool sample_parallel =
                simd_sample_parallel_enabled(profiled_path);
            auto kernel = build_path_serial_kernel(profiled_path);
            if (kernel.function()->name().empty()) {
                kernel.function()->set_name("path_megakernel");
            }
            auto shader = luisa::compute::coro::detail::
                coro_scheduler_label_shader(
                    device.compile(
                        kernel, platform::with_cost_model_option(
                                    device, config.shader_option,
                                    "path_megakernel")),
                    "path_megakernel");
            return PathKernelExecutor{
                std::make_unique<SerialMegakernelExecutor>(
                    std::move(shader), std::move(profile_buffer),
                    sample_parallel, watchdog_limit)};
        }
        case PathScheduler::megakernel_per_sample: {
            auto kernel = build_path_sample_kernel(path);
            if (kernel.function()->name().empty()) {
                kernel.function()->set_name("path_megakernel_per_sample");
            }
            auto shader = luisa::compute::coro::detail::
                coro_scheduler_label_shader(
                    device.compile(
                        kernel, platform::with_cost_model_option(
                                    device, config.shader_option,
                                    "path_megakernel_per_sample")),
                    "path_megakernel_per_sample");
            return PathKernelExecutor{
                std::make_unique<SampleMegakernelExecutor>(
                    std::move(shader), watchdog_limit)};
        }
        case PathScheduler::wavefront: {
    LUISA_ASSERT(config.wavefront_frame_capacity != 0u,
                "Wavefront frame capacity must be positive.");
    auto shadow_path = make_local_shadow_path(path, vt_active, ooc_active);
    shadow_path.enable_virtual_texture_cache = vt_active;
    shadow_path.enable_ooc_accel_cache = ooc_active;
    shadow_path.enable_ooc_instance_partition = ooc_part_active;
    const auto pso_t0 = VtProfileRecorder::steady_ns();
    auto coroutine =
        build_stage_coroutine(shadow_path, config.scheduler, order);
    log_coroutine_frame_if_requested(coroutine, config.tuning.dump_coroutine_frame);
    LUISA_INFO("Psycles wavefront path coroutine: subroutines={} "
                "frame_fields={} frame_bytes={} capacity={}.",
                coroutine.subroutine_count(),
                coroutine.frame().frame_field_count(),
                coroutine.frame().frame_type()->size(),
                config.wavefront_frame_capacity);
    luisa::compute::coro::WavefrontCoroSchedulerConfig scheduler_config;
    populate_common_wavefront_scheduler_config(
        scheduler_config, shadow_path, config,
        config.wavefront_execution_block_size, vt_active);
    scheduler_config.shader_option = platform::with_cost_model_option(
        device, config.shader_option, "path_wavefront");
    if (config.on_after_coroutine_build) {
        config.on_after_coroutine_build();
    }
    const auto plan = plan_path_wavefront(
        device, coroutine, scheduler_config, config,
        extensions.memory_bindings(*path.scene));
    auto scheduler = scheduler::make_coro_scheduler<RenderSchedulers::Wavefront>(
                    device, coroutine, scheduler_config);
    if (config.tuning.dump_coroutine_frame) {
        scheduler::log_frame_io("path_wavefront", coroutine, *scheduler);
    }
    const auto pso_t1 = VtProfileRecorder::steady_ns();
    if (vt_active) {
        shadow_path.scene->virtual_texture_cache->record_pso_compile_event(
            pso_t0, pso_t1, "Wavefront Coro PSO Compile");
    }
    if (config.on_before_register_extensions) {
        config.on_before_register_extensions();
    }
    if (vt_active || ooc_active || ooc_part_active) {
        const auto ext_t0 = VtProfileRecorder::steady_ns();
        auto preparation_stream = device.create_stream();
        extensions.bind(*scheduler, preparation_stream, *shadow_path.scene);
        scheduler->finalize();
        preparation_stream << luisa::compute::synchronize();
        const auto ext_t1 = VtProfileRecorder::steady_ns();
        if (vt_active) {
            shadow_path.scene->virtual_texture_cache->record_pso_compile_event(
                ext_t0, ext_t1, "VT Extension Handler Compile");
        }
    }
    verify_path_wavefront(*scheduler, plan);
    return PathKernelExecutor{std::make_unique<CoroutineExecutor>(
        config.scheduler, std::move(scheduler), order, extensions)};
        }
        case PathScheduler::wavefront_graph: {
            LUISA_ASSERT(config.wavefront_frame_capacity != 0u,
                         "Graph-wavefront frame capacity must be positive.");
            auto shadow_path = make_local_shadow_path(path);
            auto coroutine = build_stage_coroutine(
                shadow_path, config.scheduler);
            log_coroutine_frame_if_requested(coroutine, config.tuning.dump_coroutine_frame);
            luisa::compute::coro::GraphWavefrontCoroSchedulerConfig
                scheduler_config;
            scheduler_config.thread_count = config.wavefront_frame_capacity;
            scheduler_config.execution_block_size =
                config.wavefront_execution_block_size;
            scheduler_config.worker_count =
                config.wavefront_graph_worker_count;
            scheduler_config.selective_scheduling =
                config.wavefront_graph_selective_scheduling;
            scheduler_config.refill_threshold =
                config.wavefront_graph_refill_threshold;
            if (config.wavefront_graph_selective_scheduling &&
                coroutine.graph().node_by_name(
                    path_transition::intersect_closest) != nullptr) {
                scheduler_config.refill_continuations = {
                    path_transition::intersect_closest};
            }
            scheduler_config.counter_readback_batch_size =
                config.wavefront_graph_selective_scheduling ?
                    1u : config.wavefront_counter_readback_batch_size;
            scheduler_config.counter_readback_pipeline_depth =
                config.wavefront_graph_selective_scheduling ?
                    1u : config.wavefront_counter_readback_pipeline_depth;
            scheduler_config.tail_megakernel_threshold =
                config.wavefront_tail_megakernel_threshold;
            const auto has_surface_sort_hint =
                caps.supports_surface_sorting &&
                config.wavefront_graph_selective_scheduling &&
                configure_surface_sort_hint(
                    shadow_path, coroutine, scheduler_config);
            scheduler_config.shader_option = platform::with_cost_model_option(
                device, config.shader_option, "path_wavefront_graph");
            auto scheduler =
                scheduler::make_coro_scheduler<RenderSchedulers::GraphWavefront>(
                    device, coroutine, scheduler_config);
            LUISA_INFO(
                "Psycles graph-wavefront path coroutine: subroutines={} "
                "frame_fields={} frame_bytes={} capacity={} block={} "
                "workers={} selective={} refill_threshold={} "
                "readback_batch={} readback_depth={} "
                "tail_threshold={} surface_hint_sort={} surface_keys={}.",
                coroutine.subroutine_count(),
                coroutine.frame().frame_field_count(),
                coroutine.frame().frame_type()->size(),
                config.wavefront_frame_capacity,
                config.wavefront_execution_block_size,
                config.wavefront_graph_worker_count,
                config.wavefront_graph_selective_scheduling,
                config.wavefront_graph_refill_threshold,
                config.wavefront_counter_readback_batch_size,
                config.wavefront_counter_readback_pipeline_depth,
                config.wavefront_tail_megakernel_threshold,
                has_surface_sort_hint,
                scheduler_config.hint_range);
            return PathKernelExecutor{std::make_unique<CoroutineExecutor>(
                config.scheduler, std::move(scheduler))};
        }
        case PathScheduler::wavefront_staged: {
    LUISA_ASSERT(config.wavefront_frame_capacity != 0u,
                "Staged wavefront frame capacity must be positive.");
    auto staged_path = make_local_shadow_path(path, vt_active, ooc_active);
    staged_path.staged_surface_sort_annotation = caps.supports_surface_sorting;
    if (ooc_part_active && main_ray_sort_enabled()) {
      // The indexed multi-pass radix sort in the pinned scheduler uses 32 lanes.
      if (supports_main_ray_sort(device)) {
        staged_path.staged_main_ray_order = path.scene->ooc_instance_partition_cache->ray_spatial_grid();
      } else {
        LUISA_WARNING("Main spatial ray ordering requires a 32-lane subgroup.");
      }
    }
    staged_path.enable_virtual_texture_cache = vt_active;
    staged_path.enable_ooc_accel_cache = ooc_active;
    staged_path.enable_ooc_instance_partition = ooc_part_active;
    staged_path.cached_surface_buckets = std::make_shared<PathSurfaceBucketPlan>(
        make_path_surface_bucket_plan(staged_path));
    const auto stage_plan = make_path_kernel_scene_stage_plan(
        *path.scene, path.next_event_estimation, staged_path.enable_ooc_accel_cache);
    staged_path.parallel_surface_tasks =
        caps.supports_surface_tasks && can_split_surface_tasks(
            config.parallel_surface_tasks, path.path_trace_enabled, stage_plan);
    const auto pso_t0 = VtProfileRecorder::steady_ns();
    const auto execution = platform::execution_policy(device);
    const auto effective_execution_block_size = scheduler::staged_block_size(config);
    auto coroutine =
                build_stage_coroutine(staged_path, config.scheduler, order);
            log_coroutine_frame_if_requested(coroutine, config.tuning.dump_coroutine_frame);
    LUISA_INFO("Psycles staged wavefront path coroutine: "
                "subroutines={} frame_fields={} frame_bytes={} capacity={}.",
                coroutine.subroutine_count(),
                coroutine.frame().frame_field_count(),
                coroutine.frame().frame_type()->size(),
                config.wavefront_frame_capacity);
    // OPT-13: Default to 64 threads per block (2 Wave32 warps on NVIDIA/RDNA,
    // 1 Wave64 on GCN/CDNA) to avoid NVIDIA's Max-Blocks-per-SM occupancy cap
    // at 32 threads/block and satisfy AMD's 64-multiple guideline. On Vulkan,
    // heavy single-bucket non-SSS mega-shaders spill registers into local +
    // shared memory under the driver's register cap; raising the block size to
    // 256 bounds per-SM occupancy to 1 CTA (256 threads) so L1 retains spill
    // traffic and groups 8 material-sorted warps per SM. Explicit tuning
    // (`PSYCLES_SHADE_SURFACE_BLOCK_SIZE` / bucket0 override) still wins.
    const auto &surface_buckets = *staged_path.cached_surface_buckets;
    auto shade_surface_block_size = 64u;
    if (device.backend_name() == "vk" &&
        surface_buckets.buckets.size() == 1u &&
        !surface_buckets.buckets[0].may_have_bssrdf &&
        surface_buckets.buckets[0].jit_weight >= 2500u &&
        surface_buckets.buckets[0].unique_routine_groups >= 20u) {
      shade_surface_block_size = 256u;
    }
    if (config.tuning.shade_surface_block_size.has_value() &&
        valid_execution_block_size(
            *config.tuning.shade_surface_block_size)) {
      shade_surface_block_size = *config.tuning.shade_surface_block_size;
    }
    bool has_bucket0_block_override = false;
    auto bucket0_block_size = shade_surface_block_size;
    if (config.tuning.shade_surface_bucket0_block_size.has_value() &&
        valid_execution_block_size(
            *config.tuning.shade_surface_bucket0_block_size)) {
      bucket0_block_size = *config.tuning.shade_surface_bucket0_block_size;
      has_bucket0_block_override = true;
    }
    luisa::compute::coro::WavefrontCoroSchedulerConfig scheduler_config;
    const auto *queue_trace_env = std::getenv("PSYCLES_OOC_QUEUE_TRACE");
    scheduler_config.report_stats = queue_trace_env && std::string_view{queue_trace_env} == "1";
    populate_common_wavefront_scheduler_config(
        scheduler_config, staged_path, config, effective_execution_block_size,
        vt_active);
    scheduler_config.shader_option = platform::with_cost_model_option(
        device, config.shader_option, "path_wavefront_staged");
    if (caps.supports_surface_sorting) {
      for (std::size_t b = 0u; b < surface_buckets.buckets.size(); ++b) {
        std::uint32_t block_size = shade_surface_block_size;
        if (b == 0u && has_bucket0_block_override) {
          block_size = bucket0_block_size;
        }
        scheduler_config.continuation_block_sizes.push_back(
            {.continuation = surface_buckets.buckets[b].continuation_name,
             .execution_block_size = block_size});
      }
      if (surface_buckets.post_closure_substage) {
        scheduler_config.continuation_block_sizes.push_back(
            {.continuation = path_transition::shade_surface_post,
             .execution_block_size = effective_execution_block_size});
      }
    }
    if (coroutine.graph().node_by_name(
            path_transition::intersect_closest) != nullptr) {
      scheduler_config.refill_continuations = {
          path_transition::intersect_closest};
      const bool collect_intersect =
          config.tuning.wavefront_collect_intersect.value_or(
              caps.supports_surface_sorting &&
              surface_buckets.buckets.size() >= 3u);
      if (collect_intersect) {
        scheduler_config.collect_continuations = {
            path_transition::intersect_closest};
        // Several independent surface continuations can produce requests
        // for the same light program. Accumulate that first consumer too.
        if (coroutine.graph().node_by_name(path_transition::shade_light_nee, 0u)) {
          scheduler_config.collect_continuations.emplace_back(
              path_transition::shade_light_nee);
        }
        // A split traversal benefits from gathering shadows across producers.
        // With a single closest-hit stage, delaying the return of these lanes
        // can fragment the next main batch. An explicit override covers both.
        const bool collect_shadows =
            config.tuning.wavefront_collect_intersect.value_or(
                coroutine.graph().node_by_name(
                    path_transition::intersect_partitions, 0u) != nullptr);
        if (collect_shadows && coroutine.graph().node_by_name(
                                   path_transition::intersect_shadow, 0u)) {
          scheduler_config.collect_continuations.emplace_back(
              path_transition::intersect_shadow);
        }
      }
    }
    if (config.on_after_coroutine_build) {
        config.on_after_coroutine_build();
    }
    const auto plan = plan_path_wavefront(
        device, coroutine, scheduler_config, config,
        extensions.memory_bindings(*path.scene));
    auto scheduler = scheduler::make_coro_scheduler<RenderSchedulers::Wavefront>(
                    device, coroutine, scheduler_config);
    if (config.tuning.dump_coroutine_frame) {
        scheduler::log_frame_io("path_staged", coroutine, *scheduler);
    }
    const auto pso_t1 = VtProfileRecorder::steady_ns();
    if (vt_active) {
        staged_path.scene->virtual_texture_cache->record_pso_compile_event(
            pso_t0, pso_t1, "Wavefront Staged Coro PSO Compile");
    }
    if (config.on_before_register_extensions) {
        config.on_before_register_extensions();
    }
    const auto ext_t0 = VtProfileRecorder::steady_ns();
    std::optional<luisa::compute::Stream> preparation_stream;
    if (caps.supports_surface_sorting || vt_active || ooc_active ||
        ooc_part_active) {
      preparation_stream.emplace(device.create_stream());
      if (staged_path.staged_main_ray_order) {
        scheduler->register_extension_handler(
            *preparation_stream, make_main_ray_sort_handler_factory());
      }
      if (caps.supports_surface_sorting) {
        scheduler->register_extension_handler(
            *preparation_stream, make_surface_sort_handler_factory());
      }
      extensions.bind(*scheduler, *preparation_stream, *staged_path.scene);
      scheduler->finalize();
      *preparation_stream << luisa::compute::synchronize();
    }
    const auto ext_t1 = VtProfileRecorder::steady_ns();
    if (vt_active) {
        staged_path.scene->virtual_texture_cache->record_pso_compile_event(
            ext_t0, ext_t1, "Extension Handlers Compile");
    }
    LUISA_INFO("Psycles staged surface queue: keys={} buckets={} "
               "bucket0_groups={} bucket0_jit_weight={} shade_block={} "
               "requested={} typed_annotation={} parallel_surface_tasks={}",
               surface_key_range(*path.scene),
               surface_buckets.buckets.size(),
               surface_buckets.buckets.empty() ? 0u : surface_buckets.buckets[0].unique_routine_groups,
               surface_buckets.buckets.empty() ? 0u : surface_buckets.buckets[0].jit_weight,
               shade_surface_block_size,
               path.staged_surface_sorting,
               staged_path.staged_surface_sort_annotation,
               staged_path.parallel_surface_tasks);
    verify_path_wavefront(*scheduler, plan);
    return PathKernelExecutor{std::make_unique<CoroutineExecutor>(
        config.scheduler, std::move(scheduler), order, extensions)};
        }
        case PathScheduler::persistent: {
    LUISA_ASSERT(config.persistent_worker_count != 0u,
                "Persistent worker count must be positive.");
    LUISA_ASSERT(config.persistent_block_size != 0u,
                "Persistent block size must be positive.");
    LUISA_ASSERT(config.persistent_fetch_size != 0u,
                "Persistent fetch size must be positive.");
    auto shadow_path = make_local_shadow_path(path);
    auto coroutine =
        build_stage_coroutine(shadow_path, config.scheduler);
    log_coroutine_frame_if_requested(coroutine, config.tuning.dump_coroutine_frame);
    // CUDA ray tracing may use OptiX, where lanes cannot share a block
    // barrier. Even global-frame persistent scheduling uses shared counters.
    // Keep the same staged coroutine and run each frame independently.
    if (path.device_features.compute_capability != 0u) {
      LUISA_WARNING("Persistent ray tracing needs block barriers unavailable in OptiX. "
                    "Using a per-thread state machine without worker or fetch limits.");
      luisa::compute::coro::StateMachineCoroSchedulerConfig local;
      local.block_size = luisa::make_uint3(config.persistent_block_size, 1u, 1u);
      local.shader_option = platform::with_cost_model_option(
          device, config.shader_option, "path_state_machine");
      return PathKernelExecutor{std::make_unique<CoroutineExecutor>(
          config.scheduler, scheduler::make_coro_scheduler<RenderSchedulers::StateMachine>(
                                device, coroutine, local))};
    }
    luisa::compute::coro::PersistentThreadsCoroSchedulerConfig scheduler_config;
    scheduler_config.thread_count = config.persistent_worker_count;
    scheduler_config.block_size = config.persistent_block_size;
    scheduler_config.fetch_size = config.persistent_fetch_size;
    scheduler_config.shared_memory_soa = config.persistent_shared_memory_soa;
            scheduler_config.global_memory_ext =
                config.persistent_global_memory_extension;
    scheduler_config.shader_option = platform::with_cost_model_option(
        device, config.shader_option, "path_persistent");
    auto scheduler = scheduler::make_coro_scheduler<RenderSchedulers::Persistent>(
                    device, coroutine, scheduler_config);
            LUISA_INFO(
                "Psycles persistent path coroutine: subroutines={} "
                "frame_fields={} frame_bytes={} workers={} "
                "requested_block={} selected_block={} static_shared_bytes={} "
                "fetch={} shared_soa={} global_extension={} "
                "global_frames={}.",
        coroutine.subroutine_count(), coroutine.frame().frame_field_count(),
                coroutine.frame().frame_type()->size(),
        scheduler->config().thread_count, config.persistent_block_size,
                scheduler->config().block_size,
                scheduler->static_shared_memory_size_bytes(),
        scheduler->config().fetch_size, scheduler->config().shared_memory_soa,
                scheduler->config().global_memory_ext,
                scheduler->config().global_memory_frames);
    return PathKernelExecutor{std::make_unique<CoroutineExecutor>(
        config.scheduler, std::move(scheduler))};
        }
    }
  LUISA_ERROR_WITH_LOCATION("Invalid Psycles path scheduler value {}.",
        static_cast<std::uint32_t>(config.scheduler));
}

}// namespace psycles::render::detail
