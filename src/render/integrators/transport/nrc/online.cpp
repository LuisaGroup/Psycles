#include "online.h"
#include "../../../samplers/pcg.h"
#include "pass.h"
#include "training.h"

#include <psycles/platform/device_execution.h>
#include <luisa/core/logging.h>

#include <chrono>

namespace psycles::render::detail::nrc {

struct OnlineCache::Impl {
  Device &device;
  NrcPass model;
  TraceTrainShader trace;
  bool scalar;
  std::uint32_t requested_batch;
  std::uint32_t suffix_bounces;
  std::uint32_t steps;
  std::uint32_t warmup;
  float learning_rate;
  float decay;
  bool self_training;
  bool persist;
  std::uint32_t pixels{};
  std::uint32_t bound_capacity{};
  NrcTrainingShape shape{};
  std::uint64_t sequence{};
  bool pending{};

  Impl(const std::shared_ptr<SceneData> &scene, CameraProjection projection,
       const BidirLightMeta &lights, const scene::IntegratorConfig &config,
       const PathKernelExecutorConfig &exec_cfg,
       bidir::BidirSurfaceContextOptions surf_opts)
      : device{scene->device},
        model{device, lights, config.nrc_hash_table_log2, config.nrc_mode,
              exec_cfg.shader_option.enable_cache},
        trace{compile_training(scene, projection, lights, exec_cfg,
            ShaderOption{.enable_cache = exec_cfg.shader_option.enable_cache,
                         .enable_fast_math = true,
                         .name = "nrc_trace_train_paths"},
            surf_opts.without_lod_telemetry())},
        scalar{platform::execution_policy(scene->device).is_scalar_cpu()},
        requested_batch{config.nrc_train_batch_size},
        suffix_bounces{std::clamp(config.nrc_train_suffix_bounces, 1u, kMaxChainVerts)},
        steps{config.nrc_train_steps_per_pass},
        warmup{scalar ? std::min(config.nrc_warmup_steps, 8u) : config.nrc_warmup_steps},
        learning_rate{std::max(config.nrc_learning_rate, 1.0e-5f)},
        decay{std::clamp(config.nrc_ema_decay, 0.f, 0.9999f)},
        self_training{config.nrc_self_training},
        persist{config.nrc_persist_weights} {}
};

OnlineCache::OnlineCache(const std::shared_ptr<SceneData> &scene,
                         CameraProjection projection, const BidirLightMeta &lights,
                         const scene::IntegratorConfig &config,
                         const PathKernelExecutorConfig &exec_cfg,
                         bidir::BidirSurfaceContextOptions surf_opts)
    : _impl{std::make_unique<Impl>(scene, projection, lights, config, exec_cfg, surf_opts)} {}

OnlineCache::OnlineCache(const std::shared_ptr<SceneData> &scene,
                         CameraProjection projection, const BidirLightMeta &lights,
                         const scene::IntegratorConfig &config, bool enable_shader_cache)
    : OnlineCache{scene, projection, lights, config, [&] {
        PathKernelExecutorConfig cfg{};
        cfg.scheduler = PathScheduler::megakernel;
        cfg.shader_option.enable_cache = enable_shader_cache;
        return cfg;
      }()} {}

OnlineCache::~OnlineCache() noexcept = default;

core::RenderMemoryPlan OnlineCache::plan(std::uint32_t pixels) const noexcept {
  if (!pixels) { return {}; }
  const auto shape = nrc_training_shape(pixels, _impl->requested_batch, _impl->scalar);
  auto out = _impl->model.plan(pixels, shape.rays, shape.batch_size);
  CoroSchedulerMemoryAccounting acc{out};
  acc.add_live(_impl->trace.device_memory_usage());
  acc.finish();
  return out;
}

bool OnlineCache::uses_cooperative_vectors() const noexcept {
  return _impl->model.uses_cooperative_vectors();
}

scheduler::ReplayStages OnlineCache::bound_residency() const noexcept {
  return _impl->trace.bound_residency();
}

luisa::compute::coro::CoroSchedulerDeviceMemoryUsage
OnlineCache::device_memory_usage() const noexcept {
  return _impl->trace.device_memory_usage();
}

BufferView<NrcQueryRecordGpu> OnlineCache::bind_queries(std::uint32_t capacity) {
  auto &state = *_impl;
  LUISA_ASSERT(capacity && !state.pending && !state.bound_capacity,
               "A captured NRC query buffer must have a unique positive capacity.");
  auto &queries = state.model.records.render_queries;
  scheduler::ReserveBuffers{state.device}(queries, capacity);
  state.bound_capacity = capacity;
  return queries.view();
}

void OnlineCache::prepare(Stream &stream, std::uint32_t pixels, bool first_batch,
                          std::uint32_t seed) {
  auto &state = *_impl;
  LUISA_ASSERT(!state.pending && pixels, "Cannot replace pending NRC transport records.");
  LUISA_ASSERT(!state.bound_capacity || pixels <= state.bound_capacity,
               "NRC window exceeds the query buffer bound at JIT time.");
  state.pixels = pixels;
  state.shape = nrc_training_shape(pixels, state.requested_batch, state.scalar);
  state.model.prepare(stream, pixels, state.shape.rays, state.shape.batch_size,
                      first_batch && !state.persist, seed);
}

void OnlineCache::train(Stream &stream, const TrainingInputs &input, std::uint32_t pass_seed,
                        TrainingProfile *profile) {
  auto &state = *_impl;
  LUISA_ASSERT(!state.pending && state.pixels, "NRC training requires an idle, prepared cache.");
  auto &model = state.model;
  const auto [rays, batch] = state.shape;
  TrainingProfile ignored;
  auto &stats = profile ? *profile : ignored;
  stats.rays = rays;
  stats.batch_size = batch;
  auto stamp = [&] {
    stream << synchronize();
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  };
  // Build fresh targets against the previous published version. The next
  // round may observe the EMA only after both optimizers have been queued.
  const auto schedule = nrc_training_schedule(model.ready(), state.warmup, state.steps);
  schedule.record([&](std::uint32_t round) {
    const auto seed = samplers::pcg::hash(pass_seed ^ (round * 0x517cc1b7u));
    const double begin = profile ? stamp() : 0.;
    auto &records = model.records;
    state.trace.dispatch(stream, rays, records.train_chains, records.chain_metas,
                         records.tail_queries, records.sample_counter,
                         input.filter, input.has_filter ? 1u : 0u,
                         input.parameters, input.camera, rays, input.max_bounces,
                         state.suffix_bounces, seed, input.triangle_area_pdf,
                         input.light_selection_pdf);
    const double traced = profile ? stamp() : 0.;
    model.finalize_targets(stream, rays, state.self_training);
    if (profile) {
      stats.trace_ms += traced - begin;
      stats.finalize_ms += stamp() - traced;
    }
    return seed;
  }, [&](std::uint32_t seed) {
    model.train_step(stream, seed, batch, state.learning_rate, state.decay,
                     profile != nullptr, stamp, stats.fwd_bwd_ms, stats.mlp_ms, stats.hash_ms);
    ++stats.steps;
  });
}

PrefixBindings OnlineCache::prefix() {
  auto &state = *_impl;
  LUISA_ASSERT(!state.pending && state.pixels, "NRC prefix requires an idle, prepared cache.");
  auto &records = state.model.records;
  state.pending = true;
  return {records.render_queries.view(), records.pass_rad.view(),
          records.pass_normal.view(), records.pass_albedo.view(),
          state.model.version(), ++state.sequence};
}

void OnlineCache::resolve(Stream &stream, const PrefixBindings &prefix,
                          BufferView<luisa::float4> film, BufferView<luisa::float4> normal,
                          BufferView<luisa::float4> albedo, BufferView<luisa::uint> counts,
                          bool write_aux) {
  auto &state = *_impl;
  LUISA_ASSERT(state.pending && prefix.sequence == state.sequence &&
                   prefix.version == state.model.version() &&
                   prefix.queries.handle() == state.model.records.render_queries.handle(),
               "Resolving a stale or already consumed NRC prefix.");
  state.model.evaluate(stream, film, normal, albedo, counts, state.pixels, write_aux ? 1u : 0u);
  state.pending = false;
}

} // namespace psycles::render::detail::nrc
