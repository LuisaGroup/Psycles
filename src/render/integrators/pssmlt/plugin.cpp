#include "../../samplers/pcg.h"
#include "program.h"
#include "../transport/bidir/transparency.h"
#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/memory/geometry_replay.h"

#include "../registry/mlt.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace psycles::render::detail {
namespace {

using namespace bidir;

class PssmltRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                           public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"pssmlt"};

  [[nodiscard]] static std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) noexcept {
    return (request.transparent_or_holdout && request.residency.active())
               ? request.bounded_frames(65536u)
               : 0ull;
  }

  PssmltRunner(const PathKernelConfig &config,
               const PathKernelExecutorConfig &exec_cfg,
               scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _exec_cfg{exec_cfg},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(
            config.scene, config.background_sampling, config.use_light_tree)},
        _surf_opts{make_bidir_surface_context_options(config)} {
    _buffers.splat.compile(_scene->device, _enable_cache);
    pssmlt::compile_walk(_program, exec_cfg, _scene, _camera_projection,
                          _light_meta, _int_cfg, _surf_opts);
    if (config.transparent_background || bidir_scene_may_have_holdout(*_scene)) {
      _transparency.prepare(_scene, _camera_projection, _light_meta, _exec_cfg, _surf_opts);
    }
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    auto stages = _program.bound_residency();
    if (_transparency.is_compiled()) {
      stages = intersect_replay_stages(stages, _transparency.bound_residency());
    }
    return stages;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    const auto batch = mlt::planned_batch(request);
    auto plan = _buffers.plan(batch);
    CoroSchedulerMemoryAccounting acc{plan};
    acc.add_live(_program.device_memory_usage());
    acc.add_live(_transparency.device_memory_usage());
    acc.finish();
    return plan;
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool) override {
    const bool is_cpu = platform::execution_policy(_scene->device).is_scalar_cpu();
    const auto batch = mlt::Batch::for_render(_int_cfg, is_cpu, std::max(dispatch.pixel_count, 1u),
                                              dispatch.samples, dispatch.parameters.max_bounces);
    const auto pixel_count = batch.pixels;
    const auto n_boot = batch.bootstrap;
    const auto num_chains = batch.chains;
    const auto max_depth = batch.depth;

    _buffers.reserve(_scene->device, batch);

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const std::uint32_t batch_seed =
        samplers::pcg::hash(dispatch.parameters.seed ^ (dispatch.sample_first * 0x9e3779b9u + 17u));

    const auto dispatch_range = [&](mlt::Range range) {
      _program.dispatch(stream, range.lanes, _buffers.pss_buffer, _buffers.chain_states,
                        _buffers.chain_seeds,
                        _buffers.boot_weights, _buffers.splat.buffer(), dispatch.parameters,
                        cam_params, range.lanes, range.phase, range.offset, batch_seed,
                        max_depth, range.steps, range.normalization);
    };
    batch.record_bootstrap(dispatch_range);

    std::vector<float> host_weights(n_boot, 0.0f);
    stream << _buffers.boot_weights.view(0u, n_boot).copy_to(host_weights.data()) << synchronize();

    double sum_w = 0.0;
    for (float w : host_weights) {
      if (w > 0.0f && std::isfinite(w)) {
        sum_w += static_cast<double>(w);
      }
    }
    const float b = static_cast<float>(sum_w / static_cast<double>(n_boot));
    _buffers.splat.clear(stream, pixel_count);
    if (b <= 0.0f) {
      _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, dispatch.samples, 0.0f, true);
      _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                               dispatch, cam_params, _exec_cfg);
      return;
    }

    const auto picks = mlt_stratified_resample_indices(
        host_weights, num_chains, batch_seed ^ 0x243f6a88u);
    _init_seeds.resize(num_chains);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      _init_seeds[c] = mlt_boot_seed(batch_seed, picks[c]);
    }

    // 2. Initialize chains via replay
    stream << _buffers.chain_seeds.view(0u, num_chains).copy_from(_init_seeds.data());
    batch.record_chains(dispatch.samples, b, dispatch_range);

    _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, dispatch.samples, batch.splat_scale(dispatch.samples), true);
    _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                             dispatch, cam_params, _exec_cfg);
  }

private:
  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  PathKernelExecutorConfig _exec_cfg{};
  scene::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSurfaceContextOptions _surf_opts;
  pssmlt::Storage _buffers;
  BidirTransparencyPass _transparency;
  pssmlt::WalkProgram _program;
  std::vector<luisa::uint> _init_seeds;
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_pssmlt_integrator_plugin() noexcept {
  return std::make_shared<mlt::Plugin<PssmltRunner, pssmlt::Storage>>();
}

} // namespace psycles::render::detail
