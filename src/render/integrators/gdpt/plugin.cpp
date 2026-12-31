// SPDX-License-Identifier: Apache-2.0
#include "program.h"
#include "reduction.h"
#include "../../schedule/memory/buffer_clear.h"
#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/host_profiler_hook.h"
#include "../../schedule/memory/geometry_replay.h"

#include "../registry/runner.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace psycles::render::detail {
namespace {

using namespace bidir;
using namespace gdpt;

class GdptRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                         public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"gdpt"};

  GdptRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _scheduler{exec_cfg.scheduler},
        _int_cfg{std::move(int_cfg)} {
    const auto cache = exec_cfg.shader_option.enable_cache;
    _clear_values.compile(_scene->device, cache);
    _reduction.compile(_scene->device, cache);
    _poisson.initialize(_scene->device, cache);
    const auto lights = build_bidir_light_meta(
        config.scene, config.background_sampling, config.use_light_tree);
    gdpt::compile_walks(_program, exec_cfg, _scene, _camera_projection, lights,
                        _scene->subsurface_accel.has_value(),
                        bidir::make_bidir_surface_context_options(config));
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    return _program.bound_residency();
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(gdpt::Shape::for_render(request));
    CoroSchedulerMemoryAccounting acc{plan};
    acc.add_live(_program.device_memory_usage());
    acc.finish();
    return plan;
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.gdpt.render");
    const std::uint32_t width = std::max(dispatch.width, 1u);
    const std::uint32_t height = std::max(dispatch.height, 1u);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const bool has_sss = _scene->subsurface_accel.has_value();

    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const float tau_r = std::clamp(_int_cfg.gdpt_roughness_threshold, 0.0f, 1.0f);
    const float d_min = std::max(_int_cfg.gdpt_min_distance, 0.0f);

    const auto shape = gdpt::Shape::for_render({
        _scene->device, _int_cfg, pixel_count, _scheduler,
        total_samples, dispatch.parameters.max_bounces, has_sss});
    auto &b = _buffers;
    const bool grew = b.reserve(_scene->device, shape);
    if (is_first_batch || grew || _accum_samples == 0u) {
      _clear_values(stream, b.primal, pixel_count * 3u);
      _clear_values(stream, b.gx, pixel_count * 3u);
      _clear_values(stream, b.gy, pixel_count * 3u);
      _clear_values(stream, b.transparency, pixel_count);
      _accum_samples = 0u;
    }

    render_waves(stream, dispatch, shape, cam_params, tau_r, d_min);
    _accum_samples += total_samples;
    _poisson.solve(stream, b.reconstruction, b.primal, b.gx, b.gy, b.transparency,
                   dispatch.combined, dispatch.sample_count, width, height,
                   _accum_samples, _int_cfg);
  }

private:
  void render_waves(Stream &stream, const PathKernelDispatch &dispatch,
                     const gdpt::Shape &shape, const BidirCameraParams &cam_params,
                     float tau_r, float d_min) {
    const auto &waves = shape.waves;
    const auto max_depth = shape.depth;
    auto &b = _buffers;
    waves.record(dispatch.sample_first, [&](scheduler::SampleWaves::Wave wave) {
      const auto [sample_first, p_off, p_cnt, num_base] = wave;
      _program.dispatch(stream, num_base, b.radiance, b.gradients, b.sample_transparency, b.base_recs,
                        b.base_nee_replay_rgb, b.base_sss_nee_rgb, b.rc_recs,
                        b.base_rc_nee_vis, b.rc_L_deeper, b.rc_base_C_deeper,
                        dispatch.parameters, cam_params, p_off, p_cnt, sample_first,
                        num_base, max_depth, tau_r, d_min);
      _reduction.dispatch(stream, b, wave, dispatch.width);
    });
  }

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  PathScheduler _scheduler;
  scene::IntegratorConfig _int_cfg;
  scheduler::BufferClear<float> _clear_values;
  gdpt::SampleReduction _reduction;
  GdptPoissonSolver _poisson;
  std::uint32_t _accum_samples{};
  gdpt::WalkProgram _program;
  gdpt::Buffers _buffers;
};

class GdptPlugin final : public RunnerPlugin<GdptRunner>, public BoundedWavefrontProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(const RenderMemoryRequest &request) const noexcept override {
    return gdpt::Shape::for_render(request).staged;
  }

  [[nodiscard]] std::uint32_t wavefront_lane_limit(
      const scene::IntegratorConfig &) const noexcept override {
    return gdpt::Shape::lane_limit;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return gdpt::Buffers::cold_plan(request);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_gdpt_integrator_plugin() noexcept {
  return std::make_shared<GdptPlugin>();
}

} // namespace psycles::render::detail
