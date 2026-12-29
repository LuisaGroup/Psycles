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

class MmltRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                           public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"mmlt"};

  [[nodiscard]] static std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) noexcept {
    return (request.transparent_or_holdout && request.residency.active())
               ? request.bounded_frames(65536u)
               : 0ull;
  }

  MmltRunner(const PathKernelConfig &config,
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
    mmlt::compile_walks(_program, exec_cfg, _scene, _camera_projection,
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
    const std::uint32_t num_depths = max_depth + 1u;
    const std::uint32_t max_verts = std::min(max_depth + 2u, kMaxSubpathVerts);
    _buffers.reserve(_scene->device, batch);
    auto &paths = _buffers.paths;

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const std::uint32_t batch_seed =
        samplers::pcg::hash(dispatch.parameters.seed ^ (dispatch.sample_first * 0x85ebca6bu + 31u));

    const auto dispatch_range = [&](mlt::Range range) {
      _program.dispatch(stream, range.lanes, _buffers.pss_buffer, _buffers.chain_states,
                        _buffers.chain_seeds, paths.chain_depths, paths.cam_verts, paths.light_verts,
                        _buffers.boot_weights, _buffers.splat.buffer(), dispatch.parameters,
                        cam_params, range.lanes, range.phase, range.offset, batch_seed,
                        max_verts, num_depths, range.steps, range.normalization);
    };
    batch.record_bootstrap(dispatch_range);

    const std::size_t boot_w_count = static_cast<std::size_t>(n_boot) * num_depths;
    std::vector<float> host_weights(boot_w_count, 0.0f);
    stream << _buffers.boot_weights.view(0u, boot_w_count).copy_to(host_weights.data()) << synchronize();

    std::vector<double> b_d(num_depths, 0.0);
    double b_total = 0.0;
    std::vector<HostAliasTable> alias_by_depth(num_depths);
    std::vector<std::vector<std::uint32_t>> seed_idx_by_depth(num_depths);
    for (std::uint32_t d = 0u; d < num_depths; ++d) {
      double sum_d = 0.0;
      std::vector<float> w_d;
      for (std::uint32_t i = 0u; i < n_boot; ++i) {
        const float w = host_weights[static_cast<std::size_t>(i) * num_depths + d];
        if (w > 0.0f && std::isfinite(w)) {
          sum_d += static_cast<double>(w);
          w_d.push_back(w);
          seed_idx_by_depth[d].push_back(i);
        }
      }
      b_d[d] = sum_d / static_cast<double>(n_boot);
      b_total += b_d[d];
      if (!w_d.empty()) {
        alias_by_depth[d].build(w_d);
      }
    }

    _buffers.splat.clear(stream, pixel_count);
    if (b_total <= 0.0) {
      _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, dispatch.samples, 0.0f, true);
      _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                               dispatch, cam_params, _exec_cfg);
      return;
    }

    std::vector<double> depth_cdf(num_depths, 0.0);
    double running = 0.0;
    std::uint32_t last_nonzero_d = 0u;
    for (std::uint32_t d = 0u; d < num_depths; ++d) {
      if (b_d[d] > 0.0 && !seed_idx_by_depth[d].empty()) {
        running += b_d[d] / b_total;
        last_nonzero_d = d;
      }
      depth_cdf[d] = running;
    }
    depth_cdf[last_nonzero_d] = 1.0;

    _init_seeds.resize(num_chains);
    _init_depths.assign(num_chains, last_nonzero_d);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const double u_d =
          (static_cast<double>(c) + static_cast<double>(samplers::pcg::sample(batch_seed ^ 0x13198a2eu, c))) /
          static_cast<double>(num_chains);
      std::uint32_t depth = last_nonzero_d;
      for (std::uint32_t d = 0u; d < num_depths; ++d) {
        if (b_d[d] > 0.0 && !seed_idx_by_depth[d].empty() && u_d <= depth_cdf[d]) {
          depth = d;
          break;
        }
      }
      const std::uint32_t pick =
          alias_by_depth[depth].sample_host(samplers::pcg::sample(batch_seed ^ 0x03707344u, c));
      _init_depths[c] = depth;
      _init_seeds[c] = mlt_boot_seed(batch_seed, seed_idx_by_depth[depth][pick]);
    }

    // 2. Initialize chains via replay
    stream << _buffers.chain_seeds.view(0u, num_chains).copy_from(_init_seeds.data())
           << paths.chain_depths.view(0u, num_chains).copy_from(_init_depths.data());
    batch.record_chains(dispatch.samples, static_cast<float>(b_total), dispatch_range);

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
  mmlt::Storage _buffers;
  BidirTransparencyPass _transparency;
  mmlt::WalkProgram _program;
  std::vector<luisa::uint> _init_seeds;
  std::vector<luisa::uint> _init_depths;
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_mmlt_integrator_plugin() noexcept {
  return std::make_shared<mlt::Plugin<MmltRunner, mmlt::Storage>>();
}

} // namespace psycles::render::detail
