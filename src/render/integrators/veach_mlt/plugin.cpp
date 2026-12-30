#include "program.h"
#include "../transport/bidir/transparency.h"
#include "../../samplers/pcg.h"

#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/host_profiler_hook.h"
#include "../../schedule/memory/geometry_replay.h"

#include "../registry/mlt.h"

#include <luisa/core/logging.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>
#include <vector>

namespace psycles::render::detail {
namespace {

using namespace bidir;

using veach_mlt::kVeachIndirectMinLen;

class VeachMltRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                             public DepthSpecializedKernels, public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"veach_mlt"};
  // Bootstrap publishes normalized starting paths before the proposal walk.
  static constexpr std::uint64_t kIndirectCoroPrograms = 2ull;

  [[nodiscard]] static std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) noexcept {
    const auto &cfg = request.memory.integrator;
    const std::uint64_t indirect =
        veach_mlt::Shape::for_render(request.memory).vertices() >=
                veach_mlt::kVeachIndirectMinLen
            ? kIndirectCoroPrograms * request.bounded_frames(std::max(32768u, cfg.mlt_num_chains))
            : 0ull;
    const std::uint64_t transparency =
        (request.transparent_or_holdout && request.residency.active())
            ? request.bounded_frames(65536u)
            : 0ull;
    return indirect + transparency;
  }

  VeachMltRunner(const PathKernelConfig &config,
                 const PathKernelExecutorConfig &exec_cfg,
                 scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _scheduler{exec_cfg.scheduler},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _exec_cfg{exec_cfg},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(
            config.scene, config.background_sampling, config.use_light_tree)},
        _surf_opts{make_bidir_surface_context_options(config)},
        _traversal{_scene, _camera_projection, _light_meta, exec_cfg, _int_cfg, _surf_opts} {
    _buffers.splat.compile(_scene->device, _enable_cache);
    if (config.transparent_background || bidir_scene_may_have_holdout(*_scene)) {
      _transparency.prepare(_scene, _camera_projection, _light_meta, _exec_cfg, _surf_opts);
    }
  }

  void prepare_depth(std::uint32_t max_bounces) override {
    const auto depth = subpath_depth(max_bounces);
    const auto vertices = std::min(depth + 2u, kVeachMaxVerts);
    const bool indirect = vertices >= kVeachIndirectMinLen;
    _traversal.prepare(indirect);
    if (indirect && !_init_kernel) { compile_init(); }
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    auto stages = _traversal.bound_residency();
    if (_transparency.is_compiled()) {
      stages = intersect_replay_stages(stages, _transparency.bound_residency());
    }
    return stages;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(veach_mlt::Shape::for_render(request));
    CoroSchedulerMemoryAccounting acc{plan};
    acc.add_live(_transparency.device_memory_usage());
    if (_traversal.has_direct()) {
      _traversal.account_direct_memory(acc);
    } else {
      _traversal.quote_direct_memory(acc);
    }
    if (_traversal.has_indirect()) {
      _traversal.account_indirect_memory(acc);
    } else if (veach_mlt::Shape::for_render(request).vertices() >= veach_mlt::kVeachIndirectMinLen) {
      _traversal.quote_indirect_memory(acc);
    }
    acc.finish();
    return plan;
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.veach_mlt.render");
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const auto shape = veach_mlt::Shape::for_render(
        {_scene->device, _int_cfg, pixel_count, _scheduler, total_samples, dispatch.parameters.max_bounces});
    const auto max_verts = shape.vertices();

    if (is_first_batch) {
      _norm_sum = 0.0;
      _norm_count = 0u;
    }

    LUISA_ASSERT(max_verts < kVeachIndirectMinLen || (_traversal.has_indirect() && _init_kernel),
                 "Veach MLT dispatch depth was not prepared.");
    _buffers.reserve(_scene->device, shape);
    auto &storage = _buffers;
    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});

    // ------------------------------------------------------------------
    // 1. Direct lighting pass (len == 2 directly visible + len == 3 NEE/BSDF MIS)
    // ------------------------------------------------------------------
    const bool direct_only = max_verts < kVeachIndirectMinLen;
    storage.splat.clear(stream, pixel_count);
    _traversal.direct(stream, dispatch, cam_params, shape, storage);
    storage.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                                  pixel_count, total_samples, 1.0f, direct_only);

    // If max_verts < 4 (max_bounces <= 1), there is no indirect transport (len >= 4).
    if (direct_only) {
      _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                               dispatch, cam_params, _exec_cfg);
      return;
    }

    // ------------------------------------------------------------------
    // 2. Indirect Veach MLT pass (strictly len >= 4)
    // ------------------------------------------------------------------
    const auto n_boot = shape.batch.bootstrap;
    const auto num_chains = shape.batch.chains;
    const auto n_mut_per_chain = shape.batch.mutations_per_chain(total_samples);
    const auto actual_mutations = std::uint64_t{num_chains} * n_mut_per_chain;

    const std::uint32_t batch_seed =
        samplers::pcg::hash(dispatch.parameters.seed ^ (dispatch.sample_first * 0xbf58476du + 53u));

    // Bootstrap all eligible path lengths before chain selection.
    std::vector<float> host_weights(n_boot, 0.0f);
    _traversal.bootstrap(stream, dispatch, cam_params, shape, storage, batch_seed);
    stream << storage.boot_weights.view(0u, n_boot).copy_to(host_weights.data())
           << synchronize();

    double boot_sum = 0.0;
    for (float w : host_weights) {
      if (w > 0.0f && std::isfinite(w)) {
        boot_sum += static_cast<double>(w);
      }
    }
    _norm_sum += boot_sum;
    _norm_count += static_cast<std::uint64_t>(n_boot);

    storage.splat.clear(stream, pixel_count);
    if (boot_sum <= 0.0) {
      storage.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, total_samples, 0.0f, true);
      _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                               dispatch, cam_params, _exec_cfg);
      return;
    }

    // Stratified systematic resampling from HostAliasTable
    HostAliasTable alias;
    alias.build(host_weights);
    std::vector<luisa::uint> boot_picks(num_chains, 0u);
    const double inv_chains = 1.0 / static_cast<double>(num_chains);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const double u_strat = (static_cast<double>(c) +
                              static_cast<double>(samplers::pcg::sample(batch_seed ^ 0xa4093822u, c))) *
                             inv_chains;
      boot_picks[c] = alias.sample_host(static_cast<float>(std::clamp(u_strat, 0.0, 0.99999994)));
    }

    stream << storage.chain_boot_idx.view(0u, num_chains).copy_from(boot_picks.data())
           << (*_init_kernel)(storage.cur_headers, storage.chain_verts, storage.chain_rng_state,
                              storage.chain_norm_sum, storage.chain_norm_cnt,
                              storage.boot_headers, storage.boot_verts, storage.chain_boot_idx,
                              num_chains, batch_seed)
                  .dispatch(num_chains);

    // A chain may outlive one 32-bit normalization counter. Preserve
    // its accepted path and RNG while draining completed counter ranges.
    std::vector<luisa::float2> host_norm_sum(num_chains, luisa::make_float2(0.0f));
    std::vector<luisa::uint> host_norm_cnt(num_chains, 0u);
    double batch_chain_sum = 0.0;
    std::uint64_t batch_chain_cnt = 0u;
    std::uint32_t nonzero_boot = 0u;
    double max_boot_w = 0.0;
    for (float w : host_weights) {
      if (w > 0.0f && std::isfinite(w)) {
        ++nonzero_boot;
        max_boot_w = std::max(max_boot_w, static_cast<double>(w));
      }
    }
    double max_chain_avg = 0.0;
    std::uint32_t zero_norm_chains = 0u;
    shape.batch.record_mutations(total_samples, [&](std::uint32_t steps, bool) {
      _traversal.propose(stream, dispatch, cam_params, shape, storage, steps);
      // Reduce per-chain full-path mutation normalization estimates into global fp64 accumulator
      stream << storage.chain_norm_sum.view(0u, num_chains).copy_to(host_norm_sum.data())
             << storage.chain_norm_cnt.view(0u, num_chains).copy_to(host_norm_cnt.data())
             << synchronize();

      for (std::uint32_t c = 0u; c < num_chains; ++c) {
        const double chain_s =
            static_cast<double>(host_norm_sum[c].x) - static_cast<double>(host_norm_sum[c].y);
        if (std::isfinite(chain_s) && chain_s >= 0.0) {
          _norm_sum += chain_s;
          batch_chain_sum += chain_s;
          if (host_norm_cnt[c] > 0u) {
            max_chain_avg = std::max(
                max_chain_avg, chain_s / static_cast<double>(host_norm_cnt[c]));
          } else {
            ++zero_norm_chains;
          }
        } else {
          ++zero_norm_chains;
        }
        _norm_count += static_cast<std::uint64_t>(host_norm_cnt[c]);
        batch_chain_cnt += static_cast<std::uint64_t>(host_norm_cnt[c]);
      }
    });

    const double b_final =
        (_norm_count > 0u) ? (_norm_sum / static_cast<double>(_norm_count)) : 0.0;
    const float splat_scale = static_cast<float>(
        b_final *
        (static_cast<double>(pixel_count) / static_cast<double>(actual_mutations)) *
        static_cast<double>(total_samples));
    if (const char *norm_env = std::getenv("PSYCLES_VEACH_NORM_AUDIT");
        norm_env != nullptr && norm_env[0] == '1') {
      const double b_boot = n_boot > 0u ? (boot_sum / static_cast<double>(n_boot)) : 0.0;
      const double b_chain_batch =
          batch_chain_cnt > 0u ? (batch_chain_sum / static_cast<double>(batch_chain_cnt)) : 0.0;
      LUISA_INFO(
          "PSYCLES_VEACH_NORM_AUDIT: sample_first={} total_samples={} n_boot={} nonzero_boot={} "
          "boot_sum={:.6e} b_boot={:.6e} max_boot_w={:.6e} chain_norm_sum_batch={:.6e} "
          "chain_norm_cnt_batch={} b_chain_batch={:.6e} max_chain_avg={:.6e} "
          "zero_norm_chains={} b_final={:.6e} actual_mutations={} splat_scale={:.6e}",
          dispatch.sample_first, total_samples, n_boot, nonzero_boot,
          boot_sum, b_boot, max_boot_w, batch_chain_sum,
          static_cast<unsigned long long>(batch_chain_cnt), b_chain_batch, max_chain_avg,
          zero_norm_chains, b_final, static_cast<unsigned long long>(actual_mutations), splat_scale);
      LUISA_INFO(
          "PSYCLES_VEACH_NORM_AUDIT_JSON={{\"sample_first\":{},\"total_samples\":{},\"n_boot\":{},\"nonzero_boot\":{},"
          "\"boot_sum\":{:.9e},\"b_boot\":{:.9e},\"max_boot_w\":{:.9e},\"chain_norm_sum_batch\":{:.9e},"
          "\"chain_norm_cnt_batch\":{},\"b_chain_batch\":{:.9e},\"max_chain_avg\":{:.9e},"
          "\"zero_norm_chains\":{},\"b_final\":{:.9e},\"actual_mutations\":{},\"splat_scale\":{:.9e}}}",
          dispatch.sample_first, total_samples, n_boot, nonzero_boot,
          boot_sum, b_boot, max_boot_w, batch_chain_sum,
          static_cast<unsigned long long>(batch_chain_cnt), b_chain_batch, max_chain_avg,
          zero_norm_chains, b_final, static_cast<unsigned long long>(actual_mutations), splat_scale);
    }
    storage.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, total_samples, splat_scale, true);
    _transparency.accumulate(stream, _scene, _camera_projection, _light_meta,
                             dispatch, cam_params, _exec_cfg);
  }

private:
  void compile_init() {
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;
    Kernel1D ik = [](BufferVar<VeachPathHeaderGpu> cur_hdrs,
                     BufferVar<VeachVertexGpu> chain_verts,
                     BufferUInt rng_state,
                     BufferFloat2 norm_sum,
                     BufferUInt norm_cnt,
                     BufferVar<VeachPathHeaderGpu> boot_hdrs,
                     BufferVar<VeachVertexGpu> boot_verts,
                     BufferUInt boot_idx,
                     UInt chains,
                     UInt batch_seed) noexcept {
      set_block_size(64u);
      const UInt c = dispatch_x();
      $if(c < chains) {
        const UInt bi = boot_idx.read(c);
        const auto h = boot_hdrs.read(bi);
        cur_hdrs.write(c, h);
        veach_copy_path(chain_verts, c * kVeachMaxVerts,
                        boot_verts, bi * kVeachMaxVerts, h.len);
        samplers::pcg::Stream rng{samplers::pcg::mix(batch_seed, c + 0x7f4a7c15u), c + 1u};
        rng_state.write(c, rng.state);
        norm_sum.write(c, make_float2(0.0f));
        norm_cnt.write(c, 0u);
      };
    };
    ik.function()->set_name("veach_mlt_init_chains");
    _init_kernel = _scene->device.compile(ik, opt);
  }

  using InitKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachVertexGpu>, Buffer<luisa::uint>,
      Buffer<luisa::float2>, Buffer<luisa::uint>,
      Buffer<VeachPathHeaderGpu>, Buffer<VeachVertexGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t>;

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  PathScheduler _scheduler;
  bool _enable_cache{true};
  PathKernelExecutorConfig _exec_cfg{};
  scene::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSurfaceContextOptions _surf_opts;
  veach_mlt::Buffers _buffers;
  BidirTransparencyPass _transparency;
  veach_mlt::Traversal _traversal;

  // Persistent global fp64 normalization factor accumulator (bootstrap + all full-path mutations)
  double _norm_sum{0.0};
  std::uint64_t _norm_count{0u};

  std::optional<InitKernelT> _init_kernel;
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_veach_mlt_integrator_plugin() noexcept {
  return std::make_shared<mlt::Plugin<VeachMltRunner, veach_mlt::Buffers>>();
}

} // namespace psycles::render::detail
