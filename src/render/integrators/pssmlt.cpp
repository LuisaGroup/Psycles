#include "../schedule/coro/wavefront_step.h"
#include "pssmlt/walk.h"
#include "../schedule/builder.h"
#include "../schedule/executor.h"

#include <psycles/render/integrators/integrator.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;
using luisa::compute::isinf;
using luisa::compute::isnan;

using pssmlt::PssmltChainStateGpu;
using pssmlt::PssmltWalkStateGpu;

class PssmltRunner final : public CustomIntegratorRunner, public RenderMemoryProvider {
public:
  PssmltRunner(const PathKernelConfig &config,
               const PathKernelExecutorConfig &exec_cfg,
               contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {}

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return _buffers.plan(mlt::planned_batch(request), true);
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool) override {
    const bool is_cpu = execution_policy(_scene->device).is_scalar_cpu();
    const auto batch = mlt::Batch::for_render(_int_cfg, is_cpu, std::max(dispatch.pixel_count, 1u),
                                              dispatch.samples, dispatch.parameters.max_bounces);
    const auto [pixel_count, n_boot, boot_tile, num_chains, max_depth] = batch;
    const auto n_mut_per_chain = batch.mutations_per_chain(dispatch.samples);

    _tracer.initialize(_scene, _enable_cache);
    _buffers.reserve(_scene->device, batch, true, _enable_cache);
    auto &queue = _buffers.closest;
    ensure_kernels(max_depth, is_cpu);

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const std::uint32_t batch_seed =
        host_pcg_hash32(dispatch.parameters.seed ^ (dispatch.sample_first * 0x9e3779b9u + 17u));

    const scheduler::ImmediateWavefront traversal{
        stream, _tracer, queue.active_a, queue.active_b, queue.trace_rays, queue.trace_hits, _buffers.counters};
    auto run_pt_wave = [&](std::uint32_t lanes, std::uint32_t mode,
                           std::uint32_t boot_off, bool is_replay, bool write_pss) {
      traversal.walk(0u, max_depth + 1u, lanes, [&](std::uint32_t d, auto step) {
        traversal.shadows(_buffers.shadow_items, 2u, lanes, _buffers.prop_L, [&] {
          auto [in_idx, out_idx, in_off, out_off] = step;
          stream << (*_bounce_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.walk_states, _buffers.prop_L,
                                 in_idx, queue.trace_hits, out_idx, queue.trace_rays,
                                 _buffers.shadow_items, _buffers.counters, in_off, out_off, lanes,
                                 dispatch.parameters, cam_params, d,
                                 is_replay ? 1u : 0u, write_pss ? 1u : 0u,
                                 mode == 0u ? boot_off : 0u)
                        .dispatch(lanes);
        });
      });
    };

    // 1. Bootstrap pass
    for (std::uint32_t off = 0u; off < n_boot; off += boot_tile) {
      const std::uint32_t cnt = std::min(boot_tile, n_boot - off);
      _tracer.clear_u32(stream, _buffers.counters, 4u);
      stream << (*_start_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, _buffers.walk_states, _buffers.prop_L,
                            queue.active_a, queue.trace_rays, _buffers.counters,
                            cam_params, cnt, 0u, off, batch_seed, 0u, 0u)
                    .dispatch(cnt);
      run_pt_wave(cnt, 0u, off, true, false);
      stream << (*_collect_boot_k)(_buffers.prop_L, _buffers.boot_weights, off, cnt).dispatch(cnt);
    }

    std::vector<float> host_weights(n_boot, 0.0f);
    stream << _buffers.boot_weights.view(0u, n_boot).copy_to(host_weights.data()) << synchronize();

    double sum_w = 0.0;
    for (float w : host_weights) {
      if (w > 0.0f && std::isfinite(w)) {
        sum_w += static_cast<double>(w);
      }
    }
    const float b = static_cast<float>(sum_w / static_cast<double>(n_boot));
    _buffers.splat.clear(stream);
    if (b <= 0.0f) {
      _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, dispatch.samples, 0.0f, true);
      return;
    }

    HostAliasTable alias;
    alias.build(host_weights);
    std::vector<luisa::uint> init_seeds(num_chains, 0u);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const std::uint32_t bi = alias.sample_host(host_hash_float(batch_seed ^ 0x243f6a88u, c));
      init_seeds[c] = host_mlt_boot_seed(batch_seed, bi);
    }

    // 2. Initialize chains via replay
    _tracer.clear_u32(stream, _buffers.counters, 4u);
    stream << _buffers.chain_seeds.view(0u, num_chains).copy_from(init_seeds.data())
           << (*_start_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, _buffers.walk_states, _buffers.prop_L,
                          queue.active_a, queue.trace_rays, _buffers.counters,
                          cam_params, num_chains, 1u, 0u, batch_seed, 0u, 0u)
                  .dispatch(num_chains);
    run_pt_wave(num_chains, 1u, 0u, true, true);
    stream << (*_finish_init_k)(_buffers.chain_states, _buffers.prop_L, num_chains).dispatch(num_chains);

    // 3. Metropolis mutations
    for (std::uint64_t m = 0u; m < n_mut_per_chain; ++m) {
      _tracer.clear_u32(stream, _buffers.counters, 4u);
      stream << (*_start_k)(_buffers.pss_buffer, _buffers.chain_states, _buffers.chain_seeds, _buffers.walk_states, _buffers.prop_L,
                            queue.active_a, queue.trace_rays, _buffers.counters,
                            cam_params, num_chains, 2u, 0u, batch_seed, static_cast<std::uint32_t>(m), 0u)
                    .dispatch(num_chains);
      run_pt_wave(num_chains, 2u, 0u, false, true);
      stream << (*_mh_step_k)(_buffers.splat.buffer(), _buffers.pss_buffer, _buffers.chain_states, _buffers.prop_L,
                              cam_params, num_chains, b)
                    .dispatch(num_chains);
      if ((m + 1u) % 64u == 0u) {
        stream << synchronize();
      }
    }

    _buffers.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, dispatch.samples, batch.splat_scale(dispatch.samples), true);
  }

private:
  void ensure_kernels(std::uint32_t max_depth, bool is_cpu) {
    if (_bounce_k) {
      return;
    }
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const float large_prob = std::clamp(_int_cfg.mlt_large_step_prob, 0.0f, 1.0f);
    const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};

    {
      Kernel1D k = [large_prob, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<PssmltChainStateGpu> chains,
                       BufferUInt chain_seeds,
                       BufferVar<PssmltWalkStateGpu> walks,
                       BufferFloat prop_L,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<BidirCameraParams> cam,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed,
                       UInt,
                       UInt) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          const pssmlt::Walk path{pss, chains, walks, prop_L, lane, count, sigma};
          path.start(large_prob, chain_seeds, cam, mode, boot_off, batch_seed,
                     [&](const auto &ray) noexcept {
                       const UInt slot = counters.atomic(0u).fetch_add(1u);
                       active_out.write(slot, lane);
                       trace_rays.write(slot, ray);
                     });
        };
      };
      k.function()->set_name("pssmlt_wf_start");
      _start_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, max_depth, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<PssmltChainStateGpu> chains,
                       BufferVar<PssmltWalkStateGpu> walks,
                       BufferFloat prop_L,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferVar<WfShadowItemGpu> shadow_items,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       UInt count,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams>,
                       UInt depth,
                       UInt is_replay_u,
                       UInt write_pss_u,
                       UInt) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), count);
        $if(tid < active_n) {
          const UInt lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          const pssmlt::Walk path{pss, chains, walks, prop_L, lane, count, sigma};
          path.shade(scene, proj, light_meta, params, depth, max_depth, is_replay_u, write_pss_u, hit,
                     [&](const auto &ray) noexcept {
                       const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
                       active_out.write(slot, lane);
                       out_rays.write(slot, ray);
                     },
                     [&](const auto &item) noexcept {
                       enqueue_shadow_task(shadow_items, counters, 2u, count, item);
                     });
        };
      };
      k.function()->set_name("pssmlt_wf_bounce");
      _bounce_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [block_sz](BufferFloat prop_L, BufferFloat boot_w, UInt off, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        $if(tid < cnt) {
          const UInt b = tid * 3u;
          const Float3 L = make_float3(prop_L.read(b + 0u), prop_L.read(b + 1u), prop_L.read(b + 2u));
          const Float w = max(0.0f, luminance(L));
          boot_w.write(off + tid, select(0.0f, w, !isnan(w) & !isinf(w)));
        };
      };
      k.function()->set_name("pssmlt_wf_collect_boot");
      _collect_boot_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [block_sz](BufferVar<PssmltChainStateGpu> chains, BufferFloat prop_L, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float3 L = sanitize_radiance(make_float3(
              prop_L.read(b + 0u), prop_L.read(b + 1u), prop_L.read(b + 2u)));
          ch.cur_L = L;
          ch.cur_I = max(0.0f, luminance(L));
          ch.cur_px = ch.prop_px;
          ch.cur_py = ch.prop_py;
          chains.write(c, ch);
        };
      };
      k.function()->set_name("pssmlt_wf_finish_init");
      _finish_init_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [sigma, block_sz](
                       BufferFloat splat_rgb,
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<PssmltChainStateGpu> chains,
                       BufferFloat prop_L_buf,
                       Var<BidirCameraParams> cam,
                       UInt cnt,
                       Float b_norm) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float3 prop_L = sanitize_radiance(make_float3(
              prop_L_buf.read(b + 0u), prop_L_buf.read(b + 1u), prop_L_buf.read(b + 2u)));
          const Float prop_I = max(0.0f, luminance(prop_L));
          const Float acc = select(
              select(0.0f, 1.0f, prop_I > 0.0f),
              min(1.0f, prop_I / max(ch.cur_I, 1.0e-30f)),
              ch.cur_I > 0.0f);

          $if(prop_I > 0.0f) {
            const Float wp = acc * b_norm / prop_I;
            atomic_splat_rgb(splat_rgb, ch.prop_px, ch.prop_py, cam.window_w, cam.window_h, prop_L * wp);
          };
          $if(ch.cur_I > 0.0f) {
            const Float wc = (1.0f - acc) * b_norm / ch.cur_I;
            atomic_splat_rgb(splat_rgb, ch.cur_px, ch.cur_py, cam.window_w, cam.window_h, ch.cur_L * wc);
          };

          PcgRngDsl rng{};
          rng.state = ch.rng_state;
          rng.inc = ((c + 1u) << 1u) | 1u;
          PssSamplerDsl sampler{pss, c, cnt, ch.current_iter, ch.last_large_iter,
                                ch.max_used_dim, ch.large_step != 0u, false, ch.replay_seed, &rng, sigma};
          $if(rng.next_float() < acc) {
            sampler.accept();
            ch.cur_L = prop_L;
            ch.cur_I = prop_I;
            ch.cur_px = ch.prop_px;
            ch.cur_py = ch.prop_py;
          }
          $else {
            sampler.reject();
          };
          ch.rng_state = rng.state;
          ch.current_iter = sampler.current_iter;
          ch.last_large_iter = sampler.last_large_step_iter;
          ch.max_used_dim = sampler.max_used_dim;
          chains.write(c, ch);
        };
      };
      k.function()->set_name("pssmlt_wf_mh_step");
      _mh_step_k = _scene->device.compile(k, opt);
    }
  }

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  pssmlt::Storage _buffers;
  BidirWavefrontTracer _tracer;

  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<luisa::uint>,
      Buffer<PssmltWalkStateGpu>, Buffer<float>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _start_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<PssmltWalkStateGpu>,
      Buffer<float>, Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t, std::uint32_t, RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _bounce_k;
  std::optional<Shader1D<Buffer<float>, Buffer<float>, std::uint32_t, std::uint32_t>> _collect_boot_k;
  std::optional<Shader1D<Buffer<PssmltChainStateGpu>, Buffer<float>, std::uint32_t>> _finish_init_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<PrimarySampleGpu>, Buffer<PssmltChainStateGpu>, Buffer<float>,
      BidirCameraParams, std::uint32_t, float>> _mh_step_k;
};

class PssmltIntegratorInstance final : public IntegratorInstance {
public:
  explicit PssmltIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "pssmlt"; }
  [[nodiscard]] const contract::IntegratorConfig &config() const noexcept override { return _config; }
  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return {.supports_direct_light_queue = false,
            .supports_caustics_queue = false,
            .supports_surface_sorting = false,
            .supports_volume_guiding = false,
            .uses_cycles_stage_partition = false};
  }
  void emit_sample(const PathKernelConfig &, PathSampleContext &,
                   PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {}
  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner>
  create_custom_runner(const PathKernelConfig &config,
                       const PathKernelExecutorConfig &executor_config) const override {
    return std::make_shared<PssmltRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class PssmltPlugin final : public IntegratorPlugin, public RenderMemoryProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(
      const contract::IntegratorConfig &, LuisaPathScheduler) const noexcept override {
    return false;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return pssmlt::Storage{}.plan(mlt::planned_batch(request), true);
  }

  [[nodiscard]] std::string_view name() const noexcept override { return "pssmlt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<PssmltIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_pssmlt_integrator_plugin() noexcept {
  return std::make_shared<PssmltPlugin>();
}

} // namespace psycles::luisa_backend::detail
