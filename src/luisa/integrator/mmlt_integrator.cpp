#include "../transport/bidir_wavefront_connect.h"
#include "mlt_sampler_dsl.h"

#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"

#include <psycles/luisa/integrator.h>

#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;
using luisa::compute::isinf;
using luisa::compute::isnan;

struct MmltWalkStateGpu {
  luisa::float3 ray_o{};
  float pdf_fwd{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{kInvalidId};
  luisa::uint cursor{};
  luisa::uint max_verts{};
  luisa::uint replay_seed{};
  luisa::uint prev_is_inf{};
};

struct MmltChainStateGpu {
  luisa::float3 cur_L{};
  float cur_I{};
  luisa::uint cur_px{};
  luisa::uint cur_py{};
  luisa::uint prop_px{};
  luisa::uint prop_py{};
  luisa::uint rng_state{};
  luisa::uint current_iter{};
  luisa::uint last_large_iter{};
  luisa::uint max_used_dim{};
  luisa::uint large_step{};
  luisa::uint replay_seed{};
  luisa::uint depth{};
  luisa::uint strat_s{};
  luisa::uint strat_t{};
  luisa::uint pad0{};
};

[[nodiscard]] std::uint32_t resolve_mmlt_chains(std::uint32_t requested,
                                                bool is_cpu,
                                                std::uint32_t pixel_count,
                                                std::uint32_t samples) noexcept {
  const std::uint64_t total_mut =
      static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(std::max(samples, 1u));
  if (requested > 0u) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(requested, std::max<std::uint64_t>(total_mut, 1u)));
  }
  const std::uint32_t cap = is_cpu ? 256u : 32768u;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(
      std::max(pixel_count, 1u),
      std::min<std::uint64_t>(cap, std::max<std::uint64_t>(total_mut, 1u))));
}

} // namespace
} // namespace psycles::luisa_backend::detail

LUISA_STRUCT(psycles::luisa_backend::detail::MmltWalkStateGpu,
             ray_o, pdf_fwd, ray_d, skip_inst, beta, skip_prim,
             cursor, max_verts, replay_seed, prev_is_inf){};

LUISA_STRUCT(psycles::luisa_backend::detail::MmltChainStateGpu,
             cur_L, cur_I, cur_px, cur_py, prop_px, prop_py,
             rng_state, current_iter, last_large_iter, max_used_dim,
             large_step, replay_seed, depth, strat_s, strat_t, pad0){};

namespace psycles::luisa_backend::detail {
namespace {

class MmltRunner final : public CustomIntegratorRunner {
public:
  MmltRunner(const PathKernelConfig &config,
             const PathKernelExecutorConfig &exec_cfg,
             contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {}

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool) override {
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_depth = std::clamp(dispatch.parameters.max_bounces, 1u, 10u);
    const std::uint32_t num_depths = max_depth + 1u;
    const std::uint32_t max_verts = std::min(max_depth + 2u, kMaxSubpathVerts);
    const bool is_cpu = _scene->device.backend_name() == "fallback";
    const std::uint32_t n_boot = std::max(1u, _int_cfg.mlt_bootstrap_samples);
    const std::uint32_t boot_tile = std::min(n_boot, is_cpu ? 4096u : 65536u);
    const std::uint32_t num_chains = resolve_mmlt_chains(
        _int_cfg.mlt_num_chains, is_cpu, pixel_count, dispatch.samples);
    const std::uint64_t target_mutations =
        static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(dispatch.samples);
    const std::uint32_t n_mut_per_chain = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1u, (target_mutations + num_chains - 1u) / num_chains));
    const std::uint64_t actual_mutations =
        static_cast<std::uint64_t>(num_chains) * static_cast<std::uint64_t>(n_mut_per_chain);
    const std::uint32_t max_lanes = std::max(boot_tile, num_chains);
    const std::uint32_t boot_shadow_cap = max_lanes * 2u;

    ensure_buffers(pixel_count, n_boot, num_depths, num_chains, max_lanes, max_verts, boot_shadow_cap);
    ensure_kernels(max_depth, num_depths, max_verts, is_cpu);

    const PixelWindow win{.x = 0u, .y = 0u, .width = dispatch.width, .height = dispatch.height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);
    const std::uint32_t batch_seed =
        host_pcg_hash32(dispatch.parameters.seed ^ (dispatch.sample_first * 0x85ebca6bu + 31u));

    auto run_subpath_walks = [&](std::uint32_t lanes, bool is_cam, bool is_replay, bool write_pss) {
      for (std::uint32_t bounce = 1u; bounce < max_verts; ++bounce) {
        const bool flip = (bounce & 1u) == 0u;
        auto &in_idx = flip ? _active_b : _active_a;
        auto &out_idx = flip ? _active_a : _active_b;
        const std::uint32_t in_off = flip ? 1u : 0u;
        const std::uint32_t out_off = flip ? 0u : 1u;
        _tracer.trace_closest(stream, _trace_rays, _trace_hits, _counters, in_off, lanes);
        _tracer.clear_u32(stream, _counters.view(out_off, 1u), 1u);
        if (is_cam) {
          stream << (*_walk_cam_k)(_pss_buffer, _chain_states, _cam_verts, _cam_counts, _walk_states,
                                   in_idx, _trace_hits, out_idx, _trace_rays, _counters,
                                   in_off, out_off, lanes, dispatch.parameters, cam_params,
                                   bounce, is_replay ? 1u : 0u, write_pss ? 1u : 0u)
                        .dispatch(lanes);
        } else {
          stream << (*_walk_light_k)(_pss_buffer, _chain_states, _light_verts, _light_counts, _walk_states,
                                     in_idx, _trace_hits, out_idx, _trace_rays, _counters,
                                     in_off, out_off, lanes, dispatch.parameters, cam_params,
                                     bounce, is_replay ? 1u : 0u, write_pss ? 1u : 0u)
                        .dispatch(lanes);
        }
      }
    };

    // 1. Bootstrap across all depths
    const std::size_t boot_w_count = static_cast<std::size_t>(n_boot) * num_depths;
    for (std::uint32_t off = 0u; off < n_boot; off += boot_tile) {
      const std::uint32_t cnt = std::min(boot_tile, n_boot - off);
      _tracer.clear_f32(stream, _boot_L, cnt * num_depths * 3u);

      _tracer.clear_u32(stream, _counters, 4u);
      stream << (*_init_cam_k)(_pss_buffer, _chain_states, _chain_seeds, _chain_depths,
                               _cam_verts, _cam_counts, _walk_states, _active_a, _trace_rays, _counters,
                               cam_params, cnt, 0u, off, batch_seed)
                    .dispatch(cnt);
      run_subpath_walks(cnt, true, true, false);

      _tracer.clear_u32(stream, _counters, 4u);
      stream << (*_init_light_k)(_pss_buffer, _chain_states, _chain_seeds, _chain_depths,
                                 _light_verts, _light_counts, _walk_states, _active_a, _trace_rays, _counters,
                                 cam_params, cnt, 0u, off, batch_seed)
                    .dispatch(cnt);
      run_subpath_walks(cnt, false, true, false);

      for (std::uint32_t d = 0u; d < num_depths; ++d) {
        _tracer.clear_u32(stream, _counters.view(2u, 1u), 1u);
        stream << (*_connect_boot_k)(_cam_verts, _cam_counts, _light_verts, _light_counts,
                                     _boot_L, _shadow_items, _counters, boot_shadow_cap,
                                     dispatch.parameters, cam_params, off, cnt, batch_seed, d)
                      .dispatch(cnt);
        _tracer.trace_shadow_single(stream, _shadow_items, _counters, 2u, boot_shadow_cap, _boot_L);
      }
      stream << (*_collect_boot_k)(_boot_L, _boot_weights, off, cnt).dispatch(cnt);
    }

    std::vector<float> host_weights(boot_w_count, 0.0f);
    stream << _boot_weights.view(0u, boot_w_count).copy_to(host_weights.data()) << synchronize();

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

    _splat.clear(stream);
    if (b_total <= 0.0) {
      _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, dispatch.samples, 0.0f, true);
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

    std::vector<luisa::uint> init_seeds(num_chains, 0u);
    std::vector<luisa::uint> init_depths(num_chains, last_nonzero_d);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const double u_d =
          (static_cast<double>(c) + static_cast<double>(host_hash_float(batch_seed ^ 0x13198a2eu, c))) /
          static_cast<double>(num_chains);
      std::uint32_t depth = last_nonzero_d;
      for (std::uint32_t d = 0u; d < num_depths; ++d) {
        if (b_d[d] > 0.0 && !seed_idx_by_depth[d].empty() && u_d <= depth_cdf[d]) {
          depth = d;
          break;
        }
      }
      const std::uint32_t pick = alias_by_depth[depth].sample_host(host_hash_float(batch_seed ^ 0x03707344u, c));
      init_depths[c] = depth;
      init_seeds[c] = host_mlt_boot_seed(batch_seed, seed_idx_by_depth[depth][pick]);
    }

    // 2. Initialize chains via replay
    _tracer.clear_f32(stream, _prop_L, num_chains * 3u);
    stream << _chain_seeds.view(0u, num_chains).copy_from(init_seeds.data())
           << _chain_depths.view(0u, num_chains).copy_from(init_depths.data());
    _tracer.clear_u32(stream, _counters, 4u);
    stream << (*_init_cam_k)(_pss_buffer, _chain_states, _chain_seeds, _chain_depths,
                             _cam_verts, _cam_counts, _walk_states, _active_a, _trace_rays, _counters,
                             cam_params, num_chains, 1u, 0u, batch_seed)
                  .dispatch(num_chains);
    run_subpath_walks(num_chains, true, true, true);
    _tracer.clear_u32(stream, _counters, 4u);
    stream << (*_init_light_k)(_pss_buffer, _chain_states, _chain_seeds, _chain_depths,
                               _light_verts, _light_counts, _walk_states, _active_a, _trace_rays, _counters,
                               cam_params, num_chains, 1u, 0u, batch_seed)
                  .dispatch(num_chains);
    run_subpath_walks(num_chains, false, true, true);
    _tracer.clear_u32(stream, _counters.view(2u, 1u), 1u);
    stream << (*_connect_chain_k)(_pss_buffer, _chain_states, _cam_verts, _cam_counts,
                                  _light_verts, _light_counts, _prop_L,
                                  _shadow_items, _counters, boot_shadow_cap,
                                  dispatch.parameters, cam_params, num_chains, 1u)
                  .dispatch(num_chains);
    _tracer.trace_shadow_single(stream, _shadow_items, _counters, 2u, boot_shadow_cap, _prop_L);
    stream << (*_finish_init_k)(_chain_states, _prop_L, num_chains).dispatch(num_chains);

    // 3. Metropolis mutations
    for (std::uint32_t m = 0u; m < n_mut_per_chain; ++m) {
      _tracer.clear_f32(stream, _prop_L, num_chains * 3u);
      _tracer.clear_u32(stream, _counters, 4u);
      stream << (*_init_cam_k)(_pss_buffer, _chain_states, _chain_seeds, _chain_depths,
                               _cam_verts, _cam_counts, _walk_states, _active_a, _trace_rays, _counters,
                               cam_params, num_chains, 2u, 0u, batch_seed)
                    .dispatch(num_chains);
      run_subpath_walks(num_chains, true, false, true);
      _tracer.clear_u32(stream, _counters, 4u);
      stream << (*_init_light_k)(_pss_buffer, _chain_states, _chain_seeds, _chain_depths,
                                 _light_verts, _light_counts, _walk_states, _active_a, _trace_rays, _counters,
                                 cam_params, num_chains, 2u, 0u, batch_seed)
                    .dispatch(num_chains);
      run_subpath_walks(num_chains, false, false, true);
      _tracer.clear_u32(stream, _counters.view(2u, 1u), 1u);
      stream << (*_connect_chain_k)(_pss_buffer, _chain_states, _cam_verts, _cam_counts,
                                    _light_verts, _light_counts, _prop_L,
                                    _shadow_items, _counters, boot_shadow_cap,
                                    dispatch.parameters, cam_params, num_chains, 0u)
                    .dispatch(num_chains);
      _tracer.trace_shadow_single(stream, _shadow_items, _counters, 2u, boot_shadow_cap, _prop_L);
      stream << (*_mh_step_k)(_splat.buffer(), _pss_buffer, _chain_states, _prop_L,
                              cam_params, num_chains, static_cast<float>(b_total))
                    .dispatch(num_chains);
      if ((m + 1u) % 64u == 0u) {
        stream << synchronize();
      }
    }

    const float splat_scale = static_cast<float>(
        (static_cast<double>(pixel_count) / static_cast<double>(actual_mutations)) *
        static_cast<double>(dispatch.samples));
    _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, dispatch.samples, splat_scale, true);
  }

private:
  void ensure_buffers(std::uint32_t pixel_count,
                      std::uint32_t n_boot,
                      std::uint32_t num_depths,
                      std::uint32_t num_chains,
                      std::uint32_t max_lanes,
                      std::uint32_t max_verts,
                      std::uint32_t shadow_cap) {
    _tracer.initialize(_scene, _enable_cache);
    if (!_splat.buffer() || _splat.pixel_count() < pixel_count) {
      _splat.initialize(_scene->device, pixel_count, _enable_cache);
    }
    if (!_counters) {
      _counters = _scene->device.create_buffer<luisa::uint>(4u);
    }
    const std::size_t boot_w_sz = static_cast<std::size_t>(n_boot) * num_depths;
    if (!_boot_weights || _boot_weights.size() < boot_w_sz) {
      _boot_weights = _scene->device.create_buffer<float>(boot_w_sz);
    }
    const std::size_t vert_sz = static_cast<std::size_t>(max_lanes) * max_verts;
    if (!_cam_verts || _cam_verts.size() < vert_sz) {
      _cam_verts = _scene->device.create_buffer<BidirVertexGpu>(vert_sz);
      _light_verts = _scene->device.create_buffer<BidirVertexGpu>(vert_sz);
    }
    if (!_pss_buffer || _pss_buffer.size() < static_cast<std::size_t>(num_chains) * kMaxPSSDims) {
      _pss_buffer = _scene->device.create_buffer<PrimarySampleGpu>(
          static_cast<std::size_t>(num_chains) * kMaxPSSDims);
    }
    if (!_chain_states || _chain_states.size() < num_chains) {
      _chain_states = _scene->device.create_buffer<MmltChainStateGpu>(num_chains);
      _chain_seeds = _scene->device.create_buffer<luisa::uint>(num_chains);
      _chain_depths = _scene->device.create_buffer<luisa::uint>(num_chains);
      _prop_L = _scene->device.create_buffer<float>(static_cast<std::size_t>(num_chains) * 3u);
    }
    const std::size_t boot_L_sz = static_cast<std::size_t>(max_lanes) * num_depths * 3u;
    if (!_boot_L || _boot_L.size() < boot_L_sz) {
      _boot_L = _scene->device.create_buffer<float>(boot_L_sz);
    }
    if (!_walk_states || _walk_states.size() < max_lanes) {
      _cam_counts = _scene->device.create_buffer<luisa::uint>(max_lanes);
      _light_counts = _scene->device.create_buffer<luisa::uint>(max_lanes);
      _walk_states = _scene->device.create_buffer<MmltWalkStateGpu>(max_lanes);
      _active_a = _scene->device.create_buffer<luisa::uint>(max_lanes);
      _active_b = _scene->device.create_buffer<luisa::uint>(max_lanes);
      _trace_rays = _scene->device.create_buffer<WfTraceRayGpu>(max_lanes);
      _trace_hits = _scene->device.create_buffer<WfTraceHitGpu>(max_lanes);
    }
    if (!_shadow_items || _shadow_items.size() < shadow_cap) {
      _shadow_items = _scene->device.create_buffer<WfShadowItemGpu>(shadow_cap);
    }
  }

  void ensure_kernels(std::uint32_t max_depth,
                      std::uint32_t num_depths,
                      std::uint32_t max_verts,
                      bool is_cpu) {
    if (_connect_chain_k && _compiled_max_verts == max_verts) {
      return;
    }
    _compiled_max_verts = max_verts;
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const float large_prob = std::clamp(_int_cfg.mlt_large_step_prob, 0.0f, 1.0f);
    const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    const ShaderOption opt{.enable_cache = _enable_cache};

    {
      Kernel1D k = [max_verts, large_prob, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferUInt chain_seeds,
                       BufferUInt chain_depths,
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<MmltWalkStateGpu> walks,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<BidirCameraParams> cam,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          cam_counts.write(lane, 0u);
          Float ux = 0.0f, uy = 0.0f, u_strat = 0.0f;
          UInt rseed = 0u, target_d = 0u, s = 0u, t = 0u, max_cam = max_verts, s1_cur = 0u;

          $if(mode == 0u) {
            rseed = dsl_mlt_boot_seed(batch_seed, boot_off + lane);
            MltReplayStreamAdapter s0{rseed, 0u, kMMLTStreams, 0u};
            ux = s0.next_float();
            uy = s0.next_float();
            (void)s0.next_float();
          }
          $elif(mode == 1u) {
            rseed = chain_seeds.read(lane);
            target_d = chain_depths.read(lane);
            PcgRngDsl rng{dsl_mix_seed(batch_seed, lane + 0x243f6a88u), lane + 3u};
            Var<MmltChainStateGpu> ch{};
            ch.rng_state = rng.state;
            ch.replay_seed = rseed;
            ch.depth = target_d;
            PssSamplerDsl sampler{pss, lane, count, 0u, 0u, 0u, false, true, rseed, &rng, sigma};
            sampler.reset_samples();
            ch.current_iter = sampler.current_iter;
            ch.last_large_iter = sampler.last_large_step_iter;
            MltStreamAdapter s0{&sampler, 0u, kMMLTStreams, 0u};
            ux = s0.next_float();
            uy = s0.next_float();
            u_strat = s0.next_float();
            const UInt ns = mlt_mmlt_num_strategies(target_d);
            s = min(cast<luisa::uint>(u_strat * cast<float>(ns)), ns - 1u);
            t = target_d + 2u - s;
            max_cam = t;
            ch.strat_s = s;
            ch.strat_t = t;
            ch.max_used_dim = sampler.max_used_dim;
            chains.write(lane, ch);
          }
          $else {
            auto ch = chains.read(lane);
            PcgRngDsl rng{};
            rng.state = ch.rng_state;
            rng.inc = ((lane + 1u) << 1u) | 1u;
            const Bool is_large = rng.next_float() < large_prob;
            PssSamplerDsl sampler{pss, lane, count, ch.current_iter, ch.last_large_iter,
                                  ch.max_used_dim, is_large, false, ch.replay_seed, &rng, sigma};
            sampler.start_iteration(is_large);
            MltStreamAdapter s0{&sampler, 0u, kMMLTStreams, 0u};
            ux = s0.next_float();
            uy = s0.next_float();
            u_strat = s0.next_float();
            target_d = ch.depth;
            const UInt ns = mlt_mmlt_num_strategies(target_d);
            s = min(cast<luisa::uint>(u_strat * cast<float>(ns)), ns - 1u);
            t = target_d + 2u - s;
            max_cam = t;
            ch.rng_state = rng.state;
            ch.current_iter = sampler.current_iter;
            ch.last_large_iter = sampler.last_large_step_iter;
            ch.max_used_dim = sampler.max_used_dim;
            ch.large_step = select(0u, 1u, is_large);
            ch.strat_s = s;
            ch.strat_t = t;
            rseed = ch.replay_seed;
            chains.write(lane, ch);
          };

          UInt px = 0u, py = 0u;
          Float2 sub_u = make_float2(0.0f);
          mlt_sample_pixel(cam, ux, uy, px, py, sub_u);
          $if(mode != 0u) {
            auto ch = chains.read(lane);
            ch.prop_px = px;
            ch.prop_py = py;
            chains.write(lane, ch);
          };

          const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u);
          $if(cr.valid & (max_cam > 0u)) {
            Var<BidirVertexGpu> v0{};
            v0.p = cr.origin;
            v0.ng = cam.cam_forward;
            v0.ns = cam.cam_forward;
            v0.beta = make_float3(1.0f);
            v0.pdf_fwd = 1.0f;
            v0.spec_eta = 1.0f;
            v0.inst_id = kInvalidId;
            v0.prim_id = kInvalidId;
            v0.light_dist_idx = kInvalidId;
            v0.packed_type_flags = pack_type_flags(kVertCamera, 0u);
            cam_verts.write(lane, v0);
            cam_counts.write(lane, 1u);

            $if(max_cam > 1u) {
              Var<MmltWalkStateGpu> ws{};
              ws.ray_o = cr.origin;
              ws.ray_d = cr.dir;
              ws.beta = make_float3(1.0f);
              ws.pdf_fwd = cr.pdf_we_dir;
              ws.skip_inst = kInvalidId;
              ws.skip_prim = kInvalidId;
              ws.cursor = s1_cur;
              ws.max_verts = max_cam;
              ws.replay_seed = rseed;
              walks.write(lane, ws);

              const UInt slot = counters.atomic(0u).fetch_add(1u);
              active_out.write(slot, lane);
              Var<WfTraceRayGpu> tr{};
              tr.origin = cr.origin;
              tr.dir = cr.dir;
              tr.t_max = kInfDist;
              tr.skip_inst = kInvalidId;
              tr.skip_prim = kInvalidId;
              trace_rays.write(slot, tr);
            };
          };
        };
      };
      k.function()->set_name("mmlt_wf_init_cam");
      _init_cam_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, light_meta, max_verts, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferUInt chain_seeds,
                       BufferUInt,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<MmltWalkStateGpu> walks,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<BidirCameraParams>,
                       UInt count,
                       UInt mode,
                       UInt boot_off,
                       UInt batch_seed) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < count) {
          light_counts.write(lane, 0u);
          $if(light_meta.light_dist_count > 0u) {
            UInt rseed = 0u, max_l = max_verts, cur = 0u;
            Float u_l = 0.0f;
            Float2 u_p = make_float2(0.0f), u_d = make_float2(0.0f);
            $if(mode == 0u) {
              rseed = dsl_mlt_boot_seed(batch_seed, boot_off + lane);
              MltReplayStreamAdapter s2{rseed, 2u, kMMLTStreams, 0u};
              u_l = s2.next_float();
              u_p = s2.next_float2();
              u_d = s2.next_float2();
              cur = s2.cursor;
            }
            $else {
              auto ch = chains.read(lane);
              max_l = ch.strat_s;
              rseed = select(ch.replay_seed, chain_seeds.read(lane), mode == 1u);
              $if(max_l > 0u) {
                PcgRngDsl rng{};
                rng.state = ch.rng_state;
                rng.inc = ((lane + 1u) << 1u) | 1u;
                PssSamplerDsl sampler{pss, lane, count, ch.current_iter, ch.last_large_iter,
                                      ch.max_used_dim, ch.large_step != 0u, mode == 1u, rseed, &rng, sigma};
                MltStreamAdapter s2{&sampler, 2u, kMMLTStreams, 0u};
                u_l = s2.next_float();
                u_p = s2.next_float2();
                u_d = s2.next_float2();
                cur = s2.cursor;
                ch.rng_state = rng.state;
                ch.max_used_dim = sampler.max_used_dim;
                chains.write(lane, ch);
              };
            };

            $if(max_l > 0u) {
              const auto le = bidir_light_sample_le(scene, light_meta, u_l, u_p, u_d);
              $if(le.valid & (le.pdf_pos > 0.0f) & (le.pdf_dir > 0.0f)) {
                const Float cos_l = select(max(0.0f, dot(le.ng, le.dir)),
                                           abs(dot(le.ng, le.dir)), le.two_sided);
                const Float cos_f = select(cos_l, 1.0f, le.is_infinite | le.is_delta);
                const Float3 beta0 = le.Le * (cos_f / (le.pdf_pos * le.pdf_dir));
                $if(is_finite3(beta0) & !is_black(beta0)) {
                  UInt flags0 = kFlagEmissive;
                  $if(le.is_delta) { flags0 |= kFlagDelta; };
                  $if(le.is_infinite) { flags0 |= kFlagInfiniteLight; };
                  $if(le.two_sided) { flags0 |= kFlagTwoSidedLight; };
                  Var<BidirVertexGpu> v0{};
                  v0.p = le.origin;
                  v0.ng = le.ng;
                  v0.ns = le.ng;
                  v0.wo = le.dir;
                  v0.beta = beta0;
                  v0.pdf_fwd = select(le.pdf_pos, le.pdf_dir, le.is_infinite);
                  v0.spec_eta = 1.0f;
                  v0.inst_id = kInvalidId;
                  v0.prim_id = le.light_prim;
                  v0.light_dist_idx = le.shader_id;
                  v0.packed_type_flags = pack_type_flags(kVertLight, flags0);
                  light_verts.write(lane, v0);
                  light_counts.write(lane, 1u);

                  $if(max_l > 1u) {
                    const Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                                                le.origin, le.is_infinite);
                    Var<MmltWalkStateGpu> ws{};
                    ws.ray_o = ray_o;
                    ws.ray_d = le.dir;
                    ws.beta = beta0;
                    ws.pdf_fwd = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
                    ws.skip_inst = kInvalidId;
                    ws.skip_prim = kInvalidId;
                    ws.cursor = cur;
                    ws.max_verts = max_l;
                    ws.replay_seed = rseed;
                    ws.prev_is_inf = select(0u, 1u, le.is_infinite);
                    walks.write(lane, ws);

                    const UInt slot = counters.atomic(0u).fetch_add(1u);
                    active_out.write(slot, lane);
                    Var<WfTraceRayGpu> tr{};
                    tr.origin = ray_o;
                    tr.dir = le.dir;
                    tr.t_max = kInfDist;
                    tr.skip_inst = kInvalidId;
                    tr.skip_prim = kInvalidId;
                    trace_rays.write(slot, tr);
                  };
                };
              };
            };
          };
        };
      };
      k.function()->set_name("mmlt_wf_init_light");
      _init_light_k = _scene->device.compile(k, opt);
    }

    auto make_walk_kernel = [&](bool is_cam) {
      Kernel1D k = [scene, proj, light_meta, sigma, block_sz, is_cam](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferVar<BidirVertexGpu> verts,
                       BufferUInt counts,
                       BufferVar<MmltWalkStateGpu> walks,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       UInt num_lanes,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt cur_idx,
                       UInt is_replay_u,
                       UInt write_pss_u) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_lanes);
        $if(tid < active_n) {
          const UInt lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          auto ws = walks.read(lane);
          $if(cur_idx < ws.max_verts) {
            const Bool is_replay = is_replay_u != 0u;
            const Bool write_pss = write_pss_u != 0u;
            const std::uint32_t stream_id = is_cam ? 1u : 2u;
            PcgRngDsl rng{};
            UInt cur_iter = 0u, last_large = 0u, max_dim = 0u;
            Bool is_large = false;
            $if(write_pss) {
              const auto ch = chains.read(lane);
              rng.state = ch.rng_state;
              rng.inc = ((lane + 1u) << 1u) | 1u;
              cur_iter = ch.current_iter;
              last_large = ch.last_large_iter;
              max_dim = ch.max_used_dim;
              is_large = ch.large_step != 0u;
            };
            PssSamplerDsl sampler{pss, lane, num_lanes, cur_iter, last_large, max_dim,
                                  is_large, is_replay, ws.replay_seed, &rng, sigma};
            auto next_rand = [&]() -> Float {
              Float u = 0.0f;
              $if(write_pss) {
                MltStreamAdapter sa{&sampler, stream_id, kMMLTStreams, ws.cursor};
                u = sa.next_float();
                ws.cursor = sa.cursor;
              }
              $else {
                MltReplayStreamAdapter sr{ws.replay_seed, stream_id, kMMLTStreams, ws.cursor};
                u = sr.next_float();
                ws.cursor = sr.cursor;
              };
              return u;
            };

            const Float3 ray_o = ws.ray_o;
            const Float3 ray_d = ws.ray_d;
            Var<BidirVertexGpu> prev = verts.read((cur_idx - 1u) * num_lanes + lane);
            const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
            Bool handled = false;
            if (is_cam) {
              const auto al_hit = bidir_intersect_analytic_area_light(scene, light_meta, ray_o, ray_d, tri_t);
              $if(al_hit.valid) {
                Var<BidirVertexGpu> vl{};
                vl.p = al_hit.hit_p;
                vl.ng = al_hit.ng;
                vl.ns = al_hit.ng;
                vl.wo = -ray_d;
                vl.beta = ws.beta;
                const Float3 d_prev = vl.p - prev.p;
                const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                const Float cos_here = abs(dot(al_hit.ng, -ray_d));
                vl.pdf_fwd = select(
                    select(0.0f, ws.pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                    select(ws.pdf_fwd * cos_here / d2, ws.pdf_fwd, cam.is_ortho != 0u),
                    cur_idx == 1u);
                vl.spec_eta = 1.0f;
                vl.inst_id = kInvalidId;
                vl.prim_id = kAnalyticLightTag | al_hit.light_idx;
                vl.light_dist_idx = al_hit.shader_id;
                vl.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
                verts.write(cur_idx * num_lanes + lane, vl);
                counts.write(lane, cur_idx + 1u);
                handled = true;
              };
            }

            $if(!handled) {
              $if(hit.hit == 0u) {
                if (is_cam && light_meta.has_background) {
                  Var<BidirVertexGpu> venv{};
                  venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
                  venv.ng = -ray_d;
                  venv.ns = -ray_d;
                  venv.wo = -ray_d;
                  venv.beta = ws.beta;
                  venv.pdf_fwd = ws.pdf_fwd;
                  venv.spec_eta = 1.0f;
                  venv.inst_id = kInvalidId;
                  venv.prim_id = kInvalidId;
                  venv.light_dist_idx = 0u;
                  venv.packed_type_flags = pack_type_flags(kVertLight, kFlagInfiniteLight | kFlagEmissive);
                  verts.write(cur_idx * num_lanes + lane, venv);
                  counts.write(lane, cur_idx + 1u);
                }
              }
              $else {
                const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
                const Float3 hit_p = ray_o + ray_d * hit.t;
                const Float3 wi_to_prev = -ray_d;
                Var<BidirVertexGpu> v{};
                v.p = hit_p;
                v.wo = wi_to_prev;
                v.beta = ws.beta;
                v.inst_id = hit.inst;
                v.prim_id = hit.prim;
                v.bary = hit.bary;
                v.light_dist_idx = kInvalidId;
                v.spec_eta = 1.0f;

                Float3 next_o = make_float3(0.0f);
                Float3 next_d = make_float3(0.0f);
                Float3 next_beta = make_float3(0.0f);
                Float next_pdf = 0.0f;
                Bool keep_going = false;

                BidirSurfaceContext surf_ctx{scene, params, proj};
                bidir_with_ray_hit_svm(
                    scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit.t,
                    [&](cycles_svm::ShaderData &sd,
                        const cycles_svm::ClosurePool &pool,
                        const cycles_svm::TransformState &transforms,
                        const cycles_svm::TriangleVertices &tri_v,
                        const cycles_svm::TriangleNormals &tri_n,
                        Bool backfacing) noexcept {
                      const auto dg = bidir_build_diff_geom(sd, transforms, tri_v, tri_n, backfacing);
                      v.ng = dg.ng;
                      v.ns = dg.ns;
                      UInt flags = 0u;
                      $if(backfacing) { flags |= kFlagBackfacing; };
                      $if(dg.smooth) { flags |= kFlagSmooth; };
                      Bool is_em = false;
                      if (is_cam) {
                        const Float3 em = bidir_shader_emission_radiance(sd);
                        is_em = !is_black(em);
                        $if(is_em) {
                          flags |= kFlagEmissive | kFlagTwoSidedLight;
                          v.light_dist_idx = sd.shader;
                        };
                      }
                      const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
                      $if(!connectable & !is_em) { flags |= kFlagDelta; };
                      v.packed_type_flags = pack_type_flags(kVertSurface, flags);

                      const Float3 d_prev = v.p - prev.p;
                      const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                      const Float cos_here = abs(dot(v.ng, wi_to_prev));
                      if (is_cam) {
                        v.pdf_fwd = select(
                            select(0.0f, ws.pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                            select(ws.pdf_fwd * cos_here / d2, ws.pdf_fwd, cam.is_ortho != 0u),
                            cur_idx == 1u);
                      } else {
                        v.pdf_fwd = select(
                            select(0.0f, ws.pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                            select(ws.pdf_fwd * cos_here / d2, ws.pdf_fwd * cos_here, ws.prev_is_inf != 0u),
                            cur_idx == 1u);
                      }

                      $if(cur_idx + 1u < ws.max_verts) {
                        const Float3 u3 = make_float3(next_rand(), next_rand(), next_rand());
                        const auto bs = bidir_bsdf_sample(
                            surf_ctx, sd, pool, u3,
                            is_cam ? physical_radiance : adjoint_importance);
                        $if(bs.valid & (bs.pdf_w > 0.0f)) {
                          const Float3 cb = ws.beta * bs.weight;
                          $if(is_finite3(cb) & !is_black(cb)) {
                            next_d = bs.wo;
                            next_o = offset_ray_origin_dir(v.p, v.ng, next_d);
                            next_beta = cb;
                            next_pdf = bs.pdf_w;
                            v.spec_eta = bs.eta;
                            $if(bs.is_delta) {
                              const UInt df = select(kFlagDelta, kFlagDelta | kFlagSpecTransmit, bs.is_transmit);
                              v.packed_type_flags = pack_type_flags(kVertSurface, flags | df);
                              next_pdf = 0.0f;
                            }
                            $else {
                              const Bool rev_ok = is_cam ? (cur_idx >= 2u) : (cur_idx >= 1u);
                              $if(rev_ok) {
                                const auto saved_wi = sd.wi;
                                sd.wi = next_d;
                                const auto rev_ev = bidir_bsdf_eval(
                                    surf_ctx, sd, pool, wi_to_prev,
                                    is_cam ? physical_radiance : adjoint_importance);
                                sd.wi = saved_wi;
                                prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                              };
                            };
                            keep_going = true;
                          };
                        };
                      };
                    });

                if (is_cam) {
                  $if(cur_idx >= 2u) {
                    verts.write((cur_idx - 1u) * num_lanes + lane, prev);
                  };
                } else {
                  verts.write((cur_idx - 1u) * num_lanes + lane, prev);
                }
                verts.write(cur_idx * num_lanes + lane, v);
                counts.write(lane, cur_idx + 1u);

                $if(keep_going) {
                  Bool alive = true;
                  $if(cur_idx >= 3u) {
                    const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(ws.beta), 1.0e-6f)));
                    $if(next_rand() > q) { alive = false; }
                    $else { next_beta /= q; };
                  };
                  $if(alive) {
                    ws.ray_o = next_o;
                    ws.ray_d = next_d;
                    ws.beta = next_beta;
                    ws.pdf_fwd = next_pdf;
                    ws.skip_inst = hit.inst;
                    ws.skip_prim = hit.prim;
                    ws.prev_is_inf = 0u;
                    walks.write(lane, ws);
                    const UInt slot = counters.atomic(out_cnt_off).fetch_add(1u);
                    active_out.write(slot, lane);
                    Var<WfTraceRayGpu> tr{};
                    tr.origin = next_o;
                    tr.dir = next_d;
                    tr.t_max = kInfDist;
                    tr.skip_inst = hit.inst;
                    tr.skip_prim = hit.prim;
                    out_rays.write(slot, tr);
                  };
                };
              };
            };

            $if(write_pss) {
              auto ch = chains.read(lane);
              ch.rng_state = rng.state;
              ch.max_used_dim = sampler.max_used_dim;
              chains.write(lane, ch);
            };
          };
        };
      };
      k.function()->set_name(is_cam ? "mmlt_wf_walk_cam" : "mmlt_wf_walk_light");
      return _scene->device.compile(k, opt);
    };
    _walk_cam_k = make_walk_kernel(true);
    _walk_light_k = make_walk_kernel(false);

    {
      Kernel1D k = [scene, proj, light_meta, num_depths, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferFloat boot_L,
                       BufferVar<WfShadowItemGpu> shadow_items,
                       BufferUInt counters,
                       UInt shadow_cap,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt boot_off,
                       UInt boot_cnt,
                       UInt batch_seed,
                       UInt d) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < boot_cnt) {
          const UInt rseed = dsl_mlt_boot_seed(batch_seed, boot_off + lane);
          MltReplayStreamAdapter s0{rseed, 0u, kMMLTStreams, 0u};
          (void)s0.next_float();
          (void)s0.next_float();
          const Float u_strat = s0.next_float();
          const UInt n_strat = mlt_mmlt_num_strategies(d);
          const UInt s = min(cast<luisa::uint>(u_strat * cast<float>(n_strat)), n_strat - 1u);
          const UInt t = d + 2u - s;
          $if((t <= cam_counts.read(lane)) & (s <= light_counts.read(lane))) {
            MltReplayStreamAdapter s3{rseed, 3u, kMMLTStreams, 0u};
            BidirSurfaceContext surf_ctx{scene, params, proj};
            UInt spx = 0u, spy = 0u;
            Bool is_sp = false;
            bidir_connect_wf_enqueue(
                scene, surf_ctx, light_meta, params, cam,
                light_verts, lane, cam_verts, lane, boot_cnt,
                s, t, Bool{false}, Bool{false}, lane * num_depths + d,
                boot_L, shadow_items, counters, 2u, shadow_cap,
                s3, spx, spy, is_sp);
          };
        };
      };
      k.function()->set_name("mmlt_wf_connect_boot");
      _connect_boot_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, sigma, block_sz](
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferFloat prop_L,
                       BufferVar<WfShadowItemGpu> shadow_items,
                       BufferUInt counters,
                       UInt shadow_cap,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt num_chains,
                       UInt is_replay_u) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < num_chains) {
          auto ch = chains.read(c);
          const UInt s = ch.strat_s;
          const UInt t = ch.strat_t;
          $if((t <= cam_counts.read(c)) & (s <= light_counts.read(c))) {
            PcgRngDsl rng{};
            rng.state = ch.rng_state;
            rng.inc = ((c + 1u) << 1u) | 1u;
            PssSamplerDsl sampler{pss, c, num_chains, ch.current_iter, ch.last_large_iter,
                                  ch.max_used_dim, ch.large_step != 0u, is_replay_u != 0u,
                                  ch.replay_seed, &rng, sigma};
            MltStreamAdapter s3{&sampler, 3u, kMMLTStreams, 0u};
            BidirSurfaceContext surf_ctx{scene, params, proj};
            UInt spx = 0u, spy = 0u;
            Bool is_sp = false;
            bidir_connect_wf_enqueue(
                scene, surf_ctx, light_meta, params, cam,
                light_verts, c, cam_verts, c, num_chains,
                s, t, Bool{false}, Bool{false}, c,
                prop_L, shadow_items, counters, 2u, shadow_cap,
                s3, spx, spy, is_sp);
            $if(is_sp) {
              ch.prop_px = spx;
              ch.prop_py = spy;
            };
            ch.rng_state = rng.state;
            ch.max_used_dim = sampler.max_used_dim;
            chains.write(c, ch);
          };
        };
      };
      k.function()->set_name("mmlt_wf_connect_chain");
      _connect_chain_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [num_depths, block_sz](BufferFloat boot_L, BufferFloat boot_w, UInt off, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        $if(tid < cnt) {
          UInt d = 0u;
          $while(d < num_depths) {
            const UInt idx = (tid * num_depths + d) * 3u;
            const Float3 L = make_float3(boot_L.read(idx + 0u), boot_L.read(idx + 1u), boot_L.read(idx + 2u));
            const Float n_strat = cast<float>(mlt_mmlt_num_strategies(d));
            const Float w = max(0.0f, luminance(L)) * n_strat;
            boot_w.write((off + tid) * num_depths + d, select(0.0f, w, !isnan(w) & !isinf(w)));
            d += 1u;
          };
        };
      };
      k.function()->set_name("mmlt_wf_collect_boot");
      _collect_boot_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [block_sz](BufferVar<MmltChainStateGpu> chains, BufferFloat prop_L, UInt cnt) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float3 L = sanitize_radiance(make_float3(
              prop_L.read(b + 0u), prop_L.read(b + 1u), prop_L.read(b + 2u)));
          const Float n_strat = cast<float>(mlt_mmlt_num_strategies(ch.depth));
          ch.cur_L = L * n_strat;
          ch.cur_I = max(0.0f, luminance(ch.cur_L));
          ch.cur_px = ch.prop_px;
          ch.cur_py = ch.prop_py;
          chains.write(c, ch);
        };
      };
      k.function()->set_name("mmlt_wf_finish_init");
      _finish_init_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [sigma, block_sz](
                       BufferFloat splat_rgb,
                       BufferVar<PrimarySampleGpu> pss,
                       BufferVar<MmltChainStateGpu> chains,
                       BufferFloat prop_L_buf,
                       Var<BidirCameraParams> cam,
                       UInt cnt,
                       Float b_total) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < cnt) {
          auto ch = chains.read(c);
          const UInt b = c * 3u;
          const Float n_strat = cast<float>(mlt_mmlt_num_strategies(ch.depth));
          const Float3 prop_L = sanitize_radiance(make_float3(
              prop_L_buf.read(b + 0u), prop_L_buf.read(b + 1u), prop_L_buf.read(b + 2u)) * n_strat);
          const Float prop_I = max(0.0f, luminance(prop_L));
          const Float acc = select(
              select(0.0f, 1.0f, prop_I > 0.0f),
              min(1.0f, prop_I / max(ch.cur_I, 1.0e-30f)),
              ch.cur_I > 0.0f);

          $if(prop_I > 0.0f) {
            const Float wp = acc * b_total / prop_I;
            atomic_splat_rgb(splat_rgb, ch.prop_px, ch.prop_py, cam.window_w, cam.window_h, prop_L * wp);
          };
          $if(ch.cur_I > 0.0f) {
            const Float wc = (1.0f - acc) * b_total / ch.cur_I;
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
      k.function()->set_name("mmlt_wf_mh_step");
      _mh_step_k = _scene->device.compile(k, opt);
    }
    (void)max_depth;
  }

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSplatFilm _splat;
  BidirWavefrontTracer _tracer;

  Buffer<luisa::uint> _counters;
  Buffer<float> _boot_weights;
  Buffer<float> _boot_L;
  Buffer<BidirVertexGpu> _cam_verts;
  Buffer<BidirVertexGpu> _light_verts;
  Buffer<luisa::uint> _cam_counts;
  Buffer<luisa::uint> _light_counts;
  Buffer<PrimarySampleGpu> _pss_buffer;
  Buffer<MmltChainStateGpu> _chain_states;
  Buffer<luisa::uint> _chain_seeds;
  Buffer<luisa::uint> _chain_depths;
  Buffer<MmltWalkStateGpu> _walk_states;
  Buffer<float> _prop_L;
  Buffer<luisa::uint> _active_a;
  Buffer<luisa::uint> _active_b;
  Buffer<WfTraceRayGpu> _trace_rays;
  Buffer<WfTraceHitGpu> _trace_hits;
  Buffer<WfShadowItemGpu> _shadow_items;

  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_cam_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_light_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t>> _walk_cam_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<MmltWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t, std::uint32_t>> _walk_light_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _connect_boot_k;
  std::optional<Shader1D<
      Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<float>, Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams, std::uint32_t, std::uint32_t>> _connect_chain_k;
  std::optional<Shader1D<Buffer<float>, Buffer<float>, std::uint32_t, std::uint32_t>> _collect_boot_k;
  std::optional<Shader1D<Buffer<MmltChainStateGpu>, Buffer<float>, std::uint32_t>> _finish_init_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<PrimarySampleGpu>, Buffer<MmltChainStateGpu>, Buffer<float>,
      BidirCameraParams, std::uint32_t, float>> _mh_step_k;
  std::uint32_t _compiled_max_verts{0u};
};

class MmltIntegratorInstance final : public IntegratorInstance {
public:
  explicit MmltIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "mmlt"; }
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
    return std::make_shared<MmltRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class MmltPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "mmlt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<MmltIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_mmlt_integrator_plugin() noexcept {
  return std::make_shared<MmltPlugin>();
}

} // namespace psycles::luisa_backend::detail
