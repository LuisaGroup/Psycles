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

struct PssmltWalkStateGpu {
  luisa::float3 ray_o{};
  float prev_bsdf_pdf{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{kInvalidId};
  luisa::uint s1_cursor{};
  luisa::uint replay_seed{};
  luisa::uint spec_bounce{1u};
  luisa::uint pad0{};
};

struct PssmltChainStateGpu {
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
};

[[nodiscard]] std::uint32_t resolve_pssmlt_chains(std::uint32_t requested,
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

LUISA_STRUCT(psycles::luisa_backend::detail::PssmltWalkStateGpu,
             ray_o, prev_bsdf_pdf, ray_d, skip_inst, beta, skip_prim,
             s1_cursor, replay_seed, spec_bounce, pad0){};

LUISA_STRUCT(psycles::luisa_backend::detail::PssmltChainStateGpu,
             cur_L, cur_I, cur_px, cur_py, prop_px, prop_py,
             rng_state, current_iter, last_large_iter, max_used_dim,
             large_step, replay_seed){};

namespace psycles::luisa_backend::detail {
namespace {

class PssmltRunner final : public CustomIntegratorRunner {
public:
  PssmltRunner(const PathKernelConfig &config,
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
    const bool is_cpu = _scene->device.backend_name() == "fallback";
    const std::uint32_t n_boot = std::max(1u, _int_cfg.mlt_bootstrap_samples);
    const std::uint32_t boot_tile = std::min(n_boot, is_cpu ? 4096u : 65536u);
    const std::uint32_t num_chains = resolve_pssmlt_chains(
        _int_cfg.mlt_num_chains, is_cpu, pixel_count, dispatch.samples);
    const std::uint64_t target_mutations =
        static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(dispatch.samples);
    const std::uint32_t n_mut_per_chain = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1u, (target_mutations + num_chains - 1u) / num_chains));
    const std::uint64_t actual_mutations =
        static_cast<std::uint64_t>(num_chains) * static_cast<std::uint64_t>(n_mut_per_chain);
    const std::uint32_t max_lanes = std::max(boot_tile, num_chains);

    ensure_buffers(pixel_count, n_boot, num_chains, max_lanes);
    ensure_kernels(max_depth, is_cpu);

    const PixelWindow win{.x = 0u, .y = 0u, .width = dispatch.width, .height = dispatch.height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);
    const std::uint32_t batch_seed =
        host_pcg_hash32(dispatch.parameters.seed ^ (dispatch.sample_first * 0x9e3779b9u + 17u));

    auto run_pt_wave = [&](std::uint32_t lanes, std::uint32_t mode,
                           std::uint32_t boot_off, bool is_replay, bool write_pss) {
      for (std::uint32_t d = 0u; d <= max_depth; ++d) {
        const bool flip = (d & 1u) != 0u;
        auto &in_idx = flip ? _active_b : _active_a;
        auto &out_idx = flip ? _active_a : _active_b;
        const std::uint32_t in_off = flip ? 1u : 0u;
        const std::uint32_t out_off = flip ? 0u : 1u;

        _tracer.trace_closest(stream, _trace_rays, _trace_hits, _counters, in_off, lanes);
        _tracer.clear_u32(stream, _counters.view(out_off, 1u), 1u);
        _tracer.clear_u32(stream, _counters.view(2u, 1u), 1u);
        stream << (*_bounce_k)(_pss_buffer, _chain_states, _walk_states, _prop_L,
                               in_idx, _trace_hits, out_idx, _trace_rays,
                               _shadow_items, _counters, in_off, out_off, lanes,
                               dispatch.parameters, cam_params, d,
                               is_replay ? 1u : 0u, write_pss ? 1u : 0u,
                               mode == 0u ? boot_off : 0u)
                      .dispatch(lanes);
        _tracer.trace_shadow_single(stream, _shadow_items, _counters, 2u, lanes, _prop_L);
      }
    };

    // 1. Bootstrap pass
    for (std::uint32_t off = 0u; off < n_boot; off += boot_tile) {
      const std::uint32_t cnt = std::min(boot_tile, n_boot - off);
      _tracer.clear_u32(stream, _counters, 4u);
      stream << (*_start_k)(_pss_buffer, _chain_states, _chain_seeds, _walk_states, _prop_L,
                            _active_a, _trace_rays, _counters,
                            cam_params, cnt, 0u, off, batch_seed, 0u, 0u)
                    .dispatch(cnt);
      run_pt_wave(cnt, 0u, off, true, false);
      stream << (*_collect_boot_k)(_prop_L, _boot_weights, off, cnt).dispatch(cnt);
    }

    std::vector<float> host_weights(n_boot, 0.0f);
    stream << _boot_weights.view(0u, n_boot).copy_to(host_weights.data()) << synchronize();

    double sum_w = 0.0;
    for (float w : host_weights) {
      if (w > 0.0f && std::isfinite(w)) {
        sum_w += static_cast<double>(w);
      }
    }
    const float b = static_cast<float>(sum_w / static_cast<double>(n_boot));
    _splat.clear(stream);
    if (b <= 0.0f) {
      _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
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
    _tracer.clear_u32(stream, _counters, 4u);
    stream << _chain_seeds.view(0u, num_chains).copy_from(init_seeds.data())
           << (*_start_k)(_pss_buffer, _chain_states, _chain_seeds, _walk_states, _prop_L,
                          _active_a, _trace_rays, _counters,
                          cam_params, num_chains, 1u, 0u, batch_seed, 0u, 0u)
                  .dispatch(num_chains);
    run_pt_wave(num_chains, 1u, 0u, true, true);
    stream << (*_finish_init_k)(_chain_states, _prop_L, num_chains).dispatch(num_chains);

    // 3. Metropolis mutations
    for (std::uint32_t m = 0u; m < n_mut_per_chain; ++m) {
      _tracer.clear_u32(stream, _counters, 4u);
      stream << (*_start_k)(_pss_buffer, _chain_states, _chain_seeds, _walk_states, _prop_L,
                            _active_a, _trace_rays, _counters,
                            cam_params, num_chains, 2u, 0u, batch_seed, m, 0u)
                    .dispatch(num_chains);
      run_pt_wave(num_chains, 2u, 0u, false, true);
      stream << (*_mh_step_k)(_splat.buffer(), _pss_buffer, _chain_states, _prop_L,
                              cam_params, num_chains, b)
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
                      std::uint32_t num_chains,
                      std::uint32_t max_lanes) {
    _tracer.initialize(_scene, _enable_cache);
    if (!_splat.buffer() || _splat.pixel_count() < pixel_count) {
      _splat.initialize(_scene->device, pixel_count, _enable_cache);
    }
    if (!_counters) {
      _counters = _scene->device.create_buffer<luisa::uint>(4u);
    }
    if (!_boot_weights || _boot_weights.size() < n_boot) {
      _boot_weights = _scene->device.create_buffer<float>(n_boot);
    }
    if (!_pss_buffer || _pss_buffer.size() < static_cast<std::size_t>(num_chains) * kMaxPSSDims) {
      _pss_buffer = _scene->device.create_buffer<PrimarySampleGpu>(
          static_cast<std::size_t>(num_chains) * kMaxPSSDims);
    }
    if (!_chain_states || _chain_states.size() < num_chains) {
      _chain_states = _scene->device.create_buffer<PssmltChainStateGpu>(num_chains);
      _chain_seeds = _scene->device.create_buffer<luisa::uint>(num_chains);
    }
    if (!_walk_states || _walk_states.size() < max_lanes) {
      _walk_states = _scene->device.create_buffer<PssmltWalkStateGpu>(max_lanes);
      _prop_L = _scene->device.create_buffer<float>(static_cast<std::size_t>(max_lanes) * 3u);
      _active_a = _scene->device.create_buffer<luisa::uint>(max_lanes);
      _active_b = _scene->device.create_buffer<luisa::uint>(max_lanes);
      _trace_rays = _scene->device.create_buffer<WfTraceRayGpu>(max_lanes);
      _trace_hits = _scene->device.create_buffer<WfTraceHitGpu>(max_lanes);
      _shadow_items = _scene->device.create_buffer<WfShadowItemGpu>(max_lanes);
    }
  }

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
          prop_L.write(lane * 3u + 0u, 0.0f);
          prop_L.write(lane * 3u + 1u, 0.0f);
          prop_L.write(lane * 3u + 2u, 0.0f);

          Float ux = 0.0f;
          Float uy = 0.0f;
          UInt rseed = 0u;
          $if(mode == 0u) {
            rseed = dsl_mlt_boot_seed(batch_seed, boot_off + lane);
            MltReplayStreamAdapter s0{rseed, 0u, kPSSMLTStreams, 0u};
            ux = s0.next_float();
            uy = s0.next_float();
          }
          $elif(mode == 1u) {
            rseed = chain_seeds.read(lane);
            PcgRngDsl rng{dsl_mix_seed(batch_seed, lane + 0x517cc1b7u), lane + 1u};
            Var<PssmltChainStateGpu> ch{};
            ch.rng_state = rng.state;
            ch.replay_seed = rseed;
            ch.current_iter = 0u;
            ch.last_large_iter = 0u;
            ch.max_used_dim = 0u;
            PssSamplerDsl sampler{pss, lane, count, 0u, 0u, 0u, false, true, rseed, &rng, sigma};
            sampler.reset_samples();
            ch.current_iter = sampler.current_iter;
            ch.last_large_iter = sampler.last_large_step_iter;
            MltStreamAdapter s0{&sampler, 0u, kPSSMLTStreams, 0u};
            ux = s0.next_float();
            uy = s0.next_float();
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
            MltStreamAdapter s0{&sampler, 0u, kPSSMLTStreams, 0u};
            ux = s0.next_float();
            uy = s0.next_float();
            ch.rng_state = rng.state;
            ch.current_iter = sampler.current_iter;
            ch.last_large_iter = sampler.last_large_step_iter;
            ch.max_used_dim = sampler.max_used_dim;
            ch.large_step = select(0u, 1u, is_large);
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
          $if(cr.valid) {
            Var<PssmltWalkStateGpu> ws{};
            ws.ray_o = cr.origin;
            ws.ray_d = cr.dir;
            ws.beta = make_float3(1.0f);
            ws.prev_bsdf_pdf = 0.0f;
            ws.skip_inst = kInvalidId;
            ws.skip_prim = kInvalidId;
            ws.s1_cursor = 0u;
            ws.replay_seed = rseed;
            ws.spec_bounce = 1u;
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
          auto ws = walks.read(lane);
          const Float3 ray_o = ws.ray_o;
          const Float3 ray_d = ws.ray_d;
          const Float3 beta = ws.beta;
          const Bool spec_bounce = ws.spec_bounce != 0u;

          const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, ray_o, ray_d, tri_t);
          $if(al_hit.valid) {
            Float mis_w = 1.0f;
            $if(!spec_bounce) {
              const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
              const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
              mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
            };
            wf_atomic_add_rgb3(prop_L, lane, sanitize_radiance(beta * al_hit.Le * mis_w));
          }
          $elif(hit.hit == 0u) {
            if (light_meta.has_background) {
              const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, ray_d);
              Float mis_w = 1.0f;
              $if(!spec_bounce & (light_meta.has_env_in_dist != 0u)) {
                const Float l_pdf = std::max(light_meta.light_selection_pdf, 0.0f) * kInv4Pi;
                mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf, 1.0e-12f);
              };
              wf_atomic_add_rgb3(prop_L, lane, sanitize_radiance(beta * env_L * mis_w));
            }
          }
          $else {
            PcgRngDsl rng{};
            UInt cur_iter = 0u, last_large = 0u, max_dim = 0u;
            Bool is_large = false;
            const Bool is_replay = is_replay_u != 0u;
            const Bool write_pss = write_pss_u != 0u;
            $if(write_pss) {
              const auto ch = chains.read(lane);
              rng.state = ch.rng_state;
              rng.inc = ((lane + 1u) << 1u) | 1u;
              cur_iter = ch.current_iter;
              last_large = ch.last_large_iter;
              max_dim = ch.max_used_dim;
              is_large = ch.large_step != 0u;
            };
            PssSamplerDsl sampler{pss, lane, count, cur_iter, last_large, max_dim,
                                  is_large, is_replay, ws.replay_seed, &rng, sigma};
            auto next_rand = [&]() -> Float {
              Float u = 0.0f;
              $if(write_pss) {
                MltStreamAdapter s1{&sampler, 1u, kPSSMLTStreams, ws.s1_cursor};
                u = s1.next_float();
                ws.s1_cursor = s1.cursor;
              }
              $else {
                MltReplayStreamAdapter s1{ws.replay_seed, 1u, kPSSMLTStreams, ws.s1_cursor};
                u = s1.next_float();
                ws.s1_cursor = s1.cursor;
              };
              return u;
            };

            const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
            const Float3 hit_p = ray_o + ray_d * hit.t;
            const Float3 wi = -ray_d;
            Float3 next_o = make_float3(0.0f);
            Float3 next_d = make_float3(0.0f);
            Float3 next_beta = make_float3(0.0f);
            Float next_pdf = 0.0f;
            Bool next_spec = false;
            Bool keep_going = false;

            BidirSurfaceContext surf_ctx{scene, params, proj};
            bidir_with_ray_hit_svm(
                scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit.t,
                [&](cycles_svm::ShaderData &sd,
                    const cycles_svm::ClosurePool &pool,
                    const cycles_svm::TransformState &transforms,
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  const Float3 em = bidir_shader_emission_radiance(sd);
                  $if(!is_black(em)) {
                    Float mis_w = 1.0f;
                    $if(!spec_bounce & (light_meta.triangle_area_pdf > 0.0f)) {
                      const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                      const Float l_pdf_w = light_meta.triangle_area_pdf * (hit.t * hit.t) / cos_l;
                      mis_w = ws.prev_bsdf_pdf / max(ws.prev_bsdf_pdf + l_pdf_w, 1.0e-12f);
                    };
                    wf_atomic_add_rgb3(prop_L, lane, sanitize_radiance(beta * em * mis_w));
                  };

                  $if((depth < max_depth) & bidir_pool_has_connectable_bsdf(pool) & (light_meta.light_dist_count > 0u)) {
                    const Float u_l = next_rand();
                    const Float2 u_2d = make_float2(next_rand(), next_rand());
                    const auto li = bidir_light_sample_li(scene, light_meta, hit_p, u_l, u_2d);
                    $if(li.valid & (li.pdf_solid > 0.0f)) {
                      const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, li.wi, physical_radiance);
                      $if(!is_black(ev.f_cos)) {
                        const Float mis_w = select(
                            li.pdf_solid / max(li.pdf_solid + ev.pdf_w, 1.0e-12f),
                            1.0f, li.is_delta);
                        const Float3 contrib = sanitize_radiance(beta * ev.f_cos * li.Le * (mis_w / li.pdf_solid));
                        const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                        wf_enqueue_shadow_dir(
                            shadow_items, counters, 2u, count,
                            hit_p, dg.ng, hit.inst, hit.prim,
                            li.wi, li.dist, kInvalidId, prim1, li.is_infinite,
                            lane, Bool{false}, contrib);
                      };
                    };
                  };

                  $if(depth < max_depth) {
                    const Float3 u3 = make_float3(next_rand(), next_rand(), next_rand());
                    const auto bs = bidir_bsdf_sample(surf_ctx, sd, pool, u3, physical_radiance);
                    $if(bs.valid & (bs.pdf_w > 0.0f)) {
                      const Float3 cb = beta * bs.weight;
                      $if(is_finite3(cb) & !is_black(cb)) {
                        next_d = bs.wo;
                        next_o = offset_ray_origin_dir(hit_p, dg.ng, next_d);
                        next_beta = cb;
                        next_pdf = bs.pdf_w;
                        next_spec = bs.is_delta;
                        keep_going = true;
                      };
                    };
                  };
                });

            $if(keep_going) {
              Bool alive = true;
              $if(depth >= 3u) {
                const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
                $if(next_rand() > q) { alive = false; }
                $else { next_beta /= q; };
              };
              $if(alive) {
                ws.ray_o = next_o;
                ws.ray_d = next_d;
                ws.beta = next_beta;
                ws.prev_bsdf_pdf = next_pdf;
                ws.spec_bounce = select(0u, 1u, next_spec);
                ws.skip_inst = hit.inst;
                ws.skip_prim = hit.prim;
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

            $if(write_pss) {
              auto ch = chains.read(lane);
              ch.rng_state = rng.state;
              ch.max_used_dim = sampler.max_used_dim;
              chains.write(lane, ch);
            };
          };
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
  BidirSplatFilm _splat;
  BidirWavefrontTracer _tracer;

  Buffer<luisa::uint> _counters;
  Buffer<float> _boot_weights;
  Buffer<PrimarySampleGpu> _pss_buffer;
  Buffer<PssmltChainStateGpu> _chain_states;
  Buffer<luisa::uint> _chain_seeds;
  Buffer<PssmltWalkStateGpu> _walk_states;
  Buffer<float> _prop_L;
  Buffer<luisa::uint> _active_a;
  Buffer<luisa::uint> _active_b;
  Buffer<WfTraceRayGpu> _trace_rays;
  Buffer<WfTraceHitGpu> _trace_hits;
  Buffer<WfShadowItemGpu> _shadow_items;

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

class PssmltPlugin final : public IntegratorPlugin {
public:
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
