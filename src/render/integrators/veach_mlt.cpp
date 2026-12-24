#include "veach_mlt_bootstrap.h"
#include "veach_mlt_mutations.h"
#include "mlt_sampler_dsl.h"

#include "../../luisa/path_kernel_builder.h"
#include "../../luisa/path_kernel_executor.h"
#include "../../luisa/detail/host_profiler_hook.h"

#include <psycles/compiler/cycles_svm_closure_usage.h>
#include <psycles/luisa/cycles_closure.h>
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

inline constexpr std::uint32_t kVeachIndirectMinLen = 4u;

inline void kahan_add_dsl(Float2 &acc, Float val) noexcept {
  const Float y = val - acc.y;
  const Float t = acc.x + y;
  acc.y = (t - acc.x) - y;
  acc.x = t;
}

[[nodiscard]] std::uint32_t resolve_veach_chains(std::uint32_t requested,
                                                 bool is_cpu,
                                                 std::uint32_t pixel_count,
                                                 std::uint32_t samples) noexcept {
  const std::uint64_t total_mut =
      static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(std::max(samples, 1u));
  if (requested > 0u) {
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(requested, std::max<std::uint64_t>(total_mut, 1u)));
  }
  const std::uint32_t cap = is_cpu ? (total_mut >= 262144ull ? 4096u : 2048u) : 32768u;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(
      std::max(pixel_count, 1u),
      std::min<std::uint64_t>(cap, std::max<std::uint64_t>(total_mut, 1u))));
}

[[nodiscard]] std::uint32_t resolve_veach_bootstrap(std::uint32_t requested) noexcept {
  // Default IntegratorConfig::mlt_bootstrap_samples is 65536; bump default to 131072
  // for lower normalization variance while honoring any explicit custom override.
  if (requested == 65536u) {
    return 131072u;
  }
  return std::max(1u, requested);
}

class VeachMltRunner final : public CustomIntegratorRunner {
public:
  VeachMltRunner(const PathKernelConfig &config,
                 const PathKernelExecutorConfig &exec_cfg,
                 contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {}

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.veach_mlt.render");
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_depth = std::clamp(dispatch.parameters.max_bounces, 1u, kVeachMaxVerts - 2u);
    const std::uint32_t max_verts = std::min(max_depth + 2u, kVeachMaxVerts);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const bool is_cpu = _scene->device.backend_name() == "fallback";

    if (is_first_batch) {
      _norm_sum = 0.0;
      _norm_count = 0u;
    }

    if (!_splat.buffer() || _splat.pixel_count() < pixel_count) {
      _splat.initialize(_scene->device, pixel_count, _enable_cache);
    }

    const PixelWindow win{.x = 0u, .y = 0u, .width = dispatch.width, .height = dispatch.height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);

    // ------------------------------------------------------------------
    // 1. Direct lighting pass (len == 2 directly visible + len == 3 NEE/BSDF MIS)
    // ------------------------------------------------------------------
    ensure_direct_kernel(is_cpu);
    stream << (*_direct_kernel)(dispatch.combined, dispatch.parameters, cam_params,
                                pixel_count, dispatch.sample_first, total_samples, max_depth)
                  .dispatch(pixel_count);

    // If max_verts < 4 (max_bounces <= 1), there is no indirect transport (len >= 4).
    if (max_verts < kVeachIndirectMinLen) {
      _splat.clear(stream);
      _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, total_samples, 0.0f, true);
      return;
    }

    // ------------------------------------------------------------------
    // 2. Indirect Veach MLT pass (strictly len >= 4)
    // ------------------------------------------------------------------
    const std::uint32_t n_boot = resolve_veach_bootstrap(_int_cfg.mlt_bootstrap_samples);
    const std::uint32_t num_chains = resolve_veach_chains(
        _int_cfg.mlt_num_chains, is_cpu, pixel_count, total_samples);
    const std::uint64_t target_mutations =
        static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(total_samples);
    const std::uint32_t n_mut_per_chain = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1u, (target_mutations + num_chains - 1u) / num_chains));
    const std::uint64_t actual_mutations =
        static_cast<std::uint64_t>(num_chains) * static_cast<std::uint64_t>(n_mut_per_chain);

    ensure_mlt_buffers(n_boot, num_chains, max_verts, is_cpu);
    ensure_mlt_kernels(max_depth, max_verts, is_cpu);

    const std::uint32_t batch_seed =
        host_pcg_hash32(dispatch.parameters.seed ^ (dispatch.sample_first * 0xbf58476du + 53u));

    // 2a. Bootstrap pass (fast stack-local fused-2-SVM BDPT restricted to len >= 4)
    std::vector<float> host_weights(n_boot, 0.0f);
    stream << (*_boot_kernel)(_boot_weights, _boot_headers, _boot_verts,
                              dispatch.parameters, cam_params, n_boot, batch_seed)
                  .dispatch(n_boot)
           << _boot_weights.view(0u, n_boot).copy_to(host_weights.data())
           << synchronize();

    double boot_sum = 0.0;
    for (float w : host_weights) {
      if (w > 0.0f && std::isfinite(w)) {
        boot_sum += static_cast<double>(w);
      }
    }
    _norm_sum += boot_sum;
    _norm_count += static_cast<std::uint64_t>(n_boot);

    _splat.clear(stream);
    if (boot_sum <= 0.0) {
      _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                             pixel_count, total_samples, 0.0f, true);
      return;
    }

    // 2b. Stratified systematic resampling from HostAliasTable
    HostAliasTable alias;
    alias.build(host_weights);
    std::vector<luisa::uint> boot_picks(num_chains, 0u);
    const double inv_chains = 1.0 / static_cast<double>(num_chains);
    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const double u_strat = (static_cast<double>(c) +
                              static_cast<double>(host_hash_float(batch_seed ^ 0xa4093822u, c))) *
                             inv_chains;
      boot_picks[c] = alias.sample_host(static_cast<float>(std::clamp(u_strat, 0.0, 0.99999994)));
    }

    stream << _chain_boot_idx.view(0u, num_chains).copy_from(boot_picks.data())
           << (*_init_kernel)(_cur_headers, _chain_verts, _chain_rng_state,
                              _chain_norm_sum, _chain_norm_cnt,
                              _boot_headers, _boot_verts, _chain_boot_idx,
                              num_chains, batch_seed)
                  .dispatch(num_chains);

    // 2c. Run Metropolis mutations (single-dispatch CPU megakernel vs GPU split-queue wavefront)
    if (is_cpu) {
      stream << (*_cpu_mega_kernel)(_splat.buffer(), _cur_headers, _chain_verts, _work_verts,
                                    _bidir_cam, _bidir_light, _chain_rng_state,
                                    _chain_norm_sum, _chain_norm_cnt,
                                    dispatch.parameters, cam_params,
                                    num_chains, n_mut_per_chain)
                    .dispatch(num_chains);
    } else {
      for (std::uint32_t m = 0u; m < n_mut_per_chain; ++m) {
        stream << (*_clear_counts_k)(_mut_counts).dispatch(5u)
               << (*_pick_kernel)(_cur_headers, _prop_headers, _prop_acc,
                                  _chain_verts, _chain_rng_state, _chain_mut_info,
                                  _mut_queues, _mut_counts, num_chains)
                      .dispatch(num_chains)
               << (*_step_bidir_kernel)(_cur_headers, _prop_headers, _prop_acc,
                                        _chain_verts, _bidir_cam, _bidir_light,
                                        _chain_rng_state, _chain_mut_info,
                                        _mut_queues, _mut_counts,
                                        _chain_norm_sum, _chain_norm_cnt,
                                        dispatch.parameters, cam_params, num_chains)
                      .dispatch(num_chains)
               << (*_step_lens_kernel)(_cur_headers, _prop_headers, _prop_acc,
                                       _chain_verts, _chain_rng_state, _chain_mut_info,
                                       _mut_queues, _mut_counts,
                                       dispatch.parameters, cam_params, num_chains)
                      .dispatch(num_chains)
               << (*_step_caustic_kernel)(_cur_headers, _prop_headers, _prop_acc,
                                          _chain_verts, _chain_rng_state, _chain_mut_info,
                                          _mut_queues, _mut_counts,
                                          dispatch.parameters, cam_params, num_chains)
                      .dispatch(num_chains)
               << (*_step_multichain_kernel)(_cur_headers, _prop_headers, _prop_acc,
                                             _chain_verts, _chain_rng_state, _chain_mut_info,
                                             _mut_queues, _mut_counts,
                                             dispatch.parameters, cam_params, num_chains)
                      .dispatch(num_chains)
               << (*_step_manifold_kernel)(_cur_headers, _prop_headers, _prop_acc,
                                           _chain_verts, _work_verts,
                                           _chain_rng_state, _chain_mut_info,
                                           _mut_queues, _mut_counts,
                                           dispatch.parameters, cam_params, num_chains)
                      .dispatch(num_chains)
               << (*_accept_kernel)(_splat.buffer(), _cur_headers, _prop_headers, _prop_acc,
                                    _chain_verts, _chain_rng_state,
                                    cam_params, num_chains)
                      .dispatch(num_chains);
        if ((m + 1u) % 64u == 0u) {
          stream << synchronize();
        }
      }
    }

    // 2d. Reduce per-chain full-path mutation normalization estimates into global fp64 accumulator
    std::vector<luisa::float2> host_norm_sum(num_chains, luisa::make_float2(0.0f));
    std::vector<luisa::uint> host_norm_cnt(num_chains, 0u);
    stream << _chain_norm_sum.view(0u, num_chains).copy_to(host_norm_sum.data())
           << _chain_norm_cnt.view(0u, num_chains).copy_to(host_norm_cnt.data())
           << synchronize();

    for (std::uint32_t c = 0u; c < num_chains; ++c) {
      const double chain_s =
          static_cast<double>(host_norm_sum[c].x) - static_cast<double>(host_norm_sum[c].y);
      if (std::isfinite(chain_s) && chain_s >= 0.0) {
        _norm_sum += chain_s;
      }
      _norm_count += static_cast<std::uint64_t>(host_norm_cnt[c]);
    }

    const double b_final =
        (_norm_count > 0u) ? (_norm_sum / static_cast<double>(_norm_count)) : 0.0;
    const float splat_scale = static_cast<float>(
        b_final *
        (static_cast<double>(pixel_count) / static_cast<double>(actual_mutations)) *
        static_cast<double>(total_samples));
    _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, total_samples, splat_scale, true);
  }

private:
  void ensure_direct_kernel(bool is_cpu) {
    if (_direct_kernel) {
      return;
    }
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const bool may_have_emissive_mesh =
        light_meta.emissive_tri_count > 0u || scene->emissive_triangle_count > 0u;
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;

    Kernel1D dk = [scene, proj, light_meta, may_have_emissive_mesh, block_sz](
                      BufferFloat4 combined,
                      Var<RenderKernelParameters> params,
                      Var<BidirCameraParams> cam,
                      UInt pixel_count,
                      UInt sample_first,
                      UInt total_samples,
                      UInt max_depth) noexcept {
      set_block_size(block_sz);
      const UInt pix = dispatch_x();
      $if(pix < pixel_count) {
        const UInt px = pix % cam.window_w;
        const UInt py = pix / cam.window_w;
        BidirSurfaceContext surf_ctx{scene, params, proj};
        Float3 acc = make_float3(0.0f);
        UInt s_i = 0u;
        $while(s_i < total_samples) {
          const UInt sample_id = sample_first + s_i;
          PcgRngDsl rng{dsl_mix_seed(params.seed ^ (pix * 0x9e3779b9u + 31u), sample_id + 1u), pix + 3u};
          acc += veach_trace_direct_sample(
              scene, surf_ctx, light_meta, params, cam, px, py,
              max_depth, may_have_emissive_mesh, rng);
          s_i += 1u;
        };
        Float4 prev = combined.read(pix);
        prev.x += acc.x;
        prev.y += acc.y;
        prev.z += acc.z;
        combined.write(pix, prev);
      };
    };
    dk.function()->set_name("veach_mlt_direct");
    _direct_kernel = _scene->device.compile(dk, opt);
  }

  void ensure_mlt_buffers(std::uint32_t n_boot,
                          std::uint32_t num_chains,
                          std::uint32_t max_verts,
                          bool is_cpu) {
    if (!_boot_weights || _boot_weights.size() < n_boot) {
      _boot_weights = _scene->device.create_buffer<float>(n_boot);
      _boot_headers = _scene->device.create_buffer<VeachPathHeaderGpu>(n_boot);
      _boot_verts = _scene->device.create_buffer<VeachVertexGpu>(
          static_cast<std::size_t>(n_boot) * kVeachMaxVerts);
    }
    if (!_cur_headers || _cur_headers.size() < num_chains) {
      _cur_headers = _scene->device.create_buffer<VeachPathHeaderGpu>(num_chains);
      _chain_rng_state = _scene->device.create_buffer<luisa::uint>(num_chains);
      _chain_norm_sum = _scene->device.create_buffer<luisa::float2>(num_chains);
      _chain_norm_cnt = _scene->device.create_buffer<luisa::uint>(num_chains);
      // Unified vertex buffer: [0 .. num_chains) = cur, [num_chains .. 2*num_chains) = prop.
      _chain_verts = _scene->device.create_buffer<VeachVertexGpu>(
          static_cast<std::size_t>(num_chains) * 2u * kVeachMaxVerts);
      _work_verts = _scene->device.create_buffer<VeachVertexGpu>(
          static_cast<std::size_t>(num_chains) * (kMaxManifoldChain + 2u));
      _chain_boot_idx = _scene->device.create_buffer<luisa::uint>(num_chains);
      if (!is_cpu) {
        _prop_headers = _scene->device.create_buffer<VeachPathHeaderGpu>(num_chains);
        _prop_acc = _scene->device.create_buffer<float>(num_chains);
        _chain_mut_info = _scene->device.create_buffer<luisa::int4>(num_chains);
        _mut_queues = _scene->device.create_buffer<luisa::uint>(static_cast<std::size_t>(num_chains) * 5u);
        _mut_counts = _scene->device.create_buffer<luisa::uint>(5u);
      }
    }
    const std::size_t bidir_sz = static_cast<std::size_t>(num_chains) * max_verts;
    if (!_bidir_cam || _bidir_cam.size() < bidir_sz) {
      _bidir_cam = _scene->device.create_buffer<BidirVertexGpu>(bidir_sz);
      _bidir_light = _scene->device.create_buffer<BidirVertexGpu>(bidir_sz);
    }
  }

  void ensure_mlt_kernels(std::uint32_t max_depth, std::uint32_t max_verts, bool is_cpu) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const auto cfg = _int_cfg;
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;

    if (!_boot_kernel) {
      Kernel1D bk = [scene, proj, light_meta, max_depth, max_verts](
                        BufferFloat boot_w,
                        BufferVar<VeachPathHeaderGpu> boot_hdrs,
                        BufferVar<VeachVertexGpu> boot_verts,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt boot_count,
                        UInt batch_seed) noexcept {
        set_block_size(64u);
        const UInt i = dispatch_x();
        $if(i < boot_count) {
          BidirSurfaceContext surf_ctx{scene, params, proj};
          PcgRngDsl rng{dsl_mlt_boot_seed(batch_seed, i), i + 1u};
          Var<VeachPathHeaderGpu> hdr{};
          Float total_w = 0.0f;
          veach_sample_bdpt_path_local(
              scene, surf_ctx, light_meta, params, cam,
              UInt{kVeachIndirectMinLen}, max_depth, max_verts,
              boot_verts, i * kVeachMaxVerts, hdr, total_w, rng);
          boot_w.write(i, select(0.0f, total_w, !isnan(total_w) & !isinf(total_w)));
          boot_hdrs.write(i, hdr);
        };
      };
      bk.function()->set_name("veach_mlt_bootstrap_indirect");
      _boot_kernel = _scene->device.compile(bk, opt);
    }

    if (!_init_kernel) {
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
          PcgRngDsl rng{dsl_mix_seed(batch_seed, c + 0x7f4a7c15u), c + 1u};
          rng_state.write(c, rng.state);
          norm_sum.write(c, make_float2(0.0f));
          norm_cnt.write(c, 0u);
        };
      };
      ik.function()->set_name("veach_mlt_init_chains");
      _init_kernel = _scene->device.compile(ik, opt);
    }

    if (is_cpu) {
      if (!_cpu_mega_kernel) {
        Kernel1D mk = [scene, proj, light_meta, cfg, max_verts](
                          BufferFloat splat_rgb,
                          BufferVar<VeachPathHeaderGpu> cur_hdrs,
                          BufferVar<VeachVertexGpu> chain_verts,
                          BufferVar<VeachVertexGpu> work_verts,
                          BufferVar<BidirVertexGpu> bidir_cam,
                          BufferVar<BidirVertexGpu> bidir_light,
                          BufferUInt rng_state,
                          BufferFloat2 norm_sum_buf,
                          BufferUInt norm_cnt_buf,
                          Var<RenderKernelParameters> params,
                          Var<BidirCameraParams> cam,
                          UInt chains,
                          UInt n_mut) noexcept {
          // Minimum valid Luisa block size (32) so 2048-4096 chains fan out into 64-128 tasks across CPU cores.
          set_block_size(32u);
          const UInt c = dispatch_x();
          $if(c < chains) {
            Var<VeachPathHeaderGpu> cur_hdr = cur_hdrs.read(c);
            $if(cur_hdr.len >= kVeachIndirectMinLen) {
              BidirSurfaceContext surf_ctx{scene, params, proj};
              PcgRngDsl rng{};
              rng.state = rng_state.read(c);
              rng.inc = ((c + 1u) << 1u) | 1u;

              const UInt cur_base = c * kVeachMaxVerts;
              const UInt prop_base = (chains + c) * kVeachMaxVerts;
              const UInt wbase = c * (kMaxManifoldChain + 2u);
              const UInt bidir_base = c * max_verts;

              Float2 norm_acc = make_float2(0.0f);
              UInt norm_cnt = 0u;

              UInt m = 0u;
              $while(m < n_mut) {
                Var<VeachPathHeaderGpu> prop_hdr{};
                prop_hdr.len = 0u;
                prop_hdr.lum = 0.0f;
                prop_hdr.radiance = make_float3(0.0f);
                Float acc = 0.0f;

                const auto probs = veach_mutation_probs(chain_verts, cur_base, cur_hdr.len, cfg);
                const auto pa = veach_analyze_path(chain_verts, cur_base, cur_hdr.len);
                const Float u_mut = rng.next_float();

                $if(u_mut < probs.p0) {
                  Float norm_est = 0.0f;
                  acc = veach_mutate_bidir_full(
                      scene, surf_ctx, light_meta, params, cam, cfg,
                      UInt{kVeachIndirectMinLen}, max_verts,
                      bidir_cam, bidir_light, bidir_base,
                      chain_verts, cur_base, cur_hdr,
                      chain_verts, prop_base, prop_hdr,
                      norm_est, rng);
                  kahan_add_dsl(norm_acc, norm_est);
                  norm_cnt += 1u;
                }
                $elif((u_mut < probs.p0 + probs.p1) & (pa.lens_a >= 0)) {
                  acc = veach_mutate_lens(
                      scene, surf_ctx, light_meta, params, cam, cfg,
                      chain_verts, cur_base, cur_hdr,
                      chain_verts, prop_base, prop_hdr,
                      pa.lens_a, rng);
                }
                $elif((u_mut < probs.p0 + probs.p1 + probs.p2) & (pa.caustic_a >= 0)) {
                  acc = veach_mutate_caustic(
                      scene, surf_ctx, light_meta, params, cam, cfg,
                      chain_verts, cur_base, cur_hdr,
                      chain_verts, prop_base, prop_hdr,
                      pa.caustic_a, rng);
                }
                $elif((u_mut < probs.p0 + probs.p1 + probs.p2 + probs.p3) & (pa.mc_b >= 0)) {
                  acc = veach_mutate_multichain(
                      scene, surf_ctx, light_meta, params, cam, cfg,
                      chain_verts, cur_base, cur_hdr,
                      chain_verts, prop_base, prop_hdr,
                      pa.mc_b, rng);
                }
                $elif((pa.mf_c >= 0) & (pa.mf_b >= 2)) {
                  acc = veach_mutate_manifold(
                      scene, surf_ctx, light_meta, params, cam, cfg,
                      chain_verts, cur_base, cur_hdr,
                      chain_verts, prop_base, prop_hdr,
                      work_verts, wbase, pa.mf_c, pa.mf_b, rng);
                };

                acc = select(0.0f, clamp(acc, 0.0f, 1.0f), !isnan(acc) & !isinf(acc));
                // Unit-luminance splat; global fp64 b_final is applied once in splat_scale.
                $if((prop_hdr.lum > 0.0f) & (acc > 0.0f)) {
                  const UInt ppx = min(cast<luisa::uint>(max(prop_hdr.pixel.x, 0.0f)), cam.window_w - 1u);
                  const UInt ppy = min(cast<luisa::uint>(max(prop_hdr.pixel.y, 0.0f)), cam.window_h - 1u);
                  atomic_splat_rgb(splat_rgb, ppx, ppy, cam.window_w, cam.window_h,
                                   prop_hdr.radiance * (acc / prop_hdr.lum));
                };
                $if((cur_hdr.lum > 0.0f) & (acc < 1.0f)) {
                  const UInt cpx = min(cast<luisa::uint>(max(cur_hdr.pixel.x, 0.0f)), cam.window_w - 1u);
                  const UInt cpy = min(cast<luisa::uint>(max(cur_hdr.pixel.y, 0.0f)), cam.window_h - 1u);
                  atomic_splat_rgb(splat_rgb, cpx, cpy, cam.window_w, cam.window_h,
                                   cur_hdr.radiance * ((1.0f - acc) / cur_hdr.lum));
                };

                $if(rng.next_float() < acc) {
                  cur_hdr = prop_hdr;
                  veach_copy_path(chain_verts, cur_base, chain_verts, prop_base, prop_hdr.len);
                };

                m += 1u;
              };

              rng_state.write(c, rng.state);
              cur_hdrs.write(c, cur_hdr);
              norm_sum_buf.write(c, norm_acc);
              norm_cnt_buf.write(c, norm_cnt);
            };
          };
        };
        mk.function()->set_name("veach_mlt_cpu_megakernel");
        _cpu_mega_kernel = _scene->device.compile(mk, opt);
      }
      return;
    }

    // GPU split-queue kernels
    if (!_clear_counts_k) {
      Kernel1D ck = [](BufferUInt counts) noexcept {
        set_block_size(32u);
        const UInt i = dispatch_x();
        $if(i < 5u) {
          counts.write(i, 0u);
        };
      };
      ck.function()->set_name("veach_clear_mut_counts");
      _clear_counts_k = _scene->device.compile(ck, opt);
    }

    constexpr std::uint32_t block_sz = 128u;
    if (!_pick_kernel) {
      Kernel1D pk = [cfg](BufferVar<VeachPathHeaderGpu> cur_hdrs,
                          BufferVar<VeachPathHeaderGpu> prop_hdrs,
                          BufferFloat prop_acc,
                          BufferVar<VeachVertexGpu> chain_verts,
                          BufferUInt rng_state,
                          BufferVar<luisa::int4> mut_info,
                          BufferUInt mut_queues,
                          BufferUInt mut_counts,
                          UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < chains) {
          Var<VeachPathHeaderGpu> ph{};
          ph.len = 0u;
          ph.lum = 0.0f;
          ph.radiance = make_float3(0.0f);
          prop_hdrs.write(c, ph);
          prop_acc.write(c, 0.0f);

          Int kind = -1;
          Int arg0 = -1;
          Int arg1 = -1;
          const auto cur_hdr = cur_hdrs.read(c);
          $if(cur_hdr.len >= kVeachIndirectMinLen) {
            PcgRngDsl rng{};
            rng.state = rng_state.read(c);
            rng.inc = ((c + 1u) << 1u) | 1u;
            const UInt cur_base = c * kVeachMaxVerts;
            const auto probs = veach_mutation_probs(chain_verts, cur_base, cur_hdr.len, cfg);
            const auto pa = veach_analyze_path(chain_verts, cur_base, cur_hdr.len);
            const Float u_mut = rng.next_float();
            $if(u_mut < probs.p0) {
              kind = 0;
            }
            $elif((u_mut < probs.p0 + probs.p1) & (pa.lens_a >= 0)) {
              kind = 1;
              arg0 = pa.lens_a;
            }
            $elif((u_mut < probs.p0 + probs.p1 + probs.p2) & (pa.caustic_a >= 0)) {
              kind = 2;
              arg0 = pa.caustic_a;
            }
            $elif((u_mut < probs.p0 + probs.p1 + probs.p2 + probs.p3) & (pa.mc_b >= 0)) {
              kind = 3;
              arg0 = pa.mc_b;
            }
            $elif((pa.mf_c >= 0) & (pa.mf_b >= 2)) {
              kind = 4;
              arg0 = pa.mf_c;
              arg1 = pa.mf_b;
            };
            rng_state.write(c, rng.state);
          };
          mut_info.write(c, make_int4(kind, arg0, arg1, 0));
          $if(kind == 0) {
            const UInt slot = mut_counts.atomic(0u).fetch_add(1u);
            mut_queues.write(slot, c);
          }
          $elif(kind == 1) {
            const UInt slot = mut_counts.atomic(1u).fetch_add(1u);
            mut_queues.write(chains + slot, c);
          }
          $elif(kind == 2) {
            const UInt slot = mut_counts.atomic(2u).fetch_add(1u);
            mut_queues.write(chains * 2u + slot, c);
          }
          $elif(kind == 3) {
            const UInt slot = mut_counts.atomic(3u).fetch_add(1u);
            mut_queues.write(chains * 3u + slot, c);
          }
          $elif(kind == 4) {
            const UInt slot = mut_counts.atomic(4u).fetch_add(1u);
            mut_queues.write(chains * 4u + slot, c);
          };
        };
      };
      pk.function()->set_name("veach_step_pick");
      _pick_kernel = _scene->device.compile(pk, opt);
    }

    if (!_step_bidir_kernel) {
      Kernel1D sb = [scene, proj, light_meta, cfg, max_verts](
                        BufferVar<VeachPathHeaderGpu> cur_hdrs,
                        BufferVar<VeachPathHeaderGpu> prop_hdrs,
                        BufferFloat prop_acc,
                        BufferVar<VeachVertexGpu> chain_verts,
                        BufferVar<BidirVertexGpu> bidir_cam,
                        BufferVar<BidirVertexGpu> bidir_light,
                        BufferUInt rng_state,
                        BufferVar<luisa::int4> mut_info,
                        BufferUInt mut_queues,
                        BufferUInt mut_counts,
                        BufferFloat2 norm_sum_buf,
                        BufferUInt norm_cnt_buf,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(mut_counts.read(0u), chains);
        $if(tid < active_n) {
          const UInt c = mut_queues.read(tid);
          (void)mut_info;
          BidirSurfaceContext surf_ctx{scene, params, proj};
          PcgRngDsl rng{};
          rng.state = rng_state.read(c);
          rng.inc = ((c + 1u) << 1u) | 1u;
          const UInt cur_base = c * kVeachMaxVerts;
          const UInt prop_base = (chains + c) * kVeachMaxVerts;
          const auto cur_hdr = cur_hdrs.read(c);
          Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
          Float norm_est = 0.0f;
          const Float acc = veach_mutate_bidir_full(
              scene, surf_ctx, light_meta, params, cam, cfg,
              UInt{kVeachIndirectMinLen}, max_verts,
              bidir_cam, bidir_light, c * max_verts,
              chain_verts, cur_base, cur_hdr, chain_verts, prop_base, prop_hdr,
              norm_est, rng);
          Float2 na = norm_sum_buf.read(c);
          kahan_add_dsl(na, norm_est);
          norm_sum_buf.write(c, na);
          norm_cnt_buf.write(c, norm_cnt_buf.read(c) + 1u);
          prop_hdrs.write(c, prop_hdr);
          prop_acc.write(c, acc);
          rng_state.write(c, rng.state);
        };
      };
      sb.function()->set_name("veach_step_bidir");
      _step_bidir_kernel = _scene->device.compile(sb, opt);
    }

    if (!_step_lens_kernel) {
      Kernel1D sl = [scene, proj, light_meta, cfg](
                        BufferVar<VeachPathHeaderGpu> cur_hdrs,
                        BufferVar<VeachPathHeaderGpu> prop_hdrs,
                        BufferFloat prop_acc,
                        BufferVar<VeachVertexGpu> chain_verts,
                        BufferUInt rng_state,
                        BufferVar<luisa::int4> mut_info,
                        BufferUInt mut_queues,
                        BufferUInt mut_counts,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(mut_counts.read(1u), chains);
        $if(tid < active_n) {
          const UInt c = mut_queues.read(chains + tid);
          const auto info = mut_info.read(c);
          BidirSurfaceContext surf_ctx{scene, params, proj};
          PcgRngDsl rng{};
          rng.state = rng_state.read(c);
          rng.inc = ((c + 1u) << 1u) | 1u;
          const UInt cur_base = c * kVeachMaxVerts;
          const UInt prop_base = (chains + c) * kVeachMaxVerts;
          const auto cur_hdr = cur_hdrs.read(c);
          Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
          const Float acc = veach_mutate_lens(
              scene, surf_ctx, light_meta, params, cam, cfg,
              chain_verts, cur_base, cur_hdr, chain_verts, prop_base, prop_hdr,
              info.y, rng);
          prop_hdrs.write(c, prop_hdr);
          prop_acc.write(c, acc);
          rng_state.write(c, rng.state);
        };
      };
      sl.function()->set_name("veach_step_lens");
      _step_lens_kernel = _scene->device.compile(sl, opt);
    }

    if (!_step_caustic_kernel) {
      Kernel1D sc = [scene, proj, light_meta, cfg](
                        BufferVar<VeachPathHeaderGpu> cur_hdrs,
                        BufferVar<VeachPathHeaderGpu> prop_hdrs,
                        BufferFloat prop_acc,
                        BufferVar<VeachVertexGpu> chain_verts,
                        BufferUInt rng_state,
                        BufferVar<luisa::int4> mut_info,
                        BufferUInt mut_queues,
                        BufferUInt mut_counts,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(mut_counts.read(2u), chains);
        $if(tid < active_n) {
          const UInt c = mut_queues.read(chains * 2u + tid);
          const auto info = mut_info.read(c);
          BidirSurfaceContext surf_ctx{scene, params, proj};
          PcgRngDsl rng{};
          rng.state = rng_state.read(c);
          rng.inc = ((c + 1u) << 1u) | 1u;
          const UInt cur_base = c * kVeachMaxVerts;
          const UInt prop_base = (chains + c) * kVeachMaxVerts;
          const auto cur_hdr = cur_hdrs.read(c);
          Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
          const Float acc = veach_mutate_caustic(
              scene, surf_ctx, light_meta, params, cam, cfg,
              chain_verts, cur_base, cur_hdr, chain_verts, prop_base, prop_hdr,
              info.y, rng);
          prop_hdrs.write(c, prop_hdr);
          prop_acc.write(c, acc);
          rng_state.write(c, rng.state);
        };
      };
      sc.function()->set_name("veach_step_caustic");
      _step_caustic_kernel = _scene->device.compile(sc, opt);
    }

    if (!_step_multichain_kernel) {
      Kernel1D smc = [scene, proj, light_meta, cfg](
                         BufferVar<VeachPathHeaderGpu> cur_hdrs,
                         BufferVar<VeachPathHeaderGpu> prop_hdrs,
                         BufferFloat prop_acc,
                         BufferVar<VeachVertexGpu> chain_verts,
                         BufferUInt rng_state,
                         BufferVar<luisa::int4> mut_info,
                         BufferUInt mut_queues,
                         BufferUInt mut_counts,
                         Var<RenderKernelParameters> params,
                         Var<BidirCameraParams> cam,
                         UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(mut_counts.read(3u), chains);
        $if(tid < active_n) {
          const UInt c = mut_queues.read(chains * 3u + tid);
          const auto info = mut_info.read(c);
          BidirSurfaceContext surf_ctx{scene, params, proj};
          PcgRngDsl rng{};
          rng.state = rng_state.read(c);
          rng.inc = ((c + 1u) << 1u) | 1u;
          const UInt cur_base = c * kVeachMaxVerts;
          const UInt prop_base = (chains + c) * kVeachMaxVerts;
          const auto cur_hdr = cur_hdrs.read(c);
          Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
          const Float acc = veach_mutate_multichain(
              scene, surf_ctx, light_meta, params, cam, cfg,
              chain_verts, cur_base, cur_hdr, chain_verts, prop_base, prop_hdr,
              info.y, rng);
          prop_hdrs.write(c, prop_hdr);
          prop_acc.write(c, acc);
          rng_state.write(c, rng.state);
        };
      };
      smc.function()->set_name("veach_step_multichain");
      _step_multichain_kernel = _scene->device.compile(smc, opt);
    }

    if (!_step_manifold_kernel) {
      Kernel1D sm = [scene, proj, light_meta, cfg](
                        BufferVar<VeachPathHeaderGpu> cur_hdrs,
                        BufferVar<VeachPathHeaderGpu> prop_hdrs,
                        BufferFloat prop_acc,
                        BufferVar<VeachVertexGpu> chain_verts,
                        BufferVar<VeachVertexGpu> work_verts,
                        BufferUInt rng_state,
                        BufferVar<luisa::int4> mut_info,
                        BufferUInt mut_queues,
                        BufferUInt mut_counts,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(mut_counts.read(4u), chains);
        $if(tid < active_n) {
          const UInt c = mut_queues.read(chains * 4u + tid);
          const auto info = mut_info.read(c);
          BidirSurfaceContext surf_ctx{scene, params, proj};
          PcgRngDsl rng{};
          rng.state = rng_state.read(c);
          rng.inc = ((c + 1u) << 1u) | 1u;
          const UInt cur_base = c * kVeachMaxVerts;
          const UInt prop_base = (chains + c) * kVeachMaxVerts;
          const UInt wbase = c * (kMaxManifoldChain + 2u);
          const auto cur_hdr = cur_hdrs.read(c);
          Var<VeachPathHeaderGpu> prop_hdr = prop_hdrs.read(c);
          const Float acc = veach_mutate_manifold(
              scene, surf_ctx, light_meta, params, cam, cfg,
              chain_verts, cur_base, cur_hdr, chain_verts, prop_base, prop_hdr,
              work_verts, wbase, info.y, info.z, rng);
          prop_hdrs.write(c, prop_hdr);
          prop_acc.write(c, acc);
          rng_state.write(c, rng.state);
        };
      };
      sm.function()->set_name("veach_step_manifold");
      _step_manifold_kernel = _scene->device.compile(sm, opt);
    }

    if (!_accept_kernel) {
      Kernel1D ak = [](BufferFloat splat_rgb,
                       BufferVar<VeachPathHeaderGpu> cur_hdrs,
                       BufferVar<VeachPathHeaderGpu> prop_hdrs,
                       BufferFloat prop_acc,
                       BufferVar<VeachVertexGpu> chain_verts,
                       BufferUInt rng_state,
                       Var<BidirCameraParams> cam,
                       UInt chains) noexcept {
        set_block_size(block_sz);
        const UInt c = dispatch_x();
        $if(c < chains) {
          Var<VeachPathHeaderGpu> cur_hdr = cur_hdrs.read(c);
          $if(cur_hdr.len >= kVeachIndirectMinLen) {
            const auto prop_hdr = prop_hdrs.read(c);
            Float acc = prop_acc.read(c);
            acc = select(0.0f, clamp(acc, 0.0f, 1.0f), !isnan(acc) & !isinf(acc));

            // Unit-luminance splat; global fp64 b_final is applied once in splat_scale.
            $if((prop_hdr.lum > 0.0f) & (acc > 0.0f)) {
              const UInt ppx = min(cast<luisa::uint>(max(prop_hdr.pixel.x, 0.0f)), cam.window_w - 1u);
              const UInt ppy = min(cast<luisa::uint>(max(prop_hdr.pixel.y, 0.0f)), cam.window_h - 1u);
              atomic_splat_rgb(splat_rgb, ppx, ppy, cam.window_w, cam.window_h,
                               prop_hdr.radiance * (acc / prop_hdr.lum));
            };
            $if((cur_hdr.lum > 0.0f) & (acc < 1.0f)) {
              const UInt cpx = min(cast<luisa::uint>(max(cur_hdr.pixel.x, 0.0f)), cam.window_w - 1u);
              const UInt cpy = min(cast<luisa::uint>(max(cur_hdr.pixel.y, 0.0f)), cam.window_h - 1u);
              atomic_splat_rgb(splat_rgb, cpx, cpy, cam.window_w, cam.window_h,
                               cur_hdr.radiance * ((1.0f - acc) / cur_hdr.lum));
            };

            PcgRngDsl rng{};
            rng.state = rng_state.read(c);
            rng.inc = ((c + 1u) << 1u) | 1u;
            const Bool accepted = rng.next_float() < acc;
            $if(accepted) {
              cur_hdr = prop_hdr;
              veach_copy_path(chain_verts, c * kVeachMaxVerts,
                              chain_verts, (chains + c) * kVeachMaxVerts, prop_hdr.len);
            };
            rng_state.write(c, rng.state);
            cur_hdrs.write(c, cur_hdr);
          };
        };
      };
      ak.function()->set_name("veach_step_accept");
      _accept_kernel = _scene->device.compile(ak, opt);
    }
  }

  using DirectKernelT = Shader1D<
      Buffer<luisa::float4>, RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>;
  using BootKernelT = Shader1D<
      Buffer<float>, Buffer<VeachPathHeaderGpu>, Buffer<VeachVertexGpu>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t>;
  using InitKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachVertexGpu>, Buffer<luisa::uint>,
      Buffer<luisa::float2>, Buffer<luisa::uint>,
      Buffer<VeachPathHeaderGpu>, Buffer<VeachVertexGpu>,
      Buffer<luisa::uint>, std::uint32_t, std::uint32_t>;
  using CpuMegaKernelT = Shader1D<
      Buffer<float>, Buffer<VeachPathHeaderGpu>,
      Buffer<VeachVertexGpu>, Buffer<VeachVertexGpu>,
      Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      Buffer<luisa::uint>, Buffer<luisa::float2>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t>;
  using ClearCountsKernelT = Shader1D<Buffer<luisa::uint>>;
  using PickKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>, std::uint32_t>;
  using StepBidirKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>,
      Buffer<luisa::float2>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, std::uint32_t>;
  using StepPerturbKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, std::uint32_t>;
  using StepManifoldKernelT = Shader1D<
      Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<VeachVertexGpu>,
      Buffer<luisa::uint>, Buffer<luisa::int4>,
      Buffer<luisa::uint>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams, std::uint32_t>;
  using AcceptKernelT = Shader1D<
      Buffer<float>, Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<luisa::uint>,
      BidirCameraParams, std::uint32_t>;

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSplatFilm _splat;

  // Persistent global fp64 normalization factor accumulator (bootstrap + all full-path mutations)
  double _norm_sum{0.0};
  std::uint64_t _norm_count{0u};

  Buffer<float> _boot_weights;
  Buffer<VeachPathHeaderGpu> _boot_headers;
  Buffer<VeachVertexGpu> _boot_verts;
  Buffer<VeachPathHeaderGpu> _cur_headers;
  Buffer<VeachPathHeaderGpu> _prop_headers;
  Buffer<float> _prop_acc;
  Buffer<luisa::uint> _chain_rng_state;
  Buffer<luisa::float2> _chain_norm_sum;
  Buffer<luisa::uint> _chain_norm_cnt;
  Buffer<luisa::int4> _chain_mut_info;
  Buffer<luisa::uint> _mut_queues;
  Buffer<luisa::uint> _mut_counts;
  Buffer<VeachVertexGpu> _chain_verts;
  Buffer<VeachVertexGpu> _work_verts;
  Buffer<BidirVertexGpu> _bidir_cam;
  Buffer<BidirVertexGpu> _bidir_light;
  Buffer<luisa::uint> _chain_boot_idx;

  std::optional<DirectKernelT> _direct_kernel;
  std::optional<BootKernelT> _boot_kernel;
  std::optional<InitKernelT> _init_kernel;
  std::optional<CpuMegaKernelT> _cpu_mega_kernel;
  std::optional<ClearCountsKernelT> _clear_counts_k;
  std::optional<PickKernelT> _pick_kernel;
  std::optional<StepBidirKernelT> _step_bidir_kernel;
  std::optional<StepPerturbKernelT> _step_lens_kernel;
  std::optional<StepPerturbKernelT> _step_caustic_kernel;
  std::optional<StepPerturbKernelT> _step_multichain_kernel;
  std::optional<StepManifoldKernelT> _step_manifold_kernel;
  std::optional<AcceptKernelT> _accept_kernel;
};

class VeachMltIntegratorInstance final : public IntegratorInstance {
public:
  explicit VeachMltIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "veach_mlt"; }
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
    return std::make_shared<VeachMltRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class VeachMltIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "veach_mlt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<VeachMltIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_veach_mlt_integrator_plugin() noexcept {
  return std::make_shared<VeachMltIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
