#include "bidir_core_dsl.h"
#include "mlt_sampler_dsl.h"

#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"

#include <psycles/luisa/integrator.h>

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;

[[nodiscard]] std::uint32_t resolve_num_chains(std::uint32_t requested,
                                               bool is_cpu,
                                               std::uint32_t pixel_count,
                                               std::uint32_t samples) noexcept {
  const std::uint64_t total_mut =
      static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(std::max(samples, 1u));
  if (requested > 0u) {
    return static_cast<std::uint32_t>(std::min<std::uint64_t>(requested, std::max<std::uint64_t>(total_mut, 1u)));
  }
  const std::uint32_t cap = is_cpu ? 256u : 4096u;
  return static_cast<std::uint32_t>(std::min<std::uint64_t>(
      std::max(pixel_count, 1u),
      std::min<std::uint64_t>(cap, std::max<std::uint64_t>(total_mut, 1u))));
}

// ============================================================================
// PSSMLT Runner
// ============================================================================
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
    const std::uint32_t num_chains = resolve_num_chains(
        _int_cfg.mlt_num_chains, is_cpu, pixel_count, dispatch.samples);
    const std::uint64_t target_mutations =
        static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(dispatch.samples);
    const std::uint32_t n_mut_per_chain = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1u, (target_mutations + num_chains - 1u) / num_chains));
    const std::uint64_t actual_mutations =
        static_cast<std::uint64_t>(num_chains) * static_cast<std::uint64_t>(n_mut_per_chain);

    if (!_splat.buffer() || _splat.pixel_count() < pixel_count) {
      _splat.initialize(_scene->device, pixel_count, _enable_cache);
    }
    if (!_boot_weights || _boot_weights.size() < n_boot) {
      _boot_weights = _scene->device.create_buffer<float>(n_boot);
    }
    if (!_pss_buffer || _pss_buffer.size() < static_cast<std::size_t>(num_chains) * kMaxPSSDims) {
      _pss_buffer = _scene->device.create_buffer<PrimarySampleGpu>(
          static_cast<std::size_t>(num_chains) * kMaxPSSDims);
    }
    if (!_chain_seeds || _chain_seeds.size() < num_chains) {
      _chain_seeds = _scene->device.create_buffer<luisa::uint>(num_chains);
    }

    if (!_boot_kernel) {
      const auto scene = _scene;
      const auto proj = _camera_projection;
      const auto light_meta = _light_meta;
      Kernel1D bk = [scene, proj, light_meta, max_depth](
                        BufferFloat boot_w,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt boot_count,
                        UInt batch_seed) noexcept {
        set_block_size(64u);
        const UInt idx = dispatch_x();
        $if(idx < boot_count) {
          const UInt rseed = dsl_mlt_boot_seed(batch_seed, idx);
          MltReplayStreamAdapter s0{rseed, 0u, kPSSMLTStreams, 0u};
          const Float ux = s0.next_float();
          const Float uy = s0.next_float();
          UInt px = 0u, py = 0u;
          Float2 sub_u = make_float2(0.0f);
          mlt_sample_pixel(cam, ux, uy, px, py, sub_u);

          MltReplayStreamAdapter s1{rseed, 1u, kPSSMLTStreams, 0u};
          BidirSurfaceContext surf_ctx{scene, params, proj};
          const Float3 L = bidir_trace_unidir_path(
              scene, surf_ctx, light_meta, params, cam, px, py, sub_u, max_depth, s1);
          const Float w = max(0.0f, luminance(L));
          boot_w.write(idx, select(0.0f, w, !isnan(w) & !isinf(w)));
        };
      };
      bk.function()->set_name("pssmlt_bootstrap");
      _boot_kernel = _scene->device.compile(bk, ShaderOption{.enable_cache = _enable_cache});
    }

    if (!_chain_kernel) {
      const auto scene = _scene;
      const auto proj = _camera_projection;
      const auto light_meta = _light_meta;
      const float large_prob = std::clamp(_int_cfg.mlt_large_step_prob, 0.0f, 1.0f);
      const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
      Kernel1D ck = [scene, proj, light_meta, max_depth, large_prob, sigma](
                        BufferFloat splat_rgb,
                        BufferVar<PrimarySampleGpu> pss,
                        BufferUInt chain_init_seeds,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains,
                        UInt n_mut,
                        Float b_norm,
                        UInt batch_seed) noexcept {
        set_block_size(64u);
        const UInt c = dispatch_x();
        $if(c < chains) {
          BidirSurfaceContext surf_ctx{scene, params, proj};
          PcgRngDsl rng{dsl_mix_seed(batch_seed, c + 0x517cc1b7u), c + 1u};
          PssSamplerDsl sampler{pss, c, chains, 1u, 1u, 0u, false, true,
                                chain_init_seeds.read(c), &rng, sigma};
          sampler.reset_samples();

          auto eval_pss = [&](UInt &out_px, UInt &out_py) -> Float3 {
            MltStreamAdapter s0{&sampler, 0u, kPSSMLTStreams, 0u};
            const Float ux = s0.next_float();
            const Float uy = s0.next_float();
            Float2 sub_u = make_float2(0.0f);
            mlt_sample_pixel(cam, ux, uy, out_px, out_py, sub_u);
            MltStreamAdapter s1{&sampler, 1u, kPSSMLTStreams, 0u};
            return bidir_trace_unidir_path(
                scene, surf_ctx, light_meta, params, cam, out_px, out_py, sub_u, max_depth, s1);
          };

          UInt cur_px = 0u, cur_py = 0u;
          Float3 cur_L = eval_pss(cur_px, cur_py);
          Float cur_I = max(0.0f, luminance(cur_L));
          sampler.is_replay = false;

          UInt m = 0u;
          $while(m < n_mut) {
            const Bool is_large = rng.next_float() < large_prob;
            sampler.start_iteration(is_large);

            UInt prop_px = 0u, prop_py = 0u;
            const Float3 prop_L = eval_pss(prop_px, prop_py);
            const Float prop_I = max(0.0f, luminance(prop_L));

            const Float acc = select(
                select(0.0f, 1.0f, prop_I > 0.0f),
                min(1.0f, prop_I / max(cur_I, 1.0e-30f)),
                cur_I > 0.0f);

            $if(prop_I > 0.0f) {
              const Float w_prop = acc * b_norm / prop_I;
              atomic_splat_rgb(splat_rgb, prop_px, prop_py, cam.window_w, cam.window_h, prop_L * w_prop);
            };
            $if(cur_I > 0.0f) {
              const Float w_cur = (1.0f - acc) * b_norm / cur_I;
              atomic_splat_rgb(splat_rgb, cur_px, cur_py, cam.window_w, cam.window_h, cur_L * w_cur);
            };

            $if(rng.next_float() < acc) {
              sampler.accept();
              cur_L = prop_L;
              cur_I = prop_I;
              cur_px = prop_px;
              cur_py = prop_py;
            }
            $else {
              sampler.reject();
            };
            m += 1u;
          };
        };
      };
      ck.function()->set_name("pssmlt_chains");
      _chain_kernel = _scene->device.compile(ck, ShaderOption{.enable_cache = _enable_cache});
    }

    const PixelWindow win{.x = 0u, .y = 0u, .width = dispatch.width, .height = dispatch.height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);
    const std::uint32_t batch_seed =
        host_pcg_hash32(dispatch.parameters.seed ^ (dispatch.sample_first * 0x9e3779b9u + 17u));

    std::vector<float> host_weights(n_boot, 0.0f);
    stream << (*_boot_kernel)(_boot_weights, dispatch.parameters, cam_params, n_boot, batch_seed)
                  .dispatch(n_boot)
           << _boot_weights.view(0u, n_boot).copy_to(host_weights.data())
           << synchronize();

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
      const float u = host_hash_float(batch_seed ^ 0x243f6a88u, c);
      const std::uint32_t bi = alias.sample_host(u);
      init_seeds[c] = host_mlt_boot_seed(batch_seed, bi);
    }

    stream << _chain_seeds.view(0u, num_chains).copy_from(init_seeds.data())
           << (*_chain_kernel)(_splat.buffer(), _pss_buffer, _chain_seeds,
                               dispatch.parameters, cam_params,
                               num_chains, n_mut_per_chain, b, batch_seed)
                  .dispatch(num_chains);

    const float splat_scale = static_cast<float>(
        (static_cast<double>(pixel_count) / static_cast<double>(actual_mutations)) *
        static_cast<double>(dispatch.samples));
    _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, dispatch.samples, splat_scale, true);
  }

private:
  using BootKernelT = Shader1D<
      Buffer<float>, RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t>;
  using ChainKernelT = Shader1D<
      Buffer<float>, Buffer<PrimarySampleGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, float, std::uint32_t>;

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSplatFilm _splat;
  Buffer<float> _boot_weights;
  Buffer<PrimarySampleGpu> _pss_buffer;
  Buffer<luisa::uint> _chain_seeds;
  std::optional<BootKernelT> _boot_kernel;
  std::optional<ChainKernelT> _chain_kernel;
};

// ============================================================================
// MMLT Runner (Hachisuka et al. 2014)
// ============================================================================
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
    const std::uint32_t num_chains = resolve_num_chains(
        _int_cfg.mlt_num_chains, is_cpu, pixel_count, dispatch.samples);
    const std::uint64_t target_mutations =
        static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(dispatch.samples);
    const std::uint32_t n_mut_per_chain = static_cast<std::uint32_t>(
        std::max<std::uint64_t>(1u, (target_mutations + num_chains - 1u) / num_chains));
    const std::uint64_t actual_mutations =
        static_cast<std::uint64_t>(num_chains) * static_cast<std::uint64_t>(n_mut_per_chain);

    if (!_splat.buffer() || _splat.pixel_count() < pixel_count) {
      _splat.initialize(_scene->device, pixel_count, _enable_cache);
    }
    const std::size_t boot_w_count = static_cast<std::size_t>(n_boot) * num_depths;
    if (!_boot_weights || _boot_weights.size() < boot_w_count) {
      _boot_weights = _scene->device.create_buffer<float>(boot_w_count);
    }
    const std::size_t max_vert_workers = std::max(boot_tile, num_chains);
    if (!_cam_verts || _cam_verts.size() < max_vert_workers * max_verts) {
      _cam_verts = _scene->device.create_buffer<BidirVertexGpu>(max_vert_workers * max_verts);
      _light_verts = _scene->device.create_buffer<BidirVertexGpu>(max_vert_workers * max_verts);
    }
    if (!_pss_buffer || _pss_buffer.size() < static_cast<std::size_t>(num_chains) * kMaxPSSDims) {
      _pss_buffer = _scene->device.create_buffer<PrimarySampleGpu>(
          static_cast<std::size_t>(num_chains) * kMaxPSSDims);
    }
    if (!_chain_seeds || _chain_seeds.size() < num_chains) {
      _chain_seeds = _scene->device.create_buffer<luisa::uint>(num_chains);
      _chain_depths = _scene->device.create_buffer<luisa::uint>(num_chains);
    }

    if (!_boot_kernel) {
      const auto scene = _scene;
      const auto proj = _camera_projection;
      const auto light_meta = _light_meta;
      Kernel1D bk = [scene, proj, light_meta, num_depths, max_verts](
                        BufferFloat boot_w,
                        BufferVar<BidirVertexGpu> cam_verts,
                        BufferVar<BidirVertexGpu> light_verts,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt boot_offset,
                        UInt boot_count,
                        UInt batch_seed) noexcept {
        set_block_size(64u);
        const UInt tid = dispatch_x();
        $if(tid < boot_count) {
          const UInt i = boot_offset + tid;
          const UInt rseed = dsl_mlt_boot_seed(batch_seed, i);
          const UInt vbase = tid * max_verts;
          BidirSurfaceContext surf_ctx{scene, params, proj};

          MltReplayStreamAdapter s0{rseed, 0u, kMMLTStreams, 0u};
          const Float ux = s0.next_float();
          const Float uy = s0.next_float();
          const Float u_strat = s0.next_float();

          UInt cam_px = 0u, cam_py = 0u;
          Float2 sub_u = make_float2(0.0f);
          mlt_sample_pixel(cam, ux, uy, cam_px, cam_py, sub_u);

          MltReplayStreamAdapter s1{rseed, 1u, kMMLTStreams, 0u};
          const UInt n_cam = bidir_generate_camera_subpath(
              scene, surf_ctx, light_meta, params, cam, cam_px, cam_py, sub_u,
              max_verts, cam_verts, vbase, s1);

          MltReplayStreamAdapter s2{rseed, 2u, kMMLTStreams, 0u};
          const UInt n_light = bidir_generate_light_subpath(
              scene, surf_ctx, light_meta, params,
              max_verts, light_verts, vbase, s2);

          UInt d = 0u;
          $while(d < num_depths) {
            const UInt n_strat = mlt_mmlt_num_strategies(d);
            const UInt s = min(cast<luisa::uint>(u_strat * cast<float>(n_strat)), n_strat - 1u);
            const UInt t = d + 2u - s;
            Float w = 0.0f;
            $if((s <= n_light) & (t <= n_cam)) {
              MltReplayStreamAdapter s3{rseed, 3u, kMMLTStreams, 0u};
              const auto cr = bidir_connect(
                  scene, surf_ctx, light_meta, params, cam,
                  light_verts, vbase, cam_verts, vbase, s, t, Bool{false}, s3);
              Float3 contrib = select(cr.L, cr.splat_L, t == 1u);
              $if(t == 1u) {
                contrib = select(make_float3(0.0f), cr.splat_L, cr.is_splat);
              };
              contrib = sanitize_radiance(contrib) * cast<float>(n_strat);
              w = max(0.0f, luminance(contrib));
            };
            boot_w.write(i * num_depths + d, select(0.0f, w, !isnan(w) & !isinf(w)));
            d += 1u;
          };
        };
      };
      bk.function()->set_name("mmlt_bootstrap");
      _boot_kernel = _scene->device.compile(bk, ShaderOption{.enable_cache = _enable_cache});
    }

    if (!_chain_kernel) {
      const auto scene = _scene;
      const auto proj = _camera_projection;
      const auto light_meta = _light_meta;
      const float large_prob = std::clamp(_int_cfg.mlt_large_step_prob, 0.0f, 1.0f);
      const float sigma = std::max(_int_cfg.mlt_sigma, 1.0e-5f);
      Kernel1D ck = [scene, proj, light_meta, max_verts, large_prob, sigma](
                        BufferFloat splat_rgb,
                        BufferVar<PrimarySampleGpu> pss,
                        BufferVar<BidirVertexGpu> cam_verts,
                        BufferVar<BidirVertexGpu> light_verts,
                        BufferUInt chain_init_seeds,
                        BufferUInt chain_depths,
                        Var<RenderKernelParameters> params,
                        Var<BidirCameraParams> cam,
                        UInt chains,
                        UInt n_mut,
                        Float b_total,
                        UInt batch_seed) noexcept {
        set_block_size(64u);
        const UInt c = dispatch_x();
        $if(c < chains) {
          BidirSurfaceContext surf_ctx{scene, params, proj};
          const UInt depth = chain_depths.read(c);
          const UInt vbase = c * max_verts;
          PcgRngDsl rng{dsl_mix_seed(batch_seed, c + 0x9e3779b9u), c + 1u};
          PssSamplerDsl sampler{pss, c, chains, 1u, 1u, 0u, false, true,
                                chain_init_seeds.read(c), &rng, sigma};
          sampler.reset_samples();

          auto eval_mmlt = [&](UInt &out_px, UInt &out_py) -> Float3 {
            MltStreamAdapter s0{&sampler, 0u, kMMLTStreams, 0u};
            const Float ux = s0.next_float();
            const Float uy = s0.next_float();
            const Float u_strat = s0.next_float();

            UInt cam_px = 0u, cam_py = 0u;
            Float2 sub_u = make_float2(0.0f);
            mlt_sample_pixel(cam, ux, uy, cam_px, cam_py, sub_u);

            const UInt n_strat = mlt_mmlt_num_strategies(depth);
            const UInt s = min(cast<luisa::uint>(u_strat * cast<float>(n_strat)), n_strat - 1u);
            const UInt t = depth + 2u - s;

            Float3 result = make_float3(0.0f);
            out_px = cam_px;
            out_py = cam_py;

            UInt n_cam = 0u;
            $if(t > 0u) {
              MltStreamAdapter s1{&sampler, 1u, kMMLTStreams, 0u};
              n_cam = bidir_generate_camera_subpath(
                  scene, surf_ctx, light_meta, params, cam, cam_px, cam_py, sub_u,
                  t, cam_verts, vbase, s1);
            };
            $if(n_cam >= t) {
              UInt n_light = 0u;
              $if(s > 0u) {
                MltStreamAdapter s2{&sampler, 2u, kMMLTStreams, 0u};
                n_light = bidir_generate_light_subpath(
                    scene, surf_ctx, light_meta, params,
                    s, light_verts, vbase, s2);
              };
              $if(n_light >= s) {
                MltStreamAdapter s3{&sampler, 3u, kMMLTStreams, 0u};
                const auto cr = bidir_connect(
                    scene, surf_ctx, light_meta, params, cam,
                    light_verts, vbase, cam_verts, vbase, s, t, Bool{false}, s3);
                $if(t == 1u) {
                  $if(cr.is_splat) {
                    out_px = cr.splat_px;
                    out_py = cr.splat_py;
                    result = sanitize_radiance(cr.splat_L) * cast<float>(n_strat);
                  };
                }
                $else {
                  result = sanitize_radiance(cr.L) * cast<float>(n_strat);
                };
              };
            };
            return result;
          };

          UInt cur_px = 0u, cur_py = 0u;
          Float3 cur_L = eval_mmlt(cur_px, cur_py);
          Float cur_I = max(0.0f, luminance(cur_L));
          sampler.is_replay = false;

          UInt m = 0u;
          $while(m < n_mut) {
            const Bool is_large = rng.next_float() < large_prob;
            sampler.start_iteration(is_large);

            UInt prop_px = 0u, prop_py = 0u;
            const Float3 prop_L = eval_mmlt(prop_px, prop_py);
            const Float prop_I = max(0.0f, luminance(prop_L));

            const Float acc = select(
                select(0.0f, 1.0f, prop_I > 0.0f),
                min(1.0f, prop_I / max(cur_I, 1.0e-30f)),
                cur_I > 0.0f);

            $if(prop_I > 0.0f) {
              const Float w_prop = acc * b_total / prop_I;
              atomic_splat_rgb(splat_rgb, prop_px, prop_py, cam.window_w, cam.window_h, prop_L * w_prop);
            };
            $if(cur_I > 0.0f) {
              const Float w_cur = (1.0f - acc) * b_total / cur_I;
              atomic_splat_rgb(splat_rgb, cur_px, cur_py, cam.window_w, cam.window_h, cur_L * w_cur);
            };

            $if(rng.next_float() < acc) {
              sampler.accept();
              cur_L = prop_L;
              cur_I = prop_I;
              cur_px = prop_px;
              cur_py = prop_py;
            }
            $else {
              sampler.reject();
            };
            m += 1u;
          };
        };
      };
      ck.function()->set_name("mmlt_chains");
      _chain_kernel = _scene->device.compile(ck, ShaderOption{.enable_cache = _enable_cache});
    }

    const PixelWindow win{.x = 0u, .y = 0u, .width = dispatch.width, .height = dispatch.height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);
    const std::uint32_t batch_seed =
        host_pcg_hash32(dispatch.parameters.seed ^ (dispatch.sample_first * 0x85ebca6bu + 31u));

    for (std::uint32_t off = 0u; off < n_boot; off += boot_tile) {
      const std::uint32_t n = std::min(boot_tile, n_boot - off);
      stream << (*_boot_kernel)(_boot_weights, _cam_verts, _light_verts,
                                dispatch.parameters, cam_params, off, n, batch_seed)
                    .dispatch(n);
    }

    std::vector<float> host_weights(boot_w_count, 0.0f);
    stream << _boot_weights.view(0u, boot_w_count).copy_to(host_weights.data())
           << synchronize();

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
      const float u_s = host_hash_float(batch_seed ^ 0x03707344u, c);
      const std::uint32_t pick = alias_by_depth[depth].sample_host(u_s);
      const std::uint32_t bi = seed_idx_by_depth[depth][pick];
      init_depths[c] = depth;
      init_seeds[c] = host_mlt_boot_seed(batch_seed, bi);
    }

    stream << _chain_seeds.view(0u, num_chains).copy_from(init_seeds.data())
           << _chain_depths.view(0u, num_chains).copy_from(init_depths.data())
           << (*_chain_kernel)(_splat.buffer(), _pss_buffer, _cam_verts, _light_verts,
                               _chain_seeds, _chain_depths,
                               dispatch.parameters, cam_params,
                               num_chains, n_mut_per_chain, static_cast<float>(b_total), batch_seed)
                  .dispatch(num_chains);

    const float splat_scale = static_cast<float>(
        (static_cast<double>(pixel_count) / static_cast<double>(actual_mutations)) *
        static_cast<double>(dispatch.samples));
    _splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                           pixel_count, dispatch.samples, splat_scale, true);
  }

private:
  using BootKernelT = Shader1D<
      Buffer<float>, Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t>;
  using ChainKernelT = Shader1D<
      Buffer<float>, Buffer<PrimarySampleGpu>,
      Buffer<BidirVertexGpu>, Buffer<BidirVertexGpu>,
      Buffer<luisa::uint>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, float, std::uint32_t>;

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSplatFilm _splat;
  Buffer<float> _boot_weights;
  Buffer<BidirVertexGpu> _cam_verts;
  Buffer<BidirVertexGpu> _light_verts;
  Buffer<PrimarySampleGpu> _pss_buffer;
  Buffer<luisa::uint> _chain_seeds;
  Buffer<luisa::uint> _chain_depths;
  std::optional<BootKernelT> _boot_kernel;
  std::optional<ChainKernelT> _chain_kernel;
};

template <typename RunnerT>
class CustomRunnerInstance final : public IntegratorInstance {
public:
  CustomRunnerInstance(std::string_view name, contract::IntegratorConfig config) noexcept
      : _name{name}, _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return _name; }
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
    return std::make_shared<RunnerT>(config, executor_config, _config);
  }

private:
  std::string_view _name;
  contract::IntegratorConfig _config;
};

class PssmltPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "pssmlt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<CustomRunnerInstance<PssmltRunner>>("pssmlt", config);
  }
};

class MmltPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "mmlt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<CustomRunnerInstance<MmltRunner>>("mmlt", config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_pssmlt_integrator_plugin() noexcept {
  return std::make_shared<PssmltPlugin>();
}

std::shared_ptr<const IntegratorPlugin> make_mmlt_integrator_plugin() noexcept {
  return std::make_shared<MmltPlugin>();
}

} // namespace psycles::luisa_backend::detail
