#include "program.h"
#include "../transport/bidir/transparency.h"
#include "../../samplers/pcg.h"
#include "queued.h"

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
  static constexpr std::uint64_t kIndirectCoroPrograms = 1ull + veach_mlt::mutation_classes;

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
        _surf_opts{make_bidir_surface_context_options(config)} {
    _buffers.splat.compile(_scene->device, _enable_cache);
    if (scheduler::select_subpath_mode(_scene->device, exec_cfg.scheduler) ==
        scheduler::SubpathMode::staged) {
      _traversal.emplace(_scene, _camera_projection, _light_meta, exec_cfg, _int_cfg, _surf_opts);
    }
    if (config.transparent_background || bidir_scene_may_have_holdout(*_scene)) {
      _transparency.prepare(_scene, _camera_projection, _light_meta, _exec_cfg, _surf_opts);
    }
  }

  void prepare_depth(std::uint32_t max_bounces) override {
    const auto depth = subpath_depth(max_bounces);
    const auto vertices = std::min(depth + 2u, kVeachMaxVerts);
    const bool indirect = vertices >= kVeachIndirectMinLen;
    const bool scalar = scheduler::select_subpath_mode(_scene->device, _scheduler) ==
                        scheduler::SubpathMode::scalar;
    if (_traversal) {
      _traversal->prepare(indirect);
    } else {
      ensure_direct_kernel(scalar);
    }
    if (indirect) { ensure_mlt_kernels(depth, vertices, scalar); }
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    if (!_traversal) { return {}; }
    auto stages = _traversal->bound_residency();
    if (_transparency.is_compiled()) {
      stages = intersect_replay_stages(stages, _transparency.bound_residency());
    }
    return stages;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _buffers.plan(veach_mlt::Shape::for_render(request));
    account_live_coro_program(plan, _transparency.live_frame_bytes());
    if (_traversal) {
      if (_traversal->has_direct()) {
        account_live_coro_program(plan, _traversal->direct_live_frame_bytes());
      } else {
        plan.request(0u, static_cast<std::uint64_t>(
                             std::max(1u, _exec_cfg.wavefront_frame_capacity)) *
                             _scene->ooc_wavefront_frame_bytes);
      }
      if (_traversal->has_indirect()) {
        account_live_coro_program(plan, _traversal->indirect_live_frame_bytes());
      } else if (veach_mlt::Shape::for_render(request).vertices() >= veach_mlt::kVeachIndirectMinLen) {
        const auto indirect_cap = std::min(
            std::max(1u, _exec_cfg.wavefront_frame_capacity),
            std::max(32768u, _int_cfg.mlt_num_chains));
        plan.request(0u, kIndirectCoroPrograms * static_cast<std::uint64_t>(indirect_cap) *
                             _scene->ooc_wavefront_frame_bytes);
      }
    }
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
    const auto max_depth = shape.batch.depth;
    const auto max_verts = shape.vertices();
    const bool scalar = shape.scalar();

    if (is_first_batch) {
      _norm_sum = 0.0;
      _norm_count = 0u;
    }

    LUISA_ASSERT(max_verts < kVeachIndirectMinLen || _compiled_vertices == max_verts,
                 "Veach MLT dispatch depth was not prepared.");
    _buffers.reserve(_scene->device, shape);
    auto &storage = _buffers;
    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});

    // ------------------------------------------------------------------
    // 1. Direct lighting pass (len == 2 directly visible + len == 3 NEE/BSDF MIS)
    // ------------------------------------------------------------------
    const bool direct_only = max_verts < kVeachIndirectMinLen;
    if (_traversal) {
      storage.splat.clear(stream, pixel_count);
      _traversal->direct(stream, dispatch, cam_params, shape, storage);
      storage.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                                    pixel_count, total_samples, 1.0f, direct_only);
    } else {
      stream << (*_direct_kernel)(dispatch.combined, dispatch.parameters, cam_params,
                                  pixel_count, dispatch.sample_first, total_samples, max_depth)
                    .dispatch(pixel_count);
      if (direct_only) {
        storage.splat.clear(stream, pixel_count);
        storage.splat.add_to_combined(stream, dispatch.combined, dispatch.sample_count,
                                      pixel_count, total_samples, 0.0f, true);
      }
    }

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

    // 2a. Bootstrap all eligible path lengths before chain selection.
    std::vector<float> host_weights(n_boot, 0.0f);
    if (_traversal) {
      _traversal->bootstrap(stream, dispatch, cam_params, shape, storage, batch_seed);
    } else {
      stream << (*_boot_kernel)(storage.boot_weights, storage.boot_headers, storage.boot_verts,
                                dispatch.parameters, cam_params, n_boot, batch_seed)
                    .dispatch(n_boot);
    }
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

    // 2b. Stratified systematic resampling from HostAliasTable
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
    shape.batch.record_mutations(total_samples, [&](std::uint32_t steps, bool last) {
      if (scalar) {
        stream << (*_cpu_mega_kernel)(storage.splat.buffer(), storage.cur_headers, storage.chain_verts, storage.work_verts,
                                      storage.bidir_cam, storage.bidir_light, storage.chain_rng_state,
                                      storage.chain_norm_sum, storage.chain_norm_cnt,
                                      dispatch.parameters, cam_params,
                                      num_chains, steps)
                      .dispatch(num_chains);
      } else {
        for (std::uint32_t m = 0u; m < steps; ++m) {
          if (_traversal) {
            _traversal->propose(stream, dispatch, cam_params, shape, storage);
          } else {
            _queued.propose(stream, dispatch, cam_params, shape, storage);
          }
          // All proposals drain before the shared chain update.
          stream << (*_accept_kernel)(storage.splat.buffer(), storage.cur_headers, storage.prop_headers,
                                     storage.prop_acc, storage.chain_verts, storage.chain_rng_state,
                                     cam_params, num_chains)
                        .dispatch(num_chains);
          if ((m + 1u) % 64u == 0u) {
            stream << synchronize();
          }
        }
      }

      // 2d. Reduce per-chain full-path mutation normalization estimates into global fp64 accumulator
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
      if (!last && !scalar) {
        std::fill(host_norm_sum.begin(), host_norm_sum.end(), luisa::make_float2(0.f));
        std::fill(host_norm_cnt.begin(), host_norm_cnt.end(), 0u);
        stream << storage.chain_norm_sum.view(0u, num_chains).copy_from(host_norm_sum.data())
               << storage.chain_norm_cnt.view(0u, num_chains).copy_from(host_norm_cnt.data())
               << synchronize();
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
  void ensure_direct_kernel(bool scalar) {
    if (_direct_kernel) {
      return;
    }
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const std::uint32_t block_sz = scalar ? 64u : 128u;
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;

    Kernel1D dk = [scene, proj, light_meta, block_sz, surf_opts = _surf_opts](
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
        veach_direct_pixel(scene, proj, light_meta, params, cam, combined, pix,
                           sample_first, total_samples, max_depth,
                           PathCoroutineCutPolicy::none, surf_opts);
      };
    };
    dk.function()->set_name("veach_mlt_direct");
    _direct_kernel = _scene->device.compile(dk, opt);
  }

  void ensure_mlt_kernels(std::uint32_t max_depth, std::uint32_t max_verts, bool scalar) {
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const auto cfg = _int_cfg;
    ShaderOption opt{};
    opt.enable_cache = _enable_cache;

    if (_compiled_vertices != max_verts) {
      // These kernels address scratch using a captured vertex stride.
      _boot_kernel.reset();
      _cpu_mega_kernel.reset();
      _compiled_vertices = max_verts;
    }
    if (!_traversal && !_boot_kernel) {
      Kernel1D bk = [scene, proj, light_meta, max_depth, max_verts,
                     indirect_surf_opts = _surf_opts.without_lod_telemetry()](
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
          LocalVertices camera_vertices, light_vertices;
          veach_bootstrap_sample(camera_vertices, light_vertices, scene, proj, light_meta,
                                 boot_w, boot_hdrs, boot_verts, params, cam, i, batch_seed,
                                 max_depth, max_verts, PathCoroutineCutPolicy::none,
                                 indirect_surf_opts);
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
          samplers::pcg::Stream rng{samplers::pcg::mix(batch_seed, c + 0x7f4a7c15u), c + 1u};
          rng_state.write(c, rng.state);
          norm_sum.write(c, make_float2(0.0f));
          norm_cnt.write(c, 0u);
        };
      };
      ik.function()->set_name("veach_mlt_init_chains");
      _init_kernel = _scene->device.compile(ik, opt);
    }

    if (scalar) {
      if (!_cpu_mega_kernel) {
        Kernel1D mk = [scene, proj, light_meta, cfg, max_verts,
                       indirect_surf_opts = _surf_opts.without_lod_telemetry()](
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
              BidirSurfaceContext surf_ctx{scene, params, proj, indirect_surf_opts};
              samplers::pcg::Stream rng{};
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
                const Float acc = veach_mlt::sample_proposal(
                    scene, surf_ctx, light_meta, cfg, params, cam, chain_verts,
                    cur_base, prop_base, cur_hdr, prop_hdr, work_verts, wbase,
                    bidir_cam, bidir_light, bidir_base, max_verts, rng,
                    PathCoroutineCutPolicy::none, [&](Float sample) {
                      veach_mlt::kahan_add_dsl(norm_acc, sample);
                      norm_cnt += 1u;
                    });

                veach_mlt::accept_proposal(scene, splat_rgb, cam, chain_verts, cur_base, prop_base,
                                           cur_hdr, prop_hdr, acc, rng);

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

    constexpr std::uint32_t block_sz = 128u;
    if (!_traversal) {
      _queued.prepare(scene, proj, light_meta, cfg, max_verts, opt, _surf_opts);
    }
    if (!_accept_kernel) {
      Kernel1D ak = [scene](BufferFloat splat_rgb,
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
            samplers::pcg::Stream rng{};
            rng.state = rng_state.read(c);
            rng.inc = ((c + 1u) << 1u) | 1u;
            veach_mlt::accept_proposal(
                scene, splat_rgb, cam, chain_verts, c * kVeachMaxVerts,
                (chains + c) * kVeachMaxVerts, cur_hdr, prop_hdr, prop_acc.read(c), rng);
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
  using AcceptKernelT = Shader1D<
      Buffer<float>, Buffer<VeachPathHeaderGpu>, Buffer<VeachPathHeaderGpu>, Buffer<float>,
      Buffer<VeachVertexGpu>, Buffer<luisa::uint>,
      BidirCameraParams, std::uint32_t>;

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
  std::optional<veach_mlt::Traversal> _traversal;
  std::uint32_t _compiled_vertices{};

  // Persistent global fp64 normalization factor accumulator (bootstrap + all full-path mutations)
  double _norm_sum{0.0};
  std::uint64_t _norm_count{0u};

  std::optional<DirectKernelT> _direct_kernel;
  std::optional<BootKernelT> _boot_kernel;
  std::optional<InitKernelT> _init_kernel;
  std::optional<CpuMegaKernelT> _cpu_mega_kernel;
  veach_mlt::QueuedProposals _queued;
  std::optional<AcceptKernelT> _accept_kernel;
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_veach_mlt_integrator_plugin() noexcept {
  return std::make_shared<mlt::Plugin<VeachMltRunner, veach_mlt::Buffers>>();
}

} // namespace psycles::render::detail
