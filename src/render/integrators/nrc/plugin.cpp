#include "../transport/bidir/residency.h"
#include "../transport/bidir/traversal.h"
#include "../../samplers/pcg.h"
#include "../transport/nrc/online.h"
#include "../transport/nrc/budget.h"
#include "../transport/nrc/prefix.h"
#include "../transport/nrc/walk.h"
#include "../../schedule/coro/subpath_program.h"

#include "../transport/bidir/light.h"
#include "../transport/bidir/surface.h"
#include "../../schedule/builder.h"
#include "../../schedule/executor.h"
#include "../../schedule/memory/geometry_replay.h"

#include "../registry/runner.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <type_traits>
#include <utility>

namespace psycles::render::detail {
namespace {

using namespace bidir;
using namespace nrc;

class NrcRunner final : public CustomIntegratorRunner, public RenderMemoryProvider,
                        public GeometryReplayRunner {
public:
  static constexpr std::string_view key{"nrc"};

  NrcRunner(const PathKernelConfig &config,
            const PathKernelExecutorConfig &exec_cfg,
            scene::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera.projection},
        _scheduler{exec_cfg.scheduler},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(
            config.scene, config.background_sampling, config.use_light_tree)},
        _surf_opts{bidir::make_bidir_surface_context_options(config)} {
    if ((_int_cfg.nrc_mode & 0xffu) != 2u) {
      _pass = std::make_unique<OnlineCache>(_scene, _camera_projection, _light_meta,
                                            _int_cfg, exec_cfg,
                                            _surf_opts.without_lod_telemetry());
    }
    compile_kernels(exec_cfg);
  }

  [[nodiscard]] scheduler::ReplayStages bound_replay_stages() const noexcept override {
    return _pass ? intersect_replay_stages(_cached.bound_residency(), _pass->bound_residency())
                 : _direct.bound_residency();
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    auto plan = _pass ? _pass->plan(request.pixels) : core::RenderMemoryPlan{};
    CoroSchedulerMemoryAccounting acc{plan};
    acc.add_live(_pass ? _cached.device_memory_usage() : _direct.device_memory_usage());
    acc.finish();
    return plan;
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_bounces = std::min(dispatch.parameters.max_bounces, 32u);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const float area_spread_c = std::max(_int_cfg.nrc_area_spread_threshold, 0.0f);
    const bool enable_profile = (_int_cfg.nrc_mode & 0x100u) != 0u;
    const std::uint32_t nrc_mode = _int_cfg.nrc_mode & 0xffu;

    const auto storage = enable_profile
                             ? plan_render_memory({_scene->device, _int_cfg, pixel_count, _scheduler})
                             : core::RenderMemoryPlan{};
    if (_pass) {
      _pass->prepare(stream, pixel_count, is_first_batch, dispatch.parameters.seed);
    }

    if (is_first_batch) {
      ++_frame_counter;
    }

    const auto cam_params = build_bidir_camera_params(
        dispatch.parameters, _camera_projection, {dispatch.width, dispatch.height});
    const bool has_filter = dispatch.has_pixel_filter();
    const std::uint32_t write_aux = dispatch.has_normal_albedo() ? 1u : 0u;

    const float tri_area_pdf = _scene->triangle_area_pdf;
    const float light_sel_pdf = _scene->light_selection_pdf;

    TrainingProfile training;
    double prof_trace_render_ms = 0.0;
    double prof_eval_queries_ms = 0.0;

    auto stamp = [&]() -> double {
      stream << synchronize();
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now().time_since_epoch())
          .count();
    };

    for (std::uint32_t s = 0u; s < total_samples; ++s) {
      const std::uint32_t pass_id = dispatch.sample_first + s;
      const std::uint32_t pass_seed =
          samplers::pcg::hash(dispatch.parameters.seed ^
                          (_frame_counter * 0x9e3779b9u) ^
                          (pass_id * 0x85ebca6bu));

      if (_pass) {
        _pass->train(stream, {dispatch.filter_table, has_filter, dispatch.parameters, cam_params,
                              max_bounces, tri_area_pdf, light_sel_pdf},
                     pass_seed, enable_profile ? &training : nullptr);
      }

      const double tr0 = enable_profile ? stamp() : 0.0;
      if (_pass) {
        const auto records = _pass->prefix();
        _cached.dispatch(stream, pixel_count,
                         records.queries, records.radiance,
                         records.normal, records.albedo,
                         dispatch.filter_table, has_filter ? 1u : 0u,
                         dispatch.parameters, cam_params,
                         pixel_count, max_bounces, pass_seed, pass_id,
                         area_spread_c, nrc_mode, records.version ? 1u : 0u, write_aux,
                         tri_area_pdf, light_sel_pdf);
        const double tr1 = enable_profile ? stamp() : 0.0;
        if (enable_profile) prof_trace_render_ms += tr1 - tr0;
        _pass->resolve(stream, records, dispatch.combined, dispatch.normal, dispatch.albedo,
                       dispatch.sample_count, write_aux != 0u);
        if (enable_profile) prof_eval_queries_ms += stamp() - tr1;
      } else {
        _direct.dispatch(stream, pixel_count, dispatch.sample_count, dispatch.combined,
                         dispatch.normal, dispatch.albedo, dispatch.filter_table, has_filter ? 1u : 0u,
                         dispatch.parameters, cam_params,
                         pixel_count, max_bounces, pass_seed, pass_id,
                         area_spread_c, nrc_mode, 0u, write_aux,
                         tri_area_pdf, light_sel_pdf);
        if (enable_profile) prof_trace_render_ms += stamp() - tr0;
      }
    }

    if (enable_profile) {
      const double tot = training.trace_ms + training.finalize_ms + training.fwd_bwd_ms +
                         training.mlp_ms + training.hash_ms +
                         prof_trace_render_ms + prof_eval_queries_ms;
      std::printf(
          "PSYCLES_NRC_PROFILE_JSON: {\"coop_vec\":%s,\"spp\":%u,\"pixels\":%u,\"train_rays\":%u,"
          "\"train_steps\":%u,\"batch_size\":%u,"
          "\"frame_capacity\":%u,\"frame_bytes\":%u,"
          "\"pass_current_bytes\":%llu,\"pass_additional_bytes\":%llu,"
          "\"pass_retained_bytes\":%llu,\"pass_peak_bytes\":%llu,"
          "\"trace_train_ms\":%.3f,\"finalize_train_ms\":%.3f,"
          "\"train_fwdbwd_ms\":%.3f,\"train_mlp_adam_ms\":%.3f,\"train_hash_adam_ms\":%.3f,"
          "\"trace_render_ms\":%.3f,\"eval_queries_ms\":%.3f,\"total_ms\":%.3f}\n",
          _pass && _pass->uses_cooperative_vectors() ? "true" : "false",
          total_samples, pixel_count, training.rays, training.steps,
          training.batch_size,
          _pass ? _cached.capacity() : _direct.capacity(),
          _pass ? _cached.frame_bytes() : _direct.frame_bytes(),
          static_cast<unsigned long long>(storage.current),
          static_cast<unsigned long long>(storage.additional),
          static_cast<unsigned long long>(storage.retained),
          static_cast<unsigned long long>(storage.peak()),
          training.trace_ms, training.finalize_ms, training.fwd_bwd_ms,
          training.mlp_ms, training.hash_ms,
          prof_trace_render_ms, prof_eval_queries_ms, tot);
      std::fflush(stdout);
    }
  }

private:
  template<typename Destination>
  auto record_prefix(PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) const {
    return [scene = _scene, light_meta = _light_meta.with_residency(residency),
            proj = _camera_projection, surf_opts = _surf_opts.with_residency(residency), cuts](
          BufferVar<typename Destination::Slot> target,
          BufferVar<luisa::float4> pass_rad,
          BufferVar<luisa::float4> pass_normal,
          BufferVar<luisa::float4> pass_albedo,
          BufferVar<float> filter_table,
          UInt has_filter,
          Var<RenderKernelParameters> params,
          Var<BidirCameraParams> cam,
          UInt pixel_count,
          UInt max_bounces,
          UInt pass_seed,
          UInt pass_id,
          Float area_spread_c,
          UInt nrc_mode,
          UInt cache_ready,
          UInt write_aux,
          Float tri_area_pdf,
          Float light_sel_pdf) noexcept {
        const UInt pid = dispatch_id().x;
        $if(pid >= pixel_count) { $return(); };

        const UInt width = max(cam.window_w, 1u);
        const UInt px = pid % width;
        const UInt py = pid / width;

        const auto key = nrc_raster_key(cam, px, py);
        NrcStream rng{samplers::pcg::hash(key.path_input(pass_seed))};

        const Float2 u_aa = nrc_r2_2d(key.filter_input(params.seed), pass_id);
        const Float2 sub_u = nrc_sample_filter_uv(filter_table, has_filter, u_aa);
        Float2 lens_u = make_float2(0.0f);
        $if(cam.has_dof != 0u) {
          lens_u = rng.pair();
        };
        const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u, lens_u);

        Destination destination;
        Float bg_alpha = 0.0f;
        Float4 aux_n = make_float4(0.0f);
        Float4 aux_a = make_float4(0.0f);

        $if(!cr.valid) {
          destination.finish(target, pass_rad, pass_normal, pass_albedo, pid,
                             make_float4(0.0f, 0.0f, 0.0f, 1.0f), aux_n, aux_a, write_aux);
          $return();
        };

        BidirSurfaceContext surface{scene, params, proj, surf_opts};
        RadianceWalk walk{scene, light_meta, surface, params, max_bounces, tri_area_pdf, light_sel_pdf};
        const UInt full_px = sensors::full_raster_pixel(cam, px, py);
        const UInt rng_hash = params.seed ^ full_px;
        const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
        const bool has_portal_lp = scene && nrc_scene_has_portal_light_path(*scene);
        walk.trace(cr, rng, cuts, &bg_alpha, [&](RadianceHit &hit) {
          const auto feat = nrc_extract_surface_features<
              std::is_same_v<Destination, CachedPrefix>>(hit.pool);
          $if((walk.bounce == 0u) & (hit.history.transparent_bounce() == 0u) &
              (hit.history.portal_bounce() == 0u) & (write_aux != 0u)) {
            aux_n = make_float4(hit.dg.ns, 1.0f);
            aux_a = make_float4(
                feat.diffuse_albedo + feat.specular_albedo + feat.bssrdf_albedo, 1.0f);
          };

          const Bool term_on_next = hit.history.terminate_on_next_surface();
          const Bool term_after_trans = hit.history.terminate_after_transparent();
          const Bool can_advance =
              !term_on_next & !term_after_trans & (walk.bounce < max_bounces);
          const Bool can_pass_through =
              !term_on_next &
              (bidir::bidir_pool_has_transparent(hit.pool) | Bool{allow_signed});

          $if(can_advance & (feat.has_bsdf | feat.has_bssrdf)) {
            $if(feat.has_bssrdf) {
              $if(feat.has_bsdf & !feat.is_delta_only) {
                hit.queue_direct_radiance(walk.beta);
              };
              const auto bs = hit.sample_or_subsurface(rng_hash, pass_id);
              const Bool is_non_adv =
                  (bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u)) |
                  bs.is_portal;
              $if(!hit.pending_sss.req.active & bs.valid &
                  !bidir::is_zero_radiance(bs.weight, allow_signed)) {
                walk.beta = sanitize_radiance(walk.beta * bs.weight, allow_signed);
                Float rr_prob = 1.0f;
                $if(!is_non_adv & (walk.bounce >= 3u)) {
                  rr_prob = clamp(
                      max(max(abs(walk.beta.x), abs(walk.beta.y)), abs(walk.beta.z)),
                      0.05f, 0.95f);
                };
                $if(is_non_adv | (rng() < rr_prob)) {
                  walk.beta = sanitize_radiance(walk.beta / rr_prob, allow_signed);
                  hit.advance(bs, bs.is_delta);
                };
              };
            }
            $else {
              const auto nee = [&] {
                hit.queue_direct_radiance(walk.beta);
              };
              const auto scatter = [&] {
                const auto bs = hit.sample();
                const Bool is_non_adv =
                    (bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u)) |
                    bs.is_portal;
                $if(bs.valid & !bidir::is_zero_radiance(bs.weight, allow_signed)) {
                  walk.beta = sanitize_radiance(walk.beta * bs.weight, allow_signed);
                  Float rr_prob = 1.0f;
                  $if(!is_non_adv & (walk.bounce >= 3u)) {
                    rr_prob = clamp(
                        max(max(abs(walk.beta.x), abs(walk.beta.y)), abs(walk.beta.z)),
                        0.05f, 0.95f);
                  };
                  $if(is_non_adv | (rng() < rr_prob)) {
                    walk.beta = sanitize_radiance(walk.beta / rr_prob, allow_signed);
                    hit.advance(bs, bs.is_delta);
                  };
                };
              };
              if constexpr (std::is_same_v<Destination, DirectFilm>) {
                destination.surface(feat, nee, scatter);
              } else {
                const Bool blurred_fg = nrc_filter_glossy_blurred(
                    surf_opts.has_filter_glossy, params, hit.min_bsdf_pdf, hit.pool);
                const Bool lobe_near = nrc_lobe_cap_near(
                    params, hit.history.diffuse_bounce(), hit.history.glossy_bounce(),
                    hit.history.transmission_bounce(), surf_opts.surface_reflection_limit,
                    !bidir::is_black(feat.diffuse_albedo),
                    !bidir::is_black(feat.specular_albedo));
                const Bool portal_lp =
                    has_portal_lp ? (hit.history.portal_bounce() > 0u) : Bool{false};
                const Bool std_allow =
                    ((walk.bounce + 1u) < max_bounces) & !blurred_fg & !lobe_near & !portal_lp;
                const Bool allow_query =
                    select(Bool{true}, std_allow, (nrc_mode & 0xffu) == 0u);
                destination.surface(feat, nee, scatter, nrc_mode, cache_ready,
                                    area_spread_c, walk.bounce, hit.distance, walk.prev_delta,
                                    walk.prev_pdf, hit.dg.p, hit.wi, hit.dg.ns, walk.beta,
                                    allow_query);
              }
            };
          }
          $elif(can_pass_through & feat.has_bsdf) {
            const auto bs = hit.sample();
            const Bool is_non_adv =
                (bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u)) |
                bs.is_portal;
            $if(bs.valid & is_non_adv & !bidir::is_zero_radiance(bs.weight, allow_signed)) {
              walk.beta = sanitize_radiance(walk.beta * bs.weight, allow_signed);
              hit.advance(bs, Bool{true});
            };
          };
        },
        {}, rng_hash, pass_id, full_px, true, true,
        [&](const bidir::BidirSubsurfaceExit &exit, const bidir::SurfaceHistory &exit_hist,
            const Float &entry_dist, auto &&queue_exit_direct, auto &&sample_exit, auto &&advance_exit) {
          const Bool exit_can_adv =
              !exit_hist.terminate_on_next_surface() &
              !exit_hist.terminate_after_transparent() &
              (walk.bounce < max_bounces);
          $if(exit_can_adv) {
            Var<NrcSurfaceFeatures> exit_feat{};
            exit_feat.diffuse_albedo = make_float3(1.0f);
            exit_feat.specular_albedo = make_float3(0.0f);
            exit_feat.bssrdf_albedo = make_float3(0.0f);
            exit_feat.roughness = 1.0f;
            exit_feat.is_delta_only = false;
            exit_feat.has_bsdf = true;
            exit_feat.has_bssrdf = false;
            const auto exit_nee = [&] {
              queue_exit_direct(walk.beta, UInt{kInvalidId});
            };
            const auto exit_scatter = [&] {
              const auto bs_exit = sample_exit();
              $if(bs_exit.valid & !bidir::is_zero_radiance(bs_exit.weight, allow_signed)) {
                walk.beta = sanitize_radiance(walk.beta * bs_exit.weight, allow_signed);
                Float rr_prob = 1.0f;
                $if(walk.bounce >= 3u) {
                  rr_prob = clamp(
                      max(max(abs(walk.beta.x), abs(walk.beta.y)), abs(walk.beta.z)),
                      0.05f, 0.95f);
                };
                $if(rng() < rr_prob) {
                  walk.beta = sanitize_radiance(walk.beta / rr_prob, allow_signed);
                  advance_exit(bs_exit);
                };
              };
            };
            if constexpr (std::is_same_v<Destination, DirectFilm>) {
              destination.surface(exit_feat, exit_nee, exit_scatter);
            } else {
              const Bool exit_lobe_near = nrc_lobe_cap_near(
                  params, exit_hist.diffuse_bounce(), exit_hist.glossy_bounce(),
                  exit_hist.transmission_bounce(), surf_opts.surface_reflection_limit,
                  Bool{true}, Bool{false});
              const Bool exit_portal_lp =
                  has_portal_lp ? (exit_hist.portal_bounce() > 0u) : Bool{false};
              const Bool exit_allow = select(
                  Bool{true},
                  ((walk.bounce + 1u) < max_bounces) & !exit_lobe_near & !exit_portal_lp,
                  (nrc_mode & 0xffu) == 0u);
              destination.surface(exit_feat, exit_nee, exit_scatter, nrc_mode, cache_ready,
                                  area_spread_c, walk.bounce, entry_dist, walk.prev_delta,
                                  walk.prev_pdf, exit.p, exit.walk_dir, exit.normal, walk.beta,
                                  exit_allow);
            }
          };
        });

        destination.finish(target, pass_rad, pass_normal, pass_albedo, pid,
                           make_float4(sanitize_radiance(walk.radiance, allow_signed), bg_alpha),
                           aux_n, aux_a, write_aux);
      };
  }

  void compile_kernels(const PathKernelExecutorConfig &exec_cfg) {
    const auto make_opt = [&](const char *name) {
      ShaderOption opt{};
      opt.enable_fast_math = true;
      opt.enable_cache = _enable_cache;
      opt.name = name;
      return opt;
    };

    // -----------------------------------------------------------------------
    // Only the local camera prefix may suspend. Both EMA updates precede
    // every query, and inference follows the last resumed prefix lane.
    if (_pass) {
      auto prefix = exec_cfg;
      if (scheduler::select_subpath_mode(_scene->device, prefix.scheduler) !=
          scheduler::SubpathMode::staged) {
        prefix.shader_option = make_opt("nrc_trace_render_paths");
      }
      bidir::compile_staged_subpath(
          _cached, _scene, prefix, "nrc_trace_render_paths",
          [this](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
            return record_prefix<CachedPrefix>(cuts, residency);
          });
    } else {
      bidir::compile_staged_subpath(
          _direct, _scene, exec_cfg, "nrc_direct",
          [this](PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
            return record_prefix<DirectFilm>(cuts, residency);
          });
    }
  }

  template<typename Slot>
  using RenderProgram = scheduler::SubpathProgram<
      Buffer<Slot>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<float>,
      luisa::uint,
      RenderKernelParameters,
      BidirCameraParams,
      luisa::uint,
      luisa::uint,
      luisa::uint,
      luisa::uint,
      float,
      luisa::uint,
      luisa::uint,
      luisa::uint,
      float,
      float>;

  std::shared_ptr<SceneData> _scene;
  CameraProjection _camera_projection;
  PathScheduler _scheduler{PathScheduler::megakernel};
  bool _enable_cache{true};
  scene::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirSurfaceContextOptions _surf_opts;

  std::unique_ptr<OnlineCache> _pass;
  std::uint32_t _frame_counter{0u};

  RenderProgram<NrcQueryRecordGpu> _cached;
  RenderProgram<luisa::uint> _direct;
};

class NrcIntegratorPlugin final : public RunnerPlugin<NrcRunner>,
                                  public RenderMemoryProvider,
                                  public AuxiliaryWavefrontProvider {
public:
  [[nodiscard]] IntegratorSupport support() const noexcept override {
    return {.denoising_guides = true};
  }

  [[nodiscard]] bool uses_wavefront_frames(
      const RenderMemoryRequest &request) const noexcept override {
    return scheduler::select_subpath_mode(request.device, request.scheduler) ==
           scheduler::SubpathMode::staged;
  }

  [[nodiscard]] std::uint64_t auxiliary_wavefront_frames(
      const AuxiliaryWavefrontRequest &request) const noexcept override {
    return uses_wavefront_frames(request.memory)
               ? nrc::auxiliary_wavefront_frames(request)
               : 0ull;
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return nrc::cold_plan(request);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_nrc_integrator_plugin() noexcept {
  return std::make_shared<NrcIntegratorPlugin>();
}

} // namespace psycles::render::detail
