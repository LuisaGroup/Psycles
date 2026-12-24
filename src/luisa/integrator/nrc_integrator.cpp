#include "../../render/transport/nrc/pass.h"
#include "../../render/transport/nrc/budget.h"
#include "../../render/transport/nrc/prefix.h"
#include "../scheduler/subpath_program.h"
#include "../path_kernel_coro_transitions.h"

#include "../../render/transport/bidir_light.h"
#include "../../render/transport/bidir_surface.h"
#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"
#include "../../render/lights/light_tree.h"

#include <psycles/luisa/device_execution.h>
#include <psycles/luisa/integrator.h>
#include <psycles/luisa/pixel_filter.h>
#include <psycles/sampling/pixel_filter.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <type_traits>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;
using namespace nrc;

// Cranley-Patterson rotated R2 low-discrepancy 2D sequence (Roberts 2018)
// for stratified subpixel anti-aliasing across progressive passes.
[[nodiscard]] inline Float2 nrc_r2_2d(UInt filter_input, UInt pass_id) noexcept {
  const UInt h0 = pcg_hash32(filter_input);
  const UInt h1 = pcg_hash32(h0 + 0x7f4a7c15u);
  const Float ox = cast<float>(h0 & 0x00ffffffu) * (1.0f / 16777216.0f);
  const Float oy = cast<float>(h1 & 0x00ffffffu) * (1.0f / 16777216.0f);
  const Float n = cast<float>(pass_id + 1u);
  return fract(make_float2(ox + n * 0.7548776662466927f,
                           oy + n * 0.5698402909980532f));
}

// Sample a pixel-filter offset matching Cycles / ReSTIR PT filter table convention.
[[nodiscard]] inline Float2 nrc_sample_filter_uv(
    const BufferVar<float> &filter_table,
    UInt has_filter,
    Float2 u) noexcept {
  Float2 uv = u;
  $if(has_filter != 0u) {
    const Float jx = pixel_filter::sample(filter_table, u.x);
    const Float jy = pixel_filter::sample(filter_table, u.y);
    uv = make_float2(jx, 1.0f - jy);
  };
  return uv;
}

// Balance heuristic MIS weight (numerically stable across large dynamic ranges).
[[nodiscard]] inline Float nrc_mis_weight(Float pdf_a, Float pdf_b) noexcept {
  return pdf_a / max(pdf_a + pdf_b, 1.0e-12f);
}

// Evaluate Next-Event Estimation (direct lighting with MIS) at a rough surface hit.
[[nodiscard]] inline Float3 nrc_eval_nee(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirLightMeta &light_meta,
    const BidirSurfaceContext &surf_ctx,
    cycles_svm::ShaderData &sd,
    const cycles_svm::ClosurePool &pool,
    Float3 hit_p,
    Float3 hit_ng,
    UInt hit_inst,
    UInt hit_prim,
    Float u_light,
    Float2 u_2d) noexcept {
  Float3 L_nee = make_float3(0.0f);
  if (light_meta.light_dist_count == 0u) {
    return L_nee;
  }
  const auto li = bidir_light_sample_li(scene, light_meta, hit_p, u_light, u_2d);
  $if(li.valid & (li.pdf_solid > 0.0f)) {
    const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, li.wi, cycles_radiance);
    $if(!is_black(ev.f_cos)) {
      const Bool is_analytic = (li.light_prim & kAnalyticLightTag) != 0u;
      const UInt skip_obj1 = select(li.light_obj, UInt{kInvalidId}, is_analytic);
      const UInt skip_prim1 = select(li.light_prim, UInt{kInvalidId}, is_analytic);
      const Bool vis = bidir_test_visibility(
          scene, hit_p, hit_ng, hit_inst, hit_prim,
          li.light_p, li.light_ng, skip_obj1, skip_prim1, li.is_infinite);
      $if(vis) {
        const Float mis_w = select(nrc_mis_weight(li.pdf_solid, ev.pdf_w), 1.0f, li.is_delta);
        L_nee = sanitize_radiance(ev.f_cos * (li.Le / li.pdf_solid) * mis_w);
      };
    };
  };
  return L_nee;
}

class NrcRunner final : public CustomIntegratorRunner, public RenderMemoryProvider {
public:
  NrcRunner(const PathKernelConfig &config,
            const PathKernelExecutorConfig &exec_cfg,
            contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {
    prepare_resident_subpath(config, exec_cfg);
    if ((_int_cfg.nrc_mode & 0xffu) != 2u) {
      _pass = std::make_unique<NrcPass>(_scene->device, _light_meta,
          _int_cfg.nrc_hash_table_log2, _int_cfg.nrc_mode, _enable_cache);
    }
    compile_kernels(exec_cfg);
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    if (!_pass || request.pixels == 0u) { return {}; }
    const auto shape = nrc_training_shape(request.pixels, _int_cfg.nrc_train_batch_size,
                                          execution_policy(_scene->device).is_scalar_cpu());
    return _pass->plan(request.pixels, shape.rays, shape.batch_size);
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    const std::uint32_t width = std::max(dispatch.width, 1u);
    const std::uint32_t height = std::max(dispatch.height, 1u);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_bounces = std::clamp(dispatch.parameters.max_bounces, 1u, 32u);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const bool is_cpu = execution_policy(_scene->device).is_scalar_cpu();

    // Refresh dynamic light/scene parameters across frames (e.g. animation advance_frame).
    _light_meta = build_bidir_light_meta(*_scene);

    const auto [num_train_rays, batch_size] = nrc_training_shape(
        pixel_count, _int_cfg.nrc_train_batch_size, is_cpu);
    const std::uint32_t train_suffix_bounces = std::clamp(
        _int_cfg.nrc_train_suffix_bounces, 1u, kMaxChainVerts);
    const std::uint32_t steps_per_pass = _int_cfg.nrc_train_steps_per_pass;
    const std::uint32_t warmup_steps = is_cpu
                                           ? std::min(_int_cfg.nrc_warmup_steps, 8u)
                                           : _int_cfg.nrc_warmup_steps;
    const float lr = std::max(_int_cfg.nrc_learning_rate, 1.0e-5f);
    const float ema_decay = std::clamp(_int_cfg.nrc_ema_decay, 0.0f, 0.9999f);
    const float area_spread_c = std::max(_int_cfg.nrc_area_spread_threshold, 0.0f);
    const bool enable_profile = (_int_cfg.nrc_mode & 0x100u) != 0u;
    const std::uint32_t nrc_mode = _int_cfg.nrc_mode & 0xffu;
    const bool self_training = _int_cfg.nrc_self_training;
    const bool persist_weights = _int_cfg.nrc_persist_weights;

    ensure_dummy_buffers(stream);

    const auto storage = enable_profile
                             ? plan_render_memory({_scene->device, _int_cfg, pixel_count})
                             : core::RenderMemoryPlan{};
    if (_pass) {
      _pass->prepare(stream, pixel_count, num_train_rays, batch_size,
                     is_first_batch && !persist_weights, dispatch.parameters.seed);
    }

    if (is_first_batch) {
      ++_frame_counter;
    }

    const PixelWindow win{.x = dispatch.parameters.window_x,
                          .y = dispatch.parameters.window_y,
                          .width = width,
                          .height = height};
    const auto cam_params =
        build_bidir_camera_params(dispatch.parameters, _camera_projection, win);
    const bool has_filter =
        dispatch.filter_table.size() >= sampling::pixel_filter_table_size;
    auto filter_view = has_filter ? dispatch.filter_table : _dummy_filter.view();
    const std::uint32_t write_aux =
        (dispatch.normal.size() >= pixel_count && dispatch.albedo.size() >= pixel_count)
            ? 1u
            : 0u;
    auto normal_view = (write_aux != 0u) ? dispatch.normal : _dummy_aux.view();
    auto albedo_view = (write_aux != 0u) ? dispatch.albedo : _dummy_aux.view();

    const float tri_area_pdf = _scene->triangle_area_pdf;
    const float light_sel_pdf = _scene->light_selection_pdf;

    double prof_trace_train_ms = 0.0;
    double prof_finalize_ms = 0.0;
    double prof_train_fwdbwd_ms = 0.0;
    double prof_train_mlp_adam_ms = 0.0;
    double prof_train_hash_adam_ms = 0.0;
    double prof_trace_render_ms = 0.0;
    double prof_eval_queries_ms = 0.0;
    std::uint32_t prof_train_steps_total = 0u;

    auto stamp = [&]() -> double {
      stream << synchronize();
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now().time_since_epoch())
          .count();
    };

    for (std::uint32_t s = 0u; s < total_samples; ++s) {
      const std::uint32_t pass_id = dispatch.sample_first + s;
      const std::uint32_t pass_seed =
          host_pcg_hash32(dispatch.parameters.seed ^
                          (_frame_counter * 0x9e3779b9u) ^
                          (pass_id * 0x85ebca6bu));

      // -------------------------------------------------------------------
      // Phase 1: Trace training suffix paths & train HashGrid + MLP online
      // -------------------------------------------------------------------
      if (_pass) {
        // On cold start, split warmup across fresh training
        // ray traces so the network never overfits to a single noisy MC batch
        // and self-training bootstraps multi-bounce GI before pass 0 renders.
        const auto schedule = nrc_training_schedule(_pass->ready(), warmup_steps, steps_per_pass);
        const auto prepare_round = [&](std::uint32_t round_i) {
          const std::uint32_t round_seed =
              host_pcg_hash32(pass_seed ^ (round_i * 0x517cc1b7u));

          const double t0 = enable_profile ? stamp() : 0.0;
          stream << (*_trace_train_k)(
                        _pass->records.train_chains, _pass->records.chain_metas,
                        _pass->records.tail_queries, _pass->records.sample_counter,
                        filter_view, has_filter ? 1u : 0u,
                        dispatch.parameters, cam_params,
                        num_train_rays, max_bounces, train_suffix_bounces,
                        round_seed, tri_area_pdf, light_sel_pdf)
                        .dispatch(num_train_rays);
          const double t1 = enable_profile ? stamp() : 0.0;
          if (enable_profile) prof_trace_train_ms += t1 - t0;

          _pass->finalize_targets(stream, num_train_rays, self_training);
          const double t2 = enable_profile ? stamp() : 0.0;
          if (enable_profile) prof_finalize_ms += t2 - t1;
          return round_seed;
        };
        schedule.record(prepare_round, [&](std::uint32_t round_seed) {
          ++prof_train_steps_total;
          _pass->train_step(stream, round_seed, batch_size, lr, ema_decay,
                           enable_profile, stamp, prof_train_fwdbwd_ms,
                           prof_train_mlp_adam_ms, prof_train_hash_adam_ms);
        });
      }

      // -------------------------------------------------------------------
      // Phase 2: Trace render paths (with area-spread early termination)
      // -------------------------------------------------------------------
      const double tr0 = enable_profile ? stamp() : 0.0;
      if (_pass) {
        const auto &records = _pass->records;
        _cached.dispatch(stream, pixel_count,
                         records.render_queries, records.pass_rad,
                         records.pass_normal, records.pass_albedo,
                         filter_view, has_filter ? 1u : 0u,
                         dispatch.parameters, cam_params,
                         pixel_count, max_bounces, pass_seed, pass_id,
                         area_spread_c, nrc_mode, _pass->ready() ? 1u : 0u, write_aux,
                         tri_area_pdf, light_sel_pdf);
      } else {
        _direct.dispatch(stream, pixel_count, dispatch.sample_count, dispatch.combined,
                         normal_view, albedo_view, filter_view, has_filter ? 1u : 0u,
                         dispatch.parameters, cam_params,
                         pixel_count, max_bounces, pass_seed, pass_id,
                         area_spread_c, nrc_mode, 0u, write_aux,
                         tri_area_pdf, light_sel_pdf);
      }
      const double tr1 = enable_profile ? stamp() : 0.0;
      if (enable_profile) prof_trace_render_ms += tr1 - tr0;

      // -------------------------------------------------------------------
      // Phase 3: Evaluate EMA HashGrid + MLP cache queries & accumulate film
      // -------------------------------------------------------------------
      if (_pass) {
        _pass->evaluate(stream, dispatch.combined, normal_view, albedo_view,
                        dispatch.sample_count, pixel_count, write_aux);
        if (enable_profile) prof_eval_queries_ms += stamp() - tr1;
      }
    }

    if (enable_profile) {
      const double tot = prof_trace_train_ms + prof_finalize_ms + prof_train_fwdbwd_ms +
                         prof_train_mlp_adam_ms + prof_train_hash_adam_ms +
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
          total_samples, pixel_count, _pass ? num_train_rays : 0u, prof_train_steps_total,
          _pass ? batch_size : 0u,
          _pass ? _cached.capacity() : _direct.capacity(),
          _pass ? _cached.frame_bytes() : _direct.frame_bytes(),
          static_cast<unsigned long long>(storage.current),
          static_cast<unsigned long long>(storage.additional),
          static_cast<unsigned long long>(storage.retained),
          static_cast<unsigned long long>(storage.peak()),
          prof_trace_train_ms, prof_finalize_ms, prof_train_fwdbwd_ms,
          prof_train_mlp_adam_ms, prof_train_hash_adam_ms,
          prof_trace_render_ms, prof_eval_queries_ms, tot);
      std::fflush(stdout);
    }
  }

private:
  void ensure_dummy_buffers(Stream &stream) {
    auto &dev = _scene->device;

    if (!_dummy_filter) {
      _dummy_filter = dev.create_buffer<float>(sampling::pixel_filter_table_size);
      static constexpr sampling::PixelFilterTable zeros{};
      stream << _dummy_filter.copy_from(zeros.data());
    }
    if (!_dummy_aux) {
      _dummy_aux = dev.create_buffer<luisa::float4>(1u);
      static const auto z = luisa::make_float4(0.0f);
      stream << _dummy_aux.copy_from(&z);
    }
  }

  void compile_training(const ShaderOption &option) {
    auto &dev = _scene->device;
    const auto scene = _scene;
    const auto light_meta = _light_meta;
    const auto proj = _camera_projection;

    // -----------------------------------------------------------------------
    // Path Kernel A: nrc_trace_train_paths (Stratified training suffix chains)
    // -----------------------------------------------------------------------
    {
      Kernel1D k = [scene, light_meta, proj](
          BufferVar<NrcTrainVertexGpu> chains,
          BufferVar<NrcTrainChainMetaGpu> metas,
          BufferVar<NrcQueryRecordGpu> tail_queries,
          BufferVar<luisa::uint> sample_counter,
          BufferVar<float> filter_table,
          UInt has_filter,
          Var<RenderKernelParameters> params,
          Var<BidirCameraParams> cam,
          UInt num_train_rays,
          UInt max_bounces,
          UInt max_chain_verts,
          UInt pass_seed,
          Float tri_area_pdf,
          Float light_sel_pdf) noexcept {
        const UInt tid = dispatch_id().x;
        $if(tid == 0u) { sample_counter.write(0u, 0u); };
        $if(tid >= num_train_rays) { $return(); };

        const UInt width = max(cam.window_w, 1u);
        const UInt height = max(cam.window_h, 1u);
        const UInt pixel_count = width * height;

        // Stratified pixel assignment across the image.
        UInt rng_s = pcg_hash32(tid ^ pass_seed ^ 0x6a09e667u);
        auto next_f = [&]() noexcept -> Float {
          rng_s = pcg_hash32(rng_s + 0x9e3779b9u);
          return cast<float>(rng_s & 0x00ffffffu) * (1.0f / 16777216.0f);
        };
        auto next_f2 = [&]() noexcept -> Float2 {
          return make_float2(next_f(), next_f());
        };
        auto next_f3 = [&]() noexcept -> Float3 {
          return make_float3(next_f(), next_f(), next_f());
        };

        UInt pix = 0u;
        $if(pixel_count <= num_train_rays) {
          pix = tid % pixel_count;
        }
        $else {
          // Evenly strided jittered sampling over all pixels.
          const UInt span = (pixel_count + num_train_rays - 1u) / num_train_rays;
          const UInt jitter = pcg_hash32(tid ^ (pass_seed * 0x27d4eb2du)) % span;
          pix = min(tid * span + jitter, pixel_count - 1u);
        };

        const UInt px = pix % width;
        const UInt py = pix / width;
        const Float2 sub_u = nrc_sample_filter_uv(filter_table, has_filter, next_f2());
        const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u);

        Var<NrcTrainChainMetaGpu> meta{};
        meta.vert_count = 0u;
        meta.has_tail_query = 0u;

        Var<NrcQueryRecordGpu> tq = nrc_make_empty_query();

        $if(!cr.valid) {
          metas.write(tid, meta);
          tail_queries.write(tid, tq);
          $return();
        };

        BidirSurfaceContext surf_ctx{scene, params, proj};
        const UInt chain_base = tid * kMaxChainVerts;

        Float3 ray_o = cr.origin;
        Float3 ray_d = cr.dir;
        UInt prev_inst = kInvalidId;
        UInt prev_prim = kInvalidId;
        Float prev_bsdf_pdf = 0.0f;
        Bool prev_was_delta = true;

        UInt cur_vert_idx = kInvalidId;
        UInt chain_len = 0u;
        Float3 pending_beta = make_float3(1.0f);
        Float3 pending_emit = make_float3(0.0f);

        UInt bounce = 0u;
        $while(bounce <= max_bounces) {
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          const auto hit = bidir_trace_closest(scene, ray, prev_inst, prev_prim);
          const Bool hit_miss = hit->miss();
          const Float hit_t = select(hit->committed_ray_t, kInfDist, hit_miss);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, ray_o, ray_d, hit_t);

          $if(al_hit.valid) {
            Float mis_w = 1.0f;
            $if(!prev_was_delta & (bounce > 0u)) {
              const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
              const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
              mis_w = nrc_mis_weight(prev_bsdf_pdf, l_pdf_w);
            };
            pending_emit += sanitize_radiance(pending_beta * al_hit.Le * mis_w);
            $if(cur_vert_idx != kInvalidId) {
              auto v = chains.read(chain_base + cur_vert_idx);
              v.edge_emit = sanitize_radiance(pending_emit);
              v.edge_beta = make_float3(0.0f);
              chains.write(chain_base + cur_vert_idx, v);
              cur_vert_idx = kInvalidId;
            };
            $break;
          };

          $if(hit_miss) {
            if (light_meta.has_background) {
              const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, ray_d);
              Float mis_w = 1.0f;
              $if(!prev_was_delta & (bounce > 0u) & (light_meta.has_env_in_dist != 0u)) {
                const Float l_pdf_w = max(light_sel_pdf, 0.0f) * kInv4Pi;
                mis_w = select(1.0f, nrc_mis_weight(prev_bsdf_pdf, l_pdf_w), l_pdf_w > 0.0f);
              };
              pending_emit += sanitize_radiance(pending_beta * env_L * mis_w);
            }
            $if(cur_vert_idx != kInvalidId) {
              auto v = chains.read(chain_base + cur_vert_idx);
              v.edge_emit = sanitize_radiance(pending_emit);
              v.edge_beta = make_float3(0.0f);
              chains.write(chain_base + cur_vert_idx, v);
              cur_vert_idx = kInvalidId;
            };
            $break;
          };

          Bool keep_going = false;
          Float3 next_o = make_float3(0.0f);
          Float3 next_d = make_float3(0.0f);
          UInt next_inst = hit.inst;
          UInt next_prim = hit.prim;
          Float next_pdf = 0.0f;
          Bool next_delta = false;

          bidir_with_ray_hit_svm(
              scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit_t,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &transforms,
                  const cycles_svm::TriangleVertices &verts,
                  const cycles_svm::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                const Float3 wi = -ray_d;

                // Surface emission contribution to previous chain edge.
                const Float3 em = bidir_shader_emission_radiance(sd);
                $if(!is_black(em)) {
                  Float mis_w = 1.0f;
                  $if(!prev_was_delta & (bounce > 0u) & (tri_area_pdf > 0.0f)) {
                    const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                    const Float l_pdf_w = tri_area_pdf * (hit_t * hit_t) / cos_l;
                    mis_w = nrc_mis_weight(prev_bsdf_pdf, l_pdf_w);
                  };
                  pending_emit += sanitize_radiance(pending_beta * em * mis_w);
                };

                const auto feat = nrc_extract_surface_features(pool);
                $if(!feat.has_bsdf | (bounce >= max_bounces)) {
                  $if(cur_vert_idx != kInvalidId) {
                    auto v = chains.read(chain_base + cur_vert_idx);
                    v.edge_emit = sanitize_radiance(pending_emit);
                    v.edge_beta = make_float3(0.0f);
                    chains.write(chain_base + cur_vert_idx, v);
                    cur_vert_idx = kInvalidId;
                  };
                }
                $elif(!feat.is_delta_only) {
                  // Close previous rough vertex edge.
                  $if(cur_vert_idx != kInvalidId) {
                    auto v_prev = chains.read(chain_base + cur_vert_idx);
                    v_prev.edge_emit = sanitize_radiance(pending_emit);
                    v_prev.edge_beta = sanitize_radiance(pending_beta);
                    chains.write(chain_base + cur_vert_idx, v_prev);
                  };

                  // If chain reached suffix capacity, emit self-training tail query & stop!
                  $if(chain_len >= max_chain_verts) {
                    tq = nrc_pack_query(dg.p, wi, dg.ns, feat.roughness,
                                        feat.diffuse_albedo, feat.specular_albedo,
                                        make_float3(1.0f));
                    meta.has_tail_query = 1u;
                    cur_vert_idx = kInvalidId;
                  }
                  $else {
                    // Record a new rough training vertex with local NEE direct lighting.
                    const Float3 L_dir = nrc_eval_nee(
                        scene, light_meta, surf_ctx, sd, pool,
                        dg.p, dg.ng, hit.inst, hit.prim, next_f(), next_f2());

                    Var<NrcTrainVertexGpu> nv{};
                    nv.pos = dg.p;
                    nv.roughness = feat.roughness;
                    nv.wo = wi;
                    nv.valid = 1u;
                    nv.normal = dg.ns;
                    nv.diffuse_albedo = feat.diffuse_albedo;
                    nv.specular_albedo = feat.specular_albedo;
                    nv.direct_rad = L_dir;
                    nv.edge_emit = make_float3(0.0f);
                    nv.edge_beta = make_float3(0.0f);
                    chains.write(chain_base + chain_len, nv);

                    cur_vert_idx = chain_len;
                    chain_len += 1u;
                    pending_emit = make_float3(0.0f);

                    const auto bs = bidir_bsdf_sample(surf_ctx, sd, pool, next_f3(), cycles_radiance);
                    $if(bs.valid & !is_black(bs.weight)) {
                      Float rr_prob = 1.0f;
                      $if(chain_len >= 3u) {
                        rr_prob = clamp(max(max(bs.weight.x, bs.weight.y), bs.weight.z), 0.1f, 0.95f);
                      };
                      $if(next_f() < rr_prob) {
                        pending_beta = sanitize_radiance(bs.weight / rr_prob);
                        next_o = offset_ray_origin_dir(dg.p, dg.ng, bs.wo);
                        next_d = bs.wo;
                        next_pdf = bs.pdf_w;
                        next_delta = bs.is_delta;
                        keep_going = true;
                      };
                    };
                  };
                }
                $else {
                  // Pure specular/delta surface: continue chain edge through mirror/glass.
                  const auto bs = bidir_bsdf_sample(surf_ctx, sd, pool, next_f3(), cycles_radiance);
                  $if(bs.valid & !is_black(bs.weight)) {
                    pending_beta = sanitize_radiance(pending_beta * bs.weight);
                    next_o = offset_ray_origin_dir(dg.p, dg.ng, bs.wo);
                    next_d = bs.wo;
                    next_pdf = bs.pdf_w;
                    next_delta = true;
                    keep_going = true;
                  }
                  $else {
                    $if(cur_vert_idx != kInvalidId) {
                      auto v = chains.read(chain_base + cur_vert_idx);
                      v.edge_emit = sanitize_radiance(pending_emit);
                      v.edge_beta = make_float3(0.0f);
                      chains.write(chain_base + cur_vert_idx, v);
                      cur_vert_idx = kInvalidId;
                    };
                  };
                };
              });

          $if(!keep_going) { $break; };
          ray_o = next_o;
          ray_d = next_d;
          prev_inst = next_inst;
          prev_prim = next_prim;
          prev_bsdf_pdf = next_pdf;
          prev_was_delta = next_delta;
          bounce += 1u;
        };

        // Flush any open edge emission if loop terminated at max_bounces.
        $if(cur_vert_idx != kInvalidId) {
          auto v = chains.read(chain_base + cur_vert_idx);
          v.edge_emit = sanitize_radiance(pending_emit);
          v.edge_beta = make_float3(0.0f);
          chains.write(chain_base + cur_vert_idx, v);
        };

        meta.vert_count = chain_len;
        metas.write(tid, meta);
        tail_queries.write(tid, tq);
      };
      k.function()->set_name("nrc_trace_train_paths");
      _trace_train_k = std::make_unique<TraceTrainShader>(
          dev.compile(k, option));
    }
  }

  template<typename Destination>
  auto record_prefix(PathCoroutineCutPolicy cuts) const {
    return [scene = _scene, light_meta = _light_meta, proj = _camera_projection, cuts](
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
        UInt rng_s = pcg_hash32(key.path_input(pass_seed));
        auto next_f = [&]() noexcept -> Float {
          rng_s = pcg_hash32(rng_s + 0x9e3779b9u);
          return cast<float>(rng_s & 0x00ffffffu) * (1.0f / 16777216.0f);
        };
        auto next_f2 = [&]() noexcept -> Float2 {
          return make_float2(next_f(), next_f());
        };
        auto next_f3 = [&]() noexcept -> Float3 {
          return make_float3(next_f(), next_f(), next_f());
        };

        const Float2 u_aa = nrc_r2_2d(key.filter_input(params.seed), pass_id);
        const Float2 sub_u = nrc_sample_filter_uv(filter_table, has_filter, u_aa);
        const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u);

        Destination destination;
        Float3 L = make_float3(0.0f);
        Float bg_alpha = 0.0f;
        Float4 aux_n = make_float4(0.0f);
        Float4 aux_a = make_float4(0.0f);

        $if(!cr.valid) {
          destination.finish(target, pass_rad, pass_normal, pass_albedo, pid,
                             make_float4(0.0f, 0.0f, 0.0f, 1.0f), aux_n, aux_a, write_aux);
          $return();
        };

        BidirSurfaceContext surf_ctx{scene, params, proj};

        Float3 ray_o = cr.origin;
        Float3 ray_d = cr.dir;
        Float3 beta = make_float3(1.0f);
        UInt prev_inst = kInvalidId;
        UInt prev_prim = kInvalidId;
        Float prev_bsdf_pdf = 0.0f;
        Bool prev_was_delta = true;

        UInt bounce = 0u;
        $while(bounce <= max_bounces) {
          suspend_before_closest_intersection(cuts, false, Bool{false});
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          const auto hit = bidir_trace_closest(scene, ray, prev_inst, prev_prim);
          const Bool hit_miss = hit->miss();
          const Float hit_t = select(hit->committed_ray_t, kInfDist, hit_miss);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, ray_o, ray_d, hit_t);

          $if(al_hit.valid) {
            Float mis_w = 1.0f;
            $if(!prev_was_delta & (bounce > 0u)) {
              const Float cos_l = max(abs(dot(al_hit.ng, -ray_d)), 1.0e-6f);
              const Float l_pdf_w = al_hit.pdf_pos * (al_hit.t * al_hit.t) / cos_l;
              mis_w = nrc_mis_weight(prev_bsdf_pdf, l_pdf_w);
            };
            L += sanitize_radiance(beta * al_hit.Le * mis_w);
            $break;
          };

          $if(hit_miss) {
            $if((bounce == 0u) & (params.transparent_background != 0u)) {
              bg_alpha = 1.0f;
            }
            $else {
              if (light_meta.has_background) {
                const Float3 env_L = bidir_eval_env_radiance(scene, light_meta, ray_d);
                Float mis_w = 1.0f;
                $if(!prev_was_delta & (bounce > 0u) & (light_meta.has_env_in_dist != 0u)) {
                  const Float l_pdf_w = max(light_sel_pdf, 0.0f) * kInv4Pi;
                  mis_w = select(1.0f, nrc_mis_weight(prev_bsdf_pdf, l_pdf_w), l_pdf_w > 0.0f);
                };
                L += sanitize_radiance(beta * env_L * mis_w);
              }
            };
            $break;
          };

          Bool keep_going = false;
          Float3 next_o = make_float3(0.0f);
          Float3 next_d = make_float3(0.0f);
          UInt next_inst = hit.inst;
          UInt next_prim = hit.prim;
          Float next_pdf = 0.0f;
          Bool next_delta = false;

          bidir_with_ray_hit_svm(
              scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit_t,
              [&](cycles_svm::ShaderData &sd,
                  const cycles_svm::ClosurePool &pool,
                  const cycles_svm::TransformState &transforms,
                  const cycles_svm::TriangleVertices &verts,
                  const cycles_svm::TriangleNormals &norms,
                  Bool backfacing) noexcept {
                const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                const Float3 wi = -ray_d;
                const auto feat = nrc_extract_surface_features<
                    std::is_same_v<Destination, CachedPrefix>>(pool);

                $if((bounce == 0u) & (write_aux != 0u)) {
                  aux_n = make_float4(dg.ns, 1.0f);
                  aux_a = make_float4(feat.diffuse_albedo + feat.specular_albedo, 1.0f);
                };

                // Direct surface emission (always evaluated analytically, never cached).
                const Float3 em = bidir_shader_emission_radiance(sd);
                $if(!is_black(em)) {
                  Float mis_w = 1.0f;
                  $if(!prev_was_delta & (bounce > 0u) & (tri_area_pdf > 0.0f)) {
                    const Float cos_l = max(abs(dot(dg.ng, wi)), 1.0e-6f);
                    const Float l_pdf_w = tri_area_pdf * (hit_t * hit_t) / cos_l;
                    mis_w = nrc_mis_weight(prev_bsdf_pdf, l_pdf_w);
                  };
                  L += sanitize_radiance(beta * em * mis_w);
                };

                $if(feat.has_bsdf & (bounce < max_bounces)) {
                  const auto nee = [&] {
                    const Float3 L_nee = nrc_eval_nee(
                        scene, light_meta, surf_ctx, sd, pool,
                        dg.p, dg.ng, hit.inst, hit.prim, next_f(), next_f2());
                    L += sanitize_radiance(beta * L_nee);
                  };
                  const auto scatter = [&] {
                    const auto bs = bidir_bsdf_sample(surf_ctx, sd, pool, next_f3(), cycles_radiance);
                    $if(bs.valid & !is_black(bs.weight)) {
                      beta = sanitize_radiance(beta * bs.weight);
                      Float rr_prob = 1.0f;
                      $if(bounce >= 3u) {
                        rr_prob = clamp(max(max(beta.x, beta.y), beta.z), 0.05f, 0.95f);
                      };
                      $if(next_f() < rr_prob) {
                        beta = sanitize_radiance(beta / rr_prob);
                        next_o = offset_ray_origin_dir(dg.p, dg.ng, bs.wo);
                        next_d = bs.wo;
                        next_pdf = bs.pdf_w;
                        next_delta = bs.is_delta;
                        keep_going = true;
                      };
                    };
                  };
                  if constexpr (std::is_same_v<Destination, DirectFilm>) {
                    destination.surface(feat, nee, scatter);
                  } else {
                    destination.surface(feat, nee, scatter, nrc_mode, cache_ready,
                                        area_spread_c, bounce, hit_t, prev_was_delta,
                                        prev_bsdf_pdf, dg.p, wi, dg.ns, beta);
                  }
                };
              });

          $if(!keep_going) { $break; };
          ray_o = next_o;
          ray_d = next_d;
          prev_inst = next_inst;
          prev_prim = next_prim;
          prev_bsdf_pdf = next_pdf;
          prev_was_delta = next_delta;
          bounce += 1u;
        };

        destination.finish(target, pass_rad, pass_normal, pass_albedo, pid,
                           make_float4(sanitize_radiance(L), bg_alpha), aux_n, aux_a,
                           write_aux);
      };
  }

  void compile_kernels(const PathKernelExecutorConfig &exec_cfg) {
    auto &dev = _scene->device;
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
      compile_training(make_opt("nrc_trace_train_paths"));
      auto prefix = exec_cfg;
      if (!scheduler::uses_staged_subpath(prefix.scheduler)) {
        prefix.shader_option = make_opt("nrc_trace_render_paths");
      }
      _cached.compile(dev, [this](PathCoroutineCutPolicy cuts) {
                        return record_prefix<CachedPrefix>(cuts);
                      },
                      "nrc_trace_render_paths", prefix);
    } else {
      _direct.compile(dev, [this](PathCoroutineCutPolicy cuts) {
                        return record_prefix<DirectFilm>(cuts);
                      },
                      "nrc_direct", exec_cfg);
    }
  }

  using TraceTrainShader = Shader1D<
      Buffer<NrcTrainVertexGpu>,
      Buffer<NrcTrainChainMetaGpu>,
      Buffer<NrcQueryRecordGpu>,
      Buffer<luisa::uint>,
      Buffer<float>,
      luisa::uint,
      RenderKernelParameters,
      BidirCameraParams,
      luisa::uint,
      luisa::uint,
      luisa::uint,
      luisa::uint,
      float,
      float>;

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

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;

  std::unique_ptr<NrcPass> _pass;
  std::uint32_t _frame_counter{0u};
  Buffer<float> _dummy_filter;
  Buffer<luisa::float4> _dummy_aux;

  std::unique_ptr<TraceTrainShader> _trace_train_k;
  RenderProgram<NrcQueryRecordGpu> _cached;
  RenderProgram<luisa::uint> _direct;
};

class NrcIntegratorInstance final : public IntegratorInstance {
private:
  contract::IntegratorConfig _config;

public:
  explicit NrcIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override {
    return "nrc";
  }

  [[nodiscard]] const contract::IntegratorConfig &
  config() const noexcept override {
    return _config;
  }

  [[nodiscard]] IntegratorCapabilities capabilities() const noexcept override {
    return IntegratorCapabilities{
        .supports_direct_light_queue = false,
        .supports_caustics_queue = false,
        .supports_surface_sorting = false,
        .supports_volume_guiding = false,
        .uses_cycles_stage_partition = false};
  }

  void emit_sample(const PathKernelConfig &,
                   PathSampleContext &,
                   PathCoroutineCutPolicy,
                   const SampleCompleteHandler &) const noexcept override {
    // Executed via CustomIntegratorRunner.
  }

  [[nodiscard]] std::shared_ptr<CustomIntegratorRunner> create_custom_runner(
      const PathKernelConfig &config,
      const PathKernelExecutorConfig &executor_config) const override {
    return std::make_shared<NrcRunner>(config, executor_config, _config);
  }
};

class NrcIntegratorPlugin final : public IntegratorPlugin, public RenderMemoryProvider {
public:
  [[nodiscard]] bool uses_wavefront_frames(
      const contract::IntegratorConfig &, LuisaPathScheduler schedule) const noexcept override {
    return scheduler::uses_staged_subpath(schedule);
  }

  [[nodiscard]] core::RenderMemoryPlan
  plan_render_memory(const RenderMemoryRequest &request) const noexcept override {
    return nrc::cold_plan(request);
  }

  [[nodiscard]] std::string_view name() const noexcept override {
    return "nrc";
  }

  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<NrcIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin>
make_nrc_integrator_plugin() noexcept {
  return std::make_shared<NrcIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
