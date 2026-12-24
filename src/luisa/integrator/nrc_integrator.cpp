#include "../passes/nrc/nrc_network.h"
#include "../passes/nrc/nrc_network_coop.h"

#include "../transport/bidir_light.h"
#include "../transport/bidir_surface.h"
#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"
#include "../path_tracer_light_tree.h"

#include <psycles/luisa/integrator.h>
#include <psycles/luisa/pixel_filter.h>
#include <psycles/sampling/pixel_filter.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;
using namespace nrc;

// Cranley-Patterson rotated R2 low-discrepancy 2D sequence (Roberts 2018)
// for stratified subpixel anti-aliasing across progressive passes.
[[nodiscard]] inline Float2 nrc_r2_2d(UInt seed, UInt pix, UInt pass_id, std::uint32_t salt) noexcept {
  const UInt h0 = pcg_hash32(pix ^ (seed * 0x9e3779b9u) ^ salt);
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

class NrcRunner final : public CustomIntegratorRunner {
public:
  NrcRunner(const PathKernelConfig &config,
            const PathKernelExecutorConfig &exec_cfg,
            contract::IntegratorConfig int_cfg)
      : _scene{config.scene},
        _camera_projection{config.camera_projection},
        _enable_cache{exec_cfg.shader_option.enable_cache},
        _int_cfg{std::move(int_cfg)},
        _light_meta{build_bidir_light_meta(*config.scene)} {
    _hash_log2 = std::clamp(_int_cfg.nrc_hash_table_log2, 10u, 18u);
    _hash_table_size = 1u << _hash_log2;
    _hash_entry_count = kHashLevels * _hash_table_size;
    _hash_param_count = _hash_entry_count * kHashFeatures;
    _grid_params = make_grid_params(_light_meta, _hash_log2);
    // Use hardware FP16 Tensor Core MLP via VK_NV_cooperative_vector when supported
    // (bit 0x200u in nrc_mode explicitly forces portable FP32 fallback for A/B profiling).
    _use_coop_vec = ((_int_cfg.nrc_mode & 0x200u) == 0u) &&
                    nrc_device_supports_coop_vec_f16(_scene->device);
    compile_kernels();
  }

  void render(Stream &stream,
              const PathKernelDispatch &dispatch,
              bool is_first_batch) override {
    const std::uint32_t width = std::max(dispatch.width, 1u);
    const std::uint32_t height = std::max(dispatch.height, 1u);
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_bounces = std::clamp(dispatch.parameters.max_bounces, 1u, 32u);
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const bool is_cpu = (_scene->device.backend_name() == "fallback");

    // Refresh dynamic light/scene parameters across frames (e.g. animation advance_frame).
    _light_meta = build_bidir_light_meta(*_scene);

    const std::uint32_t default_train_rays = is_cpu ? 1024u : kMaxTrainRays;
    const std::uint32_t num_train_rays = std::min(default_train_rays, std::max(pixel_count, 256u));
    const std::uint32_t batch_size = std::clamp(
        _int_cfg.nrc_train_batch_size,
        64u,
        is_cpu ? 1024u : 8192u);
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

    ensure_buffers(stream, pixel_count, num_train_rays, batch_size);

    // Initialize or reset network weights on cold start (or when weight persistence is disabled).
    if (!_weights_initialized || (is_first_batch && !persist_weights)) {
      reset_weights(stream, dispatch.parameters.seed);
    }

    if (is_first_batch) {
      ++_frame_counter;
    }

    const PixelWindow win{.x = 0u, .y = 0u, .width = width, .height = height};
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

    const auto round_block = [](std::uint32_t n) noexcept -> std::uint32_t {
      return ((std::max(n, 1u) + kNrcBlockSize - 1u) / kNrcBlockSize) * kNrcBlockSize;
    };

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
      if (nrc_mode != 2u) {
        // On cold start (_train_step == 0), split warmup across fresh training
        // ray traces so the network never overfits to a single noisy MC batch
        // and self-training bootstraps multi-bounce GI before pass 0 renders.
        const std::uint32_t total_steps =
            (_train_step == 0u) ? std::max(warmup_steps, steps_per_pass) : steps_per_pass;
        const std::uint32_t trace_rounds =
            (_train_step == 0u && total_steps >= 4u)
                ? std::min<std::uint32_t>(4u, total_steps / 2u)
                : 1u;

        for (std::uint32_t round_i = 0u; round_i < trace_rounds; ++round_i) {
          const std::uint32_t round_seed =
              host_pcg_hash32(pass_seed ^ (round_i * 0x517cc1b7u));

          const double t0 = enable_profile ? stamp() : 0.0;
          stream << (*_trace_train_k)(
                        _train_chains, _chain_metas, _tail_queries, _sample_counter,
                        filter_view, has_filter ? 1u : 0u,
                        dispatch.parameters, cam_params,
                        num_train_rays, max_bounces, train_suffix_bounces,
                        round_seed, tri_area_pdf, light_sel_pdf)
                        .dispatch(num_train_rays);
          const double t1 = enable_profile ? stamp() : 0.0;
          if (enable_profile) prof_trace_train_ms += t1 - t0;

          const std::uint32_t enable_st = (self_training && _train_step > 0u) ? 1u : 0u;
          if (_use_coop_vec) {
            stream << (*_coop_kernels.finalize_train_k)(
                          _train_chains, _chain_metas, _tail_queries,
                          _train_samples, _sample_counter,
                          _hash_weights_ema, _mlp_ema_f16,
                          _grid_params, num_train_rays, kMaxTrainSamples, enable_st)
                          .dispatch(round_block(num_train_rays));
          } else {
            stream << (*_net_kernels.finalize_train_k)(
                          _train_chains, _chain_metas, _tail_queries,
                          _train_samples, _sample_counter,
                          _hash_weights_ema, _mlp_weights_ema,
                          _grid_params, num_train_rays, kMaxTrainSamples, enable_st)
                          .dispatch(round_block(num_train_rays));
          }
          const double t2 = enable_profile ? stamp() : 0.0;
          if (enable_profile) prof_finalize_ms += t2 - t1;

          const std::uint32_t steps_this_round =
              (round_i + 1u == trace_rounds)
                  ? (total_steps - round_i * (total_steps / trace_rounds))
                  : (total_steps / trace_rounds);

          for (std::uint32_t step_i = 0u; step_i < steps_this_round; ++step_i) {
            ++_train_step;
            ++prof_train_steps_total;
            const std::uint32_t batch_seed =
                host_pcg_hash32(round_seed ^ static_cast<std::uint32_t>(_train_step * 0x27d4eb2du));

            const double ts0 = enable_profile ? stamp() : 0.0;
            if (_use_coop_vec) {
              stream << (*_coop_kernels.train_fwd_bwd_k)(
                            _train_samples, _sample_counter,
                            _hash_weights, _mlp_train_f16, _mlp_train_t_f16,
                            _mlp_grad_bb, _hash_grad,
                            _grid_params, batch_size, batch_seed)
                            .dispatch(round_block(batch_size));
            } else {
              stream << (*_net_kernels.train_fwd_bwd_k)(
                            _train_samples, _sample_counter,
                            _hash_weights, _mlp_weights, _hash_grad,
                            _act_x, _act_h0, _act_h1, _act_h2,
                            _del_0, _del_1, _del_2, _del_3,
                            _grid_params, batch_size, batch_seed)
                            .dispatch(round_block(batch_size));
            }
            const double ts1 = enable_profile ? stamp() : 0.0;
            if (enable_profile) prof_train_fwdbwd_ms += ts1 - ts0;

            const auto mlp_adam =
                make_adam_params(_train_step, lr, ema_decay, 1.0e-8f, 1.0e-6f);
            if (_use_coop_vec) {
              stream << (*_coop_kernels.train_mlp_adam_k)(
                            _mlp_weights, _mlp_weights_ema, _mlp_m, _mlp_v,
                            _mlp_grad_bb, _mlp_train_f16, _mlp_train_t_f16, _mlp_ema_f16,
                            _sample_counter, mlp_adam, batch_size)
                            .dispatch(round_block(kMlpParamCount));
            } else {
              stream << (*_net_kernels.train_mlp_grad_splitk_k)(
                            _mlp_grad_partial,
                            _act_x, _act_h0, _act_h1, _act_h2,
                            _del_0, _del_1, _del_2, _del_3,
                            _sample_counter, batch_size)
                            .dispatch(kMlpGradSplitK * kMlpParamStride);
              stream << (*_net_kernels.train_mlp_adam_reduce_k)(
                            _mlp_weights, _mlp_weights_ema, _mlp_m, _mlp_v,
                            _mlp_grad_partial, _sample_counter, mlp_adam, batch_size)
                            .dispatch(round_block(kMlpParamCount));
            }
            const double ts2 = enable_profile ? stamp() : 0.0;
            if (enable_profile) prof_train_mlp_adam_ms += ts2 - ts1;

            const auto hash_adam =
                make_adam_params(_train_step, lr, ema_decay, 1.0e-10f, 0.0f);
            stream << (*_net_kernels.train_hash_adam_k)(
                          _hash_weights, _hash_weights_ema, _hash_m, _hash_v, _hash_grad,
                          _sample_counter, hash_adam, _hash_entry_count, batch_size)
                          .dispatch(round_block(_hash_entry_count));
            const double ts3 = enable_profile ? stamp() : 0.0;
            if (enable_profile) prof_train_hash_adam_ms += ts3 - ts2;
          }
        }
      }

      // -------------------------------------------------------------------
      // Phase 2: Trace render paths (with area-spread early termination)
      // -------------------------------------------------------------------
      const double tr0 = enable_profile ? stamp() : 0.0;
      const std::uint32_t cache_ready = (_train_step > 0u) ? 1u : 0u;
      stream << (*_trace_render_k)(
                    _render_queries, _pass_rad, _pass_normal, _pass_albedo,
                    filter_view, has_filter ? 1u : 0u,
                    dispatch.parameters, cam_params,
                    pixel_count, max_bounces, pass_seed, pass_id,
                    area_spread_c, nrc_mode, cache_ready, write_aux,
                    tri_area_pdf, light_sel_pdf)
                    .dispatch(pixel_count);
      const double tr1 = enable_profile ? stamp() : 0.0;
      if (enable_profile) prof_trace_render_ms += tr1 - tr0;

      // -------------------------------------------------------------------
      // Phase 3: Evaluate EMA HashGrid + MLP cache queries & accumulate film
      // -------------------------------------------------------------------
      if (_use_coop_vec) {
        stream << (*_coop_kernels.eval_queries_k)(
                      _render_queries, _pass_rad, _pass_normal, _pass_albedo,
                      _hash_weights_ema, _mlp_ema_f16,
                      dispatch.combined, normal_view, albedo_view, dispatch.sample_count,
                      _grid_params, pixel_count, write_aux)
                      .dispatch(round_block(pixel_count));
      } else {
        stream << (*_net_kernels.eval_queries_k)(
                      _render_queries, _pass_rad, _pass_normal, _pass_albedo,
                      _hash_weights_ema, _mlp_weights_ema,
                      dispatch.combined, normal_view, albedo_view, dispatch.sample_count,
                      _grid_params, pixel_count, write_aux)
                      .dispatch(round_block(pixel_count));
      }
      const double tr2 = enable_profile ? stamp() : 0.0;
      if (enable_profile) prof_eval_queries_ms += tr2 - tr1;
    }

    if (enable_profile) {
      const double tot = prof_trace_train_ms + prof_finalize_ms + prof_train_fwdbwd_ms +
                         prof_train_mlp_adam_ms + prof_train_hash_adam_ms +
                         prof_trace_render_ms + prof_eval_queries_ms;
      std::printf(
          "PSYCLES_NRC_PROFILE_JSON: {\"coop_vec\":%s,\"spp\":%u,\"pixels\":%u,\"train_rays\":%u,"
          "\"train_steps\":%u,\"batch_size\":%u,"
          "\"trace_train_ms\":%.3f,\"finalize_train_ms\":%.3f,"
          "\"train_fwdbwd_ms\":%.3f,\"train_mlp_adam_ms\":%.3f,\"train_hash_adam_ms\":%.3f,"
          "\"trace_render_ms\":%.3f,\"eval_queries_ms\":%.3f,\"total_ms\":%.3f}\n",
          _use_coop_vec ? "true" : "false",
          total_samples, pixel_count, num_train_rays, prof_train_steps_total, batch_size,
          prof_trace_train_ms, prof_finalize_ms, prof_train_fwdbwd_ms,
          prof_train_mlp_adam_ms, prof_train_hash_adam_ms,
          prof_trace_render_ms, prof_eval_queries_ms, tot);
      std::fflush(stdout);
    }
  }

private:
  void ensure_buffers(Stream &stream,
                      std::uint32_t pixel_count,
                      std::uint32_t num_train_rays,
                      std::uint32_t batch_size) {
    auto &dev = _scene->device;

    if (!_dummy_filter) {
      _dummy_filter = dev.create_buffer<float>(sampling::pixel_filter_table_size);
      std::vector<float> zeros(sampling::pixel_filter_table_size, 0.0f);
      stream << _dummy_filter.copy_from(zeros.data());
    }
    if (!_dummy_aux) {
      _dummy_aux = dev.create_buffer<luisa::float4>(1u);
      const luisa::float4 z = luisa::make_float4(0.0f);
      stream << _dummy_aux.copy_from(&z);
    }
    if (!_sample_counter) {
      _sample_counter = dev.create_buffer<luisa::uint>(1u);
    }

    // Network parameter buffers (allocated once per runner).
    if (!_hash_weights || _hash_weights.size() != _hash_entry_count) {
      _hash_weights = dev.create_buffer<luisa::float2>(_hash_entry_count);
      _hash_weights_ema = dev.create_buffer<luisa::half2>(_hash_entry_count);
      _hash_m = dev.create_buffer<luisa::float2>(_hash_entry_count);
      _hash_v = dev.create_buffer<luisa::float2>(_hash_entry_count);
      _hash_grad = dev.create_buffer<float>(_hash_param_count);
      _weights_initialized = false;
    }
    if (!_mlp_weights) {
      _mlp_weights = dev.create_buffer<float>(kMlpParamCount);
      _mlp_weights_ema = dev.create_buffer<float>(kMlpParamCount);
      _mlp_m = dev.create_buffer<float>(kMlpParamCount);
      _mlp_v = dev.create_buffer<float>(kMlpParamCount);
      if (_use_coop_vec) {
        _mlp_train_f16 = dev.create_byte_buffer(kCoopF16TotalBytes);
        _mlp_train_t_f16 = dev.create_byte_buffer(kCoopF16TTotalBytes);
        _mlp_ema_f16 = dev.create_byte_buffer(kCoopF16TotalBytes);
        _mlp_grad_bb = dev.create_byte_buffer(kCoopGradTotalBytes);
      } else {
        _mlp_grad_partial = dev.create_buffer<float>(kMlpGradSplitK * kMlpParamCount);
      }
      _weights_initialized = false;
    }
    if (!_train_samples) {
      _train_samples = dev.create_buffer<NrcTrainSampleGpu>(kMaxTrainSamples);
    }

    // Per-pass render pixel buffers.
    if (_alloc_pixels < pixel_count) {
      _alloc_pixels = pixel_count;
      _render_queries = dev.create_buffer<NrcQueryRecordGpu>(pixel_count);
      _pass_rad = dev.create_buffer<luisa::float4>(pixel_count);
      _pass_normal = dev.create_buffer<luisa::float4>(pixel_count);
      _pass_albedo = dev.create_buffer<luisa::float4>(pixel_count);
    }

    // Per-pass training ray chain buffers.
    if (_alloc_train_rays < num_train_rays) {
      _alloc_train_rays = num_train_rays;
      _train_chains = dev.create_buffer<NrcTrainVertexGpu>(num_train_rays * kMaxChainVerts);
      _chain_metas = dev.create_buffer<NrcTrainChainMetaGpu>(num_train_rays);
      _tail_queries = dev.create_buffer<NrcQueryRecordGpu>(num_train_rays);
    }

    // Mini-batch activation & delta scratch buffers (not needed on CoopVector path!).
    if (!_use_coop_vec && _alloc_batch_size < batch_size) {
      _alloc_batch_size = batch_size;
      _act_x = dev.create_buffer<float>(batch_size * kInputDim);
      _act_h0 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _act_h1 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _act_h2 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_0 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_1 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_2 = dev.create_buffer<float>(batch_size * kHiddenDim);
      _del_3 = dev.create_buffer<float>(batch_size * kOutputDim);
    }
  }

  void reset_weights(Stream &stream, std::uint32_t seed) {
    std::vector<float> hash_init_f;
    std::vector<float> mlp_init;
    init_nrc_weights_host(hash_init_f, mlp_init, _hash_table_size, seed);

    std::vector<luisa::float2> hash_init_f2(_hash_entry_count);
    std::vector<luisa::half2> hash_init_h2(_hash_entry_count);
    for (std::uint32_t i = 0u; i < _hash_entry_count; ++i) {
      const float a = hash_init_f[i * 2u + 0u];
      const float b = hash_init_f[i * 2u + 1u];
      hash_init_f2[i] = luisa::make_float2(a, b);
      hash_init_h2[i] = luisa::make_half2(static_cast<luisa::half>(a),
                                          static_cast<luisa::half>(b));
    }

    std::vector<luisa::float2> hash_zeros_f2(_hash_entry_count, luisa::make_float2(0.0f));
    std::vector<float> hash_grad_zeros(_hash_param_count, 0.0f);
    std::vector<float> mlp_zeros(kMlpParamCount, 0.0f);

    stream << _hash_weights.copy_from(hash_init_f2.data())
           << _hash_weights_ema.copy_from(hash_init_h2.data())
           << _hash_m.copy_from(hash_zeros_f2.data())
           << _hash_v.copy_from(hash_zeros_f2.data())
           << _hash_grad.copy_from(hash_grad_zeros.data())
           << _mlp_weights.copy_from(mlp_init.data())
           << _mlp_weights_ema.copy_from(mlp_init.data())
           << _mlp_m.copy_from(mlp_zeros.data())
           << _mlp_v.copy_from(mlp_zeros.data());

    if (_use_coop_vec) {
      std::vector<std::uint8_t> f16_fwd;
      std::vector<std::uint8_t> f16_trans;
      pack_mlp_weights_coop_host(mlp_init, f16_fwd, f16_trans);
      std::vector<std::uint8_t> grad_zeros(kCoopGradTotalBytes, 0u);
      stream << _mlp_train_f16.copy_from(f16_fwd.data())
             << _mlp_ema_f16.copy_from(f16_fwd.data())
             << _mlp_train_t_f16.copy_from(f16_trans.data())
             << _mlp_grad_bb.copy_from(grad_zeros.data())
             << synchronize();
    } else {
      stream << synchronize();
    }

    _train_step = 0u;
    _weights_initialized = true;
  }

  void compile_kernels() {
    auto &dev = _scene->device;
    if (_use_coop_vec) {
      compile_nrc_hash_adam_kernel(dev, _enable_cache, _net_kernels.train_hash_adam_k);
      compile_nrc_coop_network_kernels(dev, _enable_cache, _coop_kernels);
    } else {
      compile_nrc_network_kernels(dev, _enable_cache, _net_kernels);
    }

    const auto scene = _scene;
    const auto light_meta = _light_meta;
    const auto proj = _camera_projection;
    const auto make_opt = [&](const char *name) {
      ShaderOption opt{};
      opt.enable_fast_math = true;
      opt.enable_cache = _enable_cache;
      opt.name = name;
      return opt;
    };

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
          dev.compile(k, make_opt("nrc_trace_train_paths")));
    }

    // -----------------------------------------------------------------------
    // Path Kernel B: nrc_trace_render_paths (Area-spread NRC termination)
    // -----------------------------------------------------------------------
    {
      Kernel1D k = [scene, light_meta, proj](
          BufferVar<NrcQueryRecordGpu> queries,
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

        UInt rng_s = pcg_hash32(pid ^ pass_seed ^ 0xbb67ae85u);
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

        const Float2 u_aa = nrc_r2_2d(params.seed, pid, pass_id, 0x13579bdfu);
        const Float2 sub_u = nrc_sample_filter_uv(filter_table, has_filter, u_aa);
        const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u);

        Var<NrcQueryRecordGpu> query = nrc_make_empty_query();
        Float3 L = make_float3(0.0f);
        Float bg_alpha = 0.0f;
        Float4 aux_n = make_float4(0.0f);
        Float4 aux_a = make_float4(0.0f);

        $if(!cr.valid) {
          queries.write(pid, query);
          pass_rad.write(pid, make_float4(0.0f, 0.0f, 0.0f, 1.0f));
          $if(write_aux != 0u) {
            pass_normal.write(pid, aux_n);
            pass_albedo.write(pid, aux_a);
          };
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

        Float primary_area = 0.0f;
        Float spread_lin = 0.0f;
        Bool seen_rough = false;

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
                const auto feat = nrc_extract_surface_features(pool);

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
                  // Update Muller et al. 2021 Eq. 3 path area-spread heuristic.
                  const Float cos_i = max(abs(dot(dg.ns, wi)), 0.05f);
                  $if(bounce == 0u) {
                    primary_area = (hit_t * hit_t) / (4.0f * kPi * cos_i);
                  }
                  $elif(!prev_was_delta) {
                    spread_lin += sqrt((hit_t * hit_t) / (max(prev_bsdf_pdf, 1.0e-4f) * cos_i));
                  };

                  // Check whether to terminate this path into the Neural Radiance Cache.
                  const Bool spread_triggered =
                      seen_rough & ((spread_lin * spread_lin) > (area_spread_c * primary_area));
                  const Bool want_query =
                      (cache_ready != 0u) & !feat.is_delta_only &
                      select(
                          select(Bool{false}, Bool{true}, nrc_mode == 1u),
                          spread_triggered,
                          nrc_mode == 0u);

                  $if(want_query) {
                    query = nrc_pack_query(dg.p, wi, dg.ns, feat.roughness,
                                           feat.diffuse_albedo, feat.specular_albedo,
                                           sanitize_radiance(beta));
                  }
                  $else {
                    // Not terminating yet: evaluate NEE (on non-delta surfaces) and scatter.
                    $if(!feat.is_delta_only) {
                      const Float3 L_nee = nrc_eval_nee(
                          scene, light_meta, surf_ctx, sd, pool,
                          dg.p, dg.ng, hit.inst, hit.prim, next_f(), next_f2());
                      L += sanitize_radiance(beta * L_nee);
                      seen_rough = true;
                    };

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

        queries.write(pid, query);
        pass_rad.write(pid, make_float4(sanitize_radiance(L), bg_alpha));
        $if(write_aux != 0u) {
          pass_normal.write(pid, aux_n);
          pass_albedo.write(pid, aux_a);
        };
      };
      k.function()->set_name("nrc_trace_render_paths");
      _trace_render_k = std::make_unique<TraceRenderShader>(
          dev.compile(k, make_opt("nrc_trace_render_paths")));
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

  using TraceRenderShader = Shader1D<
      Buffer<NrcQueryRecordGpu>,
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

  std::uint32_t _hash_log2{15u};
  std::uint32_t _hash_table_size{32768u};
  std::uint32_t _hash_entry_count{0u};
  std::uint32_t _hash_param_count{0u};
  NrcGridParamsGpu _grid_params{};

  bool _use_coop_vec{false};
  bool _weights_initialized{false};
  std::uint64_t _train_step{0u};
  std::uint32_t _frame_counter{0u};

  std::uint32_t _alloc_pixels{0u};
  std::uint32_t _alloc_train_rays{0u};
  std::uint32_t _alloc_batch_size{0u};

  // Persistent neural network & optimizer buffers (preserved across animation frames).
  Buffer<luisa::float2> _hash_weights;
  Buffer<luisa::half2> _hash_weights_ema;
  Buffer<luisa::float2> _hash_m;
  Buffer<luisa::float2> _hash_v;
  Buffer<float> _hash_grad;

  Buffer<float> _mlp_weights;
  Buffer<float> _mlp_weights_ema;
  Buffer<float> _mlp_m;
  Buffer<float> _mlp_v;
  Buffer<float> _mlp_grad_partial;
  // Hardware Tensor Core FP16/FP32 ByteBuffers (used when _use_coop_vec == true).
  ByteBuffer _mlp_train_f16;
  ByteBuffer _mlp_train_t_f16;
  ByteBuffer _mlp_ema_f16;
  ByteBuffer _mlp_grad_bb;

  // Per-pass training buffers.
  Buffer<NrcTrainVertexGpu> _train_chains;
  Buffer<NrcTrainChainMetaGpu> _chain_metas;
  Buffer<NrcQueryRecordGpu> _tail_queries;
  Buffer<NrcTrainSampleGpu> _train_samples;
  Buffer<luisa::uint> _sample_counter;

  // Mini-batch activation & delta scratch buffers.
  Buffer<float> _act_x;
  Buffer<float> _act_h0;
  Buffer<float> _act_h1;
  Buffer<float> _act_h2;
  Buffer<float> _del_0;
  Buffer<float> _del_1;
  Buffer<float> _del_2;
  Buffer<float> _del_3;

  // Per-pass rendering query & film scratch buffers.
  Buffer<NrcQueryRecordGpu> _render_queries;
  Buffer<luisa::float4> _pass_rad;
  Buffer<luisa::float4> _pass_normal;
  Buffer<luisa::float4> _pass_albedo;

  Buffer<float> _dummy_filter;
  Buffer<luisa::float4> _dummy_aux;

  NrcNetworkKernels _net_kernels;
  NrcCoopNetworkKernels _coop_kernels;
  std::unique_ptr<TraceTrainShader> _trace_train_k;
  std::unique_ptr<TraceRenderShader> _trace_render_k;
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

class NrcIntegratorPlugin final : public IntegratorPlugin {
public:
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
