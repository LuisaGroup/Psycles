#include "../transport/bidir_wavefront_connect.h"

#include "../path_kernel_builder.h"
#include "../path_kernel_executor.h"
#include "../detail/host_profiler_hook.h"

#include <psycles/luisa/integrator.h>

#include <algorithm>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;

struct BdptWalkStateGpu {
  luisa::float3 ray_o{};
  float pdf_fwd{};
  luisa::float3 ray_d{0.0f, 0.0f, 1.0f};
  luisa::uint skip_inst{kInvalidId};
  luisa::float3 beta{};
  luisa::uint skip_prim{kInvalidId};
  luisa::uint rng_state{};
  luisa::uint rng_inc{};
  luisa::uint prev_is_inf{};
  luisa::uint pad0{};
};

} // namespace
} // namespace psycles::luisa_backend::detail

LUISA_STRUCT(psycles::luisa_backend::detail::BdptWalkStateGpu,
             ray_o, pdf_fwd, ray_d, skip_inst, beta, skip_prim,
             rng_state, rng_inc, prev_is_inf, pad0){};

namespace psycles::luisa_backend::detail {
namespace {

using namespace bidir;

// Stack-local zero-SVM balance-heuristic MIS weight for CPU megakernel BDPT.
[[nodiscard]] Float bdpt_mis_weight_local(
    const BidirLightMeta &light_meta,
    const ArrayVar<BidirVertexGpu, kMaxSubpathVerts> &light_verts,
    const ArrayVar<BidirVertexGpu, kMaxSubpathVerts> &cam_verts,
    const Var<BidirVertexGpu> &sampled_end,
    UInt s,
    UInt t,
    Float pt_rev,
    Float pt_minus_rev,
    Float qs_rev,
    Float qs_minus_rev,
    Bool pt_delta,
    Bool qs_delta) noexcept {
  Float weight = 1.0f;
  $if(s + t > 2u) {
    const Var<BidirVertexGpu> pt = cam_verts[t - 1u];
    const Bool unguided_env_s0 =
        (s == 0u) & has_flag(pt, kFlagInfiniteLight) &
        (pt.prim_id == kInvalidId) & Bool{light_meta.has_env_in_dist == 0u};
    $if(!unguided_env_s0) {
      Float sum_ri = 0.0f;

      // Walk along camera subpath
      {
        Float ri = 1.0f;
        Int i = cast<int>(t) - 1;
        $while(i > 0) {
          const UInt ui = cast<luisa::uint>(i);
          const auto vi = cam_verts[ui];
          const Float fi = vi.pdf_fwd;
          const Float r_i = select(select(vi.pdf_rev, pt_minus_rev, (t >= 2u) & (ui == t - 2u)),
                                   pt_rev, ui == t - 1u);
          const Bool di = select(has_flag(vi, kFlagDelta), pt_delta, ui == t - 1u);
          ri *= bidir_remap0(r_i) / bidir_remap0(fi);

          const auto vp = cam_verts[ui - 1u];
          const Bool dp = select(has_flag(vp, kFlagDelta), pt_delta, ui - 1u == t - 1u);
          const Bool prev_forbids = (i > 1) & dp;
          $if(!di & !prev_forbids) {
            $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
              sum_ri = 1.0e20f;
              $break;
            };
            sum_ri += ri;
          };
          i -= 1;
        };
      }

      // Walk along light subpath
      $if(sum_ri < 1.0e19f) {
        Float ri = 1.0f;
        Int i = cast<int>(s) - 1;
        $while(i >= 0) {
          const UInt ui = cast<luisa::uint>(i);
          Var<BidirVertexGpu> vi{};
          $if((s == 1u) & (ui == 0u)) { vi = sampled_end; }
          $else { vi = light_verts[ui]; };
          const Float fi = vi.pdf_fwd;
          const Float r_i = select(select(vi.pdf_rev, qs_minus_rev, (s >= 2u) & (ui == s - 2u)),
                                   qs_rev, ui == s - 1u);
          const Bool di = select(has_flag(vi, kFlagDelta), qs_delta, ui == s - 1u);
          ri *= bidir_remap0(r_i) / bidir_remap0(fi);

          Bool forbid = di;
          $if(i > 0) {
            const auto vp = light_verts[ui - 1u];
            const Bool dp = has_flag(vp, kFlagDelta);
            forbid = di | ((i - 1 > 0) & dp);
          };
          $if(!forbid) {
            $if(isinf(ri) | isnan(ri) | (ri > 1.0e18f)) {
              sum_ri = 1.0e20f;
              $break;
            };
            sum_ri += ri;
          };
          i -= 1;
        };
      };

      weight = select(0.0f, 1.0f / (1.0f + sum_ri),
                      !isnan(sum_ri) & !isinf(sum_ri) & (sum_ri < 1.0e19f));
    };
  };
  return weight;
}

class BdptRunner final : public CustomIntegratorRunner {
public:
  BdptRunner(const PathKernelConfig &config,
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
    [[maybe_unused]] auto _hp = detail::host_profile_zone("psycles.bdpt.render");
    const std::uint32_t pixel_count = std::max(dispatch.pixel_count, 1u);
    const std::uint32_t max_depth = std::clamp(dispatch.parameters.max_bounces, 1u, 10u);
    const std::uint32_t max_verts = std::min(max_depth + 2u, kMaxSubpathVerts);
    const bool is_cpu = _scene->device.backend_name() == "fallback";
    const std::uint32_t total_samples = std::max(dispatch.samples, 1u);
    const PixelWindow win{.x = 0u, .y = 0u, .width = dispatch.width, .height = dispatch.height};
    const auto cam_params = build_bidir_camera_params(dispatch.parameters, _camera_projection, win);

    if (is_cpu) {
      ensure_cpu_buffers_and_kernels(pixel_count, max_depth, max_verts);
      _tracer.clear_f32(stream, _splat_rgb, pixel_count * 3u);
      stream << (*_cpu_mega_k)(_splat_rgb, dispatch.combined, dispatch.sample_count,
                               dispatch.parameters, cam_params,
                               pixel_count, dispatch.sample_first, total_samples, max_verts)
                    .dispatch(pixel_count);
      stream << (*_cpu_add_splat_k)(_splat_rgb, dispatch.combined, pixel_count)
                    .dispatch(pixel_count);
      return;
    }

    const std::uint64_t total_lanes =
        static_cast<std::uint64_t>(pixel_count) * static_cast<std::uint64_t>(total_samples);
    const std::uint32_t wave_cap = 131072u;
    const std::uint32_t alloc_lanes = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(total_lanes, wave_cap));
    const std::uint32_t shadow_cap = alloc_lanes * 2u;

    ensure_buffers(pixel_count, alloc_lanes, max_verts, shadow_cap);
    ensure_kernels(max_depth, max_verts, false);

    _tracer.clear_f32(stream, _cam_rgb, pixel_count * 3u);
    _tracer.clear_f32(stream, _splat_rgb, pixel_count * 3u);

    for (std::uint32_t s_off = 0u; s_off < total_samples;) {
      const std::uint32_t max_s_this = std::max(1u, alloc_lanes / pixel_count);
      const std::uint32_t s_batch = std::min(max_s_this, total_samples - s_off);
      const std::uint32_t p_step = (s_batch == 1u && pixel_count > alloc_lanes) ? alloc_lanes : pixel_count;

      for (std::uint32_t p_off = 0u; p_off < pixel_count; p_off += p_step) {
        const std::uint32_t p_cnt = std::min(p_step, pixel_count - p_off);
        const std::uint32_t num_lanes = p_cnt * s_batch;

        // All passes run sequentially on the same GPU stream, so stream ordering alone
        // guarantees hazard-free reuse of scratch buffers across tiles without host syncs.
        // 1. Camera subpath wavefront
        {
          luisa::compute::CommandList cmd;
          cmd.reserve(8u, 0u);
          cmd << (*_clear_u32_k)(_counters, 4u).dispatch(4u);
          cmd << (*_init_cam_k)(_cam_verts, _cam_counts, _walk_states,
                                _active_a, _trace_rays, _counters,
                                dispatch.parameters, cam_params,
                                p_off, p_cnt, dispatch.sample_first + s_off,
                                num_lanes, max_verts)
                     .dispatch(num_lanes);
          stream << cmd.commit();
        }

        for (std::uint32_t bounce = 1u; bounce < max_verts; ++bounce) {
          const bool flip = (bounce & 1u) == 0u;
          auto &in_idx = flip ? _active_b : _active_a;
          auto &out_idx = flip ? _active_a : _active_b;
          const std::uint32_t in_cnt_off = flip ? 1u : 0u;
          const std::uint32_t out_cnt_off = flip ? 0u : 1u;

          // Submit trace_closest first so GPU order is trace_closest -> clear -> walk.
          _tracer.trace_closest(stream, _trace_rays, _trace_hits, _counters, in_cnt_off, num_lanes);
          luisa::compute::CommandList cmd;
          cmd.reserve(2u, 0u);
          cmd << (*_clear_u32_k)(_counters.view(out_cnt_off, 1u), 1u).dispatch(1u);
          cmd << (*_walk_cam_k)(_cam_verts, _cam_counts, _walk_states,
                                in_idx, _trace_hits, out_idx, _trace_rays, _counters,
                                in_cnt_off, out_cnt_off,
                                dispatch.parameters, cam_params,
                                num_lanes, bounce, max_verts)
                     .dispatch(num_lanes);
          stream << cmd.commit();
        }

        // 2. Light subpath wavefront
        {
          luisa::compute::CommandList cmd;
          cmd.reserve(8u, 0u);
          cmd << (*_clear_u32_k)(_counters, 4u).dispatch(4u);
          cmd << (*_init_light_k)(_light_verts, _light_counts, _walk_states,
                                  _active_a, _trace_rays, _counters,
                                  dispatch.parameters, cam_params,
                                  p_off, p_cnt, dispatch.sample_first + s_off,
                                  num_lanes, max_verts)
                     .dispatch(num_lanes);
          stream << cmd.commit();
        }

        for (std::uint32_t bounce = 1u; bounce < max_verts; ++bounce) {
          const bool flip = (bounce & 1u) == 0u;
          auto &in_idx = flip ? _active_b : _active_a;
          auto &out_idx = flip ? _active_a : _active_b;
          const std::uint32_t in_cnt_off = flip ? 1u : 0u;
          const std::uint32_t out_cnt_off = flip ? 0u : 1u;

          _tracer.trace_closest(stream, _trace_rays, _trace_hits, _counters, in_cnt_off, num_lanes);
          luisa::compute::CommandList cmd;
          cmd.reserve(2u, 0u);
          cmd << (*_clear_u32_k)(_counters.view(out_cnt_off, 1u), 1u).dispatch(1u);
          cmd << (*_walk_light_k)(_light_verts, _light_counts, _walk_states,
                                  in_idx, _trace_hits, out_idx, _trace_rays, _counters,
                                  in_cnt_off, out_cnt_off,
                                  dispatch.parameters, cam_params,
                                  num_lanes, bounce, max_verts)
                     .dispatch(num_lanes);
          stream << cmd.commit();
        }

        // 3. Wavefront connections per (t, s) chunk so shadow queue stays bounded without host sync.
        const std::uint32_t max_s_per_chunk = std::max(1u, shadow_cap / std::max(num_lanes, 1u));
        for (std::uint32_t t = 1u; t <= max_verts; ++t) {
          if (_int_cfg.bdpt_debug_t >= 0 && static_cast<std::uint32_t>(_int_cfg.bdpt_debug_t) != t) {
            continue;
          }
          const std::uint32_t s_max = max_verts - t;
          for (std::uint32_t s_beg = 0u; s_beg <= s_max; s_beg += max_s_per_chunk) {
            const std::uint32_t s_end = std::min(s_max, s_beg + max_s_per_chunk - 1u);
            luisa::compute::CommandList cmd;
            cmd.reserve(2u, 0u);
            cmd << (*_clear_u32_k)(_counters.view(2u, 1u), 1u).dispatch(1u);
            cmd << (*_connect_k)(_cam_verts, _cam_counts, _light_verts, _light_counts,
                                 _walk_states, _cam_rgb,
                                 _shadow_items, _counters, shadow_cap,
                                 dispatch.parameters, cam_params,
                                 p_off, p_cnt, num_lanes, t, s_beg, s_end)
                        .dispatch(num_lanes);
            stream << cmd.commit();
            _tracer.trace_shadow(stream, _shadow_items, _counters, 2u, shadow_cap, _cam_rgb, _splat_rgb);
          }
        }
      }
      s_off += s_batch;
    }

    stream << (*_combine_k)(_cam_rgb, _splat_rgb, dispatch.combined, dispatch.sample_count,
                            pixel_count, dispatch.samples)
                  .dispatch(pixel_count);
  }

private:
  void ensure_buffers(std::uint32_t pixel_count,
                      std::uint32_t alloc_lanes,
                      std::uint32_t max_verts,
                      std::uint32_t shadow_cap) {
    _tracer.initialize(_scene, _enable_cache);
    if (!_cam_rgb || _cam_rgb.size() < static_cast<std::size_t>(pixel_count) * 3u) {
      _cam_rgb = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
      _splat_rgb = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
    }
    if (!_counters) {
      _counters = _scene->device.create_buffer<luisa::uint>(4u);
    }
    const std::size_t vert_sz = static_cast<std::size_t>(alloc_lanes) * max_verts;
    if (!_cam_verts || _cam_verts.size() < vert_sz) {
      _cam_verts = _scene->device.create_buffer<BidirVertexGpu>(vert_sz);
      _light_verts = _scene->device.create_buffer<BidirVertexGpu>(vert_sz);
    }
    if (!_walk_states || _walk_states.size() < alloc_lanes) {
      _cam_counts = _scene->device.create_buffer<luisa::uint>(alloc_lanes);
      _light_counts = _scene->device.create_buffer<luisa::uint>(alloc_lanes);
      _walk_states = _scene->device.create_buffer<BdptWalkStateGpu>(alloc_lanes);
      _active_a = _scene->device.create_buffer<luisa::uint>(alloc_lanes);
      _active_b = _scene->device.create_buffer<luisa::uint>(alloc_lanes);
      _trace_rays = _scene->device.create_buffer<WfTraceRayGpu>(alloc_lanes);
      _trace_hits = _scene->device.create_buffer<WfTraceHitGpu>(alloc_lanes);
    }
    if (!_shadow_items || _shadow_items.size() < shadow_cap) {
      _shadow_items = _scene->device.create_buffer<WfShadowItemGpu>(shadow_cap);
    }
  }

  void ensure_kernels(std::uint32_t max_depth, std::uint32_t max_verts, bool is_cpu) {
    if (!_clear_u32_k) {
      Kernel1D k = [](BufferUInt buf, UInt count) noexcept {
        set_block_size(64u);
        const UInt tid = dispatch_x();
        $if(tid < count) {
          buf.write(tid, 0u);
        };
      };
      k.function()->set_name("bdpt_wf_clear_u32_local");
      _clear_u32_k = _scene->device.compile(k, ShaderOption{.enable_cache = _enable_cache});
    }
    if (_connect_k && _compiled_max_verts == max_verts) {
      return;
    }
    _compiled_max_verts = max_verts;
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const std::uint32_t block_sz = is_cpu ? 64u : 128u;
    const std::int32_t dbg_s = _int_cfg.bdpt_debug_s;
    const std::int32_t dbg_t = _int_cfg.bdpt_debug_t;
    const bool debug_mode = (dbg_s >= 0 || dbg_t >= 0);
    const ShaderOption opt{.enable_cache = _enable_cache};

    {
      Kernel1D k = [scene, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt p_off,
                       UInt p_cnt,
                       UInt sample_first,
                       UInt num_lanes,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < num_lanes) {
          const UInt pix = p_off + (lane % p_cnt);
          const UInt sample_id = sample_first + (lane / p_cnt);
          const UInt px = pix % cam.window_w;
          const UInt py = pix / cam.window_w;
          PcgRngDsl rng{dsl_mix_seed(params.seed ^ (pix * 0x9e3779b9u + 1u), sample_id + 1u), lane + 1u};
          const auto cam_ray = bidir_camera_generate_ray(cam, px, py, rng.next_float2());
          $if(!cam_ray.valid | (max_v == 0u)) {
            cam_counts.write(lane, 0u);
          }
          $else {
            Var<BidirVertexGpu> v0{};
            v0.p = cam_ray.origin;
            v0.ng = cam.cam_forward;
            v0.ns = cam.cam_forward;
            v0.wo = make_float3(0.0f);
            v0.beta = make_float3(1.0f);
            v0.pdf_fwd = 1.0f;
            v0.pdf_rev = 0.0f;
            v0.spec_eta = 1.0f;
            v0.inst_id = kInvalidId;
            v0.prim_id = kInvalidId;
            v0.light_dist_idx = kInvalidId;
            v0.packed_type_flags = pack_type_flags(kVertCamera, 0u);
            cam_verts.write(lane, v0);
            cam_counts.write(lane, 1u);

            Var<BdptWalkStateGpu> ws{};
            ws.ray_o = cam_ray.origin;
            ws.ray_d = cam_ray.dir;
            ws.beta = make_float3(1.0f);
            ws.pdf_fwd = cam_ray.pdf_we_dir;
            ws.skip_inst = kInvalidId;
            ws.skip_prim = kInvalidId;
            ws.rng_state = rng.state;
            ws.rng_inc = rng.inc;
            walk_states.write(lane, ws);

            $if(max_v > 1u) {
              const UInt slot = counters.atomic(0u).fetch_add(1u);
              active_out.write(slot, lane);
              Var<WfTraceRayGpu> tr{};
              tr.origin = cam_ray.origin;
              tr.dir = cam_ray.dir;
              tr.t_max = kInfDist;
              tr.skip_inst = kInvalidId;
              tr.skip_prim = kInvalidId;
              trace_rays.write(slot, tr);
            };
          };
        };
      };
      k.function()->set_name("bdpt_wf_init_cam");
      _init_cam_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt num_lanes,
                       UInt cur_idx,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_lanes);
        $if(tid < active_n) {
          const UInt lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          auto ws = walk_states.read(lane);
          PcgRngDsl rng{};
          rng.state = ws.rng_state;
          rng.inc = ws.rng_inc;
          const Float3 ray_o = ws.ray_o;
          const Float3 ray_d = ws.ray_d;
          const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
          const auto al_hit = bidir_intersect_analytic_area_light(
              scene, light_meta, ray_o, ray_d, tri_t);
          Var<BidirVertexGpu> prev = cam_verts.read((cur_idx - 1u) * num_lanes + lane);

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
            cam_verts.write(cur_idx * num_lanes + lane, vl);
            cam_counts.write(lane, cur_idx + 1u);
          }
          $elif(hit.hit == 0u) {
            if (light_meta.has_background) {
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
              cam_verts.write(cur_idx * num_lanes + lane, venv);
              cam_counts.write(lane, cur_idx + 1u);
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
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  v.ng = dg.ng;
                  v.ns = dg.ns;
                  UInt flags = 0u;
                  $if(backfacing) { flags |= kFlagBackfacing; };
                  $if(dg.smooth) { flags |= kFlagSmooth; };
                  const Float3 em = bidir_shader_emission_radiance(sd);
                  $if(!is_black(em)) {
                    flags |= kFlagEmissive | kFlagTwoSidedLight;
                    v.light_dist_idx = sd.shader;
                  };
                  const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
                  $if(!connectable & is_black(em)) { flags |= kFlagDelta; };
                  v.packed_type_flags = pack_type_flags(kVertSurface, flags);

                  const Float3 d_prev = v.p - prev.p;
                  const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                  const Float cos_here = abs(dot(v.ng, wi_to_prev));
                  v.pdf_fwd = select(
                      select(0.0f, ws.pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                      select(ws.pdf_fwd * cos_here / d2, ws.pdf_fwd, cam.is_ortho != 0u),
                      cur_idx == 1u);

                  $if(cur_idx + 1u < max_v) {
                    const auto bs = bidir_bsdf_sample(
                        surf_ctx, sd, pool, rng.next_float3(), physical_radiance);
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
                          $if(cur_idx >= 2u) {
                            const auto saved_wi = sd.wi;
                            sd.wi = next_d;
                            const auto rev_ev = bidir_bsdf_eval(
                                surf_ctx, sd, pool, wi_to_prev, physical_radiance);
                            sd.wi = saved_wi;
                            prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                          };
                        };
                        keep_going = true;
                      };
                    };
                  };
                });

            $if(cur_idx >= 2u) {
              cam_verts.write((cur_idx - 1u) * num_lanes + lane, prev);
            };
            cam_verts.write(cur_idx * num_lanes + lane, v);
            cam_counts.write(lane, cur_idx + 1u);

            $if(keep_going) {
              Bool alive = true;
              $if(cur_idx >= 3u) {
                const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(ws.beta), 1.0e-6f)));
                $if(rng.next_float() > q) { alive = false; }
                $else { next_beta /= q; };
              };
              $if(alive) {
                ws.ray_o = next_o;
                ws.ray_d = next_d;
                ws.beta = next_beta;
                ws.pdf_fwd = next_pdf;
                ws.skip_inst = hit.inst;
                ws.skip_prim = hit.prim;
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
          ws.rng_state = rng.state;
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_walk_cam");
      _walk_cam_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, light_meta, block_sz](
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> trace_rays,
                       BufferUInt counters,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams>,
                       UInt p_off,
                       UInt p_cnt,
                       UInt sample_first,
                       UInt num_lanes,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if(lane < num_lanes) {
          const UInt pix = p_off + (lane % p_cnt);
          const UInt sample_id = sample_first + (lane / p_cnt);
          PcgRngDsl rng{dsl_mix_seed(params.seed ^ (pix * 0x85ebca6bu + 71u), sample_id + 101u), lane + 17u};
          light_counts.write(lane, 0u);
          $if((max_v > 0u) & (light_meta.light_dist_count > 0u)) {
            const Float u_l = rng.next_float();
            const Float2 u_p = rng.next_float2();
            const Float2 u_d = rng.next_float2();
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

                $if(max_v > 1u) {
                  const Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                                              le.origin, le.is_infinite);
                  Var<BdptWalkStateGpu> ws{};
                  ws.ray_o = ray_o;
                  ws.ray_d = le.dir;
                  ws.beta = beta0;
                  ws.pdf_fwd = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
                  ws.skip_inst = kInvalidId;
                  ws.skip_prim = kInvalidId;
                  ws.prev_is_inf = select(0u, 1u, le.is_infinite);
                  ws.rng_state = rng.state;
                  ws.rng_inc = rng.inc;
                  walk_states.write(lane, ws);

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
      k.function()->set_name("bdpt_wf_init_light");
      _init_light_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, block_sz](
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferUInt active_in,
                       BufferVar<WfTraceHitGpu> trace_hits,
                       BufferUInt active_out,
                       BufferVar<WfTraceRayGpu> out_rays,
                       BufferUInt counters,
                       UInt in_cnt_off,
                       UInt out_cnt_off,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams>,
                       UInt num_lanes,
                       UInt cur_idx,
                       UInt max_v) noexcept {
        set_block_size(block_sz);
        const UInt tid = dispatch_x();
        const UInt active_n = min(counters.read(in_cnt_off), num_lanes);
        $if(tid < active_n) {
          const UInt lane = active_in.read(tid);
          const auto hit = trace_hits.read(tid);
          $if(hit.hit != 0u) {
            auto ws = walk_states.read(lane);
            PcgRngDsl rng{};
            rng.state = ws.rng_state;
            rng.inc = ws.rng_inc;
            const auto ray = make_ray(ws.ray_o, ws.ray_d, 0.0f, kInfDist);
            const Float3 hit_p = ws.ray_o + ws.ray_d * hit.t;
            const Float3 wi_to_prev = -ws.ray_d;
            Var<BidirVertexGpu> prev = light_verts.read((cur_idx - 1u) * num_lanes + lane);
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
                    const cycles_svm::TriangleVertices &verts,
                    const cycles_svm::TriangleNormals &norms,
                    Bool backfacing) noexcept {
                  const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                  v.ng = dg.ng;
                  v.ns = dg.ns;
                  UInt flags = 0u;
                  $if(backfacing) { flags |= kFlagBackfacing; };
                  $if(dg.smooth) { flags |= kFlagSmooth; };
                  const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
                  $if(!connectable) { flags |= kFlagDelta; };
                  v.packed_type_flags = pack_type_flags(kVertSurface, flags);

                  const Float3 d_prev = v.p - prev.p;
                  const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                  const Float cos_here = abs(dot(v.ng, wi_to_prev));
                  v.pdf_fwd = select(
                      select(0.0f, ws.pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                      select(ws.pdf_fwd * cos_here / d2, ws.pdf_fwd * cos_here, ws.prev_is_inf != 0u),
                      cur_idx == 1u);

                  $if(cur_idx + 1u < max_v) {
                    const auto bs = bidir_bsdf_sample(
                        surf_ctx, sd, pool, rng.next_float3(), adjoint_importance);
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
                          const auto saved_wi = sd.wi;
                          sd.wi = next_d;
                          const auto rev_ev = bidir_bsdf_eval(
                              surf_ctx, sd, pool, wi_to_prev, adjoint_importance);
                          sd.wi = saved_wi;
                          prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                        };
                        keep_going = true;
                      };
                    };
                  };
                });

            light_verts.write((cur_idx - 1u) * num_lanes + lane, prev);
            light_verts.write(cur_idx * num_lanes + lane, v);
            light_counts.write(lane, cur_idx + 1u);

            $if(keep_going) {
              Bool alive = true;
              $if(cur_idx >= 3u) {
                const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(ws.beta), 1.0e-6f)));
                $if(rng.next_float() > q) { alive = false; }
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
            ws.rng_state = rng.state;
            walk_states.write(lane, ws);
          };
        };
      };
      k.function()->set_name("bdpt_wf_walk_light");
      _walk_light_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [scene, proj, light_meta, max_depth, dbg_s, debug_mode, block_sz](
                       BufferVar<BidirVertexGpu> cam_verts,
                       BufferUInt cam_counts,
                       BufferVar<BidirVertexGpu> light_verts,
                       BufferUInt light_counts,
                       BufferVar<BdptWalkStateGpu> walk_states,
                       BufferFloat cam_rgb,
                       BufferVar<WfShadowItemGpu> shadow_items,
                       BufferUInt counters,
                       UInt shadow_cap,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt p_off,
                       UInt p_cnt,
                       UInt num_lanes,
                       UInt t,
                       UInt s_beg,
                       UInt s_end) noexcept {
        set_block_size(block_sz);
        const UInt lane = dispatch_x();
        $if((lane < num_lanes) & (t <= cam_counts.read(lane))) {
          const UInt n_light = light_counts.read(lane);
          const UInt pix = p_off + (lane % p_cnt);
          auto ws = walk_states.read(lane);
          PcgRngDsl rng{};
          rng.state = ws.rng_state;
          rng.inc = ws.rng_inc;
          BidirSurfaceContext surf_ctx{scene, params, proj};

          UInt s = s_beg;
          const UInt s_lim = min(s_end, n_light);
          $while(s <= s_lim) {
            Bool ok = (s + t >= 2u) & (s + t <= max_depth + 2u) & !((s == 1u) & (t == 1u));
            if (dbg_s >= 0) {
              ok &= (s == static_cast<std::uint32_t>(dbg_s));
            }
            $if(ok) {
              UInt spx = 0u, spy = 0u;
              Bool is_sp = false;
              bidir_connect_wf_enqueue(
                  scene, surf_ctx, light_meta, params, cam,
                  light_verts, lane, cam_verts, lane, num_lanes,
                  s, t, Bool{debug_mode}, Bool{true}, pix,
                  cam_rgb, shadow_items, counters, 2u, shadow_cap,
                  rng, spx, spy, is_sp);
            };
            s += 1u;
          };
          ws.rng_state = rng.state;
          walk_states.write(lane, ws);
        };
      };
      k.function()->set_name("bdpt_wf_connect");
      _connect_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [block_sz](BufferFloat cam_rgb,
                              BufferFloat splat_rgb,
                              BufferFloat4 combined,
                              BufferUInt sample_count,
                              UInt pixel_count,
                              UInt samples) noexcept {
        set_block_size(block_sz);
        const UInt pix = dispatch_x();
        $if(pix < pixel_count) {
          const UInt b = pix * 3u;
          Float4 prev = combined.read(pix);
          prev.x += cam_rgb.read(b + 0u) + splat_rgb.read(b + 0u);
          prev.y += cam_rgb.read(b + 1u) + splat_rgb.read(b + 1u);
          prev.z += cam_rgb.read(b + 2u) + splat_rgb.read(b + 2u);
          combined.write(pix, prev);
          sample_count.write(pix, sample_count.read(pix) + samples);
        };
      };
      k.function()->set_name("bdpt_wf_combine");
      _combine_k = _scene->device.compile(k, opt);
    }
  }

  void ensure_cpu_buffers_and_kernels(std::uint32_t pixel_count,
                                      std::uint32_t max_depth,
                                      std::uint32_t max_verts) {
    _tracer.initialize(_scene, _enable_cache);
    if (!_splat_rgb || _splat_rgb.size() < static_cast<std::size_t>(pixel_count) * 3u) {
      _splat_rgb = _scene->device.create_buffer<float>(static_cast<std::size_t>(pixel_count) * 3u);
    }
    if (_cpu_mega_k && _compiled_cpu_max_verts == max_verts) {
      return;
    }
    _compiled_cpu_max_verts = max_verts;
    const auto scene = _scene;
    const auto proj = _camera_projection;
    const auto light_meta = _light_meta;
    const std::int32_t dbg_s = _int_cfg.bdpt_debug_s;
    const std::int32_t dbg_t = _int_cfg.bdpt_debug_t;
    const bool debug_mode = (dbg_s >= 0 || dbg_t >= 0);
    const ShaderOption opt{.enable_cache = _enable_cache};

    {
      Kernel1D k = [scene, proj, light_meta, max_depth, dbg_s, dbg_t, debug_mode](
                       BufferFloat splat_rgb,
                       BufferFloat4 combined,
                       BufferUInt sample_count,
                       Var<RenderKernelParameters> params,
                       Var<BidirCameraParams> cam,
                       UInt pixel_count,
                       UInt sample_first,
                       UInt total_samples,
                       UInt max_v) noexcept {
        set_block_size(64u);
        const UInt pix = dispatch_x();
        $if(pix < pixel_count) {
          const UInt px = pix % cam.window_w;
          const UInt py = pix / cam.window_w;
          BidirSurfaceContext surf_ctx{scene, params, proj};
          Float3 cam_acc = make_float3(0.0f);

          ArrayVar<BidirVertexGpu, kMaxSubpathVerts> cam_verts;
          ArrayVar<BidirVertexGpu, kMaxSubpathVerts> light_verts;

          UInt s_i = 0u;
          $while(s_i < total_samples) {
            const UInt sample_id = sample_first + s_i;

            // 1. Camera subpath walk (stack-local)
            UInt cam_cnt = 0u;
            PcgRngDsl rng{dsl_mix_seed(params.seed ^ (pix * 0x9e3779b9u + 1u), sample_id + 1u), pix + 1u};
            const auto cam_ray = bidir_camera_generate_ray(cam, px, py, rng.next_float2());
            $if(cam_ray.valid & (max_v > 0u)) {
              Var<BidirVertexGpu> v0{};
              v0.p = cam_ray.origin;
              v0.ng = cam.cam_forward;
              v0.ns = cam.cam_forward;
              v0.wo = make_float3(0.0f);
              v0.beta = make_float3(1.0f);
              v0.pdf_fwd = 1.0f;
              v0.pdf_rev = 0.0f;
              v0.spec_eta = 1.0f;
              v0.inst_id = kInvalidId;
              v0.prim_id = kInvalidId;
              v0.light_dist_idx = kInvalidId;
              v0.packed_type_flags = pack_type_flags(kVertCamera, 0u);
              cam_verts[0u] = v0;
              cam_cnt = 1u;

              Float3 ray_o = cam_ray.origin;
              Float3 ray_d = cam_ray.dir;
              Float3 beta = make_float3(1.0f);
              Float pdf_fwd = cam_ray.pdf_we_dir;
              UInt skip_inst = kInvalidId;
              UInt skip_prim = kInvalidId;

              UInt cur_idx = 1u;
              $while(cur_idx < max_v) {
                const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
                const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
                const Float tri_t = select(kInfDist, hit->committed_ray_t, !hit->miss());
                const auto al_hit = bidir_intersect_analytic_area_light(
                    scene, light_meta, ray_o, ray_d, tri_t);
                Var<BidirVertexGpu> prev = cam_verts[cur_idx - 1u];

                $if(al_hit.valid) {
                  Var<BidirVertexGpu> vl{};
                  vl.p = al_hit.hit_p;
                  vl.ng = al_hit.ng;
                  vl.ns = al_hit.ng;
                  vl.wo = -ray_d;
                  vl.beta = beta;
                  const Float3 d_prev = vl.p - prev.p;
                  const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                  const Float cos_here = abs(dot(al_hit.ng, -ray_d));
                  vl.pdf_fwd = select(
                      select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                      select(pdf_fwd * cos_here / d2, pdf_fwd, cam.is_ortho != 0u),
                      cur_idx == 1u);
                  vl.pdf_rev = 0.0f;
                  vl.spec_eta = 1.0f;
                  vl.inst_id = kInvalidId;
                  vl.prim_id = kAnalyticLightTag | al_hit.light_idx;
                  vl.light_dist_idx = al_hit.shader_id;
                  vl.packed_type_flags = pack_type_flags(kVertLight, kFlagEmissive);
                  cam_verts[cur_idx] = vl;
                  cam_cnt = cur_idx + 1u;
                  $break;
                };
                $if(!!hit->miss()) {
                  if (light_meta.has_background) {
                    Var<BidirVertexGpu> venv{};
                    venv.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
                    venv.ng = -ray_d;
                    venv.ns = -ray_d;
                    venv.wo = -ray_d;
                    venv.beta = beta;
                    venv.pdf_fwd = pdf_fwd;
                    venv.pdf_rev = 0.0f;
                    venv.spec_eta = 1.0f;
                    venv.inst_id = kInvalidId;
                    venv.prim_id = kInvalidId;
                    venv.light_dist_idx = 0u;
                    venv.packed_type_flags = pack_type_flags(kVertLight, kFlagInfiniteLight | kFlagEmissive);
                    cam_verts[cur_idx] = venv;
                    cam_cnt = cur_idx + 1u;
                  }
                  $break;
                };

                const Float hit_t = hit->committed_ray_t;
                const Float3 hit_p = ray_o + ray_d * hit_t;
                const Float3 wi_to_prev = -ray_d;
                Var<BidirVertexGpu> v{};
                v.p = hit_p;
                v.wo = wi_to_prev;
                v.beta = beta;
                v.pdf_rev = 0.0f;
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

                bidir_with_ray_hit_svm(
                    scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit_t,
                    [&](cycles_svm::ShaderData &sd,
                        const cycles_svm::ClosurePool &pool,
                        const cycles_svm::TransformState &transforms,
                        const cycles_svm::TriangleVertices &verts,
                        const cycles_svm::TriangleNormals &norms,
                        Bool backfacing) noexcept {
                      const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                      v.ng = dg.ng;
                      v.ns = dg.ns;
                      UInt flags = 0u;
                      $if(backfacing) { flags |= kFlagBackfacing; };
                      $if(dg.smooth) { flags |= kFlagSmooth; };
                      const Float3 em = bidir_shader_emission_radiance(sd);
                      $if(!is_black(em)) {
                        flags |= kFlagEmissive | kFlagTwoSidedLight;
                        v.light_dist_idx = sd.shader;
                      };
                      const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
                      $if(!connectable & is_black(em)) { flags |= kFlagDelta; };
                      v.packed_type_flags = pack_type_flags(kVertSurface, flags);

                      const Float3 d_prev = v.p - prev.p;
                      const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                      const Float cos_here = abs(dot(v.ng, wi_to_prev));
                      v.pdf_fwd = select(
                          select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                          select(pdf_fwd * cos_here / d2, pdf_fwd, cam.is_ortho != 0u),
                          cur_idx == 1u);

                      $if(cur_idx + 1u < max_v) {
                        const auto bs = bidir_bsdf_sample(
                            surf_ctx, sd, pool, rng.next_float3(), physical_radiance);
                        $if(bs.valid & (bs.pdf_w > 0.0f)) {
                          const Float3 cb = beta * bs.weight;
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
                              $if(cur_idx >= 2u) {
                                const auto saved_wi = sd.wi;
                                sd.wi = next_d;
                                const auto rev_ev = bidir_bsdf_eval(
                                    surf_ctx, sd, pool, wi_to_prev, physical_radiance);
                                sd.wi = saved_wi;
                                prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                              };
                            };
                            keep_going = true;
                          };
                        };
                      };
                    });

                $if(cur_idx >= 2u) {
                  cam_verts[cur_idx - 1u] = prev;
                };
                cam_verts[cur_idx] = v;
                cam_cnt = cur_idx + 1u;

                $if(!keep_going) { $break; };
                $if(cur_idx >= 3u) {
                  const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
                  $if(rng.next_float() > q) { $break; };
                  next_beta /= q;
                };
                ray_o = next_o;
                ray_d = next_d;
                beta = next_beta;
                pdf_fwd = next_pdf;
                skip_inst = hit.inst;
                skip_prim = hit.prim;
                cur_idx += 1u;
              };
            };

            // 2. Light subpath walk (stack-local)
            UInt light_cnt = 0u;
            PcgRngDsl lrng{dsl_mix_seed(params.seed ^ (pix * 0x85ebca6bu + 71u), sample_id + 101u), pix + 17u};
            $if((max_v > 0u) & (light_meta.light_dist_count > 0u)) {
              const Float u_l = lrng.next_float();
              const Float2 u_p = lrng.next_float2();
              const Float2 u_d = lrng.next_float2();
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
                  Var<BidirVertexGpu> lv0{};
                  lv0.p = le.origin;
                  lv0.ng = le.ng;
                  lv0.ns = le.ng;
                  lv0.wo = le.dir;
                  lv0.beta = beta0;
                  lv0.pdf_fwd = select(le.pdf_pos, le.pdf_dir, le.is_infinite);
                  lv0.pdf_rev = 0.0f;
                  lv0.spec_eta = 1.0f;
                  lv0.inst_id = kInvalidId;
                  lv0.prim_id = le.light_prim;
                  lv0.light_dist_idx = le.shader_id;
                  lv0.packed_type_flags = pack_type_flags(kVertLight, flags0);
                  light_verts[0u] = lv0;
                  light_cnt = 1u;

                  Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                                        le.origin, le.is_infinite);
                  Float3 ray_d = le.dir;
                  Float3 beta = beta0;
                  Float pdf_fwd = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
                  UInt skip_inst = kInvalidId;
                  UInt skip_prim = kInvalidId;
                  Bool prev_is_inf = le.is_infinite;

                  UInt cur_idx = 1u;
                  $while(cur_idx < max_v) {
                    const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
                    const auto hit = bidir_trace_closest(scene, ray, skip_inst, skip_prim);
                    $if(!!hit->miss()) { $break; };

                    const Float hit_t = hit->committed_ray_t;
                    const Float3 hit_p = ray_o + ray_d * hit_t;
                    const Float3 wi_to_prev = -ray_d;
                    Var<BidirVertexGpu> prev = light_verts[cur_idx - 1u];
                    Var<BidirVertexGpu> v{};
                    v.p = hit_p;
                    v.wo = wi_to_prev;
                    v.beta = beta;
                    v.pdf_rev = 0.0f;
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

                    bidir_with_ray_hit_svm(
                        scene, surf_ctx, params, ray, hit.inst, hit.prim, hit.bary, hit_t,
                        [&](cycles_svm::ShaderData &sd,
                            const cycles_svm::ClosurePool &pool,
                            const cycles_svm::TransformState &transforms,
                            const cycles_svm::TriangleVertices &verts,
                            const cycles_svm::TriangleNormals &norms,
                            Bool backfacing) noexcept {
                          const auto dg = bidir_build_diff_geom(sd, transforms, verts, norms, backfacing);
                          v.ng = dg.ng;
                          v.ns = dg.ns;
                          UInt flags = 0u;
                          $if(backfacing) { flags |= kFlagBackfacing; };
                          $if(dg.smooth) { flags |= kFlagSmooth; };
                          const Bool connectable = bidir_pool_has_connectable_bsdf(pool);
                          $if(!connectable) { flags |= kFlagDelta; };
                          v.packed_type_flags = pack_type_flags(kVertSurface, flags);

                          const Float3 d_prev = v.p - prev.p;
                          const Float d2 = max(dot(d_prev, d_prev), 1.0e-12f);
                          const Float cos_here = abs(dot(v.ng, wi_to_prev));
                          v.pdf_fwd = select(
                              select(0.0f, pdf_fwd * cos_here / d2, !has_flag(prev, kFlagDelta)),
                              select(pdf_fwd * cos_here / d2, pdf_fwd * cos_here, prev_is_inf),
                              cur_idx == 1u);

                          $if(cur_idx + 1u < max_v) {
                            const auto bs = bidir_bsdf_sample(
                                surf_ctx, sd, pool, lrng.next_float3(), adjoint_importance);
                            $if(bs.valid & (bs.pdf_w > 0.0f)) {
                              const Float3 cb = beta * bs.weight;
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
                                  const auto saved_wi = sd.wi;
                                  sd.wi = next_d;
                                  const auto rev_ev = bidir_bsdf_eval(
                                      surf_ctx, sd, pool, wi_to_prev, adjoint_importance);
                                  sd.wi = saved_wi;
                                  prev.pdf_rev = bidir_convert_pdf(rev_ev.pdf_w, v, prev);
                                };
                                keep_going = true;
                              };
                            };
                          };
                        });

                    light_verts[cur_idx - 1u] = prev;
                    light_verts[cur_idx] = v;
                    light_cnt = cur_idx + 1u;

                    $if(!keep_going) { $break; };
                    $if(cur_idx >= 3u) {
                      const Float q = min(0.95f, max(0.05f, max_component(next_beta) / max(max_component(beta), 1.0e-6f)));
                      $if(lrng.next_float() > q) { $break; };
                      next_beta /= q;
                    };
                    ray_o = next_o;
                    ray_d = next_d;
                    beta = next_beta;
                    pdf_fwd = next_pdf;
                    skip_inst = hit.inst;
                    skip_prim = hit.prim;
                    prev_is_inf = false;
                    cur_idx += 1u;
                  };
                };
              };
            };

            // 3. Inline fused-2-SVM connections over all valid (t, s)
            UInt t = 1u;
            $while(t <= cam_cnt) {
              Bool t_ok = true;
              if (dbg_t >= 0) {
                t_ok = (t == static_cast<std::uint32_t>(dbg_t));
              }
              $if(t_ok) {
                const auto pt = cam_verts[t - 1u];
                const Bool pt_connectable =
                    (unpack_type(pt.packed_type_flags) == kVertSurface) & !has_flag(pt, kFlagDelta);
                const UInt s_lim = min(light_cnt, max_depth + 2u - t);

                // s == 0 (camera hit emitter or environment)
                $if(t >= 2u) {
                  Bool s0_ok = true;
                  if (dbg_s >= 0) {
                    s0_ok = (dbg_s == 0);
                  }
                  $if(s0_ok & has_flag(pt, kFlagEmissive)) {
                    const Float3 L_raw = sanitize_radiance(
                        bidir_eval_vertex_emission(
                            scene, light_meta, pt.prim_id, pt.light_dist_idx, pt.ng, pt.wo,
                            has_flag(pt, kFlagInfiniteLight), has_flag(pt, kFlagTwoSidedLight)) * pt.beta);
                    $if(!is_black(L_raw)) {
                      Float mis_w = 1.0f;
                      if (!debug_mode) {
                        const auto pt_minus = cam_verts[t - 2u];
                        const Float pt_rev = bidir_eval_light_origin_pdf(scene, light_meta, pt, pt_minus);
                        const Float pt_minus_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, pt, pt_minus);
                        Var<BidirVertexGpu> dummy_end{};
                        mis_w = bdpt_mis_weight_local(
                            light_meta, light_verts, cam_verts, dummy_end, 0u, t,
                            pt_rev, pt_minus_rev, 0.0f, 0.0f,
                            has_flag(pt, kFlagDelta), Bool{false});
                      }
                      cam_acc += sanitize_radiance(L_raw * mis_w);
                    };
                  };
                };

                // t == 1, s >= 2 (light subpath splat to camera)
                $if(t == 1u) {
                  UInt s = 2u;
                  $while(s <= s_lim) {
                    Bool s_ok = true;
                    if (dbg_s >= 0) {
                      s_ok = (s == static_cast<std::uint32_t>(dbg_s));
                    }
                    $if(s_ok) {
                      const auto qs = light_verts[s - 1u];
                      $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
                        const auto cw = bidir_camera_sample_wi(cam, qs.p);
                        $if(cw.valid & (cw.dist > 1.0e-5f)) {
                          const Float3 wi_to_cam = -cw.wi_from_cam;
                          const auto qs_minus = light_verts[s - 2u];
                          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);
                          Float3 f_cos = make_float3(0.0f);
                          Float qs_minus_rev = 0.0f;
                          bidir_with_surface_svm_at(
                              scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
                              [&](cycles_svm::ShaderData &sd,
                                  const cycles_svm::ClosurePool &pool,
                                  const cycles_svm::TransformState &,
                                  const cycles_svm::TriangleVertices &,
                                  const cycles_svm::TriangleNormals &,
                                  Bool) noexcept {
                                const auto ev = bidir_bsdf_eval(
                                    surf_ctx, sd, pool, wi_to_cam, adjoint_importance);
                                f_cos = ev.f_cos;
                                $if(!is_black(f_cos)) {
                                  const auto saved_wi = sd.wi;
                                  sd.wi = wi_to_cam;
                                  const auto rev_ev = bidir_bsdf_eval(
                                      surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
                                  sd.wi = saved_wi;
                                  qs_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, qs, qs_minus);
                                };
                              });
                          $if(!is_black(f_cos)) {
                            const Float d2 = cw.dist * cw.dist;
                            const Float3 L_raw = sanitize_radiance(qs.beta * f_cos * (cw.we_splat / d2));
                            $if(!is_black(L_raw)) {
                              const Bool vis = bidir_test_visibility(
                                  scene, qs.p, qs.ng, qs.inst_id, qs.prim_id,
                                  cw.cam_pos, cam.cam_forward, kInvalidId, kInvalidId, Bool{false});
                              $if(vis) {
                                Float mis_w = 1.0f;
                                if (!debug_mode) {
                                  Var<BidirVertexGpu> sampled_end{};
                                  sampled_end.p = cw.cam_pos;
                                  sampled_end.ng = cam.cam_forward;
                                  sampled_end.ns = cam.cam_forward;
                                  sampled_end.inst_id = kInvalidId;
                                  sampled_end.prim_id = kInvalidId;
                                  sampled_end.packed_type_flags = pack_type_flags(kVertCamera, 0u);
                                  const Float qs_rev = bidir_eval_vertex_pdf_area(
                                      scene, surf_ctx, params, cam, sampled_end, make_float3(0.0f), qs, physical_radiance);
                                  mis_w = bdpt_mis_weight_local(
                                      light_meta, light_verts, cam_verts, sampled_end, s, 1u,
                                      0.0f, 0.0f, qs_rev, qs_minus_rev,
                                      Bool{false}, Bool{false});
                                }
                                const Float3 contrib = sanitize_radiance(L_raw * mis_w);
                                $if(!is_black(contrib)) {
                                  const UInt pix_idx = cw.py * cam.window_w + cw.px;
                                  wf_atomic_add_rgb3(splat_rgb, pix_idx, contrib);
                                };
                              };
                            };
                          };
                        };
                      };
                    };
                    s += 1u;
                  };
                }
                // t >= 2, s >= 1 (NEE & surface-to-surface connections)
                $elif(pt_connectable & (s_lim >= 1u)) {
                  const auto pt_minus = cam_verts[t - 2u];
                  const Float3 dir_to_ptm = safe_normalize(pt_minus.p - pt.p);

                  // s == 1 (NEE)
                  {
                    Bool s1_ok = true;
                    if (dbg_s >= 0) {
                      s1_ok = (dbg_s == 1);
                    }
                    $if(s1_ok) {
                      const Float u_light = lrng.next_float();
                      const Float2 u_2d = lrng.next_float2();
                      const auto li = bidir_light_sample_li(scene, light_meta, pt.p, u_light, u_2d);
                      $if(li.valid & (li.pdf_solid > 0.0f)) {
                        UInt lflags = kFlagEmissive;
                        $if(li.is_delta) { lflags |= kFlagDelta; };
                        $if(li.is_infinite) { lflags |= kFlagInfiniteLight; };
                        $if(li.two_sided) { lflags |= kFlagTwoSidedLight; };
                        Var<BidirVertexGpu> sampled_end{};
                        sampled_end.p = li.light_p;
                        sampled_end.ng = li.light_ng;
                        sampled_end.ns = li.light_ng;
                        sampled_end.pdf_fwd = select(li.pdf_pos, li.pdf_dir, li.is_infinite);
                        sampled_end.inst_id = kInvalidId;
                        sampled_end.prim_id = li.light_prim;
                        sampled_end.light_dist_idx = li.shader_id;
                        sampled_end.packed_type_flags = pack_type_flags(kVertLight, lflags);

                        Float3 f_cos = make_float3(0.0f);
                        Float qs_rev = 0.0f;
                        Float pt_minus_rev = 0.0f;
                        bidir_with_surface_svm_at(
                            scene, surf_ctx, params, pt.p, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
                            [&](cycles_svm::ShaderData &sd,
                                const cycles_svm::ClosurePool &pool,
                                const cycles_svm::TransformState &,
                                const cycles_svm::TriangleVertices &,
                                const cycles_svm::TriangleNormals &,
                                Bool) noexcept {
                              const auto ev = bidir_bsdf_eval(
                                  surf_ctx, sd, pool, li.wi, physical_radiance);
                              f_cos = ev.f_cos;
                              $if(!is_black(f_cos)) {
                                qs_rev = bidir_convert_pdf(ev.pdf_w, pt, sampled_end);
                                const auto saved_wi = sd.wi;
                                sd.wi = li.wi;
                                const auto rev_ev = bidir_bsdf_eval(
                                    surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
                                sd.wi = saved_wi;
                                pt_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, pt, pt_minus);
                              };
                            });

                        $if(!is_black(f_cos)) {
                          const Float3 L_raw = sanitize_radiance(pt.beta * f_cos * li.Le / li.pdf_solid);
                          $if(!is_black(L_raw)) {
                            const UInt prim1 = select(li.light_prim, UInt{kInvalidId}, (li.light_prim & kAnalyticLightTag) != 0u);
                            const Bool vis = bidir_test_visibility(
                                scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                                li.light_p, li.light_ng, kInvalidId, prim1, li.is_infinite);
                            $if(vis) {
                              Float mis_w = 1.0f;
                              if (!debug_mode) {
                                const Float pt_rev = bidir_eval_light_pdf_dir_area(scene, light_meta, sampled_end, pt);
                                mis_w = bdpt_mis_weight_local(
                                    light_meta, light_verts, cam_verts, sampled_end, 1u, t,
                                    pt_rev, pt_minus_rev, qs_rev, 0.0f,
                                    Bool{false}, has_flag(sampled_end, kFlagDelta));
                              }
                              cam_acc += sanitize_radiance(L_raw * mis_w);
                            };
                          };
                        };
                      };
                    };
                  }

                  // s >= 2 (surface-to-surface)
                  UInt s = 2u;
                  $while(s <= s_lim) {
                    Bool s_ok = true;
                    if (dbg_s >= 0) {
                      s_ok = (s == static_cast<std::uint32_t>(dbg_s));
                    }
                    $if(s_ok) {
                      const auto qs = light_verts[s - 1u];
                      $if((unpack_type(qs.packed_type_flags) == kVertSurface) & !has_flag(qs, kFlagDelta)) {
                        const Float3 d = qs.p - pt.p;
                        const Float d2 = dot(d, d);
                        $if(d2 > 1.0e-10f) {
                          const Float3 w_zy = d * rsqrt(d2);
                          const Float3 w_yz = -w_zy;
                          const auto qs_minus = light_verts[s - 2u];
                          const Float3 dir_to_qsm = safe_normalize(qs_minus.p - qs.p);

                          Float3 f_pt_cos = make_float3(0.0f);
                          Float qs_rev = 0.0f;
                          Float pt_minus_rev = 0.0f;
                          bidir_with_surface_svm_at(
                              scene, surf_ctx, params, pt.p, pt.inst_id, pt.prim_id, pt.bary, pt.wo,
                              [&](cycles_svm::ShaderData &sd,
                                  const cycles_svm::ClosurePool &pool,
                                  const cycles_svm::TransformState &,
                                  const cycles_svm::TriangleVertices &,
                                  const cycles_svm::TriangleNormals &,
                                  Bool) noexcept {
                                const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, w_zy, physical_radiance);
                                f_pt_cos = ev.f_cos;
                                $if(!is_black(f_pt_cos)) {
                                  qs_rev = bidir_convert_pdf(ev.pdf_w, pt, qs);
                                  const auto saved_wi = sd.wi;
                                  sd.wi = w_zy;
                                  const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_ptm, adjoint_importance);
                                  sd.wi = saved_wi;
                                  pt_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, pt, pt_minus);
                                };
                              });

                          $if(!is_black(f_pt_cos)) {
                            Float3 f_qs_cos = make_float3(0.0f);
                            Float pt_rev = 0.0f;
                            Float qs_minus_rev = 0.0f;
                            bidir_with_surface_svm_at(
                                scene, surf_ctx, params, qs.p, qs.inst_id, qs.prim_id, qs.bary, qs.wo,
                                [&](cycles_svm::ShaderData &sd,
                                    const cycles_svm::ClosurePool &pool,
                                    const cycles_svm::TransformState &,
                                    const cycles_svm::TriangleVertices &,
                                    const cycles_svm::TriangleNormals &,
                                    Bool) noexcept {
                                  const auto ev = bidir_bsdf_eval(surf_ctx, sd, pool, w_yz, adjoint_importance);
                                  f_qs_cos = ev.f_cos;
                                  $if(!is_black(f_qs_cos)) {
                                    pt_rev = bidir_convert_pdf(ev.pdf_w, qs, pt);
                                    const auto saved_wi = sd.wi;
                                    sd.wi = w_yz;
                                    const auto rev_ev = bidir_bsdf_eval(surf_ctx, sd, pool, dir_to_qsm, physical_radiance);
                                    sd.wi = saved_wi;
                                    qs_minus_rev = bidir_convert_pdf(rev_ev.pdf_w, qs, qs_minus);
                                  };
                                });

                            $if(!is_black(f_qs_cos)) {
                              const Float3 L_raw = sanitize_radiance(pt.beta * f_pt_cos * f_qs_cos * qs.beta / d2);
                              $if(!is_black(L_raw)) {
                                const Bool vis = bidir_test_visibility(
                                    scene, pt.p, pt.ng, pt.inst_id, pt.prim_id,
                                    qs.p, qs.ng, qs.inst_id, qs.prim_id, Bool{false});
                                $if(vis) {
                                  Float mis_w = 1.0f;
                                  if (!debug_mode) {
                                    Var<BidirVertexGpu> dummy_end{};
                                    mis_w = bdpt_mis_weight_local(
                                        light_meta, light_verts, cam_verts, dummy_end, s, t,
                                        pt_rev, pt_minus_rev, qs_rev, qs_minus_rev,
                                        Bool{false}, Bool{false});
                                  }
                                  cam_acc += sanitize_radiance(L_raw * mis_w);
                                };
                              };
                            };
                          };
                        };
                      };
                    };
                    s += 1u;
                  };
                };
              };
              t += 1u;
            };

            s_i += 1u;
          };

          Float4 prev = combined.read(pix);
          prev.x += cam_acc.x;
          prev.y += cam_acc.y;
          prev.z += cam_acc.z;
          combined.write(pix, prev);
          sample_count.write(pix, sample_count.read(pix) + total_samples);
        };
      };
      k.function()->set_name("bdpt_cpu_megakernel");
      _cpu_mega_k = _scene->device.compile(k, opt);
    }

    {
      Kernel1D k = [](BufferFloat splat_rgb,
                      BufferFloat4 combined,
                      UInt pixel_count) noexcept {
        set_block_size(64u);
        const UInt pix = dispatch_x();
        $if(pix < pixel_count) {
          const UInt b = pix * 3u;
          Float4 prev = combined.read(pix);
          prev.x += splat_rgb.read(b + 0u);
          prev.y += splat_rgb.read(b + 1u);
          prev.z += splat_rgb.read(b + 2u);
          combined.write(pix, prev);
        };
      };
      k.function()->set_name("bdpt_cpu_add_splat");
      _cpu_add_splat_k = _scene->device.compile(k, opt);
    }
  }

  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _enable_cache{true};
  contract::IntegratorConfig _int_cfg;
  BidirLightMeta _light_meta;
  BidirWavefrontTracer _tracer;

  Buffer<float> _cam_rgb;
  Buffer<float> _splat_rgb;
  Buffer<luisa::uint> _counters;
  Buffer<BidirVertexGpu> _cam_verts;
  Buffer<BidirVertexGpu> _light_verts;
  Buffer<luisa::uint> _cam_counts;
  Buffer<luisa::uint> _light_counts;
  Buffer<BdptWalkStateGpu> _walk_states;
  Buffer<luisa::uint> _active_a;
  Buffer<luisa::uint> _active_b;
  Buffer<WfTraceRayGpu> _trace_rays;
  Buffer<WfTraceHitGpu> _trace_hits;
  Buffer<WfShadowItemGpu> _shadow_items;

  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_cam_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t>> _walk_cam_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceRayGpu>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _init_light_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>, Buffer<BdptWalkStateGpu>,
      Buffer<luisa::uint>, Buffer<WfTraceHitGpu>, Buffer<luisa::uint>,
      Buffer<WfTraceRayGpu>, Buffer<luisa::uint>, std::uint32_t, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t>> _walk_light_k;
  std::optional<Shader1D<
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BidirVertexGpu>, Buffer<luisa::uint>,
      Buffer<BdptWalkStateGpu>, Buffer<float>,
      Buffer<WfShadowItemGpu>, Buffer<luisa::uint>, std::uint32_t,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t,
      std::uint32_t, std::uint32_t, std::uint32_t>> _connect_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      std::uint32_t, std::uint32_t>> _combine_k;
  std::optional<Shader1D<Buffer<luisa::uint>, std::uint32_t>> _clear_u32_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, Buffer<luisa::uint>,
      RenderKernelParameters, BidirCameraParams,
      std::uint32_t, std::uint32_t, std::uint32_t, std::uint32_t>> _cpu_mega_k;
  std::optional<Shader1D<
      Buffer<float>, Buffer<luisa::float4>, std::uint32_t>> _cpu_add_splat_k;
  std::uint32_t _compiled_max_verts{0u};
  std::uint32_t _compiled_cpu_max_verts{0u};
};

class BdptIntegratorInstance final : public IntegratorInstance {
public:
  explicit BdptIntegratorInstance(contract::IntegratorConfig config) noexcept
      : _config{std::move(config)} {}

  [[nodiscard]] std::string_view name() const noexcept override { return "bdpt"; }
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
    return std::make_shared<BdptRunner>(config, executor_config, _config);
  }

private:
  contract::IntegratorConfig _config;
};

class BdptIntegratorPlugin final : public IntegratorPlugin {
public:
  [[nodiscard]] std::string_view name() const noexcept override { return "bdpt"; }
  [[nodiscard]] std::shared_ptr<IntegratorInstance>
  create(const contract::IntegratorConfig &config) const override {
    return std::make_shared<BdptIntegratorInstance>(config);
  }
};

} // namespace

std::shared_ptr<const IntegratorPlugin> make_bdpt_integrator_plugin() noexcept {
  return std::make_shared<BdptIntegratorPlugin>();
}

} // namespace psycles::luisa_backend::detail
