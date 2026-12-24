#pragma once

#include "state.h"
#include "../../transport/bidir_core_dsl.h"

namespace psycles::luisa_backend::detail::pssmlt {

using namespace bidir;

// The lane identifies a bootstrap path or a Markov chain. Its primary
// samples and replay cursor must survive compaction and shadow suspension.
struct Walk {
  const BufferVar<PrimarySampleGpu> &pss;
  const BufferVar<PssmltChainStateGpu> &chains;
  const BufferVar<PssmltWalkStateGpu> &walks;
  const BufferFloat &prop_L;
  const UInt &lane;
  const UInt &count;
  float sigma;

  template<typename Emit>
  void start(float large_prob, const BufferUInt &chain_seeds, const Var<BidirCameraParams> &cam,
             UInt mode, UInt boot_off, UInt batch_seed, Emit &&emit) const noexcept {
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

      Var<WfTraceRayGpu> tr{};
      tr.origin = cr.origin;
      tr.dir = cr.dir;
      tr.t_max = kInfDist;
      tr.skip_inst = kInvalidId;
      tr.skip_prim = kInvalidId;
      emit(tr);
    };
  }

  template<typename Emit, typename Shadow>
  void shade(const std::shared_ptr<LuisaSceneData> &scene, CameraProjection proj,
             const BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
             UInt depth, UInt max_depth, UInt is_replay_u, UInt write_pss_u,
             const Var<WfTraceHitGpu> &hit, Emit &&emit, Shadow &&emit_shadow) const noexcept {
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
                  record_shadow_direction(
                      emit_shadow,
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
          Var<WfTraceRayGpu> tr{};
          tr.origin = next_o;
          tr.dir = next_d;
          tr.t_max = kInfDist;
          tr.skip_inst = hit.inst;
          tr.skip_prim = hit.prim;
          emit(tr);
        };
      };

      $if(write_pss) {
        auto ch = chains.read(lane);
        ch.rng_state = rng.state;
        ch.max_used_dim = sampler.max_used_dim;
        chains.write(lane, ch);
      };
    };
  }
};

} // namespace psycles::luisa_backend::detail::pssmlt
