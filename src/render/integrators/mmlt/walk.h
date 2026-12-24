#pragma once

#include "state.h"
#include "../../transport/bidir_core_dsl.h"

namespace psycles::luisa_backend::detail::mmlt {

using namespace bidir;

// A camera walk chooses the strategy. The following light walk reads the
// same chain and uses the complementary primary-sample stream. Never index
// a vertex, primary sample or chain with the scheduler's physical frame.
struct Walk {
  const BufferVar<PrimarySampleGpu> &pss;
  const BufferVar<MmltChainStateGpu> &chains;
  const BufferVar<BidirVertexGpu> &verts;
  const BufferUInt &counts;
  const BufferVar<MmltWalkStateGpu> &walks;
  const UInt &lane;
  const UInt &num_lanes;
  float sigma;

  template<typename Emit>
  void start_camera(const BufferUInt &chain_seeds, const BufferUInt &chain_depths,
                    const Var<BidirCameraParams> &cam, UInt max_verts, float large_prob,
                    UInt mode, UInt boot_off, UInt batch_seed, Emit &&emit) const noexcept {
    counts.write(lane, 0u);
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
      PssSamplerDsl sampler{pss, lane, num_lanes, 0u, 0u, 0u, false, true, rseed, &rng, sigma};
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
      PssSamplerDsl sampler{pss, lane, num_lanes, ch.current_iter, ch.last_large_iter,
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
      verts.write(lane, v0);
      counts.write(lane, 1u);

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

        Var<WfTraceRayGpu> tr{};
        tr.origin = cr.origin;
        tr.dir = cr.dir;
        tr.t_max = kInfDist;
        tr.skip_inst = kInvalidId;
        tr.skip_prim = kInvalidId;
        emit(tr);
      };
    };
  }

  template<typename Emit>
  void start_light(const std::shared_ptr<LuisaSceneData> &scene, const BidirLightMeta &light_meta,
                   const BufferUInt &chain_seeds, UInt max_verts, UInt mode, UInt boot_off,
                   UInt batch_seed, Emit &&emit) const noexcept {
    counts.write(lane, 0u);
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
          PssSamplerDsl sampler{pss, lane, num_lanes, ch.current_iter, ch.last_large_iter,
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
            verts.write(lane, v0);
            counts.write(lane, 1u);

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

              Var<WfTraceRayGpu> tr{};
              tr.origin = ray_o;
              tr.dir = le.dir;
              tr.t_max = kInfDist;
              tr.skip_inst = kInvalidId;
              tr.skip_prim = kInvalidId;
              emit(tr);
            };
          };
        };
      };
    };
  }

  template<typename Emit>
  void shade(bool is_cam, const std::shared_ptr<LuisaSceneData> &scene, CameraProjection proj,
             const BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
             const Var<BidirCameraParams> &cam, UInt cur_idx, Bool is_replay, Bool write_pss,
             const Var<WfTraceHitGpu> &hit, Emit &&emit) const noexcept {
    auto ws = walks.read(lane);
    $if(cur_idx < ws.max_verts) {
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
              Var<WfTraceRayGpu> tr{};
              tr.origin = next_o;
              tr.dir = next_d;
              tr.t_max = kInfDist;
              tr.skip_inst = hit.inst;
              tr.skip_prim = hit.prim;
              emit(tr);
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
  }
};

} // namespace psycles::luisa_backend::detail::mmlt
