#pragma once

#include "../transport/bidir/traversal.h"
#include "../transport/bidir/medium_segment.h"

#include "../../samplers/dimensions.h"
#include "../../samplers/pcg.h"
#include "../../sensors/pixel_index.h"
#include "../transport/bidir/endpoints.h"
#include "state.h"
#include "../../schedule/coro/residency.h"
#include "../transport/bidir/step.h"

namespace psycles::render::detail::mmlt {

using namespace bidir;

// A camera walk chooses the strategy. The following light walk reads the
// same chain and uses the complementary primary-sample stream. Never index
// a vertex, primary sample or chain with the scheduler's physical frame.
using MediumTerms = std::array<luisa::float3, kMaxSubpathVerts>;

struct Walk {
  const BufferVar<PrimarySampleGpu> &pss;
  const BufferVar<MmltChainStateGpu> &chains;
  const BufferVar<BidirVertexGpu> &verts;
  UInt &vertex_count;
  Var<MmltWalkStateGpu> &ws;
  const UInt &lane;
  const UInt &num_lanes;
  float sigma;
  BidirSurfaceContextOptions surf_opts{};
  MediumTrack *track{nullptr};
  Var<MediumTerms> *terms{nullptr};

  template<typename Emit>
  void start_camera(const BufferUInt &chain_seeds, const BufferUInt &chain_depths,
                    const Var<RenderKernelParameters> &params,
                    const Var<BidirCameraParams> &cam, UInt max_verts, float large_prob,
                    UInt mode, UInt boot_off, UInt batch_seed, UInt sample_iter, Emit &&emit) const noexcept {
    vertex_count = 0u;
    Float ux = 0.0f, uy = 0.0f, u_strat = 0.0f;
    Float2 lens_u = make_float2(0.0f);
    UInt rseed = 0u, target_d = 0u, s = 0u, t = 0u, max_cam = max_verts, s1_cur = 0u;

    $if(mode == mlt::Range::bootstrap) {
      rseed = mlt_boot_seed(batch_seed, boot_off + lane);
      MltReplayStreamAdapter s0{rseed, 0u, kMMLTStreams, 0u};
      ux = s0.next_float();
      uy = s0.next_float();
      (void)s0.next_float();
      $if(cam.has_dof != 0u) {
        lens_u = s0.next_float2();
      };
    }
    $elif(mode == mlt::Range::replay) {
      rseed = chain_seeds.read(lane);
      target_d = chain_depths.read(lane);
      samplers::pcg::Stream rng{samplers::pcg::mix(batch_seed, lane + 0x243f6a88u), lane + 3u};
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
      $if(cam.has_dof != 0u) {
        lens_u = s0.next_float2();
      };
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
      samplers::pcg::Stream rng{};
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
      $if(cam.has_dof != 0u) {
        lens_u = s0.next_float2();
      };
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
    $if(mode != mlt::Range::bootstrap) {
      auto ch = chains.read(lane);
      ch.prop_px = px;
      ch.prop_py = py;
      chains.write(lane, ch);
    };

    const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u, lens_u);
    $if(cr.valid & (max_cam > 0u)) {
      const auto v0 = camera_endpoint(cam, cr, params.max_bounces);
      verts.write(lane, v0);
      vertex_count = 1u;

      $if(max_cam > 1u) {
        ws.ray_o = cr.origin;
        ws.ray_d = cr.dir;
        ws.beta = make_float3(1.0f);
        ws.pdf_fwd = cr.pdf_we_dir;
        ws.skip_inst = kInvalidId;
        ws.skip_prim = kInvalidId;
        ws.history = v0.scattered_history;
        ws.cursor = s1_cur;
        ws.max_verts = max_cam;
        ws.replay_seed = rseed;
        ws.ray_dP = cr.dP;
        ws.ray_dD = cr.dD;
        ws.sample_iter = sample_iter;
        ws.full_pixel_idx = sensors::full_raster_pixel(cam, px, py);
        ws.min_bsdf_pdf = std::numeric_limits<float>::max();
        ws.seg_dist_accum = 0.0f;
        ws.walk_flags = 0u;
        ws.mis_origin_obj = kInvalidId;
        emit();
      };
    };
  }

  template<typename Emit>
  void start_light(const std::shared_ptr<SceneData> &scene, const BidirLightMeta &light_meta,
                   const Var<RenderKernelParameters> &params,
                   const BufferUInt &chain_seeds, UInt max_verts, UInt mode, UInt boot_off,
                   UInt batch_seed, UInt sample_iter, Emit &&emit) const noexcept {
    vertex_count = 0u;
    $if(light_meta.light_dist_count > 0u) {
      UInt rseed = 0u, max_l = max_verts, cur = 0u;
      Float u_l = 0.0f;
      Float2 u_p = make_float2(0.0f), u_d = make_float2(0.0f);
      $if(mode == mlt::Range::bootstrap) {
        rseed = mlt_boot_seed(batch_seed, boot_off + lane);
        MltReplayStreamAdapter s2{rseed, 2u, kMMLTStreams, 0u};
        u_l = s2.next_float();
        u_p = s2.next_float2();
        u_d = s2.next_float2();
        cur = s2.cursor;
      }
      $else {
        auto ch = chains.read(lane);
        max_l = ch.strat_s;
        rseed = select(ch.replay_seed, chain_seeds.read(lane), mode == mlt::Range::replay);
        $if(max_l > 0u) {
          samplers::pcg::Stream rng{};
          rng.state = ch.rng_state;
          rng.inc = ((lane + 1u) << 1u) | 1u;
          PssSamplerDsl sampler{pss, lane, num_lanes, ch.current_iter, ch.last_large_iter,
                                ch.max_used_dim, ch.large_step != 0u, mode == mlt::Range::replay, rseed, &rng, sigma};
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
        start_emitter(scene, light_meta, params, u_l, u_p, u_d, [&](const auto &le, const auto &v0) {
          verts.write(lane, v0);
          vertex_count = 1u;

          $if(max_l > 1u) {
            const Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                                        le.origin, le.is_infinite);
            ws.ray_o = ray_o;
            ws.ray_d = le.dir;
            ws.beta = v0.beta;
            ws.pdf_fwd = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
            ws.skip_inst = kInvalidId;
            ws.skip_prim = kInvalidId;
            ws.history = v0.scattered_history;
            ws.cursor = cur;
            ws.max_verts = max_l;
            ws.replay_seed = rseed;
            ws.sample_iter = sample_iter;
            ws.min_bsdf_pdf = std::numeric_limits<float>::max();
            ws.seg_dist_accum = 0.0f;
            ws.walk_flags = 0u;
            ws.mis_origin_obj = kInvalidId;
            emit();
          };
        });
      };
    };
  }

  template<typename Emit, typename EmitSame>
  void shade(bool is_cam, const std::shared_ptr<SceneData> &scene, CameraProjection proj,
             const BidirLightMeta &light_meta, const Var<RenderKernelParameters> &params,
             const Var<BidirCameraParams> &cam, UInt /*step_idx*/, Bool is_replay, Bool write_pss,
             const Var<SubpathHit> &hit, Emit &&emit, EmitSame &&emit_same) const noexcept {
    const UInt cur_idx = vertex_count;
    $if(cur_idx < ws.max_verts) {
      const bool allow_signed = is_cam && scene && bidir_scene_may_have_ray_portal(*scene);
      const std::uint32_t stream_id = is_cam ? 1u : 2u;
      samplers::pcg::Stream rng{};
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
      const MltWalkStream next_rand{sampler, write_pss, ws.cursor, stream_id, kMMLTStreams};

      const SurfaceHistory cur_hist{ws.history};
      const Bool is_primary =
          Bool{is_cam} & (cur_idx == 1u) &
          (cur_hist.transparent_bounce() == 0u) & (cur_hist.portal_bounce() == 0u);
      const Bool crossed_portal = Bool{is_cam} & ((ws.walk_flags & 1u) != 0u);
      const Bool ao_bounce =
          (is_cam && surf_opts.ambient_occlusion_bounce_approximation)
              ? bidir_is_ao_bounce(cur_hist, params)
              : Bool{false};
      const Float ray_tmax =
          (is_cam && surf_opts.ambient_occlusion_bounce_approximation)
              ? bidir_ao_ray_tmax(scene, params, ao_bounce, ws.mis_origin_obj)
              : Float{kInfDist};

      const Float3 ray_o = ws.ray_o;
      const Float3 ray_d = ws.ray_d;
      const Bool opaque_bg = params.transparent_background == 0u;
      Var<BidirVertexGpu> prev = verts.read((cur_idx - 1u) * num_lanes + lane);
      const Float tri_t = select(ray_tmax, hit.t, hit.hit != 0u);
      MediumSegment medium{surf_opts.media, track, params, cur_hist, ray_o, ray_d,
                           tri_t, ws.skip_inst, ws.skip_prim, ws.replay_seed, ws.sample_iter};
      const auto camera_term = [&](const Float3 &radiance) {
        if (terms) {
          const auto value = Contribution::emission(sanitize_radiance(radiance, allow_signed), cur_hist);
          (*terms)[cur_idx] += sanitize_radiance(value.resolve(params, allow_signed), allow_signed);
        }
      };
      Float distance = select(light_meta.scene_radius * 2.0f, tri_t, hit.hit != 0u);
      Bool handled = false;
      Bool ao_term_imm = false;
      UInt ao_def_flags = 0u;
      Float3 cam_primary_al = make_float3(0.0f);
      Bool has_cam_primary_al = false;
      Var<BidirDistantLightHit> dist_hit{};
      const StridedVertices sv{verts, lane, num_lanes};
      std::optional<BidirCameraWalkReceiver> cam_rcvr;
      if (is_cam) {
        cam_rcvr.emplace(bidir_camera_walk_receiver(scene, sv, cur_idx, cur_hist));
        $if(!ao_bounce) {
          $if(is_primary) {
            const auto al = bidir_accumulate_forward_analytic_lights(
                scene, light_meta, params, ray_o, ray_d, tri_t, cur_hist,
                Bool{false}, &cam_rcvr->rcvr, medium.input());
            if (terms) {
              medium.limit(al.opaque_t);
              camera_term(ws.beta * al.radiance);
            } else {
              cam_primary_al = sanitize_radiance(al.radiance, allow_signed);
              has_cam_primary_al = !is_zero_radiance(cam_primary_al, allow_signed);
            }
            $if(al.terminated) {
              Var<BidirVertexGpu> vl{};
              vl.p = ray_o + ray_d * al.opaque_t;
              vl.ng = -ray_d;
              vl.ns = -ray_d;
              vl.emission = cam_primary_al;
              vl.wo = -ray_d;
              vl.beta = ws.beta;
              vl.incident_history = ws.history;
              vl.pdf_fwd = 1.0f;
              vl.spec_eta = 1.0f;
              vl.inst_id = kInvalidId;
              vl.prim_id = kInvalidId;
              vl.light_dist_idx = kInvalidId;
              vl.packed_type_flags = pack_type_flags(
                  kVertLight, kFlagEmissive | kFlagCameraOnlyEmission);
              verts.write(cur_idx * num_lanes + lane, vl);
              vertex_count = cur_idx + 1u;
              distance = al.opaque_t;
              handled = true;
            };
          }
          $else {
            const auto al_hit = bidir_intersect_analytic_area_light(
                scene, light_meta, params, ray_o, ray_d, tri_t, cur_hist,
                cam_rcvr->prev_had_transmission, &cam_rcvr->rcvr);
            $if(al_hit.valid) {
              const SubpathEdge al_edge{physical_radiance, cam.is_ortho != 0u,
                  cur_idx, prev, ray_o, ray_d, ws.beta, ws.pdf_fwd};
              auto vl = al_edge.analytic_light(al_hit);
              if (const auto *incident = medium.input()) {
                medium.limit(al_hit.t);
                vl.beta *= incident->transmittance(make_ray(ray_o, ray_d, 0.f, al_hit.t));
              }
              $if(crossed_portal) {
                vl.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
                vl.pdf_fwd = 0.0f;
              };
              verts.write(cur_idx * num_lanes + lane, vl);
              vertex_count = cur_idx + 1u;
              distance = al_hit.t;
              handled = true;
            };
          };
          $if(!handled & (hit.hit == 0u)) {
            dist_hit = bidir_intersect_distant_light(
                scene, light_meta, params, ray_o, ray_d, cur_hist, &cam_rcvr->rcvr);
          };
        };
        if (surf_opts.ambient_occlusion_bounce_approximation) {
          $if(!handled & ao_bounce & (hit.hit != 0u)) {
            bidir_ao_surface_decision(
                scene, ao_bounce, hit.inst, hit.prim, ao_term_imm, ao_def_flags);
          };
        }
      }

      if (surf_opts.media) {
        if (is_cam) { medium.advance(ws.beta, camera_term); }
        else {
          $if(hit.hit != 0u) {
            ws.beta *= surf_opts.media->evaluate(
                *track, params, make_ray(ray_o, ray_d, 0.f, hit.t), cur_hist.shader_state(),
                cur_hist.traversal_visibility(), ws.skip_inst, ws.skip_prim, ws.replay_seed,
                cur_hist.rng_offset(), 0u, false).transmittance;
          };
        }
      }
      $if(!ao_term_imm) {
      prev.scattered_history =
          (is_cam && surf_opts.ambient_occlusion_bounce_approximation)
              ? cur_hist.with_flags(ao_def_flags).bits
              : cur_hist.bits;
      const SubpathEdge edge{is_cam ? physical_radiance : adjoint_importance,
          is_cam ? (cam.is_ortho != 0u) : has_flag(prev, kFlagInfiniteLight),
          cur_idx, prev, ray_o, ray_d, ws.beta, ws.pdf_fwd};

      BidirSurfaceContext surf_ctx{
          scene, params, proj, is_cam ? surf_opts : surf_opts.without_lod_telemetry()};
      const BidirSurfaceEvalInput surf_eval{
          .ray_dP = ws.ray_dP,
          .ray_dD = ws.ray_dD,
          .has_ray_differentials = is_cam,
          .dP_is_at_hit = false,
          .ray_time = kBidirDefaultRayTime,
          .rng_hash = ws.replay_seed,
          .rng_offset = cur_hist.rng_offset(),
          .sample_index = UInt{0u},
          .has_rng = true,
          .full_pixel_idx = ws.full_pixel_idx,
          .record_lod_telemetry = is_cam,
          .lod_telemetry_active = !is_replay,
          .minimum_bsdf_pdf = ws.min_bsdf_pdf,
      };
      const Bool allow_env =
          Bool{is_cam && light_meta.has_background} &
          (opaque_bg | !cur_hist.transparent_background());
      $if(!ao_bounce & !crossed_portal) {
        $if(handled | (hit.hit != 0u) | dist_hit.valid | allow_env | has_cam_primary_al) {
          if (!is_cam) {
            BidirCausticsScope light_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
            edge.complete(sv, {scene, surf_ctx, params}, ws.seg_dist_accum + distance);
          } else {
            edge.complete(sv, {scene, surf_ctx, params}, ws.seg_dist_accum + distance);
          }
        };
      };
      $if(!handled) {
        $if(hit.hit == 0u) {
          if (is_cam) {
            $if(dist_hit.valid) {
              auto vd = edge.distant_light(light_meta, dist_hit);
              vd.emission = sanitize_radiance(vd.emission + cam_primary_al, allow_signed);
              $if(crossed_portal) {
                vd.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
                vd.pdf_fwd = 0.0f;
              };
              verts.write(cur_idx * num_lanes + lane, vd);
              vertex_count = cur_idx + 1u;
            }
            $elif(allow_env) {
              const UInt env_lcg = bidir_shader_lcg_state(
                  ws.replay_seed, cur_hist.rng_offset(), ws.sample_iter);
              auto venv = edge.environment(
                  scene, light_meta, params, &cam_rcvr->rcvr, ws.ray_dD, env_lcg);
              $if(ao_bounce) {
                venv.emission = sanitize_radiance(
                    venv.emission * params.ambient_occlusion_factor, allow_signed);
                venv.packed_type_flags |= pack_type_flags(0u, kFlagCameraOnlyEmission);
              };
              venv.emission = sanitize_radiance(venv.emission + cam_primary_al, allow_signed);
              $if(crossed_portal) {
                venv.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
                venv.pdf_fwd = 0.0f;
              };
              $if(!is_zero_radiance(venv.emission, allow_signed)) {
                verts.write(cur_idx * num_lanes + lane, venv);
                vertex_count = cur_idx + 1u;
              };
            }
            $elif(has_cam_primary_al) {
              Var<BidirVertexGpu> vl{};
              vl.p = ray_o + ray_d * (light_meta.scene_radius * 2.0f);
              vl.ng = -ray_d;
              vl.ns = -ray_d;
              vl.emission = cam_primary_al;
              vl.wo = -ray_d;
              vl.beta = ws.beta;
              vl.incident_history = ws.history;
              vl.pdf_fwd = select(edge.pdf, 0.0f, crossed_portal);
              vl.spec_eta = 1.0f;
              vl.inst_id = kInvalidId;
              vl.prim_id = kInvalidId;
              vl.light_dist_idx = kInvalidId;
              vl.packed_type_flags = pack_type_flags(
                  kVertLight, kFlagEmissive | kFlagCameraOnlyEmission |
                                  select(0u, kFlagPortalExit, crossed_portal));
              verts.write(cur_idx * num_lanes + lane, vl);
              vertex_count = cur_idx + 1u;
            };
          }
        }
        $else {
          const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
          struct MmltSubsurfaceDraw {
            PssSamplerDsl &sampler;
            const MltWalkStream &next_rand;
            const Bool &write_pss;
            const UInt &cur_idx;
            [[nodiscard]] Float draw_ov(UInt ov_dim) const noexcept {
              Float u = 0.0f;
              $if(write_pss & !sampler.is_replay) { u = sampler.step_rng->next_float(); }
              $else { u = samplers::pcg::sample(sampler.replay_seed, ov_dim); };
              return u;
            }
            [[nodiscard]] Float2 entry_or_disk() noexcept { return samplers::draw_2d(next_rand); }
            [[nodiscard]] Float resample() noexcept { return next_rand(); }
            [[nodiscard]] Float2 exit_bsdf() noexcept { return samplers::draw_2d(next_rand); }
            [[nodiscard]] UInt lcg_seed() const noexcept {
              const UInt ov_base = kMaxPSSDims + cur_idx * 1540u;
              return cast<luisa::uint>(draw_ov(ov_base) * 16777216.0f) ^ (cur_idx * 0x9e3779b9u);
            }
            [[nodiscard]] Float walk_step(UInt st, UInt sl) const noexcept {
              const UInt ov_base = kMaxPSSDims + cur_idx * 1540u;
              return draw_ov(ov_base + 1u + st * 6u + sl);
            }
          };
          MmltSubsurfaceDraw mmlt_sss_draw{sampler, next_rand, write_pss, cur_idx};
          SurfaceStep step;
          if (!is_cam) {
            BidirCausticsScope light_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
            step.record(edge, scene, surf_ctx, params, ray, hit, hit.t, ws.max_verts,
                        [&] { return samplers::draw_zyx(next_rand); },
                        nullptr, surf_eval, static_cast<MmltSubsurfaceDraw *>(nullptr));
          } else {
            step.record(edge, scene, surf_ctx, params, ray, hit, hit.t, ws.max_verts,
                        [&] { return samplers::draw_zyx(next_rand); },
                        &cam_rcvr->rcvr, surf_eval, &mmlt_sss_draw);
          }
          Bool recv_ok = true;
          const Bool non_advancing_pass =
              (step.is_transparent | (Bool{is_cam} & step.is_portal)) &
              !has_flag(step.vertex, kFlagEmissive) &
              step.valid;
          if (is_cam) {
            $if(is_primary & has_cam_primary_al & !non_advancing_pass) {
              $if(!step.vertex_valid | has_flag(step.vertex, kFlagSubsurfaceExit)) {
                Var<BidirVertexGpu> vl{};
                vl.p = ray_o + ray_d * hit.t;
                vl.ng = -ray_d;
                vl.ns = -ray_d;
                vl.emission = cam_primary_al;
                vl.wo = -ray_d;
                vl.beta = ws.beta;
                vl.incident_history = ws.history;
                vl.pdf_fwd = edge.pdf;
                vl.spec_eta = 1.0f;
                vl.inst_id = kInvalidId;
                vl.prim_id = kInvalidId;
                vl.light_dist_idx = kInvalidId;
                vl.packed_type_flags = pack_type_flags(
                    kVertLight, kFlagEmissive | kFlagCameraOnlyEmission);
                verts.write(cur_idx * num_lanes + lane, vl);
                vertex_count = cur_idx + 1u;
                $if(!step.vertex_valid) { recv_ok = false; };
              }
              $else {
                step.vertex.emission = sanitize_radiance(step.vertex.emission + cam_primary_al, allow_signed);
                step.vertex.packed_type_flags |= pack_type_flags(
                    0u, kFlagEmissive | select(0u, kFlagCameraOnlyEmission,
                                               !has_flag(step.vertex, kFlagEmissive)));
              };
            };
          } else {
            BidirCausticsScope light_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
            recv_ok = bidir_complete_light_first_hit(
                scene, light_meta, params, sv, cur_idx, hit.inst, ray_d, step,
                [&](const auto &v0_adj) { verts.write(lane, v0_adj); });
          }

          $if(recv_ok & step.vertex_valid) {
            $if(non_advancing_pass) {
              if (is_cam) {
                Float next_dP = ws.ray_dP;
                Float next_dD = ws.ray_dD;
                advance_bidir_ray_cone(ws.ray_dP, ws.ray_dD, hit.t, step.roughness_sq,
                                       step.is_transparent, step.is_delta, next_dP, next_dD);
                ws.ray_dP = next_dP;
                ws.ray_dD = next_dD;
              }
              $if(Bool{is_cam} & step.is_portal) {
                ws.walk_flags |= 1u;
                ws.seg_dist_accum = 0.0f;
                ws.pdf_fwd = 0.0f;
              }
              $else {
                if (is_cam) {
                  $if(SurfaceHistory{step.vertex.scattered_history}.portal_bounce() >
                      cur_hist.portal_bounce()) {
                    ws.walk_flags |= 1u;
                  };
                }
                ws.seg_dist_accum += hit.t;
                ws.pdf_fwd = select(0.0f, ws.pdf_fwd * step.bsdf_pick_pdf, ws.pdf_fwd > 0.0f);
              };
              ws.ray_o = step.origin;
              ws.ray_d = step.direction;
              ws.beta = step.beta;
              ws.skip_inst = step.next_skip_inst;
              ws.skip_prim = step.next_skip_prim;
              ws.min_bsdf_pdf = step.next_min_bsdf_pdf;
              ws.history = step.vertex.scattered_history;
              emit_same();
            }
            $else {
              $if(crossed_portal) {
                step.vertex.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit);
                step.vertex.pdf_fwd = 0.0f;
              };
              verts.write(cur_idx * num_lanes + lane, step.vertex);
              vertex_count = cur_idx + 1u;
              ws.walk_flags &= ~1u;
              ws.seg_dist_accum = 0.0f;

              $if(step.valid & (cur_idx + 1u < ws.max_verts)) {
                Bool alive = true;
                $if(cur_idx >= 3u) {
                  const Float q = min(
                      0.95f,
                      max(0.05f, max_component(abs(step.beta)) / max(max_component(abs(ws.beta)), 1.0e-6f)));
                  $if(next_rand() > q) { alive = false; }
                  $else { step.beta /= q; };
                };
                $if(alive) {
                  if (is_cam) {
                    $if(!has_flag(step.vertex, kFlagTransparentPass) & !step.is_portal) {
                      ws.mis_origin_obj = bidir_instance_source_object(scene, step.next_skip_inst);
                    };
                    Float next_dP = ws.ray_dP;
                    Float next_dD = ws.ray_dD;
                    advance_bidir_ray_cone(ws.ray_dP, ws.ray_dD, hit.t, step.roughness_sq,
                                           step.is_transparent, step.is_delta, next_dP, next_dD);
                    ws.ray_dP = next_dP;
                    ws.ray_dD = next_dD;
                  }
                  ws.ray_o = step.origin;
                  ws.ray_d = step.direction;
                  ws.beta = step.beta;
                  ws.pdf_fwd = step.pdf;
                  ws.min_bsdf_pdf = step.next_min_bsdf_pdf;
                  ws.skip_inst = step.next_skip_inst;
                  ws.skip_prim = step.next_skip_prim;
                  ws.history = step.vertex.scattered_history;
                  emit();
                };
              };
            };
          };
        };
      };
      }; // $if(!ao_term_imm)

      $if(write_pss) {
        auto ch = chains.read(lane);
        ch.rng_state = rng.state;
        ch.max_used_dim = sampler.max_used_dim;
        chains.write(lane, ch);
      };
    };
  }
};

} // namespace psycles::render::detail::mmlt
