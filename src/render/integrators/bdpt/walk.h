#pragma once

#include "../transport/bidir/traversal.h"

#include "../../samplers/pcg.h"
#include "../transport/bidir/endpoints.h"
#include "state.h"
#include "sampling.h"
#include "../../sensors/pixel_index.h"
#include "../../sensors/raster_layout.h"
#include "../../schedule/coro/residency.h"
#include "../transport/bidir/step.h"
#include "../transport/bidir/medium_segment.h"

namespace psycles::render::detail::bdpt {

using namespace bidir;

// A logical lane identifies the stored vertices across compaction. The
// full raster address and absolute sample select the random stream.
struct Walk {
  const std::shared_ptr<SceneData> &scene;
  CameraProjection proj;
  const BidirLightMeta &light_meta;
  const BufferVar<BidirVertexGpu> &vertices;
  UInt &vertex_count;
  const BufferFloat *cam_transparency{nullptr};
  Var<BdptWalkStateGpu> &ws;
  const Var<RenderKernelParameters> &params;
  const Var<BidirCameraParams> &cam;
  const UInt &lane;
  const UInt &num_lanes;
  const UInt &max_v;
  const BufferFloat *cam_rgb{nullptr};
  bool record_primary_direct{true};
  BidirSurfaceContextOptions surf_opts{};
  MediumTrack *track{nullptr};

  template<typename Emit>
  void start_camera(UInt p_off, UInt p_cnt, UInt sample_first, Emit &&emit) const noexcept {
    const UInt pix = p_off + (lane % p_cnt);
    const UInt sample_id = sample_first + (lane / p_cnt);
    const UInt px = pix % cam.window_w;
    const UInt py = pix / cam.window_w;
    auto rng = camera_rng(params.seed, sensors::full_raster_pixel(cam, px, py), sample_id);
    const Float2 u_sub = rng.next_float2();
    Float2 u_lens = make_float2(0.0f);
    $if(cam.has_dof != 0u) {
      u_lens = rng.next_float2();
    };
    const auto cam_ray = bidir_camera_generate_ray(cam, px, py, u_sub, u_lens);
    $if(!cam_ray.valid | (max_v == 0u)) {
      $if(!cam_ray.valid) {
        if (cam_transparency != nullptr) {
          static_cast<void>(cam_transparency->atomic(pix).fetch_add(1.0f));
        }
      };
      vertex_count = 0u;
    }
    $else {
      const auto v0 = camera_endpoint(cam, cam_ray, params.max_bounces);
      vertices.write(lane, v0);
      vertex_count = 1u;

      ws.ray_o = cam_ray.origin;
      ws.ray_d = cam_ray.dir;
      ws.beta = make_float3(1.0f);
      ws.pdf_fwd = cam_ray.pdf_we_dir;
      ws.skip_inst = kInvalidId;
      ws.skip_prim = kInvalidId;
      ws.history = v0.scattered_history;
      ws.pixel_idx = pix;
      ws.ray_dP = cam_ray.dP;
      ws.ray_dD = cam_ray.dD;
      ws.rng_hash = params.seed ^ sensors::full_raster_pixel(cam, px, py);
      ws.sample_id = sample_id;
      ws.rng_state = rng.state;
      ws.rng_inc = rng.inc;
      ws.min_bsdf_pdf = std::numeric_limits<float>::max();
      ws.seg_dist_accum = 0.0f;
      ws.walk_flags = 0u;
      ws.mis_origin_obj = kInvalidId;
      $if(max_v > 1u) {
        emit();
      };
    };
  }

  template<typename Emit, typename EmitSame>
  void step_camera(UInt /*step_idx*/, const Var<SubpathHit> &hit,
                   Emit &&emit, EmitSame &&emit_same) const noexcept {
    const bool allow_signed = scene && bidir_scene_may_have_ray_portal(*scene);
    samplers::pcg::Stream rng{};
    rng.state = ws.rng_state;
    rng.inc = ws.rng_inc;
    const UInt cur_idx = vertex_count;
    const SurfaceHistory cur_hist{ws.history};
    const Bool is_primary =
        (cur_idx == 1u) & (cur_hist.transparent_bounce() == 0u) & (cur_hist.portal_bounce() == 0u);
    const Bool crossed_portal = (ws.walk_flags & 1u) != 0u;
    const Float3 ray_o = ws.ray_o;
    const Float3 ray_d = ws.ray_d;
    const Bool opaque_bg = params.transparent_background == 0u;
    const Bool ao_bounce =
        surf_opts.ambient_occlusion_bounce_approximation
            ? bidir_is_ao_bounce(cur_hist, params)
            : Bool{false};
    const Float ray_tmax =
        surf_opts.ambient_occlusion_bounce_approximation
            ? bidir_ao_ray_tmax(scene, params, ao_bounce, ws.mis_origin_obj)
            : Float{kInfDist};
    const Float tri_t = select(ray_tmax, hit.t, hit.hit != 0u);
    Var<BidirAnalyticAreaHit> al_hit{};
    al_hit.valid = false;
    Bool terminated_primary = false;
    const StridedVertices camera{vertices, lane, num_lanes};
    const auto cam_rcvr = bidir_camera_walk_receiver(
        scene, camera, cur_idx, cur_hist);
    MediumSegment medium{surf_opts.media, track, params, cur_hist, ray_o, ray_d, tri_t,
                         ws.skip_inst, ws.skip_prim, ws.rng_hash, ws.sample_id};
    $if(!ao_bounce) {
      $if(is_primary) {
        const auto al = bidir_accumulate_forward_analytic_lights(
            scene, light_meta, params, ray_o, ray_d, tri_t, cur_hist,
            Bool{false}, &cam_rcvr.rcvr, medium.input());
        medium.limit(al.opaque_t);
        if (record_primary_direct && cam_rgb != nullptr) {
          const auto value = Contribution::emission(
              sanitize_radiance(ws.beta * al.radiance, allow_signed), cur_hist);
          const Float3 resolved = sanitize_radiance(value.resolve(params, allow_signed), allow_signed);
          $if(!is_zero_radiance(resolved, allow_signed)) {
            atomic_splat_rgb(*cam_rgb, ws.pixel_idx, resolved, allow_signed);
          };
        }
        terminated_primary = al.terminated;
      }
      $else {
        al_hit = bidir_intersect_analytic_area_light(
            scene, light_meta, params, ray_o, ray_d, tri_t, cur_hist,
            cam_rcvr.prev_had_transmission, &cam_rcvr.rcvr);
      };
    };
    if (surf_opts.media) {
      $if(al_hit.valid) { medium.limit(al_hit.t); };
      medium.advance(ws.beta, [&](const Float3 &emission) {
        if (cam_rgb) {
          const auto value = Contribution::emission(sanitize_radiance(emission, allow_signed), cur_hist);
          const Float3 resolved = sanitize_radiance(value.resolve(params, allow_signed), allow_signed);
          $if(!is_zero_radiance(resolved, allow_signed)) {
            atomic_splat_rgb(*cam_rgb, ws.pixel_idx, resolved, allow_signed);
          };
        }
      });
    }
    $if(!terminated_primary) {
    Var<BidirDistantLightHit> dist_hit{};
    $if(!ao_bounce & !al_hit.valid & (hit.hit == 0u)) {
      dist_hit = bidir_intersect_distant_light(
          scene, light_meta, params, ray_o, ray_d, cur_hist, &cam_rcvr.rcvr);
    };
    Bool ao_term_imm = false;
    UInt ao_def_flags = 0u;
    if (surf_opts.ambient_occlusion_bounce_approximation) {
      $if(ao_bounce & (hit.hit != 0u)) {
        bidir_ao_surface_decision(
            scene, ao_bounce, hit.inst, hit.prim, ao_term_imm, ao_def_flags);
      };
    }
    $if(!ao_term_imm) {
    Var<BidirVertexGpu> prev = vertices.read((cur_idx - 1u) * num_lanes + lane);
    prev.scattered_history =
        surf_opts.ambient_occlusion_bounce_approximation
            ? cur_hist.with_flags(ao_def_flags).bits
            : cur_hist.bits;
    const SubpathEdge edge{physical_radiance, cam.is_ortho != 0u,
        cur_idx, prev, ray_o, ray_d, ws.beta, ws.pdf_fwd};

    BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
    const UInt px = ws.pixel_idx % cam.window_w;
    const UInt py = ws.pixel_idx / cam.window_w;
    const UInt full_px = sensors::full_raster_pixel(cam, px, py);
    const BidirSurfaceEvalInput cam_eval{
        .ray_dP = ws.ray_dP,
        .ray_dD = ws.ray_dD,
        .has_ray_differentials = true,
        .dP_is_at_hit = false,
        .ray_time = kBidirDefaultRayTime,
        .rng_hash = ws.rng_hash,
        .rng_offset = cur_hist.rng_offset(),
        .sample_index = ws.sample_id,
        .has_rng = true,
        .full_pixel_idx = full_px,
        .record_lod_telemetry = true,
        .minimum_bsdf_pdf = ws.min_bsdf_pdf,
    };
    const Float distance = select(select(light_meta.scene_radius * 2.0f, tri_t, hit.hit != 0u),
                                  al_hit.t, al_hit.valid);
    const Bool trans_bg_miss =
        (hit.hit == 0u) & !al_hit.valid & !dist_hit.valid &
        !opaque_bg &
        cur_hist.transparent_background();
    $if(!ao_bounce & !crossed_portal) {
      $if(al_hit.valid | (hit.hit != 0u) | dist_hit.valid |
          (Bool{light_meta.has_background} & !trans_bg_miss)) {
        edge.complete(camera, {scene, surf_ctx, params}, ws.seg_dist_accum + distance);
      };
    };
    $if(al_hit.valid) {
      auto vl = edge.analytic_light(al_hit);
      $if(crossed_portal) {
        vl.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
        vl.pdf_fwd = 0.0f;
      };
      vertices.write(cur_idx * num_lanes + lane, vl);
      vertex_count = cur_idx + 1u;
    }
    $elif(hit.hit == 0u) {
      $if(!opaque_bg & cur_hist.transparent_background()) {
        if (cam_transparency != nullptr) {
          static_cast<void>(
              cam_transparency->atomic(ws.pixel_idx).fetch_add(average_transparency(ws.beta)));
        }
      };
      $if(dist_hit.valid) {
        auto vd = edge.distant_light(light_meta, dist_hit);
        $if(crossed_portal) {
          vd.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
          vd.pdf_fwd = 0.0f;
        };
        vertices.write(cur_idx * num_lanes + lane, vd);
        vertex_count = cur_idx + 1u;
      }
      $elif(opaque_bg | !cur_hist.transparent_background()) {
        if (light_meta.has_background) {
          const UInt env_lcg = bidir_shader_lcg_state(
              ws.rng_hash, cur_hist.rng_offset(), ws.sample_id);
          auto venv = edge.environment(
              scene, light_meta, params, &cam_rcvr.rcvr, ws.ray_dD, env_lcg);
          $if(ao_bounce) {
            venv.emission = sanitize_radiance(
                venv.emission * params.ambient_occlusion_factor, allow_signed);
            venv.packed_type_flags |= pack_type_flags(0u, kFlagCameraOnlyEmission);
          };
          $if(crossed_portal) {
            venv.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit | kFlagCameraOnlyEmission);
            venv.pdf_fwd = 0.0f;
          };
          $if(!is_zero_radiance(venv.emission, allow_signed)) {
            vertices.write(cur_idx * num_lanes + lane, venv);
            vertex_count = cur_idx + 1u;
          };
        }
      };
    }
    $else {
      const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
      SurfaceStep step;
      BidirPcgSubsurfaceDraw sss_draw{rng};
      step.record(edge, scene, surf_ctx, params, ray, hit, hit.t, max_v,
                  [&] { return rng.next_float3(); }, &cam_rcvr.rcvr, cam_eval, &sss_draw);
      if (cam_transparency != nullptr) {
        $if(step.transparency_add > 0.0f) {
          static_cast<void>(
              cam_transparency->atomic(ws.pixel_idx).fetch_add(step.transparency_add));
        };
      }

      $if(step.vertex_valid) {
        const Bool non_advancing_pass =
            (step.is_transparent | step.is_portal) &
            !has_flag(step.vertex, kFlagEmissive) &
            step.valid;
        $if(non_advancing_pass) {
          Float next_dP = ws.ray_dP;
          Float next_dD = ws.ray_dD;
          advance_bidir_ray_cone(ws.ray_dP, ws.ray_dD, hit.t, step.roughness_sq,
                                 step.is_transparent, step.is_delta, next_dP, next_dD);
          $if(step.is_portal) {
            ws.walk_flags |= 1u;
            ws.seg_dist_accum = 0.0f;
            ws.pdf_fwd = 0.0f;
          }
          $else {
            $if(SurfaceHistory{step.vertex.scattered_history}.portal_bounce() >
                cur_hist.portal_bounce()) {
              ws.walk_flags |= 1u;
            };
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
          ws.ray_dP = next_dP;
          ws.ray_dD = next_dD;
          emit_same();
        }
        $else {
          $if(crossed_portal) {
            step.vertex.packed_type_flags |= pack_type_flags(0u, kFlagPortalExit);
            step.vertex.pdf_fwd = 0.0f;
          };
          vertices.write(cur_idx * num_lanes + lane, step.vertex);
          vertex_count = cur_idx + 1u;
          ws.walk_flags &= ~1u;
          ws.seg_dist_accum = 0.0f;

          $if(step.valid & (cur_idx + 1u < max_v)) {
            Bool alive = true;
            $if(cur_idx >= 3u) {
              const Float q = min(0.95f, max(0.05f, max_component(abs(step.beta)) / max(max_component(abs(ws.beta)), 1.0e-6f)));
              $if(rng.next_float() > q) { alive = false; }
              $else { step.beta /= q; };
            };
            $if(alive) {
              $if(!has_flag(step.vertex, kFlagTransparentPass) & !step.is_portal) {
                ws.mis_origin_obj = bidir_instance_source_object(scene, step.next_skip_inst);
              };
              Float next_dP = ws.ray_dP;
              Float next_dD = ws.ray_dD;
              advance_bidir_ray_cone(ws.ray_dP, ws.ray_dD, hit.t, step.roughness_sq,
                                     step.is_transparent, step.is_delta, next_dP, next_dD);
              ws.ray_o = step.origin;
              ws.ray_d = step.direction;
              ws.beta = step.beta;
              ws.pdf_fwd = step.pdf;
              ws.min_bsdf_pdf = step.next_min_bsdf_pdf;
              ws.skip_inst = step.next_skip_inst;
              ws.skip_prim = step.next_skip_prim;
              ws.history = step.vertex.scattered_history;
              ws.ray_dP = next_dP;
              ws.ray_dD = next_dD;
              emit();
            };
          };
        };
      };
    };
    }; // $if(!ao_term_imm)
    }; // $if(!terminated_primary)
    ws.rng_state = rng.state;
  }

  template<typename Emit>
  void start_light(UInt p_off, UInt p_cnt, UInt sample_first, Emit &&emit) const noexcept {
    const UInt pix = p_off + (lane % p_cnt);
    const UInt sample_id = sample_first + (lane / p_cnt);
    const UInt light_hash = params.seed ^ sensors::full_raster_pixel(params, pix);
    auto rng = light_rng(params.seed, sensors::full_raster_pixel(params, pix), sample_id);
    vertex_count = 0u;
    $if((max_v > 0u) & (light_meta.light_dist_count > 0u)) {
      const Float u_l = rng.next_float();
      const Float2 u_p = rng.next_float2();
      const Float2 u_d = rng.next_float2();
      // The independent s == 1 sample continues this stream even if
      // the chosen emission point is dark and no light ray is traced.
      ws.rng_state = rng.state;
      ws.rng_inc = rng.inc;
      ws.rng_hash = light_hash;
      ws.sample_id = sample_id;
      ws.min_bsdf_pdf = std::numeric_limits<float>::max();
      ws.seg_dist_accum = 0.0f;
      ws.walk_flags = 0u;
      ws.mis_origin_obj = kInvalidId;
      start_emitter(scene, light_meta, params, u_l, u_p, u_d, [&](const auto &le, const auto &v0) {
        vertices.write(lane, v0);
        vertex_count = 1u;

        $if(max_v > 1u) {
          const Float3 ray_o = select(offset_ray_origin_dir(le.origin, le.ng, le.dir),
                                      le.origin, le.is_infinite);
          ws.ray_o = ray_o;
          ws.ray_d = le.dir;
          ws.beta = v0.beta;
          ws.pdf_fwd = select(le.pdf_dir, le.pdf_pos, le.is_infinite);
          ws.skip_inst = kInvalidId;
          ws.skip_prim = kInvalidId;
          ws.history = v0.scattered_history;
          emit();
        };
      });
    };
  }

  template<typename Emit, typename EmitSame>
  void step_light(UInt /*step_idx*/, const Var<SubpathHit> &hit,
                  Emit &&emit, EmitSame &&emit_same) const noexcept {
    $if(hit.hit != 0u) {
      samplers::pcg::Stream rng{};
      rng.state = ws.rng_state;
      rng.inc = ws.rng_inc;
      const UInt cur_idx = vertex_count;
      const auto ray = make_ray(ws.ray_o, ws.ray_d, 0.0f, kInfDist);
      const SurfaceHistory light_hist{ws.history};
      if (surf_opts.media) {
        ws.beta *= surf_opts.media->evaluate(*track,
            params, make_ray(ws.ray_o, ws.ray_d, 0.0f, hit.t), light_hist.shader_state(),
            light_hist.traversal_visibility(), ws.skip_inst, ws.skip_prim, ws.rng_hash,
            light_hist.rng_offset(), ws.sample_id, false).transmittance;
      }
      Var<BidirVertexGpu> prev = vertices.read((cur_idx - 1u) * num_lanes + lane);
      prev.scattered_history = light_hist.bits;
      const SubpathEdge edge{adjoint_importance, has_flag(prev, kFlagInfiniteLight),
          cur_idx, prev, ws.ray_o, ws.ray_d, ws.beta, ws.pdf_fwd};
      BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
      BidirCausticsScope light_caustics{surf_ctx.kg, Bool{true}, Bool{true}};
      const BidirSurfaceEvalInput light_eval{
          .has_ray_differentials = false,
          .ray_time = kBidirDefaultRayTime,
          .rng_hash = ws.rng_hash,
          .rng_offset = light_hist.rng_offset(),
          .sample_index = ws.sample_id,
          .has_rng = true,
          .record_lod_telemetry = false,
          .minimum_bsdf_pdf = ws.min_bsdf_pdf,
      };
      const StridedVertices light{vertices, lane, num_lanes};
      edge.complete(light, {scene, surf_ctx, params}, ws.seg_dist_accum + hit.t);
      SurfaceStep step;
      step.record(edge, scene, surf_ctx, params, ray, hit, hit.t, max_v,
                  [&] { return rng.next_float3(); }, nullptr, light_eval);
      const Bool recv_ok = bidir_complete_light_first_hit(
          scene, light_meta, params, light, cur_idx, hit.inst, ws.ray_d, step,
          [&](const auto &v0_adj) { vertices.write(lane, v0_adj); });
      $if(recv_ok) {
        if (cam_transparency != nullptr) {
          $if(step.transparency_add > 0.0f) {
            static_cast<void>(
                cam_transparency->atomic(ws.pixel_idx).fetch_add(step.transparency_add));
          };
        }

        const Bool non_advancing_pass =
            step.is_transparent & !has_flag(step.vertex, kFlagEmissive) & step.valid;
        $if(non_advancing_pass) {
          ws.seg_dist_accum += hit.t;
          ws.pdf_fwd = select(0.0f, ws.pdf_fwd * step.bsdf_pick_pdf, ws.pdf_fwd > 0.0f);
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
          vertices.write(cur_idx * num_lanes + lane, step.vertex);
          vertex_count = cur_idx + 1u;
          ws.seg_dist_accum = 0.0f;

          $if(step.valid & (cur_idx + 1u < max_v)) {
            Bool alive = true;
            $if(cur_idx >= 3u) {
              const Float q = min(0.95f, max(0.05f, max_component(step.beta) / max(max_component(ws.beta), 1.0e-6f)));
              $if(rng.next_float() > q) { alive = false; }
              $else { step.beta /= q; };
            };
            $if(alive) {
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
      ws.rng_state = rng.state;
    };
  }
};

} // namespace psycles::render::detail::bdpt
