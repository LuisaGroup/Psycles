#pragma once

#include "../../samplers/pcg.h"
#include "../transport/bidir/endpoints.h"
#include "state.h"
#include "sampling.h"
#include "../../sensors/pixel_index.h"
#include "../../sensors/raster_layout.h"
#include "../../schedule/coro/residency.h"
#include "../transport/bidir/step.h"

namespace psycles::render::detail::bdpt {

using namespace bidir;

// Per-logical-lane BDPT state. Only the emitter knows whether the next
// intersection lives in an explicit queue or in the suspended lane's frame.
// The lane identifies storage across compaction. It never seeds the path.
struct Walk {
  const std::shared_ptr<SceneData> &scene;
  CameraProjection proj;
  const BidirLightMeta &light_meta;
  const BufferVar<BidirVertexGpu> &vertices;
  const BufferUInt &counts;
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
      counts.write(lane, 0u);
    }
    $else {
      const auto v0 = camera_endpoint(cam, cam_ray);
      vertices.write(lane, v0);
      counts.write(lane, 1u);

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
      $if(max_v > 1u) {
        emit();
      };
    };
  }

  template<typename Emit>
  void step_camera(UInt cur_idx, const Var<WfTraceHitGpu> &hit, Emit &&emit) const noexcept {
    samplers::pcg::Stream rng{};
    rng.state = ws.rng_state;
    rng.inc = ws.rng_inc;
    const Float3 ray_o = ws.ray_o;
    const Float3 ray_d = ws.ray_d;
    const Bool opaque_bg = scheduler::pin_coro_predicate(params.transparent_background == 0u);
    const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
    Var<BidirAnalyticAreaHit> al_hit{};
    al_hit.valid = false;
    Bool terminated_primary = false;
    const StridedVertices camera{vertices, lane, num_lanes};
    const auto cam_rcvr = bidir_camera_walk_receiver(
        scene, camera, cur_idx, SurfaceHistory{ws.history});
    $if(cur_idx == 1u) {
      const auto al = bidir_accumulate_forward_analytic_lights(
          scene, light_meta, params, ray_o, ray_d, tri_t, SurfaceHistory{ws.history},
          Bool{false}, &cam_rcvr.rcvr);
      if (record_primary_direct && cam_rgb != nullptr) {
        const auto value = Contribution::emission(
            sanitize_radiance(ws.beta * al.radiance), SurfaceHistory{ws.history});
        const Float3 resolved = sanitize_radiance(value.resolve(params));
        $if(!is_black(resolved)) {
          wf_atomic_add_rgb3(*cam_rgb, ws.pixel_idx, resolved);
        };
      }
      terminated_primary = al.terminated;
    }
    $else {
      al_hit = bidir_intersect_analytic_area_light(
          scene, light_meta, params, ray_o, ray_d, tri_t, SurfaceHistory{ws.history},
          cam_rcvr.prev_had_transmission, &cam_rcvr.rcvr);
    };
    $if(!terminated_primary) {
    Var<BidirDistantLightHit> dist_hit{};
    $if(!al_hit.valid & (hit.hit == 0u)) {
      dist_hit = bidir_intersect_distant_light(
          scene, light_meta, params, ray_o, ray_d, SurfaceHistory{ws.history}, &cam_rcvr.rcvr);
    };
    Var<BidirVertexGpu> prev = vertices.read((cur_idx - 1u) * num_lanes + lane);
    const SubpathEdge edge{physical_radiance, cam.is_ortho != 0u,
        cur_idx, prev, ray_o, ray_d, ws.beta, ws.pdf_fwd};

    BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts};
    const SurfaceHistory cur_hist{ws.history};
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
    };
    const Float distance = select(select(light_meta.scene_radius * 2.0f, tri_t, hit.hit != 0u),
                                  al_hit.t, al_hit.valid);
    const Bool trans_bg_miss =
        (hit.hit == 0u) & !al_hit.valid & !dist_hit.valid &
        !opaque_bg &
        SurfaceHistory{ws.history}.transparent_background();
    $if(al_hit.valid | (hit.hit != 0u) | dist_hit.valid |
        (Bool{light_meta.has_background} & !trans_bg_miss)) {
      edge.complete(camera, {scene, surf_ctx, params}, distance);
    };
    $if(al_hit.valid) {
      const auto vl = edge.analytic_light(al_hit);
      vertices.write(cur_idx * num_lanes + lane, vl);
      counts.write(lane, cur_idx + 1u);
    }
    $elif(hit.hit == 0u) {
      $if(!opaque_bg &
          SurfaceHistory{ws.history}.transparent_background()) {
        if (cam_transparency != nullptr) {
          static_cast<void>(
              cam_transparency->atomic(ws.pixel_idx).fetch_add(average_transparency(ws.beta)));
        }
      };
      $if(dist_hit.valid) {
        const auto vd = edge.distant_light(light_meta, dist_hit);
        vertices.write(cur_idx * num_lanes + lane, vd);
        counts.write(lane, cur_idx + 1u);
      }
      $elif(opaque_bg |
            !SurfaceHistory{ws.history}.transparent_background()) {
        if (light_meta.has_background) {
          const UInt env_lcg = bidir_shader_lcg_state(
              ws.rng_hash, cur_hist.rng_offset(), ws.sample_id);
          const auto venv = edge.environment(
              scene, light_meta, params, &cam_rcvr.rcvr, ws.ray_dD, env_lcg);
          $if(!is_black(venv.emission)) {
            vertices.write(cur_idx * num_lanes + lane, venv);
            counts.write(lane, cur_idx + 1u);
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
        vertices.write(cur_idx * num_lanes + lane, step.vertex);
        counts.write(lane, cur_idx + 1u);

        $if(step.valid) {
          Bool alive = true;
          $if(cur_idx >= 3u) {
            const Float q = min(0.95f, max(0.05f, max_component(step.beta) / max(max_component(ws.beta), 1.0e-6f)));
            $if(rng.next_float() > q) { alive = false; }
            $else { step.beta /= q; };
          };
          $if(alive) {
            Float next_dP = ws.ray_dP;
            Float next_dD = ws.ray_dD;
            advance_bidir_ray_cone(ws.ray_dP, ws.ray_dD, hit.t, step.roughness_sq,
                                   step.is_transparent, step.is_delta, next_dP, next_dD);
            ws.ray_o = step.origin;
            ws.ray_d = step.direction;
            ws.beta = step.beta;
            ws.pdf_fwd = step.pdf;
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
    }; // $if(!terminated_primary)
    ws.rng_state = rng.state;
  }

  template<typename Emit>
  void start_light(UInt p_off, UInt p_cnt, UInt sample_first, Emit &&emit) const noexcept {
    const UInt pix = p_off + (lane % p_cnt);
    const UInt sample_id = sample_first + (lane / p_cnt);
    const UInt light_hash = params.seed ^ sensors::full_raster_pixel(params, pix);
    auto rng = light_rng(params.seed, sensors::full_raster_pixel(params, pix), sample_id);
    counts.write(lane, 0u);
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
      start_emitter(scene, light_meta, params, u_l, u_p, u_d, [&](const auto &le, const auto &v0) {
        vertices.write(lane, v0);
        counts.write(lane, 1u);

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

  template<typename Emit>
  void step_light(UInt cur_idx, const Var<WfTraceHitGpu> &hit, Emit &&emit) const noexcept {
    $if(hit.hit != 0u) {
      samplers::pcg::Stream rng{};
      rng.state = ws.rng_state;
      rng.inc = ws.rng_inc;
      const auto ray = make_ray(ws.ray_o, ws.ray_d, 0.0f, kInfDist);
      Var<BidirVertexGpu> prev = vertices.read((cur_idx - 1u) * num_lanes + lane);
      const SubpathEdge edge{adjoint_importance, has_flag(prev, kFlagInfiniteLight),
          cur_idx, prev, ws.ray_o, ws.ray_d, ws.beta, ws.pdf_fwd};
      BidirSurfaceContext surf_ctx{scene, params, proj, surf_opts.without_lod_telemetry()};
      const SurfaceHistory light_hist{ws.history};
      const BidirSurfaceEvalInput light_eval{
          .has_ray_differentials = false,
          .ray_time = kBidirDefaultRayTime,
          .rng_hash = ws.rng_hash,
          .rng_offset = light_hist.rng_offset(),
          .sample_index = ws.sample_id,
          .has_rng = true,
          .record_lod_telemetry = false,
      };
      const StridedVertices light{vertices, lane, num_lanes};
      edge.complete(light, {scene, surf_ctx, params}, hit.t);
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

        vertices.write(cur_idx * num_lanes + lane, step.vertex);
        counts.write(lane, cur_idx + 1u);

        $if(step.valid) {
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
            ws.skip_inst = hit.inst;
            ws.skip_prim = hit.prim;
            ws.history = step.vertex.scattered_history;
            emit();
          };
        };
      };
      ws.rng_state = rng.state;
    };
  }
};

} // namespace psycles::render::detail::bdpt
