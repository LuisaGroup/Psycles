#pragma once

#include "state.h"
#include "sampling.h"
#include "../../sensors/pixel_index.h"
#include "../../sensors/raster_layout.h"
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
  const BufferVar<BdptWalkStateGpu> &walk_states;
  const Var<RenderKernelParameters> &params;
  const Var<BidirCameraParams> &cam;
  const UInt &lane;
  const UInt &num_lanes;
  const UInt &max_v;

  template<typename Emit>
  void start_camera(UInt p_off, UInt p_cnt, UInt sample_first, Emit &&emit) const noexcept {
    const UInt pix = p_off + (lane % p_cnt);
    const UInt sample_id = sample_first + (lane / p_cnt);
    const UInt px = pix % cam.window_w;
    const UInt py = pix / cam.window_w;
    auto rng = camera_rng(params.seed, sensors::full_raster_pixel(cam, px, py), sample_id);
    const auto cam_ray = bidir_camera_generate_ray(cam, px, py, rng.next_float2());
    $if(!cam_ray.valid | (max_v == 0u)) {
      counts.write(lane, 0u);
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
      vertices.write(lane, v0);
      counts.write(lane, 1u);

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
        Var<WfTraceRayGpu> tr{};
        tr.origin = cam_ray.origin;
        tr.dir = cam_ray.dir;
        tr.t_max = kInfDist;
        tr.skip_inst = kInvalidId;
        tr.skip_prim = kInvalidId;
        emit(tr);
      };
    };
  }

  template<typename Emit>
  void step_camera(UInt cur_idx, const Var<WfTraceHitGpu> &hit, Emit &&emit) const noexcept {
    auto ws = walk_states.read(lane);
    PcgRngDsl rng{};
    rng.state = ws.rng_state;
    rng.inc = ws.rng_inc;
    const Float3 ray_o = ws.ray_o;
    const Float3 ray_d = ws.ray_d;
    const Float tri_t = select(kInfDist, hit.t, hit.hit != 0u);
    const auto al_hit = bidir_intersect_analytic_area_light(
        scene, light_meta, ray_o, ray_d, tri_t);
    Var<BidirVertexGpu> prev = vertices.read((cur_idx - 1u) * num_lanes + lane);
    const SubpathEdge edge{physical_radiance, cam.is_ortho != 0u,
        cur_idx, prev, ray_o, ray_d, ws.beta, ws.pdf_fwd};

    $if(al_hit.valid) {
      const auto vl = edge.analytic_light(al_hit);
      vertices.write(cur_idx * num_lanes + lane, vl);
      counts.write(lane, cur_idx + 1u);
    }
    $elif(hit.hit == 0u) {
      if (light_meta.has_background) {
        const auto venv = edge.environment(light_meta.scene_radius);
        vertices.write(cur_idx * num_lanes + lane, venv);
        counts.write(lane, cur_idx + 1u);
      }
    }
    $else {
      const auto ray = make_ray(ray_o, ray_d, 0.0f, kInfDist);
      BidirSurfaceContext surf_ctx{scene, params, proj};
      SurfaceStep step;
      step.record(edge, scene, surf_ctx, params, ray, hit, hit.t, max_v,
                  [&] { return rng.next_float3(); });

      $if(cur_idx >= 2u) {
        vertices.write((cur_idx - 1u) * num_lanes + lane, prev);
      };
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
          Var<WfTraceRayGpu> tr{};
          tr.origin = step.origin;
          tr.dir = step.direction;
          tr.t_max = kInfDist;
          tr.skip_inst = hit.inst;
          tr.skip_prim = hit.prim;
          emit(tr);
        };
      };
    };
    ws.rng_state = rng.state;
    walk_states.write(lane, ws);
  }

  template<typename Emit>
  void start_light(UInt p_off, UInt p_cnt, UInt sample_first, Emit &&emit) const noexcept {
    const UInt pix = p_off + (lane % p_cnt);
    const UInt sample_id = sample_first + (lane / p_cnt);
    auto rng = light_rng(params.seed, sensors::full_raster_pixel(params, pix), sample_id);
    counts.write(lane, 0u);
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
          vertices.write(lane, v0);
          counts.write(lane, 1u);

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
  }

  template<typename Emit>
  void step_light(UInt cur_idx, const Var<WfTraceHitGpu> &hit, Emit &&emit) const noexcept {
    $if(hit.hit != 0u) {
      auto ws = walk_states.read(lane);
      PcgRngDsl rng{};
      rng.state = ws.rng_state;
      rng.inc = ws.rng_inc;
      const auto ray = make_ray(ws.ray_o, ws.ray_d, 0.0f, kInfDist);
      Var<BidirVertexGpu> prev = vertices.read((cur_idx - 1u) * num_lanes + lane);
      const SubpathEdge edge{adjoint_importance, ws.prev_is_inf != 0u,
          cur_idx, prev, ws.ray_o, ws.ray_d, ws.beta, ws.pdf_fwd};
      BidirSurfaceContext surf_ctx{scene, params, proj};
      SurfaceStep step;
      step.record(edge, scene, surf_ctx, params, ray, hit, hit.t, max_v,
                  [&] { return rng.next_float3(); });

      vertices.write((cur_idx - 1u) * num_lanes + lane, prev);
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
          ws.prev_is_inf = 0u;
          Var<WfTraceRayGpu> tr{};
          tr.origin = step.origin;
          tr.dir = step.direction;
          tr.t_max = kInfDist;
          tr.skip_inst = hit.inst;
          tr.skip_prim = hit.prim;
          emit(tr);
        };
      };
      ws.rng_state = rng.state;
      walk_states.write(lane, ws);
    };
  }
};

} // namespace psycles::render::detail::bdpt
