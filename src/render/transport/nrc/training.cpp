#include "../bidir_traversal.h"
#include "training.h"
#include "sampling.h"

namespace psycles::luisa_backend::detail::nrc {

TraceTrainShader compile_training(
    const std::shared_ptr<LuisaSceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const ShaderOption &option) {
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
  return scene->device.compile(k, option);
}

} // namespace psycles::luisa_backend::detail::nrc
