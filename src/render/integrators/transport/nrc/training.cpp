#include "training.h"
#include "../../../samplers/pcg.h"
#include "prefix.h"
#include "walk.h"

#include <psycles/platform/device_execution.h>

namespace psycles::render::detail::nrc {

TraceTrainShader compile_training(
    const std::shared_ptr<SceneData> &scene, CameraProjection proj,
    const BidirLightMeta &light_meta, const PathKernelExecutorConfig &exec_cfg,
    const ShaderOption &option,
    bidir::BidirSurfaceContextOptions surf_opts) {
  const bool is_cpu = platform::execution_policy(scene->device).is_scalar_cpu();
  const std::uint32_t block_sz = is_cpu ? 64u : 128u;
  const auto train_surf_opts = surf_opts.without_lod_telemetry();
  const auto replay = bidir::scene_replay_stages(scene, exec_cfg.scheduler);
  auto train_exec = exec_cfg;
  if (replay.active()) {
    train_exec.wavefront_frame_capacity =
        std::min(std::max(1u, exec_cfg.wavefront_frame_capacity), kMaxTrainRays);
    train_exec.tuning.wavefront_refill_threshold.reset();
  } else {
    train_exec.scheduler = PathScheduler::megakernel;
    train_exec.shader_option = option;
  }
  TraceTrainShader program;
  bidir::compile_staged_subpath(
      program, scene, train_exec, "nrc_trace_train_paths",
      [scene, light_meta, proj, train_surf_opts, block_sz,
       use_scalar = !replay.active()](
          PathCoroutineCutPolicy cuts, scheduler::ReplayStages residency) {
        return [scene, light_meta = light_meta.with_residency(residency), proj,
                train_surf_opts = train_surf_opts.with_residency(residency), cuts,
                block_sz, use_scalar](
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
    if (use_scalar) { luisa::compute::set_block_size(block_sz); }
    const UInt tid = dispatch_id().x;
    $if(tid == 0u) { sample_counter.write(0u, 0u); };
    $if(tid >= num_train_rays) { $return(); };

    const UInt width = max(cam.window_w, 1u);
    const UInt height = max(cam.window_h, 1u);
    const UInt pixel_count = width * height;

    // Stratified pixel assignment across the image.
    NrcStream rng{samplers::pcg::hash(tid ^ pass_seed ^ 0x6a09e667u)};

    UInt pix = 0u;
    $if(pixel_count <= num_train_rays) {
      pix = tid % pixel_count;
    }
    $else {
      // Evenly strided jittered sampling over all pixels.
      const UInt span = (pixel_count + num_train_rays - 1u) / num_train_rays;
      const UInt jitter = samplers::pcg::hash(tid ^ (pass_seed * 0x27d4eb2du)) % span;
      pix = min(tid * span + jitter, pixel_count - 1u);
    };

    const UInt px = pix % width;
    const UInt py = pix / width;
    const Float2 sub_u = nrc_sample_filter_uv(filter_table, has_filter, rng.pair());
    Float2 lens_u = make_float2(0.0f);
    $if(cam.has_dof != 0u) {
      lens_u = rng.pair();
    };
    const auto cr = bidir_camera_generate_ray(cam, px, py, sub_u, lens_u);

    Var<NrcTrainChainMetaGpu> meta{};
    meta.vert_count = 0u;
    meta.has_tail_query = 0u;

    Var<NrcQueryRecordGpu> tq = nrc_make_empty_query();

    $if(!cr.valid) {
      metas.write(tid, meta);
      tail_queries.write(tid, tq);
      $return();
    };

    BidirSurfaceContext surface{scene, params, proj, train_surf_opts};
    RadianceWalk walk{scene, light_meta, surface, params, max_bounces, tri_area_pdf, light_sel_pdf};
    const UInt rng_hash = samplers::pcg::hash(tid ^ pass_seed ^ 0xa511e9b3u);
    const UInt chain_base = tid * kMaxChainVerts;
    UInt cur_vert_idx = kInvalidId;
    UInt chain_len = 0u;
    const bool allow_signed = scene && bidir::bidir_scene_may_have_ray_portal(*scene);
    const bool has_portal_lp = scene && nrc_scene_has_portal_light_path(*scene);
    const auto close_edge = [&](const Float3 &weight) {
      $if(cur_vert_idx != kInvalidId) {
        auto vertex = chains.read(chain_base + cur_vert_idx);
        vertex.edge_emit = sanitize_radiance(walk.radiance, allow_signed);
        vertex.edge_beta = sanitize_radiance(weight, allow_signed);
        chains.write(chain_base + cur_vert_idx, vertex);
        cur_vert_idx = kInvalidId;
      };
    };

    walk.trace(
        cr, rng, cuts, nullptr,
        [&](RadianceHit &hit) {
          const auto feat = nrc_extract_surface_features(hit.pool);
          const Bool term_on_next = hit.history.terminate_on_next_surface();
          const Bool term_after_trans = hit.history.terminate_after_transparent();
          const Bool can_advance =
              !term_on_next & !term_after_trans & (walk.bounce < max_bounces);
          const Bool can_pass_through =
              !term_on_next &
              (bidir::bidir_pool_has_transparent(hit.pool) | Bool{allow_signed});

          $if(can_advance & (feat.has_bsdf | feat.has_bssrdf)) {
            const Bool is_fg_blurred = nrc_filter_glossy_blurred(
                train_surf_opts.has_filter_glossy, params, hit.min_bsdf_pdf, hit.pool);
            const Bool is_portal_lp =
                has_portal_lp ? (hit.history.portal_bounce() > 0u) : Bool{false};
            const Bool lobe_cap_near =
                ((walk.bounce + 1u) >= max_bounces) |
                nrc_lobe_cap_near(
                    params, hit.history.diffuse_bounce(), hit.history.glossy_bounce(),
                    hit.history.transmission_bounce(), train_surf_opts.surface_reflection_limit,
                    !bidir::is_black(feat.diffuse_albedo),
                    !bidir::is_black(feat.specular_albedo));
            $if(feat.has_bssrdf) {
              $if(feat.has_bsdf & !feat.is_delta_only) {
                hit.queue_direct_radiance(walk.beta);
              };
              const auto bs = hit.sample_or_subsurface(rng_hash, UInt{0u});
              $if(!hit.pending_sss.req.active & bs.valid &
                  !bidir::is_zero_radiance(bs.weight, allow_signed)) {
                walk.beta = sanitize_radiance(walk.beta * bs.weight, allow_signed);
                hit.advance(bs, bs.is_delta);
              };
            }
            $elif(!feat.is_delta_only & !is_fg_blurred & !is_portal_lp) {
              close_edge(walk.beta);
              $if(chain_len >= max_chain_verts) {
                $if(!lobe_cap_near) {
                  tq = nrc_pack_query(hit.dg.p, hit.wi, hit.dg.ns, feat.roughness,
                                      feat.diffuse_albedo, feat.specular_albedo, make_float3(1.0f));
                  meta.has_tail_query = 1u;
                };
              }
              $else {
                Var<NrcTrainVertexGpu> vertex{};
                vertex.pos = hit.dg.p;
                vertex.roughness = feat.roughness;
                vertex.wo = hit.wi;
                vertex.valid = 1u;
                vertex.normal = hit.dg.ns;
                vertex.diffuse_albedo = feat.diffuse_albedo;
                vertex.specular_albedo = feat.specular_albedo;
                vertex.direct_rad = make_float3(0.0f);
                hit.queue_direct_training(chain_base + chain_len);
                vertex.edge_emit = make_float3(0.0f);
                vertex.edge_beta = make_float3(0.0f);
                chains.write(chain_base + chain_len, vertex);
                cur_vert_idx = chain_len;
                chain_len += 1u;
                walk.radiance = make_float3(0.0f);

                // A training target measures a local edge. Its roulette policy
                // uses the rough chain length and this event's sample weight.
                const auto bs = hit.sample();
                const Bool is_non_adv =
                    (bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u)) |
                    bs.is_portal;
                $if(bs.valid & !bidir::is_zero_radiance(bs.weight, allow_signed)) {
                  Float rr_prob = 1.0f;
                  $if(!is_non_adv & (chain_len >= 3u)) {
                    rr_prob = clamp(
                        max(max(abs(bs.weight.x), abs(bs.weight.y)), abs(bs.weight.z)),
                        0.1f, 0.95f);
                  };
                  $if(is_non_adv | (rng() < rr_prob)) {
                    walk.beta = sanitize_radiance(bs.weight / rr_prob, allow_signed);
                    hit.advance(bs, bs.is_delta);
                  };
                };
              };
            }
            $elif(!feat.is_delta_only) {
              // Filter-glossy blur depends on the prior path PDF, so fold rather
              // than baking path-dependent roughness into the stationary cache.
              hit.queue_direct_radiance(walk.beta);
              const auto bs = hit.sample();
              $if(bs.valid & !bidir::is_zero_radiance(bs.weight, allow_signed)) {
                walk.beta = sanitize_radiance(walk.beta * bs.weight, allow_signed);
                hit.advance(bs, bs.is_delta);
              };
            }
            $else {
              // A specular edge continues the existing training vertex.
              const auto bs = hit.sample();
              $if(bs.valid & !bidir::is_zero_radiance(bs.weight, allow_signed)) {
                walk.beta = sanitize_radiance(walk.beta * bs.weight, allow_signed);
                hit.advance(bs, Bool{true});
              };
            };
          }
          $elif(can_pass_through & feat.has_bsdf) {
            const auto bs = hit.sample();
            const Bool is_non_adv =
                (bs.is_delta & ((bs.label & shaders::closure::label_transparent) != 0u)) |
                bs.is_portal;
            $if(bs.valid & is_non_adv & !bidir::is_zero_radiance(bs.weight, allow_signed)) {
              walk.beta = sanitize_radiance(walk.beta * bs.weight, allow_signed);
              hit.advance(bs, Bool{true});
            };
          };
        },
        [&](const UInt &slot, const Float3 &L_nee) noexcept {
          auto v = chains.read(slot);
          v.direct_rad = L_nee;
          chains.write(slot, v);
        },
        rng_hash, UInt{0u}, UInt{0u}, false, true,
        [&](const bidir::BidirSubsurfaceExit &exit, const bidir::SurfaceHistory &exit_hist,
            const Float &, auto &&queue_exit_direct, auto &&sample_exit, auto &&advance_exit) {
          const Bool exit_can_adv =
              !exit_hist.terminate_on_next_surface() &
              !exit_hist.terminate_after_transparent() &
              (walk.bounce < max_bounces);
          const Bool exit_portal_lp =
              has_portal_lp ? (exit_hist.portal_bounce() > 0u) : Bool{false};
          $if(exit_portal_lp) {
            $if(exit_can_adv) {
              queue_exit_direct(walk.beta, UInt{kInvalidId});
              const auto bs_exit = sample_exit();
              $if(bs_exit.valid & !bidir::is_zero_radiance(bs_exit.weight, allow_signed)) {
                walk.beta = sanitize_radiance(walk.beta * bs_exit.weight, allow_signed);
                advance_exit(bs_exit);
              };
            };
          }
          $else {
          close_edge(walk.beta);
          $if(exit_can_adv) {
            $if(chain_len >= max_chain_verts) {
              const Bool exit_lobe_near =
                  ((walk.bounce + 1u) >= max_bounces) |
                  nrc_lobe_cap_near(
                      params, exit_hist.diffuse_bounce(), exit_hist.glossy_bounce(),
                      exit_hist.transmission_bounce(), train_surf_opts.surface_reflection_limit,
                      Bool{true}, Bool{false});
              $if(!exit_lobe_near) {
                tq = nrc_pack_query(exit.p, exit.walk_dir, exit.normal, 1.0f,
                                    make_float3(1.0f), make_float3(0.0f), make_float3(1.0f));
                meta.has_tail_query = 1u;
              };
            }
            $else {
              Var<NrcTrainVertexGpu> vertex{};
              vertex.pos = exit.p;
              vertex.roughness = 1.0f;
              vertex.wo = exit.walk_dir;
              vertex.valid = 1u;
              vertex.normal = exit.normal;
              vertex.diffuse_albedo = make_float3(1.0f);
              vertex.specular_albedo = make_float3(0.0f);
              vertex.direct_rad = make_float3(0.0f);
              queue_exit_direct(make_float3(1.0f), chain_base + chain_len);
              vertex.edge_emit = make_float3(0.0f);
              vertex.edge_beta = make_float3(0.0f);
              chains.write(chain_base + chain_len, vertex);
              cur_vert_idx = chain_len;
              chain_len += 1u;
              walk.radiance = make_float3(0.0f);

              const auto bs_exit = sample_exit();
              $if(bs_exit.valid & !bidir::is_zero_radiance(bs_exit.weight, allow_signed)) {
                Float rr_prob = 1.0f;
                $if(chain_len >= 3u) {
                  rr_prob = clamp(
                      max(max(abs(bs_exit.weight.x), abs(bs_exit.weight.y)), abs(bs_exit.weight.z)),
                      0.1f, 0.95f);
                };
                $if(rng() < rr_prob) {
                  walk.beta = sanitize_radiance(bs_exit.weight / rr_prob, allow_signed);
                  advance_exit(bs_exit);
                };
              };
            };
          };
          };
        });
    // Miss, emitter, failed scatter or depth limit. A tail query already
    // closed its edge and therefore cannot contribute a second time here.
    close_edge(make_float3(0.0f));

    meta.vert_count = chain_len;
    metas.write(tid, meta);
    tail_queries.write(tid, tq);
        };
      });
  return program;
}

} // namespace psycles::render::detail::nrc
