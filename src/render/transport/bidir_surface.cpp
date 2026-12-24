#include "bidir_surface.h"

#include "../../luisa/caustics/manifold_walk_core.h"
#include "../world/geometry/curve_intersection.h"
#include "../world/geometry/curve_ribbon_component.h"
#include "../../luisa/detail/indexed_quad_access.h"
#include "../../luisa/detail/svm_compilation_policy.h"
#include "../../luisa/path_kernel_curve_primitive.h"

#include <psycles/luisa/cycles_closure.h>
#include <psycles/luisa/cycles_noise.h>
#include <psycles/luisa/cycles_svm_translator.h>
#include <psycles/luisa/cycles_transform.h>

#include <algorithm>

namespace psycles::luisa_backend::detail::bidir {

namespace svm = cycles_svm;
namespace svm_detail = svm::detail;
namespace abi = compiler::cycles_svm;
namespace cc = cycles_closure;

BidirSurfaceContext::BidirSurfaceContext(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    CameraProjection projection) noexcept
    : kg{scene,
         parameters,
         projection,
         true,
         true,
         PathCyclesSvmShaderDomain::surface_only},
      closure_types{svm_detail::closure_types_for_kernel_features(
          scene->cycles_svm->kernel_features)},
      pool_opts{closure_pool_options_for_kg(kg, 0u)},
      closure_cap{std::clamp<std::size_t>(
          std::max<std::size_t>(
              scene->cycles_svm->compilation.max_surface_closures, 2u),
          2u, svm::maximum_closure_capacity)},
      shader_mask{cycles_svm_domain_shader_mask(
          *scene, PathCyclesSvmShaderDomain::surface_only)},
      entry_usage{cycles_svm_domain_entry_usage(
          *scene, PathCyclesSvmShaderDomain::surface_only)} {}

void bidir_handle_curve_procedural_candidate(
    const std::shared_ptr<LuisaSceneData> &scene,
    const CurveRibbonComponent &ribbon,
    const SceneCandidate<luisa::compute::ProceduralCandidate> &candidate,
    UInt skip_inst0,
    UInt skip_prim0,
    UInt skip_inst1,
    UInt skip_prim1) noexcept {
  const auto h = candidate.hit();
  const auto inst_gpu = scene->instance_buffer->read(h->inst);
  const auto geom_gpu = scene->geometry_buffer->read(inst_gpu.geometry_index);
  $if(geom_gpu.primitive_kind == geometry_kind_curve) {
    const Bool s0 = (h->inst == skip_inst0) & (h->prim == skip_prim0);
    const Bool s1 = (skip_prim1 != kInvalidId) & (h->prim == skip_prim1) &
                    ((skip_inst1 == kInvalidId) | (h->inst == skip_inst1));
    $if(!s0 & !s1) {
      const auto seg =
          scene->heap->buffer<CurveSegmentGpu>(geom_gpu.bindless_base).read(h->prim);
      const auto keys = load_curve_control_points(
          scene, geom_gpu.bindless_base, inst_gpu.cycles_object_index,
          geom_gpu.curve_subdivision_level, seg);
      const auto hit_res = intersect_curve(
          ribbon, scene->curve_models, candidate.object_ray(), keys,
          geom_gpu.curve_subdivision_level);
      $if(hit_res.valid) {
        candidate.commit(hit_res.distance);
      };
    };
  };
}

Var<CommittedHit> bidir_trace_closest(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt skip_inst,
    UInt skip_prim) noexcept {
  const auto on_surface = [&](auto &candidate) noexcept {
    const auto h = candidate.hit();
    const auto skipped =
        (h->inst == skip_inst) & (h->prim == skip_prim);
    $if(!skipped) {
      candidate.commit();
    };
  };
  if (!scene->curve_geometries.empty()) {
    const auto ribbon = make_curve_ribbon_component();
    return scene->accel->traverse(ray, {.visibility_mask = 0xffu})
        .on_surface_candidate(on_surface)
        .on_procedural_candidate([&](auto &candidate) noexcept {
          bidir_handle_curve_procedural_candidate(
              scene, *ribbon, candidate,
              skip_inst, skip_prim, UInt{kInvalidId}, UInt{kInvalidId});
        })
        .trace();
  }
  Var<CommittedHit> result{};
  $if(skip_inst == kInvalidId) {
    const auto surface_hit =
        scene->accel->intersect(ray, {.visibility_mask = 0xffu});
    result->inst = surface_hit.inst;
    result->prim = surface_hit.prim;
    result->bary = surface_hit.bary;
    result->hit_type = select(
        static_cast<std::uint32_t>(luisa::compute::HitType::Surface),
        static_cast<std::uint32_t>(luisa::compute::HitType::Miss),
        surface_hit->miss());
    result->committed_ray_t = select(
        surface_hit.committed_ray_t, ray->t_max(), surface_hit->miss());
  }
  $else {
    result = scene->accel->traverse(ray, {.visibility_mask = 0xffu})
                 .on_surface_candidate(on_surface)
                 .trace();
  };
  return result;
}

Var<CommittedHit> bidir_trace_object(
    const std::shared_ptr<LuisaSceneData> &scene,
    const Var<luisa::compute::Ray> &ray,
    UInt target_inst,
    UInt skip_inst,
    UInt skip_prim) noexcept {
  auto query = scene->accel->traverse(ray, {.visibility_mask = 0xffu})
                   .on_surface_candidate([&](auto &candidate) noexcept {
                     const auto h = candidate.hit();
                     const auto match = h->inst == target_inst;
                     const auto skipped =
                         (h->inst == skip_inst) & (h->prim == skip_prim);
                     $if(match & !skipped) {
                       candidate.commit();
                     };
                   })
                   .trace();
  return query;
}

Bool bidir_test_visibility(
    const std::shared_ptr<LuisaSceneData> &scene,
    Float3 p0, Float3 ng0, UInt inst0, UInt prim0,
    Float3 p1, Float3 ng1, UInt inst1, UInt prim1,
    Bool is_infinite_p1) noexcept {
  const Float3 d = p1 - p0;
  const Float d2 = dot(d, d);
  Bool vis = false;
  $if(d2 > 1.0e-12f) {
    const Float dist = sqrt(d2);
    const Float3 dir = d / dist;
    const Float3 o = offset_ray_origin_dir(p0, ng0, dir);
    const Float tmax = select(max(dist - 2.0f * kRayEps, 0.0f), kInfDist, is_infinite_p1);
    const auto ray = make_ray(o, dir, 0.0f, tmax);
    const auto on_surface = [&](auto &candidate) noexcept {
      const auto h = candidate.hit();
      const Bool s0 = (h->inst == inst0) & (h->prim == prim0);
      const Bool s1 = (prim1 != kInvalidId) & (h->prim == prim1) &
                      ((inst1 == kInvalidId) | (h->inst == inst1));
      $if(!s0 & !s1) {
        candidate.commit();
      };
    };
    if (!scene->curve_geometries.empty()) {
      const auto ribbon = make_curve_ribbon_component();
      const auto hit = scene->accel->traverse_any(ray, {.visibility_mask = 0xffu})
                           .on_surface_candidate(on_surface)
                           .on_procedural_candidate([&](auto &candidate) noexcept {
                             bidir_handle_curve_procedural_candidate(
                                 scene, *ribbon, candidate,
                                 inst0, prim0, inst1, prim1);
                           })
                           .trace();
      vis = hit->miss();
    } else {
      const auto hit = scene->accel->traverse_any(ray, {.visibility_mask = 0xffu})
                           .on_surface_candidate(on_surface)
                           .trace();
      vis = hit->miss();
    }
    (void)ng1;
  };
  return vis;
}

Float3 bidir_triangle_world_pos(
    const std::shared_ptr<LuisaSceneData> &scene,
    UInt inst_id,
    UInt prim_id,
    Float2 bary) noexcept {
  const auto inst = scene->instance_buffer->read(inst_id);
  const auto geom_gpu = scene->geometry_buffer->read(inst.geometry_index);
  Float3 result = make_float3(0.0f);
  $if(geom_gpu.primitive_kind == geometry_kind_curve) {
    if (!scene->curve_geometries.empty()) {
      const auto seg =
          scene->heap->buffer<CurveSegmentGpu>(geom_gpu.bindless_base).read(prim_id);
      const auto keys = load_curve_control_points(
          scene, geom_gpu.bindless_base, inst.cycles_object_index,
          geom_gpu.curve_subdivision_level, seg);
      Float3 p = lerp(keys.begin.xyz(), keys.end.xyz(), clamp(bary.x, 0.0f, 1.0f));
      $if(inst.cycles_transform_applied == 0u) {
        const auto o2w = scene->accel->instance_transform(inst_id);
        p = (o2w * make_float4(p, 1.0f)).xyz();
      };
      result = p;
    }
  }
  $else {
    const auto tris = scene->heap->buffer<Triangle>(geom_gpu.bindless_base + 0u);
    const auto pos = scene->heap->buffer<luisa::float3>(geom_gpu.bindless_base + 1u);
    const auto tri = tris.read(prim_id);
    Float3 p0 = pos.read(tri.i0);
    Float3 p1 = pos.read(tri.i1);
    Float3 p2 = pos.read(tri.i2);
    $if(inst.cycles_transform_applied == 0u) {
      const auto o2w = scene->accel->instance_transform(inst_id);
      p0 = (o2w * make_float4(p0, 1.0f)).xyz();
      p1 = (o2w * make_float4(p1, 1.0f)).xyz();
      p2 = (o2w * make_float4(p2, 1.0f)).xyz();
    };
    result = (1.0f - bary.x - bary.y) * p0 + bary.x * p1 + bary.y * p2;
  };
  return result;
}

namespace {

void eval_surface_svm_nodes(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &ctx,
    const svm::TransformState &transforms,
    svm::ShaderData &sd,
    const svm::PathState &path_state) noexcept {
  const auto svm_policy = svm_compilation_policy(scene->device);
  if (sd.closure != nullptr) {
    svm_detail::surface_shader_initialize_closures(
        *sd.closure, path_state.visibility, path_state.flag);
  }
  svm::translate_svm_nodes_assume_valid(
      with_cycles_svm_tuning(
          *scene,
          svm::SvmTranslationRequest{
              .kernel_globals = ctx.kg,
              .table = scene->cycles_svm->compilation.table,
              .words = *scene->cycles_svm->word_buffer,
              .shader_type = abi::SHADER_TYPE_SURFACE,
              .kernel_features = scene->cycles_svm->kernel_features,
              .node_feature_mask = svm::kernel_feature_node_mask_surface_shadow,
              .node_types_used = ctx.entry_usage.node_types_used,
              .transform_state = transforms,
              .shader_data = sd,
              .path_state = path_state,
              .stack_size = std::max<std::size_t>(1u, ctx.entry_usage.peak_stack_usage),
              .noise_usage = ctx.entry_usage.noise_usage,
              .active_shader_mask = ctx.shader_mask,
              .max_groups_per_outlined_chunk = svm_policy.chunk_groups,
              .max_chunk_jit_weight = svm_policy.chunk_weight,
              .outline_chunk_dispatcher = !svm_policy.outline_evaluation}),
      svm_policy.strategy);
}

} // namespace

void bidir_with_ray_hit_svm(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    const Var<luisa::compute::Ray> &ray,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float hit_t,
    const std::function<void(svm::ShaderData &,
                             const svm::ClosurePool &,
                             const svm::TransformState &,
                             const svm::TriangleVertices &,
                             const svm::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept {
  svm::ClosurePool closures{ctx.closure_cap, ctx.pool_opts};
  svm::TriangleVertices vertices{};
  svm::TriangleNormals normals{};
  Var<InstanceGpu> inst_gpu{};
  auto setup = setup_cycles_svm_ray_shader_data(
      scene, ctx.kg, ray, inst_id, prim_id, bary, hit_t,
      0.0f, 0.0f, 0.0f, 1u, parameters,
      &inst_gpu, &vertices, &normals);
  auto &sd = setup.shader_data;
  sd.closure = &closures;
  const Bool backfacing = (sd.flag & static_cast<unsigned>(abi::SD_BACKFACING)) != 0u;
  const svm::PathState state{
      UInt{svm::path_ray_visibility_camera | svm::path_ray_visibility_diffuse |
           svm::path_ray_visibility_glossy | svm::path_ray_visibility_transmit},
      0u, 1u, 0u, 0u, 0u, 0u, 0u};
  eval_surface_svm_nodes(scene, ctx, setup.transforms, sd, state);
  callback(sd, closures, setup.transforms, vertices, normals, backfacing);
}

void bidir_with_surface_svm_at(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    Float3 world_p,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const std::function<void(svm::ShaderData &,
                             const svm::ClosurePool &,
                             const svm::TransformState &,
                             const svm::TriangleVertices &,
                             const svm::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept {
  $if((inst_id != kInvalidId) & (prim_id != kInvalidId)) {
    const Float3 w = safe_normalize(wi_world);
    const auto synth_ray = make_ray(world_p + w, -w, 0.0f, kInfDist);
    bidir_with_ray_hit_svm(scene, ctx, parameters, synth_ray, inst_id, prim_id, bary, 1.0f, callback);
  };
}

void bidir_with_surface_svm(
    const std::shared_ptr<LuisaSceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const std::function<void(svm::ShaderData &,
                             const svm::ClosurePool &,
                             const svm::TransformState &,
                             const svm::TriangleVertices &,
                             const svm::TriangleNormals &,
                             Bool backfacing)> &callback) noexcept {
  $if((inst_id != kInvalidId) & (prim_id != kInvalidId)) {
    const Float3 p = bidir_triangle_world_pos(scene, inst_id, prim_id, bary);
    bidir_with_surface_svm_at(scene, ctx, parameters, p, inst_id, prim_id, bary, wi_world, callback);
  };
}

Var<BidirBsdfSample> bidir_bsdf_sample(
    const BidirSurfaceContext &ctx,
    svm::ShaderData &sd,
    const svm::ClosurePool &pool,
    Float3 u3,
    BsdfTransport transport) noexcept {
  Var<BidirBsdfSample> out{};
  out.valid = false;
  out.eta = 1.0f;
  $if(pool.count() > 0u) {
    const auto pick = svm_detail::surface_shader_bsdf_bssrdf_pick(sd, u3, transport.domain);
    const auto type = pool.closure_type(pick.index);
    $if(cc::is_bsdf(type) & (pool.closure_sample_weight(pick.index) > 0.0f)) {
      const auto s = svm_detail::surface_shader_bsdf_sample_closure(
          ctx.kg, sd, pick,
          ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask,
          transport);
      const auto &ev = s.evaluation;
      $if(ev.pdf > 0.0f) {
        const Float3 w = ev.sum / ev.pdf;
        $if(is_finite3(w) & !is_black(w)) {
          out.wo = safe_normalize(s.wo);
          out.weight = max(w, make_float3(0.0f));
          out.pdf_w = ev.pdf;
          out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
          out.is_delta = (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
          out.is_transmit = (s.label & cc::label_transmit) != 0u;
          out.valid = true;
        };
      };
    };
  };
  return out;
}

Var<BidirBsdfEval> bidir_bsdf_eval(
    const BidirSurfaceContext &ctx,
    svm::ShaderData &sd,
    const svm::ClosurePool &pool,
    Float3 wo,
    BsdfTransport transport) noexcept {
  Var<BidirBsdfEval> out{};
  out.f_cos = make_float3(0.0f);
  out.pdf_w = 0.0f;
  $if(pool.count() > 0u) {
    const auto ev = svm_detail::surface_shader_bsdf_eval(
        ctx.kg, sd, safe_normalize(wo), svm::shader_use_mis,
        ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask,
        transport);
    $if(is_finite3(ev.sum) & !isnan(ev.pdf) & !isinf(ev.pdf)) {
      out.f_cos = max(ev.sum, make_float3(0.0f));
      out.pdf_w = max(ev.pdf, 0.0f);
    };
  };
  return out;
}

Var<BidirBsdfSample> bidir_bsdf_eval_specular_existing(
    const BidirSurfaceContext &ctx,
    svm::ShaderData &sd,
    const svm::ClosurePool &pool,
    Float3 wo,
    BsdfTransport transport) noexcept {
  Var<BidirBsdfSample> out{};
  out.valid = false;
  out.eta = 1.0f;
  const Float3 wo_n = safe_normalize(wo);
  const Bool transmit = dot(sd.Ng, sd.wi) * dot(sd.Ng, wo_n) < 0.0f;
  const auto branch = select(0.0f, 1.0f - 0x1p-24f, transmit);
  const auto mask = ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask;
  UInt idx = 0u;
  $while(idx < pool.count()) {
    const auto c = pool.common(idx);
    const Bool is_spec_type =
        cc::is_reflection_microfacet(c.type) |
        cc::is_refraction_microfacet(c.type) |
        cc::is_glass_microfacet(c.type) |
        (c.type == cc::type_thin_glass_transmission) |
        (c.type == cc::type_transparent);
    $if(is_spec_type & (c.sample_weight > 0.0f) & !out.valid) {
      const auto s = svm_detail::surface_shader_bsdf_sample_closure(
          ctx.kg, sd, {.index = idx, .random = make_float3(0.5f, 0.5f, branch)},
          mask, transport);
      const Bool delta = (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
      const Bool through = (s.label & cc::label_transmit) != 0u;
      const Float3 diff = safe_normalize(s.wo) - wo_n;
      $if(delta & (through == transmit) & (s.evaluation.pdf > 0.0f) & (dot(diff, diff) <= 1.0e-3f)) {
        out.wo = wo_n;
        // surface_shader_bsdf_sample_closure already includes Fresnel & closure-selection weight in pdf,
        // and Fresnel + eta/adjoint factors in sum. So weight = f_spec / p_lobe, pdf_w = p_lobe,
        // and weight * pdf_w = exact f_spec (including Fresnel).
        out.weight = max(s.evaluation.sum / s.evaluation.pdf, make_float3(0.0f));
        out.pdf_w = s.evaluation.pdf;
        out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
        out.is_delta = true;
        out.is_transmit = through;
        out.valid = is_finite3(out.weight) & !is_black(out.weight);
      };
    };
    idx += 1u;
  };
  return out;
}

Var<BidirBsdfSample> bidir_bsdf_sample_specular_branch(
    const BidirSurfaceContext &ctx,
    svm::ShaderData &sd,
    const svm::ClosurePool &pool,
    Bool want_transmit,
    BsdfTransport transport) noexcept {
  Var<BidirBsdfSample> out{};
  out.valid = false;
  out.eta = 1.0f;
  const auto branch = select(0.0f, 1.0f - 0x1p-24f, want_transmit);
  const auto mask = ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask;
  UInt idx = 0u;
  $while(idx < pool.count()) {
    const auto c = pool.common(idx);
    const Bool is_spec_type =
        cc::is_reflection_microfacet(c.type) |
        cc::is_refraction_microfacet(c.type) |
        cc::is_glass_microfacet(c.type) |
        (c.type == cc::type_thin_glass_transmission) |
        (c.type == cc::type_transparent);
    $if(is_spec_type & (c.sample_weight > 0.0f) & !out.valid) {
      const auto s = svm_detail::surface_shader_bsdf_sample_closure(
          ctx.kg, sd, {.index = idx, .random = make_float3(0.5f, 0.5f, branch)},
          mask, transport);
      const Bool delta = (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
      const Bool through = (s.label & cc::label_transmit) != 0u;
      $if(delta & (through == want_transmit) & (s.evaluation.pdf > 0.0f)) {
        const Float3 w = s.evaluation.sum / s.evaluation.pdf;
        $if(is_finite3(w) & !is_black(w)) {
          out.wo = safe_normalize(s.wo);
          out.weight = max(w, make_float3(0.0f));
          out.pdf_w = s.evaluation.pdf;
          out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
          out.is_delta = true;
          out.is_transmit = want_transmit;
          out.valid = true;
        };
      };
    };
    idx += 1u;
  };
  return out;
}

Bool bidir_pool_has_connectable_bsdf(const svm::ClosurePool &pool) noexcept {
  Bool connectable = false;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if(cc::is_bsdf(c.type) & (c.sample_weight > 0.0f)) {
      const Bool is_diff_like =
          cc::is_bsdf_diffuse(c.type) | (c.type == cc::type_sheen) |
          (c.type == cc::type_ashikhmin_velvet);
      $if(is_diff_like) {
        connectable = true;
      }
      $elif(c.type != cc::type_transparent) {
        const auto m = pool.microfacet_param(i);
        $if(m.alpha_x * m.alpha_y > cc::microfacet_singular_alpha_product) {
          connectable = true;
        };
      };
    };
    i += 1u;
  };
  return connectable;
}

Float3 bidir_shader_emission_radiance(const svm::ShaderData &sd) noexcept {
  return select(make_float3(0.0f),
                max(sd.closure_emission_background, make_float3(0.0f)),
                (sd.flag & static_cast<unsigned>(abi::SD_EMISSION)) != 0u);
}

void bidir_pool_primary_specular_info(
    const svm::ClosurePool &pool,
    Bool &is_pure_delta,
    Float &eta,
    Bool &is_glass_or_refr) noexcept {
  Bool has_any = false;
  Bool has_non_delta = false;
  eta = 1.0f;
  is_glass_or_refr = false;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if(cc::is_bsdf(c.type) & (c.sample_weight > 0.0f)) {
      has_any = true;
      const Bool is_mf =
          cc::is_reflection_microfacet(c.type) |
          cc::is_refraction_microfacet(c.type) |
          cc::is_glass_microfacet(c.type);
      $if(is_mf) {
        const auto m = pool.microfacet_param(i);
        $if(m.alpha_x * m.alpha_y > cc::microfacet_singular_alpha_product) {
          has_non_delta = true;
        }
        $else {
          const Bool gr = cc::is_glass_microfacet(c.type) |
                          cc::is_refraction_microfacet(c.type);
          $if(gr) {
            is_glass_or_refr = true;
            eta = max(m.ior, 1.0e-4f);
          };
        };
      }
      $elif(c.type != cc::type_transparent) {
        has_non_delta = true;
      };
    };
    i += 1u;
  };
  is_pure_delta = has_any & !has_non_delta;
}

Var<BidirDiffGeom> bidir_build_diff_geom(
    const svm::ShaderData &sd,
    const svm::TransformState &transforms,
    const svm::TriangleVertices &vertices,
    const svm::TriangleNormals &normals,
    Bool backfacing) noexcept {
  Var<BidirDiffGeom> g{};
  const Bool is_curve =
      (sd.type & static_cast<unsigned>(abi::PRIMITIVE_CURVE)) != 0u;
  $if(is_curve) {
    g.p = sd.P;
    g.ng = safe_normalize(sd.Ng);
    g.ns = safe_normalize(sd.N, g.ng);
    Float3 t1 = make_float3(1.0f, 0.0f, 0.0f);
    Float3 t2 = make_float3(0.0f, 1.0f, 0.0f);
    build_onb(g.ng, t1, t2);
    g.T1 = t1;
    g.T2 = t2;
    g.dn_dx = make_float3(0.0f);
    g.dn_dy = make_float3(0.0f);
    g.smooth = true;
    g.backfacing = backfacing;
  }
  $else {
    const auto transform_applied =
        (sd.object_flag & static_cast<unsigned>(abi::SD_OBJECT_TRANSFORM_APPLIED)) != 0u;
    const auto o2w = transforms.fetch_object_to_world();
    const auto w2o = transforms.fetch_world_to_object();

    Float3 dp_du = vertices.v1 - vertices.v0;
    Float3 dp_dv = vertices.v2 - vertices.v0;
    $if(!transform_applied) {
      dp_du = cycles_transform::direction(o2w, dp_du);
      dp_dv = cycles_transform::direction(o2w, dp_dv);
    };

    const Float L_u = max(length(dp_du), 1.0e-8f);
    g.T1 = dp_du / L_u;
    const Float proj = dot(g.T1, dp_dv);
    const Float3 w = dp_dv - proj * g.T1;
    const Float L_w = max(length(w), 1.0e-8f);
    g.T2 = w / L_w;

    const auto neg_scale =
        (sd.object_flag & static_cast<unsigned>(abi::SD_OBJECT_NEGATIVE_SCALE)) != 0u;
    const Float3 ng_raw = safe_normalize(
        select(cross(dp_du, dp_dv), cross(dp_dv, dp_du), neg_scale));
    const Float side_sign = select(1.0f, -1.0f, backfacing);
    g.ng = side_sign * ng_raw;
    g.p = sd.P;
    g.backfacing = backfacing;

    const Bool smooth = (sd.shader & svm::shader_smooth_normal) != 0u;
    g.smooth = smooth;
    $if(smooth) {
      Float3 wn0 = normals.n0;
      Float3 wn1 = normals.n1;
      Float3 wn2 = normals.n2;
      $if(!transform_applied) {
        wn0 = cycles_transform::direction_transposed(w2o, wn0);
        wn1 = cycles_transform::direction_transposed(w2o, wn1);
        wn2 = cycles_transform::direction_transposed(w2o, wn2);
      };
      const Float3 N_unnorm = (1.0f - sd.u - sd.v) * wn0 + sd.u * wn1 + sd.v * wn2;
      const Float n_mag = length(N_unnorm);
      $if(n_mag > 1.0e-8f) {
        const Float inv_len = 1.0f / n_mag;
        const Float3 n_raw = N_unnorm * inv_len;
        const Float outward = select(1.0f, -1.0f, dot(n_raw, ng_raw) < 0.0f);
        const Float flip_s = outward * side_sign;
        g.ns = flip_s * n_raw;
        const Float3 dN_du = wn1 - wn0;
        const Float3 dN_dv = wn2 - wn0;
        const Float3 dn_du = (dN_du - n_raw * dot(n_raw, dN_du)) * inv_len;
        const Float3 dn_dv = (dN_dv - n_raw * dot(n_raw, dN_dv)) * inv_len;
        g.dn_dx = flip_s * (dn_du / L_u);
        g.dn_dy = flip_s * ((dn_dv - (proj / L_u) * dn_du) / L_w);
      }
      $else {
        g.ns = g.ng;
        g.dn_dx = make_float3(0.0f);
        g.dn_dy = make_float3(0.0f);
      };
    }
    $else {
      g.ns = g.ng;
      g.dn_dx = make_float3(0.0f);
      g.dn_dy = make_float3(0.0f);
    };
  };
  return g;
}

} // namespace psycles::luisa_backend::detail::bidir
