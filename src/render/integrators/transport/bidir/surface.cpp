#include "surface.h"
#include "medium.h"
#include "../lighting/links.h"
#include "../../../shaders/closures/prepare.h"
#include "../manifold/walk.h"
#include "../../../world/geometry/curve_access.h"
#include "../../../world/geometry/curve_intersection.h"
#include "../../../world/geometry/curve_ribbon_component.h"
#include "../../../world/geometry/indexed_quad_access.h"

#include "../surface/ray_portal.h"
#include "../surface/geometry/binding.h"
#include "../traversal/plan.h"
#include "../traversal/scene.h"
#include "../../../samplers/pcg.h"
#include "../../../schedule/coro/residency.h"
#include "../../../schedule/stage_plan.h"
#include "../../../schedule/svm_compilation_policy.h"

#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/nodes/noise.h>
#include <psycles/compiler/translator.h>
#include <psycles/core/device/transform.h>
#include <psycles/compiler/svm/closure_usage.h>

#include <algorithm>

namespace psycles::render::detail::bidir {

namespace abi = compiler::svm;
namespace cc = shaders::closure;

namespace {

[[nodiscard]] std::optional<UInt> initial_vt_miss(
    const BidirSurfaceContextOptions &options) noexcept {
  if (options.residency.textures) {
    return UInt{vt_invalid_page};
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<PartitionHitPayload> initial_partition_hit(
    const std::shared_ptr<SceneData> &scene) noexcept {
  if (scene && scene->ooc_instance_partition_cache != nullptr) {
    return PartitionHitPayload{
        .global_part_id = ooc_part_invalid_id,
        .o2w_r0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f),
        .o2w_r1 = make_float4(0.0f, 1.0f, 0.0f, 0.0f),
        .o2w_r2 = make_float4(0.0f, 0.0f, 1.0f, 0.0f)};
  }
  return std::nullopt;
}

[[nodiscard]] bool bidir_uses_raytrace_nodes(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContextOptions &options) noexcept {
  return options.enable_raytrace_nodes && scene && scene->shader_runtime &&
         (scene->shader_runtime->kernel_features &
          shaders::kernel_feature_node_raytrace) != 0u;
}

[[nodiscard]] BidirAmbientOcclusionState initial_ao_state(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContextOptions &options) noexcept {
  BidirAmbientOcclusionState st{};
  if (bidir_uses_raytrace_nodes(scene, options)) {
    if (options.residency.geometry &&
        scene->ooc_accel_cache && scene->ooc_accel_cache->has_ooc_geometries()) {
      st.ooc_miss_geometry.emplace(ooc_invalid_geometry);
    }
  }
  return st;
}

[[nodiscard]] std::shared_ptr<const SceneTraversalComponent> initial_ao_traversal(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContextOptions &options) noexcept {
  if (!bidir_uses_raytrace_nodes(scene, options)) {
    return {};
  }
  return make_scene_traversal_component(make_scene_traversal_stage_plan(
      scene->geometries.size(), scene->curve_geometries.size(),
      scene->ooc_accel_cache != nullptr));
}

class BidirAmbientOcclusionServices final : public shaders::AmbientOcclusionServices {
  std::shared_ptr<SceneData> _scene;
  const Var<RenderKernelParameters> &_parameters;
  std::shared_ptr<const SceneTraversalComponent> _traversal;
  const BidirAmbientOcclusionState &_state;

public:
  BidirAmbientOcclusionServices(
      std::shared_ptr<SceneData> scene,
      const Var<RenderKernelParameters> &parameters,
      std::shared_ptr<const SceneTraversalComponent> traversal,
      const BidirAmbientOcclusionState &state) noexcept
      : _scene{std::move(scene)},
        _parameters{parameters},
        _traversal{std::move(traversal)},
        _state{state} {}

  [[nodiscard]] Float global_ao_distance(
      const shaders::ShaderData &shader_data) const noexcept override {
    Float distance = _parameters.ambient_occlusion_distance;
    if (_scene->ambient_occlusion_distance_buffer) {
      const Expr<Buffer<float>> distance_buffer{
          *_scene->ambient_occlusion_distance_buffer};
      distance = distance_buffer->read(0u);
    }
    if (_scene->ambient_occlusion_object_distance_buffer) {
      const Expr<Buffer<float>> object_distance_buffer{
          _scene->ambient_occlusion_object_distance_buffer};
      const auto has_object_distance =
          (_parameters.ambient_occlusion_object_distance_count != 0u) &
          (shader_data.object != shaders::object_none) &
          (shader_data.object <
           _parameters.ambient_occlusion_object_distance_count);
      $if(has_object_distance) {
        const auto object_distance =
            object_distance_buffer->read(shader_data.object);
        distance = select(distance, object_distance, object_distance != 0.0f);
      };
    }
    return distance;
  }

  [[nodiscard]] Bool ambient_occluded(
      const shaders::ShaderData &shader_data,
      const Var<luisa::compute::Ray> &ray,
      Expr<bool> only_local) const noexcept override {
    UInt *ooc_ptr = _state.ooc_miss_geometry.has_value()
                        ? &*_state.ooc_miss_geometry
                        : nullptr;
    return _traversal->ambient_occluded(
        _scene, ray,
        {.object = shader_data.object, .primitive = shader_data.prim},
        only_local, ooc_ptr);
  }

  [[nodiscard]] Float bevel_min_ray_pdf() const noexcept override {
    return _state.minimum_bsdf_pdf;
  }

  [[nodiscard]] UInt bevel_lcg_state_init() const noexcept override {
    return core::device::lookup3::hash(
        _state.rng_hash ^ 0x64c6a40eu,
        _state.rng_offset, _state.sample_index);
  }

  [[nodiscard]] Float2 bevel_sample_disk(
      Expr<std::uint32_t> sample,
      Expr<std::uint32_t> num_samples) const noexcept override {
    const UInt seed = core::device::lookup3::hash(
        _state.rng_hash ^ 0x517cc1b7u,
        _state.rng_offset ^ sample,
        _state.sample_index * max(num_samples, UInt{1u}) + sample);
    return make_float2(samplers::pcg::sample(seed, 0u),
                       samplers::pcg::sample(seed, 1u));
  }

  [[nodiscard]] shaders::BevelLocalHitReservoir trace_bevel_local(
      const shaders::ShaderData &shader_data,
      const Var<luisa::compute::Ray> &ray,
      UInt &lcg_state) const noexcept override {
    return _traversal->trace_bevel_local(
        _scene, ray, shader_data.object, lcg_state);
  }
};

[[nodiscard]] std::shared_ptr<const shaders::AmbientOcclusionServices>
initial_ao_services(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const std::shared_ptr<const SceneTraversalComponent> &traversal,
    const BidirAmbientOcclusionState &state,
    const BidirSurfaceContextOptions &options) noexcept {
  if (!traversal || !bidir_uses_raytrace_nodes(scene, options)) {
    return {};
  }
  return std::make_shared<BidirAmbientOcclusionServices>(
      scene, parameters, traversal, state);
}

} // namespace

BidirSurfaceContextOptions make_bidir_surface_context_options(
    const PathKernelConfig &config,
    bool include_lod_telemetry,
    bool enable_raytrace_nodes) noexcept {
  return {
      .project_secondary_footprint = config.project_secondary_footprint,
      .texture_lod_pixel_buffer =
          include_lod_telemetry ? config.texture_lod_pixel_buffer : nullptr,
      .texture_lod_stat_buffer =
          include_lod_telemetry ? config.texture_lod_stat_buffer : nullptr,
      .reflective_caustics = config.reflective_caustics,
      .refractive_caustics = config.refractive_caustics,
      .has_filter_glossy = config.has_filter_glossy,
      .surface_reflection_limit = config.surface_reflection_limit,
      .ambient_occlusion_bounce_approximation =
          config.ambient_occlusion_bounce_approximation,
      .enable_raytrace_nodes = enable_raytrace_nodes,
      .media = make_edge_medium(config),
  };
}

ResolvedBidirInstance resolve_bidir_instance(
    const std::shared_ptr<SceneData> &scene,
    luisa::compute::Expr<luisa::uint> inst_id) noexcept {
  ResolvedBidirInstance out{
      .is_part = Bool{false},
      .template_inst = inst_id,
      .source_prim_offset = UInt{0u},
      .part = {
          .global_part_id = UInt{ooc_part_invalid_id},
          .o2w_r0 = make_float4(1.0f, 0.0f, 0.0f, 0.0f),
          .o2w_r1 = make_float4(0.0f, 1.0f, 0.0f, 0.0f),
          .o2w_r2 = make_float4(0.0f, 0.0f, 1.0f, 0.0f)}};
  if (scene && scene->ooc_instance_partition_cache != nullptr) {
    out.is_part =
        (inst_id != kInvalidId) & ((inst_id & ooc_part_source_object_bit) != 0u);
    $if(out.is_part) {
      scene->ooc_instance_partition_cache->emit_resolve_placement(
          inst_id & ooc_part_source_object_mask,
          out.template_inst, out.source_prim_offset, out.part);
    };
  }
  return out;
}

BidirSurfaceContext::BidirSurfaceContext(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    CameraProjection projection,
    BidirSurfaceContextOptions options) noexcept
    : active_vt_miss{initial_vt_miss(options)},
      active_partition_hit{initial_partition_hit(scene)},
      active_ao{initial_ao_state(scene, options)},
      ao_traversal{initial_ao_traversal(scene, options)},
      ao_services{initial_ao_services(scene, parameters, ao_traversal, active_ao, options)},
      kg{scene,
         parameters,
         projection,
         Bool{options.reflective_caustics},
         Bool{options.refractive_caustics},
         PathShaderDomain::surface_only,
         {},
         false,
         active_vt_miss ? &*active_vt_miss : nullptr,
         nullptr,
         nullptr,
         std::nullopt,
         active_partition_hit ? &*active_partition_hit : nullptr,
         ao_services},
      closure_types{shaders::closure::types_for_kernel_features(
          scene->shader_runtime->kernel_features)},
      pool_opts{closure_pool_options_for_kg(kg, 0u)},
      closure_cap{std::clamp<std::size_t>(
          std::max<std::size_t>(
              scene->shader_runtime->compilation.max_surface_closures, 2u),
          2u, shaders::maximum_closure_capacity)},
      shader_mask{domain_shader_mask(
          *scene, PathShaderDomain::surface_only)},
      entry_usage{domain_entry_usage(
          *scene, PathShaderDomain::surface_only)},
      scene{scene},
      projection{projection},
      options{options} {}

Float3 bidir_triangle_world_pos(
    const std::shared_ptr<SceneData> &scene,
    UInt inst_id,
    UInt prim_id,
    Float2 bary) noexcept {
  const auto resolved = resolve_bidir_instance(scene, inst_id);
  const auto inst = scene->instance_buffer->read(resolved.template_inst);
  const auto geom_gpu = scene->geometry_buffer->read(inst.geometry_index);
  Float3 result = make_float3(0.0f);
  const auto xform_point = [&](Float3 p) noexcept -> Float3 {
    $if(resolved.is_part) {
      const auto part_m = partition_o2w_from_rows(
          resolved.part.o2w_r0, resolved.part.o2w_r1, resolved.part.o2w_r2);
      p = (part_m * make_float4(p, 1.0f)).xyz();
    }
    $elif(inst.static_transform_applied == 0u) {
      const auto o2w = scene->accel->instance_transform(resolved.template_inst);
      p = (o2w * make_float4(p, 1.0f)).xyz();
    };
    return p;
  };
  $if(geom_gpu.primitive_kind == geometry_kind_curve) {
    if (!scene->curve_geometries.empty()) {
      const auto seg =
          scene->heap->buffer<CurveSegmentGpu>(geom_gpu.bindless_base).read(prim_id);
      const auto keys = load_curve_control_points(
          scene, geom_gpu.bindless_base, inst.source_object_index,
          geom_gpu.curve_subdivision_level, seg);
      Float3 p = lerp(keys.begin.xyz(), keys.end.xyz(), clamp(bary.x, 0.0f, 1.0f));
      result = xform_point(p);
    }
  }
  $else {
    Float3 p0 = make_float3(0.0f);
    Float3 p1 = make_float3(0.0f);
    Float3 p2 = make_float3(0.0f);
    if (scene->indexed_quads) {
      const auto obj = scene->shader_runtime->objects->read_object(inst.source_object_index);
      const auto base = obj.position_offset.cast<unsigned>();
      const auto tri = indexed::triangle(*scene, inst.source_primitive_offset + prim_id);
      p0 = indexed::position(*scene, base + tri.x);
      p1 = indexed::position(*scene, base + tri.y);
      p2 = indexed::position(*scene, base + tri.z);
    } else {
      const auto tris = scene->heap->buffer<Triangle>(geom_gpu.bindless_base + 0u);
      const auto pos = scene->heap->buffer<luisa::float3>(geom_gpu.bindless_base + 1u);
      const auto tri = tris.read(prim_id);
      p0 = pos.read(tri.i0);
      p1 = pos.read(tri.i1);
      p2 = pos.read(tri.i2);
    }
    p0 = xform_point(p0);
    p1 = xform_point(p1);
    p2 = xform_point(p2);
    result = (1.0f - bary.x - bary.y) * p0 + bary.x * p1 + bary.y * p2;
  };
  return result;
}

namespace {

void eval_surface_svm_nodes(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const shaders::TransformState &transforms,
    shaders::ShaderData &sd,
    const shaders::PathState &path_state) noexcept {
  const auto svm_policy = svm_compilation_policy(scene->device);
  if (sd.closure != nullptr) {
    shaders::closure::initialize(
        *sd.closure, path_state.visibility, path_state.flag);
  }
  const std::uint32_t node_feature_mask =
      ctx.kg.ambient_occlusion_services() != nullptr
          ? (shaders::kernel_feature_node_mask_surface_shadow |
             shaders::kernel_feature_node_raytrace)
          : shaders::kernel_feature_node_mask_surface_shadow;
  compiler::translate_svm_nodes_assume_valid(
      with_shader_tuning(
          *scene,
          compiler::SvmTranslationRequest{
              .kernel_globals = ctx.kg,
              .table = scene->shader_runtime->compilation.table,
              .words = *scene->shader_runtime->word_buffer,
              .shader_type = abi::SHADER_TYPE_SURFACE,
              .kernel_features = scene->shader_runtime->kernel_features,
              .node_feature_mask = node_feature_mask,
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

void emit_lod_telemetry(
    const BidirSurfaceContext &ctx,
    const shaders::ShaderData &sd,
    const Bool &is_primary,
    const UInt &full_px) noexcept {
  if (ctx.options.texture_lod_pixel_buffer == nullptr ||
      ctx.options.texture_lod_stat_buffer == nullptr) {
    return;
  }
  $if(sd.lod_sample_count > 0u) {
    const Float cnt_f = cast<float>(sd.lod_sample_count);
    const UInt slot_base = full_px * 4u + select(2u, 0u, is_primary);
    {
      auto dst0 = (*ctx.options.texture_lod_pixel_buffer)->atomic(slot_base + 0u);
      dst0.x.fetch_add(sd.lod_continuous_sum);
      dst0.y.fetch_add(sd.lod_requested_sum);
      dst0.z.fetch_add(sd.lod_sampled_sum);
      dst0.w.fetch_add(cnt_f);
    }
    {
      auto dst1 = (*ctx.options.texture_lod_pixel_buffer)->atomic(slot_base + 1u);
      dst1.x.fetch_add(sd.lod_aniso_sum);
      dst1.y.fetch_add(sd.lod_tap_sum);
      $if(sd.lod_abs_diff_max > 0.0f) {
        dst1.z.fetch_add(sd.lod_abs_diff_max);
      };
      $if(sd.lod_mismatch_count > 0u) {
        dst1.w.fetch_add(cast<float>(sd.lod_mismatch_count));
      };
    }
    const Float mean_req = sd.lod_requested_sum / cnt_f;
    const Float mean_samp = sd.lod_sampled_sum / cnt_f;
    const UInt shard_base = (full_px & 63u) * 66u;
    const UInt req_bin = cast<luisa::uint>(clamp(floor(mean_req + 0.5f), 0.0f, 15.0f));
    const UInt samp_bin = cast<luisa::uint>(clamp(floor(mean_samp + 0.5f), 0.0f, 15.0f));
    const UInt pri_off = select(32u, 0u, is_primary);
    (*ctx.options.texture_lod_stat_buffer)
        ->atomic(shard_base + pri_off + req_bin)
        .fetch_add(sd.lod_sample_count);
    (*ctx.options.texture_lod_stat_buffer)
        ->atomic(shard_base + pri_off + 16u + samp_bin)
        .fetch_add(sd.lod_sample_count);
    $if(sd.lod_abs_diff_max > 0.0f) {
      const UInt diff_idx = shard_base + select(65u, 64u, is_primary);
      (*ctx.options.texture_lod_stat_buffer)
          ->atomic(diff_idx)
          .fetch_max(sd.lod_abs_diff_max.as<luisa::uint>());
    };
  };
}

} // namespace

struct PrimaryCameraRayScope {
  const SceneKernelGlobals &kg;
  ~PrimaryCameraRayScope() noexcept {
    kg.set_is_primary_camera_ray(std::nullopt);
  }
};

void visit_surface(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    const Var<luisa::compute::Ray> &ray,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float hit_t,
    const shaders::PathState &state,
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in = {}) noexcept {
  const auto resolved = resolve_bidir_instance(scene, inst_id);
  if (ctx.active_partition_hit.has_value()) {
    *ctx.active_partition_hit = resolved.part;
  }
  const auto *part_ptr =
      ctx.active_partition_hit ? &*ctx.active_partition_hit : nullptr;

  const Bool is_primary =
      eval_in.has_primary_override
          ? eval_in.is_primary_camera_ray
          : (((state.visibility & shaders::path_ray_visibility_camera) != 0u) &
             (state.bounce == 0u) &
             (state.portal_bounce == 0u) &
             ((state.flag & path_flag::uncorrelated_footprint) == 0u));
  ctx.kg.set_is_primary_camera_ray(is_primary);
  PrimaryCameraRayScope primary_scope{ctx.kg};
  if (ctx.ao_services) {
    ctx.active_ao.rng_hash = eval_in.rng_hash;
    ctx.active_ao.rng_offset = eval_in.rng_offset;
    ctx.active_ao.sample_index = eval_in.sample_index;
    ctx.active_ao.minimum_bsdf_pdf = eval_in.minimum_bsdf_pdf;
  }

  const Float3 approx_hit_p = ray->origin() + ray->direction() * hit_t;
  Float setup_dP = eval_in.ray_dP;
  Float setup_dD = eval_in.ray_dD;
  if (!eval_in.has_ray_differentials) {
    setup_dP = bidir_projected_footprint_dP(ctx.projection, parameters, approx_hit_p);
    setup_dD = 0.0f;
  } else if (eval_in.dP_is_at_hit) {
    setup_dP = eval_in.ray_dP;
    setup_dD = 0.0f;
  } else if (ctx.options.project_secondary_footprint) {
    const Bool uncorr = (state.flag & path_flag::uncorrelated_footprint) != 0u;
    $if(uncorr) {
      setup_dP = bidir_projected_footprint_dP(ctx.projection, parameters, approx_hit_p);
      setup_dD = 0.0f;
    };
  }

  const UInt init_lcg =
      eval_in.has_explicit_lcg
          ? eval_in.lcg_state
          : (eval_in.has_rng
                 ? bidir_shader_lcg_state(
                       eval_in.rng_hash, eval_in.rng_offset, eval_in.sample_index)
                 : core::device::lookup3::hash(
                       inst_id ^ 0xb4bc3953u, prim_id, state.bounce));

  const auto run_once = [&](bool check_vt_ready, bool check_ooc_ready) noexcept {
    shaders::ClosurePool closures{ctx.closure_cap, ctx.pool_opts};
    shaders::TriangleVertices vertices{};
    shaders::TriangleNormals normals{};
    Var<InstanceGpu> inst_gpu{};
    auto setup = setup_ray_shader_data(
        scene, ctx.kg, ray, resolved.template_inst, prim_id, bary, hit_t,
        setup_dP, setup_dD, eval_in.ray_time, init_lcg, parameters,
        &inst_gpu, &vertices, &normals, part_ptr);
    auto &sd = setup.shader_data;
    if (eval_in.has_ray_differentials && eval_in.dP_is_at_hit) {
      sd.dI = eval_in.ray_dD;
    }
    sd.closure = &closures;
    const Bool backfacing = (sd.flag & static_cast<unsigned>(abi::SD_BACKFACING)) != 0u;
    eval_surface_svm_nodes(scene, ctx, setup.transforms, sd, state);
    if (ctx.options.has_filter_glossy) {
      const Float blur_pdf = parameters.filter_glossy * eval_in.minimum_bsdf_pdf;
      const Bool filter_enabled =
          parameters.filter_glossy < std::numeric_limits<float>::max();
      const Float blur_roughness = select(
          0.0f, sqrt(max(1.0f - blur_pdf, 0.0f)) * 0.5f,
          filter_enabled & (blur_pdf < 1.0f));
      shaders::closure::prepare(
          sd, blur_roughness,
          ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask);
    }
    Bool ready = true;
    if (check_vt_ready) {
      ready &= (*ctx.active_vt_miss == vt_invalid_page);
    }
    if (check_ooc_ready) {
      ready &= (*ctx.active_ao.ooc_miss_geometry == ooc_invalid_geometry);
    }
    $if(ready) {
      if (eval_in.record_lod_telemetry) {
        $if(eval_in.lod_telemetry_active) {
          emit_lod_telemetry(ctx, sd, is_primary, eval_in.full_pixel_idx);
        };
      }
      callback(sd, closures, setup.transforms, vertices, normals, backfacing);
    };
  };
  const bool check_vt = ctx.options.residency.textures && ctx.active_vt_miss.has_value();
  const bool check_ooc =
      ctx.options.residency.geometry && ctx.active_ao.ooc_miss_geometry.has_value();
  if (check_vt || check_ooc) {
    $loop {
      if (check_vt) { *ctx.active_vt_miss = vt_invalid_page; }
      if (check_ooc) { *ctx.active_ao.ooc_miss_geometry = ooc_invalid_geometry; }
      run_once(check_vt, check_ooc);
      const Bool vt_ready = check_vt ? (*ctx.active_vt_miss == vt_invalid_page) : Bool{true};
      const Bool ooc_ready = check_ooc ? (*ctx.active_ao.ooc_miss_geometry == ooc_invalid_geometry) : Bool{true};
      $if(vt_ready & ooc_ready) { $break; };
      if (check_vt && check_ooc) {
        $if(*ctx.active_vt_miss != vt_invalid_page) {
          scheduler::wait_texture(*ctx.active_vt_miss);
        }
        $else {
          scheduler::wait_geometry(*ctx.active_ao.ooc_miss_geometry);
        };
      } else if (check_vt) {
        scheduler::wait_texture(*ctx.active_vt_miss);
      } else {
        scheduler::wait_geometry(*ctx.active_ao.ooc_miss_geometry);
      }
    };
  } else {
    run_once(false, false);
  }
}

void visit_surface_hit(
    const std::shared_ptr<SceneData> &scene, const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters, const Var<luisa::compute::Ray> &ray,
    UInt instance, UInt primitive, Float2 bary, Float distance, const SurfaceHistory &history,
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in) noexcept {
  visit_surface(scene, ctx, parameters, ray, instance, primitive, bary, distance,
                history.shader_state(), callback, eval_in);
}

void bidir_with_ray_hit_svm(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    const Var<luisa::compute::Ray> &ray,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float hit_t,
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in) noexcept {
  const shaders::PathState state{
      UInt{shaders::path_ray_visibility_camera | shaders::path_ray_visibility_diffuse |
           shaders::path_ray_visibility_glossy | shaders::path_ray_visibility_transmit},
      0u, 1u, 0u, 0u, 0u, 0u, 0u};
  visit_surface(scene, ctx, parameters, ray, inst_id, prim_id, bary, hit_t, state,
                callback, eval_in);
}

void bidir_with_surface_svm_at(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    Float3 world_p,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in) noexcept {
  $if((inst_id != kInvalidId) & (prim_id != kInvalidId)) {
    const Float3 w = safe_normalize(wi_world);
    const auto synth_ray = make_ray(world_p + w, -w, 0.0f, kInfDist);
    bidir_with_ray_hit_svm(scene, ctx, parameters, synth_ray, inst_id, prim_id, bary, 1.0f,
                           callback, eval_in);
  };
}

void bidir_with_surface_svm(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &parameters,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    Float3 wi_world,
    const SurfaceCallback &callback,
    const BidirSurfaceEvalInput &eval_in) noexcept {
  $if((inst_id != kInvalidId) & (prim_id != kInvalidId)) {
    const Float3 p = bidir_triangle_world_pos(scene, inst_id, prim_id, bary);
    bidir_with_surface_svm_at(scene, ctx, parameters, p, inst_id, prim_id, bary, wi_world,
                              callback, eval_in);
  };
}

Var<BidirBsdfSample> bidir_bsdf_sample(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 u3,
    BsdfTransport transport,
    const shaders::TransformState *transforms) noexcept {
  Var<BidirBsdfSample> out{};
  out.valid = false;
  out.eta = 1.0f;
  $if(pool.count() > 0u) {
    const auto pick = shaders::bsdf::pick_closure(sd, u3, transport.domain);
    const auto type = pool.closure_type(pick.index);
    $if(cc::is_bsdf(type) & (pool.closure_sample_weight(pick.index) > 0.0f)) {
      if (ctx.scene && bidir_scene_may_have_ray_portal(*ctx.scene)) {
        $if(type == cc::type_ray_portal) {
          integrators::transport::surface::RayPortalState portal{};
          portal.P = sd.P;
          portal.D = -sd.wi;
          portal.tmin = 0.0f;
          portal.tmax = kInfDist;
          portal.dP = sd.dP;
          portal.throughput = make_float3(1.0f);
          portal.isect_object = sd.object;
          portal.path = integrators::transport::state::initial_state();
          const Float4x4 w2o =
              transforms != nullptr ? transforms->fetch_world_to_object() : make_float4x4(1.0f);
          const integrators::transport::state::Limits unbounded{
              .maximum = 0xffu, .maximum_diffuse = 0xffu, .maximum_glossy = 0xffu,
              .maximum_transmission = 0xffu, .maximum_transparent = 0xffffu,
              .surface_reflection_limit = 0u};
          const UInt label = integrators::transport::surface::continue_ray_portal(
              ctx.kg, sd, pick.index, w2o, portal, unbounded);
          $if(((label & cc::label_ray_portal) != 0u) &
              is_finite3(portal.throughput) & !is_zero_radiance(portal.throughput, true)) {
            Float sum_sw = 0.0f;
            UInt si = 0u;
            $while(si < pool.count()) {
              const auto sj = pool.common(si);
              $if(cc::is_bsdf_or_bssrdf(sj.type)) { sum_sw += sj.sample_weight; };
              si += 1u;
            };
            out.wo = safe_normalize(portal.D);
            out.portal_p = portal.P;
            out.weight = portal.throughput;
            out.pdf_w = select(
                1.0f, pool.closure_sample_weight(pick.index) / max(sum_sw, 1.0e-30f),
                sum_sw > 0.0f);
            out.eta = 1.0f;
            out.roughness_sq = 0.0f;
            out.label = label;
            out.is_delta = true;
            out.is_transmit = true;
            out.is_portal = true;
            out.portal_teleported = (portal.isect_object == ~0u);
            out.valid = true;
          };
        }
        $else {
          const auto s = shaders::bsdf::sample_selected_closure(
              ctx.kg, sd, pick,
              ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask,
              transport);
          const auto &ev = s.evaluation;
          const Bool beam_enter =
              (type == cc::type_scattering_subsurface) &
              ((s.label & cc::label_transmit) != 0u);
          $if((ev.pdf > 0.0f) & !beam_enter) {
            const Float3 w = ev.sum / ev.pdf;
            $if(is_finite3(w) & !is_zero_radiance(w, true)) {
              const Bool is_delta =
                  (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
              out.wo = safe_normalize(s.wo);
              out.weight = w;
              out.pdf_w = transport.uses_reduced_radiance()
                              ? select(ev.pdf, ev.pdf * 1.0e-6f, is_delta)
                              : ev.pdf;
              out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
              out.roughness_sq = max(ev.average_roughness_squared, 0.0f);
              out.label = s.label;
              out.is_delta = is_delta;
              out.is_transmit = (s.label & cc::label_transmit) != 0u;
              out.valid = true;
            };
          };
        };
      } else {
        const auto s = shaders::bsdf::sample_selected_closure(
            ctx.kg, sd, pick,
            ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask,
            transport);
        const auto &ev = s.evaluation;
        const Bool beam_enter =
            (type == cc::type_scattering_subsurface) &
            ((s.label & cc::label_transmit) != 0u);
        $if((ev.pdf > 0.0f) & !beam_enter) {
          const Float3 w = ev.sum / ev.pdf;
          $if(is_finite3(w) & !is_black(w)) {
            const Bool is_delta =
                (s.label & (cc::label_singular | cc::label_transparent)) != 0u;
            out.wo = safe_normalize(s.wo);
            out.weight = max(w, make_float3(0.0f));
            out.pdf_w = transport.uses_reduced_radiance()
                            ? select(ev.pdf, ev.pdf * 1.0e-6f, is_delta)
                            : ev.pdf;
            out.eta = select(1.0f, s.eta, abs(s.eta) > 1.0e-6f);
            out.roughness_sq = max(ev.average_roughness_squared, 0.0f);
            out.label = s.label;
            out.is_delta = is_delta;
            out.is_transmit = (s.label & cc::label_transmit) != 0u;
            out.valid = true;
          };
        };
      }
    };
  };
  return out;
}

Var<BidirBsdfEval> bidir_bsdf_eval(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
    Float3 wo,
    BsdfTransport transport,
    UInt light_shader_flags,
    UInt light_object) noexcept {
  Var<BidirBsdfEval> out{};
  out.f_cos = make_float3(0.0f);
  out.diffuse_f_cos = make_float3(0.0f);
  out.glossy_f_cos = make_float3(0.0f);
  out.pdf_w = 0.0f;
  $if(pool.count() > 0u) {
    const auto ev = shaders::bsdf::evaluate_mixture(
        ctx.kg, sd, safe_normalize(wo),
        light_shader_flags | UInt{shaders::shader_use_mis},
        ctx.closure_types & ctx.kg.closure_usage().surface_closure_mask,
        transport);
    Float3 sum = ev.sum;
    Float3 diff = ev.diffuse;
    Float3 glos = ev.glossy;
    if (ctx.scene && ctx.scene->light_contributions) {
      $if(light_object != kInvalidId) {
        const Float2 w = light_contribution_weights(*ctx.scene, light_object);
        diff = ev.diffuse * w.x;
        glos = ev.glossy * w.y;
        sum += ev.diffuse * (w.x - 1.0f) + ev.glossy * (w.y - 1.0f);
      };
    }
    $if(is_finite3(sum) & !isnan(ev.pdf) & !isinf(ev.pdf)) {
      out.f_cos = max(sum, make_float3(0.0f));
      out.diffuse_f_cos = max(diff, make_float3(0.0f));
      out.glossy_f_cos = max(glos, make_float3(0.0f));
      out.pdf_w = max(ev.pdf, 0.0f);
    };
  };
  return out;
}

Var<BidirBsdfSample> bidir_bsdf_eval_specular_existing(
    const BidirSurfaceContext &ctx,
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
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
      const auto s = shaders::bsdf::sample_selected_closure(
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
        out.label = s.label;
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
    shaders::ShaderData &sd,
    const shaders::ClosurePool &pool,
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
      const auto s = shaders::bsdf::sample_selected_closure(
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
          out.label = s.label;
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

Bool bidir_pool_has_connectable_bsdf(const shaders::ClosurePool &pool) noexcept {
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
      $elif((c.type != cc::type_transparent) & (c.type != cc::type_ray_portal)) {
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

Bool bidir_pool_has_glossy_or_transmission(const shaders::ClosurePool &pool) noexcept {
  Bool has_glossy_or_trans = false;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if(cc::is_bsdf(c.type) & (c.sample_weight > 0.0f) &
        (cc::is_bsdf_glossy(c.type) | cc::is_bsdf_transmission(c.type) |
         cc::is_glass(c.type) | cc::is_scattering_glass(c.type))) {
      has_glossy_or_trans = true;
    };
    i += 1u;
  };
  return has_glossy_or_trans;
}

Bool bidir_pool_has_transparent(const shaders::ClosurePool &pool) noexcept {
  Bool has_trans = false;
  UInt i = 0u;
  $while(i < pool.count()) {
    const auto c = pool.common(i);
    $if((c.type == cc::type_transparent) & (c.sample_weight > 0.0f)) {
      has_trans = true;
    };
    i += 1u;
  };
  return has_trans;
}

TriangleEmissionSides sampled_faces(const std::shared_ptr<SceneData> &scene,
                                    const shaders::ShaderData &sd,
                                    const UInt &instance) noexcept {
  if (!scene->emissive_triangle_count) { return {Bool{false}, Bool{false}}; }
  const auto resolved = resolve_bidir_instance(scene, instance);
  UInt visibility = 0u;
  $if(resolved.template_inst != kInvalidId) {
    visibility = scene->instance_buffer->read(resolved.template_inst).visibility_mask;
  };
  const Bool curve = (sd.type & unsigned(abi::PRIMITIVE_CURVE)) != 0u;
  // Match transport/surface/shader_geometry.cpp. Emission alone does not
  // put the hit face in the mesh-light distribution.
  const Bool eligible = ((sd.flag & unsigned(abi::SD_HAS_EMISSION)) != 0u) &
                        ((visibility & mesh_light_sampling_visibility) != 0u) & !curve;
  return {eligible & ((sd.flag & unsigned(abi::SD_MIS_FRONT)) != 0u),
          eligible & ((sd.flag & unsigned(abi::SD_MIS_BACK)) != 0u)};
}

UInt bidir_surface_emissive_shader_flags(
    const std::shared_ptr<SceneData> &scene,
    const UInt &inst_id,
    const UInt &raw_sd_shader,
    const Bool &use_mis) noexcept {
  if (!scene) {
    return (raw_sd_shader & UInt{shaders::shader_mask}) |
           bidir_instance_visibility_shader_flags(
               UInt{scene::all_ray_visibility}, use_mis);
  }
  if (scene->ooc_instance_partition_cache != nullptr) {
    const auto resolved = resolve_bidir_instance(scene, inst_id);
    return bidir_surface_emissive_shader_flags(
        *scene, resolved.template_inst, raw_sd_shader, use_mis);
  }
  return bidir_surface_emissive_shader_flags(
      *scene, inst_id, raw_sd_shader, use_mis);
}

Float3 bidir_shader_emission_radiance(const shaders::ShaderData &sd) noexcept {
  return select(make_float3(0.0f),
                max(sd.closure_emission_background, make_float3(0.0f)),
                (sd.flag & static_cast<unsigned>(abi::SD_EMISSION)) != 0u);
}

bool bidir_scene_may_have_ray_portal(const SceneData &scene) noexcept {
  return scene.shader_runtime &&
         (scene.shader_runtime->kernel_features & shaders::kernel_feature_node_portal) != 0u;
}

Bool bidir_is_ao_bounce(
    const SurfaceHistory &history,
    const Var<RenderKernelParameters> &params) noexcept {
  return integrators::transport::state::ambient_occlusion_bounce(
      history.bounce(), history.transmission_bounce(),
      history.glossy_bounce(), params.ambient_occlusion_bounces);
}

Float bidir_ao_ray_tmax(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &params,
    const Bool &is_ao,
    const UInt &source_object) noexcept {
  Float ao_dist = params.ambient_occlusion_distance;
  if (scene && scene->ambient_occlusion_object_distance_buffer) {
    const auto has_obj_dist =
        (params.ambient_occlusion_object_distance_count != 0u) &
        (source_object != kInvalidId) &
        (source_object < params.ambient_occlusion_object_distance_count);
    $if(is_ao & has_obj_dist) {
      const Expr<Buffer<float>> obj_dists{
          scene->ambient_occlusion_object_distance_buffer};
      const auto obj_dist = obj_dists->read(source_object);
      ao_dist = select(ao_dist, obj_dist, obj_dist != 0.0f);
    };
  }
  return select(kInfDist, ao_dist, is_ao);
}

void bidir_ao_surface_decision(
    const std::shared_ptr<SceneData> &scene,
    const Bool &is_ao,
    const UInt &inst_id,
    const UInt &prim_id,
    Bool &out_terminate_immediately,
    UInt &out_deferred_flags) noexcept {
  out_terminate_immediately = false;
  out_deferred_flags = 0u;
  if (!scene) {
    return;
  }
  $if(is_ao) {
    Bool may_emit = false;
    Bool has_trans_shadow = false;
    const auto resolved = resolve_bidir_instance(scene, inst_id);
    const auto inst = scene->instance_buffer->read(resolved.template_inst);
    const auto geom = scene->geometry_buffer->read(inst.geometry_index);
    if (scene->shader_runtime && scene->shader_runtime->kernel_shader_buffer.has_value() &&
        scene->indexed_quads != nullptr) {
      $if(geom.primitive_kind == geometry_kind_curve) {
        may_emit = true;
        has_trans_shadow = true;
      }
      $else {
        const UInt raw_shader =
            indexed::shader(*scene, inst.source_primitive_offset + prim_id);
        const UInt shader_id = raw_shader & UInt{shaders::identity::shader_mask};
        const UInt sflags =
            (*scene->shader_runtime->kernel_shader_buffer)
                ->read(shader_id)
                .flags.cast<std::uint32_t>();
        may_emit = (sflags & static_cast<std::uint32_t>(abi::SD_HAS_EMISSION)) != 0u;
        has_trans_shadow =
            (sflags & static_cast<std::uint32_t>(abi::SD_HAS_TRANSPARENT_SHADOW)) != 0u;
      };
    } else if (scene->geometry_material_buffer && scene->override_material_buffer) {
      $if(geom.primitive_kind == geometry_kind_curve) {
        may_emit = true;
        has_trans_shadow = true;
      }
      $else {
        const UInt mat_slot = primitive_material_slot(scene, geom, prim_id);
        const auto binding = bind_primitive(scene, resolved.template_inst, inst, geom, mat_slot, Bool{false});
        may_emit = binding.may_emit;
        has_trans_shadow = binding.has_transparent_shadow;
      };
    } else {
      may_emit = true;
      has_trans_shadow = true;
    }
    const auto decision =
        integrators::transport::state::decide_ambient_occlusion_continuation(
            Bool{true}, Bool{true}, may_emit | has_trans_shadow, Bool{false});
    out_terminate_immediately = decision.terminate_immediately;
    out_deferred_flags = decision.deferred_flags;
  };
}

bool bidir_scene_may_have_holdout(const SceneData &scene) noexcept {
  return scene.may_have_holdout();
}

bool bidir_scene_may_have_transparent_surface(
    const SceneData &scene) noexcept {
  return scene.may_have_transparent_surfaces();
}

bool bidir_scene_may_have_transparent_surface(
    const SceneData &scene, const BidirSurfaceContext &ctx) noexcept {
  const auto cu = ctx.kg.closure_usage();
  return scene.has_transparent_shadow_materials ||
         (cu.surface_closure_mask &
          abi::ClosureUsage::bit(abi::CLOSURE_BSDF_TRANSPARENT_ID)) != 0ull ||
         (cu.principled_mask & abi::ClosureUsage::principled_alpha) != 0u;
}

bool bidir_can_defer_camera_segment_transparency(
    const SceneData &scene) noexcept {
  if (!bidir_scene_may_have_transparent_surface(scene)) {
    return true;
  }
  if (bidir_scene_may_have_holdout(scene) ||
      bidir_scene_may_have_ray_portal(scene)) {
    return false;
  }
  if (!scene.shader_runtime || !scene.shader_runtime->compilation.table.valid) {
    return false;
  }
  const auto &table = scene.shader_runtime->compilation.table;
  const auto surface_usage = table.usage_for(abi::SHADER_TYPE_SURFACE);
  if (surface_usage.node_types_used[abi::NODE_LIGHT_PATH]) {
    return false;
  }
  if (!scene.has_transparent_shadow_materials ||
      !scene.traversal_shadow_opacity_buffer) {
    return false;
  }
  const auto &meta = scene.shader_runtime->compilation.shader_metadata;
  const auto &kshaders = scene.shader_runtime->compilation.kernel_shaders;
  for (std::size_t i = 0u; i < meta.size(); ++i) {
    if (meta[i].has_surface_transparent &&
        (i >= kshaders.size() ||
         (kshaders[i].flags & abi::SD_HAS_TRANSPARENT_SHADOW) == 0u)) {
      return false;
    }
  }
  return true;
}

bool bidir_can_defer_camera_segment_transparency(
    const SceneData &scene, const BidirSurfaceContext &ctx) noexcept {
  if (!bidir_scene_may_have_transparent_surface(scene, ctx)) {
    return true;
  }
  if (ctx.entry_usage.node_types_used[abi::NODE_LIGHT_PATH]) {
    return false;
  }
  return bidir_can_defer_camera_segment_transparency(scene);
}

Bool bidir_instance_camera_visible(const std::shared_ptr<SceneData> &scene,
                                   UInt inst_id) noexcept {
  Bool vis = false;
  $if(inst_id != kInvalidId) {
    const auto resolved = resolve_bidir_instance(scene, inst_id);
    const auto entry = scene->instance_buffer->read(resolved.template_inst);
    vis = (entry.visibility_mask &
           scene::visibility_bit(scene::RayVisibility::camera)) != 0u;
  };
  return vis;
}

Bool bidir_vertex_is_camera_holdout(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const Var<RenderKernelParameters> &params,
    Float3 cam_pos,
    Float3 wi_from_cam,
    Float cam_dist,
    UInt inst_id,
    UInt prim_id,
    Float2 bary,
    const SurfaceHistory &camera_history) noexcept {
  if (!bidir_scene_may_have_holdout(*scene)) {
    return Bool{false};
  }
  Bool blocked = false;
  const auto ray = make_ray(cam_pos, wi_from_cam, 0.0f, kInfDist);
  visit_surface_hit(
      scene, ctx, params, ray, inst_id, prim_id, bary, cam_dist, camera_history,
      [&](shaders::ShaderData &sd, const shaders::ClosurePool &,
          const shaders::TransformState &, const shaders::TriangleVertices &,
          const shaders::TriangleNormals &, Bool) noexcept {
        const auto h = bidir_apply_surface_holdout(
            *scene, sd, camera_history, make_float3(1.0f));
        blocked = h.terminated |
                  (((sd.object_flag &
                     unsigned(abi::SD_OBJECT_HOLDOUT_MASK)) != 0u) &
                   camera_history.transparent_background());
      });
  return blocked;
}

Float3 bidir_camera_segment_transmittance(
    const std::shared_ptr<SceneData> &scene,
    const BidirSurfaceContext &ctx,
    const BidirLightMeta &light_meta,
    const Var<RenderKernelParameters> &params,
    Float3 cam_pos,
    Float3 wi_from_cam,
    Float cam_dist,
    UInt target_inst,
    UInt target_prim,
    SurfaceHistory &out_cam_history, EdgeAddress address) noexcept {
  out_cam_history = SurfaceHistory::camera(params.max_bounces);
  const auto cam_limits = bidir_state_limits(params, ctx.options.surface_reflection_limit);
  const Bool occluded = bidir_analytic_light_occludes_camera(
      scene, light_meta, cam_pos, wi_from_cam,
      max(cam_dist - kRayEps, 0.0f), out_cam_history);
  Float3 throughput = select(make_float3(1.0f), make_float3(0.0f), occluded);
  $if(!occluded) {
    const UInt cam_vis = scene::visibility_bit(scene::RayVisibility::camera);
    const Float t_seg = max(cam_dist - 2.0f * kRayEps, 0.0f);
    if (!bidir_scene_may_have_transparent_surface(*scene, ctx)) {
      $if(t_seg > 0.0f) {
        const auto ray = make_ray(cam_pos + wi_from_cam * kRayEps, wi_from_cam, 0.0f, t_seg);
        const Bool ok = segment_visible(
            scene, ray, UInt{kInvalidId}, UInt{kInvalidId},
            target_inst, target_prim, cam_vis, ctx.options.residency);
        throughput = select(make_float3(0.0f), make_float3(1.0f), ok);
      };
    } else {
      Float3 cur_o = cam_pos + wi_from_cam * kRayEps;
      Float rem_t = t_seg;
      UInt skip_inst = kInvalidId;
      UInt skip_prim = kInvalidId;
      UInt steps = 0u;
      Bool active = (rem_t > 0.0f) & !is_black(throughput);
      $while(active) {
        const auto step_ray = make_ray(cur_o, wi_from_cam, 0.0f, rem_t);
        const auto hit = bidir_trace_closest(
            scene, step_ray, skip_inst, skip_prim, cam_vis, ctx.options.residency);
        $if(hit->miss() | ((hit.inst == target_inst) & (hit.prim == target_prim))) {
          active = false;
        }
        $elif(steps >= params.transparent_max_bounces) {
          throughput = make_float3(0.0f);
          active = false;
        }
        $else {
          Float3 step_trans = make_float3(0.0f);
          UInt sd_flag = 0u;
          Bool term = false;
          visit_surface_hit(
              scene, ctx, params, step_ray, hit.inst, hit.prim, hit.bary,
              hit->committed_ray_t, out_cam_history,
              [&](shaders::ShaderData &sd, const shaders::ClosurePool &pool,
                  const shaders::TransformState &, const shaders::TriangleVertices &,
                  const shaders::TriangleNormals &, Bool) noexcept {
                const auto holdout = bidir_apply_surface_holdout(
                    *scene, sd, out_cam_history, throughput);
                term = holdout.terminated;
                sd_flag = sd.flag;
                $if(!term) {
                  UInt ci = 0u;
                  $while(ci < pool.count()) {
                    const auto c = pool.common(ci);
                    $if(c.type == cc::type_transparent) {
                      step_trans += max(c.weight, make_float3(0.0f));
                    };
                    ci += 1u;
                  };
                };
              });
          $if(term | is_black(step_trans)) {
            throughput = make_float3(0.0f);
            active = false;
          }
          $else {
            throughput = sanitize_radiance(throughput * step_trans);
            out_cam_history = out_cam_history.scatter(
                UInt{cc::label_transparent}, sd_flag, cam_limits);
            const Float adv = max(hit->committed_ray_t, 0.0f);
            cur_o = cur_o + wi_from_cam * adv;
            rem_t = max(rem_t - adv, 0.0f);
            skip_inst = hit.inst;
            skip_prim = hit.prim;
            steps += 1u;
            active = (rem_t > 0.0f) & !is_black(throughput);
          };
        };
      };
    }
  };
  if (ctx.options.media) {
    $if(!is_black(throughput)) {
      const auto ray = make_ray(cam_pos, wi_from_cam, 0.0f, cam_dist);
      throughput *= segment_attenuation(
          *ctx.options.media, params, ray, kInvalidId, kInvalidId,
          SurfaceHistory::camera(params.max_bounces),
          UInt{scene::visibility_bit(scene::RayVisibility::camera)}, false, address);
    };
  }
  return throughput;
}

BidirHoldoutResult bidir_apply_surface_holdout(
    const SceneData &scene,
    shaders::ShaderData &sd,
    const SurfaceHistory &history,
    const Float3 &beta) noexcept {
  BidirHoldoutResult res{};
  if (!bidir_scene_may_have_holdout(scene)) {
    return res;
  }
  $if((((sd.flag & unsigned(abi::SD_HOLDOUT)) != 0u) |
       ((sd.object_flag & unsigned(abi::SD_OBJECT_HOLDOUT_MASK)) != 0u)) &
      history.transparent_background()) {
    const Float3 weight = shaders::closure::apply_holdout(sd);
    res.transparency_add = average_transparency(weight * beta);
    $if(all(weight == make_float3(1.0f))) {
      res.terminated = true;
    };
  };
  return res;
}

void bidir_pool_primary_specular_info(
    const shaders::ClosurePool &pool,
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
    const shaders::ShaderData &sd,
    const shaders::TransformState &transforms,
    const shaders::TriangleVertices &vertices,
    const shaders::TriangleNormals &normals,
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
      dp_du = core::transform::direction(o2w, dp_du);
      dp_dv = core::transform::direction(o2w, dp_dv);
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

    const Bool smooth = (sd.shader & shaders::shader_smooth_normal) != 0u;
    g.smooth = smooth;
    $if(smooth) {
      Float3 wn0 = normals.n0;
      Float3 wn1 = normals.n1;
      Float3 wn2 = normals.n2;
      $if(!transform_applied) {
        wn0 = core::transform::direction_transposed(w2o, wn0);
        wn1 = core::transform::direction_transposed(w2o, wn1);
        wn2 = core::transform::direction_transposed(w2o, wn2);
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

} // namespace psycles::render::detail::bidir
