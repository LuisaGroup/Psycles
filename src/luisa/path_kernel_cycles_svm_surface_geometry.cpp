#include "path_kernel_surface_primitive.h"

#include "../render/shaders/context/evaluation.h"
#include "path_kernel_primitive_material.h"
#include "../render/shaders/context/kernel_globals.h"
#include "../render/shaders/context/shadow.h"

#include <psycles/luisa/cycles_transform.h>

namespace psycles::luisa_backend::detail {
namespace {
namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

class CyclesSvmSurfaceGeometry final : public SurfacePrimitiveGeometryComponent {
  std::shared_ptr<const PrimitiveMaterialComponent> _material{
      make_primitive_material_component()};

public:
  SurfacePrimitiveGeometryContext emit(
      const std::shared_ptr<LuisaSceneData> &scene,
      const Var<luisa::compute::CommittedHit> &hit,
      const Var<luisa::compute::Ray> &ray, Expr<float> ray_dP,
      Expr<float> ray_dD, Expr<float> ray_time,
      const Var<RenderKernelParameters> &parameters,
      const SafeNormalizeCallable &,
      const PartitionHitPayload *partition_hit) const noexcept override {
    LUISA_ASSERT(scene->cycles_svm,
                 "Surface geometry requires the native Cycles image.");
    const PathCyclesSvmKernelGlobals kg{
        scene,
        parameters,
        scene->camera.projection,
        true,
        true,
        PathCyclesSvmShaderDomain::all_shaders,
        {},
        false,
        nullptr,
        nullptr,
        nullptr,
        std::nullopt,
        partition_hit};
    // Surface SVM initializes its own per-path LCG state immediately before
    // material evaluation. Ray time belongs to the common geometric state.
    Var<InstanceGpu> instance;
    auto setup = setup_cycles_svm_ray_shader_data(
        scene, kg, ray, hit->inst, hit->prim, hit->bary,
        hit->committed_ray_t, ray_dP, ray_dD, ray_time, 0u, parameters,
        &instance,
        nullptr,
        nullptr,
        partition_hit);
    const auto &sd = setup.shader_data;
    const auto &transforms = setup.transforms;
    const auto is_curve = (sd.type & unsigned(abi::PRIMITIVE_CURVE)) != 0u;
    const auto applied =
        (sd.object_flag & unsigned(abi::SD_OBJECT_TRANSFORM_APPLIED)) != 0u;
    const auto smooth = (sd.shader & svm::shader_smooth_normal) != 0u;
    Float shadow_terminator_geometry_offset =
        instance.shadow_terminator_geometry_offset;

    const bool has_scene_volumes = scene->volume_metadata.stack_size > 0u;

    UInt surface_tag = 0u;
    UInt parameter_block = 0u;
    UInt triangle_emission_sampling =
        static_cast<std::uint32_t>(contract::EmissionSampling::none);
    UInt volume_sampling = 0u;
    Bool has_volume = false;
    {
      const Bool may_emit =
          (sd.flag & static_cast<unsigned>(abi::SD_HAS_EMISSION)) != 0u;
      const Bool front =
          (sd.flag & static_cast<unsigned>(abi::SD_MIS_FRONT)) != 0u;
      const Bool back =
          (sd.flag & static_cast<unsigned>(abi::SD_MIS_BACK)) != 0u;
      const UInt emission_sampling = select(
          select(UInt{static_cast<std::uint32_t>(
                     contract::EmissionSampling::none)},
                 UInt{static_cast<std::uint32_t>(
                     contract::EmissionSampling::back)},
                 back),
          select(UInt{static_cast<std::uint32_t>(
                     contract::EmissionSampling::front)},
                 UInt{static_cast<std::uint32_t>(
                     contract::EmissionSampling::front_back)},
                 back),
          front);
      const Bool light_visible =
          (instance.visibility_mask & mesh_light_sampling_visibility) != 0u;
      triangle_emission_sampling = select(
          UInt{static_cast<std::uint32_t>(contract::EmissionSampling::none)},
          emission_sampling,
          may_emit & light_visible & (!is_curve) & (front | back));
    }
    if (has_scene_volumes) {
      has_volume = (sd.flag & static_cast<unsigned>(abi::SD_HAS_VOLUME)) != 0u;
      $if(has_volume) {
        const auto geometry = scene->geometry_buffer->read(instance.geometry_index);
        UInt material_slot;
        const auto triangle_geometry = [&] {
          material_slot =
              _material->triangle_material_slot(scene, geometry, hit->prim);
        };
        const auto curve_geometry = [&] {
          const auto segment =
              scene->heap->buffer<CurveSegmentGpu>(geometry.bindless_base)
                  .read(hit->prim);
          material_slot =
              _material->curve_material_slot(scene, geometry, segment);
        };
        if (scene->curve_geometries.empty()) {
          triangle_geometry();
        } else if (scene->geometries.empty()) {
          curve_geometry();
        } else {
          $if(is_curve) { curve_geometry(); }
          $else { triangle_geometry(); };
        }
        auto material = _material->emit(scene, hit->inst, instance, geometry,
                                        material_slot, smooth);
        surface_tag = material.binding.surface_tag;
        parameter_block = material.binding.parameter_block;
        volume_sampling = material.binding.volume_sampling;
        has_volume = material.has_volume;
      };
    }

    SurfacePoint point;
    point.position = sd.P;
    if (has_scene_volumes) {
      $if(has_volume) {
        const auto w2o = transforms.fetch_world_to_object();
        const auto o2w = transforms.fetch_object_to_world();
        const auto object_P =
            cycles_transform::point(w2o, sd.P);
        const auto dP = svm::detail::differential_from_compact(sd.Ng, sd.dP);
        point.object_position = object_P;
        point.object_location = cycles_transform::point(
            o2w, make_float3(0.0f));
        point.dPdx = dP.dx;
        point.dPdy = dP.dy;
        point.object_dPdx =
            cycles_transform::direction(w2o, dP.dx);
        point.object_dPdy =
            cycles_transform::direction(w2o, dP.dy);
      };
    }
    point.geometric_normal = sd.Ng;
    point.shading_normal = sd.N;
    point.incoming = sd.wi;
    point.dpdu = sd.dPdu;
    point.dpdv = sd.dPdv;
    point.barycentric = make_float2(sd.u, sd.v);
    point.barycentric_dx = make_float2(sd.du.dx, sd.dv.dx);
    point.barycentric_dy = make_float2(sd.du.dy, sd.dv.dy);
    point.instance_id = hit->inst;
    point.primitive_id = hit->prim;
    point.geometry_index = instance.geometry_index;
    point.parameter_block = parameter_block;
    point.object_random =
        partition_hit != nullptr
            ? select(instance.object_random,
                     partition_object_random(partition_hit->global_part_id),
                     partition_hit->is_partitioned())
            : instance.object_random;
    point.particle_index = instance.particle_index;
    point.is_curve = is_curve;
    point.triangle_smooth = smooth;
    point.ray_length = sd.ray_length;
    point.time = sd.time;
    point.back_facing = (sd.flag & unsigned(abi::SD_BACKFACING)) != 0u;
    point.use_bump_map_correction =
        (sd.flag & unsigned(abi::SD_USE_BUMP_MAP_CORRECTION)) != 0u;

    return {
        .hit_position = sd.P,
        .differential_radius = sd.dP,
        .is_curve = is_curve,
        .cycles_primitive_type = sd.type,
        .cycles_transform_applied = applied,
        .triangle_smooth = smooth,
        .emission_sampling = triangle_emission_sampling,
        .surface_tag = surface_tag,
        .cycles_surface_shader = sd.shader,
        .cycles_object_index = sd.object,
        .cycles_primitive_index = sd.prim,
        .cycles_shader_flags = sd.flag,
        .cycles_object_flags = sd.object_flag,
        .volume_stack_entry = {
            .object = sd.object, .shader = sd.shader,
            .surface_tag = surface_tag,
            .parameter_block = parameter_block,
            .instance_id = hit->inst,
            .sample_method = volume_sampling,
            .valid = has_volume},
        .surface_has_volume = has_volume,
        .surface_has_bssrdf_bump =
            (sd.flag & unsigned(abi::SD_HAS_BSSRDF_BUMP)) != 0u,
        .point = std::move(point),
        .shadow_terminator_geometry_offset =
            std::move(shadow_terminator_geometry_offset)};
  }
};
} // namespace

std::shared_ptr<const SurfacePrimitiveGeometryComponent>
make_surface_primitive_geometry_component(ScenePrimitiveStagePlan) {
  return std::make_shared<CyclesSvmSurfaceGeometry>();
}
} // namespace psycles::luisa_backend::detail
