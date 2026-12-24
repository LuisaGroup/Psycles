#include "../render/lights/cylinder_light.h"
#include "path_tracer_cycles_svm_light.h"
#include "../render/schedule/svm_compilation_policy.h"
#include "path_tracer_cycles_svm_background.h"
#include "path_tracer_cycles_svm_shader_data.h"
#include "../render/schedule/memory/vt/cache.h"

#include "../render/shaders/context/evaluation.h"
#include "path_tracer_cycles_svm_kernel_globals.h"

#include <psycles/luisa/analytic_light_sampling.h>
#include <psycles/luisa/cycles_noise.h>
#include <psycles/luisa/cycles_svm_translator.h>
#include <psycles/luisa/cycles_transform.h>

#include <algorithm>
#include <limits>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

using namespace luisa::compute;
namespace svm = ::psycles::luisa_backend::cycles_svm;
namespace sd_detail = ::psycles::luisa_backend::cycles_svm::detail;
namespace abi = ::psycles::compiler::cycles_svm;

[[nodiscard]] Float4x4 unpack_transform(Var<abi::PackedTransform> t) noexcept {
  return sd_detail::transform_from_rows(
      make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
      make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
      make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
}

// Cycles util/math_intersect.h::ray_triangle_uv. The intersection is already
// known to exist; reconstituting UV from the final shadow ray avoids carrying
// the pre-offset light sample through the surface -> shadow cut.
[[nodiscard]] Float2
triangle_light_uv(Float3 ray_p, Float3 ray_d,
                  const svm::TriangleVertices &vertices) noexcept {
  const auto v0 = vertices.v0 - ray_p;
  const auto v1 = vertices.v1 - ray_p;
  const auto v2 = vertices.v2 - ray_p;
  const auto e0 = v2 - v0;
  const auto e1 = v0 - v1;
  const auto e2 = v1 - v2;
  const auto u = dot(cross(e0, v2 + v0), ray_d);
  const auto v = dot(cross(e1, v0 + v1), ray_d);
  const auto w = dot(cross(e2, v1 + v2), ray_d);
  const auto uvw = u + v + w;
  const auto inverse = select(1.0f / uvw, 0.0f, abs(uvw) < 1.0e-18f);
  return make_float2(clamp(u * inverse, 0.0f, 1.0f),
                     clamp(v * inverse, 0.0f, 1.0f));
}

void setup_triangle(const svm::KernelGlobals &kg,
                    const svm::TransformState &transforms,
                    const Var<DirectLightTaskCall> &task,
                    svm::ShaderData &sd) noexcept {
  // The uploaded production geometry image is static, as is its existing
  // motion_triangle_vertices service. Do not reinterpret another primitive
  // as a static triangle if that scene-domain invariant ever changes.
  assume(sd.type == static_cast<unsigned>(abi::PRIMITIVE_TRIANGLE));
  const auto vertices = kg.triangle_vertices(sd.object, sd.prim);
  auto world_vertices = vertices;
  const auto transform_applied =
      (sd.object_flag & svm::shader_data_object_transform_applied) != 0u;
  $if(!transform_applied) {
    world_vertices.v0 =
        cycles_transform::point(transforms.object_to_world, vertices.v0);
    world_vertices.v1 =
        cycles_transform::point(transforms.object_to_world, vertices.v1);
    world_vertices.v2 =
        cycles_transform::point(transforms.object_to_world, vertices.v2);
  };
  const auto uv =
      triangle_light_uv(task.ray_origin, task.ray_direction, world_vertices);
  sd.u = uv.x;
  sd.v = uv.y;
  sd.shader = kg.triangle_shader(sd.prim);
  cycles_svm_triangle_shader_setup(kg, transforms, vertices, sd);
  cycles_svm_shader_setup_backfacing(sd);
  sd.dP = task.ray_dP + task.ray_maximum * task.ray_dD;
  sd.dI = task.ray_dD;
  cycles_svm_shader_setup_dudv(sd);
}

void setup_lamp(const LuisaSceneData &scene,
                const Var<DirectLightTaskCall> &task,
                svm::ShaderData &sd) noexcept {
  const auto light = scene.light_buffer->read(task.light_primitive);
  sd.shader = light.cycles_shader_id;
  sd.P = select(task.ray_origin + task.ray_maximum * task.ray_direction,
                -task.ray_direction, task.ray_maximum == ray_maximum);
  Float3 normal = -task.ray_direction;
  Float2 uv = make_float2(0.0f);
  const auto transform = analytic_light_sampling::light_linear_transform(
      light_gpu_axis_x(light), light_gpu_axis_y(light), light_gpu_axis_z(light), light_gpu_axis_scale(light));
  auto setup_other = [&]() {
      $if((light.type == static_cast<unsigned>(LightType::point)) |
          (light.type == static_cast<unsigned>(LightType::spot))) {
        $if(((light.flags & light_flag_sphere) != 0u) & (light_gpu_radius(light) != 0.0f)) {
          normal = sd_detail::normalize_cycles(sd.P - light_gpu_position(light));
        };
        $if(light.type == static_cast<unsigned>(LightType::spot)) {
          auto local = sd_detail::safe_normalize_cycles(
              analytic_light_sampling::world_to_light_direction(-task.ray_direction,
                                                                transform));
          local.z = -local.z;
          uv = analytic_light_sampling::spot_light_uv(local, light.spot.half_cot_half_spot_angle);
        }
        $else { uv = analytic_light_sampling::point_light_uv(normal, transform); };
      }
      $elif(light.type == static_cast<unsigned>(LightType::area)) {
        normal = -light_gpu_axis_z(light);
        const auto inplane = sd.P - light_gpu_position(light);
        const auto u =
            clamp(dot(inplane, light_gpu_axis_x(light) / light_gpu_size_u(light)), -0.5f, 0.5f);
        const auto v =
            clamp(dot(inplane, light_gpu_axis_y(light) / light_gpu_size_v(light)), -0.5f, 0.5f);
        uv = make_float2(v + 0.5f, -u - v);
      }
      $else {
        // KernelSunLight uses co = -axis_z and angle = half the authored angle.
        const auto half_inverse =
            select(0.5f / sin(0.25f * light_gpu_angle(light)), 0.0f, light_gpu_angle(light) == 0.0f);
        const auto factor =
            half_inverse / length(task.ray_direction + light_gpu_axis_z(light));
        const auto local = analytic_light_sampling::world_to_light_direction(
            task.ray_direction, transform);
        const auto u = local.x * factor;
        const auto v = local.y * factor;
        uv = make_float2(v + 0.5f, -u - v);
      };
  };
  if ((scene.light_type_mask & cylinder_light::bit) != 0u) {
      $if(light.type == cylinder_light::type) {
          const auto f = cylinder_light::frame(light);
          const auto local = f.map(sd.P - light_gpu_position(light));
          normal = f.normal(local.yz());
          uv = cylinder_light::uv(local);
      }
      $else { setup_other(); };
  } else {
      setup_other();
  }
  sd.N = sd.Ng = normal;
  sd.u = uv.x;
  sd.v = uv.y;
  // shader_setup_from_sample leaves lamp derivatives zero, including dI.
  cycles_svm_shader_setup_backfacing(sd);
}

} // namespace

CyclesSvmLightShaderData setup_cycles_svm_light_shader_data(
    const std::shared_ptr<LuisaSceneData> &scene, const svm::KernelGlobals &kg,
    const Var<DirectLightTaskCall> &task,
    const Var<RenderKernelParameters> &parameters) noexcept {
  const auto identity = make_float4x4(1.0f);
  svm::TransformState transforms{parameters.camera_transform,
                                 parameters.camera_inverse_transform, identity,
                                 identity};
  svm::ShaderData sd{make_float3(0.0f),
                     make_float3(0.0f),
                     make_float3(0.0f),
                     -task.ray_direction,
                     0u,
                     0u,
                     0u,
                     0u,
                     task.light_primitive,
                     0.0f,
                     0.0f,
                     task.light_object,
                     task.ray_time,
                     task.ray_maximum,
                     0.0f,
                     0.0f,
                     0.0f,
                     0.0f,
                     0.0f,
                     0.0f,
                     make_float3(0.0f),
                     make_float3(0.0f),
                     identity,
                     identity,
                     cycles_noise::hash_uint3(task.rng_hash ^ 0xb4bc3953u,
                                              task.rng_offset,
                                              task.sample_index),
                     nullptr};
  sd.ray_P = task.ray_origin;
  Bool background = false;
  const auto setup_nonbackground = [&] {
    const auto object =
        scene->cycles_svm->objects->read_object(task.light_object);
    sd.object_flag =
        scene->cycles_svm->objects->object_flag_buffer->read(task.light_object);
    sd.type = object.primitive_type.cast<unsigned>();
    transforms.object_to_world = unpack_transform(object.tfm);
    transforms.world_to_object = unpack_transform(object.itfm);
    if (scene->light_count != 0u && scene->emissive_triangle_count != 0u) {
      $if(sd.type == static_cast<unsigned>(abi::PRIMITIVE_LAMP)) {
        setup_lamp(*scene, task, sd);
      }
      $else { setup_triangle(kg, transforms, task, sd); };
    } else if (scene->light_count != 0u) {
      setup_lamp(*scene, task, sd);
    } else if (scene->emissive_triangle_count != 0u) {
      setup_triangle(kg, transforms, task, sd);
    } else {
      dsl::unreachable("non-background NEE without a scene emitter");
    }
  };
  if (scene->cycles_background_shader_id != ~0u) {
    $if(task.light_object == scene->cycles_background_object_index) {
      background = true;
      const auto lcg_state = sd.lcg_state;
      sd = setup_cycles_svm_background_shader_data(
          *scene, task.ray_origin, task.ray_direction, task.ray_dD,
          task.ray_time, 0u, CyclesSvmBackgroundEvaluation::light);
      sd.lcg_state = lcg_state;
    }
    $else { setup_nonbackground(); };
  } else {
    setup_nonbackground();
  }
  sd.flag |= (*scene->cycles_svm->kernel_shader_buffer)
                 ->read(sd.shader & svm::shader_mask)
                 .flags.cast<unsigned>();
  return {.shader_data = std::move(sd),
          .transforms = std::move(transforms),
          .background = std::move(background)};
}

namespace {

class CyclesSvmLightEmission final : public DirectLightEmissionComponent {
  std::shared_ptr<LuisaSceneData> _scene;
  CameraProjection _camera_projection;
  bool _reflective_caustics;
  bool _refractive_caustics;

public:
  CyclesSvmLightEmission(std::shared_ptr<LuisaSceneData> scene,
                         CameraProjection camera_projection,
                         bool reflective_caustics, bool refractive_caustics)
      : _scene{std::move(scene)}, _camera_projection{camera_projection},
        _reflective_caustics{reflective_caustics},
        _refractive_caustics{refractive_caustics} {}

  void evaluate_impl(const Var<DirectLightTaskCall> &task,
                     const Var<RenderKernelParameters> &parameters,
                     const SpectrumInstance *spectrum,
                     const SampledWavelengths *swl,
                     Float3 &out_rgb, SampledSpectrum &out_spec,
                     UInt *vt_miss_page) const noexcept {
    const auto svm_policy = svm_compilation_policy(_scene->device);
    const bool use_spectral =
        spectrum != nullptr && spectrum->is_spectral() && swl != nullptr;
    UInt local_vt_miss = vt_invalid_page;
    UInt *local_vt_ptr = vt_miss_page != nullptr ? &local_vt_miss : nullptr;
    $outline_when_with_name(
        svm_policy.outline_evaluation,
        use_spectral ? "simd_eval_light_nee_spectral" : "simd_eval_light_nee") {
      const PathCyclesSvmKernelGlobals kg{
          _scene, parameters, _camera_projection, Bool{_reflective_caustics},
          Bool{_refractive_caustics}, PathCyclesSvmShaderDomain::light_emission,
          {}, false, local_vt_ptr, nullptr, use_spectral ? spectrum : nullptr};
      auto setup =
          setup_cycles_svm_light_shader_data(_scene, kg, task, parameters);
      auto &sd = setup.shader_data;
      if (use_spectral) {
        sd.spectrum = spectrum;
        sd.wavelengths = *swl;
        sd.spectral_emission_background.emplace(spectrum->zero());
      }
      const auto &transforms = setup.transforms;
      const auto &background = setup.background;
      // The shadow state's bounce counters are copied before surface scatter.
      // NODE_LIGHT_PATH performs the emission-ray +1 itself, exactly once.
      const svm::PathState state{0u,
                                 svm::path_ray_emission,
                                 task.path_depth,
                                 task.transparent_depth.cast<unsigned>(),
                                 task.diffuse_depth.cast<unsigned>(),
                                 task.glossy_depth.cast<unsigned>(),
                                 task.transmission_depth,
                                 (_scene->cycles_svm->kernel_features & svm::kernel_feature_node_portal)
                                     ? task.portal_depth.cast<unsigned>() : UInt{0u}};
      const auto usage = cycles_svm_domain_entry_usage(
          *_scene, PathCyclesSvmShaderDomain::light_emission);
      const auto active_mask = cycles_svm_domain_shader_mask(
          *_scene, PathCyclesSvmShaderDomain::light_emission);
      svm::translate_svm_nodes_assume_valid(
          with_cycles_svm_tuning(
              *_scene,
              svm::SvmTranslationRequest{
                  .kernel_globals = kg,
                  .table = _scene->cycles_svm->compilation.table,
                  .words = *_scene->cycles_svm->word_buffer,
                  .shader_type = abi::SHADER_TYPE_SURFACE,
                  .kernel_features = _scene->cycles_svm->kernel_features,
                  .node_feature_mask = svm::kernel_feature_node_mask_surface_light,
                  .node_types_used = usage.node_types_used,
                  .transform_state = transforms,
                  .shader_data = sd,
                  .path_state = state,
                  .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                  .noise_usage = usage.noise_usage,
                  .active_shader_mask = active_mask,
                  .max_groups_per_outlined_chunk = svm_policy.chunk_groups,
                  .max_chunk_jit_weight = svm_policy.chunk_weight,
                  .outline_chunk_dispatcher = !svm_policy.outline_evaluation}),
          svm_policy.strategy);
      $if((sd.flag & static_cast<unsigned>(abi::SD_EMISSION)) != 0u) {
        const auto evaluable = background | (abs(dot(sd.Ng, sd.wi)) > 0.0f);
        if (use_spectral) {
          out_spec = spec_select(spectrum->zero(),
                                 *sd.spectral_emission_background, evaluable);
        } else {
          out_rgb =
              select(make_float3(0.0f), sd.closure_emission_background, evaluable);
        }
      };
    };
    if (vt_miss_page != nullptr) {
      *vt_miss_page =
          ite(*vt_miss_page == vt_invalid_page, local_vt_miss, *vt_miss_page);
    }
  }

  [[nodiscard]] Float3 evaluate(
      const Var<DirectLightTaskCall> &task,
      const Var<RenderKernelParameters> &parameters,
      UInt *vt_miss_page = nullptr) const noexcept override {
    Float3 emission = make_float3(0.0f);
    SampledSpectrum unused_spec{};
    evaluate_impl(task, parameters, nullptr, nullptr, emission, unused_spec,
                  vt_miss_page);
    return emission;
  }

  [[nodiscard]] SampledSpectrum evaluate_spectral(
      const Var<DirectLightTaskCall> &task,
      const Var<RenderKernelParameters> &parameters,
      const SpectrumInstance &spectrum,
      const SampledWavelengths &swl,
      UInt *vt_miss_page = nullptr) const noexcept override {
    if (!spectrum.is_spectral()) {
      return spectrum.decode_illuminant_eval(
          evaluate(task, parameters, vt_miss_page), swl);
    }
    Float3 unused_rgb = make_float3(0.0f);
    auto emission = spectrum.zero();
    evaluate_impl(task, parameters, &spectrum, &swl, unused_rgb, emission,
                  vt_miss_page);
    return emission;
  }
};

} // namespace

std::shared_ptr<const DirectLightEmissionComponent>
make_cycles_svm_light_emission_component(
    const std::shared_ptr<LuisaSceneData> &scene,
    CameraProjection camera_projection, bool reflective_caustics,
    bool refractive_caustics) noexcept {
  return std::make_shared<CyclesSvmLightEmission>(
      scene, camera_projection, reflective_caustics, refractive_caustics);
}

} // namespace psycles::luisa_backend::detail
