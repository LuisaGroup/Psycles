#include "../../../sensors/film/light_pass.h"
#include "../../../lights/light_visibility.h"
#include "../../../lights/light_links.h"
#include "../../../schedule/builder.h"
#include "../../../schedule/memory/vt/cache.h"

#include <psycles/render/surfaces/surface_ray.h>

#include <utility>

namespace psycles::render::detail {
namespace {

class ForwardLightStageImpl final : public ForwardLightStage {

public:
  Bool emit(ClosestPathEvent &event) const noexcept override {
    auto &bounce = event.bounce;
    auto &sample = bounce.sample;
    auto &invocation = sample.invocation;
    const auto &config = invocation.config;
    const auto &scene = config.scene;
    const auto &kernel_parameters = invocation.parameters;
    auto &ray = sample.ray;
    const auto mis_competition_skipped = sample.mis_competition_skipped();
    auto &previous_bsdf_pdf = sample.previous_bsdf_pdf;
    auto &previous_mis_origin_normal = sample.previous_mis_origin_normal;
    auto &previous_light_tree_dt = sample.previous_light_tree_dt;
    auto &throughput = sample.throughput;
    auto &path_depth = sample.path_depth;
    auto &path_flags = sample.path_flags;
    auto &transparent_depth = sample.transparent_depth;
    const auto &forward_light_weight =
        config.light_transport.forward_light_weight;

    Var<LightGpu> light = scene->light_buffer->read(event.light_index);
    const auto visible = cycles_light_shader_visible(
        light.source_shader_flags, sample.cycles_path_visibility, path_flags);
    auto evaluate_emission = (event.light_evaluation_factor != 0.0f) & visible;
    if (scene->has_receiver_links) {
      evaluate_emission &= !excludes_light_path(*scene, light.source_object_index,
                                               sample.light_receiver_object, false);
    }
    if (config.caustics_active() || config.photon_map) {
      const auto suppressed_caustic =
          ((path_flags & integrators::transport::state::flag_caustic_caster_chain) != 0u) &
          ((light.flags & (light_flag_caustics | light_flag_caustics_shadow)) != 0u);
      evaluate_emission &= !suppressed_caustic;
    }
    const bool spectral = sample.is_spectral();
    Float3 light_radiance = make_float3(0.0f);
    std::optional<SampledSpectrum> light_radiance_spec;
    if (spectral) {
      light_radiance_spec.emplace(sample.spectrum().zero());
    }
    $if(evaluate_emission) {
      if (spectral) {
        const auto &spec = sample.spectrum();
        const auto swl = sample.effective_wavelengths();
        const auto tint_spec = spec.decode_reflectance(light_gpu_color(light), swl);
        const auto shader_spec = sample.analytic_light_shader_spectrum(
            light, event.light_index, event.light_position, event.light_normal,
            event.light_uv, -ray->direction(), event.distance);
        *light_radiance_spec =
            tint_spec * (light_gpu_power(light) * event.light_evaluation_factor) *
            shader_spec;
      } else {
        light_radiance =
            light_gpu_color(light) * (light_gpu_power(light) * event.light_evaluation_factor);
        light_radiance *= sample.analytic_light_shader(
            light, event.light_index, event.light_position, event.light_normal,
            event.light_uv, -ray->direction(), event.distance);
      }
    };
    Bool opaque_hit = false;
    const auto commit_hit = [&]() noexcept {
      opaque_hit = ((light.flags & light_flag_opaque_to_camera) != 0u) &
                   ((sample.traversal_ray_visibility() & camera_visibility) != 0u);
      // Cycles' committed intersection becomes the next ray.self identity.
      // Retaining the earlier surface would change self rejection and the
      // object-specific AO traversal limit after this transparent endpoint.
      sample.ray_source_object = light.source_object_index;
      sample.ray_source_primitive = event.light_index;
      // Intersection and emission eligibility are different state-machine
      // edges in Cycles. Advance every geometric lamp hit, including empty
      // spread/spot evaluations and indirect visibility exclusions.
      ray = make_ray(ray->origin(), ray->direction(),
                     surfaces::ray::intersection_t_offset(
                         max(ray->t_min(), event.distance)),
                     ray->t_max());
      const auto has_radiance =
          spectral ? any_nonzero(*light_radiance_spec)
                   : any(light_radiance != make_float3(0.0f));
      $if(evaluate_emission & has_radiance) {
        Float mis_weight = 1.0f;
        const auto competing = (path_depth > 0u) & (!mis_competition_skipped);
        Bool linked_delta = false;
    if (config.next_event_estimation && scene->has_shadow_links) {
      linked_delta = (path_depth > 0u) &
                     ((path_flags & integrators::transport::state::flag_singular) != 0u) &
                     ((light.flags & light_flag_use_mis) != 0u) &
                     uses_linked_shadows(*scene, light.source_object_index);
      if (config.caustics_active()) {
        linked_delta &= (light.flags & light_flag_caustics) == 0u;
      }
    }
    $if(competing | linked_delta) {
          Float selection_pdf = scene->light_selection_pdf;
          if (config.use_light_tree) {
            const auto emitter_id =
                scene->emissive_triangle_count + event.light_index;
            selection_pdf = config.light_tree.forward_pdf(
                emitter_id, ray->origin(), previous_mis_origin_normal,
                previous_light_tree_dt, sample.cycles_path_visibility,
                path_flags);
          }
          const auto light_pdf = event.light_pdf * selection_pdf;
          mis_weight = forward_light_weight(
              previous_bsdf_pdf, light_pdf, competing, light_pdf > 0.0f);
          if (config.next_event_estimation && scene->has_shadow_links) {
            $if((light_pdf > 0.f) & uses_linked_shadows(*scene, light.source_object_index)) {
              mis_weight = 0.f;
            };
          }
        };
        if (scene->light_contributions) {
          mis_weight *= forward_light_contribution(
              *scene, light.source_object_index, sample.cycles_path_visibility, path_flags);
        }
        const auto contrib_rgb =
            spectral
                ? sample.spectrum_to_rgb(
                      throughput * (*light_radiance_spec) * mis_weight)
                : (throughput.vec3() * light_radiance * mis_weight);
        const auto contribution = invocation.clamp_emission_contribution(
            contrib_rgb, path_depth);
        sample.accumulate_radiance(contribution);
        sample.accumulate_emission_or_background(contribution,
                                                  LightPassBuffer::emission);
      };

      transparent_depth += 1u;
    };
    if (sample.vt_miss_page != nullptr) {
      $if(*sample.vt_miss_page == vt_invalid_page) {
        commit_hit();
      };
    } else {
      commit_hit();
    }
    return opaque_hit | (transparent_depth >= kernel_parameters.transparent_max_bounces);
  }
};

} // namespace

std::unique_ptr<ForwardLightStage> make_forward_light_stage() {
  return std::make_unique<ForwardLightStageImpl>();
}

} // namespace psycles::render::detail
