#include "../../../sensors/film/light_pass.h"
#include "../../../schedule/builder.h"
#include "../../../lights/light_links.h"
#include "environment_light.h"
#include "../../../schedule/memory/vt/cache.h"

#include <utility>

namespace psycles::render::detail {
namespace {

class BackgroundEventStageImpl final
    : public BackgroundEventStage {

  private:
    std::shared_ptr<
        const EnvironmentLightComponent>
        _environment_light{
            make_environment_light_component()};
    bool _ambient_occlusion_bounce_approximation;

  public:
    explicit BackgroundEventStageImpl(
        bool ambient_occlusion_bounce_approximation) noexcept
        : _ambient_occlusion_bounce_approximation{
              ambient_occlusion_bounce_approximation} {}

    void emit(ClosestPathEvent &event)
        const noexcept override {
        const auto &early_config = event.bounce.sample.invocation.config;
        if (early_config.scene->environment_emission_is_constant &&
            early_config.scene->environment_emission_is_zero &&
            !early_config.transparent_background) {
            return;
        }
        auto &sample = event.bounce.sample;
        auto &invocation = sample.invocation;
        const auto &config =
            invocation.config;
        const auto &scene = config.scene;
        auto &ray = sample.ray;
        const auto traversal_ray_visibility =
            sample.traversal_ray_visibility();
        const auto mis_competition_skipped =
            sample.mis_competition_skipped();
        auto &previous_bsdf_pdf =
            sample.previous_bsdf_pdf;
        auto &previous_mis_origin_normal =
            sample.previous_mis_origin_normal;
        auto &previous_light_tree_dt =
            sample.previous_light_tree_dt;
        auto &throughput = sample.throughput;
        auto &path_depth = sample.path_depth;
        auto &path_flags = sample.path_flags;
        auto &glossy_depth = sample.glossy_depth;
        auto &transmission_depth =
            sample.transmission_depth;
        const auto &forward_light_weight =
            config.light_transport
                .forward_light_weight;

        Bool world_visible =
            (scene->world_visibility_mask &
             traversal_ray_visibility) != 0u;
        // The photon estimate owns only chains starting at a gathered
        // receiver and continuing through at least one marked interface.
        // Directly visible worlds and specular camera paths stay with PT.
        if (config.photon_map && config.sppm.environment_only) {
            world_visible &= (path_flags & integrators::transport::state::flag_caustic_caster_chain) == 0u;
        }
        if (scene->has_receiver_links) {
            world_visible &= !excludes_light_path(*scene, scene->cycles_background_object_index,
                                                 sample.light_receiver_object, false);
        }
        const bool spectral = sample.is_spectral();
        Float environment_weight = 1.0f;
        Float3 environment_radiance = make_float3(0.0f);
        std::optional<SampledSpectrum> environment_radiance_spec;
        if (spectral) {
            environment_radiance_spec.emplace(sample.spectrum().zero());
        }
        // Cycles rejects invisible background shaders before evaluating SVM,
        // and non-competing rays (primary / delta) always receive unit MIS
        // weight so environment PDF evaluation is not needed.
        $if(world_visible) {
            if (scene->environment_in_light_distribution) {
                Bool competing =
                    (path_depth > 0u) &
                    (!mis_competition_skipped);
                Bool linked_delta = false;
                if (config.next_event_estimation && scene->has_shadow_links &&
                    (scene->cycles_background_shader_flags & cycles_svm::shader_use_mis) != 0u) {
                    linked_delta = (path_depth > 0u) &
                        ((path_flags & integrators::transport::state::flag_singular) != 0u) &
                        uses_linked_shadows(*scene, scene->cycles_background_object_index);
                }
                $if(competing | linked_delta) {
                    Float environment_selection_pdf =
                        scene->light_selection_pdf;
                    if (config.use_light_tree) {
                        const auto environment_emitter_id =
                            scene->emissive_triangle_count + scene->light_count;
                        environment_selection_pdf = config.light_tree.forward_pdf(
                            environment_emitter_id,
                            ray->origin(),
                            previous_mis_origin_normal,
                            previous_light_tree_dt,
                            sample.cycles_path_visibility,
                            path_flags);
                    }
                    Float environment_pdf =
                        _environment_light
                            ->from_direction(
                                scene,
                                *config.background_sampling,
                                ray->origin(),
                                ray->direction(),
                                environment_selection_pdf,
                                invocation.parameters);
                    environment_weight =
                        forward_light_weight(
                            previous_bsdf_pdf,
                            environment_pdf,
                            competing,
                            environment_pdf > 0.0f);
                    if (config.next_event_estimation && scene->has_shadow_links) {
                        $if((environment_pdf > 0.f) &
                            uses_linked_shadows(*scene, scene->cycles_background_object_index)) {
                            environment_weight = 0.f;
                        };
                    }
                };
            }
            if (scene->light_contributions) {
                environment_weight *= forward_light_contribution(
                    *scene, scene->cycles_background_object_index,
                    sample.cycles_path_visibility, path_flags);
            }
            if (spectral) {
                *environment_radiance_spec = sample.spectrum_from_eval(
                    scene->environment_emission_is_constant
                        ? _environment_light->evaluate_constant_emission_spectral(
                              sample)
                        : _environment_light->evaluate_emission_spectral(
                              sample, ray->origin(), ray->direction(),
                              sample.ray_dD,
                              CyclesSvmBackgroundEvaluation::forward));
            } else {
                if (scene->environment_emission_is_constant) {
                    environment_radiance =
                        _environment_light->evaluate_constant_emission(sample);
                } else {
                    environment_radiance = _environment_light->evaluate_emission(
                        sample, ray->origin(), ray->direction(), sample.ray_dD,
                        CyclesSvmBackgroundEvaluation::forward);
                }
            }
        };
        const auto commit_background = [&]() noexcept {
            if (_ambient_occlusion_bounce_approximation) {
                const auto ambient_occlusion_bounce =
                    integrators::transport::state::ambient_occlusion_bounce(
                        path_depth,
                        transmission_depth,
                        glossy_depth,
                        invocation.parameters.ambient_occlusion_bounces);
                const auto ao_scale = select(
                    1.0f,
                    invocation.parameters.ambient_occlusion_factor,
                    ambient_occlusion_bounce);
                if (spectral) {
                    *environment_radiance_spec *= ao_scale;
                } else {
                    environment_radiance *= ao_scale;
                }
            }
            Float3 environment_contribution = make_float3(0.0f);
            if (spectral) {
                const auto spectral_contrib =
                    throughput * (*environment_radiance_spec) *
                    environment_weight;
                environment_contribution =
                    invocation.clamp_emission_contribution(
                        sample.spectrum_to_rgb(spectral_contrib), path_depth);
            } else {
                environment_contribution =
                    invocation
                        .clamp_emission_contribution(
                            throughput.vec3() *
                                environment_radiance *
                                environment_weight,
                            path_depth);
            }
            environment_contribution =
                select(
                    make_float3(0.0f),
                    environment_contribution,
                    world_visible);
            if (config.transparent_background) {
                const auto transparent_background_ray =
                    (invocation.parameters
                         .transparent_background !=
                     0u) &
                    ((path_flags &
                      integrators::transport::state::
                          flag_transparent_background) !=
                     0u);
                $if(transparent_background_ray) {
                    sample.accumulate_transparency(sample.throughput_average());
                }
                $elif(any(environment_contribution != make_float3(0.0f))) {
                    sample.accumulate_radiance(
                        environment_contribution);
                };
                $if(any(environment_contribution != make_float3(0.0f))) {
                    sample.accumulate_emission_or_background(
                        environment_contribution,
                        LightPassBuffer::environment);
                };
            } else {
                $if(any(environment_contribution != make_float3(0.0f))) {
                    sample.accumulate_radiance(
                        environment_contribution);
                    sample.accumulate_emission_or_background(
                        environment_contribution,
                        LightPassBuffer::environment);
                };
            }
        };
        if (sample.vt_miss_page != nullptr) {
            $if(*sample.vt_miss_page == vt_invalid_page) {
                commit_background();
            };
        } else {
            commit_background();
        }
    }
};

}// namespace

std::unique_ptr<BackgroundEventStage>
make_background_event_stage(
    bool ambient_occlusion_bounce_approximation) {
    return std::make_unique<
        BackgroundEventStageImpl>(
            ambient_occlusion_bounce_approximation);
}

}// namespace psycles::render::detail
