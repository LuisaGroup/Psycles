#include "environment_light.h"

#include "../events/environment_light.h"

#include <psycles/render/integrators/transport/lighting/limits.h>

#include <psycles/render/integrators/transport/surface/ray.h>
#include <psycles/render/world/lights/distribution.h>

#include <utility>

namespace psycles::render::detail {
namespace {

inline constexpr auto environment_emitter_kind =
    static_cast<std::uint32_t>(
        lights::
            LightDistributionEmitterKind::
                environment);

class EnvironmentVolumeLightProvider final
    : public VolumeDirectLightProvider {

  private:
    ClosestPathEvent &_event;
    VolumeDirectLightProposal
        _proposal;
    Float3 _segment_position;
    Float3 _segment_direction;
    VolumeDirectLightSample
        &_result;
    std::shared_ptr<
        const EnvironmentLightComponent>
        _environment_light;
    mutable Bool _sample_valid{false};
    mutable Float3 _sample_position{make_float3(0.0f)};

  public:
    EnvironmentVolumeLightProvider(
        ClosestPathEvent &event,
        const VolumeDirectLightProposal
            &proposal,
        Float3 segment_position,
        Float3 segment_direction,
        VolumeDirectLightSample
            &result,
        std::shared_ptr<
            const EnvironmentLightComponent>
            environment_light) noexcept
        : _event{event},
          _proposal{proposal},
          _segment_position{
              std::move(
                  segment_position)},
          _segment_direction{
              std::move(
                  segment_direction)},
          _result{result},
          _environment_light{
              std::move(
                  environment_light)} {}

    VolumeDirectDirectionSample sample_direction(
        Float distance)
        const noexcept override {
        const auto active =
            _proposal.valid &
            (_proposal.emitter_kind ==
             environment_emitter_kind);
        $if(active) {
            const auto position =
                _segment_position +
                _segment_direction *
                    distance;
            _sample_position = position;
            const auto light =
                _environment_light
                    ->from_position(
                        _event.bounce
                            .sample
                            .invocation
                            .config.scene,
                        *_event.bounce.sample.invocation.config.background_sampling,
                        position,
                        _event.bounce.random()
                            .light_sample
                            .xy(),
                        _event.bounce.random()
                            .selected_light
                            .selection_pdf,
                        _event.bounce.sample.invocation.parameters);
            _sample_valid = light.valid;
            $if(light.valid) {
                _result.direction =
                    light.direction;
                _result.radiance =
                    make_float3(1.0f);
                if (_event.bounce.sample.is_spectral() &&
                    _result.spectral_radiance.has_value()) {
                    *_result.spectral_radiance = make_float4(1.0f);
                }
                _result.pdf = light.pdf;
                _result.maximum_distance =
                    ray_maximum;
                _result.light_object =
                    _event.bounce.sample.invocation.config.scene
                        ->source_background_object_index;
                _result.light_primitive =
                    surface_ray::
                        invalid_primitive;
                _result.light_instance =
                    surface_ray::
                        invalid_primitive;
                _result.light_accel_primitive =
                    surface_ray::
                        invalid_primitive;
                _result.use_mis = true;
                _result.emission_is_constant =
                    _event.bounce.sample.invocation.config.scene
                        ->environment_emission_is_constant;
                const auto &config = _event.bounce.sample.invocation.config;
                if (config.photon_map && config.sppm.environment_only && config.sppm.volume) {
                    _result.caustics = true;
                }
                _result.valid = true;
            };
        };
        return {
            .direction =
                _result.direction,
            .valid =
                _result.valid};
    }

    void evaluate_constant_emission()
        const noexcept override {
        if (_event.bounce.sample
                .invocation.config.scene
                ->environment_emission_is_constant) {
            $if(_sample_valid) {
                if (_event.bounce.sample.is_spectral() &&
                    _result.spectral_radiance.has_value()) {
                    *_result.spectral_radiance *=
                        _environment_light
                            ->evaluate_constant_emission_spectral(
                                _event.bounce.sample)
                            .chunk_at(0u);
                } else {
                    _result.radiance *=
                        _environment_light
                            ->evaluate_constant_emission(
                                _event.bounce
                                    .sample);
                }
            };
        }
    }
};

class PathVolumeEnvironmentLightComponent final
    : public VolumeEnvironmentLightComponent {

  private:
    PathKernelConfig _config;
    std::shared_ptr<
        const EnvironmentLightComponent>
        _environment_light{
            make_environment_light_component()};

  public:
    explicit PathVolumeEnvironmentLightComponent(
        const PathKernelConfig &config)
        : _config{config} {}

    void propose(
        const ClosestPathEvent &event,
        const VolumeStack &path_stack,
        Float segment_length,
        VolumeDirectLightProposal
            &result)
        const noexcept override {
        static_cast<void>(path_stack);
        const auto selected_environment =
            event.bounce.random()
                .selected_light.kind ==
            environment_emitter_kind;
        const auto visible_to_volume =
            (_config.scene
                 ->world_visibility_mask &
             volume_scatter_visibility) !=
            0u;
        $if(selected_environment &
            visible_to_volume &
            !lighting::select_reached_max_bounces(
                event.bounce.sample.path_depth,
                _config.scene->world_max_bounces) &
            (segment_length > 0.0f)) {
            result.emitter_kind =
                environment_emitter_kind;
            result.emitter_index =
                event.bounce.random()
                    .selected_light.index;
            result.requested_method =
                volume_sample_distance;
            result.light_position =
                make_float3(0.0f);
            result.interval = {
                .minimum = 0.0f,
                .maximum =
                    segment_length};
            result.valid = true;
        };
    }

    std::unique_ptr<
        VolumeDirectLightProvider>
    make_light_provider(
        ClosestPathEvent &event,
        const VolumeDirectLightProposal
            &proposal,
        Float3 segment_position,
        Float3 segment_direction,
        VolumeDirectLightSample
            &result)
        const override {
        return std::make_unique<
            EnvironmentVolumeLightProvider>(
                event,
                proposal,
                std::move(
                    segment_position),
                std::move(
                    segment_direction),
                result,
                _environment_light);
    }
};

}// namespace

std::unique_ptr<
    VolumeEnvironmentLightComponent>
make_volume_environment_light_component(
    const PathKernelConfig &config) {
    return std::make_unique<
        PathVolumeEnvironmentLightComponent>(
        config);
}

}// namespace psycles::render::detail
