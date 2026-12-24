#include "path_kernel_volume_direct_light.h"
#include "../render/lights/light_links.h"

#include "../render/schedule/memory/ooc/instance_partition_cache.h"
#include "../render/lights/area_light.h"
#include "../render/lights/cylinder_light.h"
#include "../render/transport/direct/task.h"
#include "path_kernel_volume_environment_light.h"
#include "path_kernel_volume_mesh_light.h"
#include "path_kernel_volume_shadow.h"
#include "../render/shaders/context/light.h"
#include "../render/schedule/memory/vt/cache.h"

#include <psycles/luisa/cycles_light.h>

#include <psycles/luisa/analytic_light_sampling.h>
#include <psycles/luisa/cycles_path_state.h>
#include <psycles/luisa/surface_ray.h>
#include <psycles/luisa/volume_analytic_light_sampling.h>
#include <psycles/luisa/volume_light_interval.h>
#include <psycles/sampling/light_distribution.h>

#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

inline constexpr auto analytic_emitter_kind =
    static_cast<std::uint32_t>(
        sampling::
            LightDistributionEmitterKind::
                analytic_light);

[[nodiscard]] VolumePointLightSampleInput
volume_point_light_input(
    Var<LightGpu> light,
    Float3 reference,
    Float2 random) noexcept {
    return {
        .reference = std::move(reference),
        .center = light_gpu_position(light),
        .radius = light_gpu_radius(light),
        .sphere =
            (light.flags &
             light_flag_sphere) != 0u,
        .axis_x = light_gpu_axis_x(light),
        .axis_y = light_gpu_axis_y(light),
        .axis_z = light_gpu_axis_z(light),
        .axis_scale = light_gpu_axis_scale(light),
        .random = std::move(random),
        .normalize_power =
            (light.flags &
             light_flag_normalize) != 0u};
}

[[nodiscard]] VolumeSpotLightSampleInput
volume_spot_light_input(
    Var<LightGpu> light,
    Float3 reference,
    Float2 random) noexcept {
    return {
        .point =
            volume_point_light_input(
                light,
                std::move(reference),
                std::move(random)),
        .spot = light.spot};
}

class AnalyticVolumeLightProvider final
    : public VolumeDirectLightProvider {

  private:
    const PathKernelConfig &_config;
    ClosestPathEvent &_event;
    VolumeDirectLightProposal _proposal;
    Float3 _segment_position;
    Float3 _segment_direction;
    VolumeDirectLightSample &_result;
    VolumeAnalyticLightSampling
        _light_sampling;
    AreaLightSampling
        _area_sampling;
    mutable UInt _sample_light_index;
    mutable Float3 _sample_position;
    mutable Float3 _sample_normal;
    mutable Float2 _sample_uv;
    mutable Float3 _sample_incoming;
    mutable Float _sample_distance;
    mutable Bool _sample_valid;
    mutable Bool _emission_is_constant;

    void _remember_emission_sample(
        Var<LightGpu> light,
        UInt light_index,
        Float3 position,
        Float3 normal,
        Float2 uv,
        Float3 incoming,
        Float distance,
        Bool valid) const noexcept {
        _sample_light_index = select(
            _sample_light_index,
            light_index,
            valid);
        _sample_position = select(
            _sample_position,
            position,
            valid);
        _sample_normal = select(
            _sample_normal,
            normal,
            valid);
        _sample_uv = select(
            _sample_uv,
            uv,
            valid);
        _sample_incoming = select(
            _sample_incoming,
            incoming,
            valid);
        _sample_distance = select(
            _sample_distance,
            distance,
            valid);
        _emission_is_constant = select(
            _emission_is_constant,
            (light.flags &
             light_flag_constant_emission) !=
                0u,
            valid);
        _result.position = select(_result.position, position, valid);
        _result.light_object = select(
            _result.light_object, light.cycles_object_index, valid);
        _result.light_primitive = select(
            _result.light_primitive, light_index, valid);
        _result.emission_is_constant = select(
            _result.emission_is_constant, _emission_is_constant, valid);
        if (_config.photon_map && _config.sppm.volume) {
            _result.caustics = select(
                _result.caustics,
                (light.flags & (light_flag_caustics | light_flag_caustics_shadow)) != 0u,
                valid);
        }
        _sample_valid |= valid;
    }

    void _sample_distant(
        Var<LightGpu> light,
        UInt light_index,
        Float3 random,
        Bool active) const noexcept {
        const auto normalize_power =
            (light.flags &
             light_flag_normalize) != 0u;
        const auto distant_sample =
            analytic_light_sampling::
                sample_distant_light(
                    light_gpu_axis_z(light),
                    light_gpu_angle(light),
                    random.xy(),
                    normalize_power);
        const auto direction =
            distant_sample.direction;
        auto radiance =
            light_gpu_color(light) *
            (light_gpu_power(light) *
             distant_sample
                 .evaluation_factor);
        const auto pdf =
            distant_sample
                .conditional_pdf *
            _event.bounce.random().selected_light
                .selection_pdf;
        const auto valid =
            active & (pdf > 0.0f);
        _remember_emission_sample(
            light,
            light_index,
            -direction,
            -direction,
            make_float2(0.5f),
            -direction,
            cycles_light::distant_ray_length,
            valid);
        _result.direction =
            select(
                _result.direction,
                direction,
                valid);
        _result.radiance =
            select(
                _result.radiance,
                radiance,
                valid);
        if (_event.bounce.sample.is_spectral() &&
            _result.spectral_radiance.has_value()) {
            const auto &spec = _event.bounce.sample.spectrum();
            const auto swl = _event.bounce.sample.effective_wavelengths();
            const auto spec_rad =
                spec.decode_reflectance_eval(light_gpu_color(light), swl).chunk_at(0u) *
                (light_gpu_power(light) * distant_sample.evaluation_factor);
            *_result.spectral_radiance = select(
                *_result.spectral_radiance, spec_rad, valid);
        }
        _result.pdf =
            select(
                _result.pdf,
                pdf,
                valid);
        _result.maximum_distance =
            select(
                _result.maximum_distance,
                ray_maximum,
                valid);
        _result.use_mis =
            select(
                _result.use_mis,
                (light.flags &
                 light_flag_use_mis) != 0u,
                valid);
        _result.valid |= valid;
    }

    void _commit_finite_sample(
        Var<LightGpu> light,
        UInt light_index,
        const analytic_light_sampling::
            FiniteLightSample &finite,
        Bool active) const noexcept {
        auto radiance =
            light_gpu_color(light) *
            (light_gpu_power(light) *
             finite.evaluation_factor);
        const auto pdf =
            finite.conditional_pdf *
            _event.bounce.random().selected_light
                .selection_pdf;
        const auto valid =
            active &
            finite.valid &
            (pdf > 0.0f);
        _remember_emission_sample(
            light,
            light_index,
            finite.position,
            finite.normal,
            finite.uv,
            -finite.direction,
            finite.distance,
            valid);
        _result.direction =
            select(
                _result.direction,
                finite.direction,
                valid);
        _result.radiance =
            select(
                _result.radiance,
                radiance,
                valid);
        if (_event.bounce.sample.is_spectral() &&
            _result.spectral_radiance.has_value()) {
            const auto &spec = _event.bounce.sample.spectrum();
            const auto swl = _event.bounce.sample.effective_wavelengths();
            const auto spec_rad =
                spec.decode_reflectance_eval(light_gpu_color(light), swl).chunk_at(0u) *
                (light_gpu_power(light) * finite.evaluation_factor);
            *_result.spectral_radiance = select(
                *_result.spectral_radiance, spec_rad, valid);
        }
        _result.pdf =
            select(
                _result.pdf,
                pdf,
                valid);
        _result.maximum_distance =
            select(
                _result.maximum_distance,
                finite.distance,
                valid);
        _result.use_mis =
            select(
                _result.use_mis,
                (light.flags &
                 light_flag_use_mis) != 0u,
                valid);
        _result.valid |= valid;
    }

    void _sample_point(
        Var<LightGpu> light,
        UInt light_index,
        Float3 position,
        Float3 random,
        Bool active) const noexcept {
        const auto finite =
            _light_sampling.point(
                volume_point_light_input(
                    light,
                    std::move(position),
                    random.xy()));
        _commit_finite_sample(
            light,
            light_index,
            finite,
            active);
    }

    void _sample_spot(
        Var<LightGpu> light,
        UInt light_index,
        Float3 position,
        Float3 random,
        Bool active) const noexcept {
        const auto finite =
            _light_sampling
                .spot_from_position(
                    volume_spot_light_input(
                        light,
                        std::move(position),
                        random.xy()));
        _commit_finite_sample(
            light,
            light_index,
            finite,
            active);
    }

    void _sample_area(
        Var<LightGpu> light,
        UInt light_index,
        Float3 position,
        Float3 random,
        Bool active) const noexcept {
        const auto finite =
            _area_sampling.from_position(
                area_light_sample_input(
                    light,
                    std::move(position),
                    random.xy()));
        _commit_finite_sample(
            light,
            light_index,
            finite,
            active);
    }

  public:
    AnalyticVolumeLightProvider(
        const PathKernelConfig &config,
        ClosestPathEvent &event,
        const VolumeDirectLightProposal
            &proposal,
        Float3 segment_position,
        Float3 segment_direction,
        VolumeDirectLightSample &result) noexcept
        : _config{config},
          _event{event},
          _proposal{proposal},
          _segment_position{
              std::move(segment_position)},
          _segment_direction{
              std::move(segment_direction)},
          _result{result},
          _sample_light_index{0u},
          _sample_position{
              make_float3(0.0f)},
          _sample_normal{
              make_float3(0.0f)},
          _sample_uv{
              make_float2(0.0f)},
          _sample_incoming{
              make_float3(0.0f)},
          _sample_distance{0.0f},
          _sample_valid{false},
          _emission_is_constant{false} {}

    VolumeDirectDirectionSample sample_direction(
        Float distance) const noexcept override {
        const auto position =
            _segment_position +
            _segment_direction *
                distance;
        const auto random =
            _event.bounce.random().light_sample;
        const auto active =
            _proposal.valid &
            (_proposal.emitter_kind ==
             analytic_emitter_kind);
        const auto light_index =
            select(
                0u,
                _proposal.emitter_index,
                active);
        Var<LightGpu> light =
            _config.scene->light_buffer->read(
                light_index);
        const auto distant =
            light.type ==
            static_cast<std::uint32_t>(
                contract::LightType::
                    distant);
        const auto point =
            light.type ==
            static_cast<std::uint32_t>(
                contract::LightType::
                    point);
        const auto spot =
            light.type ==
            static_cast<std::uint32_t>(
                contract::LightType::
                    spot);
        const auto area =
            light.type ==
            static_cast<std::uint32_t>(
                contract::LightType::
                    area);
        $if(active & distant) {
            _sample_distant(
                light,
                light_index,
                random,
                true);
        }
        $elif(active & point) {
            _sample_point(
                light,
                light_index,
                position,
                random,
                true);
        }
        $elif(active & spot) {
            _sample_spot(
                light,
                light_index,
                position,
                random,
                true);
        }
        $elif(active & area) {
            _sample_area(
                light,
                light_index,
                position,
                random,
                true);
        };
        if ((_config.scene->light_type_mask & cylinder_light::bit) != 0u) {
            $if(active & (light.type == cylinder_light::type)) {
                const auto finite = cylinder_light::sample(light, position, random.xy());
                _commit_finite_sample(light, light_index, finite, true);
            };
        }
        return {
            .direction =
                _result.direction,
            .valid = _result.valid};
    }

    void evaluate_constant_emission()
        const noexcept override {
        $if(_sample_valid &
            _emission_is_constant) {
            Var<LightGpu> light =
                _config.scene
                    ->light_buffer
                    ->read(
                        _sample_light_index);
            _result.radiance *=
                _event.bounce.sample
                    .analytic_light_constant_shader(
                        light);
            if (_event.bounce.sample.is_spectral() &&
                _result.spectral_radiance.has_value()) {
                *_result.spectral_radiance *=
                    _event.bounce.sample
                        .spectrum_to_eval(
                            _event.bounce.sample
                                .analytic_light_constant_shader_spectrum(light))
                        .chunk_at(0u);
            }
        };
    }
};

class CombinedVolumeLightProvider final
    : public VolumeDirectLightProvider {

  private:
    std::vector<std::unique_ptr<
        VolumeDirectLightProvider>>
        _providers;
    VolumeDirectLightSample &_result;
    ClosestPathEvent &_event;
    Float3 _segment_position;
    Float3 _segment_direction;
    mutable Float3 _position{make_float3(0.0f)};
    std::shared_ptr<const DirectLightEmissionComponent> _native_emission;

  public:
    CombinedVolumeLightProvider(
        std::vector<std::unique_ptr<
            VolumeDirectLightProvider>>
            providers,
        VolumeDirectLightSample
            &result,
        ClosestPathEvent &event,
        Float3 segment_position,
        Float3 segment_direction,
        std::shared_ptr<const DirectLightEmissionComponent> native_emission) noexcept
        : _providers{
              std::move(providers)},
          _result{result},
          _event{event},
          _segment_position{std::move(segment_position)},
          _segment_direction{std::move(segment_direction)},
          _native_emission{std::move(native_emission)} {}

    VolumeDirectDirectionSample sample_direction(
        Float distance)
        const noexcept override {
        _position = _segment_position + _segment_direction * distance;
        for (const auto &provider :
             _providers) {
            static_cast<void>(
                provider->sample_direction(
                    distance));
        }
        return {
            .direction =
                _result.direction,
            .valid =
                _result.valid};
    }

    void evaluate_constant_emission()
        const noexcept override {
        for (const auto &provider :
             _providers) {
            provider
                ->evaluate_constant_emission();
        }
    }

    void evaluate_deferred_emission(
        Bool receiving_nonzero)
        const noexcept override {
        if (_native_emission) {
            // A volume collision chooses one emitter before the phase test.
            // As in Cycles SHADE_LIGHT_NEE, all emitter kinds then share one
            // native shader evaluation, reconstructed from the shadow ray.
            $if(_result.valid & !_result.emission_is_constant & receiving_nonzero) {
                const auto &sample = _event.bounce.sample;
                auto task = def<DirectLightTaskCall>();
                task.ray_origin = _position;
                task.ray_direction = _result.direction;
                task.ray_maximum = _result.maximum_distance;
                $if(task.ray_maximum != ray_maximum) {
                    // kernel/light/sample.h::shadow_ray_setup. Keep the
                    // sampled endpoint; do not reconstruct it from D * t.
                    const auto delta = _result.position - _position;
                    const auto distance = length(delta);
                    task.ray_direction = delta * select(
                        1.0f / distance, 0.0f, distance == 0.0f);
                    task.ray_maximum = distance;
                };
                // shader_setup_from_volume currently has zero compact ray
                // differentials and the static scene's midpoint time.
                task.ray_time = 0.5f;
                task.light_object = _result.light_object;
                task.light_primitive = _result.light_primitive;
                task.sample_index = sample.sample_index;
                task.rng_hash = sample.rng_hash;
                task.rng_offset = sample.cycles_rng_offset;
                task.path_depth = sample.path_depth;
                task.transparent_depth = sample.transparent_depth.cast<std::uint16_t>();
                task.diffuse_depth = sample.diffuse_depth;
                task.glossy_depth = sample.glossy_depth;
                task.transmission_depth = sample.transmission_depth;
                task.portal_depth = sample.portal_depth.cast<std::uint16_t>();
                const bool spectral = sample.is_spectral() && _result.spectral_radiance.has_value();
                const auto evaluate_emitter = [&](UInt *miss) -> Float4 {
                    if (spectral) {
                        return _native_emission->evaluate_spectral(
                            task, sample.invocation.parameters, sample.spectrum(),
                            sample.effective_wavelengths(), miss).chunk_at(0u);
                    }
                    return make_float4(_native_emission->evaluate(
                        task, sample.invocation.parameters, miss), 0.0f);
                };
                Float4 emitted;
                if (sample.vt_wait_resident) {
                    $loop {
                        UInt miss = vt_invalid_page;
                        emitted = evaluate_emitter(&miss);
                        $if(miss == vt_invalid_page) { $break; };
                        sample.vt_wait_resident(miss);
                    };
                } else {
                    emitted = evaluate_emitter(nullptr);
                }
                if (spectral) {
                    *_result.spectral_radiance *= emitted;
                } else {
                    _result.radiance *= emitted.xyz();
                }
            };
        }
    }
};

class PathVolumeDirectLightingComponent final
    : public VolumeDirectLightingComponent {

  private:
    PathKernelConfig _config;
    std::unique_ptr<
        VolumeShadowComponent>
        _volume_shadow;
    std::unique_ptr<
        VolumeMeshLightComponent>
        _mesh_light;
    std::unique_ptr<
        VolumeEnvironmentLightComponent>
        _environment_light;
    VolumeAnalyticLightSampling
        _light_sampling;
    AreaLightSampling
        _area_sampling;
    VolumeLightInterval
        _light_interval;

    void _propose_distant(
        UInt light_index,
        Float segment_length,
        VolumeDirectLightProposal
            &result) const noexcept {
        result.emitter_kind =
            analytic_emitter_kind;
        result.emitter_index =
            light_index;
        result.requested_method =
            volume_sample_distance;
        result.light_position =
            make_float3(0.0f);
        result.interval = {
            .minimum = 0.0f,
            .maximum = segment_length};
        result.valid = true;
    }

    void _propose_point(
        Var<LightGpu> light,
        UInt light_index,
        const VolumeStack &path_stack,
        Float3 segment_position,
        Float2 random,
        Float segment_length,
        VolumeDirectLightProposal
            &result) const noexcept {
        const auto sample =
            _light_sampling.point(
                volume_point_light_input(
                    light,
                    std::move(
                        segment_position),
                    std::move(random)));
        $if(sample.valid) {
            result.emitter_kind =
                analytic_emitter_kind;
            result.emitter_index =
                light_index;
            result.requested_method =
                path_stack.sample_method();
            result.light_position =
                sample.position;
            result.interval = {
                .minimum = 0.0f,
                .maximum =
                    segment_length};
            result.valid = true;
        };
    }

    void _propose_spot(
        Var<LightGpu> light,
        UInt light_index,
        const VolumeStack &path_stack,
        Float3 segment_position,
        Float3 segment_direction,
        Float2 random,
        Float segment_length,
        VolumeDirectLightProposal
            &result) const noexcept {
        const auto sample =
            _light_sampling
                .spot_from_segment(
                    volume_spot_light_input(
                        light,
                        segment_position,
                        std::move(random)));
        $if(sample.valid) {
            const auto interval =
                _light_interval.spot(
                    {.ray_origin =
                         segment_position,
                     .ray_direction =
                         segment_direction,
                     .interval =
                         {.minimum = 0.0f,
                          .maximum =
                              segment_length},
                     .center =
                         light_gpu_position(light),
                     .axis_x =
                         light_gpu_axis_x(light),
                     .axis_y =
                         light_gpu_axis_y(light),
                     .axis_z =
                         light_gpu_axis_z(light),
                     .axis_scale =
                         light_gpu_axis_scale(light),
                     .spot = light.spot});
            $if(interval.valid) {
                result.emitter_kind =
                    analytic_emitter_kind;
                result.emitter_index =
                    light_index;
                result.requested_method =
                    path_stack
                        .sample_method();
                result.light_position =
                    sample.position;
                result.interval =
                    interval.interval;
                result.valid = true;
            };
        };
    }

    void _propose_area(
        Var<LightGpu> light,
        UInt light_index,
        const VolumeStack &path_stack,
        Float3 segment_position,
        Float3 segment_direction,
        Float2 random,
        Float segment_length,
        VolumeDirectLightProposal
            &result) const noexcept {
        const auto sample =
            _area_sampling.from_segment(
                area_light_sample_input(
                    light,
                    segment_position,
                    std::move(random)));
        $if(sample.valid) {
            const auto interval =
                _light_interval.area(
                    {.ray_origin =
                         segment_position,
                     .ray_direction =
                         segment_direction,
                     .interval =
                         {.minimum = 0.0f,
                          .maximum =
                              segment_length},
                     .center =
                         light_gpu_position(light),
                     .axis_u =
                         light_gpu_axis_x(light),
                     .axis_v =
                         light_gpu_axis_y(light),
                     .axis_z =
                         light_gpu_axis_z(light),
                     .length_u =
                         light_gpu_size_u(light),
                     .length_v =
                         light_gpu_size_v(light),
                     .spread =
                         light.area,
                     .ellipse =
                         (light.flags &
                          light_flag_ellipse) !=
                         0u});
            $if(interval.valid) {
                result.emitter_kind =
                    analytic_emitter_kind;
                result.emitter_index =
                    light_index;
                result.requested_method =
                    path_stack
                        .sample_method();
                result.light_position =
                    sample.position;
                result.interval =
                    interval.interval;
                result.valid = true;
            };
        };
    }

  public:
    explicit PathVolumeDirectLightingComponent(
        const PathKernelConfig &config)
        : _config{config},
          _volume_shadow{
              make_volume_shadow_component(
                  config)},
          _mesh_light{
              make_volume_mesh_light_component(
                  config)},
          _environment_light{
              make_volume_environment_light_component(
                  config)} {}

    VolumeDirectLightProposal propose(
        const ClosestPathEvent &event,
        const VolumeStack &path_stack,
        Float3 segment_position,
        Float3 segment_direction,
        Float segment_length)
        const noexcept override {
        auto &selected =
            event.bounce.random().selected_light;
        if (_config.use_light_tree) {
            // Cycles selects a volume light against the complete free-flight
            // segment. The same Sobol light dimension is reused; only the
            // spatial proposal changes from the surface specialization.
            selected = _config.light_tree.volume_sample(
                event.bounce.random().light_sample.z,
                segment_position,
                segment_direction,
                segment_length,
                true);
        }
        const auto selected_analytic =
            selected.kind ==
            analytic_emitter_kind;
        VolumeDirectLightProposal result{
            .emitter_kind =
                ~0u,
            .emitter_index = 0u,
            .requested_method =
                volume_sample_none,
            .light_position =
                make_float3(0.0f),
            .interval =
                {.minimum = 0.0f,
                 .maximum =
                     segment_length},
            .valid = false};
        // Non-analytic distribution entries do not index light_buffer.
        $if(selected_analytic) {
            const auto light_index =
                selected.index;
            Var<LightGpu> light =
                _config.scene->light_buffer
                    ->read(light_index);
            const auto distant =
                light.type ==
                static_cast<std::uint32_t>(
                    contract::LightType::
                        distant);
            const auto point =
                light.type ==
                static_cast<std::uint32_t>(
                    contract::LightType::
                        point);
            const auto spot =
                light.type ==
                static_cast<std::uint32_t>(
                    contract::LightType::
                        spot);
            const auto area =
                light.type ==
                static_cast<std::uint32_t>(
                    contract::LightType::
                        area);
            const auto visible_to_volume =
                (light.visibility_mask &
                 contract::visibility_bit(
                     contract::
                         RayVisibility::
                             volume_scatter)) !=
                0u;
            const auto eligible =
                visible_to_volume &
                !cycles_light::select_reached_max_bounces(
                    event.bounce.sample.path_depth,
                    light.max_bounces) &
                (segment_length > 0.0f);
            $if(eligible & distant) {
                _propose_distant(
                    light_index,
                    segment_length,
                    result);
            }
            $elif(eligible & point) {
                _propose_point(
                    light,
                    light_index,
                    path_stack,
                    segment_position,
                    event.bounce.random()
                        .light_sample.xy(),
                    segment_length,
                    result);
            }
            $elif(eligible & spot) {
                _propose_spot(
                    light,
                    light_index,
                    path_stack,
                    segment_position,
                    segment_direction,
                    event.bounce.random()
                        .light_sample.xy(),
                    segment_length,
                    result);
            }
            $elif(eligible & area) {
                _propose_area(
                    light,
                    light_index,
                    path_stack,
                    segment_position,
                    segment_direction,
                    event.bounce.random()
                        .light_sample.xy(),
                    segment_length,
                    result);
            };
            if ((_config.scene->light_type_mask & cylinder_light::bit) != 0u) {
                $if(eligible & (light.type == cylinder_light::type)) {
                    // Keep the whole segment. Reject the back side at the
                    // scatter position, never at the start of the segment.
                    result.emitter_kind = analytic_emitter_kind;
                    result.emitter_index = light_index;
                    result.requested_method = path_stack.sample_method();
                    result.light_position = cylinder_light::position(
                        light, event.bounce.random().light_sample.xy());
                    result.valid = true;
                };
            }
        };
        _mesh_light->propose(
            event,
            path_stack,
            segment_position,
            segment_direction,
            segment_length,
            result);
        _environment_light->propose(
            event,
            path_stack,
            segment_length,
            result);
        return result;
    }

    std::unique_ptr<
        VolumeDirectLightProvider>
    make_light_provider(
        ClosestPathEvent &event,
        const VolumeDirectLightProposal
            &proposal,
        Float3 segment_position,
        Float3 segment_direction,
        VolumeDirectLightSample &result)
        const override {
        std::vector<std::unique_ptr<
            VolumeDirectLightProvider>>
            providers;
        providers.emplace_back(
            std::make_unique<
                AnalyticVolumeLightProvider>(
                    _config,
                    event,
                    proposal,
                    segment_position,
                    segment_direction,
                    result));
        providers.emplace_back(
            _mesh_light
                ->make_light_provider(
                    event,
                    proposal,
                    segment_position,
                    segment_direction,
                    result));
        providers.emplace_back(
            _environment_light
                ->make_light_provider(
                    event,
                    proposal,
                    segment_position,
                    segment_direction,
                    result));
        return std::make_unique<
            CombinedVolumeLightProvider>(
                std::move(providers),
                result, event, std::move(segment_position),
                std::move(segment_direction),
                make_cycles_svm_light_emission_component(
                    _config.scene, _config.camera_projection,
                    _config.reflective_caustics, _config.refractive_caustics));
    }

    void accumulate(
        ClosestPathEvent &event,
        const VolumeDirectLightSample &light,
        const VolumeDirectScatter &volume,
        const VolumeStack &path_stack,
        Float3 segment_position,
        Bool inside_volume)
        const noexcept override {
        auto &bounce = event.bounce;
        auto &sample = bounce.sample;
        auto &invocation =
            sample.invocation;
        Bool eligible =
            inside_volume &
            light.valid &
            volume.scattered &
            volume.phase.valid &
            (volume.phase.value != 0.0f) &
            (sample
                 .continuation_probability >
             0.0f);
        if (_config.scene->has_receiver_links) {
            eligible &= !excludes_light_path(*_config.scene, light.light_object,
                                            path_stack.entry(0u).object, false);
        }
        $if(eligible) {
            const auto phase_pdf =
                select(
                    0.0f,
                    volume.phase.pdf,
                    light.use_mis);
            Float mis_weight = _config.light_transport.nee_light_weight(light.pdf, phase_pdf);
            if (_config.scene->has_shadow_links) {
                $if(uses_linked_shadows(*_config.scene, light.light_object)) {
                    mis_weight = 1.f;
                };
            }
            const auto run_shadow_and_accumulate = [&](
                Float3 &contribution_out) noexcept {
                const auto position =
                    segment_position +
                    sample.ray->direction() * volume.distance;
                Var<luisa::compute::Ray> surface_shadow_ray = make_ray(
                    position, light.direction, 0.0f, light.maximum_distance);
                Var<luisa::compute::Ray> volume_shadow_ray = make_ray(
                    position, light.direction, 0.0f, light.maximum_distance);
                Bool part_occluded = false;
                if (_config.scene && _config.scene->ooc_instance_partition_cache) {
                    _config.scene->ooc_instance_partition_cache
                        ->emit_trace_shadow_any_blocking(
                            surface_shadow_ray,
                            shadow_visibility,
                            surface_ray::invalid_primitive,
                            surface_ray::invalid_primitive,
                            part_occluded, sample.part_wait_resident, light.light_object);
                }
                contribution_out = make_float3(0.0f);
                $if(!part_occluded) {
                const auto surface_shadow = make_resident_shadow_trace(sample, true)(
                        surface_shadow_ray,
                        0.0f,
                        0.0f,
                        surface_ray::invalid_primitive,
                        surface_ray::invalid_primitive,
                        light.light_object,
                        light.light_primitive,
                        invocation.parameters.transparent_max_bounces,
                        invocation.parameters.shadow_storage_capacity,
                        invocation.parameters.shadow_storage_block_size,
                        make_float3(1.0f),
                        make_shadow_shader_context(pack_shader_evaluation_state(
                            cycles_path_state::shadow_shader_state(
                                sample.path_depth,
                                sample.diffuse_depth,
                                sample.glossy_depth,
                                sample.transparent_depth,
                                sample.transmission_depth)),
                            0.0f, sample.sample_index, sample.rng_hash,
                            sample.cycles_rng_offset, sample.volume_bounds_bounce),
                        invocation.parameters);
                const auto surface_transmittance = surface_shadow->transmittance;
                if (_config.scene->needs_shadow_mis()) {
                    $if(surface_shadow->shadow_only_skip != 0u) { mis_weight = 1.f; };
                }
                if (_config.photon_map && _config.sppm.volume) {
                    // Alpha cutouts and unlinked casters do not claim NEE.
                    const auto eligible_depth = (sample.path_depth + 1u < invocation.parameters.max_bounces) &
                        ((sample.transmission_depth < invocation.parameters.max_transmission_bounces) |
                         (sample.glossy_depth < invocation.parameters.max_glossy_bounces));
                    $if(light.caustics & eligible_depth &
                        ((surface_shadow->shadow_only_skip & shadow_skip_caustic) != 0u)) {
                        mis_weight = 0.f;
                    };
                }
                if (sample.is_spectral()) {
                    const auto sec_term =
                        sample.spectrum().dimension() == 1u
                            ? Bool{true}
                            : (sample.is_xyz3()
                                   ? Bool{false}
                                   : sample.spectral_secondary_terminated());
                    auto surface_trans_4 =
                        sample.spectrum()
                            .decode_reflectance_eval(
                                surface_transmittance,
                                sample.effective_wavelengths())
                            .chunk_at(0u);
                    surface_trans_4 = select(
                        surface_trans_4, make_float4(1.0f),
                        (surface_transmittance.x == 1.0f) &
                            (surface_transmittance.y == 1.0f) &
                            (surface_transmittance.z == 1.0f));
                    surface_trans_4 = select(
                        surface_trans_4, make_float4(0.0f),
                        (surface_transmittance.x == 0.0f) &
                            (surface_transmittance.y == 0.0f) &
                            (surface_transmittance.z == 0.0f));
                    const auto volume_trans_4 = _volume_shadow->emit_spectral(
                        sample,
                        path_stack,
                        volume_shadow_ray,
                        light.light_instance,
                        light.light_accel_primitive);
                    const auto vol_t4 = volume.spectral_throughput.value_or(
                        make_float4(volume.throughput, 0.0f));
                    const auto rad_spec = light.spectral_radiance.value_or(
                        make_float4(light.radiance, 0.0f));
                    const auto unshadowed_spec =
                        make_float4(volume.phase.value) * rad_spec *
                        (mis_weight / max(light.pdf, 1.0e-20f));
                    const auto roulette_max = cycles_spectrum::max_abs_active(
                        unshadowed_spec, sec_term);
                    const auto roulette_weight = invocation.sample_light_roulette(
                        make_float3(roulette_max, 0.0f, 0.0f),
                        bounce.random().light_terminate_sample);
                    const auto spec_contrib =
                        (vol_t4 / sample.continuation_probability) *
                        unshadowed_spec * surface_trans_4 * volume_trans_4 *
                        roulette_weight;
                    contribution_out = sample.spectrum_to_rgb(
                        sample.spectrum_canon_from_chunk0(spec_contrib));
                } else {
                    const auto volume_transmittance =
                        _volume_shadow->emit(
                            sample,
                            path_stack,
                            volume_shadow_ray,
                            light.light_instance,
                            light.light_accel_primitive);
                    const auto unshadowed =
                        make_float3(volume.phase.value) *
                        light.radiance *
                        (mis_weight / max(light.pdf, 1.0e-20f));
                    const auto roulette_weight = invocation.sample_light_roulette(
                        unshadowed,
                        bounce.random().light_terminate_sample);
                    const auto continuation =
                        volume.throughput / sample.continuation_probability;
                    contribution_out =
                        continuation * unshadowed * surface_transmittance *
                        volume_transmittance * roulette_weight;
                }
                };
            };
            if (sample.is_spectral()) {
                const auto sec_term =
                    sample.spectrum().dimension() == 1u
                        ? Bool{true}
                        : (sample.is_xyz3()
                               ? Bool{false}
                               : sample.spectral_secondary_terminated());
                const auto rad_spec = light.spectral_radiance.value_or(
                    make_float4(light.radiance, 0.0f));
                const auto unshadowed_spec =
                    make_float4(volume.phase.value) * rad_spec *
                    (mis_weight / max(light.pdf, 1.0e-20f));
                const auto roulette_max = cycles_spectrum::max_abs_active(
                    unshadowed_spec, sec_term);
                const auto roulette_weight = invocation.sample_light_roulette(
                    make_float3(roulette_max, 0.0f, 0.0f),
                    bounce.random().light_terminate_sample);
                $if(roulette_weight > 0.0f) {
                    Float3 contribution_unclamped;
                    run_shadow_and_accumulate(contribution_unclamped);
                    const auto contribution = invocation.clamp_contribution(
                        contribution_unclamped, sample.path_depth);
                    accumulate_volume_light_film(sample, contribution, sample.path_depth == 0u);
                };
            } else {
                const auto unshadowed =
                    make_float3(volume.phase.value) *
                    light.radiance *
                    (mis_weight /
                     max(
                         light.pdf,
                         1.0e-20f));
                const auto roulette_weight =
                    invocation
                        .sample_light_roulette(
                            unshadowed,
                            bounce.random()
                                .light_terminate_sample);
                $if(roulette_weight > 0.0f) {
                    Float3 contribution_unclamped;
                    run_shadow_and_accumulate(contribution_unclamped);
                    const auto contribution = invocation.clamp_contribution(
                        contribution_unclamped, sample.path_depth);
                    accumulate_volume_light_film(sample, contribution, sample.path_depth == 0u);
                };
            }
        };
    }
};

}// namespace

std::unique_ptr<
    VolumeDirectLightingComponent>
make_volume_direct_lighting_component(
    const PathKernelConfig &config) {
    return std::make_unique<
        PathVolumeDirectLightingComponent>(
        config);
}

}// namespace psycles::luisa_backend::detail
