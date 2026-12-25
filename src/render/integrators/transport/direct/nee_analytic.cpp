#include "../lighting/cylinder.h"
#include "../../../schedule/builder.h"

#include "../lighting/area.h"
#include "trace.h"

#include <psycles/render/integrators/transport/lighting/analytic_intersection.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/integrators/transport/lighting/limits.h>
#include <psycles/render/integrators/transport/surface/ray.h>

#include <utility>

namespace psycles::render::detail {
namespace {

class AnalyticDirectLightProvider final : public DirectLightProvider {

  private:
    DirectLightingContext &_context;
    DirectLightSampleState &_result;
    AreaLightSampling _area_sampling;
    std::shared_ptr<const DirectLightTraceRecorder> _trace;

  public:
    AnalyticDirectLightProvider(
        DirectLightingContext &context,
        DirectLightSampleState &result,
        std::shared_ptr<const DirectLightTraceRecorder> trace)
        : _context{context}, _result{result}, _trace{std::move(trace)} {}

    void sample() const noexcept override {
        auto &bounce = _context.bounce;
        auto &sample = bounce.sample;
        auto &invocation = sample.invocation;
        const auto &config = invocation.config;
        const auto &scene = config.scene;
        auto &surface = _context.surface;
        auto &selected_light = bounce.random().selected_light;
        auto &light_sample = bounce.random().light_sample;
        auto &hit_position = surface.hit_position;
        auto &surface_runtime_flags =
            _context.shading.surface_runtime_flags;
        auto &path_depth = sample.path_depth;
        $if(selected_light.kind ==
            static_cast<std::uint32_t>(
                lights::LightDistributionEmitterKind::analytic_light)) {
            UInt light_index = selected_light.index;
            Var<LightGpu> light = scene->light_buffer->read(light_index);
            const auto reached_max_bounces =
                lighting::select_reached_max_bounces(
                    path_depth, light.max_bounces);
            Float3 wi = make_float3(0.0f);
            Float3 light_radiance = make_float3(0.0f);
            Float3 light_position = light_gpu_position(light);
            Float3 light_normal = make_float3(0.0f, 0.0f, 1.0f);
            Float2 light_uv = make_float2(0.5f);
            Float light_distance = ray_maximum;
            Float light_pdf = 0.0f;
            Float light_eval_factor = 0.0f;
            Bool light_valid = false;

            auto sample_other = [&]() {
                $if(light.type == static_cast<std::uint32_t>(LightType::area)) {
                    const auto finite_sample =
                        _area_sampling.from_position(
                            area_light_sample_input(
                                light,
                                hit_position,
                                light_sample.xy()));
                    wi = finite_sample.direction;
                    light_position =
                        finite_sample.position;
                    light_normal =
                        finite_sample.normal;
                    light_uv = finite_sample.uv;
                    light_distance =
                        finite_sample.distance;
                    light_pdf =
                        finite_sample
                            .conditional_pdf;
                    light_eval_factor =
                        finite_sample
                            .evaluation_factor;
                    light_radiance =
                        light_gpu_color(light) *
                        (light_gpu_power(light) *
                         light_eval_factor);
                    light_valid =
                        finite_sample.valid;
                }
                $elif(light.type ==
                      static_cast<std::uint32_t>(LightType::distant)) {
                    Bool normalize_power =
                        (light.flags & light_flag_normalize) != 0u;
                    const auto distant_sample =
                        lighting::analytic::sampling::sample_distant_light(
                            light_gpu_axis_z(light),
                            light_gpu_angle(light),
                            light_sample.xy(),
                            normalize_power);
                    wi = distant_sample.direction;
                    light_pdf = distant_sample.conditional_pdf;
                    light_eval_factor = distant_sample.evaluation_factor;
                    light_radiance =
                        light_gpu_color(light) *
                        (light_gpu_power(light) * distant_sample.evaluation_factor);
                    light_position = -wi;
                    light_normal = -wi;
                    light_distance = lighting::distant_ray_length;
                    light_valid = true;
                }
                $else {
                    const auto sphere = (light.flags & light_flag_sphere) != 0u;
                    const auto inside_sphere =
                        sphere & (light_gpu_radius(light) > 0.0f) &
                        (length_squared(hit_position - light_gpu_position(light)) <=
                         light_gpu_radius(light) * light_gpu_radius(light));
                    // The unified pre-NEE closure capability summary also
                    // supplies Cycles' transmission bit for the special case of
                    // a shading point inside spherical emitter geometry.
                    const auto has_transmission =
                        (surface_runtime_flags &
                         shaders::closure::runtime_bsdf_has_transmission) != 0u;
                    const auto normalize_power =
                        (light.flags & light_flag_normalize) != 0u;
                    lighting::analytic::sampling::FiniteLightSample finite_sample{
                        .valid = false,
                        .direction = make_float3(0.0f),
                        .position = light_gpu_position(light),
                        .normal = make_float3(0.0f),
                        .uv = make_float2(0.0f),
                        .distance = 0.0f,
                        .conditional_pdf = 0.0f,
                        .evaluation_factor = 0.0f};
                    const auto spot =
                        light.type == static_cast<std::uint32_t>(LightType::spot);
                    $if(spot) {
                        finite_sample = lighting::analytic::sampling::sample_spot_light(
                            hit_position,
                            _context.shading.shading_normal,
                            has_transmission,
                            light_gpu_position(light),
                            light_gpu_radius(light),
                            sphere,
                            light_gpu_axis_x(light),
                            light_gpu_axis_y(light),
                            light_gpu_axis_z(light),
                            light_gpu_axis_scale(light),
                            light.spot,
                            light_sample.xy(),
                            normalize_power);
                    }
                    $else {
                        finite_sample = lighting::analytic::sampling::sample_point_light(
                            hit_position,
                            _context.shading.shading_normal,
                            has_transmission,
                            light_gpu_position(light),
                            light_gpu_radius(light),
                            sphere,
                            light_gpu_axis_x(light),
                            light_gpu_axis_y(light),
                            light_gpu_axis_z(light),
                            light_gpu_axis_scale(light),
                            light_sample.xy(),
                            normalize_power);
                    };
                    wi = finite_sample.direction;
                    light_position = finite_sample.position;
                    light_normal = finite_sample.normal;
                    light_uv = finite_sample.uv;
                    light_distance = finite_sample.distance;
                    light_pdf = finite_sample.conditional_pdf;
                    light_eval_factor = finite_sample.evaluation_factor;
                    light_radiance =
                        light_gpu_color(light) * (light_gpu_power(light) * light_eval_factor);
                    light_valid = finite_sample.valid;
                };
            };
            if ((scene->light_type_mask & cylinder_light::bit) != 0u) {
                $if(light.type == cylinder_light::type) {
                    const auto finite = cylinder_light::sample(
                        light, hit_position, light_sample.xy());
                    wi = finite.direction;
                    light_position = finite.position;
                    light_normal = finite.normal;
                    light_uv = finite.uv;
                    light_distance = finite.distance;
                    light_pdf = finite.conditional_pdf;
                    light_eval_factor = finite.evaluation_factor;
                    light_radiance = light_gpu_color(light) * (light_gpu_power(light) * light_eval_factor);
                    light_valid = finite.valid;
                }
                $else { sample_other(); };
            } else {
                sample_other();
            }

            if (_context.linked) {
                auto &p = *_context.linked;
                $if(p.valid) {
                    // A miss leaves the lamp proposal with probability one.
                    const auto accept_hit = [&](const auto &hit) {
                        $if(hit.valid & (hit.conditional_pdf > 0.f)) {
                            p.accept_hit();
                            $if(p.sample_bsdf) {
                                wi = p.direction;
                                light_position = hit.position;
                                light_normal = hit.normal;
                                light_uv = hit.uv;
                                light_distance = hit.distance;
                                light_pdf = hit.conditional_pdf;
                                light_eval_factor = hit.evaluation_factor;
                                light_valid = true;
                                light_radiance = light_gpu_color(light) * (light_gpu_power(light) * light_eval_factor);
                            };
                        };
                    };
                    const auto has = [&](LightType type) {
                        return (scene->light_type_mask & (1u << static_cast<unsigned>(type))) != 0u;
                    };
                    const auto normalized = (light.flags & light_flag_normalize) != 0u;
                    namespace intersect = lighting::analytic::intersection;
                    if (has(LightType::area)) {
                        $if(light.type == static_cast<unsigned>(LightType::area)) {
                            accept_hit(intersect::intersect_area(
                                hit_position, p.direction, 0.0f, ray_maximum, light_gpu_position(light),
                                light_gpu_axis_x(light), light_gpu_size_u(light), light_gpu_axis_y(light), light_gpu_size_v(light),
                                light_gpu_axis_z(light), (light.flags & light_flag_ellipse) != 0u,
                                light.area, normalized));
                        };
                    }
                    if (has(LightType::distant)) {
                        $if(light.type == static_cast<unsigned>(LightType::distant)) {
                            // The cone's density and radiance are constant.
                            // Compare chord lengths for small angular radii.
                            const auto chord = 2.0f * sin(0.25f * light_gpu_angle(light));
                            $if(length_squared(p.direction - light_gpu_axis_z(light)) <= chord * chord) {
                                p.accept_hit();
                                $if(p.sample_bsdf) {
                                    wi = p.direction;
                                    light_position = -wi;
                                    light_normal = -wi;
                                };
                            };
                        };
                    }
                    if (has(LightType::point) || has(LightType::spot)) {
                        const auto sphere = (light.flags & light_flag_sphere) != 0u;
                        const auto transmission = (surface_runtime_flags &
                            shaders::closure::runtime_bsdf_has_transmission) != 0u;
                        if (has(LightType::point)) {
                            $if(light.type == static_cast<unsigned>(LightType::point)) {
                                accept_hit(intersect::intersect_point(
                                    hit_position, p.direction, 0.0f, ray_maximum, light_gpu_position(light),
                                    light_gpu_radius(light), sphere, light_gpu_axis_x(light), light_gpu_axis_y(light),
                                    light_gpu_axis_z(light), light_gpu_axis_scale(light), normalized,
                                    _context.shading.shading_normal, transmission));
                            };
                        }
                        if (has(LightType::spot)) {
                            $if(light.type == static_cast<unsigned>(LightType::spot)) {
                                accept_hit(intersect::intersect_spot(
                                    hit_position, p.direction, 0.0f, ray_maximum, light_gpu_position(light),
                                    light_gpu_radius(light), sphere, light_gpu_axis_x(light), light_gpu_axis_y(light),
                                    light_gpu_axis_z(light), light_gpu_axis_scale(light), light.spot, normalized,
                                    _context.shading.shading_normal, transmission));
                            };
                        }
                    }
                    if (has(LightType::cylinder)) {
                        $if(light.type == cylinder_light::type) {
                            accept_hit(cylinder_light::intersect(
                                light, hit_position, p.direction, 0.0f, ray_maximum));
                        };
                    }
                };
            }
            light_pdf *= selected_light.selection_pdf;
            $if(!reached_max_bounces & light_valid & (light_pdf > 0.0f)) {
                _trace->record_sample(
                    bounce,
                    {.type = light.shader_light_type,
                     .emitter_id = selected_light.emitter_id,
                     .primitive = light_index,
                     .object = light.source_object_index,
                     .light_group = light.source_light_group,
                     .shader = light.packed_shader_id,
                     .pdf = light_pdf,
                     .selection_pdf = selected_light.selection_pdf,
                     .evaluation_factor = light_eval_factor,
                     .direction = wi,
                     .position = light_position,
                     .geometric_normal = light_normal,
                     .distance = light_distance});
                const auto constant_emission =
                    (light.flags &
                     light_flag_constant_emission) != 0u;
                Float3 light_shader = make_float3(0.0f);
                std::optional<SampledSpectrum> spectral_radiometric_weight{};
                std::optional<SampledSpectrum> spectral_light_shader{};
                const bool spectral = sample.is_spectral();
                if (spectral) {
                    const auto &spec = sample.spectrum();
                    const auto swl = sample.effective_wavelengths();
                    spectral_radiometric_weight.emplace(
                        spec.decode_reflectance(light_gpu_color(light), swl) *
                        (light_gpu_power(light) * light_eval_factor));
                    spectral_light_shader.emplace(spec.zero());
                }
                $if(constant_emission) {
                    if (spectral) {
                        *spectral_light_shader =
                            sample.analytic_light_constant_shader_spectrum(light);
                        if (spectral_light_shader->dim() >= 3u) {
                            light_shader = make_float3(
                                spectral_light_shader->lane(0u),
                                spectral_light_shader->lane(1u),
                                spectral_light_shader->lane(2u));
                        } else {
                            light_shader =
                                make_float3(spectral_light_shader->hero());
                        }
                    } else {
                        light_shader =
                            sample.analytic_light_constant_shader(light);
                    }
                };
                const auto forward_intersectable =
                    (light.flags & light_flag_forward_intersectable) != 0u;
                _result.accept(
                    {.direction = wi,
                     .target_position = light_position,
                     .light_normal = light_normal,
                     .light_uv = light_uv,
                     .barycentric = make_float2(0.0f),
                     .radiometric_weight = light_radiance,
                     .light_shader = light_shader,
                     .pdf = light_pdf,
                     .normalization_pdf = max(light_pdf, 1.0e-20f),
                     .distance = light_distance,
                     .emitter_kind = static_cast<std::uint32_t>(
                         lights::LightDistributionEmitterKind::analytic_light),
                     .emitter_index = light_index,
                     .light_object = light.source_object_index,
                     .light_primitive = light_index,
                     .shader_flags = light.source_shader_flags,
                     .apply_mis = forward_intersectable,
                     .constant_light_shader = constant_emission,
                     .distant =
                         light.type == static_cast<std::uint32_t>(
                                           LightType::distant),
                     .valid = true,
                     .spectral_radiometric_weight = spectral_radiometric_weight,
                     .spectral_light_shader = spectral_light_shader});
            }
            $else {
                _trace->record_failed_sample(
                    bounce,
                    {.emitter_id = selected_light.emitter_id,
                     .primitive = ~cast<int>(light_index),
                     .object = cast<int>(light.source_object_index),
                     .visibility_flag = 0u,
                     .selection_pdf = selected_light.selection_pdf});
            };
        };
    }
};

class AnalyticLightingComponent final : public DirectLightingComponent {

  private:
    std::shared_ptr<const DirectLightTraceRecorder> _trace;

  public:
    explicit AnalyticLightingComponent(
        std::shared_ptr<const DirectLightTraceRecorder> trace)
        : _trace{std::move(trace)} {}

    [[nodiscard]] std::unique_ptr<DirectLightProvider>
    make_light_provider(DirectLightingContext &context,
                        DirectLightSampleState &sample) const override {
        return std::make_unique<AnalyticDirectLightProvider>(
            context, sample, _trace);
    }
};

} // namespace

std::unique_ptr<DirectLightingComponent>
make_analytic_lighting_component(
    std::shared_ptr<const DirectLightTraceRecorder> trace) {
    return std::make_unique<AnalyticLightingComponent>(
        std::move(trace));
}

} // namespace psycles::render::detail
