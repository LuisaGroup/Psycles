#include "../../../schedule/builder.h"

#include "../../../shaders/context/shader_identity.h"
#include "task.h"
#include "trace.h"
#include "../../../sensors/film/accumulator.h"
#include "../../../schedule/memory/vt/cache.h"
#include "../../../schedule/transitions.h"
#include "../volume/shadow.h"

#include <psycles/render/path_flags.h>
#include <psycles/render/integrators/transport/ray_differential.h>
#include <psycles/render/integrators/transport/surface/ray.h>

#include <utility>

#include <luisa/dsl/coro_func.h>

namespace psycles::render::detail {

DirectLightSampleState DirectLightSampleState::empty(
    const SpectrumInstance *spectrum) noexcept {
    DirectLightSampleState state{
        .direction = make_float3(0.0f, 0.0f, 1.0f),
        .target_position = make_float3(0.0f),
        .light_normal = make_float3(0.0f, 0.0f, 1.0f),
        .light_uv = make_float2(0.0f),
        .barycentric = make_float2(0.0f),
        .radiometric_weight = make_float3(0.0f),
        .light_shader = make_float3(0.0f),
        .pdf = 0.0f,
        .normalization_pdf = 1.0f,
        .distance = ray_maximum,
        .emitter_kind = static_cast<std::uint32_t>(
            lights::LightDistributionEmitterKind::sentinel),
        .emitter_index = surface_ray::invalid_primitive,
        .light_object = surface_ray::invalid_primitive,
        .light_primitive = surface_ray::invalid_primitive,
        .shader_flags = 0u,
        .apply_mis = false,
        .constant_light_shader = false,
        .distant = false,
        .valid = false};
    if (spectrum != nullptr && spectrum->is_spectral()) {
        state.spectral_radiometric_weight.emplace(spectrum->zero());
        state.spectral_light_shader.emplace(spectrum->zero());
    }
    return state;
}

void DirectLightSampleState::accept(
    const DirectLightSampleState &proposal) noexcept {
    // Every caller is guarded by equality with a distinct
    // LightDistributionEmitterKind value. Consequently accepted writes are
    // pairwise disjoint and this is a phi-like merge, not last-writer-wins
    // conflict resolution.
    direction = proposal.direction;
    target_position = proposal.target_position;
    light_normal = proposal.light_normal;
    light_uv = proposal.light_uv;
    barycentric = proposal.barycentric;
    radiometric_weight = proposal.radiometric_weight;
    light_shader = proposal.light_shader;
    pdf = proposal.pdf;
    normalization_pdf = proposal.normalization_pdf;
    distance = proposal.distance;
    emitter_kind = proposal.emitter_kind;
    emitter_index = proposal.emitter_index;
    light_object = proposal.light_object;
    light_primitive = proposal.light_primitive;
    shader_flags = proposal.shader_flags;
    apply_mis = proposal.apply_mis;
    constant_light_shader = proposal.constant_light_shader;
    distant = proposal.distant;
    valid = proposal.valid;
    if (spectral_radiometric_weight.has_value() &&
        proposal.spectral_radiometric_weight.has_value()) {
        *spectral_radiometric_weight = *proposal.spectral_radiometric_weight;
    }
    if (spectral_light_shader.has_value() &&
        proposal.spectral_light_shader.has_value()) {
        *spectral_light_shader = *proposal.spectral_light_shader;
    }
}

DirectLightTransportState DirectLightTransportState::empty(
    const SpectrumInstance *spectrum) noexcept {
    DirectLightTransportState state{
        .weighted_bsdf = make_float3(0.0f),
        .light_shader = make_float3(0.0f),
        .direction = make_float3(0.0f, 0.0f, 1.0f),
        .target_position = make_float3(0.0f),
        .bsdf = make_float3(0.0f),
        .diffuse_bsdf = make_float3(0.0f),
        .glossy_bsdf = make_float3(0.0f),
        .light_object = surface_ray::invalid_primitive,
        .light_primitive = surface_ray::invalid_primitive,
        .shader_flags = 0u,
        .average_roughness_squared = 0.0f,
        .light_terminate_sample = 0.0f,
        .constant_light_shader = false,
        .distant = false,
        .valid = false};
    if (spectrum != nullptr && spectrum->is_spectral()) {
        state.spectral_weighted_bsdf.emplace(spectrum->zero());
        state.spectral_light_shader.emplace(spectrum->zero());
        state.spectral_bsdf.emplace(spectrum->zero());
        state.spectral_diffuse_bsdf.emplace(spectrum->zero());
        state.spectral_glossy_bsdf.emplace(spectrum->zero());
    }
    return state;
}

void DirectLightTransportState::accept(
    const DirectLightTransportState &other) noexcept {
    weighted_bsdf = other.weighted_bsdf;
    light_shader = other.light_shader;
    direction = other.direction;
    target_position = other.target_position;
    bsdf = other.bsdf;
    diffuse_bsdf = other.diffuse_bsdf;
    glossy_bsdf = other.glossy_bsdf;
    light_object = other.light_object;
    light_primitive = other.light_primitive;
    shader_flags = other.shader_flags;
    average_roughness_squared = other.average_roughness_squared;
    light_terminate_sample = other.light_terminate_sample;
    shadow_mis_weight = other.shadow_mis_weight;
    spectral_terminated_secondary = other.spectral_terminated_secondary;
    photon_connection = other.photon_connection;
    constant_light_shader = other.constant_light_shader;
    distant = other.distant;
    valid = other.valid;
    const auto copy_opt = [](std::optional<SampledSpectrum> &dst,
                             const std::optional<SampledSpectrum> &src) noexcept {
        if (dst.has_value() && src.has_value()) {
            *dst = *src;
        }
    };
    copy_opt(spectral_weighted_bsdf, other.spectral_weighted_bsdf);
    copy_opt(spectral_light_shader, other.spectral_light_shader);
    copy_opt(spectral_bsdf, other.spectral_bsdf);
    copy_opt(spectral_diffuse_bsdf, other.spectral_diffuse_bsdf);
    copy_opt(spectral_glossy_bsdf, other.spectral_glossy_bsdf);
}

void DirectLightTransportState::accept(
    const SurfaceEvaluation &evaluation, Float3 proposal_weighted_bsdf,
    Float3 proposal_light_shader, Float3 proposal_direction,
    Float3 proposal_target_position, Bool proposal_distant,
    UInt proposal_light_object, UInt proposal_light_primitive,
    UInt proposal_shader_flags,
    Bool proposal_constant_light_shader) noexcept {
    weighted_bsdf = proposal_weighted_bsdf;
    light_shader = proposal_light_shader;
    direction = proposal_direction;
    target_position = proposal_target_position;
    bsdf = evaluation.f;
    diffuse_bsdf = evaluation.diffuse_f;
    glossy_bsdf = evaluation.glossy_f;
    light_object = proposal_light_object;
    light_primitive = proposal_light_primitive;
    shader_flags = proposal_shader_flags;
    average_roughness_squared = evaluation.average_roughness_squared;
    constant_light_shader = proposal_constant_light_shader;
    distant = proposal_distant;
    valid = true;
}

void DirectLightTransportState::accept(
    const SurfaceEvaluation &evaluation,
    const SampledSpectrum &proposal_weighted_bsdf,
    const SampledSpectrum &proposal_light_shader,
    Float3 proposal_direction, Float3 proposal_target_position,
    Bool proposal_distant, UInt proposal_light_object,
    UInt proposal_light_primitive, UInt proposal_shader_flags,
    Bool proposal_constant_light_shader,
    const PathSampleContext *spectral_sample) noexcept {
    const auto preview3 = [](const SampledSpectrum &s) noexcept -> Float3 {
        if (s.is_vec3()) {
            return s.vec3();
        }
        if (s.is_scalar()) {
            return make_float3(s.scalar());
        }
        return s.chunk_at(0u).xyz();
    };
    accept(evaluation, preview3(proposal_weighted_bsdf),
           preview3(proposal_light_shader), proposal_direction,
           proposal_target_position, proposal_distant, proposal_light_object,
           proposal_light_primitive, proposal_shader_flags,
           proposal_constant_light_shader);
    const auto to_canon = [&](const std::optional<SampledSpectrum> &ev)
        noexcept -> SampledSpectrum {
        if (!ev.has_value()) {
            return SampledSpectrum::zero(proposal_weighted_bsdf.dim());
        }
        return spectral_sample != nullptr
                   ? spectral_sample->spectrum_from_eval(*ev)
                   : *ev;
    };
    spectral_terminated_secondary =
        evaluation.spectral_terminated_secondary.value_or(Bool{false});
    if (spectral_weighted_bsdf.has_value()) {
        *spectral_weighted_bsdf = proposal_weighted_bsdf;
    }
    if (spectral_light_shader.has_value()) {
        *spectral_light_shader = proposal_light_shader;
    }
    if (spectral_bsdf.has_value()) {
        *spectral_bsdf = to_canon(evaluation.spectral_f);
    }
    if (spectral_diffuse_bsdf.has_value()) {
        *spectral_diffuse_bsdf = to_canon(evaluation.spectral_diffuse_f);
    }
    if (spectral_glossy_bsdf.has_value()) {
        *spectral_glossy_bsdf = to_canon(evaluation.spectral_glossy_f);
    }
}

namespace {

class CommonDirectLightTransportStage final : public DirectLightTransportStage {

  private:
    std::shared_ptr<const DirectLightTraceRecorder> _trace;
    DirectLightTaskEvaluator _evaluator;
    bool _path_trace_enabled{};

  public:
    explicit CommonDirectLightTransportStage(
        std::shared_ptr<const DirectLightTraceRecorder> trace,
        DirectLightTaskEvaluator evaluator,
        bool path_trace_enabled)
        : _trace{std::move(trace)}, _evaluator{std::move(evaluator)},
          _path_trace_enabled{path_trace_enabled} {}

    DirectLightTransportPreparation
    prepare(DirectLightingContext &context,
            const DirectLightTransportState &transport,
            bool defer_volume_transmittance = false) const noexcept override {
        auto &bounce = context.bounce;
        auto &sample = bounce.sample;
        auto &invocation = sample.invocation;
        const auto &config = invocation.config;
        auto &surface = context.surface;
        DirectLightTransportPreparation preparation;
        auto &task = preparation.task;
        const bool spectral = sample.is_spectral();
        const bool defer_volume_shadow =
            defer_volume_transmittance && sample.volume.enabled();
        if (spectral) {
            const auto &spec_inst = sample.spectrum();
            preparation.spectral.emplace(DirectLightSpectrumExtension{
                .unshadowed_contribution = spec_inst.zero(),
                .nee_path_throughput = spec_inst.zero(),
                .light_shader = spec_inst.zero(),
                .shadow_throughput = spec_inst.zero(),
                .u_lambda = sample.spectrum_state.u_lambda.value_or(Float{0.0f})});
        }
        if (defer_volume_shadow) {
            preparation.volume_shadow.emplace();
        }

        $if(transport.valid) {
            const Float light_terminate_sample =
                bounce.random_state != nullptr
                    ? bounce.random().light_terminate_sample
                    : transport.light_terminate_sample;
            Float3 initial_rgb = make_float3(0.0f);
            std::optional<SampledSpectrum> initial_spec;
            std::optional<SampledSpectrum> light_shader_spec;
            if (spectral) {
                initial_spec.emplace(sample.spectrum().zero());
                light_shader_spec.emplace(sample.spectrum().zero());
            }
            Bool publish = false;
            const bool may_collapse = spectral && config.scene->has_shadow_links &&
                                      config.scene->has_dispersive_materials;
            UInt shadow_flags = sample.path_flags;
            if (spectral) {
                const auto &spec_inst = sample.spectrum();
                auto weighted_spec = transport.spectral_weighted_bsdf.value_or(spec_inst.zero());
                *light_shader_spec =
                    transport.spectral_light_shader.value_or(spec_inst.zero());
                auto &path_factor = preparation.spectral->nee_path_throughput;
                path_factor = sample.throughput;
                if (may_collapse) {
                    // A linked delta proposal may have sampled dispersive
                    // transmission. Collapse this branch only, before
                    // roulette, deferred emission and shadow attenuation.
                    $if(transport.spectral_terminated_secondary) {
                        auto local_state = sample.spectrum_state;
                        const auto swl = sample.effective_wavelengths();
                        spec_inst.collapse_to_hero(
                            path_factor, local_state, swl, shadow_flags, 1.f);
                        if (spec_inst.is_xyz3()) {
                            weighted_spec = spec_inst.constant(
                                spec_inst.to_eval_order(weighted_spec, swl).hero());
                            *light_shader_spec = spec_inst.constant(
                                spec_inst.to_eval_order(*light_shader_spec, swl).hero());
                        }
                    };
                }
                const auto local_unshadowed_spec =
                    weighted_spec * *light_shader_spec;
                const auto constant_spec = finalize_direct_light_sample_spectral(
                    config.light_transport.light_sample_roulette_weight,
                    local_unshadowed_spec, path_factor,
                    (shadow_flags & path_flag::spectral_collapsed) != 0u,
                    light_terminate_sample,
                    invocation.parameters.light_inv_rr_threshold);
                *initial_spec = spec_select(weighted_spec, constant_spec,
                                            transport.constant_light_shader);
                publish = (!transport.constant_light_shader) |
                          any_nonzero(*initial_spec);
            } else {
                const auto local_unshadowed =
                    transport.weighted_bsdf * transport.light_shader;
                const auto constant_contribution = finalize_direct_light_sample(
                    config.light_transport.light_sample_roulette_weight,
                    local_unshadowed, sample.throughput.vec3(),
                    light_terminate_sample,
                    invocation.parameters.light_inv_rr_threshold);
                initial_rgb = select(
                    transport.weighted_bsdf, constant_contribution,
                    transport.constant_light_shader);
                publish =
                    (!transport.constant_light_shader) |
                    any(initial_rgb != 0.0f);
            }
            $if(publish) {
                auto shadow =
                    surface.make_shadow_terminator_origin(transport.direction);
                Float3 shadow_direction = transport.direction;
                Float shadow_maximum = ray_maximum;
                $if(!transport.distant) {
                    const auto shadow_offset =
                        transport.target_position - shadow.position;
                    shadow_direction = surface_ray::safe_normalize_length(
                        shadow_offset, shadow_maximum);
                };
                // Cycles' integrate_surface_ray_offset runs after finite
                // setup and observes the final setup direction. It may move
                // P for an ambiguous source triangle, but never re-aims D/t.
                shadow.position = surface.apply_shadow_certificate(
                    shadow.position, shadow_direction, shadow.skip_self);
                const auto source_object =
                    select(surface_ray::invalid_primitive,
                           surface.traversal_source_object(), shadow.skip_self);
                const auto source_primitive =
                    select(surface_ray::invalid_primitive,
                           surface.source_primitive_index, shadow.skip_self);
                const auto shadow_differential =
                    integrators::transport::differentials::for_surface_shadow(
                        sample.ray_dD, surface.differential_radius,
                        transport.average_roughness_squared);
                task.ray_origin = shadow.position;
                task.ray_direction = shadow_direction;
                if (spectral) {
                    task.unshadowed_contribution =
                        initial_spec->chunk_at(0u).xyz();
                    task.nee_path_throughput =
                        preparation.spectral->nee_path_throughput.chunk_at(0u).xyz();
                    task.light_shader = light_shader_spec->chunk_at(0u).xyz();
                    preparation.spectral->unshadowed_contribution = *initial_spec;
                    preparation.spectral->light_shader = *light_shader_spec;
                } else {
                    task.unshadowed_contribution = initial_rgb;
                    task.nee_path_throughput = sample.throughput.vec3();
                    task.light_shader = transport.light_shader;
                }
                if (defer_volume_shadow) {
                    preparation.volume_shadow->source =
                        make_surface_volume_shadow_source(surface, shadow_direction);
                    preparation.volume_shadow->pre_scatter_path_flags = sample.path_flags;
                    preparation.volume_shadow->spectral_terminated_secondary =
                        transport.spectral_terminated_secondary;
                } else if (sample.volume.enabled()) {
                    // Before scattering or suspension the path still has its
                    // incoming stack. Constant lights already carry a weighted
                    // shadow contribution. For deferred emission, attenuate
                    // only the path factor, preserving local light roulette.
                    auto tr = surface_volume_transmittance(
                        surface, make_ray(shadow.position, shadow_direction,
                                          0.0f, shadow_maximum));
                    if (may_collapse && sample.is_xyz3()) {
                        $if(transport.spectral_terminated_secondary) {
                            const auto &spec = sample.spectrum();
                            tr = spec.constant(spec.to_eval_order(
                                tr, sample.effective_wavelengths()).hero());
                        };
                    }
                    if (spectral) {
                        auto &ext = *preparation.spectral;
                        ext.shadow_throughput = ext.unshadowed_contribution * tr;
                        ext.nee_path_throughput *= tr;
                        task.shadow_throughput =
                            ext.shadow_throughput.chunk_at(0u).xyz();
                        task.nee_path_throughput =
                            ext.nee_path_throughput.chunk_at(0u).xyz();
                    } else {
                        task.shadow_throughput =
                            task.unshadowed_contribution * tr.vec3();
                        task.nee_path_throughput *= tr.vec3();
                    }
                }
                prepare_surface_shadow_pass(task, sample, transport);
                if (may_collapse) {
                    task.path_flags |= shadow_flags &
                        path_flag::spectral_collapsed;
                }
                if (_evaluator.photon_scene) {
                    $if(!transport.photon_connection) {
                        task.path_flags &= ~path_flag::photon_visible_point;
                    };
                }
                task.ray_maximum = shadow_maximum;
                task.ray_dP = shadow_differential.position;
                task.ray_dD = shadow_differential.direction;
                task.ray_time = surface.point.time;
                task.light_terminate_sample = light_terminate_sample;
                task.shadow_mis_weight = transport.shadow_mis_weight;
                task.sample_index = sample.sample_index;
                task.rng_hash = sample.rng_hash;
                task.rng_offset = sample.path_rng_offset;
                task.source_object = source_object;
                task.source_primitive = source_primitive;
                task.light_object = transport.light_object;
                task.light_primitive = transport.light_primitive;
                task.constant_light_shader =
                    cast<std::uint32_t>(transport.constant_light_shader);
                task.shader_flags = transport.shader_flags;
                task.pixel = invocation.pixel;
                task.path_depth = sample.path_depth;
                task.path_visibility = sample.path_visibility;
                task.diffuse_depth = min(sample.diffuse_depth, 0xffffu).cast<std::uint16_t>();
                task.glossy_depth = min(sample.glossy_depth, 0xffffu).cast<std::uint16_t>();
                task.transparent_depth = sample.transparent_depth.cast<std::uint16_t>();
                task.transmission_depth = sample.transmission_depth;
                task.portal_depth = sample.portal_depth.cast<std::uint16_t>();
                task.volume_bounds_bounce = sample.volume_bounds_bounce;
                preparation.valid = true;
            };
        };
        return preparation;
    }

    bool defer_until_after_surface_scatter(
        PathCoroutineCutPolicy cut_policy) const noexcept override {
        return cut_policy == PathCoroutineCutPolicy::staged &&
               !_path_trace_enabled;
    }

    void emit(PathBounceContext &bounce,
              DirectLightTransportPreparation preparation,
              PathCoroutineCutPolicy cut_policy,
              bool shared_visibility) const noexcept override {
        auto &sample = bounce.sample;
        auto &invocation = sample.invocation;
        auto &task = preparation.task;

        // The traced NEE contribution is a total function of a surface
        // event.  Initialize it to the additive identity before any of the
        // early-exit predicates below; a shadow path that reaches a visible
        // terminal state overwrites this value with its final unshadowed
        // contribution times transmittance.  This makes light-sampling
        // failure, roulette rejection, opaque traversal, and transparent
        // shading that becomes opaque observationally equivalent to the
        // zero contribution they have in the film, without duplicating a
        // diagnostic write in every control-flow exit.
        _trace->record_contribution(bounce, make_float3(0.0f));

        $if(preparation.valid) {
            DirectLightSpectrumExtension *spectral_ptr =
                preparation.spectral.has_value() ? &*preparation.spectral
                                                 : nullptr;
            // Without a medium the running shadow weight starts at the
            // unshadowed contribution. Materialize the copy in the consumer
            // so a fork never has to carry two identical spectra.
            task.ray_minimum = 0.0f;
            if (!sample.volume.enabled() || preparation.volume_shadow.has_value()) {
                if (spectral_ptr) {
                    spectral_ptr->shadow_throughput = spectral_ptr->unshadowed_contribution;
                    task.shadow_throughput =
                        spectral_ptr->shadow_throughput.chunk_at(0u).xyz();
                } else {
                    task.shadow_throughput = task.unshadowed_contribution;
                }
            }
            // Only actual emitter evaluations enter the optional shader
            // stage. A texture wait retries the same uncommitted candidate.
            const bool terminal_query = _evaluator.intersect_shadow &&
                                        _evaluator.intersect_shadow->occlusion_only();
            const auto run_shade_light_nee =
                [&](Bool &active, bool is_coro) noexcept {
                  $if(task.constant_light_shader == 0u) {
                    if (is_coro && stage_emitter_evaluation(
                                       shared_visibility, terminal_query,
                                       static_cast<bool>(sample.vt_wait_resident))) {
                        $suspend(path_transition::shade_light_nee);
                    }
                    if (sample.vt_wait_resident) {
                      $loop {
                        UInt vt_miss = vt_invalid_page;
                        active = _evaluator.shade_light_nee(
                            task, invocation.parameters, &vt_miss,
                            spectral_ptr);
                        $if(vt_miss != vt_invalid_page) {
                          sample.vt_wait_resident(vt_miss);
                          $continue;
                        };
                        $break;
                      };
                    } else {
                      active = _evaluator.shade_light_nee(
                          task, invocation.parameters, nullptr, spectral_ptr);
                    }
                  }
                  $else {
                    if (spectral_ptr != nullptr) {
                      active = any_nonzero(spectral_ptr->unshadowed_contribution);
                    } else if (is_coro) {
                      active = any(task.unshadowed_contribution != 0.0f);
                    }
                  };
                };

            const bool deferred = defer_until_after_surface_scatter(cut_policy);
            if (deferred || spectral_ptr != nullptr || _evaluator.photon_scene) {
                const bool is_coro =
                    cut_policy == PathCoroutineCutPolicy::staged;
                Bool active = true;
                Bool visible = false;
                run_shade_light_nee(active, is_coro);
                if (_path_trace_enabled) {
                    _trace->record_transport(
                        bounce, {.light_shader = task.light_shader,
                                 .unshadowed = task.unshadowed_contribution});
                }
                const auto record_nee_ris_proposed = [&]() noexcept {
                    if (_evaluator.nee_ris_table.enabled()) {
                        $if(active & (invocation.parameters.nee_ris_probe_active != 0u)) {
                            const auto prop_rgb = _evaluator.contribution(
                                task, task.shadow_throughput,
                                invocation.parameters, spectral_ptr);
                            $if(any(prop_rgb != 0.0f)) {
                                _evaluator.nee_ris_table.record_shadow_proposed_pixel(
                                    task.pixel, task.path_depth, prop_rgb,
                                    invocation.parameters);
                            };
                        };
                    }
                };

                if (is_coro && preparation.volume_shadow.has_value()) {
                    // Strictly dominate deferred volume transmittance and the
                    // first shadow intersection with a single INTERSECT_SHADOW
                    // suspend so SHADE_SURFACE / SHADE_LIGHT_NEE stay pure compute.
                    $if(active) {
                        $suspend(path_transition::intersect_shadow);
                        auto tr = deferred_surface_volume_transmittance(
                            sample, task, spectral_ptr,
                            preparation.volume_shadow->source,
                            preparation.volume_shadow->pre_scatter_path_flags,
                            make_ray(task.ray_origin, task.ray_direction,
                                     task.ray_minimum, task.ray_maximum));
                        const bool may_collapse =
                            spectral_ptr != nullptr &&
                            invocation.config.scene->has_shadow_links &&
                            invocation.config.scene->has_dispersive_materials;
                        if (may_collapse && sample.is_xyz3()) {
                            $if(preparation.volume_shadow->spectral_terminated_secondary) {
                                const auto &spec = sample.spectrum();
                                const auto swl = spec.reconstruct_wavelengths_from_u(
                                    spectral_ptr->u_lambda,
                                    preparation.volume_shadow->pre_scatter_path_flags);
                                tr = spec.constant(spec.to_eval_order(tr, swl).hero());
                            };
                        }
                        if (spectral_ptr != nullptr) {
                            spectral_ptr->shadow_throughput *= tr;
                            task.shadow_throughput =
                                spectral_ptr->shadow_throughput.chunk_at(0u).xyz();
                            active = any_nonzero(spectral_ptr->shadow_throughput);
                        } else {
                            task.shadow_throughput *= tr.vec3();
                            active = any(task.shadow_throughput != 0.0f);
                        }
                        record_nee_ris_proposed();
                        $if(active) {
                            const auto follow_cuts = terminal_query
                                                         ? ShadowQueryCuts::none
                                                         : ShadowQueryCuts::followups;
                            _evaluator.trace_shadow_loop(
                                task, invocation.parameters, active, visible,
                                follow_cuts, sample.vt_wait_resident, spectral_ptr,
                                sample.ooc_wait_resident, sample.part_wait_resident);
                        };
                    };
                } else {
                    record_nee_ris_proposed();
                    if (is_coro) {
                        const auto cuts = terminal_query ? ShadowQueryCuts::none :
                                          shared_visibility ? ShadowQueryCuts::all :
                                                              ShadowQueryCuts::followups;
                        _evaluator.trace_shadow_loop(
                            task, invocation.parameters, active, visible, cuts,
                            sample.vt_wait_resident, spectral_ptr,
                            sample.ooc_wait_resident, sample.part_wait_resident);
                    } else {
                        $if(active) {
                            if (cut_policy == PathCoroutineCutPolicy::none &&
                                invocation.stage_profile != nullptr) {
                                invocation.stage_profile->enter(
                                    MegakernelStageProfileState::stage_shadow_trace);
                            }
                            // Keeping a traced contribution in order disables
                            // deferred shading, but a cold shadow proxy still
                            // needs the same residency wait as a deferred ray.
                            _evaluator.trace_shadow_loop(
                                task, invocation.parameters, active, visible,
                                ShadowQueryCuts::none, sample.vt_wait_resident, spectral_ptr,
                                sample.ooc_wait_resident, sample.part_wait_resident);
                        };
                    }
                }

                $if(visible) {
                    const auto unclamped_contribution =
                        task.shadow_throughput;
                    if (deferred) {
                        _trace->record_contribution(
                            bounce, unclamped_contribution);
                    }
                    const auto contribution = _evaluator.contribution(
                        task, unclamped_contribution, invocation.parameters,
                        spectral_ptr);
                    if (_evaluator.nee_ris_table.enabled()) {
                        $if(invocation.parameters.nee_ris_probe_active != 0u) {
                            _evaluator.nee_ris_table.record_shadow_survived_pixel(
                                task.pixel, task.path_depth, contribution,
                                invocation.parameters);
                        };
                    }
                    if (!deferred) {
                        _trace->record_contribution(bounce, contribution);
                    }
                    accumulate_direct_light_to_film(sample, task, contribution);
                };
            } else {
                Bool active = true;
                run_shade_light_nee(active, false);
                if (_path_trace_enabled) {
                    _trace->record_transport(
                        bounce, {.light_shader = task.light_shader,
                                 .unshadowed = task.unshadowed_contribution});
                }
                if (_evaluator.nee_ris_table.enabled()) {
                    $if(active & (invocation.parameters.nee_ris_probe_active != 0u)) {
                        const auto prop_rgb = _evaluator.contribution(
                            task, task.shadow_throughput,
                            invocation.parameters, spectral_ptr);
                        $if(any(prop_rgb != 0.0f)) {
                            _evaluator.nee_ris_table.record_shadow_proposed_pixel(
                                task.pixel, task.path_depth, prop_rgb,
                                invocation.parameters);
                        };
                    };
                }
                $if(active) {
                    if (cut_policy == PathCoroutineCutPolicy::none &&
                        invocation.stage_profile != nullptr) {
                        invocation.stage_profile->enter(
                            MegakernelStageProfileState::stage_shadow_trace);
                    }
                    Bool part_occluded = false;
                    if (_evaluator.ooc_part_cache) {
                        const auto part_shadow_ray = make_ray(
                            task.ray_origin, task.ray_direction,
                            task.ray_minimum, task.ray_maximum);
                        _evaluator.ooc_part_cache
                            ->emit_trace_shadow_any_blocking(
                                part_shadow_ray,
                                shadow_visibility,
                                task.source_object, task.source_primitive,
                                part_occluded, sample.part_wait_resident, task.light_object);
                    }
                    $if(!part_occluded) {
                    const auto shadow_result =
                        _evaluator.trace(task, invocation.parameters, &sample);
                    const auto transmittance = shadow_result->transmittance;
                    if (_evaluator.defer_mis) {
                        $if(shadow_result->shadow_only_skip != 0u) {
                            task.shadow_mis_weight = 1.f;
                        };
                    }
                    _trace->record_shadow(
                        bounce,
                        {.origin = task.ray_origin,
                         .direction = task.ray_direction,
                         .minimum = task.ray_minimum,
                         .maximum = task.ray_maximum,
                         .cast_shadow =
                             (task.shader_flags &
                              shaders::identity::cast_shadow) != 0u,
                         .source_object = task.source_object,
                         .source_primitive = task.source_primitive,
                         .skip_self =
                             task.source_object !=
                             surface_ray::invalid_primitive,
                         .light_object = task.light_object,
                         .light_primitive = task.light_primitive,
                         .first_hit = shadow_result->first_hit != 0u,
                         .first_object = shadow_result->first_object,
                         .first_primitive = shadow_result->first_primitive,
                         .first_kind = shadow_result->first_kind,
                         .first_distance = shadow_result->first_distance,
                         .first_barycentric =
                             shadow_result->first_barycentric,
                         .transmittance = transmittance});
                    $if(any(shadow_result->throughput != 0.0f)) {
                        const auto unclamped_contribution =
                            shadow_result->throughput;
                        _trace->record_contribution(
                            bounce, unclamped_contribution);
                        const auto contribution = _evaluator.contribution(
                            task, unclamped_contribution,
                            invocation.parameters);
                        if (_evaluator.nee_ris_table.enabled()) {
                            $if(invocation.parameters.nee_ris_probe_active != 0u) {
                                _evaluator.nee_ris_table.record_shadow_survived_pixel(
                                    task.pixel, task.path_depth, contribution,
                                    invocation.parameters);
                            };
                        }
                        accumulate_direct_light_to_film(sample, task, contribution);
                    };
                    };
                };
            }
        };
    }
};

}// namespace

DirectLightingStages make_direct_lighting_stages(
    DirectLightingStagePlan plan, const PathKernelConfig &config,
    const std::shared_ptr<const DirectLightTraceRecorder> &trace) {
  DirectLightingStages stages;
  stages.components.reserve(plan.size());
  if (plan.environment) {
    stages.components.emplace_back(make_environment_lighting_component(trace));
  }
  if (plan.emissive_mesh) {
    stages.components.emplace_back(make_emissive_mesh_lighting_component(trace));
  }
  if (plan.analytic) {
    stages.components.emplace_back(make_analytic_lighting_component(trace));
  }
  if (plan.transport_stage_count() != 0u) {
    stages.transport = make_direct_light_transport_stage(
        trace, make_direct_light_task_evaluator(config), config.path_trace_enabled);
  }
  return stages;
}

std::unique_ptr<DirectLightTransportStage> make_direct_light_transport_stage(
    std::shared_ptr<const DirectLightTraceRecorder> trace,
    DirectLightTaskEvaluator evaluator,
    bool path_trace_enabled) {
    return std::make_unique<CommonDirectLightTransportStage>(
        std::move(trace), std::move(evaluator), path_trace_enabled);
}

}// namespace psycles::render::detail
