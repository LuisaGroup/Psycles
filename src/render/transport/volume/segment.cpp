#include "../../film/light_pass.h"
#include "../../schedule/builder.h"
#include <psycles/platform/device_execution.h>
#include "../../passes/sppm/pass.h"
#include "heterogeneous_volume.h"
#include "direct_light.h"
#include "../../shaders/context/volume.h"

#include <psycles/render/shaders/nodes/noise.h>

#include <psycles/render/transport/path_state.h>
#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/render/spectra/spectral_tables.h>
#include <psycles/render/volumes/homogeneous_volume_segment.h>
#include <psycles/render/surfaces/surface_ray.h>
#include <psycles/sampling/tabulated_sobol.h>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string_view>
#include <utility>

namespace psycles::luisa_backend::detail {
namespace {

// A straight-line Principled Volume instruction allocates at most one HG
// closure. Reject other emitters (notably two-phase Mie), unknown opcodes
// and control flow, including any in currently unused volume routines.
[[nodiscard]] bool single_phase_per_entry(
    const compiler::cycles_svm::ShaderTableImage &table) noexcept {
    using namespace compiler::cycles_svm;
    constexpr auto jump_words = 1u + sizeof(SVMNodeShaderJump) / sizeof(std::uint32_t);
    if (!table.valid || !table.ir.valid || table.ir.shaders.size() != table.shader_count ||
        table.shader_count > table.words.size() / jump_words) {
        return false;
    }
    bool found = false;
    for (std::size_t i = 0; i < table.shader_count; ++i) {
        // The VM can execute the linked word image instead of the IR.
        const auto base = i * jump_words;
        if (table.words[base] != NODE_SHADER_JUMP) { return false; }
        std::size_t cursor = table.words[base + 2u];
        bool allocated = false;
        for (const auto &op : table.ir.shaders[i].routine_for(SHADER_TYPE_VOLUME)) {
            const auto &inst = op.instruction;
            if (op.is_conditional || !op.children.empty() || cursor >= table.words.size() ||
                table.words[cursor] != inst.opcode || inst.payload_offset != cursor + 1u ||
                inst.payload_word_count > table.words.size() - cursor - 1u) {
                return false;
            }
            cursor += 1u + static_cast<std::size_t>(inst.payload_word_count);
            switch (inst.opcode) {
                case NODE_PRINCIPLED_VOLUME:
                    if (allocated) { return false; }
                    allocated = true;
                    found = true;
                    break;
                case NODE_CLOSURE_SET_WEIGHT:
                case NODE_CLOSURE_WEIGHT:
                case NODE_VALUE_F:
                case NODE_VALUE_V:
                case NODE_GAMMA:
                case NODE_CONVERT: break;
                default: return false;
            }
        }
        if (cursor >= table.words.size() || table.words[cursor] != NODE_END) { return false; }
    }
    return found;
}

} // namespace

std::optional<VolumeScratchSizes> narrow_volume_scratch_sizes(
    const compiler::cycles_svm::ShaderTableImage &table,
    std::uint32_t max_closures, std::uint32_t stack_size,
    const char *mode) noexcept {
    if ((mode && std::string_view{mode} != "1") || max_closures == 0u ||
        stack_size <= 1u || stack_size > maximum_volume_stack_size ||
        !single_phase_per_entry(table)) {
        return std::nullopt;
    }
    // One sentinel slot is reserved. Evaluation resets the pool for every
    // candidate, merging only removes records, and phases copy from this pool.
    const auto closures = std::min(max_closures, stack_size - 1u);
    return VolumeScratchSizes{closures, std::min(maximum_volume_phase_closures, closures)};
}

namespace {

[[nodiscard]] VolumeScratchSizes volume_scratch_sizes(const PathKernelConfig &config) noexcept {
    if (!config.scene || !config.scene->cycles_svm) { return {}; }
    const auto &compiled = config.scene->cycles_svm->compilation;
    const auto sizes = narrow_volume_scratch_sizes(
        compiled.table, compiled.max_closures, config.volume_stack_size,
        std::getenv("PSYCLES_VOLUME_NARROW"));
    if (!sizes) { return {}; }
    LUISA_INFO("[Volume] narrow=1 proven=true stack_size={} global_closures={} closures={} phases={}",
               config.volume_stack_size, compiled.max_closures, sizes->closures, sizes->phases);
    return *sizes;
}

class PathVolumeSegmentStageImpl final
    : public PathVolumeSegmentStage {

  private:
    std::shared_ptr<LuisaSceneData> _scene;
    VolumeScratchSizes _scratch;
    std::unique_ptr<
        HomogeneousVolumeSegmentComponent>
        _homogeneous;
    std::unique_ptr<
        PathHeterogeneousVolumeComponent>
        _heterogeneous;
    std::unique_ptr<
        VolumeDirectLightingComponent>
        _direct_lighting;

    [[nodiscard]] static bool
    _has_majorant_resources(
        const std::shared_ptr<const VolumeMajorantRuntime> &majorants) noexcept {
        return majorants &&
            majorants->node_count >
                0u &&
            majorants->root_count >
                0u &&
            majorants->range_count >
                0u &&
            majorants->world_range <
                majorants->range_count;
    }

  public:
    explicit PathVolumeSegmentStageImpl(
        const PathKernelConfig &config)
        : _scene{config.scene},
          _scratch{volume_scratch_sizes(config)},
          _homogeneous{
              make_homogeneous_volume_segment_component(_scratch.phases)},
          _heterogeneous{
              _has_majorant_resources(config.volume_majorants)
                  ? make_path_heterogeneous_volume_component(
                        _scene, config.volume_majorants, _scratch.phases)
                  : nullptr},
          _direct_lighting{
              config.next_event_estimation
                  ? make_volume_direct_lighting_component(
                        config)
                  : nullptr} {}

    VolumeSegmentEvent emit(
        ClosestPathEvent &event)
        const noexcept override {
        auto &bounce = event.bounce;
        auto &sample = bounce.sample;
        auto &invocation = sample.invocation;
        const auto &parameters = invocation.parameters;
        const auto &sampler = invocation.config.sampler;
        LUISA_ASSERT(sampler != nullptr,
                     "PathVolumeSegmentStage requires a SamplerInstance.");
        auto &stack = *sample.volume.stack;
        auto &ray = sample.ray;
        auto &throughput = sample.throughput;
        auto &path_flags = sample.path_flags;
        auto &path_depth = sample.path_depth;
        auto &diffuse_depth =
            sample.diffuse_depth;
        auto &glossy_depth =
            sample.glossy_depth;
        auto &transparent_depth =
            sample.transparent_depth;
        auto &transmission_depth =
            sample.transmission_depth;
        auto &cycles_path_visibility =
            sample.cycles_path_visibility;
        auto &cycles_rng_offset =
            sample.cycles_rng_offset;
        auto &ray_events = sample.ray_events;
        auto &volume_bounce =
            sample.volume_bounce;
        auto &optical_depth =
            sample.optical_depth;
        auto &continuation_probability =
            sample.continuation_probability;
        auto &ray_source_object =
            sample.ray_source_object;
        auto &ray_source_primitive =
            sample.ray_source_primitive;
        auto &ray_dP = sample.ray_dP;
        auto &ray_dD = sample.ray_dD;
        auto &previous_bsdf_pdf =
            sample.previous_bsdf_pdf;
        auto &previous_mis_origin_normal =
            sample.previous_mis_origin_normal;
        auto &previous_light_tree_dt =
            sample.previous_light_tree_dt;
        auto &minimum_bsdf_pdf =
            sample.minimum_bsdf_pdf;
        auto &path_diffuse_weight =
            sample.path_diffuse_weight;
        auto &path_glossy_weight =
            sample.path_glossy_weight;

        // A closed object cannot contain the background. An explicit
        // interface may have selected an exterior medium extending to it.
        if (!_scene->volume_metadata.outgoing_medium) {
            $if(event.background) {
                stack.clean_for_background(
                    _scene->volume_metadata
                        .has_world_volume);
            };
        }
        const auto inside_volume =
            !stack.empty();
        // In a scattering-event budget, emission sampled at absorption
        // requires an available vertex. Still transport the terminal segment
        // to a visible surface or environment, including its transmittance.
        // The Cycles bounce convention collects emission on every segment.
        const auto collect_emission =
            invocation.config.medium_emission_requires_bounce
                ? inside_volume & (path_depth < parameters.max_bounces)
                : inside_volume;
        path_flags |=
            select(
                0u,
                cycles_path_state::
                    flag_volume_primary_transmit,
                inside_volume &
                    (path_depth == 0u));
        const auto segment_start =
            ray->t_min();
        const auto segment_length =
            max(
                event.distance -
                    segment_start,
                0.0f);
        const auto segment_position =
            ray->origin() +
            ray->direction() *
                segment_start;
        const auto transport_terminate =
            (path_flags &
             cycles_path_state::
                 flag_terminate) != 0u;
        VolumeDirectLightProposal
            direct_proposal{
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
        VolumeDirectLightSample
            direct_light{
            .direction = make_float3(0.0f),
            .position = make_float3(0.0f),
            .radiance = make_float3(0.0f),
            .pdf = 0.0f,
            .maximum_distance =
                ray_maximum,
            .light_object =
                surface_ray::invalid_primitive,
            .light_primitive =
                surface_ray::invalid_primitive,
            .light_instance =
                surface_ray::invalid_primitive,
            .light_accel_primitive =
                surface_ray::invalid_primitive,
            .emission_is_constant = false,
            .use_mis = false,
            .valid = false};
        if (sample.is_spectral()) {
            direct_light.spectral_radiance.emplace(make_float4(0.0f));
        }
        const auto outline_volume =
            _scene && static_cast<bool>(_scene->device) &&
            execution_policy(_scene->device).is_wide_cpu() &&
            _scene->tuning.simd_outline_volume && !sample.part_wait_resident &&
            !sample.ooc_wait_resident && !sample.vt_wait_resident;
        std::unique_ptr<
            VolumeDirectLightProvider>
            direct_provider;
        if (_direct_lighting) {
            $outline_when_with_name(outline_volume, "simd_volume_direct_propose") {
                const auto proposed =
                    _direct_lighting->propose(
                        event,
                        stack,
                        segment_position,
                        ray->direction(),
                        segment_length);
                direct_proposal.emitter_kind = proposed.emitter_kind;
                direct_proposal.emitter_index = proposed.emitter_index;
                direct_proposal.requested_method = proposed.requested_method;
                direct_proposal.light_position = proposed.light_position;
                direct_proposal.interval.minimum = proposed.interval.minimum;
                direct_proposal.interval.maximum = proposed.interval.maximum;
                direct_proposal.valid = proposed.valid;
            };
            direct_provider =
                _direct_lighting
                    ->make_light_provider(
                        event,
                        direct_proposal,
                        segment_position,
                        ray->direction(),
                        direct_light);
        }

        const cycles_svm::PathState volume_state{
            cycles_path_visibility, path_flags, path_depth, transparent_depth,
            diffuse_depth, glossy_depth, transmission_depth, sample.portal_depth};
        const PathCyclesSvmVolumeShader volume_shader{
            _scene, parameters, ray->origin(), ray->direction(), segment_start,
            0.5f, stack.entry(0u).object, volume_state,
            cycles_noise::hash_uint3(
                sample.rng_hash ^ 0x15b4f88du, cycles_rng_offset, sample.sample_index),
            false, false, sample.is_spectral() ? &sample.spectrum() : nullptr,
            sample.sampled_wavelengths(), _scratch.closures};
        const auto phase_random =
            sampler->sample_2d(
                sample.sample_index,
                sample.rng_hash,
                cycles_sampler::
                    path_state_dimension(
                        cycles_rng_offset,
                        sampling::
                            tabulated_sobol::
                                volume_phase_dimension));
        const auto channel_random =
            sampler->sample_1d(
                sample.sample_index,
                sample.rng_hash,
                cycles_sampler::
                    path_state_dimension(
                        cycles_rng_offset,
                        sampling::
                            tabulated_sobol::
                                volume_reservoir_dimension));
        const auto scatter_random =
            sampler->sample_1d(
                sample.sample_index,
                sample.rng_hash,
                cycles_sampler::
                    path_state_dimension(
                        cycles_rng_offset,
                        sampling::
                            tabulated_sobol::
                                volume_scatter_distance_dimension));
        const auto heterogeneous =
            _heterogeneous
                ? _heterogeneous->stack_is_heterogeneous(stack)
                : def(false);
        const bool spectral = sample.is_spectral();
        Float3 result_throughput =
            spectral ? make_float3(1.0f) : throughput.vec3();
        Float3 result_emission = make_float3(0.0f);
        Float4 result_throughput_4 =
            spectral ? sample.spectrum_to_eval(throughput).chunk_at(0u)
                     : make_float4(0.0f);
        Float4 result_emission_4 = make_float4(0.0f);
        Float result_distance = segment_length;
        Float result_optical_depth = 0.0f;
        VolumePhaseSetSample result_phase{
            .direction = ray->direction(),
            .pdf = 0.0f,
            .sampled_roughness = 1.0f,
            .selection_rescaled = phase_random.x,
            .closure_index = 0u,
            .closure_type = 0u,
            .valid = false};
        Bool result_scattered = false;
        Bool result_phase_failed = false;
        Float3 direct_transport_throughput = make_float3(1.0f);
        Float4 direct_transport_throughput_4 = make_float4(1.0f);
        Float direct_transport_distance = 0.0f;
        VolumePhaseSetEvaluation direct_phase{
            .value = 0.0f,
            .pdf = 0.0f,
            .sample_weight = 0.0f,
            .valid = false};
        Bool direct_scattered = false;

        if (spectral) {
            const auto sec_term =
                sample.spectrum().dimension() == 1u
                    ? Bool{true}
                    : (sample.is_xyz3()
                           ? Bool{false}
                           : sample.spectral_secondary_terminated());
            const auto emit_homogeneous_spec = [&]() noexcept {
                $outline_when_with_name(outline_volume, "simd_volume_homogeneous_spec") {
                    const auto result = _homogeneous->emit_spectral(
                        volume_shader,
                        stack,
                        segment_position,
                        -ray->direction(),
                        segment_length,
                        sample.spectrum_to_eval(throughput).chunk_at(0u),
                        scatter_random,
                        channel_random,
                        phase_random,
                        transport_terminate,
                        sec_term,
                        {.requested_method = direct_proposal.requested_method,
                         .light_position = direct_proposal.light_position,
                         .interval = direct_proposal.interval,
                         .enabled = inside_volume & direct_proposal.valid},
                        direct_provider.get());
                    if (_direct_lighting) {
                        direct_transport_throughput_4 = result.direct_transport.throughput;
                        direct_transport_distance = result.direct_transport.distance;
                        direct_phase.value = result.direct_phase.value;
                        direct_phase.pdf = result.direct_phase.pdf;
                        direct_phase.sample_weight = result.direct_phase.sample_weight;
                        direct_phase.valid = result.direct_phase.valid;
                        direct_scattered = result.direct_transport.scattered;
                    }
                    result_throughput_4 = result.transport.throughput;
                    result_emission_4 = result.transport.emission;
                    result_distance = result.transport.distance;
                    const auto st4 =
                        result.coefficients.spectral_sigma_t.has_value()
                            ? result.coefficients.spectral_sigma_t->chunk_at(0u)
                            : make_float4(result.coefficients.sigma_t, 0.0f);
                    result_optical_depth =
                        cycles_spectrum::max_active(st4, sec_term) * segment_length;
                    result_phase.direction = result.phase.direction;
                    result_phase.pdf = result.phase.pdf;
                    result_phase.sampled_roughness = result.phase.sampled_roughness;
                    result_phase.selection_rescaled = result.phase.selection_rescaled;
                    result_phase.closure_index = result.phase.closure_index;
                    result_phase.closure_type = result.phase.closure_type;
                    result_phase.valid = result.phase.valid;
                    result_scattered = result.scattered;
                    result_phase_failed = result.phase_failed;
                };
            };
            if (_heterogeneous) {
                $if(heterogeneous) {
                    $outline_when_with_name(outline_volume, "simd_volume_heterogeneous_spec") {
                        const auto result = _heterogeneous->emit_spectral(
                            {.stack = stack,
                             .shader = volume_shader,
                             .sampler = sampler.get(),
                             .sample_index = sample.sample_index,
                             .rng_hash = sample.rng_hash,
                             .path_rng_offset = cycles_rng_offset,
                             .ray_origin = ray->origin(),
                             .ray_direction = ray->direction(),
                             .ray_minimum = segment_start,
                             .ray_maximum = event.distance,
                             .throughput = sample.spectrum_to_eval(throughput).chunk_at(0u),
                             .reservoir_random = channel_random,
                             .phase_random = phase_random,
                             .direct =
                                 {.requested_method = direct_proposal.requested_method,
                                  .light_position = direct_proposal.light_position,
                                  .interval = direct_proposal.interval,
                                  .enabled = inside_volume & direct_proposal.valid},
                             .direct_light = direct_provider.get(),
                             .terminate = transport_terminate,
                             .secondary_terminated = sec_term,
                             .lane_count = sample.spectrum().dimension()});
                        if (_direct_lighting) {
                            direct_transport_throughput_4 =
                                result.direct_transport.throughput;
                            direct_transport_distance =
                                result.direct_transport.distance - segment_start;
                            direct_phase.value = result.direct_phase.value;
                            direct_phase.pdf = result.direct_phase.pdf;
                            direct_phase.sample_weight = result.direct_phase.sample_weight;
                            direct_phase.valid = result.direct_phase.valid;
                            direct_scattered = result.direct_transport.scattered;
                        }
                        result_throughput_4 = result.transport.throughput;
                        result_emission_4 = result.transport.emission;
                        result_distance = result.transport.distance - segment_start;
                        result_optical_depth = result.transport.optical_depth;
                        result_phase.direction = result.phase.direction;
                        result_phase.pdf = result.phase.pdf;
                        result_phase.sampled_roughness = result.phase.sampled_roughness;
                        result_phase.selection_rescaled = result.phase.selection_rescaled;
                        result_phase.closure_index = result.phase.closure_index;
                        result_phase.closure_type = result.phase.closure_type;
                        result_phase.valid = result.phase.valid;
                        result_scattered = result.scattered;
                        result_phase_failed = result.phase_failed;
                    };
                }
                $else {
                    emit_homogeneous_spec();
                };
            } else {
                emit_homogeneous_spec();
            }
            if (_direct_lighting) {
                $outline_when_with_name(outline_volume, "simd_volume_direct_accumulate_spec") {
                    _direct_lighting->accumulate(
                        event,
                        direct_light,
                        {.throughput = direct_transport_throughput_4.xyz(),
                         .distance = direct_transport_distance,
                         .phase = direct_phase,
                         .scattered = direct_scattered,
                         .spectral_throughput = direct_transport_throughput_4},
                        stack,
                        segment_position,
                        inside_volume);
                };
            }

            const Float4 spec_emission =
                select(make_float4(0.0f), result_emission_4, collect_emission);
            const Float3 raw_emission = sample.spectrum_to_rgb(
                sample.spectrum_canon_from_chunk0(spec_emission));
            const auto emission = invocation.clamp_emission_contribution(
                raw_emission, path_depth);
            sample.accumulate_radiance(emission);
            sample.accumulate_emission_or_background(
                emission, LightPassBuffer::emission);
            optical_depth +=
                select(0.0f, result_optical_depth,
                       inside_volume & (path_depth == 0u));
            throughput = sample.spectrum_canon_from_chunk0(select(
                sample.spectrum_to_eval(throughput).chunk_at(0u),
                result_throughput_4, inside_volume));
        } else {
            const Float3 volume_input_throughput = throughput.vec3();
            const auto emit_homogeneous =
                [&]() noexcept {
                    $outline_when_with_name(outline_volume, "simd_volume_homogeneous") {
                        const auto result =
                            _homogeneous->emit(
                                volume_shader,
                                stack,
                                segment_position,
                                -ray->direction(),
                                segment_length,
                                volume_input_throughput,
                                scatter_random,
                                channel_random,
                                phase_random,
                                transport_terminate,
                                {.scattered_radiance =
                                     invocation
                                         .volume_guiding_scattered_radiance,
                                 .transmitted_radiance =
                                     invocation
                                         .volume_guiding_transmitted_radiance,
                                 .majorant_optical_depth =
                                     invocation
                                         .volume_guiding_majorant_optical_depth(),
                                 .enabled =
                                     inside_volume &
                                     (path_depth == 0u)},
                                {.requested_method =
                                     direct_proposal
                                         .requested_method,
                                 .light_position =
                                     direct_proposal
                                         .light_position,
                                 .interval =
                                     direct_proposal
                                         .interval,
                                 .enabled =
                                     inside_volume &
                                     direct_proposal.valid},
                                direct_provider.get());
                        if (_direct_lighting) {
                            direct_transport_throughput =
                                result.direct_transport.throughput;
                            direct_transport_distance =
                                result.direct_transport.distance;
                            direct_phase.value = result.direct_phase.value;
                            direct_phase.pdf = result.direct_phase.pdf;
                            direct_phase.sample_weight =
                                result.direct_phase.sample_weight;
                            direct_phase.valid = result.direct_phase.valid;
                            direct_scattered =
                                result.direct_transport.scattered;
                        }
                        result_throughput =
                            result.transport
                                .throughput;
                        result_emission =
                            result.transport.emission;
                        result_distance =
                            result.transport.distance;
                        result_optical_depth =
                            max(
                                result.coefficients
                                    .sigma_t.x,
                                max(
                                    result.coefficients
                                        .sigma_t.y,
                                    result.coefficients
                                        .sigma_t.z)) *
                            segment_length;
                        result_phase.direction = result.phase.direction;
                        result_phase.pdf = result.phase.pdf;
                        result_phase.sampled_roughness =
                            result.phase.sampled_roughness;
                        result_phase.selection_rescaled =
                            result.phase.selection_rescaled;
                        result_phase.closure_index = result.phase.closure_index;
                        result_phase.closure_type = result.phase.closure_type;
                        result_phase.valid = result.phase.valid;
                        result_scattered =
                            result.scattered;
                        result_phase_failed =
                            result.phase_failed;
                    };
                };
            if (_heterogeneous) {
                $if(heterogeneous) {
                    $outline_when_with_name(outline_volume, "simd_volume_heterogeneous") {
                        const auto result =
                            _heterogeneous->emit(
                                {.stack = stack,
                                 .shader = volume_shader,
                                 .sampler = sampler.get(),
                                 .sample_index =
                                     sample.sample_index,
                                 .rng_hash =
                                     sample.rng_hash,
                                 .path_rng_offset =
                                     cycles_rng_offset,
                                 .ray_origin =
                                     ray->origin(),
                                 .ray_direction =
                                     ray->direction(),
                                 .ray_minimum =
                                     segment_start,
                                 .ray_maximum =
                                     event.distance,
                                 .throughput =
                                     volume_input_throughput,
                                 .reservoir_random =
                                     channel_random,
                                 .phase_random =
                                     phase_random,
                                 .guiding =
                                     {.scattered_radiance =
                                          invocation
                                              .volume_guiding_scattered_radiance,
                                      .transmitted_radiance =
                                          invocation
                                              .volume_guiding_transmitted_radiance,
                                      .majorant_optical_depth =
                                          invocation
                                              .volume_guiding_majorant_optical_depth(),
                                      .enabled =
                                          inside_volume &
                                          (path_depth ==
                                           0u)},
                                 .direct =
                                     {.requested_method =
                                          direct_proposal
                                              .requested_method,
                                      .light_position =
                                          direct_proposal
                                              .light_position,
                                      .interval =
                                          direct_proposal
                                              .interval,
                                      .enabled =
                                          inside_volume &
                                          direct_proposal
                                              .valid},
                                 .direct_light =
                                     direct_provider.get(),
                                 .terminate =
                                     transport_terminate});
                        if (_direct_lighting) {
                            direct_transport_throughput =
                                result.direct_transport.throughput;
                            direct_transport_distance =
                                result.direct_transport.distance - segment_start;
                            direct_phase.value = result.direct_phase.value;
                            direct_phase.pdf = result.direct_phase.pdf;
                            direct_phase.sample_weight =
                                result.direct_phase.sample_weight;
                            direct_phase.valid = result.direct_phase.valid;
                            direct_scattered =
                                result.direct_transport.scattered;
                        }
                        result_throughput =
                            result.transport
                                .throughput;
                        result_emission =
                            result.transport.emission;
                        result_distance =
                            result.transport.distance -
                            segment_start;
                        result_optical_depth =
                            result.transport
                                .optical_depth;
                        result_phase.direction = result.phase.direction;
                        result_phase.pdf = result.phase.pdf;
                        result_phase.sampled_roughness =
                            result.phase.sampled_roughness;
                        result_phase.selection_rescaled =
                            result.phase.selection_rescaled;
                        result_phase.closure_index = result.phase.closure_index;
                        result_phase.closure_type = result.phase.closure_type;
                        result_phase.valid = result.phase.valid;
                        result_scattered =
                            result.scattered;
                        result_phase_failed =
                            result.phase_failed;
                    };
                }
                $else {
                    emit_homogeneous();
                };
            } else {
                emit_homogeneous();
            }
            if (_direct_lighting) {
                $outline_when_with_name(outline_volume, "simd_volume_direct_accumulate") {
                    _direct_lighting->accumulate(
                        event,
                        direct_light,
                        {.throughput = direct_transport_throughput,
                         .distance = direct_transport_distance,
                         .phase = direct_phase,
                         .scattered = direct_scattered},
                        stack,
                        segment_position,
                        inside_volume);
                };
            }

            Float3 raw_emission =
                select(make_float3(0.0f), result_emission, collect_emission);
            const auto emission =
                invocation.clamp_emission_contribution(raw_emission, path_depth);
            sample.accumulate_radiance(
                emission);
            sample.accumulate_emission_or_background(emission, LightPassBuffer::emission);
            optical_depth +=
                select(
                    0.0f,
                    result_optical_depth,
                    inside_volume &
                        (path_depth == 0u));
            throughput = SampledSpectrum::from_vec3(
                select(throughput.vec3(), result_throughput, inside_volume));
        }

        const auto terminates_in_volume =
            inside_volume &
            cycles_path_state::volume_segment_terminates(
                path_flags,
                result_phase_failed);
        const auto scattered =
            inside_volume &
            result_scattered &
            !terminates_in_volume;
        $if(scattered) {
            const auto collision_position =
                segment_position +
                ray->direction() *
                    result_distance;
            $if(continuation_probability !=
                1.0f) {
                throughput /=
                    continuation_probability;
            };
            if (invocation.config.photon_map) {
                // A real volume event terminates any prior surface chain.
                path_flags &= ~(cycles_path_state::flag_caustic_receiver_parent |
                                cycles_path_state::flag_caustic_caster_chain |
                                cycles_path_state::flag_photon_visible_point);
                if (invocation.config.sppm.volume) {
                    // Use the actual sampled collision with the channel,
                    // survival and distance weights, before advancing the ray.
                    const auto eligible = (path_depth + 1u < parameters.max_bounces) &
                        ((transmission_depth < parameters.max_transmission_bounces) |
                         (glossy_depth < parameters.max_glossy_bounces)) &
                        (volume_bounce < parameters.max_volume_bounces);
                    $if(eligible) {
                        VolumePhaseSet phases{_scratch.phases};
                        (void)volume_shader.evaluate(stack, collision_position, &phases);
                        invocation.config.photon_map->gather_volume(sample, collision_position, phases);
                        path_flags |= cycles_path_state::flag_caustic_receiver_parent;
                    };
                }
            }
            ray = make_ray(
                collision_position,
                normalize(
                    result_phase.direction),
                0.0f,
                ray_maximum);
            ray_dP = 0.0f;
            ray_dD = max(
                ray_dD,
                result_phase
                    .sampled_roughness);
            if (invocation.config.scene->has_receiver_links) {
                sample.light_receiver_object = stack.entry(0u).object;
            }
            ray_source_object =
                surface_ray::invalid_primitive;
            ray_source_primitive =
                surface_ray::invalid_primitive;
            previous_bsdf_pdf =
                result_phase.pdf;
            previous_mis_origin_normal =
                collision_position -
                segment_position;
            previous_light_tree_dt = segment_length;
            if (invocation.config.has_filter_glossy ||
                invocation.config.path_trace_enabled) {
                minimum_bsdf_pdf =
                    min(
                        minimum_bsdf_pdf,
                        result_phase.pdf);
            }
            ray_events = 0u;
            path_diffuse_weight =
                select(
                    path_diffuse_weight,
                    make_float3(1.0f),
                    path_depth == 0u);
            path_glossy_weight =
                select(
                    path_glossy_weight,
                    make_float3(0.0f),
                    path_depth == 0u);

            const auto next =
                cycles_path_state::
                    next_volume(
                        {.flag =
                             path_flags,
                         .visibility =
                             cycles_path_visibility,
                         .bounce =
                             path_depth,
                         .diffuse_bounce =
                             diffuse_depth,
                         .glossy_bounce =
                             glossy_depth,
                         .transmission_bounce =
                             transmission_depth,
                         .transparent_bounce =
                             transparent_depth,
                         .rng_offset =
                             cycles_rng_offset},
                        volume_bounce,
                        parameters
                            .max_volume_bounces,
                        parameters
                            .max_bounces);
            path_flags =
                next.state.flag;
            cycles_path_visibility =
                next.state.visibility;
            path_depth =
                next.state.bounce;
            diffuse_depth =
                next.state.diffuse_bounce;
            glossy_depth =
                next.state.glossy_bounce;
            transmission_depth =
                next.state
                    .transmission_bounce;
            transparent_depth =
                next.state
                    .transparent_bounce;
            cycles_rng_offset =
                next.state.rng_offset;
            volume_bounce =
                next.volume_bounce;
        };
        return {
            .scattered =
                scattered,
            .terminated =
                terminates_in_volume};
    }
};

}// namespace

std::unique_ptr<PathVolumeSegmentStage>
make_path_volume_segment_stage(
    const PathKernelConfig &config) {
    return std::make_unique<
        PathVolumeSegmentStageImpl>(
        config);
}

}// namespace psycles::luisa_backend::detail
