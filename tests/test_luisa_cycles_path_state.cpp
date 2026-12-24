#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/transport/path_state.h>
#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/sampling/tabulated_sobol.h>

#include <array>
#include <cstdlib>
#include <iostream>
#include <string_view>

#include <luisa/luisa-compute.h>

namespace {

using namespace luisa::compute;
using namespace psycles::luisa_backend;

constexpr auto expected_diffuse_flag =
    cycles_path_state::flag_reflect |
    cycles_path_state::flag_diffuse_ancestor |
    cycles_path_state::flag_terminate_after_transparent |
    cycles_path_state::flag_surface_pass;

constexpr auto expected_singular_flag =
    cycles_path_state::flag_reflect |
    cycles_path_state::flag_singular |
    cycles_path_state::flag_mis_skip |
    cycles_path_state::flag_terminate_after_transparent |
    cycles_path_state::flag_surface_pass;

// These are an ABI shared with Cycles' PathRayFlag. In particular, the
// BSSRDF method and orientation must remain path-state bits rather than
// widening the INTERSECT_SUBSURFACE continuation payload.
static_assert(cycles_path_state::flag_subsurface_random_walk == (1u << 14u));
static_assert(cycles_path_state::flag_subsurface_disk == (1u << 15u));
static_assert(cycles_path_state::flag_subsurface_backfacing == (1u << 16u));
static_assert(
    cycles_path_state::flag_subsurface ==
    (cycles_path_state::flag_subsurface_random_walk |
     cycles_path_state::flag_subsurface_disk |
     cycles_path_state::flag_subsurface_backfacing));

} // namespace

int main(int argc, char **argv) {
    const auto backend =
        std::string_view{argc > 1 ? argv[1] : "fallback"};

    Kernel1D evaluate =
        [](BufferFloat4 output) noexcept {
            const auto initial =
                cycles_path_state::initial_state();
            const auto diffuse =
                cycles_path_state::next_surface(
                    initial,
                    cycles_closure::label_reflect |
                        cycles_closure::label_diffuse,
                    cycles_closure::runtime_bsdf |
                        cycles_closure::
                            runtime_bsdf_has_eval,
                    {
                        .maximum = 1u,
                        .maximum_diffuse = 4u,
                        .maximum_glossy = 4u,
                        .maximum_transmission = 4u,
                        .maximum_transparent = 8u});
            output.write(
                0u,
                make_float4(
                    cast<float>(diffuse.flag),
                    cast<float>(diffuse.visibility),
                    cast<float>(diffuse.bounce),
                    cast<float>(diffuse.rng_offset)));
            output.write(
                1u,
                make_float4(
                    cast<float>(
                        diffuse.diffuse_bounce),
                    cast<float>(
                        diffuse.glossy_bounce),
                    cast<float>(
                        diffuse.transmission_bounce),
                    cast<float>(
                        diffuse.transparent_bounce)));
            output.write(
                2u,
                make_float4(
                    cast<float>(
                        cycles_path_state::
                            to_contract_traversal_visibility(
                                diffuse.visibility)),
                    cast<float>(
                        cycles_path_state::
                            to_contract_traversal_visibility(
                                cycles_path_state::
                                    visibility_transmit |
                                cycles_path_state::
                                    visibility_diffuse |
                                cycles_path_state::
                                    visibility_glossy)),
                    cast<float>(
                        cycles_path_state::
                            to_contract_shader_visibility(
                                cycles_path_state::
                                    visibility_transmit |
                                cycles_path_state::
                                    visibility_diffuse |
                                cycles_path_state::
                                    visibility_glossy)),
                    0.0f));

            const auto transparent =
                cycles_path_state::next_surface(
                    initial,
                    cycles_closure::label_transparent,
                    cycles_closure::runtime_bsdf |
                        cycles_closure::
                            runtime_transparent,
                    {
                        .maximum = 8u,
                        .maximum_diffuse = 8u,
                        .maximum_glossy = 8u,
                        .maximum_transmission = 8u,
                        .maximum_transparent = 1u});
            output.write(
                3u,
                make_float4(
                    cast<float>(transparent.flag),
                    cast<float>(
                        transparent.visibility),
                    cast<float>(transparent.bounce),
                    cast<float>(
                        transparent.transparent_bounce)));
            output.write(
                4u,
                make_float4(
                    cast<float>(
                        transparent.rng_offset),
                    cast<float>(
                        cycles_path_state::
                            to_contract_traversal_visibility(
                                transparent.visibility)),
                    0.0f,
                    0.0f));

            const auto singular =
                cycles_path_state::next_surface(
                    initial,
                    cycles_closure::label_reflect |
                        cycles_closure::label_singular,
                    cycles_closure::runtime_bsdf,
                    {
                        .maximum = 8u,
                        .maximum_diffuse = 8u,
                        .maximum_glossy = 1u,
                        .maximum_transmission = 8u,
                        .maximum_transparent = 8u});
            output.write(
                5u,
                make_float4(
                    cast<float>(singular.flag),
                    cast<float>(singular.visibility),
                    cast<float>(
                        singular.glossy_bounce),
                    cast<float>(singular.rng_offset)));

            const auto transparent_twice =
                cycles_path_state::next_surface(
                    transparent,
                    cycles_closure::label_transparent,
                    cycles_closure::runtime_bsdf |
                        cycles_closure::
                            runtime_transparent,
                    {
                        .maximum = 8u,
                        .maximum_diffuse = 8u,
                        .maximum_glossy = 8u,
                        .maximum_transmission = 8u,
                        .maximum_transparent = 8u});
            output.write(
                6u,
                make_float4(
                    cast<float>(
                        transparent_twice.rng_offset),
                    cast<float>(
                        cycles_sampler::
                            path_state_dimension(
                                transparent_twice
                                    .rng_offset,
                                psycles::sampling::
                                    tabulated_sobol::
                                        light_dimension)),
                    cast<float>(
                        transparent_twice.bounce),
                    cast<float>(
                        transparent_twice
                            .transparent_bounce)));

            constexpr auto input_visibility =
                psycles::contract::visibility_bit(
                    psycles::contract::RayVisibility::camera) |
                psycles::contract::visibility_bit(
                    psycles::contract::
                        RayVisibility::transmission);
            constexpr auto input_events =
                psycles::contract::event_singular |
                psycles::contract::event_reflection;
            const auto surface_shader_state =
                cycles_path_state::surface_shader_state(
                    input_visibility,
                    input_events,
                    3u,
                    2u,
                    1u,
                    4u,
                    5u);
            const auto background_shader_state =
                cycles_path_state::
                    background_emission_shader_state(
                        input_visibility,
                        input_events,
                        3u,
                        2u,
                        1u,
                        4u,
                        5u);
            const auto light_shader_state =
                cycles_path_state::
                    light_emission_shader_state(
                        3u, 2u, 1u, 4u, 5u);
            const auto shadow_shader_state =
                cycles_path_state::shadow_shader_state(
                    3u, 2u, 1u, 4u, 5u);

            const auto write_shader_state =
                [&](std::uint32_t index,
                    const cycles_path_state::
                        ShaderEvaluationState
                            &state) noexcept {
                    output.write(
                        index,
                        make_float4(
                            cast<float>(
                                state.ray_visibility),
                            cast<float>(state.ray_events),
                            cast<float>(state.ray_depth),
                            cast<float>(
                                state.diffuse_depth)));
                    output.write(
                        index + 1u,
                        make_float4(
                            cast<float>(
                                state.glossy_depth),
                            cast<float>(
                                state.transparent_depth),
                            cast<float>(
                                state.transmission_depth),
                            0.0f));
                };
            write_shader_state(7u, surface_shader_state);
            write_shader_state(
                9u, background_shader_state);
            write_shader_state(11u, light_shader_state);
            write_shader_state(13u, shadow_shader_state);

            auto primary_volume = initial;
            primary_volume.flag |=
                cycles_path_state::
                    flag_volume_primary_transmit;
            const auto volume =
                cycles_path_state::next_volume(
                    primary_volume,
                    0u,
                    1u,
                    8u);
            output.write(
                15u,
                make_float4(
                    cast<float>(
                        volume.state.flag),
                    cast<float>(
                        volume.state.visibility),
                    cast<float>(
                        volume.state.bounce),
                    cast<float>(
                        volume.state.rng_offset)));
            output.write(
                16u,
                make_float4(
                    cast<float>(
                        volume.volume_bounce),
                    cast<float>(
                        volume.state.diffuse_bounce),
                    cast<float>(
                        volume.state.glossy_bounce),
                    cast<float>(
                        volume.state
                            .transmission_bounce)));
            output.write(
                17u,
                make_float4(
                    cycles_path_state::
                        continuation_probability(
                            initial.flag,
                            0u,
                            0u,
                            0u,
                            0u,
                            make_float3(0.0f)),
                    cycles_path_state::
                        continuation_probability(
                            initial.flag |
                                cycles_path_state::
                                    flag_transparent,
                            99u,
                            2u,
                            0u,
                            2u,
                            make_float3(0.0f)),
                    cycles_path_state::
                        continuation_probability(
                            initial.flag,
                            3u,
                            0u,
                            0u,
                            0u,
                            make_float3(
                                0.25f,
                                0.04f,
                                0.01f)),
                    cycles_path_state::
                        continuation_probability(
                            initial.flag,
                            3u,
                            0u,
                            0u,
                            0u,
                            make_float3(
                                -0.81f,
                                0.04f,
                                0.01f))));
            output.write(
                18u,
                make_float4(
                    cast<float>(initial.flag),
                    cast<float>(initial.visibility),
                    cast<float>(initial.bounce),
                    cast<float>(initial.rng_offset)));

            const auto diffuse_before_portal =
                cycles_path_state::next_surface(
                    initial,
                    cycles_closure::label_reflect |
                        cycles_closure::label_diffuse,
                    cycles_closure::runtime_bsdf,
                    {
                        .maximum = 8u,
                        .maximum_diffuse = 8u,
                        .maximum_glossy = 8u,
                        .maximum_transmission = 8u,
                        .maximum_transparent = 8u});
            const auto portal =
                cycles_path_state::next_surface(
                    diffuse_before_portal,
                    cycles_closure::label_ray_portal,
                    cycles_closure::runtime_ray_portal,
                    {
                        .maximum = 8u,
                        .maximum_diffuse = 8u,
                        .maximum_glossy = 8u,
                        .maximum_transmission = 8u,
                        .maximum_transparent = 8u});
            output.write(
                19u,
                make_float4(
                    cast<float>(portal.flag),
                    cast<float>(
                        (portal.flag &
                         cycles_path_state::flag_mis_skip) != 0u),
                    cast<float>(portal.bounce),
                    cast<float>(portal.transparent_bounce)));

            const auto write_continuation_decision =
                [&](std::uint32_t index,
                    Float probability,
                    Float terminate_sample,
                    Bool surface_may_emit,
                    Bool inside_volume) noexcept {
                    const auto decision =
                        cycles_path_state::decide_closest_continuation(
                            probability,
                            terminate_sample,
                            surface_may_emit,
                            inside_volume);
                    output.write(
                        index,
                        make_float4(
                            cast<float>(decision.failed),
                            cast<float>(decision.terminate_immediately),
                            cast<float>(decision.deferred_flags),
                            0.0f));
                };
            write_continuation_decision(
                20u, 1.0f, 1.0f, false, false);
            write_continuation_decision(
                21u, 0.25f, 0.1f, false, false);
            write_continuation_decision(
                22u, 0.25f, 0.25f, false, false);
            write_continuation_decision(
                23u, 0.25f, 0.5f, true, false);
            write_continuation_decision(
                24u, 0.25f, 0.5f, false, true);
            // Emission has priority over the volume fallback, matching the
            // if/else ordering in Cycles' integrator_intersect_terminate().
            write_continuation_decision(
                25u, 0.25f, 0.5f, true, true);
            // Both closed probability boundaries are part of the contract:
            // p=1 always survives, while p=0 fails even for the smallest
            // representable sampler result. Keep the volume route covered at
            // that lower boundary as well.
            write_continuation_decision(
                26u, 0.0f, 0.0f, false, false);
            write_continuation_decision(
                27u, 0.0f, 0.0f, false, true);
            output.write(
                28u,
                make_float4(
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        0u, 0u, 0u, 2u)),
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        1u, 0u, 0u, 2u)),
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        2u, 0u, 0u, 2u)),
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        4u, 2u, 0u, 2u))));
            output.write(
                29u,
                make_float4(
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        4u, 2u, 1u, 2u)),
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        99u, 0u, 0u, 0u)),
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        5u, 5u, 0u, 1u)),
                    cast<float>(cycles_path_state::ambient_occlusion_bounce(
                        5u, 4u, 0u, 1u))));
            const auto write_ambient_occlusion_decision =
                [&](std::uint32_t index,
                    Bool enabled,
                    Bool surface,
                    Bool surface_may_continue,
                    Bool inside_volume) noexcept {
                    const auto decision =
                        cycles_path_state::
                            decide_ambient_occlusion_continuation(
                                enabled,
                                surface,
                                surface_may_continue,
                                inside_volume);
                    output.write(
                        index,
                        make_float4(
                            cast<float>(decision.terminate_immediately),
                            cast<float>(decision.deferred_flags),
                            0.0f,
                            0.0f));
                };
            write_ambient_occlusion_decision(
                30u, false, true, false, false);
            write_ambient_occlusion_decision(
                31u, true, false, false, false);
            write_ambient_occlusion_decision(
                32u, true, true, false, false);
            write_ambient_occlusion_decision(
                33u, true, true, true, false);
            write_ambient_occlusion_decision(
                34u, true, true, false, true);
            write_ambient_occlusion_decision(
                35u, true, true, true, true);
            write_ambient_occlusion_decision(
                36u, true, false, false, true);
            output.write(
                37u,
                make_float4(
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        0u, false)),
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        cycles_path_state::flag_terminate_after_transparent,
                        false)),
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        cycles_path_state::flag_terminate_after_volume,
                        false)),
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        cycles_path_state::flag_terminate_in_next_volume,
                        false))));
            output.write(
                38u,
                make_float4(
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        0u, true)),
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        cycles_path_state::flag_terminate_after_volume,
                        true)),
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        cycles_path_state::flag_terminate_after_transparent,
                        true)),
                    cast<float>(cycles_path_state::volume_segment_terminates(
                        cycles_path_state::flag_terminate_on_next_surface,
                        false))));
            const auto from_contract =
                [](psycles::contract::RayVisibility visibility) noexcept {
                    return cycles_path_state::
                        from_contract_shader_visibility(
                            psycles::contract::visibility_bit(visibility));
                };
            output.write(
                39u,
                make_float4(
                    cast<float>(from_contract(
                        psycles::contract::RayVisibility::camera)),
                    cast<float>(from_contract(
                        psycles::contract::RayVisibility::transmission)),
                    cast<float>(from_contract(
                        psycles::contract::RayVisibility::diffuse)),
                    cast<float>(from_contract(
                        psycles::contract::RayVisibility::glossy))));
            const auto all_contract_visibility =
                static_cast<std::uint32_t>(
                    psycles::contract::all_ray_visibility);
            output.write(
                40u,
                make_float4(
                    cast<float>(from_contract(
                        psycles::contract::RayVisibility::volume_scatter)),
                    cast<float>(from_contract(
                        psycles::contract::RayVisibility::shadow)),
                    cast<float>(cycles_path_state::
                        from_contract_shader_visibility(
                            all_contract_visibility)),
                    cast<float>(cycles_path_state::
                        to_contract_shader_visibility(
                            cycles_path_state::visibility_shadow_opaque))));
            output.write(
                41u,
                make_float4(
                    cast<float>(cycles_path_state::
                        to_contract_shader_visibility(
                            cycles_path_state::visibility_shadow_transparent)),
                    cast<float>(cycles_path_state::
                        to_contract_shader_visibility(
                            cycles_path_state::visibility_shadow)),
                    cast<float>(cycles_path_state::
                        to_contract_shader_visibility(
                            cycles_path_state::
                                from_contract_shader_visibility(
                                    all_contract_visibility))),
                    cast<float>(cycles_path_state::
                        from_contract_shader_visibility(0u))));

            // Two glass shells, a diffuse and two glossy reflections. An
            // alpha cutout advances neither independent surface counter.
            const cycles_path_state::Limits split{
                .maximum = 64u, .maximum_diffuse = 8u, .maximum_glossy = 8u,
                .maximum_transmission = 5u, .maximum_transparent = 8u,
                .surface_reflection_limit = 3u};
            const auto advance = [&](const auto &state, unsigned label) {
                return cycles_path_state::next_surface(state, label, true, false, split);
            };
            const auto stopped = [](const auto &state) {
                return cast<float>((state.flag &
                    cycles_path_state::flag_terminate_after_transparent) != 0u);
            };
            const auto refract = cycles_closure::label_transmit | cycles_closure::label_glossy;
            const auto mirror = cycles_closure::label_reflect | cycles_closure::label_glossy;
            const auto glass = advance(advance(advance(advance(initial, refract), refract),
                                               refract), refract);
            const auto matte = advance(advance(glass, cycles_closure::label_transparent),
                cycles_closure::label_reflect | cycles_closure::label_diffuse);
            const auto mixed = advance(matte, mirror);
            output.write(42u, make_float4(stopped(glass), stopped(advance(glass, refract)),
                                          stopped(mixed), stopped(advance(mixed, mirror))));
            output.write(43u, make_float4(cast<float>(mixed.bounce),
                                          cast<float>(mixed.transmission_bounce),
                                          cast<float>(mixed.transparent_bounce),
                                          cast<float>(mixed.glossy_bounce)));
        };

    Context context{argv[0]};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    auto output =
        device.create_buffer<luisa::float4>(44u);
    auto kernel = device.compile(evaluate);
    std::array<luisa::float4, 44u> actual{};
    stream << kernel(output).dispatch(1u)
           << output.copy_to(luisa::span{actual})
           << synchronize();

    constexpr std::array expected{
        luisa::float4{
            static_cast<float>(expected_diffuse_flag),
            4.0f,
            1.0f,
            32.0f},
        luisa::float4{1.0f, 0.0f, 0.0f, 0.0f},
        // Cycles classifies diffuse/glossy transmission for shader/pass
        // state, but path_state_ray_visibility() exposes only TRANSMIT to
        // object traversal.
        luisa::float4{2.0f, 8.0f, 14.0f, 0.0f},
        luisa::float4{1668.0f, 1.0f, 0.0f, 1.0f},
        luisa::float4{32.0f, 1.0f, 0.0f, 0.0f},
        luisa::float4{
            static_cast<float>(expected_singular_flag),
            8.0f,
            1.0f,
            32.0f},
        // Two transparent transitions consume two complete 16-dimensional
        // bounce blocks without incrementing the ordinary bounce counter.
        // The next light sample is addressed directly from rng_offset.
        luisa::float4{48.0f, 49.0f, 0.0f, 2.0f},
        // Ordinary surface evaluation preserves the incoming state.
        luisa::float4{9.0f, 12.0f, 3.0f, 2.0f},
        luisa::float4{1.0f, 4.0f, 5.0f, 0.0f},
        // Background evaluation preserves visibility/flags and adds the
        // effective PATH_RAY_EMISSION depth.
        luisa::float4{9.0f, 12.0f, 4.0f, 2.0f},
        luisa::float4{1.0f, 4.0f, 5.0f, 0.0f},
        // Lamp and NEE emission suppress path visibility/flags.
        luisa::float4{0.0f, 0.0f, 4.0f, 2.0f},
        luisa::float4{1.0f, 4.0f, 5.0f, 0.0f},
        // Transparent-shadow evaluation exposes only shadow visibility and
        // the same effective one-bounce-deeper Ray Depth.
        luisa::float4{16.0f, 0.0f, 4.0f, 2.0f},
        luisa::float4{1.0f, 4.0f, 5.0f, 0.0f},
        // A volume collision is one ordinary bounce and consumes the next
        // complete Sobol block. It clears camera/background MIS state,
        // clears PRIMARY_TRANSMIT exactly at bounce one, establishes the
        // first volume pass, and reaches the synced limit.
        luisa::float4{
            static_cast<float>(
                cycles_path_state::
                    flag_mis_had_transmission |
                cycles_path_state::
                    flag_volume_pass |
                cycles_path_state::
                    flag_terminate_after_transparent),
            16.0f,
            1.0f,
            32.0f},
        luisa::float4{
            1.0f, 0.0f, 0.0f, 0.0f},
        // Minimum-bounce decisions are exact predicates; after them Cycles
        // uses sqrt(max(abs(throughput))) and clamps only the upper bound.
        luisa::float4{
            1.0f, 1.0f, 0.5f, 0.9f},
        // Camera initialization has MIS_SKIP and TRANSPARENT_BACKGROUND.
        // SINGLE_PASS_DONE belongs to film data-pass evaluation, not
        // transport initialization.
        luisa::float4{640.0f, 1.0f, 0.0f, 16.0f},
        // A ray portal is a transparent transition, but unlike ordinary
        // transparency it explicitly restores MIS_SKIP. This is the
        // canonical predicate used by forward-emitter competition.
        luisa::float4{
            static_cast<float>(
                cycles_path_state::flag_reflect |
                cycles_path_state::flag_transparent |
                cycles_path_state::flag_diffuse_ancestor |
                cycles_path_state::flag_mis_skip |
                cycles_path_state::flag_surface_pass),
            1.0f,
            1.0f,
            1.0f},
        // Continuation decisions partition failed roulette into exactly one
        // routing outcome. Probability one and a surviving random sample do
        // not terminate or set deferred flags.
        luisa::float4{0.0f, 0.0f, 0.0f, 0.0f},
        luisa::float4{0.0f, 0.0f, 0.0f, 0.0f},
        luisa::float4{1.0f, 1.0f, 0.0f, 0.0f},
        luisa::float4{
            1.0f,
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_on_next_surface),
            0.0f},
        luisa::float4{
            1.0f,
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_in_next_volume),
            0.0f},
        luisa::float4{
            1.0f,
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_on_next_surface),
            0.0f},
        luisa::float4{1.0f, 1.0f, 0.0f, 0.0f},
        luisa::float4{
            1.0f,
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_in_next_volume),
            0.0f},
        // Fast GI begins strictly after the configured diffuse-like bounce.
        // Transmission and one glossy ancestor are subtracted exactly as in
        // Cycles; a zero limit disables the approximation altogether.
        luisa::float4{0.0f, 0.0f, 1.0f, 1.0f},
        luisa::float4{0.0f, 0.0f, 0.0f, 1.0f},
        // Background misses bypass endpoint termination. At a surface,
        // emission/transparency has priority over the active-volume fallback.
        luisa::float4{0.0f, 0.0f, 0.0f, 0.0f},
        luisa::float4{0.0f, 0.0f, 0.0f, 0.0f},
        luisa::float4{1.0f, 0.0f, 0.0f, 0.0f},
        luisa::float4{
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_after_transparent),
            0.0f,
            0.0f},
        luisa::float4{
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_after_volume),
            0.0f,
            0.0f},
        luisa::float4{
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_after_transparent),
            0.0f,
            0.0f},
        luisa::float4{
            0.0f,
            static_cast<float>(
                cycles_path_state::flag_terminate_after_volume),
            0.0f,
            0.0f},
        luisa::float4{0.0f, 0.0f, 1.0f, 1.0f},
        luisa::float4{1.0f, 1.0f, 1.0f, 0.0f},
        // The contract and Cycles visibility domains deliberately order
        // diffuse/glossy/transmission differently. Entering SVM maps every
        // bit to Cycles' PathRayVisibility ABI.
        luisa::float4{1.0f, 2.0f, 4.0f, 8.0f},
        // Cycles has separate opaque/transparent shadow bits whereas the
        // renderer contract has one shadow bit; the bridge expands it to
        // both and otherwise preserves the complete seven-bit domain.
        luisa::float4{16.0f, 96.0f, 127.0f, 16.0f},
        // Either Cycles shadow bit folds back to contract shadow, and the
        // complete contract mask round-trips without losing a category.
        luisa::float4{16.0f, 16.0f, 63.0f, 0.0f},
        luisa::float4{0.0f, 1.0f, 0.0f, 1.0f},
        luisa::float4{6.0f, 4.0f, 1.0f, 1.0f}};
    for (std::size_t index = 0u;
         index < expected.size();
         ++index) {
        const auto mismatch =
            actual[index].x != expected[index].x ||
            actual[index].y != expected[index].y ||
            actual[index].z != expected[index].z ||
            actual[index].w != expected[index].w;
        if (mismatch) {
            std::cerr
                << "Cycles path-state oracle failed on "
                << backend << " at record " << index
                << ": got {" << actual[index].x
                << ", " << actual[index].y
                << ", " << actual[index].z
                << ", " << actual[index].w
                << "}\n";
            return EXIT_FAILURE;
        }
    }
    return EXIT_SUCCESS;
}
