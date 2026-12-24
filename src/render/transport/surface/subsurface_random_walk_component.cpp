#include "../../world/geometry/indexed_quad_subsurface.h"
#include "subsurface_random_walk_component.h"
#include "subsurface_intersection.h"

#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/transport/path_state.h>
#include <psycles/render/samplers/sample_mapping.h>
#include <psycles/render/samplers/sample_dimensions.h>
#include <psycles/render/spectra/spectral_tables.h>
#include <psycles/render/volumes/volume_phase.h>
#include <psycles/render/surfaces/surface_ray.h>

#include <psycles/sampling/tabulated_sobol.h>

namespace psycles::luisa_backend::detail {
namespace {

inline constexpr std::uint32_t maximum_bounces = 256u;
inline constexpr std::uint32_t similarity_level = 9u;
inline constexpr std::uint32_t random_walk_scramble = 0xdeadbeefu;
inline constexpr float throughput_epsilon = 1.0e-6f;
inline constexpr float minimum_alpha = 0.2f;

[[nodiscard]] Float3 square(Float3 value) noexcept {
    return value * value;
}

[[nodiscard]] Float3 safe_divide_color(
    Float3 numerator, Float3 denominator) noexcept {
    return make_float3(
        select(0.0f, numerator.x / denominator.x, denominator.x != 0.0f),
        select(0.0f, numerator.y / denominator.y, denominator.y != 0.0f),
        select(0.0f, numerator.z / denominator.z, denominator.z != 0.0f));
}

[[nodiscard]] Float component(Float3 value, UInt channel) noexcept {
    auto result = select(value.z, value.y, channel == 1u);
    return select(result, value.x, channel == 0u);
}

struct ScalarRemap {
    Float sigma_t;
    Float alpha;
};

struct LegacyRemapAnisotropyCoeffs {
    Float a;
    Float b;
    Float c;
    Float d;
    Float e;
    Float f;
    Float one_minus_g;
};

[[nodiscard]] LegacyRemapAnisotropyCoeffs
make_legacy_remap_coeffs(Float anisotropy) noexcept {
    const auto g2 = anisotropy * anisotropy;
    const auto g3 = g2 * anisotropy;
    const auto g4 = g3 * anisotropy;
    const auto g5 = g4 * anisotropy;
    const auto g6 = g5 * anisotropy;
    const auto g7 = g6 * anisotropy;
    const auto a = 1.8260523782f - 1.28451056436f * anisotropy -
                   1.79904629312f * g2 + 9.19393289202f * g3 -
                   22.8215585862f * g4 + 32.0234874259f * g5 -
                   23.6264803333f * g6 + 7.21067002658f * g7;
    const auto b = 4.98511194385f +
                   0.127355959438f *
                       exp(31.1491581433f * anisotropy -
                           201.847017512f * g2 + 841.576016723f * g3 -
                           2018.09288505f * g4 + 2731.71560286f * g5 -
                           1935.41424244f * g6 + 559.009054474f * g7);
    const auto c = 1.09686102424f - 0.394704063468f * anisotropy +
                   1.05258115941f * g2 - 8.83963712726f * g3 +
                   28.8643230661f * g4 - 46.8802913581f * g5 +
                   38.5402837518f * g6 - 12.7181042538f * g7;
    const auto d = 0.496310210422f + 0.360146581622f * anisotropy -
                   2.15139309747f * g2 + 17.8896899217f * g3 -
                   55.2984010333f * g4 + 82.065982243f * g5 -
                   58.5106008578f * g6 + 15.8478295021f * g7;
    const auto e = 4.23190299701f +
                   0.00310603949088f *
                       exp(76.7316253952f * anisotropy -
                           594.356773233f * g2 + 2448.8834203f * g3 -
                           5576.68528998f * g4 + 7116.60171912f * g5 -
                           4763.54467887f * g6 + 1303.5318055f * g7);
    const auto f = 2.40602999408f - 2.51814844609f * anisotropy +
                   9.18494908356f * g2 - 79.2191708682f * g3 +
                   259.082868209f * g4 - 403.613804597f * g5 +
                   302.85712436f * g6 - 87.4370473567f * g7;
    return {.a = a,
            .b = b,
            .c = c,
            .d = d,
            .e = e,
            .f = f,
            .one_minus_g = 1.0f - anisotropy};
}

[[nodiscard]] ScalarRemap legacy_remap(
    Float albedo, Float radius,
    const LegacyRemapAnisotropyCoeffs &coeffs) noexcept {
    const auto blend = sqrt(sqrt(max(albedo, 0.0f)));
    auto alpha = (1.0f - blend) * coeffs.a *
                     pow(atan(coeffs.b * albedo), coeffs.c) +
                 blend * coeffs.d *
                     pow(atan(coeffs.e * albedo), coeffs.f);
    alpha = clamp(alpha, 0.0f, 0.999999f);
    const auto sigma_t_prime = 1.0f / max(radius, 1.0e-16f);
    return {.sigma_t = sigma_t_prime / coeffs.one_minus_g,
            .alpha = alpha};
}

struct VectorRemap {
    Float3 sigma_t;
    Float3 alpha;
};

[[nodiscard]] VectorRemap van_de_hulst_remap(
    Float3 color, Float3 radius, Float anisotropy) noexcept {
    const auto s_squared = square(
        4.20863f * color -
        sqrt(9.59217f + 41.6808f * color + 17.7126f * square(color)) +
        4.09712f);
    const auto alpha = clamp(
        safe_divide_color(
            1.0f - s_squared,
            1.0f - anisotropy * s_squared),
        make_float3(0.0f),
        make_float3(0.999999f));
    return {
        .sigma_t = 1.0f / max(radius, make_float3(1.0e-16f)),
        .alpha = alpha};
}

[[nodiscard]] Float diffusion_length(Float alpha) noexcept {
    return rsqrt(
        1.0f -
        pow(alpha,
            2.44294f - 0.0215813f * alpha + 0.578637f / alpha));
}

[[nodiscard]] Float dwivedi_pdf(
    Float value, Float phase_log, Float cosine) noexcept {
    return 1.0f / ((value - cosine) * phase_log);
}

[[nodiscard]] Float sample_dwivedi(
    Float value, Float phase_log, Float random) noexcept {
    return value - (value + 1.0f) * exp(-random * phase_log);
}

[[nodiscard]] Float3 distance_pdf(
    Float3 sigma_t,
    Float distance,
    Bool hit,
    Float3 *transmittance = nullptr) noexcept {
    const auto value = exp(-sigma_t * distance);
    if (transmittance != nullptr) {
        *transmittance = value;
    }
    return select(sigma_t * value, value, hit);
}

struct ChannelSample {
    UInt channel;
    Float3 pdf;
};

[[nodiscard]] ChannelSample sample_channel(
    Float3 alpha, Float3 throughput, Float random) noexcept {
    const auto weights = abs(throughput * alpha);
    const auto sum = weights.x + weights.y + weights.z;
    const auto weighted = weights / max(sum, 1.0e-30f);
    const auto use_weighted = (1.0f - sum) < 1.0f;
    const auto pdf = select(make_float3(1.0f / 3.0f), weighted, use_weighted);
    const auto choose_x = random < pdf.x;
    const auto choose_y = !choose_x & (random < pdf.x + pdf.y);
    auto channel = select(2u, 1u, choose_y);
    channel = select(channel, 0u, choose_x);
    return {.channel = channel, .pdf = pdf};
}

[[nodiscard]] Float3 sample_phase_direction(
    Float3 axis, Float cosine, Float azimuth_random) noexcept {
    return cycles_volume_phase::sample_direction(
        axis, cosine, azimuth_random);
}

[[nodiscard]] Float4 square4(Float4 value) noexcept {
    return value * value;
}

[[nodiscard]] Float4 safe_divide4(
    Float4 numerator, Float4 denominator) noexcept {
    const auto nonzero = denominator != make_float4(0.0f);
    return select(
        make_float4(0.0f),
        numerator / select(make_float4(1.0f), denominator, nonzero),
        nonzero);
}

[[nodiscard]] Float component4(Float4 value, UInt channel) noexcept {
    return select(
        select(value.w, value.z, channel == 2u),
        select(value.y, value.x, channel == 0u),
        channel < 2u);
}

[[nodiscard]] Float4 distance_pdf_4(
    Float4 sigma_t,
    Float distance,
    Bool hit,
    Float4 *transmittance = nullptr) noexcept {
    const auto value =
        exp(-min(sigma_t * distance, make_float4(105.0f)));
    if (transmittance != nullptr) {
        *transmittance = value;
    }
    return select(sigma_t * value, value, hit);
}

struct ChannelSample4 {
    UInt channel;
    Float4 pdf;
};

[[nodiscard]] ChannelSample4 sample_channel_4(
    Float4 alpha,
    Float4 throughput,
    Float random,
    Bool secondary_terminated) noexcept {
    const auto raw_weights = abs(throughput * alpha);
    const auto weights = select(
        raw_weights,
        make_float4(raw_weights.x, 0.0f, 0.0f, 0.0f),
        secondary_terminated);
    const auto sum = weights.x + weights.y + weights.z + weights.w;
    const auto use_weighted = (1.0f - sum) < 1.0f;
    const auto fallback = select(
        make_float4(0.25f),
        make_float4(1.0f, 0.0f, 0.0f, 0.0f),
        secondary_terminated);
    const auto pdf = select(
        fallback, weights / max(sum, 1.0e-30f), use_weighted);
    const auto c0 = random < pdf.x;
    const auto c1 = !c0 & (random < pdf.x + pdf.y);
    const auto c2 = !c0 & !c1 & (random < pdf.x + pdf.y + pdf.z);
    const auto c3 = !c0 & !c1 & !c2 & (pdf.w > 0.0f);
    const auto fallback_nonzero = select(
        select(1u, 0u, pdf.x > 0.0f),
        2u,
        (pdf.x <= 0.0f) & (pdf.y <= 0.0f) & (pdf.z > 0.0f));
    auto channel = select(
        select(fallback_nonzero, 3u, c3),
        select(select(2u, 1u, c1), 0u, c0),
        c0 | c1 | c2);
    channel = select(channel, 0u, secondary_terminated);
    return {.channel = channel, .pdf = pdf};
}

struct RandomWalkStepResult {
    Var<luisa::compute::CommittedHit> candidate_hit;
    UInt primary_hit_instance;
    Float query_distance;
    Bool step_hit;
    Float distance;
};

template<typename ScenePtr, typename AccelT>
[[nodiscard]] RandomWalkStepResult trace_random_walk_step(
    const ScenePtr &scene,
    const AccelT &subsurface_accel,
    const PathSampleContext &path,
    bool can_use_local_subsurface_id,
    Expr<std::uint32_t> entry_primary_instance,
    Expr<std::uint32_t> entry_primitive,
    Expr<std::uint32_t> entry_local_instance,
    Expr<luisa::float3> start_position,
    Expr<luisa::float3> guide_normal,
    Expr<std::uint32_t> bounce,
    Expr<float> sampled_distance,
    Expr<float> minimum_sigma_t,
    Expr<luisa::float3> walk_position,
    Expr<luisa::float3> walk_direction,
    Bool &have_opposite_interface,
    Float &opposite_distance) noexcept {
    Float distance = sampled_distance;
    const auto trace_maximum = select(
        distance,
        max(distance, 10.0f / minimum_sigma_t),
        bounce == 0u);
    Var<luisa::compute::Ray> query_ray = make_ray(
        walk_position,
        walk_direction,
        0.0f,
        trace_maximum);
    const auto reject_entry_primitive = bounce == 0u;
    Var<luisa::compute::CommittedHit> candidate_hit;
    UInt primary_hit_instance = surface_ray::invalid_primitive;
    if (scene->indexed_quads) {
        indexed::trace_closest_subsurface(
            *scene, query_ray, entry_primary_instance, path.ray_source_object,
            candidate_hit, primary_hit_instance,
            [&](Expr<luisa::uint> primary, Expr<luisa::uint> tri) {
                return !(reject_entry_primitive &
                         (primary == entry_primary_instance) &
                         (tri == entry_primitive));
            });
    } else if (can_use_local_subsurface_id) {
        const UInt instance_mask = 1u << (entry_local_instance & 7u);
        if (scene->subsurface_instance_count <= 8u) {
            $if(reject_entry_primitive) {
                const auto handle_subsurface_hit =
                    [&](luisa::compute::SurfaceCandidate &candidate) noexcept {
                        const auto candidate_value = candidate.hit();
                        $if(candidate_value->prim != entry_primitive) {
                            candidate.commit();
                        };
                    };
                candidate_hit =
                    subsurface_accel
                        ->traverse(query_ray,
                                   {.visibility_mask = instance_mask})
                        .on_surface_candidate(handle_subsurface_hit)
                        .trace();
            }
            $else {
                const auto tri_hit = subsurface_accel->intersect(
                    query_ray, {.visibility_mask = instance_mask});
                candidate_hit.inst = tri_hit.inst;
                candidate_hit.prim = tri_hit.prim;
                candidate_hit.bary = tri_hit.bary;
                candidate_hit.hit_type = select(
                    static_cast<std::uint32_t>(
                        luisa::compute::HitType::Surface),
                    static_cast<std::uint32_t>(
                        luisa::compute::HitType::Miss),
                    tri_hit->miss());
                candidate_hit.committed_ray_t =
                    tri_hit.committed_ray_t;
            };
        } else {
            const auto handle_subsurface_hit =
                [&](luisa::compute::SurfaceCandidate &candidate) noexcept {
                    const auto candidate_value = candidate.hit();
                    $if((candidate_value->inst ==
                         entry_local_instance) &
                        ((!reject_entry_primitive) |
                         (candidate_value->prim != entry_primitive))) {
                        candidate.commit();
                    };
                };
            candidate_hit =
                subsurface_accel
                    ->traverse(query_ray,
                               {.visibility_mask = instance_mask})
                    .on_surface_candidate(handle_subsurface_hit)
                    .trace();
        }
        primary_hit_instance = entry_primary_instance;
    } else {
        candidate_hit =
            subsurface_accel
                ->traverse(
                    query_ray,
                    {.visibility_mask = ~0u})
                .on_surface_candidate(
                    [&](luisa::compute::SurfaceCandidate &candidate) noexcept {
                        const auto candidate_value = candidate.hit();
                        const auto primary_instance =
                            subsurface_primary_instance(
                                scene, candidate_value->inst);
                        const auto instance =
                            scene->instance_buffer->read(primary_instance);
                        const auto object = select(
                            primary_instance,
                            instance.cycles_object_index,
                            instance.cycles_object_index != ~0u);
                        const auto self = surface_ray::same_primitive(
                            primary_instance,
                            candidate_value->prim,
                            path.pending_subsurface_hit.instance,
                            path.pending_subsurface_hit.primitive);
                        $if((object == path.ray_source_object) &
                            !(reject_entry_primitive & self)) {
                            candidate.commit();
                        };
                    })
                .trace();
        $if(!candidate_hit->miss()) {
            primary_hit_instance = subsurface_primary_instance(
                scene, candidate_hit->inst);
        };
    }
    const auto query_hit = !candidate_hit->miss();
    const auto query_distance = select(
        trace_maximum,
        candidate_hit->committed_ray_t,
        query_hit);
    $if((bounce == 0u) & query_hit) {
        have_opposite_interface = true;
        opposite_distance = dot(
            walk_position + query_distance * walk_direction - start_position,
            -guide_normal);
    };
    const auto step_hit = query_hit &
                          select(true,
                              query_distance < distance,
                              bounce == 0u);
    distance = select(distance, query_distance, step_hit);
    return {
        .candidate_hit = std::move(candidate_hit),
        .primary_hit_instance = std::move(primary_hit_instance),
        .query_distance = std::move(query_distance),
        .step_hit = std::move(step_hit),
        .distance = std::move(distance)};
}

[[nodiscard]] Bool transport_spectral(
    PathSampleContext &path,
    const SubsurfaceTransportState &state) noexcept {
    const auto &invocation = path.invocation;
    const auto &scene = invocation.config.scene;
    const auto &parameters = invocation.parameters;
    auto &throughput = path.throughput;
    auto &outer_rng_offset = path.cycles_rng_offset;
    const auto &subsurface_accel = *scene->subsurface_accel;

    const bool may_have_legacy_or_skin =
        !scene->cycles_svm ||
        (scene->cycles_svm->compilation.surface_closure_usage
             .surface_closure_mask &
         (compiler::cycles_svm::ClosureUsage::bit(
              cycles_closure::type_bssrdf_random_walk_legacy) |
          compiler::cycles_svm::ClosureUsage::bit(
              cycles_closure::type_bssrdf_random_walk_skin))) != 0ull;
    Float anisotropy = state.encoded_anisotropy;
    UInt method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk);
    if (may_have_legacy_or_skin) {
        const auto legacy_encoded = state.encoded_anisotropy >= 1.0f;
        anisotropy = select(
            state.encoded_anisotropy,
            state.encoded_anisotropy - 2.0f,
            legacy_encoded);
        method = select(
            static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk),
            static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_legacy),
            legacy_encoded);
    }

    const auto &spec = path.spectrum();
    const auto swl = path.effective_wavelengths();
    const auto sec_term =
        spec.dimension() == 1u
            ? Bool{true}
            : (path.is_xyz3() ? Bool{false}
                              : path.spectral_secondary_terminated());
    const Float4 albedo4 =
        spec_clamp(spec.decode_reflectance_eval(state.albedo, swl), 0.0f, 1.0f)
            .chunk_at(0u);
    const Float4 radius4 =
        clamp_nonnegative(
            spec.decode_scale_invariant_eval(state.radius, swl))
            .chunk_at(0u);

    const auto s_squared = square4(
        4.20863f * albedo4 -
        sqrt(9.59217f + 41.6808f * albedo4 +
             17.7126f * square4(albedo4)) +
        4.09712f);
    Float4 alpha4 = clamp(
        safe_divide4(
            make_float4(1.0f) - s_squared,
            make_float4(1.0f) - anisotropy * s_squared),
        make_float4(0.0f),
        make_float4(0.999999f));
    Float4 sigma_t4 =
        make_float4(1.0f) / max(radius4, make_float4(1.0e-16f));
    if (may_have_legacy_or_skin) {
        const auto standard = method == static_cast<std::uint32_t>(
                                            SurfaceBssrdfMethod::random_walk);
        const auto van_de_hulst = standard | (anisotropy < 0.0f);
        $if(!van_de_hulst) {
            const auto legacy_coeffs =
                make_legacy_remap_coeffs(anisotropy);
            const auto lx =
                legacy_remap(albedo4.x, radius4.x, legacy_coeffs);
            const auto ly =
                legacy_remap(albedo4.y, radius4.y, legacy_coeffs);
            const auto lz =
                legacy_remap(albedo4.z, radius4.z, legacy_coeffs);
            const auto lw =
                legacy_remap(albedo4.w, radius4.w, legacy_coeffs);
            sigma_t4 = make_float4(lx.sigma_t, ly.sigma_t, lz.sigma_t, lw.sigma_t);
            alpha4 = make_float4(lx.alpha, ly.alpha, lz.alpha, lw.alpha);
        };
    }

    const auto eval_throughput =
        path.spectrum_to_eval(path.throughput).chunk_at(0u);
    Float4 walk_throughput = select(
        eval_throughput,
        make_float4(eval_throughput.x, 0.0f, 0.0f, 0.0f),
        sec_term);
    walk_throughput = safe_divide4(walk_throughput, albedo4);
    const auto low_alpha = alpha4 < make_float4(minimum_alpha);
    walk_throughput = select(
        walk_throughput,
        walk_throughput * alpha4 / minimum_alpha,
        low_alpha);
    alpha4 = select(alpha4, make_float4(minimum_alpha), low_alpha);
    Float4 sigma_t = sigma_t4;
    Float4 sigma_s = sigma_t4 * alpha4;
    const auto guide_normal = state.normal;
    const auto start_position = path.ray->origin();
    Float3 walk_position = start_position;
    Float3 walk_direction = path.ray->direction();
    Float step_anisotropy = anisotropy;
    Float guided_fraction =
        1.0f - max(0.5f, pow(abs(step_anisotropy), 0.125f));
    const auto guide_length = diffusion_length(
        cycles_spectrum::max_active(alpha4, sec_term));
    const auto phase_log = log(
        (guide_length + 1.0f) / (guide_length - 1.0f));

    UInt local_rng_offset = cycles_sampler::scramble_path_offset(
        outer_rng_offset, random_walk_scramble);
    Bool hit = false;
    Bool have_opposite_interface = false;
    Float opposite_distance = 0.0f;
    Float exit_distance = 0.0f;
    Var<luisa::compute::CommittedHit> exit_hit;
    exit_hit.inst = surface_ray::invalid_primitive;
    exit_hit.prim = surface_ray::invalid_primitive;
    exit_hit.bary = make_float2(0.0f);
    exit_hit.hit_type = static_cast<std::uint32_t>(
        luisa::compute::HitType::Miss);
    exit_hit.committed_ray_t = 0.0f;

    const bool can_use_local_subsurface_id =
        scene->primary_to_subsurface_local_buffer.has_value() &&
        scene->traversal_object_instance_buffer.has_value();
    const UInt entry_primary_instance = path.pending_subsurface_hit.instance;
    const UInt entry_primitive = path.pending_subsurface_hit.primitive;
    UInt entry_local_instance = surface_ray::invalid_primitive;
    Bool walk_active = guide_length != 1.0f;
    if (can_use_local_subsurface_id) {
        const auto table_size = static_cast<std::uint32_t>(
            scene->primary_to_subsurface_local_host.size());
        $if(entry_primary_instance < table_size) {
            entry_local_instance =
                (*scene->primary_to_subsurface_local_buffer)
                    ->read(entry_primary_instance);
        };
        walk_active &= (entry_local_instance != surface_ray::invalid_primitive);
    }

    // The entry ray probes the opposite interface and excludes the source
    // primitive. Emit it separately so the inner loop only needs the regular
    // scattering query, with the same sample dimensions and bounce limit.
    const auto walk = [&](bool entering) noexcept {
        $for(index, entering ? 1u : maximum_bounces - 1u) {
            const UInt bounce = entering ? UInt{0u} : UInt{index + 1u};
            local_rng_offset += cycles_path_state::bounce_dimension_count;
            // The similarity transition happens once. Carry only the current
            // coefficients across the ray query and the next bounce.
            $if(bounce == similarity_level + 1u) {
                const Float4 reduced_sigma_s = sigma_s * (1.0f - step_anisotropy);
                sigma_t = sigma_t - sigma_s + reduced_sigma_s;
                sigma_s = reduced_sigma_s;
                step_anisotropy = 0.0f;
                guided_fraction = 0.75f;
            };

            const auto channel_random = invocation.config.sampler->sample_1d(
                path.sample_index,
                path.rng_hash,
                cycles_sampler::path_state_dimension(
                    local_rng_offset,
                    sampling::tabulated_sobol::
                        subsurface_color_channel_dimension));
            const auto selected_channel = sample_channel_4(
                alpha4, walk_throughput, channel_random, sec_term);
            Float sample_sigma_t = component4(
                sigma_t, selected_channel.channel);
            const auto distance_random = invocation.config.sampler->sample_1d(
                path.sample_index,
                path.rng_hash,
                cycles_sampler::path_state_dimension(
                    local_rng_offset,
                    sampling::tabulated_sobol::
                        subsurface_scatter_distance_dimension));

            Float backward_fraction = 0.0f;
            Float forward_pdf_factor = 0.0f;
            Float forward_stretching = 1.0f;
            Float backward_pdf_factor = 0.0f;
            Float backward_stretching = 1.0f;
            $if(bounce > 0u) {
                const auto strategy_random = invocation.config.sampler->sample_1d(
                    path.sample_index,
                    path.rng_hash,
                    cycles_sampler::path_state_dimension(
                        local_rng_offset,
                        sampling::tabulated_sobol::
                            subsurface_guide_strategy_dimension));
                const auto guided = strategy_random < guided_fraction;
                Bool guide_backward = false;
                $if(have_opposite_interface) {
                    const auto progress = clamp(
                        dot(walk_position - start_position, -guide_normal),
                        0.0f,
                        opposite_distance);
                    backward_fraction =
                        1.0f /
                        (1.0f +
                         exp((opposite_distance - 2.0f * progress) /
                             guide_length));
                    const auto direction_random = invocation.config.sampler->sample_1d(
                        path.sample_index,
                        path.rng_hash,
                        cycles_sampler::path_state_dimension(
                            local_rng_offset,
                            sampling::tabulated_sobol::
                                subsurface_guide_direction_dimension));
                    guide_backward = direction_random < backward_fraction;
                };

                const auto scatter_random = invocation.config.sampler->sample_2d(
                    path.sample_index,
                    path.rng_hash,
                    cycles_sampler::path_state_dimension(
                        local_rng_offset,
                        sampling::tabulated_sobol::subsurface_bsdf_dimension));
                const auto hg_cosine =
                    cycles_volume_phase::sample_henyey_greenstein_cosine(
                        step_anisotropy, scatter_random.x);
                const auto hg_direction = sample_phase_direction(
                    walk_direction, hg_cosine, scatter_random.y);
                auto guided_cosine = sample_dwivedi(
                    guide_length, phase_log, scatter_random.x);
                guided_cosine = select(
                    guided_cosine, -guided_cosine, guide_backward);
                const auto guided_direction = sample_phase_direction(
                    guide_normal, guided_cosine, scatter_random.y);
                const auto next_direction = select(
                    hg_direction, guided_direction, guided);
                const auto cosine = select(
                    dot(next_direction, guide_normal),
                    guided_cosine,
                    guided);
                const auto hg_pdf = cycles_volume_phase::henyey_greenstein_pdf(
                    dot(walk_direction, next_direction), step_anisotropy);
                walk_direction = next_direction;

                forward_pdf_factor =
                    cycles_sample_mapping::inverse_two_pi *
                    dwivedi_pdf(guide_length, phase_log, cosine) / hg_pdf;
                backward_pdf_factor =
                    cycles_sample_mapping::inverse_two_pi *
                    dwivedi_pdf(guide_length, phase_log, -cosine) / hg_pdf;
                forward_stretching = 1.0f - cosine / guide_length;
                backward_stretching = 1.0f + cosine / guide_length;
                const auto guided_sigma_t = sample_sigma_t * select(
                    forward_stretching,
                    backward_stretching,
                    guide_backward);
                sample_sigma_t = select(
                    sample_sigma_t,
                    guided_sigma_t,
                    guided);
            };

            const Float sampled_distance =
                -log(1.0f - distance_random) / max(sample_sigma_t, 1.0e-30f);
            const Float minimum_sigma_t = max(
                cycles_spectrum::min_active(sigma_t, sec_term), 1.0e-16f);
            const auto step = trace_random_walk_step(
                scene,
                subsurface_accel,
                path,
                can_use_local_subsurface_id,
                entry_primary_instance,
                entry_primitive,
                entry_local_instance,
                start_position,
                guide_normal,
                bounce,
                sampled_distance,
                minimum_sigma_t,
                walk_position,
                walk_direction,
                have_opposite_interface,
                opposite_distance);
            const Float distance = step.distance;
            walk_position += distance * walk_direction;

            Float4 transmittance;
            auto pdf = distance_pdf_4(
                sigma_t, distance, step.step_hit, &transmittance);
            $if(bounce > 0u) {
                auto guided_pdf = distance_pdf_4(
                    forward_stretching * sigma_t,
                    distance,
                    step.step_hit);
                $if(have_opposite_interface) {
                    const auto backward_pdf = distance_pdf_4(
                        backward_stretching * sigma_t,
                        distance,
                        step.step_hit);
                    guided_pdf = lerp(
                        guided_pdf * forward_pdf_factor,
                        backward_pdf * backward_pdf_factor,
                        backward_fraction);
                }
                $else {
                    guided_pdf *= forward_pdf_factor;
                };
                pdf = lerp(pdf, guided_pdf, guided_fraction);
            };
            const auto numerator = select(
                sigma_s * transmittance,
                transmittance,
                step.step_hit);
            const auto denom = dot(selected_channel.pdf, pdf);
            walk_throughput = select(
                make_float4(0.0f),
                walk_throughput * numerator / max(denom, 1.0e-30f),
                denom > 0.0f);

            $if(step.step_hit) {
                hit = true;
                exit_distance = step.query_distance;
                exit_hit.inst = step.primary_hit_instance;
                exit_hit.prim = step.candidate_hit->prim;
                exit_hit.bary = step.candidate_hit->bary;
                exit_hit.hit_type = step.candidate_hit->hit_type;
                exit_hit.committed_ray_t =
                    step.candidate_hit->committed_ray_t;
                if (entering) { walk_active = false; }
                $break;
            };
            $if(cycles_spectrum::max_abs_active(walk_throughput, sec_term) <
                throughput_epsilon) {
                if (entering) { walk_active = false; }
                $break;
            };
        };
    };
    $if(walk_active) { walk(true); };
    $if(walk_active) { walk(false); };

    $if(hit) {
        throughput = path.spectrum_canon_from_chunk0(walk_throughput);
        path.pending_subsurface_hit.store_surface(exit_hit);
        path.pending_subsurface_exit = true;
        path.ray = make_ray(
            walk_position + walk_direction * (2.0f * exit_distance),
            -walk_direction,
            0.0f,
            exit_distance);
        path.ray_dD = 0.0f;
        outer_rng_offset += cycles_path_state::bounce_dimension_count;
    };
    return hit;
}

}// namespace

SubsurfaceRandomWalkCoefficients
SubsurfaceRandomWalkComponent::coefficients(
    UInt method,
    Float3 albedo,
    Float3 radius,
    Float anisotropy,
    Float3 throughput,
    bool may_have_legacy_or_skin) const noexcept {
    const auto modern = van_de_hulst_remap(
        albedo, radius, anisotropy);
    Float3 sigma_t = modern.sigma_t;
    Float3 alpha = modern.alpha;
    if (may_have_legacy_or_skin) {
        const auto standard = method == static_cast<std::uint32_t>(
                                          SurfaceBssrdfMethod::random_walk);
        const auto van_de_hulst = standard | (anisotropy < 0.0f);
        $if(!van_de_hulst) {
            const auto legacy_coeffs =
                make_legacy_remap_coeffs(anisotropy);
            const auto legacy_x =
                legacy_remap(albedo.x, radius.x, legacy_coeffs);
            const auto legacy_y =
                legacy_remap(albedo.y, radius.y, legacy_coeffs);
            const auto legacy_z =
                legacy_remap(albedo.z, radius.z, legacy_coeffs);
            sigma_t = make_float3(
                legacy_x.sigma_t, legacy_y.sigma_t, legacy_z.sigma_t);
            alpha = make_float3(
                legacy_x.alpha, legacy_y.alpha, legacy_z.alpha);
        };
    } else {
        static_cast<void>(method);
    }
    throughput = safe_divide_color(throughput, albedo);

    const auto low_x = alpha.x < minimum_alpha;
    const auto low_y = alpha.y < minimum_alpha;
    const auto low_z = alpha.z < minimum_alpha;
    throughput = make_float3(
        select(throughput.x,
            throughput.x * alpha.x / minimum_alpha,
            low_x),
        select(throughput.y,
            throughput.y * alpha.y / minimum_alpha,
            low_y),
        select(throughput.z,
            throughput.z * alpha.z / minimum_alpha,
            low_z));
    alpha = make_float3(
        select(alpha.x, minimum_alpha, low_x),
        select(alpha.y, minimum_alpha, low_y),
        select(alpha.z, minimum_alpha, low_z));
    const auto sigma_s = sigma_t * alpha;
    const auto length = diffusion_length(max(alpha.x, max(alpha.y, alpha.z)));
    return {
        .sigma_t = sigma_t,
        .alpha = alpha,
        .sigma_s = sigma_s,
        .throughput = throughput,
        .valid = length != 1.0f};
}

SubsurfaceRandomWalkEntry
SubsurfaceRandomWalkComponent::sample_entry(
    const SurfacePoint &point,
    const SurfaceSample &closure,
    Float2 random,
    bool may_have_skin) const noexcept {
    const auto cosine = dot(closure.bssrdf_normal, point.incoming);
    if (!may_have_skin) {
        const auto half = cycles_sample_mapping::sample_ggx_visible_normal(
            closure.bssrdf_normal,
            point.incoming,
            closure.bssrdf_roughness,
            random);
        const auto cosine_half_incoming = dot(half, point.incoming);
        const auto inverse_ior = 1.0f / closure.bssrdf_ior;
        const auto argument = 1.0f -
                              inverse_ior * inverse_ior *
                                  (1.0f - cosine_half_incoming *
                                              cosine_half_incoming);
        const auto transmitted_cosine = max(sqrt(max(argument, 0.0f)), 1.0e-7f);
        const auto coefficient = inverse_ior * cosine_half_incoming -
                                 transmitted_cosine;
        const auto refractive_direction =
            -inverse_ior * point.incoming + coefficient * half;
        const auto valid = (cosine > 0.0f) &
                           (dot(point.geometric_normal, refractive_direction) <
                            0.0f);
        return {.direction = refractive_direction, .valid = valid};
    }

    const auto skin = closure.bssrdf_method ==
                      static_cast<std::uint32_t>(
                          SurfaceBssrdfMethod::random_walk_skin);
    const auto diffuse_entry = skin & (random.x < 0.5f);
    const auto diffuse_random = make_float2(random.x * 2.0f, random.y);
    const auto refractive_random = make_float2(
        select(random.x,
            2.0f * (random.x - 0.5f),
            skin),
        random.y);
    const auto diffuse_direction =
        cycles_sample_mapping::sample_cosine_hemisphere(
            -closure.bssrdf_normal, diffuse_random)
            .direction;

    const auto half = cycles_sample_mapping::sample_ggx_visible_normal(
        closure.bssrdf_normal,
        point.incoming,
        closure.bssrdf_roughness,
        refractive_random);
    const auto cosine_half_incoming = dot(half, point.incoming);
    const auto inverse_ior = 1.0f / closure.bssrdf_ior;
    const auto argument = 1.0f -
                          inverse_ior * inverse_ior *
                              (1.0f - cosine_half_incoming *
                                          cosine_half_incoming);
    const auto transmitted_cosine = max(sqrt(max(argument, 0.0f)), 1.0e-7f);
    const auto coefficient = inverse_ior * cosine_half_incoming -
                             transmitted_cosine;
    const auto refractive_direction =
        -inverse_ior * point.incoming + coefficient * half;
    const auto direction = select(
        refractive_direction, diffuse_direction, diffuse_entry);
    const auto refractive_valid = cosine > 0.0f;
    const auto valid = (diffuse_entry | refractive_valid) &
                       (dot(point.geometric_normal, direction) < 0.0f);
    return {.direction = direction, .valid = valid};
}

Bool SubsurfaceRandomWalkComponent::transport(
    PathSampleContext &path,
    const SubsurfaceTransportState &state) const noexcept {
    const auto &invocation = path.invocation;
    const auto &scene = invocation.config.scene;
    const auto &parameters = invocation.parameters;
    auto &throughput = path.throughput;
    auto &outer_rng_offset = path.cycles_rng_offset;

    if (!scene->subsurface_accel) {
        return false;
    }
    if (path.is_spectral()) {
        return transport_spectral(path, state);
    }
    const auto &subsurface_accel = *scene->subsurface_accel;

    const bool may_have_legacy_or_skin =
        !scene->cycles_svm ||
        (scene->cycles_svm->compilation.surface_closure_usage
             .surface_closure_mask &
         (compiler::cycles_svm::ClosureUsage::bit(
              cycles_closure::type_bssrdf_random_walk_legacy) |
          compiler::cycles_svm::ClosureUsage::bit(
              cycles_closure::type_bssrdf_random_walk_skin))) != 0ull;
    Float anisotropy = state.encoded_anisotropy;
    UInt method = static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk);
    if (may_have_legacy_or_skin) {
        const auto legacy_encoded = state.encoded_anisotropy >= 1.0f;
        anisotropy = select(
            state.encoded_anisotropy,
            state.encoded_anisotropy - 2.0f,
            legacy_encoded);
        method = select(
            static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk),
            static_cast<std::uint32_t>(SurfaceBssrdfMethod::random_walk_legacy),
            legacy_encoded);
    }
    const auto input_throughput =
        path.is_spectral() ? make_float3(1.0f) : throughput.vec3();
    const auto mapped = coefficients(
        method,
        state.albedo,
        state.radius,
        anisotropy,
        input_throughput,
        may_have_legacy_or_skin);

    const auto guide_normal = state.normal;
    const auto start_position = path.ray->origin();
    Float3 walk_position = start_position;
    Float3 walk_direction = path.ray->direction();
    Float3 walk_throughput = mapped.throughput;
    Float3 sigma_t = mapped.sigma_t;
    Float3 sigma_s = mapped.sigma_s;
    Float guided_fraction =
        1.0f - max(0.5f, pow(abs(anisotropy), 0.125f));
    const auto guide_length = diffusion_length(
        max(mapped.alpha.x, max(mapped.alpha.y, mapped.alpha.z)));
    const auto phase_log = log(
        (guide_length + 1.0f) / (guide_length - 1.0f));

    UInt local_rng_offset = cycles_sampler::scramble_path_offset(
        outer_rng_offset, random_walk_scramble);
    Bool hit = false;
    Bool have_opposite_interface = false;
    Float opposite_distance = 0.0f;
    Float exit_distance = 0.0f;
    Var<luisa::compute::CommittedHit> exit_hit;
    exit_hit.inst = surface_ray::invalid_primitive;
    exit_hit.prim = surface_ray::invalid_primitive;
    exit_hit.bary = make_float2(0.0f);
    exit_hit.hit_type = static_cast<std::uint32_t>(
        luisa::compute::HitType::Miss);
    exit_hit.committed_ray_t = 0.0f;

    const bool can_use_local_subsurface_id =
        scene->primary_to_subsurface_local_buffer.has_value() &&
        scene->traversal_object_instance_buffer.has_value();
    const UInt entry_primary_instance = path.pending_subsurface_hit.instance;
    const UInt entry_primitive = path.pending_subsurface_hit.primitive;
    UInt entry_local_instance = surface_ray::invalid_primitive;
    Bool walk_active = mapped.valid;
    if (can_use_local_subsurface_id) {
        const auto table_size = static_cast<std::uint32_t>(
            scene->primary_to_subsurface_local_host.size());
        $if(entry_primary_instance < table_size) {
            entry_local_instance =
                (*scene->primary_to_subsurface_local_buffer)
                    ->read(entry_primary_instance);
        };
        walk_active &= (entry_local_instance != surface_ray::invalid_primitive);
    }

    // The entry ray probes the opposite interface and excludes the source
    // primitive. Emit it separately so the inner loop only needs the regular
    // scattering query, with the same sample dimensions and bounce limit.
    const auto walk = [&](bool entering) noexcept {
        $for(index, entering ? 1u : maximum_bounces - 1u) {
            const UInt bounce = entering ? UInt{0u} : UInt{index + 1u};
            local_rng_offset += cycles_path_state::bounce_dimension_count;
            // The similarity transition happens once. Carry only the current
            // coefficients across the ray query and the next bounce.
            $if(bounce == similarity_level + 1u) {
                const Float3 reduced_sigma_s = sigma_s * (1.0f - anisotropy);
                sigma_t = sigma_t - sigma_s + reduced_sigma_s;
                sigma_s = reduced_sigma_s;
                anisotropy = 0.0f;
                guided_fraction = 0.75f;
            };

            const auto channel_random = invocation.config.sampler->sample_1d(
                path.sample_index,
                path.rng_hash,
                cycles_sampler::path_state_dimension(
                    local_rng_offset,
                    sampling::tabulated_sobol::
                        subsurface_color_channel_dimension));
            const auto selected_channel = sample_channel(
                mapped.alpha, walk_throughput, channel_random);
            Float sample_sigma_t = component(
                sigma_t, selected_channel.channel);
            const auto distance_random = invocation.config.sampler->sample_1d(
                path.sample_index,
                path.rng_hash,
                cycles_sampler::path_state_dimension(
                    local_rng_offset,
                    sampling::tabulated_sobol::
                        subsurface_scatter_distance_dimension));

            Float backward_fraction = 0.0f;
            Float forward_pdf_factor = 0.0f;
            Float forward_stretching = 1.0f;
            Float backward_pdf_factor = 0.0f;
            Float backward_stretching = 1.0f;
            $if(bounce > 0u) {
                const auto strategy_random = invocation.config.sampler->sample_1d(
                    path.sample_index,
                    path.rng_hash,
                    cycles_sampler::path_state_dimension(
                        local_rng_offset,
                        sampling::tabulated_sobol::
                            subsurface_guide_strategy_dimension));
                const auto guided = strategy_random < guided_fraction;
                Bool guide_backward = false;
                $if(have_opposite_interface) {
                    const auto progress = clamp(
                        dot(walk_position - start_position, -guide_normal),
                        0.0f,
                        opposite_distance);
                    backward_fraction =
                        1.0f /
                        (1.0f +
                         exp((opposite_distance - 2.0f * progress) /
                             guide_length));
                    const auto direction_random = invocation.config.sampler->sample_1d(
                        path.sample_index,
                        path.rng_hash,
                        cycles_sampler::path_state_dimension(
                            local_rng_offset,
                            sampling::tabulated_sobol::
                                subsurface_guide_direction_dimension));
                    guide_backward = direction_random < backward_fraction;
                };

                const auto scatter_random = invocation.config.sampler->sample_2d(
                    path.sample_index,
                    path.rng_hash,
                    cycles_sampler::path_state_dimension(
                        local_rng_offset,
                        sampling::tabulated_sobol::subsurface_bsdf_dimension));
                const auto hg_cosine =
                    cycles_volume_phase::sample_henyey_greenstein_cosine(
                        anisotropy, scatter_random.x);
                const auto hg_direction = sample_phase_direction(
                    walk_direction, hg_cosine, scatter_random.y);
                auto guided_cosine = sample_dwivedi(
                    guide_length, phase_log, scatter_random.x);
                guided_cosine = select(
                    guided_cosine, -guided_cosine, guide_backward);
                const auto guided_direction = sample_phase_direction(
                    guide_normal, guided_cosine, scatter_random.y);
                const auto next_direction = select(
                    hg_direction, guided_direction, guided);
                const auto cosine = select(
                    dot(next_direction, guide_normal),
                    guided_cosine,
                    guided);
                const auto hg_pdf = cycles_volume_phase::henyey_greenstein_pdf(
                    dot(walk_direction, next_direction), anisotropy);
                walk_direction = next_direction;

                forward_pdf_factor =
                    cycles_sample_mapping::inverse_two_pi *
                    dwivedi_pdf(guide_length, phase_log, cosine) / hg_pdf;
                backward_pdf_factor =
                    cycles_sample_mapping::inverse_two_pi *
                    dwivedi_pdf(guide_length, phase_log, -cosine) / hg_pdf;
                forward_stretching = 1.0f - cosine / guide_length;
                backward_stretching = 1.0f + cosine / guide_length;
                const auto guided_sigma_t = sample_sigma_t * select(
                    forward_stretching,
                    backward_stretching,
                    guide_backward);
                sample_sigma_t = select(
                    sample_sigma_t,
                    guided_sigma_t,
                    guided);
            };

            const Float sampled_distance =
                -log(1.0f - distance_random) / sample_sigma_t;
            const auto minimum_sigma_t = min(
                sigma_t.x, min(sigma_t.y, sigma_t.z));
            const auto step = trace_random_walk_step(
                scene,
                subsurface_accel,
                path,
                can_use_local_subsurface_id,
                entry_primary_instance,
                entry_primitive,
                entry_local_instance,
                start_position,
                guide_normal,
                bounce,
                sampled_distance,
                minimum_sigma_t,
                walk_position,
                walk_direction,
                have_opposite_interface,
                opposite_distance);
            const auto candidate_hit = step.candidate_hit;
            const auto primary_hit_instance = step.primary_hit_instance;
            const auto query_distance = step.query_distance;
            const auto step_hit = step.step_hit;
            const Float distance = step.distance;
            walk_position += distance * walk_direction;

            Float3 transmittance;
            auto pdf = distance_pdf(
                sigma_t, distance, step_hit, &transmittance);
            $if(bounce > 0u) {
                auto guided_pdf = distance_pdf(
                    forward_stretching * sigma_t,
                    distance,
                    step_hit);
                $if(have_opposite_interface) {
                    const auto backward_pdf = distance_pdf(
                        backward_stretching * sigma_t,
                        distance,
                        step_hit);
                    guided_pdf = lerp(
                        guided_pdf * forward_pdf_factor,
                        backward_pdf * backward_pdf_factor,
                        backward_fraction);
                }
                $else {
                    guided_pdf *= forward_pdf_factor;
                };
                pdf = lerp(pdf, guided_pdf, guided_fraction);
            };
            const auto numerator = select(
                sigma_s * transmittance,
                transmittance,
                step_hit);
            walk_throughput *= numerator /
                               dot(selected_channel.pdf, pdf);

            $if(step_hit) {
                hit = true;
                exit_distance = query_distance;
                exit_hit.inst = primary_hit_instance;
                exit_hit.prim = candidate_hit->prim;
                exit_hit.bary = candidate_hit->bary;
                exit_hit.hit_type = candidate_hit->hit_type;
                exit_hit.committed_ray_t =
                    candidate_hit->committed_ray_t;
                if (entering) { walk_active = false; }
                $break;
            };
            $if(max(walk_throughput.x,
                    max(walk_throughput.y, walk_throughput.z)) <
                throughput_epsilon) {
                if (entering) { walk_active = false; }
                $break;
            };
        };
    };
    $if(walk_active) { walk(true); };
    $if(walk_active) { walk(false); };

    $if(hit) {
        if (path.is_spectral()) {
            throughput *= path.spectrum().decode_reflectance(
                walk_throughput, path.effective_wavelengths());
        } else {
            throughput = SampledSpectrum::from_vec3(walk_throughput);
        }
        path.pending_subsurface_hit.store_surface(exit_hit);
        path.pending_subsurface_exit = true;
        path.ray = make_ray(
            walk_position + walk_direction * (2.0f * exit_distance),
            -walk_direction,
            0.0f,
            exit_distance);
        path.ray_dD = 0.0f;
        outer_rng_offset += cycles_path_state::bounce_dimension_count;
    };
    return hit;
}

}// namespace psycles::luisa_backend::detail
