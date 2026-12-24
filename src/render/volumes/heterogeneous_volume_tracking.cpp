#include <psycles/render/spectra/spectral_tables.h>
#include <psycles/render/volumes/heterogeneous_volume_tracking.h>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend {

using namespace luisa::compute;

Float3 HeterogeneousVolumeTracking::_safe_divide_color(
    Float3 numerator,
    Float3 denominator,
    float fallback) noexcept {
    const auto nonzero =
        denominator != make_float3(0.0f);
    return select(
        make_float3(fallback),
        numerator /
            select(
                make_float3(1.0f),
                denominator,
                nonzero),
        nonzero);
}

Float3 HeterogeneousVolumeTracking::_safe_divide_scalar(
    Float3 numerator,
    Float denominator) noexcept {
    const auto nonzero = denominator != 0.0f;
    return select(
        make_float3(0.0f),
        numerator /
            select(1.0f, denominator, nonzero),
        nonzero);
}

Float4 HeterogeneousVolumeTracking::_safe_divide4(
    Float4 numerator,
    Float4 denominator,
    float fallback) noexcept {
    const auto nonzero = denominator != make_float4(0.0f);
    return select(
        make_float4(fallback),
        numerator / select(make_float4(1.0f), denominator, nonzero),
        nonzero);
}

Float4 HeterogeneousVolumeTracking::_safe_divide4_scalar(
    Float4 numerator,
    Float denominator) noexcept {
    const auto nonzero = denominator != 0.0f;
    return select(
        make_float4(0.0f),
        numerator / select(1.0f, denominator, nonzero),
        nonzero);
}

Float HeterogeneousVolumeTracking::candidate_distance(
    Float random,
    Float majorant) const noexcept {
    const auto active = majorant != 0.0f;
    return select(
        0.0f,
        -log(1.0f - random) /
            select(1.0f, majorant, active),
        active);
}

VolumeNullEventCoefficients
HeterogeneousVolumeTracking::null_event_coefficients(
    Float3 sigma_t,
    Float sampled_majorant) const noexcept {
    const auto actual_maximum =
        max(sigma_t.x, max(sigma_t.y, sigma_t.z));
    const auto majorant =
        max(actual_maximum, sampled_majorant);
    return {
        .sigma_n =
            make_float3(majorant) - sigma_t,
        .majorant = majorant,
        .majorant_exceeded =
            actual_maximum > sampled_majorant};
}

HeterogeneousVolumeScatterMeasure
HeterogeneousVolumeTracking::scatter_measure(
    const VolumeCoefficients &coefficients,
    Float3 sigma_n,
    Float3 throughput) const noexcept {
    const auto absorption_only =
        coefficients.sigma_s.x +
            coefficients.sigma_s.y +
            coefficients.sigma_s.z ==
        0.0f;
    Float3 channel_pdf =
        make_float3(0.0f);
    Float probability = 0.0f;
    // Cycles returns before constructing a channel measure for an
    // absorption-only candidate. Preserve that control-flow domain so dead
    // 0/0 spectral quotients cannot leak NaNs into the result.
    $if(!absorption_only) {
        const auto sigma_c =
            coefficients.sigma_s +
            sigma_n;
        const auto albedo =
            _safe_divide_color(
                coefficients.sigma_s,
                coefficients.sigma_t,
                1.0f);
        const auto channel_weights =
            abs(throughput * albedo);
        const auto weight_sum =
            channel_weights.x +
            channel_weights.y +
            channel_weights.z;
        // Cycles uses this form to reject denormals that could normalize to
        // NaN.
        const auto usable_weights =
            (1.0f - weight_sum) < 1.0f;
        channel_pdf =
            select(
                make_float3(1.0f / 3.0f),
                channel_weights /
                    select(
                        1.0f,
                        weight_sum,
                        usable_weights),
                usable_weights);
        probability =
            dot(
                coefficients.sigma_s /
                    sigma_c,
                channel_pdf);
    };
    return {
        .channel_pdf = channel_pdf,
        .probability = probability,
        .absorption_only =
            absorption_only};
}

HeterogeneousVolumeCollision
HeterogeneousVolumeTracking::evaluate_collision(
    const VolumeCoefficients &coefficients,
    Float sampled_majorant,
    Float candidate_distance_value,
    Float3 throughput,
    Float transmittance) const noexcept {
    const auto null_event =
        null_event_coefficients(
            coefficients.sigma_t,
            sampled_majorant);
    const auto active = sampled_majorant != 0.0f;

    // With a sound majorant, null_event.majorant == sampled_majorant and
    // this is exactly throughput / majorant. The exponential branch matches
    // Cycles' defensive correction while surfacing the contract violation.
    const auto corrected =
        throughput *
        exp(
            (sampled_majorant -
             null_event.majorant) *
            candidate_distance_value);
    const auto defensive_normalization =
        _safe_divide_scalar(
            corrected,
            sampled_majorant);
    const auto ordinary_normalization =
        _safe_divide_scalar(
            throughput,
            null_event.majorant);
    const auto normalized_throughput =
        select(
            ordinary_normalization,
            defensive_normalization,
            null_event.majorant !=
                sampled_majorant);
    const auto emission =
        normalized_throughput *
        coefficients.emission;

    const auto scatter =
        scatter_measure(
            coefficients,
            null_event.sigma_n,
            normalized_throughput);
    const auto absorption_only =
        scatter.absorption_only;
    const auto channel_pdf =
        scatter.channel_pdf;
    const auto scatter_probability =
        scatter.probability;
    const auto null_probability =
        1.0f - scatter_probability;
    const auto scatter_throughput =
        _safe_divide_scalar(
            normalized_throughput *
                coefficients.sigma_s,
            scatter_probability);
    const auto stochastic_null_throughput =
        _safe_divide_scalar(
            normalized_throughput *
                null_event.sigma_n,
            null_probability);
    const auto null_throughput =
        select(
            stochastic_null_throughput,
            normalized_throughput *
                null_event.sigma_n,
            absorption_only);
    const auto null_transmittance =
        select(
            transmittance * null_probability,
            transmittance,
            absorption_only);

    return {
        .null_event = null_event,
        .normalized_throughput =
            normalized_throughput,
        .emission = emission,
        .channel_pdf = channel_pdf,
        .scatter_probability =
            scatter_probability,
        .null_probability =
            null_probability,
        .scatter_throughput =
            scatter_throughput,
        .null_throughput =
            null_throughput,
        .null_transmittance =
            null_transmittance,
        .absorption_only =
            absorption_only,
        .active = active};
}

HeterogeneousVolumeEventSelection
HeterogeneousVolumeTracking::select_event(
    Float random,
    Float scatter_probability) const noexcept {
    const auto scattered =
        random <= scatter_probability;
    const auto null_probability =
        1.0f - scatter_probability;
    const auto scatter_random =
        random /
        select(
            1.0f,
            scatter_probability,
            scattered);
    const auto null_random =
        (random - scatter_probability) /
        select(
            1.0f,
            null_probability,
            !scattered);
    return {
        .random =
            clamp(
                select(
                    null_random,
                    scatter_random,
                    scattered),
                0.0f,
                1.0f),
        .scattered = scattered};
}

HeterogeneousVolumeCollisionSpectral
HeterogeneousVolumeTracking::evaluate_collision_spectral(
    const VolumeCoefficients &coefficients,
    Float sampled_majorant,
    Float candidate_distance_value,
    Float4 beta_u,
    Float4 r_u,
    Bool secondary_terminated,
    unsigned lane_count) const noexcept {
    const auto sigma_t =
        coefficients.spectral_sigma_t.has_value()
            ? coefficients.spectral_sigma_t->chunk_at(0u)
            : make_float4(coefficients.sigma_t, 0.0f);
    const auto sigma_s =
        coefficients.spectral_sigma_s.has_value()
            ? coefficients.spectral_sigma_s->chunk_at(0u)
            : make_float4(coefficients.sigma_s, 0.0f);
    const auto emission_coeff =
        coefficients.spectral_emission.has_value()
            ? coefficients.spectral_emission->chunk_at(0u)
            : make_float4(coefficients.emission, 0.0f);

    const auto actual_maximum =
        cycles_spectrum::max_active(sigma_t, secondary_terminated);
    const auto majorant = max(actual_maximum, sampled_majorant);
    const auto exceeded = actual_maximum > sampled_majorant;
    const auto active = sampled_majorant > 0.0f;
    const auto active_beta = select(
        beta_u, make_float4(beta_u.x, 0.0f, 0.0f, 0.0f), secondary_terminated);
    const auto safe_majorant = select(1.0f, majorant, active);
    const auto safe_sampled = select(1.0f, sampled_majorant, active);
    const auto defensive_scale =
        exp((sampled_majorant - majorant) * candidate_distance_value) /
        safe_sampled;
    const auto ordinary_scale = 1.0f / safe_majorant;
    const auto inv_norm_majorant =
        select(ordinary_scale, defensive_scale, exceeded);
    const auto normalized_beta = select(
        make_float4(0.0f), active_beta * inv_norm_majorant, active);

    const auto sigma_n = max(make_float4(majorant) - sigma_t, make_float4(0.0f));
    const auto sigma_c = sigma_s + sigma_n;
    const auto p_s = _safe_divide4(sigma_s, sigma_c);
    const auto p_n = _safe_divide4(sigma_n, sigma_c);

    const auto absorption_only = select(
        all(sigma_s == make_float4(0.0f)),
        sigma_s.x == 0.0f,
        secondary_terminated);

    // The unused fourth lane of a three-wavelength packet has sigma_s = 0
    // and p_n = 1. Including it in these means biases the scatter weights.
    const auto denom_u =
        cycles_spectrum::avg_active(r_u, secondary_terminated, lane_count);
    const auto emission = select(
        make_float4(0.0f),
        (normalized_beta * emission_coeff) / select(1.0f, denom_u, denom_u > 0.0f),
        active & (denom_u > 0.0f));

    const auto hero_scatter_probability = p_s.x;
    const auto hero_null_probability = p_n.x;
    const auto hero_absorbed =
        (!absorption_only) & (sigma_c.x <= 0.0f);

    const auto r_u_scatter = r_u * p_s;
    const auto denom_scatter =
        cycles_spectrum::avg_active(r_u_scatter, secondary_terminated, lane_count);
    const auto scatter_throughput = select(
        make_float4(0.0f),
        (normalized_beta * sigma_s) / select(1.0f, denom_scatter, denom_scatter > 0.0f),
        active & (denom_scatter > 0.0f));

    const auto raw_null_beta = normalized_beta * sigma_n;
    const auto raw_null_r = r_u * p_n;
    const auto norm_null =
        cycles_spectrum::avg_active(raw_null_r, secondary_terminated, lane_count);
    const auto stochastic_null_valid = active & (norm_null > 0.0f);
    const auto safe_norm_null = select(1.0f, norm_null, stochastic_null_valid);
    const auto stochastic_null_beta = select(
        make_float4(0.0f), raw_null_beta / safe_norm_null, stochastic_null_valid);
    const auto stochastic_null_r = select(
        make_float4(0.0f), raw_null_r / safe_norm_null, stochastic_null_valid);

    const auto null_beta_u = select(stochastic_null_beta, raw_null_beta, absorption_only);
    const auto null_r_u = select(stochastic_null_r, r_u, absorption_only);

    return {
        .sigma_n = sigma_n,
        .p_s = p_s,
        .p_n = p_n,
        .emission = emission,
        .scatter_throughput = scatter_throughput,
        .null_beta_u = select(make_float4(0.0f), null_beta_u, active),
        .null_r_u = select(make_float4(0.0f), null_r_u, active),
        .majorant = majorant,
        .hero_scatter_probability = select(0.0f, hero_scatter_probability, active),
        .hero_null_probability = select(0.0f, hero_null_probability, active),
        .hero_absorbed = hero_absorbed,
        .absorption_only = absorption_only,
        .majorant_exceeded = exceeded,
        .active = active};
}

}// namespace psycles::luisa_backend
