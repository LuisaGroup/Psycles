#include <psycles/render/spectra/spectral_tables.h>
#include <psycles/render/volumes/homogeneous_volume_transport.h>

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend {

using namespace luisa::compute;

Float3 HomogeneousVolumeTransport::_safe_divide(
    Float3 numerator,
    Float3 denominator,
    float fallback) noexcept {
    const auto nonzero = denominator != make_float3(0.0f);
    const auto safe_denominator =
        select(make_float3(1.0f), denominator, nonzero);
    return select(
        make_float3(fallback),
        numerator / safe_denominator,
        nonzero);
}

Float3 HomogeneousVolumeTransport::_safe_divide(
    Float3 numerator,
    Float denominator) noexcept {
    const auto nonzero = denominator != 0.0f;
    return select(
        make_float3(0.0f),
        numerator / select(1.0f, denominator, nonzero),
        nonzero);
}

Float3 HomogeneousVolumeTransport::transmittance(
    Float3 sigma_t,
    Float distance) const noexcept {
    return exp(-sigma_t * distance);
}

Float3 HomogeneousVolumeTransport::emission_integral(
    const VolumeCoefficients &coefficients,
    Float distance) const noexcept {
    const auto optical_depth =
        coefficients.sigma_t * distance;
    const auto analytic =
        optical_depth > make_float3(1.0e-5f);
    const auto safe_sigma_t = select(
        make_float3(1.0f),
        coefficients.sigma_t,
        analytic);
    const auto attenuated = select(
        distance *
            (make_float3(1.0f) -
             0.5f * optical_depth),
        (make_float3(1.0f) -
         exp(-optical_depth)) /
            safe_sigma_t,
        analytic);
    return coefficients.emission *
           select(
               make_float3(distance),
               attenuated,
               coefficients.has_extinction);
}

Float3 HomogeneousVolumeTransport::channel_pdf(
    Float3 albedo,
    Float3 throughput) const noexcept {
    const auto weights =
        abs(throughput * albedo);
    const auto sum =
        weights.x + weights.y + weights.z;
    // This is intentionally the Cycles `(1 - sum) < 1` test rather than
    // `sum > 0`: the former rejects denormals that could produce NaNs.
    const auto usable = (1.0f - sum) < 1.0f;
    const auto normalized =
        weights / select(1.0f, sum, usable);
    return select(
        make_float3(1.0f / 3.0f),
        normalized,
        usable);
}

VolumeChannelSample<Float3>
HomogeneousVolumeTransport::sample_channel(
    Float3 albedo,
    Float3 throughput,
    Float random) const noexcept {
    const auto pdf = channel_pdf(
        albedo, throughput);
    const auto first = random < pdf.x;
    const auto second =
        !first & (random < pdf.x + pdf.y);
    const auto third =
        !first & !second &
        (random < pdf.x + pdf.y + pdf.z);
    const auto matched =
        first | second | third;
    const auto channel =
        select(2u, select(1u, 0u, first), first | second);
    const auto lower =
        select(
            pdf.x + pdf.y,
            select(pdf.x, 0.0f, first),
            first | second);
    const auto selected_pdf =
        select(
            pdf.z,
            select(pdf.y, pdf.x, first),
            first | second);
    const auto rescaled =
        (random - lower) /
        select(1.0f, selected_pdf, matched);
    return {
        .channel = channel,
        .pdf = pdf,
        .random =
            select(random, rescaled, matched),
        .matched = matched};
}

Float HomogeneousVolumeTransport::
    bounded_exponential_sample(
        Float random,
        Float rate,
        Float minimum,
        Float maximum) const noexcept {
    const auto attenuation =
        1.0f -
        exp(rate * (minimum - maximum));
    const auto safe_rate =
        select(1.0f, rate, rate != 0.0f);
    return clamp(
        minimum -
            log(
                1.0f -
                random * attenuation) /
                safe_rate,
        minimum,
        maximum);
}

Float3 HomogeneousVolumeTransport::
    bounded_exponential_pdf(
        Float distance,
        Float3 rate,
        Float minimum,
        Float maximum) const noexcept {
    const auto attenuation =
        exp(-rate * minimum) -
        exp(-rate * maximum);
    const auto numerator =
        rate *
        exp(
            -rate *
            clamp(
                make_float3(distance),
                make_float3(minimum),
                make_float3(maximum)));
    return _safe_divide(
        numerator, attenuation);
}

Float3 HomogeneousVolumeTransport::
    unguided_scatter_probability(
        const VolumeCoefficients &coefficients,
        Float distance,
        Bool terminate) const noexcept {
    const auto has_scatter =
        coefficients.has_scatter &
        any(
            coefficients.sigma_s !=
            make_float3(0.0f));
    return select(
        make_float3(0.0f),
        make_float3(1.0f) -
            transmittance(
                coefficients.sigma_t,
                distance),
        !terminate & has_scatter);
}

HomogeneousVolumeSample<Float3>
HomogeneousVolumeTransport::sample(
    const VolumeCoefficients &coefficients,
    Float distance,
    Float3 throughput,
    Float scatter_random,
    Float channel_random,
    Bool terminate) const noexcept {
    return sample_with_probability(
        coefficients,
        distance,
        throughput,
        scatter_random,
        channel_random,
        unguided_scatter_probability(
            coefficients,
            distance,
            terminate),
        terminate);
}

HomogeneousVolumeSample<Float3>
HomogeneousVolumeTransport::sample_with_probability(
    const VolumeCoefficients &coefficients,
    Float distance,
    Float3 throughput,
    Float scatter_random,
    Float channel_random,
    Float3 scatter_probability,
    Bool terminate) const noexcept {
    const auto segment_transmittance =
        transmittance(
            coefficients.sigma_t,
            distance);
    Float3 segment_emission = make_float3(0.0f);
    $if(coefficients.has_emission) {
        segment_emission = throughput * emission_integral(coefficients, distance);
    };
    const auto has_scatter =
        coefficients.has_scatter &
        any(
            coefficients.sigma_s !=
            make_float3(0.0f));
    const auto eligible =
        !terminate &
        has_scatter &
        (distance > 0.0f);
    HomogeneousVolumeSample<Float3> result{
        .transmittance = segment_transmittance,
        .emission = segment_emission,
        .throughput = throughput * segment_transmittance,
        .scatter_probability = make_float3(0.0f),
        .channel_pdf = make_float3(0.0f),
        .distance = distance,
        .event_pdf = 1.0f,
        .scatter_random = scatter_random,
        .reservoir_random = channel_random,
        .channel = 0u,
        .scattered = false,
        .active = coefficients.has_extinction | coefficients.has_scatter |
                  coefficients.has_emission};

    // Cycles volume_integrate_homogeneous returns after attenuation when
    // terminated or sigma_s == 0. A select on the result does not guard the
    // channel, distance and PDF computations that precede it.
    $if(eligible) {
        const auto albedo = _safe_divide(coefficients.sigma_s, coefficients.sigma_t);
        const auto multiple_scattering_albedo =
            albedo * (make_float3(1.0f) - segment_transmittance) * throughput;
        const auto channel_sample = sample_channel(
            multiple_scattering_albedo + segment_transmittance, throughput, channel_random);
        const auto channel = channel_sample.channel;
        const auto channel_scatter_probability = select(
            scatter_probability.z,
            select(scatter_probability.y, scatter_probability.x, channel == 0u),
            channel < 2u);
        result.scatter_probability = scatter_probability;
        result.channel_pdf = channel_sample.pdf;
        result.reservoir_random = channel_sample.random;
        result.channel = channel;
        $if(scatter_random < channel_scatter_probability) {
            result.scattered = true;
            result.scatter_random = scatter_random / channel_scatter_probability;
            const auto rate = select(
                coefficients.sigma_t.z,
                select(coefficients.sigma_t.y, coefficients.sigma_t.x, channel == 0u),
                channel < 2u);
            result.distance = bounded_exponential_sample(
                result.scatter_random, rate, 0.0f, distance);
            result.event_pdf = dot(
                bounded_exponential_pdf(result.distance, coefficients.sigma_t, 0.0f, distance) *
                    scatter_probability,
                channel_sample.pdf);
            result.throughput = throughput * _safe_divide(
                coefficients.sigma_s * transmittance(coefficients.sigma_t, result.distance),
                result.event_pdf);
        }
        $else {
            result.event_pdf = dot(make_float3(1.0f) - scatter_probability, channel_sample.pdf);
            result.throughput = throughput * _safe_divide(segment_transmittance, result.event_pdf);
            result.scatter_random = (scatter_random - channel_scatter_probability) /
                                    (1.0f - channel_scatter_probability);
        };
    };
    return result;
}

HomogeneousVolumeDirectSample<Float3>
HomogeneousVolumeTransport::
    sample_direct_distance(
        const VolumeCoefficients &coefficients,
        Float distance,
        Float3 throughput,
        Float scatter_random,
        Float reservoir_random,
        Bool enabled) const noexcept {
    const VolumeDirectSampling sampling;
    const auto state =
        sampling.prepare(
            volume_sample_distance,
            scatter_random,
            enabled);
    return sample_direct(
        coefficients,
        distance,
        throughput,
        scatter_random,
        reservoir_random,
        state,
        make_float3(0.0f),
        make_float3(
            0.0f, 0.0f, 1.0f),
        {.light_position =
             make_float3(
                 1.0f, 0.0f, 0.0f),
         .interval =
             {.minimum = 0.0f,
              .maximum = distance}},
        {.distance = 0.0f, .pdf = 0.0f, .valid = false});
}

HomogeneousVolumeDirectSample<Float3>
HomogeneousVolumeTransport::sample_direct(
    const VolumeCoefficients &coefficients,
    Float distance,
    Float3 throughput,
    Float scatter_random,
    Float reservoir_random,
    const VolumeDirectSamplingState &sampling,
    Float3 ray_origin,
    Float3 ray_direction,
    const VolumeEquiangularCoefficients
        &equiangular,
    const VolumeEquiangularSample &equiangular_sample) const noexcept {
    HomogeneousVolumeDirectSample<Float3> result{
        .transmittance = make_float3(1.0f),
        .throughput = make_float3(0.0f),
        .channel_pdf = make_float3(0.0f),
        .distance = 0.0f, .distance_pdf = 0.0f, .equiangular_pdf = 0.0f,
        .mis_weight = 0.0f, .channel = 0u, .sample_method = sampling.method,
        .use_mis = sampling.use_mis, .scattered = false};
    const auto has_scatter =
        coefficients.has_scatter &
        any(
            coefficients.sigma_s !=
            make_float3(0.0f));
    const auto scattered =
        sampling.enabled &
        has_scatter &
        (distance > 0.0f) &
        (equiangular.interval.minimum <
         equiangular.interval.maximum);

    $if(scattered) {
        const auto segment_transmittance = transmittance(coefficients.sigma_t, distance);
        const auto albedo = _safe_divide(
            coefficients.sigma_s,
            coefficients.sigma_t);
        // volume_integrate_homogeneous stores this throughput-weighted quantity
        // in vstate.albedo before reusing the reservoir dimension for the direct
        // channel selection. Preserve that apparently redundant second
        // throughput factor in volume_sample_channel_pdf: it is part of the
        // Cycles estimator measure.
        const auto volume_albedo =
            albedo *
            (make_float3(1.0f) -
             segment_transmittance) *
            throughput;
        const auto channel_sample =
            sample_channel(
                volume_albedo,
                throughput,
                reservoir_random);
        const auto channel =
            channel_sample.channel;
        const VolumeDirectSampling direct_sampling;
        const auto select_equiangular = sampling.method == volume_sample_equiangular;
        Float sampled_distance = equiangular_sample.distance;
        Float distance_pdf = 0.0f;
        Float equiangular_pdf = equiangular_sample.pdf;
        $if(!select_equiangular) {
            const auto rate = select(
                coefficients.sigma_t.z,
                select(coefficients.sigma_t.y, coefficients.sigma_t.x, channel == 0u),
                channel < 2u);
            sampled_distance = bounded_exponential_sample(
                scatter_random, rate, equiangular.interval.minimum, equiangular.interval.maximum);
        };
        // Cycles computes the competing measure only when MIS needs it.
        $if(!select_equiangular | sampling.use_mis) {
            distance_pdf = dot(
                bounded_exponential_pdf(sampled_distance, coefficients.sigma_t,
                                        equiangular.interval.minimum, equiangular.interval.maximum),
                channel_sample.pdf);
        };
        $if(!select_equiangular & sampling.use_mis) {
            equiangular_pdf = direct_sampling.equiangular_pdf(
                ray_origin, ray_direction, equiangular, sampled_distance);
        };
        const auto selected_pdf = select(distance_pdf, equiangular_pdf, select_equiangular);
        const auto valid = (!select_equiangular | equiangular_sample.valid) & (selected_pdf > 0.0f);
        $if(valid) {
            Float mis_weight = 1.0f;
            $if(sampling.use_mis) {
                const auto competing_pdf = select(equiangular_pdf, distance_pdf, select_equiangular);
                mis_weight = 2.0f * direct_sampling.power_heuristic(selected_pdf, competing_pdf);
            };
            result.transmittance = transmittance(coefficients.sigma_t, sampled_distance);
            result.throughput = throughput *
                _safe_divide(coefficients.sigma_s * result.transmittance, selected_pdf) * mis_weight;
            result.channel_pdf = channel_sample.pdf;
            result.distance = sampled_distance;
            result.distance_pdf = distance_pdf;
            result.equiangular_pdf = equiangular_pdf;
            result.mis_weight = mis_weight;
            result.channel = channel;
            result.scattered = true;
        };
    };
    return result;
}

Float4 HomogeneousVolumeTransport::_safe_divide4(
    Float4 numerator,
    Float4 denominator,
    float fallback) noexcept {
    const auto nonzero = denominator != make_float4(0.0f);
    const auto safe_denominator =
        select(make_float4(1.0f), denominator, nonzero);
    return select(
        make_float4(fallback),
        numerator / safe_denominator,
        nonzero);
}

Float4 HomogeneousVolumeTransport::_safe_divide4(
    Float4 numerator,
    Float denominator) noexcept {
    const auto nonzero = denominator != 0.0f;
    return select(
        make_float4(0.0f),
        numerator / select(1.0f, denominator, nonzero),
        nonzero);
}

Float4 HomogeneousVolumeTransport::transmittance_spectral(
    Float4 sigma_t,
    Float distance) const noexcept {
    const auto active = sigma_t > 0.0f;
    const auto safe_sigma_t = select(make_float4(0.0f), sigma_t, active);
    const auto optical_depth = min(safe_sigma_t * distance, make_float4(105.0f));
    return select(make_float4(1.0f), exp(-optical_depth), active);
}

Float4 HomogeneousVolumeTransport::emission_integral_spectral(
    const VolumeCoefficients &coefficients,
    Float distance) const noexcept {
    const auto sigma_t =
        coefficients.spectral_sigma_t.has_value()
            ? coefficients.spectral_sigma_t->chunk_at(0u)
            : make_float4(coefficients.sigma_t, 0.0f);
    const auto emission =
        coefficients.spectral_emission.has_value()
            ? coefficients.spectral_emission->chunk_at(0u)
            : make_float4(coefficients.emission, 0.0f);
    const auto active = sigma_t > 0.0f;
    const auto safe_sigma_t = select(make_float4(0.0f), sigma_t, active);
    const auto optical_depth = min(safe_sigma_t * distance, make_float4(105.0f));
    const auto analytic = optical_depth > make_float4(1.0e-5f);
    const auto safe_div_sigma = select(make_float4(1.0f), safe_sigma_t, analytic);
    const auto attenuated = select(
        distance * (make_float4(1.0f) - 0.5f * optical_depth),
        (make_float4(1.0f) - exp(-optical_depth)) / safe_div_sigma,
        analytic);
    return emission *
           select(make_float4(distance), attenuated, coefficients.has_extinction);
}

Float4 HomogeneousVolumeTransport::channel_pdf_spectral(
    Float4 albedo,
    Float4 throughput,
    Bool secondary_terminated) const noexcept {
    const auto weights = abs(throughput * albedo);
    const auto active_weights = select(
        weights, make_float4(weights.x, 0.0f, 0.0f, 0.0f), secondary_terminated);
    const auto sum =
        active_weights.x + active_weights.y + active_weights.z + active_weights.w;
    const auto usable = (1.0f - sum) < 1.0f;
    const auto normalized = active_weights / select(1.0f, sum, usable);
    const auto fallback = select(
        make_float4(0.25f), make_float4(1.0f, 0.0f, 0.0f, 0.0f),
        secondary_terminated);
    return select(fallback, normalized, usable);
}

VolumeChannelSample<Float4> HomogeneousVolumeTransport::sample_channel_spectral(
    Float4 albedo,
    Float4 throughput,
    Float random,
    Bool secondary_terminated) const noexcept {
    const auto pdf = channel_pdf_spectral(albedo, throughput, secondary_terminated);
    const auto cdf0 = pdf.x;
    const auto cdf1 = cdf0 + pdf.y;
    const auto cdf2 = cdf1 + pdf.z;
    const auto cdf3 = cdf2 + pdf.w;
    const auto c0 = random < cdf0;
    const auto c1 = !c0 & (random < cdf1);
    const auto c2 = !c0 & !c1 & (random < cdf2);
    const auto c3 = !c0 & !c1 & !c2 & (random < cdf3);
    const auto matched = c0 | c1 | c2 | c3;
    auto channel = select(select(3u, 2u, c2), select(1u, 0u, c0), c0 | c1);
    channel = select(0u, channel, matched);
    channel = select(channel, 0u, secondary_terminated);
    const auto lower = select(select(cdf2, cdf1, c2), select(cdf0, 0.0f, c0), c0 | c1);
    auto selected_pdf =
        select(select(pdf.w, pdf.z, c2), select(pdf.y, pdf.x, c0), c0 | c1);
    selected_pdf = select(pdf.x, selected_pdf, matched & !secondary_terminated);
    const auto rescaled = (random - lower) / select(1.0f, selected_pdf, matched);
    return {
        .channel = channel,
        .pdf = pdf,
        .random = select(random, rescaled, matched),
        .matched = matched};
}

Float4 HomogeneousVolumeTransport::bounded_exponential_pdf_spectral(
    Float distance,
    Float4 rate,
    Float minimum,
    Float maximum) const noexcept {
    const auto active = rate > 0.0f;
    const auto safe_rate = select(make_float4(0.0f), rate, active);
    const auto d0 = exp(-min(safe_rate * minimum, make_float4(105.0f)));
    const auto d1 = exp(-min(safe_rate * maximum, make_float4(105.0f)));
    const auto attenuation = select(make_float4(0.0f), d0 - d1, active);
    const auto clamped =
        clamp(make_float4(distance), make_float4(minimum), make_float4(maximum));
    const auto numerator =
        safe_rate * exp(-min(safe_rate * clamped, make_float4(105.0f)));
    return _safe_divide4(numerator, attenuation);
}

Float4 HomogeneousVolumeTransport::unguided_scatter_probability_spectral(
    const VolumeCoefficients &coefficients,
    Float distance,
    Bool terminate) const noexcept {
    const auto sigma_t =
        coefficients.spectral_sigma_t.has_value()
            ? coefficients.spectral_sigma_t->chunk_at(0u)
            : make_float4(coefficients.sigma_t, 0.0f);
    const auto sigma_s =
        coefficients.spectral_sigma_s.has_value()
            ? coefficients.spectral_sigma_s->chunk_at(0u)
            : make_float4(coefficients.sigma_s, 0.0f);
    const auto has_scatter =
        coefficients.has_scatter & any(sigma_s != make_float4(0.0f));
    return select(
        make_float4(0.0f),
        make_float4(1.0f) - transmittance_spectral(sigma_t, distance),
        !terminate & has_scatter);
}

HomogeneousVolumeSample<Float4> HomogeneousVolumeTransport::sample_spectral(
    const VolumeCoefficients &coefficients,
    Float distance,
    Float4 throughput,
    Float scatter_random,
    Float channel_random,
    Bool terminate,
    Bool secondary_terminated) const noexcept {
    return sample_with_probability_spectral(
        coefficients,
        distance,
        throughput,
        scatter_random,
        channel_random,
        unguided_scatter_probability_spectral(coefficients, distance, terminate),
        terminate,
        secondary_terminated);
}

HomogeneousVolumeSample<Float4>
HomogeneousVolumeTransport::sample_with_probability_spectral(
    const VolumeCoefficients &coefficients,
    Float distance,
    Float4 throughput,
    Float scatter_random,
    Float channel_random,
    Float4 scatter_probability,
    Bool terminate,
    Bool secondary_terminated) const noexcept {
    const auto sigma_t =
        coefficients.spectral_sigma_t.has_value()
            ? coefficients.spectral_sigma_t->chunk_at(0u)
            : make_float4(coefficients.sigma_t, 0.0f);
    const auto sigma_s =
        coefficients.spectral_sigma_s.has_value()
            ? coefficients.spectral_sigma_s->chunk_at(0u)
            : make_float4(coefficients.sigma_s, 0.0f);
    const auto active_throughput = select(
        throughput, make_float4(throughput.x, 0.0f, 0.0f, 0.0f),
        secondary_terminated);
    const auto segment_transmittance = transmittance_spectral(sigma_t, distance);
    Float4 segment_emission = make_float4(0.0f);
    $if(coefficients.has_emission) {
        segment_emission =
            active_throughput * emission_integral_spectral(coefficients, distance);
    };
    const auto has_scatter =
        coefficients.has_scatter &
        select(any(sigma_s != make_float4(0.0f)), sigma_s.x != 0.0f,
               secondary_terminated);
    const auto eligible = !terminate & has_scatter & (distance > 0.0f);
    HomogeneousVolumeSample<Float4> result{
        .transmittance = segment_transmittance,
        .emission = segment_emission,
        .throughput = active_throughput * segment_transmittance,
        .scatter_probability = make_float4(0.0f),
        .channel_pdf = make_float4(0.0f),
        .distance = distance,
        .event_pdf = 1.0f,
        .scatter_random = scatter_random,
        .reservoir_random = channel_random,
        .channel = 0u,
        .scattered = false,
        .active = coefficients.has_extinction | coefficients.has_scatter |
                  coefficients.has_emission};

    $if(eligible) {
        const auto albedo = _safe_divide4(sigma_s, sigma_t);
        const auto multiple_scattering_albedo =
            albedo * (make_float4(1.0f) - segment_transmittance) * active_throughput;
        const auto channel_sample = sample_channel_spectral(
            multiple_scattering_albedo + segment_transmittance,
            active_throughput, channel_random, secondary_terminated);
        const auto channel = channel_sample.channel;
        const auto select4 = [channel](Float4 v) noexcept {
            return select(select(v.w, v.z, channel == 2u),
                          select(v.y, v.x, channel == 0u), channel < 2u);
        };
        const auto channel_scatter_probability = select4(scatter_probability);
        result.scatter_probability = scatter_probability;
        result.channel_pdf = channel_sample.pdf;
        result.reservoir_random = channel_sample.random;
        result.channel = channel;
        $if(scatter_random < channel_scatter_probability) {
            result.scattered = true;
            result.scatter_random = scatter_random / channel_scatter_probability;
            const auto rate = select4(sigma_t);
            result.distance = bounded_exponential_sample(
                result.scatter_random, rate, 0.0f, distance);
            result.event_pdf = dot(
                bounded_exponential_pdf_spectral(result.distance, sigma_t, 0.0f,
                                                 distance) *
                    scatter_probability,
                channel_sample.pdf);
            result.throughput = active_throughput * _safe_divide4(
                sigma_s * transmittance_spectral(sigma_t, result.distance),
                result.event_pdf);
        }
        $else {
            result.event_pdf =
                dot(make_float4(1.0f) - scatter_probability, channel_sample.pdf);
            result.throughput = active_throughput *
                                _safe_divide4(segment_transmittance, result.event_pdf);
            result.scatter_random =
                (scatter_random - channel_scatter_probability) /
                (1.0f - channel_scatter_probability);
        };
    };
    return result;
}

HomogeneousVolumeDirectSample<Float4>
HomogeneousVolumeTransport::sample_direct_spectral(
    const VolumeCoefficients &coefficients,
    Float distance,
    Float4 throughput,
    Float scatter_random,
    Float reservoir_random,
    const VolumeDirectSamplingState &sampling,
    Float3 ray_origin,
    Float3 ray_direction,
    const VolumeEquiangularCoefficients &equiangular,
    const VolumeEquiangularSample &equiangular_sample,
    Bool secondary_terminated) const noexcept {
    HomogeneousVolumeDirectSample<Float4> result{
        .transmittance = make_float4(1.0f),
        .throughput = make_float4(0.0f),
        .channel_pdf = make_float4(0.0f),
        .distance = 0.0f, .distance_pdf = 0.0f, .equiangular_pdf = 0.0f,
        .mis_weight = 0.0f, .channel = 0u, .sample_method = sampling.method,
        .use_mis = sampling.use_mis, .scattered = false};
    const auto sigma_t =
        coefficients.spectral_sigma_t.has_value()
            ? coefficients.spectral_sigma_t->chunk_at(0u)
            : make_float4(coefficients.sigma_t, 0.0f);
    const auto sigma_s =
        coefficients.spectral_sigma_s.has_value()
            ? coefficients.spectral_sigma_s->chunk_at(0u)
            : make_float4(coefficients.sigma_s, 0.0f);
    const auto active_throughput = select(
        throughput, make_float4(throughput.x, 0.0f, 0.0f, 0.0f),
        secondary_terminated);
    const auto has_scatter =
        coefficients.has_scatter &
        select(any(sigma_s != make_float4(0.0f)), sigma_s.x != 0.0f,
               secondary_terminated);
    const auto scattered =
        sampling.enabled & has_scatter & (distance > 0.0f) &
        (equiangular.interval.minimum < equiangular.interval.maximum);

    $if(scattered) {
        const auto segment_transmittance =
            transmittance_spectral(sigma_t, distance);
        const auto albedo = _safe_divide4(sigma_s, sigma_t);
        const auto volume_albedo =
            albedo * (make_float4(1.0f) - segment_transmittance) *
            active_throughput;
        const auto channel_sample = sample_channel_spectral(
            volume_albedo, active_throughput, reservoir_random,
            secondary_terminated);
        const auto channel = channel_sample.channel;
        const VolumeDirectSampling direct_sampling;
        const auto select_equiangular =
            sampling.method == volume_sample_equiangular;
        Float sampled_distance = equiangular_sample.distance;
        Float distance_pdf = 0.0f;
        Float equiangular_pdf = equiangular_sample.pdf;
        $if(!select_equiangular) {
            const auto rate = select(
                select(sigma_t.w, sigma_t.z, channel == 2u),
                select(sigma_t.y, sigma_t.x, channel == 0u), channel < 2u);
            sampled_distance = bounded_exponential_sample(
                scatter_random, rate, equiangular.interval.minimum,
                equiangular.interval.maximum);
        };
        $if(!select_equiangular | sampling.use_mis) {
            distance_pdf = dot(
                bounded_exponential_pdf_spectral(
                    sampled_distance, sigma_t, equiangular.interval.minimum,
                    equiangular.interval.maximum),
                channel_sample.pdf);
        };
        $if(!select_equiangular & sampling.use_mis) {
            equiangular_pdf = direct_sampling.equiangular_pdf(
                ray_origin, ray_direction, equiangular, sampled_distance);
        };
        const auto selected_pdf =
            select(distance_pdf, equiangular_pdf, select_equiangular);
        const auto valid =
            (!select_equiangular | equiangular_sample.valid) & (selected_pdf > 0.0f);
        $if(valid) {
            Float mis_weight = 1.0f;
            $if(sampling.use_mis) {
                const auto competing_pdf =
                    select(equiangular_pdf, distance_pdf, select_equiangular);
                mis_weight =
                    2.0f *
                    direct_sampling.power_heuristic(selected_pdf, competing_pdf);
            };
            result.transmittance = transmittance_spectral(sigma_t, sampled_distance);
            result.throughput =
                active_throughput *
                _safe_divide4(sigma_s * result.transmittance, selected_pdf) *
                mis_weight;
            result.channel_pdf = channel_sample.pdf;
            result.distance = sampled_distance;
            result.distance_pdf = distance_pdf;
            result.equiangular_pdf = equiangular_pdf;
            result.mis_weight = mis_weight;
            result.channel = channel;
            result.scattered = true;
        };
    };
    return result;
}

}// namespace psycles::luisa_backend
