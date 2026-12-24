#pragma once

// Scalar parts shared by a GPU film and host-assembled shutter strata.
// Select(a, b, pred) evaluates to b when pred is true.
namespace psycles::render::sensors {

struct HostSelect {
    constexpr float operator()(float a, float b, bool pred) const noexcept {
        return pred ? b : a;
    }
};

template<class F, class Select>
[[nodiscard]] inline F scale_to_limit(F value, F ceiling, Select pick) noexcept {
    // Avoid 0/0 even when both operands of a GPU select are evaluated.
    const auto above = value > ceiling;
    const F denominator = pick(1.f, value, above);
    return pick(1.f, ceiling / denominator, above);
}

template<class F>
[[nodiscard]] inline F luminance(F r, F g, F b) noexcept {
    return 0.2126736939f * r + 0.7151507735f * g + 0.0721748322f * b;
}

// A negative value means every sample so far was below the ceiling. Keep
// untouched pixels bit-identical by taking their *actual* sum at first clip.
template<class F, class Select>
[[nodiscard]] inline F retained_luminance(F retained, F previous_y, F sample_y,
                                           F sample_gain, Select pick) noexcept {
    const F base = pick(retained, previous_y, retained < 0.f);
    const F next = base + sample_gain * sample_y;
    const F bounded = pick(next, 0.f, next < 0.f);
    return pick(bounded, pick(-1.f, bounded, sample_gain < 1.f), retained < 0.f);
}

// Reproject the limited energy onto the original linear color ray. A change
// of chromaticity can change the largest sensor channel, so also bound the
// exposed sensor peak. A pixel with zero luminance needs no division.
template<class F, class Select>
[[nodiscard]] inline F pixel_gain(F retained, F raw_y, F sensor_peak,
                                   F peak_budget, Select pick) noexcept {
    const F budget = pick(retained, 0.f, retained < 0.f);
    const F y = scale_to_limit(raw_y, budget, pick);
    const F peak = scale_to_limit(sensor_peak, peak_budget, pick);
    return pick(pick(y, peak, peak < y), 1.f, retained < 0.f);
}


// Residual vectors are kept in the signed linear output basis. Only the
// scalar confidence statistics use nonnegative, exposed sensor responses.
// The transforms commute with summation and the scalar recovery weight.
template<class F>
struct Sensor {
    F x, y, z;
};

template<class F, class Select>
[[nodiscard]] inline F peak(Sensor<F> x, Select pick) noexcept {
    const F m = pick(x.x, x.y, x.y > x.x);
    return pick(m, x.z, x.z > m);
}

template<class F>
[[nodiscard]] inline F norm2(Sensor<F> x, F divisor) noexcept {
    const F r = x.x / divisor;
    const F g = x.y / divisor;
    const F b = x.z / divisor;
    return r * r + g * g + b * b;
}

// R is stored as the running mean R/N. Instead of subtracting two
// almost equal high-energy values at resolve, keep the centered form
// of Q: M2 = Q - dot(R,R)/N. Welford's recurrence is evaluated in
// sensor space, in units of max(R/N)^2 so large samples are never
// squared directly. The sign marks an isolated nonzero residual.
// This update includes zero samples and survives progressive reads.
template<class F, class Select>
[[nodiscard]] inline F add_moment(F previous, Sensor<F> old_mean,
                                  Sensor<F> residual, F new_peak, F n,
                                  Select pick) noexcept {
    const F old_peak = peak(old_mean, pick);
    const F denom = pick(1.f, new_peak, new_peak > 0.f);
    const F m2 = pick(previous, -previous, previous < 0.f);
    const F ratio = old_peak / denom;
    const Sensor<F> diff{residual.x - old_mean.x, residual.y - old_mean.y,
                         residual.z - old_mean.z};
    const F updated = m2 * ratio * ratio + norm2(diff, denom) * ((n - 1.f) / n);
    // With one prior draw, its centered moment is zero, including when
    // it is the sole outlier. From the second draw the sign is sufficient.
    const auto first = old_peak <= 0.f;
    const auto isolated = first | ((peak(residual, pick) <= 0.f) &
                                   ((previous < 0.f) | (n == 2.f)));
    return pick(updated, -updated, isolated);
}

// Divide S, U and V by N^2 throughout. The first two become squared
// lengths of the means, and V/N^2 = M2/(N*(N-1)). Use a common scale
// for U and V so their ratio also avoids overflow. All divisors are
// safe even on a device which evaluates both sides of select.
template<class F, class Select>
[[nodiscard]] inline F recovery_weight(Sensor<F> bounded_mean, Sensor<F> excess_mean,
                                       F moment, F n, Select pick) noexcept {
    const F r = peak(excess_mean, pick);
    const F b = peak(bounded_mean, pick);
    const F denom = pick(1.f, r, r > 0.f);
    const F s = norm2(excess_mean, denom);
    const F m2 = pick(0.f, moment, moment > 0.f);
    const F v = m2 / pick(1.f, n * (n - 1.f), n > 1.f);
    const F support = 1.f - v / pick(1.f, s, s > 0.f);
    const F common = pick(denom, b, b > denom);
    const F u = norm2(bounded_mean, common);
    const F ratio = r / common;
    const F total = u + v * ratio * ratio;
    const F shrink = pick(u / pick(1.f, total, total > 0.f), 1.f, v == 0.f);
    const F w = pick(0.f, support, support > 0.f) * shrink;
    return pick(0.f, w, (n > 1.f) & (moment >= 0.f) & (r > 0.f) & (b > 0.f));
}

} // namespace psycles::render::sensors
