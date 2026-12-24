// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>

namespace psycles::render::spectra {

// Planck radiance at a wavelength divided by radiance at the true Wien
// peak, whether or not that peak lies inside the renderer's spectral band.
// The ratio cancels the dimensional scale. Computing the exponential with
// a negative argument also keeps cold, short-wavelength samples finite.
template<class Ops>
[[nodiscard]] typename Ops::Float peak_normalized_planck(
    typename Ops::Float wavelength_nm, typename Ops::Float temperature_k) {
    using F = typename Ops::Float;
    constexpr double wien_nm_k = 2.8977721e6;
    constexpr double c2_nm_k = 6.62606957e-34 * 299792458.0 * 1.e9 / 1.3806488e-23;
    constexpr float at_peak = static_cast<float>(c2_nm_k / wien_nm_k);
    static const float normalization = static_cast<float>(std::expm1(c2_nm_k / wien_nm_k));
    const F ratio = static_cast<float>(wien_nm_k) /
                    Ops::max(temperature_k * wavelength_nm, 1.f);
    const F x = at_peak * ratio;
    const F q = Ops::exp(-x);
    const F denominator = Ops::pick(x < 1.e-3f, x * (1.f - .5f * x), 1.f - q);
    const F r2 = ratio * ratio;
    const F shape = r2 * r2 * ratio * (normalization * q) /
                    Ops::max(denominator, 1.e-30f);
    return Ops::pick((temperature_k > 0.f) & (wavelength_nm > 0.f), shape, 0.f);
}

} // namespace psycles::render::spectra
