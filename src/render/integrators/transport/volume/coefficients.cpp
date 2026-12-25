#include <psycles/render/integrators/transport/volume/coefficients.h>
#include <psycles/render/spectra/spectrum.h>

namespace psycles::render {

VolumeCoefficients VolumeCoefficients::zero(
    const SpectrumInstance *spectrum) noexcept {
    VolumeCoefficients out{
        .sigma_t = make_float3(0.0f),
        .sigma_s = make_float3(0.0f),
        .emission = make_float3(0.0f),
        .has_extinction = false,
        .has_scatter = false,
        .has_emission = false};
    if (spectrum != nullptr && spectrum->is_spectral()) {
        const auto dim = spectrum->dimension();
        out.spectral_sigma_t.emplace(SampledSpectrum::zero(dim));
        out.spectral_sigma_s.emplace(SampledSpectrum::zero(dim));
        out.spectral_emission.emplace(SampledSpectrum::zero(dim));
    }
    return out;
}

} // namespace psycles::render
