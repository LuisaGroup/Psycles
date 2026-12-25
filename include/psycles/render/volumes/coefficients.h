#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/volumes/coefficients.h> through the Psycles::luisa target."
#endif

#include <psycles/platform/device_types.h>
#include <psycles/render/spectra/value.h>

#include <optional>

namespace psycles::render {

using namespace platform::device_types;

class SpectrumInstance;

struct VolumeCoefficients {
    Float3 sigma_t;
    Float3 sigma_s;
    Float3 emission;
    Bool has_extinction;
    Bool has_scatter;
    Bool has_emission;
    std::optional<SampledSpectrum> spectral_sigma_t{};
    std::optional<SampledSpectrum> spectral_sigma_s{};
    std::optional<SampledSpectrum> spectral_emission{};

    [[nodiscard]] static VolumeCoefficients zero(
        const SpectrumInstance *spectrum = nullptr) noexcept;
};

} // namespace psycles::render

LUISA_DISABLE_DSL_ADDRESS_OF_OPERATOR(psycles::render::VolumeCoefficients)
