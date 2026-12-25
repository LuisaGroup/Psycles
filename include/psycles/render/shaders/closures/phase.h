#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/shaders/closures/phase.h> through the Psycles::luisa target."
#endif

#include <psycles/platform/fast_math.h>
#include <psycles/compiler/svm/types.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::phase {

inline constexpr float pi = 3.14159265358979323846f;

enum class Type : std::uint32_t {
    henyey_greenstein = compiler::svm::CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID,
    fournier_forand = compiler::svm::CLOSURE_VOLUME_FOURNIER_FORAND_ID,
    draine = compiler::svm::CLOSURE_VOLUME_DRAINE_ID,
    rayleigh = compiler::svm::CLOSURE_VOLUME_RAYLEIGH_ID
};

[[nodiscard]] inline luisa::compute::Bool is_scatter(luisa::compute::Expr<std::uint32_t> type) noexcept {
    using namespace luisa::compute;
    return (type >= static_cast<unsigned>(compiler::svm::CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID)) &
           (type <= static_cast<unsigned>(compiler::svm::CLOSURE_VOLUME_DRAINE_ID));
}

struct Closure {
    Type type{Type::henyey_greenstein};
    luisa::compute::Float3 parameters;
};

struct MieParameters {
    luisa::compute::Float henyey_greenstein_g;
    luisa::compute::Float draine_g;
    luisa::compute::Float draine_alpha;
    luisa::compute::Float draine_weight;
};

[[nodiscard]] inline luisa::compute::Float
clamp_anisotropy(luisa::compute::Float anisotropy) noexcept {
    using namespace luisa::compute;
    return sign(anisotropy) *
           min(abs(anisotropy), 1.0f - 1.0e-3f);
}

[[nodiscard]] inline Closure henyey_greenstein(
    luisa::compute::Float anisotropy) noexcept {
    using namespace luisa::compute;
    return {
        .type = Type::henyey_greenstein,
        .parameters = make_float3(
            clamp_anisotropy(anisotropy),
            0.0f,
            0.0f)};
}

[[nodiscard]] inline Closure rayleigh() noexcept {
    using namespace luisa::compute;
    return {
        .type = Type::rayleigh,
        .parameters = make_float3(0.0f)};
}

[[nodiscard]] inline Closure draine(
    luisa::compute::Float anisotropy,
    luisa::compute::Float alpha) noexcept {
    using namespace luisa::compute;
    return {
        .type = Type::draine,
        .parameters = make_float3(
            clamp_anisotropy(anisotropy),
            alpha,
            0.0f)};
}

[[nodiscard]] inline luisa::compute::Float3
fournier_forand_coefficients(
    luisa::compute::Float backscatter,
    luisa::compute::Float ior) noexcept {
    using namespace luisa::compute;
    backscatter =
        min(abs(backscatter), 0.5f - 1.0e-3f);
    ior = max(ior, 1.0f + 1.0e-3f);
    const auto ior_difference = ior - 1.0f;
    const auto delta_90 =
        2.0f /
        (3.0f * ior_difference * ior_difference);
    const auto delta_180 =
        4.0f /
        (3.0f * ior_difference * ior_difference);
    const auto exponent =
        -log(
            2.0f * backscatter *
                    (delta_90 - 1.0f) +
                1.0f) /
        log(delta_90);
    return make_float3(
        ior,
        exponent,
        (pow(delta_180, -exponent) - 1.0f) /
            (delta_180 - 1.0f));
}

[[nodiscard]] inline Closure fournier_forand(
    luisa::compute::Float backscatter,
    luisa::compute::Float ior) noexcept {
    return {
        .type = Type::fournier_forand,
        .parameters =
            fournier_forand_coefficients(
                backscatter, ior)};
}

[[nodiscard]] inline MieParameters mie_parameters(
    luisa::compute::Float diameter) noexcept {
    using namespace luisa::compute;
    diameter = max(diameter, 0.0f);
    Float henyey_greenstein_g = 0.0f;
    Float draine_g = 0.0f;
    Float draine_alpha = 0.0f;
    Float draine_weight = 0.0f;
    $if(diameter <= 0.1f) {
        henyey_greenstein_g =
            13.8f * diameter * diameter;
        draine_g =
            1.1456f * diameter *
            platform::fast_math::sine(
                9.29044f * diameter);
        draine_alpha = 250.0f;
        draine_weight =
            0.252977f -
            312.983f * pow(diameter, 4.3f);
    }
    $elif(diameter < 1.5f) {
        const auto logarithm =
            platform::fast_math::log(diameter);
        henyey_greenstein_g =
            0.862f -
            0.143f * logarithm * logarithm;
        const auto a =
            (logarithm - 0.238604f) *
            (logarithm + 1.00667f);
        const auto b =
            0.507522f -
            0.15677f * logarithm;
        const auto c =
            1.19692f *
                platform::fast_math::cosine(a / b) +
            1.37932f * logarithm +
            0.0625835f;
        draine_g =
            0.379685f *
                platform::fast_math::cosine(c) +
            0.344213f;
        draine_alpha = 250.0f;
        draine_weight =
            0.146209f *
                platform::fast_math::cosine(
                    3.38707f * logarithm +
                    2.11193f) +
            0.316072f +
            0.0778917f * logarithm;
    }
    $elif(diameter < 5.0f) {
        const auto logarithm =
            platform::fast_math::log(diameter);
        const auto log_logarithm =
            platform::fast_math::log(logarithm);
        henyey_greenstein_g =
            0.0604931f * log_logarithm +
            0.940256f;
        draine_g =
            0.500411f -
            0.081287f /
                (-2.0f * logarithm +
                 platform::fast_math::tangent(
                     logarithm) +
                 1.27551f);
        draine_alpha =
            7.30354f * logarithm +
            6.31675f;
        const auto temporary =
            platform::fast_math::cosine(
                5.68947f *
                (log_logarithm - 0.0292149f));
        draine_weight =
            0.026914f *
                (logarithm - temporary) +
            0.3764f;
    }
    $else {
        henyey_greenstein_g =
            platform::fast_math::exp(
                -0.0990567f /
                (diameter - 1.67154f));
        draine_g =
            platform::fast_math::exp(
                -2.20679f /
                    (diameter + 3.91029f) -
                0.428934f);
        draine_alpha =
            platform::fast_math::exp(
                3.62489f -
                8.29288f /
                    (diameter + 5.52825f));
        draine_weight =
            platform::fast_math::exp(
                -0.599085f /
                    (diameter - 0.641583f) -
                0.665888f);
    };
    return {
        .henyey_greenstein_g =
            henyey_greenstein_g,
        .draine_g = draine_g,
        .draine_alpha = draine_alpha,
        .draine_weight = draine_weight};
}

}// namespace psycles::render::phase
