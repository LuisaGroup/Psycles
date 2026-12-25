#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/integrators/transport/phase/distribution.h> through the Psycles::luisa target."
#endif

#include <psycles/platform/fast_math.h>
#include <psycles/core/device/directions.h>
#include <psycles/render/shaders/closures/phase.h>

#include <luisa/dsl/sugar.h>

namespace psycles::render::phase {

inline constexpr float inverse_pi = 0.31830988618379067154f;
inline constexpr float inverse_four_pi =
    0.07957747154594766788f;
inline constexpr float cube_root_two =
    1.25992104989487316477f;

struct Sample {
    luisa::compute::Float3 direction;
    luisa::compute::Float pdf;
};

[[nodiscard]] inline luisa::compute::Float
henyey_greenstein_pdf(
    luisa::compute::Float cosine,
    luisa::compute::Float anisotropy) noexcept {
    using namespace luisa::compute;
    Float result = inverse_four_pi;
    $if(abs(anisotropy) >= 1.0e-3f) {
        const auto factor =
            1.0f +
            anisotropy *
                (anisotropy - 2.0f * cosine);
        result =
            (1.0f - anisotropy * anisotropy) /
            (4.0f * pi * factor *
             sqrt(max(factor, 0.0f)));
    };
    return result;
}

[[nodiscard]] inline luisa::compute::Float
rayleigh_pdf(luisa::compute::Float cosine) noexcept {
    return (0.1875f * inverse_pi) *
           (1.0f + cosine * cosine);
}

[[nodiscard]] inline luisa::compute::Float
draine_pdf(
    luisa::compute::Float cosine,
    luisa::compute::Float anisotropy,
    luisa::compute::Float alpha) noexcept {
    using namespace luisa::compute;
    Float result = 0.0f;
    $if((abs(anisotropy) < 1.0e-3f) &
        (alpha > 0.999f)) {
        result = rayleigh_pdf(cosine);
    }
    $elif(abs(alpha) < 1.0e-3f) {
        result = henyey_greenstein_pdf(
            cosine, anisotropy);
    }
    $else {
        const auto g2 = anisotropy * anisotropy;
        const auto factor =
            1.0f + g2 -
            2.0f * anisotropy * cosine;
        result =
            ((1.0f - g2) *
             (1.0f + alpha * cosine * cosine)) /
            ((1.0f +
              alpha * (1.0f + 2.0f * g2) /
                  3.0f) *
             4.0f * pi * factor *
             sqrt(factor));
    };
    return result;
}

[[nodiscard]] inline luisa::compute::Float
fournier_forand_delta(
    luisa::compute::Float ior,
    luisa::compute::Float half_angle_sine_squared) noexcept {
    return 4.0f * half_angle_sine_squared /
           (3.0f * (ior - 1.0f) *
            (ior - 1.0f));
}

[[nodiscard]] inline luisa::compute::Float
fournier_forand_pdf_impl(
    luisa::compute::Float cosine,
    luisa::compute::Float delta,
    luisa::compute::Float delta_power,
    luisa::compute::Float exponent,
    luisa::compute::Float half_angle_sine_squared,
    luisa::compute::Float correction) noexcept {
    using namespace luisa::compute;
    const auto one_minus_delta = 1.0f - delta;
    const auto one_minus_power = 1.0f - delta_power;
    Float result = 0.0f;
    $if(abs(one_minus_delta) < 1.0e-3f) {
        result =
            exponent *
                ((exponent - 1.0f) -
                 (exponent + 1.0f) /
                     half_angle_sine_squared) /
                (8.0f * pi) +
            exponent * (exponent + 1.0f) *
                one_minus_delta *
                (2.0f * (exponent - 1.0f) -
                 (2.0f * exponent + 1.0f) /
                     half_angle_sine_squared) /
                (24.0f * pi);
    }
    $else {
        result =
            (exponent * one_minus_delta -
             one_minus_power +
             (delta * one_minus_power -
              exponent * one_minus_delta) /
                 half_angle_sine_squared) /
            (4.0f * pi *
             one_minus_delta * one_minus_delta *
             delta_power);
    };
    return result +
           correction *
               (3.0f * cosine * cosine - 1.0f);
}

[[nodiscard]] inline luisa::compute::Float
fournier_forand_pdf(
    luisa::compute::Float cosine,
    luisa::compute::Float3 coefficients) noexcept {
    using namespace luisa::compute;
    Float result = 0.0f;
    $if(abs(cosine) < 1.0f) {
        const auto half_angle_sine_squared =
            0.5f * (1.0f - cosine);
        const auto delta = fournier_forand_delta(
            coefficients.x,
            half_angle_sine_squared);
        result = fournier_forand_pdf_impl(
            cosine,
            delta,
            pow(delta, coefficients.y),
            coefficients.y,
            half_angle_sine_squared,
            coefficients.z / (16.0f * pi));
    };
    return result;
}

[[nodiscard]] inline luisa::compute::Float
evaluate(
    const Closure &closure,
    luisa::compute::Float cosine) noexcept {
    switch (closure.type) {
        case Type::henyey_greenstein:
            return henyey_greenstein_pdf(
                cosine, closure.parameters.x);
        case Type::fournier_forand:
            return fournier_forand_pdf(
                cosine, closure.parameters);
        case Type::draine:
            return draine_pdf(
                cosine,
                closure.parameters.x,
                closure.parameters.y);
        case Type::rayleigh:
            return rayleigh_pdf(cosine);
    }
    return luisa::compute::Float{0.0f};
}

[[nodiscard]] inline luisa::compute::Float3
sample_direction(
    luisa::compute::Float3 axis,
    luisa::compute::Float cosine,
    luisa::compute::Float azimuth_sample) noexcept {
    using namespace luisa::compute;
    const auto phi = 2.0f * pi * azimuth_sample;
    const auto sine =
        sqrt(max(1.0f - cosine * cosine, 0.0f));
    const auto local = make_float3(
        sine * cos(phi),
        sine * sin(phi),
        cosine);
    const auto basis =
        core::sampling::make_orthonormals(axis);
    return local.x * basis.tangent +
           local.y * basis.bitangent +
           local.z * axis;
}

[[nodiscard]] inline luisa::compute::Float
sample_henyey_greenstein_cosine(
    luisa::compute::Float anisotropy,
    luisa::compute::Float random) noexcept {
    using namespace luisa::compute;
    Float cosine =
        1.0f - 2.0f * random;
    $if(abs(anisotropy) >= 1.0e-3f) {
        const auto ratio =
            (1.0f - anisotropy * anisotropy) /
            (1.0f - anisotropy * cosine);
        cosine =
            (1.0f + anisotropy * anisotropy -
             ratio * ratio) /
            (2.0f * anisotropy);
    };
    return cosine;
}

[[nodiscard]] inline luisa::compute::Float
sample_rayleigh_cosine(
    luisa::compute::Float random) noexcept {
    using namespace luisa::compute;
    const auto a = 2.0f - 4.0f * random;
    const auto inverse_u =
        -platform::fast_math::inverse_cube_root(
            sqrt(1.0f + a * a) + a);
    return 1.0f / inverse_u - inverse_u;
}

[[nodiscard]] inline luisa::compute::Float
sample_draine_cosine(
    luisa::compute::Float anisotropy,
    luisa::compute::Float alpha,
    luisa::compute::Float random) noexcept {
    using namespace luisa::compute;
    Float cosine = 0.0f;
    $if(abs(anisotropy) < 1.0e-2f) {
        const auto inverse_alpha = 1.0f / alpha;
        const auto b2 =
            (3.0f + alpha) * inverse_alpha *
            (0.5f - random);
        const auto inverse_u =
            -platform::fast_math::inverse_cube_root(
                b2 +
                sqrt(
                    b2 * b2 +
                    inverse_alpha *
                        inverse_alpha *
                        inverse_alpha));
        cosine =
            1.0f / inverse_u -
            inverse_u / alpha;
    }
    $else {
        const auto g2 = anisotropy * anisotropy;
        const auto g3 = anisotropy * g2;
        const auto g4 = g2 * g2;
        const auto g6 = g2 * g4;
        const auto g_plus_one_squared =
            (1.0f + g2) * (1.0f + g2);
        const auto t1a = alpha * (g4 - 1.0f);
        const auto t1a3 = t1a * t1a * t1a;
        const auto t2 =
            -1296.0f * (g2 - 1.0f) *
            (alpha - alpha * g2) * t1a *
            (4.0f * g2 +
             alpha * g_plus_one_squared);
        const auto t9 =
            2.0f + g2 +
            g3 * (1.0f + 2.0f * g2) *
                (2.0f * random - 1.0f);
        const auto t3 =
            3.0f * g2 *
                (1.0f +
                 anisotropy *
                     (2.0f * random - 1.0f)) +
            alpha * t9;
        const auto t4a =
            432.0f * t1a3 + t2 +
            432.0f * alpha * (1.0f - g2) *
                t3 * t3;
        const auto t10 =
            alpha * (2.0f * g4 - g2 - g6);
        const auto t4b = 144.0f * t10;
        const auto t4 =
            t4a +
            sqrt(
                -4.0f * t4b * t4b * t4b +
                t4a * t4a);
        const auto inverse_t4_cubed =
            platform::fast_math::inverse_cube_root(t4);
        const auto t8 =
            48.0f * cube_root_two * t10;
        const auto t6 =
            (2.0f * t1a +
             t8 * inverse_t4_cubed +
             1.0f /
                 (3.0f * cube_root_two *
                  inverse_t4_cubed)) /
            (alpha * (1.0f - g2));
        const auto t5 =
            6.0f * (1.0f + g2) + t6;
        const auto t7 =
            6.0f * (1.0f + g2) -
            8.0f * t3 /
                (alpha * (g2 - 1.0f) *
                 sqrt(t5)) -
            t6;
        const auto root_difference =
            sqrt(t7) - sqrt(t5);
        cosine =
            (1.0f + g2 -
             0.25f *
                 root_difference *
                 root_difference) /
            (2.0f * anisotropy);
    };
    return cosine;
}

[[nodiscard]] inline luisa::compute::Float
sample_fournier_forand_cosine(
    luisa::compute::Float random,
    luisa::compute::Float3 coefficients) noexcept {
    using namespace luisa::compute;
    const auto ior = coefficients.x;
    const auto exponent = coefficients.y;
    const auto cdf_correction =
        coefficients.z / 8.0f;
    const auto pdf_correction =
        coefficients.z / (16.0f * pi);
    Float cosine = 0.64278760968f;
    $for(iteration, 20u) {
        const auto half_angle_sine_squared =
            0.5f * (1.0f - cosine);
        const auto delta = fournier_forand_delta(
            ior, half_angle_sine_squared);
        const auto delta_power =
            pow(delta, exponent);
        const auto one_minus_delta =
            1.0f - delta;
        const auto one_minus_power =
            1.0f - delta_power;
        Float cdf = 0.0f;
        $if(abs(one_minus_delta) < 1.0e-3f) {
            cdf =
                1.0f +
                exponent *
                    (1.0f -
                     half_angle_sine_squared) *
                    (1.0f -
                     0.5f *
                         (exponent + 1.0f) *
                         one_minus_delta);
        }
        $else {
            cdf =
                (1.0f -
                 delta_power * delta -
                 one_minus_power *
                     half_angle_sine_squared) /
                (one_minus_delta * delta_power);
        };
        cdf += cdf_correction * cosine *
               (1.0f - cosine * cosine);
        const auto pdf =
            fournier_forand_pdf_impl(
                cosine,
                delta,
                delta_power,
                exponent,
                half_angle_sine_squared,
                pdf_correction);
        auto next =
            cosine +
            (0.5f * inverse_pi) *
                (cdf - random) / pdf;
        next = select(
            next,
            max(
                lerp(cosine, 1.0f, 0.5f),
                0.99f),
            next >= 1.0f);
        const auto done =
            (abs(cosine - next) < 1.0e-6f) |
            (next == 1.0f);
        cosine = next;
        $if(done) {
            $break;
        };
    };
    return cosine;
}

[[nodiscard]] inline Sample sample(
    const Closure &closure,
    luisa::compute::Float3 axis,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    Float cosine = 0.0f;
    switch (closure.type) {
        case Type::henyey_greenstein:
            cosine =
                sample_henyey_greenstein_cosine(
                    closure.parameters.x,
                    random.x);
            break;
        case Type::fournier_forand:
            cosine =
                sample_fournier_forand_cosine(
                    random.x,
                    closure.parameters);
            break;
        case Type::draine: {
            $if((abs(closure.parameters.x) <
                 1.0e-3f) &
                (closure.parameters.y > 0.999f)) {
                cosine =
                    sample_rayleigh_cosine(
                        random.x);
            }
            $elif(abs(closure.parameters.y) <
                  1.0e-3f) {
                cosine =
                    sample_henyey_greenstein_cosine(
                        closure.parameters.x,
                        random.x);
            }
            $else {
                cosine = sample_draine_cosine(
                    closure.parameters.x,
                    closure.parameters.y,
                    random.x);
            };
            break;
        }
        case Type::rayleigh:
            cosine =
                sample_rayleigh_cosine(random.x);
            break;
    }
    return {
        .direction =
            sample_direction(
                axis, cosine, random.y),
        .pdf = evaluate(closure, cosine)};
}

[[nodiscard]] inline luisa::compute::Float evaluate(
    luisa::compute::UInt type,
    luisa::compute::Float3 parameters,
    luisa::compute::Float cosine) noexcept {
    using namespace luisa::compute;
    Float result = 0.0f;
    $if(type ==
        static_cast<std::uint32_t>(
            Type::henyey_greenstein)) {
        result = evaluate(
            Closure{
                .type = Type::henyey_greenstein,
                .parameters = parameters},
            cosine);
    }
    $elif(type ==
          static_cast<std::uint32_t>(
              Type::fournier_forand)) {
        result = evaluate(
            Closure{
                .type = Type::fournier_forand,
                .parameters = parameters},
            cosine);
    }
    $elif(type ==
          static_cast<std::uint32_t>(
              Type::draine)) {
        result = evaluate(
            Closure{
                .type = Type::draine,
                .parameters = parameters},
            cosine);
    }
    $elif(type ==
          static_cast<std::uint32_t>(
              Type::rayleigh)) {
        result = evaluate(
            Closure{
                .type = Type::rayleigh,
                .parameters = parameters},
            cosine);
    };
    return result;
}

[[nodiscard]] inline Sample sample(
    luisa::compute::UInt type,
    luisa::compute::Float3 parameters,
    luisa::compute::Float3 axis,
    luisa::compute::Float2 random) noexcept {
    using namespace luisa::compute;
    Float3 direction = axis;
    Float pdf = 0.0f;
    const auto assign =
        [&](Type static_type) noexcept {
            const auto result = sample(
                Closure{
                    .type = static_type,
                    .parameters = parameters},
                axis,
                random);
            direction = result.direction;
            pdf = result.pdf;
        };
    $if(type ==
        static_cast<std::uint32_t>(
            Type::henyey_greenstein)) {
        assign(Type::henyey_greenstein);
    }
    $elif(type ==
          static_cast<std::uint32_t>(
              Type::fournier_forand)) {
        assign(Type::fournier_forand);
    }
    $elif(type ==
          static_cast<std::uint32_t>(
              Type::draine)) {
        assign(Type::draine);
    }
    $elif(type ==
          static_cast<std::uint32_t>(
              Type::rayleigh)) {
        assign(Type::rayleigh);
    };
    return {
        .direction = direction,
        .pdf = pdf};
}

[[nodiscard]] inline luisa::compute::Float sampled_roughness(
    luisa::compute::UInt type,
    luisa::compute::Float3 parameters) noexcept {
    using namespace luisa::compute;
    Float anisotropy = 0.0f;
    $if(type ==
            static_cast<std::uint32_t>(
                Type::fournier_forand)) {
        anisotropy = 1.0f;
    }
    $elif((type ==
           static_cast<std::uint32_t>(
               Type::henyey_greenstein)) |
          (type ==
           static_cast<std::uint32_t>(
               Type::draine))) {
        anisotropy = parameters.x;
    };
    return 1.0f - abs(anisotropy);
}

}// namespace psycles::render::phase
