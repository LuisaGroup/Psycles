#pragma once

#include "bsdf.h"

namespace psycles::render::surfaces {

[[nodiscard]] shaders::OrenNayarParam
oren_nayar_param(luisa::compute::Expr<luisa::float3> color,
                 luisa::compute::Expr<float> normal_view,
                 luisa::compute::Expr<float> roughness) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_diffuse_eval(const shaders::ShaderClosureCommon &closure,
                  luisa::compute::Expr<luisa::float3> wi,
                  luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_diffuse_sample(const shaders::ShaderClosureCommon &closure,
                    luisa::compute::Expr<luisa::float3> Ng,
                    luisa::compute::Expr<luisa::float3> wi,
                    luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_translucent_eval(const shaders::ShaderClosureCommon &closure,
                      luisa::compute::Expr<luisa::float3> wi,
                      luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_translucent_sample(const shaders::ShaderClosureCommon &closure,
                        luisa::compute::Expr<luisa::float3> Ng,
                        luisa::compute::Expr<luisa::float3> wi,
                        luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_oren_nayar_eval(const shaders::OrenNayarClosure &closure,
                     luisa::compute::Expr<luisa::float3> wi,
                     luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_oren_nayar_sample(const shaders::OrenNayarClosure &closure,
                       luisa::compute::Expr<luisa::float3> Ng,
                       luisa::compute::Expr<luisa::float3> wi,
                       luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_rough_translucent_eval(const shaders::OrenNayarClosure &closure,
                            luisa::compute::Expr<luisa::float3> wi,
                            luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample bsdf_rough_translucent_sample(
    const shaders::OrenNayarClosure &closure, luisa::compute::Expr<luisa::float3> Ng,
    luisa::compute::Expr<luisa::float3> wi,
    luisa::compute::Expr<luisa::float2> random) noexcept;

[[nodiscard]] BsdfEvaluation
bsdf_transparent_eval(const shaders::ShaderClosureCommon &closure,
                      luisa::compute::Expr<luisa::float3> wi,
                      luisa::compute::Expr<luisa::float3> wo) noexcept;

[[nodiscard]] BsdfSample
bsdf_transparent_sample(const shaders::ShaderClosureCommon &closure,
                        luisa::compute::Expr<luisa::float3> Ng,
                        luisa::compute::Expr<luisa::float3> wi) noexcept;

} // namespace psycles::render::surfaces
