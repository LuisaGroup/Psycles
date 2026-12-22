// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <psycles/io/illuminant_lut.h>
#include <luisa/luisa-compute.h>
#include <luisa/dsl/sugar.h>
#include <span>
#include <vector>

namespace psycles::luisa_backend::cycles_spectrum {

// No bindless allocation on the exact path. The optional volume atlas is
// used with explicit LOD 0; adjacent faces and colour spaces are disjoint.
enum class IlluminantFilter { exact, trilinear };
struct IlluminantAtlas {
    std::vector<io::LinearLightSpace> spaces;
    luisa::compute::Buffer<luisa::float4> coefficients;
    luisa::compute::Volume<float> texture;
    luisa::compute::BindlessArray sampler;
    float z_fraction{};
    IlluminantFilter filter{IlluminantFilter::exact};
    void upload(luisa::compute::Device &device, luisa::compute::Stream &stream,
                std::span<const io::LinearLightSpace> profiles,
                IlluminantFilter mode);
    // These methods record DSL operations. The offset is in float4 entries,
    // already resolved by the scene compiler, irrespective of texture mode.
    [[nodiscard]] luisa::compute::Float4 fit(
        luisa::compute::Expr<unsigned> offset, luisa::compute::Expr<luisa::float3> rgb) const noexcept;
    [[nodiscard]] luisa::compute::Float4 sample(
        luisa::compute::Expr<unsigned> offset, luisa::compute::Expr<luisa::float4> fit,
        luisa::compute::Expr<luisa::float4> lambda_nm) const noexcept;
};
} // namespace psycles::luisa_backend::cycles_spectrum
