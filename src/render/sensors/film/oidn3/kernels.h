// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <luisa/luisa-compute.h>

namespace psycles::render::detail::oidn3 {

using Pixels = luisa::compute::Buffer<luisa::float4>;
using Words = luisa::compute::Buffer<unsigned>;
using Quads = luisa::compute::Buffer<luisa::uint4>;
using Bins = luisa::compute::Buffer<luisa::float2>;

using Conv = luisa::compute::Shader2D<Quads, Words, Quads, Pixels,
                                      luisa::uint4, luisa::uint2, luisa::uint4>;
enum class Operation { spatial, predict };
[[nodiscard]] Conv compile_conv(luisa::compute::Device &device, Operation operation,
                                const luisa::compute::ShaderOption &options = {});

struct Kernels {
    luisa::compute::Shader2D<Pixels, Bins, luisa::uint2, float> luminance;
    luisa::compute::Shader1D<Bins, unsigned> exposure;
    luisa::compute::Shader2D<Pixels, Pixels, Pixels, Pixels, Bins, Words,
                             luisa::uint4, luisa::float2> embed;
    luisa::compute::Shader2D<Words, Words, luisa::uint4> pool, add;
    luisa::compute::Shader2D<Pixels, Pixels, luisa::uint3, luisa::float2> resolve;
    luisa::compute::Shader2D<Pixels, Pixels> average;
    luisa::compute::Shader2D<Pixels, Words, Pixels, Pixels, luisa::uint2, unsigned, luisa::uint4> reconstruct;
    Conv spatial, predict;
    using Pointwise = luisa::compute::Shader2D<Quads, Words, Quads, Pixels,
                                               luisa::uint4, luisa::uint4, float>;
    Pointwise residual, final_head;
    Kernels(luisa::compute::Device &device, bool enable_cache);
};
[[nodiscard]] Kernels::Pointwise compile_pointwise(
    luisa::compute::Device &device, bool head, const luisa::compute::ShaderOption &options);
} // namespace psycles::render::detail::oidn3
