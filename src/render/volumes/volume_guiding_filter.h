#pragma once

#include <cstdint>

#include <luisa/luisa-compute.h>

namespace psycles::luisa_backend::detail {

// Diagnostic for measuring pixel/sample scheduling independently of Cycles'
// online optical-depth proposal. Selected when the session shaders are built.
[[nodiscard]] bool use_epoch_optical_depth_diagnostic() noexcept;

// SPIR-V codegen assigns kernel-argument ByteBuffers a direct-buffer bias
// alignment of 1, so byte-addressed stores/loads degrade to unaligned
// byte-splitting accesses on Vulkan. DXIL/CUDA keep the ByteBuffer variants so
// the pair of RGBE words still lowers to one 64-bit uint2 access; SPIR-V uses
// typed Buffer<uint> variants instead.
using VolumeGuidingFilterXShader =
    luisa::compute::Shader2D<
        luisa::compute::Buffer<luisa::float4>,
        luisa::compute::Buffer<luisa::uint>,
        luisa::compute::ByteBuffer,
        std::uint32_t>;

using VolumeGuidingFilterXTypedShader =
    luisa::compute::Shader2D<
        luisa::compute::Buffer<luisa::float4>,
        luisa::compute::Buffer<luisa::uint>,
        luisa::compute::Buffer<luisa::uint>,
        std::uint32_t>;

using VolumeGuidingFilterYShader =
    luisa::compute::Shader2D<
        luisa::compute::ByteBuffer,
        luisa::compute::ByteBuffer,
        std::uint32_t,
        std::uint32_t>;

using VolumeGuidingFilterYTypedShader =
    luisa::compute::Shader2D<
        luisa::compute::Buffer<luisa::uint>,
        luisa::compute::Buffer<luisa::uint>,
        std::uint32_t,
        std::uint32_t>;

// Host-stage component which records Cycles' two-pass VSPG Gaussian filter.
// X writes quantized RGBE values to a private intermediate buffer; Y reads
// that immutable image, so every output pixel can be dispatched independently
// without the in-place ring buffer required by Cycles' CPU implementation.
class VolumeGuidingFilter final {

  private:
    VolumeGuidingFilterXShader _filter_x;
    VolumeGuidingFilterXTypedShader _filter_x_typed;
    VolumeGuidingFilterYShader _filter_y;
    VolumeGuidingFilterYTypedShader _filter_y_typed;

  public:
    explicit VolumeGuidingFilter(
        luisa::compute::Device &device);

    void dispatch(
        luisa::compute::Stream &stream,
        const luisa::compute::Buffer<luisa::float4> &raw,
        const luisa::compute::Buffer<luisa::uint> &sample_count,
        const luisa::compute::Buffer<luisa::uint> &intermediate,
        const luisa::compute::Buffer<luisa::uint> &denoised,
        std::uint32_t width,
        std::uint32_t height) const;
};

}// namespace psycles::luisa_backend::detail
