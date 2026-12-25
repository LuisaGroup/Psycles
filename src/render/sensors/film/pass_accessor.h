#pragma once

#include <psycles/render/schedule/recording_options.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

#include <luisa/luisa-compute.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/shader.h>

namespace psycles::render::detail {

using FilmSampleVerifyShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::uint>,
    std::uint32_t,
    std::uint32_t>;

using FilmPassResolveShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<float>,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    float>;

using FilmPassResolveByteShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::ByteBuffer,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    float>;

using FilmClearShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t>;

// SPIR-V codegen gives kernel-argument ByteBuffers a direct-buffer bias
// alignment of 1, so byte-splitting stores/loads lose vectorization on Vulkan.
// Compile a typed Buffer<float> resolve pass on SPIR-V and keep the ByteBuffer
// pass on DXIL/CUDA, where it lowers to coalesced 16-byte stores. Only the
// active backend's shader is compiled; operator() yields a tiny dispatch
// proxy so callers keep the usual `resolve_pass(...).dispatch(n)` syntax.
struct FilmPassResolvePass {
    struct DispatchProxy {
        const FilmPassResolvePass *self;
        luisa::compute::BufferView<luisa::float4> combined;
        luisa::compute::BufferView<luisa::float4> normal;
        luisa::compute::BufferView<luisa::float4> albedo;
        luisa::compute::BufferView<luisa::float4> light_passes;
        luisa::compute::BufferView<luisa::float4> diagnostic_aovs;
        luisa::compute::BufferView<luisa::uint> sample_count;
        luisa::compute::BufferView<float> resolved_out;
        std::uint32_t first_pixel;
        std::uint32_t count;
        std::uint32_t pass_kind;
        std::uint32_t channels;
        float exposure;

        [[nodiscard]] luisa::unique_ptr<luisa::compute::ShaderDispatchCommand>
        dispatch(std::size_t size_x) const noexcept {
            const auto dispatch_x = static_cast<std::uint32_t>(size_x);
            if (self->typed_shader) {
                return self->typed_shader(
                    combined, normal, albedo, light_passes, diagnostic_aovs,
                    sample_count, resolved_out, first_pixel, count, pass_kind,
                    channels, exposure)
                    .dispatch(dispatch_x);
            }
            return self->byte_shader(
                combined, normal, albedo, light_passes, diagnostic_aovs,
                sample_count, luisa::compute::ByteBufferView{resolved_out},
                first_pixel, count, pass_kind, channels, exposure)
                .dispatch(dispatch_x);
        }
    };

    FilmPassResolveShader typed_shader;
    FilmPassResolveByteShader byte_shader;

    [[nodiscard]] explicit operator bool() const noexcept {
        return static_cast<bool>(typed_shader) ||
               static_cast<bool>(byte_shader);
    }

    [[nodiscard]] DispatchProxy operator()(
        luisa::compute::BufferView<luisa::float4> combined,
        luisa::compute::BufferView<luisa::float4> normal,
        luisa::compute::BufferView<luisa::float4> albedo,
        luisa::compute::BufferView<luisa::float4> light_passes,
        luisa::compute::BufferView<luisa::float4> diagnostic_aovs,
        luisa::compute::BufferView<luisa::uint> sample_count,
        luisa::compute::BufferView<float> resolved_out,
        std::uint32_t first_pixel,
        std::uint32_t count,
        std::uint32_t pass_kind,
        std::uint32_t channels,
        float exposure) const noexcept {
        return DispatchProxy{
            this, combined, normal, albedo, light_passes, diagnostic_aovs,
            sample_count, resolved_out, first_pixel, count, pass_kind,
            channels, exposure};
    }
};

struct FilmPassAccessorGpu {
    // All lanes must reach the RGB transpose barrier. The last block
    // uses count to suppress out-of-range reads and writes. Clamp to
    // D3D12's 65,535-group 1D dispatch limit; the kernel's grid-stride
    // loop resolves any remaining blocks while keeping every block full.
    static constexpr unsigned resolve_block_size = 256u;
    static constexpr std::size_t max_resolve_dispatch_threads =
        65535u * resolve_block_size;
    [[nodiscard]] static constexpr std::size_t resolve_dispatch_size(std::size_t count) noexcept {
        const auto rounded =
            (count + resolve_block_size - 1u) / resolve_block_size * resolve_block_size;
        return rounded < max_resolve_dispatch_threads ? rounded : max_resolve_dispatch_threads;
    }

    FilmSampleVerifyShader verify_sample_count;
    FilmPassResolvePass resolve_pass;
    FilmClearShader clear_film;
};

// Bound to one backend. Sessions retain the immutable compiled shaders even
// when the backend goes away. Different devices can compile concurrently.
class FilmPassCache {
    luisa::compute::Device _device;
    bool _enable_shader_cache;
    const RecordingOptions _recording;
    std::once_flag _ready;
    std::shared_ptr<const FilmPassAccessorGpu> _accessor;

public:
    explicit FilmPassCache(luisa::compute::Device &device, bool enable_shader_cache = true,
                           RecordingOptions recording = {})
        : _device{device.impl_shared()}, _enable_shader_cache{enable_shader_cache},
          _recording{recording} {}

    [[nodiscard]] std::shared_ptr<const FilmPassAccessorGpu> get();
};

}// namespace psycles::render::detail
