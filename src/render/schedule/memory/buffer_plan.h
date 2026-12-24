#pragma once

#include <psycles/core/render_memory.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/byte_buffer.h>
#include <luisa/runtime/device.h>

#include <cstddef>
#include <cstdint>

namespace psycles::luisa_backend::detail::scheduler {

// Apply either operation to the same typed buffer list. A grow reserves
// a full replacement while the old handle can still be in use by the GPU.
struct MeasureBuffers {
  core::RenderMemoryPlan &result;

  template<typename T>
  void operator()(const luisa::compute::Buffer<T> &buffer, std::size_t count) const noexcept {
    const auto bytes = count > UINT64_MAX / sizeof(T)
                           ? UINT64_MAX : std::uint64_t{count} * sizeof(T);
    result.request(buffer ? buffer.size_bytes() : 0u, bytes);
  }

  void operator()(const luisa::compute::ByteBuffer &buffer, std::size_t bytes) const noexcept {
    result.request(buffer ? buffer.size_bytes() : 0u, bytes);
  }
};

struct ReserveBuffers {
  luisa::compute::Device &device;

  template<typename T>
  void operator()(luisa::compute::Buffer<T> &buffer, std::size_t count) const {
    if (count && (!buffer || buffer.size() < count)) {
      buffer = device.create_buffer<T>(count);
    }
  }

  void operator()(luisa::compute::ByteBuffer &buffer, std::size_t bytes) const {
    if (bytes && (!buffer || buffer.size_bytes() < bytes)) {
      buffer = device.create_byte_buffer(bytes);
    }
  }
};

} // namespace psycles::luisa_backend::detail::scheduler
