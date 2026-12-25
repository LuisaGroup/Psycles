#pragma once

#include <luisa/runtime/buffer.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

#include <cstdint>

namespace psycles::render::detail::scheduler {

// Compile only the types used by the selected traversal. A dispatch clears
// the active prefix of a view, leaving other slots and retained capacity alone.
template<typename T>
class BufferClear {
public:
  void compile(luisa::compute::Device &device, bool enable_cache);
  void operator()(luisa::compute::Stream &stream, luisa::compute::BufferView<T> buffer,
                  std::uint32_t count) const;

private:
  luisa::compute::Shader1D<luisa::compute::Buffer<T>, std::uint32_t> _kernel;
};

extern template class BufferClear<luisa::uint>;
extern template class BufferClear<float>;

} // namespace psycles::render::detail::scheduler
