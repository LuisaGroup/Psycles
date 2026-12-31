#include "buffer_clear.h"

#include <luisa/luisa-compute.h>

#include <type_traits>

namespace psycles::render::detail::scheduler {

using namespace luisa::compute;

template<typename T>
void BufferClear<T>::compile(Device &device, bool enable_cache) {
  constexpr bool counter = std::is_same_v<T, luisa::uint>;
  Kernel1D clear = [](BufferVar<T> buffer, UInt count) noexcept {
    set_block_size(counter ? 64u : 128u);
    const UInt id = dispatch_x();
    $if(id < count) { buffer.write(id, T{}); };
  };
  clear.function()->set_name(counter ? "buffer_clear_u32" : "buffer_clear_f32");
  _kernel = device.compile(clear, ShaderOption{.enable_cache = enable_cache});
}

template<typename T>
void BufferClear<T>::operator()(Stream &stream, BufferView<T> buffer, std::uint32_t count) const {
  if (count == 0u) { return; }
  LUISA_ASSERT(count <= buffer.size(), "Cannot clear {} elements in a view of size {}.", count, buffer.size());
  stream << _kernel(buffer, count).dispatch(count);
}

template class BufferClear<luisa::uint>;
template class BufferClear<float>;

} // namespace psycles::render::detail::scheduler
