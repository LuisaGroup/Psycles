#pragma once

#include <psycles/platform/cost_model.h>

#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/device.h>

#include <string_view>

namespace psycles::luisa_backend::detail::vt_clear {

// A histogram may cover more than one portable 1D dispatch. Keep
// dispatch dimensions legal and let each lane advance by the grid size.
inline constexpr luisa::uint clear_block_size = 256u;
inline constexpr luisa::uint clear_max_groups = 65535u;
template<typename Shader, typename T>
inline auto dispatch(Shader &shader, luisa::compute::Buffer<T> &buffer, luisa::uint count) noexcept {
  const auto lanes = count < clear_block_size * clear_max_groups
                         ? count : clear_block_size * clear_max_groups;
  return shader(buffer, count).dispatch(lanes);
}

template<typename T = luisa::uint>
inline auto compile(luisa::compute::Device &device,
                    std::string_view kernel_name = "vt_clear_buffer") {
  using namespace luisa::compute;
  return device.compile<1>(
      [](BufferVar<T> buf, UInt count) noexcept {
        set_block_size(clear_block_size, 1u, 1u);
        UInt x = dispatch_x();
        const UInt stride = dispatch_size().x;
        $while(x < count) {
          buf.write(x, T{});
          // Compare the remaining distance before adding to avoid wraparound.
          $if(count - x <= stride) { $break; };
          x += stride;
        };
      },
      make_cost_model_option(device, kernel_name));
}

}// namespace psycles::luisa_backend::detail::vt_clear
