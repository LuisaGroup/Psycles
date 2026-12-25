#include <psycles/core/device/vector_math.h>
#include <psycles/core/device/recording.h>

namespace psycles::core::vector_math {

using namespace luisa::compute;

Float3 normalize_or_z(Expr<luisa::float3> value,
                      Expr<luisa::float3> fallback) noexcept {
  const auto normalize_direction = device::record_once([]() noexcept {
    Callable fn{[](Float3 v, Float3 alternative) noexcept {
      const auto selected = select(alternative, v, dot(v, v) > 1.0e-20f);
      return normalize(select(make_float3(0.0f, 0.0f, 1.0f), selected,
                              dot(selected, selected) > 1.0e-20f));
    }};
    fn.set_name("normalize_or_z");
    return fn;
  });
  return normalize_direction(value, fallback);
}

} // namespace psycles::core::vector_math
