#pragma once

#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail::bidir {

using namespace luisa::compute;

[[nodiscard]] inline Float3 safe_normalize(Float3 v,
                                           Float3 fallback = make_float3(0.0f, 0.0f, 1.0f)) noexcept {
  const Float len2 = dot(v, v);
  return select(fallback, v * rsqrt(max(len2, 1.0e-30f)), len2 > 1.0e-20f);
}

} // namespace psycles::luisa_backend::detail::bidir
