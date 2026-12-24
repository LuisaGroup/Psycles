#pragma once

#include <luisa/dsl/syntax.h>

namespace psycles::luisa_backend::detail {

using SafeNormalizeCallable =
    luisa::compute::Callable<luisa::float3(luisa::float3, luisa::float3)>;

}// namespace psycles::luisa_backend::detail
