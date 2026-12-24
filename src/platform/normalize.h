#pragma once

#include <luisa/dsl/syntax.h>

namespace psycles::render::detail {

using SafeNormalizeCallable =
    luisa::compute::Callable<luisa::float3(luisa::float3, luisa::float3)>;

}// namespace psycles::render::detail
