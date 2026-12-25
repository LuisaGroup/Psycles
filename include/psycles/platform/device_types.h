#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/platform/device_types.h> through the Psycles::luisa target."
#endif

#include <luisa/dsl/syntax.h>

namespace psycles::platform::device_types {

using luisa::compute::Bool;
using luisa::compute::Expr;
using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::Float3;
using luisa::compute::Float4;
using luisa::compute::UInt;
using luisa::compute::ULong;
using luisa::compute::make_float2;
using luisa::compute::make_float3;
using luisa::compute::make_float4;

} // namespace psycles::platform::device_types
