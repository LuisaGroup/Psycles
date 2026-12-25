#pragma once

#include <psycles/platform/device_types.h>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/rtx/accel.h>
#include <luisa/dsl/rtx/hit.h>
#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/rtx/ray_query.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/mesh.h>
#include <luisa/runtime/rtx/procedural_primitive.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace psycles::platform::bindings {

using namespace device_types;

using luisa::compute::Accel;
using luisa::compute::AccelVar;
using luisa::compute::BindlessArray;
using luisa::compute::BindlessVar;
using luisa::compute::Buffer;
using luisa::compute::BufferFloat;
using luisa::compute::BufferFloat3;
using luisa::compute::BufferFloat4;
using luisa::compute::BufferUInt;
using luisa::compute::Callable;
using luisa::compute::cast;
using luisa::compute::clamp;
using luisa::compute::cross;
using luisa::compute::def;
using luisa::compute::dispatch_id;
using luisa::compute::dispatch_x;
using luisa::compute::dot;
using luisa::compute::Image;
using luisa::compute::ImageFloat;
using luisa::compute::Int;
using luisa::compute::inverse;
using luisa::compute::Kernel1D;
using luisa::compute::Kernel2D;
using luisa::compute::length_squared;
using luisa::compute::make_float4x4;
using luisa::compute::make_ray;
using luisa::compute::make_uint2;
using luisa::compute::max;
using luisa::compute::Mesh;
using luisa::compute::min;
using luisa::compute::normalize;
using luisa::compute::offset_ray_origin;
using luisa::compute::ProceduralPrimitive;
using luisa::compute::select;
using luisa::compute::set_block_size;
using luisa::compute::Shader1D;
using luisa::compute::Stream;
using luisa::compute::synchronize;
using luisa::compute::transpose;
using luisa::compute::Triangle;
using luisa::compute::triangle_interpolate;
using luisa::compute::UInt2;
using luisa::compute::Var;

}// namespace psycles::platform::bindings
