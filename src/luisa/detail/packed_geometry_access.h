#pragma once

#include "attribute_packing.h"
#include "triangle_packing.h"
#include <psycles/luisa/cycles_svm.h>

// Shared by scene-bound fetchers and the reusable interpolation callables.
// Each helper is emitted only for a table that passed its storage test.
namespace psycles::luisa_backend::detail::packed_geometry {

using luisa::compute::Buffer;
using luisa::compute::Expr;
using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::UInt3;
using luisa::compute::Var;
namespace abi = compiler::cycles_svm;

[[nodiscard]] inline luisa::compute::UInt shader(Expr<Buffer<luisa::uint>> directory,
                                                  Expr<luisa::uint> prim) noexcept {
    const auto header = (prim >> triangle_packing::block_bits) * 2u;
    const auto value = directory.read(header + 1u);
    const auto uniform = (value & triangle_packing::inline_shader) != 0u;
    const auto offset = value + (prim & (triangle_packing::block_size - 1u));
    // A uniform block uses its header as the payload. Select the address
    // before the load so even the unused lane is in range.
    return directory.read(luisa::compute::select(offset, header + 1u, uniform));
}

[[nodiscard]] inline UInt3 triangle(Expr<Buffer<abi::packed_uint3>> indices,
                                    Expr<Buffer<luisa::uint>> directory,
                                    Expr<luisa::uint> prim) noexcept {
    using luisa::compute::make_uint3;
    const auto shift = (prim & 1u) << 4u;
    const auto half = [&](Expr<luisa::uint> slot) {
        const auto word = indices.read(slot);
        return (make_uint3(word.x, word.y, word.z) >> shift) & 65535u;
    };
    const auto address = (prim >> triangle_packing::block_bits) * 2u;
    const auto header = directory.read(address);
    const auto low = half(prim >> 1u);
    const auto extra = (header & triangle_packing::extended) != 0u;
    const auto pair = (prim & (triangle_packing::block_size - 1u)) >> 1u;
    const auto high = (header ^ triangle_packing::extended) + pair;
    const auto address_hi = luisa::compute::select(prim >> 1u, high, extra);
    return low + luisa::compute::select(make_uint3(header), half(address_hi) << 16u, extra);
}

[[nodiscard]] inline Float scalar(Expr<Buffer<float>> table, Expr<luisa::uint> i) noexcept {
    const auto entry = table.read(i >> attribute_packing::sign_bits).as<luisa::uint>();
    const auto lane = i & (attribute_packing::sign_count - 1u);
    Float value;
    $if((entry & attribute_packing::sign_tag) != 0u) {
        value = luisa::compute::select(1.f, -1.f, ((entry >> lane) & 1u) != 0u);
    }
    $else { value = table.read(entry + lane); };
    return value;
}

[[nodiscard]] inline Float2 vector2(Expr<Buffer<abi::packed_float2>> table,
                                    Expr<luisa::uint> i) noexcept {
    const auto entry = table.read(i >> 2u);
    const auto ids = entry.y.as<luisa::uint>();
    const auto index = entry.x.as<luisa::uint>() + ((ids >> ((i & 3u) * 8u)) & 255u);
    const auto v = table.read(index);
    return luisa::compute::make_float2(v.x, v.y);
}

[[nodiscard]] inline Var<abi::packed_float3> vector3(Expr<Buffer<abi::packed_float3>> table,
                                                    Expr<luisa::uint> i) noexcept {
    const auto entry = table.read(i >> 3u);
    const auto ids = luisa::compute::select(entry.y.as<luisa::uint>(), entry.z.as<luisa::uint>(),
                                           (i & 4u) != 0u);
    const auto index = entry.x.as<luisa::uint>() + ((ids >> ((i & 3u) * 8u)) & 255u);
    return table.read(index);
}

} // namespace psycles::luisa_backend::detail::packed_geometry
