#pragma once

#include "attribute_packing.h"
#include "triangle_packing.h"
#include <psycles/render/shaders/context/shader.h>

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

template <typename Table>
[[nodiscard]] inline auto read_table(const Table &table, Expr<luisa::uint> index) noexcept {
    if constexpr (requires { table.read(index); }) {
        return table.read(index);
    } else {
        return table->read(index);
    }
}

template <typename Directory>
[[nodiscard]] inline luisa::compute::UInt shader(const Directory &directory,
                                                  Expr<luisa::uint> prim) noexcept {
    const auto header = (prim >> triangle_packing::block_bits) * 2u;
    const auto value = read_table(directory, header + 1u);
    const auto uniform = (value & triangle_packing::inline_shader) != 0u;
    const auto offset = value + (prim & (triangle_packing::block_size - 1u));
    // A uniform block uses its header as the payload. Select the address
    // before the load so even the unused lane is in range.
    return read_table(directory, luisa::compute::select(offset, header + 1u, uniform));
}

template <typename Indices, typename Directory>
[[nodiscard]] inline UInt3 triangle(const Indices &indices,
                                    const Directory &directory,
                                    Expr<luisa::uint> prim) noexcept {
    using luisa::compute::make_uint3;
    const auto shift = (prim & 1u) << 4u;
    const auto half = [&](Expr<luisa::uint> slot) {
        const auto word = read_table(indices, slot);
        return (make_uint3(word.x, word.y, word.z) >> shift) & 65535u;
    };
    const auto address = (prim >> triangle_packing::block_bits) * 2u;
    const auto header = read_table(directory, address);
    const auto low = half(prim >> 1u);
    const auto extra = (header & triangle_packing::extended) != 0u;
    const auto pair = (prim & (triangle_packing::block_size - 1u)) >> 1u;
    const auto high = (header ^ triangle_packing::extended) + pair;
    const auto address_hi = luisa::compute::select(prim >> 1u, high, extra);
    return low + luisa::compute::select(make_uint3(header), half(address_hi) << 16u, extra);
}

template <typename Table>
[[nodiscard]] inline Float scalar(const Table &table, Expr<luisa::uint> i) noexcept {
    const auto entry =
        read_table(table, i >> attribute_packing::sign_bits).template as<luisa::uint>();
    const auto lane = i & (attribute_packing::sign_count - 1u);
    Float value;
    $if((entry & attribute_packing::sign_tag) != 0u) {
        value = luisa::compute::select(1.f, -1.f, ((entry >> lane) & 1u) != 0u);
    }
    $else { value = read_table(table, entry + lane); };
    return value;
}

template <typename Table>
[[nodiscard]] inline Float2 vector2(const Table &table,
                                    Expr<luisa::uint> i) noexcept {
    const auto entry = read_table(table, i >> 2u);
    const auto ids = entry.y.template as<luisa::uint>();
    const auto index = entry.x.template as<luisa::uint>() + ((ids >> ((i & 3u) * 8u)) & 255u);
    const auto v = read_table(table, index);
    return luisa::compute::make_float2(v.x, v.y);
}

template <typename Table>
[[nodiscard]] inline Var<abi::packed_float3> vector3(const Table &table,
                                                    Expr<luisa::uint> i) noexcept {
    const auto entry = read_table(table, i >> 3u);
    const auto ids = luisa::compute::select(entry.y.template as<luisa::uint>(),
                                            entry.z.template as<luisa::uint>(),
                                            (i & 4u) != 0u);
    const auto index = entry.x.template as<luisa::uint>() + ((ids >> ((i & 3u) * 8u)) & 255u);
    return read_table(table, index);
}

} // namespace psycles::luisa_backend::detail::packed_geometry
