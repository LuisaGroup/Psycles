#pragma once

#include "indexed_quads.h"
#include "indexed_quad_packing.h"
#include "indexed_vertex_packing.h"
#include "packed_geometry_access.h"
#include <psycles/render/shaders/context/shader.h>

namespace psycles::luisa_backend::detail::indexed {

using Layout = IndexedQuads;
using luisa::compute::UInt3;
using luisa::compute::UInt4;
using luisa::compute::make_uint3;

// The choice to include the extra address space is made while building the
// kernel. Ordinary scenes keep the original direct reads and no extra buffers.
[[nodiscard]] inline UInt4 read(const LuisaSceneData &scene, Layout::Field field,
                                Expr<luisa::uint> index) noexcept {
    const auto slot = scene.indexed_quads->slot(field) + (index >> Layout::page_bits);
    return scene.heap->buffer<luisa::uint4>(slot).read(index & (Layout::page_size - 1u));
}

// Decode by source quad id in both traversal and shading. All decisions
// about whether a directory exists happen while constructing the kernel.
[[nodiscard]] inline UInt4 quad_indices(const LuisaSceneData &scene, Expr<luisa::uint> q) noexcept {
    using luisa::compute::make_uint4;
    const auto &directory = scene.indexed_quads->packed_indices;
    if (!directory) { return read(scene, Layout::indices, q); }
    const auto entry = directory->read(q >> Layout::block_bits);
    const auto address = (entry.x & quad_packing::address_mask) * quad_packing::index_alignment;
    const auto local = q & (Layout::block_size - 1u);
    UInt4 result;
    $if((entry.x & quad_packing::grid) == 0u) {
        result = read(scene, Layout::indices, address + local);
    }
    $else {
        const auto group = local >> 2u;
        const auto wide = (entry.x & quad_packing::wide) != 0u;
        const auto first = address + select(group, group * 2u, wide);
        const auto data = read(scene, Layout::indices, first);
        UInt4 outer, spokes;
        $if(wide) {
            outer = data;
            spokes = read(scene, Layout::indices, first + 1u);
        }
        $else {
            const auto base = entry.y - quad_packing::history;
            outer = (data & 65535u) + base;
            spokes = (data >> 16u) + base;
        };
        const auto flip = (entry.x & quad_packing::reverse) != 0u;
        const auto lane = select(local, 0u - local, flip) & 3u;
        // Undo the ring rotation. In particular the diagonal and winding
        // must agree with the source when shading either half of the quad.
        const auto v = make_uint4(outer[lane], spokes[lane], entry.y + group, spokes[(lane + 3u) & 3u]);
        const auto r = select(v, make_uint4(v.w, v.x, v.y, v.z), (lane & 1u) != 0u);
        result = select(r, make_uint4(r.z, r.w, r.x, r.y), (lane & 2u) != 0u);
    };
    return result;
}

[[nodiscard]] inline Float3 xyz(Expr<luisa::uint4> word) noexcept {
    return make_float3(word.x.as<float>(), word.y.as<float>(), word.z.as<float>());
}

[[nodiscard]] inline UInt3 unpack_delta_xyz(Expr<luisa::uint4> header,
                                            Expr<luisa::uint> a, Expr<luisa::uint> b) noexcept {
    namespace vp = vertex_packing;
    const auto sx = header.w & vp::shift_mask;
    const auto sz = header.w >> vp::z_shift_bits;
    const auto y = (a & ((1u << sx) - 1u)) | ((b & ((1u << sz) - 1u)) << sx);
    return make_uint3(header.x + (a >> sx), header.y + y, header.z + (b >> sz));
}

// Every page begins with fixed-stride groups. Fetch the header and main
// record without a serial directory lookup. The normal stream never needs
// to read (or decode) XYZ. Wide groups append one uncompressed axis.
[[nodiscard]] inline Float3 vertex_position(const LuisaSceneData &scene,
                                           Expr<luisa::uint> vertex) noexcept {
    namespace vp = vertex_packing;
    if (!scene.indexed_quads->packed_positions) {
        return xyz(read(scene, Layout::position_normal, vertex));
    }
    const auto slot = scene.indexed_quads->slot(Layout::position_normal) + (vertex >> Layout::page_bits);
    const auto data = scene.heap->buffer<luisa::uint4>(slot);
    const auto group = ((vertex & (Layout::page_size - 1u)) >> vp::group_bits) * vp::position_words;
    const auto local = vertex & (vp::group_size - 1u);
    const auto header = data.read(group);
    const auto pair = data.read(group + 1u + (local >> 1u));
    const auto second = (local & 1u) != 0u;
    const auto a = select(pair.x, pair.z, second);
    const auto b = select(pair.y, pair.w, second);
    UInt3 v;
    $if((header.w & vp::wide) != 0u) {
        const auto z = data.read((header.w ^ vp::wide) + (local >> 2u));
        v = make_uint3(a, b, z[local & 3u]);
    }
    $else {
        v = unpack_delta_xyz(header, a, b);
    };
    return make_float3(v.x.as<float>(), v.y.as<float>(), v.z.as<float>());
}

[[nodiscard]] inline UInt vertex_normal(const LuisaSceneData &scene,
                                        Expr<luisa::uint> vertex) noexcept {
    namespace vp = vertex_packing;
    if (!scene.indexed_quads->packed_positions) {
        return read(scene, Layout::position_normal, vertex).w;
    }
    const auto slot = scene.indexed_quads->slot(Layout::position_normal) + (vertex >> Layout::page_bits);
    const auto group = ((vertex & (Layout::page_size - 1u)) >> vp::group_bits) * vp::position_words;
    const auto word = group + vp::normal_offset + ((vertex & (vp::group_size - 1u)) >> 2u);
    const auto normals = scene.heap->buffer<luisa::uint4>(slot).read(word);
    return normals[vertex & 3u];
}

template<typename Table>
[[nodiscard]] inline UInt read_short_tail(const Table &data, Expr<luisa::uint> tag,
                                          Expr<luisa::uint> local) noexcept {
    namespace vp = vertex_packing;
    const auto first = (tag & vp::tail_mask) >> vp::tail_shift;
    const auto tail = data.read(first + (local >> 3u));
    return (tail[(local >> 1u) & 3u] >> ((local & 1u) << 4u)) & 0xffffu;
}

// Tangents and generated coordinates are distinct SVM lookups. Fetch the
// group owner alone for generated coordinates, without unpacking a tangent.
[[nodiscard]] inline UInt4 split_frame(const LuisaSceneData &scene, Expr<luisa::uint> vertex,
                                       Expr<bool> owner_only) noexcept {
    using namespace luisa::compute;
    namespace vp = vertex_packing;
    const auto slot = scene.indexed_quads->slot(Layout::tangent) + (vertex >> Layout::page_bits);
    const auto data = scene.heap->buffer<luisa::uint4>(slot);
    const auto group = ((vertex & (Layout::page_size - 1u)) >> vp::group_bits) * vp::frame_words;
    UInt4 result;
    $if(owner_only) {
        result = make_uint4(0u, 0u, 0u, data.read(group + vp::normal_offset).x);
    }
    $else {
        const auto local = vertex & (vp::group_size - 1u);
        const auto header = data.read(group);
        const auto pair = data.read(group + 1u + (local >> 1u));
        const auto second = (local & 1u) != 0u;
        const auto a = select(pair.x, pair.z, second);
        const auto b = select(pair.y, pair.w, second);
        UInt3 value;
        $if((header.w & vp::wide) != 0u) {
            const auto z = data.read((header.w ^ vp::wide) + (local >> 2u));
            value = make_uint3(a, b, z[local & 3u]);
        }
        $else {
            const auto widths = header.w & vp::width_mask;
            value = unpack_delta_xyz(make_uint4(header.x, header.y, header.z, widths), a, b);
            $if((header.w & vp::short_tail) != 0u) {
                const auto shift = (widths & vp::shift_mask) + (widths >> vp::z_shift_bits);
                value.y += read_short_tail(data, header.w, local) << shift;
            };
        };
        result = make_uint4(value.x, value.y, value.z, 0u);
    };
    return result;
}

// Both encodings use the same logical vertex page. The mixed case is
// specialized to the nonzero mask words when building the kernel.
[[nodiscard]] inline UInt4 packed_frame(const LuisaSceneData &scene, Expr<luisa::uint> vertex,
                                        Expr<bool> owner_only) noexcept {
    using namespace luisa::compute;
    const auto &layout = *scene.indexed_quads;
    const auto page = vertex >> Layout::page_bits;
    const auto xyz_record = [&] {
        const auto slot = layout.slot(Layout::tangent) + page;
        const auto local = vertex & (Layout::page_size - 1u);
        const auto group = local >> Layout::frame_group_bits;
        const auto last = (group + 1u) << Layout::frame_group_bits;
        const auto index = group + select(local, last, owner_only);
        const auto v = scene.heap->buffer<compiler::cycles_svm::packed_uint3>(slot).read(index);
        return make_uint4(v.x, v.y, v.z, v.x);
    };
    if (!layout.split_frames) { return xyz_record(); }
    const auto &mask = layout.xyz_frame_pages;
    if (std::none_of(mask.begin(), mask.end(), [](auto word) { return word != 0u; })) {
        return split_frame(scene, vertex, owner_only);
    }
    Bool use_xyz = false;
    for (auto i = 0u; i < mask.size(); ++i) {
        if (mask[i] == 0u) { continue; }
        use_xyz = use_xyz | (((page >> 5u) == i) & ((mask[i] & (1u << (page & 31u))) != 0u));
    }
    UInt4 result;
    $if(use_xyz) { result = xyz_record(); }
    $else { result = split_frame(scene, vertex, owner_only); };
    return result;
}

[[nodiscard]] inline Float2 vertex_uv(const LuisaSceneData &scene,
                                      Expr<luisa::uint> vertex) noexcept {
    namespace vp = vertex_packing;
    if (!scene.indexed_quads->packed_uv) {
        const auto st = read(scene, Layout::uv, vertex >> 1u);
        return select(make_float2(st.x.as<float>(), st.y.as<float>()),
                      make_float2(st.z.as<float>(), st.w.as<float>()), (vertex & 1u) != 0u);
    }
    const auto slot = scene.indexed_quads->slot(Layout::uv) + (vertex >> (Layout::page_bits + 1u));
    const auto data = scene.heap->buffer<luisa::uint4>(slot);
    const auto group = ((vertex & (2u * Layout::page_size - 1u)) >> vp::group_bits) * vp::uv_words;
    const auto local = vertex & (vp::group_size - 1u);
    const auto header = data.read(group);
    const auto pack = data.read(group + 1u + (local >> 2u));
    const UInt bits = pack[local & 3u];
    UInt s, t;
    $if((header.w & vp::wide) != 0u) {
        s = bits;
        const auto rest = data.read((header.w ^ vp::wide) + (local >> 2u));
        t = rest[local & 3u];
    }
    $else {
        const auto sx = header.w & vp::shift_mask;
        s = header.x + (bits >> sx);
        t = header.y + (bits & ((1u << sx) - 1u));
        if (scene.indexed_quads->split_uv) {
            $if((header.w & vp::short_tail) != 0u) {
                t += read_short_tail(data, header.w, local) << sx;
            };
        }
    };
    return make_float2(s.as<float>(), t.as<float>());
}

[[nodiscard]] inline Bool is_primitive(const LuisaSceneData &scene, Expr<luisa::uint> id) noexcept {
    const auto first = scene.indexed_quads->primitive_base;
    return (id - first) < (0x80000000u - first);
}

[[nodiscard]] inline UInt shader(const LuisaSceneData &scene, Expr<luisa::uint> prim) noexcept {
    const auto &geometry = *scene.cycles_svm->geometry;
    const auto &buffer = geometry.triangle_shader_buffer;
    UInt index = prim;
    if (scene.indexed_quads) {
        $if(is_primitive(scene, prim)) {
            index = scene.indexed_quads->blocks->read((prim - scene.indexed_quads->primitive_base) >> (Layout::block_bits + 1u)).x;
        };
    }
    if (!geometry.image.triangle_pairs) { return buffer.read(index); }
    return packed_geometry::shader(buffer, index);
}

[[nodiscard]] inline UInt3 triangle(const LuisaSceneData &scene, Expr<luisa::uint> prim) noexcept {
    const auto dense = [&]() -> UInt3 {
        const auto &geometry = *scene.cycles_svm->geometry;
        const auto &buffer = geometry.triangle_index_buffer;
        if (!geometry.image.triangle_pairs) {
            const auto v = buffer.read(prim);
            return make_uint3(v.x, v.y, v.z);
        }
        return packed_geometry::triangle(buffer, geometry.triangle_shader_buffer, prim);
    };
    if (!scene.indexed_quads) { return dense(); }
    UInt3 result;
    $if(is_primitive(scene, prim)) {
        const auto q = quad_indices(scene, (prim - scene.indexed_quads->primitive_base) >> 1u);
        const auto second = (prim & 1u) != 0u;
        result = make_uint3(q.x, select(q.y, q.z, second), select(q.z, q.w, second)) | Layout::tag;
    }
    $else { result = dense(); };
    return result;
}

[[nodiscard]] inline Float3 position(const LuisaSceneData &scene, Expr<luisa::uint> offset) noexcept {
    const auto dense = [&] {
        const auto v = scene.cycles_svm->geometry->triangle_vertex_buffer.read(offset);
        return make_float3(v.x, v.y, v.z);
    };
    if (!scene.indexed_quads) { return dense(); }
    Float3 result;
    $if((offset & Layout::tag) != 0u) {
        result = vertex_position(scene, offset ^ Layout::tag);
    }
    $else { result = dense(); };
    return result;
}

[[nodiscard]] inline Var<compiler::cycles_svm::packed_normal> normal(
    const LuisaSceneData &scene, Expr<luisa::uint> offset) noexcept {
    const auto &buffer = scene.cycles_svm->geometry->attribute_normal_buffer;
    if (!scene.indexed_quads) { return buffer.read(offset); }
    Var<compiler::cycles_svm::packed_normal> result;
    $if((offset & Layout::tag) != 0u) {
        result.value = vertex_normal(scene, offset ^ Layout::tag);
    }
    $else { result = buffer.read(offset); };
    return result;
}

} // namespace psycles::luisa_backend::detail::indexed
