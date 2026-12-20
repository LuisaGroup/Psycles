#pragma once

#include "indexed_quad_access.h"

namespace psycles::luisa_backend::detail::indexed {

struct Closest {
    UInt instance{~0u};
    UInt block{~0u};
    UInt triangle{~0u};
    Float2 bary{luisa::make_float2(0.f)};
    Float distance{std::numeric_limits<float>::max()};
};

struct LeafBounds {
    Float3 lo;
    Float3 hi;
    UInt remap;
};

// A delta block starts with a shared base and eight packed endpoint
// pairs. The address stays within the same bindless page, including
// the optional Z stream for axes that do not fit in 64 bits.
struct LeafBlock {
    UInt base;
    UInt4 header;
};

[[nodiscard]] inline LeafBlock leaf_block(const LuisaSceneData &scene, Expr<luisa::uint> index) noexcept {
    using namespace luisa::compute;
    if (!scene.indexed_quads->has_delta_pages()) {
        return {0u, make_uint4(0u)};
    }
    static_assert(vertex_packing::leaf_points == Layout::block_size / Layout::leaf_size * 2u);
    const auto page = (index * 2u) & ~(Layout::page_size - 1u);
    const auto block = (index & (Layout::page_size / 2u - 1u)) >> (Layout::block_bits - Layout::leaf_bits);
    const auto base = page + block * vertex_packing::leaf_words;
    if (scene.indexed_quads->leaf_format == Layout::LeafFormat::adaptive) {
        // Zero is not a valid delta header. A narrow block reserves a
        // positive shift and a wide one has the escape bit set.
        const auto page_index = page >> Layout::page_bits;
        const auto bit = 1u << (page_index & 31u);
        const auto pages = scene.indexed_quads->xyz_pages;
        const auto mask = select(static_cast<unsigned>(pages), static_cast<unsigned>(pages >> 32u),
                                 page_index >= 32u);
        UInt4 header = make_uint4(0u);
        $if((mask & bit) == 0u) {
            header = read(scene, Layout::leaf_bounds, base);
        };
        return {base, header};
    }
    return {base, read(scene, Layout::leaf_bounds, base)};
}

[[nodiscard]] inline LeafBounds read_delta_leaf(const LuisaSceneData &scene, Expr<luisa::uint> local,
                                                Expr<luisa::uint> remap, const LeafBlock &group) noexcept {
    using namespace luisa::compute;
    namespace vp = vertex_packing;
    const auto &header = group.header;
    const auto pair = read(scene, Layout::leaf_bounds, group.base + 1u + local);
    UInt3 lower, upper;
    $if((header.w & vp::wide) != 0u) {
        const auto page = group.base & ~(Layout::page_size - 1u);
        const auto z = read(scene, Layout::leaf_bounds, page + (header.w ^ vp::wide) + (local >> 1u));
        const auto k = (local & 1u) << 1u;
        lower = make_uint3(pair.x, pair.y, z[k]);
        upper = make_uint3(pair.z, pair.w, z[k + 1u]);
    }
    $else {
        lower = unpack_delta_xyz(header, pair.x, pair.y);
        upper = unpack_delta_xyz(header, pair.z, pair.w);
    };
    return {make_float3(lower.x.as<float>(), lower.y.as<float>(), lower.z.as<float>()),
            make_float3(upper.x.as<float>(), upper.y.as<float>(), upper.z.as<float>()), remap};
}

[[nodiscard]] inline LeafBounds read_xyz_leaf(const LuisaSceneData &scene, Expr<luisa::uint> index,
                                              Expr<luisa::uint> remap) noexcept {
    using namespace luisa::compute;
    // Two adjacent leaves share the middle word. Each still needs exactly
    // two reads, including across a bindless page boundary. Keep the six
    // original IEEE-754 coordinates and the original triangle order.
    UInt offset = index + (index >> 1u);
    if (scene.indexed_quads->xyz_pages != 0u) {
        // Adaptive pages keep their original raw page boundaries, even
        // when all their physical payloads use the XYZ representation.
        const auto page = (index * 2u) & ~(Layout::page_size - 1u);
        offset += page >> 2u;
    }
    const auto a = read(scene, Layout::leaf_bounds, offset);
    const auto b = read(scene, Layout::leaf_bounds, offset + 1u);
    const auto odd = (index & 1u) != 0u;
    const auto lo = select(xyz(a), xyz(make_uint4(a.z, a.w, b.x, 0u)), odd);
    const auto hi = select(xyz(make_uint4(a.w, b.x, b.y, 0u)), xyz(make_uint4(b.y, b.z, b.w, 0u)), odd);
    return {lo, hi, remap};
}

[[nodiscard]] inline LeafBounds read_leaf(const LuisaSceneData &scene, Expr<luisa::uint> index,
                                          Expr<luisa::uint> payload, Expr<luisa::uint> local,
                                          const LeafBlock &group) noexcept {
    using namespace luisa::compute;
    if (!scene.indexed_quads->packed_bounds()) {
        const auto lower = read(scene, Layout::leaf_bounds, index * 2u);
        return {xyz(lower), xyz(read(scene, Layout::leaf_bounds, index * 2u + 1u)), lower.w};
    }
    const auto link = payload >> Layout::block_bits;
    const auto remap = select(0u, (link - 1u) * quad_packing::map_alignment + local * 2u + 1u,
                              link != 0u);
    if (scene.indexed_quads->leaf_format == Layout::LeafFormat::delta) {
        return read_delta_leaf(scene, local, remap, group);
    }
    if (scene.indexed_quads->leaf_format == Layout::LeafFormat::adaptive) {
        Float3 lo, hi;
        $if(group.header.w == 0u) {
            const auto box = read_xyz_leaf(scene, index, remap);
            lo = box.lo;
            hi = box.hi;
        }
        $else {
            const auto box = read_delta_leaf(scene, local, remap, group);
            lo = box.lo;
            hi = box.hi;
        };
        return {lo, hi, remap};
    }
    return read_xyz_leaf(scene, index, remap);
}

// The hardware hit is a conservative block of finite triangles. Descend in
// the original instance coordinate system without normalizing the ray. In
// particular, its interval still measures world-space distance after shear
// and non-uniform scale. The caller decides how to reduce the exact hits.
template<typename Visit>
inline void visit_block(const LuisaSceneData &scene, const Var<luisa::compute::Ray> &ray,
                        Expr<luisa::uint> base, Expr<luisa::uint> block, Visit &&visit,
                        luisa::compute::Float *closest_t = nullptr) noexcept {
    using namespace luisa::compute;
    using luisa::compute::min;
    using luisa::compute::max;
    const auto start_quad = (base - scene.indexed_quads->primitive_base) >> 1u;
    const auto first = start_quad + (block << Layout::block_bits);
    const UInt payload = scene.indexed_quads->blocks->read(first >> Layout::block_bits).y;
    const UInt count = scene.indexed_quads->packed_bounds()
        ? ((payload & (Layout::block_size - 1u)) + 1u) : payload;
    const auto origin = ray->origin();
    const auto direction = ray->direction();
    const auto parallel = direction == make_float3(0.f);
    const auto inv = 1.f / select(direction, make_float3(1.f), parallel);
    const auto limit = make_float3(std::numeric_limits<float>::max());
    const auto n = (count + (Layout::leaf_size - 1u)) >> Layout::leaf_bits;
    const auto group = leaf_block(scene, first >> Layout::leaf_bits);
    Bool stop = false;
    const auto current_max_t = [&]() noexcept -> Float {
        return closest_t ? min(ray->t_max(), *closest_t) : ray->t_max();
    };
    const auto intersect_leaf = [&](Expr<luisa::uint> start, Expr<luisa::uint> remap) noexcept {
        const auto m = min(count - start, Layout::leaf_size);
        const auto edge = [&](Expr<luisa::float3> p, Expr<luisa::float3> r) {
            return dot(cross((p - origin) + (r - origin), r - p), direction);
        };
        const auto test_quad = [&](Expr<luisa::uint> q,
                                   Expr<luisa::float3> p0, Expr<luisa::float3> p1,
                                   Expr<luisa::float3> p2, Expr<luisa::float3> p3) noexcept {
            const auto v0 = p0 - origin;
            // Signed edge functions with opposite signs on opposite
            // orientations of shared edges, including the quad diagonal.
            const auto diagonal = edge(p0, p2);
            const auto test_tri = [&](std::uint32_t k, Expr<luisa::float3> pb, Expr<luisa::float3> pc,
                                      Expr<float> u, Expr<float> v, Expr<float> w) noexcept {
                const auto det = (u + v) + w;
                const auto eps = std::numeric_limits<float>::epsilon() * abs(det);
                const auto inside = (min(u, min(v, w)) >= -eps) |
                                    (max(u, max(v, w)) <= eps);
                $if(inside & (det != 0.f)) {
                    const auto normal = cross(pb - p0, pc - p0);
                    const auto denom = dot(normal, direction);
                    const auto t = dot(normal, v0) / denom;
                    $if((denom != 0.f) & (t >= ray->t_min()) & (t <= current_max_t())) {
                        const auto bary = clamp(make_float2(u, v) / det, 0.f, 1.f);
                        visit((q - start_quad) * 2u + k,
                              t, bary, stop);
                    };
                };
            };
            test_tri(0u, p1, p2, diagonal, edge(p1, p0), edge(p2, p1));
            $if(!stop) {
                test_tri(1u, p2, p3, edge(p0, p3), -diagonal, edge(p3, p2));
            };
        };
        const auto test_indexed_quad = [&](Expr<luisa::uint> q, Expr<luisa::uint4> ids) noexcept {
            const auto p0 = vertex_position(scene, ids.x);
            const auto p1 = vertex_position(scene, ids.y);
            const auto p2 = vertex_position(scene, ids.z);
            const auto p3 = vertex_position(scene, ids.w);
            test_quad(q, p0, p1, p2, p3);
        };
        if (scene.indexed_quads->packed_indices) {
            $if((remap == 0u) & (m == Layout::leaf_size)) {
                const auto entry = scene.indexed_quads->packed_indices->read(first >> Layout::block_bits);
                const auto address = (entry.x & quad_packing::address_mask) * quad_packing::index_alignment;
                $if((entry.x & quad_packing::grid) != 0u) {
                    const auto wide = (entry.x & quad_packing::wide) != 0u;
                    const auto flip = (entry.x & quad_packing::reverse) != 0u;
                    const auto base_center = entry.y - quad_packing::history;
                    $for(ring, 2u) {
                        const auto ring_group = (start >> 2u) + ring;
                        const auto q_base = first + start + (ring << 2u);
                        const auto word_idx = address + select(ring_group, ring_group * 2u, wide);
                        const auto data = read(scene, Layout::indices, word_idx);
                        UInt4 outer, spokes;
                        $if(wide) {
                            outer = data;
                            spokes = read(scene, Layout::indices, word_idx + 1u);
                        }
                        $else {
                            outer = (data & 65535u) + base_center;
                            spokes = (data >> 16u) + base_center;
                        };
                        const auto pc = vertex_position(scene, entry.y + ring_group);
                        const auto ps0 = vertex_position(scene, spokes.x);
                        const auto ps1 = vertex_position(scene, spokes.y);
                        const auto ps2 = vertex_position(scene, spokes.z);
                        const auto ps3 = vertex_position(scene, spokes.w);
                        const auto po0 = vertex_position(scene, outer.x);
                        test_quad(q_base, po0, ps0, pc, ps3);
                        $if(!stop) {
                            const auto po_13a = vertex_position(scene, select(outer.y, outer.w, flip));
                            test_quad(q_base + 1u, select(ps0, ps3, flip), select(po_13a, pc, flip),
                                      select(ps1, ps2, flip), select(pc, po_13a, flip));
                        };
                        $if(!stop) {
                            const auto po2 = vertex_position(scene, outer.z);
                            test_quad(q_base + 2u, pc, ps1, po2, ps2);
                        };
                        $if(!stop) {
                            const auto po_13b = vertex_position(scene, select(outer.w, outer.y, flip));
                            test_quad(q_base + 3u, select(ps3, ps0, flip), select(pc, po_13b, flip),
                                      select(ps2, ps1, flip), select(po_13b, pc, flip));
                        };
                        $if(stop) { $break; };
                    };
                }
                $else {
                    $for(i, Layout::leaf_size) {
                        const auto q = first + start + i;
                        const auto ids = read(scene, Layout::indices, address + start + i);
                        test_indexed_quad(q, ids);
                        $if(stop) { $break; };
                    };
                };
            }
            $else {
                $for(i, m) {
                    UInt q = first + start + i;
                    // A permuted leaf stores absolute source quads. Both traversal
                    // and the hit payload keep using the original mesh numbering.
                    $if(remap != 0u) {
                        const auto map = read(scene, Layout::leaf_order, remap - 1u + (i >> 2u));
                        q = map[i & 3u];
                    };
                    test_indexed_quad(q, quad_indices(scene, q));
                    $if(stop) { $break; };
                };
            };
        } else {
            $for(i, m) {
                UInt q = first + start + i;
                $if(remap != 0u) {
                    const auto map = read(scene, Layout::leaf_order, remap - 1u + (i >> 2u));
                    q = map[i & 3u];
                };
                test_indexed_quad(q, read(scene, Layout::indices, q));
                $if(stop) { $break; };
            };
        }
    };
    const bool masked = scene.indexed_quads->use_leaf_mask;
    UInt pending = 0u;
    UInt first_remap = 0u;
    ArrayFloat<Layout::block_size / Layout::leaf_size> leaf_enters;
    $for(l, n) {
        const auto start = l << Layout::leaf_bits;
        const auto node = (first + start) >> Layout::leaf_bits;
        const auto [lo, hi, remap] = read_leaf(scene, node, payload, l, group);
        const auto outside = (parallel.x & ((origin.x < lo.x) | (origin.x > hi.x))) |
                             (parallel.y & ((origin.y < lo.y) | (origin.y > hi.y))) |
                             (parallel.z & ((origin.z < lo.z) | (origin.z > hi.z)));
        const auto a = (lo - origin) * inv;
        const auto b = (hi - origin) * inv;
        const auto near_t = select(select(a, b, a > b), -limit, parallel);
        const auto far_t = select(select(b, a, a > b), limit, parallel);
        const auto enter = max(ray->t_min(), max(near_t.x, max(near_t.y, near_t.z)));
        const auto exit = min(current_max_t(), min(far_t.x, min(far_t.y, far_t.z)));
        const auto active = (!outside) & (enter <= exit);
        if (masked) {
            // Collect candidate leaves before entering the much longer
            // triangle loop. Lanes hitting different leaves can then work
            // together. Only the final leaf can contain fewer than 8 quads.
            pending |= select(0u, 1u << l, active);
            if (closest_t != nullptr) { leaf_enters[l] = enter; }
            first_remap = select(first_remap, remap, l == 0u);
        } else {
            $if(active) { intersect_leaf(start, remap); };
            $if(stop) { $break; };
        }
    };
    if (masked) {
        static_assert(Layout::block_size / Layout::leaf_size <= 32u);
        static_assert(Layout::leaf_size % 4u == 0u);
        // A reordered block has contiguous uint4 map entries. Consume the
        // lowest bit first to preserve tie order and early shadow stops.
        $while(pending != 0u) {
            const UInt l = ctz(pending);
            pending &= pending - 1u;
            const auto remap = select(0u, first_remap + l * (Layout::leaf_size / 4u), first_remap != 0u);
            if (closest_t != nullptr) {
                $if(leaf_enters[l] <= current_max_t()) {
                    intersect_leaf(l << Layout::leaf_bits, remap);
                };
            } else {
                intersect_leaf(l << Layout::leaf_bits, remap);
            }
            $if(stop) { $break; };
        };
    }
}

} // namespace psycles::luisa_backend::detail::indexed
