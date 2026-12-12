#include "catmull_clark_subdiv.h"

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace psycles::frontend_usd {
namespace {

constexpr std::uint32_t kInvalidIdx = ~std::uint32_t{0u};
constexpr float kPi = 3.14159265358979323846f;

[[nodiscard]] Vec3f add3(Vec3f a, Vec3f b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

[[nodiscard]] Vec3f sub3(Vec3f a, Vec3f b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

[[nodiscard]] Vec3f mul3(Vec3f a, float s) noexcept {
    return {a.x * s, a.y * s, a.z * s};
}

[[nodiscard]] float dot3(Vec3f a, Vec3f b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

[[nodiscard]] Vec3f cross3(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}

[[nodiscard]] Vec3f lerp3(Vec3f a, Vec3f b, float t) noexcept {
    return add3(mul3(a, 1.0f - t), mul3(b, t));
}

[[nodiscard]] Vec2f lerp2(Vec2f a, Vec2f b, float t) noexcept {
    return {a.x * (1.0f - t) + b.x * t, a.y * (1.0f - t) + b.y * t};
}

[[nodiscard]] Vec3f normalize_or(Vec3f v, Vec3f fallback = {0.0f, 0.0f, 1.0f}) noexcept {
    const float len2 = dot3(v, v);
    if (len2 <= 1.0e-20f || !std::isfinite(len2)) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(len2);
    return {v.x * inv, v.y * inv, v.z * inv};
}

[[nodiscard]] std::uint64_t make_edge_key(std::uint32_t a, std::uint32_t b) noexcept {
    const std::uint32_t lo = std::min(a, b);
    const std::uint32_t hi = std::max(a, b);
    return (static_cast<std::uint64_t>(lo) << 32u) | static_cast<std::uint64_t>(hi);
}

enum class BoundaryMode : std::uint8_t {
    none,
    edge_only,
    edge_and_corner
};

[[nodiscard]] BoundaryMode parse_boundary_mode(std::string_view sv) noexcept {
    if (sv == "none") return BoundaryMode::none;
    if (sv == "edgeOnly") return BoundaryMode::edge_only;
    return BoundaryMode::edge_and_corner;
}

struct EdgeRecord {
    std::uint32_t v0{};
    std::uint32_t v1{};
    std::uint32_t f0{kInvalidIdx};
    std::uint32_t f1{kInvalidIdx};
    std::uint8_t inc_count{0u};
    float sharpness{0.0f};
};

struct MeshState {
    std::vector<Vec3f> positions;
    std::vector<std::uint32_t> face_vertex_counts;
    std::vector<std::uint32_t> face_vertex_indices;
    std::vector<std::uint32_t> face_offsets;
    std::vector<std::uint32_t> face_ptex_ids;
    std::vector<std::array<float, 4u>> face_ptex_uv_bounds;
    std::vector<std::uint32_t> face_source_indices;
    std::vector<Vec2f> corner_uvs;
    std::vector<float> vertex_corner_sharpness;
    std::unordered_map<std::uint64_t, float> edge_sharpness;
    bool has_uvs{false};
};

struct BuiltTopology {
    std::vector<EdgeRecord> edges;
    std::unordered_map<std::uint64_t, std::uint32_t> edge_map;
    std::vector<std::uint32_t> face_edges;
    // CSR of incident corners per vertex: (face_idx, local_corner_idx)
    std::vector<std::uint32_t> vert_corner_offsets;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> vert_corners;
    // CSR of incident edge IDs per vertex (deduplicated per canonical undirected edge)
    std::vector<std::uint32_t> vert_edge_offsets;
    std::vector<std::uint32_t> vert_edges;
};

[[nodiscard]] BuiltTopology build_topology(const MeshState &m) {
    BuiltTopology top;
    const std::size_t n_verts = m.positions.size();
    const std::size_t n_faces = m.face_vertex_counts.size();
    top.face_edges.resize(m.face_vertex_indices.size(), kInvalidIdx);
    top.edge_map.reserve(m.face_vertex_indices.size());
    top.edges.reserve(m.face_vertex_indices.size());

    std::vector<std::uint32_t> v_corner_counts(n_verts, 0u);
    std::vector<std::uint32_t> v_edge_counts(n_verts, 0u);

    for (std::uint32_t f = 0u; f < static_cast<std::uint32_t>(n_faces); ++f) {
        const std::uint32_t off = m.face_offsets[f];
        const std::uint32_t vc = m.face_vertex_counts[f];
        for (std::uint32_t k = 0u; k < vc; ++k) {
            const std::uint32_t a = m.face_vertex_indices[off + k];
            const std::uint32_t b = m.face_vertex_indices[off + ((k + 1u) % vc)];
            if (a < n_verts) {
                ++v_corner_counts[a];
            }
            const std::uint64_t key = make_edge_key(a, b);
            auto [it, inserted] = top.edge_map.try_emplace(
                key, static_cast<std::uint32_t>(top.edges.size()));
            if (inserted) {
                EdgeRecord er;
                er.v0 = std::min(a, b);
                er.v1 = std::max(a, b);
                if (const auto sit = m.edge_sharpness.find(key);
                    sit != m.edge_sharpness.end()) {
                    er.sharpness = sit->second;
                }
                top.edges.push_back(er);
                if (er.v0 < n_verts) ++v_edge_counts[er.v0];
                if (er.v1 < n_verts && er.v1 != er.v0) ++v_edge_counts[er.v1];
            }
            const std::uint32_t eid = it->second;
            EdgeRecord &er = top.edges[eid];
            if (er.inc_count == 0u) {
                er.f0 = f;
            } else if (er.inc_count == 1u) {
                er.f1 = f;
            }
            if (er.inc_count < 255u) {
                ++er.inc_count;
            }
            top.face_edges[off + k] = eid;
        }
    }

    top.vert_corner_offsets.assign(n_verts + 1u, 0u);
    for (std::size_t v = 0u; v < n_verts; ++v) {
        top.vert_corner_offsets[v + 1u] =
            top.vert_corner_offsets[v] + v_corner_counts[v];
    }
    top.vert_corners.resize(top.vert_corner_offsets.back());
    std::vector<std::uint32_t> write_pos = top.vert_corner_offsets;
    for (std::uint32_t f = 0u; f < static_cast<std::uint32_t>(n_faces); ++f) {
        const std::uint32_t off = m.face_offsets[f];
        const std::uint32_t vc = m.face_vertex_counts[f];
        for (std::uint32_t k = 0u; k < vc; ++k) {
            const std::uint32_t v = m.face_vertex_indices[off + k];
            if (v < n_verts) {
                top.vert_corners[write_pos[v]++] = {f, k};
            }
        }
    }

    top.vert_edge_offsets.assign(n_verts + 1u, 0u);
    for (std::size_t v = 0u; v < n_verts; ++v) {
        top.vert_edge_offsets[v + 1u] =
            top.vert_edge_offsets[v] + v_edge_counts[v];
    }
    top.vert_edges.resize(top.vert_edge_offsets.back());
    write_pos = top.vert_edge_offsets;
    for (std::uint32_t eid = 0u; eid < static_cast<std::uint32_t>(top.edges.size()); ++eid) {
        const EdgeRecord &er = top.edges[eid];
        if (er.v0 < n_verts) {
            top.vert_edges[write_pos[er.v0]++] = eid;
        }
        if (er.v1 < n_verts && er.v1 != er.v0) {
            top.vert_edges[write_pos[er.v1]++] = eid;
        }
    }
    return top;
}

[[nodiscard]] Vec3f compute_face_geometric_normal(
    const MeshState &m,
    std::uint32_t face_idx,
    bool is_left_handed) noexcept {
    const std::uint32_t off = m.face_offsets[face_idx];
    const std::uint32_t vc = m.face_vertex_counts[face_idx];
    if (vc < 3u) return {0.0f, 0.0f, 1.0f};
    // Newell polygon normal for robust non-planar quad handling.
    Vec3f n{0.0f, 0.0f, 0.0f};
    for (std::uint32_t k = 0u; k < vc; ++k) {
        const Vec3f p0 = m.positions[m.face_vertex_indices[off + k]];
        const Vec3f p1 = m.positions[m.face_vertex_indices[off + ((k + 1u) % vc)]];
        n.x += (p0.y - p1.y) * (p0.z + p1.z);
        n.y += (p0.z - p1.z) * (p0.x + p1.x);
        n.z += (p0.x - p1.x) * (p0.y + p1.y);
    }
    if (is_left_handed) {
        n = mul3(n, -1.0f);
    }
    return normalize_or(n, {0.0f, 0.0f, 1.0f});
}

[[nodiscard]] MeshState run_subdivision_step(
    const MeshState &src,
    BoundaryMode bmode) {
    const BuiltTopology top = build_topology(src);
    const std::size_t n_verts = src.positions.size();
    const std::size_t n_faces = src.face_vertex_counts.size();
    const std::size_t n_edges = top.edges.size();

    // 1. Face points
    std::vector<Vec3f> face_pts(n_faces, Vec3f{});
    for (std::size_t f = 0u; f < n_faces; ++f) {
        const std::uint32_t off = src.face_offsets[f];
        const std::uint32_t vc = src.face_vertex_counts[f];
        if (vc == 0u) continue;
        Vec3f sum{0.0f, 0.0f, 0.0f};
        for (std::uint32_t k = 0u; k < vc; ++k) {
            sum = add3(sum, src.positions[src.face_vertex_indices[off + k]]);
        }
        face_pts[f] = mul3(sum, 1.0f / static_cast<float>(vc));
    }

    // 2. Edge points
    std::vector<Vec3f> edge_pts(n_edges, Vec3f{});
    std::vector<float> next_edge_sharp(n_edges, 0.0f);
    for (std::size_t e = 0u; e < n_edges; ++e) {
        const EdgeRecord &er = top.edges[e];
        const Vec3f sharp_pt =
            mul3(add3(src.positions[er.v0], src.positions[er.v1]), 0.5f);
        if (er.inc_count != 2u || er.f0 >= n_faces || er.f1 >= n_faces ||
            er.sharpness >= 1.0f) {
            edge_pts[e] = sharp_pt;
        } else {
            const Vec3f smooth_pt = mul3(
                add3(add3(src.positions[er.v0], src.positions[er.v1]),
                     add3(face_pts[er.f0], face_pts[er.f1])),
                0.25f);
            edge_pts[e] = (er.sharpness > 0.0f)
                              ? lerp3(smooth_pt, sharp_pt, er.sharpness)
                              : smooth_pt;
        }
        if (er.sharpness >= 10.0f) {
            next_edge_sharp[e] = er.sharpness;
        } else if (er.sharpness > 0.0f) {
            next_edge_sharp[e] = std::max(0.0f, er.sharpness - 1.0f);
        }
    }

    // 3. Vertex points
    std::vector<Vec3f> vert_pts(n_verts, Vec3f{});
    for (std::size_t v = 0u; v < n_verts; ++v) {
        const Vec3f p_v = src.positions[v];
        const std::uint32_t c_beg = top.vert_corner_offsets[v];
        const std::uint32_t c_end = top.vert_corner_offsets[v + 1u];
        const std::uint32_t e_beg = top.vert_edge_offsets[v];
        const std::uint32_t e_end = top.vert_edge_offsets[v + 1u];
        const std::uint32_t n_inc_faces = c_end - c_beg;
        const std::uint32_t n_inc_edges = e_end - e_beg;

        if (n_inc_faces == 0u || n_inc_edges == 0u) {
            vert_pts[v] = p_v;
            continue;
        }

        const float corner_s =
            (v < src.vertex_corner_sharpness.size()) ? src.vertex_corner_sharpness[v] : 0.0f;

        std::uint32_t boundary_count = 0u;
        std::array<std::uint32_t, 4u> boundary_other{};
        std::uint32_t crease_count = 0u;
        std::array<std::uint32_t, 4u> crease_other{};
        std::array<float, 4u> crease_vals{};

        for (std::uint32_t ei = e_beg; ei < e_end; ++ei) {
            const EdgeRecord &er = top.edges[top.vert_edges[ei]];
            const std::uint32_t other = (er.v0 == v) ? er.v1 : er.v0;
            if (er.inc_count != 2u) {
                if (boundary_count < 4u) {
                    boundary_other[boundary_count] = other;
                }
                ++boundary_count;
            }
            if (er.sharpness > 0.0f) {
                if (crease_count < 4u) {
                    crease_other[crease_count] = other;
                    crease_vals[crease_count] = er.sharpness;
                }
                ++crease_count;
            }
        }

        const bool is_boundary = (boundary_count > 0u);
        if (is_boundary) {
            if (bmode == BoundaryMode::none || boundary_count != 2u ||
                (bmode == BoundaryMode::edge_and_corner && n_inc_faces == 1u) ||
                corner_s >= 1.0f || crease_count > 0u) {
                vert_pts[v] = p_v;
            } else {
                const Vec3f b_pt = mul3(
                    add3(add3(src.positions[boundary_other[0u]],
                              src.positions[boundary_other[1u]]),
                         mul3(p_v, 6.0f)),
                    1.0f / 8.0f);
                vert_pts[v] = (corner_s > 0.0f) ? lerp3(b_pt, p_v, corner_s) : b_pt;
            }
            continue;
        }

        // Non-boundary interior vertex
        Vec3f smooth_pt = p_v;
        if (n_inc_faces == n_inc_edges && n_inc_faces >= 3u) {
            Vec3f f_sum{0.0f, 0.0f, 0.0f};
            for (std::uint32_t ci = c_beg; ci < c_end; ++ci) {
                f_sum = add3(f_sum, face_pts[top.vert_corners[ci].first]);
            }
            Vec3f r_sum{0.0f, 0.0f, 0.0f};
            for (std::uint32_t ei = e_beg; ei < e_end; ++ei) {
                const EdgeRecord &er = top.edges[top.vert_edges[ei]];
                r_sum = add3(
                    r_sum,
                    mul3(add3(src.positions[er.v0], src.positions[er.v1]), 0.5f));
            }
            const float n_f = static_cast<float>(n_inc_faces);
            const Vec3f f_avg = mul3(f_sum, 1.0f / n_f);
            const Vec3f r_avg = mul3(r_sum, 1.0f / n_f);
            smooth_pt = mul3(
                add3(add3(f_avg, mul3(r_avg, 2.0f)), mul3(p_v, n_f - 3.0f)),
                1.0f / n_f);
        }

        if (corner_s >= 1.0f || crease_count >= 3u) {
            vert_pts[v] = p_v;
        } else if (crease_count == 2u) {
            const float s_avg = 0.5f * (crease_vals[0u] + crease_vals[1u]);
            const Vec3f crease_pt = mul3(
                add3(add3(src.positions[crease_other[0u]],
                          src.positions[crease_other[1u]]),
                     mul3(p_v, 6.0f)),
                1.0f / 8.0f);
            Vec3f base = (s_avg >= 1.0f)
                             ? crease_pt
                             : lerp3(smooth_pt, crease_pt, s_avg);
            if (corner_s > 0.0f) {
                base = lerp3(base, p_v, corner_s);
            }
            vert_pts[v] = base;
        } else if (crease_count == 1u) {
            const float dart_w = std::clamp(crease_vals[0u], 0.0f, 1.0f);
            Vec3f base = smooth_pt;
            if (corner_s > 0.0f) {
                base = lerp3(base, p_v, std::max(corner_s, 0.0f));
            } else {
                (void)dart_w;
            }
            vert_pts[v] = base;
        } else {
            vert_pts[v] =
                (corner_s > 0.0f) ? lerp3(smooth_pt, p_v, corner_s) : smooth_pt;
        }
    }

    // 4. Assemble subdivided quad mesh & aligned Ptex coordinates
    MeshState dst;
    const std::uint32_t edge_v_base = static_cast<std::uint32_t>(n_verts);
    const std::uint32_t face_v_base = static_cast<std::uint32_t>(n_verts + n_edges);
    dst.positions.reserve(n_verts + n_edges + n_faces);
    dst.positions.insert(dst.positions.end(), vert_pts.begin(), vert_pts.end());
    dst.positions.insert(dst.positions.end(), edge_pts.begin(), edge_pts.end());
    dst.positions.insert(dst.positions.end(), face_pts.begin(), face_pts.end());

    dst.vertex_corner_sharpness.resize(dst.positions.size(), 0.0f);
    for (std::size_t v = 0u; v < n_verts && v < src.vertex_corner_sharpness.size(); ++v) {
        const float cs = src.vertex_corner_sharpness[v];
        dst.vertex_corner_sharpness[v] =
            (cs >= 10.0f) ? cs : std::max(0.0f, cs - 1.0f);
    }

    dst.has_uvs = src.has_uvs;
    std::size_t out_quad_count = 0u;
    for (const std::uint32_t vc : src.face_vertex_counts) {
        out_quad_count += vc;
    }
    dst.face_vertex_counts.assign(out_quad_count, 4u);
    dst.face_vertex_indices.reserve(out_quad_count * 4u);
    dst.face_offsets.reserve(out_quad_count + 1u);
    dst.face_ptex_ids.reserve(out_quad_count);
    dst.face_ptex_uv_bounds.reserve(out_quad_count);
    dst.face_source_indices.reserve(out_quad_count);
    if (dst.has_uvs) {
        dst.corner_uvs.reserve(out_quad_count * 4u);
    }

    dst.edge_sharpness.reserve(n_edges * 2u + out_quad_count);
    auto propagate_sub_edge = [&](std::uint32_t a, std::uint32_t b, float sh) {
        if (sh > 0.0f) {
            const std::uint64_t key = make_edge_key(a, b);
            auto &slot = dst.edge_sharpness[key];
            slot = std::max(slot, sh);
        }
    };

    for (std::size_t f = 0u; f < n_faces; ++f) {
        const std::uint32_t off = src.face_offsets[f];
        const std::uint32_t vc = src.face_vertex_counts[f];
        if (vc < 3u) continue;
        const std::uint32_t vf = face_v_base + static_cast<std::uint32_t>(f);
        const std::uint32_t ptex_id = src.face_ptex_ids[f];
        const auto [u0, v0_uv, u1, v1_uv] = src.face_ptex_uv_bounds[f];
        const std::uint32_t src_face = src.face_source_indices[f];

        // Propagate semi-sharp edge weights onto split child boundary edges.
        for (std::uint32_t k = 0u; k < vc; ++k) {
            const std::uint32_t va = src.face_vertex_indices[off + k];
            const std::uint32_t vb = src.face_vertex_indices[off + ((k + 1u) % vc)];
            const std::uint32_t eid = top.face_edges[off + k];
            const std::uint32_t ve = edge_v_base + eid;
            const float sh = next_edge_sharp[eid];
            propagate_sub_edge(va, ve, sh);
            propagate_sub_edge(ve, vb, sh);
        }

        Vec2f face_uv_avg{0.0f, 0.0f};
        if (dst.has_uvs) {
            for (std::uint32_t k = 0u; k < vc; ++k) {
                face_uv_avg.x += src.corner_uvs[off + k].x;
                face_uv_avg.y += src.corner_uvs[off + k].y;
            }
            face_uv_avg.x /= static_cast<float>(vc);
            face_uv_avg.y /= static_cast<float>(vc);
        }

        if (vc == 4u) {
            const std::uint32_t vv0 = src.face_vertex_indices[off + 0u];
            const std::uint32_t vv1 = src.face_vertex_indices[off + 1u];
            const std::uint32_t vv2 = src.face_vertex_indices[off + 2u];
            const std::uint32_t vv3 = src.face_vertex_indices[off + 3u];
            const std::uint32_t ve01 = edge_v_base + top.face_edges[off + 0u];
            const std::uint32_t ve12 = edge_v_base + top.face_edges[off + 1u];
            const std::uint32_t ve23 = edge_v_base + top.face_edges[off + 2u];
            const std::uint32_t ve30 = edge_v_base + top.face_edges[off + 3u];
            const float um = 0.5f * (u0 + u1);
            const float vm = 0.5f * (v0_uv + v1_uv);

            // Emit child quads in aligned (u, v) orientation so Ptex coordinates
            // never rotate across subdivisions.
            const std::array<std::array<std::uint32_t, 4u>, 4u> quads{{
                {vv0, ve01, vf, ve30},
                {ve01, vv1, ve12, vf},
                {vf, ve12, vv2, ve23},
                {ve30, vf, ve23, vv3},
            }};
            const std::array<std::array<float, 4u>, 4u> boxes{{
                {u0, v0_uv, um, vm},
                {um, v0_uv, u1, vm},
                {um, vm, u1, v1_uv},
                {u0, vm, um, v1_uv},
            }};
            for (std::size_t c = 0u; c < 4u; ++c) {
                dst.face_offsets.push_back(
                    static_cast<std::uint32_t>(dst.face_vertex_indices.size()));
                dst.face_vertex_indices.insert(
                    dst.face_vertex_indices.end(), quads[c].begin(), quads[c].end());
                dst.face_ptex_ids.push_back(ptex_id);
                dst.face_ptex_uv_bounds.push_back(boxes[c]);
                dst.face_source_indices.push_back(src_face);
            }
            if (dst.has_uvs) {
                const Vec2f uv0 = src.corner_uvs[off + 0u];
                const Vec2f uv1 = src.corner_uvs[off + 1u];
                const Vec2f uv2 = src.corner_uvs[off + 2u];
                const Vec2f uv3 = src.corner_uvs[off + 3u];
                const Vec2f uv01 = lerp2(uv0, uv1, 0.5f);
                const Vec2f uv12 = lerp2(uv1, uv2, 0.5f);
                const Vec2f uv23 = lerp2(uv2, uv3, 0.5f);
                const Vec2f uv30 = lerp2(uv3, uv0, 0.5f);
                const Vec2f q_uvs[16] = {
                    uv0, uv01, face_uv_avg, uv30,
                    uv01, uv1, uv12, face_uv_avg,
                    face_uv_avg, uv12, uv2, uv23,
                    uv30, face_uv_avg, uv23, uv3};
                dst.corner_uvs.insert(dst.corner_uvs.end(), q_uvs, q_uvs + 16);
            }
        } else {
            // Non-quad face splits into vc Ptex subfaces: subface ID = base + k,
            // each spanning full [0, 1]^2.
            for (std::uint32_t k = 0u; k < vc; ++k) {
                const std::uint32_t prev_k = (k + vc - 1u) % vc;
                const std::uint32_t vj = src.face_vertex_indices[off + k];
                const std::uint32_t ve_curr = edge_v_base + top.face_edges[off + k];
                const std::uint32_t ve_prev = edge_v_base + top.face_edges[off + prev_k];
                dst.face_offsets.push_back(
                    static_cast<std::uint32_t>(dst.face_vertex_indices.size()));
                dst.face_vertex_indices.push_back(vj);
                dst.face_vertex_indices.push_back(ve_curr);
                dst.face_vertex_indices.push_back(vf);
                dst.face_vertex_indices.push_back(ve_prev);
                dst.face_ptex_ids.push_back(ptex_id + k);
                dst.face_ptex_uv_bounds.push_back({0.0f, 0.0f, 1.0f, 1.0f});
                dst.face_source_indices.push_back(src_face);
                if (dst.has_uvs) {
                    const Vec2f uvk = src.corner_uvs[off + k];
                    const Vec2f uv_next = src.corner_uvs[off + ((k + 1u) % vc)];
                    const Vec2f uv_prev = src.corner_uvs[off + prev_k];
                    dst.corner_uvs.push_back(uvk);
                    dst.corner_uvs.push_back(lerp2(uvk, uv_next, 0.5f));
                    dst.corner_uvs.push_back(face_uv_avg);
                    dst.corner_uvs.push_back(lerp2(uvk, uv_prev, 0.5f));
                }
            }
        }
    }
    dst.face_offsets.push_back(static_cast<std::uint32_t>(dst.face_vertex_indices.size()));
    return dst;
}

struct CornerSectorResult {
    std::vector<Vec3f> limit_positions;
    std::vector<Vec3f> corner_normals;
    std::vector<std::uint8_t> face_smooth;
    std::vector<Vec3f> vertex_disp_normals;
};

[[nodiscard]] CornerSectorResult evaluate_limit_and_normals(
    const MeshState &m,
    BoundaryMode bmode,
    bool is_left_handed,
    bool compute_limit_pos,
    bool compute_normals) {
    CornerSectorResult res;
    const std::size_t n_verts = m.positions.size();
    const std::size_t n_faces = m.face_vertex_counts.size();
    const std::size_t n_corners = m.face_vertex_indices.size();

    res.limit_positions = m.positions;
    res.face_smooth.assign(n_faces, 1u);
    if (!compute_normals && !compute_limit_pos) {
        return res;
    }

    const BuiltTopology top = build_topology(m);
    if (compute_normals) {
        res.corner_normals.assign(n_corners, Vec3f{0.0f, 0.0f, 1.0f});
        res.vertex_disp_normals.assign(n_verts, Vec3f{0.0f, 0.0f, 1.0f});
    }

    std::vector<Vec3f> face_geom_normals(n_faces, Vec3f{0.0f, 0.0f, 1.0f});
    for (std::size_t f = 0u; f < n_faces; ++f) {
        face_geom_normals[f] =
            compute_face_geometric_normal(m, static_cast<std::uint32_t>(f), is_left_handed);
    }

    std::vector<int> corner_sector_id;

    for (std::size_t v = 0u; v < n_verts; ++v) {
        const std::uint32_t c_beg = top.vert_corner_offsets[v];
        const std::uint32_t c_end = top.vert_corner_offsets[v + 1u];
        const std::uint32_t n_inc_faces = c_end - c_beg;
        const std::uint32_t e_beg = top.vert_edge_offsets[v];
        const std::uint32_t e_end = top.vert_edge_offsets[v + 1u];
        const std::uint32_t n_inc_edges = e_end - e_beg;
        if (n_inc_faces == 0u || n_inc_edges == 0u) continue;

        const float corner_s =
            (v < m.vertex_corner_sharpness.size()) ? m.vertex_corner_sharpness[v] : 0.0f;

        bool all_quads = true;
        bool has_sharp_or_boundary = (corner_s >= 1.0f);
        std::uint32_t boundary_count = 0u;
        std::array<std::uint32_t, 4u> boundary_other{};
        std::uint32_t crease_count = 0u;
        std::array<std::uint32_t, 4u> crease_other{};
        std::array<float, 4u> crease_vals{};

        for (std::uint32_t ei = e_beg; ei < e_end; ++ei) {
            const EdgeRecord &er = top.edges[top.vert_edges[ei]];
            const std::uint32_t other = (er.v0 == v) ? er.v1 : er.v0;
            if (er.inc_count != 2u) {
                has_sharp_or_boundary = true;
                if (boundary_count < 4u) boundary_other[boundary_count] = other;
                ++boundary_count;
            }
            if (er.sharpness >= 1.0f) {
                has_sharp_or_boundary = true;
            }
            if (er.sharpness > 0.0f) {
                if (crease_count < 4u) {
                    crease_other[crease_count] = other;
                    crease_vals[crease_count] = er.sharpness;
                }
                ++crease_count;
            }
        }
        for (std::uint32_t ci = c_beg; ci < c_end; ++ci) {
            if (m.face_vertex_counts[top.vert_corners[ci].first] != 4u) {
                all_quads = false;
                break;
            }
        }

        // Fast exact manifold closed 1-ring path for smooth quad vertices
        bool used_closed_ring = false;
        if (all_quads && !has_sharp_or_boundary && n_inc_faces == n_inc_edges &&
            n_inc_faces >= 3u) {
            std::vector<std::uint32_t> ring_q(n_inc_faces, 0u);
            std::vector<std::uint32_t> ring_r(n_inc_faces, 0u);
            std::uint32_t cur_f = top.vert_corners[c_beg].first;
            std::uint32_t cur_k = top.vert_corners[c_beg].second;
            bool ok_ring = true;
            std::vector<std::uint32_t> visited_faces;
            visited_faces.reserve(n_inc_faces);
            for (std::uint32_t step = 0u; step < n_inc_faces; ++step) {
                if (std::find(visited_faces.begin(), visited_faces.end(), cur_f) !=
                    visited_faces.end()) {
                    ok_ring = false;
                    break;
                }
                visited_faces.push_back(cur_f);
                const std::uint32_t off = m.face_offsets[cur_f];
                ring_q[step] = m.face_vertex_indices[off + ((cur_k + 1u) % 4u)];
                ring_r[step] = m.face_vertex_indices[off + ((cur_k + 2u) % 4u)];
                const std::uint32_t prev_k = (cur_k + 3u) % 4u;
                const std::uint32_t prev_eid = top.face_edges[off + prev_k];
                const EdgeRecord &per = top.edges[prev_eid];
                const std::uint32_t next_f = (per.f0 == cur_f) ? per.f1 : per.f0;
                if (next_f == kInvalidIdx || next_f == cur_f) {
                    ok_ring = false;
                    break;
                }
                const std::uint32_t noff = m.face_offsets[next_f];
                std::uint32_t nk = kInvalidIdx;
                for (std::uint32_t k = 0u; k < 4u; ++k) {
                    if (m.face_vertex_indices[noff + k] == v) {
                        nk = k;
                        break;
                    }
                }
                if (nk == kInvalidIdx) {
                    ok_ring = false;
                    break;
                }
                cur_f = next_f;
                cur_k = nk;
            }
            if (ok_ring && cur_f == top.vert_corners[c_beg].first) {
                used_closed_ring = true;
                const float n_f = static_cast<float>(n_inc_faces);
                Vec3f q_sum{0.0f, 0.0f, 0.0f};
                Vec3f r_sum{0.0f, 0.0f, 0.0f};
                for (std::uint32_t step = 0u; step < n_inc_faces; ++step) {
                    q_sum = add3(q_sum, m.positions[ring_q[step]]);
                    r_sum = add3(r_sum, m.positions[ring_r[step]]);
                }
                if (compute_limit_pos) {
                    const Vec3f p_lim = mul3(
                        add3(add3(mul3(m.positions[v], n_f * n_f),
                                  mul3(q_sum, 4.0f)),
                             r_sum),
                        1.0f / (n_f * (n_f + 5.0f)));
                    res.limit_positions[v] =
                        (corner_s > 0.0f)
                            ? lerp3(p_lim, m.positions[v], std::clamp(corner_s, 0.0f, 1.0f))
                            : p_lim;
                }
                if (compute_normals) {
                    const float theta = 2.0f * kPi / n_f;
                    const float c = std::cos(theta);
                    const float lam =
                        (5.0f + c + std::sqrt(std::max((1.0f + c) * (9.0f + c), 0.0f))) /
                        16.0f;
                    const float w_q = 0.25f;
                    const float w_r = std::max(lam - (3.0f + c) / 8.0f, 0.0f);
                    Vec3f t1{0.0f, 0.0f, 0.0f};
                    Vec3f t2{0.0f, 0.0f, 0.0f};
                    for (std::uint32_t step = 0u; step < n_inc_faces; ++step) {
                        const float a0 = theta * static_cast<float>(step);
                        const float a1 = theta * static_cast<float>((step + 1u) % n_inc_faces);
                        const float ca0 = std::cos(a0);
                        const float sa0 = std::sin(a0);
                        const float cr = ca0 + std::cos(a1);
                        const float sr = sa0 + std::sin(a1);
                        const Vec3f pq = m.positions[ring_q[step]];
                        const Vec3f pr = m.positions[ring_r[step]];
                        t1 = add3(t1, add3(mul3(pq, w_q * ca0), mul3(pr, w_r * cr)));
                        t2 = add3(t2, add3(mul3(pq, w_q * sa0), mul3(pr, w_r * sr)));
                    }
                    Vec3f nrm = cross3(t1, t2);
                    if (is_left_handed) {
                        nrm = mul3(nrm, -1.0f);
                    }
                    Vec3f avg_fn{0.0f, 0.0f, 0.0f};
                    for (std::uint32_t ci = c_beg; ci < c_end; ++ci) {
                        avg_fn = add3(avg_fn, face_geom_normals[top.vert_corners[ci].first]);
                    }
                    const Vec3f fallback_fn = normalize_or(avg_fn, {0.0f, 0.0f, 1.0f});
                    const Vec3f n_unit = normalize_or(nrm, fallback_fn);
                    for (std::uint32_t ci = c_beg; ci < c_end; ++ci) {
                        const auto [f, k] = top.vert_corners[ci];
                        res.corner_normals[m.face_offsets[f] + k] = n_unit;
                    }
                    res.vertex_disp_normals[v] = n_unit;
                }
            }
        }
        if (used_closed_ring) continue;

        // General / boundary / creased / non-quad / non-manifold vertex handling
        if (compute_limit_pos) {
            if (boundary_count > 0u) {
                if (bmode != BoundaryMode::none && boundary_count == 2u &&
                    !(bmode == BoundaryMode::edge_and_corner && n_inc_faces == 1u) &&
                    corner_s < 1.0f && crease_count == 0u) {
                    const Vec3f b_lim = mul3(
                        add3(add3(m.positions[boundary_other[0u]],
                                  m.positions[boundary_other[1u]]),
                             mul3(m.positions[v], 4.0f)),
                        1.0f / 6.0f);
                    res.limit_positions[v] =
                        (corner_s > 0.0f) ? lerp3(b_lim, m.positions[v], corner_s) : b_lim;
                }
            } else if (corner_s < 1.0f && crease_count == 2u) {
                const float s_avg = 0.5f * (crease_vals[0u] + crease_vals[1u]);
                const Vec3f c_lim = mul3(
                    add3(add3(m.positions[crease_other[0u]],
                              m.positions[crease_other[1u]]),
                         mul3(m.positions[v], 4.0f)),
                    1.0f / 6.0f);
                if (s_avg >= 1.0f) {
                    res.limit_positions[v] =
                        (corner_s > 0.0f) ? lerp3(c_lim, m.positions[v], corner_s) : c_lim;
                }
            } else if (corner_s < 1.0f && crease_count == 0u &&
                       n_inc_faces == n_inc_edges && n_inc_faces >= 3u) {
                // Non-quad closed manifold 1-ring fallback: average neighbor positions
                Vec3f q_sum{0.0f, 0.0f, 0.0f};
                Vec3f f_avg_sum{0.0f, 0.0f, 0.0f};
                for (std::uint32_t ei = e_beg; ei < e_end; ++ei) {
                    const EdgeRecord &er = top.edges[top.vert_edges[ei]];
                    const std::uint32_t other = (er.v0 == v) ? er.v1 : er.v0;
                    q_sum = add3(q_sum, m.positions[other]);
                }
                for (std::uint32_t ci = c_beg; ci < c_end; ++ci) {
                    const std::uint32_t f = top.vert_corners[ci].first;
                    const std::uint32_t off = m.face_offsets[f];
                    const std::uint32_t vc = m.face_vertex_counts[f];
                    Vec3f fc{0.0f, 0.0f, 0.0f};
                    for (std::uint32_t k = 0u; k < vc; ++k) {
                        fc = add3(fc, m.positions[m.face_vertex_indices[off + k]]);
                    }
                    f_avg_sum = add3(f_avg_sum, mul3(fc, 1.0f / static_cast<float>(vc)));
                }
                const float n_f = static_cast<float>(n_inc_faces);
                res.limit_positions[v] = mul3(
                    add3(add3(mul3(m.positions[v], n_f),
                              mul3(q_sum, 2.0f / n_f)),
                         mul3(f_avg_sum, 2.0f / n_f)),
                    1.0f / (n_f + 4.0f));
            }
        }

        if (!compute_normals) continue;

        // Partition incident corners into smooth sectors across non-sharp manifold edges.
        corner_sector_id.assign(n_inc_faces, -1);
        int sector_counter = 0;
        Vec3f v_disp_sum{0.0f, 0.0f, 0.0f};

        for (std::uint32_t seed = 0u; seed < n_inc_faces; ++seed) {
            if (corner_sector_id[seed] >= 0) continue;
            const int sid = sector_counter++;
            std::vector<std::uint32_t> stack{seed};
            corner_sector_id[seed] = sid;
            Vec3f sector_n{0.0f, 0.0f, 0.0f};
            while (!stack.empty()) {
                const std::uint32_t cur_i = stack.back();
                stack.pop_back();
                const auto [cf, ck] = top.vert_corners[c_beg + cur_i];
                const std::uint32_t coff = m.face_offsets[cf];
                const std::uint32_t cvc = m.face_vertex_counts[cf];
                const Vec3f p_v = m.positions[v];
                const Vec3f p_n = m.positions[m.face_vertex_indices[coff + ((ck + 1u) % cvc)]];
                const Vec3f p_p = m.positions[m.face_vertex_indices[coff + ((ck + cvc - 1u) % cvc)]];
                const Vec3f d1 = normalize_or(sub3(p_n, p_v), {1.0f, 0.0f, 0.0f});
                const Vec3f d2 = normalize_or(sub3(p_p, p_v), {0.0f, 1.0f, 0.0f});
                const float ang = std::acos(std::clamp(dot3(d1, d2), -1.0f, 1.0f));
                const float w = std::max(ang, 1.0e-4f);
                sector_n = add3(sector_n, mul3(face_geom_normals[cf], w));

                const std::uint32_t eid_a = top.face_edges[coff + ck];
                const std::uint32_t eid_b = top.face_edges[coff + ((ck + cvc - 1u) % cvc)];
                for (const std::uint32_t eid : {eid_a, eid_b}) {
                    const EdgeRecord &er = top.edges[eid];
                    if (er.inc_count != 2u || er.sharpness >= 1.0f) continue;
                    const std::uint32_t nf = (er.f0 == cf) ? er.f1 : er.f0;
                    for (std::uint32_t j = 0u; j < n_inc_faces; ++j) {
                        if (corner_sector_id[j] < 0 &&
                            top.vert_corners[c_beg + j].first == nf) {
                            corner_sector_id[j] = sid;
                            stack.push_back(j);
                        }
                    }
                }
            }
            const Vec3f unit_sn = normalize_or(sector_n, {0.0f, 0.0f, 1.0f});
            for (std::uint32_t j = 0u; j < n_inc_faces; ++j) {
                if (corner_sector_id[j] == sid) {
                    const auto [cf, ck] = top.vert_corners[c_beg + j];
                    res.corner_normals[m.face_offsets[cf] + ck] = unit_sn;
                }
            }
            v_disp_sum = add3(v_disp_sum, unit_sn);
        }
        res.vertex_disp_normals[v] = normalize_or(v_disp_sum, {0.0f, 0.0f, 1.0f});
    }

    if (compute_normals) {
        for (std::size_t f = 0u; f < n_faces; ++f) {
            const std::uint32_t off = m.face_offsets[f];
            const std::uint32_t vc = m.face_vertex_counts[f];
            if (vc < 3u) {
                res.face_smooth[f] = 0u;
                continue;
            }
            const Vec3f fn = face_geom_normals[f];
            float min_dot = 1.0f;
            for (std::uint32_t k = 0u; k < vc; ++k) {
                min_dot = std::min(min_dot, dot3(res.corner_normals[off + k], fn));
            }
            // Flat when every corner normal matches the geometric face normal.
            res.face_smooth[f] = (min_dot < 0.9999f) ? 1u : 0u;
        }
    }
    return res;
}

#ifdef PSYCLES_HAS_PTEX
struct PtexDispHandle {
    Ptex::PtexTexture *tex{nullptr};
    bool owned_tex{false};
    Ptex::PtexFilter *filter{nullptr};
};

[[nodiscard]] bool open_ptex_for_disp(
    const std::filesystem::path &path,
    Ptex::PtexCache *cache,
    PtexDispHandle &out) {
    if (path.empty() || !std::filesystem::exists(path)) return false;
    Ptex::String err;
    Ptex::PtexTexture *tex = cache != nullptr
                                 ? cache->get(path.string().c_str(), err)
                                 : Ptex::PtexTexture::open(path.string().c_str(), err, false);
    if (tex == nullptr) return false;
    Ptex::PtexFilter::Options opts(Ptex::PtexFilter::f_bilinear, false, 0.0f, false);
    Ptex::PtexFilter *flt = Ptex::PtexFilter::getFilter(tex, opts);
    if (flt == nullptr) {
        tex->release();
        return false;
    }
    out.tex = tex;
    out.owned_tex = true;
    out.filter = flt;
    return true;
}

void close_ptex_for_disp(PtexDispHandle &h) {
    if (h.filter != nullptr) {
        h.filter->release();
        h.filter = nullptr;
    }
    if (h.tex != nullptr && h.owned_tex) {
        h.tex->release();
    }
    h.tex = nullptr;
    h.owned_tex = false;
}

[[nodiscard]] float remap_pxr_displacement(
    float raw_val,
    const PtexDisplacementSpec &spec) noexcept {
    float remapped = raw_val;
    if (spec.remap_mode == 0) {
        remapped = raw_val * (raw_val >= 0.0f ? spec.height : spec.depth);
    } else if (spec.remap_mode == 1) {
        const float d = raw_val - spec.center;
        remapped = d * (d >= 0.0f ? spec.height : spec.depth);
    } else {
        const float d = raw_val - spec.center;
        if (d >= 0.0f) {
            remapped = (d / std::max(1.0f - spec.center, 1.0e-5f)) * spec.height;
        } else {
            remapped = (d / std::max(spec.center, 1.0e-5f)) * spec.depth;
        }
    }
    return spec.amount * remapped;
}
#endif

} // namespace

bool subdivide_catmull_clark(
    const CatmullClarkInput &input,
    CatmullClarkOutput &output) {
    output = {};
    if (input.positions.empty() || input.face_vertex_counts.empty() ||
        input.face_vertex_indices.empty()) {
        return false;
    }

    MeshState state;
    state.positions.assign(input.positions.begin(), input.positions.end());
    state.vertex_corner_sharpness.assign(state.positions.size(), 0.0f);
    for (std::size_t i = 0u; i < input.corner_indices.size(); ++i) {
        const int idx = input.corner_indices[i];
        if (idx >= 0 && static_cast<std::size_t>(idx) < state.positions.size()) {
            const float s = (i < input.corner_sharpnesses.size())
                                ? std::max(0.0f, input.corner_sharpnesses[i])
                                : 10.0f;
            state.vertex_corner_sharpness[static_cast<std::size_t>(idx)] =
                std::max(state.vertex_corner_sharpness[static_cast<std::size_t>(idx)], s);
        }
    }

    {
        std::size_t idx_cursor = 0u;
        for (std::size_t c = 0u; c < input.crease_lengths.size(); ++c) {
            const int len = std::max(input.crease_lengths[c], 0);
            if (idx_cursor + static_cast<std::size_t>(len) > input.crease_indices.size()) {
                break;
            }
            const float s = (c < input.crease_sharpnesses.size())
                                ? std::max(0.0f, input.crease_sharpnesses[c])
                                : 10.0f;
            if (s > 0.0f && len >= 2) {
                for (int k = 0; k + 1 < len; ++k) {
                    const int va = input.crease_indices[idx_cursor + static_cast<std::size_t>(k)];
                    const int vb = input.crease_indices[idx_cursor + static_cast<std::size_t>(k + 1)];
                    if (va >= 0 && vb >= 0 &&
                        static_cast<std::size_t>(va) < state.positions.size() &&
                        static_cast<std::size_t>(vb) < state.positions.size() &&
                        va != vb) {
                        const std::uint64_t key = make_edge_key(
                            static_cast<std::uint32_t>(va),
                            static_cast<std::uint32_t>(vb));
                        auto &slot = state.edge_sharpness[key];
                        slot = std::max(slot, s);
                    }
                }
            }
            idx_cursor += static_cast<std::size_t>(len);
        }
    }

    const std::size_t n_in_faces = input.face_vertex_counts.size();
    state.face_vertex_counts.reserve(n_in_faces);
    state.face_offsets.reserve(n_in_faces + 1u);
    state.face_vertex_indices.reserve(input.face_vertex_indices.size());
    state.face_ptex_ids.reserve(n_in_faces);
    state.face_ptex_uv_bounds.reserve(n_in_faces);
    state.face_source_indices.reserve(n_in_faces);
    state.has_uvs = (input.corner_uvs.size() == input.face_vertex_indices.size());
    if (state.has_uvs) {
        state.corner_uvs.reserve(input.corner_uvs.size());
    }

    std::size_t cursor = 0u;
    const std::size_t n_pts = state.positions.size();
    for (std::size_t f = 0u; f < n_in_faces; ++f) {
        const int vc_raw = input.face_vertex_counts[f];
        const std::size_t vc = static_cast<std::size_t>(std::max(vc_raw, 0));
        if (cursor + vc > input.face_vertex_indices.size()) break;
        bool valid_face = (vc >= 3u);
        for (std::size_t k = 0u; k < vc && valid_face; ++k) {
            const int vi = input.face_vertex_indices[cursor + k];
            if (vi < 0 || static_cast<std::size_t>(vi) >= n_pts) {
                valid_face = false;
            }
        }
        if (valid_face) {
            state.face_offsets.push_back(
                static_cast<std::uint32_t>(state.face_vertex_indices.size()));
            state.face_vertex_counts.push_back(static_cast<std::uint32_t>(vc));
            for (std::size_t k = 0u; k < vc; ++k) {
                state.face_vertex_indices.push_back(
                    static_cast<std::uint32_t>(input.face_vertex_indices[cursor + k]));
            }
            const std::uint32_t ptex_id =
                (f < input.face_ptex_ids.size())
                    ? input.face_ptex_ids[f]
                    : static_cast<std::uint32_t>(f);
            state.face_ptex_ids.push_back(ptex_id);
            state.face_ptex_uv_bounds.push_back({0.0f, 0.0f, 1.0f, 1.0f});
            state.face_source_indices.push_back(static_cast<std::uint32_t>(f));
            if (state.has_uvs) {
                state.corner_uvs.insert(
                    state.corner_uvs.end(),
                    input.corner_uvs.begin() + static_cast<std::ptrdiff_t>(cursor),
                    input.corner_uvs.begin() + static_cast<std::ptrdiff_t>(cursor + vc));
            }
        }
        cursor += vc;
    }
    state.face_offsets.push_back(
        static_cast<std::uint32_t>(state.face_vertex_indices.size()));

    if (state.face_vertex_counts.empty()) {
        return false;
    }

    const BoundaryMode bmode = parse_boundary_mode(input.interpolate_boundary);
    const int levels = std::clamp(input.subdiv_level, 0, 4);
    for (int lv = 0; lv < levels; ++lv) {
        state = run_subdivision_step(state, bmode);
    }

    const bool need_normals =
        !input.flat_cage && (input.compute_limit_normals || levels > 0 || input.displacement.enabled);
    const bool need_limit_pos =
        (levels > 0 && !input.flat_cage) ||
        (input.displacement.enabled && !input.flat_cage);

    CornerSectorResult limit_res = evaluate_limit_and_normals(
        state, bmode, input.is_left_handed, need_limit_pos, need_normals);
    if (need_limit_pos) {
        state.positions = std::move(limit_res.limit_positions);
    }

    bool applied_displacement = false;
#ifdef PSYCLES_HAS_PTEX
    if (input.displacement.enabled &&
        std::abs(input.displacement.amount) > 1.0e-7f &&
        !input.displacement.multiply_terms.empty()) {
        auto *ptex_cache = static_cast<Ptex::PtexCache *>(input.ptex_cache);
        std::vector<PtexDispHandle> handles;
        handles.reserve(input.displacement.multiply_terms.size());
        bool all_opened = true;
        for (const auto &term : input.displacement.multiply_terms) {
            PtexDispHandle h;
            if (!open_ptex_for_disp(term.ptex_path, ptex_cache, h)) {
                all_opened = false;
                break;
            }
            handles.push_back(h);
        }
        if (all_opened && !handles.empty()) {
            const std::size_t nv = state.positions.size();
            std::vector<double> disp_sum(nv, 0.0);
            std::vector<std::uint32_t> disp_count(nv, 0u);
            const std::size_t nf = state.face_vertex_counts.size();
            for (std::size_t f = 0u; f < nf; ++f) {
                const std::uint32_t off = state.face_offsets[f];
                const std::uint32_t vc = state.face_vertex_counts[f];
                const int ptex_id = static_cast<int>(state.face_ptex_ids[f]);
                const auto [u0, v0_uv, u1, v1_uv] = state.face_ptex_uv_bounds[f];
                if (vc == 0u) continue;
                for (std::uint32_t k = 0u; k < vc; ++k) {
                    const std::uint32_t vi = state.face_vertex_indices[off + k];
                    float fu = 0.5f * (u0 + u1);
                    float fv = 0.5f * (v0_uv + v1_uv);
                    if (vc == 4u) {
                        if (k == 0u) { fu = u0; fv = v0_uv; }
                        else if (k == 1u) { fu = u1; fv = v0_uv; }
                        else if (k == 2u) { fu = u1; fv = v1_uv; }
                        else { fu = u0; fv = v1_uv; }
                    }
                    if (input.transpose_ptex_uvs) std::swap(fu, fv);
                    fu = std::clamp(fu, 0.0f, 1.0f);
                    fv = std::clamp(fv, 0.0f, 1.0f);
                    float combined_val = 1.0f;
                    bool ok_sample = true;
                    for (const auto &h : handles) {
                        const int n_faces = h.tex->numFaces();
                        if (ptex_id < 0 || ptex_id >= n_faces) {
                            ok_sample = false;
                            break;
                        }
                        float sample = 0.0f;
                        h.filter->eval(&sample, 0, 1, ptex_id, fu, fv,
                                       0.0f, 0.0f, 0.0f, 0.0f);
                        if (!std::isfinite(sample)) {
                            ok_sample = false;
                            break;
                        }
                        combined_val *= sample;
                    }
                    if (ok_sample) {
                        disp_sum[vi] += remap_pxr_displacement(combined_val, input.displacement);
                        ++disp_count[vi];
                    }
                }
            }
            for (std::size_t v = 0u; v < nv; ++v) {
                if (disp_count[v] > 0u) {
                    const float d = static_cast<float>(
                        disp_sum[v] / static_cast<double>(disp_count[v]));
                    const Vec3f n_dir =
                        (v < limit_res.vertex_disp_normals.size())
                            ? limit_res.vertex_disp_normals[v]
                            : Vec3f{0.0f, 0.0f, 1.0f};
                    state.positions[v] = add3(state.positions[v], mul3(n_dir, d));
                }
            }
            applied_displacement = true;
        }
        for (auto &h : handles) {
            close_ptex_for_disp(h);
        }
    }
#endif

    if (applied_displacement && need_normals) {
        // Recompute crease-preserving shading normals on displaced positions
        limit_res = evaluate_limit_and_normals(
            state, bmode, input.is_left_handed, false, true);
    }

    output.positions = std::move(state.positions);
    output.face_vertex_counts = std::move(state.face_vertex_counts);
    output.face_vertex_indices = std::move(state.face_vertex_indices);
    output.face_ptex_ids = std::move(state.face_ptex_ids);
    output.face_ptex_uv_bounds = std::move(state.face_ptex_uv_bounds);
    output.corner_normals = std::move(limit_res.corner_normals);
    output.face_smooth = std::move(limit_res.face_smooth);
    output.face_source_indices = std::move(state.face_source_indices);
    output.corner_uvs = std::move(state.corner_uvs);
    return true;
}

} // namespace psycles::frontend_usd
