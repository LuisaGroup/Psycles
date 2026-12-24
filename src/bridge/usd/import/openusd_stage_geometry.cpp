#include "openusd_stage_access.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd::stage_detail {

[[nodiscard]] bool is_apple_double(const std::filesystem::path &p) noexcept {
    const auto fn = p.filename().string();
    return fn.starts_with("._");
}

[[nodiscard]] std::string to_lower_ascii(std::string_view sv) {
    std::string out{sv};
    for (char &ch : out) {
        if (ch >= 'A' && ch <= 'Z') {
            ch = static_cast<char>(ch - 'A' + 'a');
        }
    }
    return out;
}

[[nodiscard]] Mat4f mat4d_to_core_mat4f(const pxr::GfMatrix4d &gf) noexcept {
    // pxr::GfMatrix4d stores row-vector matrices (`v_row * M`), so row `c` of `gf`
    // is column `c` of column-major `Mat4f`.
    Mat4f m{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            m.elements[static_cast<std::size_t>(col * 4 + row)] =
                static_cast<float>(gf[col][row]);
        }
    }
    return m;
}

[[nodiscard]] Vec3f transform_point_mat4(
    const Mat4f &m,
    const Vec3f &p) noexcept {
    return {
        m.elements[0u] * p.x + m.elements[4u] * p.y + m.elements[8u] * p.z +
            m.elements[12u],
        m.elements[1u] * p.x + m.elements[5u] * p.y + m.elements[9u] * p.z +
            m.elements[13u],
        m.elements[2u] * p.x + m.elements[6u] * p.y + m.elements[10u] * p.z +
            m.elements[14u]};
}

[[nodiscard]] float mat3_determinant_mat4(const Mat4f &m) noexcept {
    const float a00 = m.elements[0u], a01 = m.elements[4u], a02 = m.elements[8u];
    const float a10 = m.elements[1u], a11 = m.elements[5u], a12 = m.elements[9u];
    const float a20 = m.elements[2u], a21 = m.elements[6u], a22 = m.elements[10u];
    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    return a00 * c00 + a01 * c01 + a02 * c02;
}

[[nodiscard]] std::array<float, 9u> normal_matrix_3x3(const Mat4f &m) noexcept {
    const float a00 = m.elements[0u], a01 = m.elements[4u], a02 = m.elements[8u];
    const float a10 = m.elements[1u], a11 = m.elements[5u], a12 = m.elements[9u];
    const float a20 = m.elements[2u], a21 = m.elements[6u], a22 = m.elements[10u];

    const float c00 = a11 * a22 - a12 * a21;
    const float c01 = -(a10 * a22 - a12 * a20);
    const float c02 = a10 * a21 - a11 * a20;
    const float c10 = -(a01 * a22 - a02 * a21);
    const float c11 = a00 * a22 - a02 * a20;
    const float c12 = -(a00 * a21 - a01 * a20);
    const float c20 = a01 * a12 - a02 * a11;
    const float c21 = -(a00 * a12 - a02 * a10);
    const float c22 = a00 * a11 - a01 * a10;

    const float det = a00 * c00 + a01 * c01 + a02 * c02;
    if (std::abs(det) <= 1.0e-18f) {
        return {1.0f, 0.0f, 0.0f,
                0.0f, 1.0f, 0.0f,
                0.0f, 0.0f, 1.0f};
    }
    const float inv_det = 1.0f / det;
    // Transpose of cofactor matrix / det is (M^{-1})^T, stored column-major?
    // Actually rows of cofactor/det = columns of M^{-T}, so multiply directly as:
    return {
        c00 * inv_det, c01 * inv_det, c02 * inv_det,
        c10 * inv_det, c11 * inv_det, c12 * inv_det,
        c20 * inv_det, c21 * inv_det, c22 * inv_det};
}

[[nodiscard]] Vec3f transform_normal_3x3(
    const std::array<float, 9u> &nmat,
    const Vec3f &n) noexcept {
    const float x = nmat[0u] * n.x + nmat[1u] * n.y + nmat[2u] * n.z;
    const float y = nmat[3u] * n.x + nmat[4u] * n.y + nmat[5u] * n.z;
    const float z = nmat[6u] * n.x + nmat[7u] * n.y + nmat[8u] * n.z;
    const float len2 = x * x + y * y + z * z;
    if (len2 <= 1.0e-20f) {
        return {0.0f, 0.0f, 1.0f};
    }
    const float inv = 1.0f / std::sqrt(len2);
    return {x * inv, y * inv, z * inv};
}

[[nodiscard]] Vec3f compute_flat_tri_normal(
    const Vec3f &p0,
    const Vec3f &p1,
    const Vec3f &p2) noexcept {
    const Vec3f e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
    const Vec3f e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
    const Vec3f cr{
        e1.y * e2.z - e1.z * e2.y,
        e1.z * e2.x - e1.x * e2.z,
        e1.x * e2.y - e1.y * e2.x};
    const float len = std::sqrt(cr.x * cr.x + cr.y * cr.y + cr.z * cr.z);
    if (len <= 1.0e-12f || !std::isfinite(len)) {
        return {0.0f, 0.0f, 1.0f};
    }
    return {cr.x / len, cr.y / len, cr.z / len};
}

void append_corner_layers(TriangleMeshDesc &dst, const TriangleMeshDesc &src, bool flip) {
    // st is populated from the primary UV buffer on finalization. Other
    // charts must stay parallel to the corners even across material groups.
    const auto start = dst.triangles.size() * 3u;
    const auto end = start + src.triangles.size() * 3u;
    for (auto &[name, attr] : dst.uv_layers) {
        if (name != "st" && !src.uv_layers.contains(name)) attr.values.resize(end);
    }
    for (const auto &[name, attr] : src.uv_layers) {
        if (name == "st") continue;
        auto &target = dst.uv_layers[name];
        target.domain = MeshAttributeDomain::corner;
        auto &v = target.values;
        v.resize(start);
        v.insert(v.end(), attr.values.begin(), attr.values.end());
        if (flip) {
            for (auto i = start; i < end; i += 3u) std::swap(v[i+1u], v[i+2u]);
        }
    }

    const auto it = src.color_attributes.find(display_layer);
    if (it == src.color_attributes.end() && !dst.color_attributes.contains(display_layer)) return;
    auto &layer = dst.color_attributes[display_layer];
    layer.domain = MeshAttributeDomain::corner;
    auto &out = layer.values;
    const auto first = dst.triangles.size() * 3u;
    out.resize(first, default_display);
    if (it == src.color_attributes.end()) {
        out.resize(first + src.triangles.size() * 3u, default_display);
        return;
    }
    const auto &values = it->second.values;
    out.insert(out.end(), values.begin(), values.end());
    if (flip) {
        for (auto i = first; i < out.size(); i += 3u) std::swap(out[i+1u], out[i+2u]);
    }
}

void append_transformed_mesh(
    const contract::TriangleMeshDesc &src,
    const Mat4f &xf,
    contract::TriangleMeshDesc &dst,
    std::map<contract::MaterialId, std::uint32_t> &slot_lookup,
    Vec3f *bbox_min,
    Vec3f *bbox_max) {
    const std::size_t src_tris = src.triangles.size();
    if (src_tris == 0u || src.positions.empty()) {
        return;
    }
    const std::size_t prev_tris = dst.triangles.size();
    const std::uint32_t v_off = static_cast<std::uint32_t>(dst.positions.size());

    dst.positions.reserve(dst.positions.size() + src.positions.size());
    for (const auto &p : src.positions) {
        const Vec3f tp = transform_point_mat4(xf, p);
        if (bbox_min != nullptr) {
            bbox_min->x = std::min(bbox_min->x, tp.x);
            bbox_min->y = std::min(bbox_min->y, tp.y);
            bbox_min->z = std::min(bbox_min->z, tp.z);
        }
        if (bbox_max != nullptr) {
            bbox_max->x = std::max(bbox_max->x, tp.x);
            bbox_max->y = std::max(bbox_max->y, tp.y);
            bbox_max->z = std::max(bbox_max->z, tp.z);
        }
        dst.positions.push_back(tp);
    }

    const bool flip = mat3_determinant_mat4(xf) < 0.0f;
    append_corner_layers(dst, src, flip);
    const std::array<float, 9u> nmat = normal_matrix_3x3(xf);

    std::vector<std::uint32_t> local_slot_map;
    if (!src.material_slots.empty()) {
        if (prev_tris > 0u && dst.triangle_material_slots.empty()) {
            dst.triangle_material_slots.assign(prev_tris, 0u);
        }
        local_slot_map.resize(src.material_slots.size(), 0u);
        for (std::size_t s = 0u; s < src.material_slots.size(); ++s) {
            auto [sit, sinserted] = slot_lookup.emplace(
                src.material_slots[s],
                static_cast<std::uint32_t>(dst.material_slots.size()));
            if (sinserted) {
                dst.material_slots.push_back(src.material_slots[s]);
            }
            local_slot_map[s] = sit->second;
        }
    }
    const bool emit_slots = !dst.triangle_material_slots.empty() || !src.material_slots.empty();
    if (emit_slots && prev_tris > 0u && dst.triangle_material_slots.empty()) {
        dst.triangle_material_slots.assign(prev_tris, 0u);
    }

    const bool src_normals_corner = (src.normals.values.size() == src_tris * 3u);
    const bool src_normals_vertex =
        !src_normals_corner && (src.normals.values.size() == src.positions.size());
    const bool src_has_normals = src_normals_corner || src_normals_vertex;
    if (src_has_normals && dst.normals.values.empty()) {
        dst.normals.domain = contract::MeshAttributeDomain::corner;
        if (prev_tris > 0u) {
            dst.normals.values.reserve(prev_tris * 3u + src_tris * 3u);
            for (std::size_t pt = 0u; pt < prev_tris; ++pt) {
                const auto &dtri = dst.triangles[pt];
                const Vec3f fn = compute_flat_tri_normal(
                    dst.positions[dtri[0]],
                    dst.positions[dtri[1]],
                    dst.positions[dtri[2]]);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
            }
        }
    }
    const bool emit_normals = !dst.normals.values.empty() || src_has_normals;
    if (emit_normals) {
        dst.normals.domain = contract::MeshAttributeDomain::corner;
        dst.normals.values.reserve(dst.normals.values.size() + src_tris * 3u);
    }

    const bool src_has_uv = (src.uv.values.size() == src_tris * 3u);
    if (src_has_uv && dst.uv.values.empty()) {
        dst.uv.domain = contract::MeshAttributeDomain::corner;
        dst.default_uv_available = true;
        if (prev_tris > 0u) {
            dst.uv.values.assign(prev_tris * 3u, Vec2f{0.0f, 0.0f});
        }
    }
    const bool emit_uv = !dst.uv.values.empty() || src_has_uv;
    if (emit_uv) {
        dst.uv.domain = contract::MeshAttributeDomain::corner;
        dst.default_uv_available = true;
        dst.uv.values.reserve(dst.uv.values.size() + src_tris * 3u);
    }

    const bool src_has_ptex_uv = (src.ptex_uv.values.size() == src_tris * 3u);
    if (src_has_ptex_uv && dst.ptex_uv.values.empty()) {
        dst.ptex_uv.domain = contract::MeshAttributeDomain::corner;
        if (prev_tris > 0u) {
            dst.ptex_uv.values.assign(prev_tris * 3u, Vec2f{0.0f, 0.0f});
        }
    }
    const bool emit_ptex_uv = !dst.ptex_uv.values.empty() || src_has_ptex_uv;
    if (emit_ptex_uv) {
        dst.ptex_uv.domain = contract::MeshAttributeDomain::corner;
        dst.ptex_uv.values.reserve(dst.ptex_uv.values.size() + src_tris * 3u);
    }

    const bool src_has_ptex_id = (src.triangle_ptex_face_id.size() == src_tris);
    const bool src_has_ptex_data = (src.triangle_ptex_face_data.size() == src_tris);
    if ((src_has_ptex_id || src_has_ptex_data) && dst.triangle_ptex_face_id.empty() && prev_tris > 0u) {
        dst.triangle_ptex_face_id.assign(prev_tris, 0u);
    }
    if ((src_has_ptex_id || src_has_ptex_data) && dst.triangle_ptex_face_data.empty() && prev_tris > 0u) {
        dst.triangle_ptex_face_data.assign(prev_tris, 0u);
    }
    const bool emit_ptex_meta =
        !dst.triangle_ptex_face_id.empty() || !dst.triangle_ptex_face_data.empty() ||
        src_has_ptex_id || src_has_ptex_data;
    if (emit_ptex_meta) {
        dst.triangle_ptex_face_id.reserve(dst.triangle_ptex_face_id.size() + src_tris);
        dst.triangle_ptex_face_data.reserve(dst.triangle_ptex_face_data.size() + src_tris);
    }

    const bool src_has_smooth = (src.triangle_smooth.size() == src_tris);
    if (src_has_smooth && dst.triangle_smooth.empty() && prev_tris > 0u) {
        dst.triangle_smooth.assign(prev_tris, 0u);
    }
    const bool emit_smooth = !dst.triangle_smooth.empty() || src_has_smooth;
    if (emit_smooth) {
        dst.triangle_smooth.reserve(dst.triangle_smooth.size() + src_tris);
    }

    dst.triangles.reserve(prev_tris + src_tris);
    if (emit_slots) {
        dst.triangle_material_slots.reserve(dst.triangle_material_slots.size() + src_tris);
    }

    for (std::size_t ti = 0u; ti < src_tris; ++ti) {
        const auto &tri = src.triangles[ti];
        const std::uint32_t i0 = tri[0];
        const std::uint32_t i1 = flip ? tri[2] : tri[1];
        const std::uint32_t i2 = flip ? tri[1] : tri[2];
        dst.triangles.push_back({v_off + i0, v_off + i1, v_off + i2});

        const std::size_t c0 = ti * 3u;
        const std::size_t c1 = ti * 3u + (flip ? 2u : 1u);
        const std::size_t c2 = ti * 3u + (flip ? 1u : 2u);

        if (emit_slots) {
            const std::uint32_t raw_slot =
                (src.triangle_material_slots.size() == src_tris)
                    ? src.triangle_material_slots[ti]
                    : 0u;
            dst.triangle_material_slots.push_back(
                raw_slot < local_slot_map.size() ? local_slot_map[raw_slot] : 0u);
        }
        if (emit_smooth) {
            dst.triangle_smooth.push_back(
                src_has_smooth ? src.triangle_smooth[ti] : 0u);
        }
        if (emit_ptex_meta) {
            dst.triangle_ptex_face_id.push_back(
                src_has_ptex_id ? src.triangle_ptex_face_id[ti] : 0u);
            dst.triangle_ptex_face_data.push_back(
                src_has_ptex_data ? src.triangle_ptex_face_data[ti] : 0u);
        }
        if (emit_ptex_uv) {
            if (src_has_ptex_uv) {
                dst.ptex_uv.values.push_back(src.ptex_uv.values[c0]);
                dst.ptex_uv.values.push_back(src.ptex_uv.values[c1]);
                dst.ptex_uv.values.push_back(src.ptex_uv.values[c2]);
            } else {
                dst.ptex_uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.ptex_uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.ptex_uv.values.push_back(Vec2f{0.0f, 0.0f});
            }
        }
        if (emit_uv) {
            if (src_has_uv) {
                dst.uv.values.push_back(src.uv.values[c0]);
                dst.uv.values.push_back(src.uv.values[c1]);
                dst.uv.values.push_back(src.uv.values[c2]);
            } else {
                dst.uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.uv.values.push_back(Vec2f{0.0f, 0.0f});
                dst.uv.values.push_back(Vec2f{0.0f, 0.0f});
            }
        }
        if (emit_normals) {
            if (src_normals_corner) {
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[c0]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[c1]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[c2]));
            } else if (src_normals_vertex) {
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[i0]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[i1]));
                dst.normals.values.push_back(transform_normal_3x3(nmat, src.normals.values[i2]));
            } else {
                const Vec3f fn = compute_flat_tri_normal(
                    dst.positions[v_off + i0],
                    dst.positions[v_off + i1],
                    dst.positions[v_off + i2]);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
                dst.normals.values.push_back(fn);
            }
        }
    }
}

[[nodiscard]] Vec3f extract_euler_xyz_from_mat4(const Mat4f &m) noexcept {
    // Decompose column-major 3x3 R = Rz(z) * Ry(y) * Rx(x).
    const float r00 = m.elements[0u];
    const float r10 = m.elements[1u];
    const float r20 = m.elements[2u];
    const float r21 = m.elements[6u];
    const float r22 = m.elements[10u];
    const float r01 = m.elements[4u];
    const float r11 = m.elements[5u];

    const float sy = std::clamp(-r20, -1.0f, 1.0f);
    const float ry = std::asin(sy);
    if (std::abs(std::cos(ry)) > 1.0e-5f) {
        const float rx = std::atan2(r21, r22);
        const float rz = std::atan2(r10, r00);
        return {rx, ry, rz};
    }
    // At either pole choose z = 0. The remaining sine term is sy * sin(x).
    const float rx = std::atan2(sy * r01, r11);
    return {rx, ry, 0.0f};
}

[[nodiscard]] MeshUV read_mesh_uv(const UsdSample &sample,
                                  const pxr::UsdGeomPrimvar &pv,
                                  bool adaptive) {
    MeshUV uv;
    if (!pv || !pv.HasValue()) return uv;
    uv.interpolation = pv.GetInterpolation();
    if (sample.flattened(pv, &uv.values) && !uv.values.empty()) {
        // Flattening discards seam identity needed by OpenSubdiv.
        if (adaptive && uv.interpolation == pxr::UsdGeomTokens->faceVarying && pv.IsIndexed()) {
            pv.GetIndices(&uv.face_varying_indices, sample.time_for(pv.GetIndicesAttr()));
        }
    } else if (sample.primvar(pv, &uv.values) && !uv.values.empty()) {
        const auto attr = pv.GetIndicesAttr();
        pv.GetIndices(&uv.indices, sample.time_for(attr ? attr : pv.GetAttr()));
    }
    return uv;
}

[[nodiscard]] std::vector<Vec2f> expand_mesh_uv(const MeshUV &uv, std::size_t point_count,
                                                std::span<const int> counts,
                                                std::span<const int> corners) {
    if (uv.values.empty()) return {};
    const auto &mode = uv.interpolation;
    const bool point = mode == pxr::UsdGeomTokens->vertex || mode == pxr::UsdGeomTokens->varying;
    const bool face = mode == pxr::UsdGeomTokens->uniform;
    const bool constant = mode == pxr::UsdGeomTokens->constant;
    const auto expected = point ? point_count : face ? counts.size() : constant ? 1u : corners.size();
    if ((uv.indices.empty() ? uv.values.size() : uv.indices.size()) != expected) return {};
    std::vector<Vec2f> result;
    result.reserve(corners.size());
    for (std::size_t f = 0; f < counts.size(); ++f) {
        for (int k = 0; k < counts[f]; ++k) {
            const auto c = result.size();
            if (c >= corners.size()) return {};
            auto j = point ? static_cast<std::size_t>(corners[c]) : face ? f : constant ? 0u : c;
            if (j >= expected) return {};
            if (!uv.indices.empty()) j = static_cast<std::size_t>(uv.indices[j]);
            if (j >= uv.values.size()) return {};
            result.push_back({uv.values[j][0], uv.values[j][1]});
        }
    }
    if (result.size() != corners.size()) return {};
    return result;
}

// Resolve the same implicit UV set for the pre-subdivision sharing key and
// the emitted mesh. An unqualified UV lookup can use a unique texCoord2f
// array even if the DCC didn't name it "st". Never pick arbitrary float2
// data or depend on primvar enumeration order when several sets coexist.
[[nodiscard]] MeshUV read_default_mesh_uv(const UsdSample &sample,
                                          const pxr::UsdGeomPrimvarsAPI &api,
                                          bool adaptive) {
    for (const char *name : {"st", "uv", "UVMap"}) {
        auto uv = read_mesh_uv(sample, api.GetPrimvar(pxr::TfToken(name)), adaptive);
        if (!uv.values.empty()) return uv;
    }
    pxr::UsdGeomPrimvar only;
    for (const auto &pv : api.GetPrimvars()) {
        if (pv.GetTypeName() != pxr::SdfValueTypeNames->TexCoord2fArray ||
            !pv.HasAuthoredValue()) continue;
        const auto interp = pv.GetInterpolation();
        if (interp != pxr::UsdGeomTokens->vertex && interp != pxr::UsdGeomTokens->varying &&
            interp != pxr::UsdGeomTokens->faceVarying) continue;
        if (only) return {};
        only = pv;
    }
    return read_mesh_uv(sample, only, adaptive);
}

// Resolve the topology before reading any varying channels. The manifest
// and the emitted geometry must agree on the number of valid strands.
[[nodiscard]] std::optional<basis_curves::Layout> read_curve_layout(
    const UsdSample &sample, const pxr::UsdGeomCurves &curves,
    const pxr::VtArray<int> &counts, std::size_t points) {
    const auto prim = curves.GetPrim();
    if (prim.IsA<pxr::UsdGeomNurbsCurves>()) {
        return basis_curves::Layout{contract::CurveBasis::bspline_spans, 0u};
    }
    const pxr::UsdGeomBasisCurves source{prim};
    pxr::TfToken kind, basis, wrap;
    if (!source || !sample.attribute(source.GetTypeAttr(), &kind) ||
        (kind != pxr::UsdGeomTokens->linear && !sample.attribute(source.GetBasisAttr(), &basis)) ||
        !sample.attribute(source.GetWrapAttr(), &wrap)) { return {}; }
    return basis_curves::layout(kind.GetString(), basis.GetString(), wrap.GetString(), counts, points);
}

[[nodiscard]] CurveWidths read_curve_widths(const UsdSample &sample,
                                            const pxr::UsdGeomCurves &curves) {
    CurveWidths out;
    const auto pv = pxr::UsdGeomPrimvarsAPI{curves.GetPrim()}.FindPrimvarWithInheritance(
        pxr::TfToken{"widths"});
    if (pv && pv.HasValue()) {
        out.interpolation = pv.GetInterpolation();
        out.readable = pv.GetElementSize() == 1 && sample.flattened(pv, &out.values);
    } else {
        out.interpolation = curves.GetWidthsInterpolation();
        sample.attribute(curves.GetWidthsAttr(), &out.values);
    }
    if (out.readable) {
        const auto &values = out.values;
        out.readable = std::all_of(values.begin(), values.end(), [](float diameter) {
            return std::isfinite(diameter) && diameter >= 0.0f;
        });
    }
    return out;
}
[[nodiscard]] bool read_curve_normals(const UsdSample &sample,
    const pxr::UsdGeomCurves &curves, const pxr::VtArray<int> &counts,
    std::size_t points, std::size_t varying, CurveNormals &out, bool &linear,
    std::vector<std::string> &diagnostics) {
    const auto prim = curves.GetPrim();
    const auto pv = pxr::UsdGeomPrimvarsAPI{prim}.FindPrimvarWithInheritance(
        pxr::TfToken{"normals"});
    auto domain = curves.GetNormalsInterpolation();
    CurveNormals values;
    if (pv && pv.HasValue()) {
        domain = pv.GetInterpolation();
        if (pv.GetElementSize() != 1 || !sample.flattened(pv, &values)) { return false; }
    } else if (curves.GetNormalsAttr().HasAuthoredValue()) {
        if (!sample.attribute(curves.GetNormalsAttr(), &values)) { return false; }
    }
    if (values.empty()) { return true; }
    bool nonzero = false;
    for (const auto &n : values) {
        if (!std::isfinite(n[0]) || !std::isfinite(n[1]) || !std::isfinite(n[2])) { return false; }
        nonzero |= n.GetLengthSq() > 0.f;
    }
    if (!nonzero) {
        diagnostics.emplace_back(prim.GetPath().GetString() +
            " all curve normals are zero, using unoriented widths");
        return true;
    }
    if (domain == pxr::UsdGeomTokens->varying && values.size() == varying) {
        out = std::move(values);
        linear = true;
        return true;
    }
    if (domain == pxr::UsdGeomTokens->vertex && values.size() == points) {
        out = std::move(values);
        return true;
    }
    const bool uniform = domain == pxr::UsdGeomTokens->uniform;
    const bool constant = domain == pxr::UsdGeomTokens->constant;
    if ((!uniform && !constant) || values.size() != (uniform ? counts.size() : 1u)) {
        return false;
    }
    out.reserve(points);
    for (std::size_t i = 0; i < counts.size(); ++i) {
        if (counts[i] < 0 || static_cast<std::size_t>(counts[i]) > points - out.size()) { return false; }
        for (int k = 0; k < counts[i]; ++k) { out.push_back(values[uniform ? i : 0u]); }
    }
    return out.size() == points;
}

[[nodiscard]] std::vector<CurveUvSource> read_curve_uvs(
    const UsdSample &sample, const pxr::UsdPrim &prim,
    const pxr::VtArray<int> &counts, std::size_t point_count, std::size_t varying,
    const std::optional<UsdCurveUvPair> &pair,
    std::vector<std::string> &diagnostics) {
    std::vector<CurveUvSource> result;
    const auto api = pxr::UsdGeomPrimvarsAPI{prim};
    using Domain = CurveUvSource::Domain;
    const auto domain = [&](const pxr::TfToken &interpolation) -> std::pair<Domain, std::size_t> {
        if (interpolation == pxr::UsdGeomTokens->constant) { return {Domain::constant, 1u}; }
        if (interpolation == pxr::UsdGeomTokens->uniform) { return {Domain::uniform, counts.size()}; }
        if (interpolation == pxr::UsdGeomTokens->vertex) { return {Domain::vertex, point_count}; }
        if (interpolation == pxr::UsdGeomTokens->varying) { return {Domain::varying, varying}; }
        return {Domain::constant, 0u};
    };
    for (const auto &pv : api.FindPrimvarsWithInheritance()) {
        if (!pv || !pv.HasValue()) { continue; }
        const auto type = pv.GetTypeName();
        const auto name = pv.GetPrimvarName().GetString();
        const bool texcoord = type == pxr::SdfValueTypeNames->TexCoord2fArray ||
                              type == pxr::SdfValueTypeNames->TexCoord2f;
        if (!texcoord && name != "st" && name != "uv" && name != "UVMap" &&
            type != pxr::SdfValueTypeNames->Float2Array &&
            type != pxr::SdfValueTypeNames->Float2) { continue; }
        const auto report = [&](std::string message) {
            diagnostics.emplace_back(prim.GetPath().GetString() +
                                     " primvars:" + name + " " + message);
        };
        if (pv.GetElementSize() != 1) {
            report("has unsupported UV elementSize " + std::to_string(pv.GetElementSize()));
            continue;
        }
        const auto interpolation = pv.GetInterpolation();
        const auto [kind, expected] = domain(interpolation);
        CurveUvSource src{.name = name, .domain = kind};
        if (!expected) {
            report("has unsupported UV interpolation or topology " + interpolation.GetString());
            continue;
        }
        if (!type.IsArray() && src.domain == Domain::constant && !pv.IsIndexed()) {
            pxr::GfVec2f value;
            if (sample.primvar(pv, &value)) { src.values.push_back(value); }
        } else if (!sample.flattened(pv, &src.values)) {
            report("could not be read as indexed or unindexed float2 UVs");
            continue;
        }
        if (src.values.size() != expected) {
            // Some writers allocate extra, zero-filled blocks. Only the first
            // contiguous vertex domain is addressable. Never infer a stride,
            // truncate indexed data or accept an undersized layer.
            const auto *data = src.values.cdata();
            const auto size = src.values.size();
            if (src.domain == Domain::vertex && !pv.IsIndexed() && size > expected &&
                size % expected == 0u &&
                std::all_of(data + expected, data + size, [](const auto &v) {
                    return v[0] == 0.0f && v[1] == 0.0f;
                })) {
                report("uses " + std::to_string(expected) + " vertex UVs with " +
                       std::to_string(size - expected) + " extra zero values ignored");
            } else {
                report("has " + std::to_string(size) + " UVs, expected " +
                       std::to_string(expected) + " at " + interpolation.GetString());
                continue;
            }
        }
        result.emplace_back(std::move(src));
    }
    // Scalar attributes need an explicit mapping. A malformed or blocked
    // authored st must not be masked by a seemingly plausible substitute.
    if (!pair || prim.HasAttribute(pxr::TfToken{"primvars:st"}) ||
        api.FindPrimvarWithInheritance(pxr::TfToken{"st"})) {
        return result;
    }
    const auto u = api.FindPrimvarWithInheritance(pxr::TfToken{pair->u});
    const auto v = api.FindPrimvarWithInheritance(pxr::TfToken{pair->v});
    const auto names = "primvars:" + pair->u + " and primvars:" + pair->v;
    const auto report = [&](const std::string &reason) {
        diagnostics.emplace_back(prim.GetPath().GetString() + " " + reason + " " + names);
    };
    if (!u || !v || u.GetInterpolation() != v.GetInterpolation()) {
        report("missing or incompatible curve UV pair");
        return result;
    }
    const auto [kind, expected] = domain(u.GetInterpolation());
    const auto scalar = [&](const pxr::UsdGeomPrimvar &pv, pxr::VtArray<float> &values) {
        if (pv.GetElementSize() != 1) { return false; }
        if (pv.GetTypeName() == pxr::SdfValueTypeNames->Float &&
            kind == Domain::constant && !pv.IsIndexed()) {
            float b{};
            if (!sample.primvar(pv, &b)) { return false; }
            values.push_back(b);
            return true;
        }
        return pv.GetTypeName() == pxr::SdfValueTypeNames->FloatArray &&
               sample.flattened(pv, &values) && values.size() == expected;
    };
    pxr::VtArray<float> us, vs;
    if (!expected || !scalar(u, us) || !scalar(v, vs)) {
        report("invalid curve UV data in");
        return result;
    }
    CurveUvSource src{.name = "st", .domain = kind};
    src.values.reserve(expected);
    for (std::size_t i = 0; i < expected; ++i) {
        if (!std::isfinite(us[i]) || !std::isfinite(vs[i])) {
            report("non-finite curve UV data in");
            return result;
        }
        src.values.push_back(pxr::GfVec2f{us[i], vs[i]});
    }
    result.emplace_back(std::move(src));
    report("mapped missing curve st from");
    return result;
}

// Convert each non-empty cubic polynomial knot span to one equivalent
// cardinal span. The de Boor blossom gives its four Bezier controls using
// only the original knot values. Inverting the uniform B-spline-to-Bezier
// matrix then lets the shared spline kernel trace exactly this span, with
// the original number of intervals even when neighboring knots are uneven.
// Varying homogeneous weights or trimmed ranges need a different evaluator.
[[nodiscard]] bool prepare_cubic_nurbs(
    const pxr::UsdGeomNurbsCurves &nurbs, const UsdSample &sample,
    pxr::VtArray<int> &counts, pxr::VtArray<pxr::GfVec3f> &points,
    CurveWidths &diameters, std::vector<CurveUvSource> *layers, CurveNormals *normals) {
    auto &widths = diameters.values;
    const bool vertex_widths = widths.size() > 1u &&
        diameters.interpolation == pxr::UsdGeomTokens->vertex;
    pxr::VtArray<int> orders;
    pxr::VtArray<double> knots, weights;
    pxr::VtArray<pxr::GfVec2d> ranges;
    if (!sample.attribute(nurbs.GetOrderAttr(), &orders) ||
        !sample.attribute(nurbs.GetKnotsAttr(), &knots)) return false;
    sample.attribute(nurbs.GetRangesAttr(), &ranges);
    sample.attribute(nurbs.GetPointWeightsAttr(), &weights);
    if (orders.size() != counts.size() ||
        (!ranges.empty() && ranges.size() != counts.size()) ||
        (!weights.empty() && weights.size() != points.size()) ||
        !diameters.supported(counts.size(), points.size())) return false;

    std::vector<pxr::VtArray<pxr::GfVec2f>> expanded_uvs(layers ? layers->size() : 0u);
    pxr::VtArray<pxr::GfVec3f> expanded;
    pxr::VtArray<float> expanded_widths;
    CurveNormals expanded_normals;
    pxr::VtArray<int> expanded_counts;
    std::size_t start = 0, base = 0;
    for (std::size_t c = 0; c < counts.size(); ++c) {
        if (orders[c] != 4 || counts[c] < 4) return false;
        const std::size_t n = static_cast<std::size_t>(counts[c]);
        if (n > points.size() - start || n + 4 > knots.size() - base) return false;
        const auto *u = knots.cdata() + base;
        if (!(u[3] < u[n]) || (!ranges.empty() &&
            (ranges[c][0] != u[3] || ranges[c][1] != u[n]))) return false;
        for (std::size_t j = 0; j < n + 4; ++j)
            if (!std::isfinite(u[j]) || (j && u[j] < u[j-1])) return false;
        for (std::size_t j = start; j < start + n; ++j) {
            if (!weights.empty() && (!(weights[j] > 0.) || !std::isfinite(weights[j]) ||
                                     weights[j] != weights[start])) return false;
        }
        const auto offset = expanded.size();
        for (std::size_t k = 0; k + 3 < n; ++k) {
            const double lo = u[k+3], hi = u[k+4];
            if (lo == hi) continue;
            std::array<pxr::GfVec3f, 4> span{};
            std::array<float, 4> span_widths{};
            const auto controls = [&](const auto &value) {
                const auto blossom = [&](int high) {
                    double p[4];
                    for (int j = 0; j < 4; ++j) {
                        p[j] = value(start + k + static_cast<std::size_t>(j));
                    }
                    for (int r = 1; r <= 3; ++r) {
                        const auto t = r <= 3-high ? lo : hi;
                        for (int j = 3; j >= r; --j) {
                            const auto left = u[k + static_cast<std::size_t>(j)], right = u[k + static_cast<std::size_t>(j + 4 - r)];
                            const auto f = (t-left)/(right-left);
                            p[j] = (1.-f)*p[j-1] + f*p[j];
                        }
                    }
                    return p[3];
                };
                const auto a = blossom(0), b = blossom(1), d = blossom(2), e = blossom(3);
                return std::array<double, 4>{6*a-7*b+2*d, 2*b-d, 2*d-b, 6*e-7*d+2*b};
            };
            for (int axis = 0; axis < (vertex_widths ? 4 : 3); ++axis) {
                const auto q = controls([&](std::size_t i) {
                    return axis == 3 ? widths.cdata()[i] : points.cdata()[i][axis];
                });
                for (int j = 0; j < 4; ++j) {
                    const auto value = static_cast<float>(q[j]);
                    if (!std::isfinite(value) || (axis == 3 && value < 0.f)) return false;
                    if (axis == 3) span_widths[j] = value;
                    else span[j][axis] = value;
                }
            }
            if (normals && !normals->empty()) {
                std::array<pxr::GfVec3f, 4> frame{};
                for (int axis = 0; axis < 3; ++axis) {
                    const auto src = controls([&](std::size_t i) { return normals->cdata()[i][axis]; });
                    for (int j = 0; j < 4; ++j) {
                        frame[j][axis] = static_cast<float>(src[j]);
                        if (!std::isfinite(frame[j][axis])) { return false; }
                    }
                }
                for (const auto &n : frame) { expanded_normals.push_back(n); }
            }
            for (std::size_t l = 0; l < expanded_uvs.size(); ++l) {
                const auto &layer = (*layers)[l];
                if (layer.domain != CurveUvSource::Domain::vertex) { continue; }
                const auto a = controls([&](std::size_t i) { return layer.values[i][0]; });
                const auto b = controls([&](std::size_t i) { return layer.values[i][1]; });
                for (std::size_t j = 0; j < 4; ++j) {
                    const auto s = static_cast<float>(a[j]);
                    const auto t = static_cast<float>(b[j]);
                    if (!std::isfinite(s) || !std::isfinite(t)) { return false; }
                    expanded_uvs[l].push_back(pxr::GfVec2f{s, t});
                }
            }
            for (int j = 0; j < 4; ++j) {
                expanded.push_back(span[j]);
                if (vertex_widths) expanded_widths.push_back(span_widths[j]);
            }
        }
        if (expanded.size() == offset || expanded.size()-offset > static_cast<std::size_t>(std::numeric_limits<int>::max())) return false;
        expanded_counts.push_back(static_cast<int>(expanded.size()-offset));
        start += n;
        base += n + 4;
    }
    if (start != points.size() || base != knots.size()) return false;
    for (std::size_t l = 0; l < expanded_uvs.size(); ++l) {
        if (!expanded_uvs[l].empty()) { (*layers)[l].values = std::move(expanded_uvs[l]); }
    }
    points = std::move(expanded);
    if (normals) *normals = std::move(expanded_normals);
    if (vertex_widths) widths = std::move(expanded_widths);
    counts = std::move(expanded_counts);
    return true;
}

} // namespace psycles::frontend_usd::stage_detail

#endif // PSYCLES_HAS_OPENUSD
