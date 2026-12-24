#include "openusd_stage_import.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

auto UsdSceneSession::StageImport::build_curve_chunks(const pxr::UsdGeomCurves &curves,
        pxr::VtArray<int> vcounts,
        const std::string &geom_name,
        const std::string &reg_key_prefix,
        contract::MaterialId mat_id,
        bool is_ri_surface,
        std::vector<contract::GeometryId> &out_gids) -> bool {
    const auto curve_timer = profile.measure(profile.curve);
    pxr::VtArray<pxr::GfVec3f> points;
    sample.attribute(curves.GetPointsAttr(), &points);
    const auto layout = read_curve_layout(sample, curves, vcounts, points.size());
    const auto reject = [&](const std::string &why) {
        out.stats.unsupported_curves += std::max<std::uint64_t>(vcounts.size(), 1u);
        out.diagnostics.emplace_back(geom_name + " " + why);
        return false;
    };
    if (!layout) { return reject("invalid or unsupported curve basis, wrap or topology"); }
    const auto c_basis = layout->basis;
    auto widths = read_curve_widths(sample, curves);
    auto uv_sources = read_curve_uvs(sample, curves.GetPrim(), vcounts, points.size(),
                                     layout->varying, options.curve_uv_pair, out.diagnostics);
    CurveNormals normals;
    bool varying_normals{};
    if (!read_curve_normals(sample, curves, vcounts, points.size(), layout->varying,
                            normals, varying_normals, out.diagnostics)) {
        return reject("invalid or unsupported curve normals");
    }
    if (!prepare_curve_controls(curves, sample, vcounts, points, widths, *layout,
                                &uv_sources, &normals)) {
        if (!widths.supported(vcounts.size(), points.size(), layout->varying)) {
            return reject("invalid or unsupported curve widths (" +
                          widths.interpolation.GetString() +
                          ", count=" + std::to_string(widths.values.size()) + ")");
        }
        return reject("unsupported NURBS (requires complete cubic polynomial knot spans)");
    }
    const bool varying_widths = widths.interpolation == pxr::UsdGeomTokens->varying &&
                                !widths.values.empty();
    const std::size_t min_pts = layout->minimum_points();
    constexpr std::size_t kMaxCurvesPerChunk = 1'000'000u;
    std::size_t varying_cursor = 0u;
    const std::size_t total_c = vcounts.size();
    std::size_t pt_cursor = 0u;
    std::optional<bool> explicit_roundcurve;
    {
        const pxr::UsdGeomPrimvarsAPI pv_api{curves.GetPrim()};
        auto check_round_attr = [&](const pxr::UsdAttribute &attr) -> std::optional<bool> {
            if (!attr || !attr.HasValue()) { return std::nullopt; }
            int iv = 0;
            if (sample.attribute(attr, &iv)) { return iv != 0; }
            bool bv = false;
            if (sample.attribute(attr, &bv)) { return bv; }
            return std::nullopt;
        };
        if (const auto pv = pv_api.FindPrimvarWithInheritance(pxr::TfToken("ri:dice:roundcurve"))) {
            explicit_roundcurve = check_round_attr(pv.GetAttr());
        }
        if (!explicit_roundcurve) {
            explicit_roundcurve = check_round_attr(
                curves.GetPrim().GetAttribute(pxr::TfToken("ri:dice:roundcurve")));
        }
    }
    const bool ri_ribbon_fallback =
        normals.empty() && contract::curve_uses_four_controls(c_basis) &&
        (explicit_roundcurve.has_value() ? !*explicit_roundcurve : is_ri_surface);
    for (std::size_t c_start = 0u, chunk_idx = 0u; c_start < total_c;
         c_start += kMaxCurvesPerChunk, ++chunk_idx) {
        const std::size_t c_end =
            std::min(total_c, c_start + kMaxCurvesPerChunk);
        contract::CurveGeometryDesc geom;
        geom.name = (total_c > kMaxCurvesPerChunk)
                        ? (geom_name + "#chunk" + std::to_string(chunk_idx))
                        : geom_name;
        geom.shape = ri_ribbon_fallback
                         ? contract::CurveShape::ribbon
                         : basis_curves::shape(c_basis, !normals.empty());
        geom.ray_facing_normals = ri_ribbon_fallback;
        geom.linear_radii = varying_widths && c_basis != contract::CurveBasis::linear;
        geom.linear_normals = varying_normals && c_basis != contract::CurveBasis::linear;
        geom.basis = c_basis;
        geom.subdivisions = 2u;
        geom.material_slots.push_back(mat_id);
        for (const auto name : {"st", "uv", "UVMap"}) {
            if (std::any_of(uv_sources.begin(), uv_sources.end(),
                            [&](const auto &src) { return src.name == name; })) {
                geom.default_uv_layer = name;
                break;
            }
        }
        for (std::size_t ci = c_start; ci < c_end; ++ci) {
            const std::size_t cnt =
                static_cast<std::size_t>(std::max(0, vcounts[ci]));
            if (pt_cursor + cnt > points.size()) {
                pt_cursor = points.size();
                break;
            }
            if (cnt >= min_pts) {
                if (layout->key_count(cnt) >
                    std::numeric_limits<std::uint32_t>::max() - geom.keys.size()) {
                    return reject("curve chunk exceeds uint32 key indexing");
                }
                geom.curve_first_key.push_back(
                    static_cast<std::uint32_t>(geom.keys.size()));
                geom.curve_material_slots.push_back(0u);
                for (const auto &src : uv_sources) {
                    src.append(geom, *layout, ci, pt_cursor, varying_cursor, cnt);
                }
                layout->visit_keys(cnt, [&](std::size_t k, std::size_t knot) {
                    const auto point = pt_cursor + k;
                    const auto varying = varying_cursor + knot;
                    const auto &pt = points.cdata()[point];
                    const float rad = widths.radius(ci, varying_widths ? varying : point);
                    geom.keys.push_back({pt[0], pt[1], pt[2], rad});
                    if (!normals.empty()) {
                        const auto &n = normals.cdata()[varying_normals ? varying : point];
                        geom.orientation_normals.push_back({n[0], n[1], n[2]});
                    }
                });
                if (!layout->finish_strand(geom)) {
                    return reject("non-finite pinned curve endpoint");
                }
            }
            pt_cursor += cnt;
            varying_cursor += layout->varying_count(cnt);
        }
        if (!geom.curve_first_key.empty()) {
            const std::uint64_t emitted_in_chunk = geom.curve_first_key.size();
            const contract::GeometryId gid{session._next_id++};
            delta.emplace<contract::UpsertCurveGeometry>(gid, std::move(geom));
            if (!reg_key_prefix.empty()) {
                session._geometry_ids.try_emplace(
                    reg_key_prefix + "#c" + std::to_string(chunk_idx), gid);
            }
            out_gids.push_back(gid);
            ++out.stats.emitted_geometries;
            ++out.stats.emitted_curve_geometries;
            out.stats.emitted_curves += emitted_in_chunk;
        }
    }
    return !out_gids.empty();
}

auto UsdSceneSession::StageImport::max_axis_scale(const Mat4f &m) noexcept -> float {
    auto len = [&](int c) noexcept {
        const float x = m.elements[c * 4 + 0];
        const float y = m.elements[c * 4 + 1];
        const float z = m.elements[c * 4 + 2];
        return std::sqrt(x * x + y * y + z * z);
    };
    return std::max({len(0), len(1), len(2)});
}

auto UsdSceneSession::StageImport::raw_cage_equal(const RawCageKey &a, const RawCageKey &b) -> bool {
    if (a.display != b.display &&
        (!a.display || !b.display || *a.display != *b.display)) return false;
    if (a.mat_id != b.mat_id || a.is_left_handed != b.is_left_handed ||
        a.subdiv_scheme != b.subdiv_scheme || a.normals_interp != b.normals_interp ||
        a.uv.interpolation != b.uv.interpolation || a.has_ptex_offsets != b.has_ptex_offsets ||
        a.has_single_ptex_offset != b.has_single_ptex_offset ||
        a.single_ptex_offset != b.single_ptex_offset ||
        a.interp_boundary != b.interp_boundary ||
        a.face_varying_linear != b.face_varying_linear ||
        a.triangle_rule != b.triangle_rule || a.subset_family != b.subset_family ||
        a.policy.valid != b.policy.valid ||
        a.policy.adaptive_outside != b.policy.adaptive_outside ||
        a.policy.minimum_level != b.policy.minimum_level ||
        a.policy.uniform_level != b.policy.uniform_level ||
        a.has_authored_creases_or_corners != b.has_authored_creases_or_corners ||
        a.subset_bindings.size() != b.subset_bindings.size()) {
        return false;
    }
    if (a.named.size() != b.named.size()) return false;
    for (const auto &[name, x] : a.named) {
        const auto it = b.named.find(name);
        if (it == b.named.end()) return false;
        const auto &y = it->second;
        if (x.interpolation != y.interpolation || !vt_eq(x.values, y.values) ||
            !vt_eq(x.indices, y.indices) ||
            !vt_eq(x.face_varying_indices, y.face_varying_indices)) return false;
    }
    if (!vt_eq(a.points, b.points) || !vt_eq(a.counts, b.counts) ||
        !vt_eq(a.indices, b.indices) || !vt_eq(a.src_normals, b.src_normals) ||
        !vt_eq(a.uv.values, b.uv.values) || !vt_eq(a.uv.indices, b.uv.indices) ||
        !vt_eq(a.uv.face_varying_indices, b.uv.face_varying_indices) ||
        !vt_eq(a.ptex_offsets, b.ptex_offsets) ||
        !vt_eq(a.crease_indices, b.crease_indices) ||
        !vt_eq(a.crease_lengths, b.crease_lengths) ||
        !vt_eq(a.crease_sharpnesses, b.crease_sharpnesses) ||
        !vt_eq(a.corner_indices, b.corner_indices) ||
        !vt_eq(a.corner_sharpnesses, b.corner_sharpnesses) ||
        !vt_eq(a.holes, b.holes)) {
        return false;
    }
    for (std::size_t i = 0u; i < a.subset_bindings.size(); ++i) {
        if (a.subset_bindings[i].first != b.subset_bindings[i].first ||
            !vt_eq(a.subset_bindings[i].second, b.subset_bindings[i].second)) {
            return false;
        }
    }
    return true;
}

auto UsdSceneSession::StageImport::hash_raw_cage(const RawCageKey &k) noexcept -> std::uint64_t {
    std::uint64_t h = k.points.size();
    const auto mix = [&](std::uint64_t w) noexcept {
        h = (h ^ w) * 1099511628211ull;
    };
    mix(k.counts.size());
    mix(k.indices.size());
    mix(k.mat_id.value);
    mix(static_cast<std::uint64_t>(k.is_left_handed));
    mix(k.subdiv_scheme.Hash());
    if (k.policy.uniform_level) mix(1u + static_cast<unsigned>(*k.policy.uniform_level));
    mix(k.src_normals.size());
    mix(k.uv.values.size());
    for (const auto &[name, uv] : k.named) {
        mix(std::hash<std::string>{}(name));
        mix(uv.values.size());
    }
    mix(static_cast<std::uint64_t>(k.single_ptex_offset));
    mix(static_cast<std::uint64_t>(k.has_authored_creases_or_corners));
    mix(k.subset_bindings.size());
    if (!k.points.empty()) {
        for (const std::size_t idx : {std::size_t{0}, k.points.size() / 2u, k.points.size() - 1u}) {
            const auto &p = k.points[idx];
            mix(std::bit_cast<std::uint32_t>(p[0]));
            mix(std::bit_cast<std::uint32_t>(p[1]));
            mix(std::bit_cast<std::uint32_t>(p[2]));
        }
    }
    return h;
}

auto UsdSceneSession::StageImport::read_raw_cage(const pxr::UsdGeomMesh &mesh_schema,
        contract::MaterialId mat_id,
        const std::vector<FaceBinding> &bindings,
        RawCageKey &key) -> bool {
    if (!sample.attribute(mesh_schema.GetPointsAttr(), &key.points) ||
        key.points.empty()) {
        return false;
    }
    if (!sample.attribute(mesh_schema.GetFaceVertexCountsAttr(), &key.counts) ||
        !sample.attribute(mesh_schema.GetFaceVertexIndicesAttr(), &key.indices) ||
        key.counts.empty() || key.indices.empty()) {
        return false;
    }
    pxr::TfToken orient = pxr::UsdGeomTokens->rightHanded;
    sample.attribute(mesh_schema.GetOrientationAttr(), &orient);
    key.is_left_handed = (orient == pxr::UsdGeomTokens->leftHanded);
    key.subdiv_scheme = pxr::UsdGeomTokens->catmullClark;
    sample.attribute(mesh_schema.GetSubdivisionSchemeAttr(), &key.subdiv_scheme);
    const pxr::UsdGeomPrimvarsAPI pv_api(mesh_schema);
    auto read_faces = [&](const pxr::UsdGeomPrimvar &pv, bool allow_base) {
        if (!pv || !pv.HasValue()) { return false; }
        if (allow_base && pv.GetTypeName() == pxr::SdfValueTypeNames->Int) {
            key.has_single_ptex_offset = sample.primvar(pv, &key.single_ptex_offset);
            return key.has_single_ptex_offset;
        }
        if (pv.GetTypeName() != pxr::SdfValueTypeNames->IntArray) { return false; }
        const bool read = pv.IsIndexed()
            ? sample.flattened(pv, &key.ptex_offsets)
            : sample.primvar(pv, &key.ptex_offsets);
        if (!read || key.ptex_offsets.empty()) { return false; }
        if (allow_base && key.ptex_offsets.size() == 1u &&
            pv.GetInterpolation() == pxr::UsdGeomTokens->constant) {
            key.single_ptex_offset = key.ptex_offsets.front();
            key.has_single_ptex_offset = true;
            key.ptex_offsets.clear();
        } else {
            key.has_ptex_offsets = true;
        }
        return true;
    };
    static const pxr::TfToken offset_name("ptexFaceOffset");
    static const pxr::TfToken index_name("ptexFaceIndex");
    static const pxr::TfToken glimpse_offset("glimpse:userData:ptexFaceIndexOffset");
    if (!read_faces(pv_api.GetPrimvar(offset_name), true) &&
        !read_faces(pv_api.GetPrimvar(index_name), false)) {
        read_faces(pv_api.FindPrimvarWithInheritance(glimpse_offset), true);
    }
    key.normals_interp = pxr::UsdGeomTokens->faceVarying;
    if (const auto pv_n = pv_api.GetPrimvar(pxr::TfToken("normals"));
        pv_n && pv_n.HasAuthoredValue()) {
        if (sample.flattened(pv_n, &key.src_normals) && !key.src_normals.empty()) {
            key.normals_interp = pv_n.GetInterpolation();
        } else {
            key.src_normals.clear();
        }
    }
    if (key.src_normals.empty() &&
        mesh_schema.GetNormalsAttr().HasAuthoredValue() &&
        sample.attribute(mesh_schema.GetNormalsAttr(), &key.src_normals) &&
        !key.src_normals.empty()) {
        key.normals_interp = mesh_schema.GetNormalsInterpolation();
    }
    key.uv = read_default_mesh_uv(sample, pv_api, options.adaptive_subdivision);
    key.named = named_uvs(pv_api, mat_id, bindings);
    if (key.subdiv_scheme == pxr::UsdGeomTokens->catmullClark) {
        key.interp_boundary = pxr::UsdGeomTokens->edgeAndCorner;
        sample.attribute(mesh_schema.GetInterpolateBoundaryAttr(), &key.interp_boundary);
        sample.attribute(mesh_schema.GetCreaseIndicesAttr(), &key.crease_indices);
        sample.attribute(mesh_schema.GetCreaseLengthsAttr(), &key.crease_lengths);
        sample.attribute(mesh_schema.GetCreaseSharpnessesAttr(), &key.crease_sharpnesses);
        sample.attribute(mesh_schema.GetCornerIndicesAttr(), &key.corner_indices);
        sample.attribute(mesh_schema.GetCornerSharpnessesAttr(), &key.corner_sharpnesses);
        sample.attribute(mesh_schema.GetHoleIndicesAttr(), &key.holes);
        sample.attribute(mesh_schema.GetFaceVaryingLinearInterpolationAttr(),
                         &key.face_varying_linear);
        sample.attribute(mesh_schema.GetTriangleSubdivisionRuleAttr(), &key.triangle_rule);
        key.policy = subdivision_policy(mesh_schema.GetPrim());
        key.has_authored_creases_or_corners =
            mesh_schema.GetCreaseIndicesAttr().HasAuthoredValue() ||
            mesh_schema.GetCornerIndicesAttr().HasAuthoredValue();
    }
    key.display = find_display(mesh_schema.GetPrim());
    key.mat_id = mat_id;
    if (!bindings.empty()) {
        key.subset_family = pxr::UsdShadeMaterialBindingAPI(mesh_schema.GetPrim())
            .GetMaterialBindSubsetsFamilyType();
        key.subset_bindings.reserve(bindings.size());
        for (const auto &binding : bindings) {
            pxr::VtIntArray faces;
            sample.attribute(binding.subset.GetIndicesAttr(), &faces);
            key.subset_bindings.emplace_back(binding.material.value, std::move(faces));
        }
    }
    return true;
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
