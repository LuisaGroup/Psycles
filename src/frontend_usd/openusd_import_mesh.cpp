#include "openusd_stage_import.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

auto UsdSceneSession::StageImport::subset_error(const pxr::UsdPrim &prim, const char *reason,
        MeshReport *report) -> void {
    auto &messages = report ? report->diagnostics : out.diagnostics;
    messages.emplace_back("USD materialBind at " + prim.GetPath().GetString() + ": " + reason);
    (report ? report->bad_subset : bad_subset) = true;
}

auto UsdSceneSession::StageImport::resolve_face_bindings(const pxr::UsdPrim &prim, const ResolvedBoundMaterial &parent) -> std::vector<FaceBinding> {
    std::vector<FaceBinding> result;
    if (prim.GetFilteredChildren(pxr::UsdTraverseInstanceProxies()).empty()) { return result; }
    auto api = pxr::UsdShadeMaterialBindingAPI(prim);
    for (const auto &subset : api.GetMaterialBindSubsets()) {
        pxr::TfToken element;
        sample.attribute(subset.GetElementTypeAttr(), &element);
        if (element != pxr::UsdGeomTokens->face) {
            subset_error(subset.GetPrim(), "only face subsets are supported for mesh materials");
            continue;
        }
        const auto material = resolve_bound_material(prim, nullptr, subset.GetPrim());
        const auto &a = parent.disp, &b = material.disp;
        if (options.enable_displacement && (a.enabled || b.enabled) &&
            (a.enabled != b.enabled || a.amount != b.amount || a.remap_mode != b.remap_mode ||
             a.center != b.center || a.height != b.height || a.depth != b.depth ||
             !std::equal(a.multiply_terms.begin(), a.multiply_terms.end(),
                         b.multiply_terms.begin(), b.multiply_terms.end(),
                         [](const auto &x, const auto &y) { return x.ptex_path == y.ptex_path; }))) {
            subset_error(subset.GetPrim(), "independent displacement on a face subset is unsupported");
        }
        result.push_back({subset, material.id});
    }
    return result;
}

auto UsdSceneSession::StageImport::requested_uvs(contract::MaterialId material,
        const std::vector<FaceBinding> &bindings) -> std::set<std::string> {
    std::set<std::string> names;
    const auto collect = [&](contract::MaterialId id) {
        const auto it = material_uv_names.find(id.value);
        if (it != material_uv_names.end()) names.insert(it->second.begin(), it->second.end());
    };
    collect(material);
    for (const auto &b : bindings) collect(b.material);
    return names;
}

auto UsdSceneSession::StageImport::named_uvs(const pxr::UsdGeomPrimvarsAPI &api, contract::MaterialId material,
        const std::vector<FaceBinding> &bindings) -> NamedUVs {
    NamedUVs result;
    for (const auto &name : requested_uvs(material, bindings)) {
        const auto primvar = api.GetPrimvar(pxr::TfToken{name});
        result.emplace(name, read_mesh_uv(sample, primvar, options.adaptive_subdivision));
    }
    return result;
}

auto UsdSceneSession::StageImport::uv_key(contract::MaterialId material, const std::vector<FaceBinding> &bindings) -> std::string {
    std::string suffix;
    for (const auto &name : requested_uvs(material, bindings)) suffix += "|uv=" + name;
    return suffix;
}

auto UsdSceneSession::StageImport::independent_domain(contract::MaterialId material,
        const std::vector<FaceBinding> &bindings,
        const PtexDisplacementSpec &disp) -> bool {
    return !material_ptex_paths.contains(material.value) &&
           std::none_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
               return material_ptex_paths.contains(binding.material.value);
           }) &&
           !(options.enable_displacement && disp.enabled);
}

auto UsdSceneSession::StageImport::convert_mesh_data(const pxr::UsdGeomMesh &mesh_prim,
        const Mat4f *bake_transform,
        const Mat4f &world_for_size,
        contract::MaterialId mat_id,
        const PtexDisplacementSpec &disp_spec,
        const std::vector<FaceBinding> &bindings,
        contract::TriangleMeshDesc &dst_mesh,
        bool is_pi_prototype,
        MeshReport *report,
        std::span<const Mat4f> extra_placements,
        std::optional<int> forced_uniform_subdiv_level) -> bool {
    const auto mesh_timer = profile.measure(report ? report->timing : profile.mesh);
    pxr::VtArray<pxr::GfVec3f> points;
    if (!sample.attribute(mesh_prim.GetPointsAttr(), &points) ||
        points.empty()) {
        return false;
    }
    pxr::VtArray<int> counts;
    pxr::VtArray<int> indices;
    if (!sample.attribute(mesh_prim.GetFaceVertexCountsAttr(), &counts) ||
        !sample.attribute(mesh_prim.GetFaceVertexIndicesAttr(), &indices) ||
        counts.empty() || indices.empty()) {
        return false;
    }

    pxr::TfToken orient = pxr::UsdGeomTokens->rightHanded;
    sample.attribute(mesh_prim.GetOrientationAttr(), &orient);
    const bool is_left_handed =
        (orient == pxr::UsdGeomTokens->leftHanded);

    pxr::TfToken subdiv_scheme = pxr::UsdGeomTokens->catmullClark;
    sample.attribute(mesh_prim.GetSubdivisionSchemeAttr(), &subdiv_scheme);
    const bool is_catmull_clark =
        (subdiv_scheme == pxr::UsdGeomTokens->catmullClark);

    // Read optional Ptex face offsets.
    const pxr::UsdGeomPrimvarsAPI pv_api(mesh_prim);
    pxr::VtArray<int> ptex_offsets;
    int single_ptex_offset = 0;
    bool has_ptex_offsets = false;
    bool has_single_ptex_offset = false;
    // The Glimpse user-data primvar and ptexFaceOffset name the same
    // domain. Select one source before resolving mesh-local Ptex files.
    // An explicit face table already contains absolute face numbers.
    const auto read_faces = [&](const pxr::UsdGeomPrimvar &pv, bool allow_base) {
        if (!pv || !pv.HasValue()) { return false; }
        if (allow_base && pv.GetTypeName() == pxr::SdfValueTypeNames->Int) {
            has_single_ptex_offset = sample.primvar(pv, &single_ptex_offset);
            return has_single_ptex_offset;
        }
        if (pv.GetTypeName() != pxr::SdfValueTypeNames->IntArray) { return false; }
        const bool read = pv.IsIndexed()
            ? sample.flattened(pv, &ptex_offsets)
            : sample.primvar(pv, &ptex_offsets);
        if (!read || ptex_offsets.empty()) { return false; }
        if (allow_base && ptex_offsets.size() == 1u &&
            pv.GetInterpolation() == pxr::UsdGeomTokens->constant) {
            single_ptex_offset = ptex_offsets.front();
            has_single_ptex_offset = true;
        } else {
            has_ptex_offsets = true;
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
    bool transpose_ptex_uvs = false;
#ifdef PSYCLES_HAS_PTEX
    if (!report && !has_ptex_offsets && (single_ptex_offset > 0 || is_left_handed) &&
        std::all_of(counts.begin(), counts.end(), [](int n) { return n == 4; })) {
        // Some USD packages retain the original shared-atlas scalar on a
        // mesh whose bound Ptex files were split out into local face order.
        // Choose the address space before this source mesh is subdivided,
        // split into chunks, or merged with other independently bound meshes.
        bool local = false;
        bool other = false;
        bool all_files_reversed = is_left_handed;
        auto check_file = [&](const std::filesystem::path &path) {
            if (static_cast<std::size_t>(whole_quad_face_count(path)) != counts.size()) {
                other = true;
                return;
            }
            local = true;
            if (all_files_reversed) {
                // A flipped USD winding alone says nothing about texel order.
                // Disney's left-handed mesh variants sometimes reverse the
                // corners around vertex zero relative to the Ptex metadata.
                Ptex::String error;
                Ptex::PtexPtr<Ptex::PtexTexture> tex(
                    Ptex::PtexTexture::open(path.string().c_str(), error, false));
                Ptex::PtexPtr<Ptex::PtexMetaData> meta(tex ? tex->getMetaData() : nullptr);
                const std::int32_t *vertices = nullptr;
                int n = 0;
                if (meta) meta->getValue("PtexFaceVertIndices", vertices, n);
                all_files_reversed = vertices && n > 0 &&
                    static_cast<std::size_t>(n) == indices.size() &&
                    indices.size() == 4u * counts.size() &&
                    !std::equal(indices.begin(), indices.end(), vertices);
                for (std::size_t i = 0; all_files_reversed && i < indices.size(); i += 4u) {
                    all_files_reversed = vertices[i] == indices[i] &&
                        vertices[i + 1u] == indices[i + 3u] &&
                        vertices[i + 2u] == indices[i + 2u] &&
                        vertices[i + 3u] == indices[i + 1u];
                }
            }
        };
        const auto check_material = [&](contract::MaterialId id) {
            if (const auto it = material_ptex_paths.find(id.value);
                it != material_ptex_paths.end()) {
                for (const auto &path : it->second) check_file(path);
            }
        };
        check_material(mat_id);
        for (const auto &binding : bindings) { check_material(binding.material); }
        if (options.enable_displacement && disp_spec.enabled) {
            for (const auto &term : disp_spec.multiply_terms) check_file(term.ptex_path);
        }
        if (local && !other) {
            single_ptex_offset = 0;
            transpose_ptex_uvs = all_files_reversed;
        } else if (local) {
            out.diagnostics.push_back(
                "Conflicting bound Ptex face domains at " + mesh_prim.GetPath().GetString() +
                "; preserving the authored Ptex face offset");
        }
    }
#endif
    std::vector<std::uint32_t> face_ptex_ids(counts.size());
    for (std::size_t f = 0u; f < counts.size(); ++f) {
        if (has_ptex_offsets && f < ptex_offsets.size()) {
            face_ptex_ids[f] =
                static_cast<std::uint32_t>(std::max(ptex_offsets[f], 0));
        } else if (has_single_ptex_offset) {
            face_ptex_ids[f] =
                static_cast<std::uint32_t>(std::max(single_ptex_offset, 0)) +
                static_cast<std::uint32_t>(f);
        } else {
            face_ptex_ids[f] = static_cast<std::uint32_t>(f);
        }
    }

    // Read optional normals: prefer `primvars:normals` (with ComputeFlattened
    // for indexed faceVarying/vertex primvars), then fallback to `normals` attr.
    pxr::VtArray<pxr::GfVec3f> src_normals;
    pxr::TfToken normals_interp = pxr::UsdGeomTokens->faceVarying;
    if (const auto pv_n = pv_api.GetPrimvar(pxr::TfToken("normals"));
        pv_n && pv_n.HasAuthoredValue()) {
        if (sample.flattened(pv_n, &src_normals) &&
            !src_normals.empty()) {
            normals_interp = pv_n.GetInterpolation();
        } else {
            src_normals.clear();
        }
    }
    if (src_normals.empty() &&
        mesh_prim.GetNormalsAttr().HasAuthoredValue() &&
        sample.attribute(mesh_prim.GetNormalsAttr(), &src_normals) &&
        !src_normals.empty()) {
        normals_interp = mesh_prim.GetNormalsInterpolation();
    }
    const bool normals_constant =
        !src_normals.empty() && normals_interp == pxr::UsdGeomTokens->constant;
    const bool normals_uniform =
        !src_normals.empty() &&
        normals_interp == pxr::UsdGeomTokens->uniform &&
        src_normals.size() >= counts.size();
    const bool normals_point =
        !src_normals.empty() &&
        src_normals.size() == points.size() &&
        (normals_interp == pxr::UsdGeomTokens->vertex ||
         normals_interp == pxr::UsdGeomTokens->varying);
    const bool normals_corner =
        !src_normals.empty() &&
        normals_interp == pxr::UsdGeomTokens->faceVarying &&
        src_normals.size() == indices.size();
    const bool has_authored_normals =
        normals_constant || normals_uniform || normals_point || normals_corner;

    const auto &[src_uvs, st_indices, authored_st_indices, st_interp] =
        read_default_mesh_uv(sample, pv_api, options.adaptive_subdivision);
    const bool uvs_point =
        !src_uvs.empty() && src_uvs.size() == points.size() &&
        st_indices.empty() &&
        (st_interp == pxr::UsdGeomTokens->vertex ||
         st_interp == pxr::UsdGeomTokens->varying);
    const bool uvs_corner =
        !src_uvs.empty() && !uvs_point &&
        ((!st_indices.empty() && st_indices.size() == indices.size()) ||
         src_uvs.size() == indices.size());

    // Evaluate a second chart only when requested by the material. All
    // secondary layers are stored on corners, including point inputs.
    const auto requested = named_uvs(pv_api, mat_id, bindings);
    std::vector<std::vector<Vec2f>> charts;
    std::vector<SubdivisionUV> additional;
    std::vector<std::vector<Vec2f> *> destinations;
    for (const auto &[name, uv] : requested) {
        auto corners = expand_mesh_uv(uv, points.size(), counts, indices);
        if (corners.empty()) {
            auto &messages = report ? report->diagnostics : out.diagnostics;
            messages.push_back(mesh_prim.GetPath().GetString() +
                ": missing or invalid mesh UV primvars:" + name);
            continue;
        }
        auto &layer = dst_mesh.uv_layers[name];
        layer.domain = MeshAttributeDomain::corner;
        destinations.push_back(&layer.values);
        auto &chart = charts.emplace_back(std::move(corners));
        SubdivisionUV attr{chart, {}};
        if (uv.interpolation == pxr::UsdGeomTokens->vertex) {
            attr.domain = SubdivisionUV::Domain::vertex;
        } else if (uv.interpolation == pxr::UsdGeomTokens->varying) {
            attr.domain = SubdivisionUV::Domain::varying;
        } else if (uv.interpolation == pxr::UsdGeomTokens->faceVarying) {
            attr.indices = uv.indices.empty() ? uv.face_varying_indices : uv.indices;
        }
        additional.push_back(attr);
    }
    const auto emit_charts = [&](const auto &values, std::size_t a, std::size_t b, std::size_t c) {
        for (std::size_t i = 0; i < values.size(); ++i) {
            auto &dst = *destinations[i];
            dst.push_back(values[i][a]);
            dst.push_back(values[i][b]);
            dst.push_back(values[i][c]);
        }
    };

    constexpr std::size_t kMaxSubdivCageFaces = 100000u;
    constexpr std::uint64_t kAutoSubdivMacroBudgetTris = 12000000ull;
    constexpr std::uint64_t kAutoSubdivMaxAddedTris = 20000000ull;
    const std::size_t n_faces = counts.size();
    // A refinement budget may select level zero. It must not turn off
    // the authored displacement at that level, even for dense cages.
    const bool mesh_has_disp = options.enable_displacement && disp_spec.enabled;
    auto compute_world_bbox_diag = [&]() -> float {
        Vec3f bmin{points[0][0], points[0][1], points[0][2]};
        Vec3f bmax = bmin;
        for (std::size_t i = 1u; i < points.size(); ++i) {
            bmin.x = std::min(bmin.x, points[i][0]);
            bmin.y = std::min(bmin.y, points[i][1]);
            bmin.z = std::min(bmin.z, points[i][2]);
            bmax.x = std::max(bmax.x, points[i][0]);
            bmax.y = std::max(bmax.y, points[i][1]);
            bmax.z = std::max(bmax.z, points[i][2]);
        }
        const float dx = bmax.x - bmin.x;
        const float dy = bmax.y - bmin.y;
        const float dz = bmax.z - bmin.z;
        auto col_len = [&](std::size_t c) noexcept {
            const float x = world_for_size.elements[c * 4u + 0u];
            const float y = world_for_size.elements[c * 4u + 1u];
            const float z = world_for_size.elements[c * 4u + 2u];
            return std::sqrt(x * x + y * y + z * z);
        };
        const float sx = dx * col_len(0u);
        const float sy = dy * col_len(1u);
        const float sz = dz * col_len(2u);
        return std::sqrt(sx * sx + sy * sy + sz * sz);
    };

    // Point-instancer prototypes have a separate nested transform path.
    // A quad limit patch has a single Ptex chart. Non-quad Ptex faces
    // require the subface parameterization used by uniform refinement.
    const bool displaced_quads = mesh_has_disp &&
        std::all_of(counts.begin(), counts.end(), [](int n) { return n == 4; });
    const bool adaptive = options.adaptive_subdivision && is_catmull_clark && !is_pi_prototype &&
        (displaced_quads || independent_domain(mat_id, bindings, disp_spec));
    if (options.adaptive_subdivision && is_catmull_clark && !adaptive) {
        ++(report ? report->protected_meshes : subdivision_protected);
    }
    int eff_subdiv_level = 0;
    if (is_catmull_clark) {
        if (forced_uniform_subdiv_level.has_value()) {
            eff_subdiv_level = std::clamp(*forced_uniform_subdiv_level, 0, 4);
        } else if (options.subdiv_level >= 0) {
            eff_subdiv_level = std::clamp(options.subdiv_level, 0, 3);
        } else if (const auto level = authored_uniform_level(mesh_prim.GetPrim())) {
            eff_subdiv_level = *level;
        } else if (n_faces <= kMaxSubdivCageFaces &&
                   (!is_pi_prototype || mesh_has_disp)) {
            const float world_diag_m = compute_world_bbox_diag();
            const float approx_face_m =
                world_diag_m /
                std::sqrt(std::max(static_cast<float>(n_faces), 1.0f));
            const bool is_macro_coarse = (approx_face_m >= 0.40f);
            if (is_macro_coarse) {
                if (mesh_has_disp) {
                    eff_subdiv_level = (n_faces <= 35000u) ? 2 : 1;
                } else {
                    eff_subdiv_level = (n_faces <= 16000u) ? 2 : (n_faces <= 60000u ? 1 : 0);
                }
            } else if ((mesh_has_disp || approx_face_m >= 0.12f) &&
                       world_diag_m >= 0.5f && n_faces <= 12000u) {
                eff_subdiv_level = 1;
            }
            // Adaptive faces use an independent rate. The fixed-mode
            // budget is sequential and must never be charged by workers.
            if (!adaptive && eff_subdiv_level > 0) {
                auto est_added_tris = [&](int lv) noexcept -> std::uint64_t {
                    if (lv <= 0) return 0ull;
                    return (static_cast<std::uint64_t>(n_faces) * 2ull) *
                           ((1ull << (2u * static_cast<unsigned>(lv))) - 1ull);
                };
                const std::uint64_t cap = is_macro_coarse
                                              ? kAutoSubdivMaxAddedTris
                                              : (kAutoSubdivMaxAddedTris -
                                                 std::min(kAutoSubdivMacroBudgetTris,
                                                          kAutoSubdivMaxAddedTris));
                while (eff_subdiv_level > 0 &&
                       subdiv_added_tris + est_added_tris(eff_subdiv_level) > cap) {
                    --eff_subdiv_level;
                }
                subdiv_added_tris += est_added_tris(eff_subdiv_level);
            }
        }
    }
    const bool has_authored_creases_or_corners =
        (n_faces <= kMaxSubdivCageFaces) &&
        (mesh_prim.GetCreaseIndicesAttr().HasAuthoredValue() ||
         mesh_prim.GetCornerIndicesAttr().HasAuthoredValue());
    const bool use_catmull_clark =
        is_catmull_clark &&
        (eff_subdiv_level > 0 || mesh_has_disp ||
         (!options.flat_cage && !has_authored_normals && has_authored_creases_or_corners));

    const auto *display = find_display(mesh_prim.GetPrim());
    MeshAttribute<Vec4f> *display_out = nullptr;
    if (display) {
        display_out = &dst_mesh.color_attributes[display_layer];
        display_out->domain = MeshAttributeDomain::corner;
        auto &messages = report ? report->diagnostics : out.diagnostics;
        const auto validate = [&](DisplayDomain d, std::size_t count, const char *name) {
            if (d == DisplayDomain::constant) return;
            const auto expected = d == DisplayDomain::face ? n_faces :
                                  d == DisplayDomain::point ? points.size() : indices.size();
            if (count != expected || ((use_catmull_clark || adaptive) && d != DisplayDomain::face)) {
                messages.emplace_back(mesh_prim.GetPath().GetString() +
                    " invalid domain size or unsupported subdivided primvars:" + name);
            }
        };
        validate(display->rgb_domain, display->color.size(), "displayColor");
        validate(display->alpha_domain, display->opacity.size(), "displayOpacity");
    }

    // Keep one slot per subset until instance overrides are resolved. Two
    // identical bindings on the first placement may differ on the next.
    dst_mesh.material_slots.push_back(mat_id);
    std::vector<std::uint32_t> face_slots;
    if (!bindings.empty()) {
        face_slots.resize(n_faces);
        for (const auto &binding : bindings) {
            const auto slot = static_cast<std::uint32_t>(dst_mesh.material_slots.size());
            dst_mesh.material_slots.push_back(binding.material);
            pxr::VtIntArray faces;
            if (!sample.attribute(binding.subset.GetIndicesAttr(), &faces)) {
                subset_error(binding.subset.GetPrim(), "missing face indices", report);
                return false;
            }
            for (const int face : faces) {
                if (face < 0 || static_cast<std::size_t>(face) >= n_faces || face_slots[face] != 0u) {
                    subset_error(binding.subset.GetPrim(), "overlapping or out-of-range face index", report);
                    return false;
                }
                face_slots[face] = slot;
            }
        }
        const auto family = pxr::UsdShadeMaterialBindingAPI(mesh_prim.GetPrim()).GetMaterialBindSubsetsFamilyType();
        if (family == pxr::UsdGeomTokens->partition &&
            std::find(face_slots.begin(), face_slots.end(), 0u) != face_slots.end()) {
            if (options.strict) {
                subset_error(mesh_prim.GetPrim(), "incomplete face partition", report);
                return false;
            }
            auto &messages = report ? report->diagnostics : out.diagnostics;
            if (messages.size() < 64u) {
                messages.emplace_back(
                    "USD materialBind warning at " + mesh_prim.GetPath().GetString() +
                    ": incomplete face partition; unassigned faces use parent material");
            }
        }
    }

    const std::optional<std::array<float, 9u>> nmat =
        bake_transform ? std::optional<std::array<float, 9u>>(
                             normal_matrix_3x3(*bake_transform))
                       : std::nullopt;
    const bool flip_winding =
        is_left_handed ^
        (bake_transform != nullptr &&
         mat3_determinant_mat4(*bake_transform) < 0.0f);

    auto push_ptex_tri_data = [&](std::uint32_t base_ptex_id,
                                  std::uint32_t tri_in_quad,
                                  Vec2f uv0, Vec2f uv1, Vec2f uv2) {
        if (transpose_ptex_uvs) {
            std::swap(uv0.x, uv0.y);
            std::swap(uv1.x, uv1.y);
            std::swap(uv2.x, uv2.y);
        }
        dst_mesh.triangle_ptex_face_data.push_back(
            (base_ptex_id << 1u) | tri_in_quad);
        dst_mesh.triangle_ptex_face_id.push_back(base_ptex_id);
        dst_mesh.ptex_uv.domain = MeshAttributeDomain::corner;
        dst_mesh.ptex_uv.values.push_back(uv0);
        dst_mesh.ptex_uv.values.push_back(uv1);
        dst_mesh.ptex_uv.values.push_back(uv2);
    };

    auto norm3 = [](Vec3f v) noexcept -> Vec3f {
        const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
        if (l2 <= 1.0e-20f || !std::isfinite(l2)) return {0.0f, 0.0f, 1.0f};
        const float inv = 1.0f / std::sqrt(l2);
        return {v.x * inv, v.y * inv, v.z * inv};
    };

    if (use_catmull_clark || adaptive) {
        std::vector<Vec3f> raw_pts(points.size());
        for (std::size_t i = 0u; i < points.size(); ++i) {
            raw_pts[i] = {points[i][0], points[i][1], points[i][2]};
        }
        pxr::VtArray<int> crease_indices, crease_lengths, corner_indices;
        pxr::VtArray<float> crease_sharpnesses, corner_sharpnesses;
        pxr::TfToken interp_boundary = pxr::UsdGeomTokens->edgeAndCorner;
        sample.attribute(mesh_prim.GetCreaseIndicesAttr(), &crease_indices);
        sample.attribute(mesh_prim.GetCreaseLengthsAttr(), &crease_lengths);
        sample.attribute(mesh_prim.GetCreaseSharpnessesAttr(), &crease_sharpnesses);
        sample.attribute(mesh_prim.GetCornerIndicesAttr(), &corner_indices);
        sample.attribute(mesh_prim.GetCornerSharpnessesAttr(), &corner_sharpnesses);
        sample.attribute(mesh_prim.GetInterpolateBoundaryAttr(), &interp_boundary);

        std::vector<Vec2f> cage_corner_uvs;
        if (uvs_point || uvs_corner) {
            cage_corner_uvs.resize(indices.size(), Vec2f{});
            for (std::size_t ci = 0u; ci < indices.size(); ++ci) {
                if (uvs_corner) {
                    const std::size_t uv_idx =
                        !st_indices.empty()
                            ? static_cast<std::size_t>(st_indices[ci])
                            : ci;
                    if (uv_idx < src_uvs.size()) {
                        cage_corner_uvs[ci] = {src_uvs[uv_idx][0], src_uvs[uv_idx][1]};
                    }
                } else if (uvs_point) {
                    const int vi = indices[ci];
                    if (vi >= 0 && static_cast<std::size_t>(vi) < src_uvs.size()) {
                        const auto &uv = src_uvs[static_cast<std::size_t>(vi)];
                        cage_corner_uvs[ci] = {uv[0], uv[1]};
                    }
                }
            }
        }

        CatmullClarkInput cc_in;
        cc_in.positions = raw_pts;
        cc_in.face_vertex_counts = counts;
        cc_in.face_vertex_indices = indices;
        cc_in.crease_indices = crease_indices;
        cc_in.crease_lengths = crease_lengths;
        cc_in.crease_sharpnesses = crease_sharpnesses;
        cc_in.corner_indices = corner_indices;
        cc_in.corner_sharpnesses = corner_sharpnesses;
        cc_in.face_ptex_ids = face_ptex_ids;
        cc_in.corner_uvs = cage_corner_uvs;
        cc_in.additional_uvs = additional;
        cc_in.interpolate_boundary = interp_boundary.GetString();
        cc_in.is_left_handed = is_left_handed;
        cc_in.transpose_ptex_uvs = transpose_ptex_uvs;
        cc_in.subdiv_level = eff_subdiv_level;
        cc_in.compute_limit_normals = !options.flat_cage;
        cc_in.flat_cage = options.flat_cage;
        if (mesh_has_disp) {
            cc_in.displacement = disp_spec;
        }
        cc_in.ptex_cache = disp_ptex_cache_guard.ptr;

        CatmullClarkOutput cc_out;
        bool evaluated = false;
#ifdef PSYCLES_USD_WITH_OPENSUBDIV
        if (adaptive) {
            AdaptiveSubdivision config;
            config.view = subdivision_view;
            config.parallel_faces = parallel_meshes && !report;
            config.pixel_error = options.subdivision_pixel_error;
            SubdivisionPolicy policy = subdivision_policy(mesh_prim.GetPrim());
            config.placements = extra_placements.empty()
                ? std::span{&world_for_size, std::size_t{1}}
                : extra_placements;
            if (const auto p = mesh_prim.GetPrim(); p.IsInstanceProxy()) {
                const auto proto = p.GetPrimInPrototype();
                if (proto) {
                    const auto group = subdivision_instances.find(proto.GetPath().GetString());
                    if (group != subdivision_instances.end()) {
                        config.placements = group->second.placements;
                        policy = group->second.policy;
                    }
                }
            }
            if (!policy.valid) {
                ++(report ? report->rejected : subdivision_rejected);
                auto &messages = report ? report->diagnostics : out.diagnostics;
                messages.emplace_back("Invalid constant primvars:psycles:subdivision "
                    "offscreen (token auto|adaptive) or minLevel (int 0..14) on " +
                    mesh_prim.GetPath().GetString());
                return false;
            }
            config.minimum_rate = 1 << policy.minimum_level;
            config.outside_rate = policy.adaptive_outside ? 0 : 1 << eff_subdiv_level;
            pxr::VtArray<int> holes;
            sample.attribute(mesh_prim.GetHoleIndicesAttr(), &holes);
            config.holes = holes;
            pxr::TfToken uv_rule, triangle_rule;
            if (sample.attribute(mesh_prim.GetFaceVaryingLinearInterpolationAttr(), &uv_rule)) {
                config.face_varying_linear = uv_rule.GetString();
            }
            sample.attribute(mesh_prim.GetTriangleSubdivisionRuleAttr(), &triangle_rule);
            config.smooth_triangles = triangle_rule == pxr::TfToken{"smooth"};
            if (uvs_point) {
                config.uv_domain = st_interp == pxr::UsdGeomTokens->vertex
                    ? AdaptiveSubdivision::UV::vertex : AdaptiveSubdivision::UV::varying;
            } else if (uvs_corner) {
                config.uv_indices = st_indices.empty() ? authored_st_indices : st_indices;
            }
            std::string reason;
            auto &stats = report ? report->subdivision : subdivision_stats;
            evaluated = tessellate_catmull_clark(cc_in, config, cc_out, stats, reason);
            if (!evaluated) {
                ++(report ? report->rejected : subdivision_rejected);
                auto &messages = report ? report->diagnostics : out.diagnostics;
                messages.emplace_back("OpenSubdiv failed at " +
                    mesh_prim.GetPath().GetString() + ": " + reason);
                return false;
            }
        }
#endif
        if (evaluated || subdivide_catmull_clark(cc_in, cc_out)) {
            const std::uint32_t base_vertex =
                static_cast<std::uint32_t>(dst_mesh.positions.size());
            dst_mesh.positions.reserve(base_vertex + cc_out.positions.size());
            if (bake_transform != nullptr) {
                for (const auto &pt : cc_out.positions) {
                    dst_mesh.positions.push_back(
                        transform_point_mat4(*bake_transform, pt));
                }
            } else {
                dst_mesh.positions.insert(
                    dst_mesh.positions.end(),
                    cc_out.positions.begin(),
                    cc_out.positions.end());
            }

            // If authored normals exist and subdivision didn't alter topology
            // (eff_subdiv_level == 0 && !mesh_has_disp), honor authored normals?
            // Wait: here use_catmull_clark at level 0 only runs when
            // !has_authored_normals OR mesh_has_disp.
            const bool use_cc_normals = !cc_out.corner_normals.empty();
            if (use_cc_normals) {
                dst_mesh.normals.domain = MeshAttributeDomain::corner;
            }
            const bool has_out_uvs = !cc_out.corner_uvs.empty();
            if (has_out_uvs) {
                dst_mesh.uv.domain = MeshAttributeDomain::corner;
                dst_mesh.default_uv_available = true;
            }

            std::size_t corner_cursor = 0u;
            const std::size_t out_npts = cc_out.positions.size();
            for (std::size_t f = 0u; f < cc_out.face_vertex_counts.size(); ++f) {
                const std::size_t vc = cc_out.face_vertex_counts[f];
                if (vc < 3u || corner_cursor + vc > cc_out.face_vertex_indices.size()) {
                    corner_cursor += vc;
                    continue;
                }
                const std::uint32_t base_ptex_id = cc_out.face_ptex_ids[f];
                const auto [u0, v0_uv, u1, v1_uv] = cc_out.corner_parameters.empty()
                    ? cc_out.face_ptex_uv_bounds[f] : std::array<float, 4>{};
                const std::array<Vec2f, 4u> quad_ptex_uvs{{
                    {u0, v0_uv}, {u1, v0_uv}, {u1, v1_uv}, {u0, v1_uv}}};
                const std::uint8_t is_smooth =
                    (f < cc_out.face_smooth.size()) ? cc_out.face_smooth[f] : 0u;
                const std::uint32_t i0 = cc_out.face_vertex_indices[corner_cursor];
                for (std::size_t k = 1u; k + 1u < vc; ++k) {
                    const std::size_t c1 =
                        corner_cursor + (flip_winding ? (k + 1u) : k);
                    const std::size_t c2 =
                        corner_cursor + (flip_winding ? k : (k + 1u));
                    const std::uint32_t i1 = cc_out.face_vertex_indices[c1];
                    const std::uint32_t i2 = cc_out.face_vertex_indices[c2];
                    if (i0 >= out_npts || i1 >= out_npts || i2 >= out_npts) {
                        continue;
                    }
                    dst_mesh.triangles.push_back({
                        base_vertex + i0, base_vertex + i1, base_vertex + i2});
                    dst_mesh.triangle_material_slots.push_back(
                        face_slots.empty() ? 0u : face_slots[cc_out.face_source_indices[f]]);
                    if (display_out) {
                        const auto face = cc_out.face_source_indices[f];
                        const auto absent = std::numeric_limits<std::size_t>::max();
                        display_out->values.insert(display_out->values.end(), 3u,
                                                       display->get(face, absent, absent));
                    }
                    dst_mesh.triangle_smooth.push_back(
                        use_cc_normals ? is_smooth : 0u);
                    const std::uint32_t sub_tri =
                        (vc == 4u && k == 2u) ? 1u : 0u;
                    if (!cc_out.corner_parameters.empty()) {
                        push_ptex_tri_data(base_ptex_id, sub_tri, cc_out.corner_parameters[corner_cursor],
                                           cc_out.corner_parameters[c1], cc_out.corner_parameters[c2]);
                    } else if (vc == 4u) {
                        const std::size_t q1 = flip_winding ? (k + 1u) : k;
                        const std::size_t q2 = flip_winding ? k : (k + 1u);
                        push_ptex_tri_data(
                            base_ptex_id, sub_tri,
                            quad_ptex_uvs[0u], quad_ptex_uvs[q1], quad_ptex_uvs[q2]);
                    } else {
                        push_ptex_tri_data(
                            base_ptex_id, sub_tri,
                            {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 1.0f});
                    }
                    if (use_cc_normals) {
                        Vec3f n0 = cc_out.corner_normals[corner_cursor];
                        Vec3f n1 = cc_out.corner_normals[c1];
                        Vec3f n2 = cc_out.corner_normals[c2];
                        if (nmat) {
                            n0 = transform_normal_3x3(*nmat, n0);
                            n1 = transform_normal_3x3(*nmat, n1);
                            n2 = transform_normal_3x3(*nmat, n2);
                        }
                        dst_mesh.normals.values.push_back(n0);
                        dst_mesh.normals.values.push_back(n1);
                        dst_mesh.normals.values.push_back(n2);
                    }
                    emit_charts(cc_out.additional_uvs, corner_cursor, c1, c2);
                    if (has_out_uvs) {
                        dst_mesh.uv.values.push_back(cc_out.corner_uvs[corner_cursor]);
                        dst_mesh.uv.values.push_back(cc_out.corner_uvs[c1]);
                        dst_mesh.uv.values.push_back(cc_out.corner_uvs[c2]);
                    }
                }
                corner_cursor += vc;
            }
            if (has_out_uvs && bake_transform == nullptr && base_vertex == 0u) {
                dst_mesh.uv_layers["st"] = dst_mesh.uv;
            }
            return !dst_mesh.triangles.empty();
        }
    }

    // Direct cage path (`subdivisionScheme == "none"`, authored normals at level 0,
    // `flat_cage`, or O(F) fast smooth vertex normals for large/uncreased level-0 Catmull-Clark).
    std::vector<Vec3f> fast_smooth_normals;
    const bool use_fast_smooth_normals =
        is_catmull_clark && !options.flat_cage && !has_authored_normals;
    if (use_fast_smooth_normals) {
        fast_smooth_normals.assign(points.size(), Vec3f{0.0f, 0.0f, 0.0f});
        // Match Hydra's smooth cage normals at shared vertices. A
        // non-planar polygon can contribute a different normal at each
        // corner. Keep the corner area until the final normalization.
        const auto *positions = points.cdata();
        const auto *corners = indices.cdata();
        std::size_t offset = 0u;
        for (const int count : counts) {
            const auto size = static_cast<std::size_t>(std::max(count, 0));
            if (size > indices.size() - offset) break;
            const auto *face = corners + offset;
            offset += size;
            if (size < 3u || !std::all_of(face, face + size, [&](int i) {
                    return i >= 0 && static_cast<std::size_t>(i) < points.size();
                })) {
                continue;
            }
            for (std::size_t i = 0u; i < size; ++i) {
                const auto &origin = positions[face[i]];
                const auto &before = positions[face[i == 0u ? size - 1u : i - 1u]];
                const auto &after = positions[face[i + 1u == size ? 0u : i + 1u]];
                const auto contribution = pxr::GfCross(after - origin, before - origin);
                const auto n = is_left_handed ? -contribution : contribution;
                auto &sum = fast_smooth_normals[static_cast<std::size_t>(face[i])];
                sum.x += n[0];
                sum.y += n[1];
                sum.z += n[2];
            }
        }
        for (auto &n : fast_smooth_normals) {
            n = norm3(n);
        }
    }

    const std::uint32_t base_vertex =
        static_cast<std::uint32_t>(dst_mesh.positions.size());
    dst_mesh.positions.reserve(base_vertex + points.size());
    if (bake_transform != nullptr) {
        for (const auto &pt : points) {
            dst_mesh.positions.push_back(transform_point_mat4(
                *bake_transform, Vec3f{pt[0], pt[1], pt[2]}));
        }
    } else {
        for (const auto &pt : points) {
            dst_mesh.positions.push_back(Vec3f{pt[0], pt[1], pt[2]});
        }
    }

    if (has_authored_normals || use_fast_smooth_normals) {
        dst_mesh.normals.domain = MeshAttributeDomain::corner;
    }
    if (uvs_point && bake_transform == nullptr && base_vertex == 0u) {
        dst_mesh.uv.domain = MeshAttributeDomain::point;
        dst_mesh.uv.values.reserve(points.size());
        for (const auto &uv : src_uvs) {
            dst_mesh.uv.values.push_back(Vec2f{uv[0], uv[1]});
        }
        dst_mesh.default_uv_available = true;
        dst_mesh.uv_layers["st"] = dst_mesh.uv;
    } else if (uvs_corner || uvs_point) {
        dst_mesh.uv.domain = MeshAttributeDomain::corner;
        dst_mesh.default_uv_available = true;
    }

    const auto fetch_corner_normal = [&](std::size_t face_idx,
                                         std::size_t corner,
                                         int vert_idx) -> Vec3f {
        Vec3f n{0.0f, 0.0f, 1.0f};
        if (use_fast_smooth_normals) {
            n = fast_smooth_normals[static_cast<std::size_t>(vert_idx)];
        } else if (normals_corner) {
            const auto &sn = src_normals[corner];
            n = {sn[0], sn[1], sn[2]};
        } else if (normals_point) {
            const auto &sn = src_normals[static_cast<std::size_t>(vert_idx)];
            n = {sn[0], sn[1], sn[2]};
        } else if (normals_uniform) {
            const auto &sn = src_normals[face_idx];
            n = {sn[0], sn[1], sn[2]};
        } else if (normals_constant) {
            const auto &sn = src_normals[0u];
            n = {sn[0], sn[1], sn[2]};
        }
        return nmat ? transform_normal_3x3(*nmat, n) : norm3(n);
    };
    const auto fetch_corner_uv = [&](std::size_t corner,
                                     int vert_idx) -> Vec2f {
        if (uvs_corner) {
            const std::size_t uv_idx =
                !st_indices.empty()
                    ? static_cast<std::size_t>(st_indices[corner])
                    : corner;
            if (uv_idx < src_uvs.size()) {
                return Vec2f{src_uvs[uv_idx][0], src_uvs[uv_idx][1]};
            }
        } else if (uvs_point) {
            return Vec2f{src_uvs[static_cast<std::size_t>(vert_idx)][0],
                         src_uvs[static_cast<std::size_t>(vert_idx)][1]};
        }
        return {};
    };

    constexpr std::array<Vec2f, 4u> kUnitQuadPtexUVs{{
        {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};

    std::size_t corner_cursor = 0u;
    const std::size_t num_pts = points.size();
    for (std::size_t f = 0u; f < counts.size(); ++f) {
        const std::size_t vc = static_cast<std::size_t>(
            std::max(counts[f], 0));
        if (corner_cursor + vc > indices.size()) {
            break;
        }
        if (vc >= 3u) {
            const std::uint32_t base_ptex_id = face_ptex_ids[f];
            const int i0 = indices[corner_cursor];
            for (std::size_t k = 1u; k + 1u < vc; ++k) {
                const std::size_t c1 =
                    corner_cursor + (flip_winding ? (k + 1u) : k);
                const std::size_t c2 =
                    corner_cursor + (flip_winding ? k : (k + 1u));
                const int i1 = indices[c1];
                const int i2 = indices[c2];
                if (i0 < 0 || i1 < 0 || i2 < 0 ||
                    static_cast<std::size_t>(i0) >= num_pts ||
                    static_cast<std::size_t>(i1) >= num_pts ||
                    static_cast<std::size_t>(i2) >= num_pts) {
                    continue;
                }
                const std::uint32_t vi0 = base_vertex + static_cast<std::uint32_t>(i0);
                const std::uint32_t vi1 = base_vertex + static_cast<std::uint32_t>(i1);
                const std::uint32_t vi2 = base_vertex + static_cast<std::uint32_t>(i2);
                dst_mesh.triangles.push_back({vi0, vi1, vi2});
                dst_mesh.triangle_material_slots.push_back(face_slots.empty() ? 0u : face_slots[f]);
                if (display_out) {
                    auto &colors = display_out->values;
                    colors.push_back(display->get(f, i0, corner_cursor));
                    colors.push_back(display->get(f, i1, c1));
                    colors.push_back(display->get(f, i2, c2));
                }

                const std::uint32_t sub_tri =
                    (vc == 4u && k == 2u) ? 1u : 0u;
                if (vc == 4u) {
                    const std::size_t q1 = flip_winding ? (k + 1u) : k;
                    const std::size_t q2 = flip_winding ? k : (k + 1u);
                    push_ptex_tri_data(
                        base_ptex_id, sub_tri,
                        kUnitQuadPtexUVs[0u], kUnitQuadPtexUVs[q1], kUnitQuadPtexUVs[q2]);
                } else {
                    push_ptex_tri_data(
                        base_ptex_id, sub_tri,
                        {0.0f, 0.0f}, {1.0f, 0.0f}, {0.5f, 1.0f});
                }

                std::uint8_t is_smooth = 0u;
                if (has_authored_normals || use_fast_smooth_normals) {
                    const Vec3f n0 = fetch_corner_normal(f, corner_cursor, i0);
                    const Vec3f n1 = fetch_corner_normal(f, c1, i1);
                    const Vec3f n2 = fetch_corner_normal(f, c2, i2);
                    dst_mesh.normals.values.push_back(n0);
                    dst_mesh.normals.values.push_back(n1);
                    dst_mesh.normals.values.push_back(n2);
                    if (normals_point || use_fast_smooth_normals) {
                        is_smooth = 1u;
                    } else {
                        const Vec3f p0 = dst_mesh.positions[vi0];
                        const Vec3f p1 = dst_mesh.positions[vi1];
                        const Vec3f p2 = dst_mesh.positions[vi2];
                        const Vec3f e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
                        const Vec3f e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
                        const Vec3f ng = norm3({
                            e1.y * e2.z - e1.z * e2.y,
                            e1.z * e2.x - e1.x * e2.z,
                            e1.x * e2.y - e1.y * e2.x});
                        auto dot_n = [](Vec3f a, Vec3f b) noexcept {
                            return a.x * b.x + a.y * b.y + a.z * b.z;
                        };
                        const bool flat_face =
                            dot_n(n0, ng) >= 0.9999f &&
                            dot_n(n1, ng) >= 0.9999f &&
                            dot_n(n2, ng) >= 0.9999f &&
                            dot_n(n0, n1) >= 0.9999f &&
                            dot_n(n0, n2) >= 0.9999f;
                        is_smooth = flat_face ? 0u : 1u;
                    }
                }
                dst_mesh.triangle_smooth.push_back(is_smooth);

                emit_charts(charts, corner_cursor, c1, c2);
                if (dst_mesh.uv.domain == MeshAttributeDomain::corner &&
                    !src_uvs.empty()) {
                    dst_mesh.uv.values.push_back(
                        fetch_corner_uv(corner_cursor, i0));
                    dst_mesh.uv.values.push_back(
                        fetch_corner_uv(c1, i1));
                    dst_mesh.uv.values.push_back(
                        fetch_corner_uv(c2, i2));
                }
            }
        }
        corner_cursor += vc;
    }
    if (!dst_mesh.uv.values.empty() && bake_transform == nullptr &&
        base_vertex == 0u && !dst_mesh.uv_layers.contains("st")) {
        dst_mesh.uv_layers["st"] = dst_mesh.uv;
    }
    return !dst_mesh.triangles.empty();
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
