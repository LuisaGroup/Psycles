#include "openusd_stage_access.h"

namespace psycles::frontend_usd {

#ifdef PSYCLES_HAS_OPENUSD
using namespace stage_detail;
#endif

bool inspect_usd_prims(
    const std::filesystem::path &usd_path,
    std::string_view element_filter,
    std::ostream &out,
    std::string *error,
    UsdMaterialPurpose material_purpose,
    std::optional<double> time_code) {
#ifndef PSYCLES_HAS_OPENUSD
    (void)time_code;
    (void)usd_path;
    (void)element_filter;
    (void)material_purpose;
    (void)out;
    if (error != nullptr) {
        *error = "OpenUSD (pxr) support was not enabled at build time";
    }
    return false;
#else
    const UsdSample sample{time_code};
    if (is_apple_double(usd_path)) {
        if (error != nullptr) {
            *error = "Refusing AppleDouble metadata file '" + usd_path.string() + "'";
        }
        return false;
    }
    if (!std::filesystem::exists(usd_path)) {
        if (error != nullptr) {
            *error = "USD file does not exist: '" + usd_path.string() + "'";
        }
        return false;
    }
    const auto stage = pxr::UsdStage::Open(
        usd_path.string(), pxr::UsdStage::LoadAll);
    if (!stage) {
        if (error != nullptr) {
            *error = "OpenUSD failed to open stage '" + usd_path.string() + "'";
        }
        return false;
    }

    const RenderPurposes purposes{stage};
    const pxr::TfToken up_axis = pxr::UsdGeomGetStageUpAxis(stage);
    const double mpu = pxr::UsdGeomGetStageMetersPerUnit(stage);
    const UsdStageSpace inspect_space{
        .up_axis = (up_axis == pxr::UsdGeomTokens->z) ? UsdUpAxis::z : UsdUpAxis::y,
        .meters_per_unit = static_cast<float>(mpu > 0.0 ? mpu : 1.0)};
    pxr::UsdGeomXformCache xf_inspect{sample.time()};
    auto root_prim = stage->GetDefaultPrim();
    if (!root_prim) {
        for (const auto &child : stage->GetPseudoRoot().GetChildren()) {
            root_prim = child;
            break;
        }
    }
    const std::string root_path_str =
        root_prim ? root_prim.GetPath().GetString() : std::string{};
    const auto filter_tokens = split_filter_tokens(element_filter);

    out << "USD Stage Inspect: " << usd_path.string()
        << " upAxis=" << up_axis.GetString()
        << " metersPerUnit=" << mpu
        << " defaultPrim=" << (root_prim ? root_path_str : "<none>") << '\n';

    struct ElemMeshSummary {
        std::uint64_t meshes{};
        std::uint64_t total_faces{};
        std::map<std::string, std::uint64_t> schemes;
        std::uint64_t with_creases{};
        std::uint64_t with_corners{};
        std::map<std::string, std::uint64_t> normal_sources;
        std::uint64_t with_disp_map{};
        std::set<std::string> disp_examples;
        std::set<std::string> alphas_lt1;
    };
    std::map<std::string, ElemMeshSummary> elem_meshes;
    std::uint64_t total_meshes = 0u;
    std::uint64_t total_curves_prims = 0u;
    std::uint64_t total_curve_strands = 0u;
    std::uint64_t total_pi = 0u;
    std::uint64_t total_pi_instances = 0u;

    auto element_bucket_for_path = [&](const std::string &pstr) -> std::string {
        if (!root_path_str.empty() && pstr.starts_with(root_path_str + "/")) {
            const std::size_t start = root_path_str.size() + 1u;
            const std::size_t slash = pstr.find('/', start);
            return (slash == std::string::npos)
                       ? pstr.substr(start)
                       : pstr.substr(start, slash - start);
        }
        const std::size_t start = pstr.starts_with('/') ? 1u : 0u;
        const std::size_t slash = pstr.find('/', start);
        return (slash == std::string::npos)
                   ? pstr.substr(start)
                   : pstr.substr(start, slash - start);
    };

    auto mat_summary = [&](const pxr::UsdPrim &prim,
                           std::string &out_mat_path,
                           std::optional<float> &out_alpha,
                           std::string &out_disp_map,
                           std::optional<float> &out_disp_scale) {
        const pxr::UsdShadeMaterial mat =
            pxr::UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial(
                material_binding_purpose(material_purpose));
        if (!mat) {
            out_mat_path = "<unbound>";
            return;
        }
        out_mat_path = mat.GetPrim().GetPath().GetString();
        auto read_alpha = [&](const pxr::UsdShadeInput &in) {
            if (!in) return;
            pxr::VtValue v;
            if (sample.attribute(in.GetAttr(), &v) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_alpha = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_alpha = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        };
        if (const auto in = mat.GetInput(pxr::TfToken("alpha"))) read_alpha(in);
        if (const auto in = mat.GetInput(pxr::TfToken("opacity"))) read_alpha(in);
        if (const auto in = mat.GetInput(pxr::TfToken("displacementMap"))) {
            pxr::VtValue v;
            if (sample.attribute(in.GetAttr(), &v) &&
                v.IsHolding<pxr::SdfAssetPath>()) {
                out_disp_map = v.UncheckedGet<pxr::SdfAssetPath>().GetAssetPath();
            }
        }
        if (const auto in = mat.GetInput(pxr::TfToken("dispScale"))) {
            pxr::VtValue v;
            if (sample.attribute(in.GetAttr(), &v) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_disp_scale = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_disp_scale = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        }
        const pxr::UsdGeomPrimvarsAPI pv_api(prim);
        if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("displacementMap"));
            pv && pv.HasAuthoredValue()) {
            pxr::VtValue v;
            if (sample.primvar(pv, &v, false) &&
                v.IsHolding<pxr::SdfAssetPath>()) {
                out_disp_map = v.UncheckedGet<pxr::SdfAssetPath>().GetAssetPath();
            }
        }
        if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("dispScale"));
            pv && pv.HasAuthoredValue()) {
            pxr::VtValue v;
            if (sample.primvar(pv, &v, false) && !v.IsEmpty()) {
                if (v.IsHolding<float>()) out_disp_scale = v.UncheckedGet<float>();
                else if (v.IsHolding<double>()) {
                    out_disp_scale = static_cast<float>(v.UncheckedGet<double>());
                }
            }
        }
        // Also inspect displacement output connected shader if disp_scale / disp_map missing.
        static const pxr::TfToken kRi("ri");
        pxr::UsdShadeOutput d_out = mat.GetDisplacementOutput(kRi);
        if (!d_out || !d_out.HasConnectedSource()) {
            d_out = mat.GetDisplacementOutput();
        }
        if (d_out && d_out.HasConnectedSource()) {
            pxr::UsdShadeConnectableAPI src;
            pxr::TfToken src_name;
            pxr::UsdShadeAttributeType src_type{};
            if (d_out.GetConnectedSource(&src, &src_name, &src_type) && src.GetPrim()) {
                pxr::UsdShadeShader ds(src.GetPrim());
                if (ds) {
                    for (const auto &din : ds.GetInputs()) {
                        const std::string b = din.GetBaseName().GetString();
                        if ((b == "dispAmount" || b == "scale" || b == "dispScale") && !out_disp_scale) {
                            pxr::VtValue v;
                            if (sample.attribute(din.GetAttr(), &v) &&
                                v.IsHolding<float>()) {
                                out_disp_scale = v.UncheckedGet<float>();
                            }
                        }
                    }
                }
            }
        }
    };

    auto range = pxr::UsdPrimRange::Stage(
        stage, pxr::UsdTraverseInstanceProxies());
    for (auto it = range.begin(); it != range.end(); ++it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) continue;
        if (!prim.IsActive()) {
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomImageable>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken tok;
            if (sample.attribute(img.GetVisibilityAttr(), &tok) &&
                tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                continue;
            }
        }
        if (!purposes.accepts(it) || !selected_stage_prim(filter_tokens, it)) {
            continue;
        }

        const std::string elem = element_bucket_for_path(prim.GetPath().GetString());
        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            const pxr::UsdGeomPointInstancer pi(prim);
            pxr::VtArray<pxr::GfVec3f> pos;
            sample.attribute(pi.GetPositionsAttr(), &pos);
            pxr::VtArray<int> pidx_arr;
            sample.attribute(pi.GetProtoIndicesAttr(), &pidx_arr);
            pxr::VtArray<std::int64_t> inv;
            sample.attribute(pi.GetInvisibleIdsAttr(), &inv);
            pxr::SdfPathVector protos;
            pi.GetPrototypesRel().GetTargets(&protos);
            pxr::VtArray<pxr::GfQuath> qh;
            pxr::VtArray<pxr::GfQuatf> qf;
            const bool has_qh =
                sample.attribute(pi.GetOrientationsAttr(), &qh) && !qh.empty();
            const bool has_qf =
                !has_qh && sample.attribute(pi.GetOrientationsAttr(), &qf) && !qf.empty();
            const std::size_t pi_cnt = !pos.empty() ? pos.size() : pidx_arr.size();
            ++total_pi;
            total_pi_instances += pi_cnt;
            out << "[PointInstancer] " << prim.GetPath().GetString()
                << " count=" << pi_cnt
                << " invisible=" << inv.size()
                << " protos=" << protos.size()
                << " orient=" << (has_qh ? "quath" : (has_qf ? "quatf" : "none"))
                << '\n';
            for (std::size_t pi_i = 0u; pi_i < protos.size(); ++pi_i) {
                const auto pprim = stage->GetPrimAtPath(protos[pi_i]);
                std::uint64_t p_meshes = 0u, p_curves = 0u, p_nested_pi = 0u;
                std::string p_mat;
                std::optional<float> p_alpha;
                std::string p_dm;
                std::optional<float> p_ds;
                if (pprim) {
                    const auto proto_range = pxr::UsdPrimRange(pprim, pxr::UsdTraverseInstanceProxies());
                    for (auto sub_it = proto_range.begin(); sub_it != proto_range.end(); ++sub_it) {
                        if (!purposes.accepts(sub_it)) { continue; }
                        const auto &sub = *sub_it;
                        if (sub.IsA<pxr::UsdGeomMesh>()) {
                            ++p_meshes;
                            if (p_mat.empty()) mat_summary(sub, p_mat, p_alpha, p_dm, p_ds);
                        } else if (sub.IsA<pxr::UsdGeomCurves>()) {
                            ++p_curves;
                            if (p_mat.empty()) mat_summary(sub, p_mat, p_alpha, p_dm, p_ds);
                        } else if (sub.IsA<pxr::UsdGeomPointInstancer>()) {
                            ++p_nested_pi;
                        }
                    }
                }
                out << "  proto[" << pi_i << "]: " << protos[pi_i].GetString()
                    << " meshes=" << p_meshes << " curves=" << p_curves
                    << " nested_pi=" << p_nested_pi
                    << " mat=" << (p_mat.empty() ? "<none>" : p_mat);
                if (p_alpha) out << " alpha=" << *p_alpha;
                out << '\n';
            }
            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomCurves>()) {
            const pxr::UsdGeomCurves curves(prim);
            pxr::VtArray<int> counts;
            sample.attribute(curves.GetCurveVertexCountsAttr(), &counts);
            const auto resolved_widths = read_curve_widths(sample, curves);
            const auto &widths = resolved_widths.values;
            pxr::TfToken ctype, basis, wrap;
            if (const pxr::UsdGeomBasisCurves source{prim}; source) {
                sample.attribute(source.GetTypeAttr(), &ctype);
                sample.attribute(source.GetBasisAttr(), &basis);
                sample.attribute(source.GetWrapAttr(), &wrap);
            } else {
                ctype = prim.GetTypeName();
            }
            int min_cv = counts.empty() ? 0 : counts[0], max_cv = min_cv;
            for (int c : counts) {
                min_cv = std::min(min_cv, c);
                max_cv = std::max(max_cv, c);
            }
            float min_w = widths.empty() ? 0.0f : widths[0], max_w = min_w;
            for (float w : widths) {
                min_w = std::min(min_w, w);
                max_w = std::max(max_w, w);
            }
            std::string mat_path, dm;
            std::optional<float> alpha, ds;
            mat_summary(prim, mat_path, alpha, dm, ds);
            ++total_curves_prims;
            total_curve_strands += counts.size();
            out << "[" << prim.GetTypeName().GetString() << "] " << prim.GetPath().GetString()
                << " curves=" << counts.size()
                << " cv=[" << min_cv << "," << max_cv << "]"
                << " type=" << ctype.GetString()
                << " basis=" << basis.GetString()
                << " wrap=" << wrap.GetString()
                << " widths=(" << resolved_widths.interpolation.GetString()
                << ", n=" << widths.size() << ", [" << min_w << "," << max_w << "])"
                << " mat=" << mat_path;
            if (alpha) out << " alpha=" << *alpha;
            out << '\n';
            continue;
        }

        if (prim.IsA<pxr::UsdGeomMesh>()) {
            const pxr::UsdGeomMesh mesh(prim);
            pxr::VtArray<int> fvc;
            sample.attribute(mesh.GetFaceVertexCountsAttr(), &fvc);
            pxr::TfToken scheme, interp_boundary;
            sample.attribute(mesh.GetSubdivisionSchemeAttr(), &scheme);
            sample.attribute(mesh.GetInterpolateBoundaryAttr(), &interp_boundary);
            pxr::VtArray<float> crease_s, corner_s;
            sample.attribute(mesh.GetCreaseSharpnessesAttr(), &crease_s);
            sample.attribute(mesh.GetCornerSharpnessesAttr(), &corner_s);

            std::string nsrc = "none";
            const pxr::UsdGeomPrimvarsAPI pv_api(prim);
            if (const auto pv = pv_api.GetPrimvar(pxr::TfToken("normals"));
                pv && pv.HasAuthoredValue()) {
                nsrc = "primvar:" + pv.GetInterpolation().GetString() +
                       (pv.IsIndexed() ? "(indexed)" : "");
            } else {
                pxr::VtArray<pxr::GfVec3f> nrm;
                if (mesh.GetNormalsAttr().HasAuthoredValue() &&
                    sample.attribute(mesh.GetNormalsAttr(), &nrm) &&
                    !nrm.empty()) {
                    nsrc = "attr:" + mesh.GetNormalsInterpolation().GetString();
                }
            }

            std::string mat_path, dm;
            std::optional<float> alpha, ds;
            mat_summary(prim, mat_path, alpha, dm, ds);
            auto &es = elem_meshes[elem];
            ++es.meshes;
            ++total_meshes;
            es.total_faces += fvc.size();
            ++es.schemes[scheme.IsEmpty() ? "default" : scheme.GetString()];
            if (!crease_s.empty()) ++es.with_creases;
            if (!corner_s.empty()) ++es.with_corners;
            ++es.normal_sources[nsrc];
            if (!dm.empty() || (ds && std::abs(*ds) > 0.0f)) {
                ++es.with_disp_map;
                if (es.disp_examples.size() < 4u) {
                    std::ostringstream oss;
                    oss << prim.GetName().GetString()
                        << "(scale=" << (ds ? *ds : 0.0f)
                        << ",map=" << (dm.empty() ? "<none>" : dm) << ")";
                    es.disp_examples.insert(oss.str());
                }
            }
            if (alpha && *alpha < 0.999f) {
                es.alphas_lt1.insert(mat_path + "=" + std::to_string(*alpha));
            }
            if (!filter_tokens.empty() && es.meshes <= 8u) {
                pxr::VtArray<pxr::GfVec3f> pts;
                pxr::VtArray<int> fvi;
                sample.attribute(mesh.GetPointsAttr(), &pts);
                sample.attribute(mesh.GetFaceVertexIndicesAttr(), &fvi);
                pxr::TfToken orient = pxr::UsdGeomTokens->rightHanded;
                sample.attribute(mesh.GetOrientationAttr(), &orient);
                const Mat4f wc = usd_transform_to_core(
                    inspect_space,
                    mat4d_to_core_mat4f(
                        sample.world(xf_inspect, prim)));
                Vec3f lmin{1e30f, 1e30f, 1e30f}, lmax{-1e30f, -1e30f, -1e30f};
                Vec3f wmin{1e30f, 1e30f, 1e30f}, wmax{-1e30f, -1e30f, -1e30f};
                for (const auto &p : pts) {
                    lmin = {std::min(lmin.x, p[0]), std::min(lmin.y, p[1]), std::min(lmin.z, p[2])};
                    lmax = {std::max(lmax.x, p[0]), std::max(lmax.y, p[1]), std::max(lmax.z, p[2])};
                    const Vec3f wp = transform_point_mat4(wc, {p[0], p[1], p[2]});
                    wmin = {std::min(wmin.x, wp.x), std::min(wmin.y, wp.y), std::min(wmin.z, wp.z)};
                    wmax = {std::max(wmax.x, wp.x), std::max(wmax.y, wp.y), std::max(wmax.z, wp.z)};
                }
                Vec3f fn{0.0f, 0.0f, 0.0f};
                if (!fvc.empty() && fvc[0] >= 3 && fvi.size() >= static_cast<std::size_t>(fvc[0])) {
                    const Vec3f p0 = transform_point_mat4(wc, {pts[fvi[0]][0], pts[fvi[0]][1], pts[fvi[0]][2]});
                    const Vec3f p1 = transform_point_mat4(wc, {pts[fvi[1]][0], pts[fvi[1]][1], pts[fvi[1]][2]});
                    const Vec3f p2 = transform_point_mat4(wc, {pts[fvi[2]][0], pts[fvi[2]][1], pts[fvi[2]][2]});
                    const Vec3f e1{p1.x - p0.x, p1.y - p0.y, p1.z - p0.z};
                    const Vec3f e2{p2.x - p0.x, p2.y - p0.y, p2.z - p0.z};
                    fn = {e1.y * e2.z - e1.z * e2.y, e1.z * e2.x - e1.x * e2.z, e1.x * e2.y - e1.y * e2.x};
                    if (orient == pxr::UsdGeomTokens->leftHanded) fn = {-fn.x, -fn.y, -fn.z};
                    const float fl = std::sqrt(fn.x * fn.x + fn.y * fn.y + fn.z * fn.z);
                    if (fl > 1e-12f) fn = {fn.x / fl, fn.y / fl, fn.z / fl};
                }
                out << "[MeshDetail] " << prim.GetPath().GetString()
                    << " faces=" << fvc.size() << " pts=" << pts.size()
                    << " orient=" << orient.GetString()
                    << " subdiv=" << (scheme.IsEmpty() ? "default" : scheme.GetString())
                    << " local_aabb=(" << lmin.x << "," << lmin.y << "," << lmin.z << ")..("
                    << lmax.x << "," << lmax.y << "," << lmax.z << ")"
                    << " world_aabb=(" << wmin.x << "," << wmin.y << "," << wmin.z << ")..("
                    << wmax.x << "," << wmax.y << "," << wmax.z << ")"
                    << " first_tri_world_n=(" << fn.x << "," << fn.y << "," << fn.z << ")\n";
            }
        }
    }

    for (const auto &[elem, es] : elem_meshes) {
        out << "[ElementMeshes] " << elem
            << " meshes=" << es.meshes
            << " faces=" << es.total_faces
            << " creases=" << es.with_creases
            << " corners=" << es.with_corners
            << " disp=" << es.with_disp_map
            << " schemes={";
        bool first = true;
        for (const auto &[k, v] : es.schemes) {
            if (!first) out << ",";
            out << k << ":" << v;
            first = false;
        }
        out << "} normals={";
        first = true;
        for (const auto &[k, v] : es.normal_sources) {
            if (!first) out << ",";
            out << k << ":" << v;
            first = false;
        }
        out << "}";
        if (!es.disp_examples.empty()) {
            out << " disp_samples=[";
            first = true;
            for (const auto &s : es.disp_examples) {
                if (!first) out << "; ";
                out << s;
                first = false;
            }
            out << "]";
        }
        if (!es.alphas_lt1.empty()) {
            out << " alpha_lt1=[";
            first = true;
            for (const auto &s : es.alphas_lt1) {
                if (!first) out << "; ";
                out << s;
                first = false;
            }
            out << "]";
        }
        out << '\n';
    }
    out << "Inspect Summary: total_meshes=" << total_meshes
        << " total_basis_curves_prims=" << total_curves_prims
        << " total_curve_strands=" << total_curve_strands
        << " total_point_instancers=" << total_pi
        << " total_pi_instances=" << total_pi_instances << '\n';
    return true;
#endif
}

bool verify_usd_reconciliation(
    const std::filesystem::path &usd_path,
    const std::filesystem::path &reconcile_json_path,
    const UsdLoadOptions &options,
    std::string *diagnostic) {
#ifndef PSYCLES_HAS_OPENUSD
    (void)usd_path;
    (void)reconcile_json_path;
    (void)options;
    if (diagnostic != nullptr) {
        *diagnostic = "OpenUSD (pxr) support was not enabled at build time";
    }
    return false;
#else
    const UsdSample sample{options.time_code};
    auto fail = [&](const std::string &msg) {
        if (diagnostic != nullptr) {
            *diagnostic = msg;
        }
        return false;
    };

    if (is_apple_double(usd_path)) {
        return fail("Refusing AppleDouble USD path '" + usd_path.string() + "'");
    }
    if (!std::filesystem::exists(usd_path)) {
        return fail("USD file does not exist: '" + usd_path.string() + "'");
    }
    if (!std::filesystem::exists(reconcile_json_path)) {
        return fail("Reconcile manifest does not exist: '" +
                    reconcile_json_path.string() + "'");
    }

    std::ifstream ifs(reconcile_json_path, std::ios::binary);
    if (!ifs) {
        return fail("Failed to open reconcile manifest '" +
                    reconcile_json_path.string() + "'");
    }
    std::ostringstream ss;
    ss << ifs.rdbuf();
    const std::string json_src = ss.str();

    struct ManifestData {
        std::string schema;
        bool opt_include_pi{true};
        bool opt_include_curves{true};
        bool opt_include_volumes{true};
        bool opt_spatial_batch{false};
        bool opt_nested_fit{false};
        double opt_frustum_margin{-1.0};
        std::uint64_t opt_max_insts_per_pi{0ull};
        std::string opt_element_filter;
        std::string opt_curves_elements;
        std::string opt_instancers_elements;

        std::uint64_t renderer_culled{0ull};
        std::uint64_t renderer_capped{0ull};
        std::uint64_t skipped_empty_proto{0ull};
        std::uint64_t skipped_invalid_proto{0ull};
        std::uint64_t geometry_substitutions{0ull};
        std::uint64_t skipped_pi{0ull};
        std::uint64_t skipped_curves{0ull};
        std::uint64_t skipped_volumes{0ull};
        std::uint64_t unsupported_curves{0ull};
        std::uint64_t emitted_pi_instances{0ull};
        std::uint64_t partitioned_pi_instances{0ull};
        std::uint64_t total_pi_draw_items{0ull};
        std::uint64_t emitted_curves{0ull};
        std::uint64_t logical_curves{0ull};
        std::uint64_t logical_volumes{0ull};

        std::uint64_t non_pi_meshes{0ull};
        std::string non_pi_mesh_sum128;
        std::string non_pi_mesh_xor128;
        std::uint64_t non_pi_curve_prims{0ull};
        std::string non_pi_curve_sum128;
        std::string non_pi_curve_xor128;
        std::uint64_t volume_prims{0ull};
        std::string volume_sum128;
        std::string volume_xor128;
        bool has_curve_chunks{false};
        std::map<std::string, std::uint64_t> curve_strands_by_prim;
        std::map<std::string, std::uint64_t> stored_curve_chunks;
        std::uint64_t top_level_pi_count{0ull};
        std::uint64_t top_level_pi_active{0ull};
        std::string top_level_pi_sum128;
        std::string top_level_pi_xor128;
        std::uint64_t nested_pi_active{0ull};
        std::string nested_pi_sum128;
        std::string nested_pi_xor128;

        std::vector<UsdReconcilePiEntry> pis;
    } manifest;

    // Strict self-contained parser for USD reconciliation manifests.
    std::size_t pos = 0u;
    auto skip_ws = [&]() {
        while (pos < json_src.size() &&
               (json_src[pos] == ' ' || json_src[pos] == '\n' ||
                json_src[pos] == '\r' || json_src[pos] == '\t')) {
            ++pos;
        }
    };
    auto expect_ch = [&](char c) -> bool {
        skip_ws();
        if (pos < json_src.size() && json_src[pos] == c) {
            ++pos;
            return true;
        }
        return false;
    };
    auto parse_str = [&](std::string &out_s) -> bool {
        skip_ws();
        if (pos >= json_src.size() || json_src[pos] != '"') {
            return false;
        }
        ++pos;
        out_s.clear();
        while (pos < json_src.size()) {
            const char c = json_src[pos++];
            if (c == '"') {
                return true;
            }
            if (c == '\\') {
                if (pos >= json_src.size()) return false;
                const char e = json_src[pos++];
                switch (e) {
                    case '"': out_s.push_back('"'); break;
                    case '\\': out_s.push_back('\\'); break;
                    case '/': out_s.push_back('/'); break;
                    case 'n': out_s.push_back('\n'); break;
                    case 'r': out_s.push_back('\r'); break;
                    case 't': out_s.push_back('\t'); break;
                    case 'u':
                        if (pos + 4u > json_src.size()) return false;
                        pos += 4u;
                        out_s.push_back('?');
                        break;
                    default: return false;
                }
            } else {
                out_s.push_back(c);
            }
        }
        return false;
    };
    auto parse_u64 = [&](std::uint64_t &v) -> bool {
        skip_ws();
        const char *begin = json_src.data() + pos;
        const char *end = json_src.data() + json_src.size();
        const auto [p, ec] = std::from_chars(begin, end, v);
        if (ec != std::errc{}) return false;
        pos = static_cast<std::size_t>(p - json_src.data());
        return true;
    };
    auto parse_f64 = [&](double &v) -> bool {
        skip_ws();
        char *endp = nullptr;
        v = std::strtod(json_src.c_str() + pos, &endp);
        if (endp == json_src.c_str() + pos) return false;
        pos = static_cast<std::size_t>(endp - json_src.c_str());
        return true;
    };
    auto parse_bool = [&](bool &b) -> bool {
        skip_ws();
        if (json_src.compare(pos, 4u, "true") == 0) {
            b = true;
            pos += 4u;
            return true;
        }
        if (json_src.compare(pos, 5u, "false") == 0) {
            b = false;
            pos += 5u;
            return true;
        }
        return false;
    };
    auto skip_val = [&](auto &&self_skip) -> bool {
        skip_ws();
        if (pos >= json_src.size()) return false;
        const char c = json_src[pos];
        if (c == '"') {
            std::string tmp;
            return parse_str(tmp);
        }
        if (c == '{') {
            ++pos;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == '}') {
                ++pos;
                return true;
            }
            while (true) {
                std::string k;
                if (!parse_str(k) || !expect_ch(':') || !self_skip(self_skip)) {
                    return false;
                }
                skip_ws();
                if (pos < json_src.size() && json_src[pos] == ',') {
                    ++pos;
                    continue;
                }
                return expect_ch('}');
            }
        }
        if (c == '[') {
            ++pos;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                if (!self_skip(self_skip)) return false;
                skip_ws();
                if (pos < json_src.size() && json_src[pos] == ',') {
                    ++pos;
                    continue;
                }
                return expect_ch(']');
            }
        }
        if (c == 't' || c == 'f') {
            bool b = false;
            return parse_bool(b);
        }
        if (json_src.compare(pos, 4u, "null") == 0) {
            pos += 4u;
            return true;
        }
        double dv = 0.0;
        return parse_f64(dv);
    };

    auto parse_obj = [&](auto &&handler) -> bool {
        if (!expect_ch('{')) return false;
        skip_ws();
        if (pos < json_src.size() && json_src[pos] == '}') {
            ++pos;
            return true;
        }
        while (true) {
            std::string key;
            if (!parse_str(key) || !expect_ch(':')) return false;
            if (!handler(key)) return false;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == ',') {
                ++pos;
                continue;
            }
            return expect_ch('}');
        }
    };

    const bool parsed_ok = parse_obj([&](const std::string &top_k) -> bool {
        if (top_k == "schema") {
            return parse_str(manifest.schema);
        }
        if (top_k == "options") {
            return parse_obj([&](const std::string &k) -> bool {
                if (k == "include_point_instancers") return parse_bool(manifest.opt_include_pi);
                if (k == "include_curves") return parse_bool(manifest.opt_include_curves);
                if (k == "include_volumes") return parse_bool(manifest.opt_include_volumes);
                if (k == "pi_spatial_batch") return parse_bool(manifest.opt_spatial_batch);
                if (k == "pi_nested_fit_budget") return parse_bool(manifest.opt_nested_fit);
                if (k == "pi_cull_frustum_margin_deg") return parse_f64(manifest.opt_frustum_margin);
                if (k == "pi_max_instances_per_pi") return parse_u64(manifest.opt_max_insts_per_pi);
                if (k == "element_filter") return parse_str(manifest.opt_element_filter);
                if (k == "curves_elements") return parse_str(manifest.opt_curves_elements);
                if (k == "instancers_elements") return parse_str(manifest.opt_instancers_elements);
                return skip_val(skip_val);
            });
        }
        if (top_k == "summary") {
            return parse_obj([&](const std::string &k) -> bool {
                if (k == "renderer_culled_pi_instances") return parse_u64(manifest.renderer_culled);
                if (k == "renderer_capped_pi_instances") return parse_u64(manifest.renderer_capped);
                if (k == "skipped_empty_proto_instances") return parse_u64(manifest.skipped_empty_proto);
                if (k == "skipped_invalid_proto_index_instances") return parse_u64(manifest.skipped_invalid_proto);
                if (k == "geometry_substitutions") return parse_u64(manifest.geometry_substitutions);
                if (k == "skipped_point_instancers") return parse_u64(manifest.skipped_pi);
                if (k == "skipped_curves") return parse_u64(manifest.skipped_curves);
                if (k == "skipped_volumes") return parse_u64(manifest.skipped_volumes);
                if (k == "unsupported_curves") return parse_u64(manifest.unsupported_curves);
                if (k == "emitted_pi_instances") return parse_u64(manifest.emitted_pi_instances);
                if (k == "partitioned_pi_instances") return parse_u64(manifest.partitioned_pi_instances);
                if (k == "total_pi_draw_items") return parse_u64(manifest.total_pi_draw_items);
                if (k == "emitted_curves") return parse_u64(manifest.emitted_curves);
                if (k == "logical_curves") return parse_u64(manifest.logical_curves);
                if (k == "logical_volumes") return parse_u64(manifest.logical_volumes);
                if (k == "non_pi_meshes") return parse_u64(manifest.non_pi_meshes);
                if (k == "non_pi_mesh_sum128") return parse_str(manifest.non_pi_mesh_sum128);
                if (k == "non_pi_mesh_xor128") return parse_str(manifest.non_pi_mesh_xor128);
                if (k == "non_pi_curve_prims") return parse_u64(manifest.non_pi_curve_prims);
                if (k == "non_pi_curve_sum128") return parse_str(manifest.non_pi_curve_sum128);
                if (k == "non_pi_curve_xor128") return parse_str(manifest.non_pi_curve_xor128);
                if (k == "volume_prims") return parse_u64(manifest.volume_prims);
                if (k == "volume_sum128") return parse_str(manifest.volume_sum128);
                if (k == "volume_xor128") return parse_str(manifest.volume_xor128);
                if (k == "top_level_pi_count") return parse_u64(manifest.top_level_pi_count);
                if (k == "top_level_pi_active") return parse_u64(manifest.top_level_pi_active);
                if (k == "top_level_pi_sum128") return parse_str(manifest.top_level_pi_sum128);
                if (k == "top_level_pi_xor128") return parse_str(manifest.top_level_pi_xor128);
                if (k == "nested_pi_active") return parse_u64(manifest.nested_pi_active);
                if (k == "nested_pi_sum128") return parse_str(manifest.nested_pi_sum128);
                if (k == "nested_pi_xor128") return parse_str(manifest.nested_pi_xor128);
                return skip_val(skip_val);
            });
        }
        if (top_k == "curve_chunks_by_prim") {
            if (manifest.has_curve_chunks) return false;
            manifest.has_curve_chunks = true;
            return parse_obj([&](const std::string &path) {
                auto [prim, inserted] = manifest.curve_strands_by_prim.emplace(path, 0ull);
                if (!inserted) return false;
                std::set<std::string> seen_chunks;
                return parse_obj([&](const std::string &gid) {
                    std::uint64_t count{};
                    if (!parse_u64(count) || count == 0ull || !seen_chunks.insert(gid).second) {
                        return false;
                    }
                    const auto [chunk, fresh] = manifest.stored_curve_chunks.emplace(gid, count);
                    if (!fresh && chunk->second != count) return false;
                    prim->second += count;
                    return true;
                });
            });
        }
        if (top_k == "point_instancers") {
            if (!expect_ch('[')) return false;
            skip_ws();
            if (pos < json_src.size() && json_src[pos] == ']') {
                ++pos;
                return true;
            }
            while (true) {
                UsdReconcilePiEntry pe;
                const bool item_ok = parse_obj([&](const std::string &k) -> bool {
                    if (k == "path") return parse_str(pe.path);
                    if (k == "raw_instances") return parse_u64(pe.raw_instances);
                    if (k == "authored_masked") return parse_u64(pe.authored_masked);
                    if (k == "active_depth0") return parse_u64(pe.active_depth0);
                    if (k == "nested_active") return parse_u64(pe.nested_active);
                    if (k == "draw_items") return parse_u64(pe.draw_items);
                    if (k == "renderer_culled") return parse_u64(pe.renderer_culled);
                    if (k == "renderer_capped") return parse_u64(pe.renderer_capped);
                    if (k == "skipped_empty_proto") return parse_u64(pe.skipped_empty_proto);
                    if (k == "skipped_invalid_proto_index") return parse_u64(pe.skipped_invalid_proto_index);
                    if (k == "geometry_substitutions") return parse_u64(pe.geometry_substitutions);
                    if (k == "depth0_sum128") return parse_str(pe.depth0_sum_hex);
                    if (k == "depth0_xor128") return parse_str(pe.depth0_xor_hex);
                    if (k == "nested_sum128") return parse_str(pe.nested_sum_hex);
                    if (k == "nested_xor128") return parse_str(pe.nested_xor_hex);
                    return skip_val(skip_val);
                });
                if (!item_ok) return false;
                manifest.pis.push_back(std::move(pe));
                skip_ws();
                if (pos < json_src.size() && json_src[pos] == ',') {
                    ++pos;
                    continue;
                }
                return expect_ch(']');
            }
        }
        return skip_val(skip_val);
    });

    const bool legacy_curves = manifest.schema == "psycles.usd_reconcile.v1";
    if (!parsed_ok || (!legacy_curves &&
        (manifest.schema != "psycles.usd_reconcile.v2" || !manifest.has_curve_chunks))) {
        return fail("Failed to parse reconcile manifest '" +
                    reconcile_json_path.string() + "'");
    }

    if (manifest.renderer_culled != 0ull) {
        return fail("Nonzero renderer_culled_pi_instances: " +
                    std::to_string(manifest.renderer_culled));
    }
    if (manifest.renderer_capped != 0ull) {
        return fail("Nonzero renderer_capped_pi_instances: " +
                    std::to_string(manifest.renderer_capped));
    }
    if (manifest.skipped_empty_proto != 0ull) {
        return fail("Nonzero skipped_empty_proto_instances: " +
                    std::to_string(manifest.skipped_empty_proto));
    }
    if (manifest.skipped_invalid_proto != 0ull) {
        return fail("Nonzero skipped_invalid_proto_index_instances: " +
                    std::to_string(manifest.skipped_invalid_proto));
    }
    if (manifest.geometry_substitutions != 0ull) {
        return fail("Nonzero geometry_substitutions: " +
                    std::to_string(manifest.geometry_substitutions));
    }
    if (manifest.opt_frustum_margin >= 0.0 || manifest.opt_max_insts_per_pi > 0ull ||
        manifest.opt_spatial_batch || manifest.opt_nested_fit) {
        return fail("Manifest was generated with non-lossless options enabled");
    }
    if (!manifest.opt_include_pi || !manifest.opt_include_curves ||
        !manifest.opt_include_volumes || !manifest.opt_element_filter.empty() ||
        !manifest.opt_curves_elements.empty() || !manifest.opt_instancers_elements.empty()) {
        if (options.include_point_instancers && manifest.skipped_pi != 0ull) {
            return fail("Nonzero skipped_point_instancers: " +
                        std::to_string(manifest.skipped_pi));
        }
        if (options.include_curves &&
            (manifest.skipped_curves != 0ull || manifest.unsupported_curves != 0ull)) {
            return fail("Nonzero skipped/unsupported curves");
        }
        if (options.include_volumes && manifest.skipped_volumes != 0ull) {
            return fail("Nonzero skipped_volumes: " +
                        std::to_string(manifest.skipped_volumes));
        }
    } else if (manifest.skipped_pi != 0ull || manifest.skipped_curves != 0ull ||
               manifest.unsupported_curves != 0ull || manifest.skipped_volumes != 0ull) {
        return fail("Full-scene lossless run skipped PIs, curves, or volumes");
    }
    if (manifest.emitted_pi_instances + manifest.partitioned_pi_instances !=
        manifest.total_pi_draw_items) {
        return fail("Rendered PI draw item mismatch: emitted(" +
                    std::to_string(manifest.emitted_pi_instances) +
                    ") + partitioned(" +
                    std::to_string(manifest.partitioned_pi_instances) +
                    ") != total_pi_draw_items(" +
                    std::to_string(manifest.total_pi_draw_items) + ")");
    }

    const auto stage = pxr::UsdStage::Open(
        usd_path.string(),
        options.load_payloads ? pxr::UsdStage::LoadAll : pxr::UsdStage::LoadNone);
    if (!stage) {
        return fail("OpenUSD failed to open stage '" + usd_path.string() + "'");
    }

    const RenderPurposes purposes{stage};
    const auto filter_tokens = split_filter_tokens(
        manifest.opt_element_filter.empty()
            ? std::string_view{options.element_filter}
            : std::string_view{manifest.opt_element_filter});

    auto has_valid_mesh = [&sample](const pxr::UsdGeomMesh &mesh_prim) -> bool {
        pxr::VtArray<pxr::GfVec3f> points;
        pxr::VtArray<int> counts, indices;
        if (!sample.attribute(mesh_prim.GetPointsAttr(), &points) ||
            points.empty() ||
            !sample.attribute(mesh_prim.GetFaceVertexCountsAttr(), &counts) ||
            !sample.attribute(mesh_prim.GetFaceVertexIndicesAttr(), &indices) ||
            counts.empty() || indices.empty()) {
            return false;
        }
        std::size_t c = 0u;
        for (const int vc : counts) {
            if (vc >= 3 && c + static_cast<std::size_t>(vc) <= indices.size()) {
                return true;
            }
            c += static_cast<std::size_t>(std::max(0, vc));
        }
        return false;
    };

    auto count_valid_curve_strands = [&sample](const pxr::UsdGeomCurves &curves) -> std::uint64_t {
        pxr::VtArray<pxr::GfVec3f> points;
        pxr::VtArray<int> vcounts;
        sample.attribute(curves.GetPointsAttr(), &points);
        sample.attribute(curves.GetCurveVertexCountsAttr(), &vcounts);
        auto widths = read_curve_widths(sample, curves);
        const auto layout = read_curve_layout(sample, curves, vcounts, points.size());
        if (!layout || !prepare_curve_controls(curves, sample, vcounts, points, widths, *layout)) {
            return 0ull;
        }
        const std::size_t min_pts = layout->minimum_points();
        std::size_t pt_cursor = 0u;
        std::uint64_t kept = 0ull;
        for (const int raw_c : vcounts) {
            const std::size_t cnt = static_cast<std::size_t>(std::max(0, raw_c));
            if (pt_cursor + cnt > points.size()) break;
            if (cnt >= min_pts) ++kept;
            pt_cursor += cnt;
        }
        return kept;
    };

    const auto stage_dir = usd_path.parent_path();
    auto volume_has_field = [&](const pxr::UsdPrim &vol_prim) -> bool {
        const pxr::UsdVolVolume usd_vol(vol_prim);
        auto check_fp = [&](const pxr::UsdPrim &fp) -> bool {
            if (!fp) return false;
            pxr::SdfAssetPath asset_path;
            const pxr::UsdVolOpenVDBAsset vdb(fp);
            bool has_file = false;
            if (vdb.GetFilePathAttr() &&
                sample.attribute(vdb.GetFilePathAttr(), &asset_path)) {
                has_file = true;
            } else if (const auto a1 = fp.GetAttribute(pxr::TfToken("inputs:filePath"));
                       a1 && sample.attribute(a1, &asset_path)) {
                has_file = true;
            } else if (const auto a2 = fp.GetAttribute(pxr::TfToken("filePath"));
                       a2 && sample.attribute(a2, &asset_path)) {
                has_file = true;
            }
            if (!has_file) return false;
            const auto disk_p = resolve_asset_disk_path(asset_path, stage_dir);
            return !disk_p.empty() && std::filesystem::exists(disk_p);
        };
        for (const auto &rel : usd_vol.GetPrim().GetRelationships()) {
            const std::string rname = rel.GetName().GetString();
            if (!rname.starts_with("field:")) continue;
            pxr::SdfPathVector tgts;
            rel.GetTargets(&tgts);
            for (const auto &tp : tgts) {
                if (check_fp(stage->GetPrimAtPath(tp))) return true;
            }
        }
        for (const auto &sub : pxr::UsdPrimRange(vol_prim, pxr::UsdTraverseInstanceProxies())) {
            if (sub != vol_prim && sub.IsA<pxr::UsdVolOpenVDBAsset>() && check_fp(sub)) {
                return true;
            }
        }
        return false;
    };

    ReconcileChecksum128 exp_non_pi_meshes;
    ReconcileChecksum128 exp_non_pi_curves;
    ReconcileChecksum128 exp_volumes;
    std::uint64_t exp_non_pi_curve_strands = 0ull;
    std::map<std::string, std::uint64_t> exp_curve_strands_by_prim;
    std::set<pxr::SdfPath> non_pi_curve_sources;
    std::uint64_t min_stored_strands = 0ull;
    std::vector<pxr::UsdPrim> top_pis;

    auto range = pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies());
    for (auto it = range.begin(); it != range.end(); ++it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) continue;
        if (!prim.IsActive()) {
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomImageable>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken tok;
            if (sample.attribute(img.GetVisibilityAttr(), &tok) &&
                tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                continue;
            }
        }
        if (!purposes.accepts(it) || !selected_stage_prim(filter_tokens, it)) {
            continue;
        }
        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            if (manifest.opt_include_pi) {
                top_pis.push_back(prim);
            }
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomCurves>()) {
            if (manifest.opt_include_curves) {
                const std::uint64_t kept =
                    count_valid_curve_strands(pxr::UsdGeomCurves(prim));
                if (kept > 0ull) {
                    exp_non_pi_curves.add("curve", prim.GetPath().GetString());
                    exp_non_pi_curve_strands += kept;
                    exp_curve_strands_by_prim.emplace(prim.GetPath().GetString(), kept);
                    // Native instance proxies share topology. Material binding can
                    // require additional stored copies, so this is a lower bound.
                    const auto source = prim.IsInstanceProxy() ? prim.GetPrimInPrototype() : prim;
                    if (non_pi_curve_sources.insert(source.GetPath()).second) min_stored_strands += kept;
                }
            }
            continue;
        }
        if (prim.IsA<pxr::UsdVolVolume>()) {
            if (manifest.opt_include_volumes && volume_has_field(prim)) {
                exp_volumes.add("vol", prim.GetPath().GetString());
            }
            it.PruneChildren();
            continue;
        }
        if (prim.IsA<pxr::UsdGeomMesh>()) {
            if (has_valid_mesh(pxr::UsdGeomMesh(prim))) {
                exp_non_pi_meshes.add("mesh", prim.GetPath().GetString());
            }
            continue;
        }
    }

    struct ExpProtoSummary {
        bool built{false};
        bool non_empty{false};
        std::vector<pxr::UsdPrim> nested_pis;
    };
    struct ExpPiCache {
        bool valid{false};
        std::string path;
        std::uint64_t raw_count{};
        std::uint64_t masked_count{};
        pxr::VtArray<int> proto_indices;
        std::vector<std::int64_t> active_ids;
        std::vector<ExpProtoSummary *> protos;
    };
    std::unordered_map<std::string, ExpProtoSummary> exp_proto_map;
    std::unordered_map<std::string, ExpPiCache> exp_nested_pi_map;

    auto summarize_proto = [&](const pxr::UsdPrim &proto_prim) -> ExpProtoSummary * {
        if (!proto_prim) return nullptr;
        const std::string pkey = proto_prim.GetPath().GetString();
        auto &ps = exp_proto_map[pkey];
        if (ps.built) return &ps;
        ps.built = true;
        if (!proto_prim.IsActive()) return &ps;
        bool has_mesh = false;
        bool has_curve = false;
        auto srange = pxr::UsdPrimRange(proto_prim, pxr::UsdTraverseInstanceProxies());
        for (auto sit = srange.begin(); sit != srange.end(); ++sit) {
            const pxr::UsdPrim p = *sit;
            if (!p.IsActive()) {
                sit.PruneChildren();
                continue;
            }
            if (p != proto_prim && p.IsA<pxr::UsdGeomImageable>()) {
                const pxr::UsdGeomImageable img(p);
                pxr::TfToken tok;
                if (sample.attribute(img.GetVisibilityAttr(), &tok) &&
                    tok == pxr::UsdGeomTokens->invisible) {
                    sit.PruneChildren();
                    continue;
                }
            }
            if (!purposes.accepts(sit)) { continue; }
            if (p != proto_prim && p.IsA<pxr::UsdGeomPointInstancer>()) {
                ps.nested_pis.push_back(p);
                sit.PruneChildren();
                continue;
            }
            if (p.IsA<pxr::UsdGeomCurves>()) {
                if (manifest.opt_include_curves) {
                    const auto kept = count_valid_curve_strands(pxr::UsdGeomCurves(p));
                    if (kept != 0ull) {
                        has_curve = true;
                        if (exp_curve_strands_by_prim.emplace(p.GetPath().GetString(), kept).second) {
                            min_stored_strands += kept;
                        }
                    }
                }
                continue;
            }
            if (p.IsA<pxr::UsdGeomMesh>()) {
                if (has_valid_mesh(pxr::UsdGeomMesh(p))) {
                    has_mesh = true;
                }
            }
        }
        ps.non_empty = has_mesh || has_curve || !ps.nested_pis.empty();
        return &ps;
    };

    auto parse_exp_pi = [&](const pxr::UsdPrim &pi_prim, ExpPiCache &dst) -> bool {
        dst.path = pi_prim.GetPath().GetString();
        const pxr::UsdGeomPointInstancer pi(pi_prim);
        const pxr::UsdTimeCode tc = sample.instancer_time(pi);
        if (!sample.attribute(pi.GetProtoIndicesAttr(), &dst.proto_indices) ||
            dst.proto_indices.empty()) {
            return false;
        }
        pxr::SdfPathVector proto_paths;
        if (!pi.GetPrototypesRel().GetTargets(&proto_paths) || proto_paths.empty()) {
            return false;
        }
        dst.raw_count = dst.proto_indices.size();
        pxr::VtArray<std::int64_t> raw_ids;
        const bool has_ids =
            sample.attribute(pi.GetIdsAttr(), &raw_ids) &&
            raw_ids.size() == dst.proto_indices.size();
        dst.active_ids.resize(dst.proto_indices.size());
        for (std::size_t i = 0u; i < dst.proto_indices.size(); ++i) {
            dst.active_ids[i] = has_ids ? raw_ids[i] : static_cast<std::int64_t>(i);
        }
        const std::vector<bool> mask = pi.ComputeMaskAtTime(tc);
        if (!mask.empty() && mask.size() == dst.proto_indices.size()) {
            std::size_t w = 0u;
            for (std::size_t i = 0u; i < dst.proto_indices.size(); ++i) {
                if (mask[i]) {
                    dst.proto_indices[w] = dst.proto_indices[i];
                    dst.active_ids[w] = dst.active_ids[i];
                    ++w;
                }
            }
            dst.proto_indices.resize(w);
            dst.active_ids.resize(w);
        }
        dst.masked_count = dst.raw_count - dst.proto_indices.size();
        dst.protos.reserve(proto_paths.size());
        for (const auto &pp : proto_paths) {
            dst.protos.push_back(summarize_proto(stage->GetPrimAtPath(pp)));
        }
        dst.valid = true;
        return true;
    };

    ReconcileChecksum128 exp_global_depth0;
    ReconcileChecksum128 exp_global_nested;
    std::string id_scratch;

    std::unordered_map<std::string, UsdReconcilePiEntry> manifest_pi_by_path;
    for (const auto &pe : manifest.pis) {
        manifest_pi_by_path.emplace(pe.path, pe);
    }

    auto verify_pi_rec = [&](auto &&self_v,
                             const pxr::UsdPrim &pi_prim,
                             int depth,
                             std::size_t prefix_len,
                             std::uint64_t &raw_cnt,
                             std::uint64_t &masked_cnt,
                             std::uint64_t &active_d0,
                             std::uint64_t &nested_act,
                             ReconcileChecksum128 &d0_hash,
                             ReconcileChecksum128 &nest_hash) -> bool {
        if (depth > 4) return true;
        ExpPiCache local_e;
        ExpPiCache *ep = &local_e;
        if (depth > 0) {
            auto [it, ins] = exp_nested_pi_map.try_emplace(pi_prim.GetPath().GetString());
            if (ins) {
                parse_exp_pi(pi_prim, it->second);
            }
            ep = &it->second;
        } else {
            parse_exp_pi(pi_prim, local_e);
        }
        if (!ep->valid) {
            return true;
        }
        if (depth == 0) raw_cnt += ep->raw_count;
        masked_cnt += ep->masked_count;
        for (std::size_t i = 0u; i < ep->proto_indices.size(); ++i) {
            const int pidx = ep->proto_indices[i];
            if (pidx < 0 || static_cast<std::size_t>(pidx) >= ep->protos.size()) {
                return fail("Independent USD check found invalid protoIndex in " + ep->path);
            }
            const ExpProtoSummary *ps = ep->protos[static_cast<std::size_t>(pidx)];
            if (ps == nullptr || !ps->non_empty) {
                return fail("Independent USD check found empty prototype in " + ep->path);
            }
            id_scratch.resize(prefix_len);
            if (depth > 0) id_scratch.push_back('/');
            id_scratch.append(ep->path);
            id_scratch.push_back('#');
            char buf[32];
            const auto [p, ec] = std::to_chars(buf, buf + sizeof(buf), ep->active_ids[i]);
            if (ec == std::errc{}) {
                id_scratch.append(buf, static_cast<std::size_t>(p - buf));
            }
            if (depth == 0) {
                ++active_d0;
                d0_hash.add("pi0", id_scratch);
                exp_global_depth0.add("pi0", id_scratch);
            } else {
                ++nested_act;
                nest_hash.add("piN", id_scratch);
                exp_global_nested.add("piN", id_scratch);
            }
            const std::size_t sub_prefix = id_scratch.size();
            for (const auto &np : ps->nested_pis) {
                if (!self_v(self_v, np, depth + 1, sub_prefix,
                            raw_cnt, masked_cnt, active_d0, nested_act,
                            d0_hash, nest_hash)) {
                    return false;
                }
                id_scratch.resize(sub_prefix);
            }
        }
        return true;
    };

    for (const auto &pi_prim : top_pis) {
        const std::string pip = pi_prim.GetPath().GetString();
        const auto mit = manifest_pi_by_path.find(pip);
        if (mit == manifest_pi_by_path.end()) {
            return fail("Missing top-level PointInstancer in manifest: " + pip);
        }
        std::uint64_t raw_c = 0ull, masked_c = 0ull, act_d0 = 0ull, nest_a = 0ull;
        ReconcileChecksum128 d0_h, n_h;
        id_scratch.clear();
        if (!verify_pi_rec(verify_pi_rec, pi_prim, 0, 0u,
                           raw_c, masked_c, act_d0, nest_a, d0_h, n_h)) {
            return false;
        }
        const auto &rec = mit->second;
        if (rec.raw_instances != raw_c || rec.authored_masked != masked_c ||
            rec.active_depth0 != act_d0 || rec.nested_active != nest_a ||
            rec.depth0_sum_hex != d0_h.sum_hex() ||
            rec.depth0_xor_hex != d0_h.xor_hex() ||
            rec.nested_sum_hex != n_h.sum_hex() ||
            rec.nested_xor_hex != n_h.xor_hex()) {
            return fail("PI mismatch for " + pip + ": expected raw=" +
                        std::to_string(raw_c) + " masked=" + std::to_string(masked_c) +
                        " active0=" + std::to_string(act_d0) + " nested=" + std::to_string(nest_a) +
                        " sum0=" + d0_h.sum_hex() + " sumN=" + n_h.sum_hex() +
                        " vs manifest raw=" + std::to_string(rec.raw_instances) +
                        " masked=" + std::to_string(rec.authored_masked) +
                        " active0=" + std::to_string(rec.active_depth0) +
                        " nested=" + std::to_string(rec.nested_active) +
                        " sum0=" + rec.depth0_sum_hex + " sumN=" + rec.nested_sum_hex);
        }
    }

    if (manifest.top_level_pi_count != top_pis.size() ||
        manifest.pis.size() != top_pis.size()) {
        return fail("Top-level PI count mismatch: expected " +
                    std::to_string(top_pis.size()) + " got " +
                    std::to_string(manifest.top_level_pi_count));
    }
    if (manifest.non_pi_meshes != exp_non_pi_meshes.count ||
        manifest.non_pi_mesh_sum128 != exp_non_pi_meshes.sum_hex() ||
        manifest.non_pi_mesh_xor128 != exp_non_pi_meshes.xor_hex()) {
        return fail("Non-PI mesh mismatch: expected " +
                    std::to_string(exp_non_pi_meshes.count) + " sum=" +
                    exp_non_pi_meshes.sum_hex() + " vs manifest " +
                    std::to_string(manifest.non_pi_meshes) + " sum=" +
                    manifest.non_pi_mesh_sum128);
    }
    if (manifest.non_pi_curve_prims != exp_non_pi_curves.count ||
        manifest.non_pi_curve_sum128 != exp_non_pi_curves.sum_hex() ||
        manifest.non_pi_curve_xor128 != exp_non_pi_curves.xor_hex()) {
        return fail("Non-PI curve prim mismatch: expected " +
                    std::to_string(exp_non_pi_curves.count) + " vs manifest " +
                    std::to_string(manifest.non_pi_curve_prims));
    }
    if (manifest.volume_prims != exp_volumes.count ||
        manifest.volume_sum128 != exp_volumes.sum_hex() ||
        manifest.volume_xor128 != exp_volumes.xor_hex()) {
        return fail("Volume prim mismatch: expected " +
                    std::to_string(exp_volumes.count) + " vs manifest " +
                    std::to_string(manifest.volume_prims));
    }
    if (manifest.top_level_pi_active != exp_global_depth0.count ||
        manifest.top_level_pi_sum128 != exp_global_depth0.sum_hex() ||
        manifest.top_level_pi_xor128 != exp_global_depth0.xor_hex()) {
        return fail("Global depth-0 PI mismatch");
    }
    if (manifest.nested_pi_active != exp_global_nested.count ||
        manifest.nested_pi_sum128 != exp_global_nested.sum_hex() ||
        manifest.nested_pi_xor128 != exp_global_nested.xor_hex()) {
        return fail("Global nested PI mismatch");
    }
    if (legacy_curves) {
        if (manifest.emitted_curves < min_stored_strands) {
            return fail("Stored curve strands below the distinct USD geometry minimum: expected at least " +
                        std::to_string(min_stored_strands) + ", got " + std::to_string(manifest.emitted_curves));
        }
        if (diagnostic && manifest.opt_include_curves) {
            *diagnostic = "Legacy v1 curve evidence: stored strands=" + std::to_string(manifest.emitted_curves) +
                          ", distinct USD geometry minimum=" + std::to_string(min_stored_strands) +
                          ", composed non-PI strand occurrences=" + std::to_string(exp_non_pi_curve_strands) +
                          ". Per-attachment strand counts are unavailable in this schema.";
        }
    } else {
        for (const auto &[path, expected] : exp_curve_strands_by_prim) {
            const auto it = manifest.curve_strands_by_prim.find(path);
            const auto rendered = it == manifest.curve_strands_by_prim.end() ? 0ull : it->second;
            if (rendered != expected) {
                return fail("Curve strand mismatch at " + path + ": expected " +
                            std::to_string(expected) + ", got " + std::to_string(rendered));
            }
        }
        if (manifest.curve_strands_by_prim.size() != exp_curve_strands_by_prim.size()) {
            return fail("Manifest contains unexpected curve prims");
        }
        std::uint64_t stored = 0ull;
        for (const auto &chunk : manifest.stored_curve_chunks) stored += chunk.second;
        if (manifest.emitted_curves != stored) {
            return fail("Stored curve strand mismatch: expected " + std::to_string(stored) +
                        ", got " + std::to_string(manifest.emitted_curves));
        }
        if (diagnostic && manifest.opt_include_curves) {
            *diagnostic = "Verified curve strands per prim: " + std::to_string(exp_curve_strands_by_prim.size()) +
                          " paths, " + std::to_string(exp_non_pi_curve_strands) +
                          " composed non-PI strand occurrences, " + std::to_string(stored) + " stored strands.";
        }
    }
    return true;
#endif
}

bool inspect_ptex_file(
    const std::filesystem::path &ptex_path,
    std::ostream &out,
    std::string *error) {
#ifndef PSYCLES_HAS_PTEX
    (void)ptex_path;
    (void)out;
    if (error != nullptr) {
        *error = "Ptex support was not enabled at build time";
    }
    return false;
#else
    if (is_apple_double(ptex_path)) {
        if (error != nullptr) {
            *error = "Refusing AppleDouble metadata file '" + ptex_path.string() + "'";
        }
        return false;
    }
    if (!std::filesystem::exists(ptex_path)) {
        if (error != nullptr) {
            *error = "Ptex file does not exist: '" + ptex_path.string() + "'";
        }
        return false;
    }
    Ptex::String ptex_err;
    Ptex::PtexPtr<Ptex::PtexTexture> tex(
        Ptex::PtexTexture::open(ptex_path.string().c_str(), ptex_err, false));
    if (!tex) {
        if (error != nullptr) {
            *error = ptex_err.c_str();
        }
        return false;
    }
    const auto info = tex->getInfo();
    int max_u = 0, max_v = 0;
    int const_faces = 0;
    std::vector<float> pix_buf(static_cast<std::size_t>(std::max(info.numChannels, 1)), 0.0f);
    double c0_sum = 0.0;
    float c0_min = std::numeric_limits<float>::infinity();
    float c0_max = -std::numeric_limits<float>::infinity();
    std::uint64_t sample_count = 0u;
    std::uint64_t total_texels = 0u;
    for (int f = 0; f < info.numFaces; ++f) {
        const auto &fi = tex->getFaceInfo(f);
        const int ures = fi.res.u();
        const int vres = fi.res.v();
        max_u = std::max(max_u, ures);
        max_v = std::max(max_v, vres);
        if (fi.isConstant()) {
            ++const_faces;
            ++total_texels;
        } else {
            total_texels += static_cast<std::uint64_t>(ures) * static_cast<std::uint64_t>(vres);
        }
        if (f < 256 && info.numChannels > 0) {
            const int su = fi.isConstant() ? 1 : std::min(ures, 4);
            const int sv = fi.isConstant() ? 1 : std::min(vres, 4);
            for (int y = 0; y < sv; ++y) {
                for (int x = 0; x < su; ++x) {
                    const int px = fi.isConstant() ? 0 : (x * ures) / su;
                    const int py = fi.isConstant() ? 0 : (y * vres) / sv;
                    tex->getPixel(f, px, py, pix_buf.data(), 0, std::min(info.numChannels, 1));
                    const float val = pix_buf[0];
                    if (std::isfinite(val)) {
                        c0_sum += val;
                        c0_min = std::min(c0_min, val);
                        c0_max = std::max(c0_max, val);
                        ++sample_count;
                    }
                }
            }
        }
    }
    const double c0_mean = sample_count > 0 ? (c0_sum / static_cast<double>(sample_count)) : 0.0;
    out << "Ptex Inspect: " << ptex_path.string()
        << " meshType=" << Ptex::MeshTypeName(info.meshType)
        << " dataType=" << Ptex::DataTypeName(info.dataType)
        << " channels=" << info.numChannels
        << " alpha=" << info.alphaChannel
        << " faces=" << info.numFaces
        << " constFaces=" << const_faces
        << " maxRes=" << max_u << "x" << max_v
        << " totalTexels=" << total_texels
        << " mipmaps=" << (tex->hasMipMaps() ? "yes" : "no")
        << " ch0Range=[" << c0_min << ", " << c0_max << "]"
        << " ch0Mean=" << c0_mean << '\n';
    return true;
#endif
}

UsdDeltaUpdate UsdSceneSession::advance_frame(
    double time_code,
    contract::CompiledScene *compiled) {
    UsdDeltaUpdate res;
#ifndef PSYCLES_HAS_OPENUSD
    (void)time_code;
    (void)compiled;
    res.diagnostics.push_back("OpenUSD support is required for UsdSceneSession::advance_frame");
    return res;
#else
    if (!_retained_openusd) {
        res.diagnostics.push_back(
            "UsdSceneSession::advance_frame requires loading with retain_stage_for_animation=true");
        return res;
    }
    const auto retained = std::static_pointer_cast<const RetainedOpenUsdStage>(_retained_openusd);
    if (!retained || !retained->stage) {
        res.diagnostics.push_back("Retained OpenUSD stage is missing");
        return res;
    }

    const UsdSample sample{time_code};
    pxr::UsdGeomXformCache xform_cache{pxr::UsdTimeCode(time_code)};
    const auto &snap0 = _database.snapshot();

    contract::SceneDelta inst_delta;
    for (const auto &entry : retained->animated_instances) {
        const auto it = snap0.instances.find(entry.id);
        if (it == snap0.instances.end()) {
            continue;
        }
        const pxr::UsdPrim prim = retained->stage->GetPrimAtPath(entry.prim_path);
        if (!prim || !prim.IsActive()) {
            continue;
        }
        const Mat4f world_usd = mat4d_to_core_mat4f(sample.world(xform_cache, prim));
        const Mat4f world_core = usd_transform_to_core(retained->space, world_usd);
        if (world_core.elements != it->second.transform.elements) {
            auto updated = it->second;
            updated.transform = world_core;
            inst_delta.emplace<contract::UpsertInstance>(entry.id, std::move(updated));
        }
    }

    contract::SceneDelta light_delta;
    for (const auto &entry : retained->animated_lights) {
        const auto it = snap0.lights.find(entry.id);
        if (it == snap0.lights.end()) {
            continue;
        }
        const pxr::UsdPrim prim = retained->stage->GetPrimAtPath(entry.prim_path);
        if (!prim || !prim.IsActive()) {
            continue;
        }
        const auto opt_light = evaluate_usd_analytic_light(
            sample, xform_cache, prim, retained->space, retained->options,
            retained->ray_visibility, entry.is_caustics_light, entry.photon_only,
            &res.diagnostics);
        if (opt_light && !light_desc_equal(*opt_light, it->second)) {
            light_delta.emplace<contract::UpsertLight>(entry.id, *opt_light);
        }
    }

    contract::SceneDelta cam_delta;
    for (const auto &[cam_path, cid] : retained->cameras) {
        const auto it = snap0.cameras.find(cid);
        if (it == snap0.cameras.end()) {
            continue;
        }
        const pxr::UsdPrim prim = retained->stage->GetPrimAtPath(cam_path);
        if (!prim || !prim.IsActive()) {
            continue;
        }
        auto cam = evaluate_usd_camera_desc(
            sample, xform_cache, prim, retained->space, retained->options,
            retained->effective_enable_dof, &res.diagnostics);
        if (!cam) { return res; }
        if (!camera_desc_equal(*cam, it->second)) {
            cam_delta.emplace<contract::UpsertCamera>(cid, std::move(*cam));
        }
    }

    if (inst_delta.commands.empty() && light_delta.commands.empty() && cam_delta.commands.empty()) {
        res.committed = true;
        if (compiled != nullptr) {
            res.compiled_result = contract::SceneUpdateResult{
                .updated = false,
                .new_revision = snap0.revision};
        }
        return res;
    }

    bool first_sub = true;
    contract::SceneUpdateResult merged_cu;
    bool has_cu = false;
    auto apply_sub = [&](contract::SceneDelta &sub) -> bool {
        if (sub.commands.empty()) {
            return true;
        }
        const auto &cur_snap = _database.snapshot();
        sub.base_revision = cur_snap.revision;
        if (first_sub) {
            res.delta.base_revision = cur_snap.revision;
            first_sub = false;
        }
        const auto applied = _database.apply(sub);
        res.changes |= applied.changes;
        for (const auto &d : applied.diagnostics) {
            res.diagnostics.push_back(d.message);
        }
        if (!applied.committed) {
            res.committed = false;
            return false;
        }
        res.committed = true;
        if (compiled != nullptr) {
            const auto cu = compiled->apply_delta(
                _database.snapshot(), sub, applied.changes);
            has_cu = true;
            merged_cu.updated |= cu.updated;
            merged_cu.requires_session_reset |= cu.requires_session_reset;
            merged_cu.blas_rebuilt |= cu.blas_rebuilt;
            merged_cu.tlas_rebuilt |= cu.tlas_rebuilt;
            merged_cu.lights_rebuilt |= cu.lights_rebuilt;
            merged_cu.materials_rebuilt |= cu.materials_rebuilt;
            merged_cu.runtime_parameters_updated |= cu.runtime_parameters_updated;
            merged_cu.applied_changes |= cu.applied_changes;
            merged_cu.new_revision = cu.new_revision;
            merged_cu.diagnostics.insert(
                merged_cu.diagnostics.end(),
                cu.diagnostics.begin(),
                cu.diagnostics.end());
        }
        res.delta.commands.insert(
            res.delta.commands.end(),
            std::make_move_iterator(sub.commands.begin()),
            std::make_move_iterator(sub.commands.end()));
        return true;
    };
    if (!apply_sub(inst_delta) || !apply_sub(light_delta) || !apply_sub(cam_delta)) {
        if (has_cu) {
            res.compiled_result = std::move(merged_cu);
        }
        return res;
    }
    if (has_cu) {
        res.compiled_result = std::move(merged_cu);
    }
    return res;
#endif
}

} // namespace psycles::frontend_usd
