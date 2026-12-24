#include "openusd_point_expansion.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

auto UsdSceneSession::StageImport::PointExpansion::get_proto_bounds(const pxr::UsdPrim &proto_prim) -> ProtoBoundInfo {
    if (!proto_prim) {
        return {};
    }
    const std::string pkey = proto_prim.GetPath().GetString();
    if (const auto bit = proto_bounds_cache.find(pkey);
        bit != proto_bounds_cache.end()) {
        return bit->second;
    }
    ProtoBoundInfo info;
    const pxr::GfBBox3d bbox =
        bbox_cache.ComputeUntransformedBound(proto_prim);
    const pxr::GfRange3d brange = bbox.ComputeAlignedRange();
    if (!brange.IsEmpty()) {
        const pxr::GfVec3d bmin = brange.GetMin();
        const pxr::GfVec3d bmax = brange.GetMax();
        const pxr::GfVec3d bc = 0.5 * (bmin + bmax);
        const pxr::GfVec3d be = 0.5 * (bmax - bmin);
        info.center_local = Vec3f{
            static_cast<float>(bc[0]),
            static_cast<float>(bc[1]),
            static_cast<float>(bc[2])};
        info.radius_local = static_cast<float>(be.GetLength());
        info.has_bounds = true;
    }
    proto_bounds_cache.emplace(pkey, info);
    return info;
}

auto UsdSceneSession::StageImport::PointExpansion::max_core_scale_fn(const Mat4f &m) noexcept -> float {
    const float sx = std::sqrt(
        m.elements[0] * m.elements[0] +
        m.elements[1] * m.elements[1] +
        m.elements[2] * m.elements[2]);
    const float sy = std::sqrt(
        m.elements[4] * m.elements[4] +
        m.elements[5] * m.elements[5] +
        m.elements[6] * m.elements[6]);
    const float sz = std::sqrt(
        m.elements[8] * m.elements[8] +
        m.elements[9] * m.elements[9] +
        m.elements[10] * m.elements[10]);
    return std::max({sx, sy, sz});
}

auto UsdSceneSession::StageImport::PointExpansion::placement_lod_metric(const pxr::GfMatrix4d &inst_world_gf,
        const ProtoBoundInfo &pb) noexcept -> float {
    const Mat4f inst_core = usd_transform_to_core(
        load.session._space, mat4d_to_core_mat4f(inst_world_gf));
    const float scale = max_core_scale_fn(inst_core);
    if (!load.pi_cam_view.valid) {
        return scale;
    }
    const Vec3f c_core = pb.has_bounds
        ? transform_point_mat4(inst_core, pb.center_local)
        : Vec3f{
              inst_core.elements[12u],
              inst_core.elements[13u],
              inst_core.elements[14u]};
    const float r_core = pb.has_bounds ? (pb.radius_local * scale) : 0.0f;
    const Vec3f c_cam = transform_point_mat4(load.pi_cam_view.world_to_camera, c_core);
    if (-c_cam.z + r_core > 0.0f) {
        const float depth_m = std::max(
            -c_cam.z - r_core, std::max(load.pi_cam_view.near_clip, 0.05f));
        return scale * load.pi_cam_view.focal_pixels / depth_m;
    }
    return scale * 1.0e-3f;
}

auto UsdSceneSession::StageImport::PointExpansion::hash_pi_tier1(const RawCageKey &cage,
        const std::array<float, 16> &rel_mat,
        int uniform_lv,
        bool disp_enabled) noexcept -> std::uint64_t {
    std::uint64_t h = load.hash_raw_cage(cage);
    const auto mix = [&](std::uint64_t w) noexcept {
        h = (h ^ w) * 1099511628211ull;
    };
    mix(static_cast<std::uint64_t>(uniform_lv));
    mix(static_cast<std::uint64_t>(disp_enabled));
    for (const float v : rel_mat) {
        mix(std::bit_cast<std::uint32_t>(v));
    }
    return h;
}

auto UsdSceneSession::StageImport::PointExpansion::resolve_pi_child_uniform_subdiv(const ChildMeshScan &cm,
        const pxr::GfMatrix4d &rep_world_gf) -> int {
    if (!cm.is_catmull_clark || load.options.flat_cage || cm.n_faces > 100000ull) {
        return 0;
    }
    if (load.options.subdiv_level >= 0) {
        return std::clamp(load.options.subdiv_level, 0, 3);
    }
    const Mat4f child_world_core = usd_transform_to_core(
        load.session._space, mat4d_to_core_mat4f(cm.rel_gf * rep_world_gf));
    auto col_len = [&](std::size_t c) noexcept {
        const float x = child_world_core.elements[c * 4u + 0u];
        const float y = child_world_core.elements[c * 4u + 1u];
        const float z = child_world_core.elements[c * 4u + 2u];
        return std::sqrt(x * x + y * y + z * z);
    };
    const float sx = cm.local_extents.x * col_len(0u);
    const float sy = cm.local_extents.y * col_len(1u);
    const float sz = cm.local_extents.z * col_len(2u);
    const float world_diag_m = std::sqrt(sx * sx + sy * sy + sz * sz);
    const float approx_face_m =
        world_diag_m / std::sqrt(std::max(static_cast<float>(cm.n_faces), 1.0f));
    if (load.pi_cam_view.valid) {
        const Vec3f c_core = transform_point_mat4(child_world_core, cm.local_center);
        const float r_core = 0.5f * world_diag_m;
        const Vec3f c_cam = transform_point_mat4(load.pi_cam_view.world_to_camera, c_core);
        if (-c_cam.z + r_core <= 0.0f) {
            return 0;
        }
        const float depth_m = std::max(
            -c_cam.z - r_core, std::max(load.pi_cam_view.near_clip, 0.05f));
        const float face_px =
            approx_face_m * load.pi_cam_view.focal_pixels / depth_m;
        if (cm.disp_enabled) {
            if (face_px >= 6.0f && cm.n_faces <= 35000ull) return 2;
            if (face_px >= 2.0f && cm.n_faces <= 60000ull) return 1;
            return 0;
        }
        if (face_px >= 12.0f && cm.n_faces <= 16000ull) return 2;
        if (face_px >= 4.0f && cm.n_faces <= 60000ull) return 1;
        return 0;
    }
    if (approx_face_m >= 0.40f) {
        if (cm.disp_enabled) {
            return (cm.n_faces <= 35000ull) ? 2 : 1;
        }
        return (cm.n_faces <= 16000ull) ? 2 : ((cm.n_faces <= 60000ull) ? 1 : 0);
    }
    if ((cm.disp_enabled || approx_face_m >= 0.12f) &&
        world_diag_m >= 0.5f && cm.n_faces <= 12000ull) {
        return 1;
    }
    return 0;
}

auto UsdSceneSession::StageImport::PointExpansion::scan_proto(const pxr::UsdPrim &proto_prim) -> ProtoTemplateScan & {
    const std::string proto_path = proto_prim.GetPath().GetString();
    auto &scan = proto_scans[proto_path];
    if (scan.built) {
        return scan;
    }
    scan.built = true;
    if (!proto_prim || !proto_prim.IsActive()) {
        return scan;
    }
    scan.active = true;
    const pxr::GfMatrix4d proto_world_gf =
        load.sample.world(load.xform_cache, proto_prim);
    double det = 0.0;
    scan.proto_world_inv = proto_world_gf.GetInverse(&det);
    scan.proto_world_core =
        usd_transform_to_core(load.session._space, mat4d_to_core_mat4f(proto_world_gf));
    scan.bounds = get_proto_bounds(proto_prim);

    auto sub_range = pxr::UsdPrimRange(
        proto_prim, pxr::UsdTraverseInstanceProxies());
    const auto visible_child = [&](auto &sit) {
        const pxr::UsdPrim p = *sit;
        if (!p.IsActive()) {
            sit.PruneChildren();
            return false;
        }
        if (p != proto_prim && p.IsA<pxr::UsdGeomImageable>()) {
            const pxr::UsdGeomImageable img(p);
            pxr::TfToken vis_tok;
            if (load.sample.attribute(img.GetVisibilityAttr(), &vis_tok) &&
                vis_tok == pxr::UsdGeomTokens->invisible) {
                sit.PruneChildren();
                return false;
            }
        }
        return load.purposes.accepts(sit);
    };
    // Nested instancers are recorded in this loop and expanded only
    // after it ends. Never pre-read their children in a parent's batch.
    if (parallel_proto_materials) load.reset_material_batch();
    for (auto sit = sub_range.begin(); sit != sub_range.end(); ++sit) {
        if (parallel_proto_materials) {
            if (!load.next_material_prim(sit, sub_range, visible_child)) { break; }
        } else if (!visible_child(sit)) {
            continue;
        }
        const pxr::UsdPrim p = *sit;
        if (p != proto_prim && p.IsA<pxr::UsdGeomPointInstancer>()) {
            std::uint32_t c_vis = contract::all_ray_visibility;
            bool c_caster = false;
            bool c_recv = false;
            load.resolve_inst_flags(p, c_vis, c_caster, c_recv);
            const pxr::GfMatrix4d rel_gf =
                load.sample.world(load.xform_cache, p) *
                scan.proto_world_inv;
            scan.nested_pis.push_back(ProtoNestedPiRec{
                .prim = p,
                .rel_gf = rel_gf,
                .vis_mask = c_vis,
                .caster = c_caster,
                .receiver = c_recv});
            sit.PruneChildren();
            continue;
        }
        if (p.IsA<pxr::UsdGeomCurves>()) {
            const pxr::UsdGeomCurves curves(p);
            pxr::VtArray<int> vcounts;
            load.sample.attribute(curves.GetCurveVertexCountsAttr(), &vcounts);
            load.out.stats.logical_curves += vcounts.size();
            if (!load.options.include_curves ||
                (!load.curve_filter_tokens.empty() &&
                 !element_tokens_allow_prim(load.curve_filter_tokens, p))) {
                ++load.out.stats.skipped_curves;
                continue;
            }
            const auto resolved_mat = load.resolve_bound_material(p);
            std::uint32_t c_vis = contract::all_ray_visibility;
            bool c_caster = false;
            bool c_recv = false;
            load.resolve_inst_flags(p, c_vis, c_caster, c_recv);
            const pxr::GfMatrix4d rel_gf =
                load.sample.world(load.xform_cache, p) *
                scan.proto_world_inv;
            std::vector<contract::GeometryId> cgids;
            if (load.build_curve_chunks(
                    curves, vcounts, p.GetPath().GetString(), "",
                    resolved_mat.id, resolved_mat.is_ri_surface, cgids)) {
                if (!load.options.reconcile_json_path.empty()) {
                    load.reconcile_curve_chunks.emplace(p.GetPath().GetString(), cgids);
                }
                scan.curves.push_back(ProtoCurveRec{
                    .chunk_gids = std::move(cgids),
                    .rel_gf = rel_gf,
                    .vis_mask = c_vis,
                    .caster = c_caster,
                    .receiver = c_recv});
            }
            continue;
        }
        if (!p.IsA<pxr::UsdGeomMesh>()) {
            continue;
        }
        const pxr::UsdGeomMesh mesh_schema(p);
        const auto resolved_mat = load.resolve_bound_material(
            p, parallel_proto_materials ? load.prepared_mesh(p) : nullptr);
        const auto bindings = load.resolve_face_bindings(p, resolved_mat);
        RawCageKey raw_cage;
        if (!load.read_raw_cage(mesh_schema, resolved_mat.id, bindings, raw_cage)) {
            continue;
        }
        const pxr::GfMatrix4d rel_gf =
            load.sample.world(load.xform_cache, p) *
            scan.proto_world_inv;
        const Mat4f rel_mat = mat4d_to_core_mat4f(rel_gf);
        std::uint32_t c_vis = contract::all_ray_visibility;
        bool c_caster = false;
        bool c_recv = false;
        load.resolve_inst_flags(p, c_vis, c_caster, c_recv);
        pxr::GfVec3f lmin = raw_cage.points[0];
        pxr::GfVec3f lmax = lmin;
        for (std::size_t vi = 1u; vi < raw_cage.points.size(); ++vi) {
            const auto &pt = raw_cage.points[vi];
            lmin[0] = std::min(lmin[0], pt[0]);
            lmin[1] = std::min(lmin[1], pt[1]);
            lmin[2] = std::min(lmin[2], pt[2]);
            lmax[0] = std::max(lmax[0], pt[0]);
            lmax[1] = std::max(lmax[1], pt[1]);
            lmax[2] = std::max(lmax[2], pt[2]);
        }
        const Vec3f local_center{
            0.5f * (lmin[0] + lmax[0]),
            0.5f * (lmin[1] + lmax[1]),
            0.5f * (lmin[2] + lmax[2])};
        const Vec3f local_extents{
            lmax[0] - lmin[0],
            lmax[1] - lmin[1],
            lmax[2] - lmin[2]};
        ++load.out.stats.logical_meshes;
        const bool is_cc =
            (raw_cage.subdiv_scheme == pxr::UsdGeomTokens->catmullClark);
        const std::uint64_t n_faces = raw_cage.counts.size();
        scan.meshes.push_back(ChildMeshScan{
            .mesh_schema = mesh_schema,
            .raw_cage = std::move(raw_cage),
            .rel_gf = rel_gf,
            .rel_mat = rel_mat,
            .mat_id = resolved_mat.id,
            .disp = resolved_mat.disp,
            .bindings = bindings,
            .vis_mask = c_vis,
            .caster = c_caster,
            .receiver = c_recv,
            .local_center = local_center,
            .local_extents = local_extents,
            .is_catmull_clark = is_cc,
            .disp_enabled =
                (load.options.enable_displacement && resolved_mat.disp.enabled),
            .n_faces = n_faces});
    }
    if (parallel_proto_materials) load.reset_material_batch();
    return scan;
}

auto UsdSceneSession::StageImport::PointExpansion::prepare_proto(const pxr::UsdPrim &proto_prim,
        const std::optional<pxr::GfMatrix4d> &rep_world_gf) -> PreparedProto & {
    const std::string proto_path = proto_prim.GetPath().GetString();
    ProtoTemplateScan &scan = scan_proto(proto_prim);
    if (!scan.active) {
        auto &pp = prepared_protos[proto_path];
        pp.built = true;
        return pp;
    }

    std::vector<int> mesh_levels(scan.meshes.size(), 0);
    bool any_nz = false;
    for (std::size_t mi = 0u; mi < scan.meshes.size(); ++mi) {
        const auto &cm = scan.meshes[mi];
        int lv = 0;
        if (cm.is_catmull_clark && !load.options.flat_cage) {
            if (load.options.subdiv_level >= 0) {
                lv = std::clamp(load.options.subdiv_level, 0, 3);
            } else if (cm.raw_cage.policy.uniform_level) {
                lv = *cm.raw_cage.policy.uniform_level;
            } else if (rep_world_gf.has_value()) {
                lv = resolve_pi_child_uniform_subdiv(cm, *rep_world_gf);
            }
        }
        mesh_levels[mi] = lv;
        if (lv > 0) {
            any_nz = true;
        }
    }
    std::string proto_key = proto_path;
    if (any_nz && load.options.subdiv_level < 0 && !load.options.flat_cage) {
        proto_key += "|s=";
        for (const int lv : mesh_levels) {
            proto_key.push_back(static_cast<char>('0' + std::clamp(lv, 0, 9)));
        }
    }
    auto &pp = prepared_protos[proto_key];
    if (pp.built) {
        return pp;
    }
    pp.built = true;
    if (scan.bounds.has_bounds) {
        pp.bound_center_local = scan.bounds.center_local;
        pp.bound_radius_local = scan.bounds.radius_local;
        pp.has_bounds = true;
    }

    struct CollectedChildMesh {
        contract::TriangleMeshDesc mesh;
        std::uint32_t vis_mask{contract::all_ray_visibility};
        bool caster{false};
        bool receiver{false};
    };
    std::vector<CollectedChildMesh> child_meshes;
    child_meshes.reserve(scan.meshes.size());
    const bool count_tris = !scan.triangles_counted;
    scan.triangles_counted = true;
    for (std::size_t mi = 0u; mi < scan.meshes.size(); ++mi) {
        const auto &cm = scan.meshes[mi];
        const int lv = mesh_levels[mi];
        contract::TriangleMeshDesc local_mesh;
        bool got_mesh = false;
        const std::uint64_t t1_hash = hash_pi_tier1(
            cm.raw_cage, cm.rel_mat.elements, lv, cm.disp_enabled);
        auto &t1_cands = pi_tier1_buckets[t1_hash];
        for (const std::size_t ti : t1_cands) {
            const auto &ent = pi_tier1_entries[ti];
            if (ent.uniform_lv == lv &&
                ent.disp_enabled == cm.disp_enabled &&
                ent.rel_mat == cm.rel_mat.elements &&
                load.raw_cage_equal(ent.cage, cm.raw_cage)) {
                local_mesh = ent.mesh;
                got_mesh = true;
                break;
            }
        }
        if (!got_mesh) {
            if (!load.convert_mesh_data(
                    cm.mesh_schema, &cm.rel_mat, scan.proto_world_core,
                    cm.mat_id, cm.disp, cm.bindings, local_mesh,
                    true, nullptr, {}, std::optional<int>(lv))) {
                continue;
            }
            const std::size_t ti = pi_tier1_entries.size();
            pi_tier1_entries.push_back(PiTier1Entry{
                .cage = cm.raw_cage,
                .rel_mat = cm.rel_mat.elements,
                .uniform_lv = lv,
                .disp_enabled = cm.disp_enabled,
                .mesh = local_mesh});
            t1_cands.push_back(ti);
        }
        if (count_tris) {
            load.out.stats.logical_triangles += local_mesh.triangles.size();
        }
        child_meshes.push_back(CollectedChildMesh{
            .mesh = std::move(local_mesh),
            .vis_mask = cm.vis_mask,
            .caster = cm.caster,
            .receiver = cm.receiver});
    }
    pp.curves = scan.curves;
    pp.nested_pis = scan.nested_pis;
    if (!child_meshes.empty() ||
        (load.options.pi_spatial_batch &&
         load.options.pi_nested_proto_bake_max_tris > 0ull &&
         !pp.nested_pis.empty())) {
        bool any_normals = false;
        bool any_uvs = false;
        bool any_ptex_face_id = false;
        bool any_ptex_uv = false;
        bool any_smooth = false;
        Vec3f fb_min{
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max(),
            std::numeric_limits<float>::max()};
        Vec3f fb_max{
            -std::numeric_limits<float>::max(),
            -std::numeric_limits<float>::max(),
            -std::numeric_limits<float>::max()};
        for (const auto &cm : child_meshes) {
            any_normals |= !cm.mesh.normals.values.empty();
            any_uvs |= !cm.mesh.uv.values.empty();
            any_ptex_face_id |= !cm.mesh.triangle_ptex_face_id.empty();
            any_ptex_uv |= !cm.mesh.ptex_uv.values.empty();
            any_smooth |= !cm.mesh.triangle_smooth.empty();
        }

        contract::TriangleMeshDesc merged;
        merged.name = proto_key;
        if (any_normals) {
            merged.normals.domain = MeshAttributeDomain::corner;
        }
        if (any_uvs) {
            merged.uv.domain = MeshAttributeDomain::corner;
            merged.default_uv_available = true;
        }
        if (any_ptex_uv) {
            merged.ptex_uv.domain = MeshAttributeDomain::corner;
        }
        std::map<contract::MaterialId, std::uint32_t> slot_lookup;
        std::uint32_t combined_vis = 0u;
        bool combined_caster = false;
        bool combined_recv = false;
        const auto map_child_slot = [&](MaterialId material) {
            auto [it, added] = slot_lookup.try_emplace(
                material, static_cast<std::uint32_t>(merged.material_slots.size()));
            if (added) { merged.material_slots.push_back(material); }
            return it->second;
        };
        std::vector<std::uint32_t> child_slots;
        for (const auto &cm : child_meshes) {
            combined_vis |= cm.vis_mask;
            combined_caster |= cm.caster;
            combined_recv |= cm.receiver;
            const std::uint32_t v_off =
                static_cast<std::uint32_t>(merged.positions.size());
            for (const auto &pos : cm.mesh.positions) {
                fb_min.x = std::min(fb_min.x, pos.x);
                fb_min.y = std::min(fb_min.y, pos.y);
                fb_min.z = std::min(fb_min.z, pos.z);
                fb_max.x = std::max(fb_max.x, pos.x);
                fb_max.y = std::max(fb_max.y, pos.y);
                fb_max.z = std::max(fb_max.z, pos.z);
                merged.positions.push_back(pos);
            }
            const std::size_t ntris = cm.mesh.triangles.size();
            append_corner_layers(merged, cm.mesh);
            load.profile.reserve_merge(merged.triangles, ntris);
            for (const auto &tri : cm.mesh.triangles) {
                merged.triangles.push_back(
                    {v_off + tri[0], v_off + tri[1], v_off + tri[2]});
            }
            load.profile.reserve_merge(merged.triangle_material_slots, ntris);
            if (cm.mesh.material_slots.size() == 1u) {
                auto &slots = merged.triangle_material_slots;
                slots.insert(slots.end(), ntris, map_child_slot(cm.mesh.material_slots.front()));
            } else {
                child_slots.clear();
                for (const auto material : cm.mesh.material_slots) {
                    child_slots.push_back(map_child_slot(material));
                }
                for (const auto slot : cm.mesh.triangle_material_slots) {
                    merged.triangle_material_slots.push_back(child_slots[slot]);
                }
            }
            if (any_smooth) {
                if (cm.mesh.triangle_smooth.size() == ntris) {
                    merged.triangle_smooth.insert(
                        merged.triangle_smooth.end(),
                        cm.mesh.triangle_smooth.begin(),
                        cm.mesh.triangle_smooth.end());
                } else {
                    merged.triangle_smooth.insert(
                        merged.triangle_smooth.end(), ntris, 0u);
                }
            }
            if (!cm.mesh.triangle_ptex_face_data.empty()) {
                merged.triangle_ptex_face_data.insert(
                    merged.triangle_ptex_face_data.end(),
                    cm.mesh.triangle_ptex_face_data.begin(),
                    cm.mesh.triangle_ptex_face_data.end());
            } else if (any_ptex_face_id) {
                merged.triangle_ptex_face_data.insert(
                    merged.triangle_ptex_face_data.end(), ntris, 0u);
            }
            if (any_ptex_face_id) {
                if (cm.mesh.triangle_ptex_face_id.size() == ntris) {
                    merged.triangle_ptex_face_id.insert(
                        merged.triangle_ptex_face_id.end(),
                        cm.mesh.triangle_ptex_face_id.begin(),
                        cm.mesh.triangle_ptex_face_id.end());
                } else {
                    merged.triangle_ptex_face_id.insert(
                        merged.triangle_ptex_face_id.end(), ntris, 0u);
                }
            }
            if (any_ptex_uv) {
                if (cm.mesh.ptex_uv.values.size() == ntris * 3u) {
                    merged.ptex_uv.values.insert(
                        merged.ptex_uv.values.end(),
                        cm.mesh.ptex_uv.values.begin(),
                        cm.mesh.ptex_uv.values.end());
                } else {
                    merged.ptex_uv.values.insert(
                        merged.ptex_uv.values.end(), ntris * 3u, Vec2f{0.0f, 0.0f});
                }
            }
            if (any_uvs) {
                if (cm.mesh.uv.values.size() == ntris * 3u) {
                    merged.uv.values.insert(
                        merged.uv.values.end(),
                        cm.mesh.uv.values.begin(),
                        cm.mesh.uv.values.end());
                } else {
                    merged.uv.values.insert(
                        merged.uv.values.end(), ntris * 3u, Vec2f{0.0f, 0.0f});
                }
            }
            if (any_normals) {
                if (cm.mesh.normals.values.size() == ntris * 3u) {
                    merged.normals.values.insert(
                        merged.normals.values.end(),
                        cm.mesh.normals.values.begin(),
                        cm.mesh.normals.values.end());
                } else {
                    for (const auto &tri : cm.mesh.triangles) {
                        const Vec3f &p0 = cm.mesh.positions[tri[0]];
                        const Vec3f &p1 = cm.mesh.positions[tri[1]];
                        const Vec3f &p2 = cm.mesh.positions[tri[2]];
                        const Vec3f fn = compute_flat_tri_normal(p0, p1, p2);
                        merged.normals.values.push_back(fn);
                        merged.normals.values.push_back(fn);
                        merged.normals.values.push_back(fn);
                    }
                }
            }
        }

        if (load.options.pi_spatial_batch &&
            load.options.pi_nested_proto_bake_max_tris > 0ull &&
            !pp.nested_pis.empty()) {
            std::vector<ProtoNestedPiRec> remaining_nested;
            for (const auto &np : pp.nested_pis) {
                const pxr::UsdGeomPointInstancer np_pi(np.prim);
                const pxr::UsdTimeCode np_tc = load.sample.instancer_time(np_pi);
                pxr::VtArray<int> np_indices;
                pxr::SdfPathVector np_proto_paths;
                if (!load.sample.attribute(np_pi.GetProtoIndicesAttr(), &np_indices) ||
                    np_indices.empty() ||
                    !np_pi.GetPrototypesRel().GetTargets(&np_proto_paths) ||
                    np_proto_paths.empty()) {
                    continue;
                }
                const std::vector<bool> np_mask = np_pi.ComputeMaskAtTime(np_tc);
                if (!np_mask.empty()) {
                    pxr::UsdGeomPointInstancer::ApplyMaskToArray(
                        np_mask, &np_indices);
                }
                if (np_indices.empty()) {
                    continue;
                }
                pxr::VtArray<pxr::GfMatrix4d> np_xforms;
                const bool np_xf_ok = np_pi.ComputeInstanceTransformsAtTime(
                    &np_xforms,
                    np_tc,
                    np_tc,
                    pxr::UsdGeomPointInstancer::IncludeProtoXform,
                    pxr::UsdGeomPointInstancer::ApplyMask);
                if (!np_xf_ok || np_xforms.size() != np_indices.size()) {
                    remaining_nested.push_back(np);
                    continue;
                }

                std::vector<PreparedProto *> sub_protos(np_proto_paths.size(), nullptr);
                std::vector<std::optional<pxr::GfMatrix4d>> sub_rep_w(np_proto_paths.size());
                if (rep_world_gf.has_value() &&
                    load.options.subdiv_level < 0 && !load.options.flat_cage) {
                    const pxr::GfMatrix4d np_base_gf = np.rel_gf * *rep_world_gf;
                    std::vector<ProtoBoundInfo> sb(np_proto_paths.size());
                    for (std::size_t sp = 0u; sp < np_proto_paths.size(); ++sp) {
                        sb[sp] = get_proto_bounds(load.stage->GetPrimAtPath(np_proto_paths[sp]));
                    }
                    std::vector<float> best_m(np_proto_paths.size(), -1.0f);
                    for (std::size_t ni = 0u; ni < np_indices.size(); ++ni) {
                        const int spidx = np_indices[ni];
                        if (spidx < 0 || static_cast<std::size_t>(spidx) >= np_proto_paths.size()) {
                            continue;
                        }
                        const std::size_t sp = static_cast<std::size_t>(spidx);
                        const pxr::GfMatrix4d w = np_xforms[ni] * np_base_gf;
                        const float m = placement_lod_metric(w, sb[sp]);
                        if (!sub_rep_w[sp] || m > best_m[sp]) {
                            best_m[sp] = m;
                            sub_rep_w[sp] = w;
                        }
                    }
                }
                for (std::size_t sp = 0u; sp < np_proto_paths.size(); ++sp) {
                    sub_protos[sp] = &prepare_proto(
                        load.stage->GetPrimAtPath(np_proto_paths[sp]),
                        sub_rep_w[sp]);
                }

                bool eligible = true;
                std::string ineligible_reason;
                struct NestedValidEntry {
                    std::size_t ni{};
                    std::uint32_t eff_vis{};
                    bool eff_caster{};
                    bool eff_recv{};
                    std::uint64_t tris{};
                };
                std::vector<NestedValidEntry> valid_entries;
                std::uint64_t total_valid_tris = 0ull;

                for (std::size_t ni = 0u; ni < np_indices.size(); ++ni) {
                    const int spidx = np_indices[ni];
                    if (spidx < 0 ||
                        static_cast<std::size_t>(spidx) >= sub_protos.size()) {
                        continue;
                    }
                    const PreparedProto *spp =
                        sub_protos[static_cast<std::size_t>(spidx)];
                    if (spp == nullptr ||
                        (!spp->has_mesh && spp->extra_meshes.empty() &&
                         spp->curves.empty() && spp->nested_pis.empty())) {
                        continue;
                    }
                    if (!spp->curves.empty() || !spp->nested_pis.empty() ||
                        !spp->extra_meshes.empty() || !spp->has_mesh ||
                        !spp->merged_mesh.has_value()) {
                        eligible = false;
                        if (!spp->curves.empty()) {
                            ineligible_reason = "contains_curves";
                        } else if (!spp->nested_pis.empty()) {
                            ineligible_reason = "contains_unbaked_nested_pi";
                        } else if (!spp->extra_meshes.empty()) {
                            ineligible_reason = "contains_extra_meshes";
                        } else {
                            ineligible_reason = "missing_mesh";
                        }
                        break;
                    }
                    const std::uint32_t eff_vis = np.vis_mask & spp->mesh_vis_mask;
                    const bool eff_caster = np.caster || spp->mesh_caster;
                    const bool eff_recv = np.receiver || spp->mesh_receiver;
                    const std::uint64_t sub_tris =
                        spp->merged_mesh->triangles.size();
                    total_valid_tris += sub_tris;
                    if (!load.options.pi_nested_fit_budget &&
                        total_valid_tris > load.options.pi_nested_proto_bake_max_tris) {
                        eligible = false;
                        ineligible_reason = "exceeds_nested_bake_max_tris";
                        break;
                    }
                    valid_entries.push_back(NestedValidEntry{
                        .ni = ni,
                        .eff_vis = eff_vis,
                        .eff_caster = eff_caster,
                        .eff_recv = eff_recv,
                        .tris = sub_tris});
                }

                std::uint64_t added_tris = 0ull;
                std::uint64_t baked_insts = 0ull;
                double scale_comp = 1.0;
                using NestedFlagKey = std::tuple<std::uint32_t, bool, bool>;
                std::map<NestedFlagKey, std::vector<std::size_t>> flag_groups;

                if (eligible && !valid_entries.empty()) {
                    if (total_valid_tris > load.options.pi_nested_proto_bake_max_tris &&
                        load.options.pi_nested_fit_budget) {
                        const double avg_tris = std::max(
                            1.0,
                            static_cast<double>(total_valid_tris) /
                                static_cast<double>(valid_entries.size()));
                        const std::size_t keep_count = std::clamp<std::size_t>(
                            static_cast<std::size_t>(
                                static_cast<double>(load.options.pi_nested_proto_bake_max_tris) /
                                avg_tris),
                            std::size_t{1u}, valid_entries.size());
                        scale_comp = std::clamp(
                            std::sqrt(static_cast<double>(valid_entries.size()) /
                                      static_cast<double>(keep_count)),
                            1.0, 2.4);
                        for (std::size_t k = 0u; k < keep_count; ++k) {
                            const std::size_t sel_idx =
                                (k * valid_entries.size()) / keep_count;
                            const auto &e = valid_entries[sel_idx];
                            added_tris += e.tris;
                            ++baked_insts;
                            flag_groups[NestedFlagKey{e.eff_vis, e.eff_caster, e.eff_recv}]
                                .push_back(e.ni);
                        }
                        load.out.stats.geometry_substitutions += valid_entries.size();
                        std::cout << "[PI] APPROX nested-PI budget-fit "
                                  << np.prim.GetPath().GetString()
                                  << " (kept=" << baked_insts << "/"
                                  << valid_entries.size()
                                  << ", tris=" << added_tris << "/"
                                  << total_valid_tris
                                  << ", scale_comp=" << scale_comp
                                  << ") into proto " << proto_key << '\n';
                    } else {
                        for (const auto &e : valid_entries) {
                            added_tris += e.tris;
                            ++baked_insts;
                            flag_groups[NestedFlagKey{e.eff_vis, e.eff_caster, e.eff_recv}]
                                .push_back(e.ni);
                        }
                    }
                }

                if (!eligible) {
                    std::cout << "[PI] Unbaked nested PI " << np.prim.GetPath().GetString()
                              << " (reason=" << ineligible_reason
                              << ", added_tris=" << total_valid_tris
                              << ") in proto " << proto_key << '\n';
                    remaining_nested.push_back(np);
                    continue;
                }
                if (baked_insts == 0u || added_tris == 0u) {
                    continue;
                }

                pxr::GfMatrix4d local_scale_xf(1.0);
                if (scale_comp > 1.0001) {
                    local_scale_xf.SetScale(
                        pxr::GfVec3d(scale_comp, scale_comp, scale_comp));
                }
                bool merged_directly = false;
                if (flag_groups.size() == 1u) {
                    const auto &[g_vis, g_caster, g_recv] =
                        flag_groups.begin()->first;
                    const bool compat_flags =
                        merged.triangles.empty() ||
                        (g_vis == combined_vis &&
                         g_caster == combined_caster &&
                         g_recv == combined_recv);
                    if (compat_flags &&
                        (merged.triangles.size() + added_tris) <=
                            load.options.pi_nested_proto_bake_max_tris &&
                        (merged.triangles.size() + added_tris) <=
                            load.kMaxSingleMeshTris) {
                        if (merged.triangles.empty()) {
                            combined_vis = g_vis;
                            combined_caster = g_caster;
                            combined_recv = g_recv;
                        }
                        for (const std::size_t ni : flag_groups.begin()->second) {
                            const int spidx = np_indices[ni];
                            const PreparedProto *spp =
                                sub_protos[static_cast<std::size_t>(spidx)];
                            const pxr::GfMatrix4d nested_rel_gf =
                                (scale_comp > 1.0001)
                                    ? (local_scale_xf * np_xforms[ni] * np.rel_gf)
                                    : (np_xforms[ni] * np.rel_gf);
                            const Mat4f xf = mat4d_to_core_mat4f(nested_rel_gf);
                            append_transformed_mesh(
                                *spp->merged_mesh, xf, merged, slot_lookup,
                                &fb_min, &fb_max);
                        }
                        merged_directly = true;
                        std::cout << "[PI] Baked nested PI "
                                  << np.prim.GetPath().GetString()
                                  << " (instances=" << baked_insts
                                  << ", tris=" << added_tris
                                  << ", target=merged) into proto "
                                  << proto_key << '\n';
                    }
                }

                if (!merged_directly) {
                    constexpr std::uint64_t kExtraChunkMaxTris = 1'000'000ull;
                    std::size_t total_chunks_emitted = 0u;
                    for (const auto &[fkey, indices] : flag_groups) {
                        const auto [g_vis, g_caster, g_recv] = fkey;
                        contract::TriangleMeshDesc chunk;
                        std::map<contract::MaterialId, std::uint32_t> chunk_slots;
                        auto flush_chunk = [&]() {
                            if (chunk.triangles.empty()) {
                                return;
                            }
                            chunk.name = proto_key + "#nested_" +
                                         std::to_string(pp.extra_meshes.size());
                            if (!chunk.uv.values.empty()) {
                                chunk.uv.domain = MeshAttributeDomain::corner;
                                chunk.default_uv_available = true;
                                chunk.uv_layers["st"] = chunk.uv;
                            }
                            pp.extra_meshes.push_back(ProtoExtraMesh{
                                .mesh = std::move(chunk),
                                .gid = std::nullopt,
                                .vis_mask = g_vis,
                                .caster = g_caster,
                                .receiver = g_recv});
                            chunk = contract::TriangleMeshDesc{};
                            chunk_slots.clear();
                            ++total_chunks_emitted;
                        };
                        for (const std::size_t ni : indices) {
                            const int spidx = np_indices[ni];
                            const PreparedProto *spp =
                                sub_protos[static_cast<std::size_t>(spidx)];
                            const std::uint64_t mtris =
                                spp->merged_mesh->triangles.size();
                            if (!chunk.triangles.empty() &&
                                (chunk.triangles.size() + mtris) >
                                    kExtraChunkMaxTris) {
                                flush_chunk();
                            }
                            const pxr::GfMatrix4d nested_rel_gf =
                                (scale_comp > 1.0001)
                                    ? (local_scale_xf * np_xforms[ni] * np.rel_gf)
                                    : (np_xforms[ni] * np.rel_gf);
                            const Mat4f xf = mat4d_to_core_mat4f(nested_rel_gf);
                            append_transformed_mesh(
                                *spp->merged_mesh, xf, chunk, chunk_slots,
                                &fb_min, &fb_max);
                        }
                        flush_chunk();
                    }
                    std::cout << "[PI] Baked nested PI "
                              << np.prim.GetPath().GetString()
                              << " (instances=" << baked_insts
                              << ", tris=" << added_tris
                              << ", target=extra_chunks="
                              << total_chunks_emitted
                              << ") into proto " << proto_key << '\n';
                }
            }
            pp.nested_pis = std::move(remaining_nested);
        }

        if (!merged.uv.values.empty()) {
            merged.uv.domain = MeshAttributeDomain::corner;
            merged.default_uv_available = true;
            merged.uv_layers["st"] = merged.uv;
        }
        pp.mesh_vis_mask =
            !merged.triangles.empty() ? combined_vis : contract::all_ray_visibility;
        pp.mesh_caster = combined_caster;
        pp.mesh_receiver = combined_recv;
        if (!merged.triangles.empty()) {
            bool all_mats_eligible = !merged.material_slots.empty();
            for (const auto mid : merged.material_slots) {
                const auto mit = load.material_partition_eligible.find(mid.value);
                if (mit == load.material_partition_eligible.end() || !mit->second) {
                    all_mats_eligible = false;
                    break;
                }
            }
            pp.has_mesh = true;
            pp.has_local_aabb = (fb_min.x <= fb_max.x);
            if (pp.has_local_aabb) {
                pp.local_bmin = fb_min;
                pp.local_bmax = fb_max;
            }
            pp.partition_eligible =
                pp.extra_meshes.empty() && pp.curves.empty() &&
                !pp.mesh_caster &&
                pp.has_local_aabb && all_mats_eligible;
            pp.merged_mesh = std::move(merged);
        }
        if (fb_min.x <= fb_max.x) {
            if (pp.has_bounds) {
                const Vec3f prev_min{
                    pp.bound_center_local.x - pp.bound_radius_local,
                    pp.bound_center_local.y - pp.bound_radius_local,
                    pp.bound_center_local.z - pp.bound_radius_local};
                const Vec3f prev_max{
                    pp.bound_center_local.x + pp.bound_radius_local,
                    pp.bound_center_local.y + pp.bound_radius_local,
                    pp.bound_center_local.z + pp.bound_radius_local};
                fb_min.x = std::min(fb_min.x, prev_min.x);
                fb_min.y = std::min(fb_min.y, prev_min.y);
                fb_min.z = std::min(fb_min.z, prev_min.z);
                fb_max.x = std::max(fb_max.x, prev_max.x);
                fb_max.y = std::max(fb_max.y, prev_max.y);
                fb_max.z = std::max(fb_max.z, prev_max.z);
            }
            pp.bound_center_local = Vec3f{
                0.5f * (fb_min.x + fb_max.x),
                0.5f * (fb_min.y + fb_max.y),
                0.5f * (fb_min.z + fb_max.z)};
            const Vec3f he{
                0.5f * (fb_max.x - fb_min.x),
                0.5f * (fb_max.y - fb_min.y),
                0.5f * (fb_max.z - fb_min.z)};
            pp.bound_radius_local = std::sqrt(
                he.x * he.x + he.y * he.y + he.z * he.z);
            pp.has_bounds = true;
        }
    }
    return pp;
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
