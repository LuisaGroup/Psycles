#include "openusd_stage_import.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

auto UsdSceneSession::StageImport::split_oversized_mesh(contract::TriangleMeshDesc &&src,
        std::vector<contract::TriangleMeshDesc> &out_parts) -> void {
    const std::size_t total_tris = src.triangles.size();
    if (total_tris == 0u) {
        return;
    }
    if (total_tris <= kMaxSingleMeshTris) {
        out_parts.push_back(std::move(src));
        return;
    }
    const std::size_t n_pts = src.positions.size();
    const bool has_mat_slots =
        src.triangle_material_slots.size() == total_tris;
    const bool has_smooth =
        src.triangle_smooth.size() == total_tris;
    const bool has_ptex_data =
        src.triangle_ptex_face_data.size() == total_tris;
    const bool has_ptex_id =
        src.triangle_ptex_face_id.size() == total_tris;
    const bool normals_corner =
        src.normals.values.size() == total_tris * 3u;
    const bool normals_point =
        !normals_corner && src.normals.values.size() == n_pts;
    const bool uvs_corner =
        src.uv.values.size() == total_tris * 3u;
    const bool uvs_point =
        !uvs_corner && src.uv.values.size() == n_pts;
    const bool ptex_uv_corner =
        src.ptex_uv.values.size() == total_tris * 3u;
    const bool ptex_uv_point =
        !ptex_uv_corner && src.ptex_uv.values.size() == n_pts;
    const bool copy_st_layer = src.uv_layers.contains("st");

    constexpr std::uint32_t kInvalidVertex = ~std::uint32_t{0u};
    std::vector<std::uint32_t> vmap(n_pts, kInvalidVertex);
    std::vector<std::uint32_t> rev_verts;
    std::size_t part_idx = 0u;
    for (std::size_t t0 = 0u; t0 < total_tris;
         t0 += kMaxSingleMeshTris, ++part_idx) {
        const std::size_t t1 =
            std::min(t0 + kMaxSingleMeshTris, total_tris);
        const std::size_t c_tris = t1 - t0;

        contract::TriangleMeshDesc chunk;
        chunk.name = src.name + "_part" + std::to_string(part_idx);
        chunk.material_slots = src.material_slots;
        chunk.default_uv_available = src.default_uv_available;
        chunk.normals.domain = src.normals.domain;
        chunk.uv.domain = src.uv.domain;
        chunk.ptex_uv.domain = src.ptex_uv.domain;
        for (const auto &[name, attr] : src.uv_layers) {
            if (name == "st") continue;
            auto &dst = chunk.uv_layers[name];
            dst.domain = MeshAttributeDomain::corner;
            dst.values.assign(attr.values.begin() + static_cast<std::ptrdiff_t>(t0 * 3u),
                              attr.values.begin() + static_cast<std::ptrdiff_t>(t1 * 3u));
        }
        if (const auto it = src.color_attributes.find(display_layer); it != src.color_attributes.end()) {
            auto &dst = chunk.color_attributes[display_layer];
            dst.domain = MeshAttributeDomain::corner;
            dst.values.assign(it->second.values.begin() + static_cast<std::ptrdiff_t>(t0 * 3u),
                              it->second.values.begin() + static_cast<std::ptrdiff_t>(t1 * 3u));
        }
        chunk.triangles.reserve(c_tris);
        chunk.positions.reserve(std::min(n_pts, c_tris * 2u));
        rev_verts.clear();

        for (std::size_t t = t0; t < t1; ++t) {
            const auto &tri = src.triangles[t];
            std::array<std::uint32_t, 3u> remapped{};
            for (std::size_t c = 0u; c < 3u; ++c) {
                const std::uint32_t ov = tri[c];
                std::uint32_t nv = vmap[ov];
                if (nv == kInvalidVertex) {
                    nv = static_cast<std::uint32_t>(chunk.positions.size());
                    vmap[ov] = nv;
                    chunk.positions.push_back(src.positions[ov]);
                    rev_verts.push_back(ov);
                }
                remapped[c] = nv;
            }
            chunk.triangles.push_back(remapped);
        }
        if (has_mat_slots) {
            chunk.triangle_material_slots.assign(
                src.triangle_material_slots.begin() +
                    static_cast<std::ptrdiff_t>(t0),
                src.triangle_material_slots.begin() +
                    static_cast<std::ptrdiff_t>(t1));
        }
        if (has_smooth) {
            chunk.triangle_smooth.assign(
                src.triangle_smooth.begin() +
                    static_cast<std::ptrdiff_t>(t0),
                src.triangle_smooth.begin() +
                    static_cast<std::ptrdiff_t>(t1));
        }
        if (has_ptex_data) {
            chunk.triangle_ptex_face_data.assign(
                src.triangle_ptex_face_data.begin() +
                    static_cast<std::ptrdiff_t>(t0),
                src.triangle_ptex_face_data.begin() +
                    static_cast<std::ptrdiff_t>(t1));
        }
        if (has_ptex_id) {
            chunk.triangle_ptex_face_id.assign(
                src.triangle_ptex_face_id.begin() +
                    static_cast<std::ptrdiff_t>(t0),
                src.triangle_ptex_face_id.begin() +
                    static_cast<std::ptrdiff_t>(t1));
        }
        if (normals_corner) {
            chunk.normals.values.assign(
                src.normals.values.begin() +
                    static_cast<std::ptrdiff_t>(t0 * 3u),
                src.normals.values.begin() +
                    static_cast<std::ptrdiff_t>(t1 * 3u));
        } else if (normals_point) {
            chunk.normals.values.reserve(rev_verts.size());
            for (const auto ov : rev_verts) {
                chunk.normals.values.push_back(src.normals.values[ov]);
            }
        }
        if (uvs_corner) {
            chunk.uv.values.assign(
                src.uv.values.begin() +
                    static_cast<std::ptrdiff_t>(t0 * 3u),
                src.uv.values.begin() +
                    static_cast<std::ptrdiff_t>(t1 * 3u));
        } else if (uvs_point) {
            chunk.uv.values.reserve(rev_verts.size());
            for (const auto ov : rev_verts) {
                chunk.uv.values.push_back(src.uv.values[ov]);
            }
        }
        if (ptex_uv_corner) {
            chunk.ptex_uv.values.assign(
                src.ptex_uv.values.begin() +
                    static_cast<std::ptrdiff_t>(t0 * 3u),
                src.ptex_uv.values.begin() +
                    static_cast<std::ptrdiff_t>(t1 * 3u));
        } else if (ptex_uv_point) {
            chunk.ptex_uv.values.reserve(rev_verts.size());
            for (const auto ov : rev_verts) {
                chunk.ptex_uv.values.push_back(src.ptex_uv.values[ov]);
            }
        }
        if (copy_st_layer && !chunk.uv.values.empty()) {
            chunk.uv_layers["st"] = chunk.uv;
        }
        for (const auto ov : rev_verts) {
            vmap[ov] = kInvalidVertex;
        }
        out_parts.push_back(std::move(chunk));
    }
    src = {};
}

auto UsdSceneSession::StageImport::append_single_mesh(contract::TriangleMeshDesc &&local_mesh,
        contract::MaterialId fallback_mat,
        const std::string &prim_path,
        std::uint32_t vis_mask,
        bool is_caustics_caster,
        bool is_caustics_receiver) -> void {
    const std::uint64_t ntris = local_mesh.triangles.size();
    if (ntris == 0u) {
        return;
    }
    Vec3f centroid{0.0f, 0.0f, 0.0f};
    if (!local_mesh.positions.empty()) {
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (const auto &v : local_mesh.positions) {
            sx += v.x;
            sy += v.y;
            sz += v.z;
        }
        const double inv_n =
            1.0 / static_cast<double>(local_mesh.positions.size());
        centroid = {static_cast<float>(sx * inv_n),
                    static_cast<float>(sy * inv_n),
                    static_cast<float>(sz * inv_n)};
    }
    constexpr float kCellMeters = 32.0f;
    const MergeBucketKey key{
        .light_group = light_links.group(prim_path),
        .cx = static_cast<std::int32_t>(std::floor(centroid.x / kCellMeters)),
        .cy = static_cast<std::int32_t>(std::floor(centroid.y / kCellMeters)),
        .cz = static_cast<std::int32_t>(std::floor(centroid.z / kCellMeters)),
        .visibility_mask = vis_mask,
        .is_caustics_caster = is_caustics_caster,
        .is_caustics_receiver = is_caustics_receiver,
        .has_normals = !local_mesh.normals.values.empty(),
        .has_uvs = !local_mesh.uv.values.empty(),
        .has_ptex_face_id = !local_mesh.triangle_ptex_face_id.empty(),
        .has_ptex_uv = !local_mesh.ptex_uv.values.empty()};

    auto &vec = merge_buckets[key];
    const std::size_t max_tris =
        std::max<std::size_t>(options.static_merge_max_tris, 1u);
    if (vec.empty() ||
        (vec.back().mesh.triangles.size() + ntris > max_tris &&
         vec.back().mesh.triangles.size() > 0u)) {
        vec.emplace_back();
        vec.back().name =
            "StaticCell_" + std::to_string(key.cx) + "_" +
            std::to_string(key.cy) + "_" + std::to_string(key.cz) +
            "_" + std::to_string(vec.size() - 1u);
        vec.back().first_prim_path = prim_path;
        vec.back().mesh.name = vec.back().name;
        vec.back().visibility_mask = vis_mask;
        vec.back().is_caustics_caster = is_caustics_caster;
        vec.back().is_caustics_receiver = is_caustics_receiver;
        vec.back().has_normals = key.has_normals;
        vec.back().has_uvs = key.has_uvs;
        vec.back().has_ptex_face_id = key.has_ptex_face_id;
        vec.back().has_ptex_uv = key.has_ptex_uv;
        if (key.has_normals) {
            vec.back().mesh.normals.domain = MeshAttributeDomain::corner;
        }
        if (key.has_uvs) {
            vec.back().mesh.uv.domain = MeshAttributeDomain::corner;
            vec.back().mesh.default_uv_available = true;
        }
        if (key.has_ptex_uv) {
            vec.back().mesh.ptex_uv.domain = MeshAttributeDomain::corner;
        }
    }

    auto &b = vec.back();
    ++b.prim_count;
    const std::uint32_t v_off =
        static_cast<std::uint32_t>(b.mesh.positions.size());
    b.mesh.positions.insert(
        b.mesh.positions.end(),
        local_mesh.positions.begin(),
        local_mesh.positions.end());

    std::vector<std::uint32_t> slot_remap;
    if (local_mesh.material_slots.empty()) {
        std::uint32_t mapped_slot = 0u;
        if (const auto sit = b.slot_lookup.find(fallback_mat);
            sit != b.slot_lookup.end()) {
            mapped_slot = sit->second;
        } else {
            mapped_slot = static_cast<std::uint32_t>(b.mesh.material_slots.size());
            b.mesh.material_slots.push_back(fallback_mat);
            b.slot_lookup.emplace(fallback_mat, mapped_slot);
        }
        slot_remap.push_back(mapped_slot);
    } else {
        slot_remap.reserve(local_mesh.material_slots.size());
        for (const contract::MaterialId src_mat : local_mesh.material_slots) {
            std::uint32_t mapped_slot = 0u;
            if (const auto sit = b.slot_lookup.find(src_mat);
                sit != b.slot_lookup.end()) {
                mapped_slot = sit->second;
            } else {
                mapped_slot = static_cast<std::uint32_t>(b.mesh.material_slots.size());
                b.mesh.material_slots.push_back(src_mat);
                b.slot_lookup.emplace(src_mat, mapped_slot);
            }
            slot_remap.push_back(mapped_slot);
        }
    }

    append_corner_layers(b.mesh, local_mesh);
    profile.reserve_merge(b.mesh.triangles, ntris);
    for (const auto &tri : local_mesh.triangles) {
        b.mesh.triangles.push_back({v_off + tri[0], v_off + tri[1], v_off + tri[2]});
    }
    profile.reserve_merge(b.mesh.triangle_material_slots, ntris);
    for (std::uint64_t ti = 0u; ti < ntris; ++ti) {
        const std::uint32_t src_slot =
            ti < local_mesh.triangle_material_slots.size()
                ? local_mesh.triangle_material_slots[ti]
                : 0u;
        const std::uint32_t dst_slot =
            src_slot < slot_remap.size() ? slot_remap[src_slot] : slot_remap[0];
        b.mesh.triangle_material_slots.push_back(dst_slot);
    }
    b.mesh.triangle_smooth.insert(
        b.mesh.triangle_smooth.end(),
        local_mesh.triangle_smooth.begin(),
        local_mesh.triangle_smooth.end());
    b.mesh.triangle_ptex_face_data.insert(
        b.mesh.triangle_ptex_face_data.end(),
        local_mesh.triangle_ptex_face_data.begin(),
        local_mesh.triangle_ptex_face_data.end());
    if (key.has_ptex_face_id) {
        b.mesh.triangle_ptex_face_id.insert(
            b.mesh.triangle_ptex_face_id.end(),
            local_mesh.triangle_ptex_face_id.begin(),
            local_mesh.triangle_ptex_face_id.end());
    }
    if (key.has_ptex_uv) {
        b.mesh.ptex_uv.values.insert(
            b.mesh.ptex_uv.values.end(),
            local_mesh.ptex_uv.values.begin(),
            local_mesh.ptex_uv.values.end());
    }
    if (key.has_normals) {
        b.mesh.normals.values.insert(
            b.mesh.normals.values.end(),
            local_mesh.normals.values.begin(),
            local_mesh.normals.values.end());
    }
    if (key.has_uvs) {
        b.mesh.uv.values.insert(
            b.mesh.uv.values.end(),
            local_mesh.uv.values.begin(),
            local_mesh.uv.values.end());
    }
}

auto UsdSceneSession::StageImport::append_to_merge_buckets(contract::TriangleMeshDesc &&local_mesh,
        contract::MaterialId fallback_mat,
        const std::string &prim_path,
        std::uint32_t vis_mask,
        bool is_caustics_caster,
        bool is_caustics_receiver) -> void {
    if (local_mesh.triangles.empty()) {
        return;
    }
    std::vector<contract::TriangleMeshDesc> parts;
    split_oversized_mesh(std::move(local_mesh), parts);
    for (auto &part : parts) {
        append_single_mesh(
            std::move(part), fallback_mat, prim_path,
            vis_mask, is_caustics_caster, is_caustics_receiver);
    }
}

auto UsdSceneSession::StageImport::append_prototype(ProtoGroup &pg, const pxr::UsdPrim &prim,
        const pxr::UsdPrim &proto, const std::string &sub_key,
        const contract::TriangleMeshDesc &local_mesh) -> void {
    const std::uint64_t ntris = local_mesh.triangles.size();
    ++out.stats.logical_meshes;
    out.stats.logical_triangles += ntris;
    reconcile_non_pi_meshes_hash.add("mesh", prim.GetPath().GetString());

    const bool has_normals = !local_mesh.normals.values.empty();
    const bool has_uvs = !local_mesh.uv.values.empty();
    const bool has_ptex_face_id = !local_mesh.triangle_ptex_face_id.empty();
    const bool has_ptex_uv = !local_mesh.ptex_uv.values.empty();
    const std::size_t max_tris = std::max<std::size_t>(
        options.static_merge_max_tris, 1u);

    std::size_t bucket_idx = pg.buckets.size();
    for (std::size_t bi = 0u; bi < pg.buckets.size(); ++bi) {
        const auto &cand = pg.buckets[bi];
        if (cand.has_normals == has_normals &&
            cand.has_uvs == has_uvs &&
            cand.has_ptex_face_id == has_ptex_face_id &&
            cand.has_ptex_uv == has_ptex_uv &&
            (cand.mesh.triangles.empty() ||
             cand.mesh.triangles.size() + ntris <= max_tris)) {
            bucket_idx = bi;
            break;
        }
    }
    if (bucket_idx == pg.buckets.size()) {
        pg.buckets.emplace_back();
        auto &nb = pg.buckets.back();
        nb.has_normals = has_normals;
        nb.has_uvs = has_uvs;
        nb.has_ptex_face_id = has_ptex_face_id;
        nb.has_ptex_uv = has_ptex_uv;
        nb.mesh.name = proto.GetName().GetString() +
                       "_b" + std::to_string(bucket_idx);
        if (has_normals) {
            nb.mesh.normals.domain = MeshAttributeDomain::corner;
        }
        if (has_uvs) {
            nb.mesh.uv.domain = MeshAttributeDomain::corner;
            nb.mesh.default_uv_available = true;
        }
        if (has_ptex_uv) {
            nb.mesh.ptex_uv.domain = MeshAttributeDomain::corner;
        }
    }

    auto &b = pg.buckets[bucket_idx];
    const std::uint32_t slot_idx =
        static_cast<std::uint32_t>(b.default_material_slots.size());
    b.default_material_slots.insert(b.default_material_slots.end(),
                                    local_mesh.material_slots.begin(),
                                    local_mesh.material_slots.end());

    const std::uint32_t v_off =
        static_cast<std::uint32_t>(b.mesh.positions.size());
    b.mesh.positions.insert(
        b.mesh.positions.end(),
        local_mesh.positions.begin(),
        local_mesh.positions.end());
    append_corner_layers(b.mesh, local_mesh);
    profile.reserve_merge(b.mesh.triangles, ntris);
    for (const auto &tri : local_mesh.triangles) {
        b.mesh.triangles.push_back(
            {v_off + tri[0], v_off + tri[1], v_off + tri[2]});
    }
    profile.reserve_merge(b.mesh.triangle_material_slots, ntris);
    if (local_mesh.material_slots.size() == 1u) {
        auto &slots = b.mesh.triangle_material_slots;
        slots.insert(slots.end(), ntris, slot_idx);
    } else {
        for (const auto slot : local_mesh.triangle_material_slots) {
            b.mesh.triangle_material_slots.push_back(slot_idx + slot);
        }
    }
    b.mesh.triangle_smooth.insert(
        b.mesh.triangle_smooth.end(),
        local_mesh.triangle_smooth.begin(),
        local_mesh.triangle_smooth.end());
    b.mesh.triangle_ptex_face_data.insert(
        b.mesh.triangle_ptex_face_data.end(),
        local_mesh.triangle_ptex_face_data.begin(),
        local_mesh.triangle_ptex_face_data.end());
    if (has_ptex_face_id) {
        b.mesh.triangle_ptex_face_id.insert(
            b.mesh.triangle_ptex_face_id.end(),
            local_mesh.triangle_ptex_face_id.begin(),
            local_mesh.triangle_ptex_face_id.end());
    }
    if (has_ptex_uv) {
        b.mesh.ptex_uv.values.insert(
            b.mesh.ptex_uv.values.end(),
            local_mesh.ptex_uv.values.begin(),
            local_mesh.ptex_uv.values.end());
    }
    if (has_normals) {
        b.mesh.normals.values.insert(
            b.mesh.normals.values.end(),
            local_mesh.normals.values.begin(),
            local_mesh.normals.values.end());
    }
    if (has_uvs) {
        b.mesh.uv.values.insert(
            b.mesh.uv.values.end(),
            local_mesh.uv.values.begin(),
            local_mesh.uv.values.end());
    }
    pg.sub_mesh_slots.emplace(
        sub_key,
        ProtoSubSlot{
            .bucket_idx = bucket_idx,
            .slot_idx = slot_idx,
            .slot_count = static_cast<std::uint32_t>(local_mesh.material_slots.size()),
            .tri_count = ntris});
}

auto UsdSceneSession::StageImport::append_static(const pxr::UsdPrim &prim, contract::MaterialId material,
        std::uint32_t visibility, bool caster, bool receiver,
        contract::TriangleMeshDesc &&mesh) -> void {
    ++out.stats.logical_meshes;
    out.stats.logical_triangles += mesh.triangles.size();
    const auto path = prim.GetPath().GetString();
    reconcile_non_pi_meshes_hash.add("mesh", path);
    append_to_merge_buckets(std::move(mesh), material, path, visibility, caster, receiver);
}

auto UsdSceneSession::StageImport::merge_mesh_report(const MeshReport &report) -> void {
    profile.mesh.calls += report.timing.calls;
    profile.mesh.elapsed += report.timing.elapsed;
    const auto &stats = report.subdivision;
    subdivision_stats.meshes += stats.meshes;
    subdivision_stats.faces += stats.faces;
    subdivision_stats.triangles += stats.triangles;
    subdivision_stats.varying_rate_faces += stats.varying_rate_faces;
    subdivision_stats.outside_faces += stats.outside_faces;
    subdivision_stats.max_edge_rate = std::max(subdivision_stats.max_edge_rate, stats.max_edge_rate);
    subdivision_protected += report.protected_meshes;
    subdivision_rejected += report.rejected;
    bad_subset |= report.bad_subset;
    for (const auto &line : report.diagnostics) { out.diagnostics.push_back(line); }
}

auto UsdSceneSession::StageImport::flush_meshes() -> void {
    if (pending_meshes.empty()) { return; }
    const auto start = UsdLoadProfile::Clock::now();
    const auto convert = [&](PendingMesh &p) {
        p.valid = convert_mesh_data(pxr::UsdGeomMesh{p.prim}, &p.bake, p.world,
                                    p.material, {}, p.bindings, p.mesh, false, &p.report);
    };
    bool retry = false;
    try {
        psycles::parallel_for(pending_meshes.size(), [&](std::size_t i) { convert(pending_meshes[i]); });
    } catch (const std::bad_alloc &) {
        // No result has been published. Release all batch outputs and retry
        // one at a time so transient parallel memory pressure is recoverable.
        for (auto &p : pending_meshes) {
            p.mesh = {};
            p.report = {};
        }
        retry = true;
    }
    for (auto &p : pending_meshes) {
        if (retry) { convert(p); }
        merge_mesh_report(p.report);
        if (p.valid) {
            if (p.group) {
                append_prototype(*p.group, p.prim, p.proto, p.key, p.mesh);
            } else {
                append_static(p.prim, p.material, p.visibility, p.caster, p.receiver, std::move(p.mesh));
            }
        }
        p.mesh = {};
    }
    ++profile.mesh_batches;
    profile.batched_meshes += pending_meshes.size();
    profile.mesh_batch_time += UsdLoadProfile::Clock::now() - start;
    pending_meshes.clear();
    pending_corners = 0u;
}

bool UsdSceneSession::StageImport::flush_prototypes() {
    constexpr std::size_t pre_subdiv_chunk_size = 64u;
    for (std::size_t base = 0u; base < pre_subdiv_groups.size(); base += pre_subdiv_chunk_size) {
        const std::size_t chunk = std::min(pre_subdiv_chunk_size, pre_subdiv_groups.size() - base);
        const bool can_parallel_chunk = parallel_meshes && !options.enable_ptex_textures &&
            std::all_of(pre_subdiv_groups.begin() + static_cast<std::ptrdiff_t>(base),
                        pre_subdiv_groups.begin() + static_cast<std::ptrdiff_t>(base + chunk),
                        [&](const PreSubdivGroup &g) {
                            return independent_domain(g.mat_id, g.bindings, g.disp_spec);
                        });
        auto emit_group = [&](PreSubdivGroup &group, contract::TriangleMeshDesc &&mesh) {
            const std::uint64_t mesh_tris = mesh.triangles.size();
            const std::uint64_t n_occ = group.occurrences.size();
            out.stats.logical_meshes += n_occ;
            out.stats.logical_triangles += mesh_tris * n_occ;
            contract::GeometryId gid = group.gid;
            if (const auto shared = static_meshes.find_or_record(delta, mesh)) {
                gid = *shared;
            } else {
                out.stats.emitted_triangles += mesh_tris;
                delta.emplace<contract::UpsertGeometry>(gid, std::move(mesh));
                ++out.stats.emitted_geometries;
            }
            session._geometry_ids.try_emplace(group.occurrences.front().prim_path, gid);
            for (std::size_t oi = 0u; oi < group.occurrences.size(); ++oi) {
                const auto &occ = group.occurrences[oi];
                reconcile_non_pi_meshes_hash.add("mesh", occ.prim_path);
                contract::InstanceDesc inst;
                inst.name = occ.name;
                inst.geometry = gid;
                inst.transform = group.placements[oi];
                inst.visibility_mask = occ.visibility_mask;
                inst.light_links = occ.light_links;
                inst.is_caustics_caster = occ.is_caustics_caster;
                inst.is_caustics_receiver = occ.is_caustics_receiver;
                delta.emplace<contract::UpsertInstance>(occ.iid, std::move(inst));
                session._instance_ids.emplace(occ.prim_path, occ.iid);
                ++out.stats.emitted_instances;
            }
        };
        std::vector<std::uint8_t> singleton_merge(chunk, 0u);
        if (options.merge_static_meshes) {
            for (std::size_t k = 0u; k < chunk; ++k) {
                const auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.size() == 1u &&
                    !(options.retain_stage_for_animation &&
                      world_transform_might_be_time_varying(group.occurrences.front().prim))) {
                    singleton_merge[k] = 1u;
                }
            }
        }
        if (can_parallel_chunk) {
            std::vector<contract::TriangleMeshDesc> meshes(chunk);
            std::vector<MeshReport> reports(chunk);
            std::vector<std::uint8_t> valid(chunk, 0u);
            const auto convert_group = [&](std::size_t k, MeshReport *rep) {
                auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.empty()) {
                    return;
                }
                meshes[k].name = group.occurrences.front().name;
                const bool bake_single = (singleton_merge[k] != 0u);
                const Mat4f *bake_ptr = bake_single ? &group.placements.front() : nullptr;
                const std::span<const Mat4f> placements =
                    bake_single ? std::span<const Mat4f>{}
                                : std::span<const Mat4f>{group.placements};
                valid[k] = convert_mesh_data(
                    group.first_mesh, bake_ptr, group.largest_world_core,
                    group.mat_id, group.disp_spec, group.bindings, meshes[k],
                    false, rep, placements) ? 1u : 0u;
            };
            bool retry = false;
            try {
                psycles::parallel_for(chunk, [&](std::size_t k) {
                    convert_group(k, &reports[k]);
                });
            } catch (const std::bad_alloc &) {
                for (std::size_t k = 0u; k < chunk; ++k) {
                    meshes[k] = {};
                    reports[k] = {};
                    valid[k] = 0u;
                }
                retry = true;
            }
            for (std::size_t k = 0u; k < chunk; ++k) {
                auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.empty()) {
                    continue;
                }
                if (retry) {
                    convert_group(k, &reports[k]);
                }
                merge_mesh_report(reports[k]);
                if (valid[k] != 0u) {
                    if (singleton_merge[k] != 0u) {
                        const auto &occ = group.occurrences.front();
                        append_static(
                            occ.prim, group.mat_id, occ.visibility_mask,
                            occ.is_caustics_caster, occ.is_caustics_receiver,
                            std::move(meshes[k]));
                    } else {
                        emit_group(group, std::move(meshes[k]));
                    }
                }
                meshes[k] = {};
            }
        } else {
            for (std::size_t k = 0u; k < chunk; ++k) {
                auto &group = pre_subdiv_groups[base + k];
                if (group.occurrences.empty()) {
                    continue;
                }
                contract::TriangleMeshDesc mesh;
                mesh.name = group.occurrences.front().name;
                const bool bake_single = (singleton_merge[k] != 0u);
                const Mat4f *bake_ptr = bake_single ? &group.placements.front() : nullptr;
                const std::span<const Mat4f> placements =
                    bake_single ? std::span<const Mat4f>{}
                                : std::span<const Mat4f>{group.placements};
                if (!convert_mesh_data(
                        group.first_mesh, bake_ptr, group.largest_world_core,
                        group.mat_id, group.disp_spec, group.bindings, mesh,
                        false, nullptr, placements)) {
                    continue;
                }
                if (bake_single) {
                    const auto &occ = group.occurrences.front();
                    append_static(
                        occ.prim, group.mat_id, occ.visibility_mask,
                        occ.is_caustics_caster, occ.is_caustics_receiver,
                        std::move(mesh));
                } else {
                    emit_group(group, std::move(mesh));
                }
            }
        }
    }
    pre_subdiv_groups.clear();
    pre_subdiv_buckets.clear();
    profile.finish("traversal");
    for (const auto &[key, matches] : photon_only_matches) {
        if (matches != 1u) {
            out.diagnostics.emplace_back("Photon-only light '" + key + "' matched " +
                std::to_string(matches) + " analytic lights. Use a unique, active USD path.");
            out.ok = false;
            return false;
        }
    }
    // Flush prototype-merged instance groups before world-space merge_buckets so
    // small singleton instanceable prims can fold into spatial cell buckets.
    auto compact_mesh_material_slots = [](TriangleMeshDesc &mesh,
                                          const std::vector<MaterialId> &slots) {
        mesh.material_slots.clear();
        std::unordered_map<std::uint64_t, std::uint32_t> slot_map;
        std::vector<std::uint32_t> remap(slots.size(), 0u);
        for (std::size_t i = 0u; i < slots.size(); ++i) {
            const MaterialId m = slots[i];
            if (const auto it = slot_map.find(m.value); it != slot_map.end()) {
                remap[i] = it->second;
            } else {
                const auto idx = static_cast<std::uint32_t>(mesh.material_slots.size());
                mesh.material_slots.push_back(m);
                slot_map.emplace(m.value, idx);
                remap[i] = idx;
            }
        }
        for (std::uint32_t &ts : mesh.triangle_material_slots) {
            if (ts < remap.size()) {
                ts = remap[ts];
            } else if (!remap.empty()) {
                ts = 0u;
            }
        }
    };

    for (auto *group : prototype_order) {
        auto &pg = *group;
        if (pg.instances.empty()) {
            continue;
        }
        if (pg.instances.size() == 1u) {
            const auto &inst_rec = pg.instances[0];
            for (std::size_t b_idx = 0u; b_idx < pg.buckets.size(); ++b_idx) {
                auto &b = pg.buckets[b_idx];
                if (b.mesh.triangles.empty()) {
                    continue;
                }
                std::vector<MaterialId> eff_slots = b.default_material_slots;
                if (const auto ov_it = inst_rec.bucket_slot_overrides.find(b_idx);
                    ov_it != inst_rec.bucket_slot_overrides.end()) {
                    for (const auto &[s_idx, mid] : ov_it->second) {
                        if (s_idx < eff_slots.size()) {
                            eff_slots[s_idx] = mid;
                        }
                    }
                }
                compact_mesh_material_slots(b.mesh, eff_slots);
                if (b.has_uvs && !b.mesh.uv_layers.contains("st")) {
                    b.mesh.uv_layers["st"] = b.mesh.uv;
                }

                if (b.mesh.triangles.size() < 65536u) {
                    const Mat4f &xf = inst_rec.world_core;
                    for (auto &p : b.mesh.positions) {
                        p = transform_point_mat4(xf, p);
                    }
                    if (!b.mesh.normals.values.empty()) {
                        const auto nmat = normal_matrix_3x3(xf);
                        for (auto &n : b.mesh.normals.values) {
                            n = transform_normal_3x3(nmat, n);
                        }
                    }
                    if (mat3_determinant_mat4(xf) < 0.0f) {
                        const std::size_t ntris = b.mesh.triangles.size();
                        for (std::size_t ti = 0u; ti < ntris; ++ti) {
                            auto &tri = b.mesh.triangles[ti];
                            std::swap(tri[1], tri[2]);
                            if (b.mesh.normals.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.normals.values.size()) {
                                std::swap(b.mesh.normals.values[ti * 3u + 1u],
                                          b.mesh.normals.values[ti * 3u + 2u]);
                            }
                            if (b.mesh.uv.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.uv.values.size()) {
                                std::swap(b.mesh.uv.values[ti * 3u + 1u],
                                          b.mesh.uv.values[ti * 3u + 2u]);
                            }
                            if (b.mesh.ptex_uv.domain == MeshAttributeDomain::corner &&
                                ti * 3u + 2u < b.mesh.ptex_uv.values.size()) {
                                std::swap(b.mesh.ptex_uv.values[ti * 3u + 1u],
                                          b.mesh.ptex_uv.values[ti * 3u + 2u]);
                            }
                        }
                        const auto flip_layers = [](auto &layers) {
                            for (auto &[name, attr] : layers) {
                                if (attr.domain != MeshAttributeDomain::corner) continue;
                                for (std::size_t i = 0; i + 2 < attr.values.size(); i += 3u) {
                                    std::swap(attr.values[i+1u], attr.values[i+2u]);
                                }
                            }
                        };
                        flip_layers(b.mesh.uv_layers);
                        flip_layers(b.mesh.color_attributes);
                    }
                    const MaterialId fb_mat = b.mesh.material_slots.empty()
                                                  ? default_mat_id
                                                  : b.mesh.material_slots[0];
                    append_to_merge_buckets(
                        std::move(b.mesh), fb_mat, inst_rec.inst_root_path,
                        inst_rec.visibility_mask,
                        inst_rec.is_caustics_caster,
                        inst_rec.is_caustics_receiver);
                } else {
                    std::vector<TriangleMeshDesc> parts;
                    split_oversized_mesh(std::move(b.mesh), parts);
                    for (std::size_t p_idx = 0u; p_idx < parts.size(); ++p_idx) {
                        auto &part = parts[p_idx];
                        if (b.has_uvs && !part.uv_layers.contains("st")) {
                            part.uv_layers["st"] = part.uv;
                        }
                        const std::uint64_t ntris = part.triangles.size();
                        out.stats.emitted_triangles += ntris;
                        const contract::GeometryId gid{session._next_id++};
                        delta.emplace<contract::UpsertGeometry>(gid, std::move(part));
                        const std::string reg_gid_key =
                            p_idx == 0u ? pg.proto_key
                                        : (pg.proto_key + "_part" + std::to_string(p_idx));
                        session._geometry_ids.try_emplace(reg_gid_key, gid);
                        ++out.stats.emitted_geometries;

                        contract::InstanceDesc inst;
                        inst.name =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        inst.geometry = gid;
                        inst.transform = inst_rec.world_core;
                        inst.visibility_mask = inst_rec.visibility_mask;
                        inst.light_links = light_links.links(light_links.group(inst_rec.inst_root_path));
                        inst.is_caustics_caster = inst_rec.is_caustics_caster;
                        inst.is_caustics_receiver = inst_rec.is_caustics_receiver;
                        const contract::InstanceId iid{session._next_id++};
                        delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                        const std::string reg_iid_key =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        session._instance_ids.try_emplace(reg_iid_key, iid);
                        ++out.stats.emitted_instances;
                    }
                }
            }
            continue;
        }

        for (std::size_t b_idx = 0u; b_idx < pg.buckets.size(); ++b_idx) {
            auto &b = pg.buckets[b_idx];
            if (b.mesh.triangles.empty()) {
                continue;
            }
            struct VariantGroup {
                std::vector<MaterialId> eff_slots;
                std::vector<std::size_t> inst_indices;
            };
            std::map<std::vector<std::uint64_t>, VariantGroup> variants;
            for (std::size_t i_idx = 0u; i_idx < pg.instances.size(); ++i_idx) {
                std::vector<MaterialId> eff = b.default_material_slots;
                if (const auto ov_it = pg.instances[i_idx].bucket_slot_overrides.find(b_idx);
                    ov_it != pg.instances[i_idx].bucket_slot_overrides.end()) {
                    for (const auto &[s_idx, mid] : ov_it->second) {
                        if (s_idx < eff.size()) {
                            eff[s_idx] = mid;
                        }
                    }
                }
                std::vector<std::uint64_t> key;
                key.reserve(eff.size());
                for (const MaterialId m : eff) {
                    key.push_back(m.value);
                }
                auto &vg = variants[key];
                if (vg.eff_slots.empty()) {
                    vg.eff_slots = std::move(eff);
                }
                vg.inst_indices.push_back(i_idx);
            }

            const std::size_t num_variants = variants.size();
            std::size_t v_idx = 0u;
            for (auto &[v_key, vg] : variants) {
                static_cast<void>(v_key);
                TriangleMeshDesc emitted =
                    (v_idx + 1u == num_variants) ? std::move(b.mesh) : b.mesh;
                compact_mesh_material_slots(emitted, vg.eff_slots);
                std::vector<TriangleMeshDesc> parts;
                split_oversized_mesh(std::move(emitted), parts);
                for (std::size_t p_idx = 0u; p_idx < parts.size(); ++p_idx) {
                    auto &part = parts[p_idx];
                    if (b.has_uvs && !part.uv_layers.contains("st")) {
                        part.uv_layers["st"] = part.uv;
                    }
                    const std::uint64_t ntris = part.triangles.size();
                    out.stats.emitted_triangles += ntris;
                    const contract::GeometryId gid{session._next_id++};
                    delta.emplace<contract::UpsertGeometry>(gid, std::move(part));
                    const std::string reg_gid_key =
                        p_idx == 0u ? pg.proto_key
                                    : (pg.proto_key + "_part" + std::to_string(p_idx));
                    session._geometry_ids.try_emplace(reg_gid_key, gid);
                    ++out.stats.emitted_geometries;

                    for (const std::size_t i_idx : vg.inst_indices) {
                        const auto &inst_rec = pg.instances[i_idx];
                        contract::InstanceDesc inst;
                        inst.name =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        inst.geometry = gid;
                        inst.transform = inst_rec.world_core;
                        inst.visibility_mask = inst_rec.visibility_mask;
                        inst.light_links = light_links.links(light_links.group(inst_rec.inst_root_path));
                        inst.is_caustics_caster = inst_rec.is_caustics_caster;
                        inst.is_caustics_receiver = inst_rec.is_caustics_receiver;
                        const contract::InstanceId iid{session._next_id++};
                        delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                        const std::string reg_iid_key =
                            p_idx == 0u
                                ? inst_rec.inst_root_path
                                : (inst_rec.inst_root_path + "_part" + std::to_string(p_idx));
                        session._instance_ids.try_emplace(reg_iid_key, iid);
                        ++out.stats.emitted_instances;
                    }
                }
                ++v_idx;
            }
        }
    }

    profile.finish("prototype_flush");
    // Flush merged static mesh buckets.
    for (auto &[key, bucket_vec] : merge_buckets) {
        (void)key;
        for (auto &b : bucket_vec) {
            if (b.mesh.triangles.empty()) {
                continue;
            }
            if (b.has_uvs && !b.mesh.uv_layers.contains("st")) {
                b.mesh.uv_layers["st"] = b.mesh.uv;
            }
            out.stats.emitted_triangles += b.mesh.triangles.size();
            const contract::GeometryId gid{session._next_id++};
            const contract::InstanceId iid{session._next_id++};
            const std::string reg_key =
                (b.prim_count == 1u) ? b.first_prim_path : b.name;
            delta.emplace<contract::UpsertGeometry>(gid, std::move(b.mesh));
            session._geometry_ids.emplace(reg_key, gid);
            ++out.stats.emitted_geometries;

            contract::InstanceDesc inst;
            inst.name = reg_key;
            inst.geometry = gid;
            inst.transform = Mat4f{};
            inst.visibility_mask = b.visibility_mask;
            inst.light_links = light_links.links(key.light_group);
            inst.is_caustics_caster = b.is_caustics_caster;
            inst.is_caustics_receiver = b.is_caustics_receiver;
            delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
            session._instance_ids.try_emplace(reg_key, iid);
            ++out.stats.emitted_instances;
        }
    }

    profile.finish("static_mesh_flush");
    return true;
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
