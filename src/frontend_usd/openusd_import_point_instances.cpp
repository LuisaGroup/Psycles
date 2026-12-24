#include "openusd_point_expansion.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

auto UsdSceneSession::StageImport::PointExpansion::partition_template(contract::GeometryId gid, const Mat4f &xf_core,
        std::uint32_t vis_mask, bool receiver,
        const Vec3f &local_bmin, const Vec3f &local_bmax) -> std::uint32_t {
    const PartTemplateKey key{gid.value, vis_mask, placement_group, receiver};
    std::uint32_t tpl_idx = 0u;
    if (const auto tit = part_template_lookup.find(key);
        tit != part_template_lookup.end()) {
        tpl_idx = tit->second;
    } else {
        tpl_idx = static_cast<std::uint32_t>(part_set->templates.size());
        part_template_lookup.emplace(key, tpl_idx);
        const contract::InstanceId tpl_iid{load.session._next_id++};
        part_set->templates.push_back(contract::PartitionedInstanceTemplate{
            .template_instance_id = tpl_iid,
            .geometry = gid,
            .ray_visibility = vis_mask});
        part_template_metas.push_back(PartTemplateMeta{
            .light_group = placement_group,
            .gid = gid,
            .local_bmin = local_bmin,
            .local_bmax = local_bmax,
            .local_center = {
                0.5f * (local_bmin.x + local_bmax.x),
                0.5f * (local_bmin.y + local_bmax.y),
                0.5f * (local_bmin.z + local_bmax.z)},
            .caster = false,
            .receiver = receiver,
            .first_transform = xf_core});
    }
    return tpl_idx;
}

auto UsdSceneSession::StageImport::PointExpansion::writable_chunk() -> std::vector<contract::PartitionedInstanceRecord> & {
    if (part_chunks.empty() ||
        part_chunks.back().size() >= kPartChunkCapacity) {
        part_chunks.emplace_back();
        part_chunks.back().reserve(
            load.profile.fast ? kPartChunkCapacity
                         : std::min<std::size_t>(kPartChunkCapacity, 262'144u));
        if (load.profile.active) {
            ++load.profile.pi_chunk_reserves;
            load.profile.pi_chunk_reserved_records += part_chunks.back().capacity();
        }
    }
    return part_chunks.back();
}

auto UsdSceneSession::StageImport::PointExpansion::partition_record(const Mat4f &xf_core, std::uint32_t tpl_idx, std::uint64_t index) -> contract::PartitionedInstanceRecord {
    const auto &e = xf_core.elements;
    return contract::PartitionedInstanceRecord{
        .transform_3x4 = {
            e[0u], e[4u], e[8u],  e[12u],
            e[1u], e[5u], e[9u],  e[13u],
            e[2u], e[6u], e[10u], e[14u]},
        .template_index = tpl_idx,
        .global_id = static_cast<std::uint32_t>(index)};
}

auto UsdSceneSession::StageImport::PointExpansion::stage_partitioned_instance(contract::GeometryId gid, const Mat4f &xf_core,
        std::uint32_t vis_mask, bool receiver,
        const Vec3f &local_bmin, const Vec3f &local_bmax,
        std::uint64_t &local_emitted) -> void {
    const auto tpl_idx = partition_template(gid, xf_core, vis_mask, receiver, local_bmin, local_bmax);
    writable_chunk().push_back(partition_record(xf_core, tpl_idx, total_partitioned_count));
    ++total_partitioned_count;
    ++local_emitted;
}

auto UsdSceneSession::StageImport::PointExpansion::stage_or_count_instance(contract::GeometryId gid,
        const Mat4f &xf_core,
        std::uint32_t vis_mask,
        bool caster,
        bool receiver,
        std::uint64_t &local_emitted) -> void {
    ++total_pi_emitted;
    ++local_emitted;
    staged_pi_instances.push_back(StagedPiInstance{
        .light_group = placement_group,
        .gid = gid,
        .transform = xf_core,
        .visibility_mask = vis_mask,
        .is_caustics_caster = caster,
        .is_caustics_receiver = receiver});
}

auto UsdSceneSession::StageImport::PointExpansion::max_core_axis_scale(const Mat4f &m) noexcept -> float {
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

auto UsdSceneSession::StageImport::PointExpansion::publish_prototype(const contract::TriangleMeshDesc &mesh,
        bool can_share) -> contract::GeometryId {
    const contract::GeometryId gid{load.session._next_id++};
    // Partition templates are keyed by (geometry, visibility).
    // Retain that identity even when two payloads compare equal.
    if (can_share && load.options.share_identical_meshes) {
        if (auto found = load.static_meshes.find_or_record(load.delta, mesh)) {
            load.session._geometry_ids.try_emplace(mesh.name, *found);
            return *found;
        }
    }
    load.out.stats.emitted_triangles += mesh.triangles.size();
    load.delta.emplace<contract::UpsertGeometry>(gid, mesh);
    load.session._geometry_ids.try_emplace(mesh.name, gid);
    ++load.out.stats.emitted_geometries;
    return gid;
}

auto UsdSceneSession::StageImport::PointExpansion::ensure_proto_mesh_gid(PreparedProto &pp) -> contract::GeometryId {
    if (pp.mesh_gid.has_value()) {
        return *pp.mesh_gid;
    }
    if (!pp.merged_mesh.has_value() || pp.merged_mesh->triangles.empty()) {
        return contract::GeometryId{};
    }
    pp.mesh_gid = publish_prototype(
        *pp.merged_mesh,
        !pp.partition_eligible || !load.options.lossless_pi_partition);
    return *pp.mesh_gid;
}

auto UsdSceneSession::StageImport::PointExpansion::ensure_extra_mesh_gid(ProtoExtraMesh &em) -> contract::GeometryId {
    if (em.gid.has_value()) {
        return *em.gid;
    }
    if (em.mesh.triangles.empty()) {
        return contract::GeometryId{};
    }
    em.gid = publish_prototype(em.mesh, true);
    return *em.gid;
}

auto UsdSceneSession::StageImport::PointExpansion::parse_pi_entry(const pxr::UsdPrim &pi_prim,
        ParsedPiCacheEntry &dst,
        PiReconcileState &rec,
        int depth) -> bool {
    dst.pi_path = pi_prim.GetPath().GetString();
    const pxr::UsdGeomPointInstancer pi(pi_prim);
    const pxr::UsdTimeCode pi_tc = load.sample.instancer_time(pi);
    pxr::VtArray<int> proto_indices;
    if (!load.sample.attribute(pi.GetProtoIndicesAttr(), &proto_indices) ||
        proto_indices.empty()) {
        pxr::VtArray<pxr::GfVec3f> fallback_pos;
        load.sample.attribute(pi.GetPositionsAttr(), &fallback_pos);
        if (!fallback_pos.empty()) {
            rec.skipped_invalid_proto_index += fallback_pos.size();
            load.out.stats.skipped_invalid_proto_index_instances += fallback_pos.size();
            if (!rec.logged_bad_proto) {
                rec.logged_bad_proto = true;
                std::cout << "[PI] ERROR empty protoIndices with positions="
                          << fallback_pos.size() << " at " << dst.pi_path << '\n';
            }
        }
        return false;
    }
    pxr::SdfPathVector proto_paths;
    if (!pi.GetPrototypesRel().GetTargets(&proto_paths) ||
        proto_paths.empty()) {
        rec.skipped_invalid_proto_index += proto_indices.size();
        load.out.stats.skipped_invalid_proto_index_instances += proto_indices.size();
        if (!rec.logged_bad_proto) {
            rec.logged_bad_proto = true;
            std::cout << "[PI] ERROR empty prototypes rel at " << dst.pi_path << '\n';
        }
        return false;
    }

    dst.raw_count = proto_indices.size();
    pxr::VtArray<std::int64_t> raw_ids;
    const bool has_ids =
        load.sample.attribute(pi.GetIdsAttr(), &raw_ids) &&
        raw_ids.size() == proto_indices.size();
    std::vector<std::int64_t> active_ids(proto_indices.size());
    for (std::size_t idx = 0u; idx < proto_indices.size(); ++idx) {
        active_ids[idx] = has_ids ? raw_ids[idx] : static_cast<std::int64_t>(idx);
    }

    const std::vector<bool> mask = pi.ComputeMaskAtTime(pi_tc);
    if (!mask.empty() && mask.size() == proto_indices.size()) {
        std::size_t write_idx = 0u;
        for (std::size_t idx = 0u; idx < proto_indices.size(); ++idx) {
            if (mask[idx]) {
                proto_indices[write_idx] = proto_indices[idx];
                active_ids[write_idx] = active_ids[idx];
                ++write_idx;
            }
        }
        proto_indices.resize(write_idx);
        active_ids.resize(write_idx);
    }
    dst.masked_count = dst.raw_count - proto_indices.size();
    if (proto_indices.empty()) {
        // A fully authored mask is a valid, empty group. Still count
        // its raw and masked placements before skipping expansion.
        dst.valid = true;
        return true;
    }

    pxr::VtArray<pxr::GfMatrix4d> xforms;
    const bool xf_ok = [&] {
        const auto transform_timer = load.profile.measure(load.profile.transforms);
        return pi.ComputeInstanceTransformsAtTime(
            &xforms,
            pi_tc,
            pi_tc,
            pxr::UsdGeomPointInstancer::IncludeProtoXform,
            pxr::UsdGeomPointInstancer::ApplyMask);
    }();
    if (!xf_ok || xforms.size() != proto_indices.size()) {
        const std::string msg =
            "[PI] Transform/protoIndices mismatch at " +
            dst.pi_path + " (xforms=" +
            std::to_string(xforms.size()) + ", masked_protoIndices=" +
            std::to_string(proto_indices.size()) + ")";
        std::cout << msg << '\n';
        load.out.diagnostics.push_back(msg);
        rec.skipped_invalid_proto_index += proto_indices.size();
        load.out.stats.skipped_invalid_proto_index_instances += proto_indices.size();
        return false;
    }

    dst.proto_indices = std::move(proto_indices);
    dst.active_ids = std::move(active_ids);
    dst.xforms = std::move(xforms);
    dst.proto_paths = std::move(proto_paths);
    dst.valid = true;
    (void)depth;
    (void)rec;
    return true;
}

auto UsdSceneSession::StageImport::PointExpansion::expand_pi(const pxr::UsdPrim &pi_prim,
        const pxr::GfMatrix4d &pi_world_gf,
        std::uint32_t parent_vis_mask,
        bool parent_caster,
        bool parent_receiver,
        int depth,
        std::uint64_t parent_multiplier,
        PiExpandStats &stats_out,
        PiReconcileState &rec,
        std::size_t id_prefix_len) -> void {
    if (depth > 4) {
        std::cout << "[PI] Skipping nested PointInstancer exceeding depth 4 at "
                  << pi_prim.GetPath().GetString() << '\n';
        return;
    }
    stats_out.max_depth = std::max(stats_out.max_depth, depth);

    ParsedPiCacheEntry local_entry;
    ParsedPiCacheEntry *entry_ptr = &local_entry;
    if (depth > 0) {
        const std::string cache_key = pi_prim.GetPath().GetString();
        auto [cit, cinserted] = nested_pi_cache.try_emplace(cache_key);
        if (cinserted) {
            parse_pi_entry(pi_prim, cit->second, rec, depth);
        }
        entry_ptr = &cit->second;
    } else {
        parse_pi_entry(pi_prim, local_entry, rec, depth);
    }
    const ParsedPiCacheEntry &entry = *entry_ptr;
    if (!entry.valid) {
        return;
    }

    if (depth == 0) {
        rec.raw_instances += entry.raw_count;
        stats_out.protos = entry.proto_paths.size();
    }
    rec.authored_masked += entry.masked_count;
    load.out.stats.authored_masked_pi_instances += entry.masked_count;
    stats_out.masked += entry.masked_count;

    if (entry.proto_indices.empty()) {
        return;
    }

    const auto &proto_indices = entry.proto_indices;
    const auto &active_ids = entry.active_ids;
    const auto &xforms = entry.xforms;
    const std::size_t n_protos = entry.proto_paths.size();
    std::vector<bool> proto_used(n_protos, false);
    for (const int pidx : proto_indices) {
        if (pidx >= 0 && static_cast<std::size_t>(pidx) < n_protos) {
            proto_used[static_cast<std::size_t>(pidx)] = true;
        }
    }
    const bool compute_pi_lod = (load.options.subdiv_level < 0 && !load.options.flat_cage);
    std::vector<std::optional<std::size_t>> best_occ(n_protos);
    if (compute_pi_lod) {
        std::vector<ProtoBoundInfo> bounds_by_p(n_protos);
        for (std::size_t p = 0u; p < n_protos; ++p) {
            if (proto_used[p]) {
                bounds_by_p[p] = get_proto_bounds(load.stage->GetPrimAtPath(entry.proto_paths[p]));
            }
        }
        std::vector<float> best_metric(n_protos, -1.0f);
        for (std::size_t i = 0u; i < proto_indices.size(); ++i) {
            const int pidx = proto_indices[i];
            if (pidx < 0 || static_cast<std::size_t>(pidx) >= n_protos) {
                continue;
            }
            const std::size_t p = static_cast<std::size_t>(pidx);
            const float m = placement_lod_metric(xforms[i] * pi_world_gf, bounds_by_p[p]);
            if (!best_occ[p] || m > best_metric[p]) {
                best_metric[p] = m;
                best_occ[p] = i;
            }
        }
    }
    std::vector<PreparedProto *> protos_resolved(n_protos, nullptr);
    for (std::size_t p = 0u; p < n_protos; ++p) {
        if (!proto_used[p]) {
            continue;
        }
        const pxr::UsdPrim p_prim = load.stage->GetPrimAtPath(entry.proto_paths[p]);
        std::optional<pxr::GfMatrix4d> rep_world_gf;
        if (compute_pi_lod && best_occ[p].has_value()) {
            rep_world_gf = xforms[*best_occ[p]] * pi_world_gf;
        }
        protos_resolved[p] = &prepare_proto(p_prim, rep_world_gf);
    }
    const std::string &pi_path = entry.pi_path;
    const bool level_partition_eligible =
        load.options.lossless_pi_partition && !load.options.pi_spatial_batch &&
        (parent_multiplier * static_cast<std::uint64_t>(proto_indices.size()) >=
         load.options.pi_partition_threshold);

    std::vector<std::uint64_t> proto_occ_counts(protos_resolved.size(), 0ull);
    // A partition-only leaf has exactly one output record per active
    // placement. Collect first occurrences *in authored order* so
    // geometry and template IDs are still issued serially, even if
    // multiple indices resolve to the same mesh. Mixed or invalid
    // entries keep the general emitter and its diagnostics.
    bool leaf = parallel_pi && level_partition_eligible && !load.pi_culler.enabled &&
                !parent_caster && !load.options.pi_max_instances_per_pi &&
                proto_indices.size() >= 8192u && active_ids.size() == proto_indices.size();
    std::vector<std::size_t> first_occurrences;
    for (std::size_t i = 0; i < proto_indices.size(); ++i) {
        const int raw_pidx = proto_indices[i];
        if (raw_pidx >= 0 &&
            static_cast<std::size_t>(raw_pidx) < proto_occ_counts.size()) {
            const auto p = static_cast<std::size_t>(raw_pidx);
            if (++proto_occ_counts[p] == 1 && leaf) {
                const auto *pp = protos_resolved[p];
                leaf = pp && pp->has_mesh && pp->partition_eligible &&
                       pp->extra_meshes.empty() && pp->curves.empty() && pp->nested_pis.empty() &&
                       (pp->mesh_gid ? pp->mesh_gid->value != 0u :
                        pp->merged_mesh && !pp->merged_mesh->triangles.empty());
                first_occurrences.push_back(i);
            }
        } else {
            leaf = false;
        }
    }
    if (leaf) {
        const auto world = [&](std::size_t i) {
            const pxr::GfMatrix4d xf = xforms[i] * pi_world_gf;
            return usd_transform_to_core(load.session._space, mat4d_to_core_mat4f(xf));
        };
        std::vector<std::uint32_t> template_indices(protos_resolved.size());
        for (const auto i : first_occurrences) {
            const auto p = static_cast<std::size_t>(proto_indices[i]);
            auto &pp = *protos_resolved[p];
            const auto gid = ensure_proto_mesh_gid(pp);
            template_indices[p] = partition_template(gid, world(i),
                parent_vis_mask & pp.mesh_vis_mask,
                parent_receiver || pp.mesh_receiver,
                pp.local_bmin, pp.local_bmax);
        }
        const auto count = proto_indices.size();
        std::string prefix = load.reconcile_id_scratch.substr(0, id_prefix_len);
        if (depth > 0) prefix.push_back('/');
        prefix.append(pi_path).push_back('#');
        const PiPlacementHashPrefix seed{depth == 0 ? "pi0" : "piN", prefix};
        auto &digest = depth == 0 ? rec.depth0_hash : rec.nested_hash;
        for (std::size_t first = 0; first < count;) {
            auto &chunk = writable_chunk();
            const auto offset = chunk.size();
            const auto n = std::min(kPartChunkCapacity - offset, count - first);
            chunk.resize(offset + n);
            constexpr std::size_t block_size = 4096;
            std::vector<ReconcileChecksum128> checks((n + block_size - 1) / block_size);
            std::vector<std::thread::id> workers(load.profile.active ? checks.size() : 0u);
            psycles::parallel_for(checks.size(), [&](std::size_t block) {
                if (load.profile.active) workers[block] = std::this_thread::get_id();
                auto hasher = seed;
                auto id = prefix;
                const auto end = std::min(n, (block + 1) * block_size);
                for (auto j = block * block_size; j < end; ++j) {
                    const auto i = first + j;
                    const auto p = static_cast<std::size_t>(proto_indices[i]);
                    chunk[offset + j] = partition_record(
                        world(i), template_indices[p], total_partitioned_count + i);
                    char buf[32];
                    const auto result = std::to_chars(buf, buf + sizeof(buf), active_ids[i]);
                    id.resize(prefix.size());
                    id.append(buf, static_cast<std::size_t>(result.ptr - buf));
                    hasher.add(checks[block], id);
                }
            });
            load.profile.pi_workers.insert(workers.begin(), workers.end());
            for (const auto &checksum : checks) digest.merge(checksum);
            first += n;
        }
        if (depth == 0) rec.active_depth0 += count;
        else {
            rec.nested_active += count;
            load.out.stats.nested_pi_occurrences += count;
        }
        ++load.profile.pi_hash_prefixes;
        load.profile.pi_hash_reused_bytes += (count - 1u) * prefix.size();
        ++parallel_pi_groups;
        parallel_pi_records += count;
        total_partitioned_count += count;
        stats_out.emitted += count;
        rec.draw_items += count;
        load.total_pi_draw_items += count;
        return;
    }

    auto emit_unbatched_item = [&](PreparedProto *pp,
                                   int pidx,
                                   const pxr::GfMatrix4d &inst_world_gf,
                                   const Mat4f &inst_core,
                                   std::size_t item_prefix_len) {
        if (pp->has_mesh) {
            const auto gid = ensure_proto_mesh_gid(*pp);
            if (gid.value != 0u) {
                const bool use_partition =
                    level_partition_eligible && pp->partition_eligible &&
                    !parent_caster &&
                    pp->extra_meshes.empty() && pp->curves.empty();
                if (use_partition) {
                    stage_partitioned_instance(
                        gid,
                        inst_core,
                        parent_vis_mask & pp->mesh_vis_mask,
                        parent_receiver || pp->mesh_receiver,
                        pp->local_bmin,
                        pp->local_bmax,
                        stats_out.emitted);
                } else {
                    stage_or_count_instance(
                        gid,
                        inst_core,
                        parent_vis_mask & pp->mesh_vis_mask,
                        parent_caster || pp->mesh_caster,
                        parent_receiver || pp->mesh_receiver,
                        stats_out.emitted);
                }
                ++rec.draw_items;
                ++load.total_pi_draw_items;
            }
        }
        for (auto &em : pp->extra_meshes) {
            const auto egid = ensure_extra_mesh_gid(em);
            if (egid.value != 0u) {
                stage_or_count_instance(
                    egid,
                    inst_core,
                    parent_vis_mask & em.vis_mask,
                    parent_caster || em.caster,
                    parent_receiver || em.receiver,
                    stats_out.emitted);
                ++rec.draw_items;
                ++load.total_pi_draw_items;
            }
        }
        for (const auto &cr : pp->curves) {
            const Mat4f c_core = usd_transform_to_core(
                load.session._space, mat4d_to_core_mat4f(cr.rel_gf * inst_world_gf));
            for (const auto cgid : cr.chunk_gids) {
                stage_or_count_instance(
                    cgid,
                    c_core,
                    parent_vis_mask & cr.vis_mask,
                    parent_caster || cr.caster,
                    parent_receiver || cr.receiver,
                    stats_out.emitted);
                ++rec.draw_items;
                ++load.total_pi_draw_items;
            }
        }
        const std::uint64_t next_mult =
            parent_multiplier *
            std::max<std::uint64_t>(
                1ull,
                (pidx >= 0 && static_cast<std::size_t>(pidx) < proto_occ_counts.size())
                    ? proto_occ_counts[static_cast<std::size_t>(pidx)]
                    : 1ull);
        for (const auto &np : pp->nested_pis) {
            expand_pi(
                np.prim,
                np.rel_gf * inst_world_gf,
                parent_vis_mask & np.vis_mask,
                parent_caster || np.caster,
                parent_receiver || np.receiver,
                depth + 1,
                next_mult,
                stats_out,
                rec,
                item_prefix_len);
            load.reconcile_id_scratch.resize(item_prefix_len);
        }
    };

    struct BatchCandidate {
        PreparedProto *pp{nullptr};
        int pidx{0};
        pxr::GfMatrix4d inst_world_gf{};
        Mat4f inst_core{};
        std::uint32_t vis_mask{contract::all_ray_visibility};
        bool caster{false};
        bool receiver{false};
        Vec3f pos_core{};
        std::size_t item_prefix_len{};
    };
    bool batch_eligible = (depth == 0 && load.options.pi_spatial_batch);
    std::vector<BatchCandidate> batch_candidates;
    std::uint64_t batch_tris = 0ull;
    auto flush_batch_candidates = [&]() {
        for (const auto &bc : batch_candidates) {
            emit_unbatched_item(
                bc.pp, bc.pidx, bc.inst_world_gf, bc.inst_core,
                bc.item_prefix_len);
        }
        std::vector<BatchCandidate>{}.swap(batch_candidates);
        batch_tris = 0ull;
        batch_eligible = false;
    };

    std::vector<std::uint32_t> capped_indices;
    bool use_capped_indices = false;
    if (depth == 0 && load.options.pi_max_instances_per_pi > 0ull &&
        proto_indices.size() > load.options.pi_max_instances_per_pi) {
        std::vector<std::uint32_t> kept_all;
        kept_all.reserve(proto_indices.size());
        for (std::size_t i = 0u; i < proto_indices.size(); ++i) {
            const int pidx = proto_indices[i];
            if (pidx < 0 ||
                static_cast<std::size_t>(pidx) >= protos_resolved.size()) {
                ++rec.skipped_invalid_proto_index;
                ++load.out.stats.skipped_invalid_proto_index_instances;
                continue;
            }
            PreparedProto *pp = protos_resolved[static_cast<std::size_t>(pidx)];
            if (pp == nullptr ||
                (!pp->has_mesh && pp->extra_meshes.empty() &&
                 pp->curves.empty() && pp->nested_pis.empty())) {
                ++rec.skipped_empty_proto;
                ++load.out.stats.skipped_empty_proto_instances;
                continue;
            }
            if (load.pi_culler.enabled && pp->has_bounds) {
                const pxr::GfMatrix4d inst_world_gf = xforms[i] * pi_world_gf;
                const Mat4f inst_core = usd_transform_to_core(
                    load.session._space, mat4d_to_core_mat4f(inst_world_gf));
                const Vec3f c_core =
                    transform_point_mat4(inst_core, pp->bound_center_local);
                const float r_core =
                    pp->bound_radius_local * max_core_axis_scale(inst_core);
                if (!load.pi_culler.keeps_sphere(c_core, r_core)) {
                    ++stats_out.culled;
                    ++total_pi_culled;
                    ++rec.renderer_culled;
                    ++load.out.stats.renderer_culled_pi_instances;
                    continue;
                }
            }
            kept_all.push_back(static_cast<std::uint32_t>(i));
        }
        if (kept_all.size() > load.options.pi_max_instances_per_pi) {
            const std::size_t orig_kept = kept_all.size();
            const std::size_t cap = static_cast<std::size_t>(
                load.options.pi_max_instances_per_pi);
            capped_indices.reserve(cap);
            for (std::size_t k = 0u; k < cap; ++k) {
                capped_indices.push_back(kept_all[(k * orig_kept) / cap]);
            }
            const std::uint64_t dropped =
                static_cast<std::uint64_t>(orig_kept - cap);
            stats_out.culled += dropped;
            total_pi_culled += dropped;
            rec.renderer_capped += dropped;
            load.out.stats.renderer_capped_pi_instances += dropped;
        } else {
            capped_indices = std::move(kept_all);
        }
        use_capped_indices = true;
    }

    const std::size_t loop_count =
        use_capped_indices ? capped_indices.size() : proto_indices.size();
    // A nested invocation must seed from its own full parent ID,
    // even when its ParsedPiCacheEntry is shared across placements.
    std::optional<PiPlacementHashPrefix> hash_prefix;
    for (std::size_t li = 0u; li < loop_count; ++li) {
        const std::size_t i =
            use_capped_indices ? static_cast<std::size_t>(capped_indices[li]) : li;
        const int pidx = proto_indices[i];
        if (pidx < 0 ||
            static_cast<std::size_t>(pidx) >= protos_resolved.size()) {
            ++rec.skipped_invalid_proto_index;
            ++load.out.stats.skipped_invalid_proto_index_instances;
            if (!rec.logged_bad_proto) {
                rec.logged_bad_proto = true;
                std::cout << "[PI] ERROR invalid protoIndex=" << pidx
                          << " (protos=" << protos_resolved.size() << ") at "
                          << pi_path << '\n';
            }
            continue;
        }
        PreparedProto *pp = protos_resolved[static_cast<std::size_t>(pidx)];
        if (pp == nullptr ||
            (!pp->has_mesh && pp->extra_meshes.empty() &&
             pp->curves.empty() && pp->nested_pis.empty())) {
            ++rec.skipped_empty_proto;
            ++load.out.stats.skipped_empty_proto_instances;
            if (!rec.logged_bad_proto) {
                rec.logged_bad_proto = true;
                std::cout << "[PI] ERROR empty prototype index=" << pidx
                          << " at " << pi_path << '\n';
            }
            continue;
        }

        const pxr::GfMatrix4d inst_world_gf = xforms[i] * pi_world_gf;
        const Mat4f inst_core = usd_transform_to_core(
            load.session._space, mat4d_to_core_mat4f(inst_world_gf));

        if (!use_capped_indices && load.pi_culler.enabled && pp->has_bounds) {
            const Vec3f c_core =
                transform_point_mat4(inst_core, pp->bound_center_local);
            const float r_core =
                pp->bound_radius_local * max_core_axis_scale(inst_core);
            if (!load.pi_culler.keeps_sphere(c_core, r_core)) {
                ++stats_out.culled;
                ++total_pi_culled;
                ++rec.renderer_culled;
                ++load.out.stats.renderer_culled_pi_instances;
                continue;
            }
        }

        load.reconcile_id_scratch.resize(id_prefix_len);
        if (depth > 0) {
            load.reconcile_id_scratch.push_back('/');
        }
        load.reconcile_id_scratch.append(pi_path);
        load.reconcile_id_scratch.push_back('#');
        if (load.profile.fast && !hash_prefix) {
            hash_prefix.emplace(depth == 0 ? "pi0" : "piN", load.reconcile_id_scratch);
        }
        char id_buf[32];
        const auto [ptr, ec] =
            std::to_chars(id_buf, id_buf + sizeof(id_buf), active_ids[i]);
        if (ec == std::errc{}) {
            load.reconcile_id_scratch.append(
                id_buf, static_cast<std::size_t>(ptr - id_buf));
        }
        if (depth == 0) {
            ++rec.active_depth0;
            if (hash_prefix) {
                hash_prefix->add(rec.depth0_hash, load.reconcile_id_scratch);
            } else {
                rec.depth0_hash.add("pi0", load.reconcile_id_scratch);
                load.global_pi_depth0_hash.add("pi0", load.reconcile_id_scratch);
            }
        } else {
            ++rec.nested_active;
            ++load.out.stats.nested_pi_occurrences;
            if (hash_prefix) {
                hash_prefix->add(rec.nested_hash, load.reconcile_id_scratch);
            } else {
                rec.nested_hash.add("piN", load.reconcile_id_scratch);
                load.global_pi_nested_hash.add("piN", load.reconcile_id_scratch);
            }
        }
        const std::size_t item_prefix_len = load.reconcile_id_scratch.size();

        if (batch_eligible) {
            const bool mesh_only =
                pp->has_mesh && pp->merged_mesh.has_value() &&
                pp->extra_meshes.empty() && pp->curves.empty() &&
                pp->nested_pis.empty();
            const std::uint64_t inst_tris =
                mesh_only ? static_cast<std::uint64_t>(
                                pp->merged_mesh->triangles.size())
                          : 0ull;
            if (!mesh_only || inst_tris == 0ull ||
                (batch_tris + inst_tris) > load.options.pi_bake_max_tris_per_pi) {
                flush_batch_candidates();
            } else {
                const Vec3f pos_core =
                    pp->has_bounds
                        ? transform_point_mat4(inst_core, pp->bound_center_local)
                        : Vec3f{
                              inst_core.elements[12u],
                              inst_core.elements[13u],
                              inst_core.elements[14u]};
                batch_candidates.push_back(BatchCandidate{
                    .pp = pp,
                    .pidx = pidx,
                    .inst_world_gf = inst_world_gf,
                    .inst_core = inst_core,
                    .vis_mask = parent_vis_mask & pp->mesh_vis_mask,
                    .caster = parent_caster || pp->mesh_caster,
                    .receiver = parent_receiver || pp->mesh_receiver,
                    .pos_core = pos_core,
                    .item_prefix_len = item_prefix_len});
                batch_tris += inst_tris;
                continue;
            }
        }

        emit_unbatched_item(pp, pidx, inst_world_gf, inst_core, item_prefix_len);
    }
    if (hash_prefix) {
        ++load.profile.pi_hash_prefixes;
        load.profile.pi_hash_reused_bytes += (hash_prefix->uses - 1u) * hash_prefix->prefix_size;
    }

    if (batch_eligible && !batch_candidates.empty()) {
        const std::size_t cand_cnt = batch_candidates.size();
        if (cand_cnt < 256u || batch_tris == 0ull ||
            (batch_tris / static_cast<std::uint64_t>(cand_cnt)) >
                load.options.pi_bake_max_tris_per_instance) {
            flush_batch_candidates();
        } else {
            using FlagKey = std::tuple<std::uint32_t, bool, bool>;
            std::map<FlagKey, std::vector<std::size_t>> flag_groups;
            for (std::size_t ci = 0u; ci < cand_cnt; ++ci) {
                const auto &bc = batch_candidates[ci];
                flag_groups[FlagKey{bc.vis_mask, bc.caster, bc.receiver}]
                    .push_back(ci);
            }

            const std::string pi_path = pi_prim.GetPath().GetString();
            std::size_t patch_counter = 0u;
            std::uint64_t batched_orig_cnt = 0ull;
            std::uint64_t batched_tris_cnt = 0ull;

            for (const auto &[fkey, group_idxs] : flag_groups) {
                if (group_idxs.size() < 256u) {
                    for (const std::size_t ci : group_idxs) {
                        const auto &bc = batch_candidates[ci];
                        emit_unbatched_item(
                            bc.pp, bc.pidx, bc.inst_world_gf, bc.inst_core,
                            bc.item_prefix_len);
                    }
                    continue;
                }

                std::uint64_t group_tris = 0ull;
                Vec3f gmin{
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max(),
                    std::numeric_limits<float>::max()};
                Vec3f gmax{
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max(),
                    -std::numeric_limits<float>::max()};
                for (const std::size_t ci : group_idxs) {
                    const auto &bc = batch_candidates[ci];
                    group_tris += bc.pp->merged_mesh->triangles.size();
                    gmin.x = std::min(gmin.x, bc.pos_core.x);
                    gmin.y = std::min(gmin.y, bc.pos_core.y);
                    gmin.z = std::min(gmin.z, bc.pos_core.z);
                    gmax.x = std::max(gmax.x, bc.pos_core.x);
                    gmax.y = std::max(gmax.y, bc.pos_core.y);
                    gmax.z = std::max(gmax.z, bc.pos_core.z);
                }

                const std::uint64_t target_tris =
                    std::max<std::uint64_t>(1ull, load.options.pi_patch_target_tris);
                const std::uint64_t max_patch_tris = std::min<std::uint64_t>(
                    static_cast<std::uint64_t>(load.kMaxSingleMeshTris),
                    target_tris * 2ull);
                const std::size_t target_cells = std::max<std::size_t>(
                    1u,
                    static_cast<std::size_t>(
                        (group_tris + target_tris - 1ull) / target_tris));

                const float ex = std::max(1.0e-4f, gmax.x - gmin.x);
                const float ey = std::max(1.0e-4f, gmax.y - gmin.y);
                const float ez = std::max(1.0e-4f, gmax.z - gmin.z);
                std::size_t nx = 1u, ny = 1u, nz = 1u;
                while (nx * ny * nz < target_cells && nx * ny * nz < 4096u) {
                    const float sx = ex / static_cast<float>(nx);
                    const float sy = ey / static_cast<float>(ny);
                    const float sz = ez / static_cast<float>(nz);
                    if (sx >= sy && sx >= sz) {
                        ++nx;
                    } else if (sy >= sx && sy >= sz) {
                        ++ny;
                    } else {
                        ++nz;
                    }
                }

                std::unordered_map<std::size_t, std::vector<std::size_t>> cells;
                for (const std::size_t ci : group_idxs) {
                    const Vec3f &p = batch_candidates[ci].pos_core;
                    const std::size_t ix = std::min<std::size_t>(
                        nx - 1u,
                        static_cast<std::size_t>(
                            std::max(0.0f, (p.x - gmin.x) / ex) *
                            static_cast<float>(nx)));
                    const std::size_t iy = std::min<std::size_t>(
                        ny - 1u,
                        static_cast<std::size_t>(
                            std::max(0.0f, (p.y - gmin.y) / ey) *
                            static_cast<float>(ny)));
                    const std::size_t iz = std::min<std::size_t>(
                        nz - 1u,
                        static_cast<std::size_t>(
                            std::max(0.0f, (p.z - gmin.z) / ez) *
                            static_cast<float>(nz)));
                    cells[ix + nx * (iy + ny * iz)].push_back(ci);
                }

                std::vector<std::vector<std::size_t>> patches;
                patches.reserve(cells.size());
                for (auto &[ckey, citems] : cells) {
                    (void)ckey;
                    patches.push_back(std::move(citems));
                }
                for (std::size_t pi_idx = 0u; pi_idx < patches.size(); ++pi_idx) {
                    while (patches[pi_idx].size() > 1u) {
                        std::uint64_t ctris = 0ull;
                        for (const std::size_t ci : patches[pi_idx]) {
                            ctris += batch_candidates[ci].pp->merged_mesh->triangles.size();
                        }
                        if (ctris <= max_patch_tris) {
                            break;
                        }
                        auto &vec = patches[pi_idx];
                        Vec3f cmin{
                            std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max(),
                            std::numeric_limits<float>::max()};
                        Vec3f cmax{
                            -std::numeric_limits<float>::max(),
                            -std::numeric_limits<float>::max(),
                            -std::numeric_limits<float>::max()};
                        for (const std::size_t ci : vec) {
                            const Vec3f &p = batch_candidates[ci].pos_core;
                            cmin.x = std::min(cmin.x, p.x);
                            cmin.y = std::min(cmin.y, p.y);
                            cmin.z = std::min(cmin.z, p.z);
                            cmax.x = std::max(cmax.x, p.x);
                            cmax.y = std::max(cmax.y, p.y);
                            cmax.z = std::max(cmax.z, p.z);
                        }
                        const float dx = cmax.x - cmin.x;
                        const float dy = cmax.y - cmin.y;
                        const float dz = cmax.z - cmin.z;
                        const int axis =
                            (dx >= dy && dx >= dz) ? 0 : ((dy >= dz) ? 1 : 2);
                        const std::size_t mid = vec.size() / 2u;
                        std::nth_element(
                            vec.begin(),
                            vec.begin() + static_cast<std::ptrdiff_t>(mid),
                            vec.end(),
                            [&](std::size_t a, std::size_t b) {
                                const Vec3f &pa = batch_candidates[a].pos_core;
                                const Vec3f &pb = batch_candidates[b].pos_core;
                                if (axis == 0) return pa.x < pb.x;
                                if (axis == 1) return pa.y < pb.y;
                                return pa.z < pb.z;
                            });
                        std::vector<std::size_t> right(
                            vec.begin() + static_cast<std::ptrdiff_t>(mid),
                            vec.end());
                        vec.resize(mid);
                        patches.push_back(std::move(right));
                    }
                }

                const auto [g_vis, g_caster, g_recv] = fkey;
                for (const auto &pitems : patches) {
                    if (pitems.empty()) {
                        continue;
                    }
                    contract::TriangleMeshDesc patch_mesh;
                    patch_mesh.name =
                        pi_path + "#patch_" + std::to_string(patch_counter++);
                    std::map<contract::MaterialId, std::uint32_t> patch_slots;
                    for (const std::size_t ci : pitems) {
                        const auto &bc = batch_candidates[ci];
                        append_transformed_mesh(
                            *bc.pp->merged_mesh,
                            bc.inst_core,
                            patch_mesh,
                            patch_slots);
                    }
                    if (patch_mesh.triangles.empty()) {
                        continue;
                    }
                    if (!patch_mesh.uv.values.empty()) {
                        patch_mesh.uv.domain = MeshAttributeDomain::corner;
                        patch_mesh.default_uv_available = true;
                        patch_mesh.uv_layers["st"] = patch_mesh.uv;
                    }
                    const std::uint64_t ptris = patch_mesh.triangles.size();
                    load.out.stats.emitted_triangles += ptris;
                    batched_tris_cnt += ptris;
                    batched_orig_cnt += pitems.size();
                    const contract::GeometryId gid{load.session._next_id++};
                    const std::string gkey = patch_mesh.name;
                    load.delta.emplace<contract::UpsertGeometry>(
                        gid, std::move(patch_mesh));
                    load.session._geometry_ids.try_emplace(gkey, gid);
                    ++load.out.stats.emitted_geometries;
                    stage_or_count_instance(
                        gid,
                        Mat4f{},
                        g_vis,
                        g_caster,
                        g_recv,
                        stats_out.emitted);
                    ++rec.draw_items;
                    ++load.total_pi_draw_items;
                }
            }

            if (patch_counter > 0u) {
                rec.geometry_substitutions += batched_orig_cnt;
                load.out.stats.geometry_substitutions += batched_orig_cnt;
                std::cout << "[PI] Spatial-batched " << pi_path
                          << ": instances=" << batched_orig_cnt
                          << " -> patches=" << patch_counter
                          << " (tris=" << batched_tris_cnt << ")\n";
            }
            std::vector<BatchCandidate>{}.swap(batch_candidates);
        }
    }
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
