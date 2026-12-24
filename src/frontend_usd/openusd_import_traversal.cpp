#include "openusd_stage_import.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

bool UsdSceneSession::StageImport::traverse() {
    profile.finish("setup");
    auto range = pxr::UsdPrimRange::Stage(
        stage, pxr::UsdTraverseInstanceProxies());
    const auto visible_prim = [&](auto &it) {
        const pxr::UsdPrim prim = *it;
        if (prim.IsPseudoRoot()) {
            return false;
        }
        if (!prim.IsActive()) {
            it.PruneChildren();
            return false;
        }
        if (prim.IsA<pxr::UsdGeomImageable>() && !prim.IsA<pxr::UsdGeomCamera>()) {
            const pxr::UsdGeomImageable img(prim);
            pxr::TfToken vis_tok;
            if (sample.attribute(img.GetVisibilityAttr(), &vis_tok) &&
                vis_tok == pxr::UsdGeomTokens->invisible) {
                it.PruneChildren();
                return false;
            }
        }

        return purposes.accepts(it) && selected_stage_prim(filter_tokens, it);
    };

    for (auto it = range.begin(); it != range.end(); ++it) {
        if (profile.fast_materials && !debug_mat_id) {
            if (!next_material_prim(it, range, visible_prim)) { break; }
        } else if (!visible_prim(it)) {
            continue;
        }
        const pxr::UsdPrim prim = *it;
        if (prim.IsA<pxr::UsdGeomPointInstancer>()) {
            const pxr::UsdGeomPointInstancer pi(prim);
            pxr::VtArray<int> proto_indices;
            sample.attribute(pi.GetProtoIndicesAttr(), &proto_indices);
            if (proto_indices.empty()) {
                pxr::VtArray<pxr::GfVec3f> positions;
                sample.attribute(pi.GetPositionsAttr(), &positions);
                out.stats.logical_point_instances += positions.size();
            } else {
                out.stats.logical_point_instances += proto_indices.size();
            }
            ++out.stats.logical_point_instancers;
            if (!options.include_point_instancers ||
                (!pi_filter_tokens.empty() &&
                 !element_tokens_allow_prim(pi_filter_tokens, prim))) {
                ++out.stats.skipped_point_instancers;
                it.PruneChildren();
                continue;
            }
            std::uint32_t inst_vis_mask = contract::all_ray_visibility;
            bool inst_caster = false;
            bool inst_receiver = false;
            resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);
            pending_instancers.push_back(PendingPointInstancer{
                .prim = prim,
                .world_gf = sample.world(xform_cache, prim),
                .visibility_mask = inst_vis_mask,
                .is_caustics_caster = inst_caster,
                .is_caustics_receiver = inst_receiver});
            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomCurves>()) {
            const pxr::UsdGeomCurves curves(prim);
            pxr::VtArray<int> vcounts;
            sample.attribute(curves.GetCurveVertexCountsAttr(), &vcounts);
            out.stats.logical_curves += vcounts.size();
            if (!options.include_curves ||
                (!curve_filter_tokens.empty() &&
                 !element_tokens_allow_prim(curve_filter_tokens, prim))) {
                ++out.stats.skipped_curves;
                continue;
            }
            const auto resolved_mat = resolve_bound_material(prim);
            const contract::MaterialId mat_id = resolved_mat.id;
            const std::string ppath = prim.GetPath().GetString();
            std::string cache_key;
            if (prim.IsInstanceProxy()) {
                const pxr::UsdPrim proto_c = prim.GetPrimInPrototype();
                cache_key = (proto_c ? proto_c.GetPath().GetString() : ppath) +
                            "|m=" + std::to_string(mat_id.value) +
                            "|ri=" + (resolved_mat.is_ri_surface ? "1" : "0");
            } else {
                cache_key = ppath;
            }
            std::vector<contract::GeometryId> chunk_gids;
            if (const auto cit = curve_proto_cache.find(cache_key);
                cit != curve_proto_cache.end()) {
                chunk_gids = cit->second;
            } else {
                build_curve_chunks(curves, vcounts, ppath, cache_key, mat_id,
                                   resolved_mat.is_ri_surface, chunk_gids);
                curve_proto_cache.emplace(cache_key, chunk_gids);
            }

            if (!chunk_gids.empty()) {
                reconcile_non_pi_curves_hash.add("curve", ppath);
                std::uint32_t inst_vis_mask = contract::all_ray_visibility;
                bool inst_caster = false;
                bool inst_receiver = false;
                resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);
                const Mat4f world_core = usd_transform_to_core(
                    session._space,
                    mat4d_to_core_mat4f(
                        sample.world(xform_cache, prim)));
                for (std::size_t k = 0u; k < chunk_gids.size(); ++k) {
                    contract::InstanceDesc inst;
                    inst.name = (chunk_gids.size() > 1u)
                                    ? (prim.GetName().GetString() + "#c" + std::to_string(k))
                                    : prim.GetName().GetString();
                    inst.geometry = chunk_gids[k];
                    inst.transform = world_core;
                    inst.visibility_mask = inst_vis_mask;
                    inst.light_links = light_links.links(light_links.group(prim.GetPath()));
                    inst.is_caustics_caster = inst_caster;
                    inst.is_caustics_receiver = inst_receiver;
                    const contract::InstanceId iid{session._next_id++};
                    delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                    if (!options.reconcile_json_path.empty()) {
                        reconcile_curve_chunks[ppath].push_back(chunk_gids[k]);
                    }
                    session._instance_ids.try_emplace(
                        (chunk_gids.size() > 1u)
                            ? (ppath + "#c" + std::to_string(k))
                            : ppath,
                        iid);
                    ++out.stats.emitted_instances;
                }
            }
            continue;
        }

        if (prim.IsA<pxr::UsdVolVolume>()) {
            ++out.stats.logical_volumes;
            if (!options.include_volumes) {
                ++out.stats.skipped_volumes;
                it.PruneChildren();
                continue;
            }
            const pxr::UsdVolVolume usd_vol(prim);
            const auto resolved_mat = resolve_bound_material(prim);
            const auto volume_timer = profile.measure(profile.volume);
            const contract::MaterialId mat_id = resolved_mat.id;
            const pxr::GfMatrix4d vol_world_gf =
                sample.world(xform_cache, prim);
            const Mat4f local_to_core = usd_transform_to_core(
                session._space, mat4d_to_core_mat4f(vol_world_gf));

            std::vector<std::pair<std::string, std::filesystem::path>> vdb_fields;
            std::unordered_set<std::string> seen_field_names;
            auto try_add_field_prim = [&](const pxr::UsdPrim &fp,
                                          std::string fallback_name) {
                if (!fp) {
                    return;
                }
                pxr::SdfAssetPath asset_path;
                bool has_file = false;
                const pxr::UsdVolOpenVDBAsset vdb_schema(fp);
                if (vdb_schema.GetFilePathAttr() &&
                    sample.attribute(vdb_schema.GetFilePathAttr(), &asset_path)) {
                    has_file = true;
                } else if (const auto a1 = fp.GetAttribute(pxr::TfToken("inputs:filePath"));
                           a1 && sample.attribute(a1, &asset_path)) {
                    has_file = true;
                } else if (const auto a2 = fp.GetAttribute(pxr::TfToken("filePath"));
                           a2 && sample.attribute(a2, &asset_path)) {
                    has_file = true;
                }
                if (!has_file) {
                    return;
                }
                std::string fname = std::move(fallback_name);
                pxr::TfToken ftok;
                std::string fstr;
                if (vdb_schema.GetFieldNameAttr()) {
                    if (sample.attribute(vdb_schema.GetFieldNameAttr(), &ftok) &&
                        !ftok.IsEmpty()) {
                        fname = ftok.GetString();
                    } else if (sample.attribute(vdb_schema.GetFieldNameAttr(), &fstr) &&
                               !fstr.empty()) {
                        fname = fstr;
                    }
                }
                if (fname.empty()) {
                    fname = "density";
                }
                std::filesystem::path disk_path =
                    resolve_asset_disk_path(asset_path, stage_dir);
                if (disk_path.empty() || !std::filesystem::exists(disk_path)) {
                    out.diagnostics.push_back(
                        "Missing OpenVDB file for volume " + prim.GetPath().GetString() +
                        ": " + asset_path.GetAssetPath());
                    return;
                }
                if (seen_field_names.emplace(fname).second) {
                    vdb_fields.emplace_back(std::move(fname), std::move(disk_path));
                }
            };

            for (const auto &[rel_name, target_path] : usd_vol.GetFieldPaths()) {
                try_add_field_prim(
                    stage->GetPrimAtPath(target_path), rel_name.GetString());
            }
            for (const pxr::UsdPrim &child : prim.GetChildren()) {
                if (child.IsA<pxr::UsdVolOpenVDBAsset>()) {
                    try_add_field_prim(child, child.GetName().GetString());
                }
            }

            std::vector<contract::VolumeGridDesc> loaded_grids;
            for (const auto &[fname, disk_path] : vdb_fields) {
                contract::VolumeGridDesc grid;
                std::uint64_t active_vox = 0ull;
                float peak_dens = 0.0f;
                std::string vdb_err;
                if (!read_openvdb_dense_float32(
                        disk_path, fname, local_to_core, session._space.meters_per_unit,
                        options.volume_grid_max_dim, grid, &active_vox, &peak_dens, &vdb_err)) {
                    out.diagnostics.push_back(
                        "Failed reading OpenVDB volume " + prim.GetPath().GetString() +
                        ": " + vdb_err);
                    if (options.volume_grid_max_dim == 0u) {
                        out.ok = false;
                        return false;
                    }
                    continue;
                }
                std::uint32_t gdims[3]{};
                if (grid.payload.size() >= 12u) {
                    std::memcpy(gdims, grid.payload.data(), 12u);
                }
                std::cout << "[Vol] Loaded UsdVolVolume " << prim.GetPath().GetString()
                          << ": grid=" << grid.name
                          << " dims=(" << gdims[0] << "," << gdims[1] << "," << gdims[2] << ")"
                          << " active_vox=" << active_vox
                          << " bounds=[(" << grid.bounds_min.x << "," << grid.bounds_min.y << ","
                          << grid.bounds_min.z << ")..(" << grid.bounds_max.x << ","
                          << grid.bounds_max.y << "," << grid.bounds_max.z << ")]"
                          << " max_density=" << peak_dens << "/m\n";
                loaded_grids.push_back(std::move(grid));
            }

            if (loaded_grids.empty()) {
                ++out.stats.skipped_volumes;
                it.PruneChildren();
                continue;
            }

            Vec3f bmin = loaded_grids[0].bounds_min;
            Vec3f bmax = loaded_grids[0].bounds_max;
            for (std::size_t gi = 1u; gi < loaded_grids.size(); ++gi) {
                bmin.x = std::min(bmin.x, loaded_grids[gi].bounds_min.x);
                bmin.y = std::min(bmin.y, loaded_grids[gi].bounds_min.y);
                bmin.z = std::min(bmin.z, loaded_grids[gi].bounds_min.z);
                bmax.x = std::max(bmax.x, loaded_grids[gi].bounds_max.x);
                bmax.y = std::max(bmax.y, loaded_grids[gi].bounds_max.y);
                bmax.z = std::max(bmax.z, loaded_grids[gi].bounds_max.z);
            }

            contract::TriangleMeshDesc vol_mesh;
            vol_mesh.name = prim.GetPath().GetString();
            vol_mesh.positions = {
                {bmin.x, bmin.y, bmin.z},
                {bmax.x, bmin.y, bmin.z},
                {bmax.x, bmax.y, bmin.z},
                {bmin.x, bmax.y, bmin.z},
                {bmin.x, bmin.y, bmax.z},
                {bmax.x, bmin.y, bmax.z},
                {bmax.x, bmax.y, bmax.z},
                {bmin.x, bmax.y, bmax.z}};
            vol_mesh.triangles = {
                {0u, 3u, 2u}, {0u, 2u, 1u},
                {4u, 5u, 6u}, {4u, 6u, 7u},
                {0u, 1u, 5u}, {0u, 5u, 4u},
                {1u, 2u, 6u}, {1u, 6u, 5u},
                {2u, 3u, 7u}, {2u, 7u, 6u},
                {3u, 0u, 4u}, {3u, 4u, 7u}};
            vol_mesh.material_slots = {mat_id};
            vol_mesh.triangle_material_slots.assign(vol_mesh.triangles.size(), 0u);
            vol_mesh.triangle_smooth.assign(vol_mesh.triangles.size(), 0u);
            vol_mesh.volume_grids = std::move(loaded_grids);

            const std::uint64_t ntris = vol_mesh.triangles.size();
            out.stats.logical_triangles += ntris;
            out.stats.emitted_triangles += ntris;

            const contract::GeometryId gid{session._next_id++};
            delta.emplace<contract::UpsertGeometry>(gid, std::move(vol_mesh));
            session._geometry_ids.try_emplace(prim.GetPath().GetString(), gid);
            ++out.stats.emitted_geometries;

            std::uint32_t inst_vis_mask = contract::all_ray_visibility;
            bool inst_caster = false;
            bool inst_receiver = false;
            resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);

            contract::InstanceDesc inst;
            inst.name = prim.GetName().GetString();
            inst.geometry = gid;
            inst.transform = Mat4f{};
            inst.visibility_mask = inst_vis_mask;
            inst.light_links = light_links.links(light_links.group(prim.GetPath()));
            inst.is_caustics_caster = inst_caster;
            inst.is_caustics_receiver = inst_receiver;
            const contract::InstanceId iid{session._next_id++};
            delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
            session._instance_ids.try_emplace(prim.GetPath().GetString(), iid);
            ++out.stats.emitted_instances;
            reconcile_volumes_hash.add("vol", prim.GetPath().GetString());

            it.PruneChildren();
            continue;
        }

        if (prim.IsA<pxr::UsdGeomCamera>()) {
            auto cam = evaluate_usd_camera_desc(
                sample, xform_cache, prim, session._space, options, effective_enable_dof,
                &out.diagnostics);
            if (!cam) { return false; }
            const contract::CameraId cid{session._next_id++};
            const std::string ppath = prim.GetPath().GetString();
            delta.emplace<contract::UpsertCamera>(cid, std::move(*cam));
            session._camera_ids.emplace(ppath, cid);
            ++out.stats.emitted_cameras;
            if (!first_camera) {
                first_camera = cid;
            }
            if (!options.camera_name.empty() &&
                (prim.GetName().GetString() == options.camera_name ||
                 ppath == options.camera_name)) {
                preferred_camera = cid;
            }
            continue;
        }

        if (is_dome_light(prim)) {
            const pxr::UsdLuxLightAPI dome(prim);
            pxr::GfVec3f col(1.0f, 1.0f, 1.0f);
            float intensity = 1.0f;
            float exposure = 0.0f;
            sample.attribute(dome.GetColorAttr(), &col);
            apply_usd_lux_color_temperature(sample, prim, dome, col);
            sample.attribute(dome.GetIntensityAttr(), &intensity);
            sample.attribute(dome.GetExposureAttr(), &exposure);
            pxr::SdfAssetPath tex_asset;
            std::optional<contract::ImageId> env_img;
            bool is_srgb = false;
            if (sample.attribute(prim.GetAttribute(pxr::TfToken("inputs:texture:file")), &tex_asset)) {
                const auto disk_p = resolve_asset_disk_path(tex_asset, stage_dir);
                if (!disk_p.empty()) {
                    const auto ext = to_lower_ascii(disk_p.extension().string());
                    is_srgb = (ext == ".png" || ext == ".jpg" || ext == ".jpeg" ||
                               ext == ".tga" || ext == ".bmp");
                    env_img = resolve_image_asset_impl(
                        disk_p.string(),
                        is_srgb ? contract::ImageColorSpace::srgb
                                : contract::ImageColorSpace::data,
                        true);
                }
            }
            const Mat4f world_usd = mat4d_to_core_mat4f(
                sample.world(xform_cache, prim));
            const auto lt = usd_light_transform_to_core(session._space, world_usd);
            // The light transform already includes the stage basis. Its transpose
            // maps a core ray to light-local USD coordinates, independent of upAxis.
            Mat4f inv_rot{};
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    inv_rot.elements[static_cast<std::size_t>(c * 4 + r)] =
                        lt.transform.elements[static_cast<std::size_t>(r * 4 + c)];
                }
            }
            // UsdLuxDomeLight has a fixed +Y pole, even on Z-up stages, unless
            // authored as DomeLight_1 or a Houdini/Karma dome carrying HoudiniViewportGuideAPI.
            static const pxr::TfToken kHoudiniGuideSchema("HoudiniViewportGuideAPI");
            static const pxr::TfToken kApiSchemasKey("apiSchemas");
            const auto applied_schemas = prim.GetAppliedSchemas();
            bool houdini_dome_guide = std::find(
                applied_schemas.begin(), applied_schemas.end(),
                kHoudiniGuideSchema) != applied_schemas.end();
            if (!houdini_dome_guide) {
                pxr::SdfTokenListOp api_schemas_op;
                if (prim.GetMetadata(kApiSchemasKey, &api_schemas_op)) {
                    std::vector<pxr::TfToken> composed_apis;
                    api_schemas_op.ApplyOperations(&composed_apis);
                    houdini_dome_guide = std::find(
                        composed_apis.begin(), composed_apis.end(),
                        kHoudiniGuideSchema) != composed_apis.end();
                }
            }
            bool z_pole = false;
            if (!prim.IsA<pxr::UsdLuxDomeLight>() || houdini_dome_guide) {
                pxr::TfToken pole("scene");
                sample.attribute(prim.GetAttribute(pxr::TfToken("poleAxis")), &pole);
                z_pole = pole == "Z" || (pole == "scene" && session._space.up_axis == UsdUpAxis::z);
            }
            // Convert to Cycles' (longitude zero, east, north) axes. In USD
            // these are (+Z, +X, +Y) or, with a Z pole, (-Y, +X, +Z).
            Mat4f to_environment{};
            to_environment.elements = {
                0.0f, 1.0f, 0.0f, 0.0f,
                z_pole ? -1.0f : 0.0f, 0.0f, z_pole ? 0.0f : 1.0f, 0.0f,
                z_pole ? 0.0f : 1.0f, 0.0f, z_pole ? 1.0f : 0.0f, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f};
            const Mat4f m_env = multiply_mat4(to_environment, inv_rot);
            const Vec3f euler = extract_euler_xyz_from_mat4(m_env);

            bool excludes_root = false;
            if (!root_path_str.empty()) {
                if (const auto col_api = pxr::UsdCollectionAPI::Get(
                        prim, pxr::TfToken("lightLink"))) {
                    pxr::SdfPathVector exc;
                    col_api.GetExcludesRel().GetTargets(&exc);
                    for (const auto &ep : exc) {
                        if (ep.GetString() == root_path_str) {
                            excludes_root = true;
                            break;
                        }
                    }
                }
            }

            DomeLightRecord rec;
            rec.name = prim.GetName().GetString();
            rec.prim_path = prim.GetPath().GetString();
            rec.color = {col[0], col[1], col[2]};
            rec.strength = intensity * std::exp2(exposure);
            rec.image = env_img;
            rec.is_srgb = is_srgb;
            rec.rotation_rad = euler;
            const auto rays = ray_visibility.resolve(sample, prim);
            rec.cam_vis = rays.primary ? rays.primary : render_light_geometry(sample, prim);
            rec.lighting.visibility_mask = rays.resolved(rec.camera_visible());
            sample.attribute(dome.GetDiffuseAttr(), &rec.lighting.diffuse);
            sample.attribute(dome.GetSpecularAttr(), &rec.lighting.specular);
            if (const auto shadow = prim.GetAttribute(pxr::TfToken("inputs:shadow:enable"))) {
                sample.attribute(shadow, &rec.lighting.cast_shadow);
            }
            rec.excludes_root = excludes_root;
            domes.push_back(std::move(rec));
            continue;
        }

        if (prim.IsA<pxr::UsdLuxRectLight>() ||
            prim.IsA<pxr::UsdLuxDiskLight>() ||
            prim.IsA<pxr::UsdLuxSphereLight>() ||
            prim.IsA<pxr::UsdLuxCylinderLight>() ||
            prim.IsA<pxr::UsdLuxDistantLight>()) {
            const std::string lname = prim.GetName().GetString();
            const std::string ppath = prim.GetPath().GetString();
            if (!disable_light_tokens.empty()) {
                const std::string lname_lo = to_lower_ascii(lname);
                bool disabled = false;
                for (const auto &dtok : disable_light_tokens) {
                    if (!dtok.empty() &&
                        lname_lo.find(to_lower_ascii(dtok)) != std::string::npos) {
                        disabled = true;
                        break;
                    }
                }
                if (disabled) {
                    continue;
                }
            }
            bool is_caustics_light = false;
            if (!caustics_light_tokens.empty()) {
                if (caustics_lights_all) {
                    is_caustics_light = true;
                } else {
                    const std::string lname_lo = to_lower_ascii(lname);
                    for (const auto &ctok : caustics_light_tokens) {
                        if (lname_lo == to_lower_ascii(ctok)) {
                            is_caustics_light = true;
                            break;
                        }
                    }
                }
            }
            bool photon_only = false;
            if (!photon_only_matches.empty()) {
                for (const auto &key : {lname, ppath}) {
                    const auto match = photon_only_matches.find(key);
                    if (match == photon_only_matches.end()) { continue; }
                    ++match->second;
                    photon_only = true;
                }
            }
            auto opt_light = evaluate_usd_analytic_light(
                sample, xform_cache, prim, session._space, options, ray_visibility,
                is_caustics_light, photon_only, &out.diagnostics);
            if (!opt_light) {
                continue;
            }
            const contract::LightId lid{session._next_id++};
            delta.emplace<contract::UpsertLight>(lid, std::move(*opt_light));
            session._light_ids.emplace(ppath, lid);
            if (options.retain_stage_for_animation) {
                emitted_lights_for_anim.push_back(AnimatedLightEntry{
                    .prim_path = prim.GetPath(),
                    .id = lid,
                    .is_caustics_light = is_caustics_light,
                    .photon_only = photon_only});
            }
            ++out.stats.emitted_lights;
            continue;
        }

        if (prim.IsA<pxr::UsdGeomMesh>()) {
            const pxr::UsdGeomMesh mesh_schema(prim);
            const auto resolved_mat = resolve_bound_material(prim, prepared_mesh(prim));
            const auto bindings = resolve_face_bindings(prim, resolved_mat);
            const contract::MaterialId mat_id = resolved_mat.id;
            const pxr::GfMatrix4d prim_world_gf =
                sample.world(xform_cache, prim);
            const Mat4f world_usd = mat4d_to_core_mat4f(prim_world_gf);
            const Mat4f world_core = usd_transform_to_core(session._space, world_usd);
            std::uint32_t inst_vis_mask = contract::all_ray_visibility;
            bool inst_caster = false;
            bool inst_receiver = false;
            resolve_inst_flags(prim, inst_vis_mask, inst_caster, inst_receiver);

            const auto convert_merged_mesh = [&](const Mat4f &bake, ProtoGroup *group = nullptr,
                                                 const pxr::UsdPrim &proto = {},
                                                 const std::string &key = {}) {
                if (parallel_meshes && independent_domain(mat_id, bindings, resolved_mat.disp)) {
                    pxr::VtIntArray indices;
                    if (sample.attribute(mesh_schema.GetFaceVertexIndicesAttr(), &indices) &&
                        !indices.empty() && indices.size() <= max_batch_corners) {
                        if (pending_meshes.size() == mesh_batch_size ||
                            pending_corners + indices.size() > max_batch_corners) {
                            flush_meshes();
                        }
                        pending_meshes.push_back({group, prim, proto, key, bake, world_core,
                                                  mat_id, bindings, inst_vis_mask, inst_caster, inst_receiver});
                        pending_corners += indices.size();
                        return;
                    }
                }
                flush_meshes();
                contract::TriangleMeshDesc mesh;
                if (!convert_mesh_data(
                        mesh_schema, &bake, world_core, mat_id, resolved_mat.disp, bindings, mesh)) {
                    return;
                }
                if (group) {
                    append_prototype(*group, prim, proto, key, mesh);
                } else {
                    append_static(prim, mat_id, inst_vis_mask, inst_caster, inst_receiver, std::move(mesh));
                }
            };
            // A volume stack distinguishes closed objects even when they share
            // a material. Merging them into one instance loses the identity
            // needed for exit events and for matching eye and light media.
            const bool volume_boundary = volume_materials.contains(mat_id.value) ||
                std::any_of(bindings.begin(), bindings.end(), [&](const auto &binding) {
                    return volume_materials.contains(binding.material.value);
                });
            const bool can_pre_subdiv_dedup =
                options.share_identical_meshes &&
                !prim.IsInstanceProxy() &&
                !volume_boundary &&
                !(options.enable_displacement && resolved_mat.disp.enabled);
            if (can_pre_subdiv_dedup) {
                RawCageKey cand;
                if (!read_raw_cage(mesh_schema, mat_id, bindings, cand)) {
                    continue;
                }
                const std::uint64_t h = hash_raw_cage(cand);
                auto &cands = pre_subdiv_buckets[h];
                std::optional<std::size_t> found;
                for (const std::size_t gi : cands) {
                    if (raw_cage_equal(pre_subdiv_groups[gi].key, cand)) {
                        found = gi;
                        break;
                    }
                }
                const float occ_scale = max_axis_scale(world_core);
                const contract::GeometryId reserved_gid{session._next_id++};
                const contract::InstanceId reserved_iid{session._next_id++};
                PreSubdivOccurrence occ{
                    .prim = prim,
                    .prim_path = prim.GetPath().GetString(),
                    .name = prim.GetName().GetString(),
                    .iid = reserved_iid,
                    .visibility_mask = inst_vis_mask,
                    .light_links = light_links.links(light_links.group(prim.GetPath())),
                    .is_caustics_caster = inst_caster,
                    .is_caustics_receiver = inst_receiver};
                if (found) {
                    auto &grp = pre_subdiv_groups[*found];
                    grp.placements.push_back(world_core);
                    grp.occurrences.push_back(std::move(occ));
                    if (occ_scale > grp.max_scale) {
                        grp.max_scale = occ_scale;
                        grp.largest_world_core = world_core;
                    }
                } else {
                    const std::size_t gi = pre_subdiv_groups.size();
                    PreSubdivGroup grp;
                    grp.key = std::move(cand);
                    grp.first_mesh = mesh_schema;
                    grp.gid = reserved_gid;
                    grp.mat_id = mat_id;
                    grp.disp_spec = resolved_mat.disp;
                    grp.bindings = bindings;
                    grp.largest_world_core = world_core;
                    grp.max_scale = occ_scale;
                    grp.placements.push_back(world_core);
                    grp.occurrences.push_back(std::move(occ));
                    pre_subdiv_groups.push_back(std::move(grp));
                    cands.push_back(gi);
                }
                continue;
            }
            const bool anim_unmerged =
                options.retain_stage_for_animation &&
                world_transform_might_be_time_varying(prim);
            if (!options.merge_static_meshes || volume_boundary || anim_unmerged) {
                std::string proto_key = prim.GetPath().GetString();
                if (prim.IsInstanceProxy()) {
                    if (const auto proto_prim = prim.GetPrimInPrototype();
                        proto_prim) {
                        proto_key = proto_prim.GetPath().GetString() + uv_key(mat_id, bindings);
                        if (!bindings.empty()) {
                            proto_key += "|m=" + std::to_string(mat_id.value);
                            for (const auto &binding : bindings) {
                                proto_key += "," + std::to_string(binding.material.value);
                            }
                        }
                    }
                }
                contract::GeometryId gid{};
                std::uint64_t mesh_tris = 0u;
                if (const auto git = prototype_geometries.find(proto_key);
                    git != prototype_geometries.end()) {
                    gid = git->second;
                } else {
                    contract::TriangleMeshDesc mesh;
                    mesh.name = prim.GetName().GetString();
                    if (!convert_mesh_data(
                            mesh_schema, nullptr, world_core, mat_id, resolved_mat.disp, bindings, mesh)) {
                        continue;
                    }
                    mesh_tris = mesh.triangles.size();
                    out.stats.logical_triangles += mesh_tris;
                    gid = contract::GeometryId{session._next_id++};
                    std::optional<contract::GeometryId> shared;
                    if (options.share_identical_meshes && !prim.IsInstanceProxy() &&
                        !volume_boundary && !(options.enable_displacement && resolved_mat.disp.enabled)) {
                        shared = static_meshes.find_or_record(delta, mesh);
                    }
                    if (shared) {
                        gid = *shared;
                    } else {
                        out.stats.emitted_triangles += mesh_tris;
                        delta.emplace<contract::UpsertGeometry>(gid, std::move(mesh));
                        ++out.stats.emitted_geometries;
                    }
                    session._geometry_ids.try_emplace(proto_key, gid);
                    prototype_geometries.emplace(proto_key, gid);
                }
                ++out.stats.logical_meshes;
                reconcile_non_pi_meshes_hash.add("mesh", prim.GetPath().GetString());

                contract::InstanceDesc inst;
                inst.name = prim.GetName().GetString();
                inst.geometry = gid;
                inst.transform = world_core;
                inst.visibility_mask = inst_vis_mask;
                inst.light_links = light_links.links(light_links.group(prim.GetPath()));
                inst.is_caustics_caster = inst_caster;
                inst.is_caustics_receiver = inst_receiver;
                if (prim.IsInstanceProxy() && bindings.empty()) {
                    inst.material_overrides = {mat_id};
                }
                const contract::InstanceId iid{session._next_id++};
                delta.emplace<contract::UpsertInstance>(iid, std::move(inst));
                session._instance_ids.emplace(prim.GetPath().GetString(), iid);
                ++out.stats.emitted_instances;
            } else if (prim.IsInstanceProxy()) {
                pxr::UsdPrim anc = prim.GetParent();
                while (anc && !anc.IsInstance()) {
                    anc = anc.GetParent();
                }
                pxr::UsdPrim proto = anc ? anc.GetPrototype() : pxr::UsdPrim();
                double det = 0.0;
                pxr::GfMatrix4d inst_inv(1.0);
                pxr::GfMatrix4d inst_world_gf(1.0);
                if (anc && proto) {
                    inst_world_gf = sample.world(xform_cache, anc);
                    inst_inv = inst_world_gf.GetInverse(&det);
                }
                if (!anc || !proto || std::abs(det) <= 1.0e-18) {
                    convert_merged_mesh(world_core);
                    continue;
                }

                const auto proto_prim = prim.GetPrimInPrototype();
                const bool separate = proto_prim && split_proxy_meshes.contains(proto_prim.GetPath());
                const std::string proto_key =
                    (separate ? proto_prim : proto).GetPath().GetString() +
                    (separate ? uv_key(mat_id, bindings) : std::string{});
                const std::string inst_root_path =
                    (separate ? prim : anc).GetPath().GetString();
                const std::string sub_key =
                    proto_prim ? proto_prim.GetPath().GetString()
                               : prim.GetPath().GetString();

                auto [pg_it, pg_inserted] =
                    proto_groups.try_emplace(proto_key);
                ProtoGroup &pg = pg_it->second;
                if (pg_inserted) {
                    pg.proto_key = proto_key;
                    prototype_order.push_back(&pg);
                }

                std::size_t inst_idx = 0u;
                if (const auto iit = pg.instance_index_by_path.find(inst_root_path);
                    iit != pg.instance_index_by_path.end()) {
                    inst_idx = iit->second;
                } else {
                    inst_idx = pg.instances.size();
                    pg.instance_index_by_path.emplace(inst_root_path, inst_idx);
                    pg.instances.push_back(ProtoInstanceRec{
                        .inst_root_path = inst_root_path,
                        .world_core = usd_transform_to_core(
                            session._space, mat4d_to_core_mat4f(inst_world_gf)),
                        .visibility_mask = inst_vis_mask,
                        .is_caustics_caster = inst_caster,
                        .is_caustics_receiver = inst_receiver,
                        .bucket_slot_overrides = {}});
                }

                // A later placement reads the first one's sub-mesh slots.
                if (inst_idx != 0u && !pending_meshes.empty() &&
                    std::any_of(pending_meshes.begin(), pending_meshes.end(),
                                [&](const PendingMesh &p) { return p.group == &pg; })) {
                    flush_meshes();
                }
                if (inst_idx == 0u) {
                    const pxr::GfMatrix4d rel_gf = prim_world_gf * inst_inv;
                    const Mat4f rel_mat = mat4d_to_core_mat4f(rel_gf);
                    convert_merged_mesh(rel_mat, &pg, proto, sub_key);
                } else {
                    if (const auto sit = pg.sub_mesh_slots.find(sub_key);
                        sit != pg.sub_mesh_slots.end()) {
                        const ProtoSubSlot &ss = sit->second;
                        ++out.stats.logical_meshes;
                        out.stats.logical_triangles += ss.tri_count;
                        reconcile_non_pi_meshes_hash.add("mesh", prim.GetPath().GetString());
                        if (ss.slot_count != 1u + bindings.size()) {
                            subset_error(prim, "prototype subset count changed");
                            continue;
                        }
                        const auto &defaults = pg.buckets[ss.bucket_idx].default_material_slots;
                        for (std::uint32_t k = 0; k < ss.slot_count; ++k) {
                            const auto material = k ? bindings[k - 1u].material : mat_id;
                            const auto slot = ss.slot_idx + k;
                            if (material != defaults[slot]) {
                                pg.instances[inst_idx].bucket_slot_overrides[ss.bucket_idx][slot] = material;
                            }
                        }
                    } else {
                        convert_merged_mesh(world_core);
                    }
                }
            } else {
                convert_merged_mesh(world_core);
            }
        }
    }

    flush_meshes();
    // The read-ahead iterators belong to the local stage range.
    reset_material_batch();
    return true;
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
