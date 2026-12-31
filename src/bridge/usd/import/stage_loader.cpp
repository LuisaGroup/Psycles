#include "stage_import.h"

namespace psycles::adapter::usd {

#ifdef PSYCLES_HAS_OPENUSD
using namespace stage_detail;
#endif

UsdLoadResult UsdSceneSession::load_usd_file(
    const std::filesystem::path &usd_path,
    const UsdLoadOptions &options) {
    UsdLoadResult out;
#ifndef PSYCLES_HAS_OPENUSD
    (void)usd_path;
    (void)options;
    out.diagnostics.push_back(
        "OpenUSD (pxr) support was not enabled at build time; cannot load '" +
        usd_path.string() + "'");
    return out;
#else
    if (options.time_code && !std::isfinite(*options.time_code)) {
        out.diagnostics.push_back("Non-finite USD frame");
        return out;
    }
    const UsdSample sample{options.time_code};
    const auto t_start = std::chrono::steady_clock::now();
    UsdLoadProfile profile{t_start};

    if (options.debug_material_color.has_value() != !options.debug_material_match.empty()) {
        out.diagnostics.push_back(
            "Debug material override requires both a color and a prim or material path substring");
        return out;
    }
    if (is_apple_double(usd_path)) {
        out.diagnostics.push_back(
            "Refusing AppleDouble metadata file '" + usd_path.string() + "'");
        return out;
    }
    if (!std::filesystem::exists(usd_path)) {
        out.diagnostics.push_back(
            "USD file does not exist: '" + usd_path.string() + "'");
        return out;
    }

    const pxr::UsdStage::InitialLoadSet load_set =
        options.load_payloads ? pxr::UsdStage::LoadAll
                              : pxr::UsdStage::LoadNone;
    const auto stage = pxr::UsdStage::Open(usd_path.string(), load_set);
    profile.finish("stage_open");
    if (!stage) {
        out.diagnostics.push_back(
            "OpenUSD failed to open stage '" + usd_path.string() + "'");
        return out;
    }

    _timing = UsdStageTiming{
        .has_time_range = stage->HasAuthoredTimeCodeRange(),
        .start_time_code = stage->GetStartTimeCode(),
        .end_time_code = stage->GetEndTimeCode(),
        .time_codes_per_second = stage->GetTimeCodesPerSecond(),
        .frames_per_second = stage->GetFramesPerSecond()};
    out.timing = _timing;

    const RenderPurposes purposes{stage};
    bool stage_enable_dof = true;
    {
        pxr::UsdPrim settings_prim;
        if (const auto rs = pxr::UsdRenderSettings::GetStageRenderSettings(stage)) {
            settings_prim = rs.GetPrim();
        } else {
            settings_prim = stage->GetPrimAtPath(pxr::SdfPath("/Render/rendersettings"));
        }
        if (settings_prim) {
            if (const auto dof_attr = settings_prim.GetAttribute(pxr::TfToken("karma:global:enable_dof"));
                dof_attr && dof_attr.HasValue()) {
                bool val = true;
                if (sample.attribute(dof_attr, &val)) {
                    stage_enable_dof = val;
                }
            }
        }
    }
    const bool effective_enable_dof = options.explicit_depth_of_field
        ? options.enable_depth_of_field
        : (options.enable_depth_of_field && stage_enable_dof);
    const std::filesystem::path stage_dir = usd_path.parent_path();

    _database = scene::SceneDatabase{};
    _retained_openusd.reset();
    _timing = {};
    _material_ids.clear();
    _image_ids.clear();
    _geometry_ids.clear();
    _instance_ids.clear();
    _light_ids.clear();
    _camera_ids.clear();
    _next_id = 1u;

    _space = {};
    _space.up_axis =
        (pxr::UsdGeomGetStageUpAxis(stage) == pxr::UsdGeomTokens->z)
            ? UsdUpAxis::z
            : UsdUpAxis::y;
    const double mpu = pxr::UsdGeomGetStageMetersPerUnit(stage);
    _space.meters_per_unit =
        (mpu > 0.0) ? static_cast<float>(mpu) : 1.0f;
    out.space = _space;

    auto root_prim = stage->GetDefaultPrim();
    if (!root_prim) {
        for (const auto &child : stage->GetPseudoRoot().GetChildren()) {
            root_prim = child;
            break;
        }
    }
    const std::string root_path_str =
        root_prim ? root_prim.GetPath().GetString() : std::string{};
    StageImport importer{*this, options, usd_path, stage_dir, stage, sample, purposes,
                         effective_enable_dof, out, profile, t_start, root_path_str};
    const bool imported = importer.setup() && importer.traverse() &&
                          importer.flush_prototypes() && importer.expand_instances();
    // All material workers have joined. Publish the same counters in the
    // optional load profile and in the result returned to the session.
    const auto &assets = importer.shader_assets.current;
    out.stats.mdl = assets->mdl.stats();
    out.stats.material_x = assets->material_x.stats();
    out.ok = imported && importer.finish();
    if (out.ok) _shader_archive = assets;
    return out;
#endif
}

#ifdef PSYCLES_HAS_OPENUSD

auto UsdSceneSession::StageImport::has_all_token(const std::vector<std::string> &toks) -> bool {
    for (const auto &t : toks) {
        if (to_lower_ascii(t) == "all") return true;
    }
    return false;
}

auto UsdSceneSession::StageImport::resolve_inst_flags(const pxr::UsdPrim &prim,
        std::uint32_t &vis_mask,
        bool &is_caster,
        bool &is_receiver) -> void {
    vis_mask = ray_visibility.resolve(sample, prim).resolved();
    if (!no_shadow_tokens.empty() &&
        element_tokens_allow_prim(no_shadow_tokens, prim)) {
        vis_mask &= ~scene::visibility_bit(scene::RayVisibility::shadow);
    }
    is_caster = !caster_tokens.empty() &&
                (casters_all || element_tokens_allow_prim(caster_tokens, prim));
    is_receiver = !receiver_tokens.empty() &&
                  (receivers_all || element_tokens_allow_prim(receiver_tokens, prim));
}

auto UsdSceneSession::StageImport::authored_uniform_level(const pxr::UsdPrim &p) -> std::optional<int> {
    if (options.subdiv_level >= 0 || options.flat_cage || options.adaptive_subdivision) {
        return std::nullopt;
    }
    static const pxr::TfToken iterations{"arnold:subdiv_iterations"};
    static const pxr::TfToken type{"arnold:subdiv_type"};
    const pxr::UsdGeomPrimvarsAPI api{p};
    const auto attr = [&](const pxr::TfToken &name) {
        const auto pv = api.FindPrimvarWithInheritance(name);
        return pv && pv.GetInterpolation() == pxr::UsdGeomTokens->constant &&
                       !pv.IsIndexed() ? pv.GetAttr() : pxr::UsdAttribute{};
    };
    const auto count = attr(iterations);
    pxr::VtValue value;
    if (!count || !sample.attribute(count, &value)) return std::nullopt;
    int level = -1;
    if (value.IsHolding<unsigned char>()) level = value.UncheckedGet<unsigned char>();
    if (value.IsHolding<int>()) level = value.UncheckedGet<int>();
    if (level < 0 || level > 4) return std::nullopt;
    if (const auto scheme = attr(type)) {
        pxr::TfToken mode;
        if (sample.attribute(scheme, &mode)) {
            if (mode == pxr::UsdGeomTokens->none) return 0;
            if (mode != pxr::TfToken{"catclark"}) return std::nullopt;
        }
    }
    return level;
}

auto UsdSceneSession::StageImport::subdivision_policy(const pxr::UsdPrim &p) -> SubdivisionPolicy {
    SubdivisionPolicy result{options.adaptive_offscreen};
    result.uniform_level = authored_uniform_level(p);
    const pxr::UsdGeomPrimvarsAPI api{p};
    static const pxr::TfToken outside{"psycles:subdivision:offscreen"};
    static const pxr::TfToken minimum{"psycles:subdivision:minLevel"};
    if (const auto pv = api.FindPrimvarWithInheritance(outside); pv && pv.HasValue()) {
        pxr::TfToken mode;
        result.valid = pv.GetInterpolation() == pxr::UsdGeomTokens->constant &&
                       !pv.IsIndexed() && sample.attribute(pv.GetAttr(), &mode) &&
                       (mode == pxr::TfToken{"adaptive"} || mode == pxr::TfToken{"auto"});
        result.adaptive_outside = mode == pxr::TfToken{"adaptive"};
    }
    if (const auto pv = api.FindPrimvarWithInheritance(minimum); pv && pv.HasValue()) {
        // Limit to the largest power-of-two edge rate representable by
        // Bfr's signed facet and coordinate counts.
        result.valid = result.valid && pv.GetInterpolation() == pxr::UsdGeomTokens->constant &&
                       !pv.IsIndexed() && sample.attribute(pv.GetAttr(), &result.minimum_level) &&
                       result.minimum_level >= 0 && result.minimum_level <= 14;
    }
    return result;
}

bool UsdSceneSession::StageImport::setup() {
    delta.base_revision = session._database.snapshot().revision;
    for (std::size_t start = 0u; start < options.photon_only_lights.size();) {
        const auto end = options.photon_only_lights.find_first_of(",; \t", start);
        if (start != end) {
            photon_only_matches.emplace(options.photon_only_lights.substr(start, end - start), 0u);
        }
        if (end == std::string::npos) { break; }
        start = end + 1u;
    }
    if (!options.photon_only_lights.empty() && photon_only_matches.empty()) {
        out.diagnostics.emplace_back("Missing photon-only analytic light name or USD path");
        out.ok = false;
        return false;
    }
    if (options.adaptive_subdivision) {
#ifndef PSYCLES_USD_WITH_OPENSUBDIV
        out.diagnostics.emplace_back("Adaptive tessellation requires OpenSubdiv Bfr support");
        return false;
#endif
        if (!options.film_width || !options.film_height ||
            !(options.subdivision_pixel_error > 0.f && std::isfinite(options.subdivision_pixel_error)) ||
            options.flat_cage) {
            out.diagnostics.emplace_back("Adaptive tessellation requires a full film size, positive "
                                         "pixel error and a smooth surface");
            return false;
        }
    }
    if (options.include_point_instancers && options.use_authored_camera_model &&
        options.pi_cull_frustum_margin_deg >= 0.0f) {
        out.diagnostics.push_back("Skipping rectilinear frustum culling for authored camera models");
    }
    if (cull_pi || options.adaptive_subdivision ||
        (options.include_point_instancers && options.subdiv_level < 0)) {
        pxr::UsdGeomXformCache cam_xf_cache{sample.time()};
        pxr::UsdPrim chosen_cam;
        pxr::UsdPrim first_cam_prim;
        auto cam_range = pxr::UsdPrimRange::Stage(
            stage, pxr::UsdTraverseInstanceProxies());
        for (auto it = cam_range.begin(); it != cam_range.end(); ++it) {
            const pxr::UsdPrim p = *it;
            if (p.IsPseudoRoot()) {
                continue;
            }
            if (!p.IsActive()) {
                it.PruneChildren();
                continue;
            }
            if (p.IsA<pxr::UsdGeomImageable>() && !p.IsA<pxr::UsdGeomCamera>()) {
                const pxr::UsdGeomImageable img(p);
                pxr::TfToken vis_tok;
                if (sample.attribute(img.GetVisibilityAttr(), &vis_tok) &&
                    vis_tok == pxr::UsdGeomTokens->invisible) {
                    it.PruneChildren();
                    continue;
                }
            }
            if (p.IsA<pxr::UsdGeomCamera>()) {
                if (!first_cam_prim) {
                    first_cam_prim = p;
                }
                if (!options.camera_name.empty() &&
                    (p.GetName().GetString() == options.camera_name ||
                     p.GetPath().GetString() == options.camera_name)) {
                    chosen_cam = p;
                    break;
                }
            }
        }
        if (!chosen_cam) {
            chosen_cam = first_cam_prim;
        }
        if (chosen_cam) {
            const pxr::UsdGeomCamera usd_cam(chosen_cam);
            float focal_mm = 35.0f;
            float haperture = 36.0f;
            float vaperture = 20.25f;
            sample.attribute(usd_cam.GetFocalLengthAttr(), &focal_mm);
            sample.attribute(usd_cam.GetHorizontalApertureAttr(), &haperture);
            sample.attribute(usd_cam.GetVerticalApertureAttr(), &vaperture);
            detail::fit_camera_window(haperture, vaperture, options.camera_fit_aspect);
            const Mat4f cam_world = usd_camera_transform_to_core(
                session._space,
                mat4d_to_core_mat4f(
                    sample.world(cam_xf_cache, chosen_cam)));
            Mat4f w2c{};
            if (invert_mat4(cam_world, w2c)) {
                constexpr float kPiCull = 3.14159265358979323846f;
                const float margin_rad =
                    options.pi_cull_frustum_margin_deg * (kPiCull / 180.0f);
                const float max_half = 89.0f * (kPiCull / 180.0f);
                const float half_h = std::atan(
                    haperture / std::max(2.0f * focal_mm, 1.0e-5f));
                const float half_v = std::atan(
                    vaperture / std::max(2.0f * focal_mm, 1.0e-5f));
                const float clamped_h = std::clamp(half_h + margin_rad, 1.0e-4f, max_half);
                const float clamped_v = std::clamp(half_v + margin_rad, 1.0e-4f, max_half);
                // Gathering projection information must never enable instance culling.
                pi_culler.enabled = cull_pi;
                pxr::GfVec2f clip{0.01f, 1e6f};
                sample.attribute(usd_cam.GetClippingRangeAttr(), &clip);
                const float near_m = std::max(clip[0] * session._space.meters_per_unit, 1.e-5f);
                if (haperture > 0.f && vaperture > 0.f && focal_mm > 0.f) {
                    const float fw = options.film_width > 0u
                        ? static_cast<float>(options.film_width) : 1920.0f;
                    const float fh = options.film_height > 0u
                        ? static_cast<float>(options.film_height) : 1080.0f;
                    pi_cam_view.valid = true;
                    pi_cam_view.world_to_camera = w2c;
                    pi_cam_view.focal_pixels = std::max(
                        fw * focal_mm / haperture,
                        fh * focal_mm / vaperture);
                    pi_cam_view.near_clip = near_m;
                }
                if (options.adaptive_subdivision && haperture > 0.f && vaperture > 0.f &&
                    focal_mm > 0.f) {
                    const float x = haperture / (2.f * focal_mm);
                    const float y = vaperture / (2.f * focal_mm);
                    subdivision_view = {
                        w2c,
                        std::max(static_cast<float>(options.film_width) * focal_mm / haperture,
                                 static_cast<float>(options.film_height) * focal_mm / vaperture),
                        near_m,
                        1.f / std::sqrt(1.f + x*x + y*y)};
                    pxr::TfToken projection = pxr::UsdGeomTokens->perspective;
                    sample.attribute(usd_cam.GetProjectionAttr(), &projection);
                    if (projection == pxr::UsdGeomTokens->perspective && !options.use_authored_camera_model) {
                        // Cover the complete film, two filter pixels beyond each
                        // edge and every aperture origin at every focus distance.
                        scene::CameraDesc lens;
                        lens.projection = scene::CameraProjection::perspective;
                        if (effective_enable_dof) {
                            float stop{}, focus{};
                            sample.attribute(usd_cam.GetFStopAttr(), &stop);
                            sample.attribute(usd_cam.GetFocusDistanceAttr(), &focus);
                            detail::set_camera_focus(lens, session._space, focal_mm, stop, focus);
                        }
                        const float falloff = lens.focal_distance > 0.f
                            ? lens.aperture_radius / lens.focal_distance : 0.f;
                        subdivision_view.tan_x = x * (1.f + 4.f / options.film_width) + falloff;
                        subdivision_view.tan_y = y * (1.f + 4.f / options.film_height) + falloff;
                        subdivision_view.lens_radius = lens.aperture_radius;
                    }
                }
                pi_culler.world_to_cam = w2c;
                pi_culler.tan_hx = std::tan(clamped_h);
                pi_culler.tan_hy = std::tan(clamped_v);
                pi_culler.sec_x = std::sqrt(1.0f + pi_culler.tan_hx * pi_culler.tan_hx);
                pi_culler.sec_y = std::sqrt(1.0f + pi_culler.tan_hy * pi_culler.tan_hy);
            }
        }
    }

    if (options.adaptive_subdivision) {
        if (!(subdivision_view.focal_pixels > 0.f)) {
            out.diagnostics.emplace_back("Adaptive tessellation requires a valid camera");
            return false;
        }
        // Native instances share one evaluator result. Evaluate the error at
        // every occurrence, including occurrences outside the camera gate.
        pxr::UsdGeomXformCache transforms{sample.time()};
        for (const auto &p : pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies())) {
            if (!p.IsInstanceProxy() || !p.IsA<pxr::UsdGeomMesh>()) { continue; }
            if (const auto proto = p.GetPrimInPrototype()) {
                auto &group = subdivision_instances[proto.GetPath().GetString()];
                group.placements.push_back(
                    usd_transform_to_core(session._space, mat4d_to_core_mat4f(sample.world(transforms, p))));
                const auto policy = subdivision_policy(p);
                group.policy.adaptive_outside |= policy.adaptive_outside;
                group.policy.minimum_level = std::max(group.policy.minimum_level, policy.minimum_level);
                group.policy.valid &= policy.valid;
            }
        }
    }

    default_mat_id = scene::MaterialId{session._next_id++};
    {
        PbrMaterialParams default_pbr;
        default_pbr.name = "UsdDefault";
        default_pbr.base_color = {0.5f, 0.5f, 0.5f};
        default_pbr.roughness = 0.5f;
        auto default_mat = dmb.build_pbr(default_pbr);
        material_partition_eligible[default_mat_id.value] =
            is_material_partition_eligible(default_mat);
        delta.emplace<scene::UpsertMaterial>(
            default_mat_id, std::move(default_mat));
    }
    if (options.debug_material_color) {
        const scene::MaterialId dmid{session._next_id++};
        PbrMaterialParams dbg_pbr;
        dbg_pbr.name = "UsdDebugMaterial";
        dbg_pbr.base_color = *options.debug_material_color;
        dbg_pbr.roughness = 0.8f;
        auto dbg_mat = dmb.build_pbr(dbg_pbr);
        material_partition_eligible[dmid.value] =
            is_material_partition_eligible(dbg_mat);
        delta.emplace<scene::UpsertMaterial>(dmid, std::move(dbg_mat));
        debug_mat_id = dmid;
    }
    if (options.merge_static_meshes) {
        struct ProxyBindings {
            bool multi_uv{};
            std::vector<pxr::SdfPath> materials;
        };
        std::map<pxr::SdfPath, ProxyBindings> proxies;
        for (const auto &p : pxr::UsdPrimRange::Stage(stage, pxr::UsdTraverseInstanceProxies())) {
            if (!p.IsInstanceProxy() || !p.IsA<pxr::UsdGeomMesh>()) { continue; }
            // A material outside the instance can request a different set
            // on a later copy. Detect this before merging sibling meshes.
            const auto path = p.GetPrimInPrototype().GetPath();
            auto [entry, first] = proxies.try_emplace(path);
            auto &state = entry->second;
            if (first) {
                for (const auto &pv : pxr::UsdGeomPrimvarsAPI(p).GetPrimvars()) {
                    if ((pv.GetTypeName() == pxr::SdfValueTypeNames->TexCoord2fArray ||
                         pv.GetTypeName() == pxr::SdfValueTypeNames->Float2Array) &&
                        pv.GetPrimvarName() != pxr::TfToken("st") && pv.HasAuthoredValue()) {
                        state.multi_uv = true;
                        break;
                    }
                }
            }
            if (state.multi_uv && !split_proxy_meshes.contains(path)) {
                std::vector<pxr::SdfPath> materials;
                const auto add_binding = [&](const pxr::UsdPrim &prim) {
                    const auto material = bind_material(prim).GetPrim();
                    materials.push_back(material && material.IsInstanceProxy()
                        ? material.GetPrimInPrototype().GetPath()
                        : material ? material.GetPath() : pxr::SdfPath{});
                };
                add_binding(p);
                for (const auto &subset : pxr::UsdShadeMaterialBindingAPI(p).GetMaterialBindSubsets()) {
                    add_binding(subset.GetPrim());
                }
                if (first) state.materials = std::move(materials);
                else if (state.materials != materials) split_proxy_meshes.emplace(path);
            }
            auto root = p.GetParent();
            while (root && !root.IsInstance()) { root = root.GetParent(); }
            if (root && (light_links.group(p.GetPath()) != light_links.group(root.GetPath()) ||
                         ray_visibility.resolve(sample, p).resolved() !=
                             ray_visibility.resolve(sample, root).resolved())) {
                split_proxy_meshes.emplace(path);
            }
        }
    }
#ifdef PSYCLES_HAS_PTEX
    if (options.enable_displacement) {
        disp_ptex_cache_guard.ptr =
            Ptex::PtexCache::create(32, 128ull * 1024ull * 1024ull, false);
    }
#endif
    if (parallel_meshes) { pending_meshes.reserve(mesh_batch_size); }
    return true;
}

bool UsdSceneSession::StageImport::finish() {
    base_networks.clear();
    profile.finish("instances_finalize");
    std::string lighting_dome;
    // Emit dual or single DomeLight world shader.
    if (!domes.empty()) {
        const DomeLightRecord *env_dome = nullptr;
        const DomeLightRecord *cam_dome = nullptr;
        // Camera visibility and root light linking are independent. Reserve
        // each restricted dome's allowed role before using shared domes.
        for (const auto &d : domes) {
            if (!d.camera_visible()) {
                if (!d.excludes_root && !env_dome) { env_dome = &d; }
            } else if (d.excludes_root) {
                if (!cam_dome || !cam_dome->excludes_root) { cam_dome = &d; }
            } else if (d.cam_vis && !cam_dome) {
                cam_dome = &d;
            }
        }
        for (const auto &d : domes) {
            if (!d.camera_visible() || d.excludes_root || &d == cam_dome) { continue; }
            if (!env_dome) {
                env_dome = &d;
            } else if (!cam_dome) {
                cam_dome = &d;
            }
        }
        if (!cam_dome && env_dome && env_dome->camera_visible()) { cam_dome = env_dome; }
        if (!env_dome && cam_dome && !cam_dome->excludes_root) { env_dome = cam_dome; }

        const auto background = [](const DomeLightRecord *d) -> BackgroundMaterialParams {
            if (!d) { return {.color = {}, .strength = 0.0f}; }
            return {.name = d->name,
                    .color = d->color,
                    .strength = d->strength,
                    .environment_image = d->image,
                    .environment_is_srgb = d->is_srgb,
                    .environment_rotation_rad = d->rotation_rad};
        };
        const scene::MaterialId wid{session._next_id++};
        if (env_dome) { lighting_dome = env_dome->prim_path; }
        const auto env = background(env_dome);
        delta.emplace<scene::UpsertMaterial>(
            wid, env_dome == cam_dome ? dmb.build_background(env)
                                      : dmb.build_dual_background(env, background(cam_dome)));
        // Camera visibility can come from an independent backdrop. Only
        // the lighting dome supplies secondary visibility and lobe weights.
        auto lighting = env_dome ? env_dome->lighting : scene::WorldLightSettings{};
        const auto primary = scene::visibility_bit(scene::RayVisibility::camera);
        lighting.visibility_mask = (lighting.visibility_mask & ~primary) |
                                   (cam_dome ? primary : 0u);
        delta.emplace<scene::SetWorldShader>(wid, lighting);
        if (env_dome && env_dome->image) {
            if (const auto pit = env_previews.find(env_dome->image->value);
                pit != env_previews.end() && !pit->second.pixels.empty()) {
                scene::EnvironmentDesc ed;
                ed.name = env_dome->name;
                ed.width = pit->second.width;
                ed.height = pit->second.height;
                ed.pixels = pit->second.pixels;
                const Vec3f c = env_dome->color;
                if (c.x != 1.0f || c.y != 1.0f || c.z != 1.0f) {
                    for (auto &px : ed.pixels) {
                        px.x *= std::max(c.x, 0.0f);
                        px.y *= std::max(c.y, 0.0f);
                        px.z *= std::max(c.z, 0.0f);
                    }
                }
                delta.emplace<scene::SetEnvironment>(std::move(ed));
            }
        }
    } else {
        const scene::MaterialId wid{session._next_id++};
        BackgroundMaterialParams default_bg;
        default_bg.name = "UsdDefaultWorld";
        default_bg.color = {0.03f, 0.03f, 0.03f};
        default_bg.strength = 1.0f;
        delta.emplace<scene::UpsertMaterial>(
            wid, dmb.build_background(default_bg));
        delta.emplace<scene::SetWorldShader>(wid);
    }

    if (preferred_camera) {
        delta.emplace<scene::SetActiveCamera>(*preferred_camera);
    } else if (!options.camera_name.empty()) {
        std::vector<std::string> avail_cams;
        avail_cams.reserve(session._camera_ids.size());
        for (const auto &[cpath, cid] : session._camera_ids) {
            static_cast<void>(cid);
            avail_cams.push_back(cpath);
        }
        std::sort(avail_cams.begin(), avail_cams.end());
        std::string cam_msg = "Requested camera '" + options.camera_name +
                              "' not found; falling back to default camera";
        if (!avail_cams.empty()) {
            cam_msg += " (available:";
            for (const auto &cp : avail_cams) {
                cam_msg.push_back(' ');
                cam_msg.append(cp);
            }
            cam_msg.push_back(')');
        }
        out.diagnostics.push_back(std::move(cam_msg));
        if (first_camera) {
            delta.emplace<scene::SetActiveCamera>(*first_camera);
        }
    } else if (first_camera) {
        delta.emplace<scene::SetActiveCamera>(*first_camera);
    }

    if (bad_subset) { return false; }
    out.stats.unknown_shader_ids.assign(
        unknown_shaders.begin(), unknown_shaders.end());
    if (options.strict && (!unknown_shaders.empty() || strict_material_failed)) {
        if (!unknown_shaders.empty()) {
            std::string joined;
            for (const auto &s : unknown_shaders) {
                if (!joined.empty()) joined += ", ";
                joined += s;
            }
            out.diagnostics.push_back(
                "Strict mode rejected unsupported USD shader ID(s): " + joined);
        }
        return false;
    }

    if (options.adaptive_subdivision) {
        std::ostringstream report;
        report << "OpenSubdiv adaptive meshes=" << subdivision_stats.meshes
               << " base_faces=" << subdivision_stats.faces
               << " triangles=" << subdivision_stats.triangles
               << " outside_faces=" << subdivision_stats.outside_faces
               << " mixed_rate_faces=" << subdivision_stats.varying_rate_faces
               << " max_edge_rate=" << subdivision_stats.max_edge_rate
               << " target_px=" << options.subdivision_pixel_error
               << " preserved_ptex_displacement_or_pi=" << subdivision_protected
               << " failed=" << subdivision_rejected;
        out.diagnostics.emplace_back(report.str());
        if (subdivision_rejected) { return false; }
    }
    light_links.bind(session._light_ids, lighting_dome);
    profile.finish("world_and_camera");
    const auto apply_res = session._database.apply(std::move(delta));
    const auto t_end = std::chrono::steady_clock::now();
    out.stats.parse_ms =
        std::chrono::duration<double, std::milli>(t_end - t_start).count();
    profile.report(t_end, global_pi_depth0_hash.count + global_pi_nested_hash.count, out.stats);

    if (!apply_res.committed) {
        for (const auto &d : apply_res.diagnostics) {
            out.diagnostics.push_back(d.message);
        }
        return false;
    }

    if (!options.reconcile_json_path.empty()) {
        const std::filesystem::path rpath{options.reconcile_json_path};
        std::error_code ec;
        if (rpath.has_parent_path()) {
            std::filesystem::create_directories(rpath.parent_path(), ec);
        }
        std::ofstream ofs(rpath, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            out.diagnostics.push_back(
                "Failed to write reconcile JSON manifest to '" +
                rpath.string() + "'");
            return false;
        }
        const std::uint64_t top_active = global_pi_depth0_hash.count;
        const std::uint64_t nested_active = global_pi_nested_hash.count;
        const std::uint64_t total_draw_items_manifest =
            pending_instancers.empty() ? 0ull : [&]() {
                std::uint64_t s = 0ull;
                for (const auto &pe : out.stats.reconcile_pis) {
                    s += pe.draw_items;
                }
                return s;
            }();
        ofs << "{\n"
            << "  \"schema\": \"psycles.usd_reconcile.v2\",\n"
            << "  \"usd_path\": \"" << escape_json_str(usd_path.string()) << "\",\n"
            << "  \"options\": {\n";
        if (options.adaptive_subdivision) {
            ofs << "    \"adaptive_subdivision\": true,\n"
                << "    \"adaptive_offscreen\": " << (options.adaptive_offscreen ? "true" : "false") << ",\n"
                << "    \"film_width\": " << options.film_width << ",\n"
                << "    \"film_height\": " << options.film_height << ",\n"
                << "    \"subdivision_pixel_error\": " << options.subdivision_pixel_error << ",\n";
        }
        ofs
            << "    \"include_point_instancers\": "
            << (options.include_point_instancers ? "true" : "false") << ",\n"
            << "    \"include_curves\": "
            << (options.include_curves ? "true" : "false") << ",\n"
            << "    \"include_volumes\": "
            << (options.include_volumes ? "true" : "false") << ",\n"
            << "    \"lossless_pi_partition\": "
            << (options.lossless_pi_partition ? "true" : "false") << ",\n"
            << "    \"element_filter\": \"" << escape_json_str(options.element_filter) << "\",\n"
            << "    \"curves_elements\": \"" << escape_json_str(options.curves_elements) << "\",\n"
            << "    \"instancers_elements\": \"" << escape_json_str(options.instancers_elements) << "\",\n"
            << "    \"pi_cull_frustum_margin_deg\": " << options.pi_cull_frustum_margin_deg << ",\n"
            << "    \"pi_max_instances_per_pi\": " << options.pi_max_instances_per_pi << ",\n"
            << "    \"pi_spatial_batch\": "
            << (options.pi_spatial_batch ? "true" : "false") << ",\n"
            << "    \"pi_nested_proto_bake_max_tris\": "
            << options.pi_nested_proto_bake_max_tris << ",\n"
            << "    \"pi_nested_fit_budget\": "
            << (options.pi_nested_fit_budget ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"summary\": {\n"
            << "    \"authored_masked_pi_instances\": " << out.stats.authored_masked_pi_instances << ",\n"
            << "    \"renderer_culled_pi_instances\": " << out.stats.renderer_culled_pi_instances << ",\n"
            << "    \"renderer_capped_pi_instances\": " << out.stats.renderer_capped_pi_instances << ",\n"
            << "    \"skipped_empty_proto_instances\": " << out.stats.skipped_empty_proto_instances << ",\n"
            << "    \"skipped_invalid_proto_index_instances\": " << out.stats.skipped_invalid_proto_index_instances << ",\n"
            << "    \"geometry_substitutions\": " << out.stats.geometry_substitutions << ",\n"
            << "    \"skipped_point_instancers\": " << out.stats.skipped_point_instancers << ",\n"
            << "    \"skipped_curves\": " << out.stats.skipped_curves << ",\n"
            << "    \"skipped_volumes\": " << out.stats.skipped_volumes << ",\n"
            << "    \"unsupported_curves\": " << out.stats.unsupported_curves << ",\n"
            << "    \"emitted_geometries\": " << out.stats.emitted_geometries << ",\n"
            << "    \"emitted_instances\": " << out.stats.emitted_instances << ",\n"
            << "    \"emitted_pi_instances\": " << out.stats.emitted_pi_instances << ",\n"
            << "    \"partitioned_pi_instances\": " << out.stats.partitioned_pi_instances << ",\n"
            << "    \"partition_record_audit_version\": 1,\n"
            << (partition_record_summary.empty() ? "" : "    \"partition_record_audit\": " + partition_record_summary + ",\n")
            << (partition_page_summary.empty() ? "" : "    \"partition_subpages\": " + partition_page_summary + ",\n")
            << "    \"partitioned_cells\": " << out.stats.partitioned_cells << ",\n"
            << "    \"partitioned_templates\": " << out.stats.partitioned_templates << ",\n"
            << "    \"total_pi_draw_items\": " << total_draw_items_manifest << ",\n"
            << "    \"emitted_curves\": " << out.stats.emitted_curves << ",\n"
            << "    \"logical_curves\": " << out.stats.logical_curves << ",\n"
            << "    \"logical_volumes\": " << out.stats.logical_volumes << ",\n"
            << "    \"non_pi_meshes\": " << reconcile_non_pi_meshes_hash.count << ",\n"
            << "    \"non_pi_mesh_sum128\": \"" << reconcile_non_pi_meshes_hash.sum_hex() << "\",\n"
            << "    \"non_pi_mesh_xor128\": \"" << reconcile_non_pi_meshes_hash.xor_hex() << "\",\n"
            << "    \"non_pi_curve_prims\": " << reconcile_non_pi_curves_hash.count << ",\n"
            << "    \"non_pi_curve_sum128\": \"" << reconcile_non_pi_curves_hash.sum_hex() << "\",\n"
            << "    \"non_pi_curve_xor128\": \"" << reconcile_non_pi_curves_hash.xor_hex() << "\",\n"
            << "    \"volume_prims\": " << reconcile_volumes_hash.count << ",\n"
            << "    \"volume_sum128\": \"" << reconcile_volumes_hash.sum_hex() << "\",\n"
            << "    \"volume_xor128\": \"" << reconcile_volumes_hash.xor_hex() << "\",\n"
            << "    \"top_level_pi_count\": " << out.stats.reconcile_pis.size() << ",\n"
            << "    \"top_level_pi_active\": " << top_active << ",\n"
            << "    \"top_level_pi_sum128\": \"" << global_pi_depth0_hash.sum_hex() << "\",\n"
            << "    \"top_level_pi_xor128\": \"" << global_pi_depth0_hash.xor_hex() << "\",\n"
            << "    \"nested_pi_active\": " << nested_active << ",\n"
            << "    \"nested_pi_sum128\": \"" << global_pi_nested_hash.sum_hex() << "\",\n"
            << "    \"nested_pi_xor128\": \"" << global_pi_nested_hash.xor_hex() << "\"\n"
            << "  },\n"
            << "  \"curve_chunks_by_prim\": {";
        // Native USD instance proxies may share a stored curve geometry. Record
        // each attachment and read its actual strand count from the committed scene.
        bool first_curve = true;
        for (const auto &[path, chunks] : reconcile_curve_chunks) {
            ofs << (first_curve ? "\n" : ",\n") << "    \"" << escape_json_str(path) << "\": {";
            first_curve = false;
            for (std::size_t k = 0u; k < chunks.size(); ++k) {
                const auto gid = chunks[k];
                const auto &geom = session._database.snapshot().curve_geometries.at(gid);
                ofs << (k ? ", " : "") << "\"" << gid.value << "\": " << geom.curve_first_key.size();
            }
            ofs << '}';
        }
        ofs << "\n  },\n  \"point_instancers\": [\n";
        for (std::size_t i = 0u; i < out.stats.reconcile_pis.size(); ++i) {
            const auto &pe = out.stats.reconcile_pis[i];
            ofs << "    {\n"
                << "      \"path\": \"" << escape_json_str(pe.path) << "\",\n"
                << "      \"raw_instances\": " << pe.raw_instances << ",\n"
                << "      \"authored_masked\": " << pe.authored_masked << ",\n"
                << "      \"active_depth0\": " << pe.active_depth0 << ",\n"
                << "      \"nested_active\": " << pe.nested_active << ",\n"
                << "      \"draw_items\": " << pe.draw_items << ",\n"
                << "      \"renderer_culled\": " << pe.renderer_culled << ",\n"
                << "      \"renderer_capped\": " << pe.renderer_capped << ",\n"
                << "      \"skipped_empty_proto\": " << pe.skipped_empty_proto << ",\n"
                << "      \"skipped_invalid_proto_index\": " << pe.skipped_invalid_proto_index << ",\n"
                << "      \"geometry_substitutions\": " << pe.geometry_substitutions << ",\n"
                << "      \"depth0_sum128\": \"" << pe.depth0_sum_hex << "\",\n"
                << "      \"depth0_xor128\": \"" << pe.depth0_xor_hex << "\",\n"
                << "      \"nested_sum128\": \"" << pe.nested_sum_hex << "\",\n"
                << "      \"nested_xor128\": \"" << pe.nested_xor_hex << "\"\n"
                << "    }" << ((i + 1u < out.stats.reconcile_pis.size()) ? "," : "") << "\n";
        }
        ofs << "  ]\n}\n";
        ofs.flush();
        if (!ofs) {
            out.diagnostics.push_back(
                "Error flushing reconcile JSON manifest to '" + rpath.string() + "'");
            return false;
        }
    }

    if (options.retain_stage_for_animation) {
        auto retained = std::make_shared<RetainedOpenUsdStage>();
        retained->stage = stage;
        retained->options = options;
        retained->space = session._space;
        retained->ray_visibility = ray_visibility;
        retained->effective_enable_dof = effective_enable_dof;
        retained->cameras.reserve(session._camera_ids.size());
        for (const auto &[cpath, cid] : session._camera_ids) {
            retained->cameras.emplace_back(pxr::SdfPath(cpath), cid);
        }
        for (const auto &[ipath, iid] : session._instance_ids) {
            const pxr::UsdPrim p = stage->GetPrimAtPath(pxr::SdfPath(ipath));
            if (p && world_transform_might_be_time_varying(p)) {
                retained->animated_instances.push_back(AnimatedInstanceEntry{
                    .prim_path = pxr::SdfPath(ipath),
                    .id = iid});
            }
        }
        for (const auto &le : emitted_lights_for_anim) {
            const pxr::UsdPrim p = stage->GetPrimAtPath(le.prim_path);
            if (!p) {
                continue;
            }
            bool varying = world_transform_might_be_time_varying(p);
            if (!varying) {
                for (const auto &attr : p.GetAttributes()) {
                    if (attr.ValueMightBeTimeVarying()) {
                        varying = true;
                        break;
                    }
                }
            }
            if (varying) {
                retained->animated_lights.push_back(le);
            }
        }
        session._retained_openusd = std::move(retained);
    }
    return true;
}

#endif // PSYCLES_HAS_OPENUSD

} // namespace psycles::adapter::usd
