#include "openusd_stage_import.h"

#ifdef PSYCLES_HAS_OPENUSD

namespace psycles::frontend_usd {

using namespace stage_detail;

auto UsdSceneSession::StageImport::format_socket_value(const SocketValue &sv) -> std::string {
    std::ostringstream oss;
    std::visit(
        [&](const auto &v) {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, bool>) {
                oss << (v ? "true" : "false");
            } else if constexpr (std::is_same_v<T, Vec2f>) {
                oss << "(" << v.x << "," << v.y << ")";
            } else if constexpr (std::is_same_v<T, Vec3f>) {
                oss << "(" << v.x << "," << v.y << "," << v.z << ")";
            } else if constexpr (std::is_same_v<T, Vec4f>) {
                oss << "(" << v.x << "," << v.y << "," << v.z << "," << v.w << ")";
            } else if constexpr (std::is_same_v<T, Mat4f>) {
                oss << "<mat4>";
            } else {
                oss << v;
            }
        },
        sv.value);
    return oss.str();
}

auto UsdSceneSession::StageImport::is_material_partition_eligible(const contract::MaterialDesc &mat) noexcept -> bool {
    if (mat.shader.root(contract::ShaderDomain::volume).has_value()) {
        return false;
    }
    auto constant_socket = [&](const contract::ShaderNode &node, std::string_view name,
                               float fallback) noexcept -> std::optional<float> {
        const auto it = node.inputs.find(name);
        if (it == node.inputs.end()) {
            return fallback;
        }
        const contract::InputBinding *binding = &it->second;
        if (binding->source) {
            // The USD frontend lowers authored scalar material interface inputs
            // to constant_float.Value nodes, including fully opaque opacity.
            const auto &src = *binding->source;
            const auto *source = mat.shader.find(src.node);
            if (!source || source->type != compiler::node_type::constant_float ||
                src.socket != "Value") {
                return std::nullopt;
            }
            const auto value = source->inputs.find("Value");
            if (value == source->inputs.end()) {
                return 0.0f;
            }
            binding = &value->second;
            if (binding->source) {
                return std::nullopt;
            }
            fallback = 0.0f;
        }
        if (!binding->value) {
            return fallback;
        }
        if (const auto *f = std::get_if<float>(&binding->value->value); f && std::isfinite(*f)) {
            return *f;
        }
        return std::nullopt;
    };
    for (const auto &node : mat.shader.nodes()) {
        if (node.type == compiler::node_type::emission ||
            node.type == compiler::node_type::transparent_bsdf ||
            node.type == compiler::node_type::translucent_bsdf ||
            node.type == compiler::node_type::refraction_bsdf ||
            node.type == compiler::node_type::glass_bsdf ||
            node.type == compiler::node_type::subsurface_scattering ||
            node.type == compiler::node_type::holdout ||
            node.type == compiler::node_type::ray_portal_bsdf ||
            node.type == "psycles.ambient_occlusion" ||
            node.type.starts_with("psycles.volume.")) {
            return false;
        }
        if (node.type == compiler::node_type::principled_bsdf) {
            for (const char *name : {"EmissionStrength", "Emission Strength",
                                     "TransmissionWeight", "Transmission Weight",
                                     "SubsurfaceWeight", "Subsurface Weight"}) {
                const auto weight = constant_socket(node, name, 0.0f);
                if (!weight || *weight > 0.0f) {
                    return false;
                }
            }
            const auto alpha = constant_socket(node, "Alpha", 1.0f);
            if (!alpha || *alpha < 1.0f) {
                return false;
            }
        }
    }
    return true;
}

auto UsdSceneSession::StageImport::record_strict_failure(std::string msg) -> void {
    if (options.strict) {
        strict_material_failed = true;
    }
    if (out.diagnostics.size() < 128u || options.strict) {
        out.diagnostics.push_back(std::move(msg));
    }
}

auto UsdSceneSession::StageImport::resolve_image_asset_impl(std::string_view asset_path,
        contract::ImageColorSpace cs,
        bool capture_env_preview,
        std::optional<Vec4f> missing) -> std::optional<contract::ImageId> {
    if (asset_path.empty()) {
        return std::nullopt;
    }
    auto p = io::image_path_from_utf8(asset_path);
    if (p.is_relative()) {
        p = stage_dir / p;
    }
    p = p.lexically_normal();
    if (is_apple_double(p)) {
        return std::nullopt;
    }
    const auto path_utf8 = io::image_path_utf8(p);
    const bool tiled = path_utf8.find("<UDIM>") != std::string::npos;
    std::string key = path_utf8 + "#" + std::to_string(static_cast<int>(cs));
    if (tiled && missing) {
        for (float c : {missing->x, missing->y, missing->z, missing->w}) {
            key += ":" + std::to_string(std::bit_cast<std::uint32_t>(c));
        }
    }
    if (const auto it = resolved_images.find(key);
        it != resolved_images.end()) {
        return it->second;
    }
    LoadedEnvPreview preview;
    auto img = [&] {
        const auto image_timer = profile.measure(profile.image);
        if (tiled) {
            return udim_files.load(p, cs, options.texture_limit, out.diagnostics);
        }
        return load_image_for_stage(
            p, cs, options.texture_limit, out.diagnostics,
            capture_env_preview ? &preview : nullptr);
    }();
    const bool udim_all_failed = img && img->udim &&
        std::none_of(img->udim->tiles.begin(), img->udim->tiles.end(),
                     [](const auto &tile) { return !tile.load_failed; });
    const bool any_udim_tile_failed = img && img->udim &&
        std::any_of(img->udim->tiles.begin(), img->udim->tiles.end(),
                    [](const auto &tile) { return tile.load_failed; });
    if (!img || img->load_failed || udim_all_failed || any_udim_tile_failed) {
        if (options.strict && (!img || img->load_failed || udim_all_failed || any_udim_tile_failed)) {
            record_strict_failure("Strict mode rejected missing or unreadable texture '" + path_utf8 + "'");
        }
        if (!img || (missing && (img->load_failed || udim_all_failed))) {
            return std::nullopt;
        }
    }
    if (img->udim) img->udim->missing_value = missing;
    const contract::ImageId iid{session._next_id++};
    if (img->source_format == "ptex") {
        ptex_image_paths.emplace(iid.value, p);
    }
    if (capture_env_preview && !preview.pixels.empty()) {
        env_previews.emplace(iid.value, std::move(preview));
    }
    delta.emplace<contract::UpsertImage>(iid, std::move(*img));
    session._image_ids.emplace(path_utf8, iid);
    resolved_images.emplace(key, iid);
    ++out.stats.emitted_images;
    return iid;
}

auto UsdSceneSession::StageImport::bind_material(const pxr::UsdPrim &prim) -> pxr::UsdShadeMaterial {
    const auto binding_timer = profile.measure(profile.binding);
    return pxr::UsdShadeMaterialBindingAPI(prim).ComputeBoundMaterial(
        &mat_bindings_cache, &mat_col_cache, material_binding_purpose(options.material_purpose));
}

auto UsdSceneSession::StageImport::prepare_material_reads() -> void {
    using Clock = UsdLoadProfile::Clock;
    const auto begin = Clock::now();
    const auto context = pxr::ArGetResolver().GetCurrentContext();
    // Rehashing an unordered_map preserves references to its elements.
    // Finish all insertions before one worker fills each new graph.
    std::vector<std::size_t> fresh;
    for (std::size_t i = 0; i < reads.size(); ++i) {
        auto &row = reads[i];
        row.bound = bind_material(row.prim);
        if (!row.bound) { continue; }
        const auto [it, inserted] = base_networks.try_emplace(row.bound.GetPrim().GetPath().GetString());
        row.graph = &it->second;
        if (inserted) { fresh.push_back(i); }
        else { ++profile.network_hits; }
    }
    const auto graph_begin = Clock::now();
    std::vector<std::set<std::string>> unknown(fresh.size());
    std::vector<std::thread::id> workers(profile.active ? fresh.size() : 0u);
    // Preserve the caller's thread-local resolver context. Worker-local
    // timers never write the outer profile; report wall time per phase.
    psycles::parallel_for(fresh.size(), [&](std::size_t j) {
        if (profile.active) workers[j] = std::this_thread::get_id();
        const pxr::ArResolverContextBinder binder(context);
        auto &row = reads[fresh[j]];
        UsdLoadProfile local{graph_begin};
        std::string unused;
        if (!extract_usd_shader_network(sample, row.bound, nullptr, stage_dir, *row.graph,
                                        unused, unknown[j], local, &row.is_ri_surface,
                                        options.material_purpose)) {
            row.graph->surface_output.reset();
            row.graph->volume_output.reset();
            row.is_ri_surface = false;
        }
    });
    for (const auto i : fresh) {
        base_network_is_ri[reads[i].bound.GetPrim().GetPath().GetString()] = reads[i].is_ri_surface;
    }
    for (const auto &ids : unknown) { unknown_shaders.insert(ids.begin(), ids.end()); }
    profile.extraction.calls += fresh.size();
    profile.extraction.elapsed += Clock::now() - graph_begin;

    const auto input_begin = Clock::now();
    constexpr std::size_t grain = 16u;
    if (profile.active) {
        profile.material_workers.insert(workers.begin(), workers.end());
        workers.resize((reads.size() + grain - 1u) / grain);
    }
    psycles::parallel_for((reads.size() + grain - 1u) / grain, [&](std::size_t block) {
        if (profile.active) workers[block] = std::this_thread::get_id();
        const pxr::ArResolverContextBinder binder(context);
        UsdLoadProfile local{input_begin};
        const auto end = std::min(reads.size(), (block + 1u) * grain);
        for (auto i = block * grain; i < end; ++i) {
            auto &row = reads[i];
            if (!row.graph || (!row.graph->surface_output && !row.graph->volume_output)) {
                row.graph = nullptr;
                continue;
            }
            // Never key these reads on a prototype or shader ID. The same
            // network can have different values on each composed proxy.
            read_mesh_overrides(sample, row.prim, stage_dir, *row.graph, row.signature, local,
                [&](const std::string &base, UsdShaderInput ov) {
                    row.inputs.emplace_back(base, std::move(ov));
                });
        }
    });
    profile.material_workers.insert(workers.begin(), workers.end());
    for (const auto &row : reads) {
        if (!row.graph) { continue; }
        ++profile.overrides.calls;
        profile.overridden_inputs += row.inputs.size();
    }
    profile.overrides.elapsed += Clock::now() - input_begin;
    for (const auto i : fresh) {
        // Unsupported graphs follow the original default-material path.
        if (!reads[i].graph) { base_networks.erase(reads[i].bound.GetPrim().GetPath().GetString()); }
    }
    ++profile.material_batches;
    profile.prepared_meshes += reads.size();
    profile.prepared_networks += fresh.size();
    const auto elapsed = Clock::now() - begin;
    profile.material_batch_time += elapsed;
    profile.material.elapsed += elapsed;
}

auto UsdSceneSession::StageImport::find_display(const pxr::UsdPrim &prim) -> const DisplayData * {
    if (display_data.empty()) return nullptr;
    const auto it = display_data.find(prim.GetPath());
    return it == display_data.end() ? nullptr : &it->second;
}

auto UsdSceneSession::StageImport::unbound_display_material(const pxr::UsdPrim &prim) -> contract::MaterialId {
    const bool mesh = prim.IsA<pxr::UsdGeomMesh>();
    if (!mesh && !prim.IsA<pxr::UsdGeomCurves>()) return default_mat_id;
    const pxr::UsdGeomPrimvarsAPI api{prim};
    DisplayData data;
    auto read = [&](const char *name, auto &values, DisplayDomain &domain) {
        const auto attr = api.FindPrimvarWithInheritance(pxr::TfToken{name});
        if (!attr || !attr.HasValue()) return;
        if (attr.GetElementSize() == 1 && sample.flattened(attr, &values) && !values.empty()) {
            const auto finite = [](const auto &v) {
                if constexpr (std::is_arithmetic_v<std::decay_t<decltype(v)>>) {
                    return std::isfinite(v);
                } else {
                    return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]);
                }
            };
            if (std::all_of(values.cbegin(), values.cend(), finite)) {
                if (std::all_of(values.cbegin(), values.cend(),
                                [&](const auto &v) { return v == values.cdata()[0]; })) {
                    return;
                }
                const auto t = attr.GetInterpolation();
                if (mesh && t == pxr::UsdGeomTokens->uniform) {
                    domain = DisplayDomain::face;
                    return;
                }
                if (mesh && (t == pxr::UsdGeomTokens->vertex || t == pxr::UsdGeomTokens->varying)) {
                    domain = DisplayDomain::point;
                    return;
                }
                if (mesh && t == pxr::UsdGeomTokens->faceVarying) {
                    domain = DisplayDomain::corner;
                    return;
                }
            }
        }
        values.clear();
        out.diagnostics.emplace_back(prim.GetPath().GetString() +
            " cannot use invalid or unsupported primvars:" + name + " on unbound geometry");
    };
    read("displayColor", data.color, data.rgb_domain);
    read("displayOpacity", data.opacity, data.alpha_domain);
    if (data.color.empty() && data.opacity.empty()) return default_mat_id;
    const auto rgba = data.get(0, 0, 0);
    PbrMaterialParams pbr;
    pbr.name = mesh ? "UsdMeshDisplayColor" : "UsdCurveDisplayColor";
    const bool varying_rgb = data.rgb_domain != DisplayDomain::constant;
    const bool varying_alpha = data.alpha_domain != DisplayDomain::constant;
    pbr.base_color = varying_rgb ? Vec3f{.5f, .5f, .5f} : Vec3f{rgba.x, rgba.y, rgba.z};
    pbr.alpha = varying_alpha ? 1.f : rgba.w;
    auto material = dmb.build_pbr(pbr);
    if (varying_rgb || varying_alpha) {
        auto &g = material.shader;
        const auto id = g.root(ShaderDomain::surface)->node;
        const auto vc = g.add_node(node_type::vertex_color, "Display");
        static_cast<void>(g.set_property(vc, "Layer Name", SocketValue::string(display_layer)));
        if (varying_rgb) static_cast<void>(g.connect({vc, "Color"}, id, "BaseColor"));
        if (varying_alpha) static_cast<void>(g.connect({vc, "Alpha"}, id, "Alpha"));
        display_data.insert_or_assign(prim.GetPath(), std::move(data));
    }
    const auto signature = canonical_material_signature(material);
    if (const auto it = lowered_material_cache.find(signature);
        it != lowered_material_cache.end()) { return it->second; }
    const contract::MaterialId id{session._next_id++};
    material_partition_eligible[id.value] = is_material_partition_eligible(material);
    delta.emplace<contract::UpsertMaterial>(id, std::move(material));
    lowered_material_cache.emplace(signature, id);
    ++out.stats.emitted_materials;
    return id;
}

auto UsdSceneSession::StageImport::resolve_bound_material(const pxr::UsdPrim &prim,
        MaterialRead *prepared,
        const pxr::UsdPrim &binding) -> ResolvedBoundMaterial {
    const auto material_timer = profile.measure(profile.material);
    // Subsets resolve their own composed binding, but the parent mesh owns UVs
    // and shader input primvars.
    auto resolve_image_asset =
    [&](std::string_view asset_path,
        contract::ImageColorSpace cs) -> std::optional<contract::ImageId> {
    return resolve_image_asset_impl(asset_path, cs, false);
};
    const auto bound = prepared ? prepared->bound : bind_material(binding ? binding : prim);
    if (debug_mat_id) {
        const std::string ppath = prim.GetPath().GetString();
        const std::string mpath =
            bound ? bound.GetPrim().GetPath().GetString() : std::string{};
        if (to_lower_ascii(ppath).find(debug_material_match) != std::string::npos ||
            to_lower_ascii(mpath).find(debug_material_match) != std::string::npos) {
            return {*debug_mat_id, {}};
        }
    }
    if (!bound) {
        if (options.strict) {
            const auto target_prim = binding ? binding : prim;
            record_strict_failure(
                "Strict mode rejected unbound material fallback at '" +
                target_prim.GetPath().GetString() + "'");
        }
        return {unbound_display_material(prim), {}};
    }
    const std::string mat_path = bound.GetPrim().GetPath().GetString();
    UsdShaderNetwork local_net;
    const UsdShaderNetwork *base_network = nullptr;
    MeshInputs overrides;
    std::string ov_sig;
    bool is_ri_surface = false;
    if (prepared) {
        if (!prepared->graph) {
            record_strict_failure("Material '" + mat_path + "' has no supported surface or volume shader");
            return {default_mat_id, {}};
        }
        base_network = prepared->graph;
        is_ri_surface = base_network_is_ri[mat_path];
        overrides = std::move(prepared->inputs);
        ov_sig = std::move(prepared->signature);
    } else if (profile.fast) {
        const auto [it, inserted] = base_networks.try_emplace(mat_path);
        if (inserted) {
            if (!extract_usd_shader_network(sample,
                    bound, nullptr, stage_dir, it->second, ov_sig, unknown_shaders, profile,
                    &is_ri_surface, options.material_purpose)) {
                base_networks.erase(it);
                record_strict_failure("Material '" + mat_path + "' has no supported surface or volume shader");
                return {default_mat_id, {}};
            }
            base_network_is_ri[mat_path] = is_ri_surface;
        } else {
            ++profile.network_hits;
            is_ri_surface = base_network_is_ri[mat_path];
        }
        base_network = &it->second;
        read_mesh_overrides(sample, prim, stage_dir, *base_network, ov_sig, profile,
            [&](const std::string &base, UsdShaderInput ov) {
                overrides.emplace_back(base, std::move(ov));
            });
    } else if (!extract_usd_shader_network(sample,
                   bound, &prim, stage_dir, local_net, ov_sig, unknown_shaders, profile,
                   &is_ri_surface, options.material_purpose)) {
        record_strict_failure("Material '" + mat_path + "' has no supported surface or volume shader");
        return {default_mat_id, {}};
    }
    const std::string cache_key = mat_path + ov_sig;
    if (const auto it = material_cache.find(cache_key);
        it != material_cache.end()) {
        if (profile.active) { ++profile.material_hits; }
        const auto dit = material_disp_cache.find(cache_key);
        const auto rit = material_is_ri_cache.find(cache_key);
        return {it->second,
                dit != material_disp_cache.end() ? dit->second : PtexDisplacementSpec{},
                rit != material_is_ri_cache.end() ? rit->second : is_ri_surface};
    }
    if (base_network && !overrides.empty()) {
        local_net = *base_network;
        ++profile.network_copies;
        for (auto &[key, input] : overrides) {
            local_net.material_inputs.insert_or_assign(key, std::move(input));
        }
        base_network = nullptr;
    }
    const UsdShaderNetwork &net = base_network ? *base_network : local_net;
    const PtexDisplacementSpec disp_spec =
        extract_displacement_spec_from_network(net, stage_dir);
    material_disp_cache.emplace(cache_key, disp_spec);
    material_is_ri_cache.emplace(cache_key, is_ri_surface);
    const UsdMaterialLowerOptions lower_opts{
        .enable_ptex_textures = options.enable_ptex_textures,
        .meters_per_unit = session._space.meters_per_unit,
        .albedo_only_override = options.albedo_only_override,
        .raw_ptex_only_override = options.raw_ptex_only_override,
        .strict = options.strict,
        .stage_y_up = (session._space.up_axis == UsdUpAxis::y),
        .exr_color_space = options.exr_color_space,
        .multiply_baked_occlusion = options.multiply_baked_occlusion,
        .open_pbr_thin_scattering = options.open_pbr_thin_scattering,
        .resolve_uv_texture = [&](std::string_view asset, contract::ImageColorSpace cs, Vec4f value) {
            return resolve_image_asset_impl(asset, cs, false, value);
        }};
    auto res = [&] {
        const auto lowering_timer = profile.measure(profile.lowering);
        auto result = usd_mat_fe.lower(net, resolve_image_asset, lower_opts);
        if (!result.ok() && !options.strict) {
            auto recovered = net;
            if (recover_empty_preview_inputs(recovered, stage, sample, out.diagnostics)) {
                return usd_mat_fe.lower(recovered, resolve_image_asset, lower_opts);
            }
        }
        return result;
    }();
    if (!options.dump_material_substr.empty()) {
        const std::string ppath = prim.GetPath().GetString();
        const std::string sub = to_lower_ascii(options.dump_material_substr);
        if ((to_lower_ascii(mat_path).find(sub) != std::string::npos ||
             to_lower_ascii(ppath).find(sub) != std::string::npos) &&
            dumped_material_keys.insert(cache_key).second) {
            std::cout << "[MaterialDump] prim=" << ppath
                      << " mat=" << mat_path
                      << " key=" << cache_key << '\n';
            std::cout << "  USD material_inputs+overrides ("
                      << net.material_inputs.size() << "):\n";
            for (const auto &[iname, iobj] : net.material_inputs) {
                std::cout << "    " << iname;
                if (iobj.connection) {
                    std::cout << " -> " << iobj.connection->node << "."
                              << iobj.connection->output;
                }
                if (iobj.value) {
                    std::cout << " = " << signature_of_value(*iobj.value);
                }
                std::cout << '\n';
            }
            if (net.surface_output) {
                std::cout << "  USD surface_output -> " << net.surface_output->node
                          << "." << net.surface_output->output << '\n';
            }
            for (const auto &un : net.nodes) {
                std::cout << "  USD node '" << un.name << "' id=" << un.shader_id << '\n';
                for (const auto &[ik, iv] : un.inputs) {
                    std::cout << "    in " << ik;
                    if (iv.connection) {
                        std::cout << " -> " << iv.connection->node << "."
                                  << iv.connection->output;
                    }
                    if (iv.value) {
                        std::cout << " = " << signature_of_value(*iv.value);
                    }
                    std::cout << '\n';
                }
            }
            if (res.ok() && res.material) {
                const auto &m = *res.material;
                std::cout << "  Lowered MaterialDesc name='" << m.name
                          << "' transparent_shadow="
                          << (m.use_transparent_shadow ? "true" : "false")
                          << " disp_method="
                          << static_cast<int>(m.displacement_method) << '\n';
                if (const auto r = m.shader.root(ShaderDomain::surface)) {
                    std::cout << "  Surface root: node#" << r->node.value
                              << "." << r->socket << '\n';
                }
                for (const auto &sn : m.shader.nodes()) {
                    std::cout << "  ShaderNode #" << sn.id.value
                              << " type=" << sn.type
                              << " label='" << sn.label << "'\n";
                    for (const auto &[pk, pv] : sn.properties) {
                        std::cout << "    prop " << pk << " = "
                                  << format_socket_value(pv) << '\n';
                    }
                    for (const auto &[sk, sb] : sn.inputs) {
                        std::cout << "    in " << sk;
                        if (sb.source) {
                            std::cout << " <- #" << sb.source->node.value
                                      << "." << sb.source->socket;
                        }
                        if (sb.value) {
                            std::cout << " = " << format_socket_value(*sb.value);
                        }
                        std::cout << '\n';
                    }
                }
            } else {
                std::cout << "  Lower failed.\n";
            }
        }
    }
    if (!res.ok()) {
        if (options.strict) {
            strict_material_failed = true;
        }
        for (const auto &d : res.diagnostics) {
            if (out.diagnostics.size() < 64u || options.strict) {
                out.diagnostics.push_back(
                    "Material '" + mat_path + "': " + d.message);
            }
        }
        material_cache.emplace(cache_key, default_mat_id);
        return {default_mat_id, disp_spec, is_ri_surface};
    }
    const std::string mat_sig = canonical_material_signature(*res.material);
    if (const auto lit = lowered_material_cache.find(mat_sig);
        lit != lowered_material_cache.end()) {
        const contract::MaterialId existing_mid = lit->second;
        session._material_ids.try_emplace(mat_path, existing_mid);
        material_cache.emplace(cache_key, existing_mid);
        return {existing_mid, disp_spec, is_ri_surface};
    }
    const contract::MaterialId mid{session._next_id++};
    for (const auto &node : res.material->shader.nodes()) {
        if (node.type == compiler::node_type::uv_map ||
            node.type == compiler::node_type::normal_map) {
            const auto a = node.properties.find("Attribute");
            if (a != node.properties.end()) {
                const auto *name = std::get_if<std::string>(&a->second.value);
                if (name && !name->empty() && *name != "st") {
                    material_uv_names[mid.value].insert(*name);
                }
            }
        }
        const auto image = node.properties.find("Image");
        if (image == node.properties.end()) continue;
        const auto *id = std::get_if<std::uint64_t>(&image->second.value);
        if (!id) continue;
        if (const auto it = ptex_image_paths.find(*id); it != ptex_image_paths.end()) {
            material_ptex_paths[mid.value].push_back(it->second);
        }
    }
    material_partition_eligible[mid.value] =
        is_material_partition_eligible(*res.material);
    if (res.material->shader.root(contract::ShaderDomain::volume).has_value()) {
        volume_materials.insert(mid.value);
    }
    delta.emplace<contract::UpsertMaterial>(mid, std::move(*res.material));
    lowered_material_cache.emplace(mat_sig, mid);
    session._material_ids.try_emplace(mat_path, mid);
    material_cache.emplace(cache_key, mid);
    ++out.stats.emitted_materials;
    return {mid, disp_spec, is_ri_surface};
}

} // namespace psycles::frontend_usd

#endif // PSYCLES_HAS_OPENUSD
