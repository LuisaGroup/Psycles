#include "scene/scene_geometry_upload.h"
#include "scene/scene_light_links.h"
#include "scene/scene_images_upload.h"
#include "scene/scene_instances_upload.h"
#include "scene/scene_lights_upload.h"
#include "scene/scene_upload_internal.h"

#include "cycles_shader_identity.h"
#include "detail/geometry_residency_plan.h"
#include "detail/optional_light_passes.h"
#include "detail/indexed_quads.h"
#include "ooc_instance_partition_cache.h"
#include "path_tracer_bsdf_tables.h"
#include "path_tracer_cycles_svm_scene.h"
#include "path_tracer_internal.h"
#include "virtual_texture_cache.h"

#include <psycles/luisa/spectrum.h>

#include <bit>

namespace psycles::luisa_backend {
using namespace detail;

namespace detail {

CompiledSceneDataResult compile_scene_data(
    luisa::compute::Device device,
    const LuisaPathTracerOptions &options,
    const contract::SceneSnapshot &snapshot,
    const contract::RenderSettings &initial_render) {
    CompiledSceneDataResult result;
    if (!device) {
        diagnose(result.diagnostics, "Luisa device is invalid.");
        return result;
    }
    if (!snapshot.active_camera) {
        diagnose(result.diagnostics, "Scene has no active camera.");
        return result;
    }
    const auto camera_iter = snapshot.cameras.find(*snapshot.active_camera);
    if (camera_iter == snapshot.cameras.end()) {
        diagnose(
            result.diagnostics,
            "Active camera does not exist in the scene.");
        return result;
    }
    for (const auto &[id, instance] : snapshot.instances) {
        static_cast<void>(id);
        if (!instance.motion.empty()) {
            diagnose(
                result.diagnostics,
                "Luisa vertical slice does not yet accept instance "
                "motion; the scene must be exported at a fixed frame.");
        }
        if (instance.visibility_mask != ~std::uint32_t{0u} &&
            instance.visibility_mask > 0xffu) {
            diagnose(
                result.diagnostics,
                "Luisa ray visibility masks are eight-bit; the scene "
                "contains a non-default mask outside that range.");
        }
    }
    if (!result.diagnostics.empty()) {
        return result;
    }

    SceneUploadBuildState state;
    state.device = device;
    state.options = options;
    state.data = std::make_shared<LuisaSceneData>();
    state.delta_state = std::make_shared<SceneDeltaHostState>();
    state.delta_state->options = options;

    auto &data = state.data;
    data->device = luisa::compute::Device{device.impl_shared()};
    data->tuning = options.tuning;
    // Probe once per scene compile; every host/JIT branch reads this resolved
    // capability set instead of branching on the backend name.
    data->device_features =
        query_device_features(data->device, data->tuning.device_features);
    data->dstorage_runtime = std::make_shared<DStorageRuntime>(
        data->device, data->device_features);
    if (data->tuning.device_features.print_device_features) {
      LUISA_INFO("Psycles device features: {}",
                 format_device_features(data->device_features,
                                        data->device.backend_name()));
    }
    const std::uint32_t eff_aniso =
        (options.virtual_texture_cache.enabled &&
         options.virtual_texture_cache.ptex_max_anisotropy != 8u)
            ? options.virtual_texture_cache.ptex_max_anisotropy
            : options.ptex_max_anisotropy;
    data->ptex_max_anisotropy = std::max(eff_aniso, 1u);
    const bool eff_legacy_ptex =
        options.ptex_legacy_compact_derivatives ||
        (options.virtual_texture_cache.enabled &&
         options.virtual_texture_cache.ptex_legacy_compact_derivatives);
    data->ptex_legacy_compact_derivatives = eff_legacy_ptex;
    if (options.virtual_texture_cache.enabled) {
        state.options.virtual_texture_cache.ptex_max_anisotropy =
            data->ptex_max_anisotropy;
        state.options.virtual_texture_cache.ptex_legacy_compact_derivatives =
            eff_legacy_ptex;
    }
    data->revision = snapshot.revision;
    data->has_cycles_compat = snapshot.cycles_compat.has_value();
    data->camera = camera_iter->second;
    data->shader_color_space = snapshot.shader_color_space;
    data->spectrum_cache = std::make_shared<SpectrumTableCache>(
        data->device, data->shader_color_space);
    data->cycles_background_object_index =
        contract::cycles_background_object_index_of(snapshot).value_or(
            cycles_shader_identity::invalid_index);
    data->cycles_background_light_group =
        contract::cycles_background_light_group_of(snapshot);
    data->world_visibility_mask = snapshot.world_visibility_mask;
    data->world_max_bounces = snapshot.world_max_bounces;
    data->cycles_background_shader_flags =
        cycles_shader_identity::background_light_flags(
            snapshot.world_cast_shadow, snapshot.world_visibility_mask);

    state.delta_state->apply_static_mesh_bvh =
        data->tuning.apply_static_mesh_bvh && data->has_cycles_compat;

    const auto material_reachability =
        build_scene_material_reachability(snapshot);
    {
        std::string diagnostic;
        const bool enable_texture_derivatives =
            luisa_texture_mip_mode_uses_mipmaps(
                options.direct_texture_mip_mode) ||
            (options.virtual_texture_cache.enabled &&
             luisa_texture_mip_mode_uses_mipmaps(
                 options.virtual_texture_cache.mip_mode));
        data->cycles_svm = build_cycles_svm_runtime(
            data, snapshot, diagnostic, enable_texture_derivatives);
        if (!data->cycles_svm) {
            diagnose(
                state.diagnostics,
                "Cycles 5.2 SVM scene compilation: " + diagnostic + ".");
            result.diagnostics = std::move(state.diagnostics);
            return result;
        }
    }
    data->cycles_background_object_index =
        data->cycles_svm->object_identities.background_index.value_or(
            cycles_shader_identity::invalid_index);
    for (const auto material_id : material_reachability.surface_materials) {
        const auto &metadata = cycles_svm_material_metadata(*data, material_id);
        if (metadata.has_surface_bssrdf) {
            state.surface_bssrdf_materials.emplace(material_id);
        }
    }
    data->has_subsurface = !state.surface_bssrdf_materials.empty();
    state.subsurface_scene_plan = state.subsurface_scene.plan(
        snapshot, state.surface_bssrdf_materials);

    std::uint32_t ao_triangle_instance_count = 0u;
    for (const auto &[instance_id, instance] : snapshot.instances) {
        static_cast<void>(instance_id);
        if (snapshot.geometries.contains(instance.geometry)) {
            ++ao_triangle_instance_count;
        }
    }
    state.ambient_occlusion_scene.emplace(
        data->cycles_svm->compilation, ao_triangle_instance_count);
    state.ambient_occlusion_scene->initialize(
        data, options.ooc_accel_cache.enabled);
    if (options.ooc_accel_cache.enabled &&
        state.ambient_occlusion_scene->local_enabled()) {
        const auto local_raytrace_materials =
            state.ambient_occlusion_scene->collect_local_raytrace_materials(
                *data->cycles_svm, material_reachability.surface_materials);
        if (!local_raytrace_materials.empty()) {
            state.ao_local_pin_instance_mask.assign(
                snapshot.instances.size(), 0u);
            for (const auto primary_instance :
                 collect_triangle_instances_with_surface_materials(
                     snapshot, local_raytrace_materials)) {
                if (primary_instance <
                    state.ao_local_pin_instance_mask.size()) {
                    state.ao_local_pin_instance_mask[primary_instance] = 1u;
                }
            }
        }
    }

    state.cycles_instance_intersection_plan =
        build_cycles_instance_intersection_plan(
            snapshot, state.surface_bssrdf_materials);
    if (!data->has_cycles_compat) {
        // Non-Cycles scenes keep meshes in local object space so TLAS
        // instance transforms can be updated incrementally without invalidating
        // SD_OBJECT_TRANSFORM_APPLIED vertex/attribute state.
        for (auto &plan : state.cycles_instance_intersection_plan) {
            plan.transform_applied = false;
        }
    }
    {
        auto source_instance_index = std::size_t{0u};
        for (const auto &[instance_id, instance] : snapshot.instances) {
            static_cast<void>(instance_id);
            const auto &plan =
                state.cycles_instance_intersection_plan[source_instance_index++];
            if (plan.transform_applied &&
                snapshot.geometries.contains(instance.geometry)) {
                state.cycles_static_transform_by_geometry.emplace(
                    instance.geometry, instance.transform);
            }
        }
    }

    {
        std::set<contract::MaterialId> volume_materials;
        for (const auto &[material_id, shader_index] :
             data->cycles_svm->material_shader_indices) {
            if (shader_index <
                    data->cycles_svm->compilation.shader_metadata.size() &&
                data->cycles_svm->compilation.shader_metadata[shader_index]
                    .has_volume) {
                volume_materials.emplace(material_id);
            }
        }
        data->volume_metadata =
            VolumeSceneMetadataComponent{}.analyze(snapshot, volume_materials);
    }
    const bool wavefront = options.scheduler == LuisaPathScheduler::wavefront_staged ||
                           options.scheduler == LuisaPathScheduler::wavefront_graph ||
                           options.scheduler == LuisaPathScheduler::wavefront;
    const auto frames = wavefront ? options.wavefront_frame_capacity : 0u;
    if (options.ooc_accel_cache.enabled && options.adaptive_wavefront_capacity) {
        data->ooc_wavefront_capacity = frames;
    }
    data->ooc_post_geometry_reserve = post_geometry_reserve(frames);
    if (options.ooc_accel_cache.enabled && initial_render.full_extent.width &&
        initial_render.full_extent.height) {
        const auto window = effective_window(initial_render);
        const auto pixels = std::uint64_t{window.width} * window.height;
        // Kernels use 32-bit dispatch indices. Avoid overflowing the estimate
        // even for an invalid extent that has not reached session validation.
        const auto film = plan_film_storage(
            std::min<std::uint64_t>(pixels, UINT32_MAX), initial_render.passes,
            optional_light_passes() && options.scheduler == LuisaPathScheduler::wavefront_staged,
            data->volume_metadata.has_volumes() || data->volume_metadata.stack_size != 0u,
            light_pass_buffer_count);
        std::uint64_t sppm_bytes = 0u;
        if (initial_render.integrator.caustics_method == contract::CausticsMethod::sppm) {
            const auto &sppm_cfg = initial_render.integrator.sppm;
            const auto photons = std::clamp<std::uint64_t>(
                sppm_cfg.photons_per_iteration ? sppm_cfg.photons_per_iteration : film.pixels,
                1u, 1ull << 30u);
            const auto cells = std::bit_ceil(photons);
            const bool want_sppm_pass = std::any_of(
                initial_render.passes.begin(), initial_render.passes.end(),
                [](const auto &p) { return p.kind == contract::PassKind::sppm_caustic; });
            const bool want_sppm_vol_pass = std::any_of(
                initial_render.passes.begin(), initial_render.passes.end(),
                [](const auto &p) { return p.kind == contract::PassKind::sppm_volume_caustic; });
            sppm_bytes += static_cast<std::uint64_t>(film.pixels) *
                          (sizeof(luisa::float2) + sizeof(luisa::uint));
            // Shared emit/CSR scratch + retry queues.
            sppm_bytes += photons * (sizeof(luisa::float4) + sizeof(luisa::uint) * 3u) +
                          cells * sizeof(luisa::uint);
            // Surface CSR photon map + optional pass film.
            sppm_bytes += photons * (sizeof(luisa::float4) + sizeof(luisa::uint) + 64u) +
                          cells * sizeof(luisa::uint) +
                          (want_sppm_pass ? static_cast<std::uint64_t>(film.pixels) * sizeof(luisa::float4) : 0u);
            if (sppm_cfg.volume) {
                sppm_bytes += photons * (sizeof(luisa::float4) + sizeof(luisa::uint) + 48u) +
                              cells * sizeof(luisa::uint) +
                              (want_sppm_vol_pass ? static_cast<std::uint64_t>(film.pixels) * sizeof(luisa::float4) : 0u);
            }
            if (sppm_cfg.guiding) {
                sppm_bytes += photons * sizeof(luisa::uint) * (sppm_cfg.volume ? 2u : 1u);
            }
        }
        data->ooc_post_geometry_reserve = post_geometry_reserve(frames, film.bytes() + sppm_bytes);
        LUISA_INFO("OOC render memory: pixels={} film_bytes={} sppm_bytes={} wavefront_frames={} reserve_bytes={}",
                   film.pixels, film.bytes(), sppm_bytes, frames, data->ooc_post_geometry_reserve);
    }
    for (const auto &vobj : data->volume_metadata.objects) {
        state.volume_object_instances.emplace(vobj.instance);
    }
    if (!state.volume_object_instances.empty()) {
        data->volume_boundary_accel.emplace(
            data->device.create_accel(static_scene_accel_option()));
        data->primary_to_volume_local_host.assign(
            snapshot.instances.size(), ~luisa::uint{0u});
    }
    if (data->volume_metadata.has_volumes()) {
        data->volume_shadow_guard_hits.emplace(
            data->device.create_buffer<luisa::uint>(1u));
    }
    data->volume_metadata.closure_allocation_budget =
        data->cycles_svm->compilation.max_closures;

    for (const auto &[id, shader_index] :
         data->cycles_svm->material_shader_indices) {
        static_cast<void>(shader_index);
        const auto identity =
            static_cast<std::uint32_t>(data->material_bindings.size());
        data->material_bindings.emplace(
            id, make_cycles_svm_material_binding(*data, id, 0u, 0u, identity));
    }
    if (snapshot.world_shader) {
        auto iter = data->material_bindings.find(*snapshot.world_shader);
        if (iter != data->material_bindings.end()) {
            data->world_surface = iter->second;
            if (iter->second.cycles_shader_index !=
                cycles_shader_identity::invalid_index) {
                data->cycles_background_shader_id =
                    cycles_shader_identity::background_light(
                        iter->second.cycles_shader_index,
                        snapshot.world_cast_shadow,
                        snapshot.world_visibility_mask);
            }
        }
    }

    auto cycles_bsdf_values =
        make_cycles_bsdf_table_values(snapshot.shader_color_space);
    data->cycles_bsdf_table_buffer =
        data->device.create_buffer<float>(cycles_bsdf_values.size());

    state.attribute_residency = build_scene_attribute_residency_plan(
        snapshot,
        data->cycles_svm->compilation,
        data->cycles_svm->material_shader_indices);
    for (const auto &[id, geometry] : snapshot.geometries) {
        const auto requires_pointiness =
            state.attribute_residency.geometry(id).contains(
                contract::cycles_pointiness_attribute_id);
        if (requires_pointiness && !geometry.pointiness_source) {
            diagnose(
                state.diagnostics,
                "Geometry '" + geometry.name +
                    "' uses Geometry.Pointiness but has no evaluated "
                    "point normals and original edges.");
        }
    }
    if (!state.diagnostics.empty()) {
        result.diagnostics = std::move(state.diagnostics);
        return result;
    }

    const auto attribute_count =
        state.attribute_residency.resident_binding_count;
    LUISA_INFO(
        "Psycles named-attribute residency: bindings={}/{} "
        "device_bytes={}/{}.",
        attribute_count,
        state.attribute_residency.source_binding_count,
        state.attribute_residency.resident_device_bytes,
        state.attribute_residency.source_device_bytes);

    const auto fixed_geometry_slots =
        (snapshot.geometries.size() + snapshot.curve_geometries.size()) *
        geometry_bindless_stride;
    auto bindless_slots = std::max<std::size_t>(fixed_geometry_slots, 1u);
    if (std::any_of(snapshot.geometries.begin(), snapshot.geometries.end(),
                    [](const auto &g) { return bool(g.second.refinement); })) {
        data->indexed_quads = std::make_shared<IndexedQuads>();
        data->indexed_quads->first_slot = static_cast<std::uint32_t>(bindless_slots);
        bindless_slots += IndexedQuads::heap_slots;
    }
    data->heap = data->device.create_bindless_array(bindless_slots);
    data->geometries.reserve(snapshot.geometries.size());
    state.uploads.reserve(snapshot.geometries.size());
    state.next_attribute_slot = static_cast<std::uint32_t>(fixed_geometry_slots);

    LightLinkUpload links;
    const auto &identities = data->cycles_svm->object_identities;
    if (!links.build(snapshot, identities)) {
        diagnose(result.diagnostics, "Light linking table exceeds addressable GPU memory.");
        return result;
    }
    state.stream.emplace(data->device.create_stream());
    data->light_link_object_count = identities.object_count;
    if (!links.words.empty()) {
        data->has_receiver_links = links.receivers;
        data->has_shadow_links = links.shadows;
        data->light_link_table.emplace(
            data->device.create_buffer<luisa::uint>(links.words.size()));
        *state.stream << data->light_link_table->copy_from(links.words.data());
        LUISA_INFO("Light links: receivers={}, shadows={}, bytes={}",
                   links.receivers, links.shadows, links.words.size() * sizeof(luisa::uint));
    }
    if (!links.contributions.empty()) {
        data->light_contributions.emplace(
            data->device.create_buffer<luisa::float2>(links.contributions.size()));
        *state.stream << data->light_contributions->copy_from(links.contributions.data());
    }
    *state.stream << data->cycles_bsdf_table_buffer.copy_from(
                         luisa::span{cycles_bsdf_values});
    state.ambient_occlusion_scene->upload_distance(
        *state.stream, data, snapshot.ambient_occlusion_distance);
    upload_cycles_svm_runtime(*state.stream, *data->cycles_svm);

    auto reset_compile_stream = [&]() {
        if (state.stream) {
            *state.stream << synchronize();
            state.stream.reset();
        }
        state.stream.emplace(data->device.create_stream());
    };
    if (!upload_scene_images(state, snapshot)) {
        result.diagnostics = std::move(state.diagnostics);
        return result;
    }
    reset_compile_stream();
    if (!upload_scene_geometry(state, snapshot) ||
        !upload_scene_instances(state, snapshot)) {
        result.diagnostics = std::move(state.diagnostics);
        return result;
    }
    reset_compile_stream();
    if (!upload_scene_lights(state, snapshot)) {
        result.diagnostics = std::move(state.diagnostics);
        return result;
    }
    if (state.stream) {
        *state.stream << synchronize();
        state.stream.reset();
    }

    result.data = std::move(state.data);
    result.delta_state = std::move(state.delta_state);
    result.diagnostics = std::move(state.diagnostics);
    return result;
}

}// namespace detail

contract::SceneCompilation LuisaPathTracerBackend::compile_scene(
    const SceneSnapshot &snapshot) {
    return compile_scene(snapshot, contract::RenderSettings{});
}

contract::SceneCompilation LuisaPathTracerBackend::compile_scene(
    const SceneSnapshot &snapshot, const contract::RenderSettings &initial_render) {
    contract::SceneCompilation result;
    auto compiled = detail::compile_scene_data(
        luisa::compute::Device{_device.impl_shared()}, _options, snapshot, initial_render);
    result.diagnostics = std::move(compiled.diagnostics);
    if (!result.diagnostics.empty() || !compiled.data) {
        return result;
    }
    result.scene = std::make_unique<LuisaCompiledScene>(
        std::move(compiled.data), std::move(compiled.delta_state));
    return result;
}

std::string luisa_compiled_scene_fatal_error(const contract::CompiledScene &scene) {
    const auto *luisa_scene = dynamic_cast<const LuisaCompiledScene *>(&scene);
    if (luisa_scene != nullptr && luisa_scene->data() &&
        luisa_scene->data()->virtual_texture_cache &&
        luisa_scene->data()->virtual_texture_cache->has_fatal_error()) {
        return luisa_scene->data()->virtual_texture_cache->fatal_error_message();
    }
    return {};
}

std::optional<std::string> luisa_compiled_scene_ooc_partition_stats_json(
    const contract::CompiledScene &scene) {
    const auto *luisa_scene = dynamic_cast<const LuisaCompiledScene *>(&scene);
    if (luisa_scene != nullptr && luisa_scene->data() &&
        luisa_scene->data()->ooc_instance_partition_cache) {
        return luisa_scene->data()->ooc_instance_partition_cache->stats_json();
    }
    return std::nullopt;
}

}// namespace psycles::luisa_backend
