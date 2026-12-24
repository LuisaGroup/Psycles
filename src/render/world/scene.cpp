#include <psycles/platform/cost_model.h>
#include <psycles/render/schedule/renderer.h>
#include "geometry_upload.h"
#include "light_links.h"
#include "images_upload.h"
#include "instances_upload.h"
#include "lights_upload.h"
#include "upload_internal.h"

#include "../shaders/context/shader_identity.h"
#include "../schedule/memory/geometry_residency_plan.h"
#include "../sensors/film/optional_light_passes.h"
#include "../sensors/film/sampling.h"
#include "geometry/indexed_quads.h"
#include "../schedule/memory/ooc/instance_partition_cache.h"
#include "bsdf_tables.h"
#include "shader_scene.h"
#include "compiled_scene.h"
#include "../sensors/film/light_pass.h"
#include "../sensors/film/layout.h"
#include "../schedule/memory/render_memory.h"
#include <psycles/render/integrators/integrator.h>
#include "../integrators/transport/integrator_limits.h"
#include "../schedule/memory/vt/cache.h"
#include "../schedule/memory/ooc/accel_cache.h"
#include <psycles/render/shaders/nodes/color_nodes.h>

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/measured_brdf.h>
#include <psycles/scene/optical_table.h>
#include <psycles/scene/beam_diffusion.h>
#include <psycles/render/surfaces/bsdf_tables.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/render/spectra/spectrum.h>

#include <cstdlib>
#include <set>

namespace psycles::render {
using namespace detail;

namespace detail {

namespace {
[[nodiscard]] bool check_measured_tables(const scene::SceneSnapshot &snapshot) {
    namespace table = scene::measured_brdf;
    namespace optical = scene::optical_table;
    std::set<std::uint32_t> offsets, optics, beams;
    if (snapshot.measured_brdf_tables) {
        std::span<const float> values{*snapshot.measured_brdf_tables};
        if (values.size() > UINT32_MAX - surfaces::bsdf_lut::total_size) { return false; }
        std::uint32_t offset = 0u;
        while (!values.empty()) {
            const auto count = values[table::length];
            if (!(count >= 2.f && count <= float(table::max_table_size))) {
                return false;
            }
            const auto n = static_cast<std::uint32_t>(count);
            if (n > values.size()) { return false; }
            if (values[optical::kind] == optical::tag) {
                if (!optical::valid_table(values.first(n))) { return false; }
                optics.insert(offset + 1u);
            } else if (values[optical::kind] == scene::beam_diffusion::tag) {
                if (!scene::beam_diffusion::valid_table(values.first(n))) { return false; }
                beams.insert(offset + 1u);
            } else {
                if (!table::valid_table(values.first(n))) { return false; }
                offsets.insert(offset);
            }
            offset += n;
            values = values.subspan(n);
        }
    }
    for (const auto &[id, material] : snapshot.materials) {
        static_cast<void>(id);
        for (const auto &node : material.shader.nodes()) {
            if (node.type == compiler::node_type::scattering_bsdf) {
                const auto model = node.properties.find("Model");
                const auto *name = model == node.properties.end() ? nullptr :
                    std::get_if<std::string>(&model->second.value);
                const bool beam = name && *name == "SUBSURFACE";
                if (const auto it = node.properties.find("DiffusionTable"); it != node.properties.end()) {
                    const auto *handle = std::get_if<std::uint64_t>(&it->second.value);
                    if (!handle || *handle > UINT32_MAX || (beam != (*handle != 0u)) ||
                        (*handle && !beams.contains(static_cast<std::uint32_t>(*handle)))) { return false; }
                } else if (beam) { return false; }
                if (const auto it = node.properties.find("OpticalTable"); it != node.properties.end()) {
                    const auto *handle = std::get_if<std::uint64_t>(&it->second.value);
                    if (!handle || *handle > UINT32_MAX || (beam && *handle) ||
                        (*handle && !optics.contains(static_cast<std::uint32_t>(*handle)))) { return false; }
                }
            }
            if (node.type != compiler::node_type::measured_bsdf) { continue; }
            const auto it = node.properties.find("TableOffset");
            const auto *offset = it == node.properties.end()
                ? nullptr : std::get_if<std::uint64_t>(&it->second.value);
            if (!offset || *offset > UINT32_MAX ||
                !offsets.contains(static_cast<std::uint32_t>(*offset))) { return false; }
        }
    }
    return true;
}
} // namespace

CompiledSceneDataResult compile_scene_data(
    luisa::compute::Device device,
    const EngineConfig &options,
    const scene::SceneSnapshot &snapshot,
    const scene::RenderSettings &initial_render) {
    CompiledSceneDataResult result;
    if (!device) {
        diagnose(result.diagnostics, "Luisa device is invalid.");
        return result;
    }
    if (!check_measured_tables(snapshot)) {
        diagnose(result.diagnostics, "Invalid optical, diffusion or measured BRDF table or shader offset.");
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
    state.data = std::make_shared<SceneData>();
    state.delta_state = std::make_shared<SceneDeltaHostState>();
    state.delta_state->options = options;

    auto &data = state.data;
    data->device = luisa::compute::Device{device.impl_shared()};
    data->tuning = options.tuning;
    // Probe once per scene compile; every host/JIT branch reads this resolved
    // capability set instead of branching on the backend name.
    data->device_features =
        platform::query_device_features(data->device, data->tuning.device_features);
    data->dstorage_runtime = std::make_shared<platform::DStorageRuntime>(
        data->device, data->device_features);
    if (data->tuning.device_features.print_device_features) {
      LUISA_INFO("Psycles device features: {}",
                 platform::format_device_features(data->device_features,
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
    data->spectrum_cache = std::make_shared<SpectrumCache>(
        data->device, data->shader_color_space);
    data->cycles_background_object_index =
        scene::cycles_background_object_index_of(snapshot).value_or(
            shaders::identity::invalid_index);
    data->cycles_background_light_group =
        scene::cycles_background_light_group_of(snapshot);
    data->world_visibility_mask = snapshot.world_visibility_mask;
    data->world_max_bounces = snapshot.world_max_bounces;
    data->cycles_background_shader_flags =
        shaders::identity::background_light_flags(
            snapshot.world_cast_shadow, snapshot.world_visibility_mask);

    state.delta_state->apply_static_mesh_bvh =
        data->tuning.apply_static_mesh_bvh && data->has_cycles_compat;

    const auto material_reachability =
        build_scene_material_reachability(snapshot);
    {
        std::string diagnostic;
        const bool enable_texture_derivatives =
            texture_mip_mode_uses_mipmaps(
                options.direct_texture_mip_mode) ||
            (options.virtual_texture_cache.enabled &&
             texture_mip_mode_uses_mipmaps(
                 options.virtual_texture_cache.mip_mode));
        data->shader_runtime = build_shader_runtime(
            data, snapshot, diagnostic, enable_texture_derivatives);
        if (!data->shader_runtime) {
            diagnose(
                state.diagnostics,
                "Cycles 5.2 SVM scene compilation: " + diagnostic + ".");
            result.diagnostics = std::move(state.diagnostics);
            return result;
        }
    }
    data->cycles_background_object_index =
        data->shader_runtime->object_identities.background_index.value_or(
            shaders::identity::invalid_index);
    for (const auto material_id : material_reachability.surface_materials) {
        const auto &metadata = material_metadata(*data, material_id);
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
        data->shader_runtime->compilation, ao_triangle_instance_count);
    state.ambient_occlusion_scene->initialize(
        data, options.ooc_accel_cache.enabled);
    if (options.ooc_accel_cache.enabled &&
        state.ambient_occlusion_scene->local_enabled()) {
        const auto local_raytrace_materials =
            state.ambient_occlusion_scene->collect_local_raytrace_materials(
                *data->shader_runtime, material_reachability.surface_materials);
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
        std::set<scene::MaterialId> volume_materials;
        for (const auto &[material_id, shader_index] :
             data->shader_runtime->material_shader_indices) {
            if (shader_index <
                    data->shader_runtime->compilation.shader_metadata.size() &&
                data->shader_runtime->compilation.shader_metadata[shader_index]
                    .has_volume) {
                volume_materials.emplace(material_id);
            }
        }
        data->volume_metadata =
            VolumeSceneMetadataComponent{}.analyze(snapshot, volume_materials);
    }
    const bool wavefront = uses_wavefront_frames(
        {data->device, initial_render.integrator.integrator_config, 0u, options.scheduler});
    const auto frames = wavefront ? options.wavefront_frame_capacity : 0u;
    if (options.ooc_accel_cache.enabled && options.adaptive_wavefront_capacity) {
        data->ooc_wavefront_capacity = frames;
    }

    std::uint64_t primary_visible_instances = 0ull;
    std::uint64_t caustics_caster_tri_count = 0ull;
    std::uint64_t caustics_caster_obj_count = 0ull;
    std::uint64_t estimated_emissive_tris = 0ull;
    const auto is_emissive_material = [&](scene::MaterialId mat_id) noexcept {
        const auto it = data->shader_runtime->material_shader_indices.find(mat_id);
        if (it == data->shader_runtime->material_shader_indices.end() ||
            it->second >= data->shader_runtime->compilation.kernel_shaders.size()) {
            return false;
        }
        const auto flags = static_cast<std::uint32_t>(
            data->shader_runtime->compilation.kernel_shaders[it->second].flags);
        return (flags & (compiler::svm::SD_MIS_FRONT |
                         compiler::svm::SD_MIS_BACK)) != 0u;
    };
    for (const auto &[instance_id, inst] : snapshot.instances) {
        (void)instance_id;
        if (!inst.hidden_in_primary_tlas) {
            ++primary_visible_instances;
        }
        if (const auto geo_it = snapshot.geometries.find(inst.geometry);
            geo_it != snapshot.geometries.end()) {
            if (inst.is_caustics_caster) {
                caustics_caster_tri_count += geo_it->second.triangles.size();
                ++caustics_caster_obj_count;
            }
            if (!inst.hidden_in_primary_tlas) {
                const auto &slots = !inst.material_overrides.empty()
                                        ? inst.material_overrides
                                        : geo_it->second.material_slots;
                const bool any_emissive = std::any_of(
                    slots.begin(), slots.end(), is_emissive_material);
                if (any_emissive) {
                    estimated_emissive_tris += geo_it->second.triangles.size();
                }
            }
        }
    }
    const bool any_ptex =
        std::any_of(snapshot.geometries.begin(), snapshot.geometries.end(),
                    [](const auto &kv) {
                        return !kv.second.triangle_ptex_face_data.empty() ||
                               !kv.second.triangle_ptex_face_id.empty();
                    }) ||
        std::any_of(snapshot.images.begin(), snapshot.images.end(),
                    [](const auto &kv) {
                        return kv.second.source_format == "ptx" ||
                               kv.second.source_format == "ptex";
                    });
    const auto sampling_support = film_sampling_support(
        initial_render.integrator, options.batch_film.samples,
        data->volume_metadata.has_volumes(), options.next_event_estimation);
    const bool volume_enabled =
        data->volume_metadata.has_volumes() || data->volume_metadata.stack_size != 0u;
    const bool sppm_enabled = initial_render.integrator.sppm.enabled;
    const bool caustics_active = sppm_enabled ||
        (!initial_render.integrator.caustics_solver.empty() &&
         (initial_render.integrator.reflective_caustics ||
          initial_render.integrator.refractive_caustics));

    const WavefrontMemoryEstimate wf_est = estimate_wavefront_bytes(
        WavefrontMemoryEstimateInput{
            .enabled = wavefront && frames != 0u,
            .frame_capacity = frames,
            .spectral_enabled = sampling_support.spectral,
            .volume_enabled = volume_enabled,
            .ptex_enabled = any_ptex,
            .subsurface_enabled = data->has_subsurface,
            .caustics_active = caustics_active,
            .has_fallback_light_shader = false,
            .shadow_spatial_sort = true,
        });
    data->ooc_wavefront_frame_bytes =
        wf_est.frame_bytes != 0ull ? wf_est.frame_bytes : wavefront_reserve_per_frame;

    std::uint64_t film_pixels = 0ull;
    std::uint64_t film_bytes =
        (options.ooc_accel_cache.enabled ||
         (options.virtual_texture_cache.enabled && !options.virtual_texture_cache.gpu_cache_budget_bytes))
            ? planner_unknown_film_fallback_bytes : 0ull;
    std::uint64_t sppm_bytes = 0ull;
    std::uint32_t film_w = 0u;
    std::uint32_t film_h = 0u;
    bool want_sppm_pass = false;
    bool want_sppm_vol_pass = false;
    FrameResidency frame;
    frame.film_bytes = [&](std::uint64_t pixels) {
        const auto film = plan_film_storage(
            std::min<std::uint64_t>(pixels, UINT32_MAX), initial_render.passes,
            options.tuning.recording.optional_light_passes && options.scheduler == PathScheduler::wavefront_staged,
            volume_enabled,
            light_pass_buffer_count);
        return film.bytes() + (initial_render.sample_limit
            ? film.pixels * sizeof(luisa::float4) * initial_render.sample_limit->scratch_planes()
            : 0ull);
    };
    if (initial_render.full_extent.width && initial_render.full_extent.height) {
        const auto window = effective_window(initial_render);
        film_w = window.width;
        film_h = window.height;
        const auto &batch = options.batch_film;
        const auto plugin = IntegratorRegistry::instance().find(
            initial_render.integrator.integrator_config);
        const auto cap = batch.tile_limit;
        const bool forced = cap.width || cap.height;
        const bool eligible = batch.samples && window.width && window.height &&
            window.width <= initial_render.full_extent.width &&
            window.height <= initial_render.full_extent.height &&
            window.x <= initial_render.full_extent.width - window.width &&
            window.y <= initial_render.full_extent.height - window.height &&
            std::uint64_t{window.width} * window.height <= UINT32_MAX &&
            plugin && plugin->support().tiled_film &&
            !sppm_enabled &&
            !options.path_trace && !options.texture_lod_telemetry &&
            !options.surface_closure_count_histogram;
        if (forced && (!eligible || !cap.width || !cap.height)) {
            diagnose(result.diagnostics, "Film tiles require a complete path-tracing batch without SPPM or debug trace passes.");
            return result;
        }
        frame.grid.window = window;
        if (eligible) {
            frame.grid.halo = sampling_support.halo;
            frame.auto_tile = !forced;
            if (forced) frame.grid = frame.grid.bounded(cap);
        }
        film_pixels = std::min<std::uint64_t>(frame.grid.pixels(), UINT32_MAX);
        film_bytes = frame.film_bytes(film_pixels);
        want_sppm_pass = std::any_of(
            initial_render.passes.begin(), initial_render.passes.end(),
            [](const auto &p) { return p.kind == scene::PassKind::sppm_caustic; });
        want_sppm_vol_pass = std::any_of(
            initial_render.passes.begin(), initial_render.passes.end(),
            [](const auto &p) { return p.kind == scene::PassKind::sppm_volume_caustic; });
        sppm_bytes = estimate_sppm_device_bytes(
            SppmMemoryEstimateInput{
                .enabled = sppm_enabled,
                .width = window.width,
                .height = window.height,
                .photons_per_iteration = initial_render.integrator.sppm.photons_per_iteration,
                .volume_enabled = initial_render.integrator.sppm.volume,
                .guiding_enabled = initial_render.integrator.sppm.guiding,
                .want_surface_pass = want_sppm_pass,
                .want_volume_pass = want_sppm_vol_pass,
                .light_count = snapshot.lights.size(),
                .emissive_tri_count = estimated_emissive_tris,
                .caustics_caster_tri_count = caustics_caster_tri_count,
                .caustics_caster_obj_count = caustics_caster_obj_count,
            });
    }

    const bool ooc_partition_expected =
        snapshot.partitioned_instances != nullptr &&
        !snapshot.partitioned_instances->records.empty() &&
        !snapshot.partitioned_instances->cells.empty();
    const std::uint64_t expected_tlas_instances =
        primary_visible_instances +
        (ooc_partition_expected ? snapshot.partitioned_instances->cells.size() : 0ull);
    data->vram_plan.initialized = true;
    data->vram_plan.ooc_enabled = options.ooc_accel_cache.enabled;
    data->vram_plan.requested_wavefront_frames = frames;
    data->vram_plan.stage_c_inputs = StageCLedgerInputs{
        .tlas_instance_count = expected_tlas_instances,
        .cycles_object_count = snapshot.instances.size(),
        .light_count = snapshot.lights.size(),
        .emissive_tri_count = estimated_emissive_tris,
        .light_tree_node_count =
            (snapshot.lights.size() + estimated_emissive_tris) * 2ull,
        .has_ambient_occlusion = snapshot.ambient_occlusion_distance > 0.0f,
        .ooc_partition_enabled = ooc_partition_expected,
        .partition_slot_count =
            ooc_partition_expected ? options.ooc_instance_partition.max_resident_slots : 0u,
        .partition_page_record_count =
            ooc_partition_expected ? snapshot.partitioned_instances->records.size() : 0ull,
        .caustics_caster_enabled = caustics_active || sppm_enabled,
        .caustics_caster_tri_count = caustics_caster_tri_count,
        .caustics_caster_obj_count = caustics_caster_obj_count,
        .bindless_slots =
            (snapshot.geometries.size() + snapshot.curve_geometries.size()) *
            geometry_bindless_stride,
    };
    const auto pass_memory = plan_integrator_memory({
        data->device, initial_render.integrator.integrator_config,
        static_cast<std::uint32_t>(film_pixels), options.scheduler,
        options.batch_film.samples,
        cycles_kernel_bounce_limits(
            {.maximum = initial_render.integrator.max_bounces},
            initial_render.integrator.maximum_bounces_include_direct).maximum,
        data->has_subsurface, data->kernel_shader_count()});
    data->vram_plan.stage_d_inputs = StageDLedgerInputs{
        .film_bytes = film_bytes,
        .sppm_bytes = sppm_bytes,
        .wavefront = wf_est,
        .resolved_staging_bytes = std::min<std::uint64_t>(
            film_pixels * 16ull, 8ull << 20u),
        .session_misc_bytes = 64ull << 20u,
        .environment_cdf = snapshot.world_equal_area_frame &&
                                   snapshot.world_sampling == scene::WorldSampling::automatic
                               ? equal_area_cdf_memory(snapshot.world_sample_map_resolution)
                               : EnvironmentCdfMemory{},
        .pass_memory = pass_memory,
    };
    data->vram_plan.initial_ledger = build_stage_lifetime_ledger(
        0ull, 0ull, 0ull, data->vram_plan.stage_c_inputs, data->vram_plan.stage_d_inputs);
    data->ooc_post_geometry_reserve =
        data->vram_plan.initial_ledger.post_blas_steady_bytes();
    if (options.ooc_accel_cache.enabled || sppm_bytes > 0ull || pass_memory.retained > 0ull) {
        LUISA_INFO(
            "[ResidencyPlanner] Stage-0 compile estimate: pixels={} film_bytes={} sppm_bytes={} "
            "wf_frames={} wf_frame_bytes={} wf_steady_bytes={} stage_c_steady_bytes={} "
            "post_blas_steady_bytes={} post_blas_peak_reserve_bytes={} pass_bytes={}",
            film_pixels, film_bytes, sppm_bytes, frames, data->ooc_wavefront_frame_bytes,
            wf_est.steady_bytes, data->vram_plan.initial_ledger.stage_c_steady_bytes(),
            data->ooc_post_geometry_reserve,
            data->vram_plan.initial_ledger.post_blas_peak_reserve_bytes(), pass_memory.retained);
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
        // Opt-in diagnostics keep the first exhausted shadow ray, alongside
        // the existing count. The default shader and storage remain unchanged.
        const auto audit = std::getenv("PSYCLES_VOLUME_SHADOW_AUDIT") != nullptr;
        data->volume_shadow_guard_hits.emplace(
            data->device.create_buffer<luisa::uint>(audit ? 18u : 1u));
    }
    data->volume_metadata.closure_allocation_budget =
        data->shader_runtime->compilation.max_closures;

    for (const auto &[id, shader_index] :
         data->shader_runtime->material_shader_indices) {
        static_cast<void>(shader_index);
        const auto identity =
            static_cast<std::uint32_t>(data->material_bindings.size());
        data->material_bindings.emplace(
            id, make_material_binding(*data, id, 0u, 0u, identity));
    }
    if (snapshot.world_shader) {
        auto iter = data->material_bindings.find(*snapshot.world_shader);
        if (iter != data->material_bindings.end()) {
            data->world_surface = iter->second;
            if (iter->second.cycles_shader_index !=
                shaders::identity::invalid_index) {
                data->cycles_background_shader_id =
                    shaders::identity::background_light(
                        iter->second.cycles_shader_index,
                        snapshot.world_cast_shadow,
                        snapshot.world_visibility_mask);
            }
        }
    }

      if (std::getenv("PSYCLES_SVM_BINDING_AUDIT")) {
          const auto &runtime = *data->shader_runtime;
          for (const auto &[id, shader_index] : runtime.material_shader_indices) {
              const auto &meta = runtime.compilation.shader_metadata.at(shader_index);
              LUISA_INFO("PSYCLES_SVM_MATERIAL id={} shader={} surface={} volume={} "
                         "closures={} bump={} spatial={} transparent={}",
                         id.value, shader_index, meta.has_surface, meta.has_volume,
                         meta.surface_num_closures, meta.has_bump_from_surface || meta.has_bump_from_displacement,
                         meta.has_surface_spatial_varying, meta.has_surface_transparent);
          }
          for (std::size_t i = 0u; i < runtime.image_bindings.size(); ++i) {
              const auto &binding = runtime.image_bindings[i];
              const auto &image = runtime.compilation.images[i];
              LUISA_INFO("PSYCLES_SVM_IMAGE index={} id={} texture_slot={} sampler={}",
                         i, image.resource_id, binding.texture_slot, binding.sampler);
          }
      }
      auto cycles_bsdf_values =
          make_cycles_bsdf_table_values(snapshot.shader_color_space);
      if (snapshot.measured_brdf_tables) {
          const auto &tables = *snapshot.measured_brdf_tables;
          cycles_bsdf_values.insert(cycles_bsdf_values.end(), tables.begin(), tables.end());
      }
      data->cycles_bsdf_table_buffer =
          data->device.create_buffer<float>(cycles_bsdf_values.size());
      auto cycles_color_values =
          shaders::color::build_color_table_host();
      data->cycles_color_nodes_table = data->device.create_buffer<luisa::float4>(
          cycles_color_values.size());

    state.attribute_residency = build_scene_attribute_residency_plan(
        snapshot,
        data->shader_runtime->compilation,
        data->shader_runtime->material_shader_indices);
    for (const auto &[id, geometry] : snapshot.geometries) {
        const auto requires_pointiness =
            state.attribute_residency.geometry(id).contains(
                scene::cycles_pointiness_attribute_id);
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

    if (std::getenv("PSYCLES_VRAM_TRACE")) {
        const auto &r = state.attribute_residency;
        LUISA_INFO("[VRAM] mesh attribute requests: triangles={} default_tangent_triangles={} "
                   "random_per_island_triangles={}", r.triangles,
                   r.default_tangent_triangles, r.random_per_island_triangles);
    }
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
    const auto &identities = data->shader_runtime->object_identities;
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
                           luisa::span{cycles_bsdf_values})
                    << data->cycles_color_nodes_table.copy_from(
                           luisa::span{cycles_color_values});
    state.ambient_occlusion_scene->upload_distance(
        *state.stream, data, snapshot.ambient_occlusion_distance);
    upload_shader_runtime(*state.stream, *data->shader_runtime);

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
    auto *const vt = data->virtual_texture_cache.get();
    if (vt && vt->storage_pending()) {
        auto &plan = data->vram_plan;
        plan.stage_d_inputs.pending_vt_bytes = vt->storage_reserve_bytes(plan.initial_ledger);
        plan.initial_ledger = plan.current_ledger(0u, 0u, 0u);
        data->ooc_post_geometry_reserve = plan.initial_ledger.post_blas_steady_bytes();
    }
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
    if (data->vram_plan.initialized) {
        data->vram_plan.stage_d_inputs.pending_vt_bytes = 0u;
        data->vram_plan.stage_d_inputs.environment_cdf = data->background_equal_area_frame
            ? equal_area_cdf_memory(data->background_map_width)
            : EnvironmentCdfMemory{};
        if (data->ooc_instance_partition_cache) {
            const auto pstats = data->ooc_instance_partition_cache->stats();
            const std::uint64_t slot_cap =
                (32ull << 20u) +
                std::max<std::uint64_t>(
                    options.ooc_instance_partition.max_resident_slots, 1u) *
                    (16ull << 20u);
            data->vram_plan.stage_c_inputs.measured_partition_bytes =
                std::min<std::uint64_t>(pstats.reserved_bytes, slot_cap);
        }
        if (data->caustics_caster_triangle_count > 0u ||
            data->caustics_caster_object_count > 0u) {
            data->vram_plan.stage_c_inputs.caustics_caster_tri_count =
                data->caustics_caster_triangle_count;
            data->vram_plan.stage_c_inputs.caustics_caster_obj_count =
                data->caustics_caster_object_count;
            data->vram_plan.stage_c_inputs.measured_caustics_caster_bytes =
                static_cast<std::uint64_t>(data->caustics_caster_triangle_count) *
                    sizeof(CausticsCasterTriangleGpu) +
                static_cast<std::uint64_t>(data->caustics_caster_object_count) *
                    sizeof(CausticsCasterObjectGpu);
        }
        data->vram_plan.stage_c_inputs.emissive_tri_count = data->emissive_triangle_count;
        if (data->light_tree_node_count > 0u) {
            data->vram_plan.stage_c_inputs.light_tree_node_count =
                data->light_tree_node_count;
        }
        data->vram_plan.stage_c_inputs.has_ambient_occlusion = data->has_ambient_occlusion;
        if (sppm_enabled && film_w > 0u && film_h > 0u) {
            data->vram_plan.stage_d_inputs.sppm_bytes = estimate_sppm_device_bytes(
                SppmMemoryEstimateInput{
                    .enabled = true,
                    .width = film_w,
                    .height = film_h,
                    .photons_per_iteration =
                        initial_render.integrator.sppm.photons_per_iteration,
                    .volume_enabled = initial_render.integrator.sppm.volume,
                    .guiding_enabled = initial_render.integrator.sppm.guiding,
                    .want_surface_pass = want_sppm_pass,
                    .want_volume_pass = want_sppm_vol_pass,
                    .light_count = snapshot.lights.size(),
                    .emissive_tri_count = data->emissive_triangle_count,
                    .caustics_caster_tri_count = data->caustics_caster_triangle_count,
                    .caustics_caster_obj_count = data->caustics_caster_object_count,
                });
        }
        data->vram_plan.initial_ledger = build_stage_lifetime_ledger(
            0ull, 0ull, 0ull, data->vram_plan.stage_c_inputs,
            data->vram_plan.stage_d_inputs);
        data->ooc_post_geometry_reserve =
            data->vram_plan.initial_ledger.post_blas_steady_bytes();
    }
    // MNEE is the frontends' default method, including scenes in which the
    // solver never runs. Its eligibility is known after object/light upload.
    if (!initial_render.integrator.caustics_solver.empty() &&
        data->scene_has_mnee_caustics()) {
        if (frame.grid.tiled()) {
            diagnose(result.diagnostics, "Film tiles cannot be forced with active manifold caustics.");
            return result;
        }
        frame.auto_tile = false;
    }
    if (state.stream) {
        *state.stream << synchronize();
        // The last geometry consumers (including the light tables) are done.
        // Incremental light updates own their emissive meshes. Drop the remaining
        // position and index copies before allocating the texture atlas.
        state.uploads.clear();
        if (vt && vt->storage_pending()) {
            auto &plan = data->vram_plan;
            frame.adaptive_frames = data->ooc_wavefront_capacity;
            frame.frame_bytes = data->ooc_wavefront_frame_bytes;
            vt->commit_storage(*state.stream, plan.initial_ledger, &frame);
            plan.stage_d_inputs.film_bytes = plan.initial_ledger.stage_d_film_bytes;
            plan.stage_d_inputs.wavefront.steady_bytes =
                plan.initial_ledger.stage_d_wavefront_steady_bytes;
            data->ooc_wavefront_capacity = frame.adaptive_frames;
            data->ooc_post_geometry_reserve = plan.initial_ledger.post_blas_steady_bytes();
            if (vt->has_fatal_error()) {
                diagnose(result.diagnostics, vt->fatal_error_message());
                return result;
            }
            trace_vram(data->device, "vt_storage_committed", &*state.stream);
        }
        state.stream.reset();
    }

    data->film_grid = frame.grid;
    if (frame.grid.tiled()) {
        const auto work = frame.grid.tile(0u).work;
        LUISA_INFO("[ResidencyPlanner] Film windows: mode={} grid={}x{} work={}x{} halo={} "
                   "film_bytes={} reserved_frames={}",
                   frame.auto_tile ? "auto" : "fixed", frame.grid.columns, frame.grid.rows,
                   work.width, work.height, frame.grid.halo,
                   data->vram_plan.initial_ledger.stage_d_film_bytes,
                   data->ooc_wavefront_capacity ? data->ooc_wavefront_capacity : frames);
    }
    result.data = std::move(state.data);
    result.delta_state = std::move(state.delta_state);
    result.diagnostics = std::move(state.diagnostics);
    return result;
}

}// namespace detail

scene::SceneCompilation Engine::compile_scene(
    const SceneSnapshot &snapshot) {
    return compile_scene(snapshot, scene::RenderSettings{});
}

scene::SceneCompilation Engine::compile_scene(
    const SceneSnapshot &snapshot, const scene::RenderSettings &initial_render) {
    [[maybe_unused]] const platform::CostModelScope cost_output{_options.tuning.cost_model_dir};
    scene::SceneCompilation result;
    auto compiled = detail::compile_scene_data(
        luisa::compute::Device{_device.impl_shared()}, _options, snapshot, initial_render);
    result.diagnostics = std::move(compiled.diagnostics);
    if (!result.diagnostics.empty() || !compiled.data) {
        return result;
    }
    result.scene = std::make_unique<DeviceScene>(
        std::move(compiled.data), std::move(compiled.delta_state));
    return result;
}

std::string compiled_scene_fatal_error(const scene::CompiledScene &scene) {
    const auto *luisa_scene = dynamic_cast<const DeviceScene *>(&scene);
    if (luisa_scene != nullptr && luisa_scene->data() &&
        luisa_scene->data()->virtual_texture_cache &&
        luisa_scene->data()->virtual_texture_cache->has_fatal_error()) {
        return luisa_scene->data()->virtual_texture_cache->fatal_error_message();
    }
    return {};
}

std::optional<std::string> compiled_scene_ooc_partition_stats_json(
    const scene::CompiledScene &scene) {
    const auto *luisa_scene = dynamic_cast<const DeviceScene *>(&scene);
    if (luisa_scene != nullptr && luisa_scene->data() &&
        luisa_scene->data()->ooc_instance_partition_cache) {
        return luisa_scene->data()->ooc_instance_partition_cache->stats_json();
    }
    return std::nullopt;
}

}// namespace psycles::render
