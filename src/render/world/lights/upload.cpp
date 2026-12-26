#include <psycles/platform/host_profiler.h>
#include "upload.h"
#include <psycles/core/device/pack.h>
#include <psycles/scene/abi.h>

#include "analytic.h"
#include "../shaders/scene.h"
#include "environment.h"
#include "sampling.h"
#include "../upload.h"
#include "../volume_majorant.h"

#include <algorithm>
#include <set>
#include <span>

namespace psycles::render::detail {

bool upload_scene_lights(SceneUploadBuildState &state,
                         const scene::SceneSnapshot &snapshot) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.scene.upload_lights");
    auto &data = state.data;
    auto &stream = *state.stream;
    const auto &options = state.options;

    auto analytic_lights = AnalyticLightSceneComponent{}.build(snapshot, *data);
    if (!analytic_lights.ok()) {
        diagnose(state.diagnostics, analytic_lights.diagnostic);
        return false;
    }
    mark_caustics_shadow_lights(analytic_lights, *data);
    data->background = core::device::pack(analytic_lights.background);
    data->light_count = analytic_lights.regular_count;
    {
        std::uint32_t light_type_mask = 0u;
        bool has_caustics_lights = false;
        for (std::uint32_t i = 0u; i < analytic_lights.regular_count; ++i) {
            light_type_mask |= (1u << analytic_lights.device_lights[i].type);
            if ((analytic_lights.device_lights[i].flags & light_flag_caustics) !=
                0u) {
                has_caustics_lights = true;
            }
        }
        data->light_type_mask = light_type_mask;
        data->has_caustics_lights = has_caustics_lights;
    }
    data->portal_count = analytic_lights.portal_count;
    data->photon_only_light_count = analytic_lights.photon_only_count;
    data->emissive_triangle_count =
        static_cast<std::uint32_t>(state.emissive_triangles.size());
    if (data->background_shader_id != ~0u) {
        const auto &shader = data->shader_runtime->compilation.kernel_shaders.at(
            data->background_shader_id & scene::abi::shader_mask);
        data->environment_emission_is_constant =
            (shader.flags & compiler::svm::SD_HAS_CONSTANT_EMISSION) != 0;
        if (data->environment_emission_is_constant) {
            const float total_x = data->background.x + shader.constant_emission.x;
            const float total_y = data->background.y + shader.constant_emission.y;
            const float total_z = data->background.z + shader.constant_emission.z;
            data->environment_emission_is_zero =
                total_x == 0.0f && total_y == 0.0f && total_z == 0.0f;
        } else {
            data->environment_emission_is_zero = false;
        }
    } else {
        data->environment_emission_is_constant =
            !data->environment_texture_slot && data->environment_suns.empty() &&
            !data->nishita_environment;
        data->environment_emission_is_zero =
            data->environment_emission_is_constant &&
            data->background.x == 0.0f &&
            data->background.y == 0.0f &&
            data->background.z == 0.0f;
    }

    bool world_is_spatially_varying = false;
    if (snapshot.world_shader) {
        world_is_spatially_varying =
            material_metadata(*data, *snapshot.world_shader)
                .has_surface_spatial_varying;
    }
    // Cycles LightManager::test_enabled_lights enables the background when a
    // portal exists, independently of the world's MIS policy. Without a
    // portal it requires both MIS and a spatially varying raw surface graph.
    // A constant world with shadow exclusions also needs a sampled
    // connection. The ordinary continuation would hit an excluded
    // blocker before reaching the background.
    const bool linked_world = data->has_shadow_links && !world_is_spatially_varying &&
        (!snapshot.world_cast_shadow ||
         std::any_of(snapshot.instances.begin(), snapshot.instances.end(), [](const auto &entry) {
           const auto &links = entry.second.light_links;
           return links && links->exclude_world_shadow;
         }));
    const auto include_environment =
        data->background_shader_id != ~0u &&
        (data->portal_count != 0u ||
         (snapshot.world_sampling != scene::WorldSampling::none &&
          (world_is_spatially_varying || linked_world)));
    auto light_sampling = build_light_sampling_scene_upload(
        snapshot,
        *data,
        state.uploads,
        analytic_lights.regular_lights(),
        analytic_lights.regular_light_ids,
        analytic_lights.regular_shader_emission_estimates,
        state.emissive_triangles,
        state.emissive_triangle_areas,
        include_environment,
        options.build_light_tree);
    if (!light_sampling.ok()) {
        diagnose(state.diagnostics, light_sampling.diagnostic);
        return false;
    }
    data->light_distribution_count = light_sampling.distribution_count;
    data->triangle_area_pdf = light_sampling.triangle_area_pdf;
    data->light_selection_pdf = light_sampling.light_selection_pdf;
    data->environment_in_light_distribution =
        light_sampling.environment_in_distribution;
    data->light_tree_node_count =
        static_cast<std::uint32_t>(light_sampling.tree_nodes.size());
    data->light_tree_emitter_count =
        static_cast<std::uint32_t>(light_sampling.tree_emitters.size());
    data->light_tree_root = light_sampling.tree_root;
    data->light_tree_triangle_lookup_count = static_cast<std::uint32_t>(
        light_sampling.tree_triangle_lookup.size());
    data->light_tree_mesh_triangle_count = static_cast<std::uint32_t>(
        light_sampling.tree_mesh_triangles.size());
    LUISA_INFO(
        "Psycles light-sampling scene: emissive_triangles={}, "
        "analytic_lights={}, portals={}, environment={}, flat_emitters={}, "
        "light_tree_nodes={}, light_tree_emitters={}.",
        data->emissive_triangle_count,
        data->light_count,
        data->portal_count,
        data->environment_in_light_distribution,
        data->light_distribution_count,
        data->light_tree_node_count,
        data->light_tree_emitter_count);

    auto &delta = *state.delta_state;
    const auto instance_count = state.instances.size();
    delta.emissive_triangles = state.emissive_triangles;
    delta.emissive_triangle_geometries = state.emissive_triangle_geometries;
    delta.emissive_triangle_geometry_has_packed_meta =
        state.emissive_triangle_geometry_has_packed_meta;
    delta.emissive_triangle_areas = state.emissive_triangle_areas;

    const auto table_upload = SceneTableUploadComponent{}.upload(
        data,
        stream,
        {.geometries = state.geometry_gpu,
         .instances = state.instances,
         .ambient_occlusion_object_distances =
             state.ambient_occlusion_object_distances,
         .geometry_materials = state.geometry_materials,
         .override_materials = state.override_materials,
         .lights = analytic_lights.device_lights,
         .emissive_triangles = state.emissive_triangles,
         .emissive_triangle_geometries = state.emissive_triangle_geometries,
         .emissive_triangle_geometry_has_packed_meta =
             state.emissive_triangle_geometry_has_packed_meta,
         .light_distribution = light_sampling.distribution,
         .light_tree_nodes = light_sampling.tree_nodes,
         .light_tree_emitters = light_sampling.tree_emitters,
         .light_tree_emitter_mappings = light_sampling.tree_emitter_mappings,
         .light_tree_triangle_emitter_mappings =
             light_sampling.tree_triangle_emitter_mappings,
         .light_tree_mesh_triangles = light_sampling.tree_mesh_triangles,
         .light_tree_triangle_lookup = light_sampling.tree_triangle_lookup,
         .geometry_uploads = std::span<const GeometryUpload>{
             state.uploads.data(), state.uploads.size()},
         .instances_mapped = delta.instances_mapped});
    if (!table_upload.ok()) {
        diagnose(state.diagnostics, table_upload.diagnostic);
        return false;
    }
    // Table upload is now synchronized. Reuse the original array for deltas
    // and leave an inert, empty-scene device record out of the host domain.
    if (instance_count) { delta.instance_gpu = std::move(state.instances); }
    data->tlas_build_count = 1u;

    const auto majorants = VolumeMajorantSceneComponent{}.plan(data, snapshot);
    if (!majorants.ok()) {
        diagnose(state.diagnostics, majorants.diagnostic);
        return false;
    }
    data->volume_majorant_plan =
        std::make_shared<VolumeMajorantScenePlan>(majorants);

    configure_background_sampling(*data, snapshot, include_environment);

    delta.include_environment = include_environment;
    delta.light_type_mask = data->light_type_mask;
    delta.has_caustics_lights = data->has_caustics_lights;
    delta.portal_count = data->portal_count;
    delta.light_distribution_count = data->light_distribution_count;
    delta.light_tree_node_count = data->light_tree_node_count;
    delta.environment_in_light_distribution =
        data->environment_in_light_distribution;
    delta.intersectable_light_type_mask = data->intersectable_light_type_mask;
    delta.any_intersectable_light_camera_visible =
        data->any_intersectable_light_camera_visible;
    delta.any_intersectable_light_indirect_mis =
        data->any_intersectable_light_indirect_mis;
    if (data->shader_runtime) {
        delta.material_shader_indices = data->shader_runtime->material_shader_indices;
    }
    if (!delta.emissive_triangles.empty()) {
        std::set<std::uint32_t> emissive_geometries;
        for (const auto &tri : delta.emissive_triangles) {
            emissive_geometries.emplace(tri.geometry_index);
        }
        delta.light_tree_uploads.resize(state.uploads.size());
        for (const auto g_idx : emissive_geometries) {
            if (g_idx < state.uploads.size()) {
                delta.light_tree_uploads[g_idx].positions =
                    state.uploads[g_idx].positions;
                delta.light_tree_uploads[g_idx].triangles =
                    state.uploads[g_idx].triangles;
                delta.light_tree_uploads[g_idx].intersection_positions =
                    state.uploads[g_idx].intersection_positions;
            }
        }
    }
    return true;
}

}// namespace psycles::render::detail
