#include <psycles/platform/host_profiler.h>
#include <psycles/platform/cost_model.h>
#include <psycles/core/device/pack.h>
#include <psycles/scene/abi.h>
#include <psycles/render/lenses/table.h>
#include "compiled_scene.h"
#include "upload_internal.h"
#include "lights/links.h"

#include "../shaders/context/shader_identity.h"
#include "../schedule/memory/ooc/instance_partition_cache.h"
#include "lights/analytic.h"
#include "shaders/scene.h"
#include "lights/environment.h"
#include "lights/sampling.h"
#include "upload.h"
#include "volume_majorant.h"
#include "../schedule/memory/vt/cache.h"

#include <psycles/core/transform.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace psycles::render::detail {
namespace {

[[nodiscard]] compiler::svm::PackedTransform
pack_kernel_transform(const Mat4f &matrix) noexcept {
    const auto &e = matrix.elements;
    return {
        .x = {e[0u], e[4u], e[8u], e[12u]},
        .y = {e[1u], e[5u], e[9u], e[13u]},
        .z = {e[2u], e[6u], e[10u], e[14u]},
    };
}

[[nodiscard]] bool transform_has_negative_scale(
    const Mat4f &transform) noexcept {
    const auto &e = transform.elements;
    const Vec3f c0{e[0u], e[1u], e[2u]};
    const Vec3f c1{e[4u], e[5u], e[6u]};
    const Vec3f c2{e[8u], e[9u], e[10u]};
    const Vec3f c01{c0.y * c1.z - c0.z * c1.y,
                    c0.z * c1.x - c0.x * c1.z,
                    c0.x * c1.y - c0.y * c1.x};
    return (c01.x * c2.x + c01.y * c2.y + c01.z * c2.z) < 0.0f;
}

[[nodiscard]] bool same_transform(const Mat4f &lhs,
                                  const Mat4f &rhs) noexcept {
    return lhs.elements == rhs.elements;
}

[[nodiscard]] bool shader_metadata_structurally_equivalent(
    const compiler::svm::ShaderCompileMetadata &lhs,
    const compiler::svm::ShaderCompileMetadata &rhs,
    bool check_emission_estimate) noexcept {
    const bool caps_match =
        lhs.kernel_features == rhs.kernel_features &&
        lhs.num_closures == rhs.num_closures &&
        lhs.surface_num_closures == rhs.surface_num_closures &&
        lhs.has_surface == rhs.has_surface &&
        lhs.has_surface_transparent == rhs.has_surface_transparent &&
        lhs.has_surface_raytrace == rhs.has_surface_raytrace &&
        lhs.has_surface_bssrdf == rhs.has_surface_bssrdf &&
        lhs.has_surface_spatial_varying == rhs.has_surface_spatial_varying &&
        lhs.has_volume == rhs.has_volume &&
        lhs.has_volume_connected == rhs.has_volume_connected &&
        lhs.has_volume_spatial_varying == rhs.has_volume_spatial_varying &&
        lhs.has_volume_attribute_dependency ==
            rhs.has_volume_attribute_dependency &&
        lhs.has_bump_from_surface == rhs.has_bump_from_surface &&
        lhs.has_bump_from_displacement == rhs.has_bump_from_displacement &&
        lhs.has_bssrdf_bump == rhs.has_bssrdf_bump &&
        lhs.has_light_path_node == rhs.has_light_path_node &&
        lhs.may_have_thin_film == rhs.may_have_thin_film &&
        lhs.surface_closure_usage == rhs.surface_closure_usage &&
        lhs.mix_blend_mask == rhs.mix_blend_mask &&
        lhs.normal_map_space_mask == rhs.normal_map_space_mask &&
        lhs.normal_map_uses_original_base ==
            rhs.normal_map_uses_original_base &&
        lhs.noise_may_have_distortion == rhs.noise_may_have_distortion &&
        lhs.noise_may_need_color == rhs.noise_may_need_color &&
        lhs.tex_coord_mask == rhs.tex_coord_mask &&
        lhs.bump_uses_object_space == rhs.bump_uses_object_space &&
        lhs.curves_may_extrapolate == rhs.curves_may_extrapolate &&
        lhs.math_type_mask == rhs.math_type_mask &&
        lhs.vector_math_type_mask == rhs.vector_math_type_mask &&
        lhs.mapping_type_mask == rhs.mapping_type_mask &&
        lhs.mapping_may_rotate == rhs.mapping_may_rotate &&
        lhs.map_range_type_mask == rhs.map_range_type_mask &&
        lhs.voronoi_dimension_mask == rhs.voronoi_dimension_mask &&
        lhs.voronoi_feature_mask == rhs.voronoi_feature_mask &&
        lhs.voronoi_metric_mask == rhs.voronoi_metric_mask &&
        lhs.voronoi_may_have_detail == rhs.voronoi_may_have_detail &&
        lhs.voronoi_may_normalize == rhs.voronoi_may_normalize &&
        lhs.voronoi_may_need_color == rhs.voronoi_may_need_color &&
        lhs.voronoi_may_need_position == rhs.voronoi_may_need_position &&
        lhs.voronoi_may_need_radius == rhs.voronoi_may_need_radius &&
        lhs.wave_type_mask == rhs.wave_type_mask &&
        lhs.wave_profile_mask == rhs.wave_profile_mask &&
        lhs.wave_may_have_distortion == rhs.wave_may_have_distortion &&
        lhs.emission_is_constant == rhs.emission_is_constant &&
        lhs.emission_from_auto_conversion ==
            rhs.emission_from_auto_conversion;
    if (!caps_match) {
        return false;
    }
    if (check_emission_estimate &&
        (lhs.emission_estimate.x != rhs.emission_estimate.x ||
         lhs.emission_estimate.y != rhs.emission_estimate.y ||
         lhs.emission_estimate.z != rhs.emission_estimate.z)) {
        return false;
    }
    return true;
}

[[nodiscard]] bool svm_runtime_structurally_equivalent(
    const ShaderRuntime &old_svm,
    const ShaderRuntime &new_svm,
    bool has_scene_emitters) noexcept {
    if (!old_svm.compilation.table.valid || !new_svm.compilation.table.valid) {
        return false;
    }
    // Attribute tables and the frames they read were fixed when geometry
    // was compiled. A changed request, even with the same bytecode shape,
    // needs the normal structural rebuild.
    if (old_svm.material_shader_indices != new_svm.material_shader_indices ||
        old_svm.compilation.named_attributes != new_svm.compilation.named_attributes ||
        old_svm.compilation.shader_attribute_ids_in_request_order !=
            new_svm.compilation.shader_attribute_ids_in_request_order ||
        old_svm.kernel_features != new_svm.kernel_features ||
        old_svm.has_dispersive_materials != new_svm.has_dispersive_materials ||
        old_svm.nishita_images.size() != new_svm.nishita_images.size() ||
        old_svm.compilation.images.size() != new_svm.compilation.images.size() ||
        old_svm.compilation.ies.size() != new_svm.compilation.ies.size() ||
        old_svm.compilation.table.words.size() !=
            new_svm.compilation.table.words.size() ||
        old_svm.compilation.kernel_shaders.size() !=
            new_svm.compilation.kernel_shaders.size() ||
        old_svm.compilation.shader_metadata.size() !=
            new_svm.compilation.shader_metadata.size() ||
        old_svm.compilation.table.ir.shaders.size() !=
            new_svm.compilation.table.ir.shaders.size()) {
        return false;
    }
    for (std::size_t i = 0u; i < old_svm.compilation.images.size(); ++i) {
        const auto &a = old_svm.compilation.images[i];
        const auto &b = new_svm.compilation.images[i];
        if (a.nishita != b.nishita ||
            a.resource_id != b.resource_id ||
            a.interpolation != b.interpolation ||
            a.extension != b.extension) {
            return false;
        }
    }
    for (std::size_t i = 0u; i < old_svm.compilation.shader_metadata.size();
         ++i) {
        if (!shader_metadata_structurally_equivalent(
                old_svm.compilation.shader_metadata[i],
                new_svm.compilation.shader_metadata[i],
                has_scene_emitters)) {
            return false;
        }
        if (old_svm.compilation.table.ir.shaders[i] !=
            new_svm.compilation.table.ir.shaders[i]) {
            return false;
        }
    }
    for (std::size_t i = 0u; i < old_svm.compilation.kernel_shaders.size();
         ++i) {
        if (old_svm.compilation.kernel_shaders[i].flags !=
            new_svm.compilation.kernel_shaders[i].flags) {
            return false;
        }
    }
    return true;
}

void update_kernel_object_transform(
    ObjectRuntime &objects,
    std::uint32_t source_object_index,
    const Mat4f &transform) noexcept {
    if (source_object_index >= objects.image.objects.size() ||
        source_object_index >= objects.image.object_flags.size()) {
        return;
    }
    auto &obj = objects.image.objects[source_object_index];
    obj.tfm = pack_kernel_transform(transform);
    obj.itfm = pack_kernel_transform(
        core::transform::inverse_affine(transform));
    auto &flags = objects.image.object_flags[source_object_index];
    if (transform_has_negative_scale(transform)) {
        flags |= compiler::svm::SD_OBJECT_NEGATIVE_SCALE;
    } else {
        flags &= ~compiler::svm::SD_OBJECT_NEGATIVE_SCALE;
    }
}

}// namespace

scene::SceneUpdateResult DeviceScene::apply_delta(
    const scene::SceneSnapshot &snapshot,
    const scene::SceneDelta &delta,
    std::uint64_t change_mask) {
    [[maybe_unused]] auto zone = platform::host_profiler::zone("psycles.scene.apply_delta");
    scene::SceneUpdateResult result;
    if (!_data || !_delta_state) {
        result.diagnostics.push_back(
            {.message = "Compiled scene state is uninitialized."});
        return result;
    }
    [[maybe_unused]] const platform::CostModelScope cost_output{_data->tuning.cost_model_dir};
    if (snapshot.revision == _data->revision &&
        change_mask == 0u &&
        delta.commands.empty()) {
        result.updated = false;
        result.new_revision = _data->revision;
        return result;
    }
    if (delta.base_revision != _data->revision) {
        result.updated = false;
        result.new_revision = _data->revision;
        result.diagnostics.push_back(
            {.message = "Scene delta base revision is stale."});
        return result;
    }

    const auto structural_fallback = [&]() -> scene::SceneUpdateResult {
        scene::SceneUpdateResult fallback;
        const auto old_blas = _data->blas_build_count;
        const auto old_tlas = _data->tlas_build_count;
        const auto old_gen = _data->structural_generation;

        auto compiled = compile_scene_data(
            _data->device, _delta_state->options, snapshot);
        if (!compiled.diagnostics.empty() || !compiled.data ||
            !compiled.delta_state) {
            fallback.diagnostics = std::move(compiled.diagnostics);
            if (fallback.diagnostics.empty()) {
                fallback.diagnostics.push_back(
                    {.message = "Failed to recompile scene for delta update."});
            }
            fallback.updated = false;
            fallback.new_revision = _data->revision;
            return fallback;
        }

        compiled.data->blas_build_count =
            old_blas + compiled.data->blas_build_count;
        compiled.data->tlas_build_count =
            old_tlas + compiled.data->tlas_build_count;
        compiled.data->structural_generation = old_gen + 1u;

        // Destroy secondary/primary Accel objects before the BLAS meshes they
        // reference so backend destructors never encounter dangling BLAS refs.
        _data->volume_boundary_accel.reset();
        _data->ambient_occlusion_local_accel.reset();
        _data->subsurface_accel.reset();
        _data->accel = luisa::compute::Accel{};
        _data->virtual_texture_cache.reset();
        _data->ooc_accel_cache.reset();
        _data->ooc_instance_partition_cache.reset();
        _data->geometries.clear();
        _data->curve_geometries.clear();
        _data->phasetree_geometries.clear();
        _data->phasetree_header_buffer.reset();
        _data->phasetree_op_buffer.reset();
        _data->phasetree_phase_shader_buffer.reset();
        _data->phasetree_instance_map_buffer.reset();

        *_data = std::move(*compiled.data);
        if (_data->has_shadow_links && _data->ooc_instance_partition_cache) {
            _data->ooc_instance_partition_cache->bind_shadow_scene(_data);
        }
        *_delta_state = std::move(*compiled.delta_state);

        fallback.updated = true;
        fallback.requires_session_reset = true;
        fallback.blas_rebuilt = true;
        fallback.tlas_rebuilt = true;
        fallback.lights_rebuilt = true;
        fallback.materials_rebuilt = true;
        fallback.runtime_parameters_updated = true;
        fallback.applied_changes = change_mask;
        fallback.new_revision = _data->revision;
        return fallback;
    };

    constexpr std::uint64_t cam_bit =
        scene::change_bit(scene::SceneChange::cameras);
    constexpr std::uint64_t inst_bit =
        scene::change_bit(scene::SceneChange::instances);
    constexpr std::uint64_t light_bit =
        scene::change_bit(scene::SceneChange::lights);
    constexpr std::uint64_t mat_bit =
        scene::change_bit(scene::SceneChange::materials);
    constexpr std::uint64_t structural_bits =
        scene::change_bit(scene::SceneChange::geometry) |
        scene::change_bit(scene::SceneChange::world) |
        scene::change_bit(scene::SceneChange::images);

    if ((change_mask & inst_bit) &&
        (_data->light_link_table ||
         std::any_of(snapshot.instances.begin(), snapshot.instances.end(), [](const auto &it) {
             return static_cast<bool>(it.second.light_links);
         }))) {
        return structural_fallback();
    }

    if ((change_mask & structural_bits) != 0u || change_mask == 0u ||
        snapshot.partitioned_instances != nullptr ||
        _delta_state->has_partitioned_instances) {
        return structural_fallback();
    }

    // Fast Path A (+ optional combined transform delta): Camera update.
    if (change_mask == cam_bit) {
        if (!snapshot.active_camera) {
            result.diagnostics.push_back(
                {.message = "Scene has no active camera."});
            result.new_revision = _data->revision;
            return result;
        }
        const auto cam_iter = snapshot.cameras.find(*snapshot.active_camera);
        if (cam_iter == snapshot.cameras.end()) {
            result.diagnostics.push_back(
                {.message = "Active camera does not exist in scene snapshot."});
            result.new_revision = _data->revision;
            return result;
        }
        _data->camera = cam_iter->second;
        _data->vram_plan.stage_d_inputs.calibration_bytes =
            lenses::calibration_bytes(_data->camera.model);
        _data->revision = snapshot.revision;
        result.updated = true;
        result.requires_session_reset = true;
        result.runtime_parameters_updated = true;
        result.applied_changes = change_mask;
        result.new_revision = _data->revision;
        return result;
    }

    // Fast Path B: Instance transform-only update (TLAS PREFER_UPDATE).
    if (change_mask == inst_bit) {
        if (snapshot.instances.size() != _delta_state->instances.size()) {
            return structural_fallback();
        }
        struct PendingTransformUpdate {
            scene::InstanceId id{};
            const scene::InstanceDesc *desc{};
            InstanceDeltaRecord *record{};
        };
        std::vector<PendingTransformUpdate> updates;
        auto record = _delta_state->instances.begin();
        for (const auto &[id, instance] : snapshot.instances) {
            if (!instance.motion.empty() ||
                (instance.visibility_mask != ~std::uint32_t{0u} &&
                 instance.visibility_mask > 0xffu)) {
                return structural_fallback();
            }
            if (record->first != id) {
                return structural_fallback();
            }
            auto &rec = (record++)->second;
            if (instance.geometry != rec.geometry_id ||
                instance.material_overrides != rec.material_overrides ||
                instance.visibility_mask != rec.visibility_mask ||
                instance.is_shadow_catcher != rec.is_shadow_catcher ||
                instance.is_caustics_caster != rec.is_caustics_caster ||
                instance.is_caustics_receiver != rec.is_caustics_receiver ||
                instance.ambient_occlusion_distance !=
                    rec.ambient_occlusion_distance ||
                instance.random != rec.random ||
                instance.particle_index != rec.particle_index) {
                return structural_fallback();
            }
            if (!same_transform(instance.transform, rec.transform)) {
                if (rec.transform_applied ||
                    rec.has_emissive ||
                    rec.is_caustics_caster ||
                    rec.in_subsurface ||
                    rec.in_ao_local ||
                    rec.in_volume ||
                    rec.accel_index >= _data->accel.size()) {
                    return structural_fallback();
                }
                updates.push_back(PendingTransformUpdate{
                    .id = id,
                    .desc = &instance,
                    .record = &rec});
            }
        }

        if (!updates.empty()) {
            Stream stream = _data->device.create_stream();
            bool updated_objects = false;
            bool updated_instances = false;
            for (const auto &upd : updates) {
                auto &rec = *upd.record;
                const auto &tfm = upd.desc->transform;
                _data->accel.set_transform_on_update(
                    rec.accel_index, core::device::pack(tfm));
                if (_data->shader_runtime && _data->shader_runtime->objects) {
                    update_kernel_object_transform(
                        *_data->shader_runtime->objects,
                        rec.source_object_index,
                        tfm);
                    updated_objects = true;
                }
                if (rec.instance_index < _delta_state->instance_gpu.size()) {
                    _delta_state->instance_gpu[rec.instance_index]
                        .world_to_object =
                        core::device::pack(core::transform::inverse_affine_by_division(tfm));
                    updated_instances = true;
                }
                rec.transform = tfm;
            }
            if (updated_objects && _data->shader_runtime &&
                _data->shader_runtime->objects) {
                _data->shader_runtime->objects->update_objects(stream);
            }
            if (updated_instances &&
                _data->instance_buffer.size() ==
                    _delta_state->instance_gpu.size()) {
                const auto &records = _delta_state->instance_gpu;
                write_shading_instances(*_data, stream,
                    {records.data(), records.size()}, _delta_state->instances_mapped);
            }
            _data->accel.build_all(stream, luisa::compute::Accel::BuildRequest::PREFER_UPDATE);
            stream << luisa::compute::synchronize();
            ++_data->tlas_build_count;
            result.tlas_rebuilt = true;
        }
        _data->revision = snapshot.revision;
        result.updated = true;
        result.requires_session_reset = !updates.empty();
        result.applied_changes = change_mask;
        result.new_revision = _data->revision;
        return result;
    }

    // Fast Path C: Analytic lights update in place.
    if (change_mask == light_bit) {
        // Receiver and blocker links need a separate index rebuild. A stable
        // diffuse/specular table is indexed by the existing object identities.
        if (!_data->shader_runtime || _data->light_link_table ||
            std::any_of(snapshot.lights.begin(), snapshot.lights.end(),
                        [](const auto &it) { return !it.second.cast_shadow; })) {
            return structural_fallback();
        }
        const auto &ids = _data->shader_runtime->object_identities;
        if (LightLinkUpload::needs_contributions(snapshot, ids) !=
            _data->light_contributions.has_value()) {
            return structural_fallback();
        }
        for (const auto &[light_id, light] : snapshot.lights) {
            static_cast<void>(light);
            if (!_data->shader_runtime->object_identities.light_indices.contains(
                    light_id)) {
                return structural_fallback();
            }
        }
        if (snapshot.lights.size() !=
            _data->shader_runtime->object_identities.light_indices.size()) {
            return structural_fallback();
        }

        auto analytic_lights =
            AnalyticLightSceneComponent{}.build(snapshot, *_data);
        if (!analytic_lights.ok()) {
            return structural_fallback();
        }
        mark_caustics_shadow_lights(analytic_lights, *_data);
        std::uint32_t new_light_type_mask = 0u;
        bool new_has_caustics_lights = false;
        for (std::uint32_t i = 0u; i < analytic_lights.regular_count; ++i) {
            new_light_type_mask |=
                (1u << analytic_lights.device_lights[i].type);
            if ((analytic_lights.device_lights[i].flags & light_flag_caustics) !=
                0u) {
                new_has_caustics_lights = true;
            }
        }
        auto light_sampling = build_light_sampling_scene_upload(
            snapshot,
            *_data,
            _delta_state->light_tree_uploads,
            analytic_lights.regular_lights(),
            analytic_lights.regular_light_ids,
            analytic_lights.regular_shader_emission_estimates,
            _delta_state->emissive_triangles,
            _delta_state->emissive_triangle_areas,
            _delta_state->include_environment,
            _delta_state->options.build_light_tree);
        if (!light_sampling.ok()) {
            return structural_fallback();
        }

        const auto new_tree_node_count =
            static_cast<std::uint32_t>(light_sampling.tree_nodes.size());
        const bool specialization_changed =
            ((_delta_state->portal_count > 0u) !=
             (analytic_lights.portal_count > 0u)) ||
            (_data->photon_only_light_count != analytic_lights.photon_only_count) ||
            (_delta_state->light_type_mask != new_light_type_mask) ||
            (_delta_state->has_caustics_lights != new_has_caustics_lights) ||
            ((_delta_state->light_tree_node_count > 0u) !=
             (new_tree_node_count > 0u)) ||
            ((_delta_state->light_distribution_count > 0u) !=
             (light_sampling.distribution_count > 0u)) ||
            (_delta_state->environment_in_light_distribution !=
             light_sampling.environment_in_distribution);
        if (specialization_changed) {
            return structural_fallback();
        }

        const auto old_intersectable_mask =
            _data->intersectable_light_type_mask;
        const auto old_intersectable_cam =
            _data->any_intersectable_light_camera_visible;
        const auto old_intersectable_mis =
            _data->any_intersectable_light_indirect_mis;
        const auto old_intersectable_bvh_node_count =
            _data->intersectable_light_bvh_node_count;
        const auto old_intersectable_bvh_max_depth =
            _data->intersectable_light_bvh_max_depth;

        _data->background = core::device::pack(analytic_lights.background);
        if (_data->background_shader_id != ~0u && _data->shader_runtime) {
            if (_data->environment_emission_is_constant) {
                const auto &shader = _data->shader_runtime->compilation.kernel_shaders.at(
                    _data->background_shader_id & scene::abi::shader_mask);
                const float total_x =
                    _data->background.x + shader.constant_emission.x;
                const float total_y =
                    _data->background.y + shader.constant_emission.y;
                const float total_z =
                    _data->background.z + shader.constant_emission.z;
                _data->environment_emission_is_zero =
                    total_x == 0.0f && total_y == 0.0f && total_z == 0.0f;
            }
        } else if (_data->environment_emission_is_constant) {
            _data->environment_emission_is_zero =
                _data->background.x == 0.0f &&
                _data->background.y == 0.0f &&
                _data->background.z == 0.0f;
        }
        _data->light_count = analytic_lights.regular_count;
        _data->light_type_mask = new_light_type_mask;
        _data->has_caustics_lights = new_has_caustics_lights;
        _data->portal_count = analytic_lights.portal_count;
        _data->light_distribution_count = light_sampling.distribution_count;
        _data->triangle_area_pdf = light_sampling.triangle_area_pdf;
        _data->light_selection_pdf = light_sampling.light_selection_pdf;
        _data->environment_in_light_distribution =
            light_sampling.environment_in_distribution;
        _data->light_tree_node_count = new_tree_node_count;
        _data->light_tree_emitter_count =
            static_cast<std::uint32_t>(light_sampling.tree_emitters.size());
        _data->light_tree_root = light_sampling.tree_root;
        _data->light_tree_triangle_lookup_count = static_cast<std::uint32_t>(
            light_sampling.tree_triangle_lookup.size());
        _data->light_tree_mesh_triangle_count = static_cast<std::uint32_t>(
            light_sampling.tree_mesh_triangles.size());

        Stream stream = _data->device.create_stream();
        // Only patch changed emitter rows. Keep the host data stable until
        // update_scene_lights_in_place synchronizes the upload stream.
        std::vector<luisa::float2> contributions;
        if (_data->light_contributions) {
            contributions.reserve(delta.commands.size());
            for (const auto &command : delta.commands) {
                const auto *op = std::get_if<scene::UpsertLight>(&command);
                if (!op) { continue; }
                const auto light = snapshot.lights.find(op->id);
                if (light == snapshot.lights.end()) { continue; }
                contributions.push_back(luisa::make_float2(
                    light->second.diffuse, light->second.specular));
                const auto index = ids.light_indices.at(op->id);
                stream << _data->light_contributions->view(index, 1u).copy_from(
                    &contributions.back());
            }
        }
        if (_data->shader_runtime->objects) {
            for (const auto &[light_id, light] : snapshot.lights) {
                const auto obj_it =
                    _data->shader_runtime->object_identities.light_indices.find(
                        light_id);
                if (obj_it !=
                    _data->shader_runtime->object_identities.light_indices.end()) {
                    update_kernel_object_transform(
                        *_data->shader_runtime->objects,
                        obj_it->second,
                        light.transform);
                }
            }
            _data->shader_runtime->objects->update_objects(stream);
        }
        auto emissive_triangles_upload = _delta_state->emissive_triangles;
        auto emissive_triangle_geometries_upload =
            _delta_state->emissive_triangle_geometries;
        const bool reused_all = update_scene_lights_in_place(
            _data,
            stream,
            {.light_count = _data->light_count,
             .emissive_triangle_count = _data->emissive_triangle_count,
             .light_distribution_count = _data->light_distribution_count,
             .lights = analytic_lights.device_lights,
             .emissive_triangles = emissive_triangles_upload,
             .emissive_triangle_geometries = emissive_triangle_geometries_upload,
             .light_distribution = light_sampling.distribution,
             .light_tree_nodes = light_sampling.tree_nodes,
             .light_tree_emitters = light_sampling.tree_emitters,
             .light_tree_emitter_mappings =
                 light_sampling.tree_emitter_mappings,
             .light_tree_triangle_emitter_mappings =
                 light_sampling.tree_triangle_emitter_mappings,
             .light_tree_mesh_triangles = light_sampling.tree_mesh_triangles,
             .light_tree_triangle_lookup =
                 light_sampling.tree_triangle_lookup});

        const bool intersectable_changed =
            (old_intersectable_mask != _data->intersectable_light_type_mask) ||
            (old_intersectable_cam !=
             _data->any_intersectable_light_camera_visible) ||
            (old_intersectable_mis !=
             _data->any_intersectable_light_indirect_mis) ||
            (old_intersectable_bvh_node_count !=
             _data->intersectable_light_bvh_node_count) ||
            (old_intersectable_bvh_max_depth !=
             _data->intersectable_light_bvh_max_depth);
        if (!reused_all || intersectable_changed) {
            ++_data->structural_generation;
        }

        _delta_state->light_type_mask = _data->light_type_mask;
        _delta_state->has_caustics_lights = _data->has_caustics_lights;
        _delta_state->portal_count = _data->portal_count;
        _delta_state->light_distribution_count =
            _data->light_distribution_count;
        _delta_state->light_tree_node_count = _data->light_tree_node_count;
        _delta_state->environment_in_light_distribution =
            _data->environment_in_light_distribution;
        _delta_state->intersectable_light_type_mask =
            _data->intersectable_light_type_mask;
        _delta_state->any_intersectable_light_camera_visible =
            _data->any_intersectable_light_camera_visible;
        _delta_state->any_intersectable_light_indirect_mis =
            _data->any_intersectable_light_indirect_mis;

        _data->revision = snapshot.revision;
        result.updated = true;
        result.requires_session_reset = true;
        result.lights_rebuilt = true;
        result.runtime_parameters_updated = true;
        result.applied_changes = change_mask;
        result.new_revision = _data->revision;
        return result;
    }

    // Fast Path D: Dynamic material parameter word update.
    if (change_mask == mat_bit) {
        if ((_data->has_source_metadata &&
             !_data->tuning.dynamic_material_parameters) ||
            !_data->shader_runtime ||
            !_data->shader_runtime->word_buffer) {
            return structural_fallback();
        }
        std::string svm_diagnostic;
        const bool enable_texture_derivatives =
            texture_mip_mode_uses_mipmaps(
                _delta_state->options.direct_texture_mip_mode) ||
            (_delta_state->options.virtual_texture_cache.enabled &&
             texture_mip_mode_uses_mipmaps(
                 _delta_state->options.virtual_texture_cache.mip_mode));
        auto new_svm = build_shader_runtime(
            _data, snapshot, svm_diagnostic, enable_texture_derivatives);
        if (!new_svm || !new_svm->compilation.table.valid) {
            return structural_fallback();
        }
        const bool has_emitters = !_delta_state->emissive_triangles.empty() ||
                                  !snapshot.lights.empty();
        if (!svm_runtime_structurally_equivalent(
                *_data->shader_runtime, *new_svm, has_emitters)) {
            return structural_fallback();
        }

        _data->shader_runtime->compilation.table.words =
            std::move(new_svm->compilation.table.words);
        _data->shader_runtime->compilation.kernel_shaders =
            std::move(new_svm->compilation.kernel_shaders);
        _data->shader_runtime->compilation.shader_metadata =
            std::move(new_svm->compilation.shader_metadata);

        Stream stream = _data->device.create_stream();
        auto *dstorage = _data->dstorage_runtime.get();
        const auto ds_mode = _data->tuning.scene_upload_dstorage;
        const auto ds_min = _data->tuning.scene_upload_dstorage_min_bytes;
        if (_data->shader_runtime->word_buffer &&
            !_data->shader_runtime->compilation.table.words.empty()) {
            platform::upload_buffer_span_maybe_dstorage(
                dstorage, stream, *_data->shader_runtime->word_buffer,
                luisa::span{_data->shader_runtime->compilation.table.words},
                ds_mode, ds_min);
        }
        if (_data->shader_runtime->kernel_shader_buffer &&
            !_data->shader_runtime->compilation.kernel_shaders.empty()) {
            platform::upload_buffer_span_maybe_dstorage(
                dstorage, stream, *_data->shader_runtime->kernel_shader_buffer,
                luisa::span{_data->shader_runtime->compilation.kernel_shaders},
                ds_mode, ds_min);
        }
        if (_data->shader_runtime->ies_buffer &&
            !new_svm->compilation.ies.empty() &&
            new_svm->compilation.ies.size() ==
                _data->shader_runtime->compilation.ies.size()) {
            _data->shader_runtime->compilation.ies =
                std::move(new_svm->compilation.ies);
            platform::upload_buffer_span_maybe_dstorage(
                dstorage, stream, *_data->shader_runtime->ies_buffer,
                luisa::span{_data->shader_runtime->compilation.ies},
                ds_mode, ds_min);
        }
        stream << luisa::compute::synchronize();

        _data->revision = snapshot.revision;
        result.updated = true;
        result.requires_session_reset = true;
        result.materials_rebuilt = true;
        result.applied_changes = change_mask;
        result.new_revision = _data->revision;
        return result;
    }

    return structural_fallback();
}

}// namespace psycles::render::detail
