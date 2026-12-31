#pragma once

#include "ambient_occlusion.h"
#include "../schedule/memory/attribute_residency.h"
#include "curve.h"
#include "shaders/scene.h"
#include "scene_data.h"
#include "geometry.h"
#include "subsurface.h"

#include <map>
#include <memory>
#include <optional>
#include <set>
#include <utility>
#include <vector>

namespace psycles::render::detail {

struct SceneImageUploadScratch {
    std::vector<std::vector<std::uint8_t>> compact_byte_uploads;
    std::vector<std::vector<float>> compact_float_uploads;
    std::vector<luisa::vector<luisa::float4>> float_texture_uploads;
    std::vector<luisa::uint4> direct_mip_desc_upload;
};

struct InstanceDeltaRecord {
    scene::GeometryId geometry_id{};
    Mat4f transform{};
    std::vector<scene::MaterialId> material_overrides;
    std::uint32_t visibility_mask{~std::uint32_t{0u}};
    bool is_shadow_catcher{false};
    bool is_caustics_caster{false};
    bool is_caustics_receiver{false};
    float ambient_occlusion_distance{0.0f};
    float random{0.0f};
    std::uint32_t particle_index{0u};
    bool transform_applied{false};
    bool has_emissive{false};
    bool in_subsurface{false};
    bool in_ao_local{false};
    bool in_volume{false};
    std::uint32_t accel_index{0u};
    std::uint32_t instance_index{0u};
    std::uint32_t source_object_index{0u};
};

struct SceneDeltaHostState {
    EngineConfig options{};
    bool apply_static_mesh_bvh{false};
    bool has_partitioned_instances{false};
    // Both upload and delta validation walk SceneSnapshot's ordered instance
    // map. Keep that order and the IDs without duplicating the tree.
    std::vector<std::pair<scene::InstanceId, InstanceDeltaRecord>> instances;
    luisa::vector<InstanceGpu> instance_gpu;
    bool instances_mapped{};
    luisa::vector<EmissiveTriangleGpu> emissive_triangles;
    luisa::vector<EmissiveTriangleGeometryGpu> emissive_triangle_geometries;
    bool emissive_triangle_geometry_has_packed_meta{true};
    std::vector<float> emissive_triangle_areas;
    std::vector<GeometryUpload> light_tree_uploads;
    bool include_environment{false};
    std::uint32_t light_type_mask{0u};
    bool has_caustics_lights{false};
    std::uint32_t portal_count{0u};
    std::uint32_t light_distribution_count{0u};
    std::uint32_t light_tree_node_count{0u};
    bool environment_in_light_distribution{false};
    std::uint32_t intersectable_light_type_mask{0u};
    bool any_intersectable_light_camera_visible{false};
    bool any_intersectable_light_indirect_mis{false};
    std::map<scene::MaterialId, std::uint32_t> material_shader_indices;
};

struct SceneUploadBuildState {
    luisa::compute::Device device;
    EngineConfig options{};
    scene::SceneSnapshot *mutable_snapshot{nullptr};
    std::shared_ptr<SceneData> data;
    std::shared_ptr<SceneDeltaHostState> delta_state;
    std::optional<Stream> stream;
    std::vector<scene::RenderDiagnostic> diagnostics;

    std::set<scene::MaterialId> surface_bssrdf_materials;
    SubsurfaceSceneComponent subsurface_scene{};
    SubsurfaceScenePlan subsurface_scene_plan{};
    std::optional<AmbientOcclusionSceneComponent> ambient_occlusion_scene;
    std::vector<std::uint8_t> ao_local_pin_instance_mask;
    std::vector<InstanceIntersectionPlan> instance_intersection_plan;
    std::map<scene::GeometryId, Mat4f> static_transform_by_geometry;
    std::set<scene::InstanceId> volume_object_instances;
    SceneAttributeResidencyPlan attribute_residency{};
    std::uint32_t next_attribute_slot{0u};

    SceneImageUploadScratch image_scratch{};

    std::vector<GeometryUpload> uploads;
    std::map<scene::GeometryId, std::uint32_t> geometry_indices;
    std::map<scene::GeometryId, std::uint32_t> source_primitive_offsets;
    CurveSceneUploadResult curve_upload{};
    luisa::vector<GeometryGpu> geometry_gpu;
    luisa::vector<MaterialBindingGpu> geometry_materials;

    luisa::vector<InstanceGpu> instances;
    luisa::vector<float> ambient_occlusion_object_distances;
    bool has_ambient_occlusion_object_distance{false};
    luisa::vector<MaterialBindingGpu> override_materials;
    luisa::vector<EmissiveTriangleGpu> emissive_triangles;
    luisa::vector<EmissiveTriangleGeometryGpu> emissive_triangle_geometries;
    bool emissive_triangle_geometry_has_packed_meta{true};
    std::vector<float> emissive_triangle_areas;
    luisa::vector<CausticsCasterTriangleGpu> caustics_caster_tris;
    luisa::vector<CausticsCasterObjectGpu> caustics_caster_objs;
};

struct CompiledSceneDataResult {
    std::shared_ptr<SceneData> data;
    std::shared_ptr<SceneDeltaHostState> delta_state;
    std::vector<scene::RenderDiagnostic> diagnostics;
};

// Delta updates borrow their source. One-shot callers can transfer ownership
// without copying the mesh arrays or the adapter's partition records.
class SceneUploadInput {
    std::shared_ptr<const scene::SceneSnapshot> _owner;
    std::shared_ptr<scene::SceneSnapshot> _mutable_owner;
    const scene::SceneSnapshot *_snapshot;

public:
    SceneUploadInput(const scene::SceneSnapshot &snapshot) noexcept
        : _snapshot{&snapshot} {}
    explicit SceneUploadInput(std::shared_ptr<const scene::SceneSnapshot> owner) noexcept
        : _owner{std::move(owner)}, _snapshot{_owner.get()} {}
    explicit SceneUploadInput(std::shared_ptr<scene::SceneSnapshot> owner) noexcept
        : _mutable_owner{std::move(owner)}, _snapshot{_mutable_owner.get()} {}

    [[nodiscard]] const scene::SceneSnapshot *get() const noexcept { return _snapshot; }
    [[nodiscard]] scene::SceneSnapshot *mutable_owned() const noexcept {
        return (_mutable_owner && _mutable_owner.use_count() == 1)
                   ? _mutable_owner.get()
                   : nullptr;
    }
    void release() noexcept {
        _snapshot = nullptr;
        _owner.reset();
        _mutable_owner.reset();
    }
};

[[nodiscard]] CompiledSceneDataResult compile_scene_data(
    luisa::compute::Device device,
    const EngineConfig &options,
    SceneUploadInput input,
    const scene::RenderSettings &initial_render = {});

}// namespace psycles::render::detail
