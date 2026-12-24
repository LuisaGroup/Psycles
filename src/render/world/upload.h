#pragma once

#include "../../luisa/path_tracer_internal.h"

#include <span>
#include <string>
#include <vector>

namespace psycles::luisa_backend::detail {

[[nodiscard]] std::uint32_t encode_attribute_domain(
    contract::MeshAttributeDomain domain) noexcept;

[[nodiscard]] Vec3f from_luisa(luisa::float3 value) noexcept;

struct SceneTraversalTableBuildInput {
    std::span<const GeometryGpu> geometries;
    std::span<const InstanceGpu> instances;
    std::span<const MaterialBindingGpu> geometry_materials;
    std::span<const MaterialBindingGpu> override_materials;
    std::span<const GeometryUpload> geometry_uploads{};
};

struct SceneTraversalTableBuildResult {
    std::vector<SceneTraversalInstanceGpu> instances;
    std::vector<luisa::uint> material_flags;
    std::vector<luisa::uint2> object_to_instance;
    std::vector<luisa::uint> shadow_opacity_words;
    bool has_transparent_shadow_materials{false};
    std::string diagnostic;

    [[nodiscard]] bool ok() const noexcept {
        return diagnostic.empty();
    }
};

// Builds the immutable traversal quotient. For every source instance i and
// material slot s, the dense table must preserve exactly the existing resolver
// relation:
//
//   base = geometry[min(s, max(material_count, 1) - 1)]
//   effective = s < override_count ? override[s] : base
//
// Only effective.flags is projected; raw closures and their parameters remain
// exclusively in the ordinary material tables.
[[nodiscard]] SceneTraversalTableBuildResult
build_scene_traversal_tables(SceneTraversalTableBuildInput input);

struct SceneTableUploadInput {
    luisa::vector<GeometryGpu> &geometries;
    luisa::vector<InstanceGpu> &instances;
    luisa::vector<float> &ambient_occlusion_object_distances;
    luisa::vector<MaterialBindingGpu> &geometry_materials;
    luisa::vector<MaterialBindingGpu> &override_materials;
    luisa::vector<LightGpu> &lights;
    luisa::vector<EmissiveTriangleGpu> &emissive_triangles;
    luisa::vector<EmissiveTriangleGeometryGpu> &emissive_triangle_geometries;
    bool emissive_triangle_geometry_has_packed_meta{false};
    luisa::vector<LightDistributionGpu> &light_distribution;
    luisa::vector<LightTreeNodeGpu> &light_tree_nodes;
    luisa::vector<LightTreeEmitterGpu> &light_tree_emitters;
    luisa::vector<luisa::uint2> &light_tree_emitter_mappings;
    luisa::vector<luisa::uint2> &light_tree_triangle_emitter_mappings;
    luisa::vector<luisa::uint> &light_tree_mesh_triangles;
    luisa::vector<luisa::uint4> &light_tree_triangle_lookup;
    std::span<const GeometryUpload> geometry_uploads{};
    bool instances_mapped{};
};

struct SceneTableUploadResult {
    std::string diagnostic;

    [[nodiscard]] bool ok() const noexcept {
        return diagnostic.empty();
    }
};

// Reserve the final mapped table before building temporary instance records.
[[nodiscard]] bool map_shading_instances(LuisaSceneData &scene, std::size_t count);

// The initial upload and transform deltas must use the same transfer path.
void write_shading_instances(LuisaSceneData &scene, Stream &stream,
                             std::span<const InstanceGpu> records, bool mapped);

struct SceneLightTableUpdateInput {
    std::uint32_t light_count{0u};
    std::uint32_t emissive_triangle_count{0u};
    std::uint32_t light_distribution_count{0u};
    luisa::vector<LightGpu> &lights;
    luisa::vector<EmissiveTriangleGpu> &emissive_triangles;
    luisa::vector<EmissiveTriangleGeometryGpu> &emissive_triangle_geometries;
    luisa::vector<LightDistributionGpu> &light_distribution;
    luisa::vector<LightTreeNodeGpu> &light_tree_nodes;
    luisa::vector<LightTreeEmitterGpu> &light_tree_emitters;
    luisa::vector<luisa::uint2> &light_tree_emitter_mappings;
    luisa::vector<luisa::uint2> &light_tree_triangle_emitter_mappings;
    luisa::vector<luisa::uint> &light_tree_mesh_triangles;
    luisa::vector<luisa::uint4> &light_tree_triangle_lookup;
};

struct IntersectableLightsAndGuide {
    luisa::vector<luisa::float4> intersectable_light_bounds;
    luisa::vector<luisa::uint> intersectable_light_indices;
    luisa::vector<luisa::uint4> intersectable_light_bvh_nodes;
    std::uint32_t intersectable_light_bvh_node_count{0u};
    std::uint32_t intersectable_light_bvh_max_depth{0u};
    std::uint32_t intersectable_light_count{0u};
    std::uint32_t intersectable_light_type_mask{0u};
    bool any_intersectable_light_camera_visible{false};
    bool any_intersectable_light_indirect_mis{false};
    luisa::vector<LightDistributionPayloadGpu> light_distribution_payload;
    luisa::vector<float> light_distribution_cdf;
    luisa::vector<luisa::uint> light_distribution_cdf_guide;
    std::uint32_t light_distribution_cdf_guide_bins{0u};
};

// OPT-12: scenes with strictly more intersectable analytic lights than this
// threshold build and traverse the compact light BVH. Cached from
// PSYCLES_INTERSECTABLE_LIGHT_BVH_THRESHOLD (default 16u; a large value such
// as 999999 disables the BVH as an A/B kill switch).
[[nodiscard]] std::uint32_t intersectable_light_bvh_threshold() noexcept;

[[nodiscard]] IntersectableLightsAndGuide
build_intersectable_lights_and_guide(
    std::uint32_t light_count,
    std::uint32_t light_distribution_count,
    std::span<const LightGpu> lights,
    std::span<const LightDistributionGpu> light_distribution);

[[nodiscard]] bool update_scene_lights_in_place(
    const std::shared_ptr<LuisaSceneData> &scene,
    Stream &stream,
    SceneLightTableUpdateInput input);

// Final host/JIT scene stage. It normalizes logically empty tables and uploads
// every table before the acceleration structure build.
class SceneTableUploadComponent {

  public:
    [[nodiscard]] SceneTableUploadResult upload(
        const std::shared_ptr<LuisaSceneData> &scene,
        Stream &stream,
        SceneTableUploadInput input) const;
};

}// namespace psycles::luisa_backend::detail
