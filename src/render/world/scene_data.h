#pragma once

#include <psycles/platform/device_features.h>
#include <psycles/platform/dstorage_support.h>
#include "accel.h"
#include "bindings.h"
#include "geometry/resources.h"
#include "volume_metadata.h"
#include "../sensors/film/grid.h"
#include "../schedule/memory/geometry_residency_plan.h"
#include "../schedule/memory/vram_residency_planner.h"
#include "../shaders/context/program_data.h"
#include "volume_majorant_resources.h"

#include <psycles/render/schedule/engine_config.h>
#include <luisa/runtime/device.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/render/spectra/spectrum.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <vector>

#include <psycles/compiler/svm/closure_usage.h>
#include <psycles/compiler/svm/types.h>

namespace psycles::render::detail {

struct VolumeMajorantScenePlan;
class VirtualTextureCache;
class DirectPtexStore;

struct NishitaEnvironmentRuntime {
    scene::NishitaSkyDesc parameters;
    luisa::float3 pixel_bottom_xyz{};
    luisa::float3 pixel_top_xyz{};
    luisa::float3 sun_direction{};
    float angular_radius{};
};

struct SceneData {
    luisa::compute::Device device;
    RenderTuningConfig tuning{};
    // Resolved once at scene compile; every host/JIT branch reads this object.
    core::device::FeatureSet device_features{};
    // Shared lazy DirectStorage transport runtime (no streams created when Off).
    std::shared_ptr<platform::DStorageRuntime> dstorage_runtime;
    std::uint64_t ooc_post_geometry_reserve{0ull};
    std::uint64_t ooc_wavefront_frame_bytes{detail::wavefront_reserve_per_frame};
    detail::VramResidencyPlanContext vram_plan{};
    detail::FilmGrid film_grid{};
    // Zero leaves capacity under direct control of the render options.
    std::uint32_t ooc_wavefront_capacity{};
    std::uint64_t revision{};
    std::uint64_t blas_build_count{0u};
    std::uint64_t tlas_build_count{0u};
    std::uint64_t structural_generation{1u};
    bool has_source_metadata{false};
    std::unique_ptr<ShaderRuntime> shader_runtime;
    bool has_subsurface{};
    std::uint32_t subsurface_instance_count{};
    bool has_ambient_occlusion{};
    bool has_local_ambient_occlusion{};
    std::optional<Buffer<float>> ambient_occlusion_distance_buffer;
    std::map<scene::MaterialId, MaterialBinding>
        material_bindings;
    std::optional<MaterialBinding> world_surface;
    std::uint32_t source_background_object_index{
        ~std::uint32_t{0u}};
    std::uint32_t background_shader_id{
        ~std::uint32_t{0u}};
    std::uint32_t background_shader_flags{};
    std::int32_t source_background_light_group{-1};
    std::uint32_t world_visibility_mask{
        scene::all_ray_visibility};
    std::uint32_t world_max_bounces{1024u};
          Buffer<float> bsdf_lut_buffer;
      Buffer<luisa::float4> color_nodes_lut;
    std::shared_ptr<SpectrumCache> spectrum_cache;
    bool has_dispersive_materials{false};
    [[nodiscard]] bool may_scatter_volume() const noexcept {
        return volume_metadata.stack_size != 0u &&
               (!shader_runtime || shader_runtime->compilation.table.may_scatter_volume());
    }
    [[nodiscard]] std::uint32_t kernel_shader_count() const noexcept {
        return shader_runtime
            ? static_cast<std::uint32_t>(shader_runtime->compilation.kernel_shaders.size())
            : 0u;
    }
    [[nodiscard]] bool needs_shadow_mis() const noexcept {
        return shader_runtime && shader_runtime->shadow_only_skip_buffer.has_value();
    }
    [[nodiscard]] bool may_have_holdout(
        const scene::SceneSnapshot *snapshot = nullptr) const noexcept {
        if (!shader_runtime) {
            return true;
        }
        const bool any_shader_holdout =
            !shader_runtime->compilation.table.valid ||
            shader_runtime->compilation.table
                .usage_for(compiler::svm::SHADER_TYPE_SURFACE)
                .node_types_used[compiler::svm::NODE_CLOSURE_HOLDOUT];
        if (any_shader_holdout) {
            return true;
        }
        if (snapshot != nullptr) {
            const bool any_inst_holdout = std::any_of(
                snapshot->instances.begin(), snapshot->instances.end(),
                [](const auto &kv) noexcept { return kv.second.use_holdout; });
            const bool any_light_holdout = std::any_of(
                snapshot->lights.begin(), snapshot->lights.end(),
                [](const auto &kv) noexcept { return kv.second.use_holdout; });
            return any_inst_holdout || any_light_holdout;
        }
        if (shader_runtime->objects && shader_runtime->objects->image.valid) {
            return std::any_of(
                shader_runtime->objects->image.object_flags.begin(),
                shader_runtime->objects->image.object_flags.end(),
                [](std::uint32_t f) noexcept {
                    return (f & unsigned(compiler::svm::SD_OBJECT_HOLDOUT_MASK)) != 0u;
                });
        }
        return true;
    }
    [[nodiscard]] bool may_have_transparent_surfaces() const noexcept {
        if (!shader_runtime) {
            return true;
        }
        const auto &cu = shader_runtime->compilation.surface_closure_usage;
        return has_transparent_shadow_materials ||
               (cu.surface_closure_mask &
                compiler::svm::ClosureUsage::bit(
                    compiler::svm::CLOSURE_BSDF_TRANSPARENT_ID)) != 0ull ||
               (cu.principled_mask &
                compiler::svm::ClosureUsage::principled_alpha) != 0u;
    }
    [[nodiscard]] bool has_pure_diffuse_surfaces_only(bool has_curves) const noexcept {
        if (!shader_runtime || has_curves) {
            return false;
        }
        const auto smask =
            shader_runtime->compilation.surface_closure_usage.surface_closure_mask;
        const auto diff_bit =
            compiler::svm::ClosureUsage::bit(compiler::svm::CLOSURE_BSDF_DIFFUSE_ID);
        return (smask != 0ull) && ((smask & ~diff_bit) == 0ull);
    }
    [[nodiscard]] bool has_pure_diffuse_surfaces_only() const noexcept {
        return has_pure_diffuse_surfaces_only(!curve_geometries.empty());
    }
    bool has_caustics_casters{false};
    bool has_caustics_receivers{false};
    bool has_caustics_lights{false};
    std::vector<std::uint8_t> caustics_caster_shader_mask;
    std::vector<std::uint8_t> caustics_receiver_shader_mask;
    std::optional<Buffer<CausticsCasterTriangleGpu>> caustics_caster_triangles;
    std::uint32_t caustics_caster_triangle_count{0u};
    std::optional<Buffer<CausticsCasterObjectGpu>> caustics_caster_objects;
    std::uint32_t caustics_caster_object_count{0u};
    [[nodiscard]] bool scene_has_caustics() const noexcept {
        return has_caustics_casters && has_caustics_receivers;
    }
    [[nodiscard]] bool scene_has_mnee_caustics() const noexcept {
        return has_caustics_casters && has_caustics_receivers && has_caustics_lights;
    }
    std::shared_ptr<struct IndexedQuads> indexed_quads;
    std::vector<GeometryResource> geometries;
    std::vector<CurveGeometryResource> curve_geometries;
    std::optional<std::uint32_t> uniform_curve_tag;
    std::uint32_t curve_models{};
    std::vector<Image<float>> images;
    BindlessArray texture_heap;
    TextureMipMode direct_texture_mip_mode{TextureMipMode::isotropic};
    std::uint32_t ptex_max_anisotropy{8u};
    Buffer<luisa::uint4> direct_image_mip_descs;
    std::shared_ptr<VirtualTextureCache> virtual_texture_cache;
    std::shared_ptr<DirectPtexStore> direct_ptex_store;
    std::shared_ptr<class OocAccelCache> ooc_accel_cache;
    std::shared_ptr<class OocInstancePartitionCache> ooc_instance_partition_cache;
    std::shared_ptr<struct VtPreflightShaderCache> vt_preflight_cache;
    // The scene image upload below has one closed set of storage choices:
    // decoded UNORM8 images become BYTE4 and wider/HDR images become FLOAT4.
    // Keep the default conservative so any future/imported storage path still
    // retains HIP's generic R10G10B10A2 sampling support.
    bool may_have_packed_textures{true};
    std::optional<std::uint32_t> environment_texture_slot;
    std::uint32_t environment_width{};
    std::uint32_t environment_height{};
    std::vector<scene::EnvironmentSunDesc> environment_suns;
    std::optional<NishitaEnvironmentRuntime>
        nishita_environment;
    bool environment_emission_is_constant{true};
    bool environment_emission_is_zero{false};
    std::optional<Mat4f> background_equal_area_frame;
    std::uint32_t background_map_width{1u};
    std::uint32_t background_equal_area_source_width{};
    std::uint32_t background_map_height{1u};
    float background_portal_weight{};
    float background_map_weight{};
    float background_guided_sun_weight{};
    luisa::float3 background_guided_sun_axis{
        0.0f, 0.0f, 1.0f};
    float background_guided_sun_radius{};
    BindlessArray heap;
    Buffer<GeometryGpu> geometry_buffer;
    Buffer<InstanceGpu> instance_buffer;
    // Sparse-in-use, dense-by-Cycles-object table for Fast GI ray-length
    // overrides. It stays separate from hot InstanceGpu/traversal records so
    // ordinary closest-hit traffic pays no stride increase.
    Buffer<float> ambient_occlusion_object_distance_buffer;
    std::uint32_t ambient_occlusion_object_distance_count{};
    Buffer<MaterialBindingGpu> geometry_material_buffer;
    Buffer<MaterialBindingGpu> override_material_buffer;
    // Read-only traversal quotient. These tables project the immutable scene
    // records onto exactly the identity/material-capability fields observed by
    // candidate callbacks; full material bindings remain the shading source.
    Buffer<SceneTraversalInstanceGpu> traversal_instance_buffer;
    Buffer<luisa::uint> traversal_material_flags_buffer;
    std::shared_ptr<const struct TriangleSelfMap> triangle_self_map;
    std::optional<Buffer<luisa::uint2>> traversal_object_instance_buffer;
    std::uint32_t traversal_object_instance_count{};
    std::optional<Buffer<luisa::uint>> traversal_shadow_opacity_buffer;
    bool has_transparent_shadow_materials{true};
    bool has_mixed_shadow_opacity_instances{true};
    std::vector<luisa::uint> primary_to_subsurface_local_host;
    std::optional<Buffer<luisa::uint>> primary_to_subsurface_local_buffer;
    std::vector<luisa::uint> primary_to_volume_local_host;
    std::optional<Buffer<luisa::uint>> primary_to_volume_local_buffer;
    bool all_volume_boundary_primitives_have_volume{false};
    Buffer<LightGpu> light_buffer;
  // Optional tables keyed by Cycles object identity. Unlinked scenes bind neither.
  std::optional<Buffer<luisa::uint>> light_link_table;
  std::uint32_t light_link_object_count{};
  bool has_receiver_links{};
  bool has_shadow_links{};
  std::optional<Buffer<luisa::float2>> light_contributions;
    Buffer<luisa::float4> intersectable_light_bounds;
    Buffer<luisa::uint> intersectable_light_indices;
    // OPT-12: compact internal-node table for the analytic light BVH.
    // Each internal node is 4 x uint4 (64 B) storing both child AABBs (as raw
    // IEEE-754 float bits in .xyz) and their uint32 child descriptors in .w
    // (avoiding GPU FTZ flushing of subnormal small-integer leaf counts);
    // node_count == 0 falls back to the linear bounding-sphere loop.
    Buffer<luisa::uint4> intersectable_light_bvh_nodes;
    std::uint32_t intersectable_light_bvh_node_count{};
    std::uint32_t intersectable_light_bvh_max_depth{};
    std::uint32_t light_count{};
    std::uint32_t light_type_mask{0xfu};
    std::uint32_t intersectable_light_count{};
    std::uint32_t intersectable_light_type_mask{0u};
    bool any_intersectable_light_camera_visible{false};
    bool any_intersectable_light_indirect_mis{false};
    // Portal records follow regular lights in light_buffer and never enter
    // the direct-light distribution. Their offset is exactly light_count.
    std::uint32_t portal_count{};
    std::uint32_t photon_only_light_count{};
    Buffer<EmissiveTriangleGpu> emissive_triangle_buffer;
    std::optional<Buffer<EmissiveTriangleGeometryGpu>> emissive_triangle_geometry_buffer;
    bool emissive_triangle_geometry_has_packed_meta{false};
    std::uint32_t emissive_triangle_count{};
    Buffer<LightDistributionGpu> light_distribution_buffer;
    std::optional<Buffer<LightDistributionPayloadGpu>> light_distribution_payload_buffer;
    std::uint32_t light_distribution_count{};
    Buffer<float> light_distribution_cdf_buffer;
    Buffer<luisa::uint> light_distribution_cdf_guide_buffer;
    std::uint32_t light_distribution_cdf_guide_bins{0u};
    Buffer<LightTreeNodeGpu> light_tree_node_buffer;
    Buffer<LightTreeEmitterGpu> light_tree_emitter_buffer;
    // Indexed by flat distribution emitter id: top-level emitter and leaf.
    Buffer<luisa::uint2> light_tree_emitter_mapping_buffer;
    // Indexed by emissive-triangle emitter id: mesh-local emitter and leaf.
    Buffer<luisa::uint2> light_tree_triangle_emitter_mapping_buffer;
    // Concatenated per-mesh-proxy maps from local emitter id to the actual
    // instance-specific emissive-triangle distribution id.
    Buffer<luisa::uint> light_tree_mesh_triangle_buffer;
    Buffer<luisa::uint4> light_tree_triangle_lookup_buffer;
    std::uint32_t light_tree_node_count{};
    std::uint32_t light_tree_emitter_count{};
    std::uint32_t light_tree_triangle_lookup_count{};
    std::uint32_t light_tree_mesh_triangle_count{};
    std::uint32_t light_tree_root{~std::uint32_t{0u}};
    float triangle_area_pdf{};
    float light_selection_pdf{};
    bool environment_in_light_distribution{};
    luisa::float3 background{};
    scene::ShaderColorSpace shader_color_space;
    // Cycles local intersection traverses only the current object's triangle
    // BLAS. Luisa's public traversal abstraction is TLAS-based, so the first
    // exact domain reduction is a secondary TLAS containing every complete
    // triangle object that can originate BSSRDF transport. Candidate user ids
    // map bijectively back to the primary TLAS/InstanceGpu index. The callback
    // still filters the current Cycles object; this structure only removes
    // objects that can be proved unreachable at the host/JIT stage. Keep both
    // TLAS resources after their referenced meshes so reverse member
    // destruction releases acceleration structures first.
    std::optional<Accel> subsurface_accel;
    // Cycles Only Local AO traverses the complete current triangle object and
    // ignores ordinary ray visibility. This secondary TLAS preserves primary
    // instance ids as user ids, while its all-visible masks make that semantic
    // distinction explicit. Curves are intentionally absent.
    std::optional<Accel> ambient_occlusion_local_accel;
    std::optional<Accel> volume_boundary_accel;
    std::optional<Buffer<luisa::uint>> curve_profile;
    std::optional<Buffer<luisa::uint4>> curve_audit;
    std::uint32_t curve_profile_log2{6u};
    std::optional<Buffer<luisa::uint>> volume_shadow_guard_hits;
    std::uint64_t last_volume_shadow_guard_hits{0ull};
    SceneAccel accel;
    CameraDesc camera;
    VolumeSceneMetadata volume_metadata;
    std::shared_ptr<const VolumeMajorantScenePlan> volume_majorant_plan;
};

}// namespace psycles::render::detail
