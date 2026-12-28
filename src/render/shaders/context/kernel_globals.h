#pragma once

#include "../../world/scene_data.h"
#include "../../schedule/memory/ooc/instance_partition_cache.h"

#include <psycles/compiler/svm/compiler.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/compiler/translator.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

namespace psycles::render::detail {

enum class PathShaderDomain : std::uint8_t {
  all_shaders = 0u,
  surface_only = 1u,
  shadow_surface = 2u,
  light_emission = 3u,
  background = 4u,
};

[[nodiscard]] bool has_domain_metadata(
    const SceneData &scene) noexcept;

[[nodiscard]] compiler::svm::ShaderEntryUsage
domain_entry_usage(const SceneData &scene,
                              PathShaderDomain domain) noexcept;

[[nodiscard]] compiler::svm::ShaderEntryUsage
masked_entry_usage(const SceneData &scene,
                              std::span<const std::uint8_t> active_shader_mask) noexcept;

[[nodiscard]] std::vector<std::uint8_t>
domain_shader_mask(const SceneData &scene,
                              PathShaderDomain domain) noexcept;

// Pure host join of all 26 per-shader compile-time specialization fields over a
// filtered shader domain/mask. Shared between SceneKernelGlobals and surface
// bucket equivalence classification so new fields cannot drift out of sync.
struct AggregatedShaderStaticMetadata {
  bool may_have_thin_film{false};
  compiler::svm::ClosureUsage closure_usage{compiler::svm::ClosureUsage::none()};
  std::uint32_t mix_blend_mask{0u};
  shaders::NormalMapUsage normal_map_usage{
      .space_mask = 0u, .uses_original_base = false};
  shaders::NoiseStaticOptions noise_static_options{
      .may_have_distortion = false, .may_need_color = false};
  std::uint32_t tex_coord_mask{0u};
  bool bump_uses_object_space{false};
  bool curves_may_extrapolate{false};
  std::uint64_t math_type_mask{0ull};
  std::uint64_t vector_math_type_mask{0ull};
  shaders::MappingStaticOptions mapping_static_options{
      .type_mask = 0u, .may_rotate = false};
  std::uint32_t map_range_type_mask{0u};
  shaders::VoronoiStaticOptions voronoi_static_options{
      .dimension_mask = 0u,
      .feature_mask = 0u,
      .metric_mask = 0u,
      .may_have_detail = false,
      .may_normalize = false,
      .may_need_color = false,
      .may_need_position = false,
      .may_need_radius = false};
  shaders::WaveStaticOptions wave_static_options{
      .type_mask = 0u, .profile_mask = 0u, .may_have_distortion = false};

  [[nodiscard]] static constexpr AggregatedShaderStaticMetadata
  conservative_defaults() noexcept {
    return {.may_have_thin_film = true,
            .closure_usage = {},
            .mix_blend_mask = ~0u,
            .normal_map_usage = {},
            .noise_static_options = {},
            .tex_coord_mask = ~0u,
            .bump_uses_object_space = true,
            .curves_may_extrapolate = true,
            .math_type_mask = ~0ull,
            .vector_math_type_mask = ~0ull,
            .mapping_static_options = {},
            .map_range_type_mask = ~0u,
            .voronoi_static_options = {},
            .wave_static_options = {}};
  }

  [[nodiscard]] constexpr bool
  operator==(const AggregatedShaderStaticMetadata &) const noexcept = default;
};

[[nodiscard]] std::optional<AggregatedShaderStaticMetadata>
aggregate_shader_static_metadata(
    const SceneData &scene,
    PathShaderDomain domain = PathShaderDomain::all_shaders,
    std::span<const std::uint8_t> explicit_shader_mask = {}) noexcept;

// Host/JIT adapter from Psycles' uploaded scene resources to the exact
// KernelGlobals services observed by the copied Cycles SVM handlers. Virtual
// calls execute only while recording the shader AST; no vtable or provider
// object enters device memory.
class SceneKernelGlobals final
    : public shaders::KernelGlobals,
      public shaders::InfoServices {

  private:
    [[nodiscard]] static Bool attribute_found(
        const shaders::AttributeDescriptor &descriptor) noexcept;
    [[nodiscard]] Float4 kernel_image_interp_resolved(
        shaders::ShaderData &shader_data,
        Expr<std::int32_t> binding,
        const shaders::Dual2 &uv) const noexcept;
    std::shared_ptr<SceneData> _scene;
    const Var<RenderKernelParameters> &_parameters;
    CameraProjection _camera_projection;
    bool _has_shadow_terminator_shading_offset{true};
    AggregatedShaderStaticMetadata _static_metadata{
        AggregatedShaderStaticMetadata::conservative_defaults()};
    shaders::SurfaceAttributeSummary _surface_attribute_summary{};
    std::unordered_map<std::uint64_t, shaders::SurfaceAttributeSummary>
        _attribute_summaries_by_id;
    bool _has_attribute_summary_table{false};
    bool _has_curves{true};
    bool _has_bicubic_images{true};
    bool _has_failed_images{true};
    bool _has_compact_channel_images{false};
    bool _contiguous_texture_slots{false};
    std::uint32_t _base_texture_slot{};
    std::uint32_t _image_binding_count{};
    bool _force_direct_textures{false};
    UInt *_vt_miss_page{nullptr};
    const UInt *_vt_preflight_weight{nullptr};
    const Float *_volume_range_endpoint{nullptr};
    std::shared_ptr<const shaders::AmbientOcclusionServices> _ambient_occlusion;
    const SpectrumInstance *_spectrum{nullptr};
    mutable Bool _caustics_reflective;
    mutable Bool _caustics_refractive;
    mutable std::optional<Bool> _caustics_reflective_override{};
    mutable std::optional<Bool> _caustics_refractive_override{};
    luisa::compute::Float4x4 _camera_to_world;
    luisa::compute::Float4x4 _world_to_camera;
    mutable Bool _is_primary_camera_ray{false};
    const PartitionHitPayload *_partition_hit{nullptr};

  public:
    void set_is_primary_camera_ray(
        std::optional<luisa::compute::Expr<bool>> value) const noexcept {
        _is_primary_camera_ray =
            value.has_value() ? Bool(*value) : Bool(false);
    }
    [[nodiscard]] Bool is_primary_camera_ray() const noexcept {
        return _is_primary_camera_ray;
    }

    void set_caustics_override(
        std::optional<luisa::compute::Expr<bool>> reflective,
        std::optional<luisa::compute::Expr<bool>> refractive) const noexcept {
        if (reflective.has_value()) {
            _caustics_reflective_override.emplace(*reflective);
        } else {
            _caustics_reflective_override.reset();
        }
        if (refractive.has_value()) {
            _caustics_refractive_override.emplace(*refractive);
        } else {
            _caustics_refractive_override.reset();
        }
    }
    [[nodiscard]] std::pair<std::optional<Bool>, std::optional<Bool>>
    caustics_override() const noexcept {
        return {_caustics_reflective_override, _caustics_refractive_override};
    }
    void restore_caustics_override(
        const std::pair<std::optional<Bool>, std::optional<Bool>> &saved) const noexcept {
        _caustics_reflective_override = saved.first;
        _caustics_refractive_override = saved.second;
    }

    // Only the majorant bake supplies a bound. Camera and shadow paths
    // always evaluate the procedural field at the actual point.
    void use_volume_range_endpoint(const Float &value) noexcept {
        _volume_range_endpoint = &value;
    }

    SceneKernelGlobals(
        std::shared_ptr<SceneData> scene,
        const Var<RenderKernelParameters> &parameters,
        CameraProjection camera_projection,
        Expr<bool> reflective_caustics,
        Expr<bool> refractive_caustics,
        PathShaderDomain domain =
            PathShaderDomain::all_shaders,
        std::span<const std::uint8_t> explicit_shader_mask = {},
        bool force_direct_textures = false,
        UInt *vt_miss_page = nullptr,
        const UInt *vt_preflight_weight = nullptr,
        const SpectrumInstance *spectrum = nullptr,
        std::optional<Expr<bool>> is_primary_camera_ray = std::nullopt,
        const PartitionHitPayload *partition_hit = nullptr,
        std::shared_ptr<const shaders::AmbientOcclusionServices> ambient_occlusion = {}) noexcept;
    [[nodiscard]] Bool caustics_reflective() const noexcept override;
    [[nodiscard]] Bool caustics_refractive() const noexcept override;
    [[nodiscard]] Bool background_use_sun_guiding() const noexcept override;
    [[nodiscard]] bool has_shadow_terminator_shading_offset() const noexcept override;
    [[nodiscard]] bool may_have_thin_film() const noexcept override;
    [[nodiscard]] const SpectrumInstance *spectrum() const noexcept override;
    [[nodiscard]] bool is_spectral() const noexcept override;
    [[nodiscard]] bool has_dispersive_materials() const noexcept override;
    [[nodiscard]] Float shader_dispersion_abbe(
        Expr<std::uint32_t> shader_id) const noexcept override;
    [[nodiscard]] compiler::svm::ClosureUsage closure_usage() const noexcept override;
    [[nodiscard]] shaders::SurfaceAttributeSummary surface_attribute_summary() const noexcept override;
    [[nodiscard]] shaders::SurfaceAttributeSummary attribute_summary_for_id(
        std::uint64_t id) const noexcept override;
    [[nodiscard]] shaders::NormalMapUsage normal_map_usage() const noexcept override;
    [[nodiscard]] std::uint32_t mix_blend_mask() const noexcept override;
    [[nodiscard]] shaders::NoiseStaticOptions noise_static_options() const noexcept override;
    [[nodiscard]] std::uint32_t tex_coord_mask() const noexcept override;
    [[nodiscard]] bool bump_uses_object_space() const noexcept override;
    [[nodiscard]] bool curves_may_extrapolate() const noexcept override;
    [[nodiscard]] std::uint64_t math_type_mask() const noexcept override;
    [[nodiscard]] std::uint64_t vector_math_type_mask() const noexcept override;
    [[nodiscard]] shaders::MappingStaticOptions mapping_static_options() const noexcept override;
    [[nodiscard]] std::uint32_t map_range_type_mask() const noexcept override;
    [[nodiscard]] shaders::VoronoiStaticOptions voronoi_static_options() const noexcept override;
    [[nodiscard]] shaders::WaveStaticOptions wave_static_options() const noexcept override;
    [[nodiscard]] bool has_curves() const noexcept override;
    [[nodiscard]] Float object_shadow_terminator_shading_offset(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] std::optional<Float> object_volume_density(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Float ies(
        Expr<std::uint32_t> offset) const noexcept override;
    [[nodiscard]] const shaders::InfoServices *
    info_services() const noexcept override;
    [[nodiscard]] const shaders::AmbientOcclusionServices *
    ambient_occlusion_services() const noexcept override;
    [[nodiscard]] std::span<const compiler::osl::ScriptBinding>
    osl_scripts() const noexcept override;

      [[nodiscard]] Float bsdf_lut_data(
          Expr<std::uint32_t> index) const noexcept override;
      [[nodiscard]] const luisa::compute::Buffer<luisa::float4> *
      color_nodes_table() const noexcept override;
      [[nodiscard]] std::optional<shaders::JitLutAllocation>
      allocate_jit_lut(
          std::span<const luisa::uint> data) const noexcept override;
    [[nodiscard]] shaders::TriangleVertices triangle_vertices(
        Expr<std::uint32_t> object,
        Expr<std::uint32_t> prim) const noexcept override;
    [[nodiscard]] shaders::TriangleVertices motion_triangle_vertices(
        Expr<std::uint32_t> object,
        Expr<std::uint32_t> prim,
        Expr<float> time) const noexcept override;
    [[nodiscard]] Float3 film_rgb_to_y() const noexcept override;
    [[nodiscard]] Float3 primitive_tangent(
        const shaders::ShaderData &shader_data) const noexcept override;
    void project_surface_footprint(
        shaders::ShaderData &sd) const noexcept override;
    [[nodiscard]] shaders::Dual3 primitive_tangent_derivative(
        const shaders::ShaderData &shader_data) const noexcept override;
    [[nodiscard]] UInt object_attribute_map_offset(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Var<compiler::svm::AttributeMap> attribute_map(
        Expr<std::uint32_t> offset) const noexcept override;
    [[nodiscard]] std::optional<luisa::compute::UInt2>
    find_attribute_map_offset(
        Expr<std::uint32_t> start_offset,
        Expr<luisa::ulong> id) const noexcept override;
    [[nodiscard]] std::optional<shaders::SurfaceAttributeBuffers>
    surface_attribute_buffers() const noexcept override;
    [[nodiscard]] bool prefers_outlined_loops() const noexcept override;
    [[nodiscard]] Float attribute_float(
        Expr<std::int32_t> offset) const noexcept override;
    [[nodiscard]] Float2 attribute_float2(
        Expr<std::int32_t> offset) const noexcept override;
    [[nodiscard]] Var<compiler::svm::packed_float3> attribute_float3(
        Expr<std::int32_t> offset) const noexcept override;
    [[nodiscard]] Float4 attribute_float4(
        Expr<std::int32_t> offset) const noexcept override;
    [[nodiscard]] Var<compiler::svm::uchar4> attribute_uchar4(
        Expr<std::int32_t> offset) const noexcept override;
    [[nodiscard]] Var<compiler::svm::packed_normal> attribute_normal(
        Expr<std::int32_t> offset) const noexcept override;
    [[nodiscard]] luisa::compute::UInt3 triangle_vertex_indices(
        Expr<std::uint32_t> prim) const noexcept override;
    [[nodiscard]] UInt triangle_shader(
        Expr<std::uint32_t> prim) const noexcept override;
    [[nodiscard]] Int object_normal_offset(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] std::optional<UInt> normal_vector_code(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] UInt object_num_geom_steps(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Int object_num_vertices(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Int object_num_primitives(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Float3 object_dupli_generated(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Float3 object_dupli_uv(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] UInt camera_type() const noexcept override;
    [[nodiscard]] Float camera_width() const noexcept override;
    [[nodiscard]] Float camera_height() const noexcept override;
    [[nodiscard]] Float3 camera_world_to_ndc(
        const shaders::ShaderData &shader_data,
        Expr<luisa::float3> position) const noexcept override;
    [[nodiscard]] Var<compiler::svm::KernelCurve> curve(
        Expr<std::uint32_t> prim) const noexcept override;
    [[nodiscard]] Int object_position_offset(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Float4 curve_key(
        Expr<std::int32_t> key) const noexcept override;
    [[nodiscard]] Bool film_is_rec709() const noexcept override;
    [[nodiscard]] Float3 film_xyz_to_r() const noexcept override;
    [[nodiscard]] Float3 film_xyz_to_g() const noexcept override;
    [[nodiscard]] Float3 film_xyz_to_b() const noexcept override;
    [[nodiscard]] Float3 film_rec709_to_r() const noexcept override;
    [[nodiscard]] Float3 film_rec709_to_g() const noexcept override;
    [[nodiscard]] Float3 film_rec709_to_b() const noexcept override;
    [[nodiscard]] Float3 object_inverse_position_transform_if_object(
        const shaders::ShaderData &shader_data,
        Expr<luisa::float3> value) const noexcept override;
    [[nodiscard]] shaders::Dual3
    object_inverse_position_transform_if_object_derivative(
        const shaders::ShaderData &shader_data,
        const shaders::Dual3 &value) const noexcept override;
    [[nodiscard]] Float3 object_inverse_position_transform(
        const shaders::ShaderData &shader_data,
        Expr<luisa::float3> value) const noexcept override;
    [[nodiscard]] std::optional<shaders::DirectImageSlotInfo>
    direct_image_slot_info(std::int32_t image_texture_id) const noexcept override;
    [[nodiscard]] Float4 kernel_image_interp_direct_slot(
        shaders::ShaderData &shader_data,
        Expr<std::uint32_t> texture_slot,
        std::uint32_t channel_mode,
        const shaders::Dual2 &uv) const noexcept override;
    [[nodiscard]] Float4 kernel_image_interp_with_udim(
        shaders::ShaderData &shader_data,
        Expr<std::int32_t> image_texture_id,
        const shaders::Dual2 &uv) const noexcept override;
    [[nodiscard]] Float4 kernel_image_interp_3d(
        shaders::ShaderData &shader_data,
        Expr<std::int32_t> image_texture_id,
        Expr<luisa::float3> position,
        Expr<std::int32_t> interpolation,
        Expr<bool> stochastic) const noexcept override;

    [[nodiscard]] Float3 object_location(
        const shaders::ShaderData &shader_data) const noexcept override;
    [[nodiscard]] Float3 object_color(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Float object_alpha(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Float object_pass_id(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Float shader_pass_id(
        const shaders::ShaderData &shader_data) const noexcept override;
    [[nodiscard]] Float object_random_number(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] Int object_particle_id(
        Expr<std::uint32_t> object) const noexcept override;
    [[nodiscard]] UInt particle_index(
        Expr<std::int32_t> particle) const noexcept override;
    [[nodiscard]] Float particle_age(
        Expr<std::int32_t> particle) const noexcept override;
    [[nodiscard]] Float particle_lifetime(
        Expr<std::int32_t> particle) const noexcept override;
    [[nodiscard]] Float particle_size(
        Expr<std::int32_t> particle) const noexcept override;
    [[nodiscard]] Float3 particle_location(
        Expr<std::int32_t> particle) const noexcept override;
    [[nodiscard]] Float3 particle_velocity(
        Expr<std::int32_t> particle) const noexcept override;
    [[nodiscard]] Float3 particle_angular_velocity(
        Expr<std::int32_t> particle) const noexcept override;
    [[nodiscard]] Float curve_thickness(
        const shaders::ShaderData &shader_data) const noexcept override;
    [[nodiscard]] Float3 point_position(
        const shaders::ShaderData &shader_data) const noexcept override;
    [[nodiscard]] Float point_radius(
        const shaders::ShaderData &shader_data) const noexcept override;
};

[[nodiscard]] inline compiler::SvmTranslationRequest
with_shader_tuning(const SceneData &scene,
                       compiler::SvmTranslationRequest request) noexcept {
  const auto &t = scene.tuning;
  request.structural_dedup = t.svm_structural_dedup;
  request.direct_jit_max_shaders = t.svm_jit_max_shaders;
  request.direct_jit_max_weight = t.svm_jit_max_weight;
  request.allow_larger_outlined_programs =
      !t.svm_jit_max_shaders_explicit && !t.svm_jit_max_weight_explicit &&
      t.svm_jit_max_shaders == compiler::direct_jit_max_shaders() &&
      t.svm_jit_max_weight == compiler::direct_jit_max_weight();
  switch (t.svm_backend) {
    case SvmBackendMode::bytecode_vm:
      request.backend_override = compiler::SvmBackendStrategy::bytecode_vm;
      break;
    case SvmBackendMode::direct_jit:
      request.backend_override = compiler::SvmBackendStrategy::direct_jit;
      break;
    case SvmBackendMode::auto_select:
    default:
      request.backend_override = compiler::SvmBackendStrategy::auto_select;
      break;
  }
  request.outline_chunk_groups_override = t.svm_outline_chunk_groups;
  request.outline_chunk_weight_override = t.svm_outline_chunk_weight;
  request.dynamic_material_parameters =
      (!scene.has_source_metadata || t.dynamic_material_parameters);
  return request;
}

} // namespace psycles::render::detail
