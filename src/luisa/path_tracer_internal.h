#pragma once

#include <psycles/luisa/path_tracer.h>

#include <psycles/compiler/cycles_svm_scene.h>
#include <psycles/compiler/cycles_svm_object_scene.h>
#include <psycles/luisa/cycles_path_state.h>
#include <psycles/luisa/cycles_sampler.h>
#include <psycles/luisa/cycles_spectrum.h>
#include <psycles/luisa/integrator.h>
#include <psycles/luisa/sampler.h>
#include <psycles/luisa/spectrum.h>
#include <psycles/luisa/volume_majorant_hierarchy.h>

#include "../render/schedule/executor.h"
#include "../render/shaders/context/scene_image.h"
#include "../render/schedule/memory/vt/udim_image.h"
#include "../render/schedule/memory/geometry_residency_plan.h"
#include "../render/schedule/memory/vram_residency_planner.h"
#include "../render/film/film_grid.h"
#include "../render/world/types.h"
#include "../render/world/accel.h"
#include "../render/world/volume_metadata.h"
#include "../render/math/math_constants.h"
#include "../render/volumes/volume_guiding_filter.h"
#include "../render/lights/nee_ris_tile_table.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <deque>
#include <vector>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/vector.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/rtx/accel.h>
#include <luisa/dsl/rtx/hit.h>
#include <luisa/dsl/rtx/ray.h>
#include <luisa/dsl/rtx/ray_query.h>
#include <luisa/dsl/sugar.h>
#include <luisa/dsl/syntax.h>
#include <luisa/luisa-compute.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/mesh.h>
#include <luisa/runtime/rtx/procedural_primitive.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace psycles::luisa_backend::detail {

struct PathDiagnosticBufferLayout {
    std::size_t path_trace_slot_count{};
    std::size_t surface_closure_count_histogram_base{};
    std::size_t surface_closure_count_histogram_slot_count{};
    std::size_t allocation_slot_count{};
};

[[nodiscard]] PathDiagnosticBufferLayout path_diagnostic_buffer_layout(
    const LuisaPathTracerOptions &options) noexcept;

namespace cycles_sampler =
    ::psycles::luisa_backend::cycles_sampler;
namespace tabulated_sobol =
    ::psycles::sampling::tabulated_sobol;

using contract::CameraDesc;
using contract::CameraProjection;
using contract::CameraSensorFit;
using contract::ImageExtent;
using contract::LightType;
using contract::PassKind;
using contract::PassRequest;
using contract::PassTile;
using contract::PixelWindow;
using contract::RayVisibility;
using contract::RenderDiagnostic;
using contract::RenderSettings;
using contract::SampleRange;
using contract::SceneSnapshot;
using luisa::compute::Accel;
using luisa::compute::AccelVar;
using luisa::compute::BindlessArray;
using luisa::compute::BindlessVar;
using luisa::compute::Bool;
using luisa::compute::Buffer;
using luisa::compute::BufferFloat;
using luisa::compute::BufferFloat3;
using luisa::compute::BufferFloat4;
using luisa::compute::BufferUInt;
using luisa::compute::Callable;
using luisa::compute::cast;
using luisa::compute::clamp;
using luisa::compute::cross;
using luisa::compute::def;
using luisa::compute::dispatch_id;
using luisa::compute::dispatch_x;
using luisa::compute::dot;
using luisa::compute::Expr;
using luisa::compute::Float;
using luisa::compute::Float2;
using luisa::compute::Float3;
using luisa::compute::Float4;
using luisa::compute::Image;
using luisa::compute::ImageFloat;
using luisa::compute::Int;
using luisa::compute::inverse;
using luisa::compute::Kernel1D;
using luisa::compute::Kernel2D;
using luisa::compute::length_squared;
using luisa::compute::make_float2;
using luisa::compute::make_float3;
using luisa::compute::make_float4;
using luisa::compute::make_float4x4;
using luisa::compute::make_ray;
using luisa::compute::make_uint2;
using luisa::compute::max;
using luisa::compute::Mesh;
using luisa::compute::min;
using luisa::compute::normalize;
using luisa::compute::offset_ray_origin;
using luisa::compute::ProceduralPrimitive;
using luisa::compute::select;
using luisa::compute::set_block_size;
using luisa::compute::Shader1D;
using luisa::compute::Stream;
using luisa::compute::synchronize;
using luisa::compute::transpose;
using luisa::compute::Triangle;
using luisa::compute::triangle_interpolate;
using luisa::compute::UInt;
using luisa::compute::UInt2;
using luisa::compute::Var;

// Cycles uses FLT_MAX both as the unbounded ray interval and as the observable
// distant/background shader distance. A smaller finite sentinel changes the
// SHADE_LIGHT_NEE sun setup branch and Light Path's Ray Length.
constexpr auto ray_maximum = std::numeric_limits<float>::max();
// Slot 9 stores the Cycles intersection representation of positions. It
// aliases slot 1 for object-space geometry and points at host-transformed
// vertices for single-user static meshes.
// Slots 10-12 retain the position, normal, and tangent state from before
// true displacement. Non-displaced geometry aliases these slots to the
// ordinary buffers, so shader code has one invariant representation.
constexpr std::uint32_t geometry_bindless_stride = 13u;
constexpr std::uint32_t geometry_normal_corner = 1u << 0u;
constexpr std::uint32_t geometry_uv_corner = 1u << 1u;
constexpr std::uint32_t geometry_uv_tangent_corner = 1u << 2u;
constexpr std::uint32_t geometry_generated_corner = 1u << 3u;
constexpr std::uint32_t geometry_curve_default_uv = 1u << 4u;
constexpr std::uint32_t attribute_domain_point = 0u;
constexpr std::uint32_t attribute_domain_corner = 1u;
constexpr std::uint32_t attribute_domain_face = 2u;
constexpr std::uint32_t attribute_domain_curve = 3u;
constexpr std::uint32_t attribute_domain_mask = 0xffu;
constexpr std::uint32_t attribute_format_shift = 8u;
constexpr std::uint32_t attribute_format_float4 = 0u;
constexpr std::uint32_t attribute_format_float2 = 1u;

[[nodiscard]] constexpr std::uint32_t pack_attribute_layout(
    std::uint32_t domain,
    std::uint32_t format = attribute_format_float4) noexcept {
    return (domain & attribute_domain_mask) |
           (format << attribute_format_shift);
}
constexpr auto camera_visibility =
    contract::visibility_bit(RayVisibility::camera);
constexpr auto diffuse_visibility =
    contract::visibility_bit(RayVisibility::diffuse);
constexpr auto glossy_visibility =
    contract::visibility_bit(RayVisibility::glossy);
constexpr auto transmission_visibility =
    contract::visibility_bit(RayVisibility::transmission);
constexpr auto shadow_visibility =
    contract::visibility_bit(RayVisibility::shadow);
constexpr auto volume_scatter_visibility =
    contract::visibility_bit(RayVisibility::volume_scatter);
// Cycles considers a mesh usable as a sampled light only when at least one
// non-camera transport class can reach it. Keep this mask shared by scene
// construction and JIT-stage primitive resolution so forward-hit MIS and the
// emitter distribution cannot disagree about membership.
constexpr auto mesh_light_sampling_visibility =
    diffuse_visibility | glossy_visibility | transmission_visibility |
    volume_scatter_visibility;
static_assert(
    static_cast<std::uint32_t>(
        contract::EmissionSampling::front_back) <=
    (material_emission_sampling_mask >>
     material_emission_sampling_shift));
constexpr std::uint32_t light_flag_normalize = 1u << 0u;
constexpr std::uint32_t light_flag_ellipse = 1u << 1u;
constexpr std::uint32_t light_flag_sphere = 1u << 2u;
constexpr std::uint32_t light_flag_use_mis = 1u << 3u;
constexpr std::uint32_t light_flag_forward_intersectable =
    1u << 5u;
constexpr std::uint32_t light_flag_constant_emission =
    1u << 6u;
constexpr std::uint32_t light_flag_caustics = 1u << 7u;
constexpr std::uint32_t light_flag_opaque_to_camera = 1u << 8u;
constexpr std::uint32_t light_flag_caustics_shadow = 1u << 9u;
constexpr std::uint32_t light_flag_two_sided = 1u << 10u;


struct MaterialBinding {
    std::uint32_t surface_tag{};
    std::uint32_t parameter_block{};
    std::uint32_t cycles_shader_index{
        ~std::uint32_t{0u}};
    // Stable path-stack fallback for renderer-neutral scenes which do not
    // carry Blender's exact Cycles shader index.
    std::uint32_t material_identity{
        ~std::uint32_t{0u}};
    std::uint32_t flags{};
    // Authored Cycles sampling policy. This is intentionally independent of
    // material_flag_may_emit: an emissive closure remains visible when light
    // sampling is disabled, but it must not compete in forward-hit MIS.
    contract::EmissionSampling emission_sampling{
        contract::EmissionSampling::automatic};
    contract::VolumeSampling volume_sampling{
        contract::VolumeSampling::
            multiple_importance};
};

[[nodiscard]] inline constexpr luisa::compute::AccelOption
static_scene_accel_option() noexcept {
    return {
        .hint = luisa::compute::AccelOption::UsageHint::FAST_TRACE,
        .allow_compaction = true,
        .allow_update = false};
}

[[nodiscard]] inline constexpr luisa::compute::AccelOption
dynamic_tlas_accel_option() noexcept {
    return {
        .hint = luisa::compute::AccelOption::UsageHint::FAST_TRACE,
        .allow_compaction = false,
        .allow_update = true};
}

[[nodiscard]] inline constexpr luisa::compute::AccelOption
ooc_dynamic_tlas_accel_option() noexcept {
    return {
        .hint = luisa::compute::AccelOption::UsageHint::FAST_BUILD,
        .allow_compaction = false,
        .allow_update = true};
}

struct GeometryResource {
    Buffer<luisa::float3> positions;
    Buffer<Triangle> triangles;
    Buffer<luisa::uint> triangle_material_slots;
    Buffer<luisa::uint> triangle_smooth;
    std::optional<Buffer<luisa::float3>>
        cycles_intersection_positions;
    Mesh mesh;
};

struct CurveGeometryResource {
    Buffer<luisa::compute::AABB> bounds;
    Buffer<CurveSegmentGpu> segments;
    Buffer<luisa::float4> orientation;
    Buffer<luisa::float4> keys;
    Buffer<luisa::uint> material_slots;
    ProceduralPrimitive primitive;
};

struct AttributeUpload {
    std::uint64_t id{};
    std::uint32_t domain{};
    luisa::vector<luisa::float4> values;
};

struct UvTangentLayerUpload {
    std::size_t uv_attribute_index{};
    std::optional<std::size_t> tangent_attribute_index;
    std::optional<std::size_t> undisplaced_tangent_attribute_index;
};

struct GeometryUpload {
    std::uint32_t attribute_domains{};
    bool default_uv_available{};
    luisa::float4x4 generated_transform{};
    luisa::vector<luisa::float3> positions;
    luisa::vector<luisa::float3> cycles_intersection_positions;
    luisa::vector<luisa::float3> normals;
    luisa::vector<luisa::float2> uv;
    luisa::vector<luisa::float4> uv_tangents;
    luisa::vector<luisa::float3> undisplaced_positions;
    luisa::vector<luisa::float3> undisplaced_normals;
    luisa::vector<luisa::float4> undisplaced_uv_tangents;
    luisa::vector<luisa::float3> generated;
    luisa::vector<Triangle> triangles;
    luisa::vector<luisa::uint> triangle_material_slots;
    luisa::vector<float> triangle_random_per_island;
    luisa::vector<luisa::uint> triangle_smooth;
    luisa::vector<float> triangle_ptex_face_id;
    luisa::vector<luisa::float2> ptex_uv_corner;
    std::vector<AttributeUpload> attributes;
    std::vector<UvTangentLayerUpload> uv_tangent_layers;
};

struct NishitaEnvironmentRuntime {
    contract::NishitaSkyDesc parameters;
    luisa::float3 pixel_bottom_xyz{};
    luisa::float3 pixel_top_xyz{};
    luisa::float3 sun_direction{};
    float angular_radius{};
};

template <typename T>
struct BankedSvmBuffer {
    using element_type = T;
    Buffer<T> primary;
    std::vector<Buffer<T>> additional;

    BankedSvmBuffer() = default;
    BankedSvmBuffer(Buffer<T> &&buffer) noexcept : primary{std::move(buffer)} {}
    BankedSvmBuffer &operator=(Buffer<T> &&buffer) noexcept {
        primary = std::move(buffer);
        additional.clear();
        return *this;
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return static_cast<bool>(primary);
    }
    [[nodiscard]] const Buffer<T> *contiguous() const noexcept {
        return additional.empty() ? &primary : nullptr;
    }
    [[nodiscard]] std::size_t total_size() const noexcept {
        std::size_t n = primary ? primary.size() : 0u;
        for (const auto &part : additional) { n += part.size(); }
        return n;
    }
    [[nodiscard]] std::size_t size_bytes() const noexcept {
        return total_size() * sizeof(T);
    }
    [[nodiscard]] auto read(Expr<luisa::uint> index) const noexcept {
        if (additional.empty()) { return primary->read(index); }
        using Result = decltype(primary->read(index));
        Result result;
        const auto capacity = primary.size();
        const auto cap_u = static_cast<luisa::uint>(capacity);
        $if (index < cap_u) {
            result = primary->read(index);
        };
        for (std::size_t i = 0u; i < additional.size(); ++i) {
            const auto &part = additional[i];
            const UInt local = index - static_cast<luisa::uint>((i + 1u) * capacity);
            $if (local < static_cast<luisa::uint>(part.size())) {
                result = part->read(local);
            };
        }
        return result;
    }
};

// Transactional host/device image of Cycles' native scene-wide SVM program.
// `material_shader_indices` is required only for renderer-authored scenes that
// lack Blender's source index; Blender bundles preserve their exact
// Scene::shaders identity. Resources remain typed and separately indexed just
// as in Cycles DeviceScene.
struct CyclesSvmGeometryRuntime {
    CyclesSvmGeometrySceneImage image;
    BankedSvmBuffer<compiler::cycles_svm::AttributeMap> attribute_map_buffer;
    BankedSvmBuffer<float> attribute_float_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float2> attribute_float2_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float3> attribute_float3_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float4> attribute_float4_buffer;
    BankedSvmBuffer<compiler::cycles_svm::uchar4> attribute_uchar4_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_normal> attribute_normal_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float3> triangle_vertex_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float4> curve_key_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_float4> point_buffer;
    BankedSvmBuffer<compiler::cycles_svm::packed_uint3> triangle_index_buffer;
    BankedSvmBuffer<luisa::uint> triangle_shader_buffer;
    BankedSvmBuffer<compiler::cycles_svm::KernelCurve> curve_buffer;
    BankedSvmBuffer<CyclesSvmVolumeGridGpu> volume_grid_buffer;
    BankedSvmBuffer<float> volume_voxel_buffer;
    // Immutable geometry initialized directly in mapped host memory.
    std::uint64_t host_backed_bytes{};
    std::uint64_t host_backing_credit{};
    std::uint64_t host_mapped_tables{};
};

struct CyclesSvmObjectRuntime {
    using Record = compiler::cycles_svm::KernelObject;
    CyclesSvmObjectSceneImage image;
    Buffer<Record> object_buffer;
    std::vector<Buffer<Record>> additional_object_buffers;
    Buffer<luisa::uint> object_flag_buffer;

    [[nodiscard]] const Buffer<Record> *contiguous_objects() const noexcept {
        return additional_object_buffers.empty() ? &object_buffer : nullptr;
    }
    // Keep the 32-bit Cycles object index (including holes and OBJECT_NONE)
    // unchanged outside the read itself. Single-buffer programs use the
    // original direct load, including the lazy attribute/transform callables.
    template<typename F>
    [[nodiscard]] auto with_object(Expr<luisa::uint> index, F &&load) const noexcept {
        if (additional_object_buffers.empty()) { return load(object_buffer, index); }
        using Result = decltype(load(object_buffer, index));
        Result result;
        const auto capacity = static_cast<luisa::uint>(object_buffer.size());
        $if ((index < capacity) | (index == ~luisa::uint{0u})) {
            result = load(object_buffer, index);
        };
        for (std::size_t i = 0u; i < additional_object_buffers.size(); ++i) {
            const auto &part = additional_object_buffers[i];
            const UInt local = index - static_cast<luisa::uint>((i + 1u) * capacity);
            $if (local < static_cast<luisa::uint>(part.size())) {
                result = load(part, local);
            };
        }
        return result;
    }
    [[nodiscard]] Var<Record> read_object(Expr<luisa::uint> index) const noexcept;
    void upload_objects(Stream &stream, std::uint64_t &queued_bytes) noexcept;
    void update_objects(Stream &stream) noexcept;
};

struct CyclesSvmNishitaImageRuntime {
    compiler::cycles_svm::NishitaImageBinding parameters;
    std::uint32_t texture_slot{};
};

struct CyclesSvmRuntime {
    compiler::cycles_svm::CompiledShaderTable compilation;
    // Exact Cycles Scene::dscene.data.kernel_features projection consumed as
    // a host/JIT specialization constant. Shader features are known at
    // compilation; geometry features are added transactionally at finalization.
    std::uint32_t kernel_features{};
    compiler::cycles_svm::ObjectIdentityPlan object_identities;
    compiler::cycles_svm::ParticleTableImage particles;
    std::map<contract::MaterialId, std::uint32_t>
        material_shader_indices;
    luisa::vector<CyclesSvmImageBindingGpu> image_bindings;
    UdimImageLayout udim;
    std::optional<Buffer<luisa::uint2>> udim_lookup;
    // Cycles SkyLoader resources occupy the same logical image-handle table
    // as exported images, but are generated from immutable node parameters.
    // Their bindless slots are assigned once during scene construction and
    // never alias a scene ImageId.
    std::vector<CyclesSvmNishitaImageRuntime> nishita_images;
    luisa::vector<CyclesSvmParticleGpu> particle_records;
          std::optional<Buffer<luisa::uint>> word_buffer;
      std::deque<Buffer<luisa::uint>> jit_lut_buffers;
    std::optional<Buffer<compiler::cycles_svm::KernelShader>>
        kernel_shader_buffer;
    std::vector<luisa::uint> shadow_only_skip;
    std::optional<Buffer<luisa::uint>> shadow_only_skip_buffer;
    std::optional<Buffer<float>> ies_buffer;
    std::optional<Buffer<CyclesSvmImageBindingGpu>>
        image_binding_buffer;
    std::optional<Buffer<CyclesSvmParticleGpu>> particle_buffer;
    bool has_dispersive_materials{false};
    std::vector<float> dispersion_abbe_values;
    std::optional<Buffer<float>> dispersion_abbe_buffer;
    // Null is the only pre-finalization state. The complete typed image is
    // installed atomically after displacement has fixed the final geometry.
    std::unique_ptr<CyclesSvmGeometryRuntime> geometry;
    std::unique_ptr<CyclesSvmObjectRuntime> objects;
};

struct VolumeMajorantScenePlan;
class VirtualTextureCache;
class DirectPtexStore;
struct VolumeMajorantRuntime {
    bool all_extinction_bounds{false};
    Buffer<VolumeMajorantNodeGpu> node_buffer;
    Buffer<VolumeMajorantRootGpu> root_buffer;
    Buffer<VolumeMajorantRootRangeGpu> range_buffer;
    std::uint32_t root_count{};
    std::uint32_t node_count{};
    std::uint32_t range_count{};
    std::uint32_t world_range{~0u};
};

struct SceneDeltaHostState;

struct LuisaSceneData {
    luisa::compute::Device device;
    RenderTuningConfig tuning{};
    // Resolved once at scene compile; every host/JIT branch reads this object.
    DeviceFeatureSet device_features{};
    // Shared lazy DirectStorage transport runtime (no streams created when Off).
    std::shared_ptr<DStorageRuntime> dstorage_runtime;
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
    bool has_cycles_compat{false};
    std::unique_ptr<CyclesSvmRuntime> cycles_svm;
    bool has_subsurface{};
    std::uint32_t subsurface_instance_count{};
    bool has_ambient_occlusion{};
    bool has_local_ambient_occlusion{};
    std::optional<Buffer<float>> ambient_occlusion_distance_buffer;
    std::map<contract::MaterialId, MaterialBinding>
        material_bindings;
    std::optional<MaterialBinding> world_surface;
    std::uint32_t cycles_background_object_index{
        ~std::uint32_t{0u}};
    std::uint32_t cycles_background_shader_id{
        ~std::uint32_t{0u}};
    std::uint32_t cycles_background_shader_flags{};
    std::int32_t cycles_background_light_group{-1};
    std::uint32_t world_visibility_mask{
        contract::all_ray_visibility};
    std::uint32_t world_max_bounces{1024u};
          Buffer<float> cycles_bsdf_table_buffer;
      Buffer<luisa::float4> cycles_color_nodes_table;
    std::shared_ptr<SpectrumTableCache> spectrum_cache;
    bool has_dispersive_materials{false};
    [[nodiscard]] bool needs_shadow_mis() const noexcept {
        return cycles_svm && cycles_svm->shadow_only_skip_buffer.has_value();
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
    LuisaTextureMipMode direct_texture_mip_mode{LuisaTextureMipMode::mip0};
    std::uint32_t ptex_max_anisotropy{8u};
    bool ptex_legacy_compact_derivatives{false};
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
    std::vector<contract::EnvironmentSunDesc> environment_suns;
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
    contract::ShaderColorSpace shader_color_space;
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
    std::shared_ptr<const struct FilmPassAccessorGpu> film_pass_accessor;
    CameraDesc camera;
    VolumeSceneMetadata volume_metadata;
    std::shared_ptr<const VolumeMajorantScenePlan> volume_majorant_plan;
};

class LuisaCompiledScene final : public contract::CompiledScene {

private:
    std::shared_ptr<LuisaSceneData> _data;
    std::shared_ptr<SceneDeltaHostState> _delta_state;

public:
    explicit LuisaCompiledScene(
        std::shared_ptr<LuisaSceneData> data,
        std::shared_ptr<SceneDeltaHostState> delta_state = {}) noexcept
        : _data{std::move(data)},
          _delta_state{std::move(delta_state)} {}

    [[nodiscard]] std::uint64_t source_revision()
        const noexcept override {
        return _data->revision;
    }

    [[nodiscard]] const std::shared_ptr<LuisaSceneData> &
    data() const noexcept {
        return _data;
    }

    [[nodiscard]] const std::shared_ptr<SceneDeltaHostState> &
    delta_state() const noexcept {
        return _delta_state;
    }

    [[nodiscard]] contract::SceneUpdateResult apply_delta(
        const contract::SceneSnapshot &snapshot,
        const contract::SceneDelta &delta,
        std::uint64_t change_mask) override;

    [[nodiscard]] std::uint64_t blas_build_count()
        const noexcept override {
        return _data ? _data->blas_build_count : 0u;
    }

    [[nodiscard]] std::uint64_t tlas_build_count()
        const noexcept override {
        return _data ? _data->tlas_build_count : 0u;
    }
};

enum class LightPassBuffer : std::uint32_t {
    diffuse_direct,
    diffuse_indirect,
    glossy_direct,
    glossy_indirect,
    transmission_direct,
    transmission_indirect,
    volume_direct,
    volume_indirect,
    emission,
    environment,
    glossy_color,
    transmission_color,
    count
};

[[nodiscard]] constexpr std::uint32_t light_pass_index(
    LightPassBuffer pass) noexcept {
    return static_cast<std::uint32_t>(pass);
}

inline constexpr auto light_pass_buffer_count =
    light_pass_index(LightPassBuffer::count);


struct BackgroundSamplingDistribution;

using FilmSampleVerifyShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::uint>,
    std::uint32_t,
    std::uint32_t>;

using FilmPassResolveShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<float>,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    float>;

using FilmPassResolveByteShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::ByteBuffer,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t,
    float>;

using FilmClearShader = luisa::compute::Shader1D<
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::uint>,
    luisa::compute::Buffer<luisa::float4>,
    luisa::compute::Buffer<luisa::float4>,
    std::uint32_t,
    std::uint32_t,
    std::uint32_t>;

// SPIR-V codegen gives kernel-argument ByteBuffers a direct-buffer bias
// alignment of 1, so byte-splitting stores/loads lose vectorization on Vulkan.
// Compile a typed Buffer<float> resolve pass on SPIR-V and keep the ByteBuffer
// pass on DXIL/CUDA, where it lowers to coalesced 16-byte stores. Only the
// active backend's shader is compiled; operator() yields a tiny dispatch
// proxy so callers keep the usual `resolve_pass(...).dispatch(n)` syntax.
struct FilmPassResolvePass {
    struct DispatchProxy {
        const FilmPassResolvePass *self;
        luisa::compute::BufferView<luisa::float4> combined;
        luisa::compute::BufferView<luisa::float4> normal;
        luisa::compute::BufferView<luisa::float4> albedo;
        luisa::compute::BufferView<luisa::float4> light_passes;
        luisa::compute::BufferView<luisa::float4> diagnostic_aovs;
        luisa::compute::BufferView<luisa::uint> sample_count;
        luisa::compute::BufferView<float> resolved_out;
        std::uint32_t first_pixel;
        std::uint32_t count;
        std::uint32_t pass_kind;
        std::uint32_t channels;
        float exposure;

        [[nodiscard]] luisa::unique_ptr<luisa::compute::ShaderDispatchCommand>
        dispatch(std::size_t size_x) const noexcept {
            const auto dispatch_x = static_cast<std::uint32_t>(size_x);
            if (self->typed_shader) {
                return self->typed_shader(
                    combined, normal, albedo, light_passes, diagnostic_aovs,
                    sample_count, resolved_out, first_pixel, count, pass_kind,
                    channels, exposure)
                    .dispatch(dispatch_x);
            }
            return self->byte_shader(
                combined, normal, albedo, light_passes, diagnostic_aovs,
                sample_count, luisa::compute::ByteBufferView{resolved_out},
                first_pixel, count, pass_kind, channels, exposure)
                .dispatch(dispatch_x);
        }
    };

    FilmPassResolveShader typed_shader;
    FilmPassResolveByteShader byte_shader;

    [[nodiscard]] explicit operator bool() const noexcept {
        return static_cast<bool>(typed_shader) ||
               static_cast<bool>(byte_shader);
    }

    [[nodiscard]] DispatchProxy operator()(
        luisa::compute::BufferView<luisa::float4> combined,
        luisa::compute::BufferView<luisa::float4> normal,
        luisa::compute::BufferView<luisa::float4> albedo,
        luisa::compute::BufferView<luisa::float4> light_passes,
        luisa::compute::BufferView<luisa::float4> diagnostic_aovs,
        luisa::compute::BufferView<luisa::uint> sample_count,
        luisa::compute::BufferView<float> resolved_out,
        std::uint32_t first_pixel,
        std::uint32_t count,
        std::uint32_t pass_kind,
        std::uint32_t channels,
        float exposure) const noexcept {
        return DispatchProxy{
            this, combined, normal, albedo, light_passes, diagnostic_aovs,
            sample_count, resolved_out, first_pixel, count, pass_kind,
            channels, exposure};
    }
};

struct FilmPassAccessorGpu {
    // All lanes must reach the RGB transpose barrier. The last block
    // uses count to suppress out-of-range reads and writes. Clamp to
    // D3D12's 65,535-group 1D dispatch limit; the kernel's grid-stride
    // loop resolves any remaining blocks while keeping every block full.
    static constexpr unsigned resolve_block_size = 256u;
    static constexpr std::size_t max_resolve_dispatch_threads =
        65535u * resolve_block_size;
    [[nodiscard]] static constexpr std::size_t resolve_dispatch_size(std::size_t count) noexcept {
        const auto rounded =
            (count + resolve_block_size - 1u) / resolve_block_size * resolve_block_size;
        return rounded < max_resolve_dispatch_threads ? rounded : max_resolve_dispatch_threads;
    }

    FilmSampleVerifyShader verify_sample_count;
    FilmPassResolvePass resolve_pass;
    FilmClearShader clear_film;
};

[[nodiscard]] std::shared_ptr<const FilmPassAccessorGpu>
get_or_compile_film_pass_accessor(
    luisa::compute::Device &device,
    std::shared_ptr<const FilmPassAccessorGpu> &slot,
    bool enable_shader_cache = true);

void attach_scene_film_pass_accessor(
    luisa::compute::Device &device,
    std::shared_ptr<const FilmPassAccessorGpu> &device_cache,
    std::shared_ptr<const FilmPassAccessorGpu> &scene_slot,
    bool enable_shader_cache = true);

struct SessionKernelSignature {
    CameraProjection camera_projection{CameraProjection::perspective};
    contract::CameraModelKind camera_model{contract::CameraModelKind::standard};
    bool camera_dispersion{};
    bool piecewise_filter{};
    bool project_secondary_footprint{};
    bool medium_emission_requires_bounce{};
    bool camera_depth_of_field{false};
    std::uint32_t camera_aperture_blades{};
    float camera_aperture_rotation{};
    bool camera_may_be_inside_volume{false};
    bool next_event_estimation{false};
    bool use_light_tree{false};
    contract::DirectLightSampling direct_light_sampling{
        contract::DirectLightSampling::multiple_importance_sampling};
    bool nee_ris_enabled{false};
    bool nee_ris_adaptive{false};
    bool reflective_caustics{true};
    bool refractive_caustics{true};
    bool has_filter_glossy{false};
    std::uint32_t surface_reflection_limit{};
    bool ambient_occlusion_bounce_approximation{false};
    bool transparent_background{false};
    std::uint32_t transparent_max_bounces{8u};
    std::uint32_t wavefront_frame_capacity{1u};
    contract::SpectrumConfig spectrum{};
    bool xyz3_force_collapse{false};
    contract::SamplerConfig sampler{};
    contract::IntegratorConfig integrator_config{};
    contract::CausticsMethod caustics_method{contract::CausticsMethod::mnee};
    bool sms_unbiased{true};
    std::uint32_t sms_max_trials{8u};
    contract::SppmConfig sppm{};
    std::uint32_t sppm_pixels{};
    bool sppm_pass{};
    bool sppm_volume_pass{};
    bool diagnostic_aovs_enabled{false};
    bool camera_depth_pass{};
    bool camera_position_pass{};
    bool texture_lod_telemetry_enabled{false};
    bool valid{false};

    [[nodiscard]] bool operator==(
        const SessionKernelSignature &) const noexcept = default;
};

class LuisaRenderSession final : public contract::RenderSession {
    friend struct TileGuidingTestAccess;

private:
    std::shared_ptr<LuisaSceneData> _scene;
    LuisaPathTracerOptions _options;
    RenderSettings _settings;
    CameraDesc _camera;
    PixelWindow _window;
    Stream _stream;
    Buffer<luisa::float4> _combined;
    // The first optional plane spans all contributions to the current
    // camera sample, including deferred shadow work and replayed texture hits.
    // An optional second plane carries either the raw sum and retained
    // luminance (hue), or the excess sum and scaled sensor moment (consistent).
    // Consistent mode keeps the bounded sum in _combined and resolves to
    // the first scratch plane after the last complete sample of each call.
    Buffer<luisa::float4> _sample_combined;
    using FilmMode = contract::FilmSampleLimit::Mode;
    FilmMode _sample_response_mode{FilmMode::sensor};
    std::optional<luisa::compute::Shader1D<
        Buffer<luisa::float4>, Buffer<luisa::float4>, luisa::uint, luisa::uint,
        luisa::uint, float, luisa::float3, luisa::float3, luisa::float3>> _sample_response;
    Buffer<luisa::float4> _normal;
    Buffer<luisa::float4> _albedo;
    Buffer<luisa::float4> _light_passes;
    Buffer<luisa::uint> _sample_count;
    Buffer<luisa::float4> _volume_guiding_raw;
    Buffer<luisa::uint> _volume_guiding_denoised;
    Buffer<luisa::uint> _volume_guiding_intermediate;
    Buffer<luisa::float4> _path_trace;
    Buffer<luisa::float4> _diagnostic_aovs;
    Buffer<luisa::float4> _lod_telemetry_pixels;
    Buffer<luisa::uint> _lod_telemetry_stats;
    Buffer<luisa::uint> _nee_ris_tile_m;
    Buffer<luisa::uint> _nee_ris_tile_stats;
    std::optional<luisa::compute::Shader1D<luisa::compute::Buffer<luisa::float4>,
                                           luisa::uint>>
        _clear_lod_pixels_shader;
    std::optional<luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>,
                                           luisa::uint>>
        _clear_lod_stats_shader;
    std::shared_ptr<const SpectrumInstance> _spectrum;
    std::shared_ptr<SamplerInstance> _sampler;
    std::shared_ptr<IntegratorInstance> _integrator;
    Buffer<float> _pixel_filter_table;
    Buffer<luisa::uint> _sample_mismatch_flag;
    Buffer<luisa::uint> _off_camera_partition_witness;
    Buffer<float> _resolved_pass_staging;
    std::vector<float> _resolved_pass_host;
    // Second host pass buffer for OPT-19 cross-pass ping-pong: lets the CPU
    // emit pass p while the device resolves and downloads pass p+1.
    std::vector<float> _resolved_pass_host_secondary;
    std::size_t _allocated_pixel_count{};
    std::size_t _allocated_path_trace_slots{};
    std::size_t _allocated_diagnostic_aov_slots{};
    std::size_t _allocated_lod_pixel_slots{};
    std::size_t _allocated_nee_ris_slots{};
    std::uint64_t _built_lod_pixel_buffer_handle{
        luisa::compute::invalid_resource_handle};
    std::uint64_t _built_lod_stat_buffer_handle{
        luisa::compute::invalid_resource_handle};
    std::uint64_t _built_nee_ris_tile_m_handle{
        luisa::compute::invalid_resource_handle};
    std::uint64_t _built_nee_ris_tile_stats_handle{
        luisa::compute::invalid_resource_handle};
    contract::PixelFilter _allocated_filter{contract::PixelFilter::box};
    float _allocated_filter_width{-1.0f};
    float _allocated_filter_sigma{-1.0f};
    std::shared_ptr<const contract::CompoundLens> _allocated_lens;
    std::shared_ptr<const BackgroundSamplingDistribution> _background_sampling;
    std::shared_ptr<const VolumeMajorantRuntime> _volume_majorants;
    std::uint32_t _total_aa_samples{};
    std::uint32_t _rendered_samples{};
    bool _nee_ris_initialized_for_film{false};
    bool _nee_ris_table_frozen{false};
    std::uint32_t _nee_ris_probe_spp{0u};
    std::uint32_t _configured_nee_ris_max_candidates{1u};
    RenderKernelParameters _kernel_parameters{};
    SessionKernelSignature _kernel_signature{};
    std::shared_ptr<class SppmPass> _sppm;
    std::shared_ptr<CustomIntegratorRunner> _custom_integrator_runner;
    PathKernelExecutor _render_executor;
    std::unique_ptr<VolumeGuidingFilter>
        _volume_guiding_filter;
    bool _path_trace_delivered{false};
    std::optional<contract::RenderSampleTimings> _last_render_timings;
    std::atomic_bool _cancelled{false};
    std::uint64_t _executor_build_count{0u};
    std::uint64_t _built_structural_generation{0u};
    std::uint64_t _synced_scene_revision{0u};

public:
    [[nodiscard]] std::uint64_t executor_build_count()
        const noexcept override {
        return _executor_build_count;
    }

private:
    void refresh_environment_and_volume_runtime();
    [[nodiscard]] std::size_t pixel_count() const noexcept;
    void prepare_film_pass_accessor();
    void prepare_camera_sample_table(const RenderSettings &settings);
    void prepare_film_buffers(std::size_t count, const RenderSettings &settings,
                              bool clear_now = true);
    void clear_film_buffers(std::size_t count);
    [[nodiscard]] SessionKernelSignature update_kernel_parameters(
        const RenderSettings &settings);
    void initialize_executor(const SessionKernelSignature &signature,
                             std::size_t count, bool clear_film_on_build,
                             bool skip_vt_preflight = false);
    void initialize(const RenderSettings &settings,
                    const CameraDesc *camera_override = nullptr);
    [[nodiscard]] bool write_passes(contract::OutputSink &output);
    void deliver_path_trace();
    void deliver_surface_closure_count_histogram();
    void deliver_texture_lod_telemetry();

  public:
    LuisaRenderSession(
        std::shared_ptr<LuisaSceneData> scene,
        LuisaPathTracerOptions options,
        const RenderSettings &settings);

    void reset(const RenderSettings &settings) override;
    bool update_camera(
        const CameraDesc &camera,
        const RenderSettings &settings) override;
    bool render_samples(
        const SampleRange &samples,
        contract::OutputSink &output) override;
    void cancel() noexcept override;
    [[nodiscard]] std::optional<contract::RenderSampleTimings>
    last_render_timings() const noexcept override;
};

[[nodiscard]] MaterialBindingGpu to_luisa(
    MaterialBinding binding) noexcept;
[[nodiscard]] Var<ShaderEvaluationStateCall>
pack_shader_evaluation_state(
    const cycles_path_state::ShaderEvaluationState &state) noexcept;
[[nodiscard]] luisa::float3 to_luisa(Vec3f value) noexcept;
[[nodiscard]] luisa::float2 to_luisa(Vec2f value) noexcept;
[[nodiscard]] luisa::float4x4 to_luisa(Mat4f value) noexcept;
[[nodiscard]] Vec3f matrix_axis(
    const Mat4f &matrix,
    std::size_t column) noexcept;
[[nodiscard]] Vec3f matrix_translation(
    const Mat4f &matrix) noexcept;
[[nodiscard]] float scalar_parameter_value(
    const contract::SocketValue &value) noexcept;
[[nodiscard]] luisa::float3 vector_parameter_value(
    const contract::SocketValue &value) noexcept;
[[nodiscard]] luisa::float3 unsigned_parameter_value(
    const contract::SocketValue &value) noexcept;
[[nodiscard]] PixelWindow effective_window(
    const RenderSettings &settings) noexcept;
[[nodiscard]] std::uint32_t pass_channels(
    const PassRequest &pass) noexcept;
[[nodiscard]] luisa::float3 safe_divide_even_color(
    const luisa::float4 &numerator,
    const luisa::float4 &denominator) noexcept;
[[nodiscard]] bool supported_pass(PassKind pass) noexcept;
void diagnose(
    std::vector<RenderDiagnostic> &diagnostics,
    std::string message);

}// namespace psycles::luisa_backend::detail
