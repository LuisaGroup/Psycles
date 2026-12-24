#pragma once

#include <psycles/compiler/cycles_svm_compiler.h>
#include <psycles/compiler/cycles_svm_geometry_scene.h>
#include <psycles/compiler/cycles_svm_object_scene.h>
#include <psycles/contract/scene.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include <luisa/core/basic_types.h>
#include <luisa/dsl/struct.h>
#include <luisa/runtime/rhi/sampler.h>

namespace psycles::luisa_backend::detail {

struct alignas(16) CyclesSvmVolumeGridGpu {
  luisa::float4 bounds_min_pad{};
  luisa::float4 bounds_inv_extent_pad{};
  luisa::uint data_offset{};
  luisa::uint dim_x{};
  luisa::uint dim_y{};
  luisa::uint dim_z{};
};

// One transactional host image of the Cycles geometry-owned DeviceScene
// tables. `attribute_geometry_indices` is the proof-carrying correspondence
// between scene identities and GeometryAttributeTableImage::geometries;
// object finalization must use this map rather than assume Psycles resource
// order is Cycles geometry order.
struct CyclesSvmGeometrySceneImage {
  bool valid{};
  std::string diagnostic;
  compiler::cycles_svm::GeometryAttributeTableImage attributes;
  std::map<contract::GeometryId, std::uint32_t> attribute_geometry_indices;
  // Zero (absent) keeps the Cycles convention. Code 1 means authoritative
  // unit normals, code 2 + i adds per-vertex lengths at normal-buffer word i.
  std::map<contract::GeometryId, std::uint32_t> normal_vector_codes;
  std::map<contract::LightId, std::uint32_t>
      light_attribute_geometry_indices;
  std::optional<std::uint32_t> background_attribute_geometry_index;
  // The builder produces linear tables in the same sparse primitive domain.
  // Only after object finalization may device upload pack these into index
  // pairs and a directory. Each decoded live shader retains its complete
  // Cycles decoration, including SHADER_CAST_SHADOW/SMOOTH_NORMAL.
  bool triangle_pairs{};
    // Physical layout of each value table after object and attribute offsets
    // have been finalized. Descriptor offsets always stay in logical units.
    bool packed_float{};
    bool packed_float2{};
    bool packed_float3{};
  std::vector<compiler::cycles_svm::packed_uint3> triangle_vertex_indices;
  std::vector<std::uint32_t> triangle_shaders;
  std::vector<compiler::cycles_svm::KernelCurve> curves;
  std::vector<CyclesSvmVolumeGridGpu> volume_grids;
  std::vector<float> volume_voxel_data;
  std::unordered_set<std::uint64_t> volume_attribute_geometries;
};

// Dense, hole-preserving projection of Cycles' scene->objects and
// DeviceScene::object_flag arrays. Unsupported source objects remain zero
// records at their exact source indices; represented objects are finalized
// only against the post-displacement geometry image above.
struct CyclesSvmObjectSceneImage {
  bool valid{};
  std::string diagnostic;
  std::vector<compiler::cycles_svm::KernelObject> objects;
  std::vector<std::uint32_t> object_flags;

  // Host/JIT query over the finalized native table. False proves that the
  // native frequency > 1 branch is inactive for every possible object.
  // Failed/incomplete transactions and unknown values retain the branch.
  [[nodiscard]] bool has_shadow_terminator_shading_offset() const noexcept;
};

[[nodiscard]] constexpr std::int32_t cycles_svm_curve_primitive_type(
    contract::CurveShape shape) noexcept {
  using enum contract::CurveShape;
  using namespace compiler::cycles_svm;
  switch (shape) {
  case ribbon:
    return PRIMITIVE_CURVE_RIBBON;
  case thick:
    return PRIMITIVE_CURVE_THICK;
  case thick_linear:
    return PRIMITIVE_CURVE_THICK_LINEAR;
  }
  return PRIMITIVE_NONE;
}

// Device projection of one Cycles ImageManager handle. The source texture
// identity and its immutable sampler are deliberately separate: equal source
// images may occupy several SVM handles without duplicating image storage.
// Each handle addresses its own texture/sampler descriptor while source image
// storage can be shared. The packed metadata retains bicubic and load-failure
// selection; the filter and extension live in the backend descriptor.
struct CyclesSvmImageBindingGpu {
  luisa::uint texture_slot{};
  luisa::uint sampler{};
};

// Isomorphic projection of Cycles 5.2.1 KernelParticle. The raw exporter
// system ID is intentionally absent: it has completed its sole job once the
// host prefix algebra resolves object particle indices.
struct alignas(16) CyclesSvmParticleGpu {
  luisa::uint index{};
  float age{};
  float lifetime{};
  float size{};
  luisa::float4 rotation{};
  luisa::float4 location{};
  luisa::float4 velocity{};
  luisa::float4 angular_velocity{};
};

[[nodiscard]] constexpr CyclesSvmParticleGpu make_cycles_svm_particle(
    const contract::CyclesParticleSource &source) noexcept {
  return {
      .index = source.source_index,
      .age = source.age,
      .lifetime = source.lifetime,
      .size = source.size,
      .rotation = {source.rotation.x, source.rotation.y, source.rotation.z,
                   source.rotation.w},
      .location = {source.location.x, source.location.y, source.location.z,
                   0.0f},
      .velocity = {source.velocity.x, source.velocity.y, source.velocity.z,
                   0.0f},
      .angular_velocity = {source.angular_velocity.x,
                           source.angular_velocity.y,
                           source.angular_velocity.z, 0.0f}};
}

inline constexpr std::uint32_t cycles_svm_image_interpolation_mask = 0x3u;
inline constexpr std::uint32_t cycles_svm_image_extension_shift = 2u;
inline constexpr std::uint32_t cycles_svm_image_extension_mask =
    0x3u << cycles_svm_image_extension_shift;
// Projection of full-image KernelImageTexture::image_info_id == KERNEL_IMAGE_NONE.
// The low four bits remain the immutable sampler; no SVM word is rewritten.
inline constexpr std::uint32_t cycles_svm_image_load_failed_flag = 1u << 4u;
inline constexpr std::uint32_t cycles_svm_image_channel_mode_shift = 5u;
inline constexpr std::uint32_t cycles_svm_image_channel_mode_mask =
    0x3u << cycles_svm_image_channel_mode_shift;
inline constexpr std::uint32_t cycles_svm_image_channel_mode_rgba = 0u;
inline constexpr std::uint32_t cycles_svm_image_channel_mode_gray_opaque = 1u;
inline constexpr std::uint32_t cycles_svm_image_channel_mode_gray_alpha = 2u;
inline constexpr std::uint32_t cycles_svm_image_ptex_flag = 1u << 7u;

[[nodiscard]] constexpr std::uint32_t cycles_svm_image_sampling_family(
    compiler::cycles_svm::ImageInterpolation interpolation) noexcept {
  using enum compiler::cycles_svm::ImageInterpolation;
  switch (interpolation) {
  case closest:
    return 0u;
  case linear:
    return 1u;
  case cubic:
  case smart:
    return 2u;
  }
  return 2u;
}

[[nodiscard]] constexpr std::uint32_t cycles_svm_image_sampling_extension(
    compiler::cycles_svm::ImageExtension extension) noexcept {
  using enum compiler::cycles_svm::ImageExtension;
  switch (extension) {
  case repeat:
    return 0u;
  case clip:
    return 1u;
  case extend:
    return 2u;
  case mirror:
    return 3u;
  }
  return 0u;
}

[[nodiscard]] constexpr std::uint32_t cycles_svm_image_sampler(
    compiler::cycles_svm::ImageInterpolation interpolation,
    compiler::cycles_svm::ImageExtension extension) noexcept {
  return cycles_svm_image_sampling_family(interpolation) |
         (cycles_svm_image_sampling_extension(extension)
          << cycles_svm_image_extension_shift);
}

// Cycles device/{hip,cuda}/device_impl.cpp binds point filtering for CLOSEST
// and bilinear filtering for LINEAR/CUBIC/SMART. The latter two reconstruct
// a cubic B-spline from four ordinary bilinear texture-object samples.
[[nodiscard]] constexpr luisa::compute::Sampler cycles_svm_texture_sampler(
    compiler::cycles_svm::ImageInterpolation interpolation,
    compiler::cycles_svm::ImageExtension extension) noexcept {
  using luisa::compute::Sampler;
  using compiler::cycles_svm::ImageExtension;
  const auto filter = interpolation == compiler::cycles_svm::ImageInterpolation::closest
                          ? Sampler::Filter::POINT
                          : Sampler::Filter::LINEAR_POINT;
  switch (extension) {
  case ImageExtension::repeat: return {filter, Sampler::Address::REPEAT};
  case ImageExtension::extend: return {filter, Sampler::Address::EDGE};
  case ImageExtension::clip: return {filter, Sampler::Address::ZERO};
  case ImageExtension::mirror: return {filter, Sampler::Address::MIRROR};
  }
  return {filter, Sampler::Address::REPEAT};
}

[[nodiscard]] constexpr CyclesSvmImageBindingGpu make_cycles_svm_image_binding(
    std::uint32_t texture_slot,
    compiler::cycles_svm::ImageInterpolation interpolation,
    compiler::cycles_svm::ImageExtension extension,
    bool load_failed = false) noexcept {
  return {.texture_slot = texture_slot,
          .sampler = cycles_svm_image_sampler(interpolation, extension) |
                     (load_failed ? cycles_svm_image_load_failed_flag : 0u)};
}

[[nodiscard]] constexpr bool
cycles_svm_image_binding_contract_holds() noexcept {
  using compiler::cycles_svm::ImageExtension;
  using compiler::cycles_svm::ImageInterpolation;
  return sizeof(CyclesSvmImageBindingGpu) == 2u * sizeof(std::uint32_t) &&
         cycles_svm_image_sampling_family(ImageInterpolation::linear) == 1u &&
         cycles_svm_image_sampling_family(ImageInterpolation::closest) == 0u &&
         cycles_svm_image_sampling_family(ImageInterpolation::cubic) == 2u &&
         cycles_svm_image_sampling_family(ImageInterpolation::smart) == 2u &&
         cycles_svm_image_sampling_extension(ImageExtension::repeat) == 0u &&
         cycles_svm_image_sampling_extension(ImageExtension::clip) == 1u &&
         cycles_svm_image_sampling_extension(ImageExtension::extend) == 2u &&
         cycles_svm_image_sampling_extension(ImageExtension::mirror) == 3u;
}

static_assert(cycles_svm_image_binding_contract_holds());
static_assert(alignof(CyclesSvmParticleGpu) == 16u);
static_assert(sizeof(CyclesSvmParticleGpu) == 80u);
static_assert(offsetof(CyclesSvmParticleGpu, index) == 0u);
static_assert(offsetof(CyclesSvmParticleGpu, age) == 4u);
static_assert(offsetof(CyclesSvmParticleGpu, lifetime) == 8u);
static_assert(offsetof(CyclesSvmParticleGpu, size) == 12u);
static_assert(offsetof(CyclesSvmParticleGpu, rotation) == 16u);
static_assert(offsetof(CyclesSvmParticleGpu, location) == 32u);
static_assert(offsetof(CyclesSvmParticleGpu, velocity) == 48u);
static_assert(offsetof(CyclesSvmParticleGpu, angular_velocity) == 64u);
static_assert(alignof(CyclesSvmVolumeGridGpu) == 16u);
static_assert(sizeof(CyclesSvmVolumeGridGpu) == 48u);

} // namespace psycles::luisa_backend::detail

LUISA_STRUCT(psycles::luisa_backend::detail::CyclesSvmImageBindingGpu,
             texture_slot, sampler){};
LUISA_STRUCT(psycles::luisa_backend::detail::CyclesSvmParticleGpu,
             index, age, lifetime, size, rotation, location, velocity,
             angular_velocity){};
LUISA_STRUCT(psycles::luisa_backend::detail::CyclesSvmVolumeGridGpu,
             bounds_min_pad, bounds_inv_extent_pad, data_offset,
             dim_x, dim_y, dim_z){};
