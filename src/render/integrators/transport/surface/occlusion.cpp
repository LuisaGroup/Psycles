#include "occlusion.h"

#include <psycles/core/device/lookup3.h>
#include <psycles/render/integrators/transport/dimensions.h>

#include <utility>

namespace psycles::render::detail {
namespace {

using namespace luisa::compute;

class SurfaceOcclusion final : public shaders::AmbientOcclusionServices {
    SurfaceOcclusionInput _input;

public:
    explicit SurfaceOcclusion(SurfaceOcclusionInput input) noexcept
        : _input{std::move(input)} {}

    [[nodiscard]] Float global_ao_distance(
        const shaders::ShaderData &shader_data) const noexcept override;
    [[nodiscard]] Bool ambient_occluded(
        const shaders::ShaderData &shader_data,
        const Var<luisa::compute::Ray> &ray,
        Expr<bool> only_local) const noexcept override;
    [[nodiscard]] Float bevel_min_ray_pdf() const noexcept override;
    [[nodiscard]] UInt bevel_lcg_state_init() const noexcept override;
    [[nodiscard]] Float2 bevel_sample_disk(
        Expr<std::uint32_t> sample,
        Expr<std::uint32_t> num_samples) const noexcept override;
    [[nodiscard]] shaders::BevelLocalHitReservoir trace_bevel_local(
        const shaders::ShaderData &shader_data,
        const Var<luisa::compute::Ray> &ray,
        UInt &lcg_state) const noexcept override;
};

Float SurfaceOcclusion::global_ao_distance(
    const shaders::ShaderData &shader_data) const noexcept {
  Float distance = _input.parameters.ambient_occlusion_distance;
  if (_input.scene->ambient_occlusion_distance_buffer) {
    const Expr<Buffer<float>> distance_buffer{
        *_input.scene->ambient_occlusion_distance_buffer};
    distance = distance_buffer->read(0u);
  }
  if (_input.scene->ambient_occlusion_object_distance_buffer) {
    const Expr<Buffer<float>> object_distance_buffer{
        _input.scene->ambient_occlusion_object_distance_buffer};
    const auto has_object_distance =
        (_input.parameters.ambient_occlusion_object_distance_count != 0u) &
        (shader_data.object != shaders::object_none) &
        (shader_data.object <
         _input.parameters.ambient_occlusion_object_distance_count);
    $if(has_object_distance) {
      const auto object_distance =
          object_distance_buffer->read(shader_data.object);
      distance = select(distance, object_distance, object_distance != 0.0f);
    };
  }
  return distance;
}

Bool SurfaceOcclusion::ambient_occluded(
    const shaders::ShaderData &, const Var<luisa::compute::Ray> &ray,
    Expr<bool> only_local) const noexcept {
  return _input.traversal->ambient_occluded(
      _input.scene, ray, _input.source, only_local,
      _input.ooc_miss_geometry);
}

Float SurfaceOcclusion::bevel_min_ray_pdf() const noexcept {
  return _input.minimum_bsdf_pdf;
}

UInt SurfaceOcclusion::bevel_lcg_state_init() const noexcept {
  return core::device::lookup3::hash(
      _input.rng_hash ^ 0x64c6a40eu,
      _input.rng_offset, _input.sample_index);
}

Float2 SurfaceOcclusion::bevel_sample_disk(
    Expr<std::uint32_t> sample,
    Expr<std::uint32_t> num_samples) const noexcept {
  if (_input.sampler == nullptr) {
    return make_float2(0.0f);
  }
  return _input.sampler->sample_branched_2d(
      _input.sample_index, _input.rng_hash,
      _input.rng_offset, sample, num_samples,
      integrators::transport::surface_bevel_dimension);
}

shaders::BevelLocalHitReservoir SurfaceOcclusion::trace_bevel_local(
    const shaders::ShaderData &shader_data, const Var<luisa::compute::Ray> &ray,
    UInt &lcg_state) const noexcept {
  return _input.traversal->trace_bevel_local(
      _input.scene, ray, shader_data.object, lcg_state);
}

} // namespace

std::shared_ptr<const shaders::AmbientOcclusionServices>
make_surface_occlusion(SurfaceOcclusionInput input) noexcept {
  if (!input.traversal) { return {}; }
  return std::make_shared<SurfaceOcclusion>(std::move(input));
}

} // namespace psycles::render::detail
