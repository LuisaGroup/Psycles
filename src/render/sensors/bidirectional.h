#pragma once

#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <luisa/dsl/struct.h>
#include <luisa/dsl/sugar.h>

namespace psycles::luisa_backend::detail {
struct RenderKernelParameters;
}

namespace psycles::luisa_backend::detail::bidir {

// The projective bidirectional sensor consumes preselected sample dimensions.
// Preserve the layout of all three DSL records across the extraction.
struct BidirCameraParams {
  luisa::float3 cam_pos{};
  float image_area{1.0f};
  luisa::float3 cam_right{1.0f, 0.0f, 0.0f};
  float near_clip{0.0f};
  luisa::float3 cam_up{0.0f, 1.0f, 0.0f};
  float far_clip{1.0e30f};
  luisa::float3 cam_forward{0.0f, 0.0f, -1.0f};
  luisa::uint is_ortho{0u};
  luisa::float4x4 cam_to_world{};
  luisa::float4x4 world_to_cam{};
  luisa::float4x4 raster_to_cam{};
  luisa::float4x4 cam_to_raster{};
  luisa::uint full_width{1u};
  luisa::uint full_height{1u};
  luisa::uint window_x{0u};
  luisa::uint window_y{0u};
  luisa::uint window_w{1u};
  luisa::uint window_h{1u};
  luisa::uint pad0{0u};
  luisa::uint pad1{0u};
};

struct BidirCameraRay {
  luisa::float3 origin{};
  luisa::float3 dir{};
  float pdf_we_dir{};
  bool valid{};
};

struct BidirCameraWiSample {
  luisa::float3 wi_from_cam{};
  float dist{};
  luisa::float3 cam_pos{};
  float we_splat{};
  luisa::float2 pixel{};
  luisa::uint px{};
  luisa::uint py{};
  bool valid{};
};

} // namespace psycles::luisa_backend::detail::bidir

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirCameraParams,
             cam_pos, image_area, cam_right, near_clip, cam_up, far_clip,
             cam_forward, is_ortho, cam_to_world, world_to_cam,
             raster_to_cam, cam_to_raster, full_width, full_height,
             window_x, window_y, window_w, window_h, pad0, pad1){};

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirCameraRay,
             origin, dir, pdf_we_dir, valid){};

LUISA_STRUCT(psycles::luisa_backend::detail::bidir::BidirCameraWiSample,
             wi_from_cam, dist, cam_pos, we_splat, pixel, px, py, valid){};

namespace psycles::luisa_backend::detail::bidir {

using namespace luisa::compute;

// The kernel parameters are authoritative for the full-raster origin.
// Extent is the current launch, including partial tiles at image borders.
[[nodiscard]] BidirCameraParams build_bidir_camera_params(
    const RenderKernelParameters &params,
    contract::CameraProjection projection,
    contract::ImageExtent extent) noexcept;

[[nodiscard]] Var<BidirCameraRay> bidir_camera_generate_ray(
    const Var<BidirCameraParams> &cam,
    UInt px, UInt py, Float2 sub_u) noexcept;

[[nodiscard]] Float bidir_camera_pdf_we_dir(
    const Var<BidirCameraParams> &cam,
    Float3 dir_world) noexcept;

[[nodiscard]] Var<BidirCameraWiSample> bidir_camera_sample_wi(
    const Var<BidirCameraParams> &cam,
    Float3 ref_p) noexcept;

} // namespace psycles::luisa_backend::detail::bidir
