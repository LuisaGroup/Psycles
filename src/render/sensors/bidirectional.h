#pragma once

#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>
#include <luisa/dsl/struct.h>
#include <luisa/dsl/sugar.h>

namespace psycles::render::detail {
struct RenderKernelParameters;
}

namespace psycles::render::detail::bidir {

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
  luisa::float3 camera_dx{};
  float differential_scale{1.0f};
  luisa::float3 camera_dy{};
  float pad0{0.0f};
  luisa::uint full_width{1u};
  luisa::uint full_height{1u};
  luisa::uint window_x{0u};
  luisa::uint window_y{0u};
  luisa::uint window_w{1u};
  luisa::uint window_h{1u};
  float aperture_radius{0.0f};
  float focal_distance{0.0f};
  float inv_aperture_ratio{1.0f};
  float lens_area{0.0f};
  luisa::uint aperture_blades{0u};
  float aperture_rotation{0.0f};
  luisa::uint has_dof{0u};
  luisa::uint pad1{0u};
};

struct BidirCameraRay {
  luisa::float3 origin{};
  float dP{0.0f};
  luisa::float3 dir{};
  float dD{0.0f};
  luisa::float3 lens_pos{};
  float pdf_we_dir{};
  bool valid{};
};

struct BidirCameraWiSample {
  luisa::float3 wi_from_cam{};
  float dist{};
  luisa::float3 cam_pos{};
  float we_splat{};
  luisa::float2 pixel{};
  float pdf_wi{};
  luisa::uint px{};
  luisa::uint py{};
  bool valid{};
};

} // namespace psycles::render::detail::bidir

LUISA_STRUCT(psycles::render::detail::bidir::BidirCameraParams,
             cam_pos, image_area, cam_right, near_clip, cam_up, far_clip,
             cam_forward, is_ortho, cam_to_world, world_to_cam,
             raster_to_cam, cam_to_raster, camera_dx, differential_scale,
             camera_dy, pad0, full_width, full_height,
             window_x, window_y, window_w, window_h,
             aperture_radius, focal_distance, inv_aperture_ratio, lens_area,
             aperture_blades, aperture_rotation, has_dof, pad1){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirCameraRay,
             origin, dP, dir, dD, lens_pos, pdf_we_dir, valid){};

LUISA_STRUCT(psycles::render::detail::bidir::BidirCameraWiSample,
             wi_from_cam, dist, cam_pos, we_splat, pixel, pdf_wi, px, py, valid){};

namespace psycles::render::detail::bidir {

using namespace luisa::compute;

// The kernel parameters are authoritative for the full-raster origin.
// Extent is the current launch, including partial tiles at image borders.
[[nodiscard]] BidirCameraParams build_bidir_camera_params(
    const RenderKernelParameters &params,
    scene::CameraProjection projection,
    scene::ImageExtent extent) noexcept;

[[nodiscard]] Var<BidirCameraRay> bidir_camera_generate_ray(
    const Var<BidirCameraParams> &cam,
    UInt px, UInt py, Float2 sub_u,
    Float2 lens_u = make_float2(0.0f)) noexcept;

[[nodiscard]] Var<BidirCameraRay> bidir_camera_ray_from_pupil(
    const Var<BidirCameraParams> &cam,
    UInt px, UInt py, Float2 sub_u,
    Float3 pupil_pos_world) noexcept;

[[nodiscard]] Float bidir_camera_pdf_we_dir(
    const Var<BidirCameraParams> &cam,
    Float3 lens_pos_world,
    Float3 dir_world) noexcept;

[[nodiscard]] Float bidir_camera_pdf_we_dir(
    const Var<BidirCameraParams> &cam,
    Float3 dir_world) noexcept;

[[nodiscard]] Float bidir_camera_we(
    const Var<BidirCameraParams> &cam,
    Float3 lens_pos_world,
    Float3 dir_world) noexcept;

[[nodiscard]] Var<BidirCameraWiSample> bidir_camera_eval_wi_at_pupil(
    const Var<BidirCameraParams> &cam,
    Float3 ref_p,
    Float3 pupil_pos_world) noexcept;

[[nodiscard]] Var<BidirCameraWiSample> bidir_camera_sample_wi(
    const Var<BidirCameraParams> &cam,
    Float3 ref_p,
    Float2 lens_u = make_float2(0.0f)) noexcept;

} // namespace psycles::render::detail::bidir
