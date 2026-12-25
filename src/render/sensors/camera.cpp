#include "camera.h"

#include <psycles/render/sensors/film/raster.h>
#include <psycles/render/sensors/pixel_filter.h>

#include <stdexcept>
#include <utility>

namespace psycles::render::detail {

CameraProgram bind_camera(const scene::CameraDesc &camera, bool piecewise,
                          std::uint32_t full_width, std::uint32_t full_height) {
    auto sensor = SensorRegistry::instance().find(camera.sensor_plugin);
    if (!sensor) {
        throw std::invalid_argument{"Unknown sensor plugin '" + camera.sensor_plugin + "'."};
    }
    auto lens = LensRegistry::instance().resolve(camera);
    auto optics = lens->bind(camera, full_width, full_height);
    return {.sensor = std::move(sensor),
            .lens = std::move(lens),
            .optics = std::move(optics),
            .projection = camera.projection,
            .piecewise_filter = piecewise,
            .depth_of_field = camera.projection != CameraProjection::panorama &&
                              camera.aperture_radius > 0.0f && camera.focal_distance > 0.0f,
            .aperture_blades = camera.aperture_blades < 3u ? 0u : camera.aperture_blades,
            .aperture_rotation = camera.aperture_rotation};
}

CameraDimensionSample sample_camera_dimensions(
    const CameraProgram &camera, const SamplerInstance *sampler,
    const Var<RenderKernelParameters> &p,
    const UInt &full_x, const UInt &full_y, const UInt &sample_index) noexcept {
    auto sample = camera.sensor->sample({full_x, full_y, p.full_height, p.seed, sample_index}, sampler);
    sample.geometry_probe = sampler == nullptr;
    return sample;
}

CameraRaySample construct_camera_ray(
    const CameraProgram &camera, const BufferFloat &filter_table,
    const Var<RenderKernelParameters> &p, const UInt &full_x, const UInt &full_y,
    const CameraDimensionSample &sample, const UInt &sample_index,
    const SampledSpectrum *wavelengths_nm) noexcept {
    const auto jitter = camera.sensor->filter(filter_table, sample.filter_sample, camera.piecewise_filter);
    // Row and subpixel orientation must agree. Keep the full-frame address
    // for a crop and select the convention on the host before JIT recording.
    const Float y = camera.optics.top_left_raster
                        ? cast<float>(full_y) + sensors::film::output_filter_y(jitter.y)
                        : cast<float>(sample.cycles_y) + jitter.y;
    const Float2 raster = make_float2(cast<float>(full_x) + jitter.x, y);
    const LensParameters parameters{
        p.full_width, p.full_height, p.camera_transform, p.camera_raster_to_camera,
        p.camera_dx, p.camera_dy, p.camera_near, p.camera_far, p.camera_shift_x, p.camera_shift_y,
        p.camera_focal_distance, p.camera_aperture_radius, p.camera_inv_aperture_ratio,
        p.camera_differential_scale, p.camera_distortion, p.camera_film};
    return camera.lens->project({
        {filter_table, sensors::pixel_filter_table_size}, parameters,
        raster, sample.lens_time_sample,
        camera.projection, camera.depth_of_field, camera.aperture_blades, camera.aperture_rotation,
        sample.rng_hash, sample_index, wavelengths_nm, camera.optics.binding.get(), sample.geometry_probe});
}

void apply_camera_transmission(SampledSpectrum &throughput,
                               const CameraTransmission &transmission) noexcept {
    if (const auto *scalar = std::get_if<Float>(&transmission)) {
        throughput *= *scalar;
    } else if (const auto *lanes = std::get_if<SampledSpectrum>(&transmission)) {
        throughput *= *lanes;
    }
}

} // namespace psycles::render::detail
