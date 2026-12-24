#include "camera.h"
#include <psycles/render/samplers/sample_dimensions.h>

#include <psycles/render/film/raster.h>
#include <psycles/render/sensors/filter_sampling.h>

namespace psycles::luisa_backend::detail {

namespace tabulated_sobol = ::psycles::sampling::tabulated_sobol;
using luisa::compute::make_float2;
using luisa::compute::make_float3;
using luisa::compute::select;

CameraDimensionSample sample_camera_dimensions(
    const SamplerInstance *sampler,
    const Var<RenderKernelParameters> &parameters,
    UInt full_x,
    UInt full_y,
    UInt sample_index) noexcept {
    UInt cycles_y = camera_sampling::cycles_pixel_y(
        full_y, parameters.full_height);
    if (sampler == nullptr) {
        return {
            .cycles_y = cycles_y,
            .rng_hash = cycles_sampler::pixel_hash(
                full_x, cycles_y, parameters.seed),
            .filter_sample = make_float2(0.5f),
            .lens_time_sample = make_float3(0.5f)};
    }
    UInt rng_hash = sampler->pixel_hash(
        full_x,
        cycles_y,
        parameters.seed);
    Float2 filter_sample =
        sampler->sample_2d(
            sample_index,
            rng_hash,
            UInt{tabulated_sobol::camera_filter_dimension});
    filter_sample = select(
        filter_sample,
        make_float2(0.5f),
        sample_index == 0u);
    Float3 lens_time_sample =
        sampler->sample_3d(
            sample_index,
            rng_hash,
            UInt{tabulated_sobol::camera_lens_time_dimension});
    return {
        .cycles_y = cycles_y,
        .rng_hash = rng_hash,
        .filter_sample = filter_sample,
        .lens_time_sample = lens_time_sample};
}

CameraRaySample construct_camera_ray(
    const BufferFloat &filter_table,
    const Var<RenderKernelParameters> &parameters,
    UInt full_x,
    UInt full_y,
    const CameraDimensionSample &sample,
    CameraProjection projection,
    bool depth_of_field,
    std::uint32_t aperture_blades,
    float aperture_rotation,
    const SafeNormalizeCallable &safe_normalize,
    contract::CameraModelKind model, bool piecewise_filter,
    const std::optional<Float> &wavelength_nm) noexcept {
    // This is a host-side choice at DSL generation. Existing camera modes
    // keep their original inverse-table lookup and Sobol dimensions.
    const auto filter = piecewise_filter ? pixel_filter::sample_piecewise : pixel_filter::sample;
    const Float jitter_x = filter(filter_table, sample.filter_sample.x);
    const Float jitter_y = filter(filter_table, sample.filter_sample.y);
    return project_lens({filter_table, sensors::pixel_filter_table_size},
                        parameters, full_x, full_y, sample.cycles_y,
                        jitter_x, jitter_y, sample.lens_time_sample, projection,
                        depth_of_field, aperture_blades, aperture_rotation,
                        safe_normalize, model, wavelength_nm);
}

}// namespace psycles::luisa_backend::detail
