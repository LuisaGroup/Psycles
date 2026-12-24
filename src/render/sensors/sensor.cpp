#include <psycles/render/sensors/sensor.h>
#include <psycles/render/sensors/film/raster.h>
#include <psycles/render/samplers/address.h>
#include <psycles/render/samplers/sampler.h>
#include <psycles/render/sensors/dimensions.h>
#include <psycles/render/sensors/filter_sampling.h>

namespace psycles::luisa_backend {
namespace {

class RasterSensor final : public SensorPlugin {
public:
    [[nodiscard]] std::string_view name() const noexcept override { return "raster"; }

    [[nodiscard]] CameraDimensionSample sample(
        const SensorAddress &address, const SamplerInstance *sampler) const noexcept override;

    [[nodiscard]] SensorJitter filter(
        const luisa::compute::BufferFloat &table, const luisa::compute::Float2 &sample,
        bool piecewise) const noexcept override {
        const auto draw = piecewise ? pixel_filter::sample_piecewise : pixel_filter::sample;
        return {draw(table, sample.x), draw(table, sample.y)};
    }
};

CameraDimensionSample RasterSensor::sample(
    const SensorAddress &address, const SamplerInstance *sampler) const noexcept {
    using namespace luisa::compute;
    const auto &[full_x, full_y, full_height, seed, sample_index] = address;
    UInt cycles_y = camera_sampling::cycles_pixel_y(
        full_y, full_height);
    if (sampler == nullptr) {
        return {
            .cycles_y = cycles_y,
            .rng_hash = cycles_sampler::pixel_hash(
                full_x, cycles_y, seed),
            .filter_sample = make_float2(0.5f),
            .lens_time_sample = make_float3(0.5f)};
    }
    UInt rng_hash = sampler->pixel_hash(
        full_x,
        cycles_y,
        seed);
    Float2 filter_sample =
        sampler->sample_2d(
            sample_index,
            rng_hash,
            UInt{sensors::filter_dimension});
    filter_sample = select(
        filter_sample,
        make_float2(0.5f),
        sample_index == 0u);
    Float3 lens_time_sample =
        sampler->sample_3d(
            sample_index,
            rng_hash,
            UInt{sensors::lens_time_dimension});
    return {
        .cycles_y = cycles_y,
        .rng_hash = rng_hash,
        .filter_sample = filter_sample,
        .lens_time_sample = lens_time_sample};
}

} // namespace

SensorRegistry::SensorRegistry() {
    register_plugin(std::make_shared<RasterSensor>());
}

SensorRegistry &SensorRegistry::instance() {
    static SensorRegistry registry;
    return registry;
}

} // namespace psycles::luisa_backend
