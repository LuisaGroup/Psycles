#pragma once

#include <psycles/core/plugin_registry.h>
#include <luisa/dsl/syntax.h>

#include <string_view>

namespace psycles::luisa_backend {

class SamplerInstance;

// Full-film coordinates and absolute sample numbers are independent of
// dispatch coordinates, tile origins, and the order in which slots refill.
struct SensorAddress {
    const luisa::compute::UInt &full_x, &full_y, &full_height, &seed, &sample_index;
};

struct CameraDimensionSample {
    luisa::compute::UInt cycles_y;
    luisa::compute::UInt rng_hash;
    luisa::compute::Float2 filter_sample;
    luisa::compute::Float3 lens_time_sample;
};

struct SensorJitter {
    luisa::compute::Float x, y;
};

class SensorPlugin {
public:
    virtual ~SensorPlugin() noexcept = default;
    [[nodiscard]] virtual std::string_view name() const noexcept = 0;
    // A null sampler requests the centered preflight probe.
    [[nodiscard]] virtual CameraDimensionSample sample(
        const SensorAddress &, const SamplerInstance *) const noexcept = 0;
    [[nodiscard]] virtual SensorJitter filter(
        const luisa::compute::BufferFloat &, const luisa::compute::Float2 &,
        bool piecewise) const noexcept = 0;
};

class SensorRegistry final : public core::PluginRegistry<SensorPlugin> {
    SensorRegistry();

public:
    [[nodiscard]] static SensorRegistry &instance();
};

} // namespace psycles::luisa_backend
