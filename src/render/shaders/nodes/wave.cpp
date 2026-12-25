#include <psycles/core/device/recording.h>
#include <psycles/render/shaders/nodes/wave.h>

#include <psycles/render/shaders/nodes/noise.h>

#include <luisa/dsl/func.h>

namespace psycles::render::shaders::wave {
namespace {

using DistortionNoiseCallable =
    luisa::compute::Callable<
        float(luisa::float3, float, float)>;

[[nodiscard]] DistortionNoiseCallable
distortion_noise_callable() noexcept {
    return core::device::record_once([] {
        return DistortionNoiseCallable{
            [](Float3 point,
               Float detail,
               Float roughness) noexcept {
                return shaders::noise::fbm(
                    point,
                    detail,
                    roughness,
                    2.0f,
                    true);
            }};
    });
}

}// namespace

Float distortion_noise(
    Float3 point,
    Float detail,
    Float roughness) noexcept {
    return distortion_noise_callable()(
        point,
        detail,
        roughness);
}

}// namespace psycles::render::shaders::wave
