#include "path_kernel_area_light.h"

#include <utility>

namespace psycles::luisa_backend::detail {

using namespace luisa::compute;

AreaLightSampleInput
area_light_sample_input(
    Var<LightGpu> light,
    Float3 reference,
    Float2 random) noexcept {
    return {
        .reference = std::move(reference),
        .center = light_gpu_position(light),
        .axis_u = light_gpu_axis_x(light),
        .axis_v = light_gpu_axis_y(light),
        .axis_z = light_gpu_axis_z(light),
        .length_u = light_gpu_size_u(light),
        .length_v = light_gpu_size_v(light),
        .spread = light.area,
        .ellipse =
            (light.flags &
             light_flag_ellipse) != 0u,
        .random = std::move(random),
        .normalize_power =
            (light.flags &
             light_flag_normalize) != 0u};
}

}// namespace psycles::luisa_backend::detail
