#pragma once

#include "../../../shaders/context/shader_identity.h"

#include <psycles/render/path_flags.h>
#include <psycles/render/integrators/transport/state.h>

namespace psycles::render::detail {

// Cycles kernel/light/common.h::is_light_shader_visible_to_path. Shader
// visibility is not BVH visibility: diffuse transmission still observes
// EXCLUDE_DIFFUSE; EXCLUDE_GLOSSY applies to reflection only.
[[nodiscard]] inline luisa::compute::Bool
light_shader_visible(luisa::compute::UInt shader,
                            luisa::compute::UInt visibility,
                            luisa::compute::UInt flag) noexcept {
  namespace s = shaders::identity;
  namespace p = integrators::transport::state;
  return !((((shader & s::exclude_diffuse) != 0u) &
            ((visibility & p::visibility_diffuse) != 0u)) |
           (((shader & s::exclude_glossy) != 0u) &
            ((visibility & p::visibility_glossy) != 0u) &
            ((flag & path_flag::reflect) != 0u)) |
           (((shader & s::exclude_transmit) != 0u) &
            ((visibility & p::visibility_transmit) != 0u)) |
           (((shader & s::exclude_camera) != 0u) &
            ((visibility & p::visibility_camera) != 0u)) |
           (((shader & s::exclude_scatter) != 0u) &
            ((visibility & p::visibility_volume_scatter) != 0u)));
}

} // namespace psycles::render::detail
