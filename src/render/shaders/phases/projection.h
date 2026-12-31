#pragma once

namespace psycles::render {

class VolumePhaseSet;
namespace shaders { class ClosurePool; }

namespace shaders::phase {

void project(VolumePhaseSet &phases, const shaders::ClosurePool &closures) noexcept;

} // namespace shaders::phase
} // namespace psycles::render
