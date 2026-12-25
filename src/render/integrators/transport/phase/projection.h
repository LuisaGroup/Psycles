#pragma once

namespace psycles::render {

class VolumePhaseSet;
namespace shaders { class ClosurePool; }

namespace phase {

void project(VolumePhaseSet &phases, const shaders::ClosurePool &closures) noexcept;

} // namespace phase
} // namespace psycles::render
