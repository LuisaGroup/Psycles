#pragma once

namespace psycles::render {

class VolumePhaseSet;

namespace shaders {

class ClosurePool;

void copy_phases(VolumePhaseSet &phases, const ClosurePool &closures) noexcept;

} // namespace shaders
} // namespace psycles::render
