#pragma once

#include <psycles/render/lenses/prescription.h>
#include <psycles/scene/compound_lens.h>

namespace psycles::render::lenses::optics {
// Pack one calibrated prescription into the versioned data block shared
// by CPU validation and all device projections.
[[nodiscard]] scene::CompoundLens compile(const Prescription &);
} // namespace psycles::render::lenses::optics
