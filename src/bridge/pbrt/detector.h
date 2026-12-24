#pragma once

#include <psycles/bridge/pbrt/scene_loader.h>

namespace psycles::adapter::pbrt::detail {

// Resolve authored detector curves and calibration before translating the film.
// A null detector denotes the unmodified CIE 1931 transport configuration.
void configure_detector(PbrtFilmSettings &film, std::string sensor, float kelvin,
                        std::optional<float> max_component);

} // namespace psycles::adapter::pbrt::detail
