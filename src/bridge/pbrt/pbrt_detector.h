#pragma once

#include <psycles/frontend_pbrt/pbrt_scene_loader.h>

namespace psycles::frontend_pbrt::detail {

// Resolve authored detector curves and calibration before translating the film.
// A null detector denotes the unmodified CIE 1931 transport configuration.
void configure_detector(PbrtFilmSettings &film, std::string sensor, float kelvin,
                        std::optional<float> max_component);

} // namespace psycles::frontend_pbrt::detail
