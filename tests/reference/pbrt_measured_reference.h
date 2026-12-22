// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pbrt_oracle.h"

namespace pbrt_oracle {
void load_measured(const char *path);
void select_wavelengths(const std::array<float,3> &wavelengths,bool importance);
struct MeasuredCoordinates { float u,v,sine,cosine; };
MeasuredCoordinates measured_coordinates(V view,V next,bool relative);
Result measured_eval(V view,V next);
std::optional<Result> measured_sample(V view,float x,float y);
} // namespace pbrt_oracle
