// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pbrt_oracle.h"

namespace pbrt_oracle {
float named_spectrum(const char *name,float wavelength);
enum class Family { diffuse,translucent,glass,thin,metal,plastic,coated_metal,hair };
struct Fixture {
    Family family;
    float x=0.f,y=0.f,eta=1.5f;
    V reflectance{.8f,.45f,.25f},transmittance{.05f,.23f,.65f};
    V n{.24f,.95f,1.26f},k{3.7f,2.48f,2.12f};
    float base_x=.12f,base_y=.37f,thickness=.01f,g=0.f;
    V albedo{0.f,0.f,0.f};
    unsigned depth=10u,samples=1u;
    float h=.3f,tilt=2.f;
    bool remap=false;
};
struct Observation {
    V next{},value{};
    float pdf=0.f,eta=1.f;
    bool delta=false;
};
Observation surface(const Fixture &fixture,V view,V random,bool radiance,bool evaluate=false);
} // namespace pbrt_oracle
