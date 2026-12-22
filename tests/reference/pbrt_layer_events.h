// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "pbrt_surface_reference.h"

namespace pbrt_oracle {
enum class LayerEvent { draw, response, density };
enum class Component { top, substrate };
enum class Lobes { both, reflect, transmit };
struct TraceEvent {
    LayerEvent operation;
    Component component;
    bool radiance;
    Lobes support;
    V view,argument;
    Observation result;
};
// For the opaque, nonparticipating two-interface controls with nSamples=1
// and maxDepth=10, an eval+PDF trace uses fewer than 96 records.
struct Trace {
    TraceEvent events[96];
    unsigned count{};
    bool proportional{};
};
float reference_attenuation(float tau);
V layer_spd(const char *path,const float (&wavelengths)[3]);
V layer_srgb(V rgb,const float (&wavelengths)[3]);
Observation layer_trace(const Fixture &f,V v,V argument,bool radiance,bool evaluate,
                        unsigned seed,Trace &out);
} // namespace pbrt_oracle
