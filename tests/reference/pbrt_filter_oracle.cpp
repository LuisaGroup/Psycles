// Compile with the official PBRT library's language standard and options.
// Its headers are unnecessary for the Psycles (C++20) side of the probe.
#include <pbrt/filters.h>

extern "C" float sample_reference_gaussian(float u, float *weight) {
    static const pbrt::GaussianFilter filter({1.5f, 1.5f}, .5f);
    const auto sample = filter.Sample({.5f, u});
    *weight = sample.weight;
    return sample.p.y;
}
