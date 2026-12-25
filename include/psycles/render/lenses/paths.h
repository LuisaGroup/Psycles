#pragma once

#include <psycles/render/lenses/prescription.h>
#include <cstdint>
#include <vector>

namespace psycles::render::lenses::optics {
struct Path {
    // In order from sensor to object. Each entry is an actual surface index.
    int a{-1}, b{-1}, c{-1}, d{-1};
    [[nodiscard]] int operator[](int i) const {
        return i == 0 ? a : i == 1 ? b : i == 2 ? c : i == 3 ? d : -1;
    }
    uint32_t tickets{};
};

[[nodiscard]] std::vector<Path> distribute(const Prescription &);
} // namespace psycles::render::lenses::optics
