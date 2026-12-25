#pragma once

#include <array>
#include <complex>
#include <utility>
#include <vector>

namespace psycles::render::lenses::optics {
inline constexpr double line_d = 587.5618, line_F = 486.1327, line_C = 656.2725;

using Samples = std::vector<std::pair<double, double>>;
struct Glass {
    enum class Law { fixed, abbe, sellmeier, tabulated };
    Law law{};
    // Constant or d-line index, Abbe Vd, or (B1, C1, B2, C2, B3, C3).
    // Sellmeier C terms use square micrometres. Extinction is inverse mm.
    double nd{1}, vd{};
    std::array<double, 6> coefficients{};
    Samples spectrum, attenuation;
    [[nodiscard]] double index(double nm) const;
    [[nodiscard]] double extinction(double nm) const;
};

struct Film {
    double eta{}, k{}, thickness_nm{};
};
using Layers = std::vector<Film>;
struct Polarization {
    // Complex reflection and power-normalized transmission for tangential E.
    std::complex<double> reflected{}, transmitted{};
};
struct Interface {
    Polarization s{}, p{};
    [[nodiscard]] double R() const;
    [[nodiscard]] double T() const;
};
[[nodiscard]] Interface transfer(double n0, double ns, double cosine, double nm, const Layers &films,
                                 bool reverse = false);
} // namespace psycles::render::lenses::optics
