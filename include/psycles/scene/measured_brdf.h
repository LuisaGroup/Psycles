#pragma once

#include <cmath>
#include <cstdint>
#include <span>

// Shared measured-reflection table, expressed in the same float
// buffer as the other BSDF tables. All offsets and dimensions are nonnegative
// exact integers, relative to the start of a single table. A distribution
// slice stores its PDF knots, the prefix integral of each row, then the
// marginal prefix integral. Integration is trapezoidal in grid coordinates.
namespace psycles::contract::measured_brdf {

enum Header : std::uint32_t {
    length, angle_count, ndf_width, ndf_height, sigma_width, sigma_height,
    visible_width, visible_height, luminance_width, luminance_height,
    angles, ndf, sigma, visible, luminance, colors, header_size
};

inline constexpr std::uint32_t max_table_size = 1u << 24u;

// Before upload, validate relative addressing and dimensions. An offset
// embedded in a shader is never a raw device pointer.
[[nodiscard]] inline bool valid_table(std::span<const float> data) noexcept {
    if (data.size()<header_size || data.size()>max_table_size) { return false; }
    for (auto v:data.first(header_size)) {
        if (!(v>=0.f && v<=float(max_table_size)) || v!=std::floor(v)) { return false; }
    }
    const auto get=[&](Header k){return static_cast<std::uint64_t>(data[k]);};
    if (get(length)!=data.size() || get(angle_count)<2u || get(angles)!=header_size) { return false; }
    for (auto k:{ndf_width,ndf_height,sigma_width,sigma_height,visible_width,visible_height,
                 luminance_width,luminance_height}) {
        if (get(k)<2u) { return false; }
    }
    const auto n=get(angle_count);
    // Original single-azimuth records omit the redundant phi dimension.
    // New directional records append increasing phi knots after theta.
    const auto azimuths=header_size+n;
    if (get(ndf)<azimuths || get(ndf)>data.size()) { return false; }
    const auto phi_count=get(ndf)-azimuths;
    if (phi_count==1u || (phi_count && phi_count>max_table_size/n)) { return false; }
    for (std::uint64_t i=1;i<phi_count;++i) {
        if (!(data[azimuths+i]>data[azimuths+i-1])) { return false; }
    }
    const auto slices=n*(phi_count ? phi_count:1u);
    std::uint64_t end=get(ndf);
    end+=get(ndf_width)*get(ndf_height);
    if (get(sigma)!=end) { return false; }
    end+=get(sigma_width)*get(sigma_height);
    if (get(visible)!=end) { return false; }
    const auto append_distribution=[&](Header w,Header h) {
        const auto cells=get(w)*get(h);
        if (cells>data.size()) { return false; }
        end+=slices*(2u*cells+get(h));
        return true;
    };
    if (!append_distribution(visible_width,visible_height) || get(luminance)!=end ||
        !append_distribution(luminance_width,luminance_height) || get(colors)!=end) { return false; }
    end+=3u*slices*get(luminance_width)*get(luminance_height);
    // Version-one RGB records end here. A spectral tail stores the original
    // wavelengths followed by [phi][theta][wavelength][row][column].
    if (end>data.size()) { return false; }
    if (end<data.size()) {
        const float count=data[end++];
        if (!(count>=2.f && count<=float(max_table_size)) || count!=std::floor(count)) { return false; }
        const auto waves=static_cast<std::uint64_t>(count);
        const auto stride=1u+slices*get(luminance_width)*get(luminance_height);
        if (end+waves*stride!=data.size()) { return false; }
        for (std::uint64_t i=1u;i<waves;++i) {
            if (!(data[end+i]>data[end+i-1])) { return false; }
        }
    }
    for (std::uint64_t i=1;i<n;++i) {
        if (!(data[header_size+i]>data[header_size+i-1u])) { return false; }
    }
    for (auto v:data.subspan(header_size)) { if (!std::isfinite(v)) { return false; } }
    return true;
}

// Call only for a validated record. Even a single incident-azimuth
// distribution can use a sigma(theta_o,phi_o) with angular dependence.
[[nodiscard]] inline bool requires_frame(std::span<const float> data) noexcept {
    const auto get=[&](Header k){return static_cast<std::size_t>(data[k]);};
    if (get(ndf)>header_size+get(angle_count)) { return true; }
    const auto first=get(sigma),width=get(sigma_width),end=first+width*get(sigma_height);
    for (auto i=first+width;i<end;++i) {
        if (data[i]!=data[i-width]) { return true; }
    }
    return false;
}

} // namespace psycles::contract::measured_brdf
