#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace psycles::scene::optics {

// Host-only specialization. Numeric lens parameters live in the existing
// calibration buffer. Only structural changes require a different device program.
inline constexpr uint32_t layout_version = 5;
enum class Model : uint8_t { legacy, physical, wavefront, fitted };
enum class Transport : uint8_t { geometric, direct, ghosts, combined };
enum class Shape : uint8_t { stop, plane, sphere, asphere };
struct Mode {
    int n{}, m{}, field_n{}, field_m{};
    bool chromatic{};
    [[nodiscard]] static constexpr bool valid_order(int n, int m) noexcept {
        return 0 <= n && n <= 12 && m >= -n && m <= n && (n - m) % 2 == 0;
    }
    [[nodiscard]] constexpr bool valid() const noexcept {
        return valid_order(n, m) && valid_order(field_n, field_m);
    }
    bool operator==(const Mode &) const = default;
};
struct Specialization {
    uint32_t version{layout_version};
    Model model{Model::legacy};
    Transport transport{};
    bool wavelength{}, absorption{}, coated{}, absorbing_film{}, posed{}, polygon{}, four{}, unrolled{},
        guided{}, packet_attenuation{}, shared_fit_fields{};
    std::vector<Shape> shapes;
    std::vector<Mode> modes;
    bool operator==(const Specialization &) const = default;
};

struct Program {
    Specialization key;
    std::vector<float> words;
    [[nodiscard]] bool valid_layout() const noexcept;
    bool operator==(const Program &) const = default;
};

// All addresses in this ABI are relative to the start of the lens calibration block.
// Use exact integer offsets in binary32. Calibrated optical lengths are mm,
// wavelengths and optical path residuals are nm.
namespace abi {
// Header offsets (word addresses shared with the device DSL).
inline constexpr uint32_t version = 0;
inline constexpr uint32_t diagonal = 1;
inline constexpr uint32_t rear = 2;
inline constexpr uint32_t focus = 3;
inline constexpr uint32_t focal = 4;
inline constexpr uint32_t safe_min_z = 5;
inline constexpr uint32_t safe_max_z = 6;
inline constexpr uint32_t rear_x = 7;
inline constexpr uint32_t rear_y = 8;
inline constexpr uint32_t rear_rx = 9;
inline constexpr uint32_t rear_ry = 10;
inline constexpr uint32_t boxes = 11;
inline constexpr uint32_t first_surface = 12;
inline constexpr uint32_t first_medium = 13;
inline constexpr uint32_t first_path = 14;
inline constexpr uint32_t path_count = 15;
inline constexpr uint32_t first_mode = 16;
inline constexpr uint32_t first_fit = 17;
inline constexpr uint32_t shift_x = 18;
inline constexpr uint32_t shift_y = 19;
inline constexpr uint32_t pupil_frame = 20;
inline constexpr uint32_t phase_plane = 21;
inline constexpr uint32_t iris = 22;
inline constexpr uint32_t blade_count = 23;
inline constexpr uint32_t blade_angle = 24;
inline constexpr uint32_t pupil_reference = 25;
inline constexpr uint32_t radial_1 = 26;
inline constexpr uint32_t radial_2 = 27;
inline constexpr uint32_t phase_reference = 28;
inline constexpr uint32_t defocus = 29;
inline constexpr uint32_t aperture_extent = 30;
inline constexpr uint32_t header_size = 31;
// Surface offsets (word addresses shared with the device DSL).
inline constexpr uint32_t vx = 0;
inline constexpr uint32_t vy = 1;
inline constexpr uint32_t vz = 2;
inline constexpr uint32_t aperture = 3;
inline constexpr uint32_t radius = 4;
inline constexpr uint32_t conic = 5;
inline constexpr uint32_t a4 = 6;
inline constexpr uint32_t a6 = 7;
inline constexpr uint32_t a8 = 8;
inline constexpr uint32_t a10 = 9;
inline constexpr uint32_t a12 = 10;
inline constexpr uint32_t bound = 11;
inline constexpr uint32_t incident = 12;
inline constexpr uint32_t transmitted = 13;
inline constexpr uint32_t coating = 14;
inline constexpr uint32_t shape = 15;
inline constexpr uint32_t ux = 16;
inline constexpr uint32_t uy = 17;
inline constexpr uint32_t uz = 18;
inline constexpr uint32_t bx = 19;
inline constexpr uint32_t by = 20;
inline constexpr uint32_t bz = 21;
inline constexpr uint32_t nx = 22;
inline constexpr uint32_t ny = 23;
inline constexpr uint32_t nz = 24;
inline constexpr uint32_t surface_size = 25;
inline constexpr unsigned pupil_grid = 17;
inline constexpr unsigned lambda_min = 360, lambda_max = 830;
inline constexpr unsigned wavelengths = lambda_max - lambda_min + 1;
inline constexpr unsigned lambda_step = 5;
inline constexpr unsigned film_bins = (lambda_max - lambda_min) / lambda_step + 1;
inline constexpr unsigned angular_steps = 128;
inline constexpr unsigned ticket_count = 1u << 24u;
inline constexpr unsigned path_stride = 6;
inline constexpr unsigned mode_stride = 3;
inline constexpr unsigned fit_fields = 65, fit_waves = 49, fit_spokes = 49;
inline constexpr unsigned fit_stride = 149;
inline constexpr unsigned film_size = film_bins * 3u * (2u * angular_steps + 1u);
} // namespace abi

// Check the bounds of every device-visible range, including indirect addresses.
// A signature alone cannot validate a replacement table of the same structure.
// Numeric calibration is validated once by the compiler. Binding checks only
// the directory and surface descriptors, independent of the number of LUT texels.
inline bool Program::valid_layout() const noexcept {
    using namespace abi;
    if (key.version != layout_version || words.size() < header_size ||
        words.size() >= (1u << 24u) || words[version] != float(layout_version)) {
        return false;
    }
    const auto index = [&](float x) {
        return x >= 0.f && x <= float(words.size()) && x == float(static_cast<unsigned>(x));
    };
    const auto block = [&](float x, std::size_t count) {
        return index(x) && x >= float(header_size) && count <= words.size() - std::size_t(x);
    };
    if (key.packet_attenuation && (!key.wavelength || key.model != Model::physical)) { return false; }
    if (!key.modes.empty()) {
        if (key.modes.size() > words.size() / mode_stride ||
            !block(words[first_mode], key.modes.size() * mode_stride)) { return false; }
        for (const Mode &m : key.modes) {
            if (!m.valid() || (m.chromatic && !key.wavelength)) { return false; }
        }
    }
    if (key.model == Model::wavefront) {
        return key.shapes.empty() && (!key.posed || block(words[pupil_frame], 9u));
    }
    if (key.model == Model::fitted) {
        return key.shapes.empty() && key.modes.empty() && !key.guided && key.wavelength &&
               block(words[first_fit], fit_fields * fit_waves * fit_stride);
    }
    if (key.model != Model::physical || key.shapes.empty() || key.shapes.size() > 256 ||
        !block(words[first_surface], key.shapes.size() * surface_size)) {
        return false;
    }
    if (key.guided ? !block(words[first_fit], fit_fields * fit_waves * fit_spokes)
                   : !block(words[boxes], pupil_grid * pupil_grid * 4u)) {
        return false;
    }
    constexpr unsigned medium_stride = 2u * wavelengths;
    if (!block(words[first_medium], medium_stride) || words[first_surface] <= words[first_medium]) {
        return false;
    }
    const auto media = unsigned(words[first_surface] - words[first_medium]) / medium_stride;
    for (std::size_t i = 0; i < key.shapes.size(); ++i) {
        const auto s = words.data() + unsigned(words[first_surface]) + i * surface_size;
        if (key.shapes[i] > Shape::asphere || s[shape] != float(unsigned(key.shapes[i])) ||
            !index(s[incident]) || s[incident] >= float(media) ||
            !index(s[transmitted]) || s[transmitted] >= float(media) ||
            (s[coating] != 0.f && (!key.coated || !block(s[coating], film_size)))) {
            return false;
        }
    }
    if (key.transport == Transport::ghosts || key.transport == Transport::combined) {
        const float count = words[path_count];
        if (key.unrolled || !index(count) || count < 1.f ||
            !block(words[first_path], unsigned(count) * path_stride)) { return false; }
        // Binary search must never reach the past-the-end slot.
        if (words[unsigned(words[first_path]) + (unsigned(count) - 1u) * path_stride] !=
            float(ticket_count)) { return false; }
    }
    return key.transport <= Transport::combined;
}
} // namespace psycles::scene::optics
