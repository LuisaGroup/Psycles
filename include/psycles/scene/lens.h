#pragma once

#include <cstdint>
#include <memory>

namespace psycles::contract {

// Projection defines the ideal gate. The optional camera model changes how a
// sensor sample generates a ray, independently of aperture sampling.
enum class CameraModelKind : std::uint8_t {
    standard,
    classic_3de,
    compound_lens
};

struct Classic3DECoefficients {
    // Focal length divided by half the original physical film diagonal.
    // Independent of gate fit, raster size and render window.
    float focal_over_radius{1.0f};
    float distortion{};
    float anamorphic_squeeze{1.0f};
    float curvature_x{};
    float curvature_y{};
    float quartic{};

    [[nodiscard]] constexpr bool is_identity() const noexcept {
        return distortion == 0.0f && curvature_x == 0.0f &&
               curvature_y == 0.0f && quartic == 0.0f;
    }
};

struct CompoundLens;

struct CameraModelDesc {
    CameraModelKind kind{CameraModelKind::standard};
    Classic3DECoefficients classic_3de{};
    std::shared_ptr<const CompoundLens> compound_lens;

    [[nodiscard]] constexpr CameraModelKind effective_kind() const noexcept {
        if (kind == CameraModelKind::classic_3de && classic_3de.is_identity()) {
            return CameraModelKind::standard;
        }
        return kind;
    }
};

} // namespace psycles::contract
