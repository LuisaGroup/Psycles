#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <memory>

namespace psycles::scene {

// Projection defines the ideal gate. The optional camera model changes how a
// sensor sample generates a ray, independently of aperture sampling.
enum class CameraModelKind : std::uint8_t {
    standard,
    classic_3de,
    compound_lens,
    opencv_pinhole,
    equidistant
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

// OpenCV rational 8-parameter Brown-Conrady pinhole camera model.
// Intrinsics (fx, fy, cx, cy) follow OpenCV's top-left pixel-center convention
// (integer (i, j) is the center of pixel (i, j)) at calibration resolution
// (width, height); if width or height is 0, the active render resolution is
// used directly without rescaling.
// Forward projection from undistorted normalized coordinates (x, y) = (X/-Z, -Y/-Z):
//   r2 = x^2 + y^2
//   radial = (1 + k1*r2 + k2*r2^2 + k3*r2^3) / (1 + k4*r2 + k5*r2^2 + k6*r2^3)
//   x_d = x * radial + 2*p1*x*y + p2*(r2 + 2*x^2)
//   y_d = y * radial + p1*(r2 + 2*y^2) + 2*p2*x*y
//   u = fx * x_d + cx,  v = fy * y_d + cy.
struct OpenCvPinholeCoefficients {
    std::uint32_t width{};
    std::uint32_t height{};
    float fx{};
    float fy{};
    float cx{};
    float cy{};
    // [k1, k2, p1, p2, k3, k4, k5, k6]
    std::array<float, 8> distortion{};

    [[nodiscard]] bool valid() const noexcept {
        if (!(fx > 0.0f) || !(fy > 0.0f) ||
            !std::isfinite(fx) || !std::isfinite(fy) ||
            !std::isfinite(cx) || !std::isfinite(cy)) {
            return false;
        }
        for (const float c : distortion) {
            if (!std::isfinite(c)) { return false; }
        }
        return true;
    }

    [[nodiscard]] bool operator==(const OpenCvPinholeCoefficients &) const noexcept = default;
};

// Equidistant / Kannala-Brandt (OpenCV fisheye) camera model.
// Intrinsics (fx, fy, cx, cy) follow OpenCV's top-left pixel-center convention
// at calibration resolution (width, height); if width or height is 0, the
// active render resolution is used directly.
// Forward projection from unit camera ray (dx, dy, dz) in Cycles camera space
// (+X right, +Y up, -Z forward):
//   theta = atan2(hypot(dx, -dy), -dz)
//   theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
//   (x_d, y_d) = (theta_d / hypot(dx, -dy)) * (dx, -dy)
//   u = fx * x_d + cx,  v = fy * y_d + cy.
// All-zero distortion yields pure equidistant projection (r = f * theta).
struct EquidistantCoefficients {
    std::uint32_t width{};
    std::uint32_t height{};
    float fx{};
    float fy{};
    float cx{};
    float cy{};
    // [k1, k2, k3, k4] (Kannala-Brandt polynomial; all zero -> pure equidistant)
    std::array<float, 4> distortion{};

    [[nodiscard]] bool valid() const noexcept {
        if (!(fx > 0.0f) || !(fy > 0.0f) ||
            !std::isfinite(fx) || !std::isfinite(fy) ||
            !std::isfinite(cx) || !std::isfinite(cy)) {
            return false;
        }
        for (const float c : distortion) {
            if (!std::isfinite(c)) { return false; }
        }
        return true;
    }

    [[nodiscard]] bool operator==(const EquidistantCoefficients &) const noexcept = default;
};

struct CompoundLens;

struct CameraModelDesc {
    CameraModelKind kind{CameraModelKind::standard};
    Classic3DECoefficients classic_3de{};
    std::shared_ptr<const CompoundLens> compound_lens;
    OpenCvPinholeCoefficients opencv_pinhole{};
    EquidistantCoefficients equidistant{};

    [[nodiscard]] constexpr CameraModelKind effective_kind() const noexcept {
        if (kind == CameraModelKind::classic_3de && classic_3de.is_identity()) {
            return CameraModelKind::standard;
        }
        return kind;
    }
};

} // namespace psycles::scene
