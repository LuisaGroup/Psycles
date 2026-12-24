#pragma once

#include <psycles/scene/lens.h>
#include <psycles/scene/transform.h>

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace psycles::contract {

enum class CameraProjection : std::uint8_t {
    perspective,
    orthographic,
    panorama
};

enum class CameraSensorFit : std::uint8_t {
    horizontal,
    vertical,
    automatic
};

struct CameraSensor {
    float lens_mm{};
    float width_mm{};
    float height_mm{};
};

struct CameraDesc {
    std::string name;
    CameraProjection projection{CameraProjection::perspective};
    Mat4f transform;
    // Optional multi-key camera motion transforms (time in [0, 1] shutter interval).
    std::vector<MotionTransformKey> motion;
    // field_of_view is the vertical sensor angle. Blender also exposes a
    // horizontal sensor angle; keeping both avoids baking the source
    // render aspect ratio into the scene contract.
    float field_of_view{0.78539816339f};
    float horizontal_field_of_view{0.78539816339f};
    CameraSensorFit sensor_fit{CameraSensorFit::vertical};
    float orthographic_scale{1.0f};
    float lens_shift_x{};
    float lens_shift_y{};
    float near_clip{1.0e-4f};
    float far_clip{1.0e5f};
    float aperture_radius{};
    float focal_distance{};
    std::uint32_t aperture_blades{};
    float aperture_rotation{};
    float aperture_ratio{1.0f};
    // Preserve Blender's physical projection inputs. Reconstructing them
    // from angle_x/y loses the sensor-fit operation order (AUTO always uses
    // sensor width, including portrait renders). Old bundles keep the angle
    // representation by leaving this absent.
    std::optional<CameraSensor> sensor;
    Vec2f pixel_aspect{1.0f, 1.0f};
    CameraModelDesc model;
    // An empty lens name selects the projection matching the calibration.
    std::string sensor_plugin{"raster"};
    std::string lens_plugin{};
};

} // namespace psycles::contract
