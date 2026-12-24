#pragma once

#include <psycles/core/math.h>

#include <cstdint>

namespace psycles::frontend_usd {

enum class UsdUpAxis : std::uint8_t {
    y = 0u,
    z = 1u
};

struct UsdStageSpace {
    UsdUpAxis up_axis{UsdUpAxis::y};
    float meters_per_unit{1.0f};
};

[[nodiscard]] Mat4f multiply_mat4(const Mat4f &lhs, const Mat4f &rhs) noexcept;

[[nodiscard]] Mat4f make_translation_mat4(Vec3f t) noexcept;
[[nodiscard]] Mat4f make_scale_mat4(Vec3f s) noexcept;
[[nodiscard]] Mat4f make_rotation_x_mat4(float radians) noexcept;
[[nodiscard]] Mat4f make_rotation_y_mat4(float radians) noexcept;
[[nodiscard]] Mat4f make_rotation_z_mat4(float radians) noexcept;
[[nodiscard]] Mat4f make_rotation_xyz_deg_mat4(Vec3f euler_deg) noexcept;
[[nodiscard]] Mat4f make_quat_mat4(float real, float i, float j, float k) noexcept;

[[nodiscard]] Mat4f usd_stage_to_core_matrix(
    const UsdStageSpace &space) noexcept;

[[nodiscard]] Vec3f usd_point_to_core(
    const UsdStageSpace &space,
    Vec3f point) noexcept;

[[nodiscard]] Vec3f usd_direction_to_core(
    const UsdStageSpace &space,
    Vec3f dir) noexcept;

[[nodiscard]] Mat4f usd_transform_to_core(
    const UsdStageSpace &space,
    const Mat4f &usd_world) noexcept;

[[nodiscard]] Mat4f usd_camera_transform_to_core(
    const UsdStageSpace &space,
    const Mat4f &usd_world) noexcept;

struct UsdLightCoreTransform {
    Mat4f transform;
    Vec3f scale{1.0f, 1.0f, 1.0f};
};

[[nodiscard]] UsdLightCoreTransform usd_light_transform_to_core(
    const UsdStageSpace &space,
    const Mat4f &usd_world) noexcept;

}// namespace psycles::frontend_usd
