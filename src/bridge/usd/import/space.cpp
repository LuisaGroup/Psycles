#include <psycles/bridge/usd/import/space.h>

#include <algorithm>
#include <cmath>

namespace psycles::adapter::usd {
namespace {

constexpr float k_deg_to_rad = 3.14159265358979323846f / 180.0f;

[[nodiscard]] float vec3_length(Vec3f v) noexcept {
    return std::sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

[[nodiscard]] Vec3f normalize_or_default(Vec3f v, Vec3f fallback) noexcept {
    const float len = vec3_length(v);
    if (len <= 1.0e-8f) {
        return fallback;
    }
    const float inv = 1.0f / len;
    return {v.x * inv, v.y * inv, v.z * inv};
}

}// namespace

Mat4f multiply_mat4(const Mat4f &lhs, const Mat4f &rhs) noexcept {
    Mat4f out{};
    for (int col = 0; col < 4; ++col) {
        for (int row = 0; row < 4; ++row) {
            float sum = 0.0f;
            for (int k = 0; k < 4; ++k) {
                sum += lhs.elements[k * 4 + row] * rhs.elements[col * 4 + k];
            }
            out.elements[col * 4 + row] = sum;
        }
    }
    return out;
}

Mat4f make_translation_mat4(Vec3f t) noexcept {
    Mat4f m{};
    m.elements[12u] = t.x;
    m.elements[13u] = t.y;
    m.elements[14u] = t.z;
    return m;
}

Mat4f make_scale_mat4(Vec3f s) noexcept {
    Mat4f m{};
    m.elements[0u] = s.x;
    m.elements[5u] = s.y;
    m.elements[10u] = s.z;
    return m;
}

Mat4f make_rotation_x_mat4(float radians) noexcept {
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    Mat4f m{};
    m.elements[5u] = c;
    m.elements[6u] = s;
    m.elements[9u] = -s;
    m.elements[10u] = c;
    return m;
}

Mat4f make_rotation_y_mat4(float radians) noexcept {
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    Mat4f m{};
    m.elements[0u] = c;
    m.elements[2u] = -s;
    m.elements[8u] = s;
    m.elements[10u] = c;
    return m;
}

Mat4f make_rotation_z_mat4(float radians) noexcept {
    const float c = std::cos(radians);
    const float s = std::sin(radians);
    Mat4f m{};
    m.elements[0u] = c;
    m.elements[1u] = s;
    m.elements[4u] = -s;
    m.elements[5u] = c;
    return m;
}

Mat4f make_rotation_xyz_deg_mat4(Vec3f euler_deg) noexcept {
    // Intrinsic XYZ (row-vector v * Rx * Ry * Rz => column-vector Rz * Ry * Rx * v)
    return multiply_mat4(
        make_rotation_z_mat4(euler_deg.z * k_deg_to_rad),
        multiply_mat4(make_rotation_y_mat4(euler_deg.y * k_deg_to_rad),
                      make_rotation_x_mat4(euler_deg.x * k_deg_to_rad)));
}

Mat4f make_quat_mat4(float w, float x, float y, float z) noexcept {
    const float n = std::sqrt(w * w + x * x + y * y + z * z);
    if (n <= 1.0e-8f) {
        return Mat4f{};
    }
    const float inv = 1.0f / n;
    w *= inv;
    x *= inv;
    y *= inv;
    z *= inv;
    const float xx = x * x;
    const float yy = y * y;
    const float zz = z * z;
    const float xy = x * y;
    const float xz = x * z;
    const float yz = y * z;
    const float wx = w * x;
    const float wy = w * y;
    const float wz = w * z;

    Mat4f m{};
    m.elements[0u] = 1.0f - 2.0f * (yy + zz);
    m.elements[1u] = 2.0f * (xy + wz);
    m.elements[2u] = 2.0f * (xz - wy);
    m.elements[4u] = 2.0f * (xy - wz);
    m.elements[5u] = 1.0f - 2.0f * (xx + zz);
    m.elements[6u] = 2.0f * (yz + wx);
    m.elements[8u] = 2.0f * (xz + wy);
    m.elements[9u] = 2.0f * (yz - wx);
    m.elements[10u] = 1.0f - 2.0f * (xx + yy);
    return m;
}

Mat4f usd_stage_to_core_matrix(const UsdStageSpace &space) noexcept {
    const float s = space.meters_per_unit > 0.0f ? space.meters_per_unit : 1.0f;
    if (space.up_axis == UsdUpAxis::z) {
        return make_scale_mat4({s, s, s});
    }
    // Y-up -> Z-up: (x, y, z) -> s * (x, -z, y), right-handed (+s^3 det).
    return {.elements = {
        s, 0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, s, 0.0f,
        0.0f, -s, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f}};
}

Vec3f usd_point_to_core(const UsdStageSpace &space, Vec3f point) noexcept {
    const float s = space.meters_per_unit > 0.0f ? space.meters_per_unit : 1.0f;
    if (space.up_axis == UsdUpAxis::z) {
        return {point.x * s, point.y * s, point.z * s};
    }
    return {point.x * s, -point.z * s, point.y * s};
}

Vec3f usd_direction_to_core(const UsdStageSpace &space, Vec3f dir) noexcept {
    if (space.up_axis == UsdUpAxis::z) {
        return dir;
    }
    return {dir.x, -dir.z, dir.y};
}

Mat4f usd_transform_to_core(
    const UsdStageSpace &space,
    const Mat4f &usd_world) noexcept {
    return multiply_mat4(usd_stage_to_core_matrix(space), usd_world);
}

Mat4f usd_camera_transform_to_core(
    const UsdStageSpace &space,
    const Mat4f &usd_world) noexcept {
    Mat4f m = usd_transform_to_core(space, usd_world);
    const Vec3f cx = normalize_or_default(
        {m.elements[0u], m.elements[1u], m.elements[2u]}, {1.0f, 0.0f, 0.0f});
    const Vec3f cy = normalize_or_default(
        {m.elements[4u], m.elements[5u], m.elements[6u]}, {0.0f, 0.0f, 1.0f});
    const Vec3f cz = normalize_or_default(
        {m.elements[8u], m.elements[9u], m.elements[10u]}, {0.0f, -1.0f, 0.0f});
    m.elements[0u] = cx.x;
    m.elements[1u] = cx.y;
    m.elements[2u] = cx.z;
    m.elements[4u] = cy.x;
    m.elements[5u] = cy.y;
    m.elements[6u] = cy.z;
    m.elements[8u] = cz.x;
    m.elements[9u] = cz.y;
    m.elements[10u] = cz.z;
    return m;
}

UsdLightCoreTransform usd_light_transform_to_core(
    const UsdStageSpace &space,
    const Mat4f &usd_world) noexcept {
    Mat4f m = usd_transform_to_core(space, usd_world);
    const Vec3f col0{m.elements[0u], m.elements[1u], m.elements[2u]};
    const Vec3f col1{m.elements[4u], m.elements[5u], m.elements[6u]};
    const Vec3f col2{m.elements[8u], m.elements[9u], m.elements[10u]};
    const float sx = std::max(vec3_length(col0), 1.0e-6f);
    const float sy = std::max(vec3_length(col1), 1.0e-6f);
    const float sz = std::max(vec3_length(col2), 1.0e-6f);
    const Vec3f nx = normalize_or_default(col0, {1.0f, 0.0f, 0.0f});
    const Vec3f ny = normalize_or_default(col1, {0.0f, 1.0f, 0.0f});
    const Vec3f nz = normalize_or_default(col2, {0.0f, 0.0f, 1.0f});
    m.elements[0u] = nx.x;
    m.elements[1u] = nx.y;
    m.elements[2u] = nx.z;
    m.elements[4u] = ny.x;
    m.elements[5u] = ny.y;
    m.elements[6u] = ny.z;
    m.elements[8u] = nz.x;
    m.elements[9u] = nz.y;
    m.elements[10u] = nz.z;
    return {.transform = m, .scale = {sx, sy, sz}};
}

}// namespace psycles::adapter::usd
