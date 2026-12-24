/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/contract/scene.h>

#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace psycles::frontend_usd {

/// Read a scalar float grid (`Tree_float_5_4_3`) from a binary OpenVDB (.vdb)
/// file (supporting uncompressed, active-mask, and Blosc1/LZ4 compressed files)
/// and resample it into a dense core-space axis-aligned `VolumeGridDesc`
/// (`VolumeGridFormat::dense_float32`) ready for Cycles SVM `ATTR_ELEMENT_VOXEL`
/// trilinear lookup.
///
/// @param vdb_path               Path to `.vdb` file on disk.
/// @param desired_field_name     Grid name to load (e.g., `"density"`); if
///                               empty, the first float grid in the file is used.
/// @param local_to_core_world    4x4 column-major transform mapping OpenVDB
///                               world coordinates (in stage units, e.g., inches)
///                               plus prim transform into Psycles core Z-up
///                               meters (applied after the grid's internal map).
/// @param meters_per_unit        Stage linear unit in meters (e.g., 0.0254).
///                               Scalar density values stored per stage unit
///                               are scaled by `1.0f / meters_per_unit`.
/// @param max_dim                Maximum dense voxel dimension along any axis.
///                               Zero preserves the source lattice and requires
///                               an axis-aligned transform up to sign/permutation.
/// @param out_grid               Populated `VolumeGridDesc` on success.
/// @param out_active_voxel_count Optional output count of active voxels + active
///                               tile voxels decoded from the tree.
/// @param out_max_density_per_m  Optional peak resampled density (in 1/meters).
/// @param out_diagnostic         Optional error/diagnostic message on failure.
[[nodiscard]] bool read_openvdb_dense_float32(
    const std::filesystem::path &vdb_path,
    std::string_view desired_field_name,
    const Mat4f &local_to_core_world,
    float meters_per_unit,
    std::uint32_t max_dim,
    contract::VolumeGridDesc &out_grid,
    std::uint64_t *out_active_voxel_count = nullptr,
    float *out_max_density_per_m = nullptr,
    std::string *out_diagnostic = nullptr);

} // namespace psycles::frontend_usd
