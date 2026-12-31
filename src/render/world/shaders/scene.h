#pragma once

#include "../scene_data.h"

#include <memory>
#include <string>

namespace psycles::render::detail {

struct InstanceIntersectionPlan;

// Checked lookup in the compiled Cycles used-shader domain. Missing native
// state is an invalid scene, never permission to consult the legacy cache.
[[nodiscard]] const compiler::svm::ShaderCompileMetadata &
material_metadata(const SceneData &scene,
                             scene::MaterialId material);

// Adapt native KernelShader flags to the existing geometry binding ABI.
// Storage addresses remain renderer-owned; all shader semantics come from
// the same table that will be uploaded for native SVM execution.
[[nodiscard]] MaterialBinding make_material_binding(
    const SceneData &scene, scene::MaterialId material,
    std::uint32_t surface_tag, std::uint32_t parameter_block,
    std::uint32_t material_identity);

// Compile the snapshot's Cycles used-shader domain directly from validated
// source graphs. A retained legacy MaterialLibrary is neither a prerequisite
// nor an authority for any shader image produced by this transaction.
[[nodiscard]] std::unique_ptr<ShaderRuntime>
build_shader_runtime(const std::shared_ptr<SceneData> &scene,
                         const scene::SceneSnapshot &snapshot,
                         std::string &diagnostic,
                         bool enable_texture_derivatives = false);

void upload_shader_runtime(Stream &stream,
                               ShaderRuntime &runtime) noexcept;

// Completes geometry- and object-owned DeviceScene images only after mesh
// displacement has finalized the source uploads. A false result leaves both
// runtime pointers null, so no caller can observe a partially finalized table.
[[nodiscard]] bool finalize_shader_scene(
    const std::shared_ptr<SceneData> &scene,
    const scene::SceneSnapshot &snapshot,
    std::span<const InstanceIntersectionPlan> intersection_plans,
    std::span<const GeometryUpload> mesh_uploads,
    const std::map<scene::GeometryId, std::uint32_t>
        &resource_geometry_indices,
    const std::map<scene::GeometryId, std::uint32_t>
        &triangle_primitive_offsets,
    const std::map<scene::GeometryId, std::uint32_t>
        &curve_primitive_offsets,
    std::string &diagnostic,
    std::span<GeometryUpload> release_uploads = {},
    scene::SceneSnapshot *mutable_snapshot = nullptr);

void upload_shader_scene(Stream &stream,
                                     ShaderRuntime &runtime) noexcept;

void reset_shader_scene(ShaderRuntime &runtime) noexcept;

} // namespace psycles::render::detail
