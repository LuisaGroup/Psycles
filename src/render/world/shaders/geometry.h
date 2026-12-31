#pragma once

#include "../../shaders/context/scene_image.h"

#include <psycles/compiler/svm/geometry_scene.h>
#include <psycles/compiler/svm/object_scene.h>
#include <psycles/compiler/svm/scene.h>

#include <map>
#include <span>

namespace psycles::render::detail {

struct GeometryUpload;
struct InstanceIntersectionPlan;

// Build after displacement has finalized `mesh_uploads`. The source object
// domain determines geometry order, shader request vectors are merged with
// Cycles' first-insertion-wins set algebra, and all typed arrays are committed
// only if every interval and source relation is valid.
[[nodiscard]] GeometrySceneImage build_geometry_scene_image(
    const scene::SceneSnapshot &snapshot,
    const compiler::svm::CompiledShaderTable &compilation,
    const std::map<scene::MaterialId, std::uint32_t>
        &material_shader_indices,
    const compiler::svm::ObjectIdentityPlan &object_identities,
    std::span<const InstanceIntersectionPlan> intersection_plans,
    std::span<const GeometryUpload> mesh_uploads,
    const std::map<scene::GeometryId, std::uint32_t>
        &resource_geometry_indices,
    const std::map<scene::GeometryId, std::uint32_t>
        &triangle_primitive_offsets,
    const std::map<scene::GeometryId, std::uint32_t>
        &curve_primitive_offsets,
    std::span<GeometryUpload> release_uploads = {},
    scene::SceneSnapshot *mutable_snapshot = nullptr);

} // namespace psycles::render::detail
