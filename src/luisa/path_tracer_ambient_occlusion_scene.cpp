#include "path_tracer_ambient_occlusion_scene.h"
#include "../render/schedule/memory/ooc/accel_cache.h"

#include <psycles/compiler/cycles_svm_node_types.h>

#include <array>
#include <span>

namespace psycles::luisa_backend::detail {

namespace {

[[nodiscard]] bool block_has_local_raytrace(
    std::span<const std::uint32_t> words,
    const compiler::cycles_svm::SvmBlockIr &block,
    bool include_bevel) noexcept {
  for (const auto &op : block) {
    if (op.is_conditional) {
      if (block_has_local_raytrace(words, op.children, include_bevel)) {
        return true;
      }
      continue;
    }
    if (include_bevel &&
        op.instruction.opcode == compiler::cycles_svm::NODE_BEVEL) {
      return true;
    }
    if (op.instruction.opcode == compiler::cycles_svm::NODE_AMBIENT_OCCLUSION) {
      const auto flags_word_index =
          static_cast<std::size_t>(op.instruction.payload_offset) + 4u;
      if (flags_word_index >= words.size()) {
        return true;
      }
      const auto flags = words[flags_word_index] & 0xffu;
      if ((flags & compiler::cycles_svm::NODE_AO_ONLY_LOCAL) != 0u) {
        return true;
      }
    }
  }
  return false;
}

} // namespace

AmbientOcclusionSceneComponent::AmbientOcclusionSceneComponent(
    const compiler::cycles_svm::CompiledShaderTable &compilation,
    std::uint32_t triangle_instance_count) noexcept {
    const auto &table = compilation.table;
    const bool uses_bevel =
        table.valid &&
        table.node_types_used[compiler::cycles_svm::NODE_BEVEL];
    _plan.enabled =
        table.valid &&
        (table.node_types_used[compiler::cycles_svm::NODE_AMBIENT_OCCLUSION] ||
         uses_bevel);
    _plan.triangle_instance_count = triangle_instance_count;
    if (_plan.enabled) {
        if (!table.ir.valid || uses_bevel) {
            _plan.local_requested = true;
        } else {
            const auto words = std::span<const std::uint32_t>{table.words};
            for (const auto &shader : table.ir.shaders) {
                if (block_has_local_raytrace(
                        words,
                        shader.routine_for(
                            compiler::cycles_svm::SHADER_TYPE_SURFACE),
                        false)) {
                    _plan.local_requested = true;
                    break;
                }
            }
        }
    }
}

std::set<contract::MaterialId>
AmbientOcclusionSceneComponent::collect_local_raytrace_materials(
    const CyclesSvmRuntime &svm,
    const std::set<contract::MaterialId> &surface_materials) const {
    std::set<contract::MaterialId> result;
    if (!_plan.local_enabled()) {
        return result;
    }
    const auto &table = svm.compilation.table;
    const auto &metadata = svm.compilation.shader_metadata;
    const std::span<const std::uint32_t> words{table.words};
    for (const auto material_id : surface_materials) {
        const auto shader_it = svm.material_shader_indices.find(material_id);
        if (shader_it == svm.material_shader_indices.end() ||
            shader_it->second >= metadata.size()) {
            continue;
        }
        const auto shader_index = shader_it->second;
        if (!metadata[shader_index].has_surface_raytrace) {
            continue;
        }
        if (table.ir.valid && shader_index < table.ir.shaders.size()) {
            const auto &routine =
                table.ir.shaders[shader_index].routine_for(
                    compiler::cycles_svm::SHADER_TYPE_SURFACE);
            if (block_has_local_raytrace(words, routine, true)) {
                result.emplace(material_id);
            }
        } else {
            result.emplace(material_id);
        }
    }
    return result;
}

void AmbientOcclusionSceneComponent::initialize(
    const std::shared_ptr<LuisaSceneData> &scene,
    bool dynamic_tlas) const {
    scene->has_ambient_occlusion = _plan.enabled;
    scene->has_local_ambient_occlusion = _plan.local_requested;
    if (_plan.enabled) {
        scene->ambient_occlusion_distance_buffer.emplace(
            scene->device.create_buffer<float>(1u));
    }
    if (_plan.local_enabled()) {
        LUISA_INFO(
            "Psycles Only Local AO domain: triangle_instances={}.",
            _plan.triangle_instance_count);
        scene->ambient_occlusion_local_accel.emplace(
            scene->device.create_accel(dynamic_tlas
                                           ? (scene->ooc_accel_cache
                                                  ? ooc_dynamic_tlas_accel_option()
                                                  : dynamic_tlas_accel_option())
                                           : static_scene_accel_option()));
    }
}

void AmbientOcclusionSceneComponent::upload_distance(
    Stream &stream,
    const std::shared_ptr<LuisaSceneData> &scene,
    float distance) const {
    if (!_plan.enabled) {
        return;
    }
    LUISA_ASSERT(
        scene->ambient_occlusion_distance_buffer,
        "AO distance buffer was not initialized.");
    const std::array values{distance};
    stream << scene->ambient_occlusion_distance_buffer->copy_from(
        luisa::span{values});
}

void AmbientOcclusionSceneComponent::append_triangle_instance(
    const std::shared_ptr<LuisaSceneData> &scene,
    std::uint32_t primary_instance,
    std::uint32_t geometry_index,
    const Mat4f &transform) const {
    if (!_plan.local_enabled()) {
        return;
    }
    LUISA_ASSERT(
        scene->ambient_occlusion_local_accel &&
            geometry_index < scene->geometries.size(),
        "Invalid Only Local AO scene plan.");
    const auto ao_index =
        static_cast<std::uint32_t>(scene->ambient_occlusion_local_accel->size());
    if (scene->ooc_accel_cache) {
        scene->ooc_accel_cache->register_ao_local_instance(geometry_index,
                                                            ao_index);
        if (scene->ooc_accel_cache->is_geometry_resident_host(geometry_index)) {
            scene->ambient_occlusion_local_accel->emplace_back(
                scene->geometries[geometry_index].mesh,
                to_luisa(transform),
                std::uint8_t{0xffu},
                false,
                primary_instance);
        } else {
            scene->ambient_occlusion_local_accel->emplace_back(
                scene->ooc_accel_cache->proxy_primitive(geometry_index),
                to_luisa(transform),
                std::uint8_t{0x00u},
                primary_instance);
        }
        return;
    }
    scene->ambient_occlusion_local_accel->emplace_back(
        scene->geometries[geometry_index].mesh,
        to_luisa(transform),
        std::uint8_t{0xffu},
        false,
        primary_instance);
}

}// namespace psycles::luisa_backend::detail
