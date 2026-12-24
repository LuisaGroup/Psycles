#include "shader_scene.h"

#include "../shaders/context/scene_image.h"
#include "geometry/attribute_packing.h"
#include "../schedule/memory/geometry_residency_plan.h"
#include "../schedule/memory/persistent_mesh_budget.h"
#include "geometry/indexed_quads.h"
#include "geometry/triangle_packing.h"
#include "../schedule/memory/vram_residency_planner.h"
#include "../schedule/memory/ooc/accel_cache.h"
#include "../shaders/context/geometry_services.h"
#include "../shaders/context/object.h"
#include "geometry.h"

#include <psycles/compiler/graph/shader_program.h>
#include <psycles/compiler/lowering/translator.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/platform/device_execution.h>

#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/device_memory_info.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

[[nodiscard]] std::uint32_t material_shader_index(
    const LuisaSceneData &scene, contract::MaterialId material) {
  if (!scene.cycles_svm || !scene.cycles_svm->compilation.table.valid) {
    throw std::invalid_argument{"native material metadata has no compiled "
                                "Cycles shader table"};
  }
  const auto index = scene.cycles_svm->material_shader_indices.find(material);
  if (index == scene.cycles_svm->material_shader_indices.end()) {
    throw std::invalid_argument{
        "native material metadata references unavailable material " +
        std::to_string(material.value)};
  }
  return index->second;
}

[[nodiscard]] constexpr std::size_t
device_scene_extent(std::size_t semantic_extent) noexcept {
  // Luisa buffers cannot represent a zero allocation. The one-element device
  // sentinel is outside every validated Cycles address domain; the exact host
  // image deliberately remains empty.
  return std::max<std::size_t>(semantic_extent, 1u);
}

template<typename T>
[[nodiscard]] std::uint64_t geometry_bytes(const std::vector<T> &source) noexcept {
  return source.size() * sizeof(T);
}

constexpr std::uint64_t kMaxQueuedSvmCopyBytes = 256ull * 1024ull * 1024ull;

template<typename T, typename Source>
void upload_device_scene_array(Stream &stream, Buffer<T> &destination,
                               const Source &source,
                               std::uint64_t &queued_bytes) noexcept {
  if (source.empty()) {
    // Upload commands may outlive this host function. Static storage makes the
    // unreachable sentinel's lifetime independent of stream synchronization.
    static const std::array<T, 1u> zero{};
    stream << destination.copy_from(luisa::span{zero});
    queued_bytes += sizeof(T);
    if (queued_bytes >= kMaxQueuedSvmCopyBytes) {
      stream << synchronize();
      queued_bytes = 0ull;
    }
    return;
  }
  const std::size_t elem_size = sizeof(T);
  const std::size_t total_bytes = source.size() * elem_size;
  if (total_bytes <= kMaxQueuedSvmCopyBytes) {
    stream << destination.copy_from(luisa::span{source});
    queued_bytes += static_cast<std::uint64_t>(total_bytes);
    if (queued_bytes >= kMaxQueuedSvmCopyBytes) {
      stream << synchronize();
      queued_bytes = 0ull;
    }
    return;
  }
  if (queued_bytes > 0ull) {
    stream << synchronize();
    queued_bytes = 0ull;
  }
  const std::size_t max_piece_elems = std::max<std::size_t>(
      1u, static_cast<std::size_t>(kMaxQueuedSvmCopyBytes / elem_size));
  for (std::size_t off = 0u; off < source.size(); off += max_piece_elems) {
    const std::size_t cnt = std::min(max_piece_elems, source.size() - off);
    stream << destination.view(off, cnt).copy_from(
                  static_cast<const void *>(source.data() + off))
           << synchronize();
  }
}

[[nodiscard]] bool material_uses_particle(
    const CyclesSvmRuntime &runtime,
    contract::MaterialId material,
    bool &uses_particle,
    std::string &diagnostic) {
  const auto shader = runtime.material_shader_indices.find(material);
  if (shader == runtime.material_shader_indices.end() ||
      shader->second >= runtime.compilation.shader_attribute_ids_used.size()) {
    diagnostic = "Cycles particle demand references unavailable material " +
                 std::to_string(material.value);
    return false;
  }
  const auto &attributes =
      runtime.compilation.shader_attribute_ids_used[shader->second];
  uses_particle = std::ranges::binary_search(
      attributes,
      static_cast<std::uint64_t>(compiler::cycles_svm::ATTR_STD_PARTICLE));
  return true;
}

[[nodiscard]] bool geometry_uses_particle(
    const CyclesSvmRuntime &runtime,
    const contract::SceneSnapshot &snapshot,
    const contract::InstanceDesc &instance,
    bool &uses_particle,
    std::string &diagnostic) {
  uses_particle = false;
  const std::vector<contract::MaterialId> *materials = nullptr;
  if (const auto mesh = snapshot.geometries.find(instance.geometry);
      mesh != snapshot.geometries.end()) {
    materials = &mesh->second.material_slots;
  } else if (const auto curves =
                 snapshot.curve_geometries.find(instance.geometry);
             curves != snapshot.curve_geometries.end()) {
    materials = &curves->second.material_slots;
  } else {
    diagnostic = "Cycles particle demand references unavailable geometry " +
                 std::to_string(instance.geometry.value);
    return false;
  }

  const auto include = [&](contract::MaterialId material) {
    bool shader_uses_particle = false;
    if (!material_uses_particle(runtime, material, shader_uses_particle,
                                diagnostic)) {
      return false;
    }
    uses_particle |= shader_uses_particle;
    return true;
  };
  for (const auto material : *materials) {
    if (!include(material)) {
      return false;
    }
  }
  for (const auto material : instance.material_overrides) {
    if (!include(material)) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool build_particle_table(
    CyclesSvmRuntime &runtime,
    const contract::SceneSnapshot &snapshot,
    std::string &diagnostic) {
  std::vector<compiler::cycles_svm::ParticleTableObject> objects;
  objects.reserve(snapshot.instances.size() + snapshot.lights.size() + 1u);
  for (const auto &[instance_id, instance] : snapshot.instances) {
    bool needs_particle = false;
    if (!geometry_uses_particle(runtime, snapshot, instance, needs_particle,
                                diagnostic)) {
      return false;
    }
    objects.emplace_back(compiler::cycles_svm::ParticleTableObject{
        .object_index = runtime.object_identities.instance_indices.at(
            instance_id),
        .needs_particle = needs_particle,
        .source = contract::cycles_particle_source_of(instance)});
  }
  for (const auto &[light_id, light] : snapshot.lights) {
    bool needs_particle = false;
    if (light.shader &&
        !material_uses_particle(runtime, *light.shader, needs_particle,
                                diagnostic)) {
      return false;
    }
    objects.emplace_back(compiler::cycles_svm::ParticleTableObject{
        .object_index =
            runtime.object_identities.light_indices.at(light_id),
        .needs_particle = needs_particle,
        .source = contract::cycles_particle_source_of(light)});
  }
  if (runtime.object_identities.background_index) {
    objects.emplace_back(compiler::cycles_svm::ParticleTableObject{
        .object_index = *runtime.object_identities.background_index,
        .needs_particle = false,
        .source = std::nullopt});
  }
  runtime.particles = compiler::cycles_svm::pack_particle_table(objects);
  if (!runtime.particles.valid) {
    diagnostic = runtime.particles.diagnostic;
    return false;
  }
  runtime.particle_records.reserve(runtime.particles.particles.size());
  for (const auto &particle : runtime.particles.particles) {
    runtime.particle_records.emplace_back(make_cycles_svm_particle(particle));
  }
  return true;
}

// A straight shadow ray through this switch is a distinct path. The
// forward sampler cannot generate the same transparent skip when all
// closures on the non-shadow branch have zero transparency. Be conservative
// about dynamic alpha, custom closures and ordinary alpha cutouts.
[[nodiscard]] bool has_shadow_only_skip(const contract::ShaderGraph &graph) {
  namespace node = compiler::node_type;
  const auto &root = graph.root(contract::ShaderDomain::surface);
  const auto *mix = root ? graph.find(root->node) : nullptr;
  if (!mix || mix->type != node::mix_closure) { return false; }
  const auto source = [](const contract::ShaderNode &n, std::string_view key)
      -> const contract::OutputRef * {
    const auto it = n.inputs.find(key);
    return it != n.inputs.end() && it->second.source ? &*it->second.source : nullptr;
  };
  const auto *factor = source(*mix, "Factor");
  if (!factor || factor->socket != "IsShadowRay") { return false; }
  const auto *path = graph.find(factor->node);
  const auto *shadow = source(*mix, "B");
  const auto *forward = source(*mix, "A");
  const auto *skip = shadow ? graph.find(shadow->node) : nullptr;
  if (!path || path->type != node::light_path || !skip ||
      skip->type != node::transparent_bsdf || !forward) { return false; }
  std::vector<contract::NodeId> pending{forward->node};
  std::set<contract::NodeId> visited;
  while (!pending.empty()) {
    const auto id = pending.back();
    pending.pop_back();
    if (!visited.insert(id).second) { continue; }
    const auto *n = graph.find(id);
    if (!n) { return false; }
    if (n->type == node::principled_bsdf) {
      if (const auto it = n->inputs.find("Alpha"); it != n->inputs.end()) {
        if (it->second.source) { return false; }
        if (it->second.value) {
          const auto *alpha = std::get_if<float>(&it->second.value->value);
          if (!alpha || *alpha != 1.f) { return false; }
        }
      }
    } else if (n->type == node::mix_closure || n->type == node::add_closure) {
      for (const auto key : {"A", "B"}) {
        const auto *child = source(*n, key);
        if (!child) { return false; }
        pending.push_back(child->node);
      }
    } else if (n->type != node::glass_bsdf && n->type != node::refraction_bsdf &&
               n->type != node::diffuse_bsdf && n->type != node::translucent_bsdf &&
               n->type != node::glossy_bsdf && n->type != node::metallic_bsdf) {
      return false;
    }
  }
  return true;
}


} // namespace

Var<CyclesSvmObjectRuntime::Record>
CyclesSvmObjectRuntime::read_object(Expr<luisa::uint> index) const noexcept {
  return with_object(index, [](const Buffer<Record> &buffer, Expr<luisa::uint> local) {
    return buffer->read(local);
  });
}

void CyclesSvmObjectRuntime::upload_objects(
    Stream &stream, std::uint64_t &queued_bytes) noexcept {
  if (additional_object_buffers.empty()) {
    upload_device_scene_array(stream, object_buffer, image.objects, queued_bytes);
    return;
  }
  auto records = luisa::span{image.objects};
  auto copy = [&](Buffer<Record> &buffer) {
    upload_device_scene_array(stream, buffer, records.first(buffer.size()), queued_bytes);
    records = records.subspan(buffer.size());
  };
  copy(object_buffer);
  for (auto &part : additional_object_buffers) { copy(part); }
  LUISA_ASSERT(records.empty(), "Incomplete Cycles object upload.");
}

void CyclesSvmObjectRuntime::update_objects(Stream &stream) noexcept {
  std::uint64_t queued = 0u;
  upload_objects(stream, queued);
  upload_device_scene_array(stream, object_flag_buffer, image.object_flags, queued);
}

const compiler::cycles_svm::ShaderCompileMetadata &
cycles_svm_material_metadata(const LuisaSceneData &scene,
                             contract::MaterialId material) {
  const auto index = material_shader_index(scene, material);
  return scene.cycles_svm->compilation.shader_metadata.at(index);
}

MaterialBinding make_cycles_svm_material_binding(
    const LuisaSceneData &scene, contract::MaterialId material,
    std::uint32_t surface_tag, std::uint32_t parameter_block,
    std::uint32_t material_identity) {
  namespace svm = compiler::cycles_svm;
  const auto index = material_shader_index(scene, material);
  const auto &shader = scene.cycles_svm->compilation.kernel_shaders.at(index);
  const auto flags = static_cast<std::uint32_t>(shader.flags);
  const auto front = (flags & svm::SD_MIS_FRONT) != 0u;
  const auto back = (flags & svm::SD_MIS_BACK) != 0u;
  return MaterialBinding{
      .surface_tag = surface_tag,
      .parameter_block = parameter_block,
      .cycles_shader_index = index,
      .material_identity = material_identity,
      .flags =
          ((flags & svm::SD_HAS_VOLUME) ? material_flag_has_volume : 0u) |
          ((flags & svm::SD_HAS_EMISSION) ? material_flag_may_emit : 0u) |
          ((flags & svm::SD_HAS_CONSTANT_EMISSION)
               ? material_flag_constant_emission : 0u) |
          ((flags & svm::SD_USE_BUMP_MAP_CORRECTION)
               ? material_flag_use_bump_map_correction : 0u) |
          ((flags & svm::SD_HAS_BSSRDF_BUMP)
               ? material_flag_has_bssrdf_bump : 0u) |
          ((flags & svm::SD_HAS_TRANSPARENT_SHADOW)
               ? material_flag_has_transparent_shadow : 0u),
      .emission_sampling = front && back ? contract::EmissionSampling::front_back
                           : front ? contract::EmissionSampling::front
                           : back ? contract::EmissionSampling::back
                                  : contract::EmissionSampling::none,
      .volume_sampling = (flags & svm::SD_VOLUME_MIS)
                             ? contract::VolumeSampling::multiple_importance
                         : (flags & svm::SD_VOLUME_EQUIANGULAR)
                             ? contract::VolumeSampling::equiangular
                             : contract::VolumeSampling::distance};
}

std::unique_ptr<CyclesSvmRuntime>
build_cycles_svm_runtime(const std::shared_ptr<LuisaSceneData> &scene,
                         const contract::SceneSnapshot &snapshot,
                         std::string &diagnostic,
                         bool enable_texture_derivatives) {
  diagnostic.clear();
  auto runtime = std::make_unique<CyclesSvmRuntime>();
  runtime->object_identities =
      compiler::cycles_svm::plan_object_identities(snapshot);
  if (!runtime->object_identities.valid) {
    diagnostic = runtime->object_identities.diagnostic;
    return nullptr;
  }

  const auto shader_materials =
      collect_cycles_svm_shader_materials(snapshot);
  // The native compiler consumes the current validated source graph, not a
  // SurfaceProgram or a retained legacy material cache. Requiring legacy
  // lowering here both narrows Cycles' node domain (for example NODE_CAMERA)
  // and lets a same-id cached graph override a newer scene snapshot.
  const compiler::ShaderCompiler shader_compiler{
      compiler::make_core_node_registry()};
  std::map<contract::MaterialId, std::shared_ptr<const compiler::ShaderProgram>>
      shader_programs;
  for (const auto material : shader_materials) {
    const auto source = snapshot.materials.find(material);
    if (source == snapshot.materials.end()) {
      diagnostic = "Cycles used-shader domain references unavailable material " +
                   std::to_string(material.value);
      return nullptr;
    }
    auto shader = shader_compiler.compile(source->second.shader);
    if (!shader.ok()) {
      diagnostic = "Cycles used-shader material " +
                   std::to_string(material.value) + ": " +
                   (shader.diagnostics.empty()
                        ? "source graph validation failed"
                        : shader.diagnostics.front().message);
      return nullptr;
    }
    shader_programs.emplace(material, std::move(shader.program));
  }

  std::set<std::uint32_t> occupied_indices;
  auto maximum_source_index = std::uint32_t{};
  auto has_source_index = false;
  for (const auto material_id : shader_materials) {
    const auto &source = snapshot.materials.at(material_id);
    if (const auto src_idx = contract::cycles_shader_index_of(source)) {
      occupied_indices.emplace(*src_idx);
      maximum_source_index = std::max(maximum_source_index, *src_idx);
      has_source_index = true;
    }
  }

  auto next_authored_index =
      has_source_index ? static_cast<std::uint64_t>(maximum_source_index) + 1u
                       : std::uint64_t{};
  for (const auto material_id : shader_materials) {
    const auto &source = snapshot.materials.at(material_id);
    auto shader_index = contract::cycles_shader_index_of(source);
    if (!shader_index) {
      while (next_authored_index <= std::numeric_limits<std::uint32_t>::max() &&
             occupied_indices.contains(
                 static_cast<std::uint32_t>(next_authored_index))) {
        ++next_authored_index;
      }
      if (next_authored_index > std::numeric_limits<std::uint32_t>::max()) {
        diagnostic =
            "renderer-authored Cycles shader identity overflows uint32";
        return nullptr;
      }
      shader_index = static_cast<std::uint32_t>(next_authored_index++);
      occupied_indices.emplace(*shader_index);
    }
    runtime->material_shader_indices.emplace(material_id, *shader_index);
  }

  std::vector<std::pair<std::uint32_t, contract::MaterialId>>
      shader_compile_order;
  shader_compile_order.reserve(shader_materials.size());
  for (const auto material : shader_materials) {
    shader_compile_order.emplace_back(
        runtime->material_shader_indices.at(material), material);
  }
  std::ranges::sort(shader_compile_order);

  std::vector<compiler::cycles_svm::ShaderTableCompileUnit> units;
  units.reserve(shader_compile_order.size());
  for (const auto [shader_index, material_id] : shader_compile_order) {
    const auto &source = snapshot.materials.at(material_id);
    units.emplace_back(compiler::cycles_svm::ShaderTableCompileUnit{
        .shader_index = shader_index,
        .shader = shader_programs.at(material_id).get(),
        .context = {.background = snapshot.world_shader == material_id,
                    .displacement_method = source.displacement_method,
                    .enable_texture_derivatives = enable_texture_derivatives,
                    .color_space = snapshot.shader_color_space},
        .kernel = {.name = source.name,
                   .use_transparent_shadow =
                       source.use_transparent_shadow,
                   .use_bump_map_correction =
                       source.use_bump_map_correction,
                   .emission_sampling = source.emission_sampling,
                   .volume_sampling = source.volume_sampling,
                   .volume_interpolation = source.volume_interpolation,
                   .pass_id = contract::cycles_pass_id_of(source)}});
  }

  runtime->compilation = compiler::cycles_svm::compile_shader_table(units);
  if (!runtime->compilation.table.valid) {
    diagnostic = runtime->compilation.table.diagnostic;
    return nullptr;
  }
  if (const auto error = cycles_svm::device_shader_error(runtime->compilation.table);
      !error.empty()) {
    diagnostic = error;
    return nullptr;
  }
  runtime->kernel_features =
      runtime->compilation.kernel_features |
      compiler::cycles_svm::kernel_feature_path_tracing;
  if (!build_particle_table(*runtime, snapshot, diagnostic)) {
    return nullptr;
  }
  if (!runtime->compilation.table.words.empty()) {
    runtime->word_buffer.emplace(scene->device.create_buffer<luisa::uint>(
        runtime->compilation.table.words.size()));
  }
  if (!runtime->compilation.kernel_shaders.empty()) {
    runtime->kernel_shader_buffer.emplace(
        scene->device.create_buffer<compiler::cycles_svm::KernelShader>(
            runtime->compilation.kernel_shaders.size()));
  }
  if (!runtime->compilation.ies.empty()) {
    runtime->ies_buffer.emplace(
        scene->device.create_buffer<float>(runtime->compilation.ies.size()));
  }
  auto next_native_texture_slot = std::uint64_t{1u};
  for (const auto &[image_id, image] : snapshot.images) {
    static_cast<void>(image);
    if (image_id.value > std::numeric_limits<std::uint32_t>::max()) {
      diagnostic = "scene image identity exceeds the 32-bit Luisa bindless "
                   "address space";
      return nullptr;
    }
    next_native_texture_slot =
        std::max(next_native_texture_slot, image_id.value + 1u);
  }
  if (!runtime->udim.expand(snapshot.images, runtime->compilation.images,
                            next_native_texture_slot, diagnostic)) {
    return nullptr;
  }
  if (!runtime->udim.lookup.empty()) {
    runtime->udim_lookup.emplace(scene->device.create_buffer<luisa::uint2>(
        runtime->udim.lookup.size()));
  }
  runtime->image_bindings.reserve(runtime->compilation.images.size());
  for (const auto &binding : runtime->compilation.images) {
    if (next_native_texture_slot >
        std::numeric_limits<std::uint32_t>::max()) {
      diagnostic = "Cycles image descriptors exhaust the 32-bit Luisa "
                   "bindless address space";
      return nullptr;
    }
    const auto texture_slot =
        static_cast<std::uint32_t>(next_native_texture_slot++);
    if (binding.nishita) {
      runtime->nishita_images.emplace_back(
          CyclesSvmNishitaImageRuntime{.parameters = *binding.nishita,
                                      .texture_slot = texture_slot});
      runtime->image_bindings.emplace_back(make_cycles_svm_image_binding(
          texture_slot, binding.interpolation, binding.extension));
      continue;
    }
    if (binding.resource_id > std::numeric_limits<std::uint32_t>::max()) {
      diagnostic = "Cycles SVM image resource identity exceeds the 32-bit "
                   "Luisa bindless address space";
      return nullptr;
    }
    const contract::ImageId image_id{binding.resource_id};
    const auto tile = runtime->udim.physical.find(image_id);
    const bool is_tile = tile != runtime->udim.physical.end();
    if (!is_tile && !snapshot.images.contains(image_id)) {
      if (binding.resource_id == 0u) {
        runtime->image_bindings.emplace_back(make_cycles_svm_image_binding(
            texture_slot, binding.interpolation, binding.extension, true));
        continue;
      }
      diagnostic = "Cycles SVM image handle references unavailable scene "
                   "resource " +
                   std::to_string(binding.resource_id);
      return nullptr;
    }
    runtime->image_bindings.emplace_back(make_cycles_svm_image_binding(
        texture_slot, binding.interpolation, binding.extension,
        is_tile ? tile->second.image.load_failed : snapshot.images.at(image_id).load_failed));
  }
  if (!runtime->image_bindings.empty()) {
    runtime->image_binding_buffer.emplace(
        scene->device.create_buffer<CyclesSvmImageBindingGpu>(
            runtime->image_bindings.size()));
  }
  // Cycles always materializes dummy particle entry zero, even when no object
  // has particle data. The formal host packer therefore makes this non-empty.
  runtime->particle_buffer.emplace(
      scene->device.create_buffer<CyclesSvmParticleGpu>(
          runtime->particle_records.size()));
  for (const auto &unit : units) {
    if (unit.kernel.use_transparent_shadow && unit.shader &&
        has_shadow_only_skip(unit.shader->graph())) {
      if (runtime->shadow_only_skip.empty()) {
        runtime->shadow_only_skip.resize(runtime->compilation.kernel_shaders.size());
      }
      runtime->shadow_only_skip.at(unit.shader_index) = 1u;
    }
  }
  if (!runtime->shadow_only_skip.empty()) {
    runtime->shadow_only_skip_buffer.emplace(scene->device.create_buffer<luisa::uint>(
        runtime->shadow_only_skip.size()));
  }
  bool any_dispersive = false;
  for (const auto [shader_index, material_id] : shader_compile_order) {
    static_cast<void>(shader_index);
    if (snapshot.materials.at(material_id).dispersion_abbe > 0.0f) {
      any_dispersive = true;
      break;
    }
  }
  if (any_dispersive && !runtime->compilation.kernel_shaders.empty()) {
    runtime->has_dispersive_materials = true;
    runtime->dispersion_abbe_values.assign(
        runtime->compilation.kernel_shaders.size(), 0.0f);
    for (const auto [shader_index, material_id] : shader_compile_order) {
      if (shader_index < runtime->dispersion_abbe_values.size()) {
        runtime->dispersion_abbe_values[shader_index] =
            std::max(snapshot.materials.at(material_id).dispersion_abbe, 0.0f);
      }
    }
    runtime->dispersion_abbe_buffer.emplace(scene->device.create_buffer<float>(
        runtime->dispersion_abbe_values.size()));
  }
  return runtime;
}

void upload_cycles_svm_runtime(Stream &stream,
                               CyclesSvmRuntime &runtime) noexcept {
  if (runtime.word_buffer) {
    stream << runtime.word_buffer->copy_from(
        luisa::span{runtime.compilation.table.words});
  }
  if (runtime.shadow_only_skip_buffer) {
    stream << runtime.shadow_only_skip_buffer->copy_from(luisa::span{runtime.shadow_only_skip});
  }
  if (runtime.kernel_shader_buffer) {
    stream << runtime.kernel_shader_buffer->copy_from(
        luisa::span{runtime.compilation.kernel_shaders});
  }
  if (runtime.ies_buffer) {
    stream << runtime.ies_buffer->copy_from(
        luisa::span{runtime.compilation.ies});
  }
  if (runtime.udim_lookup) {
    stream << runtime.udim_lookup->copy_from(luisa::span{runtime.udim.lookup});
  }
  if (runtime.image_binding_buffer) {
    stream << runtime.image_binding_buffer->copy_from(
        luisa::span{runtime.image_bindings});
  }
  if (runtime.particle_buffer) {
    stream << runtime.particle_buffer->copy_from(
        luisa::span{runtime.particle_records});
  }
  if (runtime.dispersion_abbe_buffer) {
    stream << runtime.dispersion_abbe_buffer->copy_from(
        luisa::span{runtime.dispersion_abbe_values});
  }
}

bool finalize_cycles_svm_scene_runtime(
    const std::shared_ptr<LuisaSceneData> &scene,
    const contract::SceneSnapshot &snapshot,
    std::span<const CyclesInstanceIntersectionPlan> intersection_plans,
    std::span<const GeometryUpload> mesh_uploads,
    const std::map<contract::GeometryId, std::uint32_t>
        &resource_geometry_indices,
    const std::map<contract::GeometryId, std::uint32_t>
        &triangle_primitive_offsets,
    const std::map<contract::GeometryId, std::uint32_t>
        &curve_primitive_offsets,
    std::string &diagnostic) {
  diagnostic.clear();
  if (!scene || !scene->cycles_svm) {
    diagnostic = "Cycles geometry finalization requires an SVM runtime";
    return false;
  }
  auto &runtime = *scene->cycles_svm;
  if (runtime.geometry || runtime.objects) {
    diagnostic = "Cycles geometry/object runtime was finalized more than once";
    return false;
  }

  auto geometry_image = build_cycles_svm_geometry_scene_image(
      snapshot, runtime.compilation, runtime.material_shader_indices,
      runtime.object_identities, intersection_plans, mesh_uploads,
      resource_geometry_indices, triangle_primitive_offsets,
      curve_primitive_offsets);
  if (!geometry_image.valid) {
    diagnostic = std::move(geometry_image.diagnostic);
    return false;
  }
  // Triangle ids can borrow unused dense space, but vertex ids still
  // use the original high bit to distinguish indexed attribute reads.
  if (scene->indexed_quads &&
      geometry_image.attributes.tri_verts.size() > IndexedQuads::tag) {
    diagnostic = "Dense vertex indices overlap the indexed vertex range";
    return false;
  }
  auto object_image = build_cycles_svm_object_scene_image(
      snapshot, runtime.object_identities, runtime.particles, geometry_image,
      intersection_plans, mesh_uploads, resource_geometry_indices);
  if (!object_image.valid) {
    diagnostic = std::move(object_image.diagnostic);
    return false;
  }

  // Charge the actual physical layout to the normal residency planner.
  if (const auto *packing = std::getenv("PSYCLES_TRIANGLE_PACKING");
      packing && std::strcmp(packing, "1") == 0) {
    const auto count = geometry_image.triangle_vertex_indices.size();
    triangle_packing::Stats stats;
    geometry_image.triangle_pairs = triangle_packing::encode(
        geometry_image.triangle_vertex_indices, geometry_image.triangle_shaders, stats);
    LUISA_INFO("SVM triangle packing: enabled={} triangles={} blocks={} wide={} "
               "relative={} mixed={} index_bytes={} directory_bytes={}",
               geometry_image.triangle_pairs, count, stats.blocks, stats.extended_blocks,
               stats.relative_blocks, stats.mixed_shaders,
               geometry_image.triangle_vertex_indices.size() * sizeof(triangle_packing::Triple),
               geometry_image.triangle_shaders.size() * sizeof(std::uint32_t));
  }
    if (const auto *packing = std::getenv("PSYCLES_SVM_ATTRIBUTE_PACKING");
        packing && std::strcmp(packing, "1") == 0) {
        auto &table = geometry_image.attributes;
        const auto pack = []<typename T>(std::vector<T> &values) {
            const auto count = values.size();
            const bool enabled = attribute_packing::encode(values);
            LUISA_INFO("SVM attribute packing: stride={} enabled={} elements={} raw_bytes={} physical_bytes={}",
                       sizeof(T), enabled, count, count * sizeof(T), values.size() * sizeof(T));
            return enabled;
        };
        geometry_image.packed_float = pack(table.attributes_float);
        geometry_image.packed_float2 = pack(table.attributes_float2);
        geometry_image.packed_float3 = pack(table.attributes_float3);
    }
    const auto &attributes = geometry_image.attributes;
  const char *tier = std::getenv("PSYCLES_OOC_HOST_GEOMETRY");
  const auto backend = scene->device.backend_name();
  const bool requested = scene->ooc_accel_cache && host_geometry_enabled(tier);
  auto *pinned = requested
                     ? scene->device.extension<luisa::compute::PinnedMemoryExt>()
                     : nullptr;
  if (pinned && pinned->device() != scene->device.impl()) { pinned = nullptr; }
  if (requested && !pinned) {
    LUISA_WARNING("Cycles host geometry: backend={} missing matching pinned memory extension", backend);
  }
  std::uint64_t host_backed_bytes = 0ull;
  GeometryResidencyPlan placement{};
  std::uint64_t mapped_tables = 0;
  bool local_keys = false;
  const char *key_policy = std::getenv("PSYCLES_OOC_LOCAL_CURVE_KEYS");
  const bool prefer_keys = !key_policy || std::strcmp(key_policy, "1") == 0;
  const char *keep_local = std::getenv("PSYCLES_OOC_LOCAL_GEOMETRY");
  const bool retain_local = !keep_local || std::strcmp(keep_local, "1") == 0;
  if (pinned) {
    const auto post_hit = post_hit_tables(geometry_image, [](const auto &v) { return geometry_bytes(v); });
    const auto candidate = geometry_bytes(attributes.curve_keys);
    placement.local_bytes = candidate;
    for (const auto bytes : post_hit) { placement.local_bytes += bytes; }
    const auto &stats = scene->ooc_accel_cache->stats();
    const auto blas = stats.total_charged_blas_bytes;
    const bool strict_synthetic_ooc =
        (stats.gpu_budget_bytes > 0ull &&
         stats.gpu_budget_bytes < planner_synthetic_budget_threshold_bytes);
    const auto deficit =
        strict_synthetic_ooc
            ? (blas - std::min(blas, stats.gpu_budget_bytes))
            : 0ull;
    std::uint64_t local{}, host{}, usage{}, budget{};
    // Account for shading buffers even when the archive cache itself fits.
    if (blas) {
      const auto incoming = blas - std::min(blas, stats.resident_blas_bytes);
      const auto raw_cache_remaining = stats.gpu_budget_bytes -
          std::min(stats.gpu_budget_bytes, stats.resident_blas_bytes);
      SteadyBudgetEstimate steady_budget{};
      const auto estimate = [&]() -> std::optional<SceneMemoryPlan> {
        if (execution_policy(scene->device).is_cpu()) {
          return std::nullopt;
        }
        const auto info = scene->device.query<luisa::compute::DeviceMemoryInfo>();
        const auto telemetry = query_planner_budget_telemetry(
            scene->device, scene->ooc_accel_cache->peak_os_budget_bytes(),
            stats.gpu_budget_bytes > 0ull
                ? std::optional{stats.gpu_budget_bytes}
                : std::nullopt);
        steady_budget = compute_steady_local_ceiling(telemetry);
        usage = telemetry.local_usage_bytes.value_or(0ull);
        budget = telemetry.local_budget_bytes.value_or(steady_budget.steady_local_ceiling_bytes);
        local = steady_budget.live_headroom_bytes;
        if (info && info->free_bytes.has_value()) {
          local = std::min(local, *info->free_bytes);
        }
        host = steady_budget.host_svm_credit_bytes;
        if (!pinned || !info || !info->discrete_host_mapping.value_or(0u)) {
          host = 0ull;
        }
        LUISA_INFO("Cycles host geometry: backend={} adapter_luid={:#x} local_usage={} "
                   "local_budget={} steady_ceiling={} local_available={} host_available={} "
                   "health={} reason={}",
                   backend, info ? info->adapter_luid.value_or(0ull) : 0ull,
                   usage, budget, steady_budget.steady_local_ceiling_bytes, local,
                   host, budget_health_name(steady_budget.health),
                   steady_budget.reason);
        // The atlas and existing geometry are already included in usage.
        local -= std::min(local, geometry_bytes(object_image.objects));
        local -= std::min(local, geometry_bytes(object_image.object_flags));
        std::uint64_t local_limit = UINT64_MAX;
        if (const auto *limit = std::getenv("PSYCLES_OOC_LOCAL_GEOMETRY_LIMIT_MIB")) {
          std::uint64_t mib{};
          const auto end = limit + std::strlen(limit);
          const auto result = std::from_chars(limit, end, mib);
          if (result.ec == std::errc{} && result.ptr == end && mib <= (UINT64_MAX >> 20u)) {
            local_limit = mib << 20u;
          } else {
            LUISA_WARNING("Invalid local geometry limit, disabling optional retention");
            local_limit = 0u;
          }
        }
        const std::uint64_t effective_cache_target =
            strict_synthetic_ooc
                ? raw_cache_remaining
                : std::max<std::uint64_t>(
                      raw_cache_remaining,
                      saturating_sub_u64(local, scene->ooc_post_geometry_reserve));
        const auto &ledger = scene->vram_plan.initial_ledger;
        const bool provisional = scene->vram_plan.initialized && !strict_synthetic_ooc &&
                                 steady_budget.health == BudgetHealth::pre_clamp_guarded;
        const auto transient_headroom =
            provisional
                ? saturating_sub_u64(ledger.post_blas_peak_reserve_bytes(),
                                     ledger.post_blas_steady_bytes())
                : 0ull;
        return plan_scene_memory(
            post_hit, candidate,
            SceneMemoryBudget{.available = local, .host = host, .incoming_blas = incoming,
                              .cache_remaining = effective_cache_target,
                              .blas_deficit = deficit,
                              .local_limit = local_limit,
                              .scene_reserve = scene->ooc_post_geometry_reserve,
                              .adaptive_frames = scene->ooc_wavefront_capacity,
                              .frame_bytes = scene->ooc_wavefront_frame_bytes,
                              .transient_headroom = transient_headroom},
            retain_local, prefer_keys);
      };
      auto estimate_now = estimate();
      if (estimate_now) {
        const auto &tables = estimate_now->access.placement;
        const auto room = local - std::min(local, tables.local_bytes);
        // A partial plan can spend optional VRAM only after the paging
        // structures are charged. On a full plan, wait for the independent
        // live check after upload before committing to proxy-free traversal.
        if (!fits_resident_blas(deficit, tables.mapped_bytes, incoming,
                                room, estimate_now->scene_reserve) &&
            scene->ooc_accel_cache->prepare_paging_proxies()) {
          estimate_now = estimate();
        }
      }
      if (estimate_now) {
        const auto &memory = *estimate_now;
        if (scene->ooc_wavefront_capacity) {
          LUISA_INFO("OOC wavefront memory: requested={} capacity={} available={} "
                     "incoming_blas={} cache_remaining={} reserve={} frame_bytes={} local_allowance={}",
                     scene->ooc_wavefront_capacity, memory.frames, local, incoming,
                     raw_cache_remaining, memory.scene_reserve,
                     scene->ooc_wavefront_frame_bytes, memory.local_allowance);
          scene->ooc_wavefront_capacity = memory.frames;
          scene->ooc_post_geometry_reserve = memory.scene_reserve;
          if (scene->vram_plan.initialized) {
            scene->vram_plan.stage_d_inputs.wavefront.steady_bytes =
                static_cast<std::uint64_t>(memory.frames) *
                scene->ooc_wavefront_frame_bytes;
          }
        }
        local = memory.local_allowance;
        const auto &access = memory.access;
        placement = access.placement;
        mapped_tables = access.mapped_tables(post_hit, candidate);
        local_keys = access.keep_candidate_local;
        LUISA_INFO(
            "[ResidencyPlanner] Stage-B SVM placement: health={} reason={} steady_ceiling={} "
            "live_usage={} live_headroom={} post_blas_reserve={} wf_frame_bytes={} wf_frames={} "
            "mapped_bytes={} local_bytes={}",
            budget_health_name(steady_budget.health), steady_budget.reason,
            steady_budget.steady_local_ceiling_bytes, usage, local,
            scene->ooc_post_geometry_reserve, scene->ooc_wavefront_frame_bytes,
            memory.frames, placement.mapped_bytes, placement.local_bytes);
      }
    }
    LUISA_INFO("Cycles geometry placement: retain_local={} threshold={} mapped_bytes={} "
               "local_bytes={} blas_deficit={} local_allowance={} host_allowance={} mapped_tables={:#x}",
               retain_local, placement.host_threshold, placement.mapped_bytes,
               placement.local_bytes, deficit, local, host, mapped_tables);
  }
  std::uint64_t host_backing_credit = 0;
  const auto query_usage = [&](std::uint64_t &usage, std::uint64_t &budget) {
    query_os_local_vram(scene->device, usage, budget);
  };
  const bool trace_allocations = scene->indexed_quads && std::getenv("PSYCLES_VRAM_TRACE");
  const auto is_mapped = mapped_geometry_tables(geometry_image, mapped_tables);
  if (auto budget = PersistentMeshBudget::from_environment()) {
    // Count actual retained resources after archive fallback/release, then
    // the exact set of SVM arrays scheduled for local allocation. This guard
    // also covers unavailable host mapping or depleted host-map credit.
    for (const auto &resource : scene->geometries) {
      const auto charge = [&](const auto &buffer) {
        if (buffer) { budget->charge(buffer.size_bytes()); }
      };
      charge(resource.positions);
      charge(resource.triangles);
      charge(resource.triangle_material_slots);
      charge(resource.triangle_smooth);
      if (resource.cycles_intersection_positions) {
        charge(*resource.cycles_intersection_positions);
      }
    }
    const auto retained = budget->used();
    const auto local_bytes = [&]<typename T>(const std::vector<T> &source) {
      const bool mapped = pinned && !source.empty() && is_mapped(source);
      return mapped ? std::uint64_t{0} :
          std::uint64_t{device_scene_extent(source.size()) * sizeof(T)};
    };
    for (const auto bytes : post_hit_tables(geometry_image, local_bytes)) {
      budget->charge(bytes);
    }
    budget->charge(local_bytes(attributes.curve_keys));
    LUISA_INFO("PSYCLES_PERSISTENT_MESH retained={} tables={} limit={}",
               retained, budget->used() - retained, budget->limit());
  }
  const auto allocate_geometry = [&]<typename T>(const std::vector<T> &source) {
    const bool mapped = pinned && !source.empty() && is_mapped(source);
    const auto total_elems =
        mapped ? source.size() : device_scene_extent(source.size());
    const auto max_per_bank =
        std::max<std::size_t>(1u, instance_buffer_limit() / sizeof(T));
    const auto banks = 1u + (total_elems - 1u) / max_per_bank;
    const auto stride = 1u + (total_elems - 1u) / banks;
    if (trace_allocations && !source.empty()) {
      LUISA_INFO("SVM geometry allocation: elements={} stride={} bytes={} mapped={}",
                 source.size(), sizeof(T), source.size() * sizeof(T), mapped);
    }
    if (banks > 1u) {
      LUISA_INFO("Cycles SVM geometry storage: elem_bytes={} elements={} banks={} max_bank_bytes={} mapped={}",
                 sizeof(T), total_elems, banks, stride * sizeof(T), mapped);
    }
    BankedSvmBuffer<T> out;
    if (!mapped) {
      out.primary = scene->device.create_buffer<T>(stride);
      for (std::size_t offset = stride; offset < total_elems; offset += stride) {
        out.additional.emplace_back(
            scene->device.create_buffer<T>(std::min(stride, total_elems - offset)));
      }
      return out;
    }
    // These buffers are read-only for the lifetime of this scene image.
    // Initialize once before publication and preserve the exact typed layout.
    const auto alloc_mapped_part = [&](std::size_t offset, std::size_t count) {
      std::uint64_t before{}, before_budget{}, after{}, after_budget{};
      query_usage(before, before_budget);
      // DX requires a write-combined UPLOAD resource (not a READBACK heap);
      // HIP allocates mapped host memory in the rendering context.
      auto buffer = pinned->allocate_pinned_memory<T>(
          count, {.write_combined = true, .prefer_host = true});
      const auto bytes = count * sizeof(T);
      if (!buffer.native_handle() || buffer.size_bytes() != bytes) {
        throw std::runtime_error{"Invalid mapped Cycles geometry buffer"};
      }
      std::memcpy(buffer.native_handle(), source.data() + offset, bytes);
      std::atomic_thread_fence(std::memory_order_seq_cst);
      pinned->flush_range(buffer.handle(), 0ull, bytes);
      host_backed_bytes += bytes;
      // PREFER_HOST is a preference. Debit measured local growth for this
      // allocation only. Local arrays never contribute any residency credit.
      query_usage(after, after_budget);
      if (before && after && before_budget && after_budget) {
        const auto growth = after - std::min(before, after);
        host_backing_credit += bytes - std::min<std::uint64_t>(bytes, growth);
      }
      return buffer;
    };
    out.primary = alloc_mapped_part(0u, stride);
    for (std::size_t offset = stride; offset < total_elems; offset += stride) {
      out.additional.emplace_back(
          alloc_mapped_part(offset, std::min(stride, total_elems - offset)));
    }
    return out;
  };
  auto attribute_map_buffer =
      allocate_geometry(attributes.attribute_map);
  auto attribute_float_buffer =
      allocate_geometry(attributes.attributes_float);
  auto attribute_float2_buffer =
      allocate_geometry(attributes.attributes_float2);
  auto attribute_float3_buffer =
      allocate_geometry(attributes.attributes_float3);
  auto attribute_float4_buffer =
      allocate_geometry(attributes.attributes_float4);
  auto attribute_uchar4_buffer =
      allocate_geometry(attributes.attributes_uchar4);
  auto attribute_normal_buffer =
      allocate_geometry(attributes.attributes_normal);
  auto triangle_vertex_buffer =
      allocate_geometry(attributes.tri_verts);
  const auto before_keys = host_backed_bytes;
  std::uint64_t before_key_usage{}, after_key_usage{}, key_budget{};
  const bool trace_keys = pinned && !attributes.curve_keys.empty();
  if (trace_keys) { query_usage(before_key_usage, key_budget); }
  auto curve_key_buffer = allocate_geometry(attributes.curve_keys);
  const bool keys_mapped = host_backed_bytes != before_keys;
  if (trace_keys) {
    query_usage(after_key_usage, key_budget);
    LUISA_INFO("Cycles curve keys: count={} bytes={} mapped={} prefer_local={} "
               "promoted={} local_before={} local_after={} budget={}",
               attributes.curve_keys.size(), curve_key_buffer.size_bytes(),
               keys_mapped, prefer_keys, local_keys, before_key_usage,
               after_key_usage, key_budget);
  }
  auto point_buffer =
      allocate_geometry(attributes.points);
  auto triangle_index_buffer =
      allocate_geometry(geometry_image.triangle_vertex_indices);
  auto triangle_shader_buffer =
      allocate_geometry(geometry_image.triangle_shaders);
  auto curve_buffer =
      allocate_geometry(geometry_image.curves);
  auto volume_grid_buffer =
      allocate_geometry(geometry_image.volume_grids);
  auto volume_voxel_buffer =
      allocate_geometry(geometry_image.volume_voxel_data);
  LUISA_ASSERT(host_backed_bytes == placement.mapped_bytes,
               "Inconsistent immutable geometry placement");
  using Object = CyclesSvmObjectRuntime::Record;
  const auto object_count = device_scene_extent(object_image.objects.size());
  const auto capacity = std::max<std::size_t>(1u, instance_buffer_limit() / sizeof(Object));
  const auto banks = 1u + (object_count - 1u) / capacity;
  const auto stride = 1u + (object_count - 1u) / banks;
  auto object_buffer = scene->device.create_buffer<Object>(stride);
  std::vector<Buffer<Object>> additional_object_buffers;
  for (std::size_t offset = stride; offset < object_count; offset += stride) {
    additional_object_buffers.emplace_back(
        scene->device.create_buffer<Object>(std::min(stride, object_count - offset)));
  }
  if (banks > 1u) {
    LUISA_INFO("Cycles object storage: objects={} banks={} max_bytes={}",
               object_count, banks, stride * sizeof(Object));
  }
  auto object_flag_buffer = scene->device.create_buffer<luisa::uint>(
      device_scene_extent(object_image.object_flags.size()));

  if (const char *vram_trace = std::getenv("PSYCLES_VRAM_TRACE");
      vram_trace != nullptr && std::strcmp(vram_trace, "1") == 0) {
    constexpr double kMiB = 1024.0 * 1024.0;
    const auto buf_mib = [&](auto count, std::size_t elem_size) noexcept {
      return static_cast<double>(device_scene_extent(count) * elem_size) / kMiB;
    };
    const double attr_map_mib = buf_mib(
        attributes.attribute_map.size(),
        sizeof(compiler::cycles_svm::AttributeMap));
    const double attr_f1_mib = buf_mib(attributes.attributes_float.size(), sizeof(float));
    const double attr_f2_mib = buf_mib(
        attributes.attributes_float2.size(),
        sizeof(compiler::cycles_svm::packed_float2));
    const double attr_f3_mib = buf_mib(
        attributes.attributes_float3.size(),
        sizeof(compiler::cycles_svm::packed_float3));
    const double attr_f4_mib = buf_mib(
        attributes.attributes_float4.size(),
        sizeof(compiler::cycles_svm::packed_float4));
    const double attr_u4_mib = buf_mib(
        attributes.attributes_uchar4.size(),
        sizeof(compiler::cycles_svm::uchar4));
    const double attr_norm_mib = buf_mib(
        attributes.attributes_normal.size(),
        sizeof(compiler::cycles_svm::packed_normal));
    const double tri_verts_mib = buf_mib(
        attributes.tri_verts.size(),
        sizeof(compiler::cycles_svm::packed_float3));
    const double curve_keys_mib = buf_mib(
        attributes.curve_keys.size(),
        sizeof(compiler::cycles_svm::packed_float4));
    const double points_mib = buf_mib(
        attributes.points.size(),
        sizeof(compiler::cycles_svm::packed_float4));
    const double tri_idx_mib = buf_mib(
        geometry_image.triangle_vertex_indices.size(),
        sizeof(compiler::cycles_svm::packed_uint3));
    const double tri_shader_mib = buf_mib(
        geometry_image.triangle_shaders.size(), sizeof(luisa::uint));
    const double curves_mib = buf_mib(
        geometry_image.curves.size(),
        sizeof(compiler::cycles_svm::KernelCurve));
    const double vol_grid_mib = buf_mib(
        geometry_image.volume_grids.size(), sizeof(CyclesSvmVolumeGridGpu));
    const double vol_vox_mib = buf_mib(
        geometry_image.volume_voxel_data.size(), sizeof(float));
    const double objects_mib = buf_mib(
        object_image.objects.size(),
        sizeof(compiler::cycles_svm::KernelObject));
    const double obj_flags_mib = buf_mib(
        object_image.object_flags.size(), sizeof(luisa::uint));
    const double total_mib =
        attr_map_mib + attr_f1_mib + attr_f2_mib + attr_f3_mib + attr_f4_mib +
        attr_u4_mib + attr_norm_mib + tri_verts_mib + curve_keys_mib +
        points_mib + tri_idx_mib + tri_shader_mib + curves_mib +
        vol_grid_mib + vol_vox_mib + objects_mib + obj_flags_mib;
    LUISA_INFO(
        "[VRAM] svm_breakdown total_mib={:.1f} attr_map={:.1f} attr_f1={:.1f} "
        "attr_f2={:.1f} attr_f3={:.1f} attr_f4={:.1f} attr_u4={:.1f} "
        "attr_norm={:.1f} tri_verts={:.1f} curve_keys={:.1f} points={:.1f} "
        "tri_idx={:.1f} tri_shader={:.1f} curves={:.1f} vol_grid={:.1f} "
        "vol_vox={:.1f} objects={:.1f} obj_flags={:.1f}",
        total_mib, attr_map_mib, attr_f1_mib, attr_f2_mib, attr_f3_mib,
        attr_f4_mib, attr_u4_mib, attr_norm_mib, tri_verts_mib, curve_keys_mib,
        points_mib, tri_idx_mib, tri_shader_mib, curves_mib, vol_grid_mib,
        vol_vox_mib, objects_mib, obj_flags_mib);
  }

  auto geometry_runtime = std::make_unique<CyclesSvmGeometryRuntime>(
      CyclesSvmGeometryRuntime{
          .image = std::move(geometry_image),
          .attribute_map_buffer = std::move(attribute_map_buffer),
          .attribute_float_buffer = std::move(attribute_float_buffer),
          .attribute_float2_buffer = std::move(attribute_float2_buffer),
          .attribute_float3_buffer = std::move(attribute_float3_buffer),
          .attribute_float4_buffer = std::move(attribute_float4_buffer),
          .attribute_uchar4_buffer = std::move(attribute_uchar4_buffer),
          .attribute_normal_buffer = std::move(attribute_normal_buffer),
          .triangle_vertex_buffer = std::move(triangle_vertex_buffer),
          .curve_key_buffer = std::move(curve_key_buffer),
          .point_buffer = std::move(point_buffer),
          .triangle_index_buffer = std::move(triangle_index_buffer),
          .triangle_shader_buffer = std::move(triangle_shader_buffer),
          .curve_buffer = std::move(curve_buffer),
          .volume_grid_buffer = std::move(volume_grid_buffer),
          .volume_voxel_buffer = std::move(volume_voxel_buffer),
          .host_backed_bytes = host_backed_bytes,
          .host_backing_credit = host_backing_credit,
          .host_mapped_tables = mapped_tables});
  auto object_runtime = std::make_unique<CyclesSvmObjectRuntime>(
      CyclesSvmObjectRuntime{.image = std::move(object_image),
                             .object_buffer = std::move(object_buffer),
                             .additional_object_buffers = std::move(additional_object_buffers),
                             .object_flag_buffer =
                                 std::move(object_flag_buffer)});
  auto kernel_features = runtime.kernel_features;
  // Cycles Scene::update_kernel_features() derives hair shape features from
  // instanced Geometry, not merely from every datablock present in the scene.
  for (const auto &[instance_id, instance] : snapshot.instances) {
    static_cast<void>(instance_id);
    const auto curve = snapshot.curve_geometries.find(instance.geometry);
    if (curve == snapshot.curve_geometries.end()) {
      continue;
    }
    kernel_features |=
        curve->second.shape == contract::CurveShape::ribbon
            ? compiler::cycles_svm::kernel_feature_hair_ribbon
            : compiler::cycles_svm::kernel_feature_hair_thick;
  }
  runtime.kernel_features = kernel_features;
  runtime.geometry = std::move(geometry_runtime);
  runtime.objects = std::move(object_runtime);
  return true;
}

void upload_cycles_svm_scene_runtime(Stream &stream,
                                     CyclesSvmRuntime &runtime) noexcept {
  if (!runtime.geometry || !runtime.objects) {
    return;
  }
  std::uint64_t queued_bytes = 0ull;
  auto &geometry = *runtime.geometry;
  const auto &attributes = geometry.image.attributes;
  // The allocation is authoritative. Never infer upload requirements
  // from live budgets or equal sizes after moving the scene image.
  const auto is_mapped = mapped_geometry_tables(geometry.image, geometry.host_mapped_tables);
  const auto upload_geometry = [&](auto &buffer, const auto &source) {
    if (is_mapped(source)) {
      return;
    }
    if (buffer.additional.empty()) {
      upload_device_scene_array(stream, buffer.primary, source, queued_bytes);
      return;
    }
    auto remaining = luisa::span{source};
    auto copy_bank = [&](auto &part) {
      upload_device_scene_array(stream, part, remaining.first(part.size()), queued_bytes);
      remaining = remaining.subspan(part.size());
    };
    copy_bank(buffer.primary);
    for (auto &part : buffer.additional) {
      copy_bank(part);
    }
    LUISA_ASSERT(remaining.empty(), "Incomplete Cycles geometry upload.");
  };
  upload_geometry(geometry.attribute_map_buffer,
                  attributes.attribute_map);
  upload_geometry(geometry.attribute_float_buffer,
                  attributes.attributes_float);
  upload_geometry(geometry.attribute_float2_buffer,
                  attributes.attributes_float2);
  upload_geometry(geometry.attribute_float3_buffer,
                  attributes.attributes_float3);
  upload_geometry(geometry.attribute_float4_buffer,
                  attributes.attributes_float4);
  upload_geometry(geometry.attribute_uchar4_buffer,
                  attributes.attributes_uchar4);
  upload_geometry(geometry.attribute_normal_buffer,
                  attributes.attributes_normal);
  upload_geometry(geometry.triangle_vertex_buffer,
                  attributes.tri_verts);
  upload_geometry(geometry.curve_key_buffer, attributes.curve_keys);
  upload_geometry(geometry.point_buffer,
                  attributes.points);
  upload_geometry(geometry.triangle_index_buffer,
                  geometry.image.triangle_vertex_indices);
  upload_geometry(geometry.triangle_shader_buffer,
                  geometry.image.triangle_shaders);
  upload_geometry(geometry.curve_buffer,
                  geometry.image.curves);
  upload_geometry(geometry.volume_grid_buffer,
                  geometry.image.volume_grids);
  upload_geometry(geometry.volume_voxel_buffer,
                  geometry.image.volume_voxel_data);
  auto &objects = *runtime.objects;
  objects.upload_objects(stream, queued_bytes);
  upload_device_scene_array(stream, objects.object_flag_buffer,
                            objects.image.object_flags, queued_bytes);
  if (queued_bytes > 0ull) {
    stream << synchronize();
  }
}

void reset_cycles_svm_scene_runtime(CyclesSvmRuntime &runtime) noexcept {
  runtime.geometry.reset();
  runtime.objects.reset();
}

} // namespace psycles::luisa_backend::detail
