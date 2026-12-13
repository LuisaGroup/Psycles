#include "path_tracer_cycles_svm_scene.h"

#include "cycles_svm_scene_image.h"
#include "detail/geometry_residency_plan.h"
#include "ooc_accel_cache.h"
#include "path_tracer_cycles_svm_geometry.h"
#include "path_tracer_cycles_svm_object.h"
#include "path_tracer_scene_geometry.h"

#include <psycles/compiler/core_nodes.h>
#include <psycles/luisa/cycles_svm.h>

#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/core/logging.h>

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

// Vk host upload buffers lack TRANSFER_DST. Never recompute their placement
// from environment variables or live headroom at upload time.
template<typename T>
[[nodiscard]] bool use_mapped_geometry(
    const std::vector<T> &source, std::uint64_t threshold) noexcept {
  return threshold && geometry_bytes(source) >= threshold;
}

constexpr std::uint64_t kMaxQueuedSvmCopyBytes = 256ull * 1024ull * 1024ull;

template<typename T>
void upload_device_scene_array(Stream &stream, Buffer<T> &destination,
                               const std::vector<T> &source,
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

} // namespace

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
  runtime->image_bindings.reserve(runtime->compilation.images.size());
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
    if (!snapshot.images.contains(image_id)) {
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
        snapshot.images.at(image_id).load_failed));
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
  if (runtime.kernel_shader_buffer) {
    stream << runtime.kernel_shader_buffer->copy_from(
        luisa::span{runtime.compilation.kernel_shaders});
  }
  if (runtime.ies_buffer) {
    stream << runtime.ies_buffer->copy_from(
        luisa::span{runtime.compilation.ies});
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
  auto object_image = build_cycles_svm_object_scene_image(
      snapshot, runtime.object_identities, runtime.particles, geometry_image,
      intersection_plans, mesh_uploads, resource_geometry_indices);
  if (!object_image.valid) {
    diagnostic = std::move(object_image.diagnostic);
    return false;
  }

  const auto &attributes = geometry_image.attributes;
  const char *tier = std::getenv("PSYCLES_OOC_HOST_GEOMETRY");
  const auto backend = scene->device.backend_name();
  const bool requested = scene->ooc_accel_cache && tier && std::strcmp(tier, "1") == 0;
  auto *pinned = requested
                     ? scene->device.extension<luisa::compute::PinnedMemoryExt>()
                     : nullptr;
  if (pinned && pinned->device() != scene->device.impl()) { pinned = nullptr; }
  if (requested && !pinned) {
    LUISA_WARNING("Cycles host geometry: backend={} missing matching pinned memory extension", backend);
  }
  GeometryMemoryBudget device_budget{};
  std::uint64_t host_backed_bytes = 0ull;
  GeometryResidencyPlan placement{};
  bool local_keys = false;
  const char *key_policy = std::getenv("PSYCLES_OOC_LOCAL_CURVE_KEYS");
  const bool prefer_keys = key_policy && std::strcmp(key_policy, "1") == 0;
  const char *keep_local = std::getenv("PSYCLES_OOC_LOCAL_GEOMETRY");
  const bool retain_local = keep_local && std::strcmp(keep_local, "1") == 0;
  if (pinned) {
    const auto &stats = scene->ooc_accel_cache->stats();
    const auto blas = stats.total_charged_blas_bytes;
    const auto deficit = blas - std::min(blas, stats.gpu_budget_bytes);
    std::uint64_t local{}, host{}, usage{}, budget{};
    // Nothing to reclaim for a scene already within its mesh cache budget.
    // Require an actual host heap on this renderer's device, in addition
    // to the OS accounting used to admit the BLAS set.
    // The final pinned/eligible counts are computed only after SVM upload.
    if (deficit) {
      if (query_geometry_budget(scene->device, device_budget)) {
        usage = device_budget.local_usage;
        budget = device_budget.local_budget;
        local = device_budget.local_available;
        host = device_budget.host_available;
        LUISA_INFO("Cycles host geometry: backend={} adapter_luid={:#x} local_usage={} "
                   "local_budget={} local_available={} host_available={}",
                   backend, device_budget.adapter_luid, usage, budget, local, host);
      } else {
        LUISA_WARNING("Cycles host geometry: backend={} could not verify device and both "
                      "memory budgets, using standard residency", backend);
      }
      if (usage && budget) {
        const auto incoming = blas - std::min(blas, stats.resident_blas_bytes);
        const auto cap = ooc_import_capacity(budget, budget, usage, stats.gpu_budget_bytes)
                             .os_hard_cap.value_or(0);
        local = std::min(local, cap - std::min(usage, cap));
        const bool fits_blas = local >= incoming &&
                               local - incoming >= scene->ooc_post_geometry_reserve;
        local -= std::min(local, incoming);
        // Reserve space for remaining object tables, TLAS, VT staging and
        // wavefront queues before using local memory for smaller arrays.
        local -= std::min(local, scene->ooc_post_geometry_reserve);
        const auto physical_allowance = local;
        // Application cap on optional local retention. Never let it enlarge
        // the device/OS allowance or relax the BLAS credit requirement.
        if (const auto *limit = std::getenv("PSYCLES_OOC_LOCAL_GEOMETRY_LIMIT_MIB")) {
          std::uint64_t mib{};
          const auto end = limit + std::strlen(limit);
          const auto result = std::from_chars(limit, end, mib);
          if (result.ec == std::errc{} && result.ptr == end && mib <= (UINT64_MAX >> 20u)) {
            local = std::min(local, mib << 20u);
          } else {
            LUISA_WARNING("Invalid local geometry limit, disabling optional retention");
            local = 0u;
          }
        }
        host -= std::min(host, std::max(host / 8u, std::uint64_t{512} << 20u));
        const auto access = plan_geometry_access(std::array{
            geometry_bytes(attributes.attribute_map),
            geometry_bytes(attributes.attributes_float),
            geometry_bytes(attributes.attributes_float2),
            geometry_bytes(attributes.attributes_float3),
            geometry_bytes(attributes.attributes_float4),
            geometry_bytes(attributes.attributes_uchar4),
            geometry_bytes(attributes.attributes_normal),
            geometry_bytes(attributes.tri_verts),
            geometry_bytes(attributes.points),
            geometry_bytes(geometry_image.triangle_vertex_indices),
            geometry_bytes(geometry_image.triangle_shaders),
            geometry_bytes(geometry_image.curves),
            geometry_bytes(geometry_image.volume_grids),
            geometry_bytes(geometry_image.volume_voxel_data)},
            geometry_bytes(attributes.curve_keys), deficit, local, host,
            retain_local, prefer_keys);
        // The all-large-arrays plan can still leave small local arrays.
        // Require actual capacity for those as well as the incoming BLAS.
        if (fits_blas && access.placement.local_bytes <= physical_allowance) {
          placement = access.placement;
          local_keys = access.keep_candidate_local;
        }
      }
    }
    LUISA_INFO("Cycles geometry placement: retain_local={} threshold={} mapped_bytes={} "
               "local_bytes={} blas_deficit={} local_allowance={} host_allowance={}",
               retain_local, placement.host_threshold, placement.mapped_bytes,
               placement.local_bytes, deficit, local, host);
  }
  std::uint64_t host_backing_credit = 0;
  const auto query_usage = [&](std::uint64_t &usage, std::uint64_t &budget) {
    query_os_local_vram(scene->device, usage, budget);
  };
  const auto allocate_geometry = [&]<typename T>(const std::vector<T> &source,
                                                  bool keep_device = false) {
    if (keep_device || !pinned || !use_mapped_geometry(source, placement.host_threshold)) {
      return scene->device.create_buffer<T>(device_scene_extent(source.size()));
    }
    // These buffers are read-only for the lifetime of this scene image.
    // Initialize once before publication and preserve the exact typed layout.
    std::uint64_t before{}, before_budget{}, after{}, after_budget{};
    query_usage(before, before_budget);
    // DX requires a write-combined UPLOAD resource (not a READBACK heap);
    // HIP allocates mapped host memory in the rendering context.
    auto buffer = pinned->allocate_pinned_memory<T>(
        source.size(), {.write_combined = true, .prefer_host = true});
    const auto bytes = source.size() * sizeof(T);
    if (!buffer.native_handle() || buffer.size_bytes() != bytes) {
      throw std::runtime_error{"Invalid mapped Cycles geometry buffer"};
    }
    std::memcpy(buffer.native_handle(), source.data(), bytes);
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
  auto curve_key_buffer = allocate_geometry(attributes.curve_keys, local_keys);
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
  auto object_buffer =
      scene->device.create_buffer<compiler::cycles_svm::KernelObject>(
          device_scene_extent(object_image.objects.size()));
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
          .host_mapping_threshold = placement.host_threshold,
          .curve_keys_mapped = keys_mapped});
  auto object_runtime = std::make_unique<CyclesSvmObjectRuntime>(
      CyclesSvmObjectRuntime{.image = std::move(object_image),
                             .object_buffer = std::move(object_buffer),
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
  const auto upload_geometry = [&](auto &buffer, const auto &source) {
    if (!use_mapped_geometry(source, geometry.host_mapping_threshold)) {
      upload_device_scene_array(stream, buffer, source, queued_bytes);
    }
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
  // Allocation is authoritative. The key table may be kept local even
  // when other geometry arrays of the same size use mapped memory.
  if (!geometry.curve_keys_mapped) {
    upload_device_scene_array(stream, geometry.curve_key_buffer,
                              attributes.curve_keys, queued_bytes);
  }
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
  upload_device_scene_array(stream, objects.object_buffer,
                            objects.image.objects, queued_bytes);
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
