#pragma once

#include <psycles/compiler/svm/compiler.h>

#include <array>
#include <cstdint>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace psycles::compiler::svm {

// Exact host image produced by Cycles 5.2.1
// SVMShaderManager::device_update_specific: one dense ShaderJump table
// followed by every shader tail in the same order. Shader identity is the
// input position; no topology interning or material pre-evaluation occurs at
// this boundary.
struct ShaderTableImage {
  bool valid{};
  std::string diagnostic;
  std::vector<std::uint32_t> words;
  std::array<bool, NODE_NUM> node_types_used{};
  std::uint32_t peak_stack_usage{};
  std::uint32_t shader_count{};
  std::optional<ShaderEntryUsageTable> entry_usage;
  // Linked structured SVM IR for re-targetable backend translators.
  SvmTableIr ir;
  std::vector<compiler::osl::ScriptBinding> osl_scripts;

  // Query the volume routines only. Unknown payloads require the
  // general walk. Absorption and emission alone require no phase event.
  [[nodiscard]] bool may_scatter_volume() const noexcept;

  [[nodiscard]] ShaderEntryUsage usage_for(ShaderType type) const noexcept {
    const auto index = static_cast<std::size_t>(type);
    if (entry_usage && index < entry_usage->size()) {
      return (*entry_usage)[index];
    }
    return {node_types_used, peak_stack_usage};
  }
};

struct ShaderKernelSettings {
  std::string_view name;
  bool use_transparent_shadow{true};
  bool use_bump_map_correction{true};
  scene::EmissionSampling emission_sampling{
      scene::EmissionSampling::automatic};
  scene::VolumeSampling volume_sampling{
      scene::VolumeSampling::multiple_importance};
  scene::VolumeInterpolation volume_interpolation{
      scene::VolumeInterpolation::linear};
  std::int32_t pass_id{};
};

struct ShaderTableCompileUnit {
  std::uint32_t shader_index{};
  const ShaderProgram *shader{};
  ShaderCompileContext context{};
  ShaderKernelSettings kernel;
};

enum class ImageRayScope : std::uint8_t { all, non_camera };

// One transaction containing every scene-global identity allocated while
// compiling the shader table. Named attributes preserve Cycles' assigned SVM
// ids; image and IES arrays are indexed directly by bytecode payloads.
struct CompiledShaderTable {
  ShaderTableImage table;
  // Exact shader-owned portion of Cycles Scene::kernel_features, including
  // its unconditional BSDF/Emission base. Geometry/integrator/film features
  // remain owned by their respective scene components.
  std::uint32_t kernel_features{
      kernel_feature_node_bsdf | kernel_feature_node_emission};
  // Cycles background-render Scene::get_max_closure_count(), including the
  // always-referenced default Principled graph in ShaderManager::add_default
  // (12 closures). Unrepresented shader-index holes add nothing further.
  std::uint32_t max_closures{12u};
  // Tight upper bound on closures allocated by SHADER_TYPE_SURFACE across
  // active surface shaders, clamped to [1, max_closures].
  std::uint32_t max_surface_closures{1u};
  // Union of SHADER_TYPE_SURFACE closure/layer specialization masks across the
  // compiled shader table.
  ClosureUsage surface_closure_usage{};
  // Parallel native DeviceScene::shaders image in the identical dense shader
  // index domain. Unrepresented source holes are byte-zero and unreachable.
  std::vector<KernelShader> kernel_shaders;
  // Shader-owned host facts from the same graph traversal as the word image.
  // Keep the identical dense index domain, including inert holes: scene
  // consumers must not recover these facts from an unrelated lowering.
  std::vector<ShaderCompileMetadata> shader_metadata;
  // Per source shader, including inert holes. Cycles derives geometry
  // attribute demand from each shader rather than from the scene-wide opcode
  // union; object/particle packing must make the same distinction.
  std::vector<std::array<bool, NODE_NUM>> shader_node_types_used;
  std::vector<ShaderEntryUsage> shader_surface_entry_usage;
  // Exact first-insertion-wins Shader::attributes order. Geometry merges
  // these vectors in used-shader order before emitting its attribute map.
  std::vector<std::vector<std::uint64_t>>
      shader_attribute_ids_in_request_order;
  // Sorted unique projection retained solely for membership queries. It is
  // not a valid source for geometry attribute-map packing.
  std::vector<std::vector<std::uint64_t>> shader_attribute_ids_used;
  std::vector<std::pair<std::string, std::uint64_t>> named_attributes;
  std::vector<ImageBinding> images;
  std::vector<io::LinearLightSpace> illuminants;
  std::vector<float> ies;

  // Distinct scene images reachable from the selected entry routines.
  // Non-camera passes can omit branches guarded by a direct Is Camera Ray
  // test. Without structured IR, conservatively include all external images.
  [[nodiscard]] std::set<scene::ImageId>
  image_ids(std::span<const std::uint32_t> shader_indices,
            ShaderType routine_type,
            ImageRayScope rays = ImageRayScope::all) const;
};

// Link per-shader local images emitted by compile_shader into the exact global
// Cycles SVM layout. For local shader i with tail base G_i and local entry L,
// the global entry is G_i + (L - jump_node_word_count). All tail words are
// copied verbatim, so relative closure-control jumps retain their semantics.
[[nodiscard]] ShaderTableImage
link_shader_table(std::span<const ShaderImage> shaders);

// Compile shader units through one scene-wide resource interning domain and
// link them by their original Cycles shader indices. Missing indices become
// unreachable END-only entries; duplicate indices are accepted only when
// their complete local word images and specialization metadata agree.
[[nodiscard]] CompiledShaderTable
compile_shader_table(std::span<const ShaderTableCompileUnit> shaders);

} // namespace psycles::compiler::svm
