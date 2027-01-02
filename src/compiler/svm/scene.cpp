#include <psycles/compiler/svm/scene.h>

#include <psycles/compiler/graph/emitter_builder.h>
#include <psycles/compiler/graph/hash.h>

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>

namespace psycles::compiler::svm {
namespace {

constexpr auto jump_node_word_count =
    1u + sizeof(SVMNodeShaderJump) / sizeof(std::uint32_t);
static_assert(jump_node_word_count == 4u);

[[nodiscard]] ShaderTableImage reject(std::string diagnostic) {
  ShaderTableImage result;
  result.diagnostic = std::move(diagnostic);
  return result;
}

[[nodiscard]] bool valid_local_offset(std::uint32_t word,
                                      std::size_t word_count) noexcept {
  const auto offset = std::bit_cast<std::int32_t>(word);
  return offset >= static_cast<std::int32_t>(jump_node_word_count) &&
         static_cast<std::size_t>(offset) < word_count;
}

[[nodiscard]] ShaderImage inert_shader() {
  ShaderImage image;
  image.valid = true;
  image.metadata.may_have_thin_film = false;
  image.metadata.surface_closure_usage = ClosureUsage::none();
  image.metadata.mix_blend_mask = 0u;
  image.metadata.normal_map_space_mask = 0u;
  image.metadata.normal_map_uses_original_base = false;
  image.metadata.noise_may_have_distortion = false;
  image.metadata.noise_may_need_color = false;
  image.metadata.tex_coord_mask = 0u;
  image.metadata.bump_uses_object_space = false;
  image.metadata.curves_may_extrapolate = false;
  image.metadata.math_type_mask = 0ull;
  image.metadata.vector_math_type_mask = 0ull;
  image.metadata.mapping_type_mask = 0u;
  image.metadata.mapping_may_rotate = false;
  image.metadata.map_range_type_mask = 0u;
  image.metadata.voronoi_dimension_mask = 0u;
  image.metadata.voronoi_feature_mask = 0u;
  image.metadata.voronoi_metric_mask = 0u;
  image.metadata.voronoi_may_have_detail = false;
  image.metadata.voronoi_may_normalize = false;
  image.metadata.voronoi_may_need_color = false;
  image.metadata.voronoi_may_need_position = false;
  image.metadata.voronoi_may_need_radius = false;
  image.metadata.wave_type_mask = 0u;
  image.metadata.wave_profile_mask = 0u;
  image.metadata.wave_may_have_distortion = false;
  image.words = {NODE_SHADER_JUMP, 4u, 5u, 6u, NODE_END, NODE_END, NODE_END};
  image.node_types_used[NODE_SHADER_JUMP] = true;
  image.node_types_used[NODE_END] = true;
  image.ir = SvmShaderIr{};
  return image;
}

[[nodiscard]] bool same_local_shader(const ShaderImage &lhs,
                                     const ShaderImage &rhs) noexcept {
  const auto &a = lhs.metadata;
  const auto &b = rhs.metadata;
  const auto same_metadata =
      a.kernel_features == b.kernel_features &&
      a.num_closures == b.num_closures &&
      a.surface_num_closures == b.surface_num_closures &&
      a.has_surface == b.has_surface &&
      a.has_surface_transparent == b.has_surface_transparent &&
      a.has_surface_raytrace == b.has_surface_raytrace &&
      a.has_surface_bssrdf == b.has_surface_bssrdf &&
      a.has_surface_spatial_varying == b.has_surface_spatial_varying &&
      a.has_volume == b.has_volume &&
      a.has_volume_connected == b.has_volume_connected &&
      a.has_volume_spatial_varying == b.has_volume_spatial_varying &&
      a.has_volume_attribute_dependency ==
          b.has_volume_attribute_dependency &&
      a.has_bump_from_surface == b.has_bump_from_surface &&
      a.has_bump_from_displacement == b.has_bump_from_displacement &&
      a.has_bssrdf_bump == b.has_bssrdf_bump &&
      a.has_light_path_node == b.has_light_path_node &&
      a.may_have_thin_film == b.may_have_thin_film &&
      a.surface_closure_usage == b.surface_closure_usage &&
      a.mix_blend_mask == b.mix_blend_mask &&
      a.normal_map_space_mask == b.normal_map_space_mask &&
      a.normal_map_uses_original_base == b.normal_map_uses_original_base &&
      a.noise_may_have_distortion == b.noise_may_have_distortion &&
      a.noise_may_need_color == b.noise_may_need_color &&
      a.tex_coord_mask == b.tex_coord_mask &&
      a.bump_uses_object_space == b.bump_uses_object_space &&
      a.curves_may_extrapolate == b.curves_may_extrapolate &&
      a.math_type_mask == b.math_type_mask &&
      a.vector_math_type_mask == b.vector_math_type_mask &&
      a.mapping_type_mask == b.mapping_type_mask &&
      a.mapping_may_rotate == b.mapping_may_rotate &&
      a.map_range_type_mask == b.map_range_type_mask &&
      a.voronoi_dimension_mask == b.voronoi_dimension_mask &&
      a.voronoi_feature_mask == b.voronoi_feature_mask &&
      a.voronoi_metric_mask == b.voronoi_metric_mask &&
      a.voronoi_may_have_detail == b.voronoi_may_have_detail &&
      a.voronoi_may_normalize == b.voronoi_may_normalize &&
      a.voronoi_may_need_color == b.voronoi_may_need_color &&
      a.voronoi_may_need_position == b.voronoi_may_need_position &&
      a.voronoi_may_need_radius == b.voronoi_may_need_radius &&
      a.wave_type_mask == b.wave_type_mask &&
      a.wave_profile_mask == b.wave_profile_mask &&
      a.wave_may_have_distortion == b.wave_may_have_distortion &&
      a.emission_is_constant == b.emission_is_constant &&
      a.emission_from_auto_conversion == b.emission_from_auto_conversion &&
      std::bit_cast<std::uint32_t>(a.emission_estimate.x) ==
          std::bit_cast<std::uint32_t>(b.emission_estimate.x) &&
      std::bit_cast<std::uint32_t>(a.emission_estimate.y) ==
          std::bit_cast<std::uint32_t>(b.emission_estimate.y) &&
      std::bit_cast<std::uint32_t>(a.emission_estimate.z) ==
          std::bit_cast<std::uint32_t>(b.emission_estimate.z);
  return lhs.words == rhs.words && lhs.node_types_used == rhs.node_types_used &&
         lhs.attribute_requests == rhs.attribute_requests &&
         lhs.entry_usage == rhs.entry_usage && lhs.ir == rhs.ir &&
         lhs.osl_scripts == rhs.osl_scripts &&
         lhs.osl_script_patch_offsets == rhs.osl_script_patch_offsets &&
         lhs.peak_stack_usage == rhs.peak_stack_usage && same_metadata;
}

[[nodiscard]] KernelShader
make_kernel_shader(const ShaderImage &image,
                   const ShaderTableCompileUnit &unit) noexcept {
  const auto &metadata = image.metadata;
  const auto effective_emission_sampling = resolve_emission_sampling(
      unit.kernel.emission_sampling, metadata.emission_estimate,
      metadata.emission_from_auto_conversion);
  auto flags = std::uint32_t{};
  flags |= effective_emission_sampling == scene::EmissionSampling::front ||
                   effective_emission_sampling ==
                       scene::EmissionSampling::front_back
               ? SD_MIS_FRONT
               : 0u;
  flags |= effective_emission_sampling == scene::EmissionSampling::back ||
                   effective_emission_sampling ==
                       scene::EmissionSampling::front_back
               ? SD_MIS_BACK
               : 0u;
  flags |= metadata.emission_estimate != Vec3f{} ? SD_HAS_EMISSION : 0u;
  flags |= (metadata.has_surface_transparent &&
            unit.kernel.use_transparent_shadow) ||
                   metadata.has_volume
               ? SD_HAS_TRANSPARENT_SHADOW
               : 0u;
  flags |= metadata.has_surface_raytrace ? SD_HAS_RAYTRACE : 0u;
  flags |= metadata.has_volume ? SD_HAS_VOLUME : 0u;
  flags |= metadata.has_volume_connected && !metadata.has_surface
               ? SD_HAS_ONLY_VOLUME
               : 0u;
  flags |= metadata.has_volume && metadata.has_volume_spatial_varying
               ? SD_HETEROGENEOUS_VOLUME
               : 0u;
  flags |= metadata.has_volume_attribute_dependency
               ? SD_NEED_VOLUME_ATTRIBUTES
               : 0u;
  flags |= metadata.has_bssrdf_bump ? SD_HAS_BSSRDF_BUMP : 0u;
  flags |= unit.kernel.volume_sampling ==
                   scene::VolumeSampling::equiangular
               ? SD_VOLUME_EQUIANGULAR
               : 0u;
  flags |= unit.kernel.volume_sampling ==
                   scene::VolumeSampling::multiple_importance
               ? SD_VOLUME_MIS
               : 0u;
  flags |= unit.kernel.volume_interpolation ==
                   scene::VolumeInterpolation::cubic
               ? SD_VOLUME_CUBIC
               : 0u;
  flags |= metadata.has_bump_from_displacement
               ? SD_HAS_BUMP_FROM_DISPLACEMENT
               : 0u;
  flags |= metadata.has_bump_from_surface ? SD_HAS_BUMP_FROM_SURFACE : 0u;
  flags |= unit.context.displacement_method !=
                   scene::DisplacementMethod::bump
               ? SD_HAS_DISPLACEMENT
               : 0u;
  flags |= unit.kernel.use_bump_map_correction
               ? SD_USE_BUMP_MAP_CORRECTION
               : 0u;
  flags |= metadata.emission_is_constant ? SD_HAS_CONSTANT_EMISSION : 0u;
  flags |= metadata.has_light_path_node ? SD_HAS_LIGHT_PATH_NODE : 0u;
  return KernelShader{
      .constant_emission =
          {metadata.emission_estimate.x, metadata.emission_estimate.y,
           metadata.emission_estimate.z},
      .cryptomatte_id = cryptomatte_hash(unit.kernel.name),
      .flags = std::bit_cast<std::int32_t>(flags),
      .pass_id = unit.kernel.pass_id,
      .pad2 = 0,
      .pad3 = 0};
}

[[nodiscard]] bool same_kernel_shader(const KernelShader &lhs,
                                      const KernelShader &rhs) noexcept {
  return std::bit_cast<std::array<std::uint32_t, 8u>>(lhs) ==
         std::bit_cast<std::array<std::uint32_t, 8u>>(rhs);
}

[[nodiscard]] std::uint64_t
resolve_attribute_request(const AttributeRequest &request,
                          AttributeIDMap &attribute_ids) {
  return request.standard != ATTR_STD_NONE
             ? AttributeIDMap::get_attribute_id(request.standard)
             : attribute_ids.get_attribute_id(request.name);
}

void collect_block_image_ids(
    const SvmBlockIr &block, std::span<const std::uint32_t> words,
    std::span<const ImageBinding> images, ImageRayScope rays,
    std::set<scene::ImageId> &out_ids) {
  for (const auto &op : block) {
    if (op.is_conditional) {
      // An importance ray never enters the positive arm of Is Camera Ray.
      // Leave shared instructions and unproven predicates in the working set.
      if (rays == ImageRayScope::non_camera && op.condition_is_camera_ray &&
          !op.jump_if_one) {
        continue;
      }
      collect_block_image_ids(op.children, words, images, rays, out_ids);
      continue;
    }
    const auto opcode = op.instruction.opcode;
    if (opcode == NODE_TEX_IMAGE ||
        opcode == NODE_TEX_IMAGE_DERIVATIVE ||
        opcode == NODE_TEX_IMAGE_BOX ||
        opcode == NODE_TEX_IMAGE_BOX_DERIVATIVE ||
        opcode == NODE_TEX_ENVIRONMENT ||
        opcode == NODE_TEX_ENVIRONMENT_DERIVATIVE) {
      const auto offset = op.instruction.payload_offset;
      if (offset < words.size()) {
        const auto binding_id = words[offset];
        if (binding_id < images.size() && !images[binding_id].nishita) {
          out_ids.insert(scene::ImageId{images[binding_id].resource_id});
        }
      }
    }
  }
}

} // namespace

bool ShaderTableImage::may_scatter_volume() const noexcept {
  if (!valid || !ir.valid || ir.shaders.size() != shader_count) { return true; }
  const auto visit = [&](auto &&self, const SvmBlockIr &block) -> bool {
    for (const auto &op : block) {
      const auto &inst = op.instruction;
      switch (inst.opcode) {
      case NODE_PRINCIPLED_VOLUME:
      case NODE_VOLUME_COEFFICIENTS:
      case NODE_OSL_SCRIPT:
        return true;
      case NODE_CLOSURE_VOLUME:
        static_assert(offsetof(SVMNodeClosureVolume, closure_type) == 0u);
        if (inst.payload_word_count == 0u || inst.payload_offset >= words.size() ||
            words[inst.payload_offset] != CLOSURE_VOLUME_ABSORPTION_ID) {
          return true;
        }
        break;
      default: break;
      }
      if (self(self, op.children)) { return true; }
    }
    return false;
  };
  return std::any_of(ir.shaders.begin(), ir.shaders.end(), [&](const auto &shader) {
    return visit(visit, shader.routine_for(SHADER_TYPE_VOLUME));
  });
}

std::set<scene::ImageId> CompiledShaderTable::image_ids(
    std::span<const std::uint32_t> shader_indices,
    ShaderType routine_type, ImageRayScope rays) const {
  std::set<scene::ImageId> result;
  if (images.empty()) { return result; }
  if (!table.ir.valid) {
    for (const auto &img : images) {
      if (!img.nishita) { result.insert(scene::ImageId{img.resource_id}); }
    }
    return result;
  }
  for (const auto index : shader_indices) {
    if (index >= table.ir.shaders.size()) { continue; }
    const auto &block = table.ir.shaders[index].routine_for(routine_type);
    collect_block_image_ids(block, table.words, images, rays, result);
  }
  return result;
}

ShaderTableImage link_shader_table(std::span<const ShaderImage> shaders) {
  constexpr auto maximum_int_offset =
      static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
  constexpr auto maximum_shader_count =
      static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());

  if (shaders.size() > maximum_shader_count ||
      shaders.size() > maximum_int_offset / jump_node_word_count) {
    return reject("Cycles SVM shader count overflows the global jump table");
  }

  auto global_word_count = shaders.size() * jump_node_word_count;
  auto peak_stack_usage = std::uint32_t{};
  std::array<bool, NODE_NUM> node_types_used{};
  ShaderEntryUsageTable entry_usage{};
  for (auto &usage : entry_usage) {
    usage.noise_usage = NoiseUsage::none();
  }
  node_types_used[NODE_SHADER_JUMP] = !shaders.empty();

  std::size_t osl_script_count = 0u;
  for (auto shader_index = std::size_t{}; shader_index < shaders.size();
       ++shader_index) {
    const auto &shader = shaders[shader_index];
    const auto prefix =
        "Cycles SVM shader " + std::to_string(shader_index) + ": ";
    if (!shader.valid) {
      return reject(prefix + (shader.diagnostic.empty()
                                  ? "local image is invalid"
                                  : shader.diagnostic));
    }
    if (shader.words.size() <= jump_node_word_count) {
      return reject(prefix + "local image has no shader tail");
    }
    if (shader.words.front() != static_cast<std::uint32_t>(NODE_SHADER_JUMP)) {
      return reject(prefix + "local image does not begin with ShaderJump");
    }
    if (!shader.node_types_used[NODE_SHADER_JUMP]) {
      return reject(prefix + "node usage omits its ShaderJump opcode");
    }
    for (auto entry = std::size_t{1u}; entry < jump_node_word_count; ++entry) {
      if (!valid_local_offset(shader.words[entry], shader.words.size())) {
        return reject(prefix + "local ShaderJump entry is outside its tail");
      }
    }
    for (const auto patch_offset : shader.osl_script_patch_offsets) {
      if (!valid_local_offset(patch_offset, shader.words.size()) ||
          shader.words[patch_offset] >= shader.osl_scripts.size()) {
        return reject(prefix + "OSL script patch offset is out of range");
      }
    }
    osl_script_count += shader.osl_scripts.size();
    if (shader.peak_stack_usage > SVM_STACK_SIZE) {
      return reject(prefix + "peak stack usage exceeds Cycles SVM capacity");
    }
    ShaderEntryUsage combined;
    for (auto entry = std::size_t{}; entry < entry_usage.size(); ++entry) {
      const auto usage = shader.usage_for(static_cast<ShaderType>(entry));
      if (usage.peak_stack_usage > shader.peak_stack_usage) {
        return reject(prefix + "entry stack usage exceeds its whole image");
      }
      if (shader.entry_usage &&
          (!usage.node_types_used[NODE_SHADER_JUMP] ||
           !usage.node_types_used[NODE_END])) {
        return reject(prefix + "entry usage omits ShaderJump or End");
      }
      auto &linked = entry_usage[entry];
      linked.peak_stack_usage = std::max(linked.peak_stack_usage, usage.peak_stack_usage);
      combined.peak_stack_usage = std::max(combined.peak_stack_usage, usage.peak_stack_usage);
      if (usage.node_types_used[NODE_TEX_NOISE]) {
        auto shape_mask = usage.noise_usage.shape_mask;
        if ((shape_mask & NoiseUsage::all_shapes) == 0u ||
            (shape_mask & ~NoiseUsage::all_shapes) != 0u) {
          shape_mask = NoiseUsage::all_shapes;
        }
        linked.noise_usage.shape_mask |= shape_mask;
      }
      for (auto node = std::size_t{}; node < NODE_NUM; ++node) {
        linked.node_types_used[node] |= usage.node_types_used[node];
        combined.node_types_used[node] |= usage.node_types_used[node];
      }
    }
    if (combined.node_types_used != shader.node_types_used ||
        combined.peak_stack_usage != shader.peak_stack_usage) {
      return reject(prefix + "entry usage union differs from its whole image");
    }
    const auto tail_word_count = shader.words.size() - jump_node_word_count;
    if (tail_word_count > maximum_int_offset - global_word_count) {
      return reject("Cycles SVM global word offsets overflow int32");
    }
    global_word_count += tail_word_count;
    peak_stack_usage = std::max(peak_stack_usage, shader.peak_stack_usage);
    for (auto node = std::size_t{}; node < node_types_used.size(); ++node) {
      node_types_used[node] =
          node_types_used[node] || shader.node_types_used[node];
    }
  }

  ShaderTableImage result;
  result.valid = true;
  result.node_types_used = node_types_used;
  result.peak_stack_usage = peak_stack_usage;
  result.entry_usage = entry_usage;
  result.shader_count = static_cast<std::uint32_t>(shaders.size());
  result.words.resize(global_word_count);
  result.osl_scripts.reserve(osl_script_count);

  auto tail_base = shaders.size() * jump_node_word_count;
  bool all_have_ir = true;
  for (const auto &shader : shaders) {
    if (!shader.ir.has_value()) {
      all_have_ir = false;
      break;
    }
  }
  if (all_have_ir) {
    result.ir.valid = true;
    result.ir.shaders.reserve(shaders.size());
  }
  for (auto shader_index = std::size_t{}; shader_index < shaders.size();
       ++shader_index) {
    const auto &shader = shaders[shader_index];
    const auto jump_base = shader_index * jump_node_word_count;
    result.words[jump_base] = static_cast<std::uint32_t>(NODE_SHADER_JUMP);
    for (auto entry = std::size_t{1u}; entry < jump_node_word_count; ++entry) {
      const auto local = static_cast<std::size_t>(
          std::bit_cast<std::int32_t>(shader.words[entry]));
      const auto global = tail_base + local - jump_node_word_count;
      result.words[jump_base + entry] = static_cast<std::uint32_t>(global);
    }
    if (all_have_ir) {
      auto relocated_ir = *shader.ir;
      relocate_svm_shader_ir(
          relocated_ir, static_cast<std::uint32_t>(tail_base),
          static_cast<std::uint32_t>(jump_node_word_count));
      result.ir.shaders.push_back(std::move(relocated_ir));
    }
    const auto tail = std::span{shader.words}.subspan(jump_node_word_count);
    std::copy(tail.begin(), tail.end(), result.words.data() + tail_base);
    if (!shader.osl_scripts.empty()) {
      std::vector<std::uint32_t> remap;
      remap.reserve(shader.osl_scripts.size());
      for (const auto &binding : shader.osl_scripts) {
        std::uint32_t mapped_id = static_cast<std::uint32_t>(result.osl_scripts.size());
        for (std::size_t k = 0u; k < result.osl_scripts.size(); ++k) {
          if (result.osl_scripts[k] == binding) {
            mapped_id = static_cast<std::uint32_t>(k);
            break;
          }
        }
        if (mapped_id == result.osl_scripts.size()) {
          result.osl_scripts.push_back(binding);
        }
        remap.push_back(mapped_id);
      }
      for (const auto patch_offset : shader.osl_script_patch_offsets) {
        const auto global_offset = tail_base + patch_offset - jump_node_word_count;
        result.words[global_offset] = remap[result.words[global_offset]];
      }
    }
    tail_base += tail.size();
  }
  return result;
}

CompiledShaderTable
compile_shader_table(std::span<const ShaderTableCompileUnit> shaders) {
  CompiledShaderTable result;
  if (shaders.empty()) {
    result.table = link_shader_table({});
    return result;
  }

  auto maximum_index = std::uint32_t{};
  for (const auto &unit : shaders) {
    maximum_index = std::max(maximum_index, unit.shader_index);
    if (unit.shader == nullptr) {
      result.table =
          reject("Cycles SVM shader " + std::to_string(unit.shader_index) +
                 ": source ShaderProgram is absent");
      return result;
    }
  }
  constexpr auto maximum_size = std::numeric_limits<std::size_t>::max();
  if (static_cast<std::uint64_t>(maximum_index) + 1u > maximum_size) {
    result.table = reject("Cycles SVM shader index overflows host size_t");
    return result;
  }

  ShaderBatchCompiler batch;
  std::vector<std::optional<ShaderImage>> occupied(
      static_cast<std::size_t>(maximum_index) + 1u);
  std::vector<std::optional<KernelShader>> occupied_kernel(
      occupied.size());
  for (const auto &unit : shaders) {
    auto image = batch.compile(*unit.shader, unit.context);
    if (!image.valid) {
      result.table =
          reject("Cycles SVM shader " + std::to_string(unit.shader_index) +
                 ": " + image.diagnostic);
      return result;
    }
    const auto kernel_shader = make_kernel_shader(image, unit);
    auto &slot = occupied[unit.shader_index];
    auto &kernel_slot = occupied_kernel[unit.shader_index];
    if (slot && !same_local_shader(*slot, image)) {
      result.table = reject("Cycles SVM shader index " +
                            std::to_string(unit.shader_index) +
                            " names distinct local images");
      return result;
    }
    if (kernel_slot && !same_kernel_shader(*kernel_slot, kernel_shader)) {
      result.table = reject("Cycles SVM shader index " +
                            std::to_string(unit.shader_index) +
                            " names distinct KernelShader records");
      return result;
    }
    if (!slot) {
      slot.emplace(std::move(image));
      kernel_slot.emplace(kernel_shader);
    }
  }

  std::vector<ShaderImage> local;
  local.reserve(occupied.size());
  result.kernel_shaders.reserve(occupied.size());
  for (auto index = std::size_t{}; index < occupied.size(); ++index) {
    auto &slot = occupied[index];
    local.emplace_back(slot ? std::move(*slot) : inert_shader());
    result.kernel_shaders.emplace_back(
        occupied_kernel[index].value_or(KernelShader{}));
  }
  result.shader_node_types_used.reserve(local.size());
  result.shader_surface_entry_usage.reserve(local.size());
  result.shader_metadata.reserve(local.size());
  result.shader_attribute_ids_in_request_order.reserve(local.size());
  result.shader_attribute_ids_used.reserve(local.size());
  result.surface_closure_usage = ClosureUsage::none();
  for (const auto &shader : local) {
    result.kernel_features |= shader.metadata.kernel_features;
    result.surface_closure_usage.merge(shader.metadata.surface_closure_usage);
    // Scene::max_closure_global starts at one, then includes the permanently
    // referenced default Principled graph (12). A future persistent scene
    // updater must also retain the previous high watermark just as Cycles
    // does, rather than shrinking live allocations.
    result.max_closures = std::max(
        result.max_closures, std::min(shader.metadata.num_closures, 64u));
    if (shader.metadata.has_surface) {
      result.max_surface_closures = std::max(
          result.max_surface_closures,
          std::min(shader.metadata.surface_num_closures, 64u));
    }
    result.shader_metadata.emplace_back(shader.metadata);
    result.shader_node_types_used.emplace_back(shader.node_types_used);
    result.shader_surface_entry_usage.emplace_back(
        shader.usage_for(SHADER_TYPE_SURFACE));
    auto &ordered_ids =
        result.shader_attribute_ids_in_request_order.emplace_back();
    ordered_ids.reserve(shader.attribute_requests.size());
    for (const auto &request : shader.attribute_requests) {
      ordered_ids.emplace_back(
          resolve_attribute_request(request, batch.attributes));
    }
    auto &ids = result.shader_attribute_ids_used.emplace_back(ordered_ids);
    std::ranges::sort(ids);
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
  }
  result.max_surface_closures =
      std::min(result.max_surface_closures, result.max_closures);
  result.table = link_shader_table(local);
  if (result.table.valid) {
    result.named_attributes = batch.attributes.bindings();
    result.images = batch.images.bindings();
    result.illuminants = batch.images.illuminants();
    result.ies = batch.ies.packed_data();
  } else {
    result.kernel_shaders.clear();
    result.shader_metadata.clear();
    result.shader_surface_entry_usage.clear();
  }
  return result;
}

} // namespace psycles::compiler::svm
