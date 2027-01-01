#include <psycles/platform/device_execution.h>
#include "surface_buckets.h"

#include "../../shaders/context/shader_identity.h"
#include "../../world/geometry/indexed_quad_access.h"
#include "../svm_compilation_policy.h"
#include "../transitions.h"
#include "../../shaders/context/kernel_globals.h"
#include "../memory/vt/cache.h"

#include <psycles/compiler/svm/ir.h>
#include <psycles/render/shaders/closures/closure.h>
#include <psycles/render/shaders/context/shader.h>
#include <psycles/compiler/translator.h>

#include <algorithm>
#include <bit>
#include <limits>
#include <numeric>
#include <string_view>
#include <tuple>

#include <luisa/core/logging.h>

namespace psycles::render::detail {

UInt surface_shader_key(
    const SceneData &scene, const Var<luisa::compute::CommittedHit> &hit,
    ScenePrimitiveStagePlan primitives) noexcept {
  const UInt instance_id = hit->inst;
  Var<InstanceGpu> instance = scene.instance_buffer->read(instance_id);

  LUISA_ASSERT(scene.shader_runtime && scene.shader_runtime->geometry,
               "Surface sorting requires finalized shader geometry.");
  const auto &native = *scene.shader_runtime->geometry;
  UInt shader = 0u;
  const auto triangle_shader = [&] noexcept {
    shader = indexed::shader(scene,
        instance.source_primitive_offset + hit->prim);
  };
  const auto curve_shader = [&] noexcept {
    Var<GeometryGpu> geometry =
        scene.geometry_buffer->read(instance.geometry_index);
    const auto segment =
        scene.heap->buffer<CurveSegmentGpu>(geometry.bindless_base).read(hit->prim);
    shader = native.curve_buffer
                 .read(geometry.source_primitive_offset +
                       curve_segment_curve_index(segment))
                 .shader_id.cast<std::uint32_t>();
  };
  if (primitives.mixed()) {
    $if(hit->is_procedural()) { curve_shader(); }
    $else { triangle_shader(); };
  } else if (primitives.curves) {
    curve_shader();
  } else {
    triangle_shader();
  }
  return shader & shaders::identity::shader_mask;
}

std::uint32_t surface_key_range(const SceneData &scene) noexcept {
  LUISA_ASSERT(scene.shader_runtime,
               "Surface sorting requires a shader table.");
  const auto count = scene.shader_runtime->compilation.kernel_shaders.size();
  LUISA_ASSERT(count <= std::numeric_limits<std::uint32_t>::max(),
               "Surface sort key range {} exceeds the uint32 scheduler ABI.", count);
  return static_cast<std::uint32_t>(count);
}

namespace {

namespace abi = compiler::svm;

[[nodiscard]] std::size_t
configured_bucket_max_shaders(const SceneData &scene) noexcept {
  return scene.tuning.surface_bucket_max_shaders >= 8u
             ? static_cast<std::size_t>(scene.tuning.surface_bucket_max_shaders)
             : std::size_t{44u};
}

[[nodiscard]] bool configured_post_closure_substage(
    const SceneData &scene, bool staged_surface_sort_annotation,
    bool path_trace_enabled) noexcept {
  if (!staged_surface_sort_annotation ||
      path_trace_enabled || scene.shader_runtime == nullptr) {
    return false;
  }
  const auto features = scene.shader_runtime->kernel_features;
  if ((features & shaders::kernel_feature_node_portal) != 0u) {
    return false;
  }
  return scene.tuning.surface_post_substage;
}

[[nodiscard]] std::size_t count_ir_ops(const abi::SvmBlockIr &block) noexcept {
  std::size_t total = 0u;
  for (const auto &op : block) {
    if (op.is_conditional) {
      total += 1u + count_ir_ops(op.children);
    } else {
      ++total;
    }
  }
  return total;
}

struct RoutineGroup {
  std::vector<std::uint32_t> shader_ids;
  const abi::SvmBlockIr *routine{nullptr};
  std::uint32_t max_closures{0u};
  std::size_t ir_ops{0u};
  std::size_t jit_weight{0u};
  std::size_t raw_jit_weight{0u};
  bool has_bssrdf{false};
  bool is_heavy_closure_model{false};
  bool has_emission{false};
  bool has_holdout{false};
};

// Complete compile-time specialization signature of a BytecodeVm
// `shade_surface` bucket. Every field is an idempotent semilattice join over
// `spec.active_shader_mask`, so matching two BytecodeVm buckets guarantees
// identical compiled kernel globals, ClosurePool options, and stage flags.
struct BytecodeVmBucketSignature {
  abi::ShaderEntryUsage entry_usage{};
  std::uint32_t max_surface_closures{1u};
  bool may_have_emission{false};
  bool may_have_holdout{false};
  bool may_have_bssrdf{false};
  bool may_have_transparent{false};
  bool may_have_ray_portal{false};
  AggregatedShaderStaticMetadata static_metadata{};

  [[nodiscard]] bool
  operator==(const BytecodeVmBucketSignature &) const noexcept = default;
};

[[nodiscard]] BytecodeVmBucketSignature
compute_bytecode_vm_bucket_signature(
    const SceneData &scene, const PathSurfaceBucketSpec &spec) noexcept {
  BytecodeVmBucketSignature sig{};
  sig.entry_usage = spec.entry_usage;
  sig.max_surface_closures = spec.max_surface_closures;
  sig.may_have_emission = spec.may_have_emission;
  sig.may_have_holdout = spec.may_have_holdout;
  sig.may_have_bssrdf = spec.may_have_bssrdf;
  sig.may_have_transparent = spec.may_have_transparent;
  sig.may_have_ray_portal = spec.may_have_ray_portal;
  sig.static_metadata =
      aggregate_shader_static_metadata(scene, PathShaderDomain::surface_only,
                                       spec.active_shader_mask)
          .value_or(AggregatedShaderStaticMetadata{});
  return sig;
}

void populate_bucket_bitmasks(PathSurfaceBucketSpec &spec,
                              std::uint32_t shader_count,
                              const compiler::svm::ShaderTableImage *table = nullptr) noexcept {
  const std::size_t word_count =
      (static_cast<std::size_t>(shader_count) + 31u) / 32u;
  const bool has_ir =
      table != nullptr && table->ir.valid &&
      table->ir.shaders.size() == static_cast<std::size_t>(shader_count);
  spec.membership_words.assign(word_count, 0u);
  spec.prefix_popcounts.assign(word_count, 0u);
  spec.sort_key_words.assign(word_count, 0u);
  spec.sort_key_prefix_popcounts.assign(word_count, 0u);
  for (std::uint32_t i = 0u; i < shader_count; ++i) {
    if (i < spec.active_shader_mask.size() && spec.active_shader_mask[i] != 0u) {
      spec.membership_words[i >> 5u] |= (1u << (i & 31u));
      if (!has_ir ||
          !table->ir.shaders[i].routine_for(abi::SHADER_TYPE_SURFACE).empty()) {
        spec.sort_key_words[i >> 5u] |= (1u << (i & 31u));
      }
    }
  }
  std::uint32_t membership_running = 0u;
  std::uint32_t sort_key_running = 0u;
  for (std::size_t w = 0u; w < word_count; ++w) {
    spec.prefix_popcounts[w] = membership_running;
    membership_running += static_cast<std::uint32_t>(
        std::popcount(spec.membership_words[w]));
    spec.sort_key_prefix_popcounts[w] = sort_key_running;
    sort_key_running += static_cast<std::uint32_t>(
        std::popcount(spec.sort_key_words[w]));
  }
  const bool has_collapsed_empty = membership_running > sort_key_running;
  spec.key_count = std::max<std::uint32_t>(
      sort_key_running + (has_collapsed_empty ? 1u : 0u), 1u);
}

void finalize_bucket_metadata(const SceneData &scene,
                              PathSurfaceBucketSpec &spec) noexcept;

[[nodiscard]] PathSurfaceBucketPlan make_single_bucket_plan(
    const SceneData &scene, const PathSurfaceBucketPlan &base_plan,
    const std::vector<std::uint8_t> &domain_mask,
    std::span<const RoutineGroup> groups, std::uint32_t shader_count,
    std::size_t unique_jit_weight, bool log_summary) noexcept {
  PathSurfaceBucketPlan plan = base_plan;
  PathSurfaceBucketSpec single{};
  single.continuation_name = path_transition::shade_surface;
  single.active_shader_mask = domain_mask;
  single.unique_routine_groups = static_cast<std::uint32_t>(groups.size());
  single.jit_weight = static_cast<std::uint32_t>(unique_jit_weight);
  finalize_bucket_metadata(scene, single);
  // Reserve one trailing sentinel sort key whenever any shader ID in
  // [0, shader_count) is inactive or has an empty surface routine, so
  // emit_dense_sort_key never aliases inactive hits onto a real shader key.
  single.key_count =
      single.active_nonempty_shaders < shader_count
          ? std::max<std::uint32_t>(single.active_nonempty_shaders + 1u, 1u)
          : std::max<std::uint32_t>(shader_count, 1u);
  if (log_summary) {
    std::size_t bucket_ir_ops = 0u;
    for (const auto &g : groups) {
      bucket_ir_ops += g.ir_ops;
    }
    LUISA_INFO("Psycles surface bucket[0] '{}': active_nonempty={} "
               "unique_groups={} ir_ops={} jit_weight={} sort_keys={} "
               "max_closures={} emit={} holdout={} bssrdf={}.",
               single.continuation_name, single.active_nonempty_shaders,
               single.unique_routine_groups, bucket_ir_ops, unique_jit_weight,
               single.key_count, single.max_surface_closures,
               single.may_have_emission, single.may_have_holdout,
               single.may_have_bssrdf);
  }
  plan.buckets.push_back(std::move(single));
  return plan;
}

void finalize_bucket_metadata(const SceneData &scene,
                              PathSurfaceBucketSpec &spec) noexcept {
  const auto &compilation = scene.shader_runtime->compilation;
  const auto count = compilation.table.shader_count;
  spec.entry_usage =
      masked_entry_usage(scene, spec.active_shader_mask);
  std::uint32_t max_closures = 1u;
  bool may_emit = false;
  bool may_holdout = spec.entry_usage.node_types_used[abi::NODE_CLOSURE_HOLDOUT];
  bool may_bssrdf = false;
  bool may_transparent = false;
  bool may_portal =
      (scene.shader_runtime->kernel_features & shaders::kernel_feature_node_portal) != 0u;
  std::uint32_t active_nonempty = 0u;

  const bool has_ir =
      compilation.table.ir.valid &&
      compilation.table.ir.shaders.size() == static_cast<std::size_t>(count);

  for (std::uint32_t i = 0u; i < count; ++i) {
    if (i >= spec.active_shader_mask.size() ||
        spec.active_shader_mask[i] == 0u) {
      continue;
    }
    const auto &meta = compilation.shader_metadata[i];
    const auto &entry = compilation.shader_surface_entry_usage[i];
    const auto flags =
        static_cast<std::uint32_t>(compilation.kernel_shaders[i].flags);
    max_closures = std::max(max_closures, meta.surface_num_closures);
    may_bssrdf = may_bssrdf || meta.has_surface_bssrdf;
    may_emit =
        may_emit ||
        (flags & static_cast<std::uint32_t>(abi::SD_HAS_EMISSION)) != 0u ||
        entry.node_types_used[abi::NODE_CLOSURE_EMISSION];
    may_holdout =
        may_holdout || entry.node_types_used[abi::NODE_CLOSURE_HOLDOUT];
    may_transparent =
        may_transparent ||
        (meta.surface_closure_usage.surface_closure_mask &
         abi::ClosureUsage::bit(shaders::closure::type_transparent)) != 0ull ||
        (flags & static_cast<std::uint32_t>(abi::SD_HAS_TRANSPARENT_SHADOW)) !=
            0u;
    if (has_ir &&
        !compilation.table.ir.shaders[i]
             .routine_for(abi::SHADER_TYPE_SURFACE)
             .empty()) {
      ++active_nonempty;
    }
  }
  spec.max_surface_closures = std::clamp<std::uint32_t>(
      max_closures, 1u, static_cast<std::uint32_t>(shaders::maximum_closure_capacity));
  spec.may_have_emission = may_emit;
  spec.may_have_holdout = may_holdout;
  spec.may_have_bssrdf =
      may_bssrdf &&
      ((scene.shader_runtime->kernel_features & shaders::kernel_feature_subsurface) != 0u);
  spec.may_have_transparent = may_transparent;
  spec.may_have_ray_portal = may_portal;
  spec.active_nonempty_shaders = active_nonempty;
  populate_bucket_bitmasks(spec, count, &compilation.table);
}

[[nodiscard]] UInt select_constant_word_range(
    std::span<const std::uint32_t> words, std::size_t lo, std::size_t hi,
    Expr<std::uint32_t> word_idx) noexcept {
  using namespace luisa::compute;
  const std::uint32_t first = words[lo];
  bool all_equal = true;
  for (std::size_t i = lo + 1u; i < hi; ++i) {
    if (words[i] != first) {
      all_equal = false;
      break;
    }
  }
  if (all_equal) {
    return first;
  }
  const std::size_t mid = lo + (hi - lo) / 2u;
  const UInt left = select_constant_word_range(words, lo, mid, word_idx);
  const UInt right = select_constant_word_range(words, mid, hi, word_idx);
  return select(left, right, word_idx >= static_cast<std::uint32_t>(mid));
}

[[nodiscard]] UInt select_constant_word(
    std::span<const std::uint32_t> words, Expr<std::uint32_t> word_idx) noexcept {
  using namespace luisa::compute;
  if (words.empty()) {
    return 0u;
  }
  return select_constant_word_range(words, 0u, words.size(), word_idx);
}

} // namespace

bool PathSurfaceBucketPlan::share_visibility(const PathKernelConfig &config) const noexcept {
  // Material-specific closures stay in the bucket. A common suffix uses
  // the same geometry and scatter projection as the optional post stage.
  // Also isolate shadow visibility into intersect_shadow when
  // post_closure_substage is active or when a single bucket holds a heavy
  // material set (matching executor.cpp's heavy single-bucket threshold), so
  // large surface/post-surface shading continuations stay free of OptiX
  // ray-tracing requirements and compile as pure compute kernels.
  const bool heavy_single_bucket =
      buckets.size() == 1u &&
      buckets[0].jit_weight >= 2500u &&
      buckets[0].unique_routine_groups >= 20u;
  if ((!multi_bucket() && !post_closure_substage && !heavy_single_bucket) ||
      !config.staged_surface_sort_annotation ||
      !config.parallel_surface_tasks || config.path_trace_enabled ||
      !config.tuning.post_closure_order.value_or(true) ||
      !config.surfaces.population || !config.scene->shader_runtime) {
    return false;
  }
  const auto features = config.scene->shader_runtime->kernel_features;
  return (features & shaders::kernel_feature_node_portal) == 0u;
}

std::vector<std::string_view>
PathSurfaceBucketPlan::producer_continuations() const {
  std::vector<std::string_view> names;
  if (post_closure_substage) {
    names.emplace_back(path_transition::shade_surface_post);
    return names;
  }
  names.reserve(buckets.size());
  for (const auto &b : buckets) {
    names.emplace_back(b.continuation_name);
  }
  return names;
}

UInt PathSurfaceBucketPlan::emit_bucket_index(
    Expr<std::uint32_t> shader_id) const noexcept {
  using namespace luisa::compute;
  if (buckets.size() <= 1u || shader_count == 0u) {
    return 0u;
  }
  const UInt s = min(UInt{shader_id}, UInt{shader_count - 1u});
  const UInt word_idx = s >> 5u;
  const UInt bit_mask = 1u << (s & 31u);
  UInt bucket = 0u;
  for (std::size_t b = 1u; b < buckets.size(); ++b) {
    const UInt w = select_constant_word(buckets[b].membership_words, word_idx);
    bucket = select(bucket, UInt{static_cast<std::uint32_t>(b)},
                    (w & bit_mask) != 0u);
  }
  return bucket;
}

UInt PathSurfaceBucketPlan::emit_dense_sort_key(
    std::size_t bucket_index, Expr<std::uint32_t> shader_id) const noexcept {
  using namespace luisa::compute;
  LUISA_ASSERT(bucket_index < buckets.size(),
               "Surface bucket index {} out of range {}.", bucket_index,
               buckets.size());
  const auto &spec = buckets[bucket_index];
  if (spec.key_count <= 1u) {
    return 0u;
  }
  if (!native_specialized ||
      (buckets.size() <= 1u && spec.key_count >= shader_count) ||
      shader_count == 0u) {
    return shader_id;
  }
  const UInt s = min(UInt{shader_id}, UInt{shader_count - 1u});
  const UInt word_idx = s >> 5u;
  const UInt bit_mask = 1u << (s & 31u);
  const UInt low_mask = bit_mask - 1u;
  const UInt w = select_constant_word(spec.sort_key_words, word_idx);
  const UInt base = select_constant_word(spec.sort_key_prefix_popcounts, word_idx);
  const UInt dense = min(base + popcount(w & low_mask), UInt{spec.key_count - 1u});
  return select(UInt{spec.key_count - 1u}, dense, (w & bit_mask) != 0u);
}

PathSurfaceBucketPlan make_path_surface_bucket_plan(
    const SceneData &scene, bool staged_surface_sorting,
    bool staged_surface_sort_annotation, bool path_trace_enabled,
    bool has_subsurface, bool force_large_bucket_split) noexcept {
  PathSurfaceBucketPlan plan{};
  plan.post_closure_substage = configured_post_closure_substage(
      scene, staged_surface_sort_annotation, path_trace_enabled);

  const bool can_specialize_native =
      !path_trace_enabled &&
      has_domain_metadata(scene) &&
      scene.shader_runtime->compilation.table.ir.valid &&
      scene.shader_runtime->compilation.table.ir.shaders.size() ==
          static_cast<std::size_t>(
              scene.shader_runtime->compilation.table.shader_count);

  if (!can_specialize_native) {
    PathSurfaceBucketSpec single{};
    single.continuation_name = path_transition::shade_surface;
    single.key_count = std::max(surface_key_range(scene), 1u);
    single.max_surface_closures =
        scene.shader_runtime
            ? std::clamp<std::uint32_t>(
                  static_cast<std::uint32_t>(
                      scene.shader_runtime->compilation.max_surface_closures),
                  1u, static_cast<std::uint32_t>(shaders::maximum_closure_capacity))
            : static_cast<std::uint32_t>(shaders::maximum_closure_capacity);
    single.may_have_bssrdf = has_subsurface;
    plan.buckets.push_back(std::move(single));
    return plan;
  }

  const auto &compilation = scene.shader_runtime->compilation;
  const auto count = compilation.table.shader_count;
  plan.shader_count = count;
  plan.native_specialized = true;

  const auto domain_mask = domain_shader_mask(
      scene, PathShaderDomain::surface_only);

  const auto mode = scene.tuning.surface_bucket_mode;
  const auto execution = platform::execution_policy(scene.device);
  std::size_t domain_active_nonempty = 0u;
  std::size_t domain_unique_jit_weight = 0u;
  const auto host_words = std::span<const std::uint32_t>{compilation.table.words};
  const auto &img_bindings = scene.shader_runtime->image_bindings;
  const auto &vt = scene.virtual_texture_cache;
  const bool direct_isotropic =
      texture_mip_mode_uses_mipmaps(scene.direct_texture_mip_mode) ||
      (vt && texture_mip_mode_uses_mipmaps(vt->mip_mode()));
  const auto direct_slot_query =
      [&](std::int32_t image_id) noexcept
      -> std::optional<shaders::DirectImageSlotInfo> {
    if (scene.shader_runtime->udim.needs_lookup(image_id) || image_id < 0 ||
        static_cast<std::size_t>(image_id) >= img_bindings.size()) {
      return std::nullopt;
    }
    if (vt && !vt->eager_fallback_active() &&
        vt->is_virtual_binding(image_id)) {
      return std::nullopt;
    }
    if (direct_isotropic && scene.direct_image_mip_descs) {
      return std::nullopt;
    }
    const auto &b = img_bindings[static_cast<std::size_t>(image_id)];
    if ((b.sampler & (image_load_failed_flag |
                      image_ptex_flag)) != 0u ||
        (b.sampler & image_interpolation_mask) == 2u) {
      return std::nullopt;
    }
    return shaders::DirectImageSlotInfo{
        .texture_slot = b.texture_slot,
        .channel_mode = (b.sampler & image_channel_mode_mask) >>
                        image_channel_mode_shift};
  };
  std::vector<RoutineGroup> groups;
  std::vector<std::uint32_t> inactive_or_empty_shaders;
  for (std::uint32_t i = 0u; i < count; ++i) {
    if (i < domain_mask.size() && domain_mask[i] == 0u) {
      inactive_or_empty_shaders.push_back(i);
      continue;
    }
    const auto &routine =
        compilation.table.ir.shaders[i].routine_for(abi::SHADER_TYPE_SURFACE);
    if (routine.empty()) {
      inactive_or_empty_shaders.push_back(i);
      continue;
    }
    ++domain_active_nonempty;
    const auto &meta = compilation.shader_metadata[i];
    const auto &entry = compilation.shader_surface_entry_usage[i];
    const auto flags =
        static_cast<std::uint32_t>(compilation.kernel_shaders[i].flags);
    const bool has_emit =
        (flags & static_cast<std::uint32_t>(abi::SD_HAS_EMISSION)) != 0u ||
        entry.node_types_used[abi::NODE_CLOSURE_EMISSION];
    const bool has_hold = entry.node_types_used[abi::NODE_CLOSURE_HOLDOUT];
    constexpr std::uint64_t heavy_closure_mask =
        abi::ClosureUsage::bit(shaders::closure::type_microfacet_ggx_glass) |
        abi::ClosureUsage::bit(shaders::closure::type_microfacet_beckmann_glass) |
        abi::ClosureUsage::bit(
            shaders::closure::type_microfacet_multi_ggx_glass) |
        abi::ClosureUsage::bit(
            shaders::closure::type_microfacet_ggx_refraction) |
        abi::ClosureUsage::bit(
            shaders::closure::type_microfacet_beckmann_refraction) |
        abi::ClosureUsage::bit(shaders::closure::type_thin_glass_transmission) |
        abi::ClosureUsage::bit(shaders::closure::type_hair_reflection) |
        abi::ClosureUsage::bit(shaders::closure::type_hair_transmission) |
        abi::ClosureUsage::bit(shaders::closure::type_hair_chiang) |
        abi::ClosureUsage::bit(shaders::closure::type_hair_huang) |
        abi::ClosureUsage::bit(shaders::closure::type_sheen);
    const bool has_concrete_closure_mask =
        meta.surface_closure_usage.surface_closure_mask != ~0ull;
    const bool heavy_model =
        meta.surface_num_closures > 4u ||
        (has_concrete_closure_mask &&
         ((meta.surface_closure_usage.surface_closure_mask &
           heavy_closure_mask) != 0ull ||
          meta.surface_closure_usage.has_fresnel(
              abi::ClosureUsage::fresnel_anisotropic)));

    bool merged = false;
    for (auto &g : groups) {
      if (compiler::can_merge_svm_blocks_structurally(
              host_words, *g.routine, routine, false, direct_slot_query,
              scene.tuning.svm_structural_dedup)) {
        g.shader_ids.push_back(i);
        g.max_closures = std::max(g.max_closures, meta.surface_num_closures);
        g.has_bssrdf = g.has_bssrdf || meta.has_surface_bssrdf;
        g.is_heavy_closure_model = g.is_heavy_closure_model || heavy_model;
        g.has_emission = g.has_emission || has_emit;
        g.has_holdout = g.has_holdout || has_hold;
        merged = true;
        break;
      }
    }
    if (!merged) {
      const auto raw_weight = compiler::svm_block_jit_weight(
          routine, host_words, abi::SHADER_TYPE_SURFACE,
          shaders::kernel_feature_node_mask_surface, false);
      domain_unique_jit_weight += raw_weight;
      RoutineGroup g{};
      g.shader_ids.push_back(i);
      g.routine = &routine;
      g.max_closures = meta.surface_num_closures;
      g.ir_ops = count_ir_ops(routine);
      g.jit_weight = std::max<std::size_t>(raw_weight, 1u);
      g.raw_jit_weight = raw_weight;
      g.has_bssrdf = meta.has_surface_bssrdf;
      g.is_heavy_closure_model = heavy_model;
      g.has_emission = has_emit;
      g.has_holdout = has_hold;
      groups.push_back(std::move(g));
    }
  }
  const std::size_t jit_weight_cap =
      std::max<std::size_t>(scene.tuning.svm_jit_max_weight, 1u);
  const bool explicit_weight_env = scene.tuning.svm_jit_max_weight_explicit;
  std::size_t bucket_weight_cap = jit_weight_cap;
  if (!explicit_weight_env && execution.is_gpu()) {
    bucket_weight_cap = std::min<std::size_t>(jit_weight_cap, 9000u);
  }
  const SurfaceBucketMode effective_mode = [&]() noexcept {
    if (mode != SurfaceBucketMode::auto_select &&
        mode != SurfaceBucketMode::dedup_bytecode_vm) {
      return mode;
    }
    if (force_large_bucket_split) {
      return SurfaceBucketMode::large_only;
    }
    // Avoid extra dispatches when every active material fits a single
    // compiled GPU bucket. Keep distinct subsurface paths separate.
    if (!has_subsurface && execution.is_gpu() &&
        groups.size() <= scene.tuning.svm_jit_max_shaders &&
        domain_unique_jit_weight <= bucket_weight_cap) {
      return SurfaceBucketMode::single_bucket;
    }
    return SurfaceBucketMode::large_only;
  }();
  const bool allow_multi_bucket =
      staged_surface_sort_annotation && staged_surface_sorting &&
      effective_mode != SurfaceBucketMode::single_bucket && count > 1u;

  if (!allow_multi_bucket) {
    return make_single_bucket_plan(scene, plan, domain_mask, groups, count,
                                   domain_unique_jit_weight, true);
  }

  std::sort(groups.begin(), groups.end(),
            [](const RoutineGroup &a, const RoutineGroup &b) noexcept {
              const bool a_heavy_closures = a.max_closures > 2u;
              const bool b_heavy_closures = b.max_closures > 2u;
              const bool a_multi = a.max_closures > 1u;
              const bool b_multi = b.max_closures > 1u;
              const bool a_special = a.has_emission || a.has_holdout;
              const bool b_special = b.has_emission || b.has_holdout;
              return std::tuple{a.has_bssrdf, a.is_heavy_closure_model,
                                a_heavy_closures, a_multi, a_special,
                                a.max_closures, a.ir_ops,
                                a.shader_ids.front()} <
                     std::tuple{b.has_bssrdf, b.is_heavy_closure_model,
                                b_heavy_closures, b_multi, b_special,
                                b.max_closures, b.ir_ops,
                                b.shader_ids.front()};
            });

  std::size_t total_active_nonempty = 0u;
  std::size_t total_jit_weight = 0u;
  std::size_t pure_simple_shaders = 0u;
  std::size_t pure_simple_weight = 0u;
  std::size_t pure_simple_groups = 0u;
  std::size_t simple_single_closure_shaders = 0u;
  std::size_t simple_single_closure_weight = 0u;
  std::size_t simple_single_closure_groups = 0u;
  std::size_t low_closure_non_bssrdf_shaders = 0u;
  std::size_t low_closure_non_bssrdf_weight = 0u;
  std::size_t low_closure_non_bssrdf_groups = 0u;
  std::size_t compact_non_bssrdf_shaders = 0u;
  std::size_t compact_non_bssrdf_weight = 0u;
  std::size_t compact_non_bssrdf_groups = 0u;
  std::size_t non_bssrdf_shaders = 0u;
  std::size_t non_bssrdf_weight = 0u;
  std::size_t non_bssrdf_groups = 0u;
  for (const auto &g : groups) {
    total_active_nonempty += g.shader_ids.size();
    total_jit_weight += g.jit_weight;
    if (!g.has_bssrdf) {
      non_bssrdf_shaders += g.shader_ids.size();
      non_bssrdf_weight += g.jit_weight;
      ++non_bssrdf_groups;
      if (!g.is_heavy_closure_model) {
        compact_non_bssrdf_shaders += g.shader_ids.size();
        compact_non_bssrdf_weight += g.jit_weight;
        ++compact_non_bssrdf_groups;
        if (g.max_closures <= 2u) {
          low_closure_non_bssrdf_shaders += g.shader_ids.size();
          low_closure_non_bssrdf_weight += g.jit_weight;
          ++low_closure_non_bssrdf_groups;
        }
        if (g.max_closures <= 1u) {
          simple_single_closure_shaders += g.shader_ids.size();
          simple_single_closure_weight += g.jit_weight;
          ++simple_single_closure_groups;
          if (!g.has_emission && !g.has_holdout) {
            pure_simple_shaders += g.shader_ids.size();
            pure_simple_weight += g.jit_weight;
            ++pure_simple_groups;
          }
        }
      }
    }
  }

  const std::size_t max_per_bucket = configured_bucket_max_shaders(scene);
  const std::size_t jit_shader_cap =
      std::max<std::size_t>(scene.tuning.svm_jit_max_shaders, 1u);

  std::vector<std::size_t> suffix_min_buckets(groups.size() + 1u, 0u);
  for (std::size_t i = groups.size(); i-- > 0u;) {
    std::size_t g_cnt = 1u;
    std::size_t w = groups[i].jit_weight;
    std::size_t j = i + 1u;
    while (j < groups.size() &&
           g_cnt + 1u <= jit_shader_cap &&
           w + groups[j].jit_weight <= bucket_weight_cap) {
      ++g_cnt;
      w += groups[j].jit_weight;
      ++j;
    }
    suffix_min_buckets[i] = 1u + suffix_min_buckets[j];
  }
  const std::size_t min_buckets_for_jit = suffix_min_buckets[0u];

  const std::size_t max_buckets_allowed = std::min<std::size_t>(
      path_transition::max_surface_buckets, groups.size());
  std::size_t bucket_count = 1u;
  if ((total_active_nonempty > max_per_bucket || min_buckets_for_jit > 1u) &&
      groups.size() >= 2u) {
    const std::size_t shader_buckets = std::clamp<std::size_t>(
        (total_active_nonempty + max_per_bucket - 1u) / max_per_bucket,
        2u, 4u);
    bucket_count = std::clamp<std::size_t>(
        std::max(shader_buckets, min_buckets_for_jit), 2u,
        max_buckets_allowed);
  } else if (effective_mode == SurfaceBucketMode::split_closures &&
             simple_single_closure_groups >= 3u &&
             simple_single_closure_groups < groups.size() &&
             (groups.size() - simple_single_closure_groups) >= 2u) {
    bucket_count = 2u;
  }

  if (bucket_count <= 1u) {
    return make_single_bucket_plan(scene, plan, domain_mask, groups, count,
                                   total_jit_weight, true);
  }

  // Partition sorted routine groups into `bucket_count` contiguous slices so
  // every bucket fits within DirectJitTranslator's group and weight budgets
  // whenever feasible (`min_buckets_for_jit <= bucket_count`), while snapping
  // Bucket 0 to the single-closure boundary when compatible.
  std::vector<std::size_t> group_cuts;
  if (bucket_count == 2u) {
    std::size_t cut = groups.size() / 2u;
    const auto fits_slice = [&](std::size_t slice_groups,
                                std::size_t weight) noexcept {
      return slice_groups <= jit_shader_cap && weight <= bucket_weight_cap;
    };
    const auto non_degenerate = [&](std::size_t g_cnt,
                                    std::size_t s_cnt) noexcept {
      return g_cnt >= 3u && s_cnt * 5u >= total_active_nonempty;
    };
    const bool has_bssrdf_groups = non_bssrdf_groups < groups.size();
    if ((!has_bssrdf_groups ||
         low_closure_non_bssrdf_groups * 2u >= non_bssrdf_groups) &&
        low_closure_non_bssrdf_groups < groups.size() &&
        non_degenerate(low_closure_non_bssrdf_groups,
                       low_closure_non_bssrdf_shaders) &&
        (groups[low_closure_non_bssrdf_groups].has_bssrdf ||
         groups.back().max_closures >= 4u) &&
        fits_slice(low_closure_non_bssrdf_groups,
                   low_closure_non_bssrdf_weight) &&
        fits_slice(groups.size() - low_closure_non_bssrdf_groups,
                   total_jit_weight - low_closure_non_bssrdf_weight)) {
      cut = low_closure_non_bssrdf_groups;
    } else if (compact_non_bssrdf_groups < non_bssrdf_groups &&
               (!has_bssrdf_groups ||
                compact_non_bssrdf_groups * 2u >= non_bssrdf_groups) &&
               non_degenerate(compact_non_bssrdf_groups,
                              compact_non_bssrdf_shaders) &&
               fits_slice(compact_non_bssrdf_groups,
                          compact_non_bssrdf_weight) &&
               fits_slice(groups.size() - compact_non_bssrdf_groups,
                          total_jit_weight - compact_non_bssrdf_weight)) {
      cut = compact_non_bssrdf_groups;
    } else if (has_bssrdf_groups &&
               non_bssrdf_groups >= 1u &&
               fits_slice(non_bssrdf_groups, non_bssrdf_weight) &&
               fits_slice(groups.size() - non_bssrdf_groups,
                          total_jit_weight - non_bssrdf_weight)) {
      cut = non_bssrdf_groups;
    } else if (pure_simple_groups < groups.size() &&
               non_degenerate(pure_simple_groups, pure_simple_shaders) &&
               fits_slice(pure_simple_groups, pure_simple_weight) &&
               fits_slice(groups.size() - pure_simple_groups,
                          total_jit_weight - pure_simple_weight)) {
      cut = pure_simple_groups;
    } else if (simple_single_closure_groups < groups.size() &&
               non_degenerate(simple_single_closure_groups,
                              simple_single_closure_shaders) &&
               fits_slice(simple_single_closure_groups,
                          simple_single_closure_weight) &&
               fits_slice(groups.size() - simple_single_closure_groups,
                          total_jit_weight - simple_single_closure_weight)) {
      cut = simple_single_closure_groups;
    } else {
      std::size_t acc_s = 0u;
      std::size_t acc_w = 0u;
      std::size_t best_cut = 1u;
      std::size_t best_diff = std::numeric_limits<std::size_t>::max();
      bool found_feasible = false;
      for (std::size_t gi = 0u; gi + 1u < groups.size(); ++gi) {
        acc_s += groups[gi].shader_ids.size();
        acc_w += groups[gi].jit_weight;
        const std::size_t slice_groups = gi + 1u;
        const std::size_t rem_groups = groups.size() - slice_groups;
        const std::size_t rem_w = total_jit_weight - acc_w;
        const bool feasible =
            fits_slice(slice_groups, acc_w) && fits_slice(rem_groups, rem_w);
        const std::size_t diff =
            acc_w > rem_w ? (acc_w - rem_w) : (rem_w - acc_w);
        if (feasible && (!found_feasible || diff < best_diff)) {
          found_feasible = true;
          best_diff = diff;
          best_cut = gi + 1u;
        } else if (!found_feasible && diff < best_diff) {
          best_diff = diff;
          best_cut = gi + 1u;
        }
      }
      cut = best_cut;
    }
    group_cuts = {0u, cut, groups.size()};
  } else {
    group_cuts.push_back(0u);
    std::size_t start = 0u;
    std::size_t remaining_weight = total_jit_weight;
    std::size_t remaining_shaders = total_active_nonempty;
    const bool jit_feasible = min_buckets_for_jit <= bucket_count;
    for (std::size_t b = 0u; b + 1u < bucket_count; ++b) {
      const std::size_t buckets_left = bucket_count - b;
      const std::size_t rem_buckets = buckets_left - 1u;
      const std::size_t target_weight =
          (remaining_weight + buckets_left - 1u) / buckets_left;
      const std::size_t max_end = groups.size() - rem_buckets;
      std::size_t end = start + 1u;
      std::size_t acc_weight = groups[start].jit_weight;
      std::size_t acc_shaders = groups[start].shader_ids.size();
      std::size_t acc_groups = 1u;
      if (jit_feasible) {
        while (end < max_end && suffix_min_buckets[end] > rem_buckets) {
          acc_weight += groups[end].jit_weight;
          acc_shaders += groups[end].shader_ids.size();
          ++acc_groups;
          ++end;
        }
        while (end < max_end) {
          if (b == 0u && groups[end - 1u].max_closures <= 1u &&
              groups[end].max_closures > 1u &&
              suffix_min_buckets[end] <= rem_buckets) {
            break;
          }
          const std::size_t next_s = groups[end].shader_ids.size();
          const std::size_t next_w = groups[end].jit_weight;
          if (acc_weight >= target_weight ||
              acc_groups + 1u > jit_shader_cap ||
              acc_weight + next_w > bucket_weight_cap) {
            break;
          }
          acc_weight += next_w;
          acc_shaders += next_s;
          ++acc_groups;
          ++end;
        }
      } else {
        const std::size_t target_shaders =
            (remaining_shaders + buckets_left - 1u) / buckets_left;
        while (end < max_end && acc_weight < target_weight &&
               acc_shaders < target_shaders) {
          acc_weight += groups[end].jit_weight;
          acc_shaders += groups[end].shader_ids.size();
          ++end;
        }
      }
      remaining_weight -= acc_weight;
      remaining_shaders -= acc_shaders;
      group_cuts.push_back(end);
      start = end;
    }
    group_cuts.push_back(groups.size());
  }

  std::vector<PathSurfaceBucketSpec> raw_buckets(bucket_count);
  std::vector<std::size_t> raw_ir_ops(bucket_count, 0u);
  std::vector<std::size_t> raw_jit_weights(bucket_count, 0u);
  std::vector<bool> raw_is_bytecode_vm(bucket_count, false);
  for (std::size_t b = 0u; b < bucket_count; ++b) {
    auto &spec = raw_buckets[b];
    spec.active_shader_mask.assign(count, 0u);
    spec.unique_routine_groups =
        static_cast<std::uint32_t>(group_cuts[b + 1u] - group_cuts[b]);
    for (std::size_t gi = group_cuts[b]; gi < group_cuts[b + 1u]; ++gi) {
      for (const std::uint32_t sid : groups[gi].shader_ids) {
        if (sid < count) {
          spec.active_shader_mask[sid] = 1u;
        }
      }
    }
    if (b == 0u) {
      // Route empty/background-only shader indices to Bucket 0 ($default no-op)
      // so every shader ID in [0, count) belongs to exactly one bucket.
      for (const std::uint32_t sid : inactive_or_empty_shaders) {
        if (sid < count) {
          spec.active_shader_mask[sid] = 1u;
        }
      }
    }
    std::size_t bucket_ir_ops = 0u;
    std::size_t bucket_jit_weight = 0u;
    std::size_t bucket_nonempty_weight_groups = 0u;
    for (std::size_t gi = group_cuts[b]; gi < group_cuts[b + 1u]; ++gi) {
      bucket_ir_ops += groups[gi].ir_ops;
      bucket_jit_weight += groups[gi].raw_jit_weight;
      if (groups[gi].raw_jit_weight > 0u) {
        ++bucket_nonempty_weight_groups;
      }
    }
    raw_ir_ops[b] = bucket_ir_ops;
    raw_jit_weights[b] = bucket_jit_weight;
    raw_is_bytecode_vm[b] =
        scene.tuning.svm_backend == SvmBackendMode::bytecode_vm ||
        bucket_nonempty_weight_groups > jit_shader_cap ||
        bucket_jit_weight > jit_weight_cap;
    spec.jit_weight = static_cast<std::uint32_t>(bucket_jit_weight);
    finalize_bucket_metadata(scene, spec);
  }

  const auto svm_policy = svm_compilation_policy(
      scene.device, scene.tuning.simd_svm_chunk_groups,
      scene.tuning.simd_svm_chunk_weight);
  const bool can_dedup_bytecode_vm =
      (mode == SurfaceBucketMode::auto_select ||
       mode == SurfaceBucketMode::dedup_bytecode_vm) &&
      !force_large_bucket_split &&
      execution.is_gpu() &&
      scene.tuning.svm_backend != SvmBackendMode::direct_jit &&
      svm_policy.chunk_groups == 0u;

  if (can_dedup_bytecode_vm) {
    const unsigned max_fused_range =
        scene.device.compute_max_shared_memory_size() >= 20480u ? 4096u : 256u;
    std::vector<BytecodeVmBucketSignature> final_sigs;
    std::vector<bool> final_is_vm;
    std::vector<std::size_t> final_ir_ops;
    std::vector<std::size_t> final_jit_weights;
    for (std::size_t b = 0u; b < bucket_count; ++b) {
      const auto src_sig =
          compute_bytecode_vm_bucket_signature(scene, raw_buckets[b]);
      std::size_t merge_target = plan.buckets.size();
      if (raw_is_bytecode_vm[b]) {
        for (std::size_t k = 0u; k < plan.buckets.size(); ++k) {
          if (final_is_vm[k] &&
              final_sigs[k] == src_sig &&
              plan.buckets[k].key_count + raw_buckets[b].key_count <=
                  max_fused_range) {
            merge_target = k;
            break;
          }
        }
      }
      if (merge_target < plan.buckets.size()) {
        auto &dst = plan.buckets[merge_target];
        const auto &src = raw_buckets[b];
        for (std::uint32_t sid = 0u; sid < count; ++sid) {
          if (src.active_shader_mask[sid] != 0u) {
            dst.active_shader_mask[sid] = 1u;
          }
        }
        dst.unique_routine_groups += src.unique_routine_groups;
        final_ir_ops[merge_target] += raw_ir_ops[b];
        final_jit_weights[merge_target] += raw_jit_weights[b];
        dst.jit_weight = static_cast<std::uint32_t>(final_jit_weights[merge_target]);
        finalize_bucket_metadata(scene, dst);
        LUISA_ASSERT(
            compute_bytecode_vm_bucket_signature(scene, dst) == final_sigs[merge_target],
            "Merged BytecodeVm bucket altered specialization signature.");
      } else {
        plan.buckets.push_back(std::move(raw_buckets[b]));
        final_sigs.push_back(src_sig);
        final_is_vm.push_back(raw_is_bytecode_vm[b]);
        final_ir_ops.push_back(raw_ir_ops[b]);
        final_jit_weights.push_back(raw_jit_weights[b]);
      }
    }
    raw_ir_ops = std::move(final_ir_ops);
    raw_jit_weights = std::move(final_jit_weights);
    if (plan.buckets.size() == 1u &&
        plan.buckets[0].active_nonempty_shaders < count) {
      plan.buckets[0].key_count = std::max<std::uint32_t>(
          plan.buckets[0].active_nonempty_shaders + 1u, 1u);
    }
    if (plan.buckets.size() < bucket_count) {
      LUISA_INFO("Psycles deduplicated {} -> {} specialization-equivalent "
                 "BytecodeVm surface buckets.",
                 bucket_count, plan.buckets.size());
    }
  } else {
    plan.buckets = std::move(raw_buckets);
  }

  for (std::size_t b = 0u; b < plan.buckets.size(); ++b) {
    auto &spec = plan.buckets[b];
    spec.continuation_name =
        b == 0u
            ? path_transition::shade_surface
            : path_transition::shade_surface_bucket_name(
                  static_cast<unsigned>(b));
    LUISA_INFO("Psycles surface bucket[{}] '{}': active_nonempty={} "
               "unique_groups={} ir_ops={} jit_weight={} sort_keys={} "
               "max_closures={} emit={} holdout={} bssrdf={}.",
               b, spec.continuation_name, spec.active_nonempty_shaders,
               spec.unique_routine_groups, raw_ir_ops[b], raw_jit_weights[b],
               spec.key_count, spec.max_surface_closures,
               spec.may_have_emission, spec.may_have_holdout,
               spec.may_have_bssrdf);
  }
  return plan;
}

PathSurfaceBucketPlan
make_path_surface_bucket_plan(const PathKernelConfig &config) noexcept {
  if (config.cached_surface_buckets != nullptr) {
    return *config.cached_surface_buckets;
  }
  return make_path_surface_bucket_plan(
      *config.scene, config.staged_surface_sorting,
      config.staged_surface_sort_annotation, config.path_trace_enabled,
      config.has_subsurface);
}

} // namespace psycles::render::detail
