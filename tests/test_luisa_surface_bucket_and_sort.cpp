#include "cornell_scene.h"
#include "cycles_svm_volume_scene_fixture.h"
#include "../src/render/schedule/queues/surface_buckets.h"
#include "../src/render/schedule/queues/surface_queue.h"
#include "../src/render/schedule/queues/surface_sort.h"
#include "../src/render/schedule/executor.h"
#include "../src/render/schedule/memory/vram_residency_planner.h"
#include "../src/render/schedule/transitions.h"
#include "../src/render/shaders/context/kernel_globals.h"
#include "../src/render/shaders/context/program_data.h"
#include "../src/render/world/scene_data.h"
#include "../src/render/world/shaders/geometry.h"
#include "../src/render/world/shaders/objects.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/translator.h>
#include <psycles/io/image.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/coro/radix_sort.h>
#include <luisa/coro/schedulers/wavefront.h>
#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace luisa::compute;
using namespace luisa::compute::coro;
using namespace psycles::render::detail;
namespace abi = psycles::compiler::svm;

constexpr unsigned kSentinelPadding = 17u;
constexpr unsigned kInvalidSlot = ~0u;

[[nodiscard]] std::shared_ptr<SceneData> make_heavy_bucket_scene(
    Device &device, unsigned shader_count, unsigned empty_prefix,
    unsigned cheap_count, unsigned bssrdf_tail, bool with_emit_holdout) {
  auto scene = std::make_shared<SceneData>();
  scene->device = device;
  scene->tuning.surface_bucket_mode = psycles::render::SurfaceBucketMode::auto_select;
  scene->shader_runtime = std::make_unique<ShaderRuntime>();
  auto &comp = scene->shader_runtime->compilation;
  comp.table.valid = true;
  comp.table.shader_count = shader_count;
  comp.table.words.resize(shader_count * 4u, 0u);
  comp.table.ir.valid = true;
  comp.table.ir.shaders.resize(shader_count);
  comp.shader_metadata.resize(shader_count);
  comp.shader_surface_entry_usage.resize(shader_count);
  comp.kernel_shaders.resize(shader_count);

  const auto make_op = [shader_count](unsigned i, abi::ShaderNodeType opcode,
                                      std::uint32_t slot) noexcept {
    abi::SvmOpIr op{};
    op.instruction.opcode = opcode;
    op.instruction.payload_offset = (i * 4u) % (shader_count * 4u);
    op.instruction.payload_word_count = 1u + (slot & 3u);
    return op;
  };

  for (unsigned i = 0u; i < shader_count; ++i) {
    comp.table.words[i * 4u] = i + 1u;
    if (i < empty_prefix) {
      comp.shader_metadata[i].surface_num_closures = 1u;
      continue;
    }
    auto &ops = comp.table.ir.shaders[i].routines[0u];
    const unsigned active_idx = i - empty_prefix;
    if (active_idx < cheap_count) {
      ops.push_back(make_op(i, abi::NODE_MIX, 0u));
      ops.push_back(make_op(i, abi::NODE_CLOSURE_BSDF, 1u));
      comp.shader_metadata[i].surface_num_closures = 1u;
    } else {
      for (unsigned k = 0u; k < 100u; ++k) {
        ops.push_back(make_op(i, abi::NODE_TEX_NOISE, k));
      }
      ops.push_back(make_op(i, abi::NODE_CLOSURE_BSDF, 0u));
      comp.shader_metadata[i].surface_num_closures = 3u;
    }
    if (bssrdf_tail > 0u && i >= shader_count - bssrdf_tail) {
      comp.shader_metadata[i].has_surface_bssrdf = true;
    }
    if (with_emit_holdout && i == empty_prefix + 3u) {
      comp.kernel_shaders[i].flags = static_cast<int>(abi::SD_HAS_EMISSION);
      comp.shader_surface_entry_usage[i]
          .node_types_used[abi::NODE_CLOSURE_EMISSION] = true;
    }
    if (with_emit_holdout && i == empty_prefix + 5u) {
      comp.shader_surface_entry_usage[i]
          .node_types_used[abi::NODE_CLOSURE_HOLDOUT] = true;
    }
  }
  if (bssrdf_tail > 0u) {
    scene->shader_runtime->kernel_features =
        psycles::render::shaders::kernel_feature_subsurface;
  }
  return scene;
}

[[nodiscard]] std::shared_ptr<SceneData> make_finalized_kernel_globals_fixture(
    Device &device, Stream &stream) {
  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};

  psycles::scene::SceneSnapshot snapshot;
  psycles::scene::ensure_source_metadata(snapshot).object_count = 1u;
  const auto identities = abi::plan_object_identities(snapshot);
  const auto particles = abi::pack_particle_table({});
  abi::CompiledShaderTable compilation;
  compilation.table.valid = true;
  compilation.table.shader_count = 1u;
  compilation.table.words = {0u};
  compilation.shader_metadata.resize(1u);
  compilation.shader_surface_entry_usage.resize(1u);
  compilation.kernel_shaders.resize(1u);
  auto geometry_img = build_geometry_scene_image(
      snapshot, compilation, {}, identities, {}, {}, {}, {}, {});
  auto objects_img = build_object_scene_image(
      snapshot, identities, particles, geometry_img, {}, {}, {});

  psycles::test_support::initialize_volume_fixture(
      scene, stream, std::move(compilation), {abi::KernelObject{}}, {0u});
  scene->shader_runtime->geometry->image = std::move(geometry_img);
  scene->shader_runtime->objects->image = std::move(objects_img);
  return scene;
}

[[nodiscard]] bool check_homogeneous_and_single_bucket_plan(
    Device &device, Stream &stream) {
  constexpr unsigned shader_count = 96u;
  constexpr unsigned empty_prefix = 11u;
  if (device.backend_name() != "fallback") {
    auto homo_scene = make_heavy_bucket_scene(device, shader_count, empty_prefix,
                                              0u, 0u, false);
    const auto auto_plan =
        make_path_surface_bucket_plan(*homo_scene, true, true, false, false, false);
    if (auto_plan.buckets.size() != 1u) {
      std::cerr << "Expected default auto_select on homogeneous BytecodeVm scene to deduplicate to 1 bucket, got "
                << auto_plan.buckets.size() << '\n';
      return false;
    }
    homo_scene->tuning.surface_bucket_mode =
        psycles::render::SurfaceBucketMode::dedup_bytecode_vm;
    const auto dedup_plan =
        make_path_surface_bucket_plan(*homo_scene, true, true, false, false, false);
    if (dedup_plan.buckets.size() != 1u) {
      std::cerr << "Expected explicit dedup_bytecode_vm alias on homogeneous scene to deduplicate to 1 bucket, got "
                << dedup_plan.buckets.size() << '\n';
      return false;
    }
    homo_scene->tuning.surface_bucket_mode =
        psycles::render::SurfaceBucketMode::large_only;
    const auto large_plan =
        make_path_surface_bucket_plan(*homo_scene, true, true, false, false, false);
    if (large_plan.buckets.size() != path_transition::max_surface_buckets) {
      std::cerr << "Expected explicit large_only to preserve 8 buckets, got "
                << large_plan.buckets.size() << '\n';
      return false;
    }
  }

  auto scene = make_heavy_bucket_scene(device, shader_count, empty_prefix, 0u, 0u,
                                       true);
  scene->tuning.surface_bucket_mode = psycles::render::SurfaceBucketMode::single_bucket;
  const auto plan =
      make_path_surface_bucket_plan(*scene, true, true, false, false, false);
  if (device.backend_name() == "fallback") {
    return !plan.buckets.empty();
  }
  if (plan.buckets.size() != 1u) {
    std::cerr << "Expected explicit single_bucket plan to contain 1 bucket, got "
              << plan.buckets.size() << '\n';
    return false;
  }
  const auto &b = plan.buckets[0u];
  if (b.continuation_name != std::string_view{path_transition::shade_surface} ||
      b.active_nonempty_shaders != shader_count - empty_prefix ||
      b.unique_routine_groups != shader_count - empty_prefix ||
      b.key_count != (shader_count - empty_prefix) + 1u ||
      !b.may_have_emission || !b.may_have_holdout || b.may_have_bssrdf ||
      b.max_surface_closures != 3u ||
      !b.entry_usage.node_types_used[abi::NODE_CLOSURE_EMISSION] ||
      !b.entry_usage.node_types_used[abi::NODE_CLOSURE_HOLDOUT]) {
    std::cerr << "Explicit single-bucket metadata/capability check failed\n";
    return false;
  }

  auto bucket_out = device.create_buffer<unsigned>(shader_count);
  auto key_out = device.create_buffer<unsigned>(shader_count);
  Kernel1D k = [&](BufferUInt bo, BufferUInt ko) {
    const auto sid = dispatch_x();
    bo.write(sid, plan.emit_bucket_index(sid));
    ko.write(sid, plan.emit_dense_sort_key(0u, sid));
  };
  auto shader = device.compile(k);
  std::vector<unsigned> buckets(shader_count, kInvalidSlot);
  std::vector<unsigned> keys(shader_count, kInvalidSlot);
  stream << shader(bucket_out, key_out).dispatch(shader_count)
         << bucket_out.copy_to(buckets.data()) << key_out.copy_to(keys.data())
         << synchronize();
  for (unsigned s = 0u; s < shader_count; ++s) {
    if (buckets[s] != 0u) {
      std::cerr << "Expected bucket 0 for sid=" << s << ", got " << buckets[s]
                << '\n';
      return false;
    }
    const unsigned expected =
        s < empty_prefix ? (shader_count - empty_prefix) : (s - empty_prefix);
    if (keys[s] != expected) {
      std::cerr << "Dense key mismatch at sid=" << s << ": got " << keys[s]
                << " expected " << expected << '\n';
      return false;
    }
  }
  return true;
}

void clear_shader_static_metadata(abi::ShaderCompileMetadata &m) noexcept {
  m.may_have_thin_film = false;
  m.surface_closure_usage = abi::ClosureUsage::none();
  m.mix_blend_mask = 0u;
  m.normal_map_space_mask = 0u;
  m.normal_map_uses_original_base = false;
  m.noise_may_have_distortion = false;
  m.noise_may_need_color = false;
  m.tex_coord_mask = 0u;
  m.bump_uses_object_space = false;
  m.curves_may_extrapolate = false;
  m.math_type_mask = 0ull;
  m.vector_math_type_mask = 0ull;
  m.mapping_type_mask = 0u;
  m.mapping_may_rotate = false;
  m.map_range_type_mask = 0u;
  m.voronoi_dimension_mask = 0u;
  m.voronoi_feature_mask = 0u;
  m.voronoi_metric_mask = 0u;
  m.voronoi_may_have_detail = false;
  m.voronoi_may_normalize = false;
  m.voronoi_may_need_color = false;
  m.voronoi_may_need_position = false;
  m.voronoi_may_need_radius = false;
  m.wave_type_mask = 0u;
  m.wave_profile_mask = 0u;
  m.wave_may_have_distortion = false;
}

[[nodiscard]] bool check_specialization_equivalent_bytecode_vm_dedup(
    Device &device, Stream &stream) {
  if (device.backend_name() == "fallback") {
    return true;
  }
  constexpr unsigned empty_prefix = 8u;
  constexpr unsigned active_count = 800u;
  constexpr unsigned shader_count = empty_prefix + active_count;
  auto scene = make_heavy_bucket_scene(device, shader_count, empty_prefix, 0u, 0u,
                                       false);
  auto &comp = scene->shader_runtime->compilation;
  scene->shader_runtime->kernel_features =
      psycles::render::shaders::kernel_feature_subsurface;

  const auto make_op = [shader_count](unsigned i, abi::ShaderNodeType opcode,
                                      std::uint32_t slot) noexcept {
    abi::SvmOpIr op{};
    op.instruction.opcode = opcode;
    op.instruction.payload_offset = (i * 4u) % (shader_count * 4u);
    op.instruction.payload_word_count = 1u + (slot & 3u);
    return op;
  };
  auto reset_meta = [](abi::ShaderCompileMetadata &m, std::uint32_t closures,
                       std::uint64_t math_mask) noexcept {
    clear_shader_static_metadata(m);
    m.surface_num_closures = closures;
    m.has_surface = true;
    m.has_surface_bssrdf = false;
    m.surface_closure_usage.surface_closure_mask =
        abi::ClosureUsage::bit(psycles::render::shaders::closure::type_diffuse);
    m.math_type_mask = math_mask;
  };

  for (unsigned i = 0u; i < empty_prefix; ++i) {
    reset_meta(comp.shader_metadata[i], 2u, 1ull);
  }
  for (unsigned a = 0u; a < active_count; ++a) {
    const unsigned i = empty_prefix + a;
    if (a < 100u) {
      reset_meta(comp.shader_metadata[i], 2u, 1ull);
    } else if (a < 400u) {
      // Three 100-shader BytecodeVm slices with identical specialization.
      reset_meta(comp.shader_metadata[i], 3u, 1ull);
    } else if (a < 500u) {
      // Distinct math_type_mask must stay separate from plain 3-closure buckets.
      reset_meta(comp.shader_metadata[i], 3u, 3ull);
    } else if (a < 600u) {
      reset_meta(comp.shader_metadata[i], 3u, 1ull);
      comp.kernel_shaders[i].flags = static_cast<int>(abi::SD_HAS_EMISSION);
      comp.shader_surface_entry_usage[i]
          .node_types_used[abi::NODE_CLOSURE_EMISSION] = true;
    } else if (a < 700u) {
      reset_meta(comp.shader_metadata[i], 5u, 1ull);
    } else {
      reset_meta(comp.shader_metadata[i], 3u, 1ull);
      comp.shader_metadata[i].has_surface_bssrdf = true;
    }
  }

  const auto plan =
      make_path_surface_bucket_plan(*scene, true, true, false, true, false);
  // 8 initial slices collapse slices 1..3 into 1 -> 6 distinct specializations by default in auto_select.
  if (plan.buckets.size() != 6u) {
    std::cerr << "Expected default auto_select specialization-equivalent dedup to produce 6 buckets, got "
              << plan.buckets.size() << '\n';
    return false;
  }

  scene->tuning.surface_bucket_mode =
      psycles::render::SurfaceBucketMode::dedup_bytecode_vm;
  const auto alias_plan =
      make_path_surface_bucket_plan(*scene, true, true, false, true, false);
  if (alias_plan.buckets.size() != 6u) {
    std::cerr << "Expected explicit dedup_bytecode_vm alias to produce 6 buckets, got "
              << alias_plan.buckets.size() << '\n';
    return false;
  }

  unsigned emit_buckets = 0u;
  unsigned max5_buckets = 0u;
  unsigned bssrdf_buckets = 0u;
  unsigned total_active = 0u;
  unsigned merged_3closure_buckets = 0u;
  for (const auto &b : plan.buckets) {
    total_active += b.active_nonempty_shaders;
    if (b.may_have_emission) {
      ++emit_buckets;
    }
    if (b.max_surface_closures == 5u) {
      ++max5_buckets;
    }
    if (b.may_have_bssrdf) {
      ++bssrdf_buckets;
    }
    if (!b.may_have_emission && !b.may_have_bssrdf &&
        b.max_surface_closures == 3u && b.active_nonempty_shaders == 300u) {
      ++merged_3closure_buckets;
    }
  }
  if (total_active != active_count || emit_buckets != 1u ||
      max5_buckets != 1u || bssrdf_buckets != 1u ||
      merged_3closure_buckets != 1u) {
    std::cerr << "Heterogeneous BytecodeVm dedup mixed distinct specializations\n";
    return false;
  }

  auto bucket_out = device.create_buffer<unsigned>(shader_count);
  auto key_out = device.create_buffer<unsigned>(shader_count);
  Kernel1D k = [&](BufferUInt bo, BufferUInt ko) {
    const auto sid = dispatch_x();
    const auto bidx = plan.emit_bucket_index(sid);
    bo.write(sid, bidx);
    UInt dense_key = 0u;
    for (unsigned b = 0u; b < static_cast<unsigned>(plan.buckets.size()); ++b) {
      $if(bidx == b) { dense_key = plan.emit_dense_sort_key(b, sid); };
    }
    ko.write(sid, dense_key);
  };
  auto shader = device.compile(k);
  std::vector<unsigned> buckets(shader_count, kInvalidSlot);
  std::vector<unsigned> keys(shader_count, kInvalidSlot);
  stream << shader(bucket_out, key_out).dispatch(shader_count)
         << bucket_out.copy_to(buckets.data()) << key_out.copy_to(keys.data())
         << synchronize();

  std::vector<std::vector<bool>> seen_per_bucket(plan.buckets.size());
  for (std::size_t b = 0u; b < plan.buckets.size(); ++b) {
    seen_per_bucket[b].assign(plan.buckets[b].key_count, false);
  }
  for (unsigned s = 0u; s < shader_count; ++s) {
    const unsigned b = buckets[s];
    if (b >= plan.buckets.size() ||
        plan.buckets[b].active_shader_mask[s] == 0u) {
      std::cerr << "Bucket assignment mismatch at sid=" << s << " b=" << b << '\n';
      return false;
    }
    const auto &spec = plan.buckets[b];
    const unsigned key = keys[s];
    if (key >= spec.key_count) {
      std::cerr << "Out-of-range dense key at sid=" << s << ": " << key << '\n';
      return false;
    }
    if (s < empty_prefix) {
      if (key < spec.active_nonempty_shaders) {
        std::cerr << "Inactive shader aliased active key at sid=" << s << '\n';
        return false;
      }
    } else {
      if (key >= spec.active_nonempty_shaders || seen_per_bucket[b][key]) {
        std::cerr << "Active dense key collision/overflow at sid=" << s
                  << " b=" << b << " key=" << key << '\n';
        return false;
      }
      seen_per_bucket[b][key] = true;
    }
  }

  scene->tuning.surface_bucket_mode = psycles::render::SurfaceBucketMode::auto_select;
  const auto forced_split =
      make_path_surface_bucket_plan(*scene, true, true, false, true, true);
  scene->tuning.surface_bucket_mode = psycles::render::SurfaceBucketMode::large_only;
  const auto explicit_large =
      make_path_surface_bucket_plan(*scene, true, true, false, true, false);
  if (forced_split.buckets.size() != path_transition::max_surface_buckets ||
      explicit_large.buckets.size() != path_transition::max_surface_buckets) {
    std::cerr << "Expected forced multi-bucket modes to retain 8 buckets\n";
    return false;
  }

  // Verify shared 26-field metadata parity between aggregate_shader_static_metadata
  // and SceneKernelGlobals getters across masked subsets.
  auto kg_scene = make_finalized_kernel_globals_fixture(device, stream);
  auto &kg_comp = kg_scene->shader_runtime->compilation;
  kg_comp.table.shader_count = 3u;
  kg_comp.table.words.assign(3u, 0u);
  kg_comp.shader_metadata.resize(3u);
  for (auto &meta : kg_comp.shader_metadata) {
    clear_shader_static_metadata(meta);
    meta.has_surface = true;
  }
  kg_comp.shader_surface_entry_usage.resize(3u);
  kg_comp.kernel_shaders.resize(3u);
  auto &m1 = kg_comp.shader_metadata[1u];
  m1.may_have_thin_film = true;
  m1.surface_closure_usage.microfacet_fresnel_mask = abi::ClosureUsage::fresnel_conductor;
  m1.mix_blend_mask = 0x5u;
  m1.normal_map_space_mask = 0x3u;
  m1.normal_map_uses_original_base = true;
  m1.noise_may_have_distortion = true;
  m1.tex_coord_mask = 0x9u;
  m1.voronoi_dimension_mask = 0x4u;
  m1.voronoi_may_need_radius = true;
  m1.wave_profile_mask = 0x2u;
  kg_comp.shader_metadata[2u].wave_may_have_distortion = true;
  const std::vector<std::uint8_t> sub_mask{0u, 1u, 0u};
  const auto agg = aggregate_shader_static_metadata(
      *kg_scene, PathShaderDomain::surface_only, sub_mask);
  if (!agg.has_value()) {
    std::cerr << "aggregate_shader_static_metadata unexpectedly returned nullopt\n";
    return false;
  }
  bool kg_parity_ok = true;
  Kernel1D kg_parity_k = [&](Var<RenderKernelParameters> params) noexcept {
    SceneKernelGlobals kg{
        kg_scene, params, psycles::scene::CameraProjection::perspective,
        Bool{false}, Bool{false}, PathShaderDomain::surface_only, sub_mask};
    if (kg.may_have_thin_film() != agg->may_have_thin_film ||
        kg.closure_usage() != agg->closure_usage ||
        kg.mix_blend_mask() != agg->mix_blend_mask ||
        kg.normal_map_usage() != agg->normal_map_usage ||
        kg.noise_static_options() != agg->noise_static_options ||
        kg.tex_coord_mask() != agg->tex_coord_mask ||
        kg.bump_uses_object_space() != agg->bump_uses_object_space ||
        kg.curves_may_extrapolate() != agg->curves_may_extrapolate ||
        kg.math_type_mask() != agg->math_type_mask ||
        kg.vector_math_type_mask() != agg->vector_math_type_mask ||
        kg.mapping_static_options() != agg->mapping_static_options ||
        kg.map_range_type_mask() != agg->map_range_type_mask ||
        kg.voronoi_static_options() != agg->voronoi_static_options ||
        kg.wave_static_options() != agg->wave_static_options ||
        !kg.voronoi_static_options().may_need_radius ||
        kg.wave_static_options().may_have_distortion) {
      kg_parity_ok = false;
    }
  };
  static_cast<void>(kg_parity_k);
  if (!kg_parity_ok) {
    std::cerr << "SceneKernelGlobals vs aggregate_shader_static_metadata mismatch\n";
    return false;
  }
  return true;
}

template <typename Pred>
[[nodiscard]] bool verify_continuation_output(
    const std::vector<unsigned> &out_with_sentinel, unsigned expected_count,
    unsigned total_count, const std::vector<unsigned> &inputs,
    unsigned key_range, unsigned partition_divisor, bool expect_sorted,
    Pred &&id_matches, const char *label) {
  if (out_with_sentinel.size() != expected_count + kSentinelPadding) {
    std::cerr << label << " unexpected output buffer size\n";
    return false;
  }
  std::vector<bool> seen(total_count, false);
  std::uint64_t prev_composite = 0u;
  for (unsigned pos = 0u; pos < expected_count; ++pos) {
    const unsigned id = out_with_sentinel[pos];
    if (id >= total_count || !id_matches(id) || seen[id]) {
      std::cerr << label << " permutation/range failure at pos=" << pos
                << " id=" << id << '\n';
      return false;
    }
    seen[id] = true;
    const unsigned key = inputs[id];
    if (key >= key_range) {
      std::cerr << label << " out-of-range key " << key << " >= " << key_range
                << '\n';
      return false;
    }
    const std::uint64_t part =
        partition_divisor > 0u ? (id / partition_divisor) : 0u;
    const std::uint64_t composite =
        part * static_cast<std::uint64_t>(key_range) + key;
    if (expect_sorted && composite < prev_composite) {
      std::cerr << label << " order failure at pos=" << pos << " composite="
                << composite << " < " << prev_composite << '\n';
      return false;
    }
    prev_composite = composite;
  }
  unsigned total_expected_seen = 0u;
  for (unsigned id = 0u; id < total_count; ++id) {
    if (id_matches(id)) {
      ++total_expected_seen;
      if (!seen[id]) {
        std::cerr << label << " dropped frame id=" << id << '\n';
        return false;
      }
    }
  }
  if (total_expected_seen != expected_count) {
    std::cerr << label << " expected count mismatch\n";
    return false;
  }
  for (unsigned tail = 0u; tail < kSentinelPadding; ++tail) {
    if (out_with_sentinel[expected_count + tail] != kInvalidSlot) {
      std::cerr << label << " out-of-bounds write into sentinel slot " << tail
                << '\n';
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool check_boundary_and_tail_surface_sort(
    Device &device, Stream &stream, unsigned shader_range, unsigned count,
    bool expect_sorted) {
  const unsigned even_count = (count + 1u) / 2u;
  const unsigned odd_count = count / 2u;
  std::vector<unsigned> inputs(count);
  for (unsigned i = 0u; i < count; ++i) {
    const unsigned pseudo = ((i * 2654435761u) ^ (i >> 3u));
    inputs[i] = pseudo % shader_range;
  }
  auto keys_buf = device.create_buffer<unsigned>(count);
  auto out0 = device.create_buffer<unsigned>(even_count + kSentinelPadding);
  auto out1 = device.create_buffer<unsigned>(odd_count + kSentinelPadding);
  std::vector<unsigned> h0(even_count + kSentinelPadding, kInvalidSlot);
  std::vector<unsigned> h1(odd_count + kSentinelPadding, kInvalidSlot);
  stream << keys_buf.copy_from(inputs.data()) << out0.copy_from(h0.data())
         << out1.copy_from(h1.data()) << synchronize();

  Coroutine<void(Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>)> coro{
      [shader_range, even_count, odd_count](BufferUInt keys, BufferUInt o0,
                                            BufferUInt o1) {
        const auto id = dispatch_x();
        const auto key = keys.read(id);
        $if((id & 1u) == 0u) {
          $if((id & 7u) != 0u) { $suspend("mid"); };
          $suspend("b0",
                   make_surface_sort_annotation(key, shader_range, true, 16u));
          const auto pos = block_x() * 32u + thread_x();
          $if(pos < even_count) { o0.write(pos, id); };
        }
        $else {
          $suspend("b1",
                   make_surface_sort_annotation(key, shader_range, true, 16u));
          const auto pos = block_x() * 32u + thread_x();
          $if(pos < odd_count) { o1.write(pos, id); };
        };
      }};
  WavefrontCoroSchedulerConfig config;
  config.thread_count = count;
  config.execution_block_size = 32u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  config.fused_continuation_counts = true;
  config.frame_buffer_compaction = true;
  config.report_stats = true;
  WavefrontCoroScheduler<Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>>
      scheduler{device, coro, config};
  scheduler.register_extension_handler(stream, make_surface_sort_handler_factory());
  stream << scheduler(keys_buf, out0, out1).dispatch(count)
         << out0.copy_to(h0.data()) << out1.copy_to(h1.data()) << synchronize();

  const std::string l0 = "surface_b0(r=" + std::to_string(shader_range) +
                         ",n=" + std::to_string(count) + ")";
  const std::string l1 = "surface_b1(r=" + std::to_string(shader_range) +
                         ",n=" + std::to_string(count) + ")";
  return verify_continuation_output(
             h0, even_count, count, inputs, shader_range, count, expect_sorted,
             [](unsigned id) { return (id & 1u) == 0u; }, l0.c_str()) &&
         verify_continuation_output(
             h1, odd_count, count, inputs, shader_range, count, expect_sorted,
             [](unsigned id) { return (id & 1u) != 0u; }, l1.c_str());
}

[[nodiscard]] bool check_multipartition_tail_surface_sort(
    Device &device, Stream &stream, unsigned shader_range, unsigned count,
    bool expect_sorted) {
  const unsigned divisor = surface_sort_partition_size(count, shader_range);
  if (divisor >= count || (count / divisor) < 2u) {
    std::cerr << "Expected multi-partition divisor for count=" << count
              << " range=" << shader_range << ", got divisor=" << divisor
              << '\n';
    return false;
  }
  std::vector<unsigned> inputs(count);
  for (unsigned i = 0u; i < count; ++i) {
    const unsigned pseudo = ((i * 2246822519u) ^ (i >> 5u));
    inputs[i] = pseudo % shader_range;
  }
  auto keys_buf = device.create_buffer<unsigned>(count);
  auto out_buf = device.create_buffer<unsigned>(count + kSentinelPadding);
  std::vector<unsigned> host_out(count + kSentinelPadding, kInvalidSlot);
  stream << keys_buf.copy_from(inputs.data()) << out_buf.copy_from(host_out.data())
         << synchronize();

  Coroutine<void(Buffer<unsigned>, Buffer<unsigned>)> coro{
      [shader_range, count](BufferUInt keys, BufferUInt out) {
        const auto id = dispatch_x();
        const auto key = keys.read(id);
        $suspend("b_part",
                 make_surface_sort_annotation(key, shader_range, true, 16u));
        const auto pos = block_x() * 256u + thread_x();
        $if(pos < count) { out.write(pos, id); };
      }};
  WavefrontCoroSchedulerConfig config;
  config.thread_count = count;
  config.execution_block_size = 256u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  config.fused_continuation_counts = true;
  config.frame_buffer_compaction = false;
  config.report_stats = true;
  WavefrontCoroScheduler<Buffer<unsigned>, Buffer<unsigned>> scheduler{
      device, coro, config};
  scheduler.register_extension_handler(stream, make_surface_sort_handler_factory());
  stream << scheduler(keys_buf, out_buf).dispatch(count)
         << out_buf.copy_to(host_out.data()) << synchronize();

  const std::string label = "multipartition(r=" + std::to_string(shader_range) +
                            ",n=" + std::to_string(count) + ")";
  return verify_continuation_output(
      host_out, count, count, inputs, shader_range, divisor, expect_sorted,
      [](unsigned) { return true; }, label.c_str());
}

[[nodiscard]] bool check_consecutive_radix_scratch_reuse(Device &device,
                                                         Stream &stream,
                                                         bool expect_sorted) {
  constexpr unsigned shader_range = 4097u;
  constexpr unsigned count = 3119u;
  std::vector<unsigned> keys_a(count);
  std::vector<unsigned> keys_b(count);
  for (unsigned i = 0u; i < count; ++i) {
    keys_a[i] = ((i * 2654435761u) ^ (i >> 3u)) % shader_range;
    keys_b[i] = (((count - 1u - i) * 3266489917u) ^ (i >> 2u)) % shader_range;
  }
  auto ka_buf = device.create_buffer<unsigned>(count);
  auto kb_buf = device.create_buffer<unsigned>(count);
  auto out_a = device.create_buffer<unsigned>(count + kSentinelPadding);
  auto out_b = device.create_buffer<unsigned>(count + kSentinelPadding);
  std::vector<unsigned> ha(count + kSentinelPadding, kInvalidSlot);
  std::vector<unsigned> hb(count + kSentinelPadding, kInvalidSlot);
  stream << ka_buf.copy_from(keys_a.data()) << kb_buf.copy_from(keys_b.data())
         << out_a.copy_from(ha.data()) << out_b.copy_from(hb.data())
         << synchronize();

  Coroutine<void(Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>,
                 Buffer<unsigned>)>
      coro{[count](BufferUInt ka_in, BufferUInt kb_in, BufferUInt oa,
                   BufferUInt ob) {
        const auto id = dispatch_x();
        UInt k = ka_in.read(id);
        $suspend("radix_a",
                 make_surface_sort_annotation(k, shader_range, true, 16u));
        const auto pa = block_x() * 32u + thread_x();
        $if(pa < count) { oa.write(pa, id); };
        k = kb_in.read(id);
        $if((id & 3u) != 0u) { $suspend("mid_radix"); };
        $suspend("radix_b",
                 make_surface_sort_annotation(k, shader_range, true, 16u));
        const auto pb = block_x() * 32u + thread_x();
        $if(pb < count) { ob.write(pb, id); };
      }};
  WavefrontCoroSchedulerConfig config;
  config.thread_count = count;
  config.execution_block_size = 32u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  config.fused_continuation_counts = true;
  config.frame_buffer_compaction = true;
  config.report_stats = true;
  WavefrontCoroScheduler<Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>,
                         Buffer<unsigned>>
      scheduler{device, coro, config};
  scheduler.register_extension_handler(stream, make_surface_sort_handler_factory());
  stream << scheduler(ka_buf, kb_buf, out_a, out_b).dispatch(count)
         << out_a.copy_to(ha.data()) << out_b.copy_to(hb.data())
         << synchronize();

  return verify_continuation_output(
             ha, count, count, keys_a, shader_range, count, expect_sorted,
             [](unsigned) { return true; }, "consecutive_radix_a") &&
         verify_continuation_output(
             hb, count, count, keys_b, shader_range, count, expect_sorted,
             [](unsigned) { return true; }, "consecutive_radix_b");
}

[[nodiscard]] bool check_multistream_shared_factory(Device &device,
                                                    bool expect_sorted) {
  auto shared_factory = make_surface_sort_handler_factory();
  constexpr unsigned shader_range = 4097u;
  constexpr unsigned count_a = 2597u;
  constexpr unsigned count_b = 3119u;

  auto run_one = [&](Stream &stream, unsigned count,
                     unsigned mult, const char *label) {
    std::vector<unsigned> inputs(count);
    for (unsigned i = 0u; i < count; ++i) {
      inputs[i] = ((i * mult) ^ (i >> 4u)) % shader_range;
    }
    auto kb = device.create_buffer<unsigned>(count);
    auto ob = device.create_buffer<unsigned>(count + kSentinelPadding);
    std::vector<unsigned> host(count + kSentinelPadding, kInvalidSlot);
    stream << kb.copy_from(inputs.data()) << ob.copy_from(host.data())
           << synchronize();

    Coroutine<void(Buffer<unsigned>, Buffer<unsigned>)> coro{
        [count](BufferUInt keys, BufferUInt out) {
          const auto id = dispatch_x();
          const auto k = keys.read(id);
          $suspend("ms_sort",
                   make_surface_sort_annotation(k, shader_range, true, 16u));
          const auto pos = block_x() * 32u + thread_x();
          $if(pos < count) { out.write(pos, id); };
        }};
    WavefrontCoroSchedulerConfig config;
    config.thread_count = count;
    config.execution_block_size = 32u;
    config.largest_continuation_first = true;
    config.incremental_continuation_counts = true;
    config.fused_continuation_counts = true;
    config.frame_buffer_compaction = true;
    WavefrontCoroScheduler<Buffer<unsigned>, Buffer<unsigned>> scheduler{
        device, coro, config};
    scheduler.register_extension_handler(stream, shared_factory);
    stream << scheduler(kb, ob).dispatch(count) << ob.copy_to(host.data())
           << synchronize();
    return verify_continuation_output(
        host, count, count, inputs, shader_range, count, expect_sorted,
        [](unsigned) { return true; }, label);
  };

  auto stream_a = device.create_stream();
  auto stream_b = device.create_stream();
  std::atomic<bool> ok_a{false};
  std::atomic<bool> ok_b{false};
  std::thread t_a{[&]() {
    ok_a.store(run_one(stream_a, count_a, 2654435761u, "multistream_a"));
  }};
  std::thread t_b{[&]() {
    ok_b.store(run_one(stream_b, count_b, 2246822519u, "multistream_b"));
  }};
  t_a.join();
  t_b.join();
  return ok_a.load() && ok_b.load();
}

[[nodiscard]] bool check_two_boundary_main_ray_sort(Device &device,
                                                    Stream &stream,
                                                    bool expect_sorted) {
  constexpr unsigned count = 3013u;
  constexpr unsigned even_count = (count + 1u) / 2u;
  constexpr unsigned odd_count = count / 2u;
  constexpr unsigned ray_keys = 1u << 20u;
  std::vector<unsigned> inputs(count);
  for (unsigned i = 0u; i < count; ++i) {
    inputs[i] = ((i * 1103515245u + 12345u) >> 4u) & (ray_keys - 1u);
  }
  auto keys_buf = device.create_buffer<unsigned>(count);
  auto out0 = device.create_buffer<unsigned>(even_count + kSentinelPadding);
  auto out1 = device.create_buffer<unsigned>(odd_count + kSentinelPadding);
  std::vector<unsigned> h0(even_count + kSentinelPadding, kInvalidSlot);
  std::vector<unsigned> h1(odd_count + kSentinelPadding, kInvalidSlot);
  stream << keys_buf.copy_from(inputs.data()) << out0.copy_from(h0.data())
         << out1.copy_from(h1.data()) << synchronize();

  Coroutine<void(Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>)> coro{
      [even_count, odd_count](BufferUInt keys, BufferUInt o0, BufferUInt o1) {
        const auto id = dispatch_x();
        const auto key = keys.read(id);
        $if((id & 1u) == 0u) {
          $suspend("ray0", make_main_ray_sort_annotation(key));
          const auto pos = block_x() * 32u + thread_x();
          $if(pos < even_count) { o0.write(pos, id); };
        }
        $else {
          $suspend("ray1", make_main_ray_sort_annotation(key));
          const auto pos = block_x() * 32u + thread_x();
          $if(pos < odd_count) { o1.write(pos, id); };
        };
      }};
  WavefrontCoroSchedulerConfig config;
  config.thread_count = count;
  config.execution_block_size = 32u;
  config.largest_continuation_first = true;
  config.incremental_continuation_counts = true;
  config.fused_continuation_counts = true;
  config.frame_buffer_compaction = true;
  WavefrontCoroScheduler<Buffer<unsigned>, Buffer<unsigned>, Buffer<unsigned>>
      scheduler{device, coro, config};
  scheduler.register_extension_handler(stream,
                                       make_main_ray_sort_handler_factory());
  stream << scheduler(keys_buf, out0, out1).dispatch(count)
         << out0.copy_to(h0.data()) << out1.copy_to(h1.data()) << synchronize();

  return verify_continuation_output(
             h0, even_count, count, inputs, ray_keys, count, expect_sorted,
             [](unsigned id) { return (id & 1u) == 0u; }, "main_ray_0") &&
         verify_continuation_output(
             h1, odd_count, count, inputs, ray_keys, count, expect_sorted,
             [](unsigned id) { return (id & 1u) != 0u; }, "main_ray_1");
}

} // namespace

bool check_non_replay_eager_memory_budget() {
  using psycles::render::detail::NonReplayMemoryLimits;
  using psycles::render::detail::NonReplayMemoryTelemetry;
  using psycles::render::detail::exceeds_non_replay_eager_memory_budget;
  using psycles::render::detail::kMinNonReplayHostSafetyReserveBytes;
  using psycles::render::detail::resolve_non_replay_memory_limits;
  constexpr std::uint64_t MiB = 1024ull * 1024ull;
  constexpr std::uint64_t GiB = 1024ull * MiB;

  const auto nominal = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .total_bytes = 16ull * GiB,
      .free_bytes = 10ull * GiB,
      .nonlocal_free_bytes = 64ull * GiB,
      .local_budget_bytes = 14ull * GiB,
      .local_usage_bytes = 2ull * GiB,
      .nonlocal_budget_bytes = 64ull * GiB,
      .nonlocal_usage_bytes = 0ull,
      .system_available_bytes = 64ull * GiB,
      .discrete_host_mapping = 1ull,
  });
  if (nominal.local_available_bytes != 10ull * GiB ||
      nominal.host_available_bytes != 64ull * GiB) {
    std::cerr << "FAIL nominal minimum limit resolution\n";
    return false;
  }
  if (exceeds_non_replay_eager_memory_budget(0ull, 0ull, nominal)) {
    std::cerr << "FAIL zero VT/OOC need should not trigger rejection\n";
    return false;
  }
  if (exceeds_non_replay_eager_memory_budget(
          0ull, 0ull,
          NonReplayMemoryLimits{.local_available_bytes = 0ull,
                                .host_available_bytes = 0ull})) {
    std::cerr << "FAIL zero VT/OOC need with zero telemetry should not reject\n";
    return false;
  }

  // All-unknown telemetry (and usage-only without ceilings) must remain unknown, never 0.
  const auto all_unknown = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{});
  const auto usage_only = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .local_usage_bytes = 2ull * GiB,
      .nonlocal_usage_bytes = 1ull * GiB,
  });
  if (all_unknown.local_available_bytes.has_value() ||
      all_unknown.host_available_bytes.has_value() ||
      usage_only.local_available_bytes.has_value() ||
      usage_only.host_available_bytes.has_value() ||
      exceeds_non_replay_eager_memory_budget(97ull * GiB, 4ull * GiB, all_unknown) ||
      exceeds_non_replay_eager_memory_budget(97ull * GiB, 4ull * GiB, usage_only)) {
    std::cerr << "FAIL all-unknown telemetry falsely treated as exhausted\n";
    return false;
  }

  // Local free=0 (with ample WDDM budget & host RAM) must reject both VT and OOC.
  const auto local_free_zero = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .total_bytes = 16ull * GiB,
      .free_bytes = 0ull,
      .local_budget_bytes = 14ull * GiB,
      .local_usage_bytes = 1ull * GiB,
      .nonlocal_budget_bytes = 64ull * GiB,
      .nonlocal_usage_bytes = 0ull,
      .system_available_bytes = 64ull * GiB,
      .discrete_host_mapping = 1ull,
  });
  if (local_free_zero.local_available_bytes != 0ull ||
      !exceeds_non_replay_eager_memory_budget(1ull * MiB, 0ull, local_free_zero) ||
      !exceeds_non_replay_eager_memory_budget(0ull, 1ull * MiB, local_free_zero)) {
    std::cerr << "FAIL local free=0 was not treated as known exhausted\n";
    return false;
  }

  // Local budget=0 or usage>=budget (with free_bytes>0) must also resolve to 0 and reject.
  const auto local_budget_zero = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .free_bytes = 8ull * GiB,
      .local_budget_bytes = 0ull,
      .local_usage_bytes = 0ull,
      .system_available_bytes = 64ull * GiB,
  });
  const auto local_over_budget = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .free_bytes = 8ull * GiB,
      .local_budget_bytes = 6ull * GiB,
      .local_usage_bytes = 7ull * GiB,
      .system_available_bytes = 64ull * GiB,
  });
  if (local_budget_zero.local_available_bytes != 0ull ||
      local_over_budget.local_available_bytes != 0ull ||
      !exceeds_non_replay_eager_memory_budget(1ull * MiB, 0ull, local_budget_zero) ||
      !exceeds_non_replay_eager_memory_budget(0ull, 1ull * MiB, local_over_budget)) {
    std::cerr << "FAIL local budget=0 or over-budget was skipped\n";
    return false;
  }

  // Host exhausted (system_available=0 or nonlocal_free=0) must reject even with free local VRAM.
  const auto host_sys_zero = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .total_bytes = 16ull * GiB,
      .free_bytes = 12ull * GiB,
      .nonlocal_free_bytes = 32ull * GiB,
      .local_budget_bytes = 14ull * GiB,
      .local_usage_bytes = 2ull * GiB,
      .nonlocal_budget_bytes = 32ull * GiB,
      .nonlocal_usage_bytes = 0ull,
      .system_available_bytes = 0ull,
      .discrete_host_mapping = 1ull,
  });
  const auto host_nl_zero = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .total_bytes = 16ull * GiB,
      .free_bytes = 12ull * GiB,
      .nonlocal_free_bytes = 0ull,
      .local_budget_bytes = 14ull * GiB,
      .local_usage_bytes = 2ull * GiB,
      .nonlocal_budget_bytes = 32ull * GiB,
      .nonlocal_usage_bytes = 1ull * GiB,
      .system_available_bytes = 32ull * GiB,
      .discrete_host_mapping = 1ull,
  });
  if (host_sys_zero.host_available_bytes != 0ull ||
      host_nl_zero.host_available_bytes != 0ull ||
      !exceeds_non_replay_eager_memory_budget(1ull * MiB, 0ull, host_sys_zero) ||
      !exceeds_non_replay_eager_memory_budget(0ull, 1ull * MiB, host_sys_zero) ||
      !exceeds_non_replay_eager_memory_budget(1ull * MiB, 0ull, host_nl_zero) ||
      !exceeds_non_replay_eager_memory_budget(0ull, 1ull * MiB, host_nl_zero)) {
    std::cerr << "FAIL host=0 was treated as unknown instead of exhausted\n";
    return false;
  }

  // Respect minimum of all known upper bounds on both local and host sides.
  const auto min_caps = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .total_bytes = 16ull * GiB,
      .free_bytes = 9ull * GiB,
      .nonlocal_free_bytes = 20ull * GiB,
      .local_budget_bytes = 12ull * GiB,
      .local_usage_bytes = 4ull * GiB, // 8 GiB headroom < 9 GiB free_bytes
      .nonlocal_budget_bytes = 24ull * GiB,
      .nonlocal_usage_bytes = 10ull * GiB, // 14 GiB nl headroom < 20 GiB free < 18 GiB sys
      .system_available_bytes = 18ull * GiB,
      .discrete_host_mapping = 1ull,
  });
  if (min_caps.local_available_bytes != 8ull * GiB ||
      min_caps.host_available_bytes != 14ull * GiB ||
      exceeds_non_replay_eager_memory_budget(6ull * GiB, 2ull * GiB, min_caps) ||
      !exceeds_non_replay_eager_memory_budget(6ull * GiB, 2ull * GiB + 1ull, min_caps) ||
      exceeds_non_replay_eager_memory_budget(
          14ull * GiB - kMinNonReplayHostSafetyReserveBytes, 0ull,
          NonReplayMemoryLimits{.local_available_bytes = 16ull * GiB,
                                .host_available_bytes = 14ull * GiB}) ||
      !exceeds_non_replay_eager_memory_budget(
          14ull * GiB - kMinNonReplayHostSafetyReserveBytes + 1ull, 0ull,
          NonReplayMemoryLimits{.local_available_bytes = 16ull * GiB,
                                .host_available_bytes = 14ull * GiB})) {
    std::cerr << "FAIL minimum cap or safety reserve boundary mismatch\n";
    return false;
  }

  // UMA (discrete_host_mapping=0) may report nonlocal_budget=0 while system_available is valid.
  const auto uma_caps = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .total_bytes = 16ull * GiB,
      .free_bytes = 10ull * GiB,
      .nonlocal_free_bytes = 0ull,
      .local_budget_bytes = 12ull * GiB,
      .local_usage_bytes = 2ull * GiB,
      .nonlocal_budget_bytes = 0ull,
      .nonlocal_usage_bytes = 0ull,
      .system_available_bytes = 24ull * GiB,
      .discrete_host_mapping = 0ull,
  });
  if (uma_caps.local_available_bytes != 10ull * GiB ||
      uma_caps.host_available_bytes != 24ull * GiB ||
      exceeds_non_replay_eager_memory_budget(8ull * GiB, 1ull * GiB, uma_caps)) {
    std::cerr << "FAIL UMA discrete_host_mapping=0 wrongly constrained by nonlocal=0\n";
    return false;
  }

  // Single-sided telemetry: local-only known leaves host unknown; host-only known leaves local unknown.
  const auto local_only = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .free_bytes = 5ull * GiB,
  });
  const auto local_only_zero = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .free_bytes = 0ull,
  });
  const auto host_only = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .system_available_bytes = 10ull * GiB,
  });
  const auto host_only_zero = resolve_non_replay_memory_limits(NonReplayMemoryTelemetry{
      .system_available_bytes = 0ull,
  });
  if (local_only.local_available_bytes != 5ull * GiB ||
      local_only.host_available_bytes.has_value() ||
      exceeds_non_replay_eager_memory_budget(5ull * GiB, 0ull, local_only) ||
      !exceeds_non_replay_eager_memory_budget(5ull * GiB + 1ull, 0ull, local_only) ||
      local_only_zero.local_available_bytes != 0ull ||
      local_only_zero.host_available_bytes.has_value() ||
      !exceeds_non_replay_eager_memory_budget(1ull * MiB, 0ull, local_only_zero) ||
      host_only.local_available_bytes.has_value() ||
      host_only.host_available_bytes != 10ull * GiB ||
      exceeds_non_replay_eager_memory_budget(
          10ull * GiB - kMinNonReplayHostSafetyReserveBytes, 0ull, host_only) ||
      !exceeds_non_replay_eager_memory_budget(
          10ull * GiB - kMinNonReplayHostSafetyReserveBytes + 1ull, 0ull, host_only) ||
      host_only_zero.local_available_bytes.has_value() ||
      host_only_zero.host_available_bytes != 0ull ||
      !exceeds_non_replay_eager_memory_budget(0ull, 1ull * MiB, host_only_zero)) {
    std::cerr << "FAIL single-sided local/host telemetry check failed\n";
    return false;
  }

  std::cout << "[PASS] check_non_replay_eager_memory_budget\n";
  return true;
}

bool check_jit_lut_slab_deduplication(Device &device, Stream &stream) {
  auto scene = make_finalized_kernel_globals_fixture(device, stream);

  auto out_buf = device.create_buffer<luisa::uint>(2u);
  bool host_checks_ok = true;
  std::uint32_t expected_probe_val = 0u;
  std::uint32_t expected_dup_val = 0u;

  Kernel1D k = [&](Var<RenderKernelParameters> params,
                   BufferUInt out) noexcept {
    SceneKernelGlobals kg{
        scene, params, psycles::scene::CameraProjection::perspective,
        Bool{false}, Bool{false}};
    std::vector<std::uint32_t> offsets;
    offsets.reserve(300u);
    std::optional<psycles::render::shaders::JitLutAllocation> probe_alloc;
    std::optional<psycles::render::shaders::JitLutAllocation> dup_target_alloc;

    for (std::uint32_t i = 0u; i < 300u; ++i) {
      std::array<luisa::uint, 16u> words{};
      for (std::uint32_t w = 0u; w < 16u; ++w) {
        words[w] = i * 100u + w + 1u;
      }
      auto alloc = kg.allocate_jit_lut(words);
      if (!alloc) {
        host_checks_ok = false;
        break;
      }
      offsets.push_back(alloc->offset);
      if (i == 42u) {
        dup_target_alloc = alloc;
        expected_dup_val = words[5u];
      }
      if (i == 299u) {
        probe_alloc = alloc;
        expected_probe_val = words[15u];
      }
    }

    if (host_checks_ok && offsets.size() == 300u) {
      for (std::uint32_t i = 0u; i < 300u; ++i) {
        if (offsets[i] != i * 16u) {
          host_checks_ok = false;
          break;
        }
      }
    }
    if (host_checks_ok && dup_target_alloc) {
      std::array<luisa::uint, 16u> dup_words{};
      for (std::uint32_t w = 0u; w < 16u; ++w) {
        dup_words[w] = 42u * 100u + w + 1u;
      }
      auto dup_alloc = kg.allocate_jit_lut(dup_words);
      if (!dup_alloc || dup_alloc->offset != dup_target_alloc->offset) {
        host_checks_ok = false;
      } else {
        out.write(0u, dup_alloc->buffer.read(dup_alloc->offset + 5u));
      }
    }
    if (host_checks_ok && probe_alloc) {
      out.write(1u, probe_alloc->buffer.read(probe_alloc->offset + 15u));
    }
  };

  auto shader = device.compile(k);
  if (!host_checks_ok) {
    std::cerr << "FAIL jit_lut host checks failed during kernel record\n";
    return false;
  }
  const std::size_t slab_count = scene->shader_runtime->jit_lut_buffers.size();
  const std::size_t entry_count = scene->shader_runtime->jit_lut_entries.size();
  if (slab_count != 1u || entry_count != 300u) {
    std::cerr << "FAIL jit_lut expected 1 slab SSBO & 300 entries, got slabs="
              << slab_count << " entries=" << entry_count << "\n";
    return false;
  }
  RenderKernelParameters dummy_params{};
  std::array<luisa::uint, 2u> host_out{0u, 0u};
  stream << shader(dummy_params, out_buf).dispatch(1u)
         << out_buf.copy_to(host_out.data()) << synchronize();
  if (host_out[0u] != expected_dup_val || host_out[1u] != expected_probe_val) {
    std::cerr << "FAIL jit_lut device readback mismatch got=[" << host_out[0u]
              << ", " << host_out[1u] << "] expected=[" << expected_dup_val
              << ", " << expected_probe_val << "]\n";
    return false;
  }
  std::cout << "[PASS] check_jit_lut_slab_deduplication (slabs=" << slab_count
            << ", entries=" << entry_count << ")\n";
  return true;
}

bool check_default_shader_tuning_preserves_80_9000(
    Device &device, Stream &stream) {
  auto scene = make_finalized_kernel_globals_fixture(device, stream);

  // Compile-time AST check using a real finalized SceneKernelGlobals fixture.
  bool ok = true;
  Kernel1D k = [&](Var<RenderKernelParameters> params) noexcept {
    SceneKernelGlobals kg{
        scene, params, psycles::scene::CameraProjection::perspective,
        Bool{false}, Bool{false}};
    const auto identity = luisa::make_float4x4(1.0f);
    const auto normal = make_float3(0.0f, 0.0f, 1.0f);
    const std::array<bool, abi::NODE_NUM> node_types{};
    const psycles::render::shaders::TransformState transforms{
        identity, identity, identity, identity};
    psycles::render::shaders::ShaderData sd{
        make_float3(0.0f), normal, normal, normal,
        psycles::render::shaders::primitive_triangle, 0u, 0u, 0u,
        psycles::render::shaders::primitive_none, 0.0f, 0.0f,
        psycles::render::shaders::object_none,
        0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
        make_float3(1.0f, 0.0f, 0.0f),
        make_float3(0.0f, 1.0f, 0.0f), identity, identity};
    const psycles::render::shaders::PathState path_state{
        psycles::render::shaders::path_ray_visibility_camera, 0u};
    const auto def_req = with_shader_tuning(
        *scene,
        psycles::compiler::SvmTranslationRequest{
            .kernel_globals = kg,
            .table = scene->shader_runtime->compilation.table,
            .words = *scene->shader_runtime->word_buffer,
            .shader_type = abi::SHADER_TYPE_SURFACE,
            .node_types_used = node_types,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path_state});
    if (def_req.direct_jit_max_shaders != 80u ||
        def_req.direct_jit_max_weight != 9000u ||
        !def_req.allow_larger_outlined_programs ||
        def_req.backend_override != psycles::compiler::SvmBackendStrategy::auto_select) {
      std::cerr << "FAIL default tuning did not preserve 80/9000 & auto_select\n";
      ok = false;
    }

    scene->tuning.svm_jit_max_shaders = 16u;
    scene->tuning.svm_jit_max_shaders_explicit = true;
    scene->tuning.svm_backend = psycles::render::SvmBackendMode::bytecode_vm;
    const auto ov_req = with_shader_tuning(
        *scene,
        psycles::compiler::SvmTranslationRequest{
            .kernel_globals = kg,
            .table = scene->shader_runtime->compilation.table,
            .words = *scene->shader_runtime->word_buffer,
            .shader_type = abi::SHADER_TYPE_SURFACE,
            .node_types_used = node_types,
            .transform_state = transforms,
            .shader_data = sd,
            .path_state = path_state});
    if (ov_req.direct_jit_max_shaders != 16u ||
        ov_req.allow_larger_outlined_programs ||
        ov_req.backend_override != psycles::compiler::SvmBackendStrategy::bytecode_vm ||
        psycles::compiler::resolve_svm_backend_strategy(
            ov_req, psycles::compiler::SvmBackendStrategy::direct_jit) !=
            psycles::compiler::SvmBackendStrategy::bytecode_vm) {
      std::cerr << "FAIL explicit shader tuning override or VM strategy check failed\n";
      ok = false;
    }
  };
  static_cast<void>(k);
  if (!ok) {
    return false;
  }
  if (psycles::compiler::direct_jit_max_shaders() != 80u ||
      psycles::compiler::direct_jit_max_weight() != 9000u) {
    std::cerr << "FAIL global direct_jit_max_{shaders,weight} expected 80/9000\n";
    return false;
  }
  std::cout << "[PASS] check_default_shader_tuning_preserves_80_9000\n";
  return true;
}

bool check_recoverable_non_replay_budget_host_survival(Device &device) {
  namespace c = psycles::scene;
  namespace b = psycles::render;
  namespace nc = psycles::compiler::node_type;

  constexpr std::uint32_t tex_dim = 256u;
  std::ostringstream hdr;
  hdr << "P6\n" << tex_dim << ' ' << tex_dim << "\n255\n";
  const auto header = hdr.str();
  std::vector<std::uint8_t> ppm(header.begin(), header.end());
  ppm.reserve(ppm.size() + static_cast<std::size_t>(tex_dim) * tex_dim * 3u);
  for (std::uint32_t y = 0u; y < tex_dim; ++y) {
    for (std::uint32_t x = 0u; x < tex_dim; ++x) {
      ppm.push_back(static_cast<std::uint8_t>((x * 255u) / tex_dim));
      ppm.push_back(static_cast<std::uint8_t>((y * 255u) / tex_dim));
      ppm.push_back(128u);
    }
  }

  c::ShaderGraph tex_em;
  const auto tc = tex_em.add_node(nc::texture_coordinate, "TexCoord");
  const auto p2v = tex_em.add_node(nc::point_to_vector, "UvToVec");
  const auto tex = tex_em.add_node(nc::image_texture, "Image");
  const auto em = tex_em.add_node(nc::emission, "Emission");
  if (!tex_em.set_property(tex, "Image", c::SocketValue::unsigned_integer(1u)) ||
      !tex_em.set_property(tex, "Interpolation", c::SocketValue::string("Linear")) ||
      !tex_em.set_property(tex, "Extension", c::SocketValue::string("REPEAT")) ||
      !tex_em.set_property(tex, "Projection", c::SocketValue::string("FLAT")) ||
      !tex_em.set_property(tex, "ProjectionBlend", c::SocketValue::floating(0.0f)) ||
      !tex_em.set_property(tex, "ColorSpace", c::SocketValue::string("Non-Color")) ||
      !tex_em.set_property(tex, "UnassociateAlpha", c::SocketValue::boolean(false)) ||
      !tex_em.connect({tc, "UV"}, p2v, "Point") ||
      !tex_em.connect({p2v, "Vector"}, tex, "Vector") ||
      !tex_em.connect({tex, "Color"}, em, "Color") ||
      !tex_em.set_input(em, "Strength", c::SocketValue::floating(2.0f))) {
    std::cerr << "FAIL host survival test shader graph construction failed\n";
    return false;
  }
  tex_em.set_root(c::ShaderDomain::surface, c::OutputRef{em, "Closure"});

  c::SceneSnapshot scene;
  scene.images.emplace(
      c::ImageId{1u},
      c::ImageDesc{.name = "synthetic_vt_256.ppm",
                   .source_format = "ppm",
                   .color_space = c::ImageColorSpace::data,
                   .alpha_type = c::ImageAlphaType::straight,
                   .width = tex_dim,
                   .height = tex_dim,
                   .encoded_data = std::move(ppm)});
  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "TexEmit",
                      .shader = std::move(tex_em),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  auto mesh = psycles::test_support::cornell::make_quad(
      {{{-2.0f, -2.0f, 0.0f}, {2.0f, -2.0f, 0.0f},
        {2.0f, 2.0f, 0.0f}, {-2.0f, 2.0f, 0.0f}}},
      c::MaterialId{1u});
  mesh.uv = {c::MeshAttributeDomain::corner,
             {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f},
              {0.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}}};
  scene.geometries.emplace(c::GeometryId{1u}, std::move(mesh));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[12] = 0.0f;
  cam_tfm.elements[13] = 0.0f;
  cam_tfm.elements[14] = 3.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = cam_tfm,
                    .field_of_view = 0.68f,
                    .horizontal_field_of_view = 0.68f,
                    .near_clip = 0.01f,
                    .far_clip = 100.0f});
  scene.active_camera = c::CameraId{1u};

  b::Engine engine{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 256u,
       .virtual_texture_cache = {.enabled = true,
                                 .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                 .physical_tile_size = 64u},
       .tuning = {.non_replay_max_eager_bytes = 1024ull}}};
  const auto compiled = engine.compile_scene(scene);
  if (!compiled.ok()) {
    std::cerr << "FAIL host survival test scene compile failed\n";
    return false;
  }

  class UnboundNonReplayRunner final : public b::CustomIntegratorRunner {
  public:
    void render(Stream &, const b::detail::PathKernelDispatch &, bool) override {}
  };

  class UnboundNonReplayInstance final : public b::IntegratorInstance {
    c::IntegratorConfig _config;

  public:
    explicit UnboundNonReplayInstance(c::IntegratorConfig config) noexcept
        : _config{std::move(config)} {}
    [[nodiscard]] std::string_view name() const noexcept override {
      return "test_unbound_non_replay";
    }
    [[nodiscard]] const c::IntegratorConfig &config() const noexcept override {
      return _config;
    }
    [[nodiscard]] b::IntegratorCapabilities capabilities() const noexcept override {
      return {.supports_direct_light_queue = false,
              .supports_caustics_queue = false,
              .supports_surface_sorting = false,
              .supports_volume_guiding = false,
              .uses_path_stage_partition = false};
    }
    [[nodiscard]] std::shared_ptr<b::CustomIntegratorRunner> create_custom_runner(
        const b::detail::PathKernelConfig &path,
        const b::detail::PathKernelExecutorConfig &execution) const override {
      b::detail::prepare_resident_subpath(path, execution, {});
      return std::make_shared<UnboundNonReplayRunner>();
    }
    void emit_sample(const b::detail::PathKernelConfig &, b::detail::PathSampleContext &,
                     b::detail::PathCoroutineCutPolicy,
                     const SampleCompleteHandler &) const noexcept override {}
  };

  class UnboundNonReplayPlugin final : public b::IntegratorPlugin {
  public:
    [[nodiscard]] std::string_view name() const noexcept override {
      return "test_unbound_non_replay";
    }
    [[nodiscard]] std::shared_ptr<b::IntegratorInstance>
    create(const c::IntegratorConfig &config) const override {
      return std::make_shared<UnboundNonReplayInstance>(config);
    }
  };

  auto &reg = b::IntegratorRegistry::instance();
  if (!reg.find("test_unbound_non_replay")) {
    reg.register_plugin(std::make_shared<UnboundNonReplayPlugin>());
  }

  auto make_settings = [](std::string_view plugin_name) {
    c::RenderSettings s{.full_extent = {16u, 12u},
                        .seed = 7u,
                        .pixel_filter = c::PixelFilter::box,
                        .filter_width = 1.0f};
    s.integrator.integrator_config.plugin_name = std::string{plugin_name};
    s.integrator.caustics_solver.clear();
    s.integrator.max_bounces = 2u;
    s.integrator.diffuse_bounces = 2u;
    s.integrator.glossy_bounces = 2u;
    s.integrator.transmission_bounces = 2u;
    s.passes = {{.kind = c::PassKind::combined, .channels = 4u},
                {.kind = c::PassKind::sample_count, .channels = 1u}};
    return s;
  };
  const auto non_replay_settings = make_settings("test_unbound_non_replay");
  const auto bdpt_settings = make_settings("bdpt");
  const auto path_settings = make_settings("path");

  // 1. Non-replay session creation must throw a recoverable exception instead of aborting.
  bool caught_create = false;
  try {
    static_cast<void>(engine.create_session(*compiled.scene, non_replay_settings));
  } catch (const std::runtime_error &e) {
    caught_create =
        std::string_view{e.what()}.find("Non-replay path traversal") != std::string_view::npos;
    if (!caught_create) {
      std::cerr << "FAIL unexpected create_session exception text: " << e.what() << '\n';
      return false;
    }
  }
  if (!caught_create) {
    std::cerr << "FAIL non-replay create_session under 1 KiB cap did not throw\n";
    return false;
  }

  // 2. Host Engine and CompiledScene remain valid for replay-capable path rendering
  //    (and staged BDPT on GPU).
  auto verify_path_ok = [&](c::RenderSession &sess) {
    psycles::io::MemoryOutputSink sink;
    if (!sess.render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, sink) ||
        sink.cancelled()) {
      return false;
    }
    const auto *combined = sink.find(c::PassKind::combined);
    const auto *counts = sink.find(c::PassKind::sample_count);
    if (!combined || !counts || combined->pixels.size() != 16u * 12u * 4u ||
        counts->pixels.size() != 16u * 12u) {
      return false;
    }
    double rgb_sum = 0.0;
    for (std::size_t i = 0u; i < 16u * 12u; ++i) {
      if (counts->pixels[i] != 4.0f) { return false; }
      for (std::size_t ch = 0u; ch < 3u; ++ch) {
        const float v = combined->pixels[i * 4u + ch];
        if (!std::isfinite(v)) { return false; }
        rgb_sum += v;
      }
    }
    return rgb_sum > 1.0;
  };

  auto session = engine.create_session(*compiled.scene, path_settings);
  if (!session || !verify_path_ok(*session)) {
    std::cerr << "FAIL replay-capable path session failed after non-replay rejection\n";
    return false;
  }

  if (psycles::platform::execution_policy(device).is_scalar_cpu()) {
    bool caught_bdpt = false;
    try {
      static_cast<void>(engine.create_session(*compiled.scene, bdpt_settings));
    } catch (const std::runtime_error &e) {
      caught_bdpt =
          std::string_view{e.what()}.find("Non-replay path traversal") != std::string_view::npos;
    }
    if (!caught_bdpt) {
      std::cerr << "FAIL scalar CPU BDPT did not trigger non-replay budget check\n";
      return false;
    }
  } else {
    auto bdpt_session = engine.create_session(*compiled.scene, bdpt_settings);
    if (!bdpt_session || !verify_path_ok(*bdpt_session)) {
      std::cerr << "FAIL staged GPU BDPT with VT replay failed under 1 KiB non-replay cap\n";
      return false;
    }
  }

  // 3. Resetting a live session to an unsafe non-replay config must throw cleanly, leave
  //    render_samples returning false safely, and recover on reset back to path.
  bool caught_reset = false;
  try {
    session->reset(non_replay_settings);
  } catch (const std::runtime_error &e) {
    caught_reset =
        std::string_view{e.what()}.find("Non-replay path traversal") != std::string_view::npos;
  }
  if (!caught_reset) {
    std::cerr << "FAIL live session reset to non-replay config did not throw\n";
    return false;
  }
  {
    psycles::io::MemoryOutputSink failed_sink;
    if (session->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u},
                                failed_sink)) {
      std::cerr << "FAIL render_samples succeeded after failed reset\n";
      return false;
    }
  }
  session->reset(path_settings);
  if (!verify_path_ok(*session)) {
    std::cerr << "FAIL live session did not recover after reset back to path\n";
    return false;
  }

  std::cout << "[PASS] check_recoverable_non_replay_budget_host_survival\n";
  return true;
}

int main(int argc, char **argv) {
  Context context{argv[0]};
  auto device = context.create_device(argc > 1 ? argv[1] : "fallback");
  auto stream = device.create_stream();
  const bool expect_sorted =
      device.compute_warp_size() == luisa::compute::coro::radix_sort::warp_size;

  bool ok = true;
  ok = check_homogeneous_and_single_bucket_plan(device, stream) && ok;
  ok = check_specialization_equivalent_bytecode_vm_dedup(device, stream) && ok;

  for (const unsigned range : {256u, 257u, 4096u, 4097u}) {
    for (const unsigned count : {2597u, 5133u}) {
      ok = check_boundary_and_tail_surface_sort(device, stream, range, count,
                                                expect_sorted) &&
           ok;
    }
  }
  ok = check_boundary_and_tail_surface_sort(device, stream, 3687u, 131072u,
                                            expect_sorted) &&
       ok;
  for (const unsigned range : {256u, 257u}) {
    ok = check_multipartition_tail_surface_sort(device, stream, range, 196621u,
                                                expect_sorted) &&
         ok;
  }
  ok = check_consecutive_radix_scratch_reuse(device, stream, expect_sorted) && ok;
  ok = check_multistream_shared_factory(device, expect_sorted) && ok;
  ok = check_two_boundary_main_ray_sort(device, stream, expect_sorted) && ok;
  ok = check_non_replay_eager_memory_budget() && ok;
  ok = check_recoverable_non_replay_budget_host_survival(device) && ok;
  ok = check_jit_lut_slab_deduplication(device, stream) && ok;
  ok = check_default_shader_tuning_preserves_80_9000(device, stream) && ok;

  if (ok) {
    std::cout << "Surface bucket collapse and tiered/shared sort tests passed\n";
  }
  return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
