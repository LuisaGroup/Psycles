#pragma once

#include "../residency_keys.h"

#include <psycles/core/device/lookup3.h>
#include "../../sorting/ray_key.h"

#include <psycles/scene/scene.h>
#include <psycles/render/schedule/memory/options.h>

#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/stream.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

namespace psycles::render::detail {

inline constexpr std::uint32_t ooc_part_max_cells = 256u;
inline constexpr std::uint32_t ooc_part_max_slots = 16u;
inline constexpr std::uint32_t ooc_part_invalid_id = ~0u;
inline constexpr std::uint32_t ooc_part_source_object_bit = 0x80000000u;
inline constexpr std::uint32_t ooc_part_source_object_mask = 0x7FFFFFFFu;

// One first-hit witness per render session, collected only on request.
struct OffCameraPartitionWitness {
  enum Word : std::uint32_t {
    claimed, placement, primitive, depth, pixel_x, pixel_y, sample_index,
    world_x, world_y, world_z, ndc_x, ndc_y, camera_depth, word_count
  };
};

struct OocInstancePartitionTemplateInit {
  std::uint64_t mesh_handle{0ull};
  std::uint32_t template_object_index{0u};
  std::uint32_t source_primitive_offset{0u};
  std::uint8_t ray_visibility{0xffu};
};

struct OocInstancePartitionStats {
  std::uint64_t cells{0ull};
  std::uint64_t records{0ull};
  std::uint64_t templates{0ull};
  std::uint32_t active_slots{0u}, physical_banks{}, page_max_records{};
  std::uint64_t coarse_budget_bytes{}, reserved_bytes{}, fixed_bytes{}, build_scratch_bytes{}, upload_reserve_bytes{};
  std::uint64_t host_as_bytes{}, host_as_scratch_bytes{}, host_as_input_bytes{}, host_hit_record_bytes{};
  std::uint64_t refit_requests{};
  std::uint64_t loads{0ull};
  std::uint64_t evictions{0ull};
  std::uint64_t demand_batches{0ull};
  std::uint64_t instances_uploaded{0ull};
  std::uint64_t portable_record_capacity{}; // One real page per slot without a native size query.
  std::uint32_t peak_slot_instances{0u};
  double tlas_build_ms{0.0};

  [[nodiscard]] std::string stats_json() const;
};

struct OocPartitionShadowStepResult {
  luisa::compute::Bool occluded;
  luisa::compute::UInt miss_cell;
};

struct PartitionHitPayload {
  luisa::compute::UInt global_part_id{ooc_part_invalid_id};
  luisa::compute::Float4 o2w_r0{luisa::compute::make_float4(1.0f, 0.0f, 0.0f, 0.0f)};
  luisa::compute::Float4 o2w_r1{luisa::compute::make_float4(0.0f, 1.0f, 0.0f, 0.0f)};
  luisa::compute::Float4 o2w_r2{luisa::compute::make_float4(0.0f, 0.0f, 1.0f, 0.0f)};

  [[nodiscard]] luisa::compute::Bool is_partitioned() const noexcept {
    return global_part_id != ooc_part_invalid_id;
  }
};

// Full traversal keeps the winning transform. Compact bidirectional
// vertices encode a placement that is resolved when shading the vertex.
struct PartitionCandidate {
  luisa::compute::Float distance;
  luisa::compute::Bool found{false};
  luisa::compute::UInt template_instance{0u};
  luisa::compute::UInt placement{0u};
  luisa::compute::UInt primitive{0u};
  luisa::compute::Float2 bary{luisa::compute::make_float2(0.0f)};
  PartitionHitPayload payload{};

  void commit_template(luisa::compute::Var<luisa::compute::CommittedHit> &hit,
                       PartitionHitPayload &winner) const noexcept;
  void commit_placement(luisa::compute::Var<luisa::compute::CommittedHit> &hit) const noexcept;

private:
  void write_hit(luisa::compute::Var<luisa::compute::CommittedHit> &hit,
                 luisa::compute::Expr<luisa::uint> instance) const noexcept;
};

struct PartitionInverseTransform {
  luisa::compute::Float4x4 w2o;
  luisa::compute::Bool neg_scale;
};

[[nodiscard]] inline luisa::compute::Float4x4 partition_o2w_from_rows(
    luisa::compute::Expr<luisa::float4> r0,
    luisa::compute::Expr<luisa::float4> r1,
    luisa::compute::Expr<luisa::float4> r2) noexcept {
  return luisa::compute::make_float4x4(
      luisa::compute::make_float4(r0.x, r1.x, r2.x, 0.0f),
      luisa::compute::make_float4(r0.y, r1.y, r2.y, 0.0f),
      luisa::compute::make_float4(r0.z, r1.z, r2.z, 0.0f),
      luisa::compute::make_float4(r0.w, r1.w, r2.w, 1.0f));
}

[[nodiscard]] inline PartitionInverseTransform partition_w2o_and_neg_scale(
    luisa::compute::Expr<luisa::float4> r0,
    luisa::compute::Expr<luisa::float4> r1,
    luisa::compute::Expr<luisa::float4> r2) noexcept {
  using namespace luisa::compute;
  const auto c0 = make_float3(r0.x, r1.x, r2.x);
  const auto c1 = make_float3(r0.y, r1.y, r2.y);
  const auto c2 = make_float3(r0.z, r1.z, r2.z);
  const auto adj_r0 = cross(c1, c2);
  const auto adj_r1 = cross(c2, c0);
  const auto adj_r2 = cross(c0, c1);
  const auto det = dot(c0, adj_r0);
  const auto neg_scale = det < 0.0f;
  const auto inv_det = select(0.0f, 1.0f / det, det != 0.0f);
  const auto ir0 = adj_r0 * inv_det;
  const auto ir1 = adj_r1 * inv_det;
  const auto ir2 = adj_r2 * inv_det;
  const auto t = make_float3(r0.w, r1.w, r2.w);
  const auto w0 = make_float4(ir0, -dot(ir0, t));
  const auto w1 = make_float4(ir1, -dot(ir1, t));
  const auto w2 = make_float4(ir2, -dot(ir2, t));
  return {.w2o = partition_o2w_from_rows(w0, w1, w2),
          .neg_scale = neg_scale};
}

[[nodiscard]] inline luisa::compute::Float4x4 partition_select_float4x4(
    luisa::compute::Expr<luisa::float4x4> a,
    luisa::compute::Expr<luisa::float4x4> b,
    luisa::compute::Expr<bool> pick_b) noexcept {
  return luisa::compute::make_float4x4(
      luisa::compute::select(a[0], b[0], pick_b),
      luisa::compute::select(a[1], b[1], pick_b),
      luisa::compute::select(a[2], b[2], pick_b),
      luisa::compute::select(a[3], b[3], pick_b));
}

[[nodiscard]] inline luisa::compute::Float partition_object_random(
    luisa::compute::Expr<luisa::uint> global_part_id) noexcept {
  using namespace luisa::compute;
  // The partition record has no random_id. Keep its placement-based
  // Object Info value stable across cell evictions and page remapping.
  UInt a = core::lookup3::seed(1u);
  UInt b = a;
  UInt c = a + global_part_id;
  core::device::lookup3::operations.finalize(a, b, c);
  return c.cast<float>() * (1.0f / 4294967296.0f);
}

class OocInstancePartitionCache final
    : public std::enable_shared_from_this<OocInstancePartitionCache> {

public:
  using FilterReadyShader = luisa::compute::Shader1D<
      luisa::compute::ByteBuffer, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>, luisa::compute::Buffer<luisa::uint>,
      luisa::uint, luisa::uint>;
  using CollectShader = luisa::compute::Shader1D<
      luisa::compute::ByteBuffer, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>, luisa::uint, luisa::uint>;

  OocInstancePartitionCache(
      luisa::compute::Device device,
      const OocInstancePartitionOptions &options,
      std::shared_ptr<const scene::InstancedPartitionSet> partition_set,
      luisa::vector<OocInstancePartitionTemplateInit> templates,
      std::shared_ptr<const struct TriangleSelfMap> triangle_self_map = {});
  ~OocInstancePartitionCache() noexcept;
  // Only used when generating a linked shadow traversal. A structural
  // scene update can move the cache to a different owning scene.
  void bind_shadow_scene(std::weak_ptr<const struct SceneData> owner) noexcept;

  [[nodiscard]] std::uint32_t cell_count() const noexcept;
  [[nodiscard]] RaySpatialGrid ray_spatial_grid() const noexcept;
  [[nodiscard]] std::uint32_t active_slots() const noexcept;
  [[nodiscard]] bool uses_merged_demand() const noexcept;
  void record_wait(luisa::compute::Expr<luisa::uint> cell, bool waiting) const noexcept;
  // A separate closest-hit continuation is optional for resident banks.
  [[nodiscard]] bool split_partition_trace() const noexcept;
  [[nodiscard]] bool all_cells_resident_eager() const noexcept;
  [[nodiscard]] const OocInstancePartitionStats &stats() const noexcept;
  [[nodiscard]] std::string stats_json() const;
  [[nodiscard]] bool dispatch_telemetry_enabled() const noexcept;
  void begin_dispatch_telemetry(luisa::compute::Stream &stream, std::uint32_t first,
                                std::uint32_t count, std::uint32_t pixels, bool staged);
  [[nodiscard]] bool sample_milestones_enabled() const noexcept;
  void synchronize_sample_milestones(luisa::compute::Stream &stream);
  void change_sample_credit(luisa::compute::Expr<luisa::uint> sample,
                            luisa::compute::Expr<luisa::uint> pixel, bool acquire) const noexcept;
  [[nodiscard]] std::string end_dispatch_telemetry_json(luisa::compute::Stream &stream);

  void preload_initial(luisa::compute::Stream &stream);
  void service_demands(luisa::compute::Stream &stream);

  [[nodiscard]] PartitionCandidate trace_closest(
      const luisa::compute::Var<luisa::compute::Ray> &ray,
      luisa::compute::Expr<luisa::uint> visibility_mask,
      luisa::compute::Expr<luisa::uint> source_object,
      luisa::compute::Expr<luisa::uint> source_primitive,
      luisa::compute::Expr<float> limit,
      const std::function<void(luisa::compute::Expr<luisa::uint>)>
          &part_wait_resident) const noexcept;

  void emit_resolve_placement(
      luisa::compute::Expr<luisa::uint> placement_id,
      luisa::compute::UInt &template_inst_id,
      luisa::compute::UInt &source_prim_offset,
      PartitionHitPayload &payload) const noexcept;

  [[nodiscard]] bool has_caustics_receiver_templates(
      const struct SceneData &scene) const noexcept;

  void emit_trace_caustics_receiver_step(
      const struct SceneData &scene,
      const luisa::compute::Var<luisa::compute::Ray> &ray,
      luisa::compute::Expr<luisa::uint> visibility_mask,
      luisa::compute::Expr<luisa::uint> source_object,
      luisa::compute::Expr<luisa::uint> source_primitive,
      luisa::compute::UInt4 &tested_lo,
      luisa::compute::UInt4 &tested_hi,
      luisa::compute::Float &best_t,
      luisa::compute::Bool &hit_is_part,
      luisa::compute::UInt &part_tpl_obj,
      luisa::compute::UInt &part_prim,
      luisa::compute::UInt &part_gid,
      luisa::compute::Float2 &part_bary,
      luisa::compute::Float4 &o2w_r0,
      luisa::compute::Float4 &o2w_r1,
      luisa::compute::Float4 &o2w_r2,
      luisa::compute::UInt *miss_cell = nullptr) const noexcept;

  [[nodiscard]] OocPartitionShadowStepResult emit_trace_shadow_any_step(
      const luisa::compute::Var<luisa::compute::Ray> &ray,
      luisa::compute::Expr<luisa::uint> visibility_mask,
      luisa::compute::Expr<luisa::uint> source_object,
      luisa::compute::Expr<luisa::uint> source_primitive,
      luisa::compute::UInt4 &tested_lo,
      luisa::compute::UInt4 &tested_hi,
      luisa::compute::Expr<luisa::uint> light_object = ~0u,
      luisa::compute::Expr<luisa::uint> target_object = ~0u,
      luisa::compute::Expr<luisa::uint> target_primitive = ~0u) const noexcept;

  void emit_trace_shadow_any_blocking(
      const luisa::compute::Var<luisa::compute::Ray> &ray,
      luisa::compute::Expr<luisa::uint> visibility_mask,
      luisa::compute::Expr<luisa::uint> source_object,
      luisa::compute::Expr<luisa::uint> source_primitive,
      luisa::compute::Bool &occluded,
      const std::function<void(luisa::compute::Expr<luisa::uint>)>
          &part_wait_resident,
      luisa::compute::Expr<luisa::uint> light_object = ~0u,
      luisa::compute::Expr<luisa::uint> target_object = ~0u,
      luisa::compute::Expr<luisa::uint> target_primitive = ~0u) const noexcept;

  [[nodiscard]] std::function<luisa::unique_ptr<
      luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
      const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
      const luisa::compute::coro::WavefrontCoroExtensionStage &)>
  make_wavefront_extension_handler();

  [[nodiscard]] luisa::compute::coro::CoroExtensionMemoryBinding
  extension_memory_binding() const noexcept {
    return {.schema = ooc_part_extension_schema, .filtered_advance = true};
  }

  void encode_wavefront_filter_ready(
      const luisa::compute::coro::WavefrontCoroAdvanceFilterContext &ctx,
      const FilterReadyShader &filter_shader) noexcept;
  void dispatch_wavefront_collect(
      const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx,
      const CollectShader &collect_shader);

private:
  struct Impl;
  std::unique_ptr<Impl> _impl;
  std::shared_ptr<const TriangleSelfMap> _triangle_self_map;
};

} // namespace psycles::render::detail
