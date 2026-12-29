/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/render/schedule/memory/options.h>
#include "../vram_residency_planner.h"

#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rtx/accel.h>
#include <luisa/runtime/rtx/procedural_primitive.h>
#include <luisa/runtime/stream.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace psycles::render::detail {

struct SceneData;

inline constexpr std::uint32_t ooc_invalid_geometry = ~std::uint32_t{0u};
inline constexpr std::uint32_t shadow_result_ooc_miss = 2u;
inline constexpr std::string_view ooc_accel_extension_schema = "psycles.ooc_accel";
inline constexpr std::string_view ooc_accel_extension_binding = "geometry_index";

struct OocAccelGeometryInit {
  std::uint32_t geometry_index{};
  std::size_t vertex_count{};
  std::size_t triangle_count{};
  luisa::float3 bounds_min{};
  luisa::float3 bounds_max{};
  luisa::Hash128 geometry_content_hash{};
  bool use_intersection_positions{false};
  const luisa::float3 *host_positions{nullptr};
  const luisa::compute::Triangle *host_triangles{nullptr};
  // Resource index belongs to an independently managed procedural BLAS.
  bool external{};
};

// Only auxiliary TLASes with registered proxy/rebind slots can release a pin.
enum class OocGeometryPin : std::uint8_t { none, auxiliary, required };

struct OocImportCapacity {
  std::optional<std::uint64_t> os_hard_cap;
  std::uint64_t step_import_cap;
};

[[nodiscard]] OocImportCapacity ooc_import_capacity(
    std::uint64_t peak_budget, std::optional<std::uint64_t> current_budget,
    std::uint64_t current_usage, std::uint64_t cache_budget) noexcept;

// Archive metadata describes the native deserialized AS. The backend allocates
// a separate resource per mesh, so round each one before summing the charges.
[[nodiscard]] constexpr std::optional<std::uint64_t> ooc_blas_charge(
    std::uint64_t unpacked, std::uint64_t alignment) noexcept {
  if (!alignment || (alignment & (alignment - 1u)) ||
      unpacked > UINT64_MAX - (alignment - 1u)) {
    return std::nullopt;
  }
  return (unpacked + (alignment - 1u)) & ~(alignment - 1u);
}

struct OocAccelCacheStats {
  std::uint64_t total_geometries{0ull};
  std::uint64_t ooc_eligible_geometries{0ull};
  std::uint64_t pinned_geometries{0ull};
  std::uint64_t required_resident_geometries{0ull};
  std::uint64_t initial_resident_geometries{0ull};
  std::uint64_t paging_proxies_built{0ull};
  std::uint64_t archive_cache_hits{0ull};
  std::uint64_t archive_cache_builds{0ull};
  std::uint64_t archive_exports{0ull};
  std::uint64_t demand_service_passes{0ull};
  std::uint64_t aux_service_passes{0ull};
  std::uint64_t blas_imports{0ull};
  std::uint64_t direct_file_imports{0ull};
  std::uint64_t pinned_staging_imports{0ull};
  std::uint64_t host_buffer_imports{0ull};
  std::uint64_t fallback_rebuilds{0ull};
  std::uint64_t evictions{0ull};
  std::uint64_t thrash_guard_expansions{0ull};
  std::uint64_t tlas_rebuilds{0ull};
  std::uint64_t total_archive_bytes_on_disk{0ull};
  std::uint64_t total_unpacked_blas_bytes{0ull};
  std::uint64_t blas_allocation_alignment{1ull};
  std::uint64_t total_charged_blas_bytes{0ull};
  // Current and peak residency use the same per-resource charge as admission.
  std::uint64_t resident_blas_bytes{0ull};
  std::uint64_t peak_resident_blas_bytes{0ull};
  std::uint64_t gpu_budget_bytes{0ull};
  std::uint64_t bytes_imported{0ull};
  std::uint64_t os_vram_usage_bytes{0ull};
  std::uint64_t os_vram_budget_bytes{0ull};
  double compile_build_ms{0.0};
  double compile_export_ms{0.0};
  double compile_validate_ms{0.0};
  double import_ms{0.0};
  double evict_ms{0.0};
  double tlas_rebuild_ms{0.0};
  bool supported{false};
  bool backend_supports_direct_file{false};
  bool backend_supports_pinned_staging{false};
  bool backend_requires_geometry_rebind{false};
  OocAccelStorageMode storage_mode{OocAccelStorageMode::memory};
  bool host_geometry_full_residency{false};
  bool full_residency{false};

  [[nodiscard]] std::string stats_json() const;
};

bool query_os_local_vram(const luisa::compute::Device &device, std::uint64_t &usage,
                         std::uint64_t &budget) noexcept;
struct GeometryMemoryBudget {
  std::uint64_t adapter_luid{};
  std::uint64_t local_usage{};
  std::uint64_t local_budget{};
  std::uint64_t local_available{};
  std::uint64_t host_available{};
};
[[nodiscard]] bool query_geometry_budget(
    const luisa::compute::Device &device, GeometryMemoryBudget &out) noexcept;
[[nodiscard]] PlannerBudgetTelemetry query_planner_budget_telemetry(
    const luisa::compute::Device &device,
    std::uint64_t peak_os_budget_bytes = 0ull,
    std::optional<std::uint64_t> explicit_ooc_budget_bytes = std::nullopt,
    bool stale = false) noexcept;
[[nodiscard]] NonReplayMemoryLimits query_non_replay_memory_limits(
    const luisa::compute::Device &device) noexcept;
void trace_vram(const luisa::compute::Device &device, std::string_view phase,
                luisa::compute::Stream *stream = nullptr);

class OocAccelCache final : public std::enable_shared_from_this<OocAccelCache> {

public:
  using FilterReadyShader = luisa::compute::Shader1D<
      luisa::compute::ByteBuffer, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>, luisa::compute::Buffer<luisa::uint>,
      luisa::uint, luisa::uint>;
  using CollectShader = luisa::compute::Shader1D<
      luisa::compute::ByteBuffer, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>, luisa::uint, luisa::uint>;

  OocAccelCache(luisa::compute::Device device,
                const OocAccelCacheOptions &options);
  ~OocAccelCache() noexcept;

  [[nodiscard]] bool supported() const noexcept;
  // Whether regular mesh traversal can encounter a paging proxy. Eligibility
  // and pin statistics stay independent of the host-geometry residency plan.
  [[nodiscard]] bool has_ooc_geometries() const noexcept;
  [[nodiscard]] std::uint64_t peak_os_budget_bytes() const noexcept;
  void set_effective_gpu_budget_bytes(std::uint64_t bytes) noexcept;
  std::uint64_t trim_to_target_bytes(
      std::uint64_t target_resident_bytes,
      luisa::compute::Stream &stream,
      bool allow_disable_full_residency = false);
  [[nodiscard]] const OocAccelCacheOptions &options() const noexcept;

  // Builds/validates/exports archives for all static triangle geometries in
  // compile_batch-sized groups. Automatic placement defers paging proxies.
  void build_and_archive_all(
      SceneData &scene, luisa::compute::Stream &stream,
      std::span<const OocAccelGeometryInit> inits);

  // On a projected paging scene, build the proxies before retaining
  // optional local geometry. True means the caller must query memory again.
  [[nodiscard]] bool prepare_paging_proxies();

  // Required consumers retain raw BLAS handles and cannot be rebound to proxies.
  void pin_geometry(std::uint32_t geometry_index, OocGeometryPin pin) noexcept;
  [[nodiscard]] bool has_archive(std::uint32_t geometry_index) const noexcept;

  // Loads pins and warms up to initial_resident_limit meshes before TLAS
  // emplacement. The cache alone, or the cache plus measured host-backed
  // geometry credit, may fund complete residency after a live budget check.
  void prepare_initial_residency(SceneData &scene,
                                 luisa::compute::Stream &stream);

  // Records a primary or ambient-occlusion-local TLAS slot backed by this
  // geometry so evictions and imports swap handles safely in lockstep.
  void register_tlas_instance(std::uint32_t geometry_index,
                              std::uint32_t accel_index) noexcept;
  void register_ao_local_instance(std::uint32_t geometry_index,
                                  std::uint32_t ao_accel_index) noexcept;

  [[nodiscard]] bool
  is_geometry_resident_host(std::uint32_t geometry_index) const noexcept;
  [[nodiscard]] const luisa::compute::ProceduralPrimitive &
  proxy_primitive(std::uint32_t geometry_index) const noexcept;

  // Creates & uploads GPU proxy bounds, residency flags, demand counters, and
  // auxiliary shadow miss bitset after all scene instances have been registered.
  void upload_device_tables(luisa::compute::Stream &stream);

  // Eagerly restores every evicted geometry into VRAM and rebuilds TLASes
  // (used by non-wavefront schedulers and caustics solvers to keep warm-start
  // disk archive benefits without proxy suspensions).
  void ensure_all_resident_eager(SceneData &scene);

  // Services accumulated primary/surface/shadow misses from the device tables.
  void service_demands(luisa::compute::Stream &stream);
  void service_aux_misses(luisa::compute::Stream &stream);

  // Device-side DSL emission helpers used by traversal and shadow queue stages.
  [[nodiscard]] luisa::compute::Bool
  is_resident(luisa::compute::Expr<luisa::uint> geometry_index) const noexcept;
  [[nodiscard]] std::pair<luisa::compute::Float3, luisa::compute::Float3>
  proxy_bounds(luisa::compute::Expr<luisa::uint> geometry_index) const noexcept;
  void record_resident_hit(
      luisa::compute::Expr<luisa::uint> geometry_index) const noexcept;
  void record_aux_miss(
      luisa::compute::Expr<luisa::uint> geometry_index) const noexcept;

  [[nodiscard]] bool prefer_deferred_entry_drain() const noexcept;
  [[nodiscard]] const OocAccelCacheStats &stats() const noexcept;
  [[nodiscard]] std::string stats_json() const;

  [[nodiscard]] std::function<luisa::unique_ptr<
      luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
      const luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
      const luisa::compute::coro::WavefrontCoroExtensionStage &)>
  make_wavefront_extension_handler();

  [[nodiscard]] luisa::compute::coro::CoroExtensionMemoryBinding
  extension_memory_binding() const noexcept {
    return {.schema = ooc_accel_extension_schema, .filtered_advance = true};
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
};

} // namespace psycles::render::detail
