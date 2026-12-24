#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/schedule/renderer.h> through a Psycles Luisa target."
#endif

#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <psycles/scene/render.h>
#include <psycles/render/schedule/engine_config.h>
#include <psycles/render/integrators/transport/trace_schema.h>

#include <luisa/runtime/device.h>

namespace psycles::luisa_backend {

namespace detail {
struct FilmPassAccessorGpu;
} // namespace detail

inline constexpr auto luisa_wavefront_auto_tail_threshold =
    std::numeric_limits<std::uint32_t>::max();

enum class LuisaPathScheduler : std::uint8_t {
  megakernel,
  megakernel_per_sample,
  wavefront,
  wavefront_graph,
  wavefront_staged,
  persistent,
};

[[nodiscard]] constexpr std::string_view
luisa_path_scheduler_name(LuisaPathScheduler scheduler) noexcept {
  switch (scheduler) {
  case LuisaPathScheduler::megakernel:
    return "megakernel";
  case LuisaPathScheduler::megakernel_per_sample:
    return "megakernel-per-sample";
  case LuisaPathScheduler::wavefront:
    return "wavefront";
  case LuisaPathScheduler::wavefront_graph:
    return "wavefront-graph";
  case LuisaPathScheduler::wavefront_staged:
    return "wavefront-staged";
  case LuisaPathScheduler::persistent:
    return "persistent";
  }
  return {};
}

[[nodiscard]] constexpr std::optional<LuisaPathScheduler>
parse_luisa_path_scheduler(std::string_view name) noexcept {
  if (name == "megakernel") {
    return LuisaPathScheduler::megakernel;
  }
  if (name == "megakernel-per-sample") {
    return LuisaPathScheduler::megakernel_per_sample;
  }
  if (name == "wavefront") {
    return LuisaPathScheduler::wavefront;
  }
  if (name == "wavefront-graph") {
    return LuisaPathScheduler::wavefront_graph;
  }
  if (name == "wavefront-staged") {
    return LuisaPathScheduler::wavefront_staged;
  }
  if (name == "persistent") {
    return LuisaPathScheduler::persistent;
  }
  return std::nullopt;
}

[[nodiscard]] constexpr bool
valid_luisa_execution_block_size(std::uint32_t size) noexcept {
  // Mirrors the Luisa DSL workgroup contract, so invalid scheduler options
  // are rejected before shader AST construction reaches set_block_size().
  return size >= 32u && size <= 1024u && size % 32u == 0u;
}

[[nodiscard]] constexpr bool
valid_luisa_wavefront_execution_block_size(std::uint32_t size) noexcept {
  return valid_luisa_execution_block_size(size);
}

[[nodiscard]] constexpr bool
valid_luisa_persistent_scheduler_shape(std::uint32_t worker_count,
                                       std::uint32_t block_size,
                                       std::uint32_t fetch_size) noexcept {
  return worker_count != 0u && valid_luisa_execution_block_size(block_size) &&
         fetch_size != 0u &&
         static_cast<std::uint64_t>(block_size) * fetch_size <=
             std::numeric_limits<std::uint32_t>::max();
}

// The serial megakernel gives one invocation exclusive ownership of a pixel
// and loops over its sample batch. Every other mode launches the Cartesian
// product of pixels and samples and therefore requires race-free film writes.
[[nodiscard]] constexpr bool luisa_path_scheduler_uses_per_sample_dispatch(
    LuisaPathScheduler scheduler) noexcept {
  return scheduler != LuisaPathScheduler::megakernel;
}

// Scheduler policy and coroutine partitioning are orthogonal. Every
// coroutine scheduler consumes the same Cycles-stage CoroGraph so measured
// differences describe scheduling alone; the two megakernels contain no
// suspension points and remain the unsplit baselines.
[[nodiscard]] constexpr bool luisa_path_scheduler_uses_cycles_stage_partition(
    LuisaPathScheduler scheduler) noexcept {
  switch (scheduler) {
  case LuisaPathScheduler::wavefront:
  case LuisaPathScheduler::wavefront_graph:
  case LuisaPathScheduler::wavefront_staged:
  case LuisaPathScheduler::persistent:
    return true;
  case LuisaPathScheduler::megakernel:
  case LuisaPathScheduler::megakernel_per_sample:
    return false;
  }
  return false;
}

struct LuisaPathTrace {
  using Slot = std::array<float, 4u>;

  std::uint32_t pixel_x{};
  // Cycles film convention: zero is the lower row of the full image.
  std::uint32_t pixel_y{};
  std::uint32_t sample{};
  std::array<Slot, path_trace_schema::slot_count> slots{};
};

class LuisaPathTraceSink {

public:
  virtual ~LuisaPathTraceSink() noexcept = default;
  virtual void write(const LuisaPathTrace &trace) = 0;
};

struct LuisaPathTraceRequest {
  std::uint32_t pixel_x{};
  // Cycles film convention: zero is the lower row of the full image.
  std::uint32_t pixel_y{};
  std::uint32_t sample{};
  std::shared_ptr<LuisaPathTraceSink> sink;
};

// Hit-weighted diagnostic over the post-population ShaderData-equivalent
// closure count. Cycles and Psycles both cap the retained surface closure
// sequence at 64, so the map is injective: bin i records exactly count == i.
// This is intentionally not a material census; one event is recorded for
// every surface-shading invocation that reaches closure population.
inline constexpr std::uint32_t luisa_surface_closure_count_histogram_max = 64u;
inline constexpr std::size_t luisa_surface_closure_count_histogram_bin_count =
    static_cast<std::size_t>(luisa_surface_closure_count_histogram_max) + 1u;

struct LuisaSurfaceClosureCountHistogram {
  std::array<std::uint64_t, luisa_surface_closure_count_histogram_bin_count>
      counts{};
  // Device counters are four-way sharded IEEE-754 floats. `exact` is false
  // if any shard reached the largest consecutive integer or contained an
  // invalid/non-integral value; callers must then reject quantitative use.
  bool exact{};
};

class LuisaSurfaceClosureCountHistogramSink {

public:
  virtual ~LuisaSurfaceClosureCountHistogramSink() noexcept = default;
  virtual void write(const LuisaSurfaceClosureCountHistogram &histogram) = 0;
};

struct LuisaSurfaceClosureCountHistogramRequest {
  std::shared_ptr<LuisaSurfaceClosureCountHistogramSink> sink;
};

enum class LuisaVirtualTexturePrepackMode : std::uint8_t {
  off = 0u,
  memory = 1u,
  disk = 2u,
};

enum class LuisaVirtualTextureCopyQueueMode : std::uint8_t {
  off = 0u,
  direct = 1u,
  staged = 2u,
  staged_shader = 3u,
};

[[nodiscard]] constexpr std::string_view
luisa_virtual_texture_copy_queue_mode_name(
    LuisaVirtualTextureCopyQueueMode mode) noexcept {
  switch (mode) {
  case LuisaVirtualTextureCopyQueueMode::off:
    return "off";
  case LuisaVirtualTextureCopyQueueMode::direct:
    return "direct";
  case LuisaVirtualTextureCopyQueueMode::staged:
    return "staged";
  case LuisaVirtualTextureCopyQueueMode::staged_shader:
    return "staged_shader";
  }
  return "off";
}

enum class LuisaVirtualTextureCompressionMode : std::uint8_t {
  off = 0u,
  auto_hq = 1u,
  auto_compact = 2u,
  bc7 = 3u,
  bc3 = 4u,
  bc1 = 5u,
};

[[nodiscard]] constexpr std::string_view
luisa_virtual_texture_compression_mode_name(
    LuisaVirtualTextureCompressionMode mode) noexcept {
  switch (mode) {
  case LuisaVirtualTextureCompressionMode::off:
    return "off";
  case LuisaVirtualTextureCompressionMode::auto_hq:
    return "auto";
  case LuisaVirtualTextureCompressionMode::auto_compact:
    return "auto_compact";
  case LuisaVirtualTextureCompressionMode::bc7:
    return "bc7";
  case LuisaVirtualTextureCompressionMode::bc3:
    return "bc3";
  case LuisaVirtualTextureCompressionMode::bc1:
    return "bc1";
  }
  return "off";
}

enum class LuisaVirtualTextureCompressionQuality : std::uint8_t {
  fast = 0u,
  balanced = 1u,
  high = 2u,
};

[[nodiscard]] constexpr std::string_view
luisa_virtual_texture_compression_quality_name(
    LuisaVirtualTextureCompressionQuality quality) noexcept {
  switch (quality) {
  case LuisaVirtualTextureCompressionQuality::fast:
    return "fast";
  case LuisaVirtualTextureCompressionQuality::balanced:
    return "balanced";
  case LuisaVirtualTextureCompressionQuality::high:
    return "high";
  }
  return "balanced";
}

// Mip level selection mode for texture lookups. `mip0` samples base mip 0 only;
// `isotropic` computes ray-differential texel footprints and samples trilinearly;
// `anisotropic` computes the elliptical texel footprint and samples multiple
// points along the major axis.
enum class LuisaTextureMipMode : std::uint8_t {
  mip0 = 0,
  isotropic = 1,
  anisotropic = 2,
};

enum class LuisaVirtualTextureDStorageMode : std::uint8_t {
  off = 0u,
  staging = 1u,
  direct_atlas = 2u,
  auto_select = 3u,
};

[[nodiscard]] constexpr std::string_view
luisa_virtual_texture_dstorage_mode_name(
    LuisaVirtualTextureDStorageMode mode) noexcept {
  switch (mode) {
  case LuisaVirtualTextureDStorageMode::off:
    return "off";
  case LuisaVirtualTextureDStorageMode::staging:
    return "staging";
  case LuisaVirtualTextureDStorageMode::direct_atlas:
    return "direct_atlas";
  case LuisaVirtualTextureDStorageMode::auto_select:
    return "auto";
  }
  return "off";
}

[[nodiscard]] constexpr std::string_view
luisa_texture_mip_mode_name(LuisaTextureMipMode mode) noexcept {
  switch (mode) {
  case LuisaTextureMipMode::mip0:
    return "mip0";
  case LuisaTextureMipMode::isotropic:
    return "isotropic";
  case LuisaTextureMipMode::anisotropic:
    return "anisotropic";
  }
  return "mip0";
}

[[nodiscard]] constexpr bool
luisa_texture_mip_mode_uses_mipmaps(LuisaTextureMipMode mode) noexcept {
  return mode != LuisaTextureMipMode::mip0;
}

// Bounded-VRAM tiled virtual texture cache and on-demand texture streaming for
// wavefront schedulers. When enabled, scene images are only header-probed at
// compile_scene() time and decoded/uploaded on demand at tile granularity via
// the wavefront extension stage protocol.
struct LuisaVirtualTextureCacheOptions {
  bool enabled{false};
  // Zero negotiates a device-local budget after geometry upload. Positive
  // values select the fixed atlas + per-slot decode budget (bytes).
  std::uint64_t gpu_cache_budget_bytes{};
  // Physical tile dimension P in texels (including a 2-texel border per side so
  // closest, linear, and cubic B-spline filtering never sample outside a tile).
  // Supported values are 64 (60x60 logical interior) and 128 (124x124 interior).
  std::uint32_t physical_tile_size{64u};
  // Auto sizes the on-demand decoded-image LRU once, at storage admission.
  // A positive byte cap is fixed. Zero keeps the explicit eager-decode mode.
  static constexpr std::uint64_t automatic_host_budget = UINT64_MAX;
  std::uint64_t host_decoded_cache_budget_bytes{automatic_host_budget};
  bool report_stats{false};
  LuisaVirtualTexturePrepackMode prepack_mode{
      LuisaVirtualTexturePrepackMode::off};
  std::uint64_t host_prepacked_cache_budget_bytes{512ull * 1024ull * 1024ull};
  bool prepack_warm_on_init{false};
  std::string prepack_disk_dir{};
  bool enable_async_worker{false};
  std::uint32_t async_batch_slots{1u};
  LuisaVirtualTextureCopyQueueMode copy_queue_mode{
      LuisaVirtualTextureCopyQueueMode::off};
  LuisaVirtualTextureCompressionMode compression_mode{
      LuisaVirtualTextureCompressionMode::off};
  LuisaVirtualTextureCompressionQuality compression_quality{
      LuisaVirtualTextureCompressionQuality::balanced};
  bool enable_preflight{false};
  std::uint32_t preflight_stride{2u};
  std::uint32_t preflight_bounces{1u};
  bool preflight_overlap_pso{true};
  LuisaTextureMipMode mip_mode{LuisaTextureMipMode::mip0};
  std::uint32_t ptex_max_anisotropy{8u};
  bool ptex_legacy_compact_derivatives{false};
  LuisaVirtualTextureDStorageMode dstorage_mode{
      LuisaVirtualTextureDStorageMode::off};
  bool dstorage_bypass_os_cache{false};
  // Native tiled EXRs. The automatic RAM cache is part of the host decode
  // budget. A zero limit disables it. Disk preparation and BC are opt-in.
  std::uint64_t native_page_limit_bytes{UINT64_MAX};
  std::uint64_t native_pack_limit_bytes{8ull << 30u};
  std::string native_page_file{};
  std::string native_warm_file{};
  std::string native_bc_catalog{};
  // Opt-in lossy EXR compression. Explicit range catalogs take priority.
  bool native_adaptive_bc{false};
  // Retain generated-mip image pages too. Replays can add immutable .part-N
  // siblings under the same total disk limit. Existing files are never rewritten.
  // Ptex has separate face addressing and is never included.
  bool pack_regular_images{false};
  // Reuse compatible source blocks, independently of optional lossy
  // transcoding. Disabling this still samples the supplied mip chain.
  bool copy_source_blocks{true};
};

struct LuisaTextureLodTelemetry {
  std::uint32_t width{0};
  std::uint32_t height{0};
  std::uint64_t primary_hit_count{0};
  std::uint64_t secondary_hit_count{0};
  std::uint64_t primary_mismatch_count{0};
  std::uint64_t secondary_mismatch_count{0};
  double primary_max_abs_diff{0.0};
  double secondary_max_abs_diff{0.0};
  double primary_mean_continuous_lod{0.0};
  double primary_mean_requested_mip{0.0};
  double primary_mean_sampled_mip{0.0};
  double primary_mean_aniso_ratio{1.0};
  double primary_mean_tap_count{1.0};
  double secondary_mean_continuous_lod{0.0};
  double secondary_mean_requested_mip{0.0};
  double secondary_mean_sampled_mip{0.0};
  double secondary_mean_aniso_ratio{1.0};
  double secondary_mean_tap_count{1.0};
  std::array<std::uint64_t, 16> primary_requested_mip_hist{};
  std::array<std::uint64_t, 16> primary_sampled_mip_hist{};
  std::array<std::uint64_t, 16> secondary_requested_mip_hist{};
  std::array<std::uint64_t, 16> secondary_sampled_mip_hist{};
  std::vector<float> primary_lod_rgba;
  std::vector<float> secondary_lod_rgba;
  std::vector<float> primary_extra_rgba;
  std::vector<float> secondary_extra_rgba;
};

using LuisaTextureLodTelemetrySink =
    std::function<void(const LuisaTextureLodTelemetry &)>;

struct LuisaTextureLodTelemetryRequest {
  bool capture_per_pixel{true};
  LuisaTextureLodTelemetrySink callback{};
};

[[nodiscard]] constexpr bool
valid_luisa_virtual_texture_tile_size(std::uint32_t tile_size) noexcept {
  return tile_size == 64u || tile_size == 128u;
}

enum class LuisaOocAccelStorageMode : std::uint8_t {
  auto_select = 0u,
  disk,
  memory,
};

[[nodiscard]] constexpr std::string_view
luisa_ooc_accel_storage_mode_name(LuisaOocAccelStorageMode mode) noexcept {
  switch (mode) {
    case LuisaOocAccelStorageMode::auto_select:
      return "auto";
    case LuisaOocAccelStorageMode::disk:
      return "disk";
    case LuisaOocAccelStorageMode::memory:
      return "memory";
  }
  return "auto";
}

struct LuisaOocInstancePartitionOptions {
  bool enabled{true};
  std::uint32_t max_resident_slots{12u};
  bool report_stats{false};
};

// Out-of-core static triangle BLAS cache & streaming manager backed by
// LuisaCompute's AccelArchiveExt API. Evicted meshes remain represented in TLAS
// via single-AABB ProceduralPrimitive proxies; misses trigger demand loading on
// host via the wavefront extension stage protocol, or eager archive loading on
// non-wavefront schedulers.
struct LuisaOocAccelCacheOptions {
  bool enabled{false};
  std::uint64_t gpu_budget_bytes{512ull * 1024ull * 1024ull};
  LuisaOocAccelStorageMode storage_mode{LuisaOocAccelStorageMode::auto_select};
  std::string disk_dir{};
  std::uint64_t host_archive_budget_bytes{0ull};
  std::uint32_t build_batch_size{8u};
  std::uint32_t max_imports_per_step{64u};
  // With no explicit limit, bypass paging only if the complete BLAS set
  // fits the charged cache and live device budgets. A value (including zero)
  // requests normal demand paging after warming at most that many meshes.
  std::optional<std::uint32_t> initial_resident_limit{};
  std::uint32_t lru_pin_steps{4u};
  bool prefer_direct_storage{true};
  bool dstorage_upload{false};
  bool use_pinned_staging{true};
  bool verify_checksum{false};
  bool bypass_os_file_cache{false};
  bool pin_auxiliary_geometries{true};
  bool report_stats{false};
};

struct LuisaPathTracerOptions {
  bool next_event_estimation{true};
  // Cycles' HIP kernels are compiled with fast math and explicitly select
  // device fast transcendental functions. Keep that as the production
  // policy for every Psycles path-kernel scheduler; false is the strict
  // diagnostic baseline. This is a host/JIT choice, never a device branch.
  bool enable_fast_math{true};
  // All three modes record the same path program. The scheduler is a host-
  // side execution policy and is never inferred from the backend name, so a
  // GPU can use the megakernel baseline and fallback can exercise both
  // coroutine schedulers as well.
  LuisaPathScheduler scheduler{LuisaPathScheduler::megakernel};
  // Maximum number of live global frames in the wavefront scheduler. More
  // logical pixel/sample instances are admitted by backpressured refills.
  // Cycles' production wavefront benchmark admits at most 2^20 path states;
  // this is also a practical 848 MiB frame budget at the current 848-byte
  // Psycles frame. Callers can still request the GPU Coroutines paper's
  // 2^24 configuration explicitly when device memory permits it.
  std::uint32_t wavefront_frame_capacity{1u << 20u};
  // Host/JIT choice for Luisa's thread-local wavefront generate/resume
  // kernels. Unlike frame capacity, this is part of shader structure.
  std::uint32_t wavefront_execution_block_size{32u};
  // Runtime grid-stride lane ceiling for graph-wavefront consumers. Zero
  // launches one lane per active frame; nonzero values do not specialize
  // the shader and are intended for scheduler-policy sweeps.
  std::uint32_t wavefront_graph_worker_count{0u};
  // Exact one-continuation-at-a-time graph scheduling. This currently uses
  // one counter snapshot per action; delayed Markov prediction is a separate
  // policy so approximation can never enter correctness decisions.
  bool wavefront_graph_selective_scheduling{false};
  std::uint32_t wavefront_graph_refill_threshold{0u};
  // Graph-wavefront counter snapshots are accumulated on device and copied
  // to the host in contiguous batches. Batch size and pipeline depth are
  // runtime scheduling policy and do not specialize the path shaders.
  std::uint32_t wavefront_counter_readback_batch_size{4u};
  std::uint32_t wavefront_counter_readback_pipeline_depth{2u};
  // Once all logical samples have been generated, finish a residual set no
  // larger than this in one CoroGraph-derived state-machine kernel. The
  // automatic sentinel resolves from active dispatch capacity on the host;
  // zero disables and avoids compiling the optional tail kernel.
  std::uint32_t wavefront_tail_megakernel_threshold{
      luisa_wavefront_auto_tail_threshold};
  // Host/JIT policy for ordering the staged shade_surface queue by the
  // shader queue key. False preserves the same continuation cuts without
  // recording a key resolver, frame export, or sorting kernel, providing a
  // matched scheduler-only baseline.
  bool staged_surface_sorting{true};
  // Host/JIT policy that splits reduced direct-light visibility work from
  // shade_surface into an independent compact side-queue. Both modes use the
  // same PathKernelPipeline and evaluator.
  bool staged_direct_light_queue{true};
  // Persistent workers are independent of the logical image size. The
  // scheduler rounds this count up to a complete block.
  // The paper's persistent configuration is 2^15 workers, 128 threads per
  // block, and 16 block-sized batches fetched per acquisition.
  std::uint32_t persistent_worker_count{1u << 15u};
  // Kept backend-independent: fallback executes the same block scheduler
  // instead of being silently normalized to a scalar special case. The
  // single-wave default is an application tuning choice; callers retain
  // control because the best occupancy depends on the coroutine frame and
  // continuation resource footprint.
  std::uint32_t persistent_block_size{32u};
  // Runtime task-allocation granularity, measured in block-sized batches.
  // It does not enter shader AST/cache identity.
  std::uint32_t persistent_fetch_size{1u};
  bool persistent_shared_memory_soa{true};
  bool persistent_global_memory_extension{true};
  // Diagnostic-only, observational trace. The kernel writes this fixed
  // schema only for the requested full-film pixel and absolute sample.
  std::optional<LuisaPathTraceRequest> path_trace;
  // Diagnostic-only, hit-weighted count distribution. Presence is a
  // host/JIT specialization: production shaders contain neither the atomic
  // write nor a device-side enable branch. The sink receives cumulative
  // counts after each completed render_samples() call.
  std::optional<LuisaSurfaceClosureCountHistogramRequest>
      surface_closure_count_histogram;
  LuisaVirtualTextureCacheOptions virtual_texture_cache{};
  LuisaOocAccelCacheOptions ooc_accel_cache{};
  LuisaOocInstancePartitionOptions ooc_instance_partition{};
  LuisaTextureMipMode direct_texture_mip_mode{LuisaTextureMipMode::mip0};
  std::uint32_t ptex_max_anisotropy{8u};
  bool ptex_legacy_compact_derivatives{false};
  std::optional<LuisaTextureLodTelemetryRequest> texture_lod_telemetry{};
  bool build_light_tree{true};
  RenderTuningConfig tuning{};
  // Opt into a live memory limit for OOC wavefront rendering. The requested
  // capacity remains the ceiling. Fixed queues and non-OOC sessions keep
  // their configured capacity, as do devices without verified budgets.
  bool adaptive_wavefront_capacity{false};
  // A nonzero sample count opts a batch client into a single complete
  // render_samples({0, count, 0, count}) call. Progressive sessions leave
  // this at zero and always retain their complete accumulation buffers.
  // A zero extent negotiates with automatic VT. A positive extent limits
  // output windows explicitly (work windows may include a guiding halo).
  struct BatchFilm {
    std::uint32_t samples{};
    contract::ImageExtent tile_limit{};
  } batch_film{};
};

using LuisaEngineConfig = LuisaPathTracerOptions;

class LuisaPathTracerBackend final : public contract::RendererBackend {

private:
  luisa::compute::Device _device;
  LuisaPathTracerOptions _options;
  std::shared_ptr<const detail::FilmPassAccessorGpu> _film_pass_accessor;

public:
  explicit LuisaPathTracerBackend(luisa::compute::Device device,
                                  LuisaPathTracerOptions options = {}) noexcept;

  [[nodiscard]] contract::SceneCompilation
  compile_scene(const contract::SceneSnapshot &snapshot) override;

  // A known initial render lets the residency planner account for the
  // actual film window and passes before committing optional resources.
  // This neither retains the reference nor restricts subsequent sessions.
  [[nodiscard]] contract::SceneCompilation
  compile_scene(const contract::SceneSnapshot &snapshot,
                const contract::RenderSettings &initial_render);

  [[nodiscard]] std::unique_ptr<contract::RenderSession>
  create_session(const contract::CompiledScene &scene,
                 const contract::RenderSettings &settings) override;
};

// Explicitly overlays PSYCLES_* / LUISA_SIMD_WARP_WIDTH process environment
// overrides onto `config`. CLI binaries call this during startup; library
// embedders and multi-session processes should configure `config` directly.
void apply_psycles_env_overrides(LuisaEngineConfig &config) noexcept;

[[nodiscard]] std::string
luisa_compiled_scene_fatal_error(const contract::CompiledScene &scene);

[[nodiscard]] std::optional<std::string>
luisa_compiled_scene_ooc_partition_stats_json(
    const contract::CompiledScene &scene);

} // namespace psycles::luisa_backend
