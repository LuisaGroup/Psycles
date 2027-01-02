#pragma once

#include "../residency_keys.h"

#include <psycles/compiler/svm/ir.h>
#include <psycles/compiler/svm/scene.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/memory/options.h>
#include <psycles/render/schedule/tuning.h>

#include "../../../shaders/context/scene_image.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <luisa/core/basic_types.h>
#include <luisa/core/stl/memory.h>
#include <luisa/coro/coro_scheduler.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/dsl/syntax.h>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/buffer.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/image.h>
#include <luisa/runtime/shader.h>
#include <luisa/runtime/stream.h>

namespace psycles::render::detail {

struct SceneData;

inline constexpr std::uint32_t vt_invalid_page = ~std::uint32_t{0u};
inline constexpr std::uint32_t vt_border_size = 2u;
inline constexpr std::uint32_t vt_page_resident_bit = 0x80000000u;
inline constexpr std::uint32_t vt_page_slot_mask = 0x7fffffffu;

inline constexpr std::uint32_t vt_desc_interp_mask = 0x3u;
inline constexpr std::uint32_t vt_desc_ext_shift = 2u;
inline constexpr std::uint32_t vt_desc_ext_mask = 0x3u << vt_desc_ext_shift;
inline constexpr std::uint32_t vt_desc_flag_float4 = 1u << 4u;
inline constexpr std::uint32_t vt_desc_flag_virtual = 1u << 5u;
inline constexpr std::uint32_t vt_desc_flag_load_failed = 1u << 6u;
inline constexpr std::uint32_t vt_desc_flag_ptex = 1u << 7u;

struct VtMipLevelGpu {
  luisa::uint width{};
  luisa::uint height{};
  luisa::uint tiles_x{};
  luisa::uint tiles_y{};
  luisa::uint page_table_offset{};
  luisa::uint page_count{};
  luisa::uint pad0{};
  luisa::uint pad1{};
};

static_assert(sizeof(VtMipLevelGpu) == 32u);

struct VtImageDescGpu {
  luisa::uint width{};
  luisa::uint height{};
  luisa::uint tiles_x{};
  luisa::uint tiles_y{};
  luisa::uint page_table_offset{};
  luisa::uint flags{};
  luisa::uint direct_texture_slot{};
  luisa::uint pool_index{};
  luisa::uint mip_table_offset{};
  luisa::uint mip_count{};
  luisa::uint pad0{};
  luisa::uint decode_offset{}; // Base of resident per-slot transforms, zero for native sampling.
};

static_assert(sizeof(VtImageDescGpu) == 48u);
static_assert(alignof(VtImageDescGpu) == alignof(luisa::uint));

struct VtSampleResult {
  luisa::float4 color{};
  luisa::uint miss_page{vt_invalid_page};
};

struct VtPoolConfigGpu {
  luisa::uint num_atlases{};
  luisa::uint atlas_tiles_x_log2{};
  luisa::uint atlas_tiles_x_mask{};
  luisa::uint full_atlases{};
  luisa::uint split_rows{};
  luisa::uint bindless_base{};
  luisa::uint epoch_offset{};
  luisa::uint channel_swizzle{};
  float inv_width{};
  float inv_tail_height{};
};

static_assert(sizeof(VtPoolConfigGpu) == 40u);
static_assert(alignof(VtPoolConfigGpu) == alignof(luisa::uint));

struct VtPtexFaceGpu {
  luisa::uint packed_res{};
  luisa::uint mip_or_const_offset{};
  luisa::uint mip_count{};
  luisa::uint pad0{};
};

static_assert(sizeof(VtPtexFaceGpu) == 16u);
static_assert(alignof(VtPtexFaceGpu) == alignof(luisa::uint));

struct VtPtexMipGpu {
  luisa::uint packed_info{};
  luisa::uint tiles_x{};
  luisa::uint tiles_y{};
  luisa::uint page_offset{};
};

static_assert(sizeof(VtPtexMipGpu) == 16u);
static_assert(alignof(VtPtexMipGpu) == alignof(luisa::uint));

} // namespace psycles::render::detail

LUISA_STRUCT(psycles::render::detail::VtMipLevelGpu,
             width, height, tiles_x, tiles_y, page_table_offset, page_count,
             pad0, pad1){};
LUISA_STRUCT(psycles::render::detail::VtImageDescGpu,
             width, height, tiles_x, tiles_y, page_table_offset, flags,
             direct_texture_slot, pool_index, mip_table_offset, mip_count,
             pad0, decode_offset){};
LUISA_STRUCT(psycles::render::detail::VtSampleResult,
             color, miss_page){};
LUISA_STRUCT(psycles::render::detail::VtPoolConfigGpu,
             num_atlases, atlas_tiles_x_log2, atlas_tiles_x_mask,
             full_atlases, split_rows, bindless_base,
             epoch_offset, channel_swizzle, inv_width, inv_tail_height){};
LUISA_STRUCT(psycles::render::detail::VtPtexFaceGpu,
             packed_res, mip_or_const_offset, mip_count, pad0){};
LUISA_STRUCT(psycles::render::detail::VtPtexMipGpu,
             packed_info, tiles_x, tiles_y, page_offset){};

namespace psycles::render::detail {

struct VtProbedSceneImage {
  scene::ImageId id{};
  std::string name;
  std::vector<std::uint8_t> encoded_data;
  scene::ImageAlphaType alpha_type{scene::ImageAlphaType::straight};
  scene::ImageColorSpace color_space{scene::ImageColorSpace::data};
  bool load_failed{false};
  bool force_direct{false};
  std::uint32_t texture_limit{0u};
  io::ProbedImageInfo probed{};
  std::string source_path;
  bool is_ptex{false};
  bool used_by_world{};
  bool world_camera_only{};
};

struct StageLifetimeLedger;
struct FrameResidency;

struct VirtualTextureCacheStats {
  struct PoolWorkingSet {
    std::uint32_t sources{};
    std::uint32_t pages{};
    std::uint32_t slots{};
  };
  std::vector<PoolWorkingSet> working_sets;
  std::uint32_t total_images{};
  std::uint32_t virtual_images{};
  std::uint64_t images_decoded{};
  std::uint32_t byte4_virtual_pages{};
  std::uint32_t byte4_cache_capacity{};
  std::uint32_t byte4_peak_resident{};
  std::uint32_t float4_virtual_pages{};
  std::uint32_t float4_cache_capacity{};
  std::uint32_t float4_peak_resident{};
  std::uint32_t physical_tile_size{};
  std::uint32_t tile_border{vt_border_size};
  std::uint32_t logical_tile_size{};
  std::uint64_t gpu_budget_bytes{};
  bool automatic_budget{};
  std::uint64_t full_residency_bytes{};
  std::uint64_t budget_headroom_bytes{};
  std::uint64_t budget_peak_bytes{};
  std::uint64_t budget_overhead_bytes{};
  std::uint64_t budget_guard_bytes{};
  std::optional<std::uint64_t> adapter_usage_bytes{};
  std::uint64_t budget_capacity_bytes{};
  const char *budget_reason{"fixed"};
  std::uint64_t gpu_allocated_atlas_bytes{};
  std::uint64_t gpu_allocated_metadata_bytes{};
  std::uint64_t fault_batches{};
  std::uint64_t tiles_loaded{};
  std::uint64_t tiles_evicted{};
  std::uint64_t secondary_misses_coalesced{};
  std::uint64_t host_decode_evictions{};
  std::uint64_t host_tail_evictions{};
  std::uint64_t host_tail_hits{};
  std::uint64_t native_fine_levels_skipped{};
  std::uint64_t prepack_hits{};
  std::uint64_t prepack_misses{};
  std::uint64_t prepack_evictions{};
  std::uint64_t prepack_disk_reads{};
  std::uint64_t prepack_disk_writes{};
  std::uint64_t prepack_resident_bytes{};
  double prepack_disk_ms{};
  double collect_sync_ms{};
  std::uint64_t source_bc_images{}, source_bc_direct{};
  std::uint64_t source_bc_pages{}, source_bc_bytes{};
  double source_bc_copy_ms{};
  double decode_ms{};
  double pack_ms{};
  double upload_ms{};
  std::uint64_t async_batches{};
  std::uint64_t async_poll_ready_hits{};
  std::uint64_t async_wait_calls{};
  double async_wait_ms{};
  double async_worker_busy_ms{};
  std::uint64_t async_drains{};
  VirtualTextureCopyQueueMode active_copy_queue_mode{
      VirtualTextureCopyQueueMode::off};
  VirtualTextureCompressionMode active_compression_mode{
      VirtualTextureCompressionMode::off};
  std::uint32_t byte4_tile_bytes{};
  std::uint32_t float4_tile_bytes{};
  std::string pool_summary;
  std::uint64_t gpu_upload_bytes{};
  std::uint64_t copy_queue_batches{};
  std::uint64_t copy_queue_h2d_bytes{};
  std::uint64_t copy_queue_atlas_bytes{};
  double copy_queue_submit_ms{};
  std::uint32_t async_batch_slots{1u};
  std::uint32_t async_peak_in_flight{0u};
  std::uint64_t async_out_of_order_publishes{0ull};
  std::uint64_t async_deferred_admissions{0ull};
  std::uint64_t host_allocated_vt_bytes{};
  std::uint64_t device_allocated_vt_bytes{};
  std::uint64_t peak_host_decoded_bytes{};
  std::uint64_t peak_prepack_resident_bytes{};
  bool preflight_enabled{false};
  bool preflight_overlapped{false};
  std::uint32_t preflight_stride{0u};
  std::uint32_t preflight_bounces{0u};
  std::uint32_t preflight_tiles_discovered{0u};
  std::uint32_t preflight_tiles_loaded{0u};
  std::uint64_t preflight_upload_bytes{0ull};
  double preflight_compile_ms{0.0};
  double preflight_trace_ms{0.0};
  double preflight_service_ms{0.0};
  double preflight_total_ms{0.0};
  double pso_compile_ms{0.0};
  TextureMipMode active_mip_mode{TextureMipMode::mip0};
  std::uint64_t total_mip_pages{};
  std::uint64_t unique_pages_loaded{};
  std::uint64_t tiles_reloaded{};
  std::uint64_t bytes_loaded_total{};
  std::uint64_t preflight_bytes_loaded{};
  std::uint64_t fault_frames_total{};
  std::vector<std::uint64_t> unique_pages_per_mip;
  std::vector<std::uint64_t> tiles_loaded_per_mip;
  const char *gpu_bc_backend{"off"};
  std::uint64_t gpu_bc_tiles_encoded{};
  double gpu_bc_ms{};
  VirtualTextureDStorageMode active_dstorage_mode{
      VirtualTextureDStorageMode::off};
  bool dstorage_hardware_direct_io{false};
  std::uint64_t dstorage_staging_reads{};
  std::uint64_t dstorage_staging_bytes{};
  std::uint64_t dstorage_direct_reads{};
  std::uint64_t dstorage_direct_bytes{};
  std::uint64_t dstorage_fallback_reads{};
  double dstorage_submit_ms{};
  std::uint64_t native_exr_page_decodes{}, native_exr_reader_opens{};
  std::uint64_t regular_pack_reads{}, regular_pack_writes{};
  std::uint64_t native_ram_hits{}, native_disk_hits{}, native_disk_writes{}, native_evictions{};
  std::uint64_t peak_native_bytes{}, native_format_sources{};
  double native_format_ms{}, native_encode_ms{}, native_lookup_ms{}, native_store_ms{};
};

[[nodiscard]] std::set<scene::ImageId> world_surface_image_ids(
    const SceneData &scene, compiler::svm::ImageRayScope rays);

// RAII guard for pre-render standalone passes (displacement bake and
// background importance bake) that need direct access to a small subset of
// scene images without keeping the full texture set resident at render time.
class TemporaryDirectTextureScope {

private:
  std::shared_ptr<SceneData> _scene;
  std::vector<luisa::compute::Image<float>> _temp_images;
  std::vector<std::uint32_t> _rebound_slots;
  bool _active{false};

public:
  TemporaryDirectTextureScope() noexcept = default;
  TemporaryDirectTextureScope(
      std::shared_ptr<SceneData> scene,
      luisa::compute::Stream &stream,
      const std::set<scene::ImageId> &image_ids);
  TemporaryDirectTextureScope(const TemporaryDirectTextureScope &) = delete;
  TemporaryDirectTextureScope &
  operator=(const TemporaryDirectTextureScope &) = delete;
  TemporaryDirectTextureScope(TemporaryDirectTextureScope &&other) noexcept;
  TemporaryDirectTextureScope &
  operator=(TemporaryDirectTextureScope &&other) noexcept;
  ~TemporaryDirectTextureScope() noexcept;

  void release() noexcept;
};

struct VtSampleLodResult {
  luisa::float4 color;
  luisa::uint miss_page;
  float continuous_lod;
  float requested_mip;
  float sampled_mip;
  float aniso_ratio;
  luisa::uint tap_count;
  luisa::uint lod_valid;
};

struct VtLodSampleInfo {
  luisa::compute::Bool valid{false};
  luisa::compute::Float continuous_lod{0.0f};
  luisa::compute::Float requested_mip{0.0f};
  luisa::compute::Float sampled_mip{0.0f};
  luisa::compute::Float aniso_ratio{1.0f};
  luisa::compute::Float tap_count{1.0f};
};

class VirtualTextureCache final
    : public std::enable_shared_from_this<VirtualTextureCache> {

public:
  struct Impl;

  using CollectShader = luisa::compute::Shader1D<
      luisa::compute::ByteBuffer, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>, luisa::uint, luisa::uint>;

  using FilterReadyShader = luisa::compute::Shader1D<
      luisa::compute::ByteBuffer, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>, luisa::compute::Buffer<luisa::uint>,
      luisa::uint, luisa::uint>;

  using SampleCallable = luisa::compute::Callable<VtSampleResult(
      luisa::compute::Buffer<VtPoolConfigGpu>,
      luisa::compute::Buffer<VtImageDescGpu>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::BindlessArray,
      luisa::uint,
      luisa::uint,
      luisa::float2)>;

  using PreflightDemandCallable = luisa::compute::Callable<void(
      luisa::compute::Buffer<VtImageDescGpu>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::uint,
      luisa::float2,
      luisa::uint)>;

  using SampleMipCallable = luisa::compute::Callable<VtSampleLodResult(
      luisa::compute::Buffer<VtPoolConfigGpu>,
      luisa::compute::Buffer<VtImageDescGpu>,
      luisa::compute::Buffer<VtMipLevelGpu>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::BindlessArray,
      luisa::uint,
      luisa::uint,
      luisa::float2,
      luisa::float2,
      luisa::float2)>;

  using PreflightMipDemandCallable = luisa::compute::Callable<void(
      luisa::compute::Buffer<VtImageDescGpu>,
      luisa::compute::Buffer<VtMipLevelGpu>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::uint,
      luisa::float2,
      luisa::float2,
      luisa::float2,
      luisa::uint)>;

  using SamplePtexCallable = luisa::compute::Callable<VtSampleLodResult(
      luisa::compute::Buffer<VtPoolConfigGpu>,
      luisa::compute::Buffer<VtImageDescGpu>,
      luisa::compute::Buffer<VtPtexFaceGpu>,
      luisa::compute::Buffer<VtPtexMipGpu>,
      luisa::compute::Buffer<luisa::float4>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::compute::BindlessArray,
      luisa::uint,
      luisa::uint,
      luisa::uint,
      luisa::float2,
      luisa::float2,
      luisa::float2)>;

  using PreflightPtexDemandCallable = luisa::compute::Callable<void(
      luisa::compute::Buffer<VtImageDescGpu>,
      luisa::compute::Buffer<VtPtexFaceGpu>,
      luisa::compute::Buffer<VtPtexMipGpu>,
      luisa::compute::Buffer<luisa::uint>,
      luisa::uint,
      luisa::uint,
      luisa::float2,
      luisa::float2,
      luisa::float2,
      luisa::uint)>;

private:
  std::unique_ptr<Impl> _impl;
public:
  VirtualTextureCache(
      luisa::compute::Device device,
      luisa::compute::Stream &stream,
      const VirtualTextureCacheOptions &options,
      std::span<const VtProbedSceneImage> probed_images,
      std::span<const compiler::svm::ImageBinding> svm_image_handles,
      std::span<const ImageBindingGpu> svm_image_bindings,
      const compiler::svm::CompiledShaderTable *compilation = nullptr,
      const RenderTuningConfig &tuning = {},
      std::vector<std::string> *diagnostics = nullptr,
      bool defer_automatic_storage = false);
  ~VirtualTextureCache() noexcept;

  [[nodiscard]] static std::shared_ptr<VirtualTextureCache> create(
      luisa::compute::Device &device,
      luisa::compute::Stream &stream,
      const VirtualTextureCacheOptions &options,
      std::span<const VtProbedSceneImage> probed_images,
      std::span<const compiler::svm::ImageBinding> svm_image_handles,
      std::span<const ImageBindingGpu> svm_image_bindings,
      const compiler::svm::CompiledShaderTable *compilation = nullptr,
      const RenderTuningConfig &tuning = {},
      std::vector<std::string> *diagnostics = nullptr,
      bool defer_automatic_storage = false);

  // Only automatic scene builds may defer allocation. After the first commit
  // there is no pending state and no live atlas can be moved.
  [[nodiscard]] bool storage_pending() const noexcept;
  [[nodiscard]] std::uint64_t storage_reserve_bytes(const StageLifetimeLedger &ledger) const;
  void commit_storage(luisa::compute::Stream &stream, const StageLifetimeLedger &ledger);
  void commit_storage(luisa::compute::Stream &stream, StageLifetimeLedger &ledger,
                      FrameResidency *frame);

  [[nodiscard]] bool has_virtual_images() const noexcept;
  [[nodiscard]] bool has_ptex_images() const noexcept;
  [[nodiscard]] TextureMipMode mip_mode() const noexcept;
  [[nodiscard]] bool async_worker_enabled() const noexcept;
  [[nodiscard]] std::uint32_t async_batch_slots() const noexcept;
  [[nodiscard]] std::uint32_t
  current_async_in_flight_limit() const noexcept;
  [[nodiscard]] VirtualTextureCopyQueueMode
  active_copy_queue_mode() const noexcept;
  [[nodiscard]] VirtualTextureCompressionMode
  active_compression_mode() const noexcept;
  [[nodiscard]] bool prefer_deferred_entry_drain() const noexcept;
  [[nodiscard]] bool filtered_advance_enabled() const noexcept;
  [[nodiscard]] bool eager_fallback_active() const noexcept;
  [[nodiscard]] std::uint64_t estimated_eager_direct_bytes() const noexcept;
  [[nodiscard]] bool is_virtual_binding(std::int32_t binding_id) const noexcept;
  [[nodiscard]] std::size_t binding_count() const noexcept;
  [[nodiscard]] std::uint32_t physical_tile_size() const noexcept;
  [[nodiscard]] std::uint32_t logical_tile_size() const noexcept;
  [[nodiscard]] const VirtualTextureCacheStats &stats() const noexcept;
  [[nodiscard]] std::string stats_json() const;
  void dump_profile_if_enabled() const noexcept;
  [[nodiscard]] bool has_fatal_error() const noexcept;
  [[nodiscard]] std::string fatal_error_message() const;
  [[nodiscard]] bool pack_all_regular_pages(
      std::span<const std::uint32_t> demand_filter = {},
      bool expand_touched_sources = false);
  [[nodiscard]] std::uint32_t preflight_stride() const noexcept;
  [[nodiscard]] std::uint32_t preflight_bounces() const noexcept;
  std::uint32_t evict_pages_below_mip_for_test(
      luisa::compute::Stream &stream,
      std::uint32_t min_keep_mip);
  void invalidate_host_cache_for_test(luisa::compute::Stream &stream);

  [[nodiscard]] luisa::compute::Bool
  is_resident(luisa::compute::Expr<luisa::uint> page_id) const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_2d_const(
      std::int32_t binding_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::UInt *miss_page_out,
      bool record_bitset = true,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_2d_dynamic(
      luisa::compute::Expr<std::int32_t> image_texture_id,
      luisa::compute::Expr<luisa::float2> uv,
      const luisa::compute::BindlessArray &direct_heap,
      luisa::compute::UInt *miss_page_out,
      bool record_bitset = true,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_2d_const_mip(
      std::int32_t binding_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      luisa::compute::UInt *miss_page_out,
      bool record_bitset = true,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_2d_dynamic_mip(
      luisa::compute::Expr<std::int32_t> image_texture_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      const luisa::compute::BindlessArray &direct_heap,
      luisa::compute::UInt *miss_page_out,
      bool record_bitset = true,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_ptex_const(
      std::int32_t binding_id,
      luisa::compute::Expr<luisa::uint> face_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      luisa::compute::UInt *miss_page_out,
      bool record_bitset = true,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_ptex_dynamic(
      luisa::compute::Expr<std::int32_t> image_texture_id,
      luisa::compute::Expr<luisa::uint> face_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      luisa::compute::UInt *miss_page_out,
      bool record_bitset = true,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;

  void record_preflight_demand_2d(
      luisa::compute::Expr<std::int32_t> image_texture_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::uint> weight) const noexcept;
  void record_preflight_demand_2d(
      luisa::compute::Expr<std::int32_t> image_texture_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      luisa::compute::Expr<luisa::uint> weight) const noexcept;
  void record_preflight_demand_ptex(
      luisa::compute::Expr<std::int32_t> image_texture_id,
      luisa::compute::Expr<luisa::uint> face_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      luisa::compute::Expr<luisa::uint> weight) const noexcept;
  void clear_preflight_demand_buffers(
      luisa::compute::CommandList &cmd) noexcept;
  void enqueue_preflight_demand_readback(
      luisa::compute::CommandList &cmd) noexcept;
  void read_preflight_demand_histogram(
      luisa::compute::Stream &stream,
      std::vector<std::uint32_t> &out_hist,
      bool readback_already_synced = false) noexcept;
  void service_preflight_misses(
      luisa::compute::Stream &stream,
      bool readback_already_synced = false) noexcept;
  void prepare_timeline_labels_host() const noexcept;
  void record_preflight_event(std::uint64_t start_ns,
                              std::uint64_t end_ns,
                              std::string name,
                              std::string detail = {}) const noexcept;
  void record_pso_compile_event(std::uint64_t start_ns,
                                std::uint64_t end_ns,
                                std::string name,
                                std::string detail = {}) const noexcept;
  void set_preflight_timing_stats(bool enabled,
                                  bool overlapped,
                                  std::uint32_t stride,
                                  std::uint32_t bounces,
                                  double compile_ms,
                                  double trace_ms,
                                  double service_ms,
                                  double total_ms) noexcept;
  void set_pso_compile_ms(double ms) noexcept;
  [[nodiscard]] bool has_profiler() const noexcept;

  [[nodiscard]] luisa::move_only_function<
      luisa::unique_ptr<luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler>(
          luisa::compute::coro::WavefrontCoroExtensionPrepareContext &,
          const luisa::compute::coro::WavefrontCoroExtensionStage &)>
  make_wavefront_extension_handler() noexcept;

  [[nodiscard]] luisa::compute::coro::CoroExtensionMemoryBinding
  extension_memory_binding() const noexcept {
    return {.schema = vt_extension_schema,
            .filtered_advance = filtered_advance_enabled() && has_virtual_images(),
            .blocking_async = async_worker_enabled(),
            .async_domain = vt_extension_schema,
            .max_in_flight = async_batch_slots()};
  }

  void service_bitset_misses(luisa::compute::Stream &stream) noexcept;

  void dispatch_wavefront_collect(
      const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx,
      const CollectShader &collect_shader) noexcept;

  void encode_wavefront_filter_ready(
      const luisa::compute::coro::WavefrontCoroAdvanceFilterContext &ctx,
      const FilterReadyShader &filter_shader) noexcept;

  [[nodiscard]] bool submit_async_wavefront_collect(
      const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx,
      const CollectShader &collect_shader) noexcept;
  void notify_async_scheduler_progress(
      const luisa::compute::coro::WavefrontCoroSchedulerSnapshot &snapshot,
      bool waiting_for_progress) noexcept;
  [[nodiscard]] luisa::compute::coro::WavefrontCoroAsyncPollResult
  poll_async_wavefront() noexcept;
  [[nodiscard]] bool poll_async_wavefront_ready(
      luisa::compute::coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept;
  void wait_async_wavefront() noexcept;
  [[nodiscard]] bool wait_async_wavefront_any(
      luisa::compute::coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept;
  void publish_async_wavefront(
      const luisa::compute::coro::WavefrontCoroAsyncPublishContext &ctx) noexcept;

  void ensure_eager_direct_textures_uploaded(SceneData &scene);

  void populate_temporary_direct_textures(
      SceneData &scene,
      luisa::compute::Stream &stream,
      const std::set<scene::ImageId> &image_ids,
      std::vector<luisa::compute::Image<float>> &temp_images,
      std::vector<std::uint32_t> &rebound_slots);
};

class DirectPtexStore final {
public:
  struct Impl;
private:
  std::unique_ptr<Impl> _impl;
public:
  DirectPtexStore(
      luisa::compute::Device device,
      luisa::compute::Stream &stream,
      std::span<const VtProbedSceneImage> probed_images,
      std::span<const compiler::svm::ImageBinding> svm_image_handles,
      std::span<const ImageBindingGpu> svm_image_bindings,
      TextureMipMode mip_mode,
      std::uint32_t physical_tile_size,
      std::vector<std::string> &diagnostics,
      std::uint32_t ptex_max_anisotropy = 8u);
  ~DirectPtexStore() noexcept;

  [[nodiscard]] static std::shared_ptr<DirectPtexStore> create(
      luisa::compute::Device &device,
      luisa::compute::Stream &stream,
      std::span<const VtProbedSceneImage> probed_images,
      std::span<const compiler::svm::ImageBinding> svm_image_handles,
      std::span<const ImageBindingGpu> svm_image_bindings,
      TextureMipMode mip_mode,
      std::uint32_t physical_tile_size,
      std::vector<std::string> &diagnostics,
      std::uint32_t ptex_max_anisotropy = 8u);

  [[nodiscard]] bool has_ptex_images() const noexcept;
  [[nodiscard]] TextureMipMode mip_mode() const noexcept;
  [[nodiscard]] std::uint64_t allocated_vram_bytes() const noexcept;
  [[nodiscard]] std::uint64_t total_pages() const noexcept;
  [[nodiscard]] std::uint64_t total_const_faces() const noexcept;
  [[nodiscard]] double pack_ms() const noexcept;
  [[nodiscard]] double upload_ms() const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_ptex_const(
      std::int32_t binding_id,
      luisa::compute::Expr<luisa::uint> face_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;

  [[nodiscard]] luisa::compute::Float4 sample_ptex_dynamic(
      luisa::compute::Expr<std::int32_t> image_texture_id,
      luisa::compute::Expr<luisa::uint> face_id,
      luisa::compute::Expr<luisa::float2> uv,
      luisa::compute::Expr<luisa::float2> duv_dx,
      luisa::compute::Expr<luisa::float2> duv_dy,
      VtLodSampleInfo *lod_out = nullptr) const noexcept;
};

} // namespace psycles::render::detail

LUISA_STRUCT(psycles::render::detail::VtSampleLodResult,
             color,
             miss_page,
             continuous_lod,
             requested_mip,
             sampled_mip,
             aniso_ratio,
             tap_count,
             lod_valid) {};
