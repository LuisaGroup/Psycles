#pragma once

#include "../../../../luisa/virtual_texture_cache.h"
#include "clear_dispatch.h"

#include "../../../../luisa/virtual_texture_cache_bc.h"
#include "../../../../luisa/virtual_texture_cache_formats.h"
#include "../../../../luisa/virtual_texture_cache_gpu_bc.h"
#include "../../../../luisa/virtual_texture_cache_mipmap.h"
#include "../../../../luisa/virtual_texture_cache_prepack.h"
#include "source_blocks.h"
#include "native_pages.h"
#include "demand.h"
#include "victim_selection.h"
#include "cache_profile.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <luisa/backends/ext/batch_copy_cmd.h>
#if __has_include(<luisa/runtime/dstorage.h>)
#include <luisa/runtime/dstorage.h>
#else
#include <luisa/backends/ext/dstorage_ext.hpp>
#endif
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/runtime/bindless_array.h>
#include <luisa/runtime/event.h>

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#include <PtexHalf.h>
#endif

namespace psycles::luisa_backend::detail {

// Reserved only in heaps containing virtual 2D textures.
inline constexpr std::uint32_t vt_linear_weights_slot = 0u;

#ifdef PSYCLES_HAS_PTEX
using VtPtexTexture = Ptex::PtexTexture;
#else
struct VtPtexTexture;
#endif

struct PtexHostContext {
#ifdef PSYCLES_HAS_PTEX
  Ptex::PtexCache *cache{nullptr};
  std::mutex io_mtx;
#endif
  ~PtexHostContext() noexcept;
};

// One immutable page layout per VT instance. A full page ID is the tag,
// never a GPU slot number, source filename or hash of the page description.
struct VtPtexReuseCache {
  static constexpr std::size_t ways = 4u;
  struct Entry {
    std::uint32_t page{};
    std::uint32_t priority{}; // zero means empty
  };
  struct Set {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Entry entries[ways]{};
  };
  std::size_t set_count{}, tile_bytes{}, allocated_bytes{};
  std::unique_ptr<Set[]> sets;
  std::unique_ptr<std::uint8_t[]> data;
  std::atomic<std::uint64_t> lookups{}, hits{}, fills{}, evictions{}, busy_bypasses{};
};

struct PtexShelfSlot {
  std::uint32_t face_id{};
  std::uint32_t mip_level{};
  std::uint8_t ulog2{};
  std::uint8_t vlog2{};
  std::uint16_t inner_x{};
  std::uint16_t inner_y{};
};

struct PtexPageDesc {
  std::uint32_t source_index{};
  bool is_shelf{false};
  std::uint32_t face_id{};
  std::uint32_t mip_level{};
  std::uint8_t ulog2{};
  std::uint8_t vlog2{};
  std::uint32_t tile_x{};
  std::uint32_t tile_y{};
  std::uint32_t shelf_begin{};
  std::uint32_t shelf_count{};
};

struct PtexProbedMetadata {
  std::uint32_t face_count{};
  std::uint8_t u_border_mode{};
  std::uint8_t v_border_mode{};
  VtTileFormat format{VtTileFormat::rgba8};
  io::DecodedImageStorage storage{io::DecodedImageStorage::unorm8};
  std::uint8_t channels{4u};
  std::uint8_t bit_depth{8u};
  bool is_floating_point{false};
  bool has_alpha{false};
};

[[nodiscard]] bool vt_probe_ptex_metadata(
    std::string_view source_path,
    PtexProbedMetadata &out,
    std::string *error_out = nullptr) noexcept;

[[nodiscard]] bool vt_pack_ptex_page(
    PtexHostContext &ptex_ctx,
    std::span<const std::string> source_paths,
    const PtexPageDesc &page_desc,
    std::span<const PtexShelfSlot> shelf_slots,
    std::uint32_t physical_tile_size,
    std::uint32_t logical_tile_size,
    std::uint32_t border,
    VtTileFormat fmt,
    std::span<std::uint8_t> dst_bytes,
    VtPtexTexture *preopened_tx = nullptr,
    std::string *error_out = nullptr) noexcept;

struct VirtualTextureCache::Impl final {
  using CollectShader = VirtualTextureCache::CollectShader;
  using FilterReadyShader = VirtualTextureCache::FilterReadyShader;
  using SampleCallable = VirtualTextureCache::SampleCallable;
  using PreflightDemandCallable = VirtualTextureCache::PreflightDemandCallable;
  using SampleMipCallable = VirtualTextureCache::SampleMipCallable;
  using PreflightMipDemandCallable = VirtualTextureCache::PreflightMipDemandCallable;
  using SamplePtexCallable = VirtualTextureCache::SamplePtexCallable;
  using PreflightPtexDemandCallable = VirtualTextureCache::PreflightPtexDemandCallable;

  struct SourceImageEntry {
    contract::ImageId id{};
    std::string name;
    std::vector<std::uint8_t> encoded_data;
    contract::ImageAlphaType alpha_type{contract::ImageAlphaType::straight};
    contract::ImageColorSpace color_space{contract::ImageColorSpace::data};
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t texture_limit{0u};
    io::DecodedImageStorage storage{io::DecodedImageStorage::unorm8};
    io::ProbedImageInfo probed_info{};
    bool load_failed{false};
    bool force_direct{false};
    // Resident levels form a suffix of the original pyramid. Keep the
    // original level indices, including holes for released fine levels.
    std::uint32_t min_resident_mip{vt_max_mip_levels};
    [[nodiscard]] bool has_mip(std::uint32_t level = 0u) const noexcept {
      return level >= min_resident_mip && level < vt_max_mip_levels;
    }
    bool sparse_native{false};
    VtSourceBlocks blocks{};
    bool copy_blocks{false};
    bool block_repeat{}, block_extend{}, cubic_extend{};
    [[nodiscard]] bool can_copy_blocks(std::uint32_t ext) const noexcept {
      return (ext == 0u && block_repeat) || (ext == 2u && block_extend);
    }
    std::uint64_t last_use_seq{};
    std::uint64_t base_decoded_bytes{};
    std::uint64_t tail_mips_bytes{};
    [[nodiscard]] std::uint64_t decoded_bytes() const noexcept {
      return base_decoded_bytes + tail_mips_bytes;
    }
    std::vector<std::uint8_t> unorm8_pixels;
    std::vector<float> float_pixels;
    std::vector<VtUnorm8MipLevel> unorm8_mips;
    std::vector<VtFloat4MipLevel> float4_mips;
    VtSourceIdentityKey identity_key{};
    std::string source_path;
    bool is_ptex{false};
    std::uint32_t ptex_face_offset{};
    std::uint32_t ptex_face_count{};
    std::uint8_t ptex_u_border_mode{};
    std::uint8_t ptex_v_border_mode{};
    VtTileFormat ptex_format{VtTileFormat::rgba8};
  };

  struct VirtualPageMeta {
    std::uint32_t source_index{};
    std::uint32_t tile_x{};
    std::uint32_t tile_y{};
    std::uint32_t tiles_x{};
    std::uint32_t tiles_y{};
    std::uint32_t extension{};
    std::uint32_t mip_level{};
    std::uint32_t block_id{};
    VtTileFormat format{VtTileFormat::rgba8};
    std::uint32_t pool_index{};
    bool is_high_precision{false};
    bool is_ptex{false};
    std::uint32_t ptex_page_index{};
  };

  struct PoolConfig {
    VtTileFormat format{VtTileFormat::rgba8};
    VtChannelSwizzle swizzle{VtChannelSwizzle::rgba};
    bool is_high_precision{false};
    bool eviction_possible{false};
    bool use_batch_copy_upload{false};
    LuisaVirtualTextureDStorageMode dstorage_mode{
        LuisaVirtualTextureDStorageMode::off};
    luisa::compute::PixelStorage atlas_storage{
        luisa::compute::PixelStorage::BYTE4};
    std::uint32_t tile_bytes{0u};
    std::uint32_t tile_staging_u32s{0u};
    std::uint32_t page_begin{};
    std::uint32_t page_end{};
    std::uint32_t virtual_pages{};
    std::uint32_t capacity{};
    std::uint32_t staging_capacity{};
    std::size_t chunks_per_batch_slot{2u};
    std::uint32_t epoch_offset{};
    bool has_native_ranges{};
    bool has_source_blocks{};
    std::uint32_t decode_offset{};
    [[nodiscard]] std::uint32_t slot_bytes() const noexcept {
      return tile_bytes + (has_native_ranges ? vt_range_bytes : 0u);
    }
    std::uint32_t atlas_tiles_x{};
    std::uint32_t atlas_tiles_x_log2{};
    std::uint32_t atlas_tiles_x_mask{};
    std::uint32_t full_atlas_tiles_y{};
    std::uint32_t last_atlas_tiles_y{};
    std::uint32_t slots_per_atlas{};
    std::uint32_t slots_per_atlas_log2{};
    std::uint32_t slots_per_atlas_mask{};
    std::uint32_t bindless_base{};
    std::vector<luisa::compute::Image<float>> atlases;
    std::vector<std::uint32_t> atlas_widths;
    std::vector<std::uint32_t> atlas_heights;
    float full_inv_w{};
    float full_inv_h{};
    float last_inv_h{};
  };

  struct CollectShaderKey {
    bool soa{};
    bool single_field{};
    std::uint32_t field_index{};
    std::uint64_t layout_hash{};
    const luisa::compute::CoroFrameDesc *frame_desc{nullptr};
    luisa::uint boundary_index{};

    [[nodiscard]] bool operator==(const CollectShaderKey &other) const noexcept;
  };

  struct CollectShaderEntry {
    CollectShaderKey key;
    CollectShader shader;
    FilterReadyShader filter_shader;
  };

  struct DecodedSourcePayload {
    bool ok{false};
    std::uint32_t width{};
    std::uint32_t height{};
    std::uint32_t first_mip{};
    std::vector<std::uint8_t> unorm8_pixels;
    std::vector<float> float_pixels;
    std::vector<VtUnorm8MipLevel> unorm8_mips;
    std::vector<VtFloat4MipLevel> float4_mips;
  };

  struct PoolSlotMeta {
    std::uint64_t load_wf{};
    std::uint64_t last_hit_wf{};
    std::uint64_t load_seq{};
    std::uint32_t hotness{};
    std::uint32_t initial_demand{};
    bool loaded_by_aux{false};
  };

  struct PoolPinContext {
    std::span<const std::uint32_t> slot_inflight_owner{};
    std::span<const std::uint64_t> slot_pin_consumer_seq{};
    std::span<const std::uint64_t> slot_pin_aux_seq{};
    std::span<const std::uint8_t> slot_pin_by_aux{};
    std::span<const std::uint64_t> slot_publish_epoch{};
    std::uint64_t readback_publish_epoch{0ull};
    std::uint32_t readback_gpu_epoch{0u};
    bool has_readback_epoch{false};
    std::uint64_t retired_consumer_seq{0ull};
    std::uint64_t retired_aux_seq{0ull};
    bool is_oldest{true};
    bool force_oldest_progress{false};
  };

  enum class MissSource {
    wavefront_demand,
    aux_demand,
    bitset_only,
  };

  struct ServiceProfileContext {
    std::uint64_t collect_enter_ns{0ull};
    std::uint32_t queued_fault_frames{0u};
    luisa::compute::coro::WavefrontCoroSchedulerSnapshot snapshot{};
  };

  struct MissCandidate {
    std::uint32_t page{};
    std::uint32_t primary_demand{};
  };

  struct PoolAdmissionPlan {
    std::vector<MissCandidate> misses;
    std::vector<std::uint32_t> victim_slots;
    std::uint32_t new_slot_epoch{0u};
    std::uint64_t wf_seq{0ull};
    std::uint64_t load_seq{0ull};
    bool has_work{false};
  };

  struct ChunkStagingTarget {
    std::uint32_t pool_index{0u};
    std::size_t chunk_slot{0u};
    luisa::uint *pack_base{nullptr};
    luisa::uint4 *um_dst{nullptr};
  };

  struct DStorageTileDesc {
    const luisa::compute::DStorageFile *file{nullptr};
    std::uint64_t offset_bytes{0ull};
    std::uint32_t size_bytes{0u};
  };

  struct DStorageChunkRequest {
    const luisa::compute::DStorageFile *file{nullptr};
    std::uint64_t file_offset_bytes{0ull};
    std::uint32_t size_bytes{0u};
    std::uint32_t staging_idx{0u};
    std::uint32_t atlas_idx{0u};
    std::uint32_t dst_ox{0u};
    std::uint32_t dst_oy{0u};
  };

  struct CpuStagingRange {
    std::uint32_t begin_idx{0u};
    std::uint32_t end_idx{0u};
  };

  struct PackedChunkMeta {
    std::uint32_t pool_index{0u};
    std::size_t chunk_slot{0u};
    std::uint32_t chunk_count{0u};
    bool used_device_staging{false};
    bool dstorage_direct_atlas{false};
    std::uint32_t cpu_upload_count{0u};
    std::uint64_t dstorage_direct_bytes{0ull};
    std::vector<DStorageChunkRequest> dstorage_reqs;
    std::vector<CpuStagingRange> cpu_staging_ranges;
    std::vector<std::uint32_t> atlas_counts;
    std::vector<std::uint32_t> atlas_offsets;
    std::vector<luisa::compute::BufferToTextureCopyRegion> atlas_regions;
    luisa::vector<luisa::uint> fallback_staging;
    luisa::vector<luisa::uint4> fallback_um;
  };

  struct RankedMiss {
    std::uint32_t page{};
    std::uint32_t primary_demand{};
    std::uint32_t source_index{};
    std::uint32_t bx{};
    std::uint32_t by{};
    std::uint64_t block_avg_demand{};
  };

  struct AssignedTile {
    std::uint32_t page{};
    std::uint32_t atlas_idx{};
    std::uint32_t dst_ox{};
    std::uint32_t dst_oy{};
    std::uint32_t staging_idx{};
  };

  struct PlanningScratch {
    VtDemandIds demand_ids;
    std::vector<std::vector<MissCandidate>> pool_misses;
    std::vector<std::vector<MissCandidate>> pool_sec_misses;
    std::vector<PoolAdmissionPlan> plans;
    std::vector<std::uint32_t> src_hit_slots;
    std::vector<std::uint8_t> src_partner_hit;
    std::vector<std::uint8_t> aux_streak_protected;
    std::vector<std::uint32_t> streak_slots;
    VtVictimSelection victims;
    struct SlotUpdate {
      std::uint32_t slot;
      std::uint32_t hotness;
      std::uint64_t last_hit_wf;
    };
    std::vector<SlotUpdate> updates;
    struct alignas(64) Range {
      VtVictimSelection victims;
      std::vector<SlotUpdate> updates;
    };
    std::vector<Range> ranges;
    std::vector<std::uint64_t> src_demand_sum;
    std::vector<std::uint32_t> src_miss_cnt;
    std::vector<std::uint64_t> src_avg_demand;
    std::vector<std::uint64_t> block_sum;
    std::vector<std::uint32_t> block_cnt;
    std::vector<std::uint32_t> touched_blocks;
    std::vector<RankedMiss> ranked;
    std::vector<std::uint8_t> src_admitted_now;
    std::vector<MissCandidate> sec_partners;
    std::vector<MissCandidate> sec_other;
    std::vector<AssignedTile> assigned;
    std::vector<std::uint32_t> chunk_page_ids;
    std::vector<VtPrepackedPageCache::ResolvedTileSlot> prepack_slots;
    std::vector<std::uint32_t> prepack_hit_indices;
    std::vector<std::uint8_t> slot_disk_ok;
    std::vector<std::size_t> disk_read_indices;
    std::vector<std::uint8_t> slot_dstorage_ok;
    std::vector<DStorageTileDesc> dstorage_slots;
    std::vector<std::uint32_t> atlas_write_cursor;
  };

  enum class AsyncSlotLifecycle : std::uint8_t {
    Free = 0u,
    GpuReadbackInFlight = 1u,
    QueuedForWorker = 2u,
    DeferredNoVictim = 3u,
    WorkerActive = 4u,
    Ready = 5u,
    PublishedAwaitingAdvance = 6u,
  };

  [[nodiscard]] static constexpr bool
  is_unpublished_lifecycle(AsyncSlotLifecycle st) noexcept {
    return st == AsyncSlotLifecycle::GpuReadbackInFlight ||
           st == AsyncSlotLifecycle::QueuedForWorker ||
           st == AsyncSlotLifecycle::DeferredNoVictim ||
           st == AsyncSlotLifecycle::WorkerActive ||
           st == AsyncSlotLifecycle::Ready;
  }

  struct PreparedAsyncBatch {
    bool has_work{false};
    bool is_aux{false};
    bool any_miss_bit{false};
    bool any_epoch_advanced{false};
    bool any_epoch_wrapped{false};
    bool has_cold_decode{false};
    std::uint32_t slot_index{0u};
    std::uint64_t generation{0ull};
    std::uint64_t submit_seq{0ull};
    std::vector<std::uint64_t> dep_slot_gens;
    std::size_t meta_slot{0u};
    std::size_t pt_upd_count{0u};
    std::size_t ep_upd_count{0u};
    std::uint32_t b4_loaded{0u};
    std::uint32_t f4_loaded{0u};
    std::uint32_t tiles_loaded{0u};
    std::uint32_t tiles_evicted{0u};
    std::uint64_t fault_frames{0ull};
    std::uint32_t b4_peak_resident{0u};
    std::uint32_t f4_peak_resident{0u};
    std::vector<std::uint32_t> pool_loaded;
    std::vector<std::uint32_t> pool_resident;
    std::vector<PackedChunkMeta> chunks;
    std::vector<std::pair<std::uint32_t, std::uint32_t>> pinned_pool_slots;
    std::vector<std::uint32_t> pinned_evict_pages;
    std::vector<std::uint32_t> pinned_load_pages;
    luisa::vector<luisa::uint> current_epoch_upload;
    luisa::vector<luisa::uint> slot_epoch_full_upload;
    luisa::vector<luisa::uint2> fallback_pt_updates;
    luisa::vector<luisa::uint2> fallback_ep_updates;
    std::uint64_t callback_ns{0ull};
    double rb_flush_ms{0.0};
    double adm_ms{0.0};
    double decode_ms{0.0};
    double pack_ms{0.0};
    double slot_wait_ms{0.0};
    double copy_submit_ms{0.0};
    double worker_busy_ms{0.0};
    std::uint64_t h2d_fence{0ull};
    std::uint64_t h2d_bytes{0ull};
    std::uint64_t dstorage_fence{0ull};
    std::vector<VtProfileWorkerEvent> worker_events;
  };

  struct AsyncSlotContext {
    AsyncSlotLifecycle state{AsyncSlotLifecycle::Free};
    luisa::compute::coro::WavefrontCoroAsyncBatchTicket ticket{};
    std::uint64_t submit_seq{0ull};
    std::uint64_t last_publish_fence{0ull};
    std::uint64_t deferred_at_retry_epoch{0ull};
    luisa::compute::Buffer<luisa::uint> demand_hist;
    luisa::compute::Buffer<luisa::uint> miss_bitset;
    luisa::compute::Buffer<luisa::uint> slot_epoch;
    luisa::uint *pinned_demand_hist_ptr{nullptr};
    luisa::uint *pinned_miss_bitset_ptr{nullptr};
    luisa::uint *pinned_slot_epoch_ptr{nullptr};
    luisa::vector<luisa::uint> fallback_demand_hist;
    luisa::vector<luisa::uint> fallback_miss_bitset;
    luisa::vector<luisa::uint> fallback_slot_epoch;
    std::uint64_t callback_ns{0ull};
    std::uint64_t stream_handle{0ull};
    std::uint64_t enter_ns{0ull};
    std::uint64_t submit_end_ns{0ull};
    std::uint64_t submit_seq_before_s1{0ull};
    std::uint64_t submit_seq_after_s1{0ull};
    std::uint32_t queued_fault_frames{0u};
    std::uint32_t demand_id_count{0u};
    std::uint32_t in_flight_at_submit{0u};
    double collect_record_ms{0.0};
    double wait_ms{0.0};
    luisa::compute::coro::WavefrontCoroSchedulerSnapshot snapshot{};
    luisa::vector<luisa::uint> readback_gpu_epoch;
    std::uint64_t readback_publish_epoch{0ull};
    PreparedAsyncBatch ready_batch{};
  };

  luisa::compute::Device _device;
  LuisaVirtualTextureCacheOptions _options{};
  RenderTuningConfig _tuning{};
  std::uint32_t _physical_tile_size{64u};
  std::uint32_t _tile_border{vt_border_size};
  std::uint32_t _logical_tile_size{60u};
  std::uint32_t _warp_size{32u};

  std::vector<SourceImageEntry> _sources;
  std::vector<std::vector<std::uint32_t>> _source_partners;
  std::unordered_map<std::uint64_t, std::uint32_t> _id_to_source;
  std::vector<VtImageDescGpu> _descs;
  std::vector<VirtualPageMeta> _pages;
  std::vector<VtPrepackedPageKey> _page_prepack_keys;
  std::unique_ptr<VtPrepackedPageCache> _prepack_cache;
  std::unique_ptr<VtPrepackedDiskStore> _prepack_disk;
  std::unique_ptr<VtGpuBcCompressor> _gpu_bc;

  struct PoolRuntime {
    static constexpr std::uint32_t kInvalidAsyncSlot =
        std::numeric_limits<std::uint32_t>::max();
    PoolConfig config{};
    std::vector<luisa::compute::Buffer<luisa::uint>> staging;
    std::vector<luisa::compute::Buffer<luisa::uint>> device_staging;
    std::vector<luisa::compute::Buffer<luisa::uint4>> upload_meta;
    std::vector<luisa::uint *> pinned_staging_ptr;
    std::vector<luisa::uint4 *> pinned_upload_meta_ptr;
    std::vector<std::uint64_t> slot_fence;
    std::vector<std::uint64_t> slot_stream;
    std::vector<std::uint64_t> slot_async_fence;
    std::size_t ring_cursor{0u};
    luisa::vector<luisa::uint> host_slots;
    luisa::vector<luisa::uint> host_staging;
    std::vector<PoolSlotMeta> host_slot_meta;
    std::vector<std::uint32_t> slot_inflight_owner;
    std::vector<std::uint64_t> slot_pin_consumer_seq;
    std::vector<std::uint64_t> slot_pin_aux_seq;
    std::vector<std::uint8_t> slot_pin_by_aux;
    std::vector<std::uint64_t> slot_publish_epoch;
    std::uint32_t last_readback_gpu_epoch{0u};
    std::uint32_t used_slots{0u};
    // Count on the host at slot assignment. Include preflight just like the
    // per-mip lifetime counters, without a device atomic or extra readback.
    std::uint64_t pages_loaded{};
    std::uint64_t unique_pages_loaded{};
    std::uint64_t pages_evicted{};
    std::uint64_t wavefront_seq{0ull};
    std::uint64_t load_seq{0ull};
    std::uint64_t aux_streak_start_seq{
        std::numeric_limits<std::uint64_t>::max()};
  };
  std::vector<PoolRuntime> _pools;
  std::vector<std::uint32_t> _page_evict_owner_mask;
  std::vector<std::uint32_t> _page_load_inflight_slot;
  luisa::vector<luisa::uint> _published_gpu_epoch;

  luisa::compute::Image<float> _linear_weights;
  luisa::compute::BindlessArray _atlas_heap;
  luisa::compute::Buffer<VtPoolConfigGpu> _pool_configs;
  luisa::compute::Buffer<VtImageDescGpu> _image_descs_buffer;
  luisa::compute::Buffer<VtMipLevelGpu> _mip_levels_buffer;
  std::vector<VtMipLevelGpu> _mip_levels;
  std::vector<std::uint8_t> _page_ever_loaded;
  luisa::compute::Buffer<luisa::uint> _page_table;
  luisa::compute::Buffer<luisa::uint> _miss_bitset;
  luisa::compute::Buffer<luisa::uint> _slot_epoch;
  luisa::compute::Buffer<luisa::uint> _current_epoch;
  luisa::compute::Buffer<luisa::uint> _demand_hist;
  luisa::compute::Buffer<luisa::uint> _aux_demand_hist;

  static constexpr std::size_t kSyncUploadRingSize = 2u;
  static constexpr std::size_t kMetaRingSize = 2u;

  std::uint32_t _async_batch_slots{1u};
  std::size_t _meta_ring_size{kMetaRingSize};

  luisa::compute::Event _upload_event;
  luisa::compute::PinnedMemoryExt *_pinned_ext{nullptr};
  bool _use_pinned_upload{false};
  bool _use_pinned_readback{false};
  LuisaVirtualTextureCopyQueueMode _copy_queue_mode{
      LuisaVirtualTextureCopyQueueMode::off};
  bool _filtered_advance_enabled{true};
  LuisaVirtualTextureCompressionMode _compression_mode{
      LuisaVirtualTextureCompressionMode::off};
  bool _use_copy_stream{false};
  bool _use_host_cached_staging{false};
  bool _use_batch_texture_copy{false};
  bool _supports_stream_signal_event{false};
  luisa::compute::Stream _copy_stream;
  luisa::compute::Event _copy_h2d_event;
  luisa::compute::Event _copy_acquire_event;
  luisa::compute::Event _copy_done_event;
  mutable std::mutex _copy_stream_mtx;

#if __has_include(<luisa/runtime/dstorage.h>)
  luisa::compute::DStorageStream _dstorage_stream;
  using VtDStorageCommandList = luisa::compute::DStorageCommandList;
#else
  luisa::compute::DStorageExt *_dstorage_ext{nullptr};
  luisa::compute::Stream _dstorage_stream;
  using VtDStorageCommandList = luisa::compute::CommandList;
#endif
  luisa::compute::DStorageCapabilities _dstorage_caps{};
  LuisaVirtualTextureDStorageMode _dstorage_mode{
      LuisaVirtualTextureDStorageMode::off};
  luisa::compute::Event _dstorage_event;
  mutable std::mutex _dstorage_mtx;
  std::unordered_map<std::string, luisa::compute::DStorageFile> _dstorage_files;

  std::vector<luisa::compute::Buffer<luisa::uint2>> _page_table_updates;
  std::vector<luisa::compute::Buffer<luisa::uint2>> _slot_epoch_updates;

  std::vector<luisa::uint2 *> _pinned_page_table_updates_ptr;
  std::vector<luisa::uint2 *> _pinned_slot_epoch_updates_ptr;

  std::vector<std::uint64_t> _meta_slot_fence;
  std::vector<std::uint64_t> _meta_slot_stream;
  std::size_t _meta_ring_cursor{0u};

  std::atomic<std::uint64_t> _async_publish_seq{0ull};
  std::atomic<std::uint64_t> _async_publish_completed{0ull};
  std::vector<std::uint64_t> _meta_slot_async_fence;

  luisa::compute::Buffer<luisa::uint> _readback_demand_hist;
  luisa::compute::Buffer<luisa::uint> _readback_aux_demand_hist;
  luisa::compute::Buffer<luisa::uint> _readback_miss_bitset;
  luisa::compute::Buffer<luisa::uint> _readback_slot_epoch;
  luisa::uint *_pinned_demand_hist_ptr{nullptr};
  luisa::uint *_pinned_aux_demand_hist_ptr{nullptr};
  luisa::uint *_pinned_miss_bitset_ptr{nullptr};
  luisa::uint *_pinned_slot_epoch_ptr{nullptr};

  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>, luisa::uint>
      _clear_u32_shader;
  auto clear_u32(luisa::compute::Buffer<luisa::uint> &buffer, luisa::uint count) noexcept {
    return vt_clear::dispatch(_clear_u32_shader, buffer, count);
  }
  luisa::compute::Shader3D<luisa::compute::Image<float>,
                           luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint4>,
                           luisa::uint, luisa::uint>
      _upload_byte4_shader;
  luisa::compute::Shader3D<luisa::compute::Image<float>,
                           luisa::compute::ByteBuffer,
                           luisa::compute::Buffer<luisa::uint4>,
                           luisa::uint, luisa::uint>
      _upload_float4_shader;
  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint2>,
                           luisa::uint>
      _apply_page_table_updates_shader;
  luisa::compute::Shader1D<luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint>, luisa::uint,
                           luisa::uint>
      _collect_aux_pairs_shader;

  std::optional<SampleCallable> _sample_linear_repeat;
  std::optional<SampleCallable> _sample_linear_any_ext;
  std::optional<SampleCallable> _sample_general;
  std::optional<PreflightDemandCallable> _preflight_demand_callable;
  std::optional<SampleMipCallable> _sample_mip_linear_repeat;
  std::optional<SampleMipCallable> _sample_mip_general;
  std::optional<PreflightMipDemandCallable> _preflight_mip_demand_callable;

  PtexHostContext _ptex_ctx;
  std::unique_ptr<VtPtexReuseCache> _ptex_reuse;
  std::vector<std::string> _ptex_source_paths;
  std::vector<VtPtexFaceGpu> _ptex_faces;
  std::vector<VtPtexMipGpu> _ptex_mips;
  std::vector<luisa::float4> _ptex_const_faces;
  std::vector<PtexPageDesc> _ptex_pages;
  std::vector<PtexShelfSlot> _ptex_shelf_slots;
  luisa::compute::Buffer<VtPtexFaceGpu> _ptex_faces_buffer;
  luisa::compute::Buffer<VtPtexMipGpu> _ptex_mips_buffer;
  luisa::compute::Buffer<luisa::float4> _ptex_const_faces_buffer;
  std::optional<SamplePtexCallable> _sample_ptex_mip0;
  std::optional<SamplePtexCallable> _sample_ptex_iso;
  std::optional<SamplePtexCallable> _sample_ptex_aniso;
  std::optional<PreflightPtexDemandCallable> _preflight_ptex_mip0;
  std::optional<PreflightPtexDemandCallable> _preflight_ptex_iso;
  std::optional<PreflightPtexDemandCallable> _preflight_ptex_aniso;
  bool _has_ptex_images{false};
  std::atomic<bool> _fatal_error{false};
  mutable std::mutex _fatal_error_mtx;
  std::string _fatal_error_message;

  std::deque<CollectShaderEntry> _collect_shader_cache;

  // Persistent host state shared across all fault handlers and aux servicing.
  luisa::vector<luisa::uint> _host_page_table;
  luisa::vector<luisa::uint> _host_demand_hist;
  luisa::vector<luisa::uint> _host_aux_demand_hist;
  luisa::vector<luisa::uint> _host_miss_bitset;
  luisa::vector<luisa::uint> _host_slot_epoch;
  luisa::vector<luisa::uint> _host_current_epoch;
  luisa::vector<luisa::uint4> _host_upload_meta;
  luisa::vector<luisa::uint2> _host_page_table_updates;
  luisa::vector<luisa::uint2> _host_slot_epoch_updates;
  std::uint64_t _host_decoded_bytes{0u};
  std::unique_ptr<VtNativePages> _native_pages;
  std::vector<VtTileFormat> prepare_native_formats();
  void warm_native_pages();
  std::uint64_t _decode_use_seq{0u};
  bool _eager_fallback_uploaded{false};
  VirtualTextureCacheStats _stats{};
  std::uint32_t _demand_id_limit{};
  // Updated on submission only. Bytes exclude secondary bits and slot epochs.
  std::uint64_t _wf_collects{}, _wf_id_collects{}, _wf_collect_frames{};
  std::uint64_t _wf_dense_bytes{}, _wf_demand_bytes{};
  VtAuxPairs _aux_pairs;
  std::uint32_t _aux_pair_words{};
  std::uint64_t _aux_collects{}, _aux_pair_collects{}, _aux_pair_pages{}, _aux_pair_overflows{};
  std::uint64_t _aux_dense_bytes{}, _aux_demand_bytes{};
  // Synchronous service only. The asynchronous worker has its own timeline.
  std::uint64_t _sync_admissions{}, _sync_hint_scans{};
  double _sync_hint_ms{}, _sync_rank_ms{}, _sync_aux_hint_ms{}, _sync_aux_rank_ms{};
  std::unique_ptr<VtProfileRecorder> _profiler;
  bool _timeline_active{false};
  mutable bool _timeline_labels_registered{false};

  std::mutex _bg_mutex;
  std::condition_variable _bg_cv;
  std::vector<std::thread> _bg_workers;
  std::deque<std::uint32_t> _bg_pending_queue;
  std::vector<std::uint8_t> _bg_source_queued;
  std::vector<std::optional<DecodedSourcePayload>> _bg_ready_payloads;
  bool _bg_stop{false};

  std::vector<AsyncSlotContext> _async_slots;
  std::mutex _vt_worker_mtx;
  std::condition_variable _vt_worker_cv;
  std::condition_variable _vt_ready_cv;
  std::thread _vt_worker_thread;
  std::deque<std::size_t> _vt_worker_queue;
  bool _vt_worker_stop{false};
  std::atomic<std::uint32_t> _entry_drain_pressure{0u};
  std::atomic<std::uint32_t> _async_backpressure_cooldown{0u};
  std::uint64_t _latest_consumer_seq{0ull};
  std::uint64_t _retired_consumer_seq{0ull};
  std::uint64_t _latest_aux_seq{0ull};
  std::uint64_t _retired_aux_seq{0ull};
  std::uint64_t _last_snapshot_consumer_seq{0ull};
  std::uint64_t _last_snapshot_aux_seq{0ull};
  bool _has_snapshot_seq{false};
  std::uint64_t _publish_epoch{0ull};
  std::uint64_t _defer_retry_epoch{0ull};
  std::uint64_t _async_submit_seq{0ull};
  std::atomic<std::uint64_t> _host_decode_fallback_generation{0ull};
  bool _force_oldest_progress{false};
  std::atomic<double> _last_async_wait_ms{0.0};
  std::uint32_t _total_tile_blocks{0u};
  PlanningScratch _sync_planning_scratch;

  void bg_decode_worker_loop() noexcept;
  void ensure_bg_decode_workers_started() noexcept;
  void stop_bg_decode_workers() noexcept;
  [[nodiscard]] bool can_page_native(const SourceImageEntry &s) const noexcept {
    return s.probed_info.native_mip_count > 1u && !s.is_ptex && !s.force_direct &&
           !s.has_mip() && !s.load_failed && s.encoded_data.empty() && !s.source_path.empty() &&
           s.width == s.probed_info.width && s.height == s.probed_info.height &&
           _options.prepack_mode == LuisaVirtualTexturePrepackMode::off &&
           (_compression_mode == LuisaVirtualTextureCompressionMode::off ||
            _compression_mode == LuisaVirtualTextureCompressionMode::bc7) &&
           luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode);
  }
  [[nodiscard]] static bool native_page_source(const SourceImageEntry &s) noexcept {
    return s.sparse_native;
  }
  [[nodiscard]] bool regular_pack_enabled() const noexcept {
    return _native_pages && _options.pack_regular_images &&
           (_native_pages->writing() || _native_pages->indexed());
  }
  void enqueue_bg_decode(std::uint32_t source_index, std::uint32_t mip = 0u,
                         bool checked_pack_miss = false) noexcept;

  void ensure_async_worker_started() noexcept;
  void stop_async_worker() noexcept;
  void vt_async_worker_loop() noexcept;
  void wait_async_fence(std::uint64_t fence) const noexcept;
  [[nodiscard]] bool batch_has_unsatisfied_dep(
      const PreparedAsyncBatch &batch) const noexcept;
  bool update_scheduler_progress_locked(
      const luisa::compute::coro::WavefrontCoroSchedulerSnapshot &snapshot,
      bool waiting_for_progress) noexcept;
  void drain_async_if_in_flight(luisa::compute::Stream &stream) noexcept;
  void publish_prepared_batch(
      std::size_t slot_idx,
      luisa::compute::Stream &stream,
      luisa::compute::CommandList &cmd,
      bool mark_awaiting_advance) noexcept;
  void emit_chunk_atlas_upload(
      luisa::compute::CommandList &target_cmd,
      const PackedChunkMeta &chunk,
      std::uint64_t *atlas_bytes_out = nullptr) noexcept;
  void append_staged_chunk_h2d(
      luisa::compute::CommandList &target_cmd,
      std::uint32_t pool_index,
      std::size_t chunk_slot,
      std::size_t chunk_count,
      std::uint64_t *h2d_bytes_out = nullptr) noexcept;
  [[nodiscard]] std::uint64_t submit_staged_batch_h2d(
      luisa::compute::CommandList &h2d_cmd) noexcept;
  [[nodiscard]] std::uint64_t submit_staged_chunk_h2d(
      std::uint32_t pool_index,
      std::size_t chunk_slot,
      std::size_t chunk_count,
      bool signal_event,
      std::uint64_t *h2d_bytes_out = nullptr) noexcept;
  [[nodiscard]] std::uint64_t signal_copy_h2d_event() noexcept;
  void submit_direct_copy_chunks(
      luisa::compute::Stream &stream,
      std::span<const PackedChunkMeta> chunks,
      std::uint64_t *atlas_bytes_out = nullptr) noexcept;
  [[nodiscard]] const luisa::compute::DStorageFile *acquire_dstorage_file(
      const std::filesystem::path &file_path) noexcept;
  [[nodiscard]] std::uint64_t submit_dstorage_chunks(
      std::span<const PackedChunkMeta> chunks) noexcept;
  void emit_mixed_dstorage_cpu_staging_copy(
      luisa::compute::CommandList &target_cmd,
      const PackedChunkMeta &chunk,
      const luisa::uint *opt_host_src = nullptr) noexcept;

  void scan_miss_candidates(
      MissSource source,
      bool any_miss_bit,
      std::uint32_t bitset_words,
      const luisa::uint *demand_hist_read,
      const luisa::uint *aux_demand_hist_read,
      const luisa::uint *miss_bitset_read,
      std::vector<std::vector<MissCandidate>> &pool_misses,
      std::vector<std::vector<MissCandidate>> &pool_sec_misses,
      bool track_inflight_deps = false,
      std::uint32_t *dep_slot_mask_out = nullptr,
      std::span<const std::uint32_t> ordered_ids = {},
      const VtAuxPairs *aux_pairs = nullptr) const noexcept;

  void compute_active_source_hints(
      bool is_aux,
      const luisa::uint *slot_epoch_read,
      std::vector<std::uint32_t> &src_hit_slots,
      std::vector<std::uint8_t> &src_partner_hit,
      std::span<const PoolPinContext> pool_pin_ctxs = {}) const noexcept;

  void plan_pool_misses_host(
      std::uint32_t pool_idx,
      PoolRuntime &pool,
      std::vector<MissCandidate> &misses,
      std::vector<MissCandidate> &sec_misses,
      bool is_aux,
      MissSource source,
      std::uint32_t max_batch_tiles,
      const luisa::uint *slot_epoch_read,
      std::uint32_t total_slots,
      const std::vector<std::uint32_t> &src_hit_slots,
      std::vector<std::uint8_t> &src_partner_hit,
      bool &slot_epoch_host_seeded,
      bool &any_epoch_advanced,
      bool &any_epoch_wrapped,
      PoolAdmissionPlan &out_plan,
      PlanningScratch &scratch,
      const PoolPinContext *pin_ctx = nullptr,
      bool *deferred_no_victim_out = nullptr,
      bool *pool_backpressured_out = nullptr);

  [[nodiscard]] PackedChunkMeta prepare_chunk_staging(
      std::uint32_t pool_idx,
      PoolRuntime &pool,
      const PoolAdmissionPlan &plan,
      std::size_t chunk_begin,
      std::size_t chunk_end,
      std::size_t staging_cap,
      const ChunkStagingTarget &target,
      luisa::uint2 *pt_upd_dst,
      luisa::vector<luisa::uint2> &pt_upd_vec,
      std::size_t &pt_upd_count,
      luisa::uint2 *ep_upd_dst,
      luisa::vector<luisa::uint2> &ep_upd_vec,
      std::size_t &ep_upd_count,
      bool is_aux,
      bool &gpu_state_dirty,
      std::uint32_t &prof_b4_loaded,
      std::uint32_t &prof_f4_loaded,
      std::uint32_t &prof_pool_loaded,
      PlanningScratch &scratch);

  [[nodiscard]] std::size_t
  acquire_chunk_slot(std::uint32_t pool_idx,
                     std::uint64_t current_stream_handle) noexcept;
  [[nodiscard]] std::size_t
  acquire_meta_slot(std::uint64_t current_stream_handle) noexcept;
  void wait_all_upload_fences() noexcept;

  void service_misses_impl(
      luisa::compute::Stream &stream,
      MissSource source,
      luisa::compute::CommandList *wavefront_cmd = nullptr,
      const ServiceProfileContext *prof_ctx = nullptr,
      std::uint32_t demand_id_count = 0u) noexcept;
  void register_timeline_labels_if_active() const noexcept;
  [[nodiscard]] std::uint64_t query_timeline_submit_seq() const noexcept;
  struct SourceMipView {
    const std::uint8_t *unorm8_pixels{nullptr};
    const float *float_pixels{nullptr};
    std::uint32_t width{};
    std::uint32_t height{};
  };

  [[nodiscard]] static SourceMipView source_mip_view(
      const SourceImageEntry &src,
      std::uint32_t mip_level) noexcept {
    if (!src.has_mip(mip_level) || src.load_failed) {
      return {};
    }
    if (mip_level == 0u) {
      return {
          .unorm8_pixels =
              src.unorm8_pixels.empty() ? nullptr : src.unorm8_pixels.data(),
          .float_pixels =
              src.float_pixels.empty() ? nullptr : src.float_pixels.data(),
          .width = src.width,
          .height = src.height};
    }
    const std::size_t idx = static_cast<std::size_t>(mip_level) - 1u;
    if (!src.unorm8_mips.empty() && idx < src.unorm8_mips.size()) {
      const auto &m = src.unorm8_mips[idx];
      return {.unorm8_pixels = m.rgba.data(),
              .float_pixels = nullptr,
              .width = m.width,
              .height = m.height};
    }
    if (!src.float4_mips.empty() && idx < src.float4_mips.size()) {
      const auto &m = src.float4_mips[idx];
      return {.unorm8_pixels = nullptr,
              .float_pixels = m.rgba.data(),
              .width = m.width,
              .height = m.height};
    }
    return {};
  }

  void record_tile_loaded_stats(std::uint32_t page_id, PoolRuntime &pool) noexcept {
    if (page_id >= _pages.size()) {
      return;
    }
    ++_stats.tiles_loaded;
    ++pool.pages_loaded;
    _stats.bytes_loaded_total += pool.config.tile_bytes;
    const std::uint32_t mip = _pages[page_id].mip_level;
    if (mip < _stats.tiles_loaded_per_mip.size()) {
      ++_stats.tiles_loaded_per_mip[mip];
    }
    if (page_id < _page_ever_loaded.size()) {
      if (_page_ever_loaded[page_id] == 0u) {
        _page_ever_loaded[page_id] = 1u;
        ++_stats.unique_pages_loaded;
        ++pool.unique_pages_loaded;
        if (mip < _stats.unique_pages_per_mip.size()) {
          ++_stats.unique_pages_per_mip[mip];
        }
      } else {
        ++_stats.tiles_reloaded;
      }
    }
  }

  void record_fatal_error(std::string_view message) noexcept;
  [[nodiscard]] bool has_fatal_error() const noexcept {
    return _fatal_error.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::string fatal_error_message() const {
    std::lock_guard lock{_fatal_error_mtx};
    return _fatal_error_message;
  }
  std::uint32_t evict_pages_below_mip_for_test(
      luisa::compute::Stream &stream,
      std::uint32_t min_keep_mip);
  void invalidate_host_cache_for_test(luisa::compute::Stream &stream);

  void decode_source_on_demand(std::uint32_t source_index,
                               std::uint32_t mip = 0u) noexcept;
  void trim_host_decoded_cache(std::uint32_t protect_source_index) noexcept;
  void trim_host_decoded_cache(
      std::span<const std::uint32_t> protected_sources,
      std::uint64_t incoming_bytes = 0u) noexcept;
  void apply_decoded_source_payload(
      SourceImageEntry &src,
      DecodedSourcePayload &&payload) noexcept;
  void decode_sources_batch(
      std::span<const std::uint32_t> source_indices,
      std::span<const std::uint32_t> first_mips = {}) noexcept;
  void warm_prepack_on_init() noexcept;
  void sync_prepack_stats() noexcept;

  [[nodiscard]] static SampleCallable record_linear_repeat_sampler(
      std::uint32_t physical_tile_size,
      std::uint32_t tile_border,
      std::uint32_t logical_tile_size,
      bool has_ranges,
      luisa::string_view name,
      std::uint32_t warp_size) noexcept;
  [[nodiscard]] static SampleCallable record_linear_any_ext_sampler(
      std::uint32_t physical_tile_size,
      std::uint32_t tile_border,
      std::uint32_t logical_tile_size,
      bool has_ranges,
      luisa::string_view name,
      std::uint32_t warp_size) noexcept;
  [[nodiscard]] static SampleCallable record_general_sampler(
      std::uint32_t physical_tile_size,
      std::uint32_t tile_border,
      std::uint32_t logical_tile_size,
      luisa::string_view name,
      bool has_ranges,
      std::uint32_t warp_size) noexcept;
  [[nodiscard]] static PreflightDemandCallable
  record_preflight_demand_callable(
      std::uint32_t logical_tile_size,
      luisa::string_view name,
      std::uint32_t warp_size) noexcept;
  [[nodiscard]] static SampleMipCallable record_mip_sampler(
      std::uint32_t physical_tile_size,
      std::uint32_t tile_border,
      std::uint32_t logical_tile_size,
      bool linear_repeat_only,
      luisa::string_view name,
      bool has_ranges,
      std::uint32_t warp_size) noexcept;
  [[nodiscard]] static PreflightMipDemandCallable
  record_preflight_mip_demand_callable(
      std::uint32_t logical_tile_size,
      luisa::string_view name,
      std::uint32_t warp_size) noexcept;
  [[nodiscard]] static SamplePtexCallable record_ptex_sampler(
      std::uint32_t physical_tile_size,
      std::uint32_t tile_border,
      std::uint32_t logical_tile_size,
      bool isotropic_mips,
      std::uint32_t max_anisotropy,
      bool virtual_mode,
      luisa::string_view name,
      std::uint32_t warp_size) noexcept;
  [[nodiscard]] static PreflightPtexDemandCallable
  record_preflight_ptex_demand_callable(
      std::uint32_t logical_tile_size,
      bool isotropic_mips,
      std::uint32_t max_anisotropy,
      luisa::string_view name,
      std::uint32_t warp_size) noexcept;


  Impl(
      luisa::compute::Device device,
      luisa::compute::Stream &stream,
      const LuisaVirtualTextureCacheOptions &options,
      std::span<const VtProbedSceneImage> probed_images,
      std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
      std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
      const compiler::cycles_svm::CompiledShaderTable *compilation = nullptr,
      const RenderTuningConfig &tuning = {},
      std::vector<std::string> *diagnostics = nullptr,
      bool defer_automatic_storage = false);
  ~Impl() noexcept;

  struct PreparedStorage;
  std::unique_ptr<PreparedStorage> _pending_storage;
  void commit_storage(luisa::compute::Stream &stream, StageLifetimeLedger &ledger,
                      FrameResidency *frame);

  [[nodiscard]] bool has_virtual_images() const noexcept {
    return !_pages.empty() || _has_ptex_images;
  }
  [[nodiscard]] bool has_ptex_images() const noexcept {
    return _has_ptex_images;
  }
  [[nodiscard]] LuisaTextureMipMode mip_mode() const noexcept {
    return _options.mip_mode;
  }
  [[nodiscard]] bool async_worker_enabled() const noexcept {
    return _options.enable_async_worker;
  }
  [[nodiscard]] std::uint32_t async_batch_slots() const noexcept {
    return _async_batch_slots;
  }
  [[nodiscard]] std::uint32_t
  current_async_in_flight_limit() const noexcept {
    return _async_backpressure_cooldown.load(std::memory_order_relaxed) > 0u
               ? 1u
               : _async_batch_slots;
  }
  [[nodiscard]] LuisaVirtualTextureCopyQueueMode
  active_copy_queue_mode() const noexcept {
    return _copy_queue_mode;
  }
  [[nodiscard]] LuisaVirtualTextureCompressionMode
  active_compression_mode() const noexcept {
    return _compression_mode;
  }
  [[nodiscard]] bool prefer_deferred_entry_drain() const noexcept {
    return _entry_drain_pressure.load(std::memory_order_relaxed) >= 4u;
  }
  [[nodiscard]] bool filtered_advance_enabled() const noexcept {
    return _filtered_advance_enabled;
  }
  [[nodiscard]] bool eager_fallback_active() const noexcept {
    return _eager_fallback_uploaded;
  }
  [[nodiscard]] bool is_virtual_binding(std::int32_t binding_id) const noexcept;
  [[nodiscard]] std::size_t binding_count() const noexcept {
    return _descs.size();
  }
  [[nodiscard]] std::uint32_t physical_tile_size() const noexcept {
    return _physical_tile_size;
  }
  [[nodiscard]] std::uint32_t logical_tile_size() const noexcept {
    return _logical_tile_size;
  }
  [[nodiscard]] const VirtualTextureCacheStats &stats() const noexcept {
    return _stats;
  }
  [[nodiscard]] std::string stats_json() const;
  void dump_profile_if_enabled() const noexcept;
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
  void record_aux_miss(luisa::compute::Expr<luisa::uint> page_id) const noexcept;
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
  void service_preflight_misses(
      luisa::compute::Stream &stream,
      bool readback_already_synced = false) noexcept;
  void prepare_timeline_labels_host() const noexcept {
    register_timeline_labels_if_active();
  }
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
  [[nodiscard]] bool has_profiler() const noexcept {
    return _profiler != nullptr;
  }
  void service_aux_misses(luisa::compute::Stream &stream) noexcept;
  void service_bitset_misses(luisa::compute::Stream &stream) noexcept;
  [[nodiscard]] std::uint32_t encode_wavefront_demand(
      luisa::compute::CommandList &cmd,
      const luisa::compute::coro::WavefrontCoroExtensionDispatchContext &ctx,
      const CollectShader &collect_shader) noexcept;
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
  void ensure_eager_direct_textures_uploaded(LuisaSceneData &scene);
  void populate_temporary_direct_textures(
      LuisaSceneData &scene,
      luisa::compute::Stream &stream,
      const std::set<contract::ImageId> &image_ids,
      std::vector<luisa::compute::Image<float>> &temp_images,
      std::vector<std::uint32_t> &rebound_slots);
};

void vt_init_pool_geometry(
    luisa::compute::Device &device,
    VirtualTextureCache::Impl::PoolConfig &pool,
    std::uint32_t tile_size,
    std::uint32_t capacity,
    std::uint32_t total_pages,
    std::uint32_t &next_bindless_slot);

[[nodiscard]] VtPoolConfigGpu vt_make_pool_config_gpu(
    const VirtualTextureCache::Impl::PoolConfig &pool) noexcept;

struct DirectPtexStore::Impl final {
  luisa::compute::Device _device;
  LuisaTextureMipMode _mip_mode{LuisaTextureMipMode::mip0};
  std::uint32_t _ptex_max_anisotropy{8u};
  std::uint32_t _physical_tile_size{64u};
  std::uint32_t _tile_border{vt_border_size};
  std::uint32_t _logical_tile_size{60u};
  bool _has_ptex_images{false};
  std::uint64_t _allocated_vram_bytes{0ull};
  std::uint64_t _total_pages{0ull};
  std::uint64_t _total_const_faces{0ull};
  double _pack_ms{0.0};
  double _upload_ms{0.0};

  PtexHostContext _ptex_ctx;
  std::vector<std::string> _ptex_source_paths;
  std::vector<VtImageDescGpu> _descs;
  std::vector<VtPtexFaceGpu> _ptex_faces;
  std::vector<VtPtexMipGpu> _ptex_mips;
  std::vector<luisa::float4> _ptex_const_faces;
  std::vector<VirtualTextureCache::Impl::PoolConfig> _pools;

  luisa::compute::BindlessArray _atlas_heap;
  luisa::compute::Buffer<VtPoolConfigGpu> _pool_configs;
  luisa::compute::Buffer<VtImageDescGpu> _image_descs_buffer;
  luisa::compute::Buffer<VtPtexFaceGpu> _ptex_faces_buffer;
  luisa::compute::Buffer<VtPtexMipGpu> _ptex_mips_buffer;
  luisa::compute::Buffer<luisa::float4> _ptex_const_faces_buffer;
  luisa::compute::Buffer<luisa::uint> _page_table;
  luisa::compute::Buffer<luisa::uint> _dummy_u32;

  std::optional<VirtualTextureCache::SamplePtexCallable> _sample_ptex_mip0;
  std::optional<VirtualTextureCache::SamplePtexCallable> _sample_ptex_iso;
  std::optional<VirtualTextureCache::SamplePtexCallable> _sample_ptex_aniso;

  Impl(
      luisa::compute::Device device,
      luisa::compute::Stream &stream,
      std::span<const VtProbedSceneImage> probed_images,
      std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
      std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
      LuisaTextureMipMode mip_mode,
      std::uint32_t physical_tile_size,
      std::vector<std::string> &diagnostics,
      std::uint32_t ptex_max_anisotropy = 8u);
  ~Impl() noexcept = default;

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

} // namespace psycles::luisa_backend::detail
