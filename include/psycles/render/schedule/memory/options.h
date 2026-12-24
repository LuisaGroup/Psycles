#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace psycles::render {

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

} // namespace psycles::render
