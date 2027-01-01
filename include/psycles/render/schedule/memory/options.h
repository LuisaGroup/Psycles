#pragma once

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <string_view>

namespace psycles::render {

enum class VirtualTexturePrepackMode : std::uint8_t {
  off = 0u,
  memory = 1u,
  disk = 2u,
};

namespace detail {

// Parse the same spelling that runtime statistics report. No integer
// ordinals are accepted at the process boundary.
template<typename T>
[[nodiscard]] constexpr std::optional<T> parse_memory_option(
    std::string_view text, std::string_view (*name)(T) noexcept,
    std::initializer_list<T> choices) noexcept {
  for (const auto choice : choices) {
    if (text == name(choice)) return choice;
  }
  return std::nullopt;
}

} // namespace detail

[[nodiscard]] constexpr std::optional<VirtualTexturePrepackMode>
parse_virtual_texture_prepack_mode(std::string_view text) noexcept {
  if (text == "off") return VirtualTexturePrepackMode::off;
  if (text == "memory") return VirtualTexturePrepackMode::memory;
  if (text == "disk") return VirtualTexturePrepackMode::disk;
  return std::nullopt;
}

enum class VirtualTextureCopyQueueMode : std::uint8_t {
  off = 0u,
  direct = 1u,
  staged = 2u,
  staged_shader = 3u,
};

[[nodiscard]] constexpr std::string_view
virtual_texture_copy_queue_mode_name(
    VirtualTextureCopyQueueMode mode) noexcept {
  switch (mode) {
  case VirtualTextureCopyQueueMode::off:
    return "off";
  case VirtualTextureCopyQueueMode::direct:
    return "direct";
  case VirtualTextureCopyQueueMode::staged:
    return "staged";
  case VirtualTextureCopyQueueMode::staged_shader:
    return "staged_shader";
  }
  return "off";
}

[[nodiscard]] constexpr std::optional<VirtualTextureCopyQueueMode>
parse_virtual_texture_copy_queue_mode(std::string_view text) noexcept {
  using Mode = VirtualTextureCopyQueueMode;
  return detail::parse_memory_option(
      text, virtual_texture_copy_queue_mode_name,
      {Mode::off, Mode::direct, Mode::staged, Mode::staged_shader});
}

enum class VirtualTextureCompressionMode : std::uint8_t {
  off = 0u,
  auto_hq = 1u,
  auto_compact = 2u,
  bc7 = 3u,
  bc3 = 4u,
  bc1 = 5u,
};

[[nodiscard]] constexpr std::string_view
virtual_texture_compression_mode_name(
    VirtualTextureCompressionMode mode) noexcept {
  switch (mode) {
  case VirtualTextureCompressionMode::off:
    return "off";
  case VirtualTextureCompressionMode::auto_hq:
    return "auto";
  case VirtualTextureCompressionMode::auto_compact:
    return "auto_compact";
  case VirtualTextureCompressionMode::bc7:
    return "bc7";
  case VirtualTextureCompressionMode::bc3:
    return "bc3";
  case VirtualTextureCompressionMode::bc1:
    return "bc1";
  }
  return "off";
}

[[nodiscard]] constexpr std::optional<VirtualTextureCompressionMode>
parse_virtual_texture_compression_mode(std::string_view text) noexcept {
  using Mode = VirtualTextureCompressionMode;
  return detail::parse_memory_option(
      text, virtual_texture_compression_mode_name,
      {Mode::off, Mode::auto_hq, Mode::auto_compact, Mode::bc7, Mode::bc3, Mode::bc1});
}

enum class VtGpuBcMode : std::uint8_t {
  auto_select = 0u,
  force_ext = 1u,
  force_dsl = 2u,
  off = 3u,
};

enum class VirtualTextureCompressionQuality : std::uint8_t {
  fast = 0u,
  balanced = 1u,
  high = 2u,
};

[[nodiscard]] constexpr std::string_view
virtual_texture_compression_quality_name(
    VirtualTextureCompressionQuality quality) noexcept {
  switch (quality) {
  case VirtualTextureCompressionQuality::fast:
    return "fast";
  case VirtualTextureCompressionQuality::balanced:
    return "balanced";
  case VirtualTextureCompressionQuality::high:
    return "high";
  }
  return "balanced";
}

[[nodiscard]] constexpr std::optional<VirtualTextureCompressionQuality>
parse_virtual_texture_compression_quality(std::string_view text) noexcept {
  using Mode = VirtualTextureCompressionQuality;
  return detail::parse_memory_option(
      text, virtual_texture_compression_quality_name,
      {Mode::fast, Mode::balanced, Mode::high});
}

// Mip level selection mode for texture lookups. `mip0` samples base mip 0 only;
// `isotropic` computes ray-differential texel footprints and samples trilinearly;
// `anisotropic` computes the elliptical texel footprint and samples multiple
// points along the major axis.
enum class TextureMipMode : std::uint8_t {
  mip0 = 0,
  isotropic = 1,
  anisotropic = 2,
};

enum class VirtualTextureDStorageMode : std::uint8_t {
  off = 0u,
  staging = 1u,
  direct_atlas = 2u,
  auto_select = 3u,
};

[[nodiscard]] constexpr std::string_view
virtual_texture_dstorage_mode_name(
    VirtualTextureDStorageMode mode) noexcept {
  switch (mode) {
  case VirtualTextureDStorageMode::off:
    return "off";
  case VirtualTextureDStorageMode::staging:
    return "staging";
  case VirtualTextureDStorageMode::direct_atlas:
    return "direct_atlas";
  case VirtualTextureDStorageMode::auto_select:
    return "auto";
  }
  return "off";
}

[[nodiscard]] constexpr std::optional<VirtualTextureDStorageMode>
parse_virtual_texture_dstorage_mode(std::string_view text) noexcept {
  using Mode = VirtualTextureDStorageMode;
  return detail::parse_memory_option(
      text, virtual_texture_dstorage_mode_name,
      {Mode::off, Mode::staging, Mode::direct_atlas, Mode::auto_select});
}

[[nodiscard]] constexpr std::string_view
texture_mip_mode_name(TextureMipMode mode) noexcept {
  switch (mode) {
  case TextureMipMode::mip0:
    return "mip0";
  case TextureMipMode::isotropic:
    return "isotropic";
  case TextureMipMode::anisotropic:
    return "anisotropic";
  }
  return "mip0";
}

[[nodiscard]] constexpr std::optional<TextureMipMode>
parse_texture_mip_mode(std::string_view text) noexcept {
  using Mode = TextureMipMode;
  return detail::parse_memory_option(
      text, texture_mip_mode_name,
      {Mode::mip0, Mode::isotropic, Mode::anisotropic});
}

[[nodiscard]] constexpr bool
texture_mip_mode_uses_mipmaps(TextureMipMode mode) noexcept {
  return mode != TextureMipMode::mip0;
}

// Bounded-VRAM tiled virtual texture cache and on-demand texture streaming for
// wavefront schedulers. When enabled, scene images are only header-probed at
// compile_scene() time and decoded/uploaded on demand at tile granularity via
// the wavefront extension stage protocol.
struct VirtualTextureCacheOptions {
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
  VirtualTexturePrepackMode prepack_mode{
      VirtualTexturePrepackMode::off};
  std::uint64_t host_prepacked_cache_budget_bytes{512ull * 1024ull * 1024ull};
  bool prepack_warm_on_init{false};
  std::string prepack_disk_dir{};
  bool enable_async_worker{false};
  std::uint32_t async_batch_slots{1u};
  VirtualTextureCopyQueueMode copy_queue_mode{
      VirtualTextureCopyQueueMode::off};
  VirtualTextureCompressionMode compression_mode{
      VirtualTextureCompressionMode::off};
  VirtualTextureCompressionQuality compression_quality{
      VirtualTextureCompressionQuality::balanced};
  bool enable_preflight{false};
  std::uint32_t preflight_stride{2u};
  std::uint32_t preflight_bounces{1u};
  bool preflight_overlap_pso{true};
  TextureMipMode mip_mode{TextureMipMode::isotropic};
  // Direct and virtual Ptex stores share the same filter, including when
  // page streaming is disabled. This also controls the preflight program.
  std::uint32_t ptex_max_anisotropy{8u};
  VirtualTextureDStorageMode dstorage_mode{
      VirtualTextureDStorageMode::off};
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
valid_virtual_texture_tile_size(std::uint32_t tile_size) noexcept {
  return tile_size == 64u || tile_size == 128u;
}

enum class OocAccelStorageMode : std::uint8_t {
  auto_select = 0u,
  disk,
  memory,
};

[[nodiscard]] constexpr std::string_view
ooc_accel_storage_mode_name(OocAccelStorageMode mode) noexcept {
  switch (mode) {
    case OocAccelStorageMode::auto_select:
      return "auto";
    case OocAccelStorageMode::disk:
      return "disk";
    case OocAccelStorageMode::memory:
      return "memory";
  }
  return "auto";
}

[[nodiscard]] constexpr std::optional<OocAccelStorageMode>
parse_ooc_accel_storage_mode(std::string_view text) noexcept {
  using Mode = OocAccelStorageMode;
  return detail::parse_memory_option(
      text, ooc_accel_storage_mode_name,
      {Mode::auto_select, Mode::disk, Mode::memory});
}

struct OocInstancePartitionOptions {
  bool enabled{true};
  std::uint32_t max_resident_slots{12u};
  bool report_stats{false};
};

// Out-of-core static triangle BLAS cache & streaming manager backed by
// LuisaCompute's AccelArchiveExt API. Evicted meshes remain represented in TLAS
// via single-AABB ProceduralPrimitive proxies; misses trigger demand loading on
// host via the wavefront extension stage protocol, or eager archive loading on
// non-wavefront schedulers.
struct OocAccelCacheOptions {
  bool enabled{false};
  std::uint64_t gpu_budget_bytes{512ull * 1024ull * 1024ull};
  OocAccelStorageMode storage_mode{OocAccelStorageMode::auto_select};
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
