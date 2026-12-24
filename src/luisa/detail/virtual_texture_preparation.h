#pragma once

#include "virtual_texture_cache_detail.h"
#include "virtual_texture_residency.h"

namespace psycles::luisa_backend::detail {

// Host probing owns all the state needed at the allocation fence. In
// particular no scene spans or references to the upload stream survive it.
struct VirtualTextureCache::Impl::PreparedStorage {
  static constexpr std::size_t probe_limit = 8u;
  std::vector<VtPoolDemand> pools;
  VtResidencyDemand demand;
  std::uint32_t simultaneous_pages{};
  std::size_t meta_ring{};
  bool parallel_probe{}, profile_init{};
  std::size_t probe_count{};
  double probe_ms{}, sources_ms{}, layout_ms{}, prepare_ms{};
};

struct PtexLayoutBuildResult {
  std::uint32_t face_offset{};
  std::uint32_t face_count{};
  std::uint32_t mip_offset{};
  std::uint32_t mip_count{};
  std::uint32_t page_begin{};
  std::uint32_t page_count{};
};

void vt_build_ptex_source_layout(
    PtexHostContext &ptex_ctx,
    std::uint32_t source_index,
    std::uint32_t ptex_source_index,
    std::string_view source_path,
    LuisaTextureMipMode mip_mode,
    std::uint32_t physical_tile_size,
    std::uint32_t logical_tile_size,
    std::vector<VtPtexFaceGpu> &ptex_faces,
    std::vector<VtPtexMipGpu> &ptex_mips,
    std::vector<luisa::float4> &ptex_const_faces,
    std::vector<PtexPageDesc> &ptex_pages,
    std::vector<PtexShelfSlot> &ptex_shelf_slots,
    PtexLayoutBuildResult &out_layout,
    std::vector<std::string> &diagnostics);

void init_ptex_reuse(VirtualTextureCache::Impl &vt) noexcept;

bool save_ptex_hints(const VirtualTextureCache::Impl &vt, const char *file) noexcept;

bool start_ptex_hints(VirtualTextureCache::Impl &vt, const char *file) noexcept;

} // namespace psycles::luisa_backend::detail
