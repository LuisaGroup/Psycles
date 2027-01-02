#pragma once

#include "cache_detail.h"
#include "residency.h"

namespace psycles::render::detail {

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

// The temporary direct binding used by the world bake can be much larger
// than the paged atlas. Keep one stripe plus its transfer staging in flight.
inline constexpr std::size_t vt_world_stripe_bytes = 32u << 20u;

class WorldTextureUpload {
  luisa::compute::Device &_device;
  luisa::compute::Stream &_stream;
  std::size_t _limit;
  std::size_t _pending{};

public:
  WorldTextureUpload(luisa::compute::Device &device, luisa::compute::Stream &stream,
                     std::size_t limit = vt_world_stripe_bytes) noexcept
      : _device{device}, _stream{stream}, _limit{limit} {}

  // Source memory remains live until the binding update fence.
  void enqueue(luisa::compute::ImageView<float> level, const void *pixels);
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
    TextureMipMode mip_mode,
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

} // namespace psycles::render::detail
