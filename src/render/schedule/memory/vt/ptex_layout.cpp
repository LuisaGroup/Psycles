#include <psycles/platform/cost_model.h>
#include <psycles/platform/device_execution.h>
#include "cache.h"
#include "../cache_queue_trace.h"
#include "cache_detail.h"
#include "residency.h"
#include "../ooc/accel_cache.h"
#include "preparation.h"

#include "../../../shaders/context/texture_sampling.h"
#include "../../../world/image_decode.h"
#include "../../../shaders/context/shader_identity.h"
#include "../../../world/scene_data.h"
#include "cache_bc.h"

#include <psycles/core/parallel.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <psycles/io/image_path.h>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <tuple>
#include <utility>

#include <luisa/core/logging.h>
#include <luisa/coro/coro_frame_storage.h>
#include <luisa/dsl/builtin.h>
#include <luisa/dsl/sugar.h>

#ifdef PSYCLES_HAS_PTEX
#include <Ptexture.h>
#include <PtexHalf.h>
#include <PtexUtils.h>
#endif

namespace psycles::render::detail {

using namespace luisa::compute;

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
    std::vector<std::string> &diagnostics) {
#ifndef PSYCLES_HAS_PTEX
  static_cast<void>(ptex_ctx);
  static_cast<void>(source_index);
  static_cast<void>(ptex_source_index);
  static_cast<void>(mip_mode);
  static_cast<void>(physical_tile_size);
  static_cast<void>(logical_tile_size);
  static_cast<void>(ptex_faces);
  static_cast<void>(ptex_mips);
  static_cast<void>(ptex_const_faces);
  static_cast<void>(ptex_pages);
  static_cast<void>(ptex_shelf_slots);
  static_cast<void>(out_layout);
  diagnostics.push_back(
      "Ptex support is disabled at compile time for '" + std::string(source_path) + "'.");
#else
  const std::string path_str{source_path};
  Ptex::PtexTexture *tx = nullptr;
  Ptex::String err;
  {
    std::lock_guard lock(ptex_ctx.io_mtx);
    if (ptex_ctx.cache == nullptr) {
      ptex_ctx.cache = Ptex::PtexCache::create(64, 2048ull << 20, false);
    }
  }
  tx = ptex_ctx.cache != nullptr ? ptex_ctx.cache->get(path_str.c_str(), err)
                                 : Ptex::PtexTexture::open(path_str.c_str(), err, false);
  if (tx == nullptr) {
    diagnostics.push_back(
        "Failed to open Ptex '" + path_str + "': " + err.c_str());
    return;
  }
  struct TxGuard {
    Ptex::PtexTexture *p{nullptr};
    ~TxGuard() {
      if (p != nullptr) {
        p->release();
      }
    }
  } tx_guard{tx};

  if (tx->meshType() != Ptex::mt_quad) {
    diagnostics.push_back(
        "Only quad Ptex meshes are supported for '" + path_str + "'.");
    return;
  }

  const int nfaces_i = tx->numFaces();
  const std::uint32_t nfaces = nfaces_i > 0 ? static_cast<std::uint32_t>(nfaces_i) : 0u;
  const int nch = std::max(tx->numChannels(), 1);
  const int alpha_ch = tx->alphaChannel();
  const bool iso_mips = texture_mip_mode_uses_mipmaps(mip_mode);

  out_layout.face_offset = static_cast<std::uint32_t>(ptex_faces.size());
  out_layout.face_count = nfaces;
  out_layout.mip_offset = static_cast<std::uint32_t>(ptex_mips.size());
  out_layout.page_begin = static_cast<std::uint32_t>(ptex_pages.size());

  ptex_faces.resize(out_layout.face_offset + nfaces);
  std::uint32_t max_mip_levels = 1u;
  std::uint32_t total_new_mips = 0u;
  std::vector<std::uint8_t> face_is_const(nfaces, 0u);
  std::vector<std::uint8_t> face_u_log2(nfaces, 0u);
  std::vector<std::uint8_t> face_v_log2(nfaces, 0u);
  std::vector<std::uint32_t> face_mip_start(nfaces, 0u);
  std::vector<std::uint32_t> face_mip_count(nfaces, 0u);
  std::vector<float> tmp_pixel(static_cast<std::size_t>(nch), 0.0f);

  {
    for (std::uint32_t f = 0u; f < nfaces; ++f) {
      const auto &fi = tx->getFaceInfo(static_cast<int>(f));
      const auto u0 = static_cast<std::uint8_t>(std::clamp<int>(fi.res.ulog2, 0, 16));
      const auto v0 = static_cast<std::uint8_t>(std::clamp<int>(fi.res.vlog2, 0, 16));
      face_u_log2[f] = u0;
      face_v_log2[f] = v0;
      if (fi.isConstant()) {
        face_is_const[f] = 1u;
        std::fill(tmp_pixel.begin(), tmp_pixel.end(), 0.0f);
        tx->getPixel(static_cast<int>(f), 0, 0, tmp_pixel.data(), 0, nch);
        float r = 0.0f, g = 0.0f, b = 0.0f, a = 1.0f;
        if (nch == 1) {
          r = g = b = tmp_pixel[0];
        } else if (nch == 2) {
          r = tmp_pixel[0];
          if (alpha_ch == 1) {
            g = b = r;
            a = tmp_pixel[1];
          } else {
            g = tmp_pixel[1];
          }
        } else {
          r = tmp_pixel[0];
          g = tmp_pixel[1];
          b = tmp_pixel[2];
          if (nch >= 4) {
            a = (alpha_ch >= 0 && alpha_ch < nch) ? tmp_pixel[alpha_ch] : tmp_pixel[3];
          }
        }
        const std::uint32_t c_idx =
            static_cast<std::uint32_t>(ptex_const_faces.size());
        ptex_const_faces.push_back(luisa::make_float4(r, g, b, a));
        ptex_faces[out_layout.face_offset + f] = VtPtexFaceGpu{
            .packed_res = static_cast<luisa::uint>(u0) |
                          (static_cast<luisa::uint>(v0) << 8u) | (1u << 16u),
            .mip_or_const_offset = c_idx,
            .mip_count = 0u,
            .pad0 = 0u};
      } else {
        const std::uint32_t mc =
            iso_mips ? (static_cast<std::uint32_t>(std::max(u0, v0)) + 1u) : 1u;
        max_mip_levels = std::max(max_mip_levels, mc);
        const std::uint32_t rel_off = total_new_mips;
        face_mip_start[f] = out_layout.mip_offset + rel_off;
        face_mip_count[f] = mc;
        total_new_mips += mc;
        ptex_faces[out_layout.face_offset + f] = VtPtexFaceGpu{
            .packed_res = static_cast<luisa::uint>(u0) |
                          (static_cast<luisa::uint>(v0) << 8u),
            .mip_or_const_offset = face_mip_start[f],
            .mip_count = mc,
            .pad0 = 0u};
      }
    }
  }

  out_layout.mip_count = total_new_mips;
  ptex_mips.resize(out_layout.mip_offset + total_new_mips);

  struct ShelfRow {
    std::uint16_t y{};
    std::uint16_t h{};
    std::uint16_t next_x{};
  };
  struct OpenShelfPage {
    std::uint32_t page_index{};
    std::uint16_t next_y{};
    std::uint32_t slot_begin{};
    std::vector<ShelfRow> rows;
    std::vector<PtexShelfSlot> slots;
  };
  const std::uint32_t P = physical_tile_size;
  const std::uint32_t L = logical_tile_size;

  std::vector<OpenShelfPage> open_pages;
  auto flush_oldest_open_page = [&]() {
    if (open_pages.empty()) {
      return;
    }
    auto &op = open_pages.front();
    const std::uint32_t s_begin =
        static_cast<std::uint32_t>(ptex_shelf_slots.size());
    ptex_shelf_slots.insert(ptex_shelf_slots.end(), op.slots.begin(), op.slots.end());
    ptex_pages[op.page_index].shelf_begin = s_begin;
    ptex_pages[op.page_index].shelf_count =
        static_cast<std::uint32_t>(op.slots.size());
    open_pages.erase(open_pages.begin());
  };

  for (std::uint32_t m = 0u; m < max_mip_levels; ++m) {
    // Keep shelf bins cohesive per mip level so one physical page holds
    // spatially neighboring faces at the matching mip level.
    while (!open_pages.empty()) {
      flush_oldest_open_page();
    }
    for (std::uint32_t f = 0u; f < nfaces; ++f) {
      if (face_is_const[f] != 0u || m >= face_mip_count[f]) {
        continue;
      }
      const std::uint8_t ul2 =
          (face_u_log2[f] > m) ? static_cast<std::uint8_t>(face_u_log2[f] - m) : 0u;
      const std::uint8_t vl2 =
          (face_v_log2[f] > m) ? static_cast<std::uint8_t>(face_v_log2[f] - m) : 0u;
      const std::uint32_t w = 1u << ul2;
      const std::uint32_t h = 1u << vl2;
      auto &mip_rec = ptex_mips[face_mip_start[f] + m];

      if (w <= L && h <= L) {
        const std::uint16_t rw = static_cast<std::uint16_t>(w + 2u);
        const std::uint16_t rh = static_cast<std::uint16_t>(h + 2u);
        std::uint32_t target_page = std::numeric_limits<std::uint32_t>::max();
        std::uint16_t slot_x = 0u;
        std::uint16_t slot_y = 0u;

        // Search backwards (most recent pages first) for spatial locality.
        for (auto it = open_pages.rbegin(); it != open_pages.rend(); ++it) {
          for (auto &row : it->rows) {
            if (rh <= row.h && static_cast<std::uint32_t>(row.next_x) + rw <= P) {
              slot_x = row.next_x;
              slot_y = row.y;
              row.next_x = static_cast<std::uint16_t>(row.next_x + rw);
              target_page = it->page_index;
              it->slots.push_back(PtexShelfSlot{
                  .face_id = f,
                  .mip_level = m,
                  .ulog2 = ul2,
                  .vlog2 = vl2,
                  .inner_x = static_cast<std::uint16_t>(slot_x + 1u),
                  .inner_y = static_cast<std::uint16_t>(slot_y + 1u)});
              break;
            }
          }
          if (target_page != std::numeric_limits<std::uint32_t>::max()) {
            break;
          }
          if (static_cast<std::uint32_t>(it->next_y) + rh <= P && rw <= P) {
            slot_x = 0u;
            slot_y = it->next_y;
            it->rows.push_back(ShelfRow{
                .y = slot_y, .h = rh, .next_x = rw});
            it->next_y = static_cast<std::uint16_t>(it->next_y + rh);
            target_page = it->page_index;
            it->slots.push_back(PtexShelfSlot{
                .face_id = f,
                .mip_level = m,
                .ulog2 = ul2,
                .vlog2 = vl2,
                .inner_x = static_cast<std::uint16_t>(slot_x + 1u),
                .inner_y = static_cast<std::uint16_t>(slot_y + 1u)});
            break;
          }
        }
        if (target_page == std::numeric_limits<std::uint32_t>::max()) {
          if (open_pages.size() >= 8u) {
            flush_oldest_open_page();
          }
          target_page = static_cast<std::uint32_t>(ptex_pages.size());
          ptex_pages.push_back(PtexPageDesc{
              .source_index = ptex_source_index,
              .is_shelf = true,
              .face_id = f,
              .mip_level = m,
              .ulog2 = ul2,
              .vlog2 = vl2});
          OpenShelfPage op;
          op.page_index = target_page;
          op.next_y = rh;
          op.rows.push_back(ShelfRow{.y = 0u, .h = rh, .next_x = rw});
          op.slots.push_back(PtexShelfSlot{
              .face_id = f,
              .mip_level = m,
              .ulog2 = ul2,
              .vlog2 = vl2,
              .inner_x = 1u,
              .inner_y = 1u});
          open_pages.push_back(std::move(op));
          slot_x = 0u;
          slot_y = 0u;
        }
        mip_rec = VtPtexMipGpu{
            .packed_info = static_cast<luisa::uint>(ul2) |
                           (static_cast<luisa::uint>(vl2) << 8u) |
                           (1u << 16u),
            .tiles_x = static_cast<luisa::uint>(slot_x + 1u),
            .tiles_y = static_cast<luisa::uint>(slot_y + 1u),
            .page_offset = target_page};
      } else {
        const std::uint32_t tx_cnt = (w + L - 1u) / L;
        const std::uint32_t ty_cnt = (h + L - 1u) / L;
        const std::uint32_t first_p = static_cast<std::uint32_t>(ptex_pages.size());
        mip_rec = VtPtexMipGpu{
            .packed_info = static_cast<luisa::uint>(ul2) |
                           (static_cast<luisa::uint>(vl2) << 8u),
            .tiles_x = tx_cnt,
            .tiles_y = ty_cnt,
            .page_offset = first_p};
        for (std::uint32_t ty = 0u; ty < ty_cnt; ++ty) {
          for (std::uint32_t tx_i = 0u; tx_i < tx_cnt; ++tx_i) {
            ptex_pages.push_back(PtexPageDesc{
                .source_index = ptex_source_index,
                .is_shelf = false,
                .face_id = f,
                .mip_level = m,
                .ulog2 = ul2,
                .vlog2 = vl2,
                .tile_x = tx_i,
                .tile_y = ty});
          }
        }
      }
    }
  }
  while (!open_pages.empty()) {
    flush_oldest_open_page();
  }
  out_layout.page_count =
      static_cast<std::uint32_t>(ptex_pages.size()) - out_layout.page_begin;
  static_cast<void>(source_index);
#endif
}


PtexHostContext::~PtexHostContext() noexcept {
#ifdef PSYCLES_HAS_PTEX
  if (cache != nullptr) {
    cache->release();
    cache = nullptr;
  }
#endif
}

bool vt_probe_ptex_metadata(
    std::string_view source_path,
    PtexProbedMetadata &out,
    std::string *error_out) noexcept {
#ifndef PSYCLES_HAS_PTEX
  if (error_out != nullptr) {
    *error_out = "OpenPtex support is not compiled in for '" +
                 std::string(source_path) + "'.";
  }
  return false;
#else
  if (source_path.empty()) {
    if (error_out != nullptr) {
      *error_out = "Empty Ptex source path.";
    }
    return false;
  }
  Ptex::String err;
  Ptex::PtexTexture *tx =
      Ptex::PtexTexture::open(std::string(source_path).c_str(), err, false);
  if (tx == nullptr) {
    if (error_out != nullptr) {
      *error_out = std::string(err.c_str());
    }
    return false;
  }
  struct Guard {
    Ptex::PtexTexture *p{nullptr};
    ~Guard() {
      if (p != nullptr) {
        p->release();
      }
    }
  } guard{tx};
  if (tx->meshType() != Ptex::mt_quad) {
    if (error_out != nullptr) {
      *error_out = "Ptex meshType is not quad.";
    }
    return false;
  }
  out.face_count =
      tx->numFaces() > 0 ? static_cast<std::uint32_t>(tx->numFaces()) : 0u;
  out.u_border_mode = static_cast<std::uint8_t>(tx->uBorderMode());
  out.v_border_mode = static_cast<std::uint8_t>(tx->vBorderMode());
  const int nch = std::max(tx->numChannels(), 1);
  out.channels = static_cast<std::uint8_t>(std::min(nch, 4));
  out.has_alpha = (tx->alphaChannel() >= 0) || (nch == 4);
  const auto dt = tx->dataType();
  if (dt == Ptex::dt_uint8) {
    out.format = VtTileFormat::rgba8;
    out.storage = io::DecodedImageStorage::unorm8;
    out.bit_depth = 8u;
    out.is_floating_point = false;
  } else {
    out.format = VtTileFormat::float4;
    out.storage = io::DecodedImageStorage::float32;
    out.bit_depth = (dt == Ptex::dt_float) ? 32u : 16u;
    out.is_floating_point = (dt == Ptex::dt_half || dt == Ptex::dt_float);
  }
  return true;
#endif
}

bool vt_pack_ptex_page(
    PtexHostContext &ptex_ctx,
    std::span<const std::string> source_paths,
    const PtexPageDesc &page_desc,
    std::span<const PtexShelfSlot> shelf_slots,
    std::uint32_t physical_tile_size,
    std::uint32_t logical_tile_size,
    std::uint32_t border,
    VtTileFormat fmt,
    std::span<std::uint8_t> dst_bytes,
    VtPtexTexture *preopened_tx,
    std::string *error_out) noexcept {
  const std::size_t expected_tile_bytes =
      static_cast<std::size_t>(physical_tile_size) * physical_tile_size *
      (fmt == VtTileFormat::float4 ? 16u : 4u);
  const bool need_prezero =
      page_desc.is_shelf || dst_bytes.size() != expected_tile_bytes;
  if (need_prezero) {
    vt_fill_zero_tile(physical_tile_size, fmt, dst_bytes);
  }
#ifndef PSYCLES_HAS_PTEX
  static_cast<void>(ptex_ctx);
  static_cast<void>(source_paths);
  static_cast<void>(page_desc);
  static_cast<void>(shelf_slots);
  static_cast<void>(logical_tile_size);
  static_cast<void>(border);
  static_cast<void>(preopened_tx);
  if (error_out != nullptr) {
    *error_out = "Ptex support is disabled in this build.";
  }
  return false;
#else
  if (page_desc.source_index >= source_paths.size()) {
    if (error_out != nullptr) {
      *error_out = "Ptex source index out of range (" +
                   std::to_string(page_desc.source_index) + ").";
    }
    return false;
  }
  const std::string &path_str = source_paths[page_desc.source_index];
  Ptex::PtexTexture *tx = preopened_tx;
  bool owns_tx = false;
  if (tx == nullptr) {
    Ptex::String err;
    Ptex::PtexCache *cache = nullptr;
    {
      std::lock_guard lock(ptex_ctx.io_mtx);
      if (ptex_ctx.cache == nullptr) {
        ptex_ctx.cache = Ptex::PtexCache::create(64, 2048ull << 20, false);
      }
      cache = ptex_ctx.cache;
    }
    tx = cache != nullptr ? cache->get(path_str.c_str(), err)
                          : Ptex::PtexTexture::open(path_str.c_str(), err, false);
    if (tx == nullptr) {
      if (error_out != nullptr) {
        *error_out = "Failed to open Ptex '" + path_str + "': " + err.c_str();
      }
      return false;
    }
    owns_tx = true;
  }
  bool pack_ok = true;
  auto fail_pack = [&](std::string_view reason) noexcept {
    pack_ok = false;
    if (error_out != nullptr && error_out->empty()) {
      *error_out = "Failed packing Ptex '" + path_str + "': " +
                   std::string(reason);
    }
  };
  struct TxGuard {
    Ptex::PtexTexture *p{nullptr};
    bool owns{false};
    ~TxGuard() {
      if (owns && p != nullptr) {
        p->release();
      }
    }
  } tx_guard{tx, owns_tx};

  const int nfaces = tx->numFaces();
  const int nch = std::max(tx->numChannels(), 1);
  const int alpha_ch = tx->alphaChannel();
  const auto dt = tx->dataType();
  const auto u_bm = tx->uBorderMode();
  const auto v_bm = tx->vBorderMode();
  const std::size_t bytes_per_chan =
      (dt == Ptex::dt_uint8) ? 1u
      : (dt == Ptex::dt_float ? 4u : 2u);
  const std::size_t texel_bytes = static_cast<std::size_t>(nch) * bytes_per_chan;

  struct FaceTileEntry {
    Ptex::PtexFaceData *fd{nullptr};
    bool loaded{false};
    bool is_const{false};
    const std::uint8_t *data_ptr{nullptr};
    FaceTileEntry() = default;
    ~FaceTileEntry() {
      if (fd != nullptr) {
        fd->release();
      }
    }
    FaceTileEntry(const FaceTileEntry &) = delete;
    FaceTileEntry &operator=(const FaceTileEntry &) = delete;
    FaceTileEntry(FaceTileEntry &&o) noexcept
        : fd{o.fd},
          loaded{o.loaded},
          is_const{o.is_const},
          data_ptr{o.data_ptr} {
      o.fd = nullptr;
      o.loaded = false;
      o.is_const = false;
      o.data_ptr = nullptr;
    }
    FaceTileEntry &operator=(FaceTileEntry &&o) noexcept {
      if (this != &o) {
        if (fd != nullptr) {
          fd->release();
        }
        fd = o.fd;
        loaded = o.loaded;
        is_const = o.is_const;
        data_ptr = o.data_ptr;
        o.fd = nullptr;
        o.loaded = false;
        o.is_const = false;
        o.data_ptr = nullptr;
      }
      return *this;
    }
  };

  struct CachedFaceData {
    Ptex::FaceInfo info;
    std::uint8_t ulog2{};
    std::uint8_t vlog2{};
    Ptex::PtexFaceData *fd{nullptr};
    bool is_const{false};
    bool is_tiled{false};
    int tile_ulog2{0};
    int tile_vlog2{0};
    int ntiles_u{1};
    const std::uint8_t *flat_ptr{nullptr};
    std::vector<FaceTileEntry> tiles;
    CachedFaceData() = default;
    ~CachedFaceData() {
      tiles.clear();
      if (fd != nullptr) {
        fd->release();
        fd = nullptr;
      }
    }
    CachedFaceData(const CachedFaceData &) = delete;
    CachedFaceData &operator=(const CachedFaceData &) = delete;
    CachedFaceData(CachedFaceData &&o) noexcept
        : info{o.info},
          ulog2{o.ulog2},
          vlog2{o.vlog2},
          fd{o.fd},
          is_const{o.is_const},
          is_tiled{o.is_tiled},
          tile_ulog2{o.tile_ulog2},
          tile_vlog2{o.tile_vlog2},
          ntiles_u{o.ntiles_u},
          flat_ptr{o.flat_ptr},
          tiles{std::move(o.tiles)} {
      o.fd = nullptr;
    }
    CachedFaceData &operator=(CachedFaceData &&) = delete;
  };
  std::unordered_map<std::uint64_t, CachedFaceData> local_faces;

  auto get_face = [&](int f, std::uint8_t ul2, std::uint8_t vl2) -> CachedFaceData * {
    if (f < 0 || f >= nfaces) {
      return nullptr;
    }
    const std::uint64_t key = (static_cast<std::uint64_t>(f) << 16u) |
                              (static_cast<std::uint64_t>(ul2) << 8u) |
                              static_cast<std::uint64_t>(vl2);
    if (const auto it = local_faces.find(key); it != local_faces.end()) {
      return &it->second;
    }
    CachedFaceData entry;
    entry.ulog2 = ul2;
    entry.vlog2 = vl2;
    entry.info = tx->getFaceInfo(f);
    entry.fd = tx->getData(
        f, Ptex::Res(static_cast<int8_t>(ul2), static_cast<int8_t>(vl2)));
    if (entry.fd != nullptr) {
      entry.is_const = entry.fd->isConstant();
      entry.is_tiled = entry.fd->isTiled();
      if (entry.is_tiled) {
        const auto tres = entry.fd->tileRes();
        entry.tile_ulog2 = static_cast<int>(tres.ulog2);
        entry.tile_vlog2 = static_cast<int>(tres.vlog2);
        const int shift_u = static_cast<int>(ul2) - entry.tile_ulog2;
        const int shift_v = static_cast<int>(vl2) - entry.tile_vlog2;
        entry.ntiles_u = (shift_u > 0) ? (1 << shift_u) : 1;
        const int ntiles_v = (shift_v > 0) ? (1 << shift_v) : 1;
        entry.tiles.resize(
            static_cast<std::size_t>(entry.ntiles_u) * ntiles_v);
      } else {
        entry.flat_ptr =
            reinterpret_cast<const std::uint8_t *>(entry.fd->getData());
      }
    }
    auto [ins_it, ok] = local_faces.emplace(key, std::move(entry));
    return &ins_it->second;
  };

  auto get_face_info_only = [&](int f) -> Ptex::FaceInfo {
    if (f < 0 || f >= nfaces) {
      return Ptex::FaceInfo{};
    }
    return tx->getFaceInfo(f);
  };

  struct RgbaVal {
    float c[4]{0.0f, 0.0f, 0.0f, 1.0f};
    std::uint8_t u8[4]{0u, 0u, 0u, 255u};
  };

  const bool out_float4 = (fmt == VtTileFormat::float4);
  auto read_texel_from_buf = [&](CachedFaceData &fd, int x, int y) noexcept -> RgbaVal {
    if (fd.fd == nullptr) {
      fail_pack("null face data");
      return RgbaVal{};
    }
    const int w = 1 << fd.ulog2;
    const int h = 1 << fd.vlog2;
    const int cx = std::clamp(x, 0, w - 1);
    const int cy = std::clamp(y, 0, h - 1);
    const std::uint8_t *p = nullptr;
    if (fd.is_const) {
      p = fd.flat_ptr;
    } else if (!fd.is_tiled) {
      p = fd.flat_ptr != nullptr
              ? (fd.flat_ptr +
                 (static_cast<std::size_t>(cy) * w + cx) * texel_bytes)
              : nullptr;
    } else {
      const int tw = 1 << fd.tile_ulog2;
      const int th = 1 << fd.tile_vlog2;
      const int tx_idx = cx >> fd.tile_ulog2;
      const int ty_idx = cy >> fd.tile_vlog2;
      const std::size_t tile_idx =
          static_cast<std::size_t>(ty_idx) * fd.ntiles_u + tx_idx;
      if (tile_idx < fd.tiles.size()) {
        auto &te = fd.tiles[tile_idx];
        if (!te.loaded) {
          te.fd = fd.fd->getTile(static_cast<int>(tile_idx));
          te.loaded = true;
          if (te.fd != nullptr) {
            te.is_const = te.fd->isConstant();
            te.data_ptr =
                reinterpret_cast<const std::uint8_t *>(te.fd->getData());
          }
        }
        if (te.data_ptr != nullptr) {
          if (te.is_const) {
            p = te.data_ptr;
          } else {
            const int lx = cx & (tw - 1);
            const int ly = cy & (th - 1);
            p = te.data_ptr +
                (static_cast<std::size_t>(ly) * tw + lx) * texel_bytes;
          }
        }
      }
    }
    if (p == nullptr) {
      fail_pack("null tile/texel data");
      return RgbaVal{};
    }
    RgbaVal out;
    if (dt == Ptex::dt_uint8) {
      if (nch == 1) {
        out.u8[0] = out.u8[1] = out.u8[2] = p[0];
        out.u8[3] = 255u;
      } else if (nch == 2) {
        out.u8[0] = p[0];
        if (alpha_ch == 1) {
          out.u8[1] = out.u8[2] = p[0];
          out.u8[3] = p[1];
        } else {
          out.u8[1] = p[1];
          out.u8[2] = 0u;
          out.u8[3] = 255u;
        }
      } else {
        out.u8[0] = p[0];
        out.u8[1] = p[1];
        out.u8[2] = p[2];
        out.u8[3] = (nch >= 4) ? ((alpha_ch >= 0 && alpha_ch < nch) ? p[alpha_ch] : p[3]) : 255u;
      }
      if (out_float4) {
        constexpr float inv255 = 1.0f / 255.0f;
        for (int i = 0; i < 4; ++i) {
          out.c[i] = static_cast<float>(out.u8[i]) * inv255;
        }
      }
      return out;
    }
    auto read_ch_f = [&](int ch) noexcept -> float {
      if (dt == Ptex::dt_uint16) {
        std::uint16_t v{};
        std::memcpy(&v, p + static_cast<std::size_t>(ch) * 2u, 2u);
        return static_cast<float>(v) * (1.0f / 65535.0f);
      } else if (dt == Ptex::dt_half) {
        Ptex::PtexHalf hv{};
        std::memcpy(&hv.bits, p + static_cast<std::size_t>(ch) * 2u, 2u);
        return static_cast<float>(hv);
      } else {
        float v{};
        std::memcpy(&v, p + static_cast<std::size_t>(ch) * 4u, 4u);
        return v;
      }
    };
    if (nch == 1) {
      out.c[0] = out.c[1] = out.c[2] = read_ch_f(0);
      out.c[3] = 1.0f;
    } else if (nch == 2) {
      out.c[0] = read_ch_f(0);
      if (alpha_ch == 1) {
        out.c[1] = out.c[2] = out.c[0];
        out.c[3] = read_ch_f(1);
      } else {
        out.c[1] = read_ch_f(1);
        out.c[2] = 0.0f;
        out.c[3] = 1.0f;
      }
    } else {
      out.c[0] = read_ch_f(0);
      out.c[1] = read_ch_f(1);
      out.c[2] = read_ch_f(2);
      if (nch >= 4) {
        out.c[3] = read_ch_f((alpha_ch >= 0 && alpha_ch < nch) ? alpha_ch : 3);
      } else {
        out.c[3] = 1.0f;
      }
    }
    if (!out_float4) {
      for (int i = 0; i < 4; ++i) {
        out.u8[i] = static_cast<std::uint8_t>(
            std::clamp(std::lround(std::clamp(out.c[i], 0.0f, 1.0f) * 255.0f),
                       0l, 255l));
      }
    }
    return out;
  };

  auto resolve_texel = [&](auto &self, int f, std::uint8_t ul2, std::uint8_t vl2,
                           int gx, int gy, int hop) -> RgbaVal {
    const int w = 1 << ul2;
    const int h = 1 << vl2;
    if (gx >= 0 && gx < w && gy >= 0 && gy < h) {
      auto *fd = get_face(f, ul2, vl2);
      if (fd == nullptr) {
        fail_pack("missing shelf face");
      }
      return fd != nullptr ? read_texel_from_buf(*fd, gx, gy) : RgbaVal{};
    }
    if (hop >= 2) {
      auto *fd = get_face(f, ul2, vl2);
      if (fd == nullptr) {
        fail_pack("missing bordered face");
      }
      return fd != nullptr ? read_texel_from_buf(*fd, std::clamp(gx, 0, w - 1),
                                                 std::clamp(gy, 0, h - 1))
                           : RgbaVal{};
    }
    const Ptex::FaceInfo fi = get_face_info_only(f);
    const bool x_oob = (gx < 0 || gx >= w);
    const bool y_oob = (gy < 0 || gy >= h);
    const bool both_oob = x_oob && y_oob;

    auto step_edge = [&](bool cross_x) -> RgbaVal {
      Ptex::EdgeId eid = Ptex::e_bottom;
      int depth = 0;
      float s = 0.0f;
      int self_edge_l2 = 0;
      if (cross_x) {
        self_edge_l2 = static_cast<int>(vl2);
        if (gx < 0) {
          eid = Ptex::e_left;
          depth = -1 - gx;
          s = 1.0f - (static_cast<float>(gy) + 0.5f) / static_cast<float>(h);
        } else {
          eid = Ptex::e_right;
          depth = gx - w;
          s = (static_cast<float>(gy) + 0.5f) / static_cast<float>(h);
        }
      } else {
        self_edge_l2 = static_cast<int>(ul2);
        if (gy < 0) {
          eid = Ptex::e_bottom;
          depth = -1 - gy;
          s = (static_cast<float>(gx) + 0.5f) / static_cast<float>(w);
        } else {
          eid = Ptex::e_top;
          depth = gy - h;
          s = 1.0f - (static_cast<float>(gx) + 0.5f) / static_cast<float>(w);
        }
      }

      int nf = fi.adjface(eid);
      if (nf < 0 || nf >= nfaces) {
        const auto bm =
            (eid == Ptex::e_left || eid == Ptex::e_right) ? u_bm : v_bm;
        if (bm == Ptex::m_black) {
          return RgbaVal{{0.0f, 0.0f, 0.0f, 0.0f}, {0u, 0u, 0u, 0u}};
        }
        int cx = gx;
        int cy = gy;
        if (bm == Ptex::m_periodic) {
          cx = ((cx % w) + w) % w;
          cy = ((cy % h) + h) % h;
        } else {
          cx = std::clamp(cx, 0, w - 1);
          cy = std::clamp(cy, 0, h - 1);
        }
        return self(self, f, ul2, vl2, cx, cy, hop + 1);
      }

      Ptex::EdgeId ae = fi.adjedge(eid);
      Ptex::FaceInfo nfi = get_face_info_only(nf);
      float s_adj = 1.0f - s;
      if (!fi.isSubface() && nfi.isSubface()) {
        if (s < 0.5f) {
          s_adj = 1.0f - s * 2.0f;
        } else {
          const int nf2 = nfi.adjface((static_cast<int>(ae) + 3) & 3);
          if (nf2 >= 0 && nf2 < nfaces) {
            nf = nf2;
            nfi = get_face_info_only(nf);
          }
          s_adj = 1.0f - (s - 0.5f) * 2.0f;
        }
        self_edge_l2 = std::max(0, self_edge_l2 - 1);
      }

      const int nf_edge_l2 =
          (ae == Ptex::e_bottom || ae == Ptex::e_top)
              ? static_cast<int>(nfi.res.ulog2)
              : static_cast<int>(nfi.res.vlog2);
      const int shift = std::max(0, nf_edge_l2 - self_edge_l2);
      const auto nu_l2 = static_cast<std::uint8_t>(
          std::clamp(static_cast<int>(nfi.res.ulog2) - shift, 0, 16));
      const auto nv_l2 = static_cast<std::uint8_t>(
          std::clamp(static_cast<int>(nfi.res.vlog2) - shift, 0, 16));
      const int wn = 1 << nu_l2;
      const int hn = 1 << nv_l2;
      const int d_x = std::clamp(depth, 0, wn - 1);
      const int d_y = std::clamp(depth, 0, hn - 1);
      int nx = 0;
      int ny = 0;
      switch (ae) {
        case Ptex::e_bottom:
          nx = static_cast<int>(std::floor(s_adj * static_cast<float>(wn)));
          ny = d_y;
          if (!both_oob) {
            nx = std::clamp(nx, 0, wn - 1);
          }
          break;
        case Ptex::e_right:
          nx = wn - 1 - d_x;
          ny = static_cast<int>(std::floor(s_adj * static_cast<float>(hn)));
          if (!both_oob) {
            ny = std::clamp(ny, 0, hn - 1);
          }
          break;
        case Ptex::e_top:
          nx = static_cast<int>(
              std::floor((1.0f - s_adj) * static_cast<float>(wn)));
          ny = hn - 1 - d_y;
          if (!both_oob) {
            nx = std::clamp(nx, 0, wn - 1);
          }
          break;
        case Ptex::e_left:
          nx = d_x;
          ny = static_cast<int>(
              std::floor((1.0f - s_adj) * static_cast<float>(hn)));
          if (!both_oob) {
            ny = std::clamp(ny, 0, hn - 1);
          }
          break;
      }
      return self(self, nf, nu_l2, nv_l2, nx, ny, hop + 1);
    };

    if (both_oob) {
      const RgbaVal vx = step_edge(true);
      const RgbaVal vy = step_edge(false);
      RgbaVal avg;
      for (int i = 0; i < 4; ++i) {
        avg.c[i] = 0.5f * (vx.c[i] + vy.c[i]);
        avg.u8[i] = static_cast<std::uint8_t>((int(vx.u8[i]) + int(vy.u8[i]) + 1) >> 1);
      }
      return avg;
    }
    return step_edge(x_oob);
  };

  auto write_pixel = [&](std::uint32_t px, std::uint32_t py, const RgbaVal &v) noexcept {
    if (px >= physical_tile_size || py >= physical_tile_size) {
      return;
    }
    const std::size_t idx =
        static_cast<std::size_t>(py) * physical_tile_size + px;
    if (fmt == VtTileFormat::float4) {
      if ((idx + 1u) * 16u <= dst_bytes.size()) {
        std::memcpy(dst_bytes.data() + idx * 16u, v.c, 16u);
      }
    } else {
      if ((idx + 1u) * 4u <= dst_bytes.size()) {
        std::memcpy(dst_bytes.data() + idx * 4u, v.u8, 4u);
      }
    }
  };

  if (page_desc.is_shelf) {
    const std::size_t end_s = std::min<std::size_t>(
        static_cast<std::size_t>(page_desc.shelf_begin) + page_desc.shelf_count,
        shelf_slots.size());
    for (std::size_t si = page_desc.shelf_begin; si < end_s; ++si) {
      const auto &slot = shelf_slots[si];
      const int w = 1 << slot.ulog2;
      const int h = 1 << slot.vlog2;
      auto *const slot_fd =
          get_face(static_cast<int>(slot.face_id), slot.ulog2, slot.vlog2);
      if (slot_fd == nullptr) {
        fail_pack("failed to load shelf face");
        continue;
      }
      for (int ly = -1; ly <= h; ++ly) {
        const std::uint32_t py = static_cast<std::uint32_t>(
            static_cast<int>(slot.inner_y) + ly);
        if (ly >= 0 && ly < h) {
          for (int lx = -1; lx <= w; ++lx) {
            const std::uint32_t px = static_cast<std::uint32_t>(
                static_cast<int>(slot.inner_x) + lx);
            if (lx >= 0 && lx < w) {
              write_pixel(px, py, read_texel_from_buf(*slot_fd, lx, ly));
            } else {
              write_pixel(px, py,
                          resolve_texel(resolve_texel,
                                        static_cast<int>(slot.face_id),
                                        slot.ulog2, slot.vlog2, lx, ly, 0));
            }
          }
        } else {
          for (int lx = -1; lx <= w; ++lx) {
            const std::uint32_t px = static_cast<std::uint32_t>(
                static_cast<int>(slot.inner_x) + lx);
            write_pixel(px, py,
                        resolve_texel(resolve_texel,
                                      static_cast<int>(slot.face_id),
                                      slot.ulog2, slot.vlog2, lx, ly, 0));
          }
        }
      }
    }
  } else {
    auto *const main_fd = get_face(
        static_cast<int>(page_desc.face_id), page_desc.ulog2,
        page_desc.vlog2);
    if (main_fd == nullptr) {
      fail_pack("failed to load tiled face");
      vt_fill_zero_tile(physical_tile_size, fmt, dst_bytes);
      return false;
    }
    const int face_w = 1 << page_desc.ulog2;
    const int face_h = 1 << page_desc.vlog2;
    const int base_x = static_cast<int>(page_desc.tile_x * logical_tile_size) -
                       static_cast<int>(border);
    const int base_y = static_cast<int>(page_desc.tile_y * logical_tile_size) -
                       static_cast<int>(border);
    for (std::uint32_t py = 0u; py < physical_tile_size; ++py) {
      const int gy = base_y + static_cast<int>(py);
      if (gy >= 0 && gy < face_h) {
        for (std::uint32_t px = 0u; px < physical_tile_size; ++px) {
          const int gx = base_x + static_cast<int>(px);
          if (gx >= 0 && gx < face_w) {
            write_pixel(px, py, read_texel_from_buf(*main_fd, gx, gy));
          } else {
            write_pixel(px, py,
                        resolve_texel(resolve_texel,
                                      static_cast<int>(page_desc.face_id),
                                      page_desc.ulog2, page_desc.vlog2, gx, gy, 0));
          }
        }
      } else {
        for (std::uint32_t px = 0u; px < physical_tile_size; ++px) {
          const int gx = base_x + static_cast<int>(px);
          write_pixel(px, py,
                      resolve_texel(resolve_texel,
                                    static_cast<int>(page_desc.face_id),
                                    page_desc.ulog2, page_desc.vlog2, gx, gy, 0));
        }
      }
    }
    if (!pack_ok && !need_prezero) {
      vt_fill_zero_tile(physical_tile_size, fmt, dst_bytes);
    }
  }
  return pack_ok;
#endif
}

void VtPtexHintCache::join() noexcept {
  if (coordinator.joinable()) {
    const auto t0 = std::chrono::steady_clock::now();
    coordinator.join();
    wait_ms = std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0).count();
  }
}

bool VtPtexHintCache::copy_if_ready(
    std::uint32_t page, std::span<std::uint8_t> dst) noexcept {
  lookups.fetch_add(1u, std::memory_order_relaxed);
  const auto it = std::lower_bound(
      tiles.begin(), tiles.end(), page,
      [](const Tile &tile, std::uint32_t id) { return tile.page < id; });
  if (it == tiles.end() || it->page != page ||
      it->bytes == 0u || it->bytes != dst.size()) {
    return false;
  }
  std::memcpy(dst.data(), data.get() + it->offset, it->bytes);
  hits.fetch_add(1u, std::memory_order_relaxed);
  return true;
}

using HintFile = std::unique_ptr<std::FILE, decltype(&std::fclose)>;
using HintHeader = std::array<std::uint32_t, 8u>;

void init_ptex_reuse(VirtualTextureCache::Impl &vt) noexcept {
  const auto *env = std::getenv("PSYCLES_VT_REUSE_MIB");
  if (!env || !*env) { return; }
  std::uint32_t mib{};
  const auto *end = env + std::strlen(env);
  const auto parsed = std::from_chars(env, end, mib);
  if (parsed.ec != std::errc{} || parsed.ptr != end || mib > 2048u) {
    LUISA_WARNING("PSYCLES_VT_REUSE_MIB expects 0..2048, ignoring invalid value.");
    return;
  }
  if (!mib) { return; }
  if (vt._options.enable_async_worker ||
      vt._options.prepack_mode != VirtualTexturePrepackMode::off ||
      vt.has_fatal_error() || vt._ptex_pages.empty() ||
      std::none_of(vt._sources.begin(), vt._sources.end(), [](const auto &s) {
        return s.is_ptex && !s.load_failed && s.ptex_format == VtTileFormat::rgba8;
      })) {
    LUISA_INFO("PSYCLES_VT_REUSE_MIB skipped (requires synchronous RGBA8 Ptex without prepack).");
    return;
  }
  using Cache = VtPtexReuseCache;
  const auto bytes = static_cast<std::size_t>(mib) << 20u;
  const auto tile_bytes = vt_tile_format_bytes(vt._physical_tile_size, VtTileFormat::rgba8);
  const auto set_bytes = sizeof(Cache::Set) + Cache::ways * tile_bytes;
  const auto sets = std::min((bytes - sizeof(Cache)) / set_bytes,
                             1u + (vt._ptex_pages.size() - 1u) / Cache::ways);
  if (!sets || !tile_bytes) {
    LUISA_WARNING("PSYCLES_VT_REUSE_MIB too small for one set, using demand packing.");
    return;
  }
  try {
    auto cache = std::make_unique<Cache>();
    cache->set_count = sets;
    cache->tile_bytes = tile_bytes;
    cache->allocated_bytes = sizeof(Cache) + sets * set_bytes;
    cache->sets = std::make_unique<Cache::Set[]>(sets);
    // Only successful packs publish a tag. No need to fault in unused slots.
    cache->data.reset(new std::uint8_t[sets * Cache::ways * tile_bytes]);
    vt._stats.host_allocated_vt_bytes += cache->allocated_bytes;
    vt._ptex_reuse = std::move(cache);
  } catch (...) {
    LUISA_WARNING("PSYCLES_VT_REUSE_MIB allocation failed, using demand packing.");
  }
}

// Header followed by strictly increasing global page IDs. No pixels or page
// descriptions come from disk. Even a stale hint only selects current pages.
static HintHeader hint_header(const VirtualTextureCache::Impl &vt,
                              std::uint32_t page_count, std::uint32_t count) noexcept {
  return {0x48545650u, 1u, page_count,
          vt._physical_tile_size, vt._logical_tile_size, vt._tile_border,
          static_cast<std::uint32_t>(vt._options.mip_mode), count};
}

static HintFile open_hint_file(const char *file, bool create) {
  const std::filesystem::path path{file};
  std::FILE *fp = nullptr;
  if (path.is_absolute() && (create || std::filesystem::is_regular_file(path))) {
#ifdef _WIN32
    static_cast<void>(_wfopen_s(&fp, path.c_str(), create ? L"wbx" : L"rb"));
#else
    fp = std::fopen(path.c_str(), create ? "wbx" : "rb");
#endif
  }
  return HintFile{fp, &std::fclose};
}

bool save_ptex_hints(const VirtualTextureCache::Impl &vt, const char *file) noexcept {
  try {
    if (vt.has_fatal_error() || vt._pages.size() != vt._page_ever_loaded.size()) {
      return false;
    }
    std::vector<std::uint32_t> ids;
    for (std::size_t i = 0; i < vt._page_ever_loaded.size(); ++i) {
      if (vt._page_ever_loaded[i] && vt._pages[i].is_ptex) {
        ids.push_back(static_cast<std::uint32_t>(i));
        if (ids.size() == VtPtexHintCache::max_pages) {
          break;
        }
      }
    }
    if (ids.empty()) {
      return false;
    }
    auto fp = open_hint_file(file, true);
    if (!fp) {
      return false;
    }
    const auto header = hint_header(vt, static_cast<std::uint32_t>(vt._pages.size()),
                                    static_cast<std::uint32_t>(ids.size()));
    if (std::fwrite(header.data(), sizeof(header[0]), header.size(), fp.get()) != header.size() ||
        std::fwrite(ids.data(), sizeof(ids[0]), ids.size(), fp.get()) != ids.size() ||
        std::fclose(fp.release()) != 0) {
      return false;
    }
    LUISA_INFO("PSYCLES_VT_HINTS_OUT pages={} file={}", ids.size(), file);
    return true;
  } catch (...) {
    return false;
  }
}

static void pack_ptex_hints(VirtualTextureCache::Impl &vt, VtPtexHintCache &hints) noexcept {
  const auto t0 = std::chrono::steady_clock::now();
  std::atomic<std::size_t> next{};
  auto pack = [&]() noexcept {
    for (;;) {
      const auto i = next.fetch_add(1u, std::memory_order_relaxed);
      if (i >= hints.tiles.size()) {
        return;
      }
      auto &tile = hints.tiles[i];
      const auto &pm = vt._pages[tile.page];
      if (!vt_pack_ptex_page(
              vt._ptex_ctx, vt._ptex_source_paths, vt._ptex_pages[pm.ptex_page_index],
              vt._ptex_shelf_slots, vt._physical_tile_size, vt._logical_tile_size,
              vt._tile_border, pm.format,
              {hints.data.get() + tile.offset, tile.bytes}, nullptr, nullptr)) {
        tile.bytes = 0u;
      }
    }
  };
  // Do not take the global parallel_for submit lock during geometry setup.
  // The coordinator also packs pages and joins its private team before return.
  const auto limit = std::min<std::size_t>(
      hints.tiles.size(), std::clamp(std::thread::hardware_concurrency() / 3u, 1u, 8u));
  {
    std::vector<std::jthread> team;
    try {
      for (std::size_t i = 1; i < limit; ++i) {
        team.emplace_back(pack);
      }
    } catch (...) {
      // Continue with the workers successfully started.
    }
    hints.workers = team.size() + 1u;
    pack();
  }
  for (const auto &tile : hints.tiles) {
    hints.packed_pages += tile.bytes != 0u;
  }
  hints.work_ms = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0).count();
}

bool start_ptex_hints(VirtualTextureCache::Impl &vt, const char *file) noexcept {
  try {
    if (vt._options.enable_async_worker || vt._prepack_cache || !vt._has_ptex_images ||
        vt._options.prepack_mode != VirtualTexturePrepackMode::off ||
        vt.has_fatal_error()) {
      return false;
    }
    auto fp = open_hint_file(file, false);
    HintHeader header{};
    if (!fp || std::fread(header.data(), sizeof(header[0]), header.size(), fp.get()) != header.size()) {
      return false;
    }
    // Other images can grow or shrink without invalidating a Ptex request.
    // Check both extents and the layout. IDs only schedule speculative CPU
    // packing. All tile addresses and texels come from the live page table.
    const auto recorded_pages = header[2];
    const auto count = header.back();
    if (!count || count > VtPtexHintCache::max_pages || count > recorded_pages ||
        count > vt._pages.size() || header != hint_header(vt, recorded_pages, count)) {
      return false;
    }
    std::vector<std::uint32_t> ids(count);
    if (std::fread(ids.data(), sizeof(ids[0]), ids.size(), fp.get()) != ids.size() ||
        std::fgetc(fp.get()) != EOF || std::ferror(fp.get())) {
      return false;
    }
    auto cache = std::make_unique<VtPrepackedPageCache>();
    cache->ptex_hints = std::make_unique<VtPtexHintCache>();
    auto &hints = *cache->ptex_hints;
    hints.requested_pages = ids.size();
    hints.tiles.reserve(ids.size());
    const auto index_bytes = hints.tiles.capacity() * sizeof(VtPtexHintCache::Tile);
    std::size_t bytes = 0u;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      const auto id = ids[i];
      if (id >= recorded_pages || id >= vt._pages.size() || (i && id <= ids[i - 1u])) {
        return false;
      }
      const auto &pm = vt._pages[id];
      if (!pm.is_ptex || pm.ptex_page_index >= vt._ptex_pages.size() ||
          pm.pool_index >= vt._pools.size() ||
          (pm.format != VtTileFormat::rgba8 && pm.format != VtTileFormat::float4)) {
        continue;
      }
      const auto &pool = vt._pools[pm.pool_index].config;
      if (pool.format != pm.format || !pool.tile_bytes ||
          pool.tile_bytes != vt_tile_format_bytes(vt._physical_tile_size, pm.format) ||
          index_bytes + bytes + pool.tile_bytes > VtPtexHintCache::budget_bytes) {
        continue;
      }
      hints.tiles.push_back({id, static_cast<std::uint32_t>(bytes), pool.tile_bytes});
      bytes += pool.tile_bytes;
    }
    if (!bytes) {
      return false;
    }
    hints.data.reset(new std::uint8_t[bytes]);
    hints.allocated_bytes = index_bytes + bytes;
    hints.coordinator = std::jthread([&vt, &hints] { pack_ptex_hints(vt, hints); });
    vt._stats.host_allocated_vt_bytes += hints.allocated_bytes;
    vt._prepack_cache = std::move(cache);
    return true;
  } catch (...) {
    return false;
  }
}

} // namespace psycles::render::detail
