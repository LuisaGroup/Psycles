#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/device_execution.h>
#include "virtual_texture_cache.h"
#include "detail/cache_queue_trace.h"
#include "detail/virtual_texture_cache_detail.h"
#include "detail/virtual_texture_residency.h"
#include "ooc_accel_cache.h"

#include "cycles_texture_sampling.h"
#include "path_tracer_image_decode.h"
#include "cycles_shader_identity.h"
#include "path_tracer_internal.h"
#include "virtual_texture_cache_bc.h"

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

namespace psycles::luisa_backend::detail {
namespace {
using namespace luisa::compute;

// Warp-coalesced global atomic increment: active lanes hitting the same key
// merge their increments into one atomic. Coherent warps take the equal-key
// fast path; otherwise up to four distinct keys per warp are peeled and
// aggregated before any remaining lanes fall back to individual atomics.
// `warp_size` is host-computed so scalar (CPU) devices never execute warp ops.
void warp_aggregated_increment(
    const Expr<Buffer<luisa::uint>> &buffer,
    const Expr<luisa::uint> &key,
    std::uint32_t warp_size) noexcept {
  if (warp_size <= 1u) {
    static_cast<void>(buffer.atomic(key).fetch_add(1u));
    return;
  }
  $if (warp_active_all_equal(key)) {
    const auto total = warp_active_count_bits(true);
    $if (warp_is_first_active_lane()) {
      static_cast<void>(buffer.atomic(key).fetch_add(total));
    };
  } $else {
    Bool remaining = true;
    for (std::uint32_t round = 0u; round < 4u; ++round) {
      $if (remaining) {
        const auto peer_key = warp_read_first_active_lane(key);
        const auto match = key == peer_key;
        const auto group_total = warp_active_count_bits(match);
        $if (match & warp_is_first_active_lane()) {
          static_cast<void>(buffer.atomic(peer_key).fetch_add(group_total));
        };
        remaining = remaining & (!match);
      };
    }
    $if (remaining) {
      static_cast<void>(buffer.atomic(key).fetch_add(1u));
    };
  };
}

[[nodiscard]] std::uint32_t atlas_axis_limit(bool high_precision, std::uint32_t side) noexcept {
  return std::max((high_precision ? 4096u : 8192u) / side, 1u);
}

void collect_block_image_ids(
    const compiler::cycles_svm::SvmBlockIr &block,
    std::span<const std::uint32_t> words,
    std::span<const compiler::cycles_svm::ImageBinding> images,
    std::set<contract::ImageId> &out_ids) {
  namespace abi = compiler::cycles_svm;
  for (const auto &op : block) {
    if (op.is_conditional) {
      collect_block_image_ids(op.children, words, images, out_ids);
      continue;
    }
    const auto opcode = op.instruction.opcode;
    if (opcode == abi::NODE_TEX_IMAGE ||
        opcode == abi::NODE_TEX_IMAGE_DERIVATIVE ||
        opcode == abi::NODE_TEX_IMAGE_BOX ||
        opcode == abi::NODE_TEX_IMAGE_BOX_DERIVATIVE ||
        opcode == abi::NODE_TEX_ENVIRONMENT ||
        opcode == abi::NODE_TEX_ENVIRONMENT_DERIVATIVE) {
      const auto offset = op.instruction.payload_offset;
      if (offset < words.size()) {
        const auto binding_id = words[offset];
        if (binding_id < images.size() && !images[binding_id].nishita) {
          out_ids.insert(contract::ImageId{images[binding_id].resource_id});
        }
      }
    }
  }
}

[[nodiscard]] constexpr std::uint32_t max_staging_pages(bool high_precision) noexcept {
  return high_precision ? 128u : 512u;
}

[[nodiscard]] constexpr std::size_t upload_chunks(
    std::size_t capacity, std::size_t staging) noexcept {
  const auto n = std::max<std::size_t>(1u, staging);
  return std::clamp<std::size_t>((capacity + n - 1u) / n, 1u, 4u);
}

void init_pool_geometry(
    luisa::compute::Device &device,
    VirtualTextureCache::Impl::PoolConfig &pool,
    std::uint32_t tile_size,
    std::uint32_t capacity,
    std::uint32_t total_pages,
    std::uint32_t &next_bindless_slot) {
  pool.capacity = capacity;
  pool.eviction_possible = (capacity < total_pages);
  if (capacity == 0u) {
    return;
  }
  const auto max_tiles_axis = atlas_axis_limit(pool.is_high_precision, tile_size);
  const std::uint32_t max_tiles_per_atlas = max_tiles_axis * max_tiles_axis;

  const std::uint32_t num_atlases =
      (capacity + max_tiles_per_atlas - 1u) / max_tiles_per_atlas;
  if (num_atlases == 1u) {
    const auto tiles_x = vt_atlas_columns(capacity, max_tiles_axis);
    const auto tiles_y = (capacity + tiles_x - 1u) / tiles_x;
    pool.atlas_tiles_x = tiles_x;
    pool.atlas_tiles_x_log2 = static_cast<std::uint32_t>(std::countr_zero(tiles_x));
    pool.atlas_tiles_x_mask = tiles_x - 1u;
    pool.full_atlas_tiles_y = tiles_y;
    pool.last_atlas_tiles_y = tiles_y;
    pool.slots_per_atlas = tiles_x * tiles_y;
    pool.slots_per_atlas_log2 = 31u;
    pool.slots_per_atlas_mask = 0xffffffffu;
  } else {
    pool.atlas_tiles_x = max_tiles_axis;
    pool.atlas_tiles_x_log2 =
        static_cast<std::uint32_t>(std::countr_zero(max_tiles_axis));
    pool.atlas_tiles_x_mask = max_tiles_axis - 1u;
    pool.full_atlas_tiles_y = max_tiles_axis;
    const auto rem_slots = capacity - (num_atlases - 1u) * max_tiles_per_atlas;
    pool.last_atlas_tiles_y = std::clamp(
        (rem_slots + max_tiles_axis - 1u) / max_tiles_axis, 1u, max_tiles_axis);
    pool.slots_per_atlas = max_tiles_per_atlas;
    pool.slots_per_atlas_log2 =
        static_cast<std::uint32_t>(std::countr_zero(max_tiles_per_atlas));
    pool.slots_per_atlas_mask = max_tiles_per_atlas - 1u;
  }

  pool.bindless_base = next_bindless_slot;
  next_bindless_slot += num_atlases * 2u;
  const auto storage = pool.atlas_storage;
  pool.atlases.reserve(num_atlases);
  pool.atlas_widths.reserve(num_atlases);
  pool.atlas_heights.reserve(num_atlases);
  for (std::uint32_t a = 0u; a < num_atlases; ++a) {
    const std::uint32_t ty = (a + 1u == num_atlases) ? pool.last_atlas_tiles_y
                                                     : pool.full_atlas_tiles_y;
    const std::uint32_t pw = pool.atlas_tiles_x * tile_size;
    const std::uint32_t ph = ty * tile_size;
    pool.atlases.emplace_back(device.create_image<float>(storage, pw, ph));
    pool.atlas_widths.push_back(pw);
    pool.atlas_heights.push_back(ph);
  }
  pool.full_inv_w = 1.0f / static_cast<float>(pool.atlas_tiles_x * tile_size);
  pool.full_inv_h =
      1.0f / static_cast<float>(pool.full_atlas_tiles_y * tile_size);
  pool.last_inv_h =
      1.0f / static_cast<float>(pool.last_atlas_tiles_y * tile_size);

  pool.staging_capacity = std::min(capacity, max_staging_pages(pool.is_high_precision));
  pool.chunks_per_batch_slot = upload_chunks(capacity, pool.staging_capacity);
}

[[nodiscard]] VtPoolConfigGpu make_pool_config_gpu(
    const VirtualTextureCache::Impl::PoolConfig &pool) noexcept {
  return VtPoolConfigGpu{
      .num_atlases = static_cast<luisa::uint>(pool.atlases.size()),
      .atlas_tiles_x_log2 = pool.atlas_tiles_x_log2,
      .atlas_tiles_x_mask = pool.atlas_tiles_x_mask,
      .slots_per_atlas_log2 = pool.slots_per_atlas_log2,
      .slots_per_atlas_mask = pool.slots_per_atlas_mask,
      .bindless_base = pool.bindless_base,
      .epoch_offset = pool.epoch_offset,
      .channel_swizzle = static_cast<luisa::uint>(pool.swizzle),
      .full_inv_w = pool.full_inv_w,
      .full_inv_h = pool.full_inv_h,
      .last_inv_h = pool.last_inv_h,
      .pad1 = 0u};
}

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
  const bool iso_mips = luisa_texture_mip_mode_uses_mipmaps(mip_mode);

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

} // namespace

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

namespace {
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
      vt._options.prepack_mode != LuisaVirtualTexturePrepackMode::off ||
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
HintHeader hint_header(const VirtualTextureCache::Impl &vt,
                       std::uint32_t count) noexcept {
  return {0x48545650u, 1u, static_cast<std::uint32_t>(vt._pages.size()),
          vt._physical_tile_size, vt._logical_tile_size, vt._tile_border,
          static_cast<std::uint32_t>(vt._options.mip_mode), count};
}

HintFile open_hint_file(const char *file, bool create) {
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
    const auto header = hint_header(vt, static_cast<std::uint32_t>(ids.size()));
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

void pack_ptex_hints(VirtualTextureCache::Impl &vt, VtPtexHintCache &hints) noexcept {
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
        vt._options.prepack_mode != LuisaVirtualTexturePrepackMode::off ||
        vt.has_fatal_error()) {
      return false;
    }
    auto fp = open_hint_file(file, false);
    HintHeader header{};
    if (!fp || std::fread(header.data(), sizeof(header[0]), header.size(), fp.get()) != header.size() ||
        !header.back() || header.back() > VtPtexHintCache::max_pages ||
        header.back() > vt._pages.size() || header != hint_header(vt, header.back())) {
      return false;
    }
    std::vector<std::uint32_t> ids(header.back());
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
      if (id >= vt._pages.size() || (i && id <= ids[i - 1u])) {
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
} // namespace

void vt_init_pool_geometry(
    luisa::compute::Device &device,
    VirtualTextureCache::Impl::PoolConfig &pool,
    std::uint32_t tile_size,
    std::uint32_t capacity,
    std::uint32_t total_pages,
    std::uint32_t &next_bindless_slot) {
  init_pool_geometry(device, pool, tile_size, capacity, total_pages, next_bindless_slot);
}

VtPoolConfigGpu vt_make_pool_config_gpu(
    const VirtualTextureCache::Impl::PoolConfig &pool) noexcept {
  return make_pool_config_gpu(pool);
}

namespace {

class VtWavefrontExtensionHandler final
    : public luisa::compute::coro::WavefrontCoroSchedulerExtensionHandler {

public:
  using CollectShader = VirtualTextureCache::Impl::CollectShaderEntry;

private:
  CacheQueueTrace _queue_trace;
  std::shared_ptr<VirtualTextureCache> _cache;
  bool _use_fast_field_read{false};
  std::uint32_t _field_index{0u};
  coro::CoroFrameStorageLayout _layout{};
  bool _soa{true};
  const luisa::compute::CoroFrameDesc *_frame_desc{nullptr};
  const coro::CoroSlotAccess *_page_binding{nullptr};
  luisa::vector<size_t> _reconstruct_fields;
  luisa::compute::Shader1D<luisa::compute::ByteBuffer,
                           luisa::compute::Buffer<luisa::uint>,
                           luisa::compute::Buffer<luisa::uint>,
                           luisa::uint, luisa::uint>
      _fallback_collect_shader;
  const luisa::compute::Shader1D<luisa::compute::ByteBuffer,
                                 luisa::compute::Buffer<luisa::uint>,
                                 luisa::compute::Buffer<luisa::uint>,
                                 luisa::uint, luisa::uint>
      *_cached_shader{nullptr};
  const VirtualTextureCache::FilterReadyShader *_cached_filter_shader{nullptr};
  bool _defer_service{true};

public:
  VtWavefrontExtensionHandler(
      std::shared_ptr<VirtualTextureCache> cache,
      bool use_fast_field_read,
      std::uint32_t field_index,
      const coro::CoroFrameStorageLayout &layout,
      bool soa,
      const luisa::compute::CoroFrameDesc *frame_desc,
      const coro::CoroSlotAccess *page_binding,
      luisa::vector<size_t> reconstruct_fields,
      luisa::compute::Shader1D<luisa::compute::ByteBuffer,
                               luisa::compute::Buffer<luisa::uint>,
                               luisa::compute::Buffer<luisa::uint>,
                               luisa::uint, luisa::uint>
          fallback_collect_shader,
      const luisa::compute::Shader1D<luisa::compute::ByteBuffer,
                                     luisa::compute::Buffer<luisa::uint>,
                                     luisa::compute::Buffer<luisa::uint>,
                                     luisa::uint, luisa::uint> *cached_shader,
      const VirtualTextureCache::FilterReadyShader *cached_filter_shader)
      : _cache{std::move(cache)},
        _use_fast_field_read{use_fast_field_read},
        _field_index{field_index},
        _layout{layout},
        _soa{soa},
        _frame_desc{frame_desc},
        _page_binding{page_binding},
        _reconstruct_fields{std::move(reconstruct_fields)},
        _fallback_collect_shader{std::move(fallback_collect_shader)},
        _cached_shader{cached_shader},
        _cached_filter_shader{cached_filter_shader} {
    // In staged mode a deferred VT producer also blocks other deferred
    // handlers, including instance faults. Test early synchronous service
    // without changing page contents, residency or the asynchronous path.
    if (const auto *value = std::getenv("PSYCLES_VT_EARLY_SERVICE");
        value && std::string_view{value} == "1" && _cache && !_cache->async_worker_enabled()) {
      _defer_service = false;
    }
    static_cast<void>(_use_fast_field_read);
    static_cast<void>(_field_index);
    static_cast<void>(_layout);
    static_cast<void>(_soa);
    static_cast<void>(_frame_desc);
    static_cast<void>(_page_binding);
    static_cast<void>(_reconstruct_fields);
  }

  [[nodiscard]] luisa::string_view name() const noexcept override {
    return vt_extension_schema;
  }

  [[nodiscard]] luisa::compute::coro::WavefrontCoroExtensionExecution
  execution() const noexcept override {
    return (_cache && _cache->async_worker_enabled())
               ? coro::WavefrontCoroExtensionExecution::blocking_async
               : coro::WavefrontCoroExtensionExecution::stage;
  }

  [[nodiscard]] luisa::string_view async_domain() const noexcept override {
    return vt_extension_schema;
  }

  [[nodiscard]] luisa::uint max_async_in_flight_batches() const noexcept override {
    return _cache ? _cache->async_batch_slots() : 1u;
  }

  [[nodiscard]] luisa::uint
  current_async_in_flight_limit() const noexcept override {
    return _cache ? _cache->current_async_in_flight_limit() : 1u;
  }

  void on_async_scheduler_progress(
      const coro::WavefrontCoroSchedulerSnapshot &snapshot,
      bool waiting_for_progress) noexcept override;

  [[nodiscard]] bool defer_while_other_queues_nonempty() const noexcept override {
    return _defer_service;
  }

  [[nodiscard]] bool prefer_deferred_entry_drain() const noexcept override {
    return _cache && _cache->prefer_deferred_entry_drain();
  }

  [[nodiscard]] bool supports_command_list() const noexcept override {
    return true;
  }

  [[nodiscard]] bool supports_filtered_advance() const noexcept override {
    return _cache && _cache->filtered_advance_enabled() &&
           _cache->has_virtual_images() && _cached_filter_shader != nullptr;
  }

  void encode_advance_filter(
      const coro::WavefrontCoroAdvanceFilterContext &ctx) noexcept override {
    if (_cache && _cached_filter_shader != nullptr) {
      _cache->encode_wavefront_filter_ready(ctx, *_cached_filter_shader);
    }
  }

  [[nodiscard]] const luisa::compute::Shader1D<
      luisa::compute::ByteBuffer, luisa::compute::Buffer<luisa::uint>,
      luisa::compute::Buffer<luisa::uint>, luisa::uint, luisa::uint> &
  collect_shader() const noexcept {
    return _cached_shader != nullptr ? *_cached_shader
                                     : _fallback_collect_shader;
  }

  [[nodiscard]] bool submit_async(
      const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept override;
  [[nodiscard]] coro::WavefrontCoroAsyncPollResult
  poll_async() noexcept override;
  [[nodiscard]] bool poll_async_ready(
      coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override;
  void wait_async() noexcept override;
  [[nodiscard]] bool wait_async_any(
      coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept override;
  void publish_async(
      const coro::WavefrontCoroAsyncPublishContext &ctx) noexcept override;

  void dispatch(const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept override;
};

} // namespace

std::set<contract::ImageId> collect_shader_routine_image_ids(
    const compiler::cycles_svm::CompiledShaderTable &compilation,
    std::span<const std::uint32_t> shader_indices,
    compiler::cycles_svm::ShaderType routine_type) {
  std::set<contract::ImageId> result;
  if (compilation.images.empty()) {
    return result;
  }
  const auto add_all = [&] {
    for (const auto &img : compilation.images) {
      if (!img.nishita) {
        result.insert(contract::ImageId{img.resource_id});
      }
    }
  };
  if (!compilation.table.ir.valid) {
    add_all();
    return result;
  }
  const auto &shaders = compilation.table.ir.shaders;
  const std::span<const std::uint32_t> words{compilation.table.words};
  for (const auto idx : shader_indices) {
    if (idx >= shaders.size()) {
      continue;
    }
    const auto &block = shaders[idx].routine_for(routine_type);
    if (!block.empty()) {
      collect_block_image_ids(block, words, compilation.images, result);
    }
  }
  return result;
}

std::set<contract::ImageId> world_surface_image_ids(const LuisaSceneData &scene) {
  if (!scene.world_surface || !scene.cycles_svm ||
      scene.world_surface->cycles_shader_index == cycles_shader_identity::invalid_index) {
    return {};
  }
  const std::array<std::uint32_t, 1u> shaders{scene.world_surface->cycles_shader_index};
  return collect_shader_routine_image_ids(scene.cycles_svm->compilation, shaders,
                                          compiler::cycles_svm::SHADER_TYPE_SURFACE);
}

TemporaryDirectTextureScope::TemporaryDirectTextureScope(
    std::shared_ptr<LuisaSceneData> scene,
    Stream &stream,
    const std::set<contract::ImageId> &image_ids)
    : _scene{std::move(scene)} {
  if (!_scene || !_scene->virtual_texture_cache || image_ids.empty()) {
    return;
  }
  _scene->virtual_texture_cache->populate_temporary_direct_textures(
      *_scene, stream, image_ids, _temp_images, _rebound_slots);
  _active = !_rebound_slots.empty();
}

TemporaryDirectTextureScope::TemporaryDirectTextureScope(
    TemporaryDirectTextureScope &&other) noexcept
    : _scene{std::move(other._scene)},
      _temp_images{std::move(other._temp_images)},
      _rebound_slots{std::move(other._rebound_slots)},
      _active{std::exchange(other._active, false)} {}

TemporaryDirectTextureScope &
TemporaryDirectTextureScope::operator=(TemporaryDirectTextureScope &&other) noexcept {
  if (this != &other) {
    release();
    _scene = std::move(other._scene);
    _temp_images = std::move(other._temp_images);
    _rebound_slots = std::move(other._rebound_slots);
    _active = std::exchange(other._active, false);
  }
  return *this;
}

TemporaryDirectTextureScope::~TemporaryDirectTextureScope() noexcept { release(); }

void TemporaryDirectTextureScope::release() noexcept {
  if (!_active || !_scene) {
    _temp_images.clear();
    _rebound_slots.clear();
    _active = false;
    return;
  }
  if (!_rebound_slots.empty() && !_scene->images.empty()) {
    const auto &dummy = _scene->images.front();
    for (const auto slot : _rebound_slots) {
      _scene->texture_heap.emplace_on_update(
          slot, dummy, Sampler::linear_point_repeat());
    }
    auto stream = _scene->device.create_stream();
    stream << _scene->texture_heap.update() << synchronize();
  }
  _rebound_slots.clear();
  _temp_images.clear();
  _active = false;
}

bool VirtualTextureCache::Impl::CollectShaderKey::operator==(
    const CollectShaderKey &other) const noexcept {
  return soa == other.soa && single_field == other.single_field &&
         field_index == other.field_index && layout_hash == other.layout_hash &&
         frame_desc == other.frame_desc &&
         boundary_index == other.boundary_index;
}

namespace {

using namespace luisa::compute;

using VtUploadByte4Shader =
    Shader3D<Image<float>, Buffer<luisa::uint>, Buffer<luisa::uint4>,
             luisa::uint, luisa::uint>;
using VtUploadFloat4Shader =
    Shader3D<Image<float>, ByteBuffer, Buffer<luisa::uint4>, luisa::uint,
             luisa::uint>;

// Shared upload-kernel factories used by both VirtualTextureCache and
// DirectPtexStore. `enable_cache` stays enabled (the default) so identical
// kernels compiled under the Ptex cost-model name hit Luisa's shader cache.
[[nodiscard]] VtUploadByte4Shader compile_vt_upload_byte4_shader(
    Device &device, std::string_view kernel_name) {
  return device.compile<3>(
      [](ImageVar<float> atlas, BufferVar<luisa::uint> staging,
         BufferVar<luisa::uint4> meta, UInt meta_offset,
         UInt tile_size) noexcept {
        set_block_size(16u, 16u, 1u);
        const auto coord = dispatch_id();
        const auto m = meta.read(meta_offset + coord.z);
        const auto texel_idx =
            (m.x * tile_size + coord.y) * tile_size + coord.x;
        const auto packed = staging.read(texel_idx);
        constexpr float inv255 = 1.0f / 255.0f;
        const auto rgba = make_float4(
            cast<float>(packed & 0xffu) * inv255,
            cast<float>((packed >> 8u) & 0xffu) * inv255,
            cast<float>((packed >> 16u) & 0xffu) * inv255,
            cast<float>((packed >> 24u) & 0xffu) * inv255);
        atlas.write(make_uint2(m.y + coord.x, m.z + coord.y), rgba);
      },
      make_cost_model_option(device, kernel_name));
}

[[nodiscard]] VtUploadFloat4Shader compile_vt_upload_float4_shader(
    Device &device, std::string_view kernel_name) {
  return device.compile<3>(
      [](ImageVar<float> atlas, ByteBufferVar staging,
         BufferVar<luisa::uint4> meta, UInt meta_offset,
         UInt tile_size) noexcept {
        set_block_size(16u, 16u, 1u);
        const auto coord = dispatch_id();
        const auto m = meta.read(meta_offset + coord.z);
        const auto texel_idx =
            (m.x * tile_size + coord.y) * tile_size + coord.x;
        const auto rgba = staging.read<luisa::float4>(texel_idx * 16u);
        atlas.write(make_uint2(m.y + coord.x, m.z + coord.y), rgba);
      },
      make_cost_model_option(device, kernel_name));
}

} // namespace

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

bool VirtualTextureCache::storage_pending() const noexcept {
  return _impl->_pending_storage != nullptr;
}

std::uint64_t VirtualTextureCache::storage_reserve_bytes(const StageLifetimeLedger &ledger) const {
  if (!storage_pending()) return 0u;
  const auto t = query_planner_budget_telemetry(_impl->_device);
  const auto live = compute_steady_local_ceiling(t);
  auto room = std::min(live.live_headroom_bytes,
                       t.runtime_free_bytes.value_or(UINT64_MAX));
  room = saturating_sub_u64(room, ledger.post_blas_peak_reserve_bytes());
  if (t.stale || (!t.local_usage_bytes && !t.runtime_free_bytes)) room = 0u;
  return vt_admission_reserve(_impl->_pending_storage->demand, room);
}

void VirtualTextureCache::commit_storage(Stream &stream, const StageLifetimeLedger &ledger) {
  auto copy = ledger;
  commit_storage(stream, copy, nullptr);
}

void VirtualTextureCache::commit_storage(Stream &stream, StageLifetimeLedger &ledger,
                                         FrameResidency *frame) {
  if (storage_pending()) _impl->commit_storage(stream, ledger, frame);
}

std::shared_ptr<VirtualTextureCache> VirtualTextureCache::create(
    Device &device,
    Stream &stream,
    const LuisaVirtualTextureCacheOptions &options,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    const compiler::cycles_svm::CompiledShaderTable *compilation,
    const RenderTuningConfig &tuning,
    std::vector<std::string> *diagnostics, bool defer_automatic_storage) {
  return std::make_shared<VirtualTextureCache>(
      device, stream, options, probed_images, svm_image_handles,
      svm_image_bindings, compilation, tuning, diagnostics, defer_automatic_storage);
}

VirtualTextureCache::Impl::Impl(
    Device device,
    Stream &stream,
    const LuisaVirtualTextureCacheOptions &options,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    const compiler::cycles_svm::CompiledShaderTable *compilation,
    const RenderTuningConfig &tuning,
    std::vector<std::string> *diagnostics, bool defer_automatic_storage)
    : _device{std::move(device)},
      _options{options},
      _tuning{tuning},
      _physical_tile_size{valid_luisa_virtual_texture_tile_size(options.physical_tile_size)
                              ? options.physical_tile_size
                              : 64u},
      _tile_border{vt_border_size},
      _logical_tile_size{_physical_tile_size - 2u * vt_border_size},
      _warp_size{static_cast<std::uint32_t>(_device.compute_warp_size())},
      _upload_event{_device.create_event()},
      _pinned_ext{_device.extension<PinnedMemoryExt>()} {
  using InitClock = std::chrono::steady_clock;
  const auto init_start = InitClock::now();
  const auto init_ms = [](InitClock::time_point begin, InitClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
  };
  const auto init_enabled = [](const char *key) {
    const auto *value = std::getenv(key);
    return value && std::string_view{value} == "1";
  };
  const bool parallel_probe = init_enabled("PSYCLES_PARALLEL_COMPILE");
  const bool profile_init = parallel_probe || init_enabled("PSYCLES_VRAM_TRACE");
  double probe_ms = 0.0, layout_ms = 0.0;
  const auto capabilities = execution_policy(_device).properties;
  _timeline_active = capabilities.timeline_active;
  const bool supports_batch_copy = capabilities.batch_copy_cmd;
  _compression_mode = _options.compression_mode;
  if (_compression_mode != LuisaVirtualTextureCompressionMode::off &&
      !supports_batch_copy) {
    LUISA_WARNING(
        "VT compression={} requires batch_copy_cmd; falling back to off.",
        luisa_virtual_texture_compression_mode_name(_compression_mode));
    _compression_mode = LuisaVirtualTextureCompressionMode::off;
  }
  _filtered_advance_enabled = _tuning.vt_filtered_advance;
  // Each probe opens and releases its own texture. Only immutable input and
  // disjoint results cross threads. Publish failures and source IDs in the
  // original sequence, before the serial page layout assigns any offsets.
  struct Probe {
    PtexProbedMetadata metadata{};
    std::string error;
    bool ok{};
  };
  constexpr auto probe_limit = PreparedStorage::probe_limit;
  std::vector<Probe> probes;
  if (parallel_probe) {
    const auto begin = InitClock::now();
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < probed_images.size(); ++i) {
      if (probed_images[i].is_ptex) { indices.push_back(i); }
    }
    probes.resize(indices.size());
    psycles::parallel_for(indices.size(), [&](std::size_t n) {
      auto &p = probes[n];
      p.ok = vt_probe_ptex_metadata(probed_images[indices[n]].source_path,
                                    p.metadata, &p.error);
    }, probe_limit);
    probe_ms = init_ms(begin, InitClock::now());
  }
  std::size_t probe_count = 0u;
  _sources.reserve(probed_images.size());
  for (std::size_t i = 0u; i < probed_images.size(); ++i) {
    const auto &src = probed_images[i];
    _id_to_source.emplace(src.id.value, static_cast<std::uint32_t>(i));
    SourceImageEntry entry;
    entry.id = src.id;
    entry.name = src.name;
    entry.encoded_data = src.encoded_data;
    entry.alpha_type = src.alpha_type;
    entry.color_space = src.color_space;
    entry.width = src.probed.width;
    entry.height = src.probed.height;
    entry.texture_limit = src.texture_limit;
    entry.storage = src.probed.storage;
    entry.probed_info = src.probed;
    if (entry.probed_info.channels == 0u) {
      entry.probed_info.channels = 4u;
    }
    if (entry.probed_info.bit_depth == 0u) {
      entry.probed_info.is_floating_point =
          (entry.storage == io::DecodedImageStorage::float32);
      entry.probed_info.bit_depth =
          entry.probed_info.is_floating_point ? 32u : 8u;
    }
    entry.load_failed = src.load_failed;
    entry.force_direct = src.force_direct;
    entry.source_path = src.source_path;
    entry.is_ptex = src.is_ptex;
    if (entry.is_ptex) {
      entry.min_resident_mip = 0u;
      Probe serial;
      if (!parallel_probe) {
        const auto begin = profile_init ? InitClock::now() : InitClock::time_point{};
        serial.ok = vt_probe_ptex_metadata(entry.source_path, serial.metadata, &serial.error);
        if (profile_init) { probe_ms += init_ms(begin, InitClock::now()); }
      }
      const auto &result = parallel_probe ? probes[probe_count] : serial;
      ++probe_count;
      const auto &pm = result.metadata;
      const bool was_failed = entry.load_failed;
      if (!result.ok) {
        entry.load_failed = true;
        const std::string msg =
            "VirtualTextureCache: Ptex probe failed for '" +
            entry.source_path + "': " + result.error;
        LUISA_WARNING("{}", msg);
        if (!was_failed) {
          if (diagnostics != nullptr) {
            diagnostics->push_back(msg);
          }
          record_fatal_error(msg);
        }
      } else {
        entry.ptex_face_count = pm.face_count;
        entry.ptex_u_border_mode = pm.u_border_mode;
        entry.ptex_v_border_mode = pm.v_border_mode;
        entry.ptex_format = pm.format;
        entry.storage = pm.storage;
        entry.probed_info.storage = pm.storage;
        entry.probed_info.channels = pm.channels;
        entry.probed_info.bit_depth = pm.bit_depth;
        entry.probed_info.is_floating_point = pm.is_floating_point;
        entry.probed_info.has_alpha = pm.has_alpha;
      }
    }
#if defined(PSYCLES_WITH_OPENIMAGEIO)
    // Eligibility is immutable for this layout. In particular a preflight
    // pass must not change the representation of a compressed slot.
    entry.sparse_native = can_page_native(entry);
#endif
    if (!entry.is_ptex && !entry.load_failed && !entry.encoded_data.empty()) {
      entry.blocks = scene_image_blocks(entry.encoded_data, entry.alpha_type,
                                        entry.color_space, entry.texture_limit);
      if (entry.blocks.width != entry.width || entry.blocks.height != entry.height) {
        entry.blocks = {};
      }
    }
    entry.identity_key = vt_make_source_identity_key(
        entry.encoded_data, entry.width, entry.height, entry.storage,
        entry.alpha_type, entry.color_space, entry.source_path,
        luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)
            ? entry.probed_info.native_mip_count : std::uint8_t{0});
    if (entry.blocks.levels && luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)) {
      // Previous versions synthesized the entire tail from level zero.
      entry.identity_key.content_hash_hi ^= 0xe673bc29ad921ab1ull;
    }
    _sources.push_back(std::move(entry));
  }
  const auto sources_ready = InitClock::now();
  _bg_source_queued.assign(_sources.size(), 0u);
  _bg_ready_payloads.resize(_sources.size());

  _source_partners.resize(_sources.size());
  if (compilation != nullptr && compilation->table.ir.valid &&
      !compilation->images.empty()) {
    const std::span<const std::uint32_t> words{compilation->table.words};
    for (const auto &shader : compilation->table.ir.shaders) {
      const auto &block =
          shader.routine_for(compiler::cycles_svm::SHADER_TYPE_SURFACE);
      if (block.empty()) {
        continue;
      }
      std::set<contract::ImageId> shader_img_ids;
      collect_block_image_ids(block, words, compilation->images, shader_img_ids);
      if (shader_img_ids.size() < 2u) {
        continue;
      }
      std::vector<std::uint32_t> shader_sources;
      shader_sources.reserve(shader_img_ids.size());
      for (const auto img_id : shader_img_ids) {
        const auto it = _id_to_source.find(img_id.value);
        if (it == _id_to_source.end()) {
          continue;
        }
        const auto src_idx = it->second;
        const auto &src = _sources[src_idx];
        if (!src.load_failed && !src.force_direct) {
          shader_sources.push_back(src_idx);
        }
      }
      if (shader_sources.size() < 2u) {
        continue;
      }
      std::sort(shader_sources.begin(), shader_sources.end());
      shader_sources.erase(
          std::unique(shader_sources.begin(), shader_sources.end()),
          shader_sources.end());
      for (std::size_t i = 0u; i < shader_sources.size(); ++i) {
        const auto u = shader_sources[i];
        for (std::size_t j = 0u; j < shader_sources.size(); ++j) {
          if (i != j) {
            _source_partners[u].push_back(shader_sources[j]);
          }
        }
      }
    }
    for (auto &partners : _source_partners) {
      if (partners.size() > 1u) {
        std::sort(partners.begin(), partners.end());
        partners.erase(std::unique(partners.begin(), partners.end()),
                       partners.end());
      }
    }
  }

  const bool adaptive_bc = _options.native_adaptive_bc &&
                           _options.native_bc_catalog.empty() && supports_batch_copy;
  if (_options.native_adaptive_bc && !supports_batch_copy)
    LUISA_WARNING("Native BC unavailable without batch texture copies, retaining EXR precision.");
  std::vector<VtTileFormat> native_formats;
  if (!_options.native_bc_catalog.empty()) {
    if (supports_batch_copy) {
      native_formats = prepare_native_formats();
    } else {
      LUISA_WARNING("VT native BC needs batch texture copies, retaining native precision.");
    }
  }
  // BC guards must start on block boundaries. Select the larger guard
  // only if an actual binding can reuse compressed texels unchanged.
  if (_options.copy_source_blocks && supports_batch_copy &&
      _options.prepack_mode == LuisaVirtualTexturePrepackMode::off) {
    for (std::size_t i = 0; i < svm_image_handles.size(); ++i) {
      const auto &h = svm_image_handles[i];
      const auto flags = svm_image_bindings[i].sampler;
      if (h.nishita ||
          (flags & (cycles_svm_image_load_failed_flag | cycles_svm_image_ptex_flag))) {
        continue;
      }
      const auto ext = (flags & cycles_svm_image_extension_mask) >>
                       cycles_svm_image_extension_shift;
      if (ext != 0u && ext != 2u) { continue; }
      const auto it = _id_to_source.find(h.resource_id);
      if (it == _id_to_source.end()) { continue; }
      auto &src = _sources[it->second];
      const auto required = luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)
                                ? src.blocks.levels : 1u;
      if (src.force_direct || !src.blocks.levels ||
          src.blocks.aligned_levels < required) { continue; }
      if (ext == 0u) {
        src.block_repeat = true;
      } else {
        // UDIM tiles extend at their own boundary. A cubic reconstruction
        // there needs a synthesized edge strip. All filters of a particular
        // (image, wrap) pair share a page range, so one such use opts it out.
        const auto filter = flags & cycles_svm_image_interpolation_mask;
        src.block_extend |= filter <= 1u;
        src.cubic_extend |= filter > 1u;
      }
    }
    for (auto &src : _sources) {
      src.block_extend &= !src.cubic_extend;
      src.copy_blocks = src.block_repeat || src.block_extend;
      if (src.copy_blocks) {
        _tile_border = 4u;
        _logical_tile_size = _physical_tile_size - 2u * _tile_border;
      }
    }
  }
  const auto T = _logical_tile_size;
  struct PendingVirtualRange {
    std::uint32_t source_index{};
    std::uint32_t extension{};
    std::uint32_t tiles_x{};
    std::uint32_t tiles_y{};
    VtTileFormat format{VtTileFormat::rgba8};
    bool is_high_precision{false};
    bool is_ptex{false};
  };
  // Disk codecs are independent of the transfer function. The atlas
  // sampling view is not. Distinct pool keys keep linear and encoded
  // pages disjoint even when they use the same underlying byte layout.
  constexpr std::size_t pool_key_count = kVtTileFormatCount * 2u;
  using RangeRef = std::pair<std::size_t, std::size_t>;
  std::unordered_map<std::uint64_t, RangeRef> range_lookup;
  std::array<std::vector<PendingVirtualRange>, pool_key_count> ranges_by_format;
  std::vector<RangeRef> handle_range_ref(svm_image_handles.size());
  std::vector<std::size_t> pool_keys;

  _descs.resize(svm_image_handles.size());
  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    const auto &h = svm_image_handles[i];
    const auto &b = svm_image_bindings[i];
    auto &desc = _descs[i];
    desc.direct_texture_slot = b.texture_slot;
    const auto interp = b.sampler & cycles_svm_image_interpolation_mask;
    const auto ext =
        (b.sampler & cycles_svm_image_extension_mask) >>
        cycles_svm_image_extension_shift;
    const bool is_ptex_binding = (b.sampler & cycles_svm_image_ptex_flag) != 0u;
    const bool load_failed =
        h.nishita.has_value()
            ? false
            : ((b.sampler & cycles_svm_image_load_failed_flag) != 0u);
    desc.flags = (interp & 0x3u) | ((ext & 0x3u) << vt_desc_ext_shift) |
                 (load_failed ? vt_desc_flag_load_failed : 0u) |
                 (is_ptex_binding ? vt_desc_flag_ptex : 0u);
    if (h.nishita || load_failed) {
      continue;
    }
    const auto src_it = _id_to_source.find(h.resource_id);
    if (src_it == _id_to_source.end()) {
      desc.flags |= vt_desc_flag_load_failed;
      continue;
    }
    const auto &src = _sources[src_it->second];
    if (src.load_failed || (!src.is_ptex && (src.width == 0u || src.height == 0u))) {
      desc.flags |= vt_desc_flag_load_failed;
      continue;
    }
    if (src.is_ptex) {
      _has_ptex_images = true;
      desc.width = src.ptex_face_count;
      desc.height = 1u;
      desc.flags |= vt_desc_flag_ptex | vt_desc_flag_virtual;
      if (src.storage == io::DecodedImageStorage::float32) {
        desc.flags |= vt_desc_flag_float4;
      }
      desc.pad0 = static_cast<luisa::uint>(src.ptex_u_border_mode) |
                  (static_cast<luisa::uint>(src.ptex_v_border_mode) << 2u);
      const std::uint64_t dedup_key =
          (static_cast<std::uint64_t>(src_it->second) << 2u) | 3ull;
      if (const auto it = range_lookup.find(dedup_key); it != range_lookup.end()) {
        handle_range_ref[i] = it->second;
      } else {
        const VtTileFormat fmt = src.ptex_format;
        auto &vec = ranges_by_format[static_cast<std::size_t>(fmt)];
        const std::size_t idx = vec.size();
        vec.push_back(PendingVirtualRange{
            .source_index = src_it->second,
            .extension = 2u,
            .tiles_x = std::max(src.ptex_face_count, 1u),
            .tiles_y = 1u,
            .format = fmt,
            .is_high_precision = vt_tile_format_is_high_precision(fmt),
            .is_ptex = true});
        const RangeRef ref{static_cast<std::size_t>(fmt), idx};
        range_lookup.emplace(dedup_key, ref);
        handle_range_ref[i] = ref;
      }
      continue;
    }
    desc.width = src.width;
    desc.height = src.height;
    if (src.storage == io::DecodedImageStorage::float32) {
      desc.flags |= vt_desc_flag_float4;
    }
    if (src.force_direct) {
      desc.mip_count =
          luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)
              ? (src.blocks.levels ? src.blocks.levels
                                   : vt_compute_mip_count(src.width, src.height))
              : 1u;
      continue;
    }
    desc.flags |= vt_desc_flag_virtual;
    const std::uint32_t tx = (src.width + T - 1u) / T;
    const std::uint32_t ty = (src.height + T - 1u) / T;
    desc.tiles_x = tx;
    desc.tiles_y = ty;

    const std::uint64_t dedup_key =
        (static_cast<std::uint64_t>(src_it->second) << 2u) |
        static_cast<std::uint64_t>(ext & 0x3u);
    if (const auto it = range_lookup.find(dedup_key); it != range_lookup.end()) {
      handle_range_ref[i] = it->second;
    } else {
      auto fmt = vt_select_tile_format(
          _compression_mode, src.probed_info, src.alpha_type, src.color_space,
          ext & 0x3u, supports_batch_copy);
      if (src.blocks.levels) {
        const bool copy = src.can_copy_blocks(ext & 3u);
        fmt = src.blocks.format == VtSourceBlocks::Format::bc7_unorm
                  ? (copy ? VtTileFormat::bc7 : VtTileFormat::rgba8)
                  : (copy ? VtTileFormat::bc6h : VtTileFormat::float4);
      } else if (adaptive_bc && native_page_source(src)) {
        // A single plane may be replicated into RGB only for gray-preserving
        // transforms. Clip extension needs the border's transparent alpha.
        const bool scalar = src.probed_info.channels == 1u &&
            !src.probed_info.has_alpha && (ext & 3u) != 1u &&
            src.color_space == contract::ImageColorSpace::data;
        fmt = scalar ? VtTileFormat::bc4 : VtTileFormat::bc7;
      } else if (!native_formats.empty() && native_page_source(src)) {
        fmt = native_formats[src_it->second];
        // Single-channel and BC6H sampling synthesize alpha=1. A clip border
        // instead needs transparent black, so retain a four-channel format.
        if ((ext & 0x3u) == 1u && fmt != VtTileFormat::bc7) fmt = VtTileFormat::float4;
      }
      const bool srgb_view =
          src.color_space == contract::ImageColorSpace::srgb_linear_filter &&
          src.storage == io::DecodedImageStorage::unorm8;
      const auto key = static_cast<std::size_t>(fmt) +
                       (srgb_view ? kVtTileFormatCount : 0u);
      auto &vec = ranges_by_format[key];
      const std::size_t idx = vec.size();
      vec.push_back(PendingVirtualRange{
          .source_index = src_it->second,
          .extension = ext & 0x3u,
          .tiles_x = tx,
          .tiles_y = ty,
          .format = fmt,
          .is_high_precision = vt_tile_format_is_high_precision(fmt)});
      const RangeRef ref{key, idx};
      range_lookup.emplace(dedup_key, ref);
      handle_range_ref[i] = ref;
    }
  }

  struct PendingRangeAlloc {
    std::uint32_t mip_table_offset{};
    std::uint32_t mip_count{1u};
    std::uint32_t base_page_offset{};
  };
  const bool use_mips = luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode);
  std::array<std::vector<PendingRangeAlloc>, pool_key_count>
      allocs_by_format;
  std::array<std::uint32_t, pool_key_count> world_pages{};
  std::array<std::uint32_t, pool_key_count> pool_index_by_format{};
  pool_index_by_format.fill(std::numeric_limits<std::uint32_t>::max());

  std::vector<std::uint32_t> src_max_tx(_sources.size(), 0u);
  std::vector<std::uint32_t> src_max_ty(_sources.size(), 0u);
  for (std::size_t fi = 0u; fi < pool_key_count; ++fi) {
    for (const auto &pr : ranges_by_format[fi]) {
      src_max_tx[pr.source_index] = std::max(src_max_tx[pr.source_index], pr.tiles_x);
      src_max_ty[pr.source_index] = std::max(src_max_ty[pr.source_index], pr.tiles_y);
    }
  }
  std::vector<std::uint32_t> src_blocks_x(_sources.size(), 0u);
  std::vector<std::uint32_t> src_block_offset(_sources.size(), 0u);
  _total_tile_blocks = 0u;
  for (std::size_t s = 0u; s < _sources.size(); ++s) {
    src_block_offset[s] = _total_tile_blocks;
    src_blocks_x[s] = (src_max_tx[s] + 7u) >> 3u;
    const std::uint32_t by = (src_max_ty[s] + 7u) >> 3u;
    _total_tile_blocks += src_blocks_x[s] * by;
  }

  std::uint32_t max_mip_count = 1u;
  std::uint32_t page_cursor = 0u;
  for (std::size_t fi = 0u; fi < pool_key_count; ++fi) {
    const auto &ranges = ranges_by_format[fi];
    if (ranges.empty()) {
      continue;
    }
    const auto fmt = ranges.front().format;
    const auto srgb_view = fi >= kVtTileFormatCount;
    const std::uint32_t pool_idx = static_cast<std::uint32_t>(_pools.size());
    pool_index_by_format[fi] = pool_idx;
    pool_keys.push_back(fi);
    _pools.emplace_back();
    auto &pool = _pools.back().config;
    pool.format = fmt;
    pool.swizzle = vt_tile_format_swizzle(fmt);
    pool.is_high_precision = vt_tile_format_is_high_precision(fmt);
    pool.atlas_storage = vt_tile_format_storage(fmt);
    if (srgb_view) {
      LUISA_ASSERT(fmt == VtTileFormat::rgba8 || fmt == VtTileFormat::bc7);
      pool.atlas_storage = fmt == VtTileFormat::bc7 ? PixelStorage::BC7_SRGB
                                                     : PixelStorage::BYTE4_SRGB;
    }
    pool.tile_bytes = vt_tile_format_bytes(_physical_tile_size, fmt);
    pool.tile_staging_u32s =
        (pool.tile_bytes +
         static_cast<std::uint32_t>(sizeof(luisa::uint)) - 1u) /
        static_cast<std::uint32_t>(sizeof(luisa::uint));
    pool.page_begin = page_cursor;

    auto &allocs = allocs_by_format[fi];
    allocs.resize(ranges.size());
    const std::uint8_t disk_comp = vt_disk_compression_tag(fmt);
    for (std::size_t r = 0u; r < ranges.size(); ++r) {
      const auto &pr = ranges[r];
      auto &src = _sources[pr.source_index];
      if (pr.is_ptex) {
        const std::uint32_t ptex_src_idx =
            static_cast<std::uint32_t>(_ptex_source_paths.size());
        _ptex_source_paths.push_back(src.source_path);
        PtexLayoutBuildResult layout{};
        std::vector<std::string> ptex_diags;
        const auto begin = profile_init ? InitClock::now() : InitClock::time_point{};
        vt_build_ptex_source_layout(
            _ptex_ctx, pr.source_index, ptex_src_idx, src.source_path,
            _options.mip_mode, _physical_tile_size, _logical_tile_size,
            _ptex_faces, _ptex_mips, _ptex_const_faces, _ptex_pages,
            _ptex_shelf_slots, layout, ptex_diags);
        if (profile_init) { layout_ms += init_ms(begin, InitClock::now()); }
        for (const auto &d : ptex_diags) {
          LUISA_WARNING("VirtualTextureCache Ptex layout: {}", d);
          if (diagnostics != nullptr) {
            diagnostics->push_back(d);
          }
          record_fatal_error(d);
        }
        src.ptex_face_offset = layout.face_offset;
        src.ptex_face_count = layout.face_count;
        const std::int64_t page_shift =
            static_cast<std::int64_t>(page_cursor) -
            static_cast<std::int64_t>(layout.page_begin);
        for (std::uint32_t mi = 0u; mi < layout.mip_count; ++mi) {
          auto &mr = _ptex_mips[layout.mip_offset + mi];
          mr.page_offset = static_cast<luisa::uint>(
              static_cast<std::int64_t>(mr.page_offset) + page_shift);
        }
        allocs[r] = PendingRangeAlloc{
            .mip_table_offset = layout.face_offset,
            .mip_count = 1u,
            .base_page_offset = page_cursor};
        const VtPrepackedImageKey img_key{
            .source = src.identity_key,
            .extension = 2u,
            .physical_tile_size = _physical_tile_size,
            .tile_border = _tile_border,
            .compression = disk_comp,
            .mip_level = 0u};
        const std::uint32_t ptex_block_base = _total_tile_blocks;
        _total_tile_blocks += std::max(1u, (layout.page_count + 63u) >> 6u);
        for (std::uint32_t pi = 0u; pi < layout.page_count; ++pi) {
          const std::uint32_t ptex_pidx = layout.page_begin + pi;
          const auto &pd = _ptex_pages[ptex_pidx];
          max_mip_count = std::max(max_mip_count, pd.mip_level + 1u);
          _pages.push_back(VirtualPageMeta{
              .source_index = pr.source_index,
              .tile_x = pi,
              .tile_y = 0u,
              .tiles_x = std::max(layout.page_count, 1u),
              .tiles_y = 1u,
              .extension = 2u,
              .mip_level = pd.mip_level,
              .block_id = ptex_block_base + (pi >> 6u),
              .format = fmt,
              .pool_index = pool_idx,
              .is_high_precision = pool.is_high_precision,
              .is_ptex = true,
              .ptex_page_index = ptex_pidx});
          _page_prepack_keys.push_back(VtPrepackedPageKey{
              .image = img_key, .tile_x = pi, .tile_y = 0u});
          ++page_cursor;
        }
        continue;
      }
      const bool with_range = adaptive_bc && native_page_source(src);
      pool.has_native_ranges |= with_range;
      pool.has_source_blocks |= src.can_copy_blocks(pr.extension);
      const auto tag = static_cast<std::uint8_t>(
          disk_comp | (with_range ? vt_native_range_flag : 0u));
      const std::uint32_t mip_count =
          !use_mips ? 1u : src.blocks.levels ? src.blocks.levels
                                             : vt_compute_mip_count(src.width, src.height);
      max_mip_count = std::max(max_mip_count, mip_count);
      allocs[r] = PendingRangeAlloc{
          .mip_table_offset = static_cast<std::uint32_t>(_mip_levels.size()),
          .mip_count = mip_count,
          .base_page_offset = page_cursor};
      for (std::uint32_t m = 0u; m < mip_count; ++m) {
        const std::uint32_t mw = vt_mip_extent(src.width, m);
        const std::uint32_t mh = vt_mip_extent(src.height, m);
        const std::uint32_t mtx = std::max(1u, (mw + T - 1u) / T);
        const std::uint32_t mty = std::max(1u, (mh + T - 1u) / T);
        const std::uint32_t mip_page_off = page_cursor;
        _mip_levels.push_back(VtMipLevelGpu{
            .width = mw,
            .height = mh,
            .tiles_x = mtx,
            .tiles_y = mty,
            .page_table_offset = mip_page_off,
            .page_count = mtx * mty});
        const VtPrepackedImageKey img_key{
            .source = src.identity_key,
            .extension = pr.extension,
            .physical_tile_size = _physical_tile_size,
            .tile_border = _tile_border,
            .compression = tag,
            .mip_level = m};
        for (std::uint32_t ty = 0u; ty < mty; ++ty) {
          const std::uint32_t block_row =
              src_block_offset[pr.source_index] +
              (ty >> 3u) * src_blocks_x[pr.source_index];
          for (std::uint32_t tx = 0u; tx < mtx; ++tx) {
            _pages.push_back(VirtualPageMeta{
                .source_index = pr.source_index,
                .tile_x = tx,
                .tile_y = ty,
                .tiles_x = mtx,
                .tiles_y = mty,
                .extension = pr.extension,
                .mip_level = m,
                .block_id = block_row + (tx >> 3u),
                .format = fmt,
                .pool_index = pool_idx,
                .is_high_precision = pool.is_high_precision});
            _page_prepack_keys.push_back(VtPrepackedPageKey{
                .image = img_key, .tile_x = tx, .tile_y = ty});
            ++page_cursor;
          }
        }
      }
      // Count each distinct VT page range, including its actual mip tail.
      // Repeated shader bindings to the same range cost no extra slots.
      if (probed_images[pr.source_index].used_by_world) {
        world_pages[fi] += page_cursor - allocs[r].base_page_offset;
      }
    }
    pool.page_end = page_cursor;
    pool.virtual_pages = pool.page_end - pool.page_begin;
  }

  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    if ((_descs[i].flags & vt_desc_flag_virtual) == 0u) {
      _descs[i].mip_count = 1u;
      continue;
    }
    const auto [fi, idx] = handle_range_ref[i];
    const auto &alloc = allocs_by_format[fi][idx];
    if ((_descs[i].flags & vt_desc_flag_ptex) != 0u) {
      _descs[i].page_table_offset = alloc.mip_table_offset;
      _descs[i].pool_index = pool_index_by_format[fi];
    } else {
      _descs[i].page_table_offset = alloc.base_page_offset;
      _descs[i].mip_table_offset = alloc.mip_table_offset;
      _descs[i].mip_count = alloc.mip_count;
      _descs[i].pool_index = pool_index_by_format[fi];
    }
  }
  _page_ever_loaded.assign(_pages.size(), 0u);
  _stats.active_mip_mode = _options.mip_mode;
  _stats.total_mip_pages = _pages.size();
  _stats.unique_pages_per_mip.assign(max_mip_count, 0ull);
  _stats.tiles_loaded_per_mip.assign(max_mip_count, 0ull);

  _stats.total_images = static_cast<std::uint32_t>(_sources.size());
  for (const auto &s : _sources) {
    if (!s.load_failed && !s.force_direct) {
      ++_stats.virtual_images;
      _stats.source_bc_images += s.blocks.levels != 0u;
      _stats.source_bc_direct += s.copy_blocks;
    }
  }
  _stats.physical_tile_size = _physical_tile_size;
  _stats.tile_border = _tile_border;
  _stats.logical_tile_size = _logical_tile_size;
  _stats.active_compression_mode = _compression_mode;

  // Both mip levels can be sampled by one suspended path. Include atlas
  // row padding and all per-slot range transforms in the same byte budget.
  std::vector<VtPoolDemand> demands;
  demands.reserve(_pools.size());
  for (const auto &pr : _pools) {
    const auto &pc = pr.config;
    demands.push_back({pc.virtual_pages, pc.tile_bytes, pc.slot_bytes() - pc.tile_bytes,
                       atlas_axis_limit(pc.is_high_precision, _physical_tile_size), 0u,
                       world_pages[pool_keys[demands.size()]]});
  }
  auto &prepared = *(_pending_storage = std::make_unique<PreparedStorage>());
  prepared.pools = std::move(demands);
  prepared.simultaneous_pages = _options.mip_mode == LuisaTextureMipMode::mip0 ? 1u : 2u;
  prepared.parallel_probe = parallel_probe;
  prepared.profile_init = profile_init;
  prepared.probe_count = probe_count;
  prepared.probe_ms = probe_ms;
  prepared.sources_ms = init_ms(init_start, sources_ready);
  prepared.layout_ms = layout_ms;

  // Budget device tables even for a streamed atlas. Decode ranges already
  // belong to resident_bytes(). Count each transfer ring once, allowing for
  // device staging if pinned allocation fails. Size for the largest candidate
  // so a change in the page split cannot borrow memory from a later stage.
  const auto nonempty = [](std::size_t n) { return std::max<std::size_t>(n, 1u); };
  const auto pages = nonempty(_pages.size());
  std::uint64_t overhead = 4u * sizeof(luisa::float4) +
      nonempty(_pools.size()) * (sizeof(VtPoolConfigGpu) + sizeof(luisa::uint)) +
      nonempty(_descs.size()) * sizeof(VtImageDescGpu) +
      nonempty(_mip_levels.size()) * sizeof(VtMipLevelGpu) +
      nonempty(_ptex_faces.size()) * sizeof(VtPtexFaceGpu) +
      nonempty(_ptex_mips.size()) * sizeof(VtPtexMipGpu) +
      nonempty(_ptex_const_faces.size()) * sizeof(luisa::float4) +
      (pages * 3u + (pages + 31u) / 32u) * sizeof(luisa::uint);
  const auto batches = _options.enable_async_worker
      ? std::clamp<std::uint32_t>(_options.async_batch_slots, 1u, 8u) : 1u;
  prepared.meta_ring = _options.enable_async_worker ? batches * 2u : kMetaRingSize;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    const auto &pc = _pools[p].config;
    const auto staging = std::min(pc.virtual_pages, max_staging_pages(pc.is_high_precision));
    const auto ring = _options.enable_async_worker
        ? batches * upload_chunks(pc.virtual_pages, staging) : kSyncUploadRingSize;
    overhead += ring * staging * (pc.tile_bytes + sizeof(luisa::uint4));
    // Pools are disjoint. A spare byte or block-compressed slot cannot
    // satisfy a floating-point request. Count each physical source once,
    // even with several wrap modes or many sampler descriptors.
    const auto &ranges = ranges_by_format[pool_keys[p]];
    std::vector<std::uint32_t> sources;
    sources.reserve(ranges.size());
    for (const auto &range : ranges)
      sources.push_back(static_cast<std::uint32_t>(range.source_index));
    std::sort(sources.begin(), sources.end());
    const auto count = std::unique(sources.begin(), sources.end()) - sources.begin();
    _stats.working_sets.push_back({static_cast<std::uint32_t>(count),
                                   pc.virtual_pages, 0u});
  }
  prepared.demand = vt_residency_demand(prepared.pools, prepared.simultaneous_pages, overhead);
  prepared.prepare_ms = init_ms(init_start, InitClock::now());
  if (!defer_automatic_storage || options.gpu_cache_budget_bytes) {
    StageLifetimeLedger empty{};
    commit_storage(stream, empty, nullptr);
  }

  // The immutable Ptex layout is complete. Start the private CPU pack team
  // before geometry builds even when the device atlas will be admitted later.
  // This stays last in the constructor. On a deferred commit error or an
  // abandoned build, ~Impl joins the readers before destroying their inputs.
  if (const auto *file = std::getenv("PSYCLES_VT_HINTS_IN"); file && *file) {
    if (!start_ptex_hints(*this, file)) {
      LUISA_WARNING("PSYCLES_VT_HINTS_IN ignored (unavailable, incompatible or invalid), using demand packing: {}", file);
    }
  }
}

void VirtualTextureCache::Impl::commit_storage(Stream &stream, StageLifetimeLedger &ledger,
                                               FrameResidency *frame) {
  using InitClock = std::chrono::steady_clock;
  const auto cpu_ready = InitClock::now();
  const auto init_ms = [](InitClock::time_point begin, InitClock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
  };
  const auto prepared = std::move(_pending_storage);
  const auto &demand = prepared->demand;
  const auto &demands = prepared->pools;
  const auto parallel_probe = prepared->parallel_probe;
  constexpr auto probe_limit = PreparedStorage::probe_limit;
  const auto capabilities = execution_policy(_device).properties;
  const bool supports_batch_copy = capabilities.batch_copy_cmd;
  auto telemetry = _options.gpu_cache_budget_bytes
      ? PlannerBudgetTelemetry{} : query_planner_budget_telemetry(_device);
  if (vt_needs_adapter_survey(demand, telemetry, plan_vt_residency(
          demand, _options.gpu_cache_budget_bytes, telemetry, ledger))) {
    telemetry.adapter_usage_bytes = query_adapter_dedicated_usage(*telemetry.adapter_luid);
  }
  if (frame) {
    const auto live = plan_vt_residency(demand, _options.gpu_cache_budget_bytes, telemetry, ledger);
    const auto org = frame->adaptive_frames;
    plan_frame_residency(*frame, ledger, demand, live, demands,
                         prepared->simultaneous_pages, prepared->meta_ring);
    if (org != frame->adaptive_frames) {
      LUISA_INFO("[ResidencyPlanner] Paired queue and VT: input_frames={} output_frames={} "
                 "bytes_per_frame={}", org, frame->adaptive_frames, frame->frame_bytes);
    }
  }
  const auto storage = plan_vt_storage(demands, prepared->simultaneous_pages,
      prepared->meta_ring, demand, _options.gpu_cache_budget_bytes, telemetry, ledger);
  const auto &decision = storage.residency;
  _options.gpu_cache_budget_bytes = decision.budget;
  _stats.gpu_budget_bytes = decision.budget;
  _stats.automatic_budget = decision.automatic;
  _stats.full_residency_bytes = demand.full;
  _stats.budget_headroom_bytes = decision.headroom;
  _stats.budget_peak_bytes = decision.remaining_peak;
  _stats.budget_overhead_bytes = storage.overhead;
  _stats.budget_guard_bytes = decision.guard;
  _stats.adapter_usage_bytes = telemetry.adapter_usage_bytes;
  _stats.budget_capacity_bytes = telemetry.device_local_total_bytes.value_or(0u);
  _stats.budget_reason = decision.reason;
  if (decision.automatic) {
    LUISA_INFO("[ResidencyPlanner] VT auto: reason={} budget={} full={} floor={} "
               "live_usage={} os_budget={} runtime_free={} adapter_usage={} capacity={} headroom={} "
               "remaining_peak={} metadata_and_staging={} guard={}",
               decision.reason, decision.budget, demand.full, demand.minimum,
               telemetry.local_usage_bytes.value_or(0u), telemetry.local_budget_bytes.value_or(0u),
               telemetry.runtime_free_bytes.value_or(0u),
               telemetry.adapter_usage_bytes.value_or(0u),
               telemetry.device_local_total_bytes.value_or(0u), decision.headroom,
               decision.remaining_peak, storage.overhead, decision.guard);
    if (!decision.fits) {
      record_fatal_error("Insufficient local memory for VT tables and minimum sampling set.");
      return;
    }
  }
  const auto &plan = storage.allocation;
  const auto &pool_caps = plan.slots;
  if (plan.minimum_bytes > decision.budget) {
    LUISA_WARNING("VT budget of {} bytes cannot hold the minimum sampling set of {} bytes.",
                  decision.budget, plan.minimum_bytes);
  }

  const auto need_weights = std::any_of(_descs.begin(), _descs.end(), [](const auto &desc) {
    return (desc.flags & (vt_desc_flag_virtual | vt_desc_flag_ptex)) == vt_desc_flag_virtual;
  });
  std::uint32_t next_bindless_slot = need_weights ? vt_linear_weights_slot + 1u : 0u;
  const auto total_pages = std::max<std::size_t>(_pages.size(), 1u);
  std::size_t decode_words = 0;
  std::uint32_t epoch_cursor = 0u;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    auto &pc = _pools[p].config;
    if (const auto used = demands[p].world_pages) {
      LUISA_INFO("VT world texture pool: format={} world_pages={} virtual_pages={} capacity={}",
                 vt_tile_format_name(pc.format), used, pc.virtual_pages, pool_caps[p]);
    }
    init_pool_geometry(_device, pc, _physical_tile_size, pool_caps[p],
                       pc.virtual_pages, next_bindless_slot);
    pc.epoch_offset = epoch_cursor;
    epoch_cursor += pool_caps[p];
    if (pc.has_native_ranges) {
      pc.decode_offset = static_cast<std::uint32_t>(total_pages + decode_words);
      decode_words += static_cast<std::size_t>(pc.capacity) * vt_range_words;
      LUISA_ASSERT(total_pages + decode_words <= UINT32_MAX,
                   "Native VT transforms exceed the page table address space.");
    }
  }
  if (decode_words) {
    // Ranges belong to physical slots. Fixed byte textures may share the
    // very same atlas, so only the transformed image descriptors opt in.
    std::size_t images = 0;
    for (auto &d : _descs) {
      if ((d.flags & (vt_desc_flag_virtual | vt_desc_flag_ptex)) == vt_desc_flag_virtual &&
          vt_native_has_range(_page_prepack_keys[d.page_table_offset])) {
        d.decode_offset = _pools[d.pool_index].config.decode_offset;
        ++images;
      }
    }
    LUISA_INFO("VT native adaptive BC: bindings={} resident_range_bytes={}",
               images, decode_words * sizeof(luisa::uint));
  }

  std::uint64_t b4_weighted_tb = 0ull;
  std::uint64_t b4_weight_sum = 0ull;
  std::uint64_t f4_weighted_tb = 0ull;
  std::uint64_t f4_weight_sum = 0ull;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    const auto &pc = _pools[p].config;
    _stats.working_sets[p].slots = pc.capacity;
    if (p > 0u) {
      _stats.pool_summary += ",";
    }
    _stats.pool_summary += std::string(vt_tile_format_name(pc.format)) +
                           ((pc.atlas_storage == PixelStorage::BYTE4_SRGB ||
                             pc.atlas_storage == PixelStorage::BC7_SRGB) ? "_srgb:" : ":") +
                           std::to_string(pc.capacity) + "/" +
                           std::to_string(pc.virtual_pages);
    if (pc.is_high_precision) {
      _stats.float4_virtual_pages += pc.virtual_pages;
      _stats.float4_cache_capacity += pc.capacity;
      f4_weighted_tb +=
          static_cast<std::uint64_t>(pc.capacity) * pc.tile_bytes;
      f4_weight_sum += pc.capacity;
    } else {
      _stats.byte4_virtual_pages += pc.virtual_pages;
      _stats.byte4_cache_capacity += pc.capacity;
      b4_weighted_tb +=
          static_cast<std::uint64_t>(pc.capacity) * pc.tile_bytes;
      b4_weight_sum += pc.capacity;
    }
  }
  _stats.byte4_tile_bytes =
      b4_weight_sum > 0ull
          ? static_cast<std::uint32_t>((b4_weighted_tb + b4_weight_sum / 2ull) /
                                       b4_weight_sum)
          : vt_tile_format_bytes(_physical_tile_size, VtTileFormat::rgba8);
  _stats.float4_tile_bytes =
      f4_weight_sum > 0ull
          ? static_cast<std::uint32_t>((f4_weighted_tb + f4_weight_sum / 2ull) /
                                       f4_weight_sum)
          : vt_tile_format_bytes(_physical_tile_size, VtTileFormat::float4);

  const auto heap_slots = std::max<std::uint32_t>(next_bindless_slot, 1u);
  _atlas_heap = _device.create_bindless_array(heap_slots);
  if (need_weights) {
    // One constant footprint in slot zero lets the device supply its native
    // sub-texel weights without translating a fraction across a large atlas.
    _linear_weights = _device.create_image<float>(PixelStorage::FLOAT4, 2u, 2u);
    _atlas_heap.emplace_on_update(vt_linear_weights_slot, _linear_weights, Sampler::linear_point_edge());
  }
  for (const auto &pr : _pools) {
    const auto &pc = pr.config;
    for (std::size_t a = 0u; a < pc.atlases.size(); ++a) {
      const auto slot_base =
          pc.bindless_base + static_cast<std::uint32_t>(a) * 2u;
      _atlas_heap.emplace_on_update(slot_base, pc.atlases[a],
                                    Sampler::linear_point_edge());
      _atlas_heap.emplace_on_update(slot_base + 1u, pc.atlases[a],
                                    Sampler::point_edge());
      _stats.gpu_allocated_atlas_bytes += luisa::compute::pixel_storage_size(
          pc.atlas_storage,
          luisa::make_uint3(pc.atlas_widths[a], pc.atlas_heights[a], 1u));
    }
  }

  const auto desc_count = std::max<std::size_t>(_descs.size(), 1u);
  std::vector<VtImageDescGpu> desc_upload(desc_count);
  if (!_descs.empty()) {
    std::copy(_descs.begin(), _descs.end(), desc_upload.begin());
  }
  const std::size_t cfg_count = std::max<std::size_t>(_pools.size(), 1u);
  _pool_configs = _device.create_buffer<VtPoolConfigGpu>(cfg_count);
  std::vector<VtPoolConfigGpu> pool_cfg_upload(cfg_count);
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    pool_cfg_upload[p] = make_pool_config_gpu(_pools[p].config);
  }
  _image_descs_buffer = _device.create_buffer<VtImageDescGpu>(desc_count);
  if (_mip_levels.empty()) {
    _mip_levels.push_back(VtMipLevelGpu{
        .width = 1u, .height = 1u, .tiles_x = 1u, .tiles_y = 1u,
        .page_table_offset = 0u, .page_count = 1u});
  }
  const std::size_t mip_level_count = _mip_levels.size();
  _mip_levels_buffer = _device.create_buffer<VtMipLevelGpu>(mip_level_count);

  if (_ptex_faces.empty()) {
    _ptex_faces.push_back(VtPtexFaceGpu{});
  }
  if (_ptex_mips.empty()) {
    _ptex_mips.push_back(VtPtexMipGpu{});
  }
  if (_ptex_const_faces.empty()) {
    _ptex_const_faces.push_back(luisa::make_float4(0.0f));
  }
  _ptex_faces_buffer =
      _device.create_buffer<VtPtexFaceGpu>(_ptex_faces.size());
  _ptex_mips_buffer =
      _device.create_buffer<VtPtexMipGpu>(_ptex_mips.size());
  _ptex_const_faces_buffer =
      _device.create_buffer<luisa::float4>(_ptex_const_faces.size());

  const auto bitset_words = (total_pages + 31u) / 32u;
  const auto total_slots = std::max<std::uint32_t>(epoch_cursor, 1u);
  _page_table = _device.create_buffer<luisa::uint>(total_pages + decode_words);
  _miss_bitset = _device.create_buffer<luisa::uint>(bitset_words);
  _slot_epoch = _device.create_buffer<luisa::uint>(total_slots);
  _current_epoch = _device.create_buffer<luisa::uint>(cfg_count);
  _demand_hist = _device.create_buffer<luisa::uint>(total_pages);
  _demand_id_limit = vt_demand_id_limit(total_pages, std::getenv("PSYCLES_VT_DEMAND_IDS"));
  _aux_demand_hist = _device.create_buffer<luisa::uint>(total_pages);

  _copy_queue_mode = _options.copy_queue_mode;
  // A batched texture copy says nothing about list-end timeline signals.
  // Older execution_info.v1 providers can still use normal stream events.
  _supports_stream_signal_event = []<typename T>(const T &properties) {
    if constexpr (requires { properties.stream_signal_event_cmd; }) {
      return properties.stream_signal_event_cmd;
    }
    return false;
  }(capabilities);
  switch (_copy_queue_mode) {
    case LuisaVirtualTextureCopyQueueMode::off:
      break;
    case LuisaVirtualTextureCopyQueueMode::direct:
      if (!supports_batch_copy) {
        LUISA_WARNING(
            "VT copy_queue_mode=direct requires batch_copy_cmd; falling back to off.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::off;
      }
      break;
    case LuisaVirtualTextureCopyQueueMode::staged:
      if (_pinned_ext == nullptr) {
        LUISA_WARNING(
            "VT copy_queue_mode=staged requires PinnedMemoryExt; falling back to off.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::off;
      } else if (!supports_batch_copy) {
        LUISA_WARNING(
            "VT copy_queue_mode=staged requires batch_copy_cmd; falling back to staged_shader.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::staged_shader;
      }
      break;
    case LuisaVirtualTextureCopyQueueMode::staged_shader:
      if (_pinned_ext == nullptr) {
        LUISA_WARNING(
            "VT copy_queue_mode=staged_shader requires PinnedMemoryExt; falling back to off.");
        _copy_queue_mode = LuisaVirtualTextureCopyQueueMode::off;
      }
      break;
  }
  _use_copy_stream =
      (_copy_queue_mode != LuisaVirtualTextureCopyQueueMode::off);
  _use_host_cached_staging =
      (_copy_queue_mode == LuisaVirtualTextureCopyQueueMode::staged ||
       _copy_queue_mode == LuisaVirtualTextureCopyQueueMode::staged_shader);
  _use_batch_texture_copy =
      (_copy_queue_mode == LuisaVirtualTextureCopyQueueMode::direct ||
       _copy_queue_mode == LuisaVirtualTextureCopyQueueMode::staged);
  for (auto &pr : _pools) {
    pr.config.use_batch_copy_upload =
        _use_batch_texture_copy ||
        (supports_batch_copy && pr.config.atlas_storage == PixelStorage::BYTE4_SRGB) ||
        (pr.config.format != VtTileFormat::rgba8 &&
         pr.config.format != VtTileFormat::float4);
  }
  if (_use_copy_stream) {
    _copy_stream = _device.create_stream(StreamTag::COPY);
    _copy_h2d_event = _device.create_event();
    _copy_acquire_event = _device.create_event();
    _copy_done_event = _device.create_event();
  }

  if (_options.dstorage_mode != LuisaVirtualTextureDStorageMode::off) {
    if (_options.prepack_mode != LuisaVirtualTexturePrepackMode::disk) {
      if (_options.dstorage_mode !=
          LuisaVirtualTextureDStorageMode::auto_select) {
        LUISA_WARNING(
            "VT dstorage_mode={} requires prepack_mode=disk; falling back to off.",
            luisa_virtual_texture_dstorage_mode_name(_options.dstorage_mode));
      }
    } else if (!_pages.empty() && !_pools.empty()) {
#if __has_include(<luisa/runtime/dstorage.h>)
      _dstorage_caps = _device.query_dstorage_capabilities();
      if (_dstorage_caps.supports_upload) {
        _dstorage_stream = _device.create_dstorage_stream();
      }
#else
      _dstorage_ext = _device.extension<DStorageExt>();
      if (_dstorage_ext != nullptr) {
        _dstorage_caps = _dstorage_ext->query_capabilities();
        _dstorage_stream = _dstorage_ext->create_stream();
      }
#endif
      if (!_dstorage_stream) {
        if (_options.dstorage_mode !=
            LuisaVirtualTextureDStorageMode::auto_select) {
          LUISA_WARNING(
              "VT dstorage_mode={} requires DStorage upload support; falling back to off.",
              luisa_virtual_texture_dstorage_mode_name(_options.dstorage_mode));
        }
      } else {
        _stats.dstorage_hardware_direct_io =
            _dstorage_caps.hardware_direct_io;
        _dstorage_event = _device.create_event();
        std::size_t n_staging = 0u;
        std::size_t n_direct = 0u;
        for (auto &pr : _pools) {
          LuisaVirtualTextureDStorageMode chosen = _options.dstorage_mode;
          if (chosen == LuisaVirtualTextureDStorageMode::auto_select) {
            chosen = LuisaVirtualTextureDStorageMode::staging;
          }
          pr.config.dstorage_mode = chosen;
          if (chosen == LuisaVirtualTextureDStorageMode::staging) {
            ++n_staging;
          } else if (chosen == LuisaVirtualTextureDStorageMode::direct_atlas) {
            ++n_direct;
          }
        }
        if (n_staging > 0u && n_direct > 0u) {
          _dstorage_mode = LuisaVirtualTextureDStorageMode::auto_select;
        } else if (n_direct > 0u) {
          _dstorage_mode = LuisaVirtualTextureDStorageMode::direct_atlas;
        } else if (n_staging > 0u) {
          _dstorage_mode = LuisaVirtualTextureDStorageMode::staging;
        }
      }
    }
  }
  _stats.active_dstorage_mode = _dstorage_mode;

  _async_batch_slots =
      _options.enable_async_worker
          ? std::clamp<std::uint32_t>(_options.async_batch_slots, 1u, 8u)
          : 1u;
  _stats.async_batch_slots = _async_batch_slots;
  _meta_ring_size = _options.enable_async_worker
                        ? static_cast<std::size_t>(_async_batch_slots) * 2u
                        : kMetaRingSize;
  for (auto &pr : _pools) {
    const std::size_t pool_upload_slots =
        _options.enable_async_worker
            ? static_cast<std::size_t>(_async_batch_slots) *
                  pr.config.chunks_per_batch_slot
            : kSyncUploadRingSize;
    pr.staging.resize(pool_upload_slots);
    if (_use_host_cached_staging ||
        pr.config.dstorage_mode == LuisaVirtualTextureDStorageMode::staging) {
      pr.device_staging.resize(pool_upload_slots);
    }
    pr.upload_meta.resize(pool_upload_slots);
    pr.pinned_staging_ptr.assign(pool_upload_slots, nullptr);
    pr.pinned_upload_meta_ptr.assign(pool_upload_slots, nullptr);
    pr.slot_fence.assign(pool_upload_slots, 0ull);
    pr.slot_stream.assign(pool_upload_slots, 0ull);
    pr.slot_async_fence.assign(pool_upload_slots, 0ull);
  }
  _page_table_updates.resize(_meta_ring_size);
  _slot_epoch_updates.resize(_meta_ring_size);
  _pinned_page_table_updates_ptr.assign(_meta_ring_size, nullptr);
  _pinned_slot_epoch_updates_ptr.assign(_meta_ring_size, nullptr);
  _meta_slot_fence.assign(_meta_ring_size, 0ull);
  _meta_slot_stream.assign(_meta_ring_size, 0ull);
  _meta_slot_async_fence.assign(_meta_ring_size, 0ull);

  std::size_t max_meta_cap = 1u;
  for (const auto &pr : _pools) {
    const std::size_t mt_cap =
        std::max<std::size_t>(pr.config.staging_capacity, 1u);
    max_meta_cap = std::max(max_meta_cap, mt_cap);
  }
  const std::size_t pt_update_cap =
      std::max<std::size_t>(2ull * total_slots + decode_words, 1u);

  if (_pinned_ext != nullptr) {
    const bool use_wb_cached = _tuning.vt_staging_host_cached;
    const PinnedMemoryOption staging_opt =
        _use_host_cached_staging
            ? (use_wb_cached
                   ? PinnedMemoryOption{.write_combined = false,
                                        .host_cached_upload = true}
                   : PinnedMemoryOption{.write_combined = true,
                                        .prefer_host = true})
            : PinnedMemoryOption{.write_combined = true};
    bool upload_ok = true;
    for (auto &pr : _pools) {
      const std::size_t st_len = std::max<std::size_t>(
          static_cast<std::size_t>(pr.config.staging_capacity) *
              pr.config.tile_staging_u32s,
          1u);
      const std::size_t mt_cap =
          std::max<std::size_t>(pr.config.staging_capacity, 1u);
      for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
        auto st = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            st_len, staging_opt);
        auto um = _pinned_ext->allocate_pinned_memory<luisa::uint4>(
            mt_cap, PinnedMemoryOption{.write_combined = true});
        auto *p_st = static_cast<luisa::uint *>(st.native_handle());
        auto *p_um = static_cast<luisa::uint4 *>(um.native_handle());
        if (!st || !um || p_st == nullptr || p_um == nullptr) {
          upload_ok = false;
          break;
        }
        pr.staging[i] = std::move(st);
        pr.upload_meta[i] = std::move(um);
        pr.pinned_staging_ptr[i] = p_st;
        pr.pinned_upload_meta_ptr[i] = p_um;
      }
      if (!upload_ok) {
        break;
      }
    }
    if (upload_ok) {
      for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
        auto ptu = _pinned_ext->allocate_pinned_memory<luisa::uint2>(
            pt_update_cap, PinnedMemoryOption{.write_combined = true});
        auto seu = _pinned_ext->allocate_pinned_memory<luisa::uint2>(
            total_slots, PinnedMemoryOption{.write_combined = true});
        auto *p_ptu = static_cast<luisa::uint2 *>(ptu.native_handle());
        auto *p_seu = static_cast<luisa::uint2 *>(seu.native_handle());
        if (!ptu || !seu || p_ptu == nullptr || p_seu == nullptr) {
          upload_ok = false;
          break;
        }
        _page_table_updates[i] = std::move(ptu);
        _slot_epoch_updates[i] = std::move(seu);
        _pinned_page_table_updates_ptr[i] = p_ptu;
        _pinned_slot_epoch_updates_ptr[i] = p_seu;
      }
    }
    if (upload_ok) {
      _use_pinned_upload = true;
    } else {
      for (auto &pr : _pools) {
        for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
          pr.staging[i] = {};
          pr.upload_meta[i] = {};
          pr.pinned_staging_ptr[i] = nullptr;
          pr.pinned_upload_meta_ptr[i] = nullptr;
        }
      }
      for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
        _page_table_updates[i] = {};
        _slot_epoch_updates[i] = {};
        _pinned_page_table_updates_ptr[i] = nullptr;
        _pinned_slot_epoch_updates_ptr[i] = nullptr;
      }
    }

    auto rb_dh = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        total_pages, PinnedMemoryOption{.write_combined = false});
    auto rb_adh = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        total_pages, PinnedMemoryOption{.write_combined = false});
    auto rb_mb = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        bitset_words, PinnedMemoryOption{.write_combined = false});
    auto rb_se = _pinned_ext->allocate_pinned_memory<luisa::uint>(
        total_slots, PinnedMemoryOption{.write_combined = false});
    auto *p_dh = static_cast<luisa::uint *>(rb_dh.native_handle());
    auto *p_adh = static_cast<luisa::uint *>(rb_adh.native_handle());
    auto *p_mb = static_cast<luisa::uint *>(rb_mb.native_handle());
    auto *p_se = static_cast<luisa::uint *>(rb_se.native_handle());
    if (rb_dh && rb_adh && rb_mb && rb_se && p_dh != nullptr &&
        p_adh != nullptr && p_mb != nullptr && p_se != nullptr) {
      _readback_demand_hist = std::move(rb_dh);
      _readback_aux_demand_hist = std::move(rb_adh);
      _readback_miss_bitset = std::move(rb_mb);
      _readback_slot_epoch = std::move(rb_se);
      _pinned_demand_hist_ptr = p_dh;
      _pinned_aux_demand_hist_ptr = p_adh;
      _pinned_miss_bitset_ptr = p_mb;
      _pinned_slot_epoch_ptr = p_se;
      _use_pinned_readback = true;
    }
  }

  if (!_use_pinned_upload) {
    if (_use_host_cached_staging) {
      _use_host_cached_staging = false;
      for (auto &pr : _pools) {
        if (pr.config.dstorage_mode !=
            LuisaVirtualTextureDStorageMode::staging) {
          pr.device_staging.clear();
        }
      }
      _copy_queue_mode = _use_batch_texture_copy
                             ? LuisaVirtualTextureCopyQueueMode::direct
                             : LuisaVirtualTextureCopyQueueMode::off;
      _use_copy_stream =
          (_copy_queue_mode != LuisaVirtualTextureCopyQueueMode::off);
    }
    for (auto &pr : _pools) {
      const std::size_t st_len = std::max<std::size_t>(
          static_cast<std::size_t>(pr.config.staging_capacity) *
              pr.config.tile_staging_u32s,
          1u);
      const std::size_t mt_cap =
          std::max<std::size_t>(pr.config.staging_capacity, 1u);
      for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
        pr.staging[i] = _device.create_buffer<luisa::uint>(st_len);
        pr.upload_meta[i] = _device.create_buffer<luisa::uint4>(mt_cap);
      }
    }
    for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
      _page_table_updates[i] =
          _device.create_buffer<luisa::uint2>(pt_update_cap);
      _slot_epoch_updates[i] = _device.create_buffer<luisa::uint2>(total_slots);
    }
  }
  for (auto &pr : _pools) {
    if (_use_host_cached_staging ||
        pr.config.dstorage_mode == LuisaVirtualTextureDStorageMode::staging) {
      const std::size_t st_len = std::max<std::size_t>(
          static_cast<std::size_t>(pr.config.staging_capacity) *
              pr.config.tile_staging_u32s,
          1u);
      for (std::size_t i = 0u; i < pr.device_staging.size(); ++i) {
        pr.device_staging[i] = _device.create_buffer<luisa::uint>(st_len);
      }
    }
  }
  _stats.active_copy_queue_mode = _copy_queue_mode;

  if (_options.enable_async_worker) {
    _async_slots.resize(_async_batch_slots);
    for (auto &slot : _async_slots) {
      bool pinned_ok = false;
      if (_use_pinned_readback && _pinned_ext != nullptr) {
        auto s_dh = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            total_pages, PinnedMemoryOption{.write_combined = false});
        auto s_mb = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            bitset_words, PinnedMemoryOption{.write_combined = false});
        auto s_se = _pinned_ext->allocate_pinned_memory<luisa::uint>(
            total_slots, PinnedMemoryOption{.write_combined = false});
        auto *pdh = static_cast<luisa::uint *>(s_dh.native_handle());
        auto *pmb = static_cast<luisa::uint *>(s_mb.native_handle());
        auto *pse = static_cast<luisa::uint *>(s_se.native_handle());
        if (s_dh && s_mb && s_se && pdh != nullptr && pmb != nullptr &&
            pse != nullptr) {
          slot.demand_hist = std::move(s_dh);
          slot.miss_bitset = std::move(s_mb);
          slot.slot_epoch = std::move(s_se);
          slot.pinned_demand_hist_ptr = pdh;
          slot.pinned_miss_bitset_ptr = pmb;
          slot.pinned_slot_epoch_ptr = pse;
          pinned_ok = true;
        }
      }
      if (!pinned_ok) {
        slot.fallback_demand_hist.assign(total_pages, 0u);
        slot.fallback_miss_bitset.assign(bitset_words, 0u);
        slot.fallback_slot_epoch.assign(total_slots, 0u);
      }
    }
  }

  _page_evict_owner_mask.assign(total_pages, 0u);
  _page_load_inflight_slot.assign(total_pages, PoolRuntime::kInvalidAsyncSlot);
  _host_page_table.assign(total_pages, 0u);
  _host_demand_hist.assign(total_pages, 0u);
  _host_aux_demand_hist.assign(total_pages, 0u);
  _host_miss_bitset.assign(bitset_words, 0u);
  _host_slot_epoch.assign(total_slots, 0u);
  _host_current_epoch.assign(cfg_count, 0u);
  std::uint64_t host_sync_staging_bytes = 0ull;
  std::uint64_t upload_staging_bytes_total = 0ull;
  std::uint64_t dev_staging_bytes_total = 0ull;
  std::uint64_t upload_meta_bytes_total = 0ull;
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    auto &pr = _pools[p];
    pr.host_slots.assign(pr.config.capacity, vt_invalid_page);
    pr.host_slot_meta.assign(pr.config.capacity, PoolSlotMeta{});
    pr.slot_inflight_owner.assign(pr.config.capacity, PoolRuntime::kInvalidAsyncSlot);
    pr.slot_pin_consumer_seq.assign(pr.config.capacity, 0ull);
    pr.slot_pin_aux_seq.assign(pr.config.capacity, 0ull);
    pr.slot_pin_by_aux.assign(pr.config.capacity, 0u);
    pr.slot_publish_epoch.assign(pr.config.capacity, 0ull);
    pr.last_readback_gpu_epoch = 0u;
    _host_current_epoch[p] = pr.config.eviction_possible ? 2u : 0u;
    const std::size_t st_len = std::max<std::size_t>(
        static_cast<std::size_t>(pr.config.staging_capacity) *
            pr.config.tile_staging_u32s,
        1u);
    const std::size_t mt_cap =
        std::max<std::size_t>(pr.config.staging_capacity, 1u);
    upload_staging_bytes_total +=
        static_cast<std::uint64_t>(pr.staging.size()) * st_len * sizeof(luisa::uint);
    dev_staging_bytes_total +=
        static_cast<std::uint64_t>(pr.device_staging.size()) * st_len *
        sizeof(luisa::uint);
    upload_meta_bytes_total +=
        static_cast<std::uint64_t>(pr.upload_meta.size()) * mt_cap * sizeof(luisa::uint4);
    if (!_use_pinned_upload) {
      pr.host_staging.assign(st_len, 0u);
      host_sync_staging_bytes += static_cast<std::uint64_t>(st_len) * sizeof(luisa::uint);
    }
  }
  _published_gpu_epoch = _host_current_epoch;
  if (!_use_pinned_upload) {
    _host_upload_meta.resize(max_meta_cap);
    _host_page_table_updates.reserve(pt_update_cap);
    _host_slot_epoch_updates.reserve(total_slots);
  }
  const std::uint64_t meta_upd_bytes =
      static_cast<std::uint64_t>(_meta_ring_size) *
      (pt_update_cap + total_slots) * sizeof(luisa::uint2);
  const std::uint64_t resident_dev_meta_bytes =
      (need_weights ? 4u * sizeof(luisa::float4) : 0u) +
      cfg_count * sizeof(VtPoolConfigGpu) +
      desc_count * sizeof(VtImageDescGpu) +
      mip_level_count * sizeof(VtMipLevelGpu) +
      _ptex_faces.size() * sizeof(VtPtexFaceGpu) +
      _ptex_mips.size() * sizeof(VtPtexMipGpu) +
      _ptex_const_faces.size() * sizeof(luisa::float4) +
      (total_pages * 3u + bitset_words + total_slots + cfg_count + decode_words) *
          sizeof(luisa::uint);
  const std::uint64_t sync_rb_bytes =
      (total_pages * 2u + bitset_words + total_slots) * sizeof(luisa::uint);
  std::uint64_t async_rb_pinned_bytes = 0ull;
  std::uint64_t async_rb_host_bytes = 0ull;
  for (const auto &slot : _async_slots) {
    const std::uint64_t b =
        (total_pages + bitset_words + total_slots) * sizeof(luisa::uint);
    if (slot.pinned_demand_hist_ptr != nullptr) {
      async_rb_pinned_bytes += b;
    } else {
      async_rb_host_bytes += b;
    }
  }
  _stats.gpu_allocated_metadata_bytes =
      resident_dev_meta_bytes + upload_staging_bytes_total +
      upload_meta_bytes_total + meta_upd_bytes +
      (_use_pinned_readback ? sync_rb_bytes : 0ull) +
      dev_staging_bytes_total + async_rb_pinned_bytes;
  _stats.device_allocated_vt_bytes =
      _stats.gpu_allocated_atlas_bytes + resident_dev_meta_bytes +
      (_use_pinned_upload
           ? 0ull
           : (upload_staging_bytes_total + upload_meta_bytes_total + meta_upd_bytes)) +
      dev_staging_bytes_total;
  // A deferred cache can already own host-side Ptex hint storage.
  _stats.host_allocated_vt_bytes +=
      (_use_pinned_upload
           ? (upload_staging_bytes_total + upload_meta_bytes_total + meta_upd_bytes)
           : (host_sync_staging_bytes + max_meta_cap * sizeof(luisa::uint4) +
              (pt_update_cap + total_slots) * sizeof(luisa::uint2))) +
      (_use_pinned_readback ? sync_rb_bytes : 0ull) +
      async_rb_pinned_bytes + async_rb_host_bytes +
      static_cast<std::uint64_t>(total_pages * 3u + bitset_words + total_slots) *
          sizeof(luisa::uint) +
      static_cast<std::uint64_t>(_mip_levels.size()) * sizeof(VtMipLevelGpu) +
      static_cast<std::uint64_t>(_page_ever_loaded.size()) +
      static_cast<std::uint64_t>(_pages.size()) *
          (sizeof(VirtualPageMeta) + sizeof(VtPrepackedPageKey) +
           sizeof(std::uint32_t) * 2u) +
      static_cast<std::uint64_t>(total_slots) *
          (sizeof(luisa::uint) + sizeof(PoolSlotMeta) + sizeof(std::uint32_t) +
           sizeof(std::uint64_t) * 2u + sizeof(std::uint8_t));

  if (need_weights) {
    static const std::array<luisa::float4, 4u> weights{
        luisa::make_float4(0.f, 0.f, 0.f, 0.f), luisa::make_float4(1.f, 0.f, 0.f, 0.f),
        luisa::make_float4(0.f, 1.f, 0.f, 0.f), luisa::make_float4(1.f, 1.f, 0.f, 0.f)};
    stream << _linear_weights.copy_from(weights.data());
  }
  stream << _atlas_heap.update()
         << _pool_configs.copy_from(luisa::span{pool_cfg_upload})
         << _image_descs_buffer.copy_from(luisa::span{desc_upload})
         << _mip_levels_buffer.copy_from(luisa::span{_mip_levels})
         << _ptex_faces_buffer.copy_from(luisa::span{_ptex_faces})
         << _ptex_mips_buffer.copy_from(luisa::span{_ptex_mips})
         << _ptex_const_faces_buffer.copy_from(luisa::span{_ptex_const_faces})
         << _page_table.view(0u, _host_page_table.size()).copy_from(luisa::span{_host_page_table})
         << _miss_bitset.copy_from(luisa::span{_host_miss_bitset})
         << _slot_epoch.copy_from(luisa::span{_host_slot_epoch})
         << _current_epoch.copy_from(luisa::span{_host_current_epoch})
         << _demand_hist.copy_from(luisa::span{_host_demand_hist})
         << _aux_demand_hist.copy_from(luisa::span{_host_aux_demand_hist});

  _clear_u32_shader = vt_clear::compile(_device);
  _aux_pair_words = vt_aux_pair_words(total_pages, std::getenv("PSYCLES_VT_AUX_PAIRS"));
  if (_aux_pair_words != 0u) {
    const auto ws = static_cast<std::uint32_t>(_device.compute_warp_size());
    if (ws >= 16u && ws <= 64u && (256u % ws) == 0u) {
      // Two-level LDS privatization: each warp counts its nonzero pages,
      // warp 0 prefix-sums the per-warp totals and issues one global atomic
      // per 256-thread block per grid-stride iteration.
      const std::uint32_t warp_shift =
          static_cast<std::uint32_t>(std::countr_zero(ws));
      const std::uint32_t warp_mask = ws - 1u;
      const std::uint32_t num_warps = 256u / ws;
      _collect_aux_pairs_shader = _device.compile<1>(
          [ws, warp_shift, warp_mask, num_warps](
              BufferVar<luisa::uint> histogram, BufferVar<luisa::uint> pairs,
              UInt capacity, UInt total_pages) noexcept {
            set_block_size(256u, 1u, 1u);
            Shared<luisa::uint> warp_counts{num_warps};
            Shared<luisa::uint> block_base{1u};
            const auto tid = thread_x();
            const auto warp_id = tid >> warp_shift;
            const auto lane_id = tid & warp_mask;
            const auto stride = dispatch_size().x;
            UInt block_start = block_x() * 256u;
            $while(block_start < total_pages) {
              const UInt page_id = block_start + tid;
              Bool active = false;
              UInt count = 0u;
              $if(page_id < total_pages) {
                count = histogram.read(page_id);
                active = count != 0u;
              };
              const auto lane_prefix = warp_prefix_count_bits(active);
              $if(lane_id == ws - 1u) {
                warp_counts[warp_id] =
                    lane_prefix + select(0u, 1u, active);
              };
              sync_block();
              $if(warp_id == 0u) {
                UInt c = 0u;
                $if(lane_id < num_warps) { c = warp_counts[lane_id]; };
                const auto wp = warp_prefix_sum(c);
                $if(lane_id < num_warps) { warp_counts[lane_id] = wp; };
                $if(lane_id == num_warps - 1u) {
                  const auto total = wp + c;
                  $if(total != 0u) {
                    block_base[0u] = pairs.atomic(0u).fetch_add(total);
                  };
                };
              };
              sync_block();
              $if(active) {
                const auto index =
                    block_base[0u] + warp_counts[warp_id] + lane_prefix;
                $if(index < capacity) {
                  pairs.write(1u + index * 2u, page_id);
                  pairs.write(2u + index * 2u, count);
                };
              };
              // Compare the remaining distance before adding to avoid wraparound.
              $if(total_pages - block_start <= stride) { $break; };
              block_start += stride;
            };
          });
    } else {
      _collect_aux_pairs_shader = _device.compile<1>(
          [](BufferVar<luisa::uint> histogram, BufferVar<luisa::uint> pairs,
             UInt capacity, UInt total_pages) noexcept {
            set_block_size(256u, 1u, 1u);
            UInt page_id = dispatch_x();
            const UInt stride = dispatch_size().x;
            $while(page_id < total_pages) {
              const auto count = histogram.read(page_id);
              $if(count != 0u) {
                const auto index = pairs.atomic(0u).fetch_add(1u);
                $if(index < capacity) {
                  pairs.write(1u + index * 2u, page_id);
                  pairs.write(2u + index * 2u, count);
                };
              };
              // Compare the remaining distance before adding to avoid wraparound.
              $if(total_pages - page_id <= stride) { $break; };
              page_id += stride;
            };
          });
    }
  }

  bool need_b4_shader = false;
  bool need_f4_shader = false;
  for (const auto &pr : _pools) {
    if (!pr.config.use_batch_copy_upload) {
      if (pr.config.format == VtTileFormat::rgba8) {
        need_b4_shader = true;
      } else if (pr.config.format == VtTileFormat::float4) {
        need_f4_shader = true;
      }
    }
  }

  if (need_b4_shader) {
    _upload_byte4_shader =
        compile_vt_upload_byte4_shader(_device, "vt_upload_byte4");
  }

  if (need_f4_shader) {
    _upload_float4_shader =
        compile_vt_upload_float4_shader(_device, "vt_upload_float4");
  }

  _apply_page_table_updates_shader = _device.compile<1>(
      [](BufferVar<luisa::uint> page_table,
         BufferVar<luisa::uint2> updates, UInt count) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto x = dispatch_x();
        $if(x < count) {
          const auto u = updates.read(x);
          page_table.write(u.x, u.y);
        };
      },
      make_cost_model_option(_device, "vt_apply_page_table_updates"));

  if (!_pages.empty()) {
    _sample_linear_repeat.emplace(record_linear_repeat_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size,
        decode_words != 0u, "vt_sample_linear_repeat", _warp_size));
    _sample_linear_any_ext.emplace(record_linear_any_ext_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size,
        decode_words != 0u, "vt_sample_linear_any_ext", _warp_size));
    _sample_general.emplace(record_general_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size,
        "vt_sample_general", decode_words != 0u, _warp_size));
    _preflight_demand_callable.emplace(record_preflight_demand_callable(
        _logical_tile_size, "vt_preflight_demand", _warp_size));
    if (luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)) {
      _sample_mip_linear_repeat.emplace(record_mip_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, true,
          "vt_sample_mip_linear_repeat", decode_words != 0u, _warp_size));
      _sample_mip_general.emplace(record_mip_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, false,
          "vt_sample_mip_general", decode_words != 0u, _warp_size));
      _preflight_mip_demand_callable.emplace(
          record_preflight_mip_demand_callable(
              _logical_tile_size, "vt_preflight_mip_demand", _warp_size));
    }
  }
  if (_has_ptex_images) {
    if (_options.mip_mode == LuisaTextureMipMode::anisotropic) {
      const auto max_aniso = std::max(_options.ptex_max_anisotropy, 1u);
      _sample_ptex_aniso.emplace(record_ptex_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, true,
          max_aniso, true, "vt_sample_ptex_aniso", _warp_size));
      _preflight_ptex_aniso.emplace(record_preflight_ptex_demand_callable(
          _logical_tile_size, true, max_aniso, "vt_preflight_ptex_aniso",
          _warp_size));
    } else if (_options.mip_mode == LuisaTextureMipMode::isotropic) {
      _sample_ptex_iso.emplace(record_ptex_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, true, 1u, true,
          "vt_sample_ptex_iso", _warp_size));
      _preflight_ptex_iso.emplace(record_preflight_ptex_demand_callable(
          _logical_tile_size, true, 1u, "vt_preflight_ptex_iso", _warp_size));
    } else {
      _sample_ptex_mip0.emplace(record_ptex_sampler(
          _physical_tile_size, _tile_border, _logical_tile_size, false, 1u, true,
          "vt_sample_ptex_mip0", _warp_size));
      _preflight_ptex_mip0.emplace(record_preflight_ptex_demand_callable(
          _logical_tile_size, false, 1u, "vt_preflight_ptex_mip0", _warp_size));
    }
  }

  if (!_pages.empty()) {
    const auto gpu_bc_quality = [&]() noexcept -> VtGpuBcQuality {
      switch (_options.compression_quality) {
        case LuisaVirtualTextureCompressionQuality::fast:
          return VtGpuBcQuality::fast;
        case LuisaVirtualTextureCompressionQuality::high:
          return VtGpuBcQuality::high;
        case LuisaVirtualTextureCompressionQuality::balanced:
        default:
          return VtGpuBcQuality::balanced;
      }
    }();
    const auto gpu_bc_mode = [&]() noexcept -> VtGpuBcMode {
      switch (_tuning.vt_gpu_bc_mode) {
        case LuisaVtGpuBcMode::force_ext:
          return VtGpuBcMode::force_ext;
        case LuisaVtGpuBcMode::force_dsl:
          return VtGpuBcMode::force_dsl;
        case LuisaVtGpuBcMode::off:
          return VtGpuBcMode::off;
        case LuisaVtGpuBcMode::auto_select:
        default:
          return VtGpuBcMode::auto_select;
      }
    }();
    _gpu_bc = std::make_unique<VtGpuBcCompressor>(_device, gpu_bc_mode,
                                                  gpu_bc_quality);
    _stats.gpu_bc_backend = _gpu_bc->backend_name();
    std::vector<VtTileFormat> pool_formats;
    pool_formats.reserve(_pools.size());
    for (const auto &pr : _pools) {
      if (VtGpuBcCompressor::supports_format(pr.config.format)) {
        pool_formats.push_back(pr.config.format);
      }
    }
    _gpu_bc->warmup(pool_formats);
  }

  if (_options.prepack_mode != LuisaVirtualTexturePrepackMode::off) {
    _prepack_cache = std::make_unique<VtPrepackedPageCache>(
        _options.host_prepacked_cache_budget_bytes);
    if (_options.prepack_mode == LuisaVirtualTexturePrepackMode::disk &&
        !_options.prepack_disk_dir.empty()) {
      _prepack_disk = std::make_unique<VtPrepackedDiskStore>(
          _options.prepack_disk_dir);
    }
    if (_options.prepack_warm_on_init && !_pages.empty()) {
      warm_prepack_on_init();
    }
  }

  _profiler = VtProfileRecorder::create(
      _tuning.vt_profile_json_path, _tuning.vt_profile_isolate_pub);
  register_timeline_labels_if_active();
  const auto before_sync = InitClock::now();
  stream << synchronize();
  if (prepared->profile_init) {
    const auto ready = InitClock::now();
    LUISA_INFO(
        "PSYCLES_VT_INIT_JSON={{\"parallel_probe\":{},\"probe_thread_limit\":{},"
        "\"sources\":{},\"ptex_probes\":{},\"ptex_layouts\":{},\"ptex_pages\":{},"
        "\"probe_ms\":{:.3f},\"sources_including_probes_ms\":{:.3f},"
        "\"ptex_layout_ms\":{:.3f},\"cpu_prepare_ms\":{:.3f},"
        "\"device_setup_ms\":{:.3f},\"final_sync_ms\":{:.3f},\"wall_ms\":{:.3f}}}",
        parallel_probe, parallel_probe ? probe_limit : 1u, _sources.size(), prepared->probe_count,
        _ptex_source_paths.size(), _ptex_pages.size(), prepared->probe_ms, prepared->sources_ms,
        prepared->layout_ms, prepared->prepare_ms, init_ms(cpu_ready, before_sync),
        init_ms(before_sync, ready), prepared->prepare_ms + init_ms(cpu_ready, ready));
  }
  init_ptex_reuse(*this);
  const bool regular = _options.pack_regular_images && !_options.native_page_file.empty() &&
      _options.prepack_mode == LuisaVirtualTexturePrepackMode::off;
  const bool native = std::any_of(_sources.begin(), _sources.end(), native_page_source);
  if (_options.enable_async_worker && !_options.native_page_file.empty()) {
    LUISA_WARNING("VT demand packs require synchronous cache service, using source images.");
  }
  const bool native_cache = !_options.enable_async_worker && (regular || native);
  auto &host_cap = _options.host_decoded_cache_budget_bytes;
  const bool automatic_host = host_cap == LuisaVirtualTextureCacheOptions::automatic_host_budget;
  std::optional<std::uint64_t> available_host;
  if (automatic_host || native_cache) {
    // Query after atlas allocation so shared heaps and driver commit
    // are charged only once, including when the GPU budget was fixed.
    if (const auto memory = _device.query<luisa::compute::DeviceMemoryInfo>()) {
      available_host = memory->system_available_bytes;
    }
  }
  if (automatic_host) {
    const bool mips = luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode);
    std::uint64_t decoded = 0u;
    for (const auto &s : _sources) {
      if (s.load_failed || s.force_direct || s.is_ptex || native_page_source(s) || s.copy_blocks) continue;
      const bool floats = s.storage == io::DecodedImageStorage::float32 || s.probed_info.is_floating_point;
      const auto levels = mips ? vt_compute_mip_count(s.width, s.height) : 1u;
      decoded = saturating_add_u64(decoded,
          vt_decoded_level_bytes(s.width, s.height, floats, 0u, levels));
    }
    const auto future = saturating_add_u64(
        ledger.stage_d_steady_bytes(), ledger.stage_d_transient_scratch_bytes);
    host_cap = plan_vt_host_cache(host_cap, decoded, available_host, future);
    LUISA_INFO("[ResidencyPlanner] VT host auto: limit={} regular={} available={} known={} reserve={}",
               host_cap, decoded, available_host.value_or(0u), available_host.has_value(), future);
  }
  if (native_cache) {
    const auto available = available_host.value_or(0u);
    const bool pressure = std::any_of(_pools.begin(), _pools.end(),
        [](const auto &p) { return p.config.eviction_possible; });
    const auto budget = vt_native_budget(_options.host_decoded_cache_budget_bytes, available,
        _options.gpu_cache_budget_bytes, _options.native_page_limit_bytes, native && pressure);
    if (budget || !_options.native_page_file.empty()) {
      const auto ceiling = budget ? vt_native_reuse_limit(
          _options.host_decoded_cache_budget_bytes, available, _options.native_page_limit_bytes) : 0u;
      _native_pages = std::make_unique<VtNativePages>(budget, ceiling);
      const auto open_start = InitClock::now();
      // Opening independent immutable packs is safe by default. Respect
      // an explicit serial compile and fall back to it on unknown RAM.
      const bool parallel_packs = parallel_probe || !std::getenv("PSYCLES_PARALLEL_COMPILE");
      if (!_options.native_page_file.empty() &&
          !_native_pages->open(io::image_path_from_utf8(_options.native_page_file),
                               _options.native_pack_limit_bytes, false, regular,
                               parallel_packs ? probe_limit : 1u, available / 16u)) {
        LUISA_WARNING("VT demand pack unavailable, reading source tiles on demand.");
      }
      LUISA_INFO("VT native EXR pages: host_budget={} available={} recording={} indexed={} "
                 "regular={} reuse_limit={} open_ms={:.3f} scan_width={}",
                 budget, available, _native_pages->writing(), _native_pages->indexed(), regular, ceiling,
                 init_ms(open_start, InitClock::now()), _native_pages->scan_width());
      if (!_options.native_warm_file.empty() && _native_pages->indexed() == 0u)
        warm_native_pages();
    }
  }
}

void VirtualTextureCache::Impl::sync_prepack_stats() noexcept {
  if (_prepack_cache) {
    const auto s = _prepack_cache->stats();
    _stats.prepack_hits = s.hits;
    _stats.prepack_misses = s.misses;
    _stats.prepack_evictions = s.evictions;
    _stats.prepack_resident_bytes = s.resident_bytes;
    _stats.peak_prepack_resident_bytes =
        std::max(_stats.peak_prepack_resident_bytes, s.resident_bytes);
  }
}

void VirtualTextureCache::Impl::warm_prepack_on_init() noexcept {
  if (!_prepack_cache || _pages.empty()) {
    return;
  }
  const std::uint32_t P = _physical_tile_size;
  const std::uint64_t saved_decode_evictions = _stats.host_decode_evictions;

  if (_options.prepack_mode == LuisaVirtualTexturePrepackMode::disk &&
      _prepack_disk && _prepack_disk->enabled()) {
    // A disk file holds one mip/extension of one source. Collect missing
    // files by source so we only decode the image once, even for many mips.
    std::vector<std::vector<std::size_t>> missing(_sources.size());
    for (std::size_t pid = 0u; pid < _pages.size(); ++pid) {
      const auto &pm = _pages[pid];
      if (pm.is_ptex) {
        continue;
      }
      const auto &key = _page_prepack_keys[pid].image;
      if (pid != 0u && _page_prepack_keys[pid - 1u].image == key) {
        continue;
      }
      if (!_prepack_disk->has_valid_file(key, pm.tiles_x, pm.tiles_y)) {
        missing[pm.source_index].push_back(pid);
      }
    }

    // Keep parallel decoding within the decoded-image budget. An oversized
    // source runs alone. A zero budget retains the unlimited-cache behavior.
    const auto limit = _options.host_decoded_cache_budget_bytes;
    std::vector<std::uint32_t> batch;
    std::uint64_t bytes = 0u;
    auto flush = [&]() noexcept {
      if (batch.empty()) {
        return;
      }
      trim_host_decoded_cache(batch, bytes);
      std::vector<std::uint32_t> undecoded;
      for (const auto index : batch) {
        if (!_sources[index].has_mip()) {
          undecoded.push_back(index);
        }
      }
      decode_sources_batch(undecoded);
      for (const auto index : batch) {
        const auto &src = _sources[index];
        if (!src.has_mip() || src.load_failed) {
          continue;
        }
        for (const auto pid : missing[index]) {
          const auto &pm = _pages[pid];
          const auto &key = _page_prepack_keys[pid].image;
          if (_prepack_disk->has_valid_file(key, pm.tiles_x, pm.tiles_y)) {
            continue;
          }
          const auto mv = source_mip_view(src, pm.mip_level);
          if (_prepack_disk->ensure_image_file(
                  key, mv.unorm8_pixels, mv.float_pixels, pm.tiles_x, pm.tiles_y,
                  _gpu_bc.get())) {
            ++_stats.prepack_disk_writes;
          }
        }
      }
      batch.clear();
      bytes = 0u;
    };
    for (std::uint32_t i = 0u; i < missing.size(); ++i) {
      const auto &src = _sources[i];
      if (missing[i].empty() || src.load_failed) {
        continue;
      }
      const auto levels = luisa_texture_mip_mode_uses_mipmaps(_options.mip_mode)
                              ? (src.blocks.levels ? src.blocks.levels
                                                   : vt_compute_mip_count(src.width, src.height))
                              : 1u;
      const auto stride = src.storage == io::DecodedImageStorage::unorm8 ? 4u : 16u;
      std::uint64_t size = 0u;
      for (std::uint32_t m = 0u; m < levels; ++m) {
        size += static_cast<std::uint64_t>(vt_mip_extent(src.width, m)) *
                vt_mip_extent(src.height, m) * stride;
      }
      if (limit && (bytes >= limit || size > limit - bytes)) {
        flush();
      }
      batch.push_back(i);
      bytes += size;
    }
    flush();
    trim_host_decoded_cache(std::span<const std::uint32_t>{});
  } else {
    std::vector<std::uint32_t> all_virtual_sources;
    for (std::uint32_t si = 0u; si < _sources.size(); ++si) {
      const auto &src = _sources[si];
      if (!src.load_failed && !src.force_direct && !src.has_mip()) {
        all_virtual_sources.push_back(si);
      }
    }
    if (!all_virtual_sources.empty()) {
      decode_sources_batch(all_virtual_sources);
    }
  }

  // Pack warm tiles up to host_prepacked_cache_budget_bytes across virtual pages.
  const std::uint64_t budget = _options.host_prepacked_cache_budget_bytes;
  if (budget > 0ull) {
    std::uint64_t packed_bytes = 0ull;
    constexpr std::size_t kWarmBatch = 256u;
    std::size_t max_tb = 1u;
    for (const auto &pr : _pools) {
      max_tb = std::max<std::size_t>(max_tb, pr.config.tile_bytes);
    }
    std::vector<std::uint8_t> scratch;
    for (std::size_t base = 0u; base < _pages.size() && packed_bytes < budget;
         base += kWarmBatch) {
      const std::size_t count = std::min(kWarmBatch, _pages.size() - base);
      scratch.resize(count * max_tb);
      std::array<std::uint8_t, kWarmBatch> skipped{};
      psycles::parallel_for(count, [&](std::size_t off) {
        const std::size_t pid = base + off;
        const auto &pm = _pages[pid];
        const auto &src = _sources[pm.source_index];
        std::uint8_t *dst = scratch.data() + off * max_tb;
        const std::size_t tb = _pools[pm.pool_index].config.tile_bytes;
        if (!pm.is_ptex &&
            _options.prepack_mode == LuisaVirtualTexturePrepackMode::disk &&
            _prepack_disk &&
            _prepack_disk->has_valid_file(_page_prepack_keys[pid].image,
                                          pm.tiles_x, pm.tiles_y)) {
          if (_prepack_disk->read_single_page(
                  _page_prepack_keys[pid], pm.tiles_x, pm.tiles_y,
                  std::span<std::uint8_t>{dst, tb})) {
            return;
          }
        }
        if (pm.is_ptex && pm.ptex_page_index < _ptex_pages.size()) {
          std::string pack_err;
          if (!vt_pack_ptex_page(
                  _ptex_ctx, _ptex_source_paths,
                  _ptex_pages[pm.ptex_page_index], _ptex_shelf_slots, P,
                  _logical_tile_size, _tile_border, pm.format,
                  std::span<std::uint8_t>{dst, tb}, nullptr, &pack_err)) {
            record_fatal_error(pack_err);
          }
        } else if (!src.has_mip() || src.load_failed) {
          // A failed disk read with an evicted source is an ordinary demand
          // miss. Do not cache texels built from an empty pixel buffer.
          skipped[off] = 1u;
        } else {
          const auto mv = source_mip_view(src, pm.mip_level);
          vt_pack_tile_formatted(
              mv.unorm8_pixels, mv.float_pixels, mv.width, mv.height,
              pm.tile_x, pm.tile_y, pm.extension, P, _logical_tile_size,
              _tile_border, pm.format, std::span<std::uint8_t>{dst, tb});
        }
      });
      for (std::size_t off = 0u; off < count; ++off) {
        if (skipped[off]) {
          continue;
        }
        const std::size_t pid = base + off;
        const std::size_t tb =
            _pools[_pages[pid].pool_index].config.tile_bytes;
        if (packed_bytes + tb > budget) {
          break;
        }
        const std::uint8_t *dst = scratch.data() + off * max_tb;
        if (_prepack_cache->insert_warm_tile(
                _page_prepack_keys[pid],
                std::span<const std::uint8_t>{dst, tb}, false)) {
          packed_bytes += tb;
        } else {
          packed_bytes = budget;
          break;
        }
      }
    }
  }
  // Warm-init cost belongs to initialization rather than render integration time.
  _stats.decode_ms = 0.0;
  _stats.prepack_disk_ms = 0.0;
  if (_gpu_bc) {
    _gpu_bc->reset_stats();
  }
  _stats.host_decode_evictions = saved_decode_evictions;
  sync_prepack_stats();
}

bool VirtualTextureCache::Impl::is_virtual_binding(
    std::int32_t binding_id) const noexcept {
  if (binding_id < 0 ||
      static_cast<std::size_t>(binding_id) >= _descs.size()) {
    return false;
  }
  return (_descs[static_cast<std::size_t>(binding_id)].flags &
          vt_desc_flag_virtual) != 0u;
}

// VirtualTextureCache::stats_json() is implemented in virtual_texture_cache_mipmap.cpp.

void VirtualTextureCache::Impl::dump_profile_if_enabled() const noexcept {
  if (_profiler) {
    _profiler->write_json();
  }
}

std::uint64_t VirtualTextureCache::Impl::query_timeline_submit_seq() const noexcept {
  if (!_timeline_active || !_device) {
    return 0ull;
  }
  const auto res = _device.impl()->query("timeline_submit_seq");
  if (res.empty()) {
    return 0ull;
  }
  return static_cast<std::uint64_t>(std::strtoull(res.c_str(), nullptr, 10));
}

void VirtualTextureCache::Impl::register_timeline_labels_if_active() const noexcept {
  if (_timeline_labels_registered || !_device) {
    return;
  }
  if (!_timeline_active) {
    return;
  }
  _timeline_labels_registered = true;
  auto lbl = [&](const char *kind, std::uint64_t handle, const char *name) noexcept {
    if (handle == 0ull || handle == luisa::compute::invalid_resource_handle) {
      return;
    }
    char qbuf[192];
    std::snprintf(qbuf, sizeof(qbuf), "timeline_label:%s:%llu:%s", kind,
                  static_cast<unsigned long long>(handle), name);
    static_cast<void>(_device.impl()->query(qbuf));
  };
  if (_clear_u32_shader) { lbl("shader", _clear_u32_shader.handle(), "vt_clear_u32"); }
  if (_upload_byte4_shader) { lbl("shader", _upload_byte4_shader.handle(), "vt_upload_byte4"); }
  if (_upload_float4_shader) { lbl("shader", _upload_float4_shader.handle(), "vt_upload_float4"); }
  if (_collect_aux_pairs_shader) {
    lbl("shader", _collect_aux_pairs_shader.handle(), "vt_collect_aux_pairs");
  }
  if (_apply_page_table_updates_shader) {
    lbl("shader", _apply_page_table_updates_shader.handle(), "vt_apply_pt_or_epoch");
  }
  lbl("buffer", _demand_hist.handle(), "vt_demand_hist");
  lbl("buffer", _aux_demand_hist.handle(), "vt_aux_demand_hist");
  lbl("buffer", _miss_bitset.handle(), "vt_miss_bitset");
  lbl("buffer", _slot_epoch.handle(), "vt_slot_epoch");
  lbl("buffer", _current_epoch.handle(), "vt_current_epoch");
  lbl("buffer", _page_table.handle(), "vt_page_table");
  lbl("buffer", _pool_configs.handle(), "vt_pool_configs");
  lbl("buffer", _image_descs_buffer.handle(), "vt_image_descs");
  if (_use_pinned_readback) {
    lbl("buffer", _readback_demand_hist.handle(), "vt_readback_demand_hist");
    lbl("buffer", _readback_aux_demand_hist.handle(), "vt_readback_aux_demand_hist");
    lbl("buffer", _readback_miss_bitset.handle(), "vt_readback_miss_bitset");
    lbl("buffer", _readback_slot_epoch.handle(), "vt_readback_slot_epoch");
  }
  for (const auto &pr : _pools) {
    for (std::size_t i = 0u; i < pr.staging.size(); ++i) {
      lbl("buffer", pr.staging[i].handle(), "vt_staging");
      lbl("buffer", pr.upload_meta[i].handle(), "vt_upload_meta");
      if (i < pr.device_staging.size()) {
        lbl("buffer", pr.device_staging[i].handle(), "vt_dev_staging");
      }
    }
    for (const auto &atlas : pr.config.atlases) {
      lbl("texture", atlas.handle(),
          pr.config.is_high_precision ? "vt_atlas_hp" : "vt_atlas_lp");
    }
  }
  for (std::size_t i = 0u; i < _meta_ring_size; ++i) {
    lbl("buffer", _page_table_updates[i].handle(), "vt_page_table_updates");
    lbl("buffer", _slot_epoch_updates[i].handle(), "vt_slot_epoch_updates");
  }
  for (const auto &slot : _async_slots) {
    if (slot.pinned_demand_hist_ptr != nullptr) {
      lbl("buffer", slot.demand_hist.handle(), "vt_async_rb_demand");
      lbl("buffer", slot.miss_bitset.handle(), "vt_async_rb_bitset");
      lbl("buffer", slot.slot_epoch.handle(), "vt_async_rb_epoch");
    }
  }
}

namespace {

bool VtWavefrontExtensionHandler::submit_async(
    const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept {
  _queue_trace.dispatch("VT async", ctx);
  return _cache && _cache->submit_async_wavefront_collect(ctx, collect_shader());
}

void VtWavefrontExtensionHandler::on_async_scheduler_progress(
    const coro::WavefrontCoroSchedulerSnapshot &snapshot,
    bool waiting_for_progress) noexcept {
  if (_cache) {
    _cache->notify_async_scheduler_progress(snapshot, waiting_for_progress);
  }
}

coro::WavefrontCoroAsyncPollResult
VtWavefrontExtensionHandler::poll_async() noexcept {
  return _cache ? _cache->poll_async_wavefront()
                : coro::WavefrontCoroAsyncPollResult::idle;
}

bool VtWavefrontExtensionHandler::poll_async_ready(
    coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept {
  return _cache && _cache->poll_async_wavefront_ready(out_ticket);
}

void VtWavefrontExtensionHandler::wait_async() noexcept {
  if (_cache) {
    _cache->wait_async_wavefront();
  }
}

bool VtWavefrontExtensionHandler::wait_async_any(
    coro::WavefrontCoroAsyncBatchTicket &out_ticket) noexcept {
  return _cache && _cache->wait_async_wavefront_any(out_ticket);
}

void VtWavefrontExtensionHandler::publish_async(
    const coro::WavefrontCoroAsyncPublishContext &ctx) noexcept {
  if (_cache) {
    _cache->publish_async_wavefront(ctx);
  }
}

void VtWavefrontExtensionHandler::dispatch(
    const coro::WavefrontCoroExtensionDispatchContext &ctx) noexcept {
  _queue_trace.dispatch("VT", ctx);
  if (_cache) {
    _cache->dispatch_wavefront_collect(ctx, collect_shader());
  }
}

} // namespace

void VirtualTextureCache::Impl::encode_wavefront_filter_ready(
    const coro::WavefrontCoroAdvanceFilterContext &ctx,
    const FilterReadyShader &filter_shader) noexcept {
  if (!has_virtual_images() || ctx.frame_count == 0u) {
    return;
  }
  ctx.command_list
      << filter_shader(ctx.frame_buffer, ctx.frame_indices, _page_table,
                       ctx.ready_flags, ctx.frame_capacity, ctx.frame_count)
             .dispatch(ctx.frame_count);
}

std::uint32_t VirtualTextureCache::Impl::encode_wavefront_demand(
    CommandList &cmd,
    const coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) noexcept {
  const auto pages = static_cast<luisa::uint>(_pages.size());
  const bool ids = ctx.frame_count <= _demand_id_limit;
  if (!ids) { cmd << clear_u32(_demand_hist, pages); }
  cmd << collect_shader(ctx.frame_buffer, ctx.frame_indices, _demand_hist,
                        ctx.frame_capacity, ctx.frame_count)
             .dispatch(ctx.frame_count);
  ++_wf_collects;
  _wf_id_collects += ids;
  _wf_collect_frames += ctx.frame_count;
  _wf_dense_bytes += sizeof(luisa::uint) * pages;
  _wf_demand_bytes += sizeof(luisa::uint) * (ids ? ctx.frame_count : pages);
  return ids ? ctx.frame_count : 0u;
}

void VirtualTextureCache::Impl::dispatch_wavefront_collect(
    const coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) noexcept {
  if (!has_virtual_images() || ctx.frame_count == 0u) {
    return;
  }
  const std::uint64_t enter_ns =
      _profiler ? VtProfileRecorder::steady_ns() : 0ull;
  CommandList fallback_collect_cmd;
  CommandList *active_cmd =
      ctx.command_list != nullptr ? ctx.command_list : &fallback_collect_cmd;
  const auto demand_id_count = encode_wavefront_demand(*active_cmd, ctx, collect_shader);
  if (ctx.command_list == nullptr) {
    ctx.stream << fallback_collect_cmd.commit();
  }
  if (_profiler) {
    const ServiceProfileContext prof_ctx{
        .collect_enter_ns = enter_ns,
        .queued_fault_frames = ctx.frame_count,
        .snapshot = ctx.scheduler_snapshot};
    service_misses_impl(ctx.stream, MissSource::wavefront_demand,
                        ctx.command_list, &prof_ctx, demand_id_count);
  } else {
    service_misses_impl(ctx.stream, MissSource::wavefront_demand,
                        ctx.command_list, nullptr, demand_id_count);
  }
}

luisa::move_only_function<
    luisa::unique_ptr<coro::WavefrontCoroSchedulerExtensionHandler>(
        coro::WavefrontCoroExtensionPrepareContext &,
        const coro::WavefrontCoroExtensionStage &)>
VirtualTextureCache::make_wavefront_extension_handler() noexcept {
  auto self = shared_from_this();
  return [self = std::move(self)](
             coro::WavefrontCoroExtensionPrepareContext &ctx,
             const coro::WavefrontCoroExtensionStage &stage)
             -> luisa::unique_ptr<coro::WavefrontCoroSchedulerExtensionHandler> {
    if (!stage.extension ||
        stage.extension->schema() != vt_extension_schema) {
      return nullptr;
    }
    const auto &page_binding = stage.binding(vt_extension_binding);
    const auto pieces = page_binding.pieces();
    const bool single_field =
        (pieces.size() == 1u) && (pieces.front().bit_offset == 0u) &&
        (pieces.front().logical_type == Type::of<luisa::uint>()) &&
        (pieces.front().physical_type == Type::of<luisa::uint>());
    const std::uint32_t field_index =
        single_field ? static_cast<std::uint32_t>(pieces.front().field_index)
                     : 0u;
    const auto fields = page_binding.reconstruct_slots();
    const auto &layout = ctx.frame_layout;

    std::uint64_t hash = 14695981039346656037ull;
    const auto mix_u64 = [&](std::uint64_t v) noexcept {
      hash ^= v;
      hash *= 1099511628211ull;
    };
    mix_u64(layout.has_runtime_capacity() ? 1ull : 0ull);
    if (single_field) {
      mix_u64(layout.field_offsets[field_index]);
      mix_u64(layout.field_strides[field_index]);
      mix_u64(field_index < layout.field_capacity_strides.size()
                  ? layout.field_capacity_strides[field_index]
                  : 0ull);
    } else {
      for (const auto f : fields) {
        mix_u64(f);
        mix_u64(f < layout.field_offsets.size() ? layout.field_offsets[f] : 0ull);
        mix_u64(f < layout.field_strides.size() ? layout.field_strides[f] : 0ull);
        mix_u64(f < layout.field_capacity_strides.size()
                    ? layout.field_capacity_strides[f]
                    : 0ull);
      }
    }

    const Impl::CollectShaderKey key{
        .soa = ctx.global_memory_soa,
        .single_field = single_field,
        .field_index = single_field ? field_index : 0u,
        .layout_hash = hash,
        .frame_desc = single_field ? nullptr : &ctx.frame_desc,
        .boundary_index =
            (single_field || stage.boundary == nullptr)
                ? 0u
                : static_cast<luisa::uint>(stage.boundary->index)};

    const CollectShader *cached_ptr = nullptr;
    const FilterReadyShader *cached_filter_ptr = nullptr;
    for (const auto &entry : self->_impl->_collect_shader_cache) {
      if (entry.key == key) {
        cached_ptr = &entry.shader;
        cached_filter_ptr = &entry.filter_shader;
        break;
      }
    }

    if (cached_ptr == nullptr) {
      const auto total_pages = static_cast<luisa::uint>(self->_impl->_pages.size());
      const coro::CoroSlotAccess *binding_ptr = &page_binding;
      const luisa::compute::CoroFrameDesc *desc_ptr = &ctx.frame_desc;
      luisa::vector<size_t> fields_copy{fields.begin(), fields.end()};
      auto emit_read_page_id =
          [single_field, field_index, binding_ptr, desc_ptr,
           fields_copy = std::move(fields_copy), layout,
           frame_soa = ctx.global_memory_soa](
              const ByteBufferVar &storage, const UInt &idx,
              const UInt &capacity) noexcept -> UInt {
        if (single_field) {
          return layout.has_runtime_capacity()
                     ? coro::coro_frame_read_field<luisa::uint>(
                           storage, idx, capacity, layout, frame_soa,
                           field_index)
                     : coro::coro_frame_read_field<luisa::uint>(
                           storage, idx, layout, frame_soa, field_index);
        }
        auto frame = luisa::compute::CoroFrame::create(desc_ptr);
        if (layout.has_runtime_capacity()) {
          coro::coro_frame_load_into(frame, storage, idx, capacity, layout,
                                     frame_soa, fields_copy, false, false);
        } else {
          coro::coro_frame_load_into(frame, storage, idx, layout, frame_soa,
                                     fields_copy, false, false);
        }
        return binding_ptr->read<luisa::uint>(frame);
      };
      const auto id_limit = self->_impl->_demand_id_limit;
      const auto warp_size = self->_impl->_warp_size;
      Kernel1D collect = [total_pages, emit_read_page_id, id_limit, warp_size](
                             ByteBufferVar storage, BufferUInt indices,
                             BufferUInt demand_hist, UInt capacity,
                             UInt n) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto x = dispatch_x();
        $if(x >= n) { $return(); };
        const auto idx = indices.read(x);
        const auto page_id = emit_read_page_id(storage, idx, capacity);
        if (id_limit != 0u) {
          $if(n <= id_limit) {
            // Every dispatched lane writes, including invalid IDs. The host
            // discards invalid IDs so the reused prefix never needs clearing.
            demand_hist.write(x, page_id);
            $return();
          };
        }
        $if(page_id < total_pages) {
          warp_aggregated_increment(demand_hist, page_id, warp_size);
        };
      };
      Kernel1D filter_ready = [total_pages, emit_read_page_id](
                                  ByteBufferVar storage, BufferUInt indices,
                                  BufferUInt page_table, BufferUInt ready_flags,
                                  UInt capacity, UInt n) noexcept {
        set_block_size(256u, 1u, 1u);
        const auto x = dispatch_x();
        $if(x >= n) { $return(); };
        const auto idx = indices.read(x);
        const auto page_id = emit_read_page_id(storage, idx, capacity);
        UInt ready = def(1u);
        $if(page_id < total_pages) {
          ready = select(
              0u, 1u, (page_table.read(page_id) & vt_page_resident_bit) != 0u);
        };
        ready_flags.write(x, ready);
      };
      auto &emplaced = self->_impl->_collect_shader_cache.emplace_back(Impl::CollectShaderEntry{
          .key = key,
          .shader = ctx.device.compile(
              collect, with_cost_model_option(ctx.device, ctx.shader_option, "vt_collect")),
          .filter_shader = ctx.device.compile(
              filter_ready, with_cost_model_option(ctx.device, ctx.shader_option, "vt_filter_ready"))});
      cached_ptr = &emplaced.shader;
      cached_filter_ptr = &emplaced.filter_shader;
      if (execution_policy(ctx.device).properties.timeline_active) {
        char qbuf[192];
        std::snprintf(qbuf, sizeof(qbuf), "timeline_label:shader:%llu:vt_collect",
                      static_cast<unsigned long long>(emplaced.shader.handle()));
        static_cast<void>(ctx.device.impl()->query(qbuf));
        std::snprintf(
            qbuf, sizeof(qbuf), "timeline_label:shader:%llu:vt_filter_ready",
            static_cast<unsigned long long>(emplaced.filter_shader.handle()));
        static_cast<void>(ctx.device.impl()->query(qbuf));
      }
    }

    luisa::vector<size_t> reconstruct_copy{fields.begin(), fields.end()};
    return luisa::make_unique<VtWavefrontExtensionHandler>(
        self, single_field, field_index, layout, ctx.global_memory_soa,
        &ctx.frame_desc, &page_binding, std::move(reconstruct_copy),
        Shader1D<ByteBuffer, Buffer<luisa::uint>, Buffer<luisa::uint>,
                 luisa::uint, luisa::uint>{},
        cached_ptr, cached_filter_ptr);
  };
}

VirtualTextureCache::Impl::~Impl() noexcept {
  if (_prepack_cache && _prepack_cache->ptex_hints) {
    _prepack_cache->ptex_hints->join();
  }
  stop_async_worker();
  stop_bg_decode_workers();
  if (_native_pages && _native_pages->writing() && _native_pages->disk_writes && !has_fatal_error()) {
    if (!_native_pages->publish()) LUISA_WARNING("VT could not publish demand pack.");
  }
  if (_use_copy_stream && _copy_stream) {
    _copy_stream.synchronize();
  }
  wait_all_upload_fences();
  if (_dstorage_stream) {
    if (_dstorage_event && _dstorage_event.last_fence() > 0ull) {
      _dstorage_event.synchronize();
    }
    _dstorage_stream.synchronize();
    std::lock_guard lock{_dstorage_mtx};
    _dstorage_files.clear();
  }
  dump_profile_if_enabled();
}


VirtualTextureCache::VirtualTextureCache(
    Device device,
    Stream &stream,
    const LuisaVirtualTextureCacheOptions &options,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    const compiler::cycles_svm::CompiledShaderTable *compilation,
    const RenderTuningConfig &tuning,
    std::vector<std::string> *diagnostics, bool defer_automatic_storage)
    : _impl{std::make_unique<Impl>(
          std::move(device), stream, options, probed_images,
          svm_image_handles, svm_image_bindings, compilation, tuning,
          diagnostics, defer_automatic_storage)} {}

VirtualTextureCache::~VirtualTextureCache() noexcept = default;

bool VirtualTextureCache::has_virtual_images() const noexcept {
  return _impl->has_virtual_images();
}
bool VirtualTextureCache::has_ptex_images() const noexcept {
  return _impl->has_ptex_images();
}
LuisaTextureMipMode VirtualTextureCache::mip_mode() const noexcept {
  return _impl->mip_mode();
}
bool VirtualTextureCache::async_worker_enabled() const noexcept {
  return _impl->async_worker_enabled();
}
std::uint32_t VirtualTextureCache::async_batch_slots() const noexcept {
  return _impl->async_batch_slots();
}
std::uint32_t VirtualTextureCache::current_async_in_flight_limit() const noexcept {
  return _impl->current_async_in_flight_limit();
}
LuisaVirtualTextureCopyQueueMode VirtualTextureCache::active_copy_queue_mode() const noexcept {
  return _impl->active_copy_queue_mode();
}
LuisaVirtualTextureCompressionMode VirtualTextureCache::active_compression_mode() const noexcept {
  return _impl->active_compression_mode();
}
bool VirtualTextureCache::prefer_deferred_entry_drain() const noexcept {
  return _impl->prefer_deferred_entry_drain();
}
bool VirtualTextureCache::filtered_advance_enabled() const noexcept {
  return _impl->filtered_advance_enabled();
}
bool VirtualTextureCache::eager_fallback_active() const noexcept {
  return _impl->eager_fallback_active();
}
bool VirtualTextureCache::is_virtual_binding(std::int32_t binding_id) const noexcept {
  return _impl->is_virtual_binding(binding_id);
}
std::size_t VirtualTextureCache::binding_count() const noexcept {
  return _impl->binding_count();
}
std::uint32_t VirtualTextureCache::physical_tile_size() const noexcept {
  return _impl->physical_tile_size();
}
std::uint32_t VirtualTextureCache::logical_tile_size() const noexcept {
  return _impl->logical_tile_size();
}
const VirtualTextureCacheStats &VirtualTextureCache::stats() const noexcept {
  return _impl->stats();
}
void VirtualTextureCache::dump_profile_if_enabled() const noexcept {
  _impl->dump_profile_if_enabled();
  if (const auto &cache = _impl->_ptex_reuse) {
    const auto lookups = cache->lookups.load(std::memory_order_relaxed);
    const auto hits = cache->hits.load(std::memory_order_relaxed);
    LUISA_INFO(
        "PSYCLES_VT_REUSE_JSON={{\"cache_bytes\":{},\"slots\":{},\"tile_bytes\":{},"
        "\"lookups\":{},\"hits\":{},\"misses\":{},\"fills\":{},\"evictions\":{},"
        "\"busy_bypasses\":{},\"reused_bytes\":{}}}",
        cache->allocated_bytes, cache->set_count * VtPtexReuseCache::ways, cache->tile_bytes,
        lookups, hits, lookups - hits, cache->fills.load(std::memory_order_relaxed),
        cache->evictions.load(std::memory_order_relaxed),
        cache->busy_bypasses.load(std::memory_order_relaxed), hits * cache->tile_bytes);
  }
  if (_impl->_prepack_cache && _impl->_prepack_cache->ptex_hints) {
    auto &hints = *_impl->_prepack_cache->ptex_hints;
    hints.join();
    const auto lookups = hints.lookups.load(std::memory_order_relaxed);
    const auto hits = hints.hits.load(std::memory_order_relaxed);
    LUISA_INFO(
        "PSYCLES_VT_HINTS requested={} selected={} packed={} failed={} "
        "lookups={} hits={} misses={} workers={} work_ms={:.3f} wait_ms={:.3f} cache_mib={:.3f}",
        hints.requested_pages, hints.tiles.size(), hints.packed_pages,
        hints.tiles.size() - hints.packed_pages, lookups, hits, lookups - hits,
        hints.workers, hints.work_ms, hints.wait_ms, hints.allocated_bytes / 1048576.0);
  }
  if (const auto *file = std::getenv("PSYCLES_VT_HINTS_OUT");
      file && *file && !_impl->_options.enable_async_worker) {
    if (!save_ptex_hints(*_impl, file)) {
      LUISA_WARNING("PSYCLES_VT_HINTS_OUT skipped (no pages, existing file or write failure): {}", file);
    }
  }
}
void VirtualTextureCache::Impl::record_fatal_error(
    std::string_view message) noexcept {
  {
    std::lock_guard lock{_fatal_error_mtx};
    if (_fatal_error_message.empty()) {
      _fatal_error_message = std::string(message);
    }
  }
  _fatal_error.store(true, std::memory_order_release);
}
bool VirtualTextureCache::has_fatal_error() const noexcept {
  return _impl && _impl->has_fatal_error();
}
std::string VirtualTextureCache::fatal_error_message() const {
  return _impl ? _impl->fatal_error_message() : std::string{};
}
std::uint32_t VirtualTextureCache::Impl::evict_pages_below_mip_for_test(
    Stream &stream, std::uint32_t min_keep_mip) {
  drain_async_if_in_flight(stream);
  stream << synchronize();
  std::uint32_t evicted = 0u;
  for (std::size_t pid = 0u; pid < _pages.size(); ++pid) {
    const luisa::uint entry = _host_page_table[pid];
    if ((entry & vt_page_resident_bit) == 0u) {
      continue;
    }
    const auto &pm = _pages[pid];
    bool evict = false;
    if (!pm.is_ptex) {
      evict = (pm.mip_level < min_keep_mip);
    } else if (pm.ptex_page_index < _ptex_pages.size()) {
      const auto &pp = _ptex_pages[pm.ptex_page_index];
      if (!pp.is_shelf) {
        evict = (pp.mip_level < min_keep_mip);
      } else {
        const std::size_t s_end = std::min<std::size_t>(
            pp.shelf_begin + pp.shelf_count, _ptex_shelf_slots.size());
        for (std::size_t si = pp.shelf_begin; si < s_end; ++si) {
          if (_ptex_shelf_slots[si].mip_level < min_keep_mip) {
            evict = true;
            break;
          }
        }
      }
    }
    if (!evict) {
      continue;
    }
    _host_page_table[pid] = 0u;
    const luisa::uint slot = entry & vt_page_slot_mask;
    if (pm.pool_index < _pools.size() &&
        slot < _pools[pm.pool_index].host_slots.size()) {
      _pools[pm.pool_index].host_slots[slot] = vt_invalid_page;
      _pools[pm.pool_index].host_slot_meta[slot] = PoolSlotMeta{};
    }
    ++evicted;
  }
  const std::uint32_t total_pages =
      static_cast<std::uint32_t>(std::max<std::size_t>(_pages.size(), 1u));
  const std::uint32_t bitset_words = (total_pages + 31u) / 32u;
  std::fill(_host_miss_bitset.begin(), _host_miss_bitset.end(), 0u);
  std::fill(_host_demand_hist.begin(), _host_demand_hist.end(), 0u);
  std::fill(_host_aux_demand_hist.begin(), _host_aux_demand_hist.end(), 0u);
  stream << _page_table.view(0u, _host_page_table.size()).copy_from(luisa::span{_host_page_table})
         << clear_u32(_miss_bitset, bitset_words)
         << clear_u32(_demand_hist, total_pages)
         << clear_u32(_aux_demand_hist, total_pages)
         << synchronize();
  return evicted;
}
void VirtualTextureCache::Impl::invalidate_host_cache_for_test(Stream &stream) {
  if (_prepack_cache && _prepack_cache->ptex_hints) {
    _prepack_cache->ptex_hints->join();
    _stats.host_allocated_vt_bytes -= _prepack_cache->ptex_hints->allocated_bytes;
  }
  drain_async_if_in_flight(stream);
  stream << synchronize();
  std::fill(_host_page_table.begin(), _host_page_table.end(), 0u);
  for (auto &pr : _pools) {
    pr.used_slots = 0u;
    std::fill(pr.host_slots.begin(), pr.host_slots.end(), vt_invalid_page);
    std::fill(pr.host_slot_meta.begin(), pr.host_slot_meta.end(), PoolSlotMeta{});
  }
  for (auto &src : _sources) {
    src.min_resident_mip = src.is_ptex ? 0u : vt_max_mip_levels;
    src.unorm8_pixels.clear();
    src.unorm8_pixels.shrink_to_fit();
    src.float_pixels.clear();
    src.float_pixels.shrink_to_fit();
    src.unorm8_mips.clear();
    src.unorm8_mips.shrink_to_fit();
    src.float4_mips.clear();
    src.float4_mips.shrink_to_fit();
    src.base_decoded_bytes = src.tail_mips_bytes = 0u;
  }
  _host_decoded_bytes = 0u;
  if (_native_pages) _native_pages->clear_memory();
  if (_ptex_reuse) {
    _stats.host_allocated_vt_bytes -= _ptex_reuse->allocated_bytes;
    _ptex_reuse.reset();
  }
  _prepack_cache.reset();
  _prepack_disk.reset();
#ifdef PSYCLES_HAS_PTEX
  {
    std::lock_guard lock{_ptex_ctx.io_mtx};
    if (_ptex_ctx.cache != nullptr) {
      _ptex_ctx.cache->release();
      _ptex_ctx.cache = nullptr;
    }
  }
#endif
  const std::uint32_t total_pages =
      static_cast<std::uint32_t>(std::max<std::size_t>(_pages.size(), 1u));
  const std::uint32_t bitset_words = (total_pages + 31u) / 32u;
  std::fill(_host_miss_bitset.begin(), _host_miss_bitset.end(), 0u);
  std::fill(_host_demand_hist.begin(), _host_demand_hist.end(), 0u);
  std::fill(_host_aux_demand_hist.begin(), _host_aux_demand_hist.end(), 0u);
  stream << _page_table.view(0u, _host_page_table.size()).copy_from(luisa::span{_host_page_table})
         << clear_u32(_miss_bitset, bitset_words)
         << clear_u32(_demand_hist, total_pages)
         << clear_u32(_aux_demand_hist, total_pages)
         << synchronize();
}
std::uint32_t VirtualTextureCache::evict_pages_below_mip_for_test(
    Stream &stream, std::uint32_t min_keep_mip) {
  return _impl ? _impl->evict_pages_below_mip_for_test(stream, min_keep_mip) : 0u;
}
void VirtualTextureCache::invalidate_host_cache_for_test(Stream &stream) {
  if (_impl) {
    _impl->invalidate_host_cache_for_test(stream);
  }
}
void VirtualTextureCache::prepare_timeline_labels_host() const noexcept {
  _impl->prepare_timeline_labels_host();
}
bool VirtualTextureCache::has_profiler() const noexcept {
  return _impl->has_profiler();
}
void VirtualTextureCache::encode_wavefront_filter_ready(
    const coro::WavefrontCoroAdvanceFilterContext &ctx,
    const FilterReadyShader &filter_shader) noexcept {
  _impl->encode_wavefront_filter_ready(ctx, filter_shader);
}
void VirtualTextureCache::dispatch_wavefront_collect(
    const coro::WavefrontCoroExtensionDispatchContext &ctx,
    const CollectShader &collect_shader) noexcept {
  _impl->dispatch_wavefront_collect(ctx, collect_shader);
}

DirectPtexStore::Impl::Impl(
    Device device,
    Stream &stream,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    LuisaTextureMipMode mip_mode,
    std::uint32_t physical_tile_size,
    std::vector<std::string> &diagnostics,
    std::uint32_t ptex_max_anisotropy)
    : _device{std::move(device)},
      _mip_mode{mip_mode},
      _ptex_max_anisotropy{std::max(ptex_max_anisotropy, 1u)},
      _physical_tile_size{std::clamp(
          std::bit_ceil(std::clamp(physical_tile_size, 32u, 256u)),
          32u, 256u)},
      _tile_border{vt_border_size},
      _logical_tile_size{_physical_tile_size - 2u * _tile_border} {
  std::unordered_map<std::uint64_t, std::uint32_t> id_to_ptex;
  struct DirectPtexSource {
    contract::ImageId id{};
    std::string source_path;
    VtTileFormat format{VtTileFormat::rgba8};
    std::uint32_t face_count{};
    std::uint8_t u_bm{};
    std::uint8_t v_bm{};
    std::uint32_t face_offset{};
    std::uint32_t mip_offset{};
    std::uint32_t mip_count{};
    std::uint32_t page_begin{};
    std::uint32_t page_count{};
    bool load_failed{false};
  };
  std::vector<DirectPtexSource> sources;
  for (const auto &img : probed_images) {
    if (!img.is_ptex) {
      continue;
    }
    const std::uint32_t idx = static_cast<std::uint32_t>(sources.size());
    id_to_ptex.emplace(img.id.value, idx);
    DirectPtexSource s;
    s.id = img.id;
    s.source_path = img.source_path;
    s.load_failed = img.load_failed;
    if (!s.load_failed) {
      PtexProbedMetadata pm{};
      std::string err;
      if (!vt_probe_ptex_metadata(s.source_path, pm, &err)) {
        s.load_failed = true;
        diagnostics.push_back(
            "DirectPtexStore failed to probe '" + s.source_path + "': " + err);
      } else {
        s.format = pm.format;
        s.face_count = pm.face_count;
        s.u_bm = pm.u_border_mode;
        s.v_bm = pm.v_border_mode;
      }
    }
    sources.push_back(std::move(s));
  }
  if (sources.empty()) {
    return;
  }

  _descs.resize(svm_image_handles.size());
  std::vector<std::uint32_t> binding_source_idx(
      svm_image_handles.size(), std::numeric_limits<std::uint32_t>::max());
  std::array<std::vector<std::uint32_t>, kVtTileFormatCount> sources_by_fmt;
  std::vector<std::uint8_t> source_queued(sources.size(), 0u);
  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    const auto &h = svm_image_handles[i];
    const auto &b = svm_image_bindings[i];
    auto &desc = _descs[i];
    desc.direct_texture_slot = b.texture_slot;
    const auto interp = b.sampler & cycles_svm_image_interpolation_mask;
    const bool is_ptex = (b.sampler & cycles_svm_image_ptex_flag) != 0u;
    if (h.nishita || !is_ptex) {
      continue;
    }
    const auto it = id_to_ptex.find(h.resource_id);
    if (it == id_to_ptex.end() || sources[it->second].load_failed) {
      desc.flags = (interp & 0x3u) | vt_desc_flag_ptex | vt_desc_flag_load_failed;
      continue;
    }
    const std::uint32_t sidx = it->second;
    const auto &s = sources[sidx];
    _has_ptex_images = true;
    desc.width = s.face_count;
    desc.height = 1u;
    desc.flags = (interp & 0x3u) | vt_desc_flag_ptex |
                 (s.format == VtTileFormat::float4 ? vt_desc_flag_float4 : 0u);
    desc.pad0 = static_cast<luisa::uint>(s.u_bm) |
                (static_cast<luisa::uint>(s.v_bm) << 2u);
    binding_source_idx[i] = sidx;
    if (source_queued[sidx] == 0u) {
      source_queued[sidx] = 1u;
      sources_by_fmt[static_cast<std::size_t>(s.format)].push_back(sidx);
    }
  }
  if (!_has_ptex_images) {
    return;
  }

  std::vector<PtexPageDesc> ptex_pages;
  std::vector<PtexShelfSlot> ptex_shelf_slots;
  std::vector<std::uint32_t> source_pool_idx(sources.size(), 0u);
  std::uint32_t page_cursor = 0u;
  for (std::size_t fi = 0u; fi < kVtTileFormatCount; ++fi) {
    const auto &fmt_sources = sources_by_fmt[fi];
    if (fmt_sources.empty()) {
      continue;
    }
    const auto fmt = static_cast<VtTileFormat>(fi);
    const std::uint32_t pool_idx = static_cast<std::uint32_t>(_pools.size());
    _pools.emplace_back();
    auto &pc = _pools.back();
    pc.format = fmt;
    pc.swizzle = vt_tile_format_swizzle(fmt);
    pc.is_high_precision = vt_tile_format_is_high_precision(fmt);
    pc.atlas_storage = vt_tile_format_storage(fmt);
    pc.tile_bytes = vt_tile_format_bytes(_physical_tile_size, fmt);
    pc.tile_staging_u32s =
        (pc.tile_bytes + static_cast<std::uint32_t>(sizeof(luisa::uint)) - 1u) /
        static_cast<std::uint32_t>(sizeof(luisa::uint));
    pc.page_begin = page_cursor;

    for (const std::uint32_t sidx : fmt_sources) {
      source_pool_idx[sidx] = pool_idx;
      const std::uint32_t psrc_idx =
          static_cast<std::uint32_t>(_ptex_source_paths.size());
      _ptex_source_paths.push_back(sources[sidx].source_path);
      PtexLayoutBuildResult layout{};
      vt_build_ptex_source_layout(
          _ptex_ctx, sidx, psrc_idx, sources[sidx].source_path, _mip_mode,
          _physical_tile_size, _logical_tile_size, _ptex_faces, _ptex_mips,
          _ptex_const_faces, ptex_pages, ptex_shelf_slots, layout, diagnostics);
      sources[sidx].face_offset = layout.face_offset;
      sources[sidx].face_count = layout.face_count;
      sources[sidx].mip_offset = layout.mip_offset;
      sources[sidx].mip_count = layout.mip_count;
      sources[sidx].page_begin = layout.page_begin;
      sources[sidx].page_count = layout.page_count;
      const std::int64_t shift = static_cast<std::int64_t>(page_cursor) -
                                 static_cast<std::int64_t>(layout.page_begin);
      for (std::uint32_t mi = 0u; mi < layout.mip_count; ++mi) {
        auto &mr = _ptex_mips[layout.mip_offset + mi];
        mr.page_offset = static_cast<luisa::uint>(
            static_cast<std::int64_t>(mr.page_offset) + shift);
      }
      page_cursor += layout.page_count;
    }
    pc.page_end = page_cursor;
    pc.virtual_pages = pc.page_end - pc.page_begin;
  }

  for (std::size_t i = 0u; i < svm_image_handles.size(); ++i) {
    const auto sidx = binding_source_idx[i];
    if (sidx != std::numeric_limits<std::uint32_t>::max()) {
      _descs[i].page_table_offset = sources[sidx].face_offset;
      _descs[i].width = sources[sidx].face_count;
      _descs[i].pool_index = source_pool_idx[sidx];
    }
  }

  _total_pages = ptex_pages.size();
  _total_const_faces = _ptex_const_faces.size();

  std::uint32_t next_bindless_slot = 0u;
  std::vector<luisa::uint> page_table_host(
      std::max<std::size_t>(page_cursor, 1u), 0u);
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    auto &pc = _pools[p];
    vt_init_pool_geometry(_device, pc, _physical_tile_size, pc.virtual_pages,
                          pc.virtual_pages, next_bindless_slot);
    for (std::uint32_t pid = pc.page_begin; pid < pc.page_end; ++pid) {
      const std::uint32_t slot = pid - pc.page_begin;
      page_table_host[pid] = vt_page_resident_bit | slot;
    }
  }

  const auto heap_slots = std::max<std::uint32_t>(next_bindless_slot, 1u);
  _atlas_heap = _device.create_bindless_array(heap_slots);
  for (const auto &pc : _pools) {
    for (std::size_t a = 0u; a < pc.atlases.size(); ++a) {
      const auto slot_base =
          pc.bindless_base + static_cast<std::uint32_t>(a) * 2u;
      _atlas_heap.emplace_on_update(slot_base, pc.atlases[a],
                                    Sampler::linear_point_edge());
      _atlas_heap.emplace_on_update(slot_base + 1u, pc.atlases[a],
                                    Sampler::point_edge());
      _allocated_vram_bytes += luisa::compute::pixel_storage_size(
          pc.atlas_storage,
          luisa::make_uint3(pc.atlas_widths[a], pc.atlas_heights[a], 1u));
    }
  }

  const auto cfg_count = std::max<std::size_t>(_pools.size(), 1u);
  const auto desc_count = std::max<std::size_t>(_descs.size(), 1u);
  if (_ptex_faces.empty()) {
    _ptex_faces.push_back(VtPtexFaceGpu{});
  }
  if (_ptex_mips.empty()) {
    _ptex_mips.push_back(VtPtexMipGpu{});
  }
  if (_ptex_const_faces.empty()) {
    _ptex_const_faces.push_back(luisa::make_float4(0.0f));
  }
  std::vector<VtPoolConfigGpu> cfg_upload(cfg_count);
  for (std::size_t p = 0u; p < _pools.size(); ++p) {
    cfg_upload[p] = vt_make_pool_config_gpu(_pools[p]);
  }
  std::vector<VtImageDescGpu> desc_upload(desc_count);
  if (!_descs.empty()) {
    std::copy(_descs.begin(), _descs.end(), desc_upload.begin());
  }
  _pool_configs = _device.create_buffer<VtPoolConfigGpu>(cfg_count);
  _image_descs_buffer = _device.create_buffer<VtImageDescGpu>(desc_count);
  _ptex_faces_buffer =
      _device.create_buffer<VtPtexFaceGpu>(_ptex_faces.size());
  _ptex_mips_buffer = _device.create_buffer<VtPtexMipGpu>(_ptex_mips.size());
  _ptex_const_faces_buffer =
      _device.create_buffer<luisa::float4>(_ptex_const_faces.size());
  _page_table = _device.create_buffer<luisa::uint>(page_table_host.size());
  _dummy_u32 = _device.create_buffer<luisa::uint>(1u);
  const luisa::uint zero_u32 = 0u;

  stream << _atlas_heap.update()
         << _pool_configs.copy_from(luisa::span{cfg_upload})
         << _image_descs_buffer.copy_from(luisa::span{desc_upload})
         << _ptex_faces_buffer.copy_from(luisa::span{_ptex_faces})
         << _ptex_mips_buffer.copy_from(luisa::span{_ptex_mips})
         << _ptex_const_faces_buffer.copy_from(luisa::span{_ptex_const_faces})
         << _page_table.copy_from(luisa::span{page_table_host})
         << _dummy_u32.copy_from(&zero_u32)
         << synchronize();

#ifdef PSYCLES_HAS_PTEX
  if (!ptex_pages.empty()) {
    bool need_upload_byte4 = false;
    bool need_upload_float4 = false;
    for (const auto &pc : _pools) {
      if (pc.virtual_pages == 0u || pc.atlases.empty()) {
        continue;
      }
      if (pc.format == VtTileFormat::float4) {
        need_upload_float4 = true;
      } else {
        need_upload_byte4 = true;
      }
    }
    VtUploadByte4Shader upload_byte4;
    if (need_upload_byte4) {
      upload_byte4 =
          compile_vt_upload_byte4_shader(_device, "vt_ptex_upload_byte4");
    }
    VtUploadFloat4Shader upload_float4;
    if (need_upload_float4) {
      upload_float4 =
          compile_vt_upload_float4_shader(_device, "vt_ptex_upload_float4");
    }

    constexpr std::uint32_t kSlabPages = 512u;
    std::uint32_t max_tile_u32s = 1u;
    for (const auto &pc : _pools) {
      max_tile_u32s = std::max(max_tile_u32s, pc.tile_staging_u32s);
    }
    auto staging_buf = _device.create_buffer<luisa::uint>(
        static_cast<std::size_t>(kSlabPages) * max_tile_u32s);
    auto meta_buf = _device.create_buffer<luisa::uint4>(kSlabPages);
    luisa::vector<luisa::uint> host_staging;
    luisa::vector<luisa::uint4> host_meta;

    std::vector<Ptex::PtexTexture *> preopened_txs(_ptex_source_paths.size(), nullptr);
    {
      std::lock_guard lock(_ptex_ctx.io_mtx);
      if (_ptex_ctx.cache == nullptr) {
        _ptex_ctx.cache = Ptex::PtexCache::create(64, 2048ull << 20, false);
      }
    }
    for (std::size_t si = 0u; si < _ptex_source_paths.size(); ++si) {
      Ptex::String perr;
      preopened_txs[si] =
          _ptex_ctx.cache != nullptr
              ? _ptex_ctx.cache->get(_ptex_source_paths[si].c_str(), perr)
              : Ptex::PtexTexture::open(_ptex_source_paths[si].c_str(), perr, false);
      if (preopened_txs[si] == nullptr) {
        diagnostics.push_back(
            "DirectPtexStore failed to open '" + _ptex_source_paths[si] +
            "': " + perr.c_str());
      }
    }
    struct PreopenedTxCleanup {
      std::vector<Ptex::PtexTexture *> *vec;
      ~PreopenedTxCleanup() {
        for (auto *t : *vec) {
          if (t != nullptr) {
            t->release();
          }
        }
      }
    } preopened_cleanup{&preopened_txs};

    for (std::size_t p = 0u; p < _pools.size(); ++p) {
      const auto &pc = _pools[p];
      if (pc.virtual_pages == 0u || pc.atlases.empty()) {
        continue;
      }
      const std::uint32_t tile_bytes = pc.tile_bytes;
      const std::uint32_t tile_u32s = pc.tile_staging_u32s;
      const std::size_t num_atlases = pc.atlases.size();
      host_staging.resize(static_cast<std::size_t>(kSlabPages) * tile_u32s);

      for (std::uint32_t offset = 0u; offset < pc.virtual_pages;
           offset += kSlabPages) {
        const std::uint32_t count =
            std::min(kSlabPages, pc.virtual_pages - offset);
        const auto pack_t0 = std::chrono::steady_clock::now();
        std::mutex pack_err_mtx;
        std::string first_pack_err;
        psycles::parallel_for(count, [&](std::size_t k) {
          const std::uint32_t slot = offset + static_cast<std::uint32_t>(k);
          const std::uint32_t pid = pc.page_begin + slot;
          std::uint8_t *dst =
              reinterpret_cast<std::uint8_t *>(host_staging.data()) +
              k * tile_bytes;
          const auto &pd = ptex_pages[pid];
          Ptex::PtexTexture *ptx =
              (pd.source_index < preopened_txs.size())
                  ? preopened_txs[pd.source_index]
                  : nullptr;
          std::string pack_err;
          if (!vt_pack_ptex_page(
                  _ptex_ctx, _ptex_source_paths, pd, ptex_shelf_slots,
                  _physical_tile_size, _logical_tile_size, _tile_border,
                  pc.format, std::span<std::uint8_t>{dst, tile_bytes}, ptx,
                  &pack_err)) {
            std::lock_guard lock{pack_err_mtx};
            if (first_pack_err.empty()) {
              first_pack_err = std::move(pack_err);
            }
          }
        });
        if (!first_pack_err.empty()) {
          diagnostics.push_back(std::move(first_pack_err));
        }
        const auto pack_t1 = std::chrono::steady_clock::now();
        _pack_ms +=
            std::chrono::duration<double, std::milli>(pack_t1 - pack_t0).count();

        struct AtlasItem {
          std::uint32_t atlas_idx{};
          luisa::uint4 meta{};
        };
        std::vector<std::vector<luisa::uint4>> per_atlas_meta(num_atlases);
        for (std::uint32_t k = 0u; k < count; ++k) {
          const std::uint32_t slot = offset + k;
          const std::uint32_t atlas_idx =
              (num_atlases > 1u) ? (slot >> pc.slots_per_atlas_log2) : 0u;
          const std::uint32_t in_atlas =
              (num_atlases > 1u) ? (slot & pc.slots_per_atlas_mask) : slot;
          const std::uint32_t stx = in_atlas & pc.atlas_tiles_x_mask;
          const std::uint32_t sty = in_atlas >> pc.atlas_tiles_x_log2;
          per_atlas_meta[atlas_idx].push_back(luisa::make_uint4(
              k, stx * _physical_tile_size, sty * _physical_tile_size, 0u));
        }
        host_meta.clear();
        std::vector<std::pair<std::uint32_t, std::uint32_t>> ranges(
            num_atlases, {0u, 0u});
        for (std::size_t a = 0u; a < num_atlases; ++a) {
          ranges[a].first = static_cast<std::uint32_t>(host_meta.size());
          ranges[a].second =
              static_cast<std::uint32_t>(per_atlas_meta[a].size());
          host_meta.insert(host_meta.end(), per_atlas_meta[a].begin(),
                           per_atlas_meta[a].end());
        }

        const auto up_t0 = std::chrono::steady_clock::now();
        stream << staging_buf.view(0u, static_cast<std::size_t>(count) * tile_u32s)
                      .copy_from(host_staging.data())
               << meta_buf.view(0u, host_meta.size())
                      .copy_from(host_meta.data());
        for (std::size_t a = 0u; a < num_atlases; ++a) {
          if (ranges[a].second == 0u) {
            continue;
          }
          if (pc.format == VtTileFormat::float4) {
            stream << upload_float4(
                pc.atlases[a], luisa::compute::ByteBufferView{staging_buf},
                meta_buf, ranges[a].first, _physical_tile_size)
                          .dispatch(_physical_tile_size, _physical_tile_size,
                                    ranges[a].second);
          } else {
            stream << upload_byte4(pc.atlases[a], staging_buf, meta_buf,
                                   ranges[a].first, _physical_tile_size)
                          .dispatch(_physical_tile_size, _physical_tile_size,
                                    ranges[a].second);
          }
        }
        stream << synchronize();
        const auto up_t1 = std::chrono::steady_clock::now();
        _upload_ms +=
            std::chrono::duration<double, std::milli>(up_t1 - up_t0).count();
      }
    }
  }
#endif

  const auto ptex_warp_size = _device.compute_warp_size();
  if (_mip_mode == LuisaTextureMipMode::anisotropic) {
    _sample_ptex_aniso.emplace(VirtualTextureCache::Impl::record_ptex_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size, true,
        _ptex_max_anisotropy, false, "direct_ptex_sample_aniso",
        ptex_warp_size));
  } else if (_mip_mode == LuisaTextureMipMode::isotropic) {
    _sample_ptex_iso.emplace(VirtualTextureCache::Impl::record_ptex_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size, true, 1u, false,
        "direct_ptex_sample_iso", ptex_warp_size));
  } else {
    _sample_ptex_mip0.emplace(VirtualTextureCache::Impl::record_ptex_sampler(
        _physical_tile_size, _tile_border, _logical_tile_size, false, 1u, false,
        "direct_ptex_sample_mip0", ptex_warp_size));
  }
  LUISA_INFO(
      "DirectPtexStore: pages={} const_faces={} vram_mib={:.2f} pack_ms={:.2f} upload_ms={:.2f}",
      _total_pages, _total_const_faces,
      static_cast<double>(_allocated_vram_bytes) / (1024.0 * 1024.0),
      _pack_ms, _upload_ms);
}

DirectPtexStore::DirectPtexStore(
    Device device,
    Stream &stream,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    LuisaTextureMipMode mip_mode,
    std::uint32_t physical_tile_size,
    std::vector<std::string> &diagnostics,
    std::uint32_t ptex_max_anisotropy)
    : _impl{std::make_unique<Impl>(
          std::move(device), stream, probed_images, svm_image_handles,
          svm_image_bindings, mip_mode, physical_tile_size, diagnostics,
          ptex_max_anisotropy)} {}

DirectPtexStore::~DirectPtexStore() noexcept = default;

std::shared_ptr<DirectPtexStore> DirectPtexStore::create(
    Device &device,
    Stream &stream,
    std::span<const VtProbedSceneImage> probed_images,
    std::span<const compiler::cycles_svm::ImageBinding> svm_image_handles,
    std::span<const CyclesSvmImageBindingGpu> svm_image_bindings,
    LuisaTextureMipMode mip_mode,
    std::uint32_t physical_tile_size,
    std::vector<std::string> &diagnostics,
    std::uint32_t ptex_max_anisotropy) {
  auto store = std::make_shared<DirectPtexStore>(
      device, stream, probed_images, svm_image_handles, svm_image_bindings,
      mip_mode, physical_tile_size, diagnostics, ptex_max_anisotropy);
  if (!store->has_ptex_images()) {
    return nullptr;
  }
  return store;
}

bool DirectPtexStore::has_ptex_images() const noexcept {
  return _impl && _impl->_has_ptex_images;
}
LuisaTextureMipMode DirectPtexStore::mip_mode() const noexcept {
  return _impl ? _impl->_mip_mode : LuisaTextureMipMode::mip0;
}
std::uint64_t DirectPtexStore::allocated_vram_bytes() const noexcept {
  return _impl ? _impl->_allocated_vram_bytes : 0ull;
}
std::uint64_t DirectPtexStore::total_pages() const noexcept {
  return _impl ? _impl->_total_pages : 0ull;
}
std::uint64_t DirectPtexStore::total_const_faces() const noexcept {
  return _impl ? _impl->_total_const_faces : 0ull;
}
double DirectPtexStore::pack_ms() const noexcept {
  return _impl ? _impl->_pack_ms : 0.0;
}
double DirectPtexStore::upload_ms() const noexcept {
  return _impl ? _impl->_upload_ms : 0.0;
}

} // namespace psycles::luisa_backend::detail
