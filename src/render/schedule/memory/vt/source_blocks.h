#pragma once

#include "../../../../luisa/virtual_texture_cache_mipmap.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace psycles::luisa_backend::detail {

// Validated, non-owning layout of one 2D DX10 DDS. Only the two linear,
// sixteen-byte encodings supported by the VT pools are admitted. In
// particular signed HDR, sRGB, cube maps and array slices cannot alias them.
struct VtSourceBlocks {
  enum class Format : std::uint8_t { none, bc6h_uf16, bc7_unorm };
  Format format{};
  std::uint8_t levels{};
  std::uint8_t aligned_levels{};
  std::uint32_t width{}, height{};
  std::array<std::uint32_t, vt_max_mip_levels> offsets{};

  [[nodiscard]] static VtSourceBlocks inspect(
      std::span<const std::uint8_t> data) noexcept {
    constexpr std::size_t header_size = 37u * 4u;
    if (data.size() < header_size || data.size() > UINT32_MAX) { return {}; }
    const auto word = [&](std::size_t i) {
      const auto *p = data.data() + i * 4u;
      return std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
             (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
    };
    if (word(0) != 0x20534444u || word(1) != 124 || word(19) != 32 ||
        (word(20) & 4u) == 0 || word(21) != 0x30315844u ||
        word(33) != 3 || word(35) != 1 || (word(34) & 4u) ||
        (word(28) & 0x20fe00u) || word(6) > 1) { return {}; }
    VtSourceBlocks out;
    if (word(32) == 95) {
      out.format = Format::bc6h_uf16;
    } else if (word(32) == 98) {
      out.format = Format::bc7_unorm;
    } else { return {}; }
    auto w = out.width = word(4);
    auto h = out.height = word(3);
    const auto levels = std::max(1u, word(7));
    if (!w || !h || levels > vt_compute_mip_count(w, h)) { return {}; }
    std::size_t offset = header_size;
    for (std::uint32_t level = 0; level < levels; ++level) {
      const std::uint64_t bx = 1u + (w - 1u) / 4u;
      const std::uint64_t by = 1u + (h - 1u) / 4u;
      if (bx * by > (data.size() - offset) / 16u) { return {}; }
      out.offsets[level] = static_cast<std::uint32_t>(offset);
      offset += static_cast<std::size_t>(bx * by) * 16u;
      if (out.aligned_levels == level && ((w | h) & 3u) == 0u) {
        ++out.aligned_levels;
      }
      w = std::max(1u, w / 2u);
      h = std::max(1u, h / 2u);
    }
    if (offset != data.size()) { return {}; }
    out.levels = static_cast<std::uint8_t>(levels);
    return out;
  }

  // The interior and the entire sampling guard are block aligned. Repeat
  // address mode is then just a gather of runs of original BC blocks, even
  // for partial final pages and levels smaller than a page.
  [[nodiscard]] bool copy_repeat_page(
      std::span<const std::uint8_t> data, std::uint32_t level,
      std::uint32_t tx, std::uint32_t ty, std::uint32_t side,
      std::uint32_t border, std::span<std::uint8_t> dst) const noexcept {
    if (level >= aligned_levels || ((side | border) & 3u) ||
        !side || border >= side / 2u || std::uint64_t{side} * side != dst.size()) {
      return false;
    }
    const auto w = (width >> level) / 4u;
    const auto h = (height >> level) / 4u;
    const auto start = offsets[level];
    if (start > data.size() || std::uint64_t{w} * h > (data.size() - start) / 16u) {
      return false;
    }
    const auto stride = side / 4u;
    const auto guard = border / 4u;
    const auto interior = stride - 2u * guard;
    const auto first = [&](std::uint32_t tile, std::uint32_t extent) {
      const auto x = (std::uint64_t{tile} * interior) % extent;
      return static_cast<std::uint32_t>((x + extent - guard % extent) % extent);
    };
    const auto left = first(tx, w);
    auto row = first(ty, h);
    auto *to = dst.data();
    for (auto y = 0u; y < stride; ++y) {
      const auto *base = data.data() + start + std::size_t{row} * w * 16u;
      auto x = left;
      for (auto remaining = stride; remaining;) {
        const auto n = std::min(w - x, remaining);
        std::memcpy(to, base + x * 16u, n * 16u);
        to += n * 16u;
        remaining -= n;
        x = 0;
      }
      if (++row == h) { row = 0; }
    }
    return true;
  }
};

} // namespace psycles::luisa_backend::detail
