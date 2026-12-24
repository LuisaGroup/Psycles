/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <psycles/contract/render.h>
#include <algorithm>
#include <cstdint>
#include <functional>

namespace psycles::luisa_backend::detail {

struct FilmTile {
  contract::PixelWindow work;   // Includes any guiding halo.
  contract::PixelWindow output; // Written exactly once.
};

// Partition the requested window, in absolute raster coordinates. All work
// rectangles have the same extent, even along odd edges, so changing the
// origin does not invalidate film allocations or captured shader bindings.
struct FilmGrid {
  contract::PixelWindow window{};
  std::uint32_t columns{1u}, rows{1u};
  std::uint32_t halo{};

  [[nodiscard]] static constexpr std::uint32_t divide(
      std::uint32_t n, std::uint32_t d) noexcept {
    return n / d + (n % d != 0u);
  }
  [[nodiscard]] constexpr bool tiled() const noexcept {
    return columns > 1u || rows > 1u;
  }
  [[nodiscard]] constexpr std::uint64_t count() const noexcept {
    return std::uint64_t{columns} * rows;
  }
  [[nodiscard]] constexpr FilmTile tile(std::uint64_t index) const noexcept {
    struct Axis { std::uint32_t start, length, offset, stride; };
    const auto axis = [&](std::uint32_t size, std::uint32_t bins, std::uint64_t i) {
      const auto start = static_cast<std::uint32_t>((i * size) / bins);
      const auto end = static_cast<std::uint32_t>(((i + 1u) * size) / bins);
      const auto stride = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          size, divide(size, bins) + std::uint64_t{std::min(2u, bins - 1u)} * halo));
      const auto offset = std::min(size - stride, start - std::min(halo, start));
      return Axis{start, end - start, offset, stride};
    };
    const auto x = axis(window.width, columns, index % columns);
    const auto y = axis(window.height, rows, index / columns);
    return {{window.x + x.offset, window.y + y.offset, x.stride, y.stride},
            {window.x + x.start, window.y + y.start, x.length, y.length}};
  }
  [[nodiscard]] constexpr std::uint64_t pixels() const noexcept {
    const auto work = tile(0u).work;
    return std::uint64_t{work.width} * work.height;
  }
  [[nodiscard]] constexpr FilmGrid bounded(contract::ImageExtent cap) const noexcept {
    auto grid = *this;
    grid.columns = divide(window.width, cap.width);
    grid.rows = divide(window.height, cap.height);
    return grid;
  }
};

struct FrameResidency {
  FilmGrid grid{};
  bool auto_tile{};
  std::uint32_t adaptive_frames{}; // Fixed capacity when zero.
  std::uint64_t frame_bytes{};
  // Evaluate the actual pass layout, including constant-size dummy buffers,
  // packed depth, sensor scratch and unrequested optional planes.
  std::function<std::uint64_t(std::uint64_t)> film_bytes;
};

} // namespace psycles::luisa_backend::detail
