#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace psycles::render::detail {

// A suspended frame contributes at most one primary page. Keep the dense
// histogram for crowded batches. Four radix passes, grouping and staging
// cost roughly 16 words per frame. Leave a 4x margin for less regular access.
// Both formats reuse the histogram allocation, even for forced comparisons.
[[nodiscard]] inline std::uint32_t vt_demand_id_limit(
    std::uint32_t pages, const char *setting) noexcept {
  const std::string_view value{setting ? setting : ""};
  if (value == "0") { return 0u; }
  if (value == "1") { return pages; }
  return pages / 64u;
}

struct VtDemandIds {
  std::vector<std::uint32_t> data;
  std::vector<std::uint32_t> tmp;

  [[nodiscard]] std::span<const std::uint32_t> prepare(
      const std::uint32_t *ids, std::uint32_t count) {
    if (count == 0u) { return {}; }
    data.assign(ids, ids + count);
    if (count <= 128u) {
      std::sort(data.begin(), data.end());
      return data;
    }
    tmp.resize(count);
    // Include all bits, even for small textures: out-of-range IDs must
    // sort past valid IDs without splitting a run for the same page.
    for (unsigned shift = 0u; shift < 32u; shift += 8u) {
      std::array<std::uint32_t, 256> offsets{};
      for (auto id : data) { ++offsets[(id >> shift) & 255u]; }
      std::uint32_t sum = 0u;
      for (auto &offset : offsets) {
        const auto n = offset;
        offset = sum;
        sum += n;
      }
      for (auto id : data) { tmp[offsets[(id >> shift) & 255u]++] = id; }
      data.swap(tmp);
    }
    return data;
  }
};

// Match the histogram scanner's ascending order and emit each page once.
// A secondary-only miss must still participate in residency and inflight
// checks. Secondary bits may also be set for pages with primary demand.
template<typename Emit>
inline void vt_visit_demand_ids(std::span<const std::uint32_t> ordered,
                                std::uint32_t pages,
                                std::span<const std::uint32_t> secondary,
                                Emit &&emit) {
  std::size_t i = 0u;
  const auto group = [&](bool bit) {
    const auto first = i++;
    const auto page = ordered[first];
    while (i < ordered.size() && ordered[i] == page) { ++i; }
    emit(page, static_cast<std::uint32_t>(i - first), bit);
  };
  for (std::uint32_t wi = 0u; wi < secondary.size(); ++wi) {
    auto bits = secondary[wi];
    while (bits != 0u) {
      const auto page = wi * 32u + static_cast<std::uint32_t>(std::countr_zero(bits));
      bits &= bits - 1u;
      if (page >= pages) { break; }
      while (i < ordered.size() && ordered[i] < page) { group(false); }
      if (i < ordered.size() && ordered[i] == page) {
        group(true);
      } else {
        emit(page, 0u, true);
      }
    }
  }
  while (i < ordered.size() && ordered[i] < pages) { group(false); }
}

} // namespace psycles::render::detail
