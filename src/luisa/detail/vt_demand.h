#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>
#include <vector>

namespace psycles::luisa_backend::detail {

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

// An auxiliary task can retry across multiple dispatches. Its exact counter
// therefore stays in the original histogram until service completes. Pack
// nonzero (page, count) pairs into the existing wavefront scratch.
// One word records the total even when it exceeds the payload capacity.
[[nodiscard]] inline std::uint32_t vt_aux_pair_words(
    std::uint32_t pages, const char *setting) noexcept {
  // Avoid an extra dispatch for small histograms. Once a dense copy
  // costs at least 4 MiB, reserve one pair per 64 pages (about 1/32
  // of the transfer). A crowded batch is retried from the intact source.
  constexpr std::uint32_t large = (4u << 20u) / sizeof(std::uint32_t);
  const std::string_view value{setting ? setting : ""};
  const bool automatic = value.empty() || value == "auto";
  if (pages < 3u || !(automatic ? pages >= large : value == "1")) { return 0u; }
  return 1u + 2u * std::max(1u, pages / 64u);
}

struct VtAuxPairs {
  struct Pair {
    std::uint32_t page;
    std::uint32_t demand;
  };
  std::vector<Pair> entries;

  // Overflow leaves the source intact. Use its full readback instead of
  // processing an arbitrary prefix of the GPU append order.
  [[nodiscard]] bool prepare(std::span<const std::uint32_t> packed) {
    entries.clear();
    if (packed.empty() || packed[0] > (packed.size() - 1u) / 2u) { return false; }
    entries.reserve(packed[0]);
    for (std::size_t i = 0u; i < packed[0]; ++i) {
      entries.push_back({packed[i * 2u + 1u], packed[i * 2u + 2u]});
    }
    std::sort(entries.begin(), entries.end(),
              [](Pair a, Pair b) { return a.page < b.page; });
    return true;
  }
};

// Auxiliary admission sees all counted pages first, then the bit-only
// misses. A page in both sets keeps its original demand exactly once.
template<typename Emit>
inline void vt_visit_aux_demand(std::uint32_t pages, const std::uint32_t *histogram,
                                const VtAuxPairs *compact,
                                std::span<const std::uint32_t> bits, Emit &&emit) {
  if (compact != nullptr) {
    for (const auto &item : compact->entries) { emit(item.page, item.demand); }
  } else {
    std::uint32_t p = 0u;
    for (; pages - p >= 4u; p += 4u) {
      if ((histogram[p] | histogram[p + 1u] |
           histogram[p + 2u] | histogram[p + 3u]) == 0u) {
        continue;
      }
      for (std::uint32_t k = 0u; k < 4u; ++k) {
        const auto demand = histogram[p + k];
        if (demand != 0u) { emit(p + k, demand); }
      }
    }
    for (; p < pages; ++p) {
      if (histogram[p] != 0u) { emit(p, histogram[p]); }
    }
  }
  std::size_t i = 0u;
  for (std::size_t wi = 0u; wi < bits.size(); ++wi) {
    auto word = bits[wi];
    while (word != 0u) {
      const auto page = static_cast<std::uint32_t>(wi * 32u + std::countr_zero(word));
      word &= word - 1u;
      if (page >= pages) { break; }
      if (compact != nullptr) {
        const auto &v = compact->entries;
        while (i < v.size() && v[i].page < page) { ++i; }
        if (i < v.size() && v[i].page == page) { continue; }
      } else if (histogram[page] != 0u) {
        continue;
      }
      emit(page, 1u);
    }
  }
}

} // namespace psycles::luisa_backend::detail
