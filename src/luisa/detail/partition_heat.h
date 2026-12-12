#pragma once

#include <psycles/contract/scene.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <vector>

namespace psycles::luisa_backend::detail {

// Page IDs index the original cell directory. Bank offsets address the
// concatenation of the returned pages, retaining record order within each.
// The caller checks native AS sizes and heap budgets before using the plan.
[[nodiscard]] inline bool plan_partition_heat(
    const contract::InstancedPartitionSet &set, std::uint32_t bank_count,
    std::uint64_t target_records, std::span<const std::uint64_t> queries,
    std::vector<std::uint32_t> &page_order, std::vector<std::uint32_t> &bank_starts) {
  constexpr std::uint32_t max_bank = 1u << 22u;
  const auto n = set.cells.size();
  const auto total = set.records.size();
  if (&page_order == &bank_starts || !bank_count || bank_count > n || !target_records ||
      n > total || total > std::numeric_limits<std::uint32_t>::max() ||
      queries.size() != n || std::none_of(queries.begin(), queries.end(), [](auto q) { return q != 0; })) {
    return false;
  }
  const auto limit = std::min<std::uint64_t>(target_records, max_bank);
  if (total > limit + std::uint64_t{bank_count - 1u} * max_bank) { return false; }

  std::vector<std::uint32_t> source(n);
  std::iota(source.begin(), source.end(), 0u);
  std::sort(source.begin(), source.end(), [&](auto a, auto b) {
    return set.cells[a].first_record < set.cells[b].first_record;
  });
  std::size_t next = 0;
  for (auto p : source) {
    const auto &c = set.cells[p];
    if (c.first_record != next || !c.record_count || c.record_count > max_bank ||
        c.record_count > total - next) { return false; }
    next += c.record_count;
  }
  if (next != total) { return false; }
  if (bank_count == 1u) {
    bank_starts = {0u, static_cast<std::uint32_t>(total)};
    page_order.swap(source);
    return true;
  }

  // Compare ratios exactly even for 64-bit query totals. Only the remainders
  // are cross-multiplied, with a deterministic spatial tie break.
  const auto count = [&](auto p) { return set.cells[p].record_count; };
  auto ranked = source;
  std::sort(ranked.begin(), ranked.end(), [&](auto a, auto b) {
    const auto qa = queries[a], qb = queries[b];
    const auto na = count(a), nb = count(b);
    if (qa / na != qb / nb) { return qa / na > qb / nb; }
    const auto ra = (qa % na) * nb, rb = (qb % nb) * na;
    if (ra != rb) { return ra > rb; }
    return set.cells[a].first_record < set.cells[b].first_record;
  });
  const auto remaining = bank_count - 1u;
  std::vector<std::uint32_t> order;
  order.reserve(n);
  std::vector<bool> hot(n);
  std::uint32_t first_size = 0;
  for (auto p : ranked) {
    if (!queries[p] || n - order.size() == remaining) { break; }
    if (first_size + count(p) > limit) { continue; }
    hot[p] = true;
    order.push_back(p);
    first_size += count(p);
  }
  if (!first_size) { return false; }
  const auto first_cold = order.size();
  for (auto p : source) {
    if (!hot[p]) { order.push_back(p); }
  }

  // Minimize the largest contiguous cold bank. Greedy packing yields the
  // fewest banks at any given capacity. Whole pages can always be split
  // into more groups if we leave one page per remaining bank.
  const auto fits = [&](std::uint32_t capacity) {
    std::uint32_t groups = 1u, used = 0u;
    for (auto i = first_cold; i < n; ++i) {
      const auto size = count(order[i]);
      if (size > capacity) { return false; }
      if (used + size > capacity) {
        if (++groups > remaining) { return false; }
        used = 0u;
      }
      used += size;
    }
    return true;
  };
  auto low = static_cast<std::uint32_t>((total - first_size + remaining - 1u) / remaining);
  auto high = max_bank;
  if (low > high || !fits(high)) { return false; }
  while (low < high) {
    const auto mid = low + (high - low) / 2u;
    if (fits(mid)) { high = mid; } else { low = mid + 1u; }
  }

  std::vector<std::uint32_t> starts{0u, first_size};
  auto i = first_cold;
  for (auto left = remaining; left; --left) {
    std::uint32_t used = 0u;
    while (n - i >= left && used + count(order[i]) <= low) {
      used += count(order[i++]);
    }
    if (!used) { return false; }
    starts.push_back(starts.back() + used);
  }
  if (i != n || starts.back() != total) { return false; }
  page_order.swap(order);
  bank_starts.swap(starts);
  return true;
}

}// namespace psycles::luisa_backend::detail
