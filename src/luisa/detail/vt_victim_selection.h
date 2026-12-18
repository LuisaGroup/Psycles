#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>

namespace psycles::luisa_backend::detail {

[[nodiscard]] constexpr std::uint32_t vt_min_progress(
    std::uint32_t capacity, bool high_precision) noexcept {
  return std::max(1u, capacity / (high_precision ? 4u : 6u));
}

// The synchronous planner has neither pins nor a staging limit. It can
// admit at least min_progress primary misses, even if every slot is hot.
// Only secondary selection and demand-based trimming consume source hints.
// A single pool needing hints still requires the original cross-pool scan.
[[nodiscard]] constexpr bool vt_sync_needs_source_hints(
    bool can_evict, std::uint32_t capacity, bool high_precision,
    bool bitset_only, std::size_t primary, std::size_t secondary) noexcept {
  return can_evict &&
         (secondary != 0u ||
          (!bitset_only && primary > vt_min_progress(capacity, high_precision)));
}

// Rank eligible slots after the hard and soft pins have been applied.
// Tiers 0 and 1 can always be reclaimed. Tiers 2..4 are only needed
// to make progress when those safe slots do not cover the final batch.
class VtVictimSelection {
public:
  struct Slot {
    std::uint32_t slot{};
    std::uint8_t tier{};
    std::uint32_t hotness{};
    std::uint32_t initial_demand{};
    std::uint64_t last_hit_wf{};
    std::uint64_t load_seq{};
  };

private:
  std::array<std::vector<Slot>, 5u> _tiers;
  std::vector<Slot> _protected;
  std::vector<std::uint32_t> _hot;
  std::size_t _upper{};
  std::uint32_t _safe{};
  std::uint32_t _count{};

  void protect_hot(std::uint32_t cap, std::uint64_t next_wf) {
    const auto limit = cap / 4u;
    if (limit == 0u) { return; }
    _hot.clear();
    for (std::uint32_t i = 0u; i < _protected.size(); ++i) {
      const auto &v = _protected[i];
      if (v.hotness >= 3u && v.last_hit_wf > 0u && next_wf <= v.last_hit_wf + 2u) {
        _hot.push_back(i);
      }
    }
    if (_hot.size() > limit) {
      std::nth_element(_hot.begin(), _hot.begin() + limit, _hot.end(),
                       [&](std::uint32_t i, std::uint32_t j) {
                         const auto &a = _protected[i];
                         const auto &b = _protected[j];
                         return std::tie(a.hotness, a.last_hit_wf, a.initial_demand, a.load_seq, a.slot) >
                                std::tie(b.hotness, b.last_hit_wf, b.initial_demand, b.load_seq, b.slot);
                       });
      _hot.resize(limit);
    }
    for (auto i : _hot) { _protected[i].tier = 4u; }
  }

  [[nodiscard]] static bool earlier(std::size_t tier, const Slot &a, const Slot &b) noexcept {
    switch (tier) {
    case 0u: return a.slot < b.slot;
    case 1u:
      return std::tie(a.last_hit_wf, a.hotness, a.initial_demand, a.slot) <
             std::tie(b.last_hit_wf, b.hotness, b.initial_demand, b.slot);
    case 2u:
      return std::tie(a.hotness, a.last_hit_wf, a.load_seq, a.initial_demand, a.slot) <
             std::tie(b.hotness, b.last_hit_wf, b.load_seq, b.initial_demand, b.slot);
    case 3u:
      return std::tie(a.load_seq, a.hotness, a.initial_demand, a.slot) <
             std::tie(b.load_seq, b.hotness, b.initial_demand, b.slot);
    default: return std::tie(a.load_seq, a.slot) < std::tie(b.load_seq, b.slot);
    }
  }

public:
  // A zero bound means that a contiguous free run is already available.
  // In that case admission still needs the counts, but no victim records.
  void begin_batch(std::size_t upper) noexcept {
    _upper = upper;
    _count = _safe = 0u;
    for (auto &bucket : _tiers) { bucket.clear(); }
    _protected.clear();
  }

  void add(const Slot &v) {
    ++_count;
    if (v.tier <= 1u) {
      ++_safe;
      if (_upper != 0u) { _tiers[v.tier].push_back(v); }
    } else if (_safe < _upper) {
      // The safe count never decreases. Once it reaches the upper bound,
      // admission cannot use a protected slot even if the batch shrinks.
      _protected.push_back(v);
    }
  }

  [[nodiscard]] std::uint32_t safe_count() const noexcept { return _safe; }
  [[nodiscard]] std::uint32_t count() const noexcept { return _count; }

  template<typename Promoted>
  void choose(std::vector<std::uint32_t> &slots, std::size_t requested,
              std::uint32_t cap, std::uint64_t next_wf, bool aux, Promoted promote) {
    const auto n = std::min<std::size_t>(requested, _count);
    if (n > _safe) {
      if (!aux) { protect_hot(cap, next_wf); }
      for (auto &v : _protected) {
        if (v.tier == 3u && promote(v.slot)) { v.tier = 4u; }
        _tiers[v.tier].push_back(v);
      }
    }
    slots.resize(n);
    std::size_t written = 0u;
    for (std::size_t i = 0u; i < _tiers.size() && written < n; ++i) {
      auto &bucket = _tiers[i];
      const auto take = std::min(bucket.size(), n - written);
      if (bucket.size() > take) {
        std::nth_element(bucket.begin(), bucket.begin() + take, bucket.end(),
                         [i](const Slot &a, const Slot &b) { return earlier(i, a, b); });
      }
      for (std::size_t k = 0u; k < take; ++k) { slots[written++] = bucket[k].slot; }
    }
  }
};

} // namespace psycles::luisa_backend::detail
