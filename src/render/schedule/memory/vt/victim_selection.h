#pragma once

#include <algorithm>
#include <bit>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string_view>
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

// Keep small pools and the pin-aware asynchronous planner on their original
// loop. For large, synchronous pools amortize scheduling and merge costs over
// at least 64K slots per worker. Include the submitting thread in the limit.
[[nodiscard]] constexpr std::size_t vt_rank_workers(
    std::uint32_t cap, std::size_t available, const char *setting) noexcept {
  if (available < 2u || cap < 131072u || (setting && std::string_view{setting} == "0")) {
    return 1u;
  }
  return std::min<std::size_t>({4u, cap / 65536u, available});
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
  // Cold slots compare by (last hit, hotness, initial demand, slot).
  // Fit that tuple into a word when possible. The pool extent and wave
  // number determine the field widths, leaving all spare bits for demand.
  // Any outlier expands the batch to the original representation.
  struct ColdKeys {
    std::uint32_t slot_bits{}, hot_shift{}, hit_shift{};
    std::uint64_t max_hit{}, max_demand{};
    static constexpr auto heat_bits = std::bit_width(32u); // hotness saturates at 32

    void init(std::uint32_t cap, std::uint64_t wave) noexcept {
      slot_bits = std::bit_width(std::max(1u, cap) - 1u);
      const auto bits = std::max(1u, static_cast<unsigned>(std::bit_width(wave)));
      hit_shift = 64u - bits;
      hot_shift = hit_shift > heat_bits ? hit_shift - heat_bits : 0u;
      // Never shift by a full word, even at UINT64_MAX.
      max_hit = UINT64_MAX >> hit_shift;
      max_demand = ((std::uint64_t{1u} << hot_shift) - 1u) >> slot_bits;
    }

    [[nodiscard]] bool fits(const Slot &v) const noexcept {
      return hot_shift > slot_bits && v.last_hit_wf <= max_hit &&
             v.initial_demand <= max_demand && (v.hotness >> heat_bits) == 0u;
    }

    [[nodiscard]] std::uint64_t pack(const Slot &v) const noexcept {
      return (v.last_hit_wf << hit_shift) | (std::uint64_t{v.hotness} << hot_shift) |
             (std::uint64_t{v.initial_demand} << slot_bits) | v.slot;
    }

    [[nodiscard]] std::uint32_t slot(std::uint64_t k) const noexcept {
      return static_cast<std::uint32_t>(k & ((std::uint64_t{1u} << slot_bits) - 1u));
    }

    [[nodiscard]] Slot unpack(std::uint64_t k) const noexcept {
      // Cold candidates only compete with other cold slots. Their comparison
      // never uses load_seq and they cannot be promoted by source hints.
      return {slot(k), 1u,
              static_cast<std::uint32_t>((k >> hot_shift) & ((1u << heat_bits) - 1u)),
              static_cast<std::uint32_t>((k & ((std::uint64_t{1u} << hot_shift) - 1u)) >> slot_bits),
              k >> hit_shift, 0u};
    }
  } _keys;
  std::vector<std::uint64_t> _cold;

  void widen(const std::vector<std::uint64_t> &range) {
    for (auto key : range) { _tiers[1].push_back(_keys.unpack(key)); }
  }

  void add_cold(const Slot &v) {
    if (_tiers[1].empty()) {
      if (_keys.fits(v)) {
        _cold.push_back(_keys.pack(v));
        return;
      }
      widen(_cold);
      _cold.clear();
    }
    _tiers[1].push_back(v);
  }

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
    _cold.clear();
  }

  // All ranges in a batch must use the same layout and absolute slot IDs.
  void begin_range(std::size_t upper, std::uint32_t cap, std::uint64_t wave) noexcept {
    begin_batch(upper);
    _keys.init(cap, wave);
  }

  // Merge in absolute slot order. If the safe count reaches the upper
  // bound, no protected candidate can be selected by the final plan.
  void append_range(const VtVictimSelection &range) {
    _count += range._count;
    _safe += range._safe;
    if (_tiers[1].empty() && range._tiers[1].empty()) {
      _cold.insert(_cold.end(), range._cold.begin(), range._cold.end());
    } else {
      widen(_cold);
      _cold.clear();
      widen(range._cold);
    }
    for (unsigned t = 0u; t < 2u; ++t) {
      const auto &other = range._tiers[t];
      _tiers[t].insert(_tiers[t].end(), other.begin(), other.end());
    }
    if (_safe < _upper) {
      _protected.insert(_protected.end(), range._protected.begin(), range._protected.end());
    }
  }

  template<bool Compact = false>
  void add(const Slot &v) {
    ++_count;
    if (v.tier <= 1u) {
      ++_safe;
      if (_upper != 0u) {
        if constexpr (Compact) {
          if (v.tier == 1u) { return add_cold(v); }
        }
        _tiers[v.tier].push_back(v);
      }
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
      if (i == 1u && !_cold.empty()) {
        const auto take = std::min(_cold.size(), n - written);
        if (_cold.size() > take) {
          std::nth_element(_cold.begin(), _cold.begin() + take, _cold.end());
        }
        for (std::size_t k = 0u; k < take; ++k) { slots[written++] = _keys.slot(_cold[k]); }
        continue;
      }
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
