#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <ostream>
#include <span>
#include <vector>

namespace psycles::luisa_backend::detail {

// Count each ray segment once when it visits a resident page, including
// geometric misses. The tie check on the same page serves that same ray.
class PartitionPageLifetimes {
public:
  static constexpr unsigned old_page_shards = 256u;
  enum Source : unsigned { preload, main, auxiliary, empty };
  using Counts = std::array<std::uint64_t, 2>;

  static unsigned shards_for(unsigned slots) {
    const auto per_slot = old_page_shards / slots;
    return std::bit_floor(per_slot > 1u ? per_slot - 1u : 1u);
  }
  static std::size_t words_for(unsigned slots) {
    return std::size_t{slots} * 2u * (shards_for(slots) + 1u);
  }
  static std::uint64_t extra_device_bytes(unsigned slots) {
    const auto old_words = 2u * old_page_shards;
    const auto words = words_for(slots);
    return words > old_words ? (words - old_words) * sizeof(std::uint32_t) : 0u;
  }

private:
  struct Metric {
    std::uint64_t sum{}, maximum{};
    // Bin 0 is zero, bin k>0 is [2^(k-1), 2^k-1].
    std::array<std::uint64_t, 65> bins{};
    void add(std::uint64_t v) {
      sum += v;
      maximum = std::max(maximum, v);
      ++bins[std::bit_width(v)];
    }
    void json(std::ostream &out) const {
      out << "{\"sum\":" << sum << ",\"max\":" << maximum << ",\"bins\":[";
      const unsigned last = static_cast<unsigned>(std::bit_width(maximum));
      for (unsigned i = 0; i <= last; ++i) {
        if (i) out << ',';
        out << bins[i];
      }
      out << "]}";
    }
  };
  struct Life { Source source{empty}; unsigned first_epoch{}; Counts queries{}; };
  struct Group {
    std::uint64_t n{}, cross_epoch{};
    Metric closest, shadow, both;
    void add(const Life &life, unsigned epoch) {
      ++n;
      cross_epoch += life.first_epoch < epoch;
      closest.add(life.queries[0]);
      shadow.add(life.queries[1]);
      both.add(life.queries[0] + life.queries[1]);
    }
    void json(std::ostream &out) const {
      out << "{\"n\":" << n << ",\"cross_epoch\":" << cross_epoch << ",\"closest\":";
      closest.json(out);
      out << ",\"shadow\":";
      shadow.json(out);
      out << ",\"both\":";
      both.json(out);
      out << '}';
    }
  };
  std::vector<Life> _live;
  std::vector<Counts> _previous;
  std::array<Group, 3> _evicted{};
  unsigned _epoch{};
  bool _valid{true};

  static void output_groups(std::ostream &out, const std::array<Group, 3> &g) {
    out << "{\"preload\":";
    g[preload].json(out);
    out << ",\"main\":";
    g[main].json(out);
    out << ",\"aux\":";
    g[auxiliary].json(out);
    out << '}';
  }

public:
  const unsigned shards;
  explicit PartitionPageLifetimes(unsigned slots)
      : _live(slots), _previous(slots), shards(shards_for(slots)) {}
  void begin_epoch() { ++_epoch; }
  void replace(unsigned slot, Source source) {
    auto &life = _live[slot];
    if (life.source != empty) _evicted[life.source].add(life, _epoch);
    life = Life{source, std::max(_epoch, 1u), {}};
  }

  // Copy is ordered before any slot rebind. Each group contains low shards
  // followed by a shared carry, incremented only when a low shard wraps.
  // Epoch reset clears the GPU counters, while the resident lifetime persists.
  Counts observe(std::span<const std::uint32_t> words, bool reset,
                 std::span<std::uint64_t> page_queries = {}) {
    Counts epoch_queries{};
    for (std::size_t s = 0; s < _live.size(); ++s) {
      for (unsigned k = 0; k < 2; ++k) {
        const auto base = (s * 2 + k) * (shards + 1);
        std::uint64_t value = std::uint64_t{words[base + shards]} << 32u;
        for (unsigned i = 0; i < shards; ++i) value += words[base + i];
        auto &previous = _previous[s][k];
        if (value < previous || (_live[s].source == empty && value != previous)) _valid = false;
        else _live[s].queries[k] += value - previous;
        previous = reset ? 0u : value;
        epoch_queries[k] += value;
        if (!page_queries.empty()) { page_queries[s] += value; }
      }
    }
    return epoch_queries;
  }

  void json(std::ostream &out) const {
    std::array<Group, 3> resident{};
    for (const auto &life : _live) {
      if (life.source != empty) resident[life.source].add(life, _epoch);
    }
    out << ",\"page_lifetimes\":{\"version\":1,\"valid\":" << (_valid ? "true" : "false")
        << ",\"epoch\":" << _epoch << ",\"shards_per_slot\":" << shards
        << ",\"readback_bytes_per_service\":" << words_for(static_cast<unsigned>(_live.size())) * sizeof(std::uint32_t)
        << ",\"evicted\":";
    output_groups(out, _evicted);
    out << ",\"resident_at_epoch_end\":";
    output_groups(out, resident);
    out << '}';
  }
};

}// namespace psycles::luisa_backend::detail
