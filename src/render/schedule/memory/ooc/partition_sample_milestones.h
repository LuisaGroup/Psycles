#pragma once

#include <luisa/dsl/syntax.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/stream.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <sstream>
#include <vector>

namespace psycles::luisa_backend::detail {

// A sample owns one credit per camera path before the first ray is launched.
// Producers acquire a child credit before publication and retire the parent
// only after all publications. A zero shard is therefore permanently complete.
class PartitionSampleMilestones {
  using Clock = std::chrono::steady_clock;
  using UInt = luisa::uint;
  static constexpr UInt capacity = 256u;
  static constexpr UInt shards = 256u;
  static constexpr UInt shard_totals = capacity * shards;
  static constexpr UInt error_word = capacity / 32u;
  luisa::compute::Buffer<UInt> _credits;
  luisa::compute::Buffer<UInt> _finished;
  std::vector<UInt> _seed;
  std::array<UInt, error_word + 1u> _mask{}, _seen{}, _zeros{};
  Clock::time_point _previous_read_begin{}, _next_poll{}, _batch_begin{};
  UInt _first{}, _count{}, _completed{};
  std::uint64_t _reads{};
  const char *_invalid{};
  bool _pending{};

  [[nodiscard]] static std::int64_t micros(Clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count();
  }

public:
  explicit PartitionSampleMilestones(luisa::compute::Device &device)
      : _credits{device.create_buffer<UInt>(shard_totals + capacity)},
        _finished{device.create_buffer<UInt>(error_word + 1u)},
        _seed(shard_totals + capacity) {}

  void begin(luisa::compute::Stream &stream, UInt first, UInt count, UInt pixels,
             bool staged) {
    _first = first;
    _count = count;
    _completed = 0u;
    _reads = 0u;
    _seen.fill(0u);
    _mask.fill(0u);
    _invalid = nullptr;
    _pending = false;
    _batch_begin = _previous_read_begin = Clock::now();
    _next_poll = _batch_begin + std::chrono::seconds{1};
    if (!staged) { _invalid = "scheduler_outside_staged_wavefront"; }
    else if (count > capacity) { _invalid = "more_than_256_spp_in_batch"; }
    else if (!pixels || !count || std::uint64_t{count} * pixels > std::numeric_limits<UInt>::max()) {
      _invalid = "empty_or_multi_tile_dispatch";
    }
    std::fill(_seed.begin(), _seed.end(), 0u);
    if (!_invalid) {
      for (UInt offset = 0; offset < count; ++offset) {
        const UInt group = (first + offset) & (capacity - 1u);
        _seed[shard_totals + group] = std::min(shards, pixels);
        for (UInt shard = 0; shard < shards; ++shard) {
          _seed[group * shards + shard] = pixels / shards + UInt(shard < pixels % shards);
        }
      }
    }
    stream << _credits.copy_from(_seed.data()) << _finished.copy_from(_zeros.data());
  }

  void change(luisa::compute::Expr<UInt> sample, luisa::compute::Expr<UInt> pixel,
              bool acquire) const noexcept {
    using namespace luisa::compute;
    const auto group = sample & (capacity - 1u);
    const auto slot = group * shards + (pixel & (shards - 1u));
    if (acquire) {
      const auto old = _credits->atomic(slot).fetch_add(1u);
      $if(old == 0u) { _finished->atomic(error_word).fetch_or(1u); };
    } else {
      const auto old = _credits->atomic(slot).fetch_sub(1u);
      $if(old == 1u) {
        const auto left = _credits->atomic(shard_totals + group).fetch_sub(1u);
        $if(left == 1u) {
          _finished->atomic(group >> 5u).fetch_or(1u << (group & 31u));
        };
      } $elif(old == 0u) { _finished->atomic(error_word).fetch_or(2u); };
    }
  }

  // The caller supplies the existing synchronization after this copy.
  void enqueue_poll(luisa::compute::Stream &stream, bool final) {
    const auto now = Clock::now();
    _pending = !_invalid && (final || now >= _next_poll);
    if (_pending) {
      _next_poll = now + std::chrono::seconds{1};
      stream << _finished.copy_to(_mask.data());
    }
  }

  template<typename Emit>
  void observe(Clock::time_point read_begin, bool final, Emit &&emit) {
    if (!_pending) { return; }
    _pending = false;
    const auto read_end = Clock::now();
    ++_reads;
    std::ostringstream list;
    unsigned n = 0u;
    for (UInt offset = 0; offset < _count; ++offset) {
      const UInt sample = _first + offset;
      const UInt group = sample & (capacity - 1u);
      const UInt word = group / 32u;
      const UInt bit = 1u << (group % 32u);
      if ((_mask[word] & bit) && !(_seen[word] & bit)) {
        if (n++) { list << ','; }
        list << sample;
      }
    }
    if (_mask[error_word]) { _invalid = "late_acquire_or_credit_underflow"; }
    _completed += n;
    if (n && !_invalid) {
      emit(list.str(), micros(_batch_begin), micros(_previous_read_begin), micros(read_end), final);
    }
    _seen = _mask;
    // Use the previous copy's pre-submit time for a conservative lower bound.
    _previous_read_begin = read_begin;
  }

  void summary(std::ostream &j) const {
    const bool valid = !_invalid && _completed == _count && _reads;
    j << ",\"sample_milestones\":{\"valid\":" << (valid ? "true" : "false")
      << ",\"first\":" << _first << ",\"count\":" << _count
      << ",\"observed_complete\":" << _completed << ",\"mask_reads\":" << _reads
      << ",\"credit_error_bits\":" << _mask[error_word] << ",\"invalid_reason\":";
    if (valid) { j << "null"; }
    else { j << '"' << (_invalid ? _invalid : "missing_final_sample_credits") << '"'; }
    j << ",\"coverage\":\"primary_and_any_queued_direct_shadow_or_caustics\"}";
  }
};

} // namespace psycles::luisa_backend::detail
