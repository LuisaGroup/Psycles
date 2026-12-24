#pragma once

#include "ray_spatial_order.h"

#include <psycles/platform/cost_model.h>
#include <luisa/coro/radix_sort.h>
#include <luisa/dsl/sugar.h>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstdlib>
#include <string_view>

namespace psycles::render::detail {

// Native stages write the original slot ID as their value. Both ping-pong
// buffers are private to this sorter, including for fused input/output chains.
class ShadowSpatialSort {
  using Buffer = luisa::compute::Buffer<luisa::uint>;
  using NativeSort = luisa::compute::coro::radix_sort::instance<Buffer, Buffer>;
  static constexpr unsigned digit_bits = 7u;
  static constexpr unsigned digits = 1u << digit_bits;
  // The key immediately following all real keys sorts inactive tail lanes last.
  static constexpr unsigned high_bit = std::bit_width(ray_spatial_key_count) - 1u;
  static constexpr unsigned passes = high_bit / digit_bits + 1u;
  static constexpr unsigned output = passes & 1u;
  std::array<Buffer, 2u> _keys;
  std::array<Buffer, 2u> _slots;
  luisa::compute::coro::radix_sort::temp_storage _temporary;
  NativeSort _sort;
  luisa::compute::Shader1D<unsigned, unsigned> _prepare;
  luisa::compute::Shader1D<unsigned, unsigned> _verify;
  Buffer _membership;
  unsigned _minimum;
  std::uint64_t _encoded{}, _upper{}, _host_small{}, _host_small_upper{}, _encode_ns{};

public:
  enum Counter : unsigned {
    sorted, device_small, sorted_rays, sorted_rays_hi, small_rays, small_rays_hi,
    small_upper, small_upper_hi, verification_errors, counter_count
  };
  using Counters = std::array<unsigned, counter_count>;

  [[nodiscard]] std::size_t storage_bytes() const noexcept {
    // The native radix instance borrows views of these three buffers.
    auto bytes = _temporary.bin_buffer.size_bytes() + _temporary.launch_count.size_bytes() +
                 _temporary.hist_buffer.size_bytes();
    for (auto i = 0u; i < _keys.size(); ++i) {
      bytes += _keys[i].size_bytes() + _slots[i].size_bytes();
    }
    return bytes + (_membership ? _membership.size_bytes() : 0u);
  }

  static unsigned minimum_from_env() noexcept {
    const char *p = std::getenv("PSYCLES_SHADOW_RAY_SORT_MIN");
    if (!p) { return 1024u; }
    const std::string_view text{p};
    unsigned n{};
    const auto [end, error] = std::from_chars(p, p + text.size(), n);
    LUISA_ASSERT(error == std::errc{} && end == p + text.size() &&
                 n >= 2u && n <= ray_spatial_key_count,
                 "Invalid PSYCLES_SHADOW_RAY_SORT_MIN '{}'.", text);
    return n;
  }

  // The source predicates are shared with the real intersection consumer.
  // A fused list may have a device-only length smaller than its host envelope.
  template<typename Count, typename Slot, typename Key>
  ShadowSpatialSort(luisa::compute::Device &device, unsigned capacity,
                    const luisa::compute::ShaderOption &options, const Buffer &counts,
                    unsigned first_counter, Count get_count, Slot get_slot, Key get_key)
      : _temporary{device, capacity, digits}, _minimum{minimum_from_env()} {
    using namespace luisa::compute;
    for (auto i = 0u; i < 2u; ++i) {
      _keys[i] = device.create_buffer<unsigned>(capacity);
      _slots[i] = device.create_buffer<unsigned>(capacity);
    }
    const auto verify_env = std::getenv("PSYCLES_SHADOW_RAY_SORT_VERIFY");
    if (verify_env && std::string_view{verify_env} == "1") {
      _membership = device.create_buffer<unsigned>(capacity);
    }
    Kernel1D<unsigned, unsigned> prepare = [&](UInt upper, UInt kind) {
      luisa::compute::set_block_size(256u);
      const UInt x = dispatch_x();
      const UInt live = get_count(kind, upper);
      $if(x == 0u) {
        const auto increment = [&](Counter counter) {
          const auto i = first_counter + counter;
          counts->write(i, counts->read(i) + 1u);
        };
        const auto add_pair = [&](Counter counter, UInt amount) {
          const auto i = first_counter + counter;
          const UInt old = counts->read(i);
          const UInt sum = old + amount;
          counts->write(i, sum);
          $if(sum < old) { counts->write(i + 1u, counts->read(i + 1u) + 1u); };
        };
        $if(live >= _minimum) {
          increment(sorted);
          add_pair(sorted_rays, live);
        } $else {
          increment(device_small);
          add_pair(small_rays, live);
          add_pair(small_upper, upper);
        };
      };
      UInt key = ray_spatial_key_count;
      UInt slot = ~0u;
      $if(x < live) {
        slot = get_slot(kind, x);
        $if(live >= _minimum) {
          key = get_key(slot);
          if (_membership) { _membership->write(slot, 1u); }
        } $else {
          // Sparse dynamic chains retain source order. The encoded radix work
          // and its envelope are reported as device_small, including empty chains.
          key = x;
        };
      };
      _keys[0]->write(x, key);
      _slots[0]->write(x, slot);
    };
    if (prepare.function()->name().empty()) {
      prepare.function()->set_name("shadow_spatial_sort_prepare");
    }
    _prepare = device.compile(
        prepare, platform::with_cost_model_option(device, options, "shadow_spatial_sort_prepare"));
    _prepare.set_name("psycles_shadow_spatial_ray_sort_prepare");
    if (_membership) {
      Kernel1D<unsigned, unsigned> check = [&](UInt upper, UInt kind) {
        luisa::compute::set_block_size(256u);
        const UInt live = get_count(kind, upper);
        const UInt x = dispatch_x();
        $if((live >= _minimum) & (x < live)) {
          const UInt slot = _slots[output]->read(x);
          Bool bad = slot >= capacity;
          $if(slot < capacity) {
            bad = _membership->atomic(slot).exchange(0u) != 1u;
            $if(x > 0u) {
              const UInt previous = _slots[output]->read(x - 1u);
              $if(previous < capacity) { bad |= get_key(previous) > get_key(slot); }
              $else { bad = true; };
            };
          };
          $if(bad) { counts->atomic(first_counter + verification_errors).fetch_add(1u); };
        };
      };
      if (check.function()->name().empty()) {
        check.function()->set_name("shadow_spatial_sort_verify");
      }
      _verify = device.compile(
          check, platform::with_cost_model_option(device, options, "shadow_spatial_sort_verify"));
      _verify.set_name("psycles_shadow_spatial_ray_sort_verify");
    }
    Callable<unsigned(unsigned, Buffer, Buffer)> key =
        [](UInt x, BufferUInt keys, BufferUInt) { return keys.read(x); };
    Callable<unsigned(unsigned, Buffer, Buffer)> slot =
        [](UInt x, BufferUInt, BufferUInt slots) { return slots.read(x); };
    _sort = NativeSort{device, capacity, _temporary, &key, &slot, &key, 0u, digits,
                       0u, high_bit, "psycles_shadow_spatial_ray_sort", false,
                       platform::with_cost_model_option(device, options, "shadow_spatial_sort_radix")};
    const auto bytes = _keys[0].size_bytes() * 4u + _temporary.bin_buffer.size_bytes() +
                       _temporary.launch_count.size_bytes() + _temporary.hist_buffer.size_bytes() +
                       counter_count * sizeof(unsigned) +
                       (_membership ? _membership.size_bytes() : 0u);
    LUISA_INFO("SHADOW_RAY_SORT capacity={} min={} passes={} scratch_bytes={} verify={}",
               capacity, _minimum, passes, bytes, static_cast<bool>(_membership));
  }

  void initialize_verification(luisa::compute::UInt x, luisa::compute::UInt capacity) const {
    if (_membership) {
      $if(x < capacity) { _membership->write(x, 0u); };
    }
  }

  [[nodiscard]] luisa::compute::UInt sorted_slot(luisa::compute::UInt x) const noexcept {
    return _slots[output]->read(x);
  }

  [[nodiscard]] bool encode(luisa::compute::CommandList &commands,
                            unsigned upper, unsigned kind) noexcept {
    if (upper < _minimum) {
      ++_host_small;
      _host_small_upper += upper;
      return false;
    }
    const auto start = std::chrono::steady_clock::now();
    commands << _prepare(upper, kind).dispatch(upper);
    luisa::compute::BufferView<unsigned> keys[]{_keys[0].view(), _keys[1].view()};
    luisa::compute::BufferView<unsigned> slots[]{_slots[0].view(), _slots[1].view()};
    const auto result = _sort.encode_sort_switch(commands, keys, slots, upper,
                                                  keys[0], slots[0]);
    LUISA_ASSERT(result == output, "Unexpected native shadow radix output {}", result);
    if (_verify) { commands << _verify(upper, kind).dispatch(upper); }
    ++_encoded;
    _upper += upper;
    _encode_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now() - start).count();
    return true;
  }

  void report_and_reset(const Counters &snapshot) noexcept {
    if (_encoded || _host_small) {
      const auto pair = [&](Counter i) {
        return std::uint64_t{snapshot[i]} | (std::uint64_t{snapshot[i + 1u]} << 32u);
      };
      LUISA_INFO("SHADOW_RAY_SORT_EPOCH encoded={} scanned_upper={} passes_per_encoded={} "
                 "sorted_calls={} sorted_rays={} host_small_calls={} host_small_upper={} "
                 "device_small_calls={} device_small_rays={} device_small_scanned_upper={} "
                 "cpu_encode_ns={} verify={} verification_errors={}",
                 _encoded, _upper, passes, snapshot[sorted], pair(sorted_rays),
                 _host_small, _host_small_upper, snapshot[device_small], pair(small_rays),
                 pair(small_upper), _encode_ns, static_cast<bool>(_verify),
                 snapshot[verification_errors]);
      LUISA_ASSERT(snapshot[verification_errors] == 0u,
                   "Shadow ray sorting failed slot membership or monotonic-key verification");
    }
    _encoded = _upper = _host_small = _host_small_upper = _encode_ns = 0u;
  }
};

} // namespace psycles::render::detail
