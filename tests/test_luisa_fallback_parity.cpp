/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

// Plan 2B parity and state-equivalence tests for the host/JIT fallback
// branches:
//   1. cycles_fast_math cyclic trig (sine_cycles/cosine_cycles/
//      sine_cosine_cycles) portable vs CUDA shader_sin_2pi.
//   2. warp leader checks (warp_is_first_active_lane) and queue aggregation
//      (warp_append_slot / warp_atomic_add_token_count) warp vs scalar.
//   3. maybe_prefetch_l2 off vs on bitwise-identical kernel output.
//   4. CUDA stream memory ops (write / atomic add) vs tiny clear kernel exact
//      counter state equivalence and non-CUDA fail-closed behavior.
//
// Run with: test_luisa_fallback_parity cuda | dx | vk

#include <psycles/luisa/cycles_fast_math.h>
#include <psycles/luisa/device_feature_dsl.h>
#include <psycles/luisa/device_features.h>

#include "warp_append_task_queue.h"

#include <luisa/luisa-compute.h>
#include <luisa/runtime/command_list.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace luisa::compute;
using namespace psycles::luisa_backend;

constexpr double kPi = 3.14159265358979323846;
constexpr std::uint32_t kSentinel = 0xffffffffu;

[[noreturn]] void fail(const std::string &message) {
  throw std::runtime_error{message};
}

void expect(bool condition, const std::string &message) {
  if (!condition) {
    fail(message);
  }
}

[[nodiscard]] float reference_sin_2pi(float turns) noexcept {
  return static_cast<float>(
      std::sin(2.0 * kPi * static_cast<double>(turns)));
}

[[nodiscard]] float reference_cos_2pi(float turns) noexcept {
  return static_cast<float>(
      std::cos(2.0 * kPi * static_cast<double>(turns)));
}

[[nodiscard]] DeviceFeatureOverrides
plan_2b_on_overrides() noexcept {
  DeviceFeatureOverrides overrides{};
  overrides.shader_sin_2pi = FeatureToggle::On;
  overrides.prefetch_l2 = FeatureToggle::On;
  overrides.stream_mem_op_atomic = FeatureToggle::On;
  return overrides;
}

// ---------------------------------------------------------------------------
// 1. cycles_fast_math cyclic trig
// ---------------------------------------------------------------------------

[[nodiscard]] std::vector<float>
run_cyclic_trig(Device &device, Stream &stream,
                const std::vector<float> &inputs,
                const DeviceFeatureSet &features,
                std::string_view label) {
  cycles_fast_math::ScopedNativeSfuFastMathGuard fast_math_guard{true};
  ScopedDeviceFeaturesGuard features_guard{features};
  Kernel1D kernel = [](BufferFloat in, BufferFloat out) noexcept {
    const auto i = dispatch_x();
    const auto x = in.read(i);
    out.write(i * 4u + 0u, cycles_fast_math::sine_cycles(x));
    out.write(i * 4u + 1u, cycles_fast_math::cosine_cycles(x));
    const auto sc = cycles_fast_math::sine_cosine_cycles(x);
    out.write(i * 4u + 2u, sc.sine);
    out.write(i * 4u + 3u, sc.cosine);
  };
  auto shader = device.compile(kernel, ShaderOption{.enable_cache = false});
  if (!shader) {
    fail(std::string{label} + ": cyclic trig shader must compile");
  }
  const auto count = static_cast<std::uint32_t>(inputs.size());
  auto input_buffer = device.create_buffer<float>(count);
  auto output_buffer = device.create_buffer<float>(count * 4u);
  auto input_copy = inputs;
  std::vector<float> output(count * 4u, 0.0f);
  stream << input_buffer.copy_from(luisa::span{input_copy})
         << shader(input_buffer, output_buffer).dispatch(count)
         << output_buffer.copy_to(luisa::span{output})
         << synchronize();
  return output;
}

void test_cyclic_trig(Device &device, Stream &stream,
                      const DeviceFeatureSet &off_features,
                      const DeviceFeatureSet &on_features,
                      std::string_view backend) {
  std::vector<float> inputs{0.0f,   0.25f,  0.5f,    -0.25f,
                            100.25f, -37.125f, 1000.375f,
                            0.125f, -0.375f, 0.75f,   0.3f,
                            -0.3f};
  const auto portable = run_cyclic_trig(
      device, stream, inputs, off_features, "cyclic_trig/portable");

  // Portable path on every backend: matches double-precision reference and
  // separate/fused forms agree.
  constexpr float kPortableTolerance = 1e-3f;
  for (auto i = std::size_t{0u}; i < inputs.size(); ++i) {
    const auto x = inputs[i];
    const auto sin_ref = reference_sin_2pi(x);
    const auto cos_ref = reference_cos_2pi(x);
    const std::array<float, 4u> expected{sin_ref, cos_ref, sin_ref, cos_ref};
    for (auto lane = 0u; lane < 4u; ++lane) {
      const auto actual = portable[i * 4u + lane];
      if (std::abs(actual - expected[lane]) > kPortableTolerance) {
        fail("cyclic_trig portable mismatch (" + std::string{backend} +
             "): index=" + std::to_string(i) + " lane=" +
             std::to_string(lane) + " got=" + std::to_string(actual) +
             " expected=" + std::to_string(expected[lane]));
      }
    }
    expect(portable[i * 4u + 0u] == portable[i * 4u + 2u] &&
               portable[i * 4u + 1u] == portable[i * 4u + 3u],
           "cyclic_trig portable: separate and fused forms must agree");
  }

  // The requested override never flips a probe on non-CUDA backends.
  expect(on_features.shader_sin_2pi == on_features.probed_shader_sin_2pi,
         "shader_sin_2pi must equal the probe when requested On");
  if (backend == "dx" || backend == "vk") {
    expect(!on_features.probed_shader_sin_2pi &&
               !on_features.shader_sin_2pi,
           "dx/vk: shader_sin_2pi must stay false even with On");
  }

  const auto forced = run_cyclic_trig(
      device, stream, inputs, on_features, "cyclic_trig/forced");
  if (!on_features.shader_sin_2pi) {
    // Portable fallback is taken cleanly (including dx/vk with On requested):
    // identical output and zero compile/runtime error.
    for (auto i = std::size_t{0u}; i < portable.size(); ++i) {
      expect(forced[i] == portable[i],
             "cyclic_trig fallback must be identical to portable path");
    }
    return;
  }

  // CUDA shader_sin_2pi path: accuracy vs double precision and parity against
  // the portable path for moderate turns.
  constexpr float kNativeTolerance = 2e-4f;
  constexpr float kParityTolerance = 1e-3f;
  constexpr float kModerateLimit = 1.0f;
  float max_native_error = 0.0f;
  for (auto i = std::size_t{0u}; i < inputs.size(); ++i) {
    const auto x = inputs[i];
    const auto sin_ref = reference_sin_2pi(x);
    const auto cos_ref = reference_cos_2pi(x);
    const std::array<float, 4u> expected{sin_ref, cos_ref, sin_ref, cos_ref};
    for (auto lane = 0u; lane < 4u; ++lane) {
      const auto actual = forced[i * 4u + lane];
      const auto error = std::abs(actual - expected[lane]);
      max_native_error = std::max(max_native_error, error);
      if (error > kNativeTolerance) {
        fail("cyclic_trig native mismatch: index=" + std::to_string(i) +
             " lane=" + std::to_string(lane) + " got=" +
             std::to_string(actual) + " expected=" +
             std::to_string(expected[lane]));
      }
      if (std::abs(x) <= kModerateLimit) {
        const auto parity = std::abs(actual - portable[i * 4u + lane]);
        if (parity > kParityTolerance) {
          fail("cyclic_trig native/portable parity mismatch: index=" +
               std::to_string(i) + " lane=" + std::to_string(lane) +
               " parity=" + std::to_string(parity));
        }
      }
    }
    expect(std::abs(forced[i * 4u + 0u] - forced[i * 4u + 2u]) <=
               kNativeTolerance &&
               std::abs(forced[i * 4u + 1u] - forced[i * 4u + 3u]) <=
                   kNativeTolerance,
           "cyclic_trig native: separate and fused forms must agree");
  }

  // Large turns must be MORE accurate with the cycle-based intrinsic than
  // with the portable `sin(x * 2*pi)` argument rounding.
  for (const auto large : {100.25f, 1000.375f}) {
    const auto index = static_cast<std::size_t>(
        std::find(inputs.begin(), inputs.end(), large) - inputs.begin());
    expect(index < inputs.size(), "cyclic_trig large-turn input present");
    const std::array<float, 4u> reference{reference_sin_2pi(large),
                                          reference_cos_2pi(large),
                                          reference_sin_2pi(large),
                                          reference_cos_2pi(large)};
    float portable_error = 0.0f;
    float native_error = 0.0f;
    for (auto lane = 0u; lane < 4u; ++lane) {
      portable_error = std::max(
          portable_error,
          std::abs(portable[index * 4u + lane] - reference[lane]));
      native_error = std::max(
          native_error,
          std::abs(forced[index * 4u + lane] - reference[lane]));
    }
    if (!(native_error < portable_error)) {
      fail("cyclic_trig large-turn accuracy: turns=" +
           std::to_string(large) + " native_error=" +
           std::to_string(native_error) + " portable_error=" +
           std::to_string(portable_error));
    }
  }
  std::cout << "cyclic_trig[" << backend << "] max_native_error="
            << max_native_error << std::endl;
}

// ---------------------------------------------------------------------------
// 2. Warp leader / queue aggregation equivalence
// ---------------------------------------------------------------------------

void test_warp_aggregation(Device &device, Stream &stream,
                           std::string_view backend) {
  // Two warps (64 threads, block size 32) with interleaved active modes:
  //   0 = inactive, 1 = counter 0, 2 = counter 1, 3 = counter 0.
  std::vector<std::uint32_t> modes(64u);
  for (auto i = std::size_t{0u}; i < modes.size(); ++i) {
    const auto lane = static_cast<std::uint32_t>(i % 32u);
    modes[i] = (lane % 7u == 0u) ? 0u : ((lane % 3u) + 1u);
  }
  std::array<std::uint32_t, 4u> expected_counters{};
  for (const auto mode : modes) {
    if (mode == 1u || mode == 3u) {
      ++expected_counters[0u];
    } else if (mode == 2u) {
      ++expected_counters[1u];
    }
  }

  auto run_append = [&](std::uint32_t warp_size) {
    auto input = modes;
    auto mode_buffer =
        device.create_buffer<std::uint32_t>(input.size());
    auto counter_buffer = device.create_buffer<std::uint32_t>(4u);
    auto slot_buffer =
        device.create_buffer<std::uint32_t>(input.size());
    std::vector<std::uint32_t> zero_counters(4u, 0u);
    std::vector<std::uint32_t> sentinel_slots(input.size(), kSentinel);
    Kernel1D kernel =
        [warp_size](BufferUInt mode_buffer, BufferUInt counter_buffer,
                    BufferUInt slot_buffer) noexcept {
          set_block_size(32u);
          const auto x = dispatch_x();
          const auto mode = mode_buffer.read(x);
          UInt slot = kSentinel;
          $if(mode == 1u) {
            slot = psycles::luisa_backend::detail::warp_append_slot(
                counter_buffer, 0u, warp_size);
          }
          $elif(mode == 2u) {
            slot = psycles::luisa_backend::detail::warp_append_slot(
                counter_buffer, 1u, warp_size);
          }
          $elif(mode == 3u) {
            slot = psycles::luisa_backend::detail::warp_append_slot(
                counter_buffer, 0u, warp_size);
          };
          $if(mode != 0u) { slot_buffer.write(x, slot); };
        };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    if (!shader) {
      fail(std::string{backend} + ": warp_append_slot shader compile");
    }
    std::vector<std::uint32_t> counters(4u, 0u);
    std::vector<std::uint32_t> slots(input.size(), kSentinel);
    stream << mode_buffer.copy_from(luisa::span{input})
           << counter_buffer.copy_from(luisa::span{zero_counters})
           << slot_buffer.copy_from(luisa::span{sentinel_slots})
           << shader(mode_buffer, counter_buffer, slot_buffer)
                  .dispatch(static_cast<std::uint32_t>(input.size()))
           << counter_buffer.copy_to(luisa::span{counters})
           << slot_buffer.copy_to(luisa::span{slots})
           << synchronize();
    return std::make_pair(std::move(counters), std::move(slots));
  };

  auto check_variant = [&](const std::vector<std::uint32_t> &counters,
                           const std::vector<std::uint32_t> &slots,
                           const char *variant) {
    for (auto i = 0u; i < 4u; ++i) {
      expect(counters[i] == expected_counters[i],
             std::string{backend} + " " + variant +
                 ": counter mismatch at bucket " + std::to_string(i));
    }
    std::array<std::vector<std::uint32_t>, 2u> by_counter;
    for (auto i = std::size_t{0u}; i < modes.size(); ++i) {
      const auto mode = modes[i];
      if (mode == 0u) {
        expect(slots[i] == kSentinel,
               std::string{backend} + " " + variant +
                   ": inactive lane wrote a slot");
        continue;
      }
      const auto bucket = mode == 2u ? 1u : 0u;
      expect(slots[i] != kSentinel,
             std::string{backend} + " " + variant +
                 ": active lane left sentinel slot");
      by_counter[bucket].push_back(slots[i]);
    }
    for (auto bucket = 0u; bucket < 2u; ++bucket) {
      auto &values = by_counter[bucket];
      std::sort(values.begin(), values.end());
      expect(values.size() == expected_counters[bucket],
             std::string{backend} + " " + variant +
                 ": slot count mismatch");
      for (auto j = std::size_t{0u}; j < values.size(); ++j) {
        expect(values[j] == static_cast<std::uint32_t>(j),
               std::string{backend} + " " + variant +
                   ": slot set is not a bijective range");
      }
    }
    return by_counter;
  };

  const auto [warp_counters, warp_slots] = run_append(32u);
  const auto [scalar_counters, scalar_slots] = run_append(1u);
  const auto warp_sets = check_variant(warp_counters, warp_slots, "warp32");
  const auto scalar_sets =
      check_variant(scalar_counters, scalar_slots, "scalar");
  for (auto bucket = 0u; bucket < 2u; ++bucket) {
    expect(warp_sets[bucket] == scalar_sets[bucket],
           std::string{backend} +
               ": warp32 and scalar slot sets must be exactly equal");
  }

  // Token counter aggregation: uniform and divergent warps mixed.
  std::vector<std::uint32_t> tokens(128u, 0u);
  for (auto lane = 0u; lane < 32u; ++lane) {
    tokens[0u * 32u + lane] = 1u;               // uniform token 1
    tokens[1u * 32u + lane] = 2u;               // uniform token 2
    tokens[2u * 32u + lane] = lane % 3u;        // divergent 0/1/2
    tokens[3u * 32u + lane] = 0u;               // uniform ignored token
  }
  std::array<std::uint32_t, 4u> expected_tokens{};
  for (const auto token : tokens) {
    if (token != 0u) {
      ++expected_tokens[token - 1u];
    }
  }
  auto run_tokens = [&](std::uint32_t warp_size) {
    auto input = tokens;
    auto token_buffer =
        device.create_buffer<std::uint32_t>(input.size());
    auto counter_buffer = device.create_buffer<std::uint32_t>(4u);
    std::vector<std::uint32_t> zero_counters(4u, 0u);
    Kernel1D kernel =
        [warp_size](BufferUInt token_buffer,
                    BufferUInt counter_buffer) noexcept {
          set_block_size(32u);
          const auto x = dispatch_x();
          const auto token = token_buffer.read(x);
          psycles::luisa_backend::detail::warp_atomic_add_token_count(
              counter_buffer, token, warp_size, false);
        };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    if (!shader) {
      fail(std::string{backend} + ": token counter shader compile");
    }
    std::vector<std::uint32_t> counters(4u, 0u);
    stream << token_buffer.copy_from(luisa::span{input})
           << counter_buffer.copy_from(luisa::span{zero_counters})
           << shader(token_buffer, counter_buffer)
                  .dispatch(static_cast<std::uint32_t>(input.size()))
           << counter_buffer.copy_to(luisa::span{counters})
           << synchronize();
    return counters;
  };
  const auto warp_tokens = run_tokens(32u);
  const auto scalar_tokens = run_tokens(1u);
  for (auto i = 0u; i < 4u; ++i) {
    expect(warp_tokens[i] == expected_tokens[i] &&
               scalar_tokens[i] == expected_tokens[i] &&
               warp_tokens[i] == scalar_tokens[i],
           std::string{backend} +
               ": token counter aggregation mismatch at bucket " +
               std::to_string(i));
  }
}

// ---------------------------------------------------------------------------
// 3. maybe_prefetch_l2 bitwise-identical output
// ---------------------------------------------------------------------------

void test_prefetch_l2(Device &device, Stream &stream,
                      const DeviceFeatureSet &off_features,
                      const DeviceFeatureSet &on_features,
                      std::string_view backend) {
  constexpr std::uint32_t kCount = 256u;
  std::vector<std::uint32_t> input(4096u);
  for (auto i = 0u; i < input.size(); ++i) {
    input[i] = i * 2654435761u ^ 0x5bd1e995u;
  }
  std::vector<std::uint32_t> order(kCount);
  for (auto i = 0u; i < kCount; ++i) {
    order[i] = (i * 167u + 13u) % static_cast<std::uint32_t>(input.size());
  }

  auto run = [&](const DeviceFeatureSet &features, const char *variant) {
    ScopedDeviceFeaturesGuard features_guard{features};
    Kernel1D kernel = [](BufferUInt input, BufferUInt order,
                         BufferUInt output) noexcept {
      set_block_size(64u);
      const auto x = dispatch_x();
      const auto index = order.read(x);
      maybe_prefetch_l2(input, index);
      maybe_prefetch_l2(input.device_address() +
                        cast<std::uint64_t>(index) *
                            static_cast<std::uint64_t>(sizeof(std::uint32_t)));
      output.write(x, input.read(index) ^ (x * 2654435761u));
    };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    if (!shader) {
      fail(std::string{backend} + ": prefetch_l2 shader compile (" +
           variant + ")");
    }
    auto input_copy = input;
    auto order_copy = order;
    auto input_buffer =
        device.create_buffer<std::uint32_t>(input_copy.size());
    auto order_buffer =
        device.create_buffer<std::uint32_t>(order_copy.size());
    auto output_buffer =
        device.create_buffer<std::uint32_t>(kCount);
    std::vector<std::uint32_t> output(kCount, 0u);
    stream << input_buffer.copy_from(luisa::span{input_copy})
           << order_buffer.copy_from(luisa::span{order_copy})
           << shader(input_buffer, order_buffer, output_buffer)
                  .dispatch(kCount)
           << output_buffer.copy_to(luisa::span{output})
           << synchronize();
    return output;
  };

  const auto off = run(off_features, "off");
  const auto on = run(on_features, "on");
  expect(on_features.prefetch_l2 == on_features.probed_prefetch_l2,
         "prefetch_l2 must follow the probe when requested On");
  if (backend == "dx" || backend == "vk") {
    expect(!on_features.probed_prefetch_l2 && !on_features.prefetch_l2,
           "dx/vk: prefetch_l2 must stay false even with On");
  }
  expect(off == on,
         std::string{backend} +
             ": prefetch_l2 off/on outputs must be bitwise identical");
  for (auto i = 0u; i < kCount; ++i) {
    const auto expected =
        input[order[i]] ^ (i * 2654435761u);
    expect(on[i] == expected,
           std::string{backend} +
               ": prefetch_l2 output must preserve the lookup result");
  }
}

// ---------------------------------------------------------------------------
// 4. Stream memory ops vs tiny clear kernel state equivalence
// ---------------------------------------------------------------------------

void test_stream_mem_op(Device &device, Stream &stream,
                        const DeviceFeatureSet &off_features,
                        const DeviceFeatureSet &on_features,
                        std::string_view backend) {
  constexpr std::uint32_t kSlotCount = 16u;
  std::vector<std::uint32_t> initial(kSlotCount);
  for (auto i = 0u; i < kSlotCount; ++i) {
    initial[i] = 0xDEADBEEFu ^ (i * 0x9E3779B9u);
  }
  constexpr std::array<std::uint32_t, 3u> selected_slots{3u, 7u, 12u};
  constexpr std::array<std::uint32_t, 3u> selected_values{
      0u, 0xCAFEBABEu, 0x12345678u};

  auto clear_or_set = [](BufferUInt buffer, UInt s0, UInt v0, UInt s1,
                         UInt v1, UInt s2, UInt v2) noexcept {
    $if(dispatch_x() == 0u) {
      buffer.write(s0, v0);
      buffer.write(s1, v1);
      buffer.write(s2, v2);
    };
  };
  Kernel1D tiny_kernel = clear_or_set;
  auto tiny_shader = device.compile(
      tiny_kernel, ShaderOption{.enable_cache = false});
  if (!tiny_shader) {
    fail(std::string{backend} + ": tiny clear kernel compile");
  }

  auto kernel_buffer = device.create_buffer<std::uint32_t>(kSlotCount);
  auto memop_buffer = device.create_buffer<std::uint32_t>(kSlotCount);
  auto kernel_initial = initial;
  auto memop_initial = initial;
  stream << kernel_buffer.copy_from(luisa::span{kernel_initial})
         << memop_buffer.copy_from(luisa::span{memop_initial})
         << synchronize();

  stream << tiny_shader(kernel_buffer, selected_slots[0u],
                        selected_values[0u], selected_slots[1u],
                        selected_values[1u], selected_slots[2u],
                        selected_values[2u])
                .dispatch(1u)
         << synchronize();

  const CounterWriteSlot slots[3u]{
      {memop_buffer.handle(),
       selected_slots[0u] * sizeof(std::uint32_t), selected_values[0u]},
      {memop_buffer.handle(),
       selected_slots[1u] * sizeof(std::uint32_t), selected_values[1u]},
      {memop_buffer.handle(),
       selected_slots[2u] * sizeof(std::uint32_t), selected_values[2u]}};
  expect(on_features.stream_mem_op_atomic ==
             on_features.probed_stream_mem_op_atomic,
         "stream_mem_op_atomic must follow the probe when requested On");
  if (backend == "dx" || backend == "vk") {
    expect(!on_features.probed_stream_mem_op_atomic &&
               !on_features.stream_mem_op_atomic,
           "dx/vk: stream_mem_op_atomic must stay false even with On");
  }

  bool used_mem_op = false;
  {
    auto commands = CommandList::create(1u);
    used_mem_op = try_append_cuda_write_u32_slots(
        commands, on_features, luisa::span{slots, 3u});
    expect(used_mem_op == on_features.stream_mem_op_atomic,
           std::string{backend} +
               ": write helper must return feature flag state");
    if (used_mem_op) {
      stream << commands.commit() << synchronize();
    } else {
      expect(commands.empty(),
             std::string{backend} +
                 ": fallback must not append a CUDA stream mem-op");
      stream << tiny_shader(memop_buffer, selected_slots[0u],
                            selected_values[0u], selected_slots[1u],
                            selected_values[1u], selected_slots[2u],
                            selected_values[2u])
                    .dispatch(1u)
             << synchronize();
    }
  }

  std::vector<std::uint32_t> kernel_result(kSlotCount, 0u);
  std::vector<std::uint32_t> memop_result(kSlotCount, 0u);
  stream << kernel_buffer.copy_to(luisa::span{kernel_result})
         << memop_buffer.copy_to(luisa::span{memop_result})
         << synchronize();
  for (auto i = 0u; i < kSlotCount; ++i) {
    expect(kernel_result[i] == memop_result[i],
           std::string{backend} +
               ": mem-op and tiny kernel state mismatch at slot " +
               std::to_string(i));
  }
  auto expected = initial;
  for (auto i = 0u; i < 3u; ++i) {
    expected[selected_slots[i]] = selected_values[i];
  }
  expect(kernel_result == expected && memop_result == expected,
         std::string{backend} +
             ": selected slot updates and untouched sentinels must match");

  // Off feature must return false and append nothing on every backend.
  {
    auto commands = CommandList::create(1u);
    expect(!try_append_cuda_write_u32_slots(
               commands, off_features, luisa::span{slots, 3u}) &&
               commands.empty(),
           std::string{backend} +
               ": Off feature must not append stream mem-op");
  }
  if (!on_features.probed_stream_mem_op_atomic) {
    // Includes dx/vk with FeatureToggle::On: probed capability stays false.
    auto commands = CommandList::create(1u);
    expect(!try_append_cuda_write_u32_slots(
               commands, on_features, luisa::span{slots, 3u}) &&
               commands.empty() &&
               !try_append_cuda_atomic_add_u32(commands, on_features,
                                               memop_buffer.handle(), 0u,
                                               1u) &&
               commands.empty(),
           std::string{backend} +
               ": unsupported stream mem-op helpers must fail closed");
  }

  // Atomic reduction ADD on CUDA when the atomic-reduction capability exists.
  if (on_features.stream_mem_op_atomic) {
    std::vector<std::uint32_t> atomic_initial{10u, 100u, 0xFFFFFFF0u, 7u};
    auto atomic_buffer =
        device.create_buffer<std::uint32_t>(atomic_initial.size());
    auto atomic_upload = atomic_initial;
    stream << atomic_buffer.copy_from(luisa::span{atomic_upload})
           << synchronize();
    bool used_atomic = false;
    {
      auto commands = CommandList::create(1u);
      used_atomic = try_append_cuda_atomic_add_u32(
          commands, on_features, atomic_buffer.handle(),
          0u * sizeof(std::uint32_t), 5u);
      const CounterWriteSlot additions[2u]{
          {atomic_buffer.handle(), 2u * sizeof(std::uint32_t), 0x20u},
          {atomic_buffer.handle(), 3u * sizeof(std::uint32_t), 1u}};
      used_atomic = try_append_cuda_atomic_add_u32(
                        commands, on_features,
                        luisa::span{additions, 2u}) &&
                    used_atomic;
      expect(used_atomic,
             std::string{backend} +
                 ": atomic add helper must append when probed");
      if (used_atomic) {
        stream << commands.commit() << synchronize();
      }
    }
    std::vector<std::uint32_t> atomic_result(atomic_initial.size(), 0u);
    stream << atomic_buffer.copy_to(luisa::span{atomic_result})
           << synchronize();
    expect(atomic_result[0u] == 15u &&
               atomic_result[1u] == atomic_initial[1u] &&
               atomic_result[2u] == 0x10u &&
               atomic_result[3u] == atomic_initial[3u] + 1u,
           std::string{backend} +
               ": atomic reduction ADD results must be exact");
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    const std::string backend = argc > 1 ? argv[1] : "dx";
    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    expect(static_cast<bool>(device),
           "failed to create device '" + backend + "'");
    auto stream = device.create_stream();

    const auto off_features = query_device_features(device);
    const auto on_features =
        query_device_features(device, plan_2b_on_overrides());
    std::cout << "fallback_parity[" << backend << "] off: "
              << format_device_features(off_features) << std::endl;
    std::cout << "fallback_parity[" << backend << "] on: "
              << format_device_features(on_features) << std::endl;

    test_cyclic_trig(device, stream, off_features, on_features, backend);
    test_warp_aggregation(device, stream, backend);
    test_prefetch_l2(device, stream, off_features, on_features, backend);
    test_stream_mem_op(device, stream, off_features, on_features, backend);

    std::cout << "test_luisa_fallback_parity PASS (" << backend << ")"
              << std::endl;
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "test_luisa_fallback_parity FAIL: " << error.what()
              << std::endl;
    return 1;
  }
}
