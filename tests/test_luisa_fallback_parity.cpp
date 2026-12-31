/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

// Plan 2B parity and state-equivalence tests for the host/JIT fallback
// branches:
//   1. fast_math turn-based trig (sine_turns/cosine_turns/
//      sine_cosine_turns) portable vs CUDA shader_sin_2pi.
//   2. warp leader checks (warp_is_first_active_lane) and keyed aggregation
//      (warp_atomic_alloc_slot / warp_atomic_histogram_add) warp vs scalar.
//   3. maybe_prefetch_l2 off vs on bitwise-identical kernel output.
//   4. CUDA stream memory ops (write / atomic add) vs tiny clear kernel exact
//      counter state equivalence and non-CUDA fail-closed behavior.
//   5. Production background importance baking honors the scene's resolved
//      device_features.shader_sin_2pi through the compiled world shader.
//      `psycles_luisa` is a static library linked into both this executable
//      and psycles_engine.dll, so each module has its own
//      `current_recording` TLS slot; a recording-time guard installed
//      here only affects locally recorded DSL. The ground-truth distribution
//      is therefore baked by a local Kernel2D Gabor probe under explicit
//      feature guards and compared against the production distribution.
//
// Run with: test_luisa_fallback_parity cuda | dx | vk

#include <psycles/core/device/recording.h>
#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/compiler/svm/types.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/scene/scene.h>
#include <psycles/render/world/lights/environment_map.h>
#include <psycles/platform/fast_math.h>
#include <psycles/render/shaders/nodes/gabor.h>
#include <psycles/platform/device_feature_dsl.h>
#include <psycles/platform/device_features.h>
#include <psycles/render/world/lights/background_distribution.h>

#include "../src/render/world/lights/environment.h"
#include "../src/render/world/compiled_scene.h"
#include <psycles/core/device/warp_atomics.h>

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
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace luisa::compute;
using namespace psycles::render;
namespace render_detail = psycles::render::detail;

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

[[nodiscard]] psycles::platform::DeviceFeatureOverrides
plan_2b_on_overrides() noexcept {
  psycles::platform::DeviceFeatureOverrides overrides{};
  overrides.shader_sin_2pi = psycles::platform::FeatureToggle::On;
  overrides.prefetch_l2 = psycles::platform::FeatureToggle::On;
  overrides.stream_mem_op_atomic = psycles::platform::FeatureToggle::On;
  return overrides;
}

// ---------------------------------------------------------------------------
// 1. fast_math turn-based trig
// ---------------------------------------------------------------------------

[[nodiscard]] std::vector<float>
run_cyclic_trig(Device &device, Stream &stream,
                const std::vector<float> &inputs,
                const psycles::core::device::FeatureSet &features,
                std::string_view label) {
  psycles::core::device::RecordingScope recording{features, true};
  Kernel1D kernel = [](BufferFloat in, BufferFloat out) noexcept {
    const auto i = dispatch_x();
    const auto x = in.read(i);
    out.write(i * 4u + 0u, psycles::platform::fast_math::sine_turns(x));
    out.write(i * 4u + 1u, psycles::platform::fast_math::cosine_turns(x));
    const auto sc = psycles::platform::fast_math::sine_cosine_turns(x);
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

void test_recording_lifetime(Device &device, Stream &stream,
                             const psycles::core::device::FeatureSet &features) {
  using psycles::core::device::RecordingScope;
  const auto make_probe = [] {
    return psycles::core::device::record_once([] {
      return Callable{[](Float x) noexcept {
        const float mode = RecordingScope::native_sfu() ? 1.0f : 0.0f;
        return make_float2(psycles::platform::fast_math::sine(x), mode);
      }};
    });
  };
  Kernel1D kernel = [&](BufferFloat out) noexcept {
    const Float x = cast<float>(dispatch_x()) + 0.625f;
    const RecordingScope outer{features, false};
    const auto portable = make_probe();
    const auto a = portable(x);
    out.write(0u, a.x);
    out.write(1u, a.y);
    {
      const RecordingScope inner{features, true};
      const auto native = make_probe();
      expect(native.function_builder() != portable.function_builder(),
             "nested recording must not reuse the outer AST");
      const auto b = native(x);
      out.write(2u, b.x);
      out.write(3u, b.y);
    }
    const auto restored = make_probe();
    expect(portable.function_builder() == restored.function_builder(),
           "restoring the outer recording must reuse its AST");
    const auto c = restored(x);
    out.write(4u, c.x);
    out.write(5u, c.y);
  };
  // All lookup tables have been destroyed before compilation starts.
  auto shader = device.compile(kernel, ShaderOption{.enable_cache = false});
  expect(static_cast<bool>(shader), "compile after closing recording scopes");
  std::array<float, 6u> result{};
  auto buffer = device.create_buffer<float>(result.size());
  stream << shader(buffer).dispatch(1u) << buffer.copy_to(result.data()) << synchronize();
  expect(result[1] == 0.0f && result[3] == 1.0f && result[5] == 0.0f,
         "recorded math modes must alternate portable, native, portable");
  expect(result[0] == result[4] && std::abs(result[0] - std::sin(0.625f)) < 1.0e-6f &&
             std::abs(result[2] - std::sin(0.625f)) < 1.0e-6f,
         "both specializations survive release of the lookup tables");
}

void test_cyclic_trig(Device &device, Stream &stream,
                      const psycles::core::device::FeatureSet &off_features,
                      const psycles::core::device::FeatureSet &on_features,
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
// 2. Warp leader / keyed aggregation equivalence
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
            slot = psycles::core::device::warp_atomic_alloc_slot(
                counter_buffer, 0u, warp_size);
          }
          $elif(mode == 2u) {
            slot = psycles::core::device::warp_atomic_alloc_slot(
                counter_buffer, 1u, warp_size);
          }
          $elif(mode == 3u) {
            slot = psycles::core::device::warp_atomic_alloc_slot(
                counter_buffer, 0u, warp_size);
          };
          $if(mode != 0u) { slot_buffer.write(x, slot); };
        };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    if (!shader) {
      fail(std::string{backend} + ": warp_atomic_alloc_slot shader compile");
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
  std::vector<std::uint32_t> tokens(128u + 19u, 0u);
  for (auto lane = 0u; lane < 32u; ++lane) {
    tokens[0u * 32u + lane] = 1u;               // uniform token 1
    tokens[1u * 32u + lane] = 2u;               // uniform token 2
    tokens[2u * 32u + lane] = lane % 3u;        // divergent 0/1/2
    tokens[3u * 32u + lane] = 0u;               // uniform ignored token
  }
  // The last partial warp exceeds the four coalescing rounds.
  constexpr auto buckets = 7u;
  for (auto i = 128u; i < tokens.size(); ++i) {
    tokens[i] = 1u + (i - 128u) % buckets;
  }
  std::array<std::uint32_t, buckets> expected_tokens{};
  for (const auto token : tokens) {
    if (token != 0u) {
      ++expected_tokens[token - 1u];
    }
  }
  auto run_tokens = [&](std::uint32_t warp_size) {
    auto input = tokens;
    auto token_buffer =
        device.create_buffer<std::uint32_t>(input.size());
    auto counter_buffer = device.create_buffer<std::uint32_t>(buckets);
    std::vector<std::uint32_t> zero_counters(buckets, 0u);
    Kernel1D kernel =
        [warp_size](BufferUInt token_buffer,
                    BufferUInt counter_buffer) noexcept {
          set_block_size(32u);
          const auto x = dispatch_x();
          const auto token = token_buffer.read(x);
          $if(token != 0u) {
            psycles::core::device::warp_atomic_histogram_add(
                counter_buffer, token - 1u, warp_size);
          };
        };
    auto shader = device.compile(
        kernel, ShaderOption{.enable_cache = false});
    if (!shader) {
      fail(std::string{backend} + ": token counter shader compile");
    }
    std::vector<std::uint32_t> counters(buckets, 0u);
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
  for (auto i = 0u; i < buckets; ++i) {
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
                      const psycles::core::device::FeatureSet &off_features,
                      const psycles::core::device::FeatureSet &on_features,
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

  auto run = [&](const psycles::core::device::FeatureSet &features, const char *variant) {
    psycles::core::device::RecordingScope recording{features, true};
    Kernel1D kernel = [](BufferUInt input, BufferUInt order,
                         BufferUInt output) noexcept {
      set_block_size(64u);
      const auto x = dispatch_x();
      const auto index = order.read(x);
      psycles::platform::maybe_prefetch_l2(input, index);
      psycles::platform::maybe_prefetch_l2(input.device_address() +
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
                        const psycles::core::device::FeatureSet &off_features,
                        const psycles::core::device::FeatureSet &on_features,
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

  const psycles::platform::CounterWriteSlot slots[3u]{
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
    used_mem_op = psycles::platform::try_append_cuda_write_u32_slots(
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
    expect(!psycles::platform::try_append_cuda_write_u32_slots(
               commands, off_features, luisa::span{slots, 3u}) &&
               commands.empty(),
           std::string{backend} +
               ": Off feature must not append stream mem-op");
  }
  if (!on_features.probed_stream_mem_op_atomic) {
    // Includes dx/vk with FeatureToggle::On: probed capability stays false.
    auto commands = CommandList::create(1u);
    expect(!psycles::platform::try_append_cuda_write_u32_slots(
               commands, on_features, luisa::span{slots, 3u}) &&
               commands.empty() &&
               !psycles::platform::try_append_cuda_atomic_add_u32(commands, on_features,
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
      used_atomic = psycles::platform::try_append_cuda_atomic_add_u32(
          commands, on_features, atomic_buffer.handle(),
          0u * sizeof(std::uint32_t), 5u);
      const psycles::platform::CounterWriteSlot additions[2u]{
          {atomic_buffer.handle(), 2u * sizeof(std::uint32_t), 0x20u},
          {atomic_buffer.handle(), 3u * sizeof(std::uint32_t), 1u}};
      used_atomic = psycles::platform::try_append_cuda_atomic_add_u32(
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

// ---------------------------------------------------------------------------
// 5. Background importance baking uses resolved device features
// ---------------------------------------------------------------------------

constexpr std::uint32_t kBackgroundImportanceMapWidth = 4u;
constexpr std::uint32_t kBackgroundImportanceMapHeight = 2u;

// World shader: Background.Color * (|Gabor.Value| + 0.1) * 4.
//
// The 2D Gabor kernel evaluates
// `psycles::platform::fast_math::sine_cosine_turns(dot(position, frequency_vector))`
// (src/render/shaders/nodes/gabor.cpp) with turn counts up to ~1000 when
// Frequency = 1000. The portable fallback records `sin(turns * float(2*pi))`
// through the native SFU fast-math path (`FMUL 2*pi`, `FMUL.RZ 1/(2*pi)`,
// `MUFU.SIN/COS`), whose FP32 `2*pi` multiplication and round-toward-zero
// scaling shift the reduced turn count by up to one ULP (~1e-4 turns at
// 500-1000 turns). CUDA 13.5 `sincos_2pi(turns)` feeds the turn count straight
// to `MUFU.SIN/COS`, so the two paths produce a clear, measurable difference
// in `Gabor.Value`. (`Intensity` = |phasor| / norm cancels most of that
// difference at these sample points, so the probe uses |Value| instead.)
//
// `setup_background_shader_data` binds Geometry.Incoming to the
// negated equirectangular background ray direction produced by
// `environment_map::equirectangular_to_direction`, which itself goes
// through `psycles::platform::fast_math::sine_cosine_turns(u)`.
[[nodiscard]] psycles::scene::ShaderGraph
make_background_importance_probe_shader() {
  using namespace psycles::scene;
  using namespace psycles::compiler;
  ShaderGraph graph;
  const auto geometry =
      graph.add_node(node_type::geometry, "Background incoming");
  const auto gabor =
      graph.add_node(node_type::gabor_texture, "Gabor importance probe");
  const auto absolute =
      graph.add_node(node_type::math, "Absolute Gabor value");
  const auto biased =
      graph.add_node(node_type::math, "Bias Gabor value");
  const auto scaled =
      graph.add_node(node_type::math, "Scale Gabor probe");
  const auto background =
      graph.add_node(node_type::background, "Importance probe background");
  const auto configured =
      graph.connect({.node = geometry, .socket = "Incoming"},
                    gabor, "Vector") &&
      graph.set_property(gabor, "Type", SocketValue::string("2D")) &&
      graph.set_input(
          gabor, "Scale", SocketValue::floating(5.0f)) &&
      graph.set_input(
          gabor, "Frequency", SocketValue::floating(1000.0f)) &&
      graph.set_input(
          gabor, "Anisotropy", SocketValue::floating(1.0f)) &&
      graph.set_input(
          gabor, "Orientation 2D",
          SocketValue::floating(0.7853981633974483f)) &&
      graph.connect({.node = gabor, .socket = "Value"},
                    absolute, "A") &&
      graph.set_property(
          absolute, "Operation", SocketValue::string("ABSOLUTE")) &&
      graph.connect({.node = absolute, .socket = "Value"},
                    biased, "A") &&
      graph.set_property(
          biased, "Operation", SocketValue::string("ADD")) &&
      graph.set_input(
          biased, "B", SocketValue::floating(0.1f)) &&
      graph.connect({.node = biased, .socket = "Value"},
                    scaled, "A") &&
      graph.set_property(
          scaled, "Operation", SocketValue::string("MULTIPLY")) &&
      graph.set_input(
          scaled, "B", SocketValue::floating(4.0f)) &&
      graph.set_input(
          background, "Color", SocketValue::color({1.0f, 1.0f, 1.0f})) &&
      graph.connect({.node = scaled, .socket = "Value"},
                    background, "Strength");
  if (!configured) {
    fail("background_importance: failed to configure probe shader graph");
  }
  graph.set_root(
      ShaderDomain::surface,
      OutputRef{.node = background, .socket = "Closure"});
  return graph;
}

[[nodiscard]] psycles::scene::SceneSnapshot
make_background_importance_scene() {
  using namespace psycles::scene;
  using namespace psycles::compiler;
  constexpr MaterialId material_id{1u};
  constexpr CameraId camera_id{2u};
  SceneSnapshot snapshot;
  snapshot.revision = 1u;
  auto shader = make_background_importance_probe_shader();
  const ShaderCompiler compiler{make_core_node_registry()};
  const auto compilation = compiler.compile(shader);
  if (!compilation.ok()) {
    const auto diagnostic =
        compilation.diagnostics.empty()
            ? std::string{"source graph validation failed"}
            : compilation.diagnostics.front().message;
    fail("background_importance: ShaderGraph did not compile: " +
         diagnostic);
  }
  snapshot.materials.emplace(
      material_id,
      MaterialDesc{
          .name = "Background importance probe",
          .shader = std::move(shader)});
  snapshot.world_shader = material_id;
  snapshot.world_sampling = WorldSampling::automatic;
  CameraDesc camera;
  camera.name = "Camera";
  camera.projection = CameraProjection::perspective;
  snapshot.cameras.emplace(camera_id, std::move(camera));
  snapshot.active_camera = camera_id;
  return snapshot;
}

[[nodiscard]] std::shared_ptr<psycles::render::detail::SceneData>
compile_background_importance_scene(
    Device &device, const psycles::scene::SceneSnapshot &snapshot,
    psycles::platform::FeatureToggle sin_2pi_toggle, std::string_view label) {
  EngineConfig options{};
  options.tuning.device_features.shader_sin_2pi = sin_2pi_toggle;
  options.tuning.native_sfu_fast_math = true;
  Engine backend{
      luisa::compute::Device{device.impl_shared()}, std::move(options)};
  auto compilation = backend.compile_scene(snapshot);
  if (!compilation.ok()) {
    const auto diagnostic =
        compilation.diagnostics.empty()
            ? std::string{"unknown diagnostic"}
            : compilation.diagnostics.front().message;
    fail(std::string{label} + ": compile_scene failed: " + diagnostic);
  }
  const auto *compiled =
      dynamic_cast<const render_detail::DeviceScene *>(
          compilation.scene.get());
  if (compiled == nullptr || !compiled->data()) {
    fail(std::string{label} +
         ": compile_scene did not produce a DeviceScene");
  }
  auto data = compiled->data();
  // 4x2 map = 8 pixel centers at varied (u, v) so no single accidental zero
  // can hide the probe difference. The production distribution builder owns
  // the actual compilation of the importance kernel.
  data->background_map_width = kBackgroundImportanceMapWidth;
  data->background_map_height = kBackgroundImportanceMapHeight;
  data->background_map_weight = 1.0f;
  return data;
}

struct DistributionReadback {
  std::vector<luisa::float2> conditional;
  std::vector<luisa::float2> marginal;
};

// Ground-truth background distribution for the Gabor importance probe,
// recorded locally in this executable. `psycles_luisa` is a static library
// linked into both the test binary and psycles_engine.dll, so each module owns
// a separate `current_recording` TLS slot; `RecordingScope`
// here only affects the DSL recorded inside this function.
[[nodiscard]] DistributionReadback run_gabor_reference_distribution(
    Device &device, Stream &stream, const psycles::core::device::FeatureSet &features) {
  psycles::core::device::RecordingScope recording{features, true};
  constexpr auto pixel_count =
      static_cast<std::size_t>(kBackgroundImportanceMapWidth) *
      kBackgroundImportanceMapHeight;
  Kernel2D kernel = [](BufferFloat4 output) noexcept {
    const auto coordinate = dispatch_id().xy();
    const auto u = (cast<float>(coordinate.x) + 0.5f) /
                   float(kBackgroundImportanceMapWidth);
    const auto v = (cast<float>(coordinate.y) + 0.5f) /
                   float(kBackgroundImportanceMapHeight);
    const auto direction =
        environment_map::equirectangular_to_direction(u, v);
    const auto incoming = -direction;
    const auto gabor = psycles::render::shaders::gabor::evaluate(
        luisa::compute::UInt{static_cast<std::uint32_t>(
            psycles::compiler::svm::NODE_GABOR_TYPE_2D)},
        incoming,
        luisa::compute::make_float3(
            1.4142135623730951f, 1.4142135623730951f, 0.0f),
        5.0f, 1000.0f, 1.0f, 0.7853981633974483f);
    const auto strength =
        (luisa::compute::abs(gabor.x) + 0.1f) * 4.0f;
    output.write(
        coordinate.y * kBackgroundImportanceMapWidth + coordinate.x,
        luisa::compute::make_float4(
            strength, strength, strength, 1.0f));
  };
  auto shader = device.compile(kernel, ShaderOption{.enable_cache = false});
  if (!shader) {
    fail("background_importance: local Gabor reference shader must compile");
  }
  auto output_buffer = device.create_buffer<luisa::float4>(pixel_count);
  std::vector<luisa::float4> readback(pixel_count, luisa::float4{});
  stream << shader(output_buffer)
                .dispatch(kBackgroundImportanceMapWidth,
                          kBackgroundImportanceMapHeight)
         << output_buffer.copy_to(luisa::span{readback})
         << synchronize();
  std::vector<psycles::Vec3f> radiance{};
  radiance.reserve(readback.size());
  for (const auto value : readback) {
    radiance.emplace_back(value.x, value.y, value.z);
  }
  const auto distribution =
      psycles::render::lights::build_background_distribution(
          radiance, kBackgroundImportanceMapWidth,
          kBackgroundImportanceMapHeight);
  expect(distribution.valid(),
         "background_importance: Gabor reference distribution must be valid");
  DistributionReadback result{
      .conditional = std::vector<luisa::float2>{},
      .marginal = std::vector<luisa::float2>{}};
  result.conditional.reserve(distribution.conditional.size());
  for (const auto entry : distribution.conditional) {
    result.conditional.emplace_back(entry.function, entry.cumulative);
  }
  result.marginal.reserve(distribution.marginal.size());
  for (const auto entry : distribution.marginal) {
    result.marginal.emplace_back(entry.function, entry.cumulative);
  }
  return result;
}

void test_background_importance_uses_device_features(
    Device &device, Stream &stream,
    const psycles::core::device::FeatureSet &off_features,
    const psycles::core::device::FeatureSet &on_features, std::string_view backend) {
  const auto snapshot = make_background_importance_scene();
  const auto data_off = compile_background_importance_scene(
      device, snapshot, psycles::platform::FeatureToggle::Off,
      std::string{backend} + " background_importance/off");
  const auto data_on = compile_background_importance_scene(
      device, snapshot, psycles::platform::FeatureToggle::On,
      std::string{backend} + " background_importance/on");

  expect(!data_off->device_features.shader_sin_2pi,
         std::string{backend} +
             ": Off override must resolve shader_sin_2pi=false");
  expect(data_on->device_features.shader_sin_2pi ==
             on_features.shader_sin_2pi,
         std::string{backend} +
             ": On override must match the probed feature policy");
  expect(data_off->background_shader_id != ~std::uint32_t{0u} &&
             data_on->background_shader_id != ~std::uint32_t{0u},
         std::string{backend} +
             ": world shader must be installed as the background closure");

  render_detail::RenderKernelParameters parameters{};
  parameters.full_width = 1u;
  parameters.full_height = 1u;
  parameters.camera_transform =
      parameters.camera_inverse_transform = luisa::make_float4x4(1.0f);

  const auto read_distribution =
      [&](const std::shared_ptr<render_detail::SceneData> &data) {
        auto distribution =
            render_detail::build_background_sampling_distribution(
                data, stream, parameters);
        expect(distribution != nullptr,
               std::string{backend} +
                   ": build_background_sampling_distribution returned null");
        DistributionReadback result{
            .conditional = std::vector<luisa::float2>(
                static_cast<std::size_t>(
                    kBackgroundImportanceMapWidth + 1u) *
                kBackgroundImportanceMapHeight),
            .marginal = std::vector<luisa::float2>(
                static_cast<std::size_t>(
                    kBackgroundImportanceMapHeight) + 1u)};
        stream << distribution->conditional
                      .copy_to(luisa::span{result.conditional})
               << distribution->marginal
                      .copy_to(luisa::span{result.marginal})
               << synchronize();
        return result;
      };
  const auto max_diff = [](const std::vector<luisa::float2> &lhs,
                           const std::vector<luisa::float2> &rhs) {
    expect(lhs.size() == rhs.size(),
           "background_importance: readback size mismatch");
    auto result = 0.0f;
    for (auto i = std::size_t{0u}; i < lhs.size(); ++i) {
      result = std::max(result, std::abs(lhs[i].x - rhs[i].x));
      result = std::max(result, std::abs(lhs[i].y - rhs[i].y));
    }
    return result;
  };

  const auto off = read_distribution(data_off);
  const auto on = read_distribution(data_on);
  const auto ref_off =
      run_gabor_reference_distribution(device, stream, off_features);
  const auto ref_on =
      run_gabor_reference_distribution(device, stream, on_features);
  expect(std::isfinite(off.marginal[2u].x) && off.marginal[2u].x > 0.0f,
         std::string{backend} +
             ": portable background importance probe must stay positive and "
             "finite");
  expect(std::isfinite(on.marginal[2u].x) && on.marginal[2u].x > 0.0f,
         std::string{backend} +
             ": background importance probe must stay positive and finite");

  // The production distribution is recorded inside psycles_engine.dll; with
  // shader_sin_2pi off it must reproduce the local portable Gabor reference.
  expect(max_diff(off.conditional, ref_off.conditional) < 1.0e-5f &&
             max_diff(off.marginal, ref_off.marginal) < 1.0e-5f,
         std::string{backend} +
             ": portable background importance must match the local Gabor "
             "reference distribution");

  if (on_features.shader_sin_2pi) {
    const auto ref_vs_off = max_diff(ref_on.conditional, ref_off.conditional);
    const auto on_vs_off = max_diff(on.conditional, off.conditional);
    const auto on_vs_ref = max_diff(on.conditional, ref_on.conditional);
    std::cout << "background_importance[" << backend
              << "] marginal_off=" << off.marginal[2u].x
              << " marginal_on=" << on.marginal[2u].x
              << " ref_vs_off=" << ref_vs_off
              << " on_vs_off=" << on_vs_off
              << " on_vs_ref=" << on_vs_ref << std::endl;

    // Sanity check: the local Gabor probe must actually distinguish the
    // sincos_2pi path from the portable sin(2*pi*x) path.
    expect(ref_vs_off > 1.0e-4f,
           std::string{backend} +
               ": Gabor background probe must distinguish sincos_2pi from "
               "portable sin(2*pi*x)");
    // build_background_sampling_distribution must record the importance
    // kernel under data->device_features; otherwise `on` stays on the
    // portable path and matches `off` instead of `ref_on`.
    expect(on_vs_off > 1.0e-4f && on_vs_ref < 1.0e-5f,
           std::string{backend} +
               ": background importance must match the sincos_2pi reference "
               "when enabled");
  } else {
    // CUDA < 13.5 and non-CUDA backends: the probe stays false even with On,
    // so both the production and reference distributions must stay on the
    // portable fallback path.
    std::cout << "background_importance[" << backend
              << "] marginal_off=" << off.marginal[2u].x
              << " marginal_on=" << on.marginal[2u].x
              << " (portable fallback)" << std::endl;
    expect(max_diff(on.conditional, off.conditional) == 0.0f &&
               max_diff(on.marginal, off.marginal) == 0.0f,
           std::string{backend} +
               ": background importance fallback must match the portable path");
    expect(max_diff(ref_on.conditional, ref_off.conditional) == 0.0f &&
               max_diff(ref_on.marginal, ref_off.marginal) == 0.0f,
           std::string{backend} +
               ": Gabor reference fallback must match the portable path");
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

    const auto off_features = psycles::platform::query_device_features(device);
    const auto on_features =
        psycles::platform::query_device_features(device, plan_2b_on_overrides());
    std::cout << "fallback_parity[" << backend << "] off: "
              << psycles::platform::format_device_features(off_features) << std::endl;
    std::cout << "fallback_parity[" << backend << "] on: "
              << psycles::platform::format_device_features(on_features) << std::endl;

    test_recording_lifetime(device, stream, off_features);
    test_cyclic_trig(device, stream, off_features, on_features, backend);
    test_warp_aggregation(device, stream, backend);
    test_prefetch_l2(device, stream, off_features, on_features, backend);
    test_stream_mem_op(device, stream, off_features, on_features, backend);
    test_background_importance_uses_device_features(
        device, stream, off_features, on_features, backend);

    std::cout << "test_luisa_fallback_parity PASS (" << backend << ")"
              << std::endl;
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "test_luisa_fallback_parity FAIL: " << error.what()
              << std::endl;
    return 1;
  }
}
