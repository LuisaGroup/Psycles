#include <psycles/luisa/device_execution.h>
#include "../render/passes/sppm/pass.h"
#include "path_tracer_internal.h"
#include "../render/film/optional_light_passes.h"
#include "../render/schedule/host_profiler_hook.h"
#include "../render/world/geometry/curve_ribbon_component.h"
#include "../render/world/geometry/curve_ribbon_audit.h"
#include "../render/schedule/scheduler_tiling.h"
#include "../render/lights/nee_ris_tile_table.h"
#include "../render/schedule/memory/vt/cache.h"
#include "../render/schedule/memory/ooc/accel_cache.h"
#include "../render/schedule/memory/geometry_replay.h"
#include "../render/schedule/memory/ooc/instance_partition_cache.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/rhi/device_memory_info.h>
#include <luisa/runtime/command_list.h>
#include <luisa/runtime/event.h>

#include <psycles/core/parallel.h>
#include <psycles/sampling/film_response.h>
#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/volume_guiding.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <locale>
#include <mutex>
#include <sstream>
#include <string_view>
#include <type_traits>
#include <vector>

namespace psycles::luisa_backend::detail {
namespace {

std::uint64_t curve_profile_sum(const std::vector<luisa::uint> &words,
                                std::size_t domain, CurveRibbonProbe::Field field) {
  using C = CurveRibbonProbe;
  const auto base = domain * C::domain_words + field * C::field_words;
  auto n = static_cast<std::uint64_t>(words[base + C::shards]) << 32u;
  for (std::size_t i = 0; i < C::shards; ++i) { n += words[base + i]; }
  return n;
}

void report_curve_audit(Stream &stream, const Buffer<luisa::uint4> &records,
                        const std::vector<luisa::uint> &words, std::uint32_t shift,
                        std::uint32_t first, std::uint32_t count) {
  using C = CurveRibbonProbe;
  const auto start = std::chrono::steady_clock::now();
  const auto count64 = [&](std::size_t offset) {
    return words[offset] | (static_cast<std::uint64_t>(words[offset + 1u]) << 32u);
  };
  const auto overflow = count64(C::audit_overflow);
  const auto other = count64(C::audit_other);
  const auto interior = [&](unsigned domain) { return count64(C::audit_interior + 2u * domain); };
  const auto interior_count = interior(C::main) + interior(C::shadow) + interior(C::ao);
  const auto stored = words[C::audit_stored];
  const auto limit = std::min(stored, C::audit_capacity);
  std::uint64_t profile_hits{};
  for (unsigned d = 0; d < C::domain_count; ++d) {
    profile_hits += curve_profile_sum(words, d, C::hits);
  }
  // Only transfer the populated prefix. Each temporary readback is <= 14 MiB.
  static_assert(sizeof(luisa::uint4) == 16u && C::audit_vectors == 7u);
  constexpr auto chunk = 1u << 17u;
  std::vector<luisa::uint4> scratch(std::min(limit, chunk) * C::audit_vectors);
  CurveRibbonAudit audit{};
  for (std::size_t begin = 0u; begin < limit; begin += chunk) {
    const auto n = std::min<std::size_t>(chunk, limit - begin);
    stream << records.view(begin * C::audit_vectors, n * C::audit_vectors).copy_to(scratch.data())
           << synchronize();
    for (std::size_t i = 0; i < n; ++i) {
      audit.check(scratch.data() + i * C::audit_vectors);
    }
  }
  const auto total = stored + interior_count;
  bool count_ok = shift != 0u || profile_hits == total + overflow + other;
  if (!shift && !other && !overflow) {
    for (unsigned d = 0; d < C::domain_count; ++d)
      count_ok &= curve_profile_sum(words, d, C::hits) == audit.by_domain[d].checked + interior(d);
  }
  const bool complete = !overflow && !audit.invalid && audit.all.checked == stored && count_ok;
  const bool intervals_ok = complete && total && !audit.all.tight_misses;
  const bool passed = intervals_ok && !audit.all.tight_prefix_misses && !audit.all.tight_outside;
  const auto elapsed = std::chrono::duration<double, std::milli>(
      std::chrono::steady_clock::now() - start).count();
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out.precision(17);
  out << std::boolalpha << "{\"first\":" << first << ",\"count\":" << count
      << ",\"bounds\":\"control\",\"capacity\":" << C::audit_capacity
      << ",\"gpu_record_bytes\":" << records.size_bytes()
      << ",\"bspline_hits\":" << total + overflow << ",\"stored\":" << stored
      << ",\"gpu_interior\":" << interior_count
      << ",\"gpu_interior_main\":" << interior(C::main)
      << ",\"gpu_interior_shadow\":" << interior(C::shadow)
      << ",\"gpu_interior_ao\":" << interior(C::ao)
      << ",\"overflow\":" << overflow << ",\"non_bspline_hits\":" << other
      << ",\"invalid_records\":" << audit.invalid << ",\"profile_count_match\":";
  if (shift == 0u) { out << count_ok; } else { out << "null"; }
  out << ",\"complete\":" << complete << ",\"intervals_passed\":" << intervals_ok
      << ",\"passed\":" << passed << ",\"readback_check_ms\":" << elapsed << ",\"all\":";
  audit.all.json(out);
  out << ",\"guarded_passed\":" << (complete && count_ok && !shift && total &&
      !other && !audit.guarded.tight_misses && !audit.guarded.tight_prefix_misses &&
      !audit.guarded.tight_outside) << ",\"guarded\":";
  audit.guarded.json(out);
  if (audit.all.tight_outside) {
    out << ",\"worst_uint4\":[";
    for (unsigned i = 0; i < audit.worst.size(); ++i) {
      const auto &v = audit.worst[i];
      if (i) out << ',';
      out << '[' << v.x << ',' << v.y << ',' << v.z << ',' << v.w << ']';
    }
    out << ']';
  }
  out << ",\"main\":";
  audit.by_domain[C::main].json(out);
  out << ",\"shadow\":";
  audit.by_domain[C::shadow].json(out);
  out << ",\"ao\":";
  audit.by_domain[C::ao].json(out);
  out << '}';
  LUISA_INFO("PSYCLES_CURVE_AUDIT_JSON={}", out.str());
}

void report_curve_profile(const std::vector<luisa::uint> &words,
                          std::uint32_t shift, std::uint32_t first,
                          std::uint32_t count, std::size_t pixels) {
  using C = CurveRibbonProbe;
  static constexpr std::array names{"main", "shadow", "ao"};
  static_assert(names.size() == C::domain_count);
  std::ostringstream out;
  out << "{\"first\":" << first << ",\"count\":" << count
      << ",\"pixels\":" << pixels << ",\"sample_period\":" << (1u << shift)
      << ",\"raw_counts\":true";
  for (std::size_t d = 0; d < names.size(); ++d) {
    const auto sum = [&](C::Field field) { return curve_profile_sum(words, d, field); };
    const auto calls = sum(C::calls);
    const auto hits = sum(C::hits);
    const auto excluded = sum(C::excluded);
    const auto proxy = sum(C::proxy_probe);
    const auto outside = sum(C::outside_interval);
    const auto intervals = sum(C::intervals);
    const auto quads = sum(C::quads);
    out << ",\"" << names[d] << "\":{\"candidates\":" << calls + excluded + proxy + outside
        << ",\"proxy_probe_only\":" << proxy << ",\"outside_interval\":" << outside
        << ",\"identity_excluded\":" << excluded << ",\"calls\":" << calls
        << ",\"exact_rejects\":" << calls - hits << ",\"ribbon_hits\":" << hits
        << ",\"intervals\":" << intervals << ",\"cylinder_rejects\":" << intervals - quads
        << ",\"quad_tests\":" << quads << ",\"self_rejected_quads\":" << sum(C::radius_rejects)
        << '}';
  }
  out << '}';
  LUISA_INFO("PSYCLES_CURVE_PROFILE_JSON={}", out.str());
}

[[nodiscard]] Float3 safe_divide_even_color_device(
    const Float4 &numerator,
    const Float4 &denominator) noexcept {
  auto x = def(0.0f);
  $if (denominator.x != 0.0f) {
    x = numerator.x / denominator.x;
  };
  auto y = def(0.0f);
  $if (denominator.y != 0.0f) {
    y = numerator.y / denominator.y;
  };
  auto z = def(0.0f);
  $if (denominator.z != 0.0f) {
    z = numerator.z / denominator.z;
  };
  $if (denominator.x == 0.0f) {
    $if (denominator.y == 0.0f) {
      x = z;
      y = z;
    } $elif (denominator.z == 0.0f) {
      x = y;
      z = y;
    } $else {
      x = 0.5f * (y + z);
    };
  } $elif (denominator.y == 0.0f) {
    $if (denominator.z == 0.0f) {
      y = x;
      z = x;
    } $else {
      y = 0.5f * (x + z);
    };
  } $elif (denominator.z == 0.0f) {
    z = 0.5f * (x + y);
  };
  return make_float3(x, y, z);
}

// Grid-stride linear clear: consecutive lanes always write consecutive
// elements (512 B per float4 warp store), independent of the host's 1D
// dispatch extent. Clamping to the bound view keeps sentinel or aliased
// buffers inside their allocation and makes over-dispatch safe.
template<typename Buffer, typename T>
void clear_linear_buffer(const Buffer &buffer,
                         UInt total,
                         UInt first,
                         UInt stride,
                         const T &zero) noexcept {
  UInt index = first;
  $while(index < total) {
    buffer.write(index, zero);
    // Compare the remaining distance before adding to avoid wraparound.
    $if(total - index <= stride) { $break; };
    index += stride;
  };
}

// D3D12 caps one dimension of a 1D compute grid at 65,535 thread groups.
// Grid-stride kernels clamp their 1D dispatch to 65,535 * 256 threads and
// receive the unclamped element count as a uniform argument.
constexpr std::size_t max_1d_dispatch_threads = 65535u * 256u;

template<bool UseByteBuffer>
[[nodiscard]] auto make_film_resolve_kernel() {
  using ResolvedOutProto = std::conditional_t<
      UseByteBuffer, luisa::compute::ByteBuffer, Buffer<float>>;
  using ResolvedOutVar = std::conditional_t<
      UseByteBuffer, luisa::compute::ByteBufferVar, BufferFloat>;
  using ResolveKernel = Kernel1D<
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::float4>,
      Buffer<luisa::uint>,
      ResolvedOutProto,
      std::uint32_t,
      std::uint32_t,
      std::uint32_t,
      std::uint32_t,
      float>;
  ResolveKernel resolve_kernel =
      [](BufferFloat4 combined,
         BufferFloat4 normal,
         BufferFloat4 albedo,
         BufferFloat4 light_passes,
         BufferFloat4 diagnostic_aovs,
         BufferUInt sample_count,
         ResolvedOutVar resolved_out,
         UInt first_pixel,
         UInt count,
         UInt pass_kind,
         UInt channels,
         Float exposure) noexcept {
        constexpr auto block_size = FilmPassAccessorGpu::resolve_block_size;
        set_block_size(block_size);
        luisa::compute::Shared<float> stage_out{block_size * 3u};
        const auto tx = luisa::compute::thread_x();
        const auto grid_stride = luisa::compute::dispatch_size_x();
        UInt block_base = luisa::compute::block_x() * block_size;
        // Grid-stride loop over full blocks so a 1D dispatch clamped to
        // 65,535 * 256 threads still resolves every pixel while keeping every
        // lane in the workgroup alive for sync_block() on all execution models.
        UInt remaining = select(0u, count - block_base, block_base < count);
        $while (remaining > 0u) {
          const auto local = block_base + tx;

          auto value = def(make_float4(0.0f));
          $if (local < count) {
            const auto i = first_pixel + local;
            const auto samples = sample_count.read(i);
            const auto denominator = cast<float>(max(samples, 1u));
            const auto inv_denominator = 1.0f / denominator;
            const auto exposure_scale = exposure * inv_denominator;
            const auto light_pass_base = i * light_pass_buffer_count;
            const auto read_light_pass =
                [&](LightPassBuffer kind) noexcept -> Float4 {
              return light_passes.read(light_pass_base + light_pass_index(kind));
            };
            const auto divided_light_pass =
                [&](LightPassBuffer kind, const Float4 &color) noexcept -> Float4 {
              const auto divided =
                  safe_divide_even_color_device(read_light_pass(kind), color) *
                  exposure;
              return make_float4(divided, 1.0f);
            };

            const auto diagnostic_stride = select(
                2u, 3u, diagnostic_aovs.size() == 3u * combined.size());
            $switch (pass_kind) {
              $case (static_cast<std::uint32_t>(PassKind::combined)) {
                const auto c = combined.read(i);
                value = make_float4(
                    c.xyz() * exposure_scale,
                    clamp(1.0f - c.w * inv_denominator, 0.0f, 1.0f));
              };
              $case (static_cast<std::uint32_t>(PassKind::normal)) {
                value = normal.read(i) * inv_denominator;
              };
              $case (static_cast<std::uint32_t>(PassKind::denoising_normal)) {
                value = normal.read(i) * inv_denominator;
              };
              $case (static_cast<std::uint32_t>(PassKind::albedo)) {
                value = albedo.read(i) * inv_denominator;
              };
              $case (static_cast<std::uint32_t>(PassKind::denoising_albedo)) {
                value = albedo.read(i) * inv_denominator;
              };
              $case (static_cast<std::uint32_t>(PassKind::glossy_color)) {
                value = read_light_pass(LightPassBuffer::glossy_color) *
                        inv_denominator;
              };
              $case (static_cast<std::uint32_t>(PassKind::transmission_color)) {
                value = read_light_pass(LightPassBuffer::transmission_color) *
                        inv_denominator;
              };
              $case (static_cast<std::uint32_t>(PassKind::emission)) {
                value = read_light_pass(LightPassBuffer::emission) * exposure_scale;
              };
              $case (static_cast<std::uint32_t>(PassKind::environment)) {
                value =
                    read_light_pass(LightPassBuffer::environment) * exposure_scale;
              };
              $case (static_cast<std::uint32_t>(PassKind::diffuse_direct)) {
                value = divided_light_pass(LightPassBuffer::diffuse_direct,
                                           albedo.read(i));
              };
              $case (static_cast<std::uint32_t>(PassKind::diffuse_indirect)) {
                value = divided_light_pass(LightPassBuffer::diffuse_indirect,
                                           albedo.read(i));
              };
              $case (static_cast<std::uint32_t>(PassKind::glossy_direct)) {
                value = divided_light_pass(
                    LightPassBuffer::glossy_direct,
                    read_light_pass(LightPassBuffer::glossy_color));
              };
              $case (static_cast<std::uint32_t>(PassKind::glossy_indirect)) {
                value = divided_light_pass(
                    LightPassBuffer::glossy_indirect,
                    read_light_pass(LightPassBuffer::glossy_color));
              };
              $case (static_cast<std::uint32_t>(PassKind::transmission_direct)) {
                value = divided_light_pass(
                    LightPassBuffer::transmission_direct,
                    read_light_pass(LightPassBuffer::transmission_color));
              };
              $case (static_cast<std::uint32_t>(PassKind::transmission_indirect)) {
                value = divided_light_pass(
                    LightPassBuffer::transmission_indirect,
                    read_light_pass(LightPassBuffer::transmission_color));
              };
              $case (static_cast<std::uint32_t>(PassKind::volume_direct)) {
                value = read_light_pass(LightPassBuffer::volume_direct) *
                        exposure_scale;
              };
              $case (static_cast<std::uint32_t>(PassKind::volume_indirect)) {
                value = read_light_pass(LightPassBuffer::volume_indirect) *
                        exposure_scale;
              };
              $case (static_cast<std::uint32_t>(PassKind::sample_count)) {
                value = make_float4(cast<float>(samples));
              };
              $case (static_cast<std::uint32_t>(PassKind::depth)) {
                Float z;
                if (optional_light_passes()) {
                  // Resolve uses a window-global index, including chunked reads.
                  // Select both indices before fetching to avoid speculative OOB.
                  const auto packed = diagnostic_aovs.size() <= combined.size();
                  const auto slot = select(i * diagnostic_stride, i >> 2u, packed);
                  z = diagnostic_aovs.read(slot)[select(3u, i & 3u, packed)];
                } else {
                  z = diagnostic_aovs.read(i * diagnostic_stride).w;
                }
                value = make_float4(select(z, 1.0e10f, z == 0.0f), 0.0f, 0.0f, 0.0f);
              };
              $case (static_cast<std::uint32_t>(PassKind::geometric_normal)) {
                value = make_float4(diagnostic_aovs.read(i * diagnostic_stride).xyz() * inv_denominator, 1.0f);
              };
              $case (static_cast<std::uint32_t>(PassKind::object_id)) {
                value = diagnostic_aovs.read(i * diagnostic_stride + 1u) * inv_denominator;
              };
              $case (static_cast<std::uint32_t>(PassKind::position)) {
                value = diagnostic_aovs.read(i * diagnostic_stride + 2u) * inv_denominator;
              };
              $default {};
            };
          };

          // Transpose complete RGB blocks into coalesced stores. Keep the
          // barrier outside conditional control flow on all execution models.
          // 4-channel ByteBuffer passes keep direct 16-byte-aligned 128-bit
          // stores (STG.128), avoiding 4-way SMEM bank conflicts.
          const Bool transpose = (channels == 3u) & (remaining >= block_size);
          $if (transpose) {
            stage_out.write(tx * 3u + 0u, value.x);
            stage_out.write(tx * 3u + 1u, value.y);
            stage_out.write(tx * 3u + 2u, value.z);
          };
          luisa::compute::sync_block();
          $if (transpose) {
            if constexpr (UseByteBuffer) {
              resolved_out.write(
                  (block_base * 3u + 0u * block_size + tx) * 4u,
                  stage_out.read(0u * block_size + tx));
              resolved_out.write(
                  (block_base * 3u + 1u * block_size + tx) * 4u,
                  stage_out.read(1u * block_size + tx));
              resolved_out.write(
                  (block_base * 3u + 2u * block_size + tx) * 4u,
                  stage_out.read(2u * block_size + tx));
            } else {
              resolved_out.write(
                  block_base * 3u + 0u * block_size + tx,
                  stage_out.read(0u * block_size + tx));
              resolved_out.write(
                  block_base * 3u + 1u * block_size + tx,
                  stage_out.read(1u * block_size + tx));
              resolved_out.write(
                  block_base * 3u + 2u * block_size + tx,
                  stage_out.read(2u * block_size + tx));
            }
          } $else {
            // Partial tail blocks and 1-channel / arbitrary-channel passes keep
            // the direct scalar stores (128-bit float4 for 4-channel ByteBuffer).
            $if (local < count) {
              if constexpr (UseByteBuffer) {
                $if (channels == 4u) {
                  // Single 16-byte-aligned float4 store (STG.128).
                  resolved_out.write(local * 16u, value);
                } $elif (channels == 3u) {
                  const auto dst_bytes = local * 12u;
                  resolved_out.write(dst_bytes + 0u, value.x);
                  resolved_out.write(dst_bytes + 4u, value.y);
                  resolved_out.write(dst_bytes + 8u, value.z);
                } $elif (channels == 1u) {
                  resolved_out.write(local * 4u, value.x);
                } $else {
                  const auto dst = local * channels;
                  $for (channel, channels) {
                    const auto component = select(
                        select(select(value.w, value.z, channel == 2u),
                               value.y,
                               channel == 1u),
                        value.x,
                        channel == 0u);
                    resolved_out.write((dst + channel) * 4u, component);
                  };
                };
              } else {
                $if (channels == 4u) {
                  const auto dst4 = local * 4u;
                  resolved_out.write(dst4 + 0u, value.x);
                  resolved_out.write(dst4 + 1u, value.y);
                  resolved_out.write(dst4 + 2u, value.z);
                  resolved_out.write(dst4 + 3u, value.w);
                } $elif (channels == 3u) {
                  const auto dst = local * channels;
                  resolved_out.write(dst + 0u, value.x);
                  resolved_out.write(dst + 1u, value.y);
                  resolved_out.write(dst + 2u, value.z);
                } $elif (channels == 1u) {
                  const auto dst = local * channels;
                  resolved_out.write(dst, value.x);
                } $else {
                  const auto dst = local * channels;
                  $for (channel, channels) {
                    const auto component = select(
                        select(select(value.w, value.z, channel == 2u),
                               value.y,
                               channel == 1u),
                        value.x,
                        channel == 0u);
                    resolved_out.write(dst + channel, component);
                  };
                };
              };
            };
          };

          // Advance without an early $break so every lane in the block stays
          // converged at both the transpose barrier and this WAR barrier.
          const Bool has_next = remaining > grid_stride;
          block_base += grid_stride;
          remaining = select(0u, remaining - grid_stride, has_next);
          luisa::compute::sync_block();
        };
      };
  return resolve_kernel;
}

[[nodiscard]] std::shared_ptr<const FilmPassAccessorGpu>
compile_film_pass_accessor(luisa::compute::Device &device,
                           bool enable_cache) {
  const bool has_warp = device.compute_warp_size() > 1u;
  Kernel1D verify_kernel =
      [has_warp](BufferUInt sample_count,
                 BufferUInt mismatch_flag,
                 UInt count,
                 UInt expected_samples) noexcept {
        set_block_size(256u);
        // Grid-stride linear check so a clamped dispatch still visits every
        // pixel with consecutive lanes reading consecutive sample counts.
        UInt i = dispatch_x();
        const auto stride = luisa::compute::dispatch_size_x();
        Bool bad = false;
        $while (i < count) {
          bad |= (sample_count.read(i) != expected_samples);
          // Compare the remaining distance before adding to avoid wraparound.
          $if (count - i <= stride) { $break; };
          i += stride;
        };
        if (has_warp) {
          // Aggregate across the warp so at most one atomic per warp reports
          // a mismatch instead of one atomic per failing thread.
          const auto any_bad = luisa::compute::warp_active_any(bad);
          $if (any_bad & luisa::compute::warp_is_first_active_lane()) {
            mismatch_flag.atomic(0u).fetch_or(1u);
          };
        } else {
          $if (bad) {
            mismatch_flag.atomic(0u).fetch_or(1u);
          };
        };
      };

  std::optional<decltype(make_film_resolve_kernel<false>())>
      typed_resolve_kernel;
  std::optional<decltype(make_film_resolve_kernel<true>())>
      byte_resolve_kernel;
  if (device.backend_name() == "vk") {
    typed_resolve_kernel.emplace(make_film_resolve_kernel<false>());
    if (typed_resolve_kernel->function()->name().empty()) {
      typed_resolve_kernel->function()->set_name("film_resolve_pass");
    }
  } else {
    byte_resolve_kernel.emplace(make_film_resolve_kernel<true>());
    if (byte_resolve_kernel->function()->name().empty()) {
      byte_resolve_kernel->function()->set_name("film_resolve_pass");
    }
  }

  Kernel1D clear_film_kernel =
      [](BufferFloat4 combined,
         BufferFloat4 normal,
         BufferFloat4 albedo,
         BufferFloat4 light_passes,
         BufferUInt sample_count,
         BufferFloat4 volume_guiding_raw,
         BufferUInt volume_guiding_denoised,
         BufferUInt volume_guiding_intermediate,
         BufferFloat4 path_trace,
         BufferFloat4 diagnostic_aovs,
         UInt pixel_count,
         UInt path_trace_count,
         UInt diagnostic_aov_slots) noexcept {
        set_block_size(256u);
        const auto i = dispatch_x();
        const auto stride = luisa::compute::dispatch_size().x;
        const auto zero4 = make_float4(0.0f);
        clear_linear_buffer(
            combined, luisa::compute::min(pixel_count, combined.size()),
            i, stride, zero4);
        with_pixel_pass_storage(normal, combined, [&] {
          clear_linear_buffer(
              normal, luisa::compute::min(pixel_count, normal.size()),
              i, stride, zero4);
        });
        with_pixel_pass_storage(albedo, combined, [&] {
          clear_linear_buffer(
              albedo, luisa::compute::min(pixel_count, albedo.size()),
              i, stride, zero4);
        });
        clear_linear_buffer(
            sample_count, luisa::compute::min(pixel_count, sample_count.size()),
            i, stride, 0u);

        // Flatten multi-slot buffers so each warp store covers contiguous
        // float4/uint elements instead of striding by 12/3/2 pixels across
        // lanes. With the existing pixel_count-sized dispatch every lane
        // still issues 512 B coalesced stores (and avoids the 65,535-group
        // 1D dispatch limit that pixel_count * 12 threads would exceed).
        with_light_storage(light_passes, [&] {
          const auto total = luisa::compute::min(
              pixel_count * light_pass_buffer_count, light_passes.size());
          clear_linear_buffer(light_passes, total, i, stride, zero4);
        });
        with_optional_storage(volume_guiding_raw, [&] {
          clear_linear_buffer(
              volume_guiding_raw,
              luisa::compute::min(pixel_count * volume_guiding::raw_pixel_stride,
                                  volume_guiding_raw.size()),
              i, stride, zero4);
          clear_linear_buffer(
              volume_guiding_denoised,
              luisa::compute::min(pixel_count * volume_guiding::denoised_pixel_stride,
                                  volume_guiding_denoised.size()),
              i, stride, 0u);
          clear_linear_buffer(
              volume_guiding_intermediate,
              luisa::compute::min(pixel_count * volume_guiding::denoised_pixel_stride,
                                  volume_guiding_intermediate.size()),
              i, stride, 0u);
        });
        clear_linear_buffer(
            path_trace, luisa::compute::min(path_trace_count, path_trace.size()),
            i, stride, zero4);
        clear_linear_buffer(
            diagnostic_aovs,
            luisa::compute::min(diagnostic_aov_slots, diagnostic_aovs.size()),
            i, stride, zero4);
      };

  const luisa::compute::ShaderOption option{.enable_cache = enable_cache};
  if (verify_kernel.function()->name().empty()) {
    verify_kernel.function()->set_name("film_verify_sample_count");
  }
  if (clear_film_kernel.function()->name().empty()) {
    clear_film_kernel.function()->set_name("film_clear");
  }
  auto accessor = std::make_shared<FilmPassAccessorGpu>();
  psycles::parallel_for(3u, [&](std::size_t stage) {
    if (stage == 0u) {
      accessor->verify_sample_count = device.compile(
          verify_kernel,
          with_cost_model_option(device, option, "film_verify_sample_count"));
    } else if (stage == 1u) {
      if (byte_resolve_kernel.has_value()) {
        accessor->resolve_pass.byte_shader = device.compile(
            *byte_resolve_kernel,
            with_cost_model_option(device, option, "film_resolve_pass"));
      } else {
        accessor->resolve_pass.typed_shader = device.compile(
            *typed_resolve_kernel,
            with_cost_model_option(device, option, "film_resolve_pass"));
      }
    } else {
      accessor->clear_film = device.compile(
          clear_film_kernel,
          with_cost_model_option(device, option, "film_clear"));
    }
  });
  return accessor;
}

std::mutex &film_pass_accessor_mutex() noexcept {
  static std::mutex mutex;
  return mutex;
}

} // namespace

std::shared_ptr<const FilmPassAccessorGpu>
get_or_compile_film_pass_accessor(
    luisa::compute::Device &device,
    std::shared_ptr<const FilmPassAccessorGpu> &slot,
    bool enable_shader_cache) {
  std::scoped_lock lock{film_pass_accessor_mutex()};
  if (!slot) {
    slot = compile_film_pass_accessor(device, enable_shader_cache);
  }
  return slot;
}

void attach_scene_film_pass_accessor(
    luisa::compute::Device &device,
    std::shared_ptr<const FilmPassAccessorGpu> &device_cache,
    std::shared_ptr<const FilmPassAccessorGpu> &scene_slot,
    bool enable_shader_cache) {
  std::scoped_lock lock{film_pass_accessor_mutex()};
  if (!device_cache) {
    device_cache = compile_film_pass_accessor(device, enable_shader_cache);
  }
  if (!scene_slot) {
    scene_slot = device_cache;
  }
}

PathDiagnosticBufferLayout path_diagnostic_buffer_layout(
    const LuisaPathTracerOptions &options) noexcept {
  PathDiagnosticBufferLayout layout;
  layout.path_trace_slot_count =
      options.path_trace ? path_trace_schema::slot_count : 0u;
  layout.surface_closure_count_histogram_base = layout.path_trace_slot_count;
  layout.surface_closure_count_histogram_slot_count =
      options.surface_closure_count_histogram
          ? luisa_surface_closure_count_histogram_bin_count
          : 0u;
  if (layout.surface_closure_count_histogram_base >
      std::numeric_limits<std::size_t>::max() -
          layout.surface_closure_count_histogram_slot_count) {
    std::abort();
  }
  layout.allocation_slot_count = std::max<std::size_t>(
      layout.surface_closure_count_histogram_base +
          layout.surface_closure_count_histogram_slot_count,
      1u);
  if (layout.allocation_slot_count >
      std::numeric_limits<std::uint32_t>::max()) {
    std::abort();
  }
  return layout;
}

std::size_t LuisaRenderSession::pixel_count() const noexcept {
  return static_cast<std::size_t>(_window.width) *
         static_cast<std::size_t>(_window.height);
}

void LuisaRenderSession::deliver_path_trace() {
  if (_path_trace_delivered || !_options.path_trace ||
      !_options.path_trace->sink) {
    return;
  }
  luisa::vector<luisa::float4> slots(path_trace_schema::slot_count);
  _stream << _path_trace.view(0u, path_trace_schema::slot_count)
                 .copy_to(luisa::span{slots})
          << synchronize();
  LuisaPathTrace trace{.pixel_x = _options.path_trace->pixel_x,
                       .pixel_y = _options.path_trace->pixel_y,
                       .sample = _options.path_trace->sample};
  for (auto index = std::size_t{0u}; index < slots.size(); ++index) {
    trace.slots[index] = {slots[index].x, slots[index].y, slots[index].z,
                          slots[index].w};
  }
  _options.path_trace->sink->write(trace);
  _path_trace_delivered = true;
}

void LuisaRenderSession::deliver_surface_closure_count_histogram() {
  if (!_options.surface_closure_count_histogram ||
      !_options.surface_closure_count_histogram->sink) {
    return;
  }
  luisa::vector<luisa::float4> bins(
      luisa_surface_closure_count_histogram_bin_count);
  const auto layout = path_diagnostic_buffer_layout(_options);
  _stream << _path_trace
                 .view(layout.surface_closure_count_histogram_base, bins.size())
                 .copy_to(luisa::span{bins})
          << synchronize();

  constexpr auto largest_consecutive_float_integer = 16777216.0f;
  LuisaSurfaceClosureCountHistogram histogram;
  histogram.exact = true;
  for (auto bin = std::size_t{0u}; bin < bins.size(); ++bin) {
    const std::array lanes{bins[bin].x, bins[bin].y, bins[bin].z, bins[bin].w};
    for (const auto value : lanes) {
      const auto lane_exact = std::isfinite(value) && value >= 0.0f &&
                              value < largest_consecutive_float_integer &&
                              std::trunc(value) == value;
      histogram.exact &= lane_exact;
      // Only exact lanes are converted. Besides making an invalid
      // result unusable by construction, this avoids an out-of-range
      // float-to-uint conversion if a corrupted device counter is a
      // large but finite value.
      if (lane_exact) {
        histogram.counts[bin] += static_cast<std::uint64_t>(value);
      }
    }
  }
  _options.surface_closure_count_histogram->sink->write(histogram);
}

void LuisaRenderSession::deliver_texture_lod_telemetry() {
  if (!_options.texture_lod_telemetry ||
      !_options.texture_lod_telemetry->callback ||
      !_lod_telemetry_pixels || !_lod_telemetry_stats) {
    return;
  }
  const std::uint32_t w = std::max(_settings.full_extent.width, 1u);
  const std::uint32_t h = std::max(_settings.full_extent.height, 1u);
  const std::size_t px_count = static_cast<std::size_t>(w) * h;
  luisa::vector<luisa::float4> px_data(px_count * 4u);
  luisa::vector<luisa::uint> stat_data(64u * 66u);
  _stream << _lod_telemetry_pixels.view(0u, px_data.size()).copy_to(luisa::span{px_data})
          << _lod_telemetry_stats.view(0u, stat_data.size()).copy_to(luisa::span{stat_data})
          << synchronize();

  LuisaTextureLodTelemetry out{};
  out.width = w;
  out.height = h;
  for (std::size_t shard = 0u; shard < 64u; ++shard) {
    const std::size_t sb = shard * 66u;
    for (std::size_t b = 0u; b < 16u; ++b) {
      out.primary_requested_mip_hist[b] += stat_data[sb + b];
      out.primary_sampled_mip_hist[b] += stat_data[sb + 16u + b];
      out.secondary_requested_mip_hist[b] += stat_data[sb + 32u + b];
      out.secondary_sampled_mip_hist[b] += stat_data[sb + 48u + b];
    }
    const auto bitcast_f = [](luisa::uint bits) noexcept -> double {
      float f = 0.0f;
      std::memcpy(&f, &bits, sizeof(float));
      return (std::isfinite(f) && f >= 0.0f) ? static_cast<double>(f) : 0.0;
    };
    out.primary_max_abs_diff =
        std::max(out.primary_max_abs_diff, bitcast_f(stat_data[sb + 64u]));
    out.secondary_max_abs_diff =
        std::max(out.secondary_max_abs_diff, bitcast_f(stat_data[sb + 65u]));
  }

  const bool capture_pixels = _options.texture_lod_telemetry->capture_per_pixel;
  if (capture_pixels) {
    out.primary_lod_rgba.resize(px_count * 4u, 0.0f);
    out.secondary_lod_rgba.resize(px_count * 4u, 0.0f);
    out.primary_extra_rgba.resize(px_count * 4u, 0.0f);
    out.secondary_extra_rgba.resize(px_count * 4u, 0.0f);
  }
  double pri_cont_sum = 0.0, pri_req_sum = 0.0, pri_samp_sum = 0.0;
  double pri_aniso_sum = 0.0, pri_tap_sum = 0.0;
  double sec_cont_sum = 0.0, sec_req_sum = 0.0, sec_samp_sum = 0.0;
  double sec_aniso_sum = 0.0, sec_tap_sum = 0.0;
  for (std::size_t p = 0u; p < px_count; ++p) {
    const auto &p0 = px_data[p * 4u + 0u];
    const auto &p1 = px_data[p * 4u + 1u];
    const auto &s0 = px_data[p * 4u + 2u];
    const auto &s1 = px_data[p * 4u + 3u];
    const double ph = std::max(0.0, static_cast<double>(p0.w));
    const double sh = std::max(0.0, static_cast<double>(s0.w));
    if (ph > 0.0) {
      out.primary_hit_count += static_cast<std::uint64_t>(std::llround(ph));
      pri_cont_sum += static_cast<double>(p0.x);
      pri_req_sum += static_cast<double>(p0.y);
      pri_samp_sum += static_cast<double>(p0.z);
      pri_aniso_sum += static_cast<double>(p1.x);
      pri_tap_sum += static_cast<double>(p1.y);
      out.primary_mismatch_count +=
          static_cast<std::uint64_t>(std::llround(std::max(0.0f, p1.w)));
      if (capture_pixels) {
        const float inv = static_cast<float>(1.0 / ph);
        out.primary_lod_rgba[p * 4u + 0u] = p0.x * inv;
        out.primary_lod_rgba[p * 4u + 1u] = p0.y * inv;
        out.primary_lod_rgba[p * 4u + 2u] = p0.z * inv;
        out.primary_lod_rgba[p * 4u + 3u] = p0.w;
        out.primary_extra_rgba[p * 4u + 0u] = p1.x * inv;
        out.primary_extra_rgba[p * 4u + 1u] = p1.y * inv;
        out.primary_extra_rgba[p * 4u + 2u] = p1.z * inv;
        out.primary_extra_rgba[p * 4u + 3u] = p1.w;
      }
    }
    if (sh > 0.0) {
      out.secondary_hit_count += static_cast<std::uint64_t>(std::llround(sh));
      sec_cont_sum += static_cast<double>(s0.x);
      sec_req_sum += static_cast<double>(s0.y);
      sec_samp_sum += static_cast<double>(s0.z);
      sec_aniso_sum += static_cast<double>(s1.x);
      sec_tap_sum += static_cast<double>(s1.y);
      out.secondary_mismatch_count +=
          static_cast<std::uint64_t>(std::llround(std::max(0.0f, s1.w)));
      if (capture_pixels) {
        const float inv = static_cast<float>(1.0 / sh);
        out.secondary_lod_rgba[p * 4u + 0u] = s0.x * inv;
        out.secondary_lod_rgba[p * 4u + 1u] = s0.y * inv;
        out.secondary_lod_rgba[p * 4u + 2u] = s0.z * inv;
        out.secondary_lod_rgba[p * 4u + 3u] = s0.w;
        out.secondary_extra_rgba[p * 4u + 0u] = s1.x * inv;
        out.secondary_extra_rgba[p * 4u + 1u] = s1.y * inv;
        out.secondary_extra_rgba[p * 4u + 2u] = s1.z * inv;
        out.secondary_extra_rgba[p * 4u + 3u] = s1.w;
      }
    }
  }
  if (out.primary_hit_count > 0u) {
    const double inv = 1.0 / static_cast<double>(out.primary_hit_count);
    out.primary_mean_continuous_lod = pri_cont_sum * inv;
    out.primary_mean_requested_mip = pri_req_sum * inv;
    out.primary_mean_sampled_mip = pri_samp_sum * inv;
    out.primary_mean_aniso_ratio = pri_aniso_sum * inv;
    out.primary_mean_tap_count = pri_tap_sum * inv;
  }
  if (out.secondary_hit_count > 0u) {
    const double inv = 1.0 / static_cast<double>(out.secondary_hit_count);
    out.secondary_mean_continuous_lod = sec_cont_sum * inv;
    out.secondary_mean_requested_mip = sec_req_sum * inv;
    out.secondary_mean_sampled_mip = sec_samp_sum * inv;
    out.secondary_mean_aniso_ratio = sec_aniso_sum * inv;
    out.secondary_mean_tap_count = sec_tap_sum * inv;
  }
  _options.texture_lod_telemetry->callback(out);
}

// Keep the staging buffer and any transient backend download bounded, even
// if the OS reduces the memory budget during a long render. The host sink
// still receives a single contiguous, full precision tile for each pass.
static constexpr std::size_t film_chunk_floats = (8u << 20u) / sizeof(float);

void LuisaRenderSession::prepare_film_pass_accessor() {
  static_cast<void>(get_or_compile_film_pass_accessor(
      _scene->device, _scene->film_pass_accessor,
      !_options.tuning.disable_shader_cache));
  std::uint32_t max_channels = 4u;
  for (const auto &pass : _settings.passes) {
    if (supported_pass(pass.kind)) {
      max_channels = std::max(max_channels, pass_channels(pass));
    }
  }
  const auto staging_floats = std::max<std::size_t>(
      std::min<std::size_t>(pixel_count() * max_channels, film_chunk_floats), max_channels);
  if (!_sample_mismatch_flag) {
    _sample_mismatch_flag = _scene->device.create_buffer<luisa::uint>(1u);
  }
  if (!_resolved_pass_staging ||
      _resolved_pass_staging.size() < staging_floats) {
    _resolved_pass_staging =
        _scene->device.create_buffer<float>(staging_floats);
  }
  _resolved_pass_host.reserve(staging_floats);
}

bool LuisaRenderSession::write_passes(contract::OutputSink &output) {
  [[maybe_unused]] auto _hp_write = detail::host_profile_zone("psycles.session.write_passes");
  const auto count = pixel_count();
  if (count > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
    return false;
  }
  // Recheck dependencies at resolve time, including after a session reset.
  // A diffuse light pass reads the albedo denominator.
  const auto required_slots = normal_albedo_slots(count, true, _settings.passes);
  if (_normal.size() < required_slots || _albedo.size() < required_slots) {
    return false;
  }
  const auto &accessor = _scene->film_pass_accessor;
  LUISA_ASSERT(accessor != nullptr,
               "Film pass accessor must be initialized before write_passes.");

  if (count > 0u) {
    const luisa::uint zero = 0u;
    luisa::uint mismatch = 0u;
    luisa::compute::CommandList verify_command_list;
    verify_command_list
        << _sample_mismatch_flag.copy_from(luisa::span{&zero, 1u})
        << accessor->verify_sample_count(
               _sample_count,
               _sample_mismatch_flag,
               static_cast<std::uint32_t>(count),
               _rendered_samples)
               .dispatch(std::min<std::size_t>(count, max_1d_dispatch_threads))
        << _sample_mismatch_flag.copy_to(luisa::span{&mismatch, 1u});
    _stream << verify_command_list.commit() << synchronize();
    if (mismatch != 0u) {
      LUISA_WARNING("Film sample count verification failed (expected {}).", _rendered_samples);
      return false;
    }
    // Report the result of the existing per-pixel check without copying
    // the sample-count image or adding a second synchronization point.
    if (const auto *audit = std::getenv("PSYCLES_SAMPLE_AUDIT");
        audit && std::string_view{audit} == "1") {
      LUISA_INFO("Film audit: expected={} pixels={} mismatched=0 missing=0 extra=0",
                 _rendered_samples, count);
    }
  }

  output.begin(_settings);
  const auto exposure = _settings.integrator.film_exposure;
  // Consistent response resolves to scratch. The persistent film holds
  // B for subsequent calls, so a checkpoint never alters the estimator.
  const auto &combined = _settings.sample_limit &&
                         _settings.sample_limit->mode == FilmMode::consistent
                             ? _sample_combined : _combined;
  const bool want_dstorage_download =
      (_options.tuning.film_download_dstorage == DStoragePathMode::Auto ||
       _scene->tuning.film_download_dstorage == DStoragePathMode::Auto) &&
      _scene->dstorage_runtime && _scene->dstorage_runtime->can_download();
  if (!want_dstorage_download) {
    // OPT-19: on the non-DStorage path, batch each chunk's resolve and
    // copy_to into one CommandList and ping-pong the two half-slices of
    // `_resolved_pass_staging` with a pair of events so at most two chunks
    // are in flight without blocking the device between chunks. Across
    // passes, a second host pass buffer lets `output.write` of pass p
    // overlap the resolve/download of pass p+1.
    std::vector<const PassRequest *> supported_passes;
    supported_passes.reserve(_settings.passes.size());
    for (const auto &pass : _settings.passes) {
      if (supported_pass(pass.kind)) {
        supported_passes.emplace_back(&pass);
      }
    }
    if (supported_passes.empty()) {
      output.end(_cancelled.load());
      return true;
    }
    if (count == 0u) {
      _resolved_pass_host.clear();
      for (const auto *pass : supported_passes) {
        output.write(PassTile{.pass = *pass,
                              .window = _window,
                              .full_extent = _settings.full_extent,
                              .pixels = std::span<const float>{_resolved_pass_host}});
      }
      output.end(_cancelled.load());
      return true;
    }

    struct PassChunkPlan {
      const PassRequest *pass{};
      const Buffer<luisa::float4> *source_film{};
      PassKind resolved_kind{PassKind::combined};
      std::uint32_t channels{};
      std::size_t element_count{};
      std::size_t chunk_pixels{};
      bool split_staging{false};
      std::size_t host_slot{0u};
    };
    const auto staging_floats = _resolved_pass_staging.size();
    // Two disjoint 256-byte-aligned half-buffers for chunk ping-pong.
    const auto half_floats =
        (staging_floats / 2u) & ~std::size_t{63u};
    std::vector<PassChunkPlan> plans;
    plans.reserve(supported_passes.size());
    std::size_t max_element_count = 0u;
    bool any_multi_chunk = false;
    for (const auto *pass : supported_passes) {
      const auto channels = pass_channels(*pass);
      const bool volume_caustic = pass->kind == PassKind::sppm_volume_caustic;
      const bool caustic =
          pass->kind == PassKind::sppm_caustic || volume_caustic;
      const auto *caustic_film =
          caustic && _sppm ? _sppm->radiance(volume_caustic) : nullptr;
      if (caustic && !caustic_film) {
        output.end(true);
        return false;
      }
      const auto channel_count = static_cast<std::size_t>(channels);
      const auto element_count = count * channel_count;
      const auto whole_chunk_pixels = staging_floats / channel_count;
      if (whole_chunk_pixels == 0u) {
        output.end(true);
        return false;
      }
      const bool multi_chunk = whole_chunk_pixels < count;
      const bool split_staging =
          multi_chunk && half_floats >= channel_count;
      const auto chunk_pixels =
          split_staging ? (half_floats / channel_count)
                        : whole_chunk_pixels;
      any_multi_chunk = any_multi_chunk || multi_chunk;
      max_element_count = std::max(max_element_count, element_count);
      plans.emplace_back(PassChunkPlan{
          .pass = pass,
          .source_film = caustic ? caustic_film : &combined,
          .resolved_kind = caustic ? PassKind::combined : pass->kind,
          .channels = channels,
          .element_count = element_count,
          .chunk_pixels = chunk_pixels,
          .split_staging = split_staging});
    }

    // Keep cross-pass host buffering bounded: use the second host pass
    // buffer only when doubling host storage is cheap (<= 128 MiB each).
    // `OutputSink::write` consumes a complete pass tile, so host-side
    // overlap is across passes; the two staging half-slices below provide
    // chunk-level ping-pong on the device side.
    constexpr std::size_t kPassHostPingPongMaxFloats = 32u << 20u;
    const bool use_host_ping_pong =
        plans.size() > 1u &&
        max_element_count <= kPassHostPingPongMaxFloats;
    if (use_host_ping_pong) {
      for (std::size_t i = 0u; i < plans.size(); ++i) {
        plans[i].host_slot = i & 1u;
      }
    }
    auto host_buffer_for_slot = [&](std::size_t slot) noexcept
        -> std::vector<float> & {
      return slot == 0u ? _resolved_pass_host
                        : _resolved_pass_host_secondary;
    };

    const bool needs_events = use_host_ping_pong || any_multi_chunk;
    std::array<luisa::compute::Event, 2> chunk_events;
    if (needs_events) {
      chunk_events[0] = _scene->device.create_event();
      chunk_events[1] = _scene->device.create_event();
    }

    auto submit_chunk = [&](const PassChunkPlan &plan,
                            std::size_t first,
                            std::size_t n,
                            std::size_t chunk_serial,
                            std::vector<float> &host_buffer,
                            luisa::compute::Event *signal_event) {
      const auto channel_count = static_cast<std::size_t>(plan.channels);
      const auto floats = n * channel_count;
      const auto staging_slot =
          plan.split_staging ? (chunk_serial & 1u) : 0u;
      const auto staging_view =
          plan.split_staging
              ? _resolved_pass_staging.view(
                    staging_slot * half_floats, floats)
              : _resolved_pass_staging.view(0u, floats);
      luisa::compute::CommandList command_list;
      command_list
          << accessor->resolve_pass(
                 plan.source_film->view(0u, count),
                 _normal,
                 _albedo,
                 _light_passes,
                 _diagnostic_aovs,
                 _sample_count,
                 staging_view,
                 static_cast<std::uint32_t>(first),
                 static_cast<std::uint32_t>(n),
                 static_cast<std::uint32_t>(plan.resolved_kind),
                 plan.channels,
                 exposure)
                 .dispatch(accessor->resolve_dispatch_size(n))
          << staging_view.copy_to(luisa::span{
                 host_buffer.data() + first * channel_count,
                 floats});
      if (signal_event != nullptr) {
        auto signal = signal_event->signal();
        _stream << command_list.commit() << std::move(signal);
      } else {
        _stream << command_list.commit() << synchronize();
      }
    };

    if (!needs_events) {
      // Every pass fits in one chunk: one CommandList submission per pass
      // with a single synchronization before handing the tile to the sink.
      for (auto &plan : plans) {
        auto &host = host_buffer_for_slot(0u);
        host.resize(plan.element_count);
        submit_chunk(plan, 0u, count, 0u, host, nullptr);
        output.write(PassTile{.pass = *plan.pass,
                              .window = _window,
                              .full_extent = _settings.full_extent,
                              .pixels = std::span<const float>{host}});
      }
      output.end(_cancelled.load());
      return true;
    }

    std::size_t chunk_serial = 0u;
    struct PendingChunk {
      std::size_t plan_index{};
      bool is_last_of_pass{false};
      bool valid{false};
    };
    PendingChunk previous;
    if (use_host_ping_pong) {
      // Cross-pass pipeline: submit chunk k, then wait only for chunk k-1.
      // When chunk k-1 finishes a pass, the CPU emits that pass while the
      // device is already resolving/downloading the next pass.
      for (std::size_t plan_index = 0u;
           plan_index < plans.size();
           ++plan_index) {
        auto &plan = plans[plan_index];
        auto &host = host_buffer_for_slot(plan.host_slot);
        host.resize(plan.element_count);
        for (std::size_t first = 0u;
             first < count;
             first += plan.chunk_pixels) {
          const auto n = std::min(plan.chunk_pixels, count - first);
          const auto is_last = first + n >= count;
          auto &event = chunk_events[chunk_serial & 1u];
          submit_chunk(plan, first, n, chunk_serial, host, &event);
          if (previous.valid) {
            chunk_events[(chunk_serial - 1u) & 1u].synchronize();
            if (previous.is_last_of_pass) {
              auto &previous_plan = plans[previous.plan_index];
              auto &previous_host =
                  host_buffer_for_slot(previous_plan.host_slot);
              output.write(PassTile{
                  .pass = *previous_plan.pass,
                  .window = _window,
                  .full_extent = _settings.full_extent,
                  .pixels = std::span<const float>{previous_host}});
            }
          }
          previous = PendingChunk{plan_index, is_last, true};
          ++chunk_serial;
        }
      }
      chunk_events[(chunk_serial - 1u) & 1u].synchronize();
      if (previous.valid && previous.is_last_of_pass) {
        auto &previous_plan = plans[previous.plan_index];
        auto &previous_host =
            host_buffer_for_slot(previous_plan.host_slot);
        output.write(PassTile{
            .pass = *previous_plan.pass,
            .window = _window,
            .full_extent = _settings.full_extent,
            .pixels = std::span<const float>{previous_host}});
      }
    } else {
      // Single host pass buffer (one pass, or a pass too large to double).
      // Chunks of each pass ping-pong the two staging half-buffers with at
      // most two in flight before the completed pass is emitted.
      for (std::size_t plan_index = 0u;
           plan_index < plans.size();
           ++plan_index) {
        auto &plan = plans[plan_index];
        auto &host = host_buffer_for_slot(0u);
        host.resize(plan.element_count);
        bool has_previous_chunk = false;
        for (std::size_t first = 0u;
             first < count;
             first += plan.chunk_pixels) {
          const auto n = std::min(plan.chunk_pixels, count - first);
          auto &event = chunk_events[chunk_serial & 1u];
          submit_chunk(plan, first, n, chunk_serial, host, &event);
          if (has_previous_chunk) {
            chunk_events[(chunk_serial - 1u) & 1u].synchronize();
          }
          has_previous_chunk = true;
          ++chunk_serial;
        }
        chunk_events[(chunk_serial - 1u) & 1u].synchronize();
        output.write(PassTile{.pass = *plan.pass,
                              .window = _window,
                              .full_extent = _settings.full_extent,
                              .pixels = std::span<const float>{host}});
      }
    }
    output.end(_cancelled.load());
    return true;
  }
  for (const auto &pass : _settings.passes) {
    if (!supported_pass(pass.kind)) {
      continue;
    }
    const auto channels = pass_channels(pass);
    const bool volume_caustic = pass.kind == PassKind::sppm_volume_caustic;
    const bool caustic = pass.kind == PassKind::sppm_caustic || volume_caustic;
    const auto *caustic_film = caustic && _sppm ? _sppm->radiance(volume_caustic) : nullptr;
    if (caustic && !caustic_film) {
      output.end(true);
      return false;
    }
    const auto element_count = count * static_cast<std::size_t>(channels);
    _resolved_pass_host.resize(element_count);
    const auto chunk_pixels = _resolved_pass_staging.size() / channels;
    if (chunk_pixels == 0u) {
      output.end(true);
      return false;
    }
    const auto &source_film = caustic ? *caustic_film : combined;
    const auto resolved_kind = caustic ? PassKind::combined : pass.kind;
    bool downloaded_via_dstorage = false;
    if (want_dstorage_download && count > 0u) {
      // Plan 3 D1 (opt-in): use double-buffered DStorage download ring across
      // two disjoint 256-byte-aligned halves of `_resolved_pass_staging` when
      // multiple chunks are needed, or a single DStorage download otherwise.
      // Any recoverable error transparently falls back to `copy_to` below.
      const std::size_t half_floats =
          (_resolved_pass_staging.size() / 2u) & ~std::size_t{63u};
      const std::size_t ring_chunk_pixels =
          (count > chunk_pixels && half_floats >= channels)
              ? (half_floats / channels)
              : 0u;
      if (ring_chunk_pixels > 0u) {
        DStorageDownloadRing ring{*_scene->dstorage_runtime,
                                  ring_chunk_pixels * channels * sizeof(float)};
        if (ring.ready()) {
          bool ok = true;
          for (std::size_t first = 0u; first < count && ok;
               first += ring_chunk_pixels) {
            const auto n = std::min<std::size_t>(ring_chunk_pixels, count - first);
            const auto floats = n * channels;
            const std::size_t slot = ring.next_slot_index();
            if (!ring.prepare_next_slot()) {
              ok = false;
              break;
            }
            const auto slot_view =
                _resolved_pass_staging.view(slot * half_floats, floats);
            _stream << accessor->resolve_pass(
                           source_film.view(0u, count),
                           _normal,
                           _albedo,
                           _light_passes,
                           _diagnostic_aovs,
                           _sample_count,
                           slot_view,
                           static_cast<std::uint32_t>(first),
                           static_cast<std::uint32_t>(n),
                           static_cast<std::uint32_t>(resolved_kind),
                           channels,
                           exposure)
                           .dispatch(accessor->resolve_dispatch_size(n));
            if (!ring.enqueue_chunk(
                    _stream, slot_view, floats,
                    _resolved_pass_host.data() + first * channels)) {
              ok = false;
              break;
            }
          }
          if (!ring.finish()) {
            ok = false;
          }
          downloaded_via_dstorage = ok;
        }
      } else if (count <= chunk_pixels) {
        const auto floats = count * channels;
        const auto view = _resolved_pass_staging.view(0u, floats);
        _stream << accessor->resolve_pass(
                       source_film.view(0u, count),
                       _normal,
                       _albedo,
                       _light_passes,
                       _diagnostic_aovs,
                       _sample_count,
                       view,
                       0u,
                       static_cast<std::uint32_t>(count),
                       static_cast<std::uint32_t>(resolved_kind),
                       channels,
                       exposure)
                       .dispatch(accessor->resolve_dispatch_size(count));
        downloaded_via_dstorage =
            _scene->dstorage_runtime->download_buffer_floats(
                _stream, view, floats,
                luisa::span{_resolved_pass_host.data(), floats});
      }
    }
    if (!downloaded_via_dstorage) {
      for (std::size_t first = 0; first < count; first += chunk_pixels) {
        const auto n = std::min<std::size_t>(chunk_pixels, count - first);
        const auto floats = n * channels;
        _stream << accessor->resolve_pass(
                       source_film.view(0u, count),
                       _normal,
                       _albedo,
                       _light_passes,
                       _diagnostic_aovs,
                       _sample_count,
                       _resolved_pass_staging,
                       static_cast<std::uint32_t>(first),
                       static_cast<std::uint32_t>(n),
                       static_cast<std::uint32_t>(resolved_kind),
                       channels,
                       exposure)
                       .dispatch(accessor->resolve_dispatch_size(n))
                << _resolved_pass_staging.view(0u, floats)
                       .copy_to(luisa::span{_resolved_pass_host.data() + first * channels, floats})
                << synchronize();
      }
    }
    output.write(
        PassTile{.pass = pass,
                 .window = _window,
                 .full_extent = _settings.full_extent,
                 .pixels = std::span<const float>{_resolved_pass_host}});
  }
  output.end(_cancelled.load());
  return true;
}

LuisaRenderSession::LuisaRenderSession(std::shared_ptr<LuisaSceneData> scene,
                                       LuisaPathTracerOptions options,
                                       const RenderSettings &settings)
    : _scene{std::move(scene)}, _options{options}, _camera{_scene->camera},
      _stream{_scene->device.create_stream()},
      _synced_scene_revision{_scene ? _scene->revision : 0u} {
  initialize(settings);
}

void LuisaRenderSession::reset(const RenderSettings &settings) {
  _cancelled.store(false);
  initialize(settings);
}

bool LuisaRenderSession::render_samples(const SampleRange &samples,
                                        contract::OutputSink &output) {
  maybe_register_host_profile_dump();
  [[maybe_unused]] auto _hp_render = detail::host_profile_zone("psycles.session.render_samples");
  _last_render_timings.reset();
  const auto call_begin = std::chrono::steady_clock::now();
  if (_cancelled.load() || samples.count == 0u) {
    return false;
  }
  const auto sample_begin = static_cast<std::uint64_t>(samples.first) +
                            static_cast<std::uint64_t>(samples.offset);
  const auto sample_end =
      sample_begin + static_cast<std::uint64_t>(samples.count);
  if (samples.total == 0u ||
      sample_end > static_cast<std::uint64_t>(samples.total) ||
      (_total_aa_samples != 0u && _total_aa_samples != samples.total)) {
    return false;
  }
  _total_aa_samples = samples.total;
  if (_scene && _scene->volume_shadow_guard_hits) {
    const std::array<luisa::uint, 18u> zero{};
    _scene->last_volume_shadow_guard_hits = 0ull;
    _stream << _scene->volume_shadow_guard_hits->copy_from(
                   luisa::span{zero.data(), _scene->volume_shadow_guard_hits->size()})
            << synchronize();
  }
  const bool tl_active =
      _scene && _scene->device &&
      (execution_policy(_scene->device).properties.timeline_active);
  const auto integration_begin = std::chrono::steady_clock::now();
  if (tl_active) {
    static_cast<void>(
        _scene->device.impl()->query("timeline_mark:integration_begin"));
  }
  if (_scene && _scene->revision != _synced_scene_revision) {
    _camera = _scene->camera;
    prepare_camera_sample_table(_settings);
    _synced_scene_revision = _scene->revision;
    const auto sig = update_kernel_parameters(_settings);
    if (_built_structural_generation != _scene->structural_generation ||
        !(sig == _kernel_signature)) {
      refresh_environment_and_volume_runtime();
      initialize_executor(sig, std::max<std::size_t>(pixel_count(), 1u),
                          /*clear_film_on_build=*/false);
      _kernel_signature = sig;
    }
  }
  if (_sampler &&
      _sampler->prepare_for_total_samples(_scene->device, _stream,
                                          samples.total)) {
    initialize_executor(_kernel_signature,
                        std::max<std::size_t>(pixel_count(), 1u),
                        /*clear_film_on_build=*/false);
  }
  if (tl_active) {
    static_cast<void>(
        _scene->device.impl()->query("timeline_mark:sobol_ready"));
  }
  LUISA_ASSERT(_integrator != nullptr, "RenderSession requires an IntegratorInstance.");
  if (_kernel_signature.nee_ris_enabled && !_nee_ris_initialized_for_film) {
    _kernel_parameters.nee_ris_max_candidates =
        _configured_nee_ris_max_candidates;
    const auto max_m = std::max(_kernel_parameters.nee_ris_max_candidates, 1u);
    const auto slots = nee_ris_slot_count(
        _settings.full_extent.width, _settings.full_extent.height);
    const auto probe = _kernel_signature.nee_ris_adaptive ? nee_ris_probe_samples(samples.total) : 0u;
    if (!probe) {
      const luisa::uint fixed_m =
          !_kernel_signature.nee_ris_adaptive ? max_m : 1u;
      std::vector<luisa::uint> init_m(slots, fixed_m);
      if (_nee_ris_tile_m.size() >= slots) {
        _stream << _nee_ris_tile_m.view(0u, slots).copy_from(init_m.data())
                << synchronize();
      }
      _nee_ris_probe_spp = 0u;
      _nee_ris_table_frozen = true;
      _kernel_parameters.nee_ris_probe_active = 0u;
    } else {
      _nee_ris_probe_spp = probe;
      const auto nee_ris_bands = nee_ris_band_allowance(
          _settings.integrator.nee_ris_candidates,
          _settings.integrator.nee_ris_adaptive,
          _settings.integrator.sample_clamp_direct,
          _settings.integrator.sample_clamp_indirect);
      std::vector<luisa::uint> init_m(slots, 1u);
      for (std::size_t slot = 0u; slot < slots; ++slot) {
        const bool is_indirect = (slot & 1u) != 0u;
        if ((!is_indirect && nee_ris_bands.allow_primary) ||
            (is_indirect && nee_ris_bands.allow_indirect)) {
          init_m[slot] = max_m;
        }
      }
      std::vector<luisa::uint> zero_stats(slots * kNeeRisStatStride, 0u);
      if (_nee_ris_tile_m.size() >= slots) {
        _stream << _nee_ris_tile_m.view(0u, slots).copy_from(init_m.data());
      }
      if (_nee_ris_tile_stats.size() >= zero_stats.size()) {
        _stream << _nee_ris_tile_stats.view(0u, zero_stats.size())
                       .copy_from(zero_stats.data());
      }
      _stream << synchronize();
      _nee_ris_table_frozen = false;
      _kernel_parameters.nee_ris_probe_active = 1u;
    }
    _nee_ris_initialized_for_film = true;
  }
  auto batches = _integrator->plan_sample_batches(
      static_cast<std::uint32_t>(sample_begin), samples.count,
      _rendered_samples, samples.total, _volume_guiding_filter != nullptr);
  if (batches.empty()) {
    return false;
  }
  if (_kernel_signature.nee_ris_enabled && _kernel_signature.nee_ris_adaptive &&
      !_nee_ris_table_frozen && _nee_ris_probe_spp > _rendered_samples) {
    std::vector<SampleDispatchMilestone> split_batches;
    split_batches.reserve(batches.size() + 1u);
    std::uint32_t cursor = _rendered_samples;
    for (const auto &b : batches) {
      const std::uint32_t after = cursor + b.count;
      if (cursor < _nee_ris_probe_spp && after > _nee_ris_probe_spp) {
        const std::uint32_t head = _nee_ris_probe_spp - cursor;
        split_batches.push_back(SampleDispatchMilestone{
            .first = b.first,
            .count = head,
            .filter_volume_guiding = false});
        split_batches.push_back(SampleDispatchMilestone{
            .first = b.first + head,
            .count = b.count - head,
            .filter_volume_guiding = b.filter_volume_guiding});
      } else {
        split_batches.push_back(b);
      }
      cursor = after;
    }
    batches = std::move(split_batches);
  }
  // Use the whole render's sampling density, independent of the batch and
  // tile schedule. Never accumulate the scale across progressive calls.
  _kernel_parameters.camera_differential_scale =
      _settings.sample_scaled_differentials
          ? 1.0f / std::sqrt(static_cast<float>(samples.total))
          : 1.0f;
  std::uint32_t actual_path_dispatches = 0u;
  std::uint32_t actual_vspg_dispatches = 0u;
  std::vector<std::uint32_t> batch_counts_log;
  const auto total_pixels = pixel_count();
  const auto light_count = _light_passes.size();
  if (_scene && _scene->virtual_texture_cache &&
      _scene->virtual_texture_cache->has_fatal_error()) {
    LUISA_WARNING("VirtualTextureCache fatal error: {}",
                _scene->virtual_texture_cache->fatal_error_message());
    return false;
  }
  auto *partition = _scene ? _scene->ooc_instance_partition_cache.get() : nullptr;
  const bool profile_partition = partition && partition->dispatch_telemetry_enabled();
  std::vector<luisa::uint> curve_counts;
  if (_scene && _scene->curve_profile) {
    curve_counts.resize(_scene->curve_profile->size());
  }
  const auto &limit = _settings.sample_limit;
  const auto apply_sample_response = [&](bool initialize, bool finish) {
    [[maybe_unused]] auto _hp_response = detail::host_profile_zone("psycles.session.film_response");
    const auto mode = limit->mode;
    if (!_sample_response || _sample_response_mode != mode) {
      Kernel1D kernel = [mode](BufferFloat4 film, BufferFloat4 single,
                               UInt count, UInt ordinal, UInt resolve,
                               Float ceiling, Float3 red, Float3 green,
                               Float3 blue) noexcept {
        set_block_size(256u);
        UInt i = dispatch_x();
        const UInt stride = luisa::compute::dispatch_size().x;
        const Float inv_n = 1.0f / cast<float>(ordinal);
        const auto sensor_peak = [&](Float3 value) {
          return luisa::compute::max(dot(red, value),
                    luisa::compute::max(dot(green, value), dot(blue, value)));
        };
        $while(i < count) {
          Float4 resolved = make_float4(0.f);
          $if(ordinal != 0u) {
            const auto value = single.read(i);
            const auto peak = sensor_peak(value.xyz());
            Float scale = 1.f;
            $if(peak > ceiling) { scale = ceiling / peak; };
            const auto old = film.read(i);
            if (mode == FilmMode::consistent) {
              // B stays in the regular film, R and a normalized sensor
              // moment in the second plane. Neither is ever overwritten by
              // a resolved estimate, even between render_samples() calls.
              const auto bounded = old + make_float4(scale * value.xyz(), value.w);
              film.write(i, bounded);
              Float4 history = make_float4(0.f);
              $if(ordinal > 1u) { history = single.read(i + count); };
              const auto pick = [](Float a, Float b, Bool mask) {
                return luisa::compute::select(a, b, mask);
              };
              const auto sensor = [&](Float3 v) {
                return sampling::film::Sensor<Float>{
                    luisa::compute::max(0.f, dot(red, v)),
                    luisa::compute::max(0.f, dot(green, v)),
                    luisa::compute::max(0.f, dot(blue, v))};
              };
              const Float n = cast<float>(ordinal);
              const auto r = (1.f - scale) * value.xyz();
              const auto mean = history.xyz() + (r - history.xyz()) * inv_n;
              const Float moment = sampling::film::add_moment<Float>(
                  history.w, sensor(history.xyz()), sensor(r),
                  sampling::film::peak(sensor(mean), pick), n, pick);
              single.write(i + count, make_float4(mean, moment));
              // The final dispatch reuses the current sample's scratch
              // for output. The accessor applies exposure and 1/N.
              $if(resolve != 0u) {
                const Float w = sampling::film::recovery_weight<Float>(
                    sensor(bounded.xyz() * inv_n), sensor(mean), moment, n, pick);
                resolved = make_float4(bounded.xyz() + (w * n) * mean, bounded.w);
              };
            } else if (mode == FilmMode::hue) {
              // The optional second plane stores the *raw* sum and retained
              // luminance. A negative fourth component means no clipping yet.
              // Never feed a previously rescaled color back into the sum.
              Float4 history = make_float4(0.f, 0.f, 0.f, -1.f);
              $if(ordinal > 1u) { history = single.read(i + count); };
              const auto raw = history.xyz() + value.xyz();
              const auto luma = [](Float3 v) {
                return sampling::film::luminance<Float>(v.x, v.y, v.z);
              };
              const auto pick = [](Float a, Float b, Bool mask) {
                return luisa::compute::select(a, b, mask);
              };
              const Float retained = sampling::film::retained_luminance<Float>(
                  history.w, luma(history.xyz()), luma(value.xyz()), scale, pick);
              const Float gain = sampling::film::pixel_gain<Float>(
                  retained, luma(raw), sensor_peak(raw),
                  ceiling * cast<float>(ordinal), pick);
              single.write(i + count, make_float4(raw, retained));
              film.write(i, make_float4(gain * raw, old.w + value.w));
            } else {
              film.write(i, old + make_float4(scale * value.xyz(), value.w));
            }
          };
          single.write(i, resolved);
          $if(count - i <= stride) { $break; };
          i += stride;
        };
      };
      kernel.function()->set_name(mode == FilmMode::consistent ? "film_sensor_consistent" :
                                  mode == FilmMode::hue ? "film_sensor_hue" :
                                                        "film_sensor_response");
      _sample_response.emplace(_scene->device.compile(
          kernel, make_cost_model_option(_scene->device, "film_sensor_response")));
      _sample_response_mode = mode;
    }
    const auto sensor_row = [&](Vec3f row) {
      const float e = _settings.integrator.film_exposure;
      return luisa::make_float3(e * row.x, e * row.y, e * row.z);
    };
    const auto count = static_cast<luisa::uint>(total_pixels);
    _stream << (*_sample_response)(_combined, _sample_combined, count,
                                    initialize ? 0u : _rendered_samples + 1u,
                                    finish ? 1u : 0u, limit->max_component,
                                    sensor_row(limit->red), sensor_row(limit->green),
                                    sensor_row(limit->blue))
                   .dispatch(std::min(count, 65535u * 256u));
  };
  if (limit) {
    const auto finite = [](Vec3f c) {
      return std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z);
    };
    if (total_pixels > UINT32_MAX / limit->scratch_planes() ||
        !std::isfinite(limit->max_component) || limit->max_component < 0.f ||
        !finite(limit->red) || !finite(limit->green) || !finite(limit->blue)) {
      LUISA_WARNING("Invalid film sample response");
      return false;
    }
    if (_sppm) {
      // A progressive photon estimate has a different measure. Applying a
      // sample response to it requires an explicit joint film estimator.
      LUISA_WARNING("Per-camera-sample response cannot resolve a progressive photon estimate");
      return false;
    }
    if (limit->mode == FilmMode::consistent && !(limit->max_component > 0.f)) {
      LUISA_WARNING("Consistent sensor response requires a positive threshold");
      return false;
    }
    apply_sample_response(true, false);
  }
  // A custom traversal can use Coro without registering miss replay. Its
  // eager bindings must remain valid for every batch of the session.
  const bool can_replay_geometry = !_custom_integrator_runner &&
      _options.ooc_accel_cache.enabled && supports_geometry_replay(
          _options.scheduler, _integrator ? _integrator->capabilities() : IntegratorCapabilities{});
  auto pending = std::span{batches};
  bool stream_synced = false;
  while (!pending.empty()) {
    if (can_replay_geometry && _scene && _scene->ooc_accel_cache &&
        _scene->ooc_accel_cache->has_ooc_geometries() &&
        !execution_policy(_scene->device).is_cpu()) {
      const auto &ooc_stats = _scene->ooc_accel_cache->stats();
      const auto telemetry = query_planner_budget_telemetry(
          _scene->device, _scene->ooc_accel_cache->peak_os_budget_bytes(),
          ooc_stats.gpu_budget_bytes > 0ull
              ? std::optional{ooc_stats.gpu_budget_bytes}
              : std::nullopt);
      const auto steady = compute_steady_local_ceiling(telemetry);
      const auto trim = trim_hysteresis_decision(
          telemetry.local_usage_bytes.value_or(0ull), 0ull, steady,
          _scene->vram_plan.batch_trim_hysteresis_active);
      const bool cooldown_elapsed =
          (_scene->vram_plan.trim_events == 0u) ||
          (_rendered_samples >= _scene->vram_plan.last_trim_batch_index + 2u);
      if (trim.should_trim && cooldown_elapsed &&
          ooc_stats.resident_blas_bytes > 0ull) {
        _stream << synchronize();
        const std::uint64_t target = saturating_sub_u64(
            ooc_stats.resident_blas_bytes, trim.target_reclaim_bytes);
        const std::uint64_t freed = _scene->ooc_accel_cache->trim_to_target_bytes(
            target, _stream, /*allow_disable_full_residency=*/false);
        stream_synced = false;
        if (freed > 0ull) {
          _scene->vram_plan.batch_trim_hysteresis_active = true;
          _scene->vram_plan.last_trim_batch_index = _rendered_samples;
          ++_scene->vram_plan.trim_events;
          _scene->vram_plan.total_trimmed_bytes += freed;
        }
      } else if (!trim.should_trim && !trim.in_hysteresis_band) {
        _scene->vram_plan.batch_trim_hysteresis_active = false;
      }
    }
    const auto next = PixelSampleDispatchPlan::take_batch(
        pending, total_pixels, limit.has_value());
    if (!next) {
      if (!stream_synced) { _stream << synchronize(); }
      return false;
    }
    const auto &batch = *next;
    std::chrono::steady_clock::time_point batch_begin;
    if (profile_partition) {
      partition->begin_dispatch_telemetry(_stream, batch.first, batch.count,
          static_cast<std::uint32_t>(total_pixels),
          _render_executor.scheduler() == LuisaPathScheduler::wavefront_staged);
      if (_scene->ooc_accel_cache) {
        LUISA_INFO("PSYCLES_BATCH_BLAS_BEGIN_JSON={}", _scene->ooc_accel_cache->stats_json());
      }
      batch_begin = std::chrono::steady_clock::now();
    }
    stream_synced = false;
    if (_cancelled.load()) {
      if (!stream_synced) { _stream << synchronize(); }
      return false;
    }
    if (!curve_counts.empty()) {
      static constexpr std::array<luisa::uint, CurveRibbonProbe::audit_word_count> zero{};
      _stream << _scene->curve_profile->copy_from(zero.data());
    }
    const PathKernelDispatch dispatch{
        .combined = (limit ? _sample_combined : _combined).view(0u, total_pixels),
        .normal = _normal.view(),
        .albedo = _albedo.view(),
        .light_passes = _light_passes.view(0u, light_count),
        .sample_count = _sample_count.view(0u, total_pixels),
        .volume_guiding_raw = _volume_guiding_raw.view(),
        .volume_guiding_denoised = _volume_guiding_denoised.view(),
        .path_trace = _path_trace.view(),
        .diagnostic_aovs = _diagnostic_aovs.view(
            0u, _allocated_diagnostic_aov_slots),
        .sample_first = batch.first,
        .samples = batch.count,
        .filter_table = _pixel_filter_table.view(),
        .parameters = _kernel_parameters,
        .width = _window.width,
        .height = _window.height,
        .pixel_count = static_cast<std::uint32_t>(total_pixels)};
    if (_custom_integrator_runner) {
      _custom_integrator_runner->render(
          _stream, dispatch,
          _rendered_samples == 0u && batch.first == sample_begin);
    } else if (_sppm) {
      _sppm->render(_render_executor, _stream, dispatch,
                    _rendered_samples == 0u && batch.first == sample_begin);
    } else {
      _render_executor.dispatch(_stream, dispatch);
    }
    // One completed sample per pixel by construction. All surface, volume,
    // shadow and deferred tile work precedes this resolve in the same stream.
    if (limit) { apply_sample_response(false, pending.empty()); }
    if (!curve_counts.empty()) {
      _stream << _scene->curve_profile->copy_to(curve_counts.data());
    }
    // Only stall the host when an in-loop consumer needs completed GPU work
    // (or on the final batch). Otherwise stream ordering alone serializes
    // dispatch -> sample response -> next dispatch on the GPU.
    const bool needs_batch_sync =
        profile_partition || !curve_counts.empty() ||
        (_kernel_signature.nee_ris_enabled && _kernel_signature.nee_ris_adaptive &&
         !_nee_ris_table_frozen &&
         _rendered_samples + batch.count >= _nee_ris_probe_spp) ||
        pending.empty();
    if (profile_partition && partition->sample_milestones_enabled()) {
      // Reuse the existing path-dispatch fence, before the shared guiding filter.
      partition->synchronize_sample_milestones(_stream);
      stream_synced = true;
    } else if (needs_batch_sync) {
      _stream << synchronize();
      stream_synced = true;
    }
    ++actual_path_dispatches;
    if (!curve_counts.empty()) {
      report_curve_profile(curve_counts, _scene->curve_profile_log2,
                           batch.first, batch.count, total_pixels);
      if (_scene->curve_audit) {
        report_curve_audit(_stream, *_scene->curve_audit, curve_counts,
                           _scene->curve_profile_log2, batch.first, batch.count);
      }
    }
    batch_counts_log.push_back(batch.count);
    _rendered_samples += batch.count;
    if (_kernel_signature.nee_ris_enabled && _kernel_signature.nee_ris_adaptive &&
        !_nee_ris_table_frozen && _rendered_samples >= _nee_ris_probe_spp) {
      const auto slots = nee_ris_slot_count(
          _settings.full_extent.width, _settings.full_extent.height);
      if (_rendered_samples < samples.total &&
          _nee_ris_tile_stats.size() >= slots * kNeeRisStatStride &&
          _nee_ris_tile_m.size() >= slots) {
        std::vector<luisa::uint> stats_host(slots * kNeeRisStatStride);
        _stream << _nee_ris_tile_stats.view(0u, stats_host.size())
                       .copy_to(stats_host.data())
                << synchronize();
        std::vector<luisa::uint> next_tile_m;
        const auto nee_ris_bands = nee_ris_band_allowance(
            _settings.integrator.nee_ris_candidates,
            _settings.integrator.nee_ris_adaptive,
            _settings.integrator.sample_clamp_direct,
            _settings.integrator.sample_clamp_indirect);
        const auto summary = compute_adaptive_nee_ris_tiles(
            stats_host, _settings.full_extent.width, _settings.full_extent.height,
            _nee_ris_probe_spp, _kernel_parameters.nee_ris_max_candidates,
            next_tile_m, nee_ris_bands.allow_primary,
            nee_ris_bands.allow_indirect);
        _stream << _nee_ris_tile_m.view(0u, next_tile_m.size())
                       .copy_from(next_tile_m.data())
                << synchronize();
        LUISA_INFO("PSYCLES_NEE_RIS_TILES_JSON={}",
                   format_nee_ris_tiles_json(summary));
        if (summary.active_primary == 0u && summary.active_indirect == 0u) {
          _kernel_parameters.nee_ris_max_candidates = 1u;
          const auto rem = samples.total - _rendered_samples;
          // A later window can still need RIS. Keep the probe executor alive
          // throughout a tiled frame instead of rebuilding it at every reset.
          if (!_scene->film_grid.tiled() && !_sppm && rem >= 64u &&
              static_cast<std::uint64_t>(rem) * total_pixels >=
                  2'000'000'000ull) {
            auto lean_sig = _kernel_signature;
            lean_sig.nee_ris_enabled = false;
            lean_sig.nee_ris_adaptive = false;
            initialize_executor(lean_sig, std::max<std::size_t>(total_pixels, 1u),
                                /*clear_film_on_build=*/false,
                                /*skip_vt_preflight=*/true);
            _kernel_signature = lean_sig;
          }
        }
      }
      _kernel_parameters.nee_ris_probe_active = 0u;
      _nee_ris_table_frozen = true;
      stream_synced = false;
    }
    if (batch.filter_volume_guiding) {
      _volume_guiding_filter->dispatch(
          _stream, _volume_guiding_raw, _sample_count,
          _volume_guiding_intermediate, _volume_guiding_denoised,
          std::max(_window.width, 1u), std::max(_window.height, 1u));
      _stream << synchronize();
      stream_synced = true;
      ++actual_vspg_dispatches;
    }
    if (profile_partition) {
      const auto batch_end = std::chrono::steady_clock::now();
      const auto micros = [](auto t) {
        return std::chrono::duration_cast<std::chrono::microseconds>(t.time_since_epoch()).count();
      };
      LUISA_INFO("PSYCLES_BATCH_WALL_JSON={{\"first\":{},\"count\":{},\"pixels\":{},"
                 "\"begin_us\":{},\"end_us\":{}}}",
                 batch.first, batch.count, total_pixels, micros(batch_begin), micros(batch_end));
      LUISA_INFO("PSYCLES_BATCH_PART_JSON={}", partition->end_dispatch_telemetry_json(_stream));
      if (_scene->ooc_accel_cache) {
        LUISA_INFO("PSYCLES_BATCH_BLAS_END_JSON={}", _scene->ooc_accel_cache->stats_json());
      }
    }
    if (_scene && _scene->virtual_texture_cache &&
        _scene->virtual_texture_cache->has_fatal_error()) {
      LUISA_WARNING("VirtualTextureCache fatal error: {}",
                  _scene->virtual_texture_cache->fatal_error_message());
      if (!stream_synced) { _stream << synchronize(); }
      return false;
    }
  }
  if (!stream_synced) {
    _stream << synchronize();
  }
  const auto integration_end = std::chrono::steady_clock::now();
  if (tl_active) {
    static_cast<void>(
        _scene->device.impl()->query("timeline_mark:integration_end"));
    static_cast<void>(_scene->device.impl()->query("timeline_flush"));
  }
  if (_scene && _scene->volume_shadow_guard_hits) {
    std::array<luisa::uint, 18u> details{};
    const auto length = _scene->volume_shadow_guard_hits->size();
    _stream << _scene->volume_shadow_guard_hits->copy_to(
                   luisa::span{details.data(), length})
            << synchronize();
    const auto guard_hits = details[0];
    if (guard_hits && length > 1u) {
      const auto f = [&](unsigned i) { return std::bit_cast<float>(details[i]); };
      LUISA_INFO("PSYCLES_VOLUME_SHADOW_AUDIT steps={} limit={} inst={} prim={} "
                 "previous_inst={} previous_prim={} previous_t={} hit_t={} tmin={} tmax={} "
                 "origin=({},{},{}) direction=({},{},{}) local_accel={}",
                 details[1], details[2], details[3], details[4], details[5], details[6],
                 f(7), f(8), f(9), f(10), f(11), f(12), f(13), f(14), f(15), f(16), details[17]);
    }
    _scene->last_volume_shadow_guard_hits = guard_hits;
    if (guard_hits > 0u) {
      LUISA_WARNING(
          "Psycles volume shadow step guard triggered {} time(s) during render.",
          guard_hits);
    }
    LUISA_INFO("PSYCLES_VOLUME_SHADOW_GUARD_HITS={}", guard_hits);
  }
  if (_scene && _scene->virtual_texture_cache) {
    _scene->virtual_texture_cache->dump_profile_if_enabled();
  }
  if (_options.tuning.print_render_utilization) {
    std::printf(
        "PSYCLES_SESSION_DISPATCH_SUMMARY_JSON: "
        "{\"total_samples\":%u,\"volume_guided\":%s,"
        "\"path_dispatches\":%u,\"vspg_filter_dispatches\":%u,"
        "\"batch_sample_counts\":[",
        samples.count, _volume_guiding_filter ? "true" : "false",
        actual_path_dispatches, actual_vspg_dispatches);
    for (std::size_t bi = 0u; bi < batch_counts_log.size(); ++bi) {
      std::printf("%s%u", bi == 0u ? "" : ",", batch_counts_log[bi]);
    }
    std::printf("]}\n");
    std::fflush(stdout);
  }
  if (_cancelled.load()) {
    return false;
  }
  if (_options.path_trace && !_path_trace_delivered &&
      static_cast<std::uint64_t>(_options.path_trace->sample) >= sample_begin &&
      static_cast<std::uint64_t>(_options.path_trace->sample) < sample_end) {
    deliver_path_trace();
  }
  if (_scene && _scene->virtual_texture_cache &&
      _scene->virtual_texture_cache->has_fatal_error()) {
    LUISA_WARNING("VirtualTextureCache fatal error: {}",
                _scene->virtual_texture_cache->fatal_error_message());
    return false;
  }
  const auto pass_output_begin = std::chrono::steady_clock::now();
  if (!write_passes(output)) {
    return false;
  }
  const auto pass_output_end = std::chrono::steady_clock::now();
  deliver_surface_closure_count_histogram();
  deliver_texture_lod_telemetry();
  if (_off_camera_partition_witness && sample_end == samples.total) {
    using W = OffCameraPartitionWitness;
    std::array<luisa::uint, W::word_count> words{};
    _stream << _off_camera_partition_witness.copy_to(words.data()) << synchronize();
    if (words[W::claimed] != 0u) {
      const auto f = [&](W::Word i) { return std::bit_cast<float>(words[i]); };
      LUISA_INFO("PSYCLES_OOC_PART_OFFCAMERA_WITNESS_JSON={{\"found\":true,"
                 "\"global_part_id\":{},\"primitive\":{},\"path_depth\":{},"
                 "\"pixel\":[{},{}],\"sample\":{},\"world\":[{:.9g},{:.9g},{:.9g}],"
                 "\"ndc\":[{:.9g},{:.9g}],\"camera_depth\":{:.9g}}}",
                 words[W::placement], words[W::primitive], words[W::depth],
                 words[W::pixel_x], words[W::pixel_y], words[W::sample_index],
                 f(W::world_x), f(W::world_y), f(W::world_z),
                 f(W::ndc_x), f(W::ndc_y), f(W::camera_depth));
    } else {
      LUISA_INFO("PSYCLES_OOC_PART_OFFCAMERA_WITNESS_JSON={{\"found\":false}}");
    }
  }
  const auto call_end = std::chrono::steady_clock::now();
  _last_render_timings = contract::RenderSampleTimings{
      .integration_seconds =
          std::chrono::duration<double>(integration_end - integration_begin)
              .count(),
      .pass_output_seconds =
          std::chrono::duration<double>(pass_output_end - pass_output_begin)
              .count(),
      .render_call_seconds =
          std::chrono::duration<double>(call_end - call_begin).count()};
  if (_options.virtual_texture_cache.report_stats &&
      _scene && _scene->virtual_texture_cache) {
    LUISA_INFO("PSYCLES_VT_CACHE_STATS_JSON={}",
               _scene->virtual_texture_cache->stats_json());
  }
  if (_options.ooc_accel_cache.report_stats &&
      _scene && _scene->ooc_accel_cache) {
    LUISA_INFO("PSYCLES_OOC_ACCEL_STATS_JSON={}",
               _scene->ooc_accel_cache->stats_json());
  }
  if (_options.ooc_instance_partition.report_stats &&
      _scene && _scene->ooc_instance_partition_cache) {
    LUISA_INFO("PSYCLES_OOC_PART_STATS_JSON={}",
               _scene->ooc_instance_partition_cache->stats_json());
  }
  return true;
}

void LuisaRenderSession::cancel() noexcept { _cancelled.store(true); }

std::optional<contract::RenderSampleTimings>
LuisaRenderSession::last_render_timings() const noexcept {
  return _last_render_timings;
}

} // namespace psycles::luisa_backend::detail
