#include "pass_accessor.h"
#include "light_pass.h"
#include "optional_light_passes.h"
#include "../../dsl/bindings.h"

#include <psycles/core/parallel.h>
#include <psycles/platform/cost_model.h>
#include <psycles/render/volumes/volume_guiding.h>
#include <psycles/scene/render.h>

#include <algorithm>
#include <functional>
#include <mutex>
#include <type_traits>

namespace psycles::render::detail {
using scene::PassKind;

namespace {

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
              luisa::compute::min(pixel_count * volumes::guiding::raw_pixel_stride,
                                  volume_guiding_raw.size()),
              i, stride, zero4);
          clear_linear_buffer(
              volume_guiding_denoised,
              luisa::compute::min(pixel_count * volumes::guiding::denoised_pixel_stride,
                                  volume_guiding_denoised.size()),
              i, stride, 0u);
          clear_linear_buffer(
              volume_guiding_intermediate,
              luisa::compute::min(pixel_count * volumes::guiding::denoised_pixel_stride,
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
          platform::with_cost_model_option(device, option, "film_verify_sample_count"));
    } else if (stage == 1u) {
      if (byte_resolve_kernel.has_value()) {
        accessor->resolve_pass.byte_shader = device.compile(
            *byte_resolve_kernel,
            platform::with_cost_model_option(device, option, "film_resolve_pass"));
      } else {
        accessor->resolve_pass.typed_shader = device.compile(
            *typed_resolve_kernel,
            platform::with_cost_model_option(device, option, "film_resolve_pass"));
      }
    } else {
      accessor->clear_film = device.compile(
          clear_film_kernel,
          platform::with_cost_model_option(device, option, "film_clear"));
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

}// namespace psycles::render::detail
