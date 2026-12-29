// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <luisa/coro/coro_frame_storage.h>
#include <luisa/coro/schedulers/wavefront_extension.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/device.h>

#include <cstddef>
#include <limits>
#include <tuple>
#include <variant>

namespace psycles::render::detail::scheduler {

// A cache owns shaders for one device and one immutable page, geometry or
// cell table. The address calculation is the only part that varies by
// continuation. Keep the identity independent of a borrowed frame descriptor.
struct RequestShaderKey {
  struct Column {
    std::size_t offset;
    std::size_t stride;
    std::size_t capacity_stride;
    bool runtime_capacity;
    bool raw_access;

    bool operator==(const Column &) const noexcept = default;
  };
  struct Projection {
    const luisa::compute::Type *frame_type;
    luisa::compute::coro::CoroFrameStorageLayout layout;
    luisa::compute::coro::CoroSlotAccess binding;
    bool soa;

    bool operator==(const Projection &) const noexcept = default;
  };

  std::variant<Column, Projection> address;
  luisa::compute::ShaderOption shader;

  [[nodiscard]] static auto options(const luisa::compute::ShaderOption &s) noexcept {
    return std::tie(s.enable_cache, s.enable_fast_math, s.enable_debug_info,
                    s.compile_only, s.max_registers, s.time_trace,
                    s.enable_extended_accel_limits, s.enable_scalarizer,
                    s.enable_ray_query_pipeline, s.force_ray_query_pipeline,
                    s.assume_no_packed_textures, s.enable_driver_optimization,
                    s.name, s.native_include, s.stats_file_path, s.cluster_dim.x,
                    s.cluster_dim.y, s.cluster_dim.z, s.portable_cluster_size_mode,
                    s.shared_memory_mode, s.dynamic_shared_memory_bytes);
  }
  [[nodiscard]] bool operator==(const RequestShaderKey &other) const noexcept {
    return address == other.address && options(shader) == options(other.shader);
  }
};

// Borrowed while recording a kernel. Only the structural key survives the
// prepare callback. The decoded ID is common to collect and advance filtering.
class ResidencyRequest {
  using Context = luisa::compute::coro::WavefrontCoroExtensionPrepareContext;
  using Binding = luisa::compute::coro::CoroSlotAccess;
  const Context &_ctx;
  const Binding &_binding;
  luisa::optional<std::size_t> _field;

public:
  ResidencyRequest(const Context &ctx, const Binding &binding) noexcept
      : _ctx{ctx}, _binding{binding},
        _field{binding.direct_field(luisa::compute::Type::of<luisa::uint>())} {
    LUISA_ASSERT(binding.type() == luisa::compute::Type::of<luisa::uint>() &&
                     binding.readable() && binding.materialized(),
                 "A residency request must expose a readable uint snapshot.");
  }

  [[nodiscard]] RequestShaderKey shader_key() const noexcept {
    const auto &layout = _ctx.frame_layout;
    const auto soa = _ctx.global_memory_soa;
    if (_field) {
      const auto f = *_field;
      const auto dynamic = layout.has_runtime_capacity();
      return {RequestShaderKey::Column{
                  layout.field_offsets[f], soa ? layout.field_strides[f] : layout.frame_stride,
                  soa && dynamic ? layout.field_capacity_strides[f] : 0u, dynamic,
                  layout.size_bytes <= std::numeric_limits<luisa::uint>::max()},
              _ctx.shader_option};
    }
    return {RequestShaderKey::Projection{_ctx.frame_desc.frame_type(), layout, _binding, soa},
            _ctx.shader_option};
  }

  [[nodiscard]] luisa::compute::UInt operator()(
      const luisa::compute::ByteBufferVar &storage,
      const luisa::compute::UInt &index,
      const luisa::compute::UInt &capacity) const noexcept {
    namespace coro = luisa::compute::coro;
    const auto &layout = _ctx.frame_layout;
    const auto soa = _ctx.global_memory_soa;
    if (_field) {
      return layout.has_runtime_capacity()
                 ? coro::coro_frame_read_field<luisa::uint>(storage, index, capacity, layout, soa, *_field)
                 : coro::coro_frame_read_field<luisa::uint>(storage, index, layout, soa, *_field);
    }
    auto frame = luisa::compute::CoroFrame::create(&_ctx.frame_desc);
    const auto fields = _binding.reconstruct_slots();
    if (layout.has_runtime_capacity()) {
      coro::coro_frame_load_into(frame, storage, index, capacity, layout, soa, fields, false, false);
    } else {
      coro::coro_frame_load_into(frame, storage, index, layout, soa, fields, false, false);
    }
    return _binding.read<luisa::uint>(frame);
  }
};

} // namespace psycles::render::detail::scheduler
