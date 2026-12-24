/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/platform/device_features.h>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include <luisa/backends/ext/cuda/cuda_graph_ext.h>
#include <luisa/backends/ext/cuda/cuda_pdl_ext.h>
#include <luisa/backends/ext/cuda_stream_mem_op_cmd.h>
#include <luisa/backends/ext/pinned_memory_ext.hpp>
#include <luisa/backends/ext/tex_compress_ext.h>
#include <luisa/core/logging.h>
#include <luisa/runtime/command_list.h>

namespace psycles::luisa_backend {
namespace {

[[nodiscard]] constexpr bool feature_requested(FeatureToggle toggle) noexcept {
  return toggle != FeatureToggle::Off;
}

[[nodiscard]] std::uint32_t
alignment_u32(std::size_t value) noexcept {
  if (value == 0u) {
    return 1u;
  }
  if (value > static_cast<std::size_t>(UINT32_MAX)) {
    return UINT32_MAX;
  }
  return static_cast<std::uint32_t>(value);
}

const DeviceFeatureSet &default_device_features() noexcept {
  static const DeviceFeatureSet k_conservative{};
  return k_conservative;
}

thread_local const DeviceFeatureSet *g_active_device_features = nullptr;

} // namespace

DeviceFeatureSet
resolve_device_features(const DeviceFeatureProbeInputs &inputs,
                        const DeviceFeatureOverrides &overrides) noexcept {
  DeviceFeatureSet out{};
  const luisa::compute::CudaCapabilities no_cuda{};
  const auto has_cuda = inputs.cuda_caps.has_value();
  const auto &caps = has_cuda ? *inputs.cuda_caps : no_cuda;

  out.compute_capability = has_cuda ? caps.compute_capability : 0u;
  out.driver_version = has_cuda ? caps.driver_version : 0;
  out.nvrtc_version = has_cuda ? caps.nvrtc_version : 0;
  out.warp_size = inputs.warp_size == 0u ? 1u : inputs.warp_size;
  out.locality_domains = has_cuda ? caps.locality_domain_count : 0u;
  out.max_oversized_shared_memory_per_block =
      has_cuda ? caps.max_oversized_shared_memory_per_block : 0u;
  out.is_gpu = inputs.execution_policy.is_gpu();
  out.is_cpu = inputs.execution_policy.is_cpu();
  out.is_vector_cpu = inputs.execution_policy.is_vector_cpu();

  // Probed capability bits. Every CUDA-only bit requires a decoded
  // CudaCapabilities snapshot; non-CUDA backends answer nullopt and therefore
  // fail closed here even when a caller forces an override to `On`.
  out.probed_shader_sin_2pi = has_cuda && caps.shader_sin_2pi;
  out.probed_elect_sync = has_cuda && caps.elect_sync;
  out.probed_prefetch_l2 = has_cuda && caps.prefetch_l2;
  out.probed_set_max_nreg = has_cuda && caps.set_max_nreg;
  out.probed_pdl =
      has_cuda && caps.pdl && inputs.has_pdl_ext && inputs.pdl_supported;
  out.probed_cluster_launch = has_cuda && caps.cluster_launch;
  out.probed_portable_cluster_size_mode =
      has_cuda && caps.portable_cluster_size_mode;
  out.probed_shared_memory_mode = has_cuda && caps.shared_memory_mode;
  out.probed_stream_mem_op = has_cuda && caps.stream_mem_op;
  out.probed_stream_mem_op_atomic =
      out.probed_stream_mem_op && caps.stream_mem_op_atomic;
  out.probed_memcpy_attributes = has_cuda && caps.memcpy_attributes;
  out.probed_graph_recapture =
      has_cuda && caps.graph_recapture && inputs.has_cuda_graph_ext &&
      inputs.graph_recapture_supported;
  out.probed_graph_node_params =
      has_cuda && caps.graph_node_params && inputs.has_cuda_graph_ext &&
      inputs.graph_node_params_supported;
  out.probed_graph_host_func_sync_mode =
      has_cuda && caps.graph_host_func_sync_mode &&
      inputs.has_cuda_graph_ext && inputs.graph_host_func_sync_mode_supported;
  out.probed_green_context = has_cuda && caps.green_context;
  out.probed_cig_d3d12 = has_cuda && caps.cig_d3d12;
  out.probed_cig_vulkan = has_cuda && caps.cig_vulkan;
  out.probed_cuda_tile = has_cuda && caps.cuda_tile;
  out.has_pinned_memory_ext = inputs.has_pinned_memory_ext;
  out.has_tex_compress_ext = inputs.has_tex_compress_ext;
  out.has_cuda_graph_ext = inputs.has_cuda_graph_ext;

  // Active policy: a high-tier path only activates when it is both probed
  // supported and not switched off by the user.
  out.shader_sin_2pi =
      out.probed_shader_sin_2pi && feature_requested(overrides.shader_sin_2pi);
  out.elect_sync = out.probed_elect_sync;
  out.prefetch_l2 =
      out.probed_prefetch_l2 && feature_requested(overrides.prefetch_l2);
  out.set_max_nreg = out.probed_set_max_nreg;
  out.pdl = out.probed_pdl;
  out.cluster_launch =
      out.probed_cluster_launch && feature_requested(overrides.cluster_launch);
  out.portable_cluster_size_mode = out.probed_portable_cluster_size_mode;
  out.shared_memory_mode = out.probed_shared_memory_mode;
  out.stream_mem_op = out.probed_stream_mem_op;
  out.stream_mem_op_atomic =
      out.probed_stream_mem_op_atomic &&
      feature_requested(overrides.stream_mem_op_atomic);
  out.memcpy_attributes =
      out.probed_memcpy_attributes &&
      feature_requested(overrides.memcpy_attributes);
  out.graph_recapture =
      out.probed_graph_recapture &&
      feature_requested(overrides.graph_recapture);
  out.graph_node_params = out.probed_graph_node_params;
  out.graph_host_func_sync_mode = out.probed_graph_host_func_sync_mode;
  out.green_context =
      out.probed_green_context && feature_requested(overrides.green_context);
  out.cuda_tile =
      out.probed_cuda_tile && feature_requested(overrides.cuda_tile);

  // DirectStorage capabilities are copied verbatim. Alignment/pitch records
  // keep their conservative `1` default on backends without a DStorage engine.
  const auto &dstorage = inputs.dstorage_caps;
  out.dstorage_upload = dstorage.supports_upload;
  out.dstorage_download = dstorage.supports_download;
  out.dstorage_host_allocation = dstorage.supports_host_allocation;
  out.dstorage_upload_host_staged_io =
      dstorage.supports_upload_host_staged_io;
  out.dstorage_zero_copy_host_download =
      dstorage.supports_zero_copy_host_download;
  out.dstorage_external_host_download =
      dstorage.supports_external_host_download;
  out.dstorage_sparse_download = dstorage.supports_sparse_download;
  out.dstorage_multi_subresource = dstorage.supports_multi_subresource;
  out.dstorage_multi_subresource_download =
      dstorage.supports_multi_subresource_download;
  if (out.dstorage_upload || out.dstorage_download) {
    out.dstorage_preferred_texture_row_pitch =
        alignment_u32(dstorage.preferred_texture_row_pitch);
    out.dstorage_host_memory_alignment =
        alignment_u32(dstorage.host_memory_alignment);
    out.dstorage_upload_file_offset_alignment =
        alignment_u32(dstorage.upload_file_offset_alignment);
    out.dstorage_download_device_offset_alignment =
        alignment_u32(dstorage.download_device_offset_alignment);
  }
  return out;
}

std::string
format_device_features(const DeviceFeatureSet &features,
                       std::string_view backend_label) {
  std::string out;
  out.reserve(1024u);
  bool first = true;
  auto key = [&](std::string_view name) {
    if (!first) {
      out.push_back(';');
    }
    first = false;
    out.append(name);
    out.push_back('=');
  };
  auto add_bool = [&](std::string_view name, bool value) {
    key(name);
    out.append(value ? "1" : "0");
  };
  auto add_u32 = [&](std::string_view name, std::uint32_t value) {
    key(name);
    out.append(std::to_string(value));
  };
  auto add_i32 = [&](std::string_view name, std::int32_t value) {
    key(name);
    out.append(std::to_string(value));
  };

  if (!backend_label.empty()) {
    key("backend");
    out.append(backend_label);
  }
  add_u32("compute_capability", features.compute_capability);
  add_i32("driver_version", features.driver_version);
  add_i32("nvrtc_version", features.nvrtc_version);
  add_u32("warp_size", features.warp_size);
  add_u32("locality_domains", features.locality_domains);
  add_u32("max_oversized_shared_memory_per_block",
          features.max_oversized_shared_memory_per_block);
  add_bool("is_gpu", features.is_gpu);
  add_bool("is_cpu", features.is_cpu);
  add_bool("is_vector_cpu", features.is_vector_cpu);

  add_bool("probed_shader_sin_2pi", features.probed_shader_sin_2pi);
  add_bool("shader_sin_2pi", features.shader_sin_2pi);
  add_bool("probed_elect_sync", features.probed_elect_sync);
  add_bool("elect_sync", features.elect_sync);
  add_bool("probed_prefetch_l2", features.probed_prefetch_l2);
  add_bool("prefetch_l2", features.prefetch_l2);
  add_bool("probed_set_max_nreg", features.probed_set_max_nreg);
  add_bool("set_max_nreg", features.set_max_nreg);
  add_bool("probed_pdl", features.probed_pdl);
  add_bool("pdl", features.pdl);
  add_bool("probed_cluster_launch", features.probed_cluster_launch);
  add_bool("cluster_launch", features.cluster_launch);
  add_bool("probed_portable_cluster_size_mode",
           features.probed_portable_cluster_size_mode);
  add_bool("portable_cluster_size_mode", features.portable_cluster_size_mode);
  add_bool("probed_shared_memory_mode", features.probed_shared_memory_mode);
  add_bool("shared_memory_mode", features.shared_memory_mode);
  add_bool("probed_stream_mem_op", features.probed_stream_mem_op);
  add_bool("stream_mem_op", features.stream_mem_op);
  add_bool("probed_stream_mem_op_atomic",
           features.probed_stream_mem_op_atomic);
  add_bool("stream_mem_op_atomic", features.stream_mem_op_atomic);
  add_bool("probed_memcpy_attributes", features.probed_memcpy_attributes);
  add_bool("memcpy_attributes", features.memcpy_attributes);
  add_bool("probed_graph_recapture", features.probed_graph_recapture);
  add_bool("graph_recapture", features.graph_recapture);
  add_bool("probed_graph_node_params", features.probed_graph_node_params);
  add_bool("graph_node_params", features.graph_node_params);
  add_bool("probed_graph_host_func_sync_mode",
           features.probed_graph_host_func_sync_mode);
  add_bool("graph_host_func_sync_mode", features.graph_host_func_sync_mode);
  add_bool("probed_green_context", features.probed_green_context);
  add_bool("green_context", features.green_context);
  add_bool("probed_cig_d3d12", features.probed_cig_d3d12);
  add_bool("probed_cig_vulkan", features.probed_cig_vulkan);
  add_bool("probed_cuda_tile", features.probed_cuda_tile);
  add_bool("cuda_tile", features.cuda_tile);
  add_bool("has_pinned_memory_ext", features.has_pinned_memory_ext);
  add_bool("has_tex_compress_ext", features.has_tex_compress_ext);
  add_bool("has_cuda_graph_ext", features.has_cuda_graph_ext);

  add_bool("dstorage_upload", features.dstorage_upload);
  add_bool("dstorage_download", features.dstorage_download);
  add_bool("dstorage_host_allocation", features.dstorage_host_allocation);
  add_bool("dstorage_upload_host_staged_io",
           features.dstorage_upload_host_staged_io);
  add_bool("dstorage_zero_copy_host_download",
           features.dstorage_zero_copy_host_download);
  add_bool("dstorage_external_host_download",
           features.dstorage_external_host_download);
  add_bool("dstorage_sparse_download", features.dstorage_sparse_download);
  add_bool("dstorage_multi_subresource",
           features.dstorage_multi_subresource);
  add_bool("dstorage_multi_subresource_download",
           features.dstorage_multi_subresource_download);
  add_u32("dstorage_preferred_texture_row_pitch",
          features.dstorage_preferred_texture_row_pitch);
  add_u32("dstorage_host_memory_alignment",
          features.dstorage_host_memory_alignment);
  add_u32("dstorage_upload_file_offset_alignment",
          features.dstorage_upload_file_offset_alignment);
  add_u32("dstorage_download_device_offset_alignment",
          features.dstorage_download_device_offset_alignment);
  return out;
}

DeviceFeatureSet
query_device_features(luisa::compute::Device &device,
                      const DeviceFeatureOverrides &overrides) noexcept {
  DeviceFeatureProbeInputs inputs{};
  if (device) {
    inputs.cuda_caps =
        device.query<luisa::compute::CudaCapabilities>();
    inputs.execution_policy = detail::execution_policy(device);
    inputs.warp_size = device.compute_warp_size();
    if (auto *pdl =
            device.extension<luisa::compute::CUDAPdlStreamExt>()) {
      inputs.has_pdl_ext = true;
      inputs.pdl_supported = pdl->pdl_supported();
    }
    if (auto *graph = device.extension<luisa::compute::CudaGraphExt>()) {
      inputs.has_cuda_graph_ext = true;
      const auto caps = graph->capabilities();
      inputs.graph_recapture_supported = caps.recapture;
      inputs.graph_node_params_supported = caps.node_params;
      inputs.graph_host_func_sync_mode_supported = caps.host_func_sync_mode;
    }
    inputs.has_pinned_memory_ext =
        device.extension<luisa::compute::PinnedMemoryExt>() != nullptr;
    inputs.has_tex_compress_ext =
        device.extension<luisa::compute::TexCompressExt>() != nullptr;
    inputs.dstorage_caps = device.query_dstorage_capabilities();
  }
  return resolve_device_features(inputs, overrides);
}

const DeviceFeatureSet &active_device_features() noexcept {
  return g_active_device_features != nullptr
             ? *g_active_device_features
             : default_device_features();
}

ScopedDeviceFeaturesGuard::ScopedDeviceFeaturesGuard(
    const DeviceFeatureSet &features) noexcept
    : _previous{g_active_device_features} {
  g_active_device_features = &features;
}

ScopedDeviceFeaturesGuard::~ScopedDeviceFeaturesGuard() noexcept {
  g_active_device_features = _previous;
}

void assert_cuda_only_feature_allowed(
    bool feature_flag, const char *feature_name) noexcept {
  if (feature_flag) {
    return;
  }
  LUISA_ERROR_WITH_LOCATION(
      "Psycles attempted to record CUDA-only feature '{}' while "
      "DeviceFeatureSet reports it disabled.",
      feature_name != nullptr ? feature_name : "<unnamed>");
}

bool try_append_cuda_write_u32_slots(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    luisa::span<const CounterWriteSlot> slots) noexcept {
  if (!features.stream_mem_op || !features.stream_mem_op_atomic ||
      slots.empty()) {
    return false;
  }
  assert_cuda_only_feature_allowed(features.probed_stream_mem_op,
                                   "stream_mem_op");
  using Op = luisa::compute::CUDAStreamMemOpCommand::Op;
  using Entry = luisa::compute::CUDAStreamMemOpCommand::Entry;
  luisa::vector<Entry> entries;
  entries.reserve(slots.size());
  for (const auto &slot : slots) {
    entries.emplace_back(Entry{.op = Op::WRITE_VALUE_32,
                               .buffer_handle = slot.buffer_handle,
                               .byte_offset = slot.byte_offset,
                               .value = static_cast<std::uint64_t>(slot.value),
                               .flags = 0u});
  }
  cmdlist << luisa::make_unique<luisa::compute::CUDAStreamMemOpCommand>(
      std::move(entries));
  return true;
}

bool try_append_cuda_write_u32_slot(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    std::uint64_t buffer_handle,
    std::size_t byte_offset,
    std::uint32_t value) noexcept {
  const CounterWriteSlot slot{buffer_handle, byte_offset, value};
  return try_append_cuda_write_u32_slots(cmdlist, features,
                                         luisa::span{&slot, 1u});
}

bool try_append_cuda_atomic_add_u32(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    luisa::span<const CounterWriteSlot> additions) noexcept {
  if (!features.stream_mem_op || !features.stream_mem_op_atomic ||
      additions.empty()) {
    return false;
  }
  assert_cuda_only_feature_allowed(features.probed_stream_mem_op_atomic,
                                   "stream_mem_op_atomic");
  using Op = luisa::compute::CUDAStreamMemOpCommand::Op;
  using Entry = luisa::compute::CUDAStreamMemOpCommand::Entry;
  luisa::vector<Entry> entries;
  entries.reserve(additions.size());
  for (const auto &addition : additions) {
    entries.emplace_back(
        Entry{.op = Op::ATOMIC_REDUCTION_ADD_32,
              .buffer_handle = addition.buffer_handle,
              .byte_offset = addition.byte_offset,
              .value = static_cast<std::uint64_t>(addition.value),
              .flags = 0u});
  }
  cmdlist << luisa::make_unique<luisa::compute::CUDAStreamMemOpCommand>(
      std::move(entries));
  return true;
}

bool try_append_cuda_atomic_add_u32(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    std::uint64_t buffer_handle,
    std::size_t byte_offset,
    std::uint32_t value) noexcept {
  const CounterWriteSlot addition{buffer_handle, byte_offset, value};
  return try_append_cuda_atomic_add_u32(cmdlist, features,
                                        luisa::span{&addition, 1u});
}

} // namespace psycles::luisa_backend
