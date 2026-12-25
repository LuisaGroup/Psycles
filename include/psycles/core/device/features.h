/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdint>

namespace psycles::core::device {

// Resolved capability set computed once per scene/session and read by every
// host/JIT branch. `probed_*` records what the runtime probes reported;
// the unprefixed booleans are the active policy (`probed && enabled`).
struct FeatureSet {
  // Raw tier/probe telemetry.
  std::uint32_t compute_capability{0u};
  std::int32_t driver_version{0};
  std::int32_t nvrtc_version{0};
  std::uint32_t warp_size{1u};
  std::uint32_t locality_domains{0u};
  std::uint32_t max_oversized_shared_memory_per_block{0u};
  bool is_gpu:1{false};
  bool is_cpu:1{false};
  bool is_vector_cpu:1{false};

  // Probed capability bits.
  bool probed_shader_sin_2pi:1{false};
  bool probed_elect_sync:1{false};
  bool probed_prefetch_l2:1{false};
  bool probed_set_max_nreg:1{false};
  bool probed_pdl:1{false};
  bool probed_cluster_launch:1{false};
  bool probed_portable_cluster_size_mode:1{false};
  bool probed_shared_memory_mode:1{false};
  bool probed_stream_mem_op:1{false};
  bool probed_stream_mem_op_atomic:1{false};
  bool probed_memcpy_attributes:1{false};
  bool probed_graph_recapture:1{false};
  bool probed_graph_node_params:1{false};
  bool probed_graph_host_func_sync_mode:1{false};
  bool probed_green_context:1{false};
  bool probed_cig_d3d12:1{false};
  bool probed_cig_vulkan:1{false};
  bool probed_cuda_tile:1{false};
  bool has_pinned_memory_ext:1{false};
  bool has_tex_compress_ext:1{false};
  bool has_cuda_graph_ext:1{false};

  // Resolved active policy bits (`probed && enabled_by_policy`).
  bool shader_sin_2pi:1{false};
  bool elect_sync:1{false};
  bool prefetch_l2:1{false};
  bool set_max_nreg:1{false};
  bool pdl:1{false};
  bool cluster_launch:1{false};
  bool portable_cluster_size_mode:1{false};
  bool shared_memory_mode:1{false};
  bool stream_mem_op:1{false};
  bool stream_mem_op_atomic:1{false};
  bool memcpy_attributes:1{false};
  bool graph_recapture:1{false};
  bool graph_node_params:1{false};
  bool graph_host_func_sync_mode:1{false};
  bool green_context:1{false};
  bool cuda_tile:1{false};

  // DirectStorage runtime capabilities (psycles_plans/dstorage.md section 5.1).
  bool dstorage_upload:1{false};
  bool dstorage_download:1{false};
  bool dstorage_host_allocation:1{false};
  bool dstorage_upload_host_staged_io:1{false};
  bool dstorage_zero_copy_host_download:1{false};
  bool dstorage_external_host_download:1{false};
  bool dstorage_sparse_download:1{false};
  bool dstorage_multi_subresource:1{false};
  bool dstorage_multi_subresource_download:1{false};
  std::uint32_t dstorage_preferred_texture_row_pitch{1u};
  std::uint32_t dstorage_host_memory_alignment{1u};
  std::uint32_t dstorage_upload_file_offset_alignment{1u};
  std::uint32_t dstorage_download_device_offset_alignment{1u};
};

} // namespace psycles::core::device
