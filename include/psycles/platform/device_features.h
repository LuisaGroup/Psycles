/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/platform/device_features.h> through the Psycles::luisa target."
#endif

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include <luisa/core/stl/memory.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/cuda_capabilities.h>
#include <luisa/runtime/rhi/dstorage.h>

#include <psycles/platform/device_execution.h>

namespace luisa::compute {
class CommandList;
} // namespace luisa::compute

namespace psycles::luisa_backend {

// Tri-state user tuning override for A/B experiments. `Auto` enables a feature
// whenever the runtime capability probe reports it; `Off` keeps the portable
// fallback path even on capable hardware; `On` records the explicit request but
// never overrides an unsupported hardware/backend probe: a high-tier path only
// activates when it is both requested and probed supported
// (psycles_plans/fallback_plan.md section 6.3 rule 2).
enum class FeatureToggle : std::uint8_t {
  Auto = 0,
  Off = 1,
  On = 2,
};

// Host-side tuning overrides for the Plan 2A CUDA-only host branches. All
// toggles default to `Off` (opt-in until each feature passes its parity and
// benchmark gates), so the default behavior is unchanged.
struct DeviceFeatureOverrides {
  FeatureToggle shader_sin_2pi{FeatureToggle::Off};
  FeatureToggle prefetch_l2{FeatureToggle::Off};
  FeatureToggle stream_mem_op_atomic{FeatureToggle::Off};
  FeatureToggle memcpy_attributes{FeatureToggle::Off};
  FeatureToggle graph_recapture{FeatureToggle::Off};
  FeatureToggle cluster_launch{FeatureToggle::Off};
  FeatureToggle cuda_tile{FeatureToggle::Off};
  FeatureToggle green_context{FeatureToggle::Off};
  // Diagnostics: log the resolved DeviceFeatureSet at scene/session init.
  bool print_device_features:1{false};
};

// Pure host probe inputs. Separated from the live `Device` so synthetic tier
// matrices (old driver / old arch / non-CUDA / upload-only DStorage) can be
// unit-tested without hardware.
struct DeviceFeatureProbeInputs {
  luisa::optional<luisa::compute::CudaCapabilities> cuda_caps;
  detail::ExecutionPolicy execution_policy{};
  std::uint32_t warp_size{1u};
  bool has_pdl_ext:1{false};
  bool pdl_supported:1{false};
  bool has_cuda_graph_ext:1{false};
  bool graph_recapture_supported:1{false};
  bool graph_node_params_supported:1{false};
  bool graph_host_func_sync_mode_supported:1{false};
  bool has_pinned_memory_ext:1{false};
  bool has_tex_compress_ext:1{false};
  luisa::compute::DStorageCapabilities dstorage_caps{};
};

// Resolved capability set computed once per scene/session and read by every
// host/JIT branch. `probed_*` records what the runtime probes reported;
// the unprefixed booleans are the active policy (`probed && enabled`).
struct DeviceFeatureSet {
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

// Human-readable single-line capability dump for PSYCLES_PRINT_DEVICE_FEATURES
// and test logs. `backend_label` is a diagnostic label only; callers must
// never branch on it.
[[nodiscard]] std::string
format_device_features(const DeviceFeatureSet &features,
                       std::string_view backend_label = {});

// Pure host resolver: applies the probe results and tuning overrides to the
// conservative fallback policy. Safe to call without any graphics device.
[[nodiscard]] DeviceFeatureSet
resolve_device_features(
    const DeviceFeatureProbeInputs &inputs,
    const DeviceFeatureOverrides &overrides = {}) noexcept;

// Live device probe: collects CudaCapabilities, execution policy, warp size,
// extension capabilities and DirectStorage capabilities from `device` and
// resolves them. Branches only on capability probes, never on backend names.
[[nodiscard]] DeviceFeatureSet
query_device_features(luisa::compute::Device &device,
                      const DeviceFeatureOverrides &overrides = {}) noexcept;

// Thread-local active feature set installed while recording a kernel. Before
// any guard is entered, the conservative default (every optional feature off)
// is returned.
[[nodiscard]] const DeviceFeatureSet &active_device_features() noexcept;

class ScopedDeviceFeaturesGuard final {
private:
  const DeviceFeatureSet *_previous{nullptr};

public:
  explicit ScopedDeviceFeaturesGuard(const DeviceFeatureSet &features) noexcept;
  ~ScopedDeviceFeaturesGuard() noexcept;
  ScopedDeviceFeaturesGuard(const ScopedDeviceFeaturesGuard &) = delete;
  ScopedDeviceFeaturesGuard &
  operator=(const ScopedDeviceFeaturesGuard &) = delete;
};

// Double protection in front of Luisa's compile-time `unsupported(...)` stubs:
// recording a CUDA-only operation while its feature flag is false fails
// loudly instead of silently emitting a command another backend would reject.
void assert_cuda_only_feature_allowed(bool feature_flag,
                                      const char *feature_name) noexcept;

// One 32-bit counter state transition for the CUDA 13.5 batched stream memory
// operations (`CUDAStreamMemOpCommand`). `buffer_handle` is a recording-device
// buffer handle and `byte_offset` is the byte offset inside that buffer.
struct CounterWriteSlot {
  std::uint64_t buffer_handle;
  std::size_t byte_offset;
  std::uint32_t value;
};

// Host-branch replacement for tiny 1-thread counter-clear kernels. When
// `features.stream_mem_op_atomic` is enabled the batch of `WRITE_VALUE_32`
// entries is appended to `cmdlist` and `true` is returned; otherwise nothing is
// recorded and `false` is returned so the caller emits its existing tiny clear
// kernel. Inactive features never append a CUDA-only command on any backend.
[[nodiscard]] bool try_append_cuda_write_u32_slots(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    luisa::span<const CounterWriteSlot> slots) noexcept;

// Single-slot convenience wrapper around `try_append_cuda_write_u32_slots`.
[[nodiscard]] bool try_append_cuda_write_u32_slot(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    std::uint64_t buffer_handle,
    std::size_t byte_offset,
    std::uint32_t value) noexcept;

// 32-bit atomic ADD stream memory reductions
// (`CU_STREAM_MEM_OP_ATOMIC_REDUCTION`, CUDA 13.5). Requires the atomic
// reduction device capability; falls back (`false`) without appending anything.
[[nodiscard]] bool try_append_cuda_atomic_add_u32(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    luisa::span<const CounterWriteSlot> additions) noexcept;

[[nodiscard]] bool try_append_cuda_atomic_add_u32(
    luisa::compute::CommandList &cmdlist,
    const DeviceFeatureSet &features,
    std::uint64_t buffer_handle,
    std::size_t byte_offset,
    std::uint32_t value) noexcept;

} // namespace psycles::luisa_backend
