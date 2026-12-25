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

#include <psycles/core/device/features.h>
#include <psycles/platform/device_execution.h>
#include <psycles/platform/device_options.h>

namespace luisa::compute {
class CommandList;
} // namespace luisa::compute

namespace psycles::platform {

// Pure host probe inputs. Separated from the live `Device` so synthetic tier
// matrices (old driver / old arch / non-CUDA / upload-only DStorage) can be
// unit-tested without hardware.
struct DeviceFeatureProbeInputs {
  luisa::optional<luisa::compute::CudaCapabilities> cuda_caps;
  ExecutionPolicy execution_policy{};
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

// Human-readable single-line capability dump for PSYCLES_PRINT_DEVICE_FEATURES
// and test logs. `backend_label` is a diagnostic label only; callers must
// never branch on it.
[[nodiscard]] std::string
format_device_features(const core::device::FeatureSet &features,
                       std::string_view backend_label = {});

// Pure host resolver: applies the probe results and tuning overrides to the
// conservative fallback policy. Safe to call without any graphics device.
[[nodiscard]] core::device::FeatureSet
resolve_device_features(
    const DeviceFeatureProbeInputs &inputs,
    const DeviceFeatureOverrides &overrides = {}) noexcept;

// Live device probe: collects CudaCapabilities, execution policy, warp size,
// extension capabilities and DirectStorage capabilities from `device` and
// resolves them. Branches only on capability probes, never on backend names.
[[nodiscard]] core::device::FeatureSet
query_device_features(luisa::compute::Device &device,
                      const DeviceFeatureOverrides &overrides = {}) noexcept;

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
    const core::device::FeatureSet &features,
    luisa::span<const CounterWriteSlot> slots) noexcept;

// Single-slot convenience wrapper around `try_append_cuda_write_u32_slots`.
[[nodiscard]] bool try_append_cuda_write_u32_slot(
    luisa::compute::CommandList &cmdlist,
    const core::device::FeatureSet &features,
    std::uint64_t buffer_handle,
    std::size_t byte_offset,
    std::uint32_t value) noexcept;

// 32-bit atomic ADD stream memory reductions
// (`CU_STREAM_MEM_OP_ATOMIC_REDUCTION`, CUDA 13.5). Requires the atomic
// reduction device capability; falls back (`false`) without appending anything.
[[nodiscard]] bool try_append_cuda_atomic_add_u32(
    luisa::compute::CommandList &cmdlist,
    const core::device::FeatureSet &features,
    luisa::span<const CounterWriteSlot> additions) noexcept;

[[nodiscard]] bool try_append_cuda_atomic_add_u32(
    luisa::compute::CommandList &cmdlist,
    const core::device::FeatureSet &features,
    std::uint64_t buffer_handle,
    std::size_t byte_offset,
    std::uint32_t value) noexcept;

} // namespace psycles::platform
