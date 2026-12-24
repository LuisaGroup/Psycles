/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

// Plan 2A device-feature probing tests.
//
//  1. Synthetic tier matrix over `resolve_device_features` (no hardware
//     needed): non-CUDA dx/vk, upload-only Metal-like, fallback/SIMD, CUDA
//     sm_80/89, sm_90, sm_107, sm_120/121 per-attribute probes, old drivers
//     13.0 and 11.8, and extension-capability conjunctions.
//  2. `format_device_features` and conservative `RenderTuningConfig` defaults.
//  3. `RecordingScope` nested save/restore.
//  4. Live `query_device_features(device)` on the backend passed as argv[1].
//
// Run with: test_luisa_device_features cuda | dx | vk

#include <psycles/platform/cost_model.h>
#include <psycles/platform/recording.h>
#include <memory>
#include <psycles/platform/device_features.h>
#include <psycles/render/schedule/engine_config.h>

#include <luisa/runtime/command_list.h>
#include <luisa/runtime/context.h>
#include <luisa/runtime/device.h>
#include <luisa/runtime/rhi/cuda_capabilities.h>
#include <luisa/runtime/rhi/device_execution_info.h>

#include <cstdint>
#include <exception>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>

namespace {

using namespace psycles::render;

void expect(bool condition, const std::string &message) {
  if (!condition) {
    throw std::runtime_error{message};
  }
}

[[nodiscard]] psycles::platform::ExecutionPolicy make_gpu_policy(std::uint32_t warp_size) {
  psycles::platform::ExecutionPolicy policy{};
  policy.properties.model = luisa::compute::DeviceExecutionInfo::Model::GPU;
  policy.width = warp_size;
  return policy;
}

[[nodiscard]] psycles::platform::ExecutionPolicy make_cpu_policy(bool vector_cpu,
                                                      std::uint32_t width) {
  psycles::platform::ExecutionPolicy policy{};
  policy.properties.model =
      vector_cpu ? luisa::compute::DeviceExecutionInfo::Model::VECTOR_CPU
                 : luisa::compute::DeviceExecutionInfo::Model::SCALAR_CPU;
  policy.width = width;
  return policy;
}

[[nodiscard]] psycles::platform::DeviceFeatureOverrides all_on_overrides() {
  psycles::platform::DeviceFeatureOverrides overrides{};
  overrides.shader_sin_2pi = psycles::platform::FeatureToggle::On;
  overrides.prefetch_l2 = psycles::platform::FeatureToggle::On;
  overrides.stream_mem_op_atomic = psycles::platform::FeatureToggle::On;
  overrides.memcpy_attributes = psycles::platform::FeatureToggle::On;
  overrides.graph_recapture = psycles::platform::FeatureToggle::On;
  overrides.cluster_launch = psycles::platform::FeatureToggle::On;
  overrides.cuda_tile = psycles::platform::FeatureToggle::On;
  overrides.green_context = psycles::platform::FeatureToggle::On;
  return overrides;
}

[[nodiscard]] psycles::platform::DeviceFeatureOverrides all_auto_overrides() {
  psycles::platform::DeviceFeatureOverrides overrides{};
  overrides.shader_sin_2pi = psycles::platform::FeatureToggle::Auto;
  overrides.prefetch_l2 = psycles::platform::FeatureToggle::Auto;
  overrides.stream_mem_op_atomic = psycles::platform::FeatureToggle::Auto;
  overrides.memcpy_attributes = psycles::platform::FeatureToggle::Auto;
  overrides.graph_recapture = psycles::platform::FeatureToggle::Auto;
  overrides.cluster_launch = psycles::platform::FeatureToggle::Auto;
  overrides.cuda_tile = psycles::platform::FeatureToggle::Auto;
  overrides.green_context = psycles::platform::FeatureToggle::Auto;
  return overrides;
}

void expect_all_cuda_bits_false(const psycles::platform::DeviceFeatureSet &f,
                                const std::string &label) {
  expect(!f.probed_shader_sin_2pi && !f.shader_sin_2pi,
         label + ": shader_sin_2pi must be false");
  expect(!f.probed_elect_sync && !f.elect_sync,
         label + ": elect_sync must be false");
  expect(!f.probed_prefetch_l2 && !f.prefetch_l2,
         label + ": prefetch_l2 must be false");
  expect(!f.probed_set_max_nreg && !f.set_max_nreg,
         label + ": set_max_nreg must be false");
  expect(!f.probed_pdl && !f.pdl, label + ": pdl must be false");
  expect(!f.probed_cluster_launch && !f.cluster_launch,
         label + ": cluster_launch must be false");
  expect(!f.probed_portable_cluster_size_mode &&
             !f.portable_cluster_size_mode,
         label + ": portable_cluster_size_mode must be false");
  expect(!f.probed_shared_memory_mode && !f.shared_memory_mode,
         label + ": shared_memory_mode must be false");
  expect(!f.probed_stream_mem_op && !f.stream_mem_op,
         label + ": stream_mem_op must be false");
  expect(!f.probed_stream_mem_op_atomic && !f.stream_mem_op_atomic,
         label + ": stream_mem_op_atomic must be false");
  expect(!f.probed_memcpy_attributes && !f.memcpy_attributes,
         label + ": memcpy_attributes must be false");
  expect(!f.probed_graph_recapture && !f.graph_recapture,
         label + ": graph_recapture must be false");
  expect(!f.probed_graph_node_params && !f.graph_node_params,
         label + ": graph_node_params must be false");
  expect(!f.probed_graph_host_func_sync_mode && !f.graph_host_func_sync_mode,
         label + ": graph_host_func_sync_mode must be false");
  expect(!f.probed_green_context && !f.green_context,
         label + ": green_context must be false");
  expect(!f.probed_cig_d3d12, label + ": probed_cig_d3d12 must be false");
  expect(!f.probed_cig_vulkan, label + ": probed_cig_vulkan must be false");
  expect(!f.probed_cuda_tile && !f.cuda_tile,
         label + ": cuda_tile must be false");
}

struct CudaTierProbeOptions {
  std::uint32_t compute_capability{0u};
  std::int32_t driver_version{0};
  std::int32_t nvrtc_version{0};
  std::int32_t toolkit_version{13050};
  std::uint32_t locality_domain_count{1u};
  std::uint32_t max_oversized_shared_memory_per_block{0u};
  bool atomic_reduction_supported{false};
  bool green_context_available{false};
  bool cig_d3d12_supported{false};
  bool cig_vulkan_supported{false};
  bool attach_pdl_ext{true};
  bool attach_graph_ext{true};
};

[[nodiscard]] psycles::platform::DeviceFeatureProbeInputs
make_cuda_inputs(const CudaTierProbeOptions &options) {
  luisa::compute::CudaCapabilityProbeInputs probe{};
  probe.compute_capability = options.compute_capability;
  probe.driver_version = options.driver_version;
  probe.nvrtc_version = options.nvrtc_version;
  probe.cuda_version = options.toolkit_version;
  probe.locality_domain_count = options.locality_domain_count;
  probe.max_oversized_shared_memory_per_block =
      options.max_oversized_shared_memory_per_block;
  probe.atomic_reduction_supported = options.atomic_reduction_supported;
  probe.green_context_available = options.green_context_available;
  probe.cig_d3d12_supported = options.cig_d3d12_supported;
  probe.cig_vulkan_supported = options.cig_vulkan_supported;
  const auto caps = luisa::compute::derive_cuda_capabilities(probe);

  psycles::platform::DeviceFeatureProbeInputs inputs{};
  inputs.cuda_caps = caps;
  inputs.execution_policy = make_gpu_policy(32u);
  inputs.warp_size = 32u;
  inputs.has_pdl_ext = options.attach_pdl_ext;
  inputs.pdl_supported = options.attach_pdl_ext && caps.pdl;
  inputs.has_cuda_graph_ext = options.attach_graph_ext;
  inputs.graph_recapture_supported =
      options.attach_graph_ext && caps.graph_recapture;
  inputs.graph_node_params_supported =
      options.attach_graph_ext && caps.graph_node_params;
  inputs.graph_host_func_sync_mode_supported =
      options.attach_graph_ext && caps.graph_host_func_sync_mode;
  inputs.has_pinned_memory_ext = true;
  inputs.has_tex_compress_ext = true;
  return inputs;
}

void expect_toggle_features_match_probed(const psycles::platform::DeviceFeatureSet &f,
                                         const std::string &label) {
  expect(f.shader_sin_2pi == f.probed_shader_sin_2pi,
         label + ": shader_sin_2pi must follow probe when enabled");
  expect(f.prefetch_l2 == f.probed_prefetch_l2,
         label + ": prefetch_l2 must follow probe when enabled");
  expect(f.stream_mem_op_atomic == f.probed_stream_mem_op_atomic,
         label + ": stream_mem_op_atomic must follow probe when enabled");
  expect(f.memcpy_attributes == f.probed_memcpy_attributes,
         label + ": memcpy_attributes must follow probe when enabled");
  expect(f.graph_recapture == f.probed_graph_recapture,
         label + ": graph_recapture must follow probe when enabled");
  expect(f.cluster_launch == f.probed_cluster_launch,
         label + ": cluster_launch must follow probe when enabled");
  expect(f.cuda_tile == f.probed_cuda_tile,
         label + ": cuda_tile must follow probe when enabled");
  expect(f.green_context == f.probed_green_context,
         label + ": green_context must follow probe when enabled");
}

void expect_always_on_features_match_probed(const psycles::platform::DeviceFeatureSet &f,
                                            const std::string &label) {
  expect(f.elect_sync == f.probed_elect_sync,
         label + ": elect_sync must follow probe");
  expect(f.set_max_nreg == f.probed_set_max_nreg,
         label + ": set_max_nreg must follow probe");
  expect(f.pdl == f.probed_pdl, label + ": pdl must follow probe");
  expect(f.portable_cluster_size_mode == f.probed_portable_cluster_size_mode,
         label + ": portable_cluster_size_mode must follow probe");
  expect(f.shared_memory_mode == f.probed_shared_memory_mode,
         label + ": shared_memory_mode must follow probe");
  expect(f.stream_mem_op == f.probed_stream_mem_op,
         label + ": stream_mem_op must follow probe");
  expect(f.graph_node_params == f.probed_graph_node_params,
         label + ": graph_node_params must follow probe");
  expect(f.graph_host_func_sync_mode == f.probed_graph_host_func_sync_mode,
         label + ": graph_host_func_sync_mode must follow probe");
}

void test_non_cuda_dx_vk() {
  psycles::platform::DeviceFeatureProbeInputs in{};
  in.execution_policy = make_gpu_policy(32u);
  in.warp_size = 32u;
  in.has_pinned_memory_ext = true;
  in.has_tex_compress_ext = true;
  in.dstorage_caps.supports_upload = true;
  in.dstorage_caps.supports_download = true;
  in.dstorage_caps.supports_host_allocation = true;
  in.dstorage_caps.supports_upload_host_staged_io = false;
  in.dstorage_caps.supports_zero_copy_host_download = true;
  in.dstorage_caps.supports_external_host_download = true;
  in.dstorage_caps.supports_sparse_download = true;
  in.dstorage_caps.supports_multi_subresource = true;
  in.dstorage_caps.supports_multi_subresource_download = true;
  in.dstorage_caps.preferred_texture_row_pitch = 256u;
  in.dstorage_caps.host_memory_alignment = 4096u;
  in.dstorage_caps.upload_file_offset_alignment = 1u;
  in.dstorage_caps.download_device_offset_alignment = 1u;

  const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
  expect_all_cuda_bits_false(features, "dx/vk");
  expect(features.compute_capability == 0u, "dx/vk: cc must be 0");
  expect(features.driver_version == 0, "dx/vk: driver must be 0");
  expect(features.nvrtc_version == 0, "dx/vk: nvrtc must be 0");
  expect(features.warp_size == 32u, "dx/vk: warp size must be preserved");
  expect(features.is_gpu && !features.is_cpu && !features.is_vector_cpu,
         "dx/vk: execution policy telemetry");
  expect(features.has_pinned_memory_ext && features.has_tex_compress_ext,
         "dx/vk: extension presence flags");
  expect(!features.has_cuda_graph_ext,
         "dx/vk: CudaGraphExt must not be reported");
  expect(features.dstorage_upload, "dx/vk: dstorage_upload");
  expect(features.dstorage_download, "dx/vk: dstorage_download");
  expect(features.dstorage_host_allocation,
         "dx/vk: dstorage_host_allocation");
  expect(!features.dstorage_upload_host_staged_io,
         "dx/vk: dstorage_upload_host_staged_io");
  expect(features.dstorage_zero_copy_host_download,
         "dx/vk: dstorage_zero_copy_host_download");
  expect(features.dstorage_external_host_download,
         "dx/vk: dstorage_external_host_download");
  expect(features.dstorage_sparse_download,
         "dx/vk: dstorage_sparse_download");
  expect(features.dstorage_multi_subresource,
         "dx/vk: dstorage_multi_subresource");
  expect(features.dstorage_multi_subresource_download,
         "dx/vk: dstorage_multi_subresource_download");
  expect(features.dstorage_preferred_texture_row_pitch == 256u,
         "dx/vk: preferred_texture_row_pitch");
  expect(features.dstorage_host_memory_alignment == 4096u,
         "dx/vk: host_memory_alignment");
  expect(features.dstorage_upload_file_offset_alignment == 1u,
         "dx/vk: upload_file_offset_alignment");
  expect(features.dstorage_download_device_offset_alignment == 1u,
         "dx/vk: download_device_offset_alignment");
}

void test_non_cuda_upload_only_metal() {
  psycles::platform::DeviceFeatureProbeInputs in{};
  in.execution_policy = make_gpu_policy(32u);
  in.warp_size = 32u;
  in.has_pinned_memory_ext = true;
  in.dstorage_caps.supports_upload = true;
  in.dstorage_caps.supports_download = false;
  in.dstorage_caps.supports_host_allocation = false;

  const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
  expect_all_cuda_bits_false(features, "metal upload-only");
  expect(features.dstorage_upload,
         "metal upload-only: dstorage_upload must be true");
  expect(!features.dstorage_download,
         "metal upload-only: dstorage_download must be false");
  expect(!features.dstorage_host_allocation,
         "metal upload-only: dstorage_host_allocation must be false");
}

void test_non_cuda_fallback_simd() {
  {
    psycles::platform::DeviceFeatureProbeInputs in{};
    in.execution_policy = make_cpu_policy(false, 1u);
    in.warp_size = 1u;
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect_all_cuda_bits_false(features, "fallback");
    expect(features.is_cpu && !features.is_vector_cpu && !features.is_gpu,
           "fallback: execution policy telemetry");
    expect(features.warp_size == 1u, "fallback: warp size");
    expect(!features.dstorage_upload && !features.dstorage_download &&
               !features.dstorage_host_allocation,
           "fallback: no DStorage");
    expect(features.dstorage_preferred_texture_row_pitch == 1u &&
               features.dstorage_host_memory_alignment == 1u &&
               features.dstorage_upload_file_offset_alignment == 1u &&
               features.dstorage_download_device_offset_alignment == 1u,
           "fallback: conservative DStorage alignment defaults");
  }
  {
    psycles::platform::DeviceFeatureProbeInputs in{};
    in.execution_policy = make_cpu_policy(true, 8u);
    in.warp_size = 8u;
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect_all_cuda_bits_false(features, "simd");
    expect(features.is_cpu && features.is_vector_cpu && !features.is_gpu,
           "simd: execution policy telemetry");
    expect(features.warp_size == 8u, "simd: warp size");
  }
}

void test_cuda_sm80_sm89_tier() {
  for (const auto cc : {80u, 89u}) {
    const auto label = "cuda sm_" + std::to_string(cc);
    CudaTierProbeOptions options{};
    options.compute_capability = cc;
    options.driver_version = 13050;
    options.nvrtc_version = 130500;
    options.atomic_reduction_supported = true;
    const auto in = make_cuda_inputs(options);

    const auto off = psycles::platform::resolve_device_features(in);
    expect(off.compute_capability == cc, label + ": cc telemetry");
    expect(off.driver_version == 13050, label + ": driver telemetry");
    expect(off.nvrtc_version == 130500, label + ": nvrtc telemetry");
    expect(off.probed_shader_sin_2pi, label + ": probed shader_sin_2pi");
    expect(off.probed_prefetch_l2, label + ": probed prefetch_l2");
    expect(off.probed_stream_mem_op,
           label + ": probed stream_mem_op (driver >= 11.7)");
    expect(off.probed_stream_mem_op_atomic,
           label + ": probed stream_mem_op_atomic (driver 13.5 + attr)");
    expect(!off.probed_elect_sync, label + ": no elect_sync below sm_90");
    expect(!off.probed_cluster_launch,
           label + ": no cluster_launch below sm_90");
    expect(!off.probed_pdl, label + ": no pdl below sm_90");
    expect(!off.probed_set_max_nreg,
           label + ": no set_max_nreg below sm_90");
    expect(!off.probed_portable_cluster_size_mode,
           label + ": no portable cluster mode below sm_90");
    expect(!off.probed_cuda_tile, label + ": no cuda_tile below sm_90");
    expect(off.probed_memcpy_attributes && off.probed_shared_memory_mode,
           label + ": 13.5 runtime features");
    expect(off.probed_graph_recapture && off.probed_graph_node_params &&
               off.probed_graph_host_func_sync_mode,
           label + ": 13.5 graph capabilities");
    expect(!off.probed_green_context, label + ": green context not probed");
    expect(!off.probed_cig_d3d12 && !off.probed_cig_vulkan,
           label + ": CIG not probed");

    // Default (Off) keeps every opt-in path on the portable fallback.
    expect(!off.shader_sin_2pi && !off.prefetch_l2 &&
               !off.stream_mem_op_atomic && !off.memcpy_attributes &&
               !off.graph_recapture && !off.cluster_launch &&
               !off.cuda_tile && !off.green_context,
           label + ": default Off must not activate opt-in features");
    expect_always_on_features_match_probed(off, label + " (Off)");

    // Auto and On both activate only probed features.
    const auto auto_resolved =
        psycles::platform::resolve_device_features(in, all_auto_overrides());
    const auto on_resolved = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect_always_on_features_match_probed(auto_resolved, label + " (Auto)");
    expect_toggle_features_match_probed(auto_resolved, label + " (Auto)");
    expect_toggle_features_match_probed(on_resolved, label + " (On)");
    expect(auto_resolved.shader_sin_2pi && auto_resolved.prefetch_l2 &&
               auto_resolved.stream_mem_op_atomic &&
               auto_resolved.memcpy_attributes &&
               auto_resolved.graph_recapture,
           label + ": Auto activates probed toggle features");
    expect(!on_resolved.cluster_launch && !on_resolved.cuda_tile &&
               !on_resolved.green_context,
           label + ": On never overrides an unsupported probe");
    expect(on_resolved.shader_sin_2pi == auto_resolved.shader_sin_2pi &&
               on_resolved.prefetch_l2 == auto_resolved.prefetch_l2 &&
               on_resolved.stream_mem_op_atomic ==
                   auto_resolved.stream_mem_op_atomic &&
               on_resolved.memcpy_attributes ==
                   auto_resolved.memcpy_attributes &&
               on_resolved.graph_recapture == auto_resolved.graph_recapture,
           label + ": Auto and On agree when the probe is true");
  }
}

void test_cuda_sm90_tier() {
  CudaTierProbeOptions options{};
  options.compute_capability = 90u;
  options.driver_version = 13050;
  options.nvrtc_version = 130500;
  options.locality_domain_count = 1u;
  options.max_oversized_shared_memory_per_block = 0u;
  options.atomic_reduction_supported = true;
  const auto in = make_cuda_inputs(options);

  const auto off = psycles::platform::resolve_device_features(in);
  expect(off.locality_domains == 1u, "sm_90: locality domains telemetry");
  expect(off.max_oversized_shared_memory_per_block == 0u,
         "sm_90: no oversized shared memory");
  expect(off.probed_elect_sync && off.probed_set_max_nreg,
         "sm_90: elect_sync + set_max_nreg");
  expect(off.probed_pdl && off.probed_cluster_launch,
         "sm_90: pdl + cluster_launch");
  expect(off.probed_portable_cluster_size_mode &&
             off.probed_shared_memory_mode,
         "sm_90 + driver 13.5: portable cluster + shared memory mode");
  expect(off.probed_cuda_tile, "sm_90 + nvrtc 13.5: cuda_tile");
  expect(off.probed_stream_mem_op_atomic && off.probed_memcpy_attributes,
         "sm_90 + driver 13.5: stream atomic + memcpy attrs");
  expect(off.probed_graph_recapture && off.probed_graph_node_params &&
             off.probed_graph_host_func_sync_mode,
         "sm_90 + driver 13.5: graph capabilities");
  expect(!off.probed_green_context && !off.probed_cig_d3d12 &&
             !off.probed_cig_vulkan,
         "sm_90: unprobed green context / CIG stay false");

  // Off leaves opt-in toggles off, while non-toggle capabilities stay active.
  expect(!off.cluster_launch && !off.cuda_tile && !off.memcpy_attributes &&
             !off.graph_recapture && !off.stream_mem_op_atomic,
         "sm_90: Off keeps opt-in toggles false");
  expect(off.elect_sync && off.set_max_nreg && off.pdl &&
             off.portable_cluster_size_mode && off.shared_memory_mode &&
             off.stream_mem_op && off.graph_node_params &&
             off.graph_host_func_sync_mode,
         "sm_90: always-active probed features stay active");

  const auto on_resolved = psycles::platform::resolve_device_features(in, all_on_overrides());
  expect_toggle_features_match_probed(on_resolved, "sm_90 (On)");
  expect(on_resolved.cluster_launch && on_resolved.cuda_tile &&
             on_resolved.memcpy_attributes && on_resolved.graph_recapture,
         "sm_90: On activates probed opt-in features");
}

void test_cuda_sm107_tier() {
  CudaTierProbeOptions options{};
  options.compute_capability = 107u;
  options.driver_version = 13050;
  options.nvrtc_version = 130500;
  options.locality_domain_count = 2u;
  options.max_oversized_shared_memory_per_block = 335872u;
  options.atomic_reduction_supported = true;
  options.green_context_available = true;
  options.cig_d3d12_supported = true;
  options.cig_vulkan_supported = true;
  const auto in = make_cuda_inputs(options);

  const auto off = psycles::platform::resolve_device_features(in);
  expect(off.compute_capability == 107u, "sm_107: cc telemetry");
  expect(off.locality_domains == 2u, "sm_107: locality domains");
  expect(off.max_oversized_shared_memory_per_block == 335872u,
         "sm_107: oversized shared memory bytes");
  expect(off.probed_shader_sin_2pi && off.probed_prefetch_l2 &&
             off.probed_elect_sync && off.probed_set_max_nreg &&
             off.probed_pdl && off.probed_cluster_launch &&
             off.probed_portable_cluster_size_mode &&
             off.probed_shared_memory_mode && off.probed_stream_mem_op &&
             off.probed_stream_mem_op_atomic && off.probed_memcpy_attributes &&
             off.probed_graph_recapture && off.probed_graph_node_params &&
             off.probed_graph_host_func_sync_mode && off.probed_green_context &&
             off.probed_cig_d3d12 && off.probed_cig_vulkan &&
             off.probed_cuda_tile,
         "sm_107: every probed capability true");
  expect(!off.green_context, "sm_107: green_context still opt-in by default");

  const auto on_resolved = psycles::platform::resolve_device_features(in, all_on_overrides());
  expect_toggle_features_match_probed(on_resolved, "sm_107 (On)");
  expect(on_resolved.green_context,
         "sm_107: On activates probed green_context");
}

void test_cuda_sm120_sm121_per_attribute() {
  // sm_121 with every device attribute probe OFF: only the purely
  // version-gated runtime features light up. No family guesses.
  {
    CudaTierProbeOptions options{};
    options.compute_capability = 121u;
    options.driver_version = 13050;
    options.nvrtc_version = 130500;
    options.atomic_reduction_supported = false;
    options.green_context_available = false;
    options.cig_d3d12_supported = false;
    options.cig_vulkan_supported = false;
    const auto in = make_cuda_inputs(options);
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect(!features.probed_stream_mem_op_atomic,
           "sm_121: stream_mem_op_atomic needs atomic reduction attribute");
    expect(!features.probed_green_context &&
               !features.probed_cig_d3d12 && !features.probed_cig_vulkan,
           "sm_121: green context / CIG need device attributes");
    expect(features.probed_elect_sync && features.probed_pdl &&
               features.probed_cluster_launch &&
               features.probed_portable_cluster_size_mode &&
               features.probed_shared_memory_mode &&
               features.probed_memcpy_attributes &&
               features.probed_graph_recapture &&
               features.probed_graph_node_params &&
               features.probed_graph_host_func_sync_mode,
           "sm_121: version-gated runtime features");
    expect(features.probed_cuda_tile,
           "sm_121: cuda_tile from sm_90+ and NVRTC >= 13.4");
  }
  // sm_120 with the same attributes ON: the per-attribute probes flip.
  {
    CudaTierProbeOptions options{};
    options.compute_capability = 120u;
    options.driver_version = 13050;
    options.nvrtc_version = 130500;
    options.atomic_reduction_supported = true;
    options.green_context_available = true;
    options.cig_d3d12_supported = true;
    options.cig_vulkan_supported = false;
    const auto in = make_cuda_inputs(options);
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect(features.probed_stream_mem_op_atomic,
           "sm_120: atomic reduction attribute enables stream_mem_op_atomic");
    expect(features.probed_green_context && features.probed_cig_d3d12 &&
               !features.probed_cig_vulkan,
           "sm_120: per-attribute CIG / green-context probes");
  }
  // Old NVRTC gates the NVRTC-dependent bits even on a new arch.
  {
    CudaTierProbeOptions options{};
    options.compute_capability = 121u;
    options.driver_version = 13050;
    options.nvrtc_version = 130300;
    const auto in = make_cuda_inputs(options);
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect(!features.probed_shader_sin_2pi,
           "sm_121: sin_2pi needs NVRTC >= 13.5");
    expect(!features.probed_cuda_tile,
           "sm_121: cuda_tile needs NVRTC >= 13.4");
  }
}

void test_cuda_old_driver_13000() {
  CudaTierProbeOptions options{};
  options.compute_capability = 90u;
  options.driver_version = 13000;
  options.nvrtc_version = 130500;
  options.toolkit_version = 13050;
  options.locality_domain_count = 2u;
  options.max_oversized_shared_memory_per_block = 1000u;
  options.atomic_reduction_supported = true;
  options.green_context_available = true;
  options.cig_d3d12_supported = true;
  options.cig_vulkan_supported = true;
  const auto in = make_cuda_inputs(options);

  const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
  // All 13.5 runtime features degrade.
  expect(!features.probed_stream_mem_op_atomic,
         "driver 13.0: stream_mem_op_atomic degrades");
  expect(!features.probed_memcpy_attributes,
         "driver 13.0: memcpy_attributes degrades");
  expect(!features.probed_graph_recapture &&
             !features.probed_graph_node_params &&
             !features.probed_graph_host_func_sync_mode,
         "driver 13.0: graph 13.5 capabilities degrade");
  expect(!features.probed_shared_memory_mode,
         "driver 13.0: shared_memory_mode degrades");
  expect(!features.probed_portable_cluster_size_mode,
         "driver 13.0: portable_cluster_size_mode degrades");
  expect(!features.probed_cig_d3d12 && !features.probed_cig_vulkan,
         "driver 13.0: CIG degrades");
  expect(!features.stream_mem_op_atomic && !features.memcpy_attributes &&
             !features.graph_recapture && !features.shared_memory_mode &&
             !features.portable_cluster_size_mode,
         "driver 13.0: degraded features stay inactive even with On");
  // Version-gated device attributes from 13.5 read as unavailable.
  expect(features.locality_domains == 0u,
         "driver 13.0: locality domains unprobed");
  expect(features.max_oversized_shared_memory_per_block == 0u,
         "driver 13.0: oversized shared memory unprobed");
  // PDL only needs driver >= 12.0, green context only needs >= 12.4.
  expect(features.probed_pdl && features.pdl,
         "driver 13.0: PDL stays available above driver 12.0");
  expect(features.probed_cluster_launch && features.cluster_launch,
         "driver 13.0: cluster_launch stays available above driver 12.0");
  expect(features.probed_green_context && features.green_context,
         "driver 13.0: green context probe independent of 13.5");
  expect(features.probed_elect_sync && features.probed_set_max_nreg &&
             features.probed_cuda_tile && features.probed_shader_sin_2pi,
         "driver 13.0: arch/NVRTC features stay available");
}

void test_cuda_old_driver_11080() {
  CudaTierProbeOptions options{};
  options.compute_capability = 90u;
  options.driver_version = 11080;
  options.nvrtc_version = 130500;
  options.toolkit_version = 13050;
  options.atomic_reduction_supported = true;
  options.green_context_available = true;
  const auto in = make_cuda_inputs(options);

  const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
  expect(!features.probed_pdl && !features.pdl,
         "driver 11.8: PDL degrades");
  expect(!features.probed_cluster_launch && !features.cluster_launch,
         "driver 11.8: cluster_launch degrades");
  expect(!features.probed_portable_cluster_size_mode &&
             !features.probed_shared_memory_mode &&
             !features.probed_stream_mem_op_atomic &&
             !features.probed_memcpy_attributes &&
             !features.probed_graph_recapture &&
             !features.probed_graph_node_params &&
             !features.probed_graph_host_func_sync_mode,
         "driver 11.8: all 13.5 features degrade");
  expect(!features.probed_green_context,
         "driver 11.8: green context needs driver >= 12.4");
  expect(features.probed_stream_mem_op && features.stream_mem_op,
         "driver 11.8: stream_mem_op stays available (>= 11.7)");
  expect(features.probed_elect_sync && features.probed_set_max_nreg &&
             features.probed_cuda_tile && features.probed_shader_sin_2pi &&
             features.probed_prefetch_l2,
         "driver 11.8: arch/NVRTC features stay available");
}

void test_extension_capability_conjunctions() {
  // CudaCapabilities alone cannot activate PDL when the extension refuses it.
  {
    CudaTierProbeOptions options{};
    options.compute_capability = 90u;
    options.driver_version = 13050;
    options.nvrtc_version = 130500;
    options.attach_pdl_ext = false;
    const auto in = make_cuda_inputs(options);
    expect(in.cuda_caps.has_value() && in.cuda_caps->pdl,
           "pdl capability probe true before extension gating");
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect(!features.probed_pdl && !features.pdl,
           "missing CUDAPdlStreamExt must gate probed_pdl");
  }
  // CudaGraphExt::capabilities() disagreements gate the graph bits.
  {
    CudaTierProbeOptions options{};
    options.compute_capability = 90u;
    options.driver_version = 13050;
    options.nvrtc_version = 130500;
    options.attach_graph_ext = false;
    const auto in = make_cuda_inputs(options);
    expect(in.cuda_caps.has_value() && in.cuda_caps->graph_recapture,
           "graph capability probe true before extension gating");
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect(!features.has_cuda_graph_ext,
           "missing CudaGraphExt must be recorded");
    expect(!features.probed_graph_recapture &&
               !features.probed_graph_node_params &&
               !features.probed_graph_host_func_sync_mode,
           "missing CudaGraphExt must gate every graph bit");
    expect(features.probed_pdl && features.probed_cluster_launch,
           "missing CudaGraphExt must not affect unrelated capabilities");
  }
  // Extension present but capability false: still gated.
  {
    CudaTierProbeOptions options{};
    options.compute_capability = 90u;
    options.driver_version = 13050;
    options.nvrtc_version = 130500;
    auto in = make_cuda_inputs(options);
    in.pdl_supported = false;
    in.graph_node_params_supported = false;
    const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
    expect(!features.probed_pdl && !features.pdl,
           "pdl_supported=false must gate probed_pdl");
    expect(features.probed_graph_recapture &&
               !features.probed_graph_node_params,
           "per-attribute graph capability gating");
  }
}

void test_stream_mem_op_atomic_requires_stream_mem_op() {
  // Inconsistent synthetic probe: `stream_mem_op_atomic` is advertised even
  // though the prerequisite basic `stream_mem_op` is not. Both the resolver
  // and the host-branch command helpers must fail closed.
  psycles::platform::DeviceFeatureProbeInputs in{};
  luisa::compute::CudaCapabilities caps{};
  caps.compute_capability = 89u;
  caps.driver_version = 13050;
  caps.nvrtc_version = 13050;
  caps.stream_mem_op = false;
  caps.stream_mem_op_atomic = true;
  in.cuda_caps = caps;
  in.execution_policy = make_gpu_policy(32u);
  in.warp_size = 32u;
  in.has_pinned_memory_ext = true;
  in.has_tex_compress_ext = true;

  const auto resolved = psycles::platform::resolve_device_features(in, all_on_overrides());
  expect(!resolved.probed_stream_mem_op,
         "inconsistent probe: probed_stream_mem_op must stay false");
  expect(!resolved.stream_mem_op,
         "inconsistent probe: stream_mem_op must stay false");
  expect(!resolved.probed_stream_mem_op_atomic &&
             !resolved.stream_mem_op_atomic,
         "stream_mem_op_atomic must fail closed when stream_mem_op is "
         "unsupported");

  auto cmd = luisa::compute::CommandList::create(1u);
  const psycles::platform::CounterWriteSlot slot{1u, 0u, 42u};
  expect(!psycles::platform::try_append_cuda_write_u32_slots(cmd, resolved,
                                          luisa::span{&slot, 1u}),
         "try_append_cuda_write_u32_slots must fail closed when "
         "stream_mem_op is unsupported");
  expect(!psycles::platform::try_append_cuda_atomic_add_u32(cmd, resolved,
                                         luisa::span{&slot, 1u}),
         "try_append_cuda_atomic_add_u32 must fail closed when "
         "stream_mem_op is unsupported");

  // Defensive guard: an active atomic bit without basic stream memory ops
  // must return false instead of aborting or appending a CUDA-only command.
  psycles::platform::DeviceFeatureSet half_broken{};
  half_broken.probed_stream_mem_op = false;
  half_broken.stream_mem_op = false;
  half_broken.probed_stream_mem_op_atomic = true;
  half_broken.stream_mem_op_atomic = true;
  expect(!psycles::platform::try_append_cuda_write_u32_slots(cmd, half_broken,
                                          luisa::span{&slot, 1u}),
         "try_append_cuda_write_u32_slots must fail closed without aborting "
         "when stream_mem_op is false");
  expect(!psycles::platform::try_append_cuda_atomic_add_u32(cmd, half_broken,
                                         luisa::span{&slot, 1u}),
         "try_append_cuda_atomic_add_u32 must fail closed without aborting "
         "when stream_mem_op is false");
}

void test_format_device_features() {
  CudaTierProbeOptions options{};
  options.compute_capability = 90u;
  options.driver_version = 13050;
  options.nvrtc_version = 130500;
  options.atomic_reduction_supported = true;
  const auto in = make_cuda_inputs(options);
  const auto features = psycles::platform::resolve_device_features(in, all_on_overrides());
  const auto text = psycles::platform::format_device_features(features, "cuda");
  auto contains = [&](std::string_view needle) {
    expect(text.find(needle) != std::string::npos,
           "format_device_features missing '" + std::string{needle} +
               "': " + text);
  };
  contains("backend=cuda;");
  contains("compute_capability=90;");
  contains("driver_version=13050;");
  contains("nvrtc_version=130500;");
  contains("warp_size=32;");
  contains("is_gpu=1;");
  contains("probed_shader_sin_2pi=1;");
  contains("shader_sin_2pi=1;");
  contains("probed_elect_sync=1;");
  contains("elect_sync=1;");
  contains("probed_cluster_launch=1;");
  contains("cluster_launch=1;");
  contains("dstorage_upload=");
  expect(!text.empty() && text.back() != ';',
         "format_device_features must not have a trailing separator");

  const auto unlabeled = psycles::platform::format_device_features(psycles::platform::DeviceFeatureSet{});
  expect(unlabeled.rfind("backend=", 0) != 0,
         "empty backend label must omit the backend key");
  expect(unlabeled.find("compute_capability=0;") != std::string::npos,
         "default feature set telemetry");
  expect(unlabeled.find("shader_sin_2pi=0;") != std::string::npos,
         "default feature set active booleans");
}

void test_default_tuning_overrides() {
  const RenderTuningConfig tuning{};
  const auto &f = tuning.device_features;
  expect(f.shader_sin_2pi == psycles::platform::FeatureToggle::Off &&
             f.prefetch_l2 == psycles::platform::FeatureToggle::Off &&
             f.stream_mem_op_atomic == psycles::platform::FeatureToggle::Off &&
             f.memcpy_attributes == psycles::platform::FeatureToggle::Off &&
             f.graph_recapture == psycles::platform::FeatureToggle::Off &&
             f.cluster_launch == psycles::platform::FeatureToggle::Off &&
             f.cuda_tile == psycles::platform::FeatureToggle::Off &&
             f.green_context == psycles::platform::FeatureToggle::Off,
         "RenderTuningConfig device_features must default to Off");
  expect(!f.print_device_features,
         "RenderTuningConfig print_device_features must default false");
}

void test_scoped_guard() {
  using psycles::platform::RecordingScope;
  using psycles::render::RecordingOptions;
  expect(!RecordingScope::policy<RecordingOptions>(), "no recording policy before binding");
  using psycles::platform::record_once;
  using psycles::platform::record_variant;
  const auto &initial = psycles::platform::active_device_features();
  auto build = [] { return record_once([] {
    return std::make_shared<bool>(RecordingScope::native_sfu());
  }); };
  auto specialized = [](int n) { return record_variant(n, [n] {
    return std::make_shared<int>(n);
  }); };
  std::weak_ptr<bool> released;
  expect(build() != build(), "unscoped calls must not retain shared recordings");
  expect(!initial.shader_sin_2pi && !initial.prefetch_l2 &&
             !initial.elect_sync && initial.compute_capability == 0u,
         "active_device_features must start conservative");

  psycles::platform::DeviceFeatureSet outer{};
  outer.compute_capability = 90u;
  outer.shader_sin_2pi = true;
  psycles::platform::DeviceFeatureSet inner{};
  inner.compute_capability = 100u;
  inner.prefetch_l2 = true;
  {
    RecordingOptions policy{.closure_ssa_slots = 3u, .optional_light_passes = true};
    RecordingScope outer_guard{outer, false, policy};
    policy.optional_light_passes = false;
    const auto *snapshot = RecordingScope::policy<RecordingOptions>();
    expect(snapshot && snapshot->closure_ssa_slots == 3u && snapshot->optional_light_passes &&
               !RecordingScope::policy<int>(),
           "recording must own an immutable typed snapshot");
    auto saved = build();
    released = saved;
    expect(!*saved && saved == build(), "one portable specialization per scope");
    expect(specialized(3) == specialized(3) && specialized(3) != specialized(4),
           "cache only identical host specialization keys");
    expect(&psycles::platform::active_device_features() == &outer,
           "outer guard must install the active feature set");
    expect(psycles::platform::active_device_features().shader_sin_2pi &&
               !psycles::platform::active_device_features().prefetch_l2,
           "outer guard contents");
    {
      RecordingScope inner_guard{inner, true, policy};
      const auto *inner_options = RecordingScope::policy<RecordingOptions>();
      expect(inner_options && !inner_options->optional_light_passes,
             "nested recording must override the outer layout");
      expect(*build() && build() != saved, "inner native specialization must be independent");
      expect(&psycles::platform::active_device_features() == &inner,
             "inner guard must install the nested feature set");
      expect(psycles::platform::active_device_features().compute_capability == 100u &&
                 psycles::platform::active_device_features().prefetch_l2 &&
                 !psycles::platform::active_device_features().shader_sin_2pi,
             "inner guard contents");
    }
    expect(RecordingScope::policy<RecordingOptions>() == snapshot,
           "restore the outer recording policy");
    expect(!*build() && saved == build(), "restore the outer math mode and its recordings");
    expect(&psycles::platform::active_device_features() == &outer,
           "inner guard must restore the outer feature set");
  }
  expect(!RecordingScope::policy<RecordingOptions>(), "release the outer recording policy");
  expect(released.expired() && *build(), "scope exit must release its cache and restore defaults");
  expect(&psycles::platform::active_device_features() == &initial,
         "outer guard must restore the initial feature set");

  // Must not fire when the feature is enabled.
  psycles::platform::assert_cuda_only_feature_allowed(true, "shader_sin_2pi");
}

void test_cost_model_output(luisa::compute::Device &device) {
  using psycles::platform::CostModelScope;
  const auto output = [&]() {
    const auto opt = psycles::platform::make_cost_model_option(device, "test/filter");
    return std::string{opt.stats_file_path.data(), opt.stats_file_path.size()};
  };
#ifdef PSYCLES_COST_MODEL_ENABLE
  const std::string suffix = "/" + std::string{device.backend_name()} + "/test_filter.json";
  const auto default_path = "cost_model" + suffix;
  expect(output() == default_path, "Unexpected initial cost model output");
  {
    std::string configured{"first"};
    const CostModelScope first{configured};
    configured.clear();
    expect(output() == "first" + suffix, "Directory depended on a mutable option");
    const auto snapshot = CostModelScope::capture();
    {
      const CostModelScope second{"second"};
      bool independent = false;
      std::jthread worker{[&] {
        const bool clean = output() == default_path;
        const CostModelScope inherited{snapshot};
        independent = clean && output() == "first" + suffix;
      }};
      worker.join();
      expect(independent && output() == "second" + suffix, "Worker changed another session");
      const CostModelScope fallback{""};
      expect(output() == default_path, "An empty option inherited the last session");
    }
    expect(output() == "first" + suffix, "Nested cost model output was not restored");
  }
  expect(output() == default_path, "The engine kept a previous cost model directory");
#else
  const CostModelScope disabled{"unused"};
  expect(output().empty(), "Disabled statistics emitted a path");
#endif
}

void test_live_device(luisa::compute::Device &device,
                      const std::string &backend) {
  test_cost_model_output(device);
  const auto features = psycles::platform::query_device_features(device);
  std::cout << "DeviceFeatureSet[" << backend << "]: "
            << psycles::platform::format_device_features(features, device.backend_name())
            << std::endl;

  // DStorage fields must mirror the runtime capability probe on every backend.
  const auto caps = device.query_dstorage_capabilities();
  expect(features.dstorage_upload == caps.supports_upload,
         "live: dstorage_upload must mirror query_dstorage_capabilities");
  expect(features.dstorage_download == caps.supports_download,
         "live: dstorage_download must mirror query_dstorage_capabilities");
  expect(features.dstorage_host_allocation == caps.supports_host_allocation,
         "live: dstorage_host_allocation must mirror the probe");
  expect(features.dstorage_upload_host_staged_io ==
             caps.supports_upload_host_staged_io,
         "live: dstorage_upload_host_staged_io must mirror the probe");
  expect(features.dstorage_zero_copy_host_download ==
             caps.supports_zero_copy_host_download,
         "live: dstorage_zero_copy_host_download must mirror the probe");
  expect(features.dstorage_external_host_download ==
             caps.supports_external_host_download,
         "live: dstorage_external_host_download must mirror the probe");
  expect(features.dstorage_sparse_download == caps.supports_sparse_download,
         "live: dstorage_sparse_download must mirror the probe");
  expect(features.dstorage_multi_subresource ==
             caps.supports_multi_subresource,
         "live: dstorage_multi_subresource must mirror the probe");
  expect(features.dstorage_multi_subresource_download ==
             caps.supports_multi_subresource_download,
         "live: dstorage_multi_subresource_download must mirror the probe");

  // Overrides forced On must always resolve to the probed capability.
  const auto forced = psycles::platform::query_device_features(device, all_on_overrides());
  expect_toggle_features_match_probed(forced, "live forced On");
  expect_always_on_features_match_probed(forced, "live forced On");

  if (backend == "cuda") {
    expect(features.compute_capability == 89u,
           "cuda live: expected the sm_89 device");
    expect(features.driver_version >= 13050,
           "cuda live: driver >= 13.5");
    expect(features.nvrtc_version >= 130500,
           "cuda live: NVRTC >= 13.5");
    expect(features.probed_shader_sin_2pi,
           "cuda live: probed_shader_sin_2pi");
    expect(features.probed_prefetch_l2, "cuda live: probed_prefetch_l2");
    expect(features.probed_stream_mem_op, "cuda live: probed_stream_mem_op");
    expect(features.warp_size == 32u && features.is_gpu &&
               !features.is_cpu && !features.is_vector_cpu,
           "cuda live: execution policy telemetry");
    expect(features.has_pinned_memory_ext,
           "cuda live: PinnedMemoryExt must be present");
    expect(features.probed_pdl == (features.compute_capability >= 90u),
           "cuda live: PDL follows compute capability");
    expect(features.probed_elect_sync == (features.compute_capability >= 90u),
           "cuda live: elect.sync follows compute capability");
    expect(features.probed_cluster_launch ==
               (features.compute_capability >= 90u),
           "cuda live: cluster launch follows compute capability");
    expect(features.dstorage_upload && features.dstorage_download,
           "cuda live: DStorage upload + download");
  } else {
    expect(features.compute_capability == 0u,
           "non-CUDA live: compute capability must be 0");
    expect(features.driver_version == 0 && features.nvrtc_version == 0,
           "non-CUDA live: CUDA version telemetry must be 0");
    expect(features.locality_domains == 0u &&
               features.max_oversized_shared_memory_per_block == 0u,
           "non-CUDA live: CUDA device attributes must be 0");
    using Info = luisa::compute::DeviceExecutionInfo;
    const auto info = device.query<Info>();
    expect(info && info->model != Info::Model::UNKNOWN,
           "non-CUDA live: missing device execution model");
    const bool gpu = info->model == Info::Model::GPU;
    const bool vector_cpu = info->model == Info::Model::VECTOR_CPU;
    for (const auto *live : {&features, &forced}) {
      expect(live->is_gpu == gpu && live->is_cpu == !gpu &&
                 live->is_vector_cpu == vector_cpu &&
                 live->warp_size == device.compute_warp_size(),
             "non-CUDA live: execution policy disagrees with the device");
    }
    expect_all_cuda_bits_false(features, "non-CUDA live");
    expect_all_cuda_bits_false(forced, "non-CUDA live overrides=On");
    expect(!features.has_cuda_graph_ext,
           "non-CUDA live: CudaGraphExt must not be reported");
    if (backend == "dx" || backend == "vk") {
      expect(features.dstorage_upload,
             backend + " live: DStorage upload");
      expect(features.dstorage_download,
             backend + " live: DStorage download");
    }
  }
}

} // namespace

int main(int argc, char **argv) {
  try {
    test_non_cuda_dx_vk();
    test_non_cuda_upload_only_metal();
    test_non_cuda_fallback_simd();
    test_cuda_sm80_sm89_tier();
    test_cuda_sm90_tier();
    test_cuda_sm107_tier();
    test_cuda_sm120_sm121_per_attribute();
    test_cuda_old_driver_13000();
    test_cuda_old_driver_11080();
    test_extension_capability_conjunctions();
    test_stream_mem_op_atomic_requires_stream_mem_op();
    test_format_device_features();
    test_default_tuning_overrides();
    test_scoped_guard();

    const std::string backend = argc > 1 ? argv[1] : "dx";
    luisa::compute::Context context{argv[0]};
    auto device = context.create_device(backend);
    expect(static_cast<bool>(device),
           "live: failed to create device '" + backend + "'");
    test_live_device(device, backend);

    std::cout << "test_luisa_device_features PASS (" << backend << ")"
              << std::endl;
    return 0;
  } catch (const std::exception &error) {
    std::cerr << "test_luisa_device_features FAIL: " << error.what()
              << std::endl;
    return 1;
  }
}
