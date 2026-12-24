/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#if !defined(PSYCLES_WITH_LUISA)
#error "Include <psycles/render/schedule/engine_config.h> through a Psycles Luisa target."
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include <psycles/platform/device_features.h>
#include <psycles/platform/dstorage_support.h>

namespace psycles::render {

enum class LuisaSvmBackendMode : std::uint8_t {
  auto_select = 0u,
  bytecode_vm = 1u,
  direct_jit = 2u,
};

enum class LuisaSurfaceBucketMode : std::uint8_t {
  auto_select = 0u,
  single_bucket = 1u,
  multi_bucket = 2u,
  large_only = 3u,
  split_closures = 4u,
};

enum class LuisaVtGpuBcMode : std::uint8_t {
  auto_select = 0u,
  force_ext = 1u,
  force_dsl = 2u,
  off = 3u,
};

// Explicit engine/scheduler/JIT tuning knobs consumed strictly inside a
// LuisaPathTracerBackend and its sessions. Zero implicit process-wide
// std::getenv lookups occur during backend construction or kernel JIT.
struct RenderTuningConfig {
  // SVM translation & outlining policy.
  LuisaSvmBackendMode svm_backend{LuisaSvmBackendMode::auto_select};
  bool svm_structural_dedup{true};
  std::size_t svm_jit_max_shaders{80u};
  std::size_t svm_jit_max_weight{9000u};
  bool svm_jit_max_weight_explicit{false};
  std::optional<std::size_t> svm_outline_chunk_groups;
  std::optional<std::size_t> svm_outline_chunk_weight;
  std::size_t simd_svm_chunk_groups{2u};
  std::size_t simd_svm_chunk_weight{180u};
  bool simd_outline_bsdf{true};
  bool simd_outline_volume{true};

  // Surface bucketing & wavefront scheduling policy.
  LuisaSurfaceBucketMode surface_bucket_mode{
      LuisaSurfaceBucketMode::auto_select};
  std::uint32_t surface_bucket_max_shaders{44u};
  bool surface_post_substage{false};
  std::optional<std::uint32_t> surface_sort_min_frames;
  std::optional<std::uint32_t> shade_surface_block_size;
  std::optional<std::uint32_t> shade_surface_bucket0_block_size;
  std::optional<std::uint32_t> wavefront_execution_block_size_override;
  bool wavefront_frame_compaction{true};
  std::optional<bool> wavefront_collect_intersect;
  float wavefront_refill_ratio{0.5f};
  std::optional<std::uint32_t> wavefront_refill_threshold;
  std::optional<bool> post_closure_order;
  bool inline_constant_background{true};
  std::optional<std::uint32_t> shadow_chain_max_rounds;

  // Megakernel, SIMD, and host thread configuration.
  std::optional<std::array<std::uint32_t, 3u>> megakernel_block_size;
  bool simd_sample_parallel{false};
  std::uint32_t simd_warp_width{8u};
  bool simd_persistent_samples{false};
  std::uint32_t host_threads{0u};
  std::uint32_t shader_compile_threads{0u};

  // Backend, scene compilation, math, spectral, and delta policy.
  bool disable_shader_cache{false};
  // Historical public field name. Applies to any driver exposing pipeline optimization.
  std::optional<bool> vulkan_enable_driver_optimization;
  bool native_sfu_fast_math{true};
  bool apply_static_mesh_bvh{true};
  bool dynamic_material_parameters{false};
  std::optional<std::uint32_t> volume_shadow_max_steps;
  bool xyz3_force_collapse{false};

  // Internal virtual-texture cache tuning & profiling.
  bool vt_filtered_advance{true};
  bool vt_staging_host_cached{false};
  LuisaVtGpuBcMode vt_gpu_bc_mode{LuisaVtGpuBcMode::auto_select};
  std::string vt_profile_json_path{};
  bool vt_profile_isolate_pub{false};

  // Diagnostics & profiling outputs.
  bool dump_coroutine_frame{false};
  bool megakernel_stage_profile{false};
  bool print_render_utilization{false};
  bool svm_jit_max_shaders_explicit{false};
  std::string cost_model_dir{};

  // Plan 2A host-branch tuning overrides. Every toggle defaults to `Off`, so
  // the portable fallback path is recorded unless explicitly requested.
  platform::DeviceFeatureOverrides device_features{};

  // Plan 3 DirectStorage transport switches (default Off; explicit opt-in
  // until benchmarked per scene/backend).
  platform::DStoragePathMode film_download_dstorage{platform::DStoragePathMode::Off};
  platform::DStoragePathMode scene_upload_dstorage{platform::DStoragePathMode::Off};
  std::size_t scene_upload_dstorage_min_bytes{4ull << 20u};
};

} // namespace psycles::render
