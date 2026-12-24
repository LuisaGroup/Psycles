/* SPDX-FileCopyrightText: 2026 Psycles Contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <psycles/render/schedule/engine_config.h>
#include <psycles/platform/cost_model.h>

#include <luisa/core/logging.h>

#include <algorithm>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <string_view>

namespace psycles::render {
namespace {

[[nodiscard]] std::optional<bool> parse_env_bool(const char *name) noexcept {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return std::nullopt;
  }
  const std::string_view v{raw};
  if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" ||
      v == "no" || v == "NO") {
    return false;
  }
  if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON" ||
      v == "yes" || v == "YES") {
    return true;
  }
  return std::nullopt;
}

template <typename T>
[[nodiscard]] std::optional<T> parse_env_uint(const char *name) noexcept {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return std::nullopt;
  }
  T value{};
  const auto *end = raw + std::strlen(raw);
  const auto [ptr, ec] = std::from_chars(raw, end, value);
  if (ec != std::errc{} || ptr != end) {
    return std::nullopt;
  }
  return value;
}

// Tri-state feature toggle: `off`/`0` -> Off, `auto` -> Auto, `on`/`1` -> On.
[[nodiscard]] std::optional<platform::FeatureToggle>
parse_env_feature_toggle(const char *name) noexcept {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return std::nullopt;
  }
  const std::string_view v{raw};
  if (v == "0" || v == "false" || v == "FALSE" || v == "off" || v == "OFF" ||
      v == "no" || v == "NO") {
    return platform::FeatureToggle::Off;
  }
  if (v == "auto" || v == "AUTO" || v == "Auto") {
    return platform::FeatureToggle::Auto;
  }
  if (v == "1" || v == "true" || v == "TRUE" || v == "on" || v == "ON" ||
      v == "yes" || v == "YES") {
    return platform::FeatureToggle::On;
  }
  return std::nullopt;
}

[[nodiscard]] std::optional<float> parse_env_float(const char *name) noexcept {
  const char *raw = std::getenv(name);
  if (raw == nullptr || *raw == '\0') {
    return std::nullopt;
  }
  char *end = nullptr;
  const float value = std::strtof(raw, &end);
  if (end == raw || (end != nullptr && *end != '\0')) {
    return std::nullopt;
  }
  return value;
}

void apply_vt_and_mip_env(EngineConfig &config) noexcept {
  auto &vt = config.virtual_texture_cache;
  if (const auto v = parse_env_bool("PSYCLES_VIRTUAL_TEXTURE_CACHE")) {
    vt.enabled = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_CACHE")) {
    vt.enabled = *v;
  }
  if (const auto mb =
          parse_env_uint<std::uint64_t>("PSYCLES_VIRTUAL_TEXTURE_CACHE_MB")) {
    if (*mb > 0ull && *mb <= (UINT64_MAX >> 20u)) {
      vt.gpu_cache_budget_bytes = *mb * 1024ull * 1024ull;
    }
  }
  if (const auto mb = parse_env_uint<std::uint64_t>("PSYCLES_VT_CACHE_MB")) {
    if (*mb > 0ull && *mb <= (UINT64_MAX >> 20u)) {
      vt.gpu_cache_budget_bytes = *mb * 1024ull * 1024ull;
    }
  }
  if (const auto bytes = parse_env_uint<std::uint64_t>(
          "PSYCLES_VIRTUAL_TEXTURE_CACHE_BYTES")) {
    if (*bytes > 0ull) {
      vt.gpu_cache_budget_bytes = *bytes;
    }
  }
  if (const auto ts =
          parse_env_uint<std::uint32_t>("PSYCLES_VIRTUAL_TEXTURE_TILE_SIZE")) {
    if (valid_virtual_texture_tile_size(*ts)) {
      vt.physical_tile_size = *ts;
    }
  }
  if (const auto ts = parse_env_uint<std::uint32_t>("PSYCLES_VT_TILE_SIZE")) {
    if (valid_virtual_texture_tile_size(*ts)) {
      vt.physical_tile_size = *ts;
    }
  }
  if (const auto hmb = parse_env_uint<std::uint64_t>(
          "PSYCLES_VIRTUAL_TEXTURE_HOST_CACHE_MB")) {
    vt.host_decoded_cache_budget_bytes = *hmb * 1024ull * 1024ull;
  }
  if (const auto hmb =
          parse_env_uint<std::uint64_t>("PSYCLES_VT_HOST_CACHE_MB")) {
    vt.host_decoded_cache_budget_bytes = *hmb * 1024ull * 1024ull;
  }
  if (const auto v = parse_env_bool("PSYCLES_VIRTUAL_TEXTURE_STATS")) {
    vt.report_stats = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_STATS")) {
    vt.report_stats = *v;
  }
  auto apply_prepack_str = [&](const char *env_name) noexcept {
    if (const char *raw = std::getenv(env_name); raw != nullptr && *raw != '\0') {
      const std::string_view v{raw};
      if (v == "off" || v == "0" || v == "false" || v == "none") {
        vt.prepack_mode = VirtualTexturePrepackMode::off;
      } else if (v == "memory" || v == "mem" || v == "ram" || v == "1") {
        vt.prepack_mode = VirtualTexturePrepackMode::memory;
      } else if (v == "disk" || v == "file") {
        vt.prepack_mode = VirtualTexturePrepackMode::disk;
      }
    }
  };
  apply_prepack_str("PSYCLES_VT_PREPACK");
  apply_prepack_str("PSYCLES_VT_PREPACK_MODE");
  if (const auto pmb =
          parse_env_uint<std::uint64_t>("PSYCLES_VT_PREPACK_BUDGET_MB")) {
    vt.host_prepacked_cache_budget_bytes = *pmb * 1024ull * 1024ull;
  }
  if (const auto pmb =
          parse_env_uint<std::uint64_t>("PSYCLES_VT_PREPACK_MB")) {
    vt.host_prepacked_cache_budget_bytes = *pmb * 1024ull * 1024ull;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_PREPACK_WARM_INIT")) {
    vt.prepack_warm_on_init = *v;
  }
  if (const char *dir = std::getenv("PSYCLES_VT_PREPACK_DIR");
      dir != nullptr && *dir != '\0') {
    vt.prepack_disk_dir = dir;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_ASYNC_WORKER")) {
    vt.enable_async_worker = *v;
  }
  if (const auto slots = parse_env_uint<std::uint32_t>("PSYCLES_VT_ASYNC_SLOTS")) {
    if (*slots >= 1u && *slots <= 8u) {
      vt.async_batch_slots = *slots;
    }
  }
  if (const char *raw = std::getenv("PSYCLES_VT_COPY_QUEUE");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    if (v == "off" || v == "0" || v == "false") {
      vt.copy_queue_mode = VirtualTextureCopyQueueMode::off;
    } else if (v == "direct" || v == "1") {
      vt.copy_queue_mode = VirtualTextureCopyQueueMode::direct;
    } else if (v == "staged" || v == "stage" || v == "2") {
      vt.copy_queue_mode = VirtualTextureCopyQueueMode::staged;
    } else if (v == "staged_shader" || v == "staged-shader" ||
               v == "shader" || v == "3") {
      vt.copy_queue_mode = VirtualTextureCopyQueueMode::staged_shader;
    }
  }
  if (const char *raw = std::getenv("PSYCLES_VT_COMPRESSION");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    if (v == "off" || v == "0" || v == "false" || v == "rgba8") {
      vt.compression_mode = VirtualTextureCompressionMode::off;
    } else if (v == "auto" || v == "auto_hq" || v == "on" || v == "1" ||
               v == "true") {
      vt.compression_mode = VirtualTextureCompressionMode::auto_hq;
    } else if (v == "auto_compact" || v == "compact") {
      vt.compression_mode = VirtualTextureCompressionMode::auto_compact;
    } else if (v == "bc7") {
      vt.compression_mode = VirtualTextureCompressionMode::bc7;
    } else if (v == "bc3") {
      vt.compression_mode = VirtualTextureCompressionMode::bc3;
    } else if (v == "bc1") {
      vt.compression_mode = VirtualTextureCompressionMode::bc1;
    }
  }
  if (const char *raw = std::getenv("PSYCLES_VT_GPU_BC_QUALITY");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    if (v == "fast" || v == "FAST" || v == "low" || v == "0") {
      vt.compression_quality = VirtualTextureCompressionQuality::fast;
    } else if (v == "balanced" || v == "default" || v == "medium" ||
               v == "normal" || v == "1") {
      vt.compression_quality = VirtualTextureCompressionQuality::balanced;
    } else if (v == "high" || v == "HIGH" || v == "hq" || v == "slow" ||
               v == "2") {
      vt.compression_quality = VirtualTextureCompressionQuality::high;
    }
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_PREFLIGHT")) {
    vt.enable_preflight = *v;
  }
  if (const auto s =
          parse_env_uint<std::uint32_t>("PSYCLES_VT_PREFLIGHT_STRIDE")) {
    vt.preflight_stride = std::clamp(*s, 1u, 16u);
  }
  if (const auto b =
          parse_env_uint<std::uint32_t>("PSYCLES_VT_PREFLIGHT_BOUNCES")) {
    vt.preflight_bounces = std::clamp(*b, 0u, 2u);
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_PREFLIGHT_OVERLAP")) {
    vt.preflight_overlap_pso = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_PREFLIGHT_OVERLAP_PSO")) {
    vt.preflight_overlap_pso = *v;
  }
  auto apply_mip = [&](const char *env_name, TextureMipMode &dst) noexcept {
    if (const char *raw = std::getenv(env_name); raw != nullptr && *raw != '\0') {
      const std::string_view v{raw};
      if (v == "mip0" || v == "0" || v == "off") {
        dst = TextureMipMode::mip0;
      } else if (v == "isotropic" || v == "trilinear" || v == "mip" ||
                 v == "1") {
        dst = TextureMipMode::isotropic;
      } else if (v == "anisotropic" || v == "aniso" || v == "2") {
        dst = TextureMipMode::anisotropic;
      }
    }
  };
  apply_mip("PSYCLES_TEXTURE_MIP_MODE", vt.mip_mode);
  apply_mip("PSYCLES_VT_MIP_MODE", vt.mip_mode);
  apply_mip("PSYCLES_TEXTURE_MIP_MODE", config.direct_texture_mip_mode);
  apply_mip("PSYCLES_DIRECT_MIP_MODE", config.direct_texture_mip_mode);
  if (const char *raw = std::getenv("PSYCLES_VT_DSTORAGE");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    if (v == "off" || v == "0" || v == "false" || v == "none") {
      vt.dstorage_mode = VirtualTextureDStorageMode::off;
    } else if (v == "staging" || v == "stage" || v == "1") {
      vt.dstorage_mode = VirtualTextureDStorageMode::staging;
    } else if (v == "direct_atlas" || v == "direct-atlas" || v == "direct" ||
               v == "2") {
      vt.dstorage_mode = VirtualTextureDStorageMode::direct_atlas;
    } else if (v == "auto" || v == "auto_select" || v == "auto-select" ||
               v == "3") {
      vt.dstorage_mode = VirtualTextureDStorageMode::auto_select;
    }
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_DSTORAGE_BYPASS_OS_CACHE")) {
    vt.dstorage_bypass_os_cache = *v;
  }
}

// Match the existing SSA limits, including saturation for long positive
// decimal inputs. Malformed values leave the caller's setting intact.
void read_ssa_limit(const char *name, std::uint32_t &limit) noexcept {
  const auto *value = std::getenv(name);
  if (!value || !*value) { return; }
  std::uint32_t parsed = 0u;
  for (const auto c : std::string_view{value}) {
    if (c < '0' || c > '9') { return; }
    parsed = std::min(4u, 10u * parsed + static_cast<unsigned>(c - '0'));
  }
  limit = parsed;
}

void apply_tuning_env(RenderTuningConfig &t) noexcept {
  apply_recording_env_overrides(t.recording);

  if (const char *raw = std::getenv("PSYCLES_SVM_BACKEND");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    if (v == "bytecode" || v == "vm" || v == "bytecode_vm" ||
        v == "bytecode-vm") {
      t.svm_backend = SvmBackendMode::bytecode_vm;
    } else if (v == "jit" || v == "direct" || v == "direct_jit" ||
               v == "direct-jit") {
      t.svm_backend = SvmBackendMode::direct_jit;
    } else if (v == "auto" || v == "auto_select") {
      t.svm_backend = SvmBackendMode::auto_select;
    }
  }
  if (const char *raw = std::getenv("PSYCLES_SVM_STRUCTURAL_DEDUP");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    t.svm_structural_dedup = (v != "0" && v != "false" && v != "off");
  }
  if (const auto n =
          parse_env_uint<std::size_t>("PSYCLES_SVM_JIT_MAX_SHADERS")) {
    if (*n > 0u) {
      t.svm_jit_max_shaders = *n;
      t.svm_jit_max_shaders_explicit = true;
    }
  }
  if (const auto w =
          parse_env_uint<std::size_t>("PSYCLES_SVM_JIT_MAX_WEIGHT")) {
    if (*w > 0u) {
      t.svm_jit_max_weight = *w;
      t.svm_jit_max_weight_explicit = true;
    }
  }
  if (const auto g =
          parse_env_uint<std::size_t>("PSYCLES_SVM_OUTLINE_CHUNK_GROUPS")) {
    t.svm_outline_chunk_groups = *g;
  }
  if (const auto w =
          parse_env_uint<std::size_t>("PSYCLES_SVM_OUTLINE_CHUNK_WEIGHT")) {
    t.svm_outline_chunk_weight = *w;
  }
  if (const auto g =
          parse_env_uint<std::size_t>("PSYCLES_SIMD_SVM_CHUNK_GROUPS")) {
    t.simd_svm_chunk_groups = *g;
  }
  if (const auto w =
          parse_env_uint<std::size_t>("PSYCLES_SIMD_SVM_CHUNK_WEIGHT")) {
    t.simd_svm_chunk_weight = *w;
  }
  if (const auto v = parse_env_bool("PSYCLES_SIMD_OUTLINE_BSDF")) {
    t.simd_outline_bsdf = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_SIMD_OUTLINE_VOLUME")) {
    t.simd_outline_volume = *v;
  }
  if (const char *raw = std::getenv("PSYCLES_SURFACE_BUCKET_MODE");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    if (v == "single" || v == "1" || v == "0" || v == "off" || v == "none") {
      t.surface_bucket_mode = SurfaceBucketMode::single_bucket;
    } else if (v == "large" || v == "large_only" || v == "multi" || v == "2") {
      t.surface_bucket_mode = SurfaceBucketMode::large_only;
    } else if (v == "split" || v == "split_closures" || v == "aggressive") {
      t.surface_bucket_mode = SurfaceBucketMode::split_closures;
    } else if (v == "auto") {
      t.surface_bucket_mode = SurfaceBucketMode::auto_select;
    }
  }
  if (const auto n = parse_env_uint<std::uint32_t>(
          "PSYCLES_SURFACE_BUCKET_MAX_SHADERS")) {
    if (*n >= 8u) {
      t.surface_bucket_max_shaders = *n;
    }
  }
  if (const auto v = parse_env_bool("PSYCLES_SURFACE_POST_SUBSTAGE")) {
    t.surface_post_substage = *v;
  }
  if (const auto v =
          parse_env_uint<std::uint32_t>("PSYCLES_SURFACE_SORT_MIN_FRAMES")) {
    t.surface_sort_min_frames = *v;
  }
  if (const auto v =
          parse_env_uint<std::uint32_t>("PSYCLES_SHADE_SURFACE_BLOCK_SIZE")) {
    if (valid_execution_block_size(*v)) {
      t.shade_surface_block_size = *v;
    }
  }
  if (const auto v = parse_env_uint<std::uint32_t>(
          "PSYCLES_SHADE_SURFACE_BUCKET0_BLOCK_SIZE")) {
    if (valid_execution_block_size(*v)) {
      t.shade_surface_bucket0_block_size = *v;
    }
  }
  if (const auto v = parse_env_uint<std::uint32_t>(
          "PSYCLES_WAVEFRONT_EXECUTION_BLOCK_SIZE")) {
    if (valid_execution_block_size(*v)) {
      t.wavefront_execution_block_size_override = *v;
    }
  }
  if (const auto v = parse_env_bool("PSYCLES_WAVEFRONT_FRAME_COMPACTION")) {
    t.wavefront_frame_compaction = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_WAVEFRONT_COLLECT_INTERSECT")) {
    t.wavefront_collect_intersect = *v;
  }
  if (const auto r = parse_env_float("PSYCLES_WAVEFRONT_REFILL_RATIO")) {
    t.wavefront_refill_ratio = std::clamp(*r, 0.0f, 1.0f);
  }
  if (const auto v = parse_env_uint<std::uint32_t>(
          "PSYCLES_WAVEFRONT_REFILL_THRESHOLD")) {
    t.wavefront_refill_threshold = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_POST_CLOSURE_ORDER")) {
    t.post_closure_order = *v;
  }
  if (const auto v =
          parse_env_uint<std::uint32_t>("PSYCLES_SHADOW_CHAIN_MAX_ROUNDS")) {
    t.shadow_chain_max_rounds = *v;
  }
  if (const char *raw = std::getenv("PSYCLES_MEGAKERNEL_BLOCK_SIZE");
      raw != nullptr && *raw != '\0') {
    std::uint32_t bx = 0u, by = 0u, bz = 1u;
    const char *p1 = raw;
    char *end1 = nullptr;
    const auto v1 = std::strtoul(p1, &end1, 10);
    if (end1 != p1 && (*end1 == ',' || *end1 == 'x' || *end1 == 'X')) {
      bx = static_cast<std::uint32_t>(v1);
      const char *p2 = end1 + 1;
      char *end2 = nullptr;
      const auto v2 = std::strtoul(p2, &end2, 10);
      if (end2 != p2) {
        by = static_cast<std::uint32_t>(v2);
        if (*end2 == ',' || *end2 == 'x' || *end2 == 'X') {
          const char *p3 = end2 + 1;
          char *end3 = nullptr;
          const auto v3 = std::strtoul(p3, &end3, 10);
          if (end3 != p3 && v3 > 0ul) {
            bz = static_cast<std::uint32_t>(v3);
          }
        }
        if (bx > 0u && by > 0u && bz > 0u && bx * by * bz <= 1024u) {
          t.megakernel_block_size = std::array<std::uint32_t, 3u>{bx, by, bz};
        }
      }
    } else if (const auto sq =
                   parse_env_uint<std::uint32_t>("PSYCLES_MEGAKERNEL_BLOCK_SIZE");
               sq && *sq > 0u && *sq <= 1024u) {
      t.megakernel_block_size = std::array<std::uint32_t, 3u>{*sq, 1u, 1u};
    }
  }
  if (const auto v = parse_env_bool("PSYCLES_SIMD_SAMPLE_PARALLEL")) {
    t.simd_sample_parallel = *v;
  }
  if (const auto ww = parse_env_uint<std::uint32_t>("LUISA_SIMD_WARP_WIDTH")) {
    if (*ww > 0u) {
      t.simd_warp_width = *ww;
    }
  }
  if (const auto v = parse_env_bool("PSYCLES_SIMD_PERSISTENT_SAMPLES")) {
    t.simd_persistent_samples = *v;
  }
  if (const auto n = parse_env_uint<std::uint32_t>("PSYCLES_THREADS")) {
    t.host_threads = std::clamp<std::uint32_t>(*n, 1u, 64u);
  }
  if (const auto n =
          parse_env_uint<std::uint32_t>("PSYCLES_SHADER_COMPILE_THREADS")) {
    t.shader_compile_threads = *n;
  }
  if (const char *raw = std::getenv("PSYCLES_DISABLE_SHADER_CACHE");
      raw != nullptr && std::string_view{raw} == "1") {
    t.disable_shader_cache = true;
  }
  if (const auto v = parse_env_bool("PSYCLES_ENABLE_DRIVER_OPTIMIZATION")) {
    t.vulkan_enable_driver_optimization = *v;
  } else if (const auto v = parse_env_bool("PSYCLES_VULKAN_ENABLE_DRIVER_OPTIMIZATION")) {
    t.vulkan_enable_driver_optimization = *v;
  }
  if (const char *raw = std::getenv("PSYCLES_NATIVE_FAST_MATH");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    t.native_sfu_fast_math = !(v == "0" || v == "off" || v == "false");
  }
  if (const char *raw = std::getenv("PSYCLES_APPLY_STATIC_MESH_BVH");
      raw != nullptr && *raw != '\0') {
    t.apply_static_mesh_bvh = (raw[0] != '0');
  }
  if (const auto v = parse_env_bool("PSYCLES_DYNAMIC_MATERIAL_PARAMETERS")) {
    t.dynamic_material_parameters = *v;
  }
  if (const auto v =
          parse_env_uint<std::uint32_t>("PSYCLES_VOLUME_SHADOW_MAX_STEPS")) {
    t.volume_shadow_max_steps = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_XYZ3_FORCE_COLLAPSE")) {
    t.xyz3_force_collapse = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_FILTERED_ADVANCE")) {
    t.vt_filtered_advance = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_STAGING_HOST_CACHED")) {
    t.vt_staging_host_cached = *v;
  }
  if (const char *raw = std::getenv("PSYCLES_VT_GPU_BC");
      raw != nullptr && *raw != '\0') {
    const std::string_view v{raw};
    if (v == "ext" || v == "tex_compress_ext") {
      t.vt_gpu_bc_mode = VtGpuBcMode::force_ext;
    } else if (v == "dsl") {
      t.vt_gpu_bc_mode = VtGpuBcMode::force_dsl;
    } else if (v == "off" || v == "0" || v == "false") {
      t.vt_gpu_bc_mode = VtGpuBcMode::off;
    } else if (v == "auto") {
      t.vt_gpu_bc_mode = VtGpuBcMode::auto_select;
    }
  }
  if (const char *raw = std::getenv("PSYCLES_VT_PROFILE_JSON");
      raw != nullptr && *raw != '\0') {
    t.vt_profile_json_path = raw;
  }
  if (const auto v = parse_env_bool("PSYCLES_VT_PROFILE_ISOLATE_PUB")) {
    t.vt_profile_isolate_pub = *v;
  }
  if (std::getenv("PSYCLES_DUMP_COROUTINE_FRAME") != nullptr) {
    t.dump_coroutine_frame = true;
  }
  if (const auto v = parse_env_bool("PSYCLES_INLINE_CONSTANT_BACKGROUND")) {
    t.inline_constant_background = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_MEGAKERNEL_STAGE_PROFILE")) {
    t.megakernel_stage_profile = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_PRINT_RENDER_UTILIZATION")) {
    t.print_render_utilization = *v;
  }
  // Plan 2A device-feature overrides. All toggles stay Off unless requested.
  auto &features = t.device_features;
  if (const auto v = parse_env_bool("PSYCLES_PRINT_DEVICE_FEATURES")) {
    features.print_device_features = *v;
  }
  auto apply_feature_toggle = [&](const char *env_name,
                                  platform::FeatureToggle &dst) noexcept {
    if (const auto toggle = parse_env_feature_toggle(env_name)) {
      dst = *toggle;
    }
  };
  apply_feature_toggle("PSYCLES_CUDA_SIN_2PI", features.shader_sin_2pi);
  apply_feature_toggle("PSYCLES_CUDA_PREFETCH_L2", features.prefetch_l2);
  // PSYCLES_CUDA_STREAM_MEM_OP drives the CUDA 13.5 atomic-reduction stream
  // memory operations (`CU_STREAM_MEM_OP_ATOMIC_REDUCTION`).
  apply_feature_toggle("PSYCLES_CUDA_STREAM_MEM_OP",
                       features.stream_mem_op_atomic);
  apply_feature_toggle("PSYCLES_CUDA_MEMCPY_ATTRS",
                       features.memcpy_attributes);
  apply_feature_toggle("PSYCLES_CUDA_GRAPH_RECAPTURE",
                       features.graph_recapture);

  // Plan 3 DirectStorage transport switches (default Off; auto enables when
  // runtime capability probe succeeds).
  auto parse_dstorage_mode = [&](const char *env_name,
                                 platform::DStoragePathMode &dst) noexcept {
    if (const auto toggle = parse_env_feature_toggle(env_name)) {
      dst = (*toggle == platform::FeatureToggle::Off) ? platform::DStoragePathMode::Off
                                            : platform::DStoragePathMode::Auto;
    }
  };
  parse_dstorage_mode("PSYCLES_FILM_DSTORAGE", t.film_download_dstorage);
  parse_dstorage_mode("PSYCLES_SCENE_DSTORAGE", t.scene_upload_dstorage);
  if (const auto min_bytes =
          parse_env_uint<std::uint64_t>("PSYCLES_SCENE_DSTORAGE_MIN_BYTES")) {
    t.scene_upload_dstorage_min_bytes = static_cast<std::size_t>(*min_bytes);
  }
}

void apply_ooc_accel_env(EngineConfig &config) noexcept {
  auto &ooc = config.ooc_accel_cache;
  if (const auto v = parse_env_bool("PSYCLES_OOC_ACCEL")) {
    ooc.enabled = *v;
  }
  if (const auto mb = parse_env_uint<std::uint64_t>("PSYCLES_OOC_ACCEL_BUDGET_MB")) {
    if (*mb > 0ull) {
      ooc.gpu_budget_bytes = *mb * 1024ull * 1024ull;
    }
  }
  if (const auto bytes =
          parse_env_uint<std::uint64_t>("PSYCLES_OOC_ACCEL_BUDGET_BYTES")) {
    if (*bytes > 0ull) {
      ooc.gpu_budget_bytes = *bytes;
    }
  }
  if (const char *raw = std::getenv("PSYCLES_OOC_ACCEL_STORAGE");
      raw != nullptr && *raw != '\0') {
    const std::string_view mode{raw};
    if (mode == "auto") {
      ooc.storage_mode = OocAccelStorageMode::auto_select;
    } else if (mode == "disk") {
      ooc.storage_mode = OocAccelStorageMode::disk;
    } else if (mode == "memory") {
      ooc.storage_mode = OocAccelStorageMode::memory;
    }
  }
  if (const char *raw = std::getenv("PSYCLES_OOC_ACCEL_DIR");
      raw != nullptr && *raw != '\0') {
    ooc.disk_dir = raw;
  }
  if (const auto mb =
          parse_env_uint<std::uint64_t>("PSYCLES_OOC_ACCEL_HOST_MB")) {
    ooc.host_archive_budget_bytes = *mb * 1024ull * 1024ull;
  }
  if (const auto batch =
          parse_env_uint<std::uint32_t>("PSYCLES_OOC_ACCEL_BUILD_BATCH")) {
    if (*batch > 0u) {
      ooc.build_batch_size = *batch;
    }
  }
  if (const auto imports =
          parse_env_uint<std::uint32_t>("PSYCLES_OOC_ACCEL_MAX_IMPORTS")) {
    if (*imports > 0u) {
      ooc.max_imports_per_step = std::clamp<std::uint32_t>(*imports, 1u, 1024u);
    }
  }
  if (const auto init_res = parse_env_uint<std::uint32_t>(
          "PSYCLES_OOC_ACCEL_INITIAL_RESIDENT")) {
    ooc.initial_resident_limit = *init_res;
  }
  if (const auto pin =
          parse_env_uint<std::uint32_t>("PSYCLES_OOC_ACCEL_LRU_PIN_STEPS")) {
    ooc.lru_pin_steps = *pin;
  }
  if (const auto v = parse_env_bool("PSYCLES_OOC_ACCEL_DIRECT_STORAGE")) {
    ooc.prefer_direct_storage = *v;
  }
  if (const auto toggle =
          parse_env_feature_toggle("PSYCLES_OOC_ACCEL_DSTORAGE")) {
    ooc.dstorage_upload = (*toggle != platform::FeatureToggle::Off);
  }
  if (const auto v = parse_env_bool("PSYCLES_OOC_ACCEL_PINNED_STAGING")) {
    ooc.use_pinned_staging = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_OOC_ACCEL_VERIFY_CHECKSUM")) {
    ooc.verify_checksum = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_OOC_ACCEL_BYPASS_OS_CACHE")) {
    ooc.bypass_os_file_cache = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_OOC_ACCEL_PIN_AUX")) {
    ooc.pin_auxiliary_geometries = *v;
  }
  if (const auto v = parse_env_bool("PSYCLES_OOC_ACCEL_STATS")) {
    ooc.report_stats = *v;
  }
  auto &part = config.ooc_instance_partition;
  if (const auto slots =
          parse_env_uint<std::uint32_t>("PSYCLES_OOC_PART_SLOTS")) {
    if (*slots > 0u) {
      part.max_resident_slots = std::clamp<std::uint32_t>(*slots, 1u, 16u);
    }
  }
  if (const auto v = parse_env_bool("PSYCLES_OOC_PART_STATS")) {
    part.report_stats = *v;
  }
}

} // namespace

void apply_recording_env_overrides(RecordingOptions &options) noexcept {
  constexpr auto threshold = "PSYCLES_INTERSECTABLE_LIGHT_BVH_THRESHOLD";
  if (const auto value = parse_env_uint<std::uint32_t>(threshold)) {
    options.intersectable_light_bvh_threshold = *value;
  } else if (const auto *raw = std::getenv(threshold); raw && *raw) {
    LUISA_WARNING("Invalid {}='{}', keeping {}.", threshold, raw,
                  options.intersectable_light_bvh_threshold);
  }
  read_ssa_limit("PSYCLES_CLOSURE_POOL_SSA_MAX_SLOTS", options.closure_ssa_slots);
  read_ssa_limit("PSYCLES_CLOSURE_POOL_SSA_MAX_COMPACT_SLOTS", options.compact_closure_ssa_slots);
  read_ssa_limit("PSYCLES_VOLUME_STACK_SSA_MAX_ENTRIES", options.volume_stack_ssa_entries);
  if (const auto *v = std::getenv("PSYCLES_OPTIONAL_LIGHT_PASSES")) {
    options.optional_light_passes = std::string_view{v} == "1";
  }
  if (const auto *v = std::getenv("PSYCLES_FILM_ATOMIC_WARP_AGG");
      v && *v >= '0' && *v <= '2' && !v[1]) {
    options.film_warp_aggregation = static_cast<unsigned>(*v - '0');
  }
}

void apply_psycles_env_overrides(EngineConfig &config) noexcept {
  apply_vt_and_mip_env(config);
  apply_ooc_accel_env(config);
  apply_tuning_env(config.tuning);
  if (const char *raw = std::getenv("PSYCLES_COST_MODEL_DIR");
      raw != nullptr && *raw != '\0') {
    config.tuning.cost_model_dir = raw;
  }
  if (!config.tuning.cost_model_dir.empty()) {
    platform::set_cost_model_output_dir(config.tuning.cost_model_dir);
  }
}

} // namespace psycles::render
