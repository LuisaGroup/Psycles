// SPDX-License-Identifier: Apache-2.0
#include "coro_replay_checks.h"
#include "custom_integrator_replay_fixture.h"

#include "../src/render/schedule/memory/ooc/accel_cache.h"
#include "../src/render/schedule/memory/ooc/instance_partition_cache.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/render/schedule/renderer.h>
#include <luisa/luisa-compute.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>

namespace psycles::test_support::custom_replay {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
using luisa::compute::Device;

void test_small_budget_multi_integrator_replay(
    Device &device, bool is_cpu, std::string_view vt_only) {
  if (vt_only.empty()) {
    std::cout << "[Test 3] Single-variable and combined VT/OOC/partition replay\n";
  } else {
    std::cout << "[Test 3 / fast] VT-only parity for " << vt_only << '\n';
  }
  struct Case {
    const char *label;
    const char *plugin;
    bool use_nrc;
    std::uint32_t nrc_warmup;
    std::uint32_t nrc_train_steps;
    bool deterministic_rgb;
  };
  const std::array<Case, 10u> cases{{
      {"bdpt", "bdpt", false, 0u, 0u, true},
      {"pssmlt", "pssmlt", false, 0u, 0u, true},
      {"mmlt", "mmlt", false, 0u, 0u, true},
      {"veach_mlt", "veach_mlt", false, 0u, 0u, true},
      {"gdpt", "gdpt", false, 0u, 0u, true},
      {"restir_pt", "restir_pt", false, 0u, 0u, true},
      {"nrc_frozen", "nrc", false, 0u, 0u, true},
      {"path_nrc_cache_frozen", "path", true, 0u, 0u, true},
      {"nrc_online", "nrc", false, 2u, 1u, false},
      {"path_nrc_cache_online", "path", true, 2u, 1u, false},
  }};

  auto scene = make_multi_replay_scene(!is_cpu);

  const b::EngineConfig large_budget_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 1024u,
      .virtual_texture_cache = {.enabled = true,
                                .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                .physical_tile_size = 64u,
                                .enable_preflight = false},
      .ooc_accel_cache = {.enabled = !is_cpu,
                          .gpu_budget_bytes = 64ull * 1024ull * 1024ull,
                          .storage_mode = b::OocAccelStorageMode::memory,
                          .max_imports_per_step = 16u,
                          .initial_resident_limit = std::nullopt,
                          .lru_pin_steps = 0u,
                          .pin_auxiliary_geometries = true},
      .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 4u}};

  b::EngineConfig vt_only_small_opts = large_budget_opts;
  // Validate the lowered frame domains and I/O masks on real, faulting walks.
  vt_only_small_opts.tuning.dump_coroutine_frame = !vt_only.empty();
  vt_only_small_opts.virtual_texture_cache.gpu_cache_budget_bytes = 256ull * 1024ull;

  b::EngineConfig ooc_only_small_opts = large_budget_opts;
  ooc_only_small_opts.ooc_accel_cache.gpu_budget_bytes = 96ull * 1024ull;
  ooc_only_small_opts.ooc_accel_cache.max_imports_per_step = 1u;
  ooc_only_small_opts.ooc_accel_cache.initial_resident_limit = 0u;
  ooc_only_small_opts.ooc_accel_cache.pin_auxiliary_geometries = false;

  b::EngineConfig part_only_small_opts = large_budget_opts;
  part_only_small_opts.ooc_instance_partition.max_resident_slots = 2u;

  b::EngineConfig tight_opts = ooc_only_small_opts;
  tight_opts.virtual_texture_cache.gpu_cache_budget_bytes = 256ull * 1024ull;
  tight_opts.ooc_instance_partition.max_resident_slots = 2u;

  struct TelemetrySnapshot {
    std::uint64_t vt_uniq{};
    std::uint64_t vt_reload{};
    std::uint64_t vt_faults{};
    bool ooc_full{true};
    std::uint64_t ooc_dem{};
    std::uint64_t ooc_aux{};
    std::uint64_t ooc_imp{};
    std::uint64_t ooc_ev{};
    std::uint64_t part_loads{};
    std::uint32_t part_slots{};
    std::uint64_t part_ev{};
    std::uint64_t part_dem{};
    std::uint64_t part_aux{};
  };

  auto run_cfg = [&](const b::EngineConfig &opts, const c::RenderSettings &settings,
                     std::string_view tag, bool expect_vt_reload, bool expect_ooc_evict,
                     bool expect_part_evict, TelemetrySnapshot &out_tel) -> RenderedPixels {
    b::Engine eng{Device{device.impl_shared()}, opts};
    const auto comp = eng.compile_scene(scene, settings);
    require(comp.ok(), std::string{tag} + ": compile_scene failed");
    auto sess = eng.create_session(*comp.scene, settings);
    require(sess != nullptr, std::string{tag} + ": create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(sess->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, sink),
            std::string{tag} + ": render_samples failed");
    const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
    require(ds && ds->data(), std::string{tag} + ": missing DeviceScene");
    if (!is_cpu) {
      require(ds->data()->virtual_texture_cache != nullptr &&
                  ds->data()->ooc_accel_cache != nullptr &&
                  ds->data()->ooc_instance_partition_cache != nullptr,
              std::string{tag} + ": missing VT/OOC/Partition caches");
      const auto vt = ds->data()->virtual_texture_cache->stats();
      const auto ooc = ds->data()->ooc_accel_cache->stats();
      const auto part = ds->data()->ooc_instance_partition_cache->stats();
      out_tel = {.vt_uniq = vt.unique_pages_loaded,
                 .vt_reload = vt.tiles_reloaded,
                 .vt_faults = vt.fault_frames_total,
                 .ooc_full = ooc.full_residency,
                 .ooc_dem = ooc.demand_service_passes,
                 .ooc_aux = ooc.aux_service_passes,
                 .ooc_imp = ooc.blas_imports,
                 .ooc_ev = ooc.evictions,
                 .part_loads = part.loads,
                 .part_slots = part.active_slots,
                 .part_ev = part.evictions,
                 .part_dem = part.demand_batches,
                 .part_aux = part.aux_miss_batches};
      if (expect_vt_reload) {
        require(vt.unique_pages_loaded > 0ull && vt.tiles_reloaded > 0ull &&
                    vt.fault_frames_total > 0ull,
                std::string{tag} + ": expected active VT miss/reload telemetry");
      } else {
        require(vt.tiles_reloaded == 0ull,
                std::string{tag} + ": unexpected VT reload " + std::to_string(vt.tiles_reloaded));
      }
      if (expect_ooc_evict) {
        require(!ooc.full_residency &&
                    (ooc.demand_service_passes + ooc.aux_service_passes > 0ull) &&
                    ooc.blas_imports > 0ull && ooc.evictions > 0ull,
                std::string{tag} + ": expected active OOC BLAS import/eviction telemetry");
      } else {
        require(ooc.full_residency && ooc.evictions == 0ull,
                std::string{tag} + ": expected full-resident OOC with 0 evictions");
      }
      if (expect_part_evict) {
        require(part.loads > part.active_slots && part.evictions > 0ull,
                std::string{tag} + ": expected active partition slot loads and evictions");
      } else {
        require(part.evictions == 0ull,
                std::string{tag} + ": unexpected partition eviction " +
                    std::to_string(part.evictions));
      }
    }
    return audit_sink_and_extract(sink, 4u, tag, true);
  };

  auto assert_deterministic_diff = [&](const PixelDiffMetrics &d, std::string_view tag,
                                       bool cpu_multiblock_atomic_splat = false) {
    require(d.alpha_1e5_outliers == 0u && d.max_alpha_abs_diff <= 1.0e-5f,
            std::string{tag} + ": Alpha parity violated (max_alpha_diff=" +
                std::to_string(d.max_alpha_abs_diff) + ", outliers=" +
                std::to_string(d.alpha_1e5_outliers) + ")");
    if (is_cpu && !cpu_multiblock_atomic_splat) {
      require(d.max_rgb_abs_diff <= 1.0e-6f,
              std::string{tag} + ": CPU per-pixel RGB diff " +
                  std::to_string(d.max_rgb_abs_diff) + " > 1e-6 at (" +
                  std::to_string(d.max_rgb_x) + "," + std::to_string(d.max_rgb_y) + ")");
    } else if (is_cpu) {
      require(d.fixed_1e5_outliers == 0u && d.mixed_tol_outliers == 0u &&
                  d.atomic_tol_outliers == 0u && d.max_rgb_abs_diff <= 1.0e-5f,
              std::string{tag} + ": CPU atomic splat RGB diff exceeded 1e-5 at (" +
                  std::to_string(d.max_rgb_x) + "," + std::to_string(d.max_rgb_y) +
                  "): max_diff=" + std::to_string(d.max_rgb_abs_diff));
    } else {
      require(d.mixed_tol_outliers == 0u && d.atomic_tol_outliers == 0u &&
                  d.max_rgb_abs_diff <= 5.0e-4f,
              std::string{tag} + ": per-pixel RGB diff exceeded tolerance at (" +
                  std::to_string(d.max_rgb_x) + "," + std::to_string(d.max_rgb_y) +
                  "): ref=" + std::to_string(d.ref_val) + " test=" +
                  std::to_string(d.test_val) + " max_diff=" +
                  std::to_string(d.max_rgb_abs_diff) + " mixed_outliers=" +
                  std::to_string(d.mixed_tol_outliers) + " atomic_outliers=" +
                  std::to_string(d.atomic_tol_outliers));
    }
  };

  // Isolate VT from geometry residency so a successful render has to
  // match the same camera paths with and without physical tile eviction.
  const auto compare_one = [&](std::string_view plugin) {
    const auto settings = make_render_settings(plugin, 3u, false, true, 0u, 0u);
    TelemetrySnapshot ref_tel{};
    const auto ref_px = run_cfg(
        large_budget_opts, settings, std::string{plugin} + "_large_ref",
        false, false, false, ref_tel);
    struct SingleVar {
      const char *suffix;
      const b::EngineConfig *cfg;
      bool vt_rel;
      bool ooc_ev;
      bool part_ev;
    };
    const std::array<SingleVar, 3u> singles{{
        {"vt_only", &vt_only_small_opts, true, false, false},
        {"ooc_only", &ooc_only_small_opts, false, true, false},
        {"part_only", &part_only_small_opts, false, false, true},
    }};
    for (const auto &sv : singles) {
      if (!vt_only.empty() && std::string_view{sv.suffix} != "vt_only") { continue; }
      const std::string tag = std::string{plugin} + "_" + sv.suffix;
      TelemetrySnapshot tel{};
      const auto px = run_cfg(*sv.cfg, settings, tag, sv.vt_rel, sv.ooc_ev, sv.part_ev, tel);
      const auto d = compare_rendered_pixels(ref_px, px, tag);
      std::cout << "  [single-var " << tag << "] max_rgb=" << d.max_rgb_abs_diff
                << " mean_rgb=" << d.mean_rgb_abs_diff
                << " fixed_1e5=" << d.fixed_1e5_outliers
                << " mixed=" << d.mixed_tol_outliers
                << " atomic_out=" << d.atomic_tol_outliers
                << " max_alpha=" << d.max_alpha_abs_diff
                << " vt_rel=" << tel.vt_reload
                << " ooc_ev=" << tel.ooc_ev
                << " part_ev=" << tel.part_ev << '\n';
      require(d.mixed_tol_outliers == 0u, tag + ": mixed-tolerance RGB outliers");
      assert_deterministic_diff(d, tag, plugin == "veach_mlt");
    }
  };
  if (!vt_only.empty()) {
    compare_one(vt_only);
    if (vt_only == "restir_pt") {
      check_green_emitter<TelemetrySnapshot>(scene, vt_only_small_opts, run_cfg);
    }
    return;
  }
  compare_one("bdpt");
  compare_one("restir_pt");

  // Phase B: Triple-paged small budget vs large-budget reference across all custom runners + NRC.
  for (const auto &tc : cases) {
    const auto settings = make_render_settings(
        tc.plugin, 3u, tc.use_nrc, true, tc.nrc_warmup, tc.nrc_train_steps);
    TelemetrySnapshot ref_tel{};
    const auto ref_px = run_cfg(
        large_budget_opts, settings, std::string{tc.label} + "_ref",
        false, false, false, ref_tel);
    TelemetrySnapshot tight_tel{};
    const auto replay_px = run_cfg(
        tight_opts, settings, std::string{tc.label} + "_replay",
        true, true, true, tight_tel);
    const auto d = compare_rendered_pixels(ref_px, replay_px, tc.label);

    if (!is_cpu) {
      std::cout << "  [" << tc.label << "] max_rgb=" << d.max_rgb_abs_diff
                << " mean_rgb=" << d.mean_rgb_abs_diff
                << " fixed_1e5=" << d.fixed_1e5_outliers
                << " mixed=" << d.mixed_tol_outliers
                << " atomic_out=" << d.atomic_tol_outliers
                << " max_alpha=" << d.max_alpha_abs_diff
                << " alpha(z/f/o)=" << replay_px.zero_alpha_pixels << "/"
                << replay_px.fractional_alpha_pixels << "/" << replay_px.opaque_alpha_pixels
                << " vt=(uniq=" << tight_tel.vt_uniq << ",reload=" << tight_tel.vt_reload
                << ",faults=" << tight_tel.vt_faults << ")"
                << " ooc=(full=" << tight_tel.ooc_full
                << ",dem=" << tight_tel.ooc_dem << ",aux=" << tight_tel.ooc_aux
                << ",imp=" << tight_tel.ooc_imp << ",ev=" << tight_tel.ooc_ev << ")"
                << " part=(loads=" << tight_tel.part_loads << ",slots=" << tight_tel.part_slots
                << ",ev=" << tight_tel.part_ev << ",dem=" << tight_tel.part_dem
                << ",aux=" << tight_tel.part_aux << ")\n";
    } else {
      std::cout << "  [" << tc.label << " fallback] max_rgb=" << d.max_rgb_abs_diff
                << " mean_rgb=" << d.mean_rgb_abs_diff
                << " max_alpha=" << d.max_alpha_abs_diff << '\n';
    }

    if (tc.deterministic_rgb) {
      // Independent Veach chains can atomically splat into the same pixel
      // in a different order when the scheduler changes the batch size.
      const bool cpu_multiblock_atomic_splat = std::string_view{tc.plugin} == "veach_mlt";
      assert_deterministic_diff(d, tc.label, cpu_multiblock_atomic_splat);
    } else {
      // Online NRC training allocates training sample indices via atomicAdd on sample_counter
      // and updates hash_grad with FP32 atomics; verify SampleCount + Alpha strictly and log RGB drift.
      require(d.alpha_1e5_outliers == 0u && d.max_alpha_abs_diff <= 1.0e-5f,
              std::string{tc.label} + ": online NRC Alpha parity violated (max_alpha_diff=" +
                  std::to_string(d.max_alpha_abs_diff) + ")");
      std::cout << "  [ONLINE_NRC_REPORT " << tc.label
                << "] non_deterministic_training=true"
                << " max_rgb_abs_diff=" << d.max_rgb_abs_diff
                << " mean_rgb_abs_diff=" << d.mean_rgb_abs_diff
                << " fixed_1e5_outliers=" << d.fixed_1e5_outliers
                << " mixed_tol_outliers=" << d.mixed_tol_outliers
                << " max_at=(" << d.max_rgb_x << "," << d.max_rgb_y
                << ") ref=" << d.ref_val << " test=" << d.test_val << '\n';
    }
  }
}

} // namespace psycles::test_support::custom_replay
