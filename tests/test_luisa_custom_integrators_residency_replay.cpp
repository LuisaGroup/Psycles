#include "coro_replay_checks.h"
#include "custom_integrator_replay_fixture.h"

#include "../src/render/integrators/transport/bidir/residency.h"
#include "../src/render/integrators/transport/mlt/batch.h"
#include "../src/render/integrators/transport/nrc/types.h"
#include "../src/render/schedule/executor.h"
#include "../src/render/schedule/memory/geometry_replay.h"
#include "../src/render/schedule/memory/ooc/accel_cache.h"
#include "../src/render/schedule/memory/ooc/instance_partition_cache.h"
#include "../src/render/schedule/memory/render_memory.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/schedule/stage_plan.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/io/image.h>
#include <psycles/platform/device_execution.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/memory/render_memory.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
using namespace luisa::compute;
using namespace psycles::test_support::custom_replay;

class SyntheticAuxPlugin final : public b::IntegratorPlugin,
                                 public b::AuxiliaryWavefrontProvider {
  class Instance final : public b::IntegratorInstance {
    c::IntegratorConfig _cfg;

  public:
    explicit Instance(c::IntegratorConfig cfg) noexcept : _cfg{std::move(cfg)} {}
    [[nodiscard]] std::string_view name() const noexcept override {
      return "__test_aux_wavefront_plugin";
    }
    [[nodiscard]] const c::IntegratorConfig &config() const noexcept override { return _cfg; }
    [[nodiscard]] b::IntegratorCapabilities capabilities() const noexcept override {
      return {.supports_direct_light_queue = false,
              .supports_caustics_queue = false,
              .supports_surface_sorting = false,
              .supports_volume_guiding = false,
              .uses_path_stage_partition = false};
    }
    void emit_sample(const bd::PathKernelConfig &, bd::PathSampleContext &,
                     bd::PathCoroutineCutPolicy, const SampleCompleteHandler &) const noexcept override {}
  };

public:
  [[nodiscard]] std::string_view name() const noexcept override {
    return "__test_aux_wavefront_plugin";
  }
  [[nodiscard]] std::shared_ptr<b::IntegratorInstance>
  create(const c::IntegratorConfig &cfg) const override {
    return std::make_shared<Instance>(cfg);
  }
  [[nodiscard]] std::uint64_t auxiliary_wavefront_frames(
      const b::AuxiliaryWavefrontRequest &request) const noexcept override {
    return request.residency.active() ? 3ull * request.bounded_frames(1024u) : 0ull;
  }
};

class UnboundCustomRunner final : public b::CustomIntegratorRunner {
public:
  void render(Stream &, const bd::PathKernelDispatch &, bool) override {}
};

void test_auxiliary_wavefront_provider_and_dedup(Device &device, bool is_cpu) {
  std::cout << "[Test 1] AuxiliaryWavefrontProvider & SceneData capability dedup...\n";
  auto &reg = b::IntegratorRegistry::instance();
  if (!reg.find("__test_aux_wavefront_plugin")) {
    reg.register_plugin(std::make_shared<SyntheticAuxPlugin>());
  }

  constexpr std::uint32_t kFrameBytes = 1024u;
  constexpr std::uint32_t kPrimaryCap = 8192u;
  const bd::scheduler::ReplayStages all_replay{.textures = true, .geometry = true, .partitions = true};
  const bd::scheduler::ReplayStages tex_only{.textures = true};
  const bd::scheduler::ReplayStages ray_only{.geometry = true, .partitions = true};

  auto query_aux = [&](const c::IntegratorConfig &cfg,
                       b::PathScheduler sched,
                       std::uint32_t primary_cap,
                       bd::scheduler::ReplayStages replay,
                       bool transparent_or_holdout,
                       bool has_non_lambertian,
                       bool has_transparent_surfaces = false,
                       std::uint32_t max_bounces = 4u) noexcept -> std::uint64_t {
    const b::RenderMemoryRequest mem{device, cfg, 256u, sched, 4u, max_bounces, false};
    return bd::planned_auxiliary_coro_frame_bytes(bd::AuxiliaryCoroFrameRequest{
        .memory = mem,
        .primary_frame_capacity = primary_cap,
        .frame_bytes = kFrameBytes,
        .replay = replay,
        .transparent_or_holdout = transparent_or_holdout,
        .has_non_lambertian = has_non_lambertian,
        .has_transparent_surfaces = has_transparent_surfaces});
  };

  const c::IntegratorConfig syn_cfg{.plugin_name = "__test_aux_wavefront_plugin"};
  if (is_cpu) {
    require(query_aux(syn_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) == 0ull,
            "CPU scalar backend must report 0 auxiliary Coro frame bytes");
  } else {
    require(query_aux(syn_cfg, b::PathScheduler::wavefront_staged, 2048u, all_replay, false, true) ==
                3ull * 1024u * kFrameBytes,
            "Polymorphic AuxiliaryWavefrontProvider dispatch mismatch");
    require(query_aux(syn_cfg, b::PathScheduler::wavefront, 2048u, all_replay, false, true) == 0ull &&
                query_aux(syn_cfg, b::PathScheduler::wavefront_staged, 0u, all_replay, false, true) == 0ull &&
                query_aux(syn_cfg, b::PathScheduler::wavefront_staged, 2048u, {}, false, true) == 0ull,
            "Auxiliary planner must return 0 when non-staged, zero capacity, or replay inactive");

    const c::IntegratorConfig bdpt_cfg{.plugin_name = "bdpt"};
    require(query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true, false) ==
                4ull * kPrimaryCap * kFrameBytes &&
                query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, false) ==
                    1ull * kPrimaryCap * kFrameBytes &&
                query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, true) ==
                    2ull * kPrimaryCap * kFrameBytes &&
                query_aux(bdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, tex_only, false, true, false) ==
                    3ull * kPrimaryCap * kFrameBytes,
            "BDPT auxiliary pool count mismatch");

    const c::IntegratorConfig pss_cfg{.plugin_name = "pssmlt"};
    require(query_aux(pss_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) == 0ull &&
                query_aux(pss_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, true, true) ==
                    1ull * kPrimaryCap * kFrameBytes,
            "PSSMLT transparency auxiliary pool mismatch");

    c::IntegratorConfig mmlt_cfg{.plugin_name = "mmlt", .mlt_bootstrap_samples = 256u, .mlt_num_chains = 64u};
    require(query_aux(mmlt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, false) ==
                1ull * kPrimaryCap * kFrameBytes &&
                query_aux(mmlt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, true, true) ==
                    (kPrimaryCap + 256u + 64u) * kFrameBytes &&
                query_aux(mmlt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, true, true, true) ==
                    (kPrimaryCap + 256u + 64u + kPrimaryCap) * kFrameBytes,
            "MMLT auxiliary pool accounting mismatch");

    c::IntegratorConfig veach_cfg{.plugin_name = "veach_mlt", .mlt_num_chains = 128u};
    require(query_aux(veach_cfg, b::PathScheduler::wavefront_staged, 40000u, all_replay, false, true, false, 1u) == 0ull &&
                query_aux(veach_cfg, b::PathScheduler::wavefront_staged, 40000u, all_replay, false, true, false, 4u) ==
                    2ull * 32768ull * kFrameBytes &&
                query_aux(veach_cfg, b::PathScheduler::wavefront_staged, 40000u, all_replay, true, true, false, 4u) ==
                    (2ull * 32768ull + 40000ull) * kFrameBytes,
            "Veach MLT indirect/transparency auxiliary pool mismatch");

    const c::IntegratorConfig gdpt_cfg{.plugin_name = "gdpt"};
    require(query_aux(gdpt_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, true, true) == 0ull,
            "GDPT should report 0 auxiliary pools");

    c::IntegratorConfig nrc_cfg{.plugin_name = "nrc", .nrc_mode = 1u};
    require(query_aux(nrc_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) ==
                std::min(16384u, bd::nrc::kMaxTrainRays) * std::uint64_t{kFrameBytes},
            "NRC training auxiliary pool mismatch");
    nrc_cfg.nrc_mode = 2u;
    require(query_aux(nrc_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) == 0ull,
            "NRC mode=2 should report 0 training auxiliary pools");

    c::IntegratorConfig path_cfg{.plugin_name = "path", .use_nrc = false};
    require(query_aux(path_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) == 0ull,
            "Plain path must report 0 auxiliary pools");
    path_cfg.use_nrc = true;
    require(query_aux(path_cfg, b::PathScheduler::wavefront_staged, 16384u, all_replay, false, true) ==
                std::min(16384u, bd::nrc::kMaxTrainRays) * std::uint64_t{kFrameBytes},
            "Cached path must report NRC training auxiliary pool");

    c::IntegratorConfig ris_cfg{.plugin_name = "restir_pt", .restir_temporal_reuse = false};
    require(query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, ray_only, false, false) ==
                5ull * kPrimaryCap * kFrameBytes &&
                query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, tex_only, false, false) ==
                    1ull * kPrimaryCap * kFrameBytes &&
                query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) ==
                    (5ull + 3ull) * kPrimaryCap * kFrameBytes,
            "ReSTIR PT auxiliary pool mismatch (temporal=false)");
    ris_cfg.restir_temporal_reuse = true;
    require(query_aux(ris_cfg, b::PathScheduler::wavefront_staged, kPrimaryCap, all_replay, false, true) ==
                9ull * kPrimaryCap * kFrameBytes,
            "ReSTIR PT auxiliary pool mismatch (temporal=true)");
  }

  // Verify deduplicated SceneData helpers.
  b::Engine eng{Device{device.impl_shared()}, {.scheduler = b::PathScheduler::wavefront_staged}};
  const auto diff_comp = eng.compile_scene(make_simple_resident_scene(true, false));
  const auto mix_comp = eng.compile_scene(make_simple_resident_scene(false, true));
  require(diff_comp.ok() && mix_comp.ok(), "resident test scene compile failed");
  const auto *diff_ds = dynamic_cast<const bd::DeviceScene *>(diff_comp.scene.get());
  const auto *mix_ds = dynamic_cast<const bd::DeviceScene *>(mix_comp.scene.get());
  require(diff_ds && mix_ds, "missing DeviceScene");
  require(diff_ds->data()->has_pure_diffuse_surfaces_only() &&
              !diff_ds->data()->may_have_holdout() &&
              !diff_ds->data()->may_have_transparent_surfaces(),
          "pure diffuse / no-holdout / no-transparent scene predicate mismatch");
  require(!mix_ds->data()->has_pure_diffuse_surfaces_only() && mix_ds->data()->may_have_holdout(),
          "non-lambertian / holdout scene predicate mismatch");
}

void test_replay_policy_and_live_planning(Device &device, bool is_cpu) {
  std::cout << "[Test 2] Eviction policy alignment & live coexisting Coro frame-pool planning...\n";
  auto &reg = b::IntegratorRegistry::instance();

  // 1. Pre-compile supports_upcoming_geometry_replay checks.
  for (const std::string_view key :
       {"bdpt", "pssmlt", "mmlt", "veach_mlt", "gdpt", "nrc", "restir_pt"}) {
    const auto inst = reg.create(c::IntegratorConfig{.plugin_name = std::string{key}});
    require(bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront_staged, inst.get()) == !is_cpu,
            std::string{"supports_upcoming_geometry_replay mismatch for "} + std::string{key});
    require(!bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront, inst.get()) &&
                !bd::supports_upcoming_geometry_replay(
                    device, b::PathScheduler::megakernel, inst.get()),
            "Non-staged scheduler must not report custom runner geometry replay");
  }
  {
    const auto cached_path = reg.create(c::IntegratorConfig{.plugin_name = "path", .use_nrc = true});
    require(bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront_staged, cached_path.get()) == !is_cpu &&
                !bd::supports_upcoming_geometry_replay(
                    device, b::PathScheduler::wavefront, cached_path.get()),
            "Cached path upcoming geometry replay mismatch");
    for (const std::string_view key : {"direct_lighting", "debug_albedo", "debug_normal"}) {
      const auto inst = reg.create(c::IntegratorConfig{.plugin_name = std::string{key}});
      require(bd::supports_upcoming_geometry_replay(
                  device, b::PathScheduler::wavefront_staged, inst.get()) == !is_cpu &&
                  !bd::supports_upcoming_geometry_replay(
                      device, b::PathScheduler::megakernel, inst.get()),
              std::string{"PrimaryProgram upcoming geometry replay mismatch for "} +
                  std::string{key});
    }
    const auto debug_ao = reg.create(c::IntegratorConfig{.plugin_name = "debug_ao"});
    const auto unbound = reg.create(c::IntegratorConfig{.plugin_name = "__test_aux_wavefront_plugin"});
    require(!bd::supports_upcoming_geometry_replay(
                device, b::PathScheduler::wavefront_staged, debug_ao.get()) &&
                !bd::supports_upcoming_geometry_replay(
                    device, b::PathScheduler::wavefront_staged, unbound.get()),
            "debug_ao and unbound plugins must never report geometry replay");
  }

  UnboundCustomRunner unbound_runner;
  require(!bd::runner_replays_geometry(&unbound_runner),
          "Unbound CustomIntegratorRunner must not report geometry replay");

  // 2. Compile Replay Scene & Resident No-OOC Scene for live runner checks.
  const b::EngineConfig replay_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u,
      .virtual_texture_cache = {.enabled = true,
                                .gpu_cache_budget_bytes = 256ull * 1024ull,
                                .physical_tile_size = 64u},
      .ooc_accel_cache = {.enabled = !is_cpu,
                          .gpu_budget_bytes = 96ull * 1024ull,
                          .storage_mode = b::OocAccelStorageMode::memory,
                          .max_imports_per_step = 1u,
                          .initial_resident_limit = 0u,
                          .lru_pin_steps = 0u,
                          .pin_auxiliary_geometries = false},
      .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 2u}};
  b::Engine replay_engine{Device{device.impl_shared()}, replay_opts};
  const auto replay_comp = replay_engine.compile_scene(make_multi_replay_scene(!is_cpu));
  require(replay_comp.ok(), "replay scene compile failed");
  const auto *replay_ds = dynamic_cast<const bd::DeviceScene *>(replay_comp.scene.get());
  require(replay_ds != nullptr, "missing replay DeviceScene");

  const b::EngineConfig resident_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u};
  b::Engine resident_engine{Device{device.impl_shared()}, resident_opts};
  const auto resident_comp = resident_engine.compile_scene(make_simple_resident_scene(true, false));
  require(resident_comp.ok(), "resident scene compile failed");
  const auto *resident_ds = dynamic_cast<const bd::DeviceScene *>(resident_comp.scene.get());
  require(resident_ds != nullptr, "missing resident DeviceScene");

  using NullFnBuilder = luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>;
  auto init_stream = device.create_stream();
  b::SpectrumCache spectrum_cache{device, init_stream};
  const auto sampler = b::SamplerRegistry::instance().create(
      device, init_stream, {.plugin_name = "tabulated_sobol"});
  const auto spectrum = b::SpectrumRegistry::instance().create(
      spectrum_cache, {.plugin_name = "srgb"});
  init_stream << synchronize();
  const auto make_kcfg = [&](const std::shared_ptr<bd::SceneData> &s) {
    return bd::PathKernelConfig{
        .scene = s,
        .camera = {.projection = c::CameraProjection::perspective},
        .next_event_estimation = true,
        .sampler = sampler,
        .light_transport = bd::make_light_transport_callables(
            c::DirectLightSampling::multiple_importance_sampling),
        .light_distribution_sample = bd::make_light_distribution_sample_callable(s),
        .light_tree = bd::make_light_tree_callables(s, false),
        .surfaces = bd::make_surface_callables(s),
        .shade_shadow_surface = bd::EvaluateShadowSurfaceCallable{NullFnBuilder{}},
        .trace_shadow = bd::TraceShadowCallable{NullFnBuilder{}},
        .enable_virtual_texture_cache = s->virtual_texture_cache != nullptr,
        .enable_ooc_accel_cache = s->ooc_accel_cache != nullptr,
        .enable_ooc_instance_partition = s->ooc_instance_partition_cache != nullptr,
        .spectrum = spectrum,
        .transparent_background = false};
  };
  const bd::PathKernelExecutorConfig exec_cfg{
      .scheduler = b::PathScheduler::wavefront_staged,
      .render_pixel_count = 1024u,
      .wavefront_frame_capacity = 2048u};

  // Verify ResidencyProgram1D compiles scalar on resident no-replay scenes,
  // compiles a zero-cut 0-frame-bytes FusedCoroScheduler when no residency wait
  // is recorded, and allocates packed cut-runtime storage with zero spills on
  // resident batches when a residency wait cut is present.
  {
    auto compile_zero_cut = [&](const std::shared_ptr<bd::SceneData> &s) {
      bd::bidir::ResidencyProgram1D<Buffer<float>> prog;
      prog.compile(
          s, exec_cfg, bd::bidir::ResidencyDomain::rays_and_shading, "residency_probe_zero_cut", 64u,
          [](BufferFloat out) noexcept { out.write(dispatch_x(), 1.0f); }, 512u,
          ShaderOption{.enable_cache = true});
      return prog;
    };
    auto compile_with_cut = [&](const std::shared_ptr<bd::SceneData> &s) {
      bd::bidir::ResidencyProgram1D<Buffer<float>, std::uint32_t> prog;
      prog.compile(
          s, exec_cfg, bd::bidir::ResidencyDomain::rays_and_shading, "residency_probe_cut", 64u,
          [](bd::scheduler::ReplayStages residency) {
            return [residency](BufferFloat out, UInt take_miss) noexcept {
              const UInt tid = dispatch_x();
              if (residency.textures) {
                $if(take_miss != 0u) {
                  bd::scheduler::wait_texture(UInt{0u});
                };
              }
              out.write(tid, 2.0f);
            };
          },
          512u, ShaderOption{.enable_cache = true});
      return prog;
    };
    const auto resident_zero = compile_zero_cut(resident_ds->data());
    require(!resident_zero.uses_coro() && !resident_zero.uses_cut_runtime() &&
                resident_zero.device_memory_usage() ==
                    luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{},
            "Resident no-replay ResidencyProgram1D must compile scalar with 0 device bytes");
    auto replay_zero = compile_zero_cut(replay_ds->data());
    require(replay_zero.uses_coro() == !is_cpu &&
                !replay_zero.uses_cut_runtime() &&
                replay_zero.device_memory_usage() ==
                    luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{},
            "Zero-cut replay ResidencyProgram1D must use 0-byte fused register path");

    const auto resident_cut = compile_with_cut(resident_ds->data());
    require(!resident_cut.uses_coro() && !resident_cut.uses_cut_runtime() &&
                resident_cut.device_memory_usage() ==
                    luisa::compute::coro::CoroSchedulerDeviceMemoryUsage{},
            "Resident cut-bearing ResidencyProgram1D must still compile scalar");
    auto replay_cut = compile_with_cut(replay_ds->data());
    const auto cut_mem = replay_cut.device_memory_usage();
    const bool vt_async =
        replay_ds->data()->virtual_texture_cache != nullptr &&
        replay_ds->data()->virtual_texture_cache->async_worker_enabled();
    const std::uint64_t expected_cut_transient =
        vt_async ? (512ull * sizeof(luisa::uint)) : 0ull;
    require(replay_cut.uses_coro() == !is_cpu &&
                replay_cut.uses_cut_runtime() == !is_cpu &&
                (is_cpu ||
                 (cut_mem.frame_bytes > 0ull &&
                  cut_mem.other_resident_bytes == 20ull * 512ull + 36ull &&
                  cut_mem.resident_bytes() == cut_mem.frame_bytes + cut_mem.other_resident_bytes &&
                  cut_mem.dispatch_transient_peak_bytes == expected_cut_transient)),
            "Cut-bearing replay ResidencyProgram1D must report exact fused frame, runtime, and async transient bytes");

    // Verify schedule-layer CoroSchedulerMemoryAccounting distinguishes
    // coexisting vs reused, cold vs replacement peak, and sequential transient max.
    {
      using Mem = luisa::compute::coro::CoroSchedulerDeviceMemoryUsage;
      const Mem p1{.frame_bytes = 1000ull, .other_resident_bytes = 500ull,
                   .dispatch_transient_peak_bytes = 400ull};
      const Mem p2{.frame_bytes = 2000ull, .other_resident_bytes = 600ull,
                   .dispatch_transient_peak_bytes = 900ull};
      // Coexisting reused programs: resident sums into current/retained; additional = max(transient).
      psycles::core::RenderMemoryPlan reused{};
      {
        bd::CoroSchedulerMemoryAccounting acc{reused};
        acc.add_live(p1);
        acc.add_live(p2);
        acc.add_live(Mem{});
      }
      require(reused.current == 4100ull && reused.retained == 4100ull &&
                  reused.additional == 900ull && reused.peak() == 5000ull,
              "Reused coexisting scheduler memory accounting mismatch");
      // Cold build: current == 0, retained == sum(resident), peak == retained + max(transient).
      psycles::core::RenderMemoryPlan cold{};
      {
        bd::CoroSchedulerMemoryAccounting acc{cold};
        acc.add_cold(p1);
        acc.add_cold(p2);
      }
      require(cold.current == 0ull && cold.retained == 4100ull &&
                  cold.additional == 5000ull && cold.peak() == 5000ull,
              "Cold coexisting scheduler memory accounting mismatch");
      // Replacement peak: covers max(old + new, new + transient) without stacking transient on retired old.
      psycles::core::RenderMemoryPlan repl{};
      {
        bd::CoroSchedulerMemoryAccounting acc{repl};
        acc.add_live(p1, /*will_replace=*/true);
      }
      require(repl.current == 1500ull && repl.retained == 1500ull &&
                  repl.additional == 1500ull && repl.peak() == 3000ull,
              "Replacement scheduler memory peak accounting mismatch");
    }

    auto probe_stream = device.create_stream();
    auto probe_buf = device.create_buffer<float>(32u);
    std::vector<float> vals(32u, 0.0f);
    replay_zero.dispatch(probe_stream, 32u, probe_buf);
    probe_stream << probe_buf.copy_to(vals.data()) << synchronize();
    for (float v : vals) {
      require(v == 1.0f, "Zero-cut ResidencyProgram1D dispatch mismatch");
    }
    std::fill(vals.begin(), vals.end(), 0.0f);
    probe_stream << probe_buf.copy_from(vals.data()) << synchronize();
    replay_cut.dispatch(probe_stream, 32u, probe_buf, 0u);
    probe_stream << probe_buf.copy_to(vals.data()) << synchronize();
    for (float v : vals) {
      require(v == 2.0f, "Cut-bearing ResidencyProgram1D resident-batch dispatch mismatch");
    }
    if (!is_cpu) {
      const auto st = replay_cut.last_dispatch_stats();
      require(st.cut_spills == 0ull,
              "Resident-batch fused ResidencyProgram1D must incur zero frame spills");
    }
  }

  const auto replay_kcfg = make_kcfg(replay_ds->data());
  const auto resident_kcfg = make_kcfg(resident_ds->data());

  for (const std::string_view key :
       {"bdpt", "pssmlt", "mmlt", "veach_mlt", "gdpt", "nrc", "restir_pt"}) {
    auto s = make_render_settings(key, 3u);
    const auto &cfg = s.integrator.integrator_config;
    const auto inst = reg.create(cfg);
    auto runner = inst->create_custom_runner(replay_kcfg, exec_cfg);
    const b::RenderMemoryRequest req{device, cfg, 1024u, b::PathScheduler::wavefront_staged, 4u, 3u};
    const auto cold_plan = bd::plan_integrator_memory(req);
    const auto unprepared_plan = bd::plan_integrator_memory(req, runner.get());
    if (auto *depth = dynamic_cast<bd::DepthSpecializedKernels *>(runner.get())) {
      depth->prepare_depth(3u);
    }
    require(bd::runner_replays_geometry(runner.get()) == !is_cpu,
            std::string{"runner_replays_geometry mismatch for "} + std::string{key});

    const auto live_plan = bd::plan_integrator_memory(req, runner.get());
    if (!is_cpu) {
      require(live_plan.current > 0ull &&
                  live_plan.retained >= cold_plan.retained + live_plan.current,
              std::string{key} + ": live plan failed to charge coexisting Coro pools");
      if (key == "bdpt" || key == "mmlt" || key == "veach_mlt") {
        require(unprepared_plan.retained == live_plan.retained &&
                    unprepared_plan.peak() == live_plan.peak() &&
                    live_plan.current > unprepared_plan.current,
                std::string{key} + ": multi-material pre-allocation quote diverged from prepared plan");
      }
      if (key == "veach_mlt") {
        auto d1_runner = inst->create_custom_runner(replay_kcfg, exec_cfg);
        if (auto *dk = dynamic_cast<bd::DepthSpecializedKernels *>(d1_runner.get())) {
          dk->prepare_depth(1u);
        }
        const b::RenderMemoryRequest d1_req{
            device, cfg, 1024u, b::PathScheduler::wavefront_staged, 4u, 1u};
        const auto d1_cold = bd::plan_integrator_memory(d1_req);
        const auto d1_live = bd::plan_integrator_memory(d1_req, d1_runner.get());
        const auto d3_grow = bd::plan_integrator_memory(req, d1_runner.get());
        require(d1_live.current > 0ull &&
                    d1_live.retained >= d1_cold.retained + d1_live.current &&
                    d3_grow.additional > cold_plan.additional,
                "VeachMltRunner direct->indirect frame pool growth check failed");
      }
    }
  }

  // Verify live BDPT runner on Resident No-OOC Scene reports false geometry replay,
  // allocates 0 auxiliary connection/shadow Coro pools in wavefront_staged, and 0 total Coro bytes in wavefront.
  {
    const c::IntegratorConfig bdpt_cfg{.plugin_name = "bdpt"};
    auto runner = reg.create(bdpt_cfg)->create_custom_runner(resident_kcfg, exec_cfg);
    const b::RenderMemoryRequest req{device, bdpt_cfg, 1024u, b::PathScheduler::wavefront_staged, 4u, 3u};
    const auto res_cold = bd::plan_integrator_memory(req);
    const auto res_unprepared = bd::plan_integrator_memory(req, runner.get());
    dynamic_cast<bd::DepthSpecializedKernels *>(runner.get())->prepare_depth(3u);
    require(!bd::runner_replays_geometry(runner.get()),
            "Resident no-OOC BdptRunner must report false for runner_replays_geometry");
    const auto res_live = bd::plan_integrator_memory(req, runner.get());
    if (is_cpu) {
      require(res_live.current == 0ull && res_live.retained == res_cold.retained,
              "CPU Resident no-OOC BdptRunner should allocate 0 Coro frame bytes");
    } else {
      require(res_unprepared.additional == res_cold.additional &&
                  res_live.current > 0ull &&
                  res_live.current == res_unprepared.current &&
                  res_live.retained == res_cold.retained + res_live.current,
              "GPU Resident no-OOC staged BdptRunner must allocate only primary walk Coro frames (0 auxiliary pools)");
    }

    auto queued_exec = exec_cfg;
    queued_exec.scheduler = b::PathScheduler::wavefront;
    auto q_runner = reg.create(bdpt_cfg)->create_custom_runner(resident_kcfg, queued_exec);
    dynamic_cast<bd::DepthSpecializedKernels *>(q_runner.get())->prepare_depth(3u);
    const b::RenderMemoryRequest q_req{device, bdpt_cfg, 1024u, b::PathScheduler::wavefront, 4u, 3u};
    const auto q_cold = bd::plan_integrator_memory(q_req);
    const auto q_live = bd::plan_integrator_memory(q_req, q_runner.get());
    require(!bd::runner_replays_geometry(q_runner.get()) &&
                q_live.current == 0ull && q_live.retained == q_cold.retained,
            "Queued wavefront BdptRunner must allocate 0 Coro frame bytes");
  }
}

void test_small_budget_multi_integrator_replay(
    Device &device, bool is_cpu, bool only_restir_vt = false) {
  std::cout << (only_restir_vt
                    ? "[Test 3 / fast] Isolated ReSTIR PT VT-only small-budget per-pixel parity...\n"
                    : "[Test 3] Isolated single-variable & combined small-budget VT/OOC/Partition "
                      "per-pixel parity across custom runners...\n");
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

  // Phase A: Single-variable isolated small-budget checks on bdpt and restir_pt.
  for (const char *plugin : {"bdpt", "restir_pt"}) {
    if (only_restir_vt && std::string_view{plugin} != "restir_pt") { continue; }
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
      if (only_restir_vt && std::string_view{sv.suffix} != "vt_only") { continue; }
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
      assert_deterministic_diff(d, tag);
    }
  }
  if (only_restir_vt) {
    check_green_emitter<TelemetrySnapshot>(scene, vt_only_small_opts, run_cfg);
    return;
  }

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
      // veach_mlt_cpu_megakernel sets block_size=32, so 64 chains execute across
      // two concurrent CPU tasks racing on FP32 atomic_splat_rgb addition order.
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

void test_cross_batch_reuse_and_ooc_trim(Device &device, bool is_cpu) {
  std::cout << "[Test 4] Cross-batch progressive reuse & custom-runner OOC trim...\n";
  const auto scene = make_multi_replay_scene(!is_cpu);
  const b::EngineConfig opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u,
      .virtual_texture_cache = {.enabled = true,
                                .gpu_cache_budget_bytes = 256ull * 1024ull,
                                .physical_tile_size = 64u,
                                .enable_preflight = false},
      .ooc_accel_cache = {.enabled = !is_cpu,
                          .gpu_budget_bytes = 96ull * 1024ull,
                          .storage_mode = b::OocAccelStorageMode::memory,
                          .max_imports_per_step = 1u,
                          .initial_resident_limit = 0u,
                          .lru_pin_steps = 0u,
                          .pin_auxiliary_geometries = false},
      .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 2u}};

  for (const char *plugin : {"bdpt", "restir_pt"}) {
    b::Engine engine{Device{device.impl_shared()}, opts};
    const auto settings = make_render_settings(plugin, 3u);
    const auto compiled = engine.compile_scene(scene, settings);
    require(compiled.ok(), std::string{plugin} + ": cross-batch compile failed");
    const auto *ds = dynamic_cast<const bd::DeviceScene *>(compiled.scene.get());
    require(ds && ds->data(), "missing DeviceScene");

    auto session = engine.create_session(*compiled.scene, settings);
    require(session != nullptr, std::string{plugin} + ": create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(session->render_samples({.first = 0u, .count = 2u, .offset = 0u, .total = 4u}, sink),
            std::string{plugin} + ": batch 1 failed");
    require(session->executor_build_count() == 1ull,
            std::string{plugin} + ": expected executor_build_count == 1 after batch 1");

    std::uint64_t imports_before_trim = 0ull;
    if (!is_cpu) {
      auto &ooc = *ds->data()->ooc_accel_cache;
      const auto st1 = ooc.stats();
      imports_before_trim = st1.blas_imports;
      if (st1.resident_blas_bytes > 0ull) {
        auto stream = device.create_stream();
        const auto freed = ooc.trim_to_target_bytes(0ull, stream, false);
        stream << synchronize();
        require(freed > 0ull, std::string{plugin} + ": OOC trim freed 0 bytes");
      }
    }

    require(session->render_samples({.first = 2u, .count = 2u, .offset = 0u, .total = 4u}, sink),
            std::string{plugin} + ": batch 2 failed after OOC trim");
    require(session->executor_build_count() == 1ull,
            std::string{plugin} + ": expected executor_build_count == 1 across batches");
    static_cast<void>(audit_sink_and_extract(sink, 4u, std::string{plugin} + "_cross_batch"));
    if (!is_cpu) {
      const auto st2 = ds->data()->ooc_accel_cache->stats();
      require(st2.blas_imports > imports_before_trim,
              std::string{plugin} + ": batch 2 did not re-import trimmed OOC BLASes");
    }
  }
}

void test_recoverable_non_replay_guard(Device &device, bool is_cpu) {
  std::cout << "[Test 5] Recoverable non-replay guard (megakernel & partial partitions)...\n";
  const auto part_scene = make_multi_replay_scene(true);
  b::Engine mk_engine{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::megakernel,
       .virtual_texture_cache = {.enabled = true,
                                 .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                 .physical_tile_size = 64u},
       .ooc_instance_partition = {.enabled = true, .max_resident_slots = 2u},
       .tuning = {.non_replay_max_eager_bytes = 1024ull}}};
  const auto mk_comp = mk_engine.compile_scene(part_scene);
  require(mk_comp.ok(), "guard scene compile failed");

  bool threw_part = false;
  try {
    static_cast<void>(mk_engine.create_session(*mk_comp.scene, make_render_settings("bdpt", 2u)));
  } catch (const std::runtime_error &e) {
    threw_part = std::string_view{e.what()}.find("requires all partitioned cells resident") !=
                 std::string_view::npos;
  }
  require(threw_part, "megakernel with cells > active_slots must throw recoverable runtime_error");

  // Also check megakernel non_replay_max_eager_bytes rejection on non-partitioned VT scene.
  const auto vt_scene = make_multi_replay_scene(false);
  const auto vt_comp = mk_engine.compile_scene(vt_scene);
  require(vt_comp.ok(), "vt guard compile failed");
  bool threw_eager = false;
  try {
    static_cast<void>(mk_engine.create_session(*vt_comp.scene, make_render_settings("bdpt", 2u)));
  } catch (const std::runtime_error &e) {
    threw_eager =
        std::string_view{e.what()}.find("Non-replay path traversal") != std::string_view::npos;
  }
  require(threw_eager, "megakernel under 1 KiB eager cap must throw recoverable runtime_error");

  // Same Device must still compile & render cleanly under wavefront_staged.
  b::Engine ok_engine{
      Device{device.impl_shared()},
      {.next_event_estimation = true,
       .scheduler = b::PathScheduler::wavefront_staged,
       .wavefront_frame_capacity = 1024u,
       .virtual_texture_cache = {.enabled = true,
                                 .gpu_cache_budget_bytes = 64ull * 1024ull * 1024ull,
                                 .physical_tile_size = 64u},
       .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 2u}}};
  const auto ok_comp = ok_engine.compile_scene(make_multi_replay_scene(!is_cpu));
  require(ok_comp.ok(), "post-guard staged compile failed");
  auto ok_sess = ok_engine.create_session(*ok_comp.scene, make_render_settings("bdpt", 2u));
  require(ok_sess != nullptr, "post-guard staged create_session failed");
  psycles::io::MemoryOutputSink ok_sink;
  require(ok_sess->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, ok_sink),
          "post-guard staged render_samples failed");
  static_cast<void>(audit_sink_and_extract(ok_sink, 4u, "post_guard_recovery"));
}

void test_direct_lighting_xyz3_residency_replay(Device &device, bool is_cpu) {
  std::cout << "[Test 6] direct_lighting (xyz3) Coro VT/OOC/Partition residency replay & parity...\n";
  const auto scene = make_multi_replay_scene(!is_cpu);

  const b::EngineConfig large_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u,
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

  b::EngineConfig vt_small = large_opts;
  vt_small.virtual_texture_cache.gpu_cache_budget_bytes = 256ull * 1024ull;

  b::EngineConfig ooc_small = large_opts;
  ooc_small.ooc_accel_cache.gpu_budget_bytes = 96ull * 1024ull;
  ooc_small.ooc_accel_cache.max_imports_per_step = 1u;
  ooc_small.ooc_accel_cache.initial_resident_limit = 0u;
  ooc_small.ooc_accel_cache.pin_auxiliary_geometries = false;

  b::EngineConfig part_small = large_opts;
  part_small.ooc_instance_partition.max_resident_slots = 2u;

  b::EngineConfig tight_small = ooc_small;
  tight_small.virtual_texture_cache.gpu_cache_budget_bytes = 256ull * 1024ull;
  tight_small.ooc_instance_partition.max_resident_slots = 2u;

  b::EngineConfig mk_opts = large_opts;
  mk_opts.scheduler = b::PathScheduler::megakernel;

  b::EngineConfig tight_qoff = tight_small;
  tight_qoff.staged_direct_light_queue = false;

  auto run_custom_scene = [&](const c::SceneSnapshot &target_scene, const b::EngineConfig &opts,
                              c::RenderSettings settings, std::string_view tag, bool check_replay,
                              bool expect_vt, bool expect_ooc, bool expect_part,
                              bool require_nontrivial_alpha) -> RenderedPixels {
    const std::uint32_t spp = 4u;
    b::Engine eng{Device{device.impl_shared()}, opts};
    const auto comp = eng.compile_scene(target_scene, settings);
    require(comp.ok(), std::string{tag} + ": compile_scene failed");
    auto sess = eng.create_session(*comp.scene, settings);
    require(sess != nullptr, std::string{tag} + ": create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(sess->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
            std::string{tag} + ": render_samples failed");
    if (check_replay && !is_cpu) {
      const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
      require(ds && ds->data(), std::string{tag} + ": missing DeviceScene");
      const auto vt = ds->data()->virtual_texture_cache->stats();
      const auto ooc = ds->data()->ooc_accel_cache->stats();
      const auto part = ds->data()->ooc_instance_partition_cache->stats();
      if (expect_vt) {
        require(vt.tiles_reloaded > 0ull && vt.fault_frames_total > 0ull,
                std::string{tag} + ": expected VT reload/fault telemetry");
      } else {
        require(vt.tiles_reloaded == 0ull, std::string{tag} + ": unexpected VT reload");
      }
      if (expect_ooc) {
        require(!ooc.full_residency && ooc.evictions > 0ull && ooc.blas_imports > 0ull,
                std::string{tag} + ": expected OOC eviction telemetry");
      } else {
        require(ooc.full_residency && ooc.evictions == 0ull,
                std::string{tag} + ": unexpected OOC eviction");
      }
      if (expect_part) {
        require(part.loads > part.active_slots && part.evictions > 0ull,
                std::string{tag} + ": expected partition eviction telemetry");
      } else {
        require(part.evictions == 0ull, std::string{tag} + ": unexpected partition eviction");
      }
      std::cout << "  [" << tag << "] vt_reload=" << vt.tiles_reloaded
                << " ooc_ev=" << ooc.evictions << " part_ev=" << part.evictions << '\n';
    }
    auto px = audit_sink_and_extract(sink, spp, tag, require_nontrivial_alpha);
    for (std::size_t i = 0u; i < 32u * 32u; ++i) {
      const float r = px.rgba[i * 4u + 0u];
      const float g = px.rgba[i * 4u + 1u];
      const float bl = px.rgba[i * 4u + 2u];
      // xyz3 allows negative out-of-sRGB-gamut primaries, but physical luminance Y >= 0.
      const float lum = 0.2126f * r + 0.7152f * g + 0.0722f * bl;
      require(lum >= -1.0e-5f,
              std::string{tag} + ": negative luminance detected (Y=" + std::to_string(lum) +
                  ", rgb=" + std::to_string(r) + "," + std::to_string(g) + "," +
                  std::to_string(bl) + ") at pixel " + std::to_string(i));
    }
    return px;
  };

  auto render_spp_scene = [&](const c::SceneSnapshot &target_scene, const b::EngineConfig &opts,
                              c::RenderSettings settings, std::uint32_t spp,
                              std::string_view tag) -> RenderedPixels {
    b::Engine eng{Device{device.impl_shared()}, opts};
    const auto comp = eng.compile_scene(target_scene, settings);
    require(comp.ok(), std::string{tag} + ": compile_scene failed");
    auto sess = eng.create_session(*comp.scene, settings);
    require(sess != nullptr, std::string{tag} + ": create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(sess->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
            std::string{tag} + ": render_samples failed");
    return audit_sink_and_extract(sink, spp, tag, false);
  };

  auto assert_strict_match = [&](const RenderedPixels &a, const RenderedPixels &b_px,
                                 std::string_view tag) {
    const auto d = compare_rendered_pixels(a, b_px, tag);
    std::cout << "    [" << tag << "] max_rgb=" << d.max_rgb_abs_diff
              << " mean_rgb=" << d.mean_rgb_abs_diff
              << " mixed=" << d.mixed_tol_outliers
              << " atomic_out=" << d.atomic_tol_outliers
              << " max_alpha=" << d.max_alpha_abs_diff << '\n';
    require(d.alpha_1e5_outliers == 0u && d.max_alpha_abs_diff <= 1.0e-5f &&
                d.mixed_tol_outliers == 0u && d.atomic_tol_outliers == 0u &&
                d.max_rgb_abs_diff <= (is_cpu ? 1.0e-5f : 5.0e-4f),
            std::string{tag} + ": strict parity failed (max_rgb=" +
                std::to_string(d.max_rgb_abs_diff) + ", mixed=" +
                std::to_string(d.mixed_tol_outliers) + ")");
  };

  auto float_ulp_distance = [](float a, float b_val) -> std::uint64_t {
    auto to_ordered = [](float x) -> std::int64_t {
      const auto bits = std::bit_cast<std::uint32_t>(x);
      if ((bits & 0x80000000u) != 0u) {
        return -static_cast<std::int64_t>(bits & 0x7fffffffu);
      }
      return static_cast<std::int64_t>(bits);
    };
    const std::int64_t diff = to_ordered(a) - to_ordered(b_val);
    return static_cast<std::uint64_t>(diff < 0 ? -diff : diff);
  };

  // Preserves strict 1e-5f CPU tolerance for low/mid-dynamic-range pixels while
  // locating peak ULP / bright-highlight FMA order differences across schedulers.
  auto assert_cross_scheduler_match = [&](const RenderedPixels &a, const RenderedPixels &b_px,
                                          std::string_view tag) {
    if (!is_cpu) {
      assert_strict_match(a, b_px, tag);
      return;
    }
    const auto d = compare_rendered_pixels(a, b_px, tag);
    float low_max_abs = 0.0f;
    double high_max_rel = 0.0;
    std::uint64_t high_max_ulp = 0ull;
    std::size_t peak_ch = 0u;
    std::uint64_t peak_ulp = 0ull;
    for (std::size_t i = 0u; i < 32u * 32u; ++i) {
      const std::uint32_t px = static_cast<std::uint32_t>(i % 32u);
      const std::uint32_t py = static_cast<std::uint32_t>(i / 32u);
      for (std::size_t ch = 0u; ch < 3u; ++ch) {
        const float av = a.rgba[i * 4u + ch];
        const float bv = b_px.rgba[i * 4u + ch];
        const float abs_diff = std::abs(av - bv);
        const float scale = std::max(std::abs(av), std::abs(bv));
        const std::uint64_t ulp = float_ulp_distance(av, bv);
        if (px == d.max_rgb_x && py == d.max_rgb_y && abs_diff == d.max_rgb_abs_diff) {
          peak_ch = ch;
          peak_ulp = ulp;
        }
        if (scale <= 1.0f) {
          low_max_abs = std::max(low_max_abs, abs_diff);
        } else {
          high_max_rel = std::max(high_max_rel, static_cast<double>(abs_diff) / scale);
          high_max_ulp = std::max(high_max_ulp, ulp);
        }
      }
    }
    std::cout << "    [" << tag << "] max_rgb=" << d.max_rgb_abs_diff
              << " peak=(" << d.max_rgb_x << "," << d.max_rgb_y << ") ch=" << peak_ch
              << " ref=" << d.ref_val << " test=" << d.test_val << " ulp=" << peak_ulp
              << " low_max=" << low_max_abs << " high_rel=" << high_max_rel
              << " high_ulp=" << high_max_ulp << " mixed=" << d.mixed_tol_outliers
              << " atomic_out=" << d.atomic_tol_outliers
              << " max_alpha=" << d.max_alpha_abs_diff << '\n';
    require(d.alpha_1e5_outliers == 0u && d.max_alpha_abs_diff <= 1.0e-5f &&
                d.mixed_tol_outliers == 0u && d.atomic_tol_outliers == 0u &&
                low_max_abs <= 1.0e-5f && high_max_rel <= 1.0e-5 && high_max_ulp <= 128ull,
            std::string{tag} + ": cross-scheduler ULP parity failed");
  };

  // Sub-test 6A: Isolated point-light + flat Lambertian receiver (no background, no transparency,
  // invisible delta emitter): proves exact 1x emission weighting and queue ON/OFF & PT parity.
  {
    c::SceneSnapshot pt_scene;
    pt_scene.world_sampling = c::WorldSampling::none;
    pt_scene.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = "ReceiverDiff",
                        .shader = make_solid_diffuse_shader({0.5f, 0.5f, 0.5f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
    pt_scene.geometries.emplace(
        c::GeometryId{1u},
        make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 2.0f, 2.0f, 2u, 2u, c::MaterialId{1u}));
    pt_scene.instances.emplace(
        c::InstanceId{1u},
        c::InstanceDesc{.geometry = c::GeometryId{1u},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
    psycles::Mat4f light_tfm;
    light_tfm.elements[14] = 2.0f;
    pt_scene.lights.emplace(
        c::LightId{1u},
        c::LightDesc{.name = "IsolatedPoint",
                     .type = c::LightType::point,
                     .transform = light_tfm,
                     .color = {1.0f, 1.0f, 1.0f},
                     .power = 16.0f * 3.1415926535897932f * 3.1415926535897932f,
                     .size = 0.0f,
                     .normalize = true,
                     .use_mis = false,
                     .cast_shadow = true});
    psycles::Mat4f cam_tfm;
    cam_tfm.elements[14] = 4.0f;
    pt_scene.cameras.emplace(
        c::CameraId{1u},
        c::CameraDesc{.projection = c::CameraProjection::orthographic,
                      .transform = cam_tfm,
                      .orthographic_scale = 3.0f});
    pt_scene.active_camera = c::CameraId{1u};

    const b::EngineConfig qon_opts{
        .next_event_estimation = true,
        .scheduler = b::PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 2048u,
        .staged_direct_light_queue = true};
    b::EngineConfig qoff_opts = qon_opts;
    qoff_opts.staged_direct_light_queue = false;
    b::EngineConfig iso_mk_opts = qon_opts;
    iso_mk_opts.scheduler = b::PathScheduler::megakernel;

    for (const std::string_view spec : {"srgb", "xyz3"}) {
      auto make_iso_settings = [&](std::string_view plugin) {
        auto s = make_render_settings(plugin, 0u, false, false, 0u, 0u);
        s.integrator.spectrum = {.plugin_name = std::string{spec}};
        s.integrator.nee_ris_candidates = 1u;
        return s;
      };
      const auto pt_ref = render_spp_scene(
          pt_scene, qon_opts, make_iso_settings("path"), 4u,
          std::string{"iso_pt_"} + std::string{spec});
      const auto dl_qon = render_spp_scene(
          pt_scene, qon_opts, make_iso_settings("direct_lighting"), 4u,
          std::string{"iso_dl_qon_"} + std::string{spec});
      const auto dl_qoff = render_spp_scene(
          pt_scene, qoff_opts, make_iso_settings("direct_lighting"), 4u,
          std::string{"iso_dl_qoff_"} + std::string{spec});
      const auto dl_mk = render_spp_scene(
          pt_scene, iso_mk_opts, make_iso_settings("direct_lighting"), 4u,
          std::string{"iso_dl_mk_"} + std::string{spec});

      const float single_lo = (spec == "srgb") ? 0.485f : 0.46f;
      const float single_hi = (spec == "srgb") ? 0.515f : 0.54f;
      const std::size_t center_idx = (16u * 32u + 16u) * 4u;
      for (std::size_t ch = 0u; ch < 3u; ++ch) {
        const float val = dl_qon.rgba[center_idx + ch];
        require(val >= single_lo && val <= single_hi,
                std::string{"iso_dl single-count check failed ("} + std::string{spec} +
                    "): center ch=" + std::to_string(ch) + " val=" + std::to_string(val));
      }
      assert_strict_match(pt_ref, dl_qon, std::string{"iso_pt_vs_dl_qon_"} + std::string{spec});
      assert_strict_match(dl_qon, dl_qoff, std::string{"iso_dl_qon_vs_qoff_"} + std::string{spec});
      assert_strict_match(dl_qon, dl_mk, std::string{"iso_dl_qon_vs_mk_"} + std::string{spec});
    }
  }

  // Sub-test 6B: Large-area planar light (use_mis=true, camera-invisible) proving direct_lighting
  // uses unit NEE weight 1.0 even under default DirectLightSampling::multiple_importance_sampling.
  {
    c::SceneSnapshot area_scene;
    area_scene.world_sampling = c::WorldSampling::none;
    area_scene.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = "ReceiverDiff",
                        .shader = make_solid_diffuse_shader({0.5f, 0.5f, 0.5f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
    area_scene.geometries.emplace(
        c::GeometryId{1u},
        make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 2.0f, 2.0f, 2u, 2u, c::MaterialId{1u}));
    area_scene.instances.emplace(
        c::InstanceId{1u},
        c::InstanceDesc{.geometry = c::GeometryId{1u},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
    psycles::Mat4f area_tfm;
    area_tfm.elements[14] = 1.2f;
    area_scene.lights.emplace(
        c::LightId{1u},
        c::LightDesc{.name = "LargeArea",
                     .type = c::LightType::area,
                     .transform = area_tfm,
                     .color = {1.0f, 1.0f, 1.0f},
                     .power = 40.0f,
                     .size = 2.4f,
                     .size_y = 2.4f,
                     .normalize = true,
                     .is_sphere = false,
                     .use_mis = true,
                     .cast_shadow = true,
                     .visibility_mask = c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera)});
    psycles::Mat4f cam_tfm;
    cam_tfm.elements[14] = 4.0f;
    area_scene.cameras.emplace(
        c::CameraId{1u},
        c::CameraDesc{.projection = c::CameraProjection::orthographic,
                      .transform = cam_tfm,
                      .orthographic_scale = 3.0f});
    area_scene.active_camera = c::CameraId{1u};

    const b::EngineConfig qon_opts{
        .next_event_estimation = true,
        .scheduler = b::PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 2048u,
        .staged_direct_light_queue = true};
    b::EngineConfig qoff_opts = qon_opts;
    qoff_opts.staged_direct_light_queue = false;

    auto make_area_settings = [&](std::string_view plugin, c::DirectLightSampling dls) {
      auto s = make_render_settings(plugin, 0u, false, false, 0u, 0u);
      s.integrator.spectrum = {.plugin_name = "xyz3"};
      s.integrator.direct_light_sampling = dls;
      s.integrator.nee_ris_candidates = 1u;
      return s;
    };
    const auto dl_mis_qon = render_spp_scene(
        area_scene, qon_opts,
        make_area_settings("direct_lighting", c::DirectLightSampling::multiple_importance_sampling),
        4u, "area_dl_mis_qon");
    const auto dl_mis_qoff = render_spp_scene(
        area_scene, qoff_opts,
        make_area_settings("direct_lighting", c::DirectLightSampling::multiple_importance_sampling),
        4u, "area_dl_mis_qoff");
    const auto dl_nee_qon = render_spp_scene(
        area_scene, qon_opts,
        make_area_settings("direct_lighting", c::DirectLightSampling::next_event_estimation),
        4u, "area_dl_nee_qon");
    const auto pt_nee_qon = render_spp_scene(
        area_scene, qon_opts,
        make_area_settings("path", c::DirectLightSampling::next_event_estimation),
        4u, "area_pt_nee_qon");

    assert_strict_match(dl_mis_qon, dl_mis_qoff, "area_dl_mis_qon_vs_qoff");
    assert_strict_match(dl_mis_qon, dl_nee_qon, "area_dl_mis_vs_dl_nee");
    assert_strict_match(dl_nee_qon, pt_nee_qon, "area_dl_nee_vs_pt_nee");

    const auto dl_32 = render_spp_scene(
        area_scene, qon_opts,
        make_area_settings("direct_lighting", c::DirectLightSampling::multiple_importance_sampling),
        32u, "area_dl_mis_32spp");
    const auto pt_32 = render_spp_scene(
        area_scene, qon_opts,
        make_area_settings("path", c::DirectLightSampling::multiple_importance_sampling),
        32u, "area_pt_mis_32spp");
    const double rel_diff = std::abs(dl_32.mean_lum - pt_32.mean_lum) / pt_32.mean_lum;
    std::cout << "    [area 32spp energy] dl_lum=" << dl_32.mean_lum
              << " pt_mis_lum=" << pt_32.mean_lum << " rel_diff=" << rel_diff << '\n';
    require(rel_diff <= 0.03,
            "large area direct_lighting vs PT(MIS) luminance diverged: rel_diff=" +
                std::to_string(rel_diff));
  }

  // Sub-test 6D: Constant-only world + flat diffuse receiver (un-distributed vs portal-distributed):
  // proves un-distributed constant worlds receive exact 1x illumination matching PT(max_bounces=0)
  // and portal-distributed worlds do not double-count.
  {
    c::SceneSnapshot env_scene;
    env_scene.materials.emplace(
        c::MaterialId{100u},
        c::MaterialDesc{.name = "ConstWorld",
                        .shader = make_solid_background_shader({0.4f, 0.5f, 0.6f}, 1.0f),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
    env_scene.world_shader = c::MaterialId{100u};
    env_scene.world_sampling = c::WorldSampling::automatic;
    env_scene.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = "ReceiverDiff",
                        .shader = make_solid_diffuse_shader({0.5f, 0.5f, 0.5f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
    env_scene.geometries.emplace(
        c::GeometryId{1u},
        make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 2.0f, 2.0f, 2u, 2u, c::MaterialId{1u}));
    env_scene.instances.emplace(
        c::InstanceId{1u},
        c::InstanceDesc{.geometry = c::GeometryId{1u},
                        .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
    psycles::Mat4f cam_tfm;
    cam_tfm.elements[14] = 4.0f;
    env_scene.cameras.emplace(
        c::CameraId{1u},
        c::CameraDesc{.projection = c::CameraProjection::orthographic,
                      .transform = cam_tfm,
                      .orthographic_scale = 3.0f});
    env_scene.active_camera = c::CameraId{1u};

    const b::EngineConfig qon_opts{
        .next_event_estimation = true,
        .scheduler = b::PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 2048u,
        .staged_direct_light_queue = true};
    b::EngineConfig qoff_opts = qon_opts;
    qoff_opts.staged_direct_light_queue = false;
    b::EngineConfig env_mk_opts = qon_opts;
    env_mk_opts.scheduler = b::PathScheduler::megakernel;

    {
      b::Engine check_eng{Device{device.impl_shared()}, qon_opts};
      const auto check_comp = check_eng.compile_scene(env_scene);
      require(check_comp.ok(), "env_scene compile failed");
      const auto *ds = dynamic_cast<const bd::DeviceScene *>(check_comp.scene.get());
      require(ds && ds->data() && !ds->data()->environment_in_light_distribution &&
                  ds->data()->light_distribution_count == 0u,
              "constant unlinked world without portal must not be in light_distribution");
    }

    const std::array<float, 3u> expected_rgb{{0.20f, 0.25f, 0.30f}};
    double undist_srgb_lum = 0.0;
    for (const std::string_view spec : {"srgb", "xyz3"}) {
      auto make_env_settings = [&](std::string_view plugin) {
        auto s = make_render_settings(plugin, 0u, false, false, 0u, 0u);
        s.integrator.spectrum = {.plugin_name = std::string{spec}};
        s.integrator.nee_ris_candidates = 1u;
        return s;
      };
      const auto pt_env = render_spp_scene(
          env_scene, qon_opts, make_env_settings("path"), 16u,
          std::string{"const_env_pt_"} + std::string{spec});
      const auto dl_env_qon = render_spp_scene(
          env_scene, qon_opts, make_env_settings("direct_lighting"), 16u,
          std::string{"const_env_dl_qon_"} + std::string{spec});
      const auto dl_env_qoff = render_spp_scene(
          env_scene, qoff_opts, make_env_settings("direct_lighting"), 16u,
          std::string{"const_env_dl_qoff_"} + std::string{spec});
      const auto dl_env_mk = render_spp_scene(
          env_scene, env_mk_opts, make_env_settings("direct_lighting"), 16u,
          std::string{"const_env_dl_mk_"} + std::string{spec});
      if (spec == "srgb") {
        undist_srgb_lum = dl_env_qon.mean_lum;
      }
      const std::size_t center_idx = (16u * 32u + 16u) * 4u;
      const float env_tol = (spec == "srgb") ? 0.01f : 0.03f;
      for (std::size_t ch = 0u; ch < 3u; ++ch) {
        const float val = dl_env_qon.rgba[center_idx + ch];
        require(std::abs(val - expected_rgb[ch]) <= env_tol,
                std::string{"const_env single-count failed ("} + std::string{spec} +
                    "): ch=" + std::to_string(ch) + " val=" + std::to_string(val) +
                    " expected=" + std::to_string(expected_rgb[ch]));
      }
      assert_strict_match(pt_env, dl_env_qon, std::string{"const_env_pt_vs_dl_"} + std::string{spec});
      assert_strict_match(dl_env_qon, dl_env_qoff,
                          std::string{"const_env_qon_vs_qoff_"} + std::string{spec});
      assert_strict_match(dl_env_qon, dl_env_mk,
                          std::string{"const_env_qon_vs_mk_"} + std::string{spec});
    }

    c::SceneSnapshot portal_env_scene = env_scene;
    psycles::Mat4f portal_tfm;
    portal_tfm.elements[14] = 2.0f;
    portal_env_scene.lights.emplace(
        c::LightId{1u},
        c::LightDesc{.name = "SkyPortal",
                     .type = c::LightType::area,
                     .transform = portal_tfm,
                     .size = 16.0f,
                     .size_y = 16.0f,
                     .is_portal = true});
    {
      b::Engine check_eng{Device{device.impl_shared()}, qon_opts};
      const auto check_comp = check_eng.compile_scene(portal_env_scene);
      require(check_comp.ok(), "portal_env_scene compile failed");
      const auto *ds = dynamic_cast<const bd::DeviceScene *>(check_comp.scene.get());
      require(ds && ds->data() && ds->data()->environment_in_light_distribution &&
                  ds->data()->portal_count == 1u,
              "portal constant world must enter light_distribution");
    }
    for (const std::string_view spec : {"srgb", "xyz3"}) {
      auto make_portal_settings = [&](std::string_view plugin, c::DirectLightSampling dls) {
        auto s = make_render_settings(plugin, 0u, false, false, 0u, 0u);
        s.integrator.spectrum = {.plugin_name = std::string{spec}};
        s.integrator.direct_light_sampling = dls;
        s.integrator.nee_ris_candidates = 1u;
        return s;
      };
      const auto dl_portal_qon = render_spp_scene(
          portal_env_scene, qon_opts,
          make_portal_settings("direct_lighting", c::DirectLightSampling::multiple_importance_sampling),
          16u, std::string{"portal_env_dl_qon_"} + std::string{spec});
      const auto dl_portal_qoff = render_spp_scene(
          portal_env_scene, qoff_opts,
          make_portal_settings("direct_lighting", c::DirectLightSampling::multiple_importance_sampling),
          16u, std::string{"portal_env_dl_qoff_"} + std::string{spec});
      const auto pt_portal_nee = render_spp_scene(
          portal_env_scene, qon_opts,
          make_portal_settings("path", c::DirectLightSampling::next_event_estimation),
          16u, std::string{"portal_env_pt_nee_"} + std::string{spec});
      assert_strict_match(dl_portal_qon, dl_portal_qoff,
                          std::string{"portal_env_qon_vs_qoff_"} + std::string{spec});
      assert_strict_match(dl_portal_qon, pt_portal_nee,
                          std::string{"portal_env_dl_vs_pt_nee_"} + std::string{spec});
      const double lum_rel = std::abs(dl_portal_qon.mean_lum - undist_srgb_lum) / undist_srgb_lum;
      if (spec == "srgb") {
        std::cout << "    [const_env no-double-count] undist_lum=" << undist_srgb_lum
                  << " portal_lum=" << dl_portal_qon.mean_lum << " rel=" << lum_rel << '\n';
        require(lum_rel <= 0.05,
                "portal-distributed world energy deviated from undistributed world (double count?): rel=" +
                    std::to_string(lum_rel));
      }
    }
  }

  // Sub-test 6C: Complex VT/OOC/Partition scene (make_multi_replay_scene) residency replay & ablation.
  auto make_complex_settings = [&](std::string_view plugin, bool transparent_bg,
                                   c::DirectLightSampling dls,
                                   std::uint32_t ris_candidates) {
    auto s = make_render_settings(plugin, 0u, false, transparent_bg, 0u, 0u);
    s.integrator.spectrum = {.plugin_name = "xyz3"};
    s.integrator.direct_light_sampling = dls;
    s.integrator.nee_ris_candidates = ris_candidates;
    return s;
  };
  const auto dl_default_settings = make_complex_settings(
      "direct_lighting", true, c::DirectLightSampling::multiple_importance_sampling, 0u);
  const auto ref_px = run_custom_scene(
      scene, large_opts, dl_default_settings, "dl_xyz3_large", true, false, false, false, true);
  struct Variant {
    const char *tag;
    const b::EngineConfig *opts;
    bool vt;
    bool ooc;
    bool part;
  };
  const std::array<Variant, 6u> variants{{
      {"dl_xyz3_megakernel", &mk_opts, false, false, false},
      {"dl_xyz3_vt_small", &vt_small, true, false, false},
      {"dl_xyz3_ooc_small", &ooc_small, false, true, false},
      {"dl_xyz3_part_small", &part_small, false, false, true},
      {"dl_xyz3_tight_small", &tight_small, true, true, true},
      {"dl_xyz3_tight_qoff", &tight_qoff, true, true, true},
  }};
  for (const auto &v : variants) {
    const auto px = run_custom_scene(
        scene, *v.opts, dl_default_settings, v.tag, true, v.vt, v.ooc, v.part, true);
    if (v.opts == &mk_opts) {
      assert_cross_scheduler_match(ref_px, px, v.tag);
    } else {
      assert_strict_match(ref_px, px, v.tag);
    }
  }

  // Isolated WorldBg = 0 control: exact NEE parity between direct_lighting and path(max_bounces=0).
  {
    auto zero_bg_scene = scene;
    zero_bg_scene.materials.at(c::MaterialId{100u}).shader =
        make_solid_background_shader({0.0f, 0.0f, 0.0f}, 0.0f);
    const auto dl_zero_mis_1r = run_custom_scene(
        zero_bg_scene, tight_small,
        make_complex_settings(
            "direct_lighting", true, c::DirectLightSampling::multiple_importance_sampling, 1u),
        "zero_bg_dl_mis_1ris", true, true, true, true, true);
    const auto dl_zero_nee_1r = run_custom_scene(
        zero_bg_scene, tight_small,
        make_complex_settings(
            "direct_lighting", true, c::DirectLightSampling::next_event_estimation, 1u),
        "zero_bg_dl_nee_1ris", true, true, true, true, true);
    const auto pt_zero_nee_1r = run_custom_scene(
        zero_bg_scene, tight_small,
        make_complex_settings(
            "path", true, c::DirectLightSampling::next_event_estimation, 1u),
        "zero_bg_pt_nee_1ris", true, true, true, true, true);
    assert_strict_match(dl_zero_mis_1r, dl_zero_nee_1r, "zero_bg_dl_mis_vs_dl_nee");
    assert_strict_match(dl_zero_nee_1r, pt_zero_nee_1r, "zero_bg_dl_nee_vs_pt_nee");
  }

  // Preserved original non-zero WorldBg = (0.05, 0.06, 0.08) * 0.4 comparison:
  // direct_lighting (MIS default) == direct_lighting (NEE), and full diff telemetry vs PT (NEE / MIS).
  const auto dl_mis_1r = run_custom_scene(
      scene, tight_small,
      make_complex_settings(
          "direct_lighting", true, c::DirectLightSampling::multiple_importance_sampling, 1u),
      "complex_dl_mis_1ris", true, true, true, true, true);
  const auto dl_nee_1r = run_custom_scene(
      scene, tight_small,
      make_complex_settings(
          "direct_lighting", true, c::DirectLightSampling::next_event_estimation, 1u),
      "complex_dl_nee_1ris", true, true, true, true, true);
  const auto pt_nee_1r = run_custom_scene(
      scene, tight_small,
      make_complex_settings(
          "path", true, c::DirectLightSampling::next_event_estimation, 1u),
      "complex_pt_nee_1ris", true, true, true, true, true);
  assert_strict_match(dl_mis_1r, dl_nee_1r, "complex_dl_mis_vs_dl_nee");
  {
    const auto nee_d = compare_rendered_pixels(dl_nee_1r, pt_nee_1r, "complex_dl_nee_vs_pt_nee");
    const double rel_lum_diff = std::abs(dl_nee_1r.mean_lum - pt_nee_1r.mean_lum) / pt_nee_1r.mean_lum;
    std::cout << "    [complex_dl_nee_vs_pt_nee] dl_lum=" << dl_nee_1r.mean_lum
              << " pt_nee_lum=" << pt_nee_1r.mean_lum
              << " rel_lum=" << rel_lum_diff
              << " max_rgb=" << nee_d.max_rgb_abs_diff
              << " peak=(" << nee_d.max_rgb_x << "," << nee_d.max_rgb_y << ")"
              << " mean_rgb=" << nee_d.mean_rgb_abs_diff
              << " mixed=" << nee_d.mixed_tol_outliers
              << " max_alpha=" << nee_d.max_alpha_abs_diff << '\n';
    require(nee_d.alpha_1e5_outliers == 0u && nee_d.max_alpha_abs_diff <= 1.0e-5f &&
                rel_lum_diff <= 0.01 && nee_d.max_rgb_abs_diff <= 0.02f &&
                nee_d.mean_rgb_abs_diff <= 5.0e-4f,
            "complex dl(NEE) vs pt(NEE) residual exceeded bound (max_rgb=" +
                std::to_string(nee_d.max_rgb_abs_diff) + ")");
  }

  // Full diff log against default-MIS path(max_bounces=0): PT adds unbiased bounce=1 forward
  // emitter completion (w_nee + w_bsdf = 1) vs direct_lighting pure NEE (w = 1) with matching Alpha.
  const auto pt_mis_1r = run_custom_scene(
      scene, tight_small,
      make_complex_settings(
          "path", true, c::DirectLightSampling::multiple_importance_sampling, 1u),
      "complex_pt_mis_1ris", true, true, true, true, true);
  const auto mis_d = compare_rendered_pixels(dl_mis_1r, pt_mis_1r, "complex_dl_vs_pt_mis");
  std::cout << "    [complex dl vs pt(MIS)] dl_lum=" << dl_mis_1r.mean_lum
            << " pt_mis_lum=" << pt_mis_1r.mean_lum
            << " max_rgb=" << mis_d.max_rgb_abs_diff
            << " mean_rgb=" << mis_d.mean_rgb_abs_diff
            << " mixed=" << mis_d.mixed_tol_outliers
            << " max_alpha=" << mis_d.max_alpha_abs_diff << '\n';
  require(mis_d.alpha_1e5_outliers == 0u && mis_d.max_alpha_abs_diff <= 1.0e-5f,
          "complex dl vs pt(MIS) alpha parity failed");

  const auto albedo_settings = make_complex_settings(
      "debug_albedo", false, c::DirectLightSampling::multiple_importance_sampling, 0u);
  const auto albedo_ref = run_custom_scene(
      scene, large_opts, albedo_settings, "albedo_xyz3_large", true, false, false, false, false);
  const auto albedo_tight = run_custom_scene(
      scene, tight_small, albedo_settings, "albedo_xyz3_tight", true, true, true, true, false);
  assert_strict_match(albedo_ref, albedo_tight, "albedo_xyz3_parity");
}

void test_finite_angle_distant_light_mis(Device &device, bool) {
  std::cout << "[Test 7] Finite-angle distant light cone sampling & forward MIS (7 custom integrators)...\n";
  auto make_sun_scene = [](float sun_angle, bool use_mis) {
    c::SceneSnapshot s;
    s.world_sampling = c::WorldSampling::none;
    s.materials.emplace(
        c::MaterialId{1u},
        c::MaterialDesc{.name = "MatteReceiver",
                        .shader = make_solid_diffuse_shader({0.70f, 0.70f, 0.70f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
    s.materials.emplace(
        c::MaterialId{2u},
        c::MaterialDesc{.name = "DarkOccluder",
                        .shader = make_solid_diffuse_shader({0.04f, 0.04f, 0.04f}),
                        .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});
    {
      c::ShaderGraph glossy;
      const auto gnode = glossy.add_node(nc::glossy_bsdf, "G");
      require(glossy.set_input(gnode, "Color", c::SocketValue::color({0.80f, 0.80f, 0.80f})) &&
                  glossy.set_input(gnode, "Roughness", c::SocketValue::floating(0.12f)),
              "glossy_sun_mat");
      glossy.set_root(c::ShaderDomain::surface, c::OutputRef{gnode, "Closure"});
      s.materials.emplace(
          c::MaterialId{3u},
          c::MaterialDesc{.name = "GlossyReceiver",
                          .shader = std::move(glossy),
                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 2u}});
    }
    {
      c::ShaderGraph dim_em;
      const auto enode = dim_em.add_node(nc::emission, "DimEm");
      require(dim_em.set_input(enode, "Color", c::SocketValue::color({1.0e-4f, 1.0e-4f, 1.0e-4f})) &&
                  dim_em.set_input(enode, "Strength", c::SocketValue::floating(1.0f)),
              "dim_em_mat");
      dim_em.set_root(c::ShaderDomain::surface, c::OutputRef{enode, "Closure"});
      s.materials.emplace(
          c::MaterialId{4u},
          c::MaterialDesc{.name = "DimHiddenEmitter",
                          .shader = std::move(dim_em),
                          .source_metadata = c::MaterialSourceMetadata{.shader_index = 3u}});
    }

    std::uint32_t obj_idx = 0u;
    auto add_geo = [&](c::GeometryId gid, c::InstanceId iid, c::TriangleMeshDesc mesh,
                       std::uint8_t vis = c::all_ray_visibility) {
      s.geometries.emplace(gid, std::move(mesh));
      s.instances.emplace(
          iid,
          c::InstanceDesc{.geometry = gid,
                          .visibility_mask = vis,
                          .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});
    };

    // Diffuse receiver strip on the left + elevated occluder bar + glossy strip on the right.
    add_geo(c::GeometryId{1u}, c::InstanceId{1u},
            make_uv_grid_mesh(-0.76f, 0.0f, 0.0f, 0.68f, 1.40f, 4u, 4u, c::MaterialId{1u}));
    add_geo(c::GeometryId{2u}, c::InstanceId{2u},
            make_uv_grid_mesh(-0.76f, 0.25f, 2.20f, 0.48f, 0.16f, 2u, 2u, c::MaterialId{2u}));
    add_geo(c::GeometryId{3u}, c::InstanceId{3u},
            make_uv_grid_mesh(0.76f, 0.0f, 0.0f, 0.68f, 1.40f, 4u, 4u, c::MaterialId{3u}));
    // 2 hidden dim quads (4 emissive triangles) below opaque floor to exercise selection PDF dilution.
    add_geo(c::GeometryId{4u}, c::InstanceId{4u},
            make_uv_grid_mesh(0.0f, 0.0f, -1.50f, 0.40f, 0.40f, 2u, 1u,
                              c::MaterialId{4u}, 0.0f, true),
            c::all_ray_visibility & ~c::visibility_bit(c::RayVisibility::camera));

    // Sun axis_z = (0.0, 0.24, 0.970772888) (unit length, tilted slightly toward +Y/+Z).
    psycles::Mat4f sun_tfm;
    sun_tfm.elements[0] = 1.0f;
    sun_tfm.elements[1] = 0.0f;
    sun_tfm.elements[2] = 0.0f;
    sun_tfm.elements[4] = 0.0f;
    sun_tfm.elements[5] = 0.970772888f;
    sun_tfm.elements[6] = -0.24f;
    sun_tfm.elements[8] = 0.0f;
    sun_tfm.elements[9] = 0.24f;
    sun_tfm.elements[10] = 0.970772888f;
    s.lights.emplace(
        c::LightId{1u},
        c::LightDesc{.name = "SoftSun",
                     .type = c::LightType::distant,
                     .transform = sun_tfm,
                     .color = {1.0f, 0.95f, 0.88f},
                     .power = 6.0f,
                     .angle = sun_angle,
                     .normalize = true,
                     .use_mis = use_mis,
                     .cast_shadow = true,
                     .visibility_mask = c::all_ray_visibility &
                                        ~c::visibility_bit(c::RayVisibility::camera)});

    psycles::Mat4f cam_tfm;
    cam_tfm.elements[14] = 5.0f;
    s.cameras.emplace(
        c::CameraId{1u},
        c::CameraDesc{.projection = c::CameraProjection::orthographic,
                      .transform = cam_tfm,
                      .orthographic_scale = 3.6f});
    s.active_camera = c::CameraId{1u};
    return s;
  };

  const b::EngineConfig opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 2048u};
  auto render = [&](const c::SceneSnapshot &sc, std::string_view plugin,
                    std::uint32_t spp, bool use_nrc = false,
                    std::optional<std::uint32_t> gdpt_recon_mode = std::nullopt,
                    std::optional<std::uint32_t> nrc_mode_override = std::nullopt) -> RenderedPixels {
    auto s = make_render_settings(plugin, 3u, use_nrc, true, 2u, 1u);
    s.integrator.integrator_config.mlt_bootstrap_samples = 512u;
    s.integrator.integrator_config.mlt_num_chains = 64u;
    if (gdpt_recon_mode.has_value()) {
      s.integrator.integrator_config.gdpt_reconstruct_mode = *gdpt_recon_mode;
    }
    if (nrc_mode_override.has_value()) {
      auto &ncfg = s.integrator.integrator_config;
      ncfg.nrc_mode = *nrc_mode_override;
      ncfg.nrc_train_batch_size = 512u;
      ncfg.nrc_warmup_steps = 4u;
      ncfg.nrc_train_steps_per_pass = 2u;
      ncfg.nrc_hash_table_log2 = 12u;
    }
    s.integrator.nee_ris_candidates = 1u;
    b::Engine eng{Device{device.impl_shared()}, opts};
    const auto comp = eng.compile_scene(sc, s);
    require(comp.ok(), std::string{plugin} + " sun test compile_scene failed");
    auto sess = eng.create_session(*comp.scene, s);
    require(sess != nullptr, std::string{plugin} + " sun test create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(sess->render_samples({.first = 0u, .count = spp, .offset = 0u, .total = spp}, sink),
            std::string{plugin} + " sun test render_samples failed");
    return audit_sink_and_extract(sink, spp, std::string{"sun_"} + std::string{plugin}, false);
  };

  const auto soft_scene = make_sun_scene(0.14f, true);
  const auto hard_scene = make_sun_scene(0.0f, false);

  auto count_penumbra_pixels = [](const RenderedPixels &px) -> std::uint32_t {
    auto lum_at = [&](std::uint32_t x, std::uint32_t y) -> double {
      const std::size_t idx = (static_cast<std::size_t>(y) * 32u + x) * 4u;
      return 0.2126 * px.rgba[idx + 0u] + 0.7152 * px.rgba[idx + 1u] + 0.0722 * px.rgba[idx + 2u];
    };
    double lit_sum = 0.0;
    std::uint32_t lit_cnt = 0u;
    for (std::uint32_t y = 4u; y <= 8u; ++y) {
      for (std::uint32_t x = 5u; x <= 12u; ++x) {
        lit_sum += lum_at(x, y);
        ++lit_cnt;
      }
    }
    const double lit_lum = lit_sum / static_cast<double>(lit_cnt);
    std::uint32_t penumbra = 0u;
    for (std::uint32_t y = 9u; y <= 24u; ++y) {
      for (std::uint32_t x = 5u; x <= 12u; ++x) {
        const double l = lum_at(x, y);
        if (l > 0.12 * lit_lum && l < 0.88 * lit_lum) {
          ++penumbra;
        }
      }
    }
    return penumbra;
  };

  const auto bdpt_soft = render(soft_scene, "bdpt", 16u);
  const auto bdpt_hard = render(hard_scene, "bdpt", 16u);
  const std::uint32_t soft_pen = count_penumbra_pixels(bdpt_soft);
  const std::uint32_t hard_pen = count_penumbra_pixels(bdpt_hard);
  std::cout << "  [sun penumbra] bdpt_soft=" << soft_pen << " bdpt_hard=" << hard_pen << '\n';
  require(soft_pen > hard_pen,
          "finite-angle distant light did not produce a broader soft penumbra than angle=0 (soft=" +
              std::to_string(soft_pen) + ", hard=" + std::to_string(hard_pen) + ")");

  struct SunStats {
    double signed_mean_lum{};
    double min_lum{};
    double max_lum{};
    double sky_max{};
    double sky_alpha_max{};
  };
  const auto path_ref = render(soft_scene, "path", 64u);
  auto stats_of = [](const RenderedPixels &px, std::string_view tag,
                     bool allow_poisson_ringing) -> SunStats {
    SunStats st{};
    st.min_lum = std::numeric_limits<double>::infinity();
    st.max_lum = -std::numeric_limits<double>::infinity();
    double lum_sum = 0.0;
    for (std::uint32_t y = 0u; y < 32u; ++y) {
      for (std::uint32_t x = 0u; x < 32u; ++x) {
        const std::size_t idx = (static_cast<std::size_t>(y) * 32u + x) * 4u;
        const float r = px.rgba[idx + 0u];
        const float g = px.rgba[idx + 1u];
        const float bl = px.rgba[idx + 2u];
        const float a = px.rgba[idx + 3u];
        const double lum = 0.2126 * r + 0.7152 * g + 0.0722 * bl;
        lum_sum += lum;
        st.min_lum = std::min(st.min_lum, lum);
        st.max_lum = std::max(st.max_lum, lum);
        if (x == 0u || x == 31u) {
          st.sky_max = std::max(
              st.sky_max, static_cast<double>(std::max({std::abs(r), std::abs(g), std::abs(bl)})));
          st.sky_alpha_max = std::max(st.sky_alpha_max, static_cast<double>(std::abs(a)));
        }
      }
    }
    st.signed_mean_lum = lum_sum / (32.0 * 32.0);
    const double min_floor = allow_poisson_ringing ? -0.25 : -1.0e-5;
    require(st.min_lum >= min_floor,
            std::string{tag} + ": sun test negative luminance at pixel (min_lum=" +
                std::to_string(st.min_lum) + ")");
    require(st.sky_max <= 1.0e-6,
            std::string{tag} + ": camera ray must not draw distant sun onto open sky (sky_max=" +
                std::to_string(st.sky_max) + ")");
    require(st.sky_alpha_max <= 1.0e-5,
            std::string{tag} + ": open sky alpha must stay transparent (sky_alpha_max=" +
                std::to_string(st.sky_alpha_max) + ")");
    return st;
  };
  const auto path_stats = stats_of(path_ref, "path", false);
  std::cout << "  [sun ref path 64spp] signed_mean_lum=" << path_stats.signed_mean_lum
            << " min_lum=" << path_stats.min_lum
            << " max_lum=" << path_stats.max_lum
            << " sky_max=" << path_stats.sky_max
            << " sky_alpha_max=" << path_stats.sky_alpha_max << '\n';

  struct SunCase {
    std::string_view plugin;
    std::string_view tag;
    std::optional<std::uint32_t> gdpt_recon_mode;
    std::optional<std::uint32_t> nrc_mode;
    bool allow_poisson_ringing;
  };
  const std::array<SunCase, 9> sun_cases{{
      {"bdpt", "bdpt", std::nullopt, std::nullopt, false},
      {"pssmlt", "pssmlt", std::nullopt, std::nullopt, false},
      {"mmlt", "mmlt", std::nullopt, std::nullopt, false},
      {"veach_mlt", "veach_mlt", std::nullopt, std::nullopt, false},
      {"gdpt", "gdpt_primal", 2u, std::nullopt, false},
      {"gdpt", "gdpt", std::nullopt, std::nullopt, true},
      {"restir_pt", "restir_pt", std::nullopt, std::nullopt, false},
      {"nrc", "nrc_path_only", std::nullopt, 2u, false},
      {"nrc", "nrc", std::nullopt, 0u, false},
  }};
  for (const auto &sc : sun_cases) {
    const auto px =
        (sc.plugin == "bdpt")
            ? bdpt_soft
            : render(soft_scene, sc.plugin, 16u, false, sc.gdpt_recon_mode, sc.nrc_mode);
    const auto st = stats_of(px, sc.tag, sc.allow_poisson_ringing);
    const double lum_ratio = st.signed_mean_lum / path_stats.signed_mean_lum;
    std::cout << "  [sun " << sc.tag << " 16spp] signed_mean_lum=" << st.signed_mean_lum
              << " ratio=" << lum_ratio << " min_lum=" << st.min_lum
              << " max_lum=" << st.max_lum << " sky_max=" << st.sky_max
              << " sky_alpha_max=" << st.sky_alpha_max << '\n';
    require(lum_ratio >= 0.65 && lum_ratio <= 1.35,
            std::string{sc.tag} + ": finite-angle sun energy ratio out of range (" +
                std::to_string(lum_ratio) + ")");
    require(st.max_lum <= 3.5 * path_stats.max_lum,
            std::string{sc.tag} + ": extreme glossy sun firefly detected (max_lum=" +
                std::to_string(st.max_lum) + " vs path_max=" +
                std::to_string(path_stats.max_lum) + ")");
  }
}

void test_multi_texture_sampling_floor_no_livelock(Device &device, bool is_cpu) {
  std::cout << "[Test 8] Multi-texture shader under 64 KiB VT sampling floor (no Coro livelock)...\n";
  c::SceneSnapshot scene;
  constexpr std::uint32_t kDim = 512u;
  for (std::uint32_t i = 0u; i < 5u; ++i) {
    scene.images.emplace(
        c::ImageId{i + 1u},
        make_vt_image("tex_" + std::to_string(i) + ".png", kDim, kDim, i));
  }
  c::ShaderGraph graph;
  std::array<c::NodeId, 5u> tex{};
  for (std::uint32_t i = 0u; i < 5u; ++i) {
    tex[i] = vt_fix::add_uv_image_node(graph, c::ImageId{i + 1u});
  }
  const auto m01 = graph.add_node(nc::mix_color, "Mix01");
  const auto m23 = graph.add_node(nc::mix_color, "Mix23");
  const auto m0123 = graph.add_node(nc::mix_color, "Mix0123");
  const auto mall = graph.add_node(nc::mix_color, "MixAll");
  const auto diff = graph.add_node(nc::diffuse_bsdf, "Diff");
  require(graph.set_input(m01, "Factor", c::SocketValue::floating(0.5f)) &&
              graph.connect({tex[0], "Color"}, m01, "A") &&
              graph.connect({tex[1], "Color"}, m01, "B") &&
              graph.set_input(m23, "Factor", c::SocketValue::floating(0.5f)) &&
              graph.connect({tex[2], "Color"}, m23, "A") &&
              graph.connect({tex[3], "Color"}, m23, "B") &&
              graph.set_input(m0123, "Factor", c::SocketValue::floating(0.5f)) &&
              graph.connect({m01, "Color"}, m0123, "A") &&
              graph.connect({m23, "Color"}, m0123, "B") &&
              graph.set_input(mall, "Factor", c::SocketValue::floating(0.2f)) &&
              graph.connect({m0123, "Color"}, mall, "A") &&
              graph.connect({tex[4], "Color"}, mall, "B") &&
              graph.connect({mall, "Color"}, diff, "Color") &&
              graph.set_input(diff, "Roughness", c::SocketValue::floating(0.0f)),
          "failed to build 5-texture shader graph");
  graph.set_root(c::ShaderDomain::surface, c::OutputRef{diff, "Closure"});
  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "FiveTexMat",
                      .shader = std::move(graph),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.geometries.emplace(
      c::GeometryId{1u},
      make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 1.4f, 1.4f, 8u, 8u, c::MaterialId{1u}));
  scene.instances.emplace(
      c::InstanceId{1u},
      c::InstanceDesc{.geometry = c::GeometryId{1u},
                      .source_metadata = c::InstanceSourceMetadata{.object_index = 0u}});
  psycles::Mat4f sun_tfm;
  scene.lights.emplace(
      c::LightId{1u},
      c::LightDesc{.name = "Sun",
                   .type = c::LightType::distant,
                   .transform = sun_tfm,
                   .color = {1.0f, 0.98f, 0.95f},
                   .power = 3.0f,
                   .angle = 0.05f,
                   .normalize = true,
                   .use_mis = true,
                   .cast_shadow = true,
                   .visibility_mask = c::all_ray_visibility &
                                      ~c::visibility_bit(c::RayVisibility::camera)});
  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 4.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::orthographic,
                    .transform = cam_tfm,
                    .orthographic_scale = 3.2f});
  scene.active_camera = c::CameraId{1u};
  scene.world_sampling = c::WorldSampling::none;

  auto run_budget = [&](std::string_view plugin, std::uint64_t vt_budget_bytes,
                        bd::VirtualTextureCacheStats &out_vt) -> RenderedPixels {
    const b::EngineConfig opts{
        .next_event_estimation = true,
        .scheduler = b::PathScheduler::wavefront_staged,
        .wavefront_frame_capacity = 1024u,
        .virtual_texture_cache = {.enabled = true,
                                  .gpu_cache_budget_bytes = vt_budget_bytes,
                                  .physical_tile_size = 64u,
                                  .enable_preflight = false}};
    auto settings = make_render_settings(plugin, 2u, false, true, 0u, 0u);
    settings.integrator.nee_ris_candidates = 1u;
    b::Engine eng{Device{device.impl_shared()}, opts};
    const auto comp = eng.compile_scene(scene, settings);
    require(comp.ok(), std::string{plugin} + ": Test 8 compile_scene failed");
    auto sess = eng.create_session(*comp.scene, settings);
    require(sess != nullptr, std::string{plugin} + ": Test 8 create_session failed");
    psycles::io::MemoryOutputSink sink;
    require(sess->render_samples({.first = 0u, .count = 4u, .offset = 0u, .total = 4u}, sink),
            std::string{plugin} + ": Test 8 render_samples failed");
    const auto *ds = dynamic_cast<const bd::DeviceScene *>(comp.scene.get());
    require(ds && ds->data() && ds->data()->virtual_texture_cache,
            std::string{plugin} + ": Test 8 missing VirtualTextureCache");
    out_vt = ds->data()->virtual_texture_cache->stats();
    return audit_sink_and_extract(sink, 4u, std::string{"floor5tex_"} + std::string{plugin}, false);
  };

  for (const char *plugin : {"path", "restir_pt"}) {
    bd::VirtualTextureCacheStats ref_vt{};
    const auto ref_px = run_budget(plugin, 64ull * 1024ull * 1024ull, ref_vt);
    bd::VirtualTextureCacheStats floor_vt{};
    const auto floor_px = run_budget(plugin, 64ull * 1024ull, floor_vt);
    const auto d = compare_rendered_pixels(ref_px, floor_px, std::string{"floor5tex_"} + plugin);
    std::cout << "  [floor5tex " << plugin << "] cap=" << floor_vt.byte4_cache_capacity
              << " evicted=" << floor_vt.tiles_evicted
              << " reloaded=" << floor_vt.tiles_reloaded
              << " max_rgb=" << d.max_rgb_abs_diff
              << " mixed=" << d.mixed_tol_outliers
              << " max_alpha=" << d.max_alpha_abs_diff << '\n';
    require(floor_vt.byte4_cache_capacity >= 10u,
            std::string{plugin} + ": multi-texture sampling floor collapsed below 10 slots");
    if (!is_cpu) {
      require(floor_vt.tiles_evicted > 0u && floor_vt.tiles_reloaded > 0u,
              std::string{plugin} + ": expected VT eviction/reload under sampling floor");
      require(d.mixed_tol_outliers == 0u && d.alpha_1e5_outliers == 0u,
              std::string{plugin} + ": 64 KiB floor diverged from 64 MiB reference");
    } else {
      require(d.max_rgb_abs_diff <= 1.0e-6f && d.alpha_1e5_outliers == 0u,
              std::string{plugin} + ": CPU floor mismatch");
    }
  }
}

} // namespace

int main(int argc, char **argv) try {
  const std::string_view backend{argc > 1 ? argv[1] : "fallback"};
  Context context{argv[0]};
  auto device = context.create_device(backend);
  const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();
  if (argc > 2) {
    const std::string_view check{argv[2]};
    std::cout << std::unitbuf << "Running " << check << " on " << backend << '\n';
    if (check == "coro_spawn_writeback") { test_coro_spawn_writeback(device); }
    else if (check == "coro_async_tickets") { test_coro_async_tickets(device); }
    else if (check == "coro_async_slots") { test_coro_async_slots(device); }
    else if (check == "coro_async_domain") { test_coro_async_domain(device); }
    else if (check == "coro_auxiliary_memory") { test_auxiliary_wavefront_provider_and_dedup(device, is_cpu); }
    else if (check == "restir_shadow_vt") { test_restir_shadow_vt(device); }
    else if (check == "restir_vt_only") { test_small_budget_multi_integrator_replay(device, is_cpu, true); }
    else if (check == "floor5tex") { test_multi_texture_sampling_floor_no_livelock(device, is_cpu); }
    else if (check == "runner_memory_quote") { test_runner_memory_quote(device); }
    else { throw std::invalid_argument{"Unknown replay check " + std::string{check}}; }
    return EXIT_SUCCESS;
  }
  std::cout << std::unitbuf << "Running test_luisa_custom_integrators_residency_replay on "
            << backend << "...\n";
  test_auxiliary_wavefront_provider_and_dedup(device, is_cpu);
  test_replay_policy_and_live_planning(device, is_cpu);
  test_small_budget_multi_integrator_replay(device, is_cpu);
  test_cross_batch_reuse_and_ooc_trim(device, is_cpu);
  test_recoverable_non_replay_guard(device, is_cpu);
  test_direct_lighting_xyz3_residency_replay(device, is_cpu);
  test_finite_angle_distant_light_mis(device, is_cpu);
  test_multi_texture_sampling_floor_no_livelock(device, is_cpu);
  std::cout << "ALL CUSTOM INTEGRATOR RESIDENCY REPLAY TESTS PASSED on " << backend << '\n';
  return EXIT_SUCCESS;
} catch (const std::exception &e) {
  std::cerr << "FAILED: " << e.what() << '\n';
  return EXIT_FAILURE;
}
