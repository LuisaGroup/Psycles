// SPDX-License-Identifier: Apache-2.0
#include "coro_replay_checks.h"
#include "custom_integrator_replay_fixture.h"

#include "../src/render/integrators/transport/nrc/training.h"
#include "../src/render/schedule/executor.h"
#include "../src/render/schedule/memory/ooc/accel_cache.h"
#include "../src/render/schedule/memory/ooc/instance_partition_cache.h"
#include "../src/render/schedule/memory/render_memory.h"
#include "../src/render/schedule/memory/vt/cache.h"
#include "../src/render/schedule/stage_plan.h"
#include "../src/render/world/compiled_scene.h"
#include "../src/render/world/scene_data.h"

#include <psycles/platform/device_execution.h>
#include <psycles/render/integrators/integrator.h>
#include <psycles/render/schedule/memory/render_memory.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/spectra/cache.h>
#include <psycles/scene/render.h>
#include <psycles/scene/scene.h>

#include <luisa/luisa-compute.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <numbers>
#include <string>
#include <string_view>

namespace psycles::test_support::custom_replay {
namespace {

namespace b = psycles::render;
namespace bd = psycles::render::detail;
using luisa::compute::Device;

// Compact single-shader VT + OOC BLAS + Partition scene so cold Vulkan SPIR-V
// compilation of BDPT, MMLT, and Veach MLT stays compact while exercising all
// three residency replay stages through the real DeviceSession lifecycle.
c::SceneSnapshot make_quote_replay_scene(bool include_partitions) {
  c::SceneSnapshot scene;
  constexpr std::uint32_t kTexDim = 512u;
  scene.images.emplace(c::ImageId{1u}, make_vt_image("quote_diff.png", kTexDim, kTexDim, 0u));

  scene.materials.emplace(
      c::MaterialId{10u},
      c::MaterialDesc{.name = "WorldBg",
                      .shader = make_solid_background_shader({0.0f, 0.0f, 0.0f}, 0.0f),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 0u}});
  scene.world_shader = c::MaterialId{10u};
  scene.world_sampling = c::WorldSampling::none;

  scene.materials.emplace(
      c::MaterialId{1u},
      c::MaterialDesc{.name = "QuoteDiffuse",
                      .shader = make_textured_diffuse_shader(c::ImageId{1u}),
                      .source_metadata = c::MaterialSourceMetadata{.shader_index = 1u}});

  std::uint32_t obj_idx = 0u;
  auto add_mesh = [&](c::GeometryId gid, c::InstanceId iid, c::TriangleMeshDesc mesh) {
    scene.geometries.emplace(gid, std::move(mesh));
    scene.instances.emplace(
        iid,
        c::InstanceDesc{.geometry = gid,
                        .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});
  };
  add_mesh(c::GeometryId{1u}, c::InstanceId{1u},
           make_uv_grid_mesh(0.0f, 0.0f, -0.25f, 1.4f, 1.4f, 32u, 32u, c::MaterialId{1u}));
  add_mesh(c::GeometryId{2u}, c::InstanceId{2u},
           make_uv_grid_mesh(0.0f, 0.0f, 0.50f, 0.8f, 0.8f, 32u, 32u, c::MaterialId{1u}));

  if (include_partitions) {
    const c::GeometryId tpl_gid{3u};
    const c::InstanceId tpl_iid{3u};
    scene.geometries.emplace(
        tpl_gid,
        make_uv_grid_mesh(0.0f, 0.0f, 0.0f, 0.25f, 0.25f, 4u, 4u, c::MaterialId{1u}));
    scene.instances.emplace(
        tpl_iid,
        c::InstanceDesc{.geometry = tpl_gid,
                        .hidden_in_primary_tlas = true,
                        .source_metadata = c::InstanceSourceMetadata{.object_index = obj_idx++}});
    auto part = std::make_shared<c::InstancedPartitionSet>();
    part->templates.push_back({.template_instance_id = tpl_iid, .geometry = tpl_gid});
    for (std::uint32_t cell = 0u; cell < 2u; ++cell) {
      const float cx = cell == 0u ? -0.6f : 0.6f;
      part->cells.push_back({.bounds_min = {cx - 0.3f, -0.3f, 0.1f},
                             .bounds_max = {cx + 0.3f, 0.3f, 0.4f},
                             .first_record = cell,
                             .record_count = 1u});
      c::PartitionedInstanceRecord rec{};
      rec.transform_3x4 = {1.0f, 0.0f, 0.0f, cx,
                           0.0f, 1.0f, 0.0f, 0.0f,
                           0.0f, 0.0f, 1.0f, 0.25f};
      rec.template_index = 0u;
      rec.global_id = cell;
      part->records.push_back(rec);
    }
    scene.partitioned_instances = std::move(part);
  }

  c::LightDesc point{};
  point.name = "QuotePoint";
  point.type = c::LightType::point;
  point.transform.elements[14] = 2.5f;
  point.color = {1.0f, 1.0f, 1.0f};
  point.power = 25.0f;
  point.size = 0.0f;
  point.use_mis = true;
  c::ensure_source_metadata(point).shader_index = 2u;
  c::ensure_source_metadata(point).object_index = obj_idx++;
  scene.lights.emplace(c::LightId{1u}, std::move(point));

  psycles::Mat4f cam_tfm;
  cam_tfm.elements[14] = 4.0f;
  scene.cameras.emplace(
      c::CameraId{1u},
      c::CameraDesc{.projection = c::CameraProjection::perspective,
                    .transform = cam_tfm,
                    .field_of_view = std::numbers::pi_v<float> / 4.0f});
  scene.active_camera = c::CameraId{1u};
  return scene;
}

void log_plan(std::string_view label, const psycles::core::RenderMemoryPlan &p) {
  std::cout << "  [" << label << "] cur=" << p.current
            << " ret=" << p.retained
            << " add=" << p.additional
            << " peak=" << p.peak() << '\n';
}

void log_audit(std::string_view label, const bd::RunnerMemoryAuditSnapshot &a) {
  std::cout << "  [session " << label << "] count=" << a.count
            << " phase=" << bd::runner_memory_audit_phase_name(a.phase)
            << " cur=" << a.runner_current_bytes
            << " ret=" << a.runner_retained_bytes
            << " add=" << a.upcoming_additional_bytes
            << " trim=" << a.trimmed_blas_bytes << '\n';
}

} // namespace

void test_coro_nrc_training(Device &device) {
  constexpr std::uint32_t cap = bd::nrc::kMaxTrainRays + 17u;
  const auto settings = make_render_settings("nrc", 3u);
  b::Engine engine{Device{device.impl_shared()},
                   b::EngineConfig{.scheduler = b::PathScheduler::wavefront_staged,
                                   .wavefront_frame_capacity = cap,
                                   .virtual_texture_cache = {.enabled = false}}};
  const auto compiled = engine.compile_scene(make_quote_replay_scene(false), settings);
  require(compiled.ok(), "NRC resident scene compile failed");
  const auto *ds = dynamic_cast<const bd::DeviceScene *>(compiled.scene.get());
  require(ds && ds->data(), "missing resident NRC DeviceScene");
  const auto lights = bd::bidir::build_bidir_light_meta(ds->data());
  const bd::PathKernelExecutorConfig execution{
      .scheduler = b::PathScheduler::wavefront_staged,
      .render_pixel_count = 1024u,
      .wavefront_frame_capacity = cap,
      .shader_option = {.enable_cache = true}};
  const auto train = bd::nrc::compile_training(
      ds->data(), c::CameraProjection::perspective, lights,
      execution, execution.shader_option);
  const auto usage = train.device_memory_usage();
  require(!train.bound_residency().active(), "resident NRC unexpectedly bound replay");
  if (psycles::platform::execution_policy(device).is_scalar_cpu()) {
    require(train.subroutine_count() == 0u && train.capacity() == 0u &&
                usage.resident_bytes() == 0ull,
            "scalar NRC allocated scheduler buffers");
  } else {
    require(train.subroutine_count() > 1u && train.frame_bytes() != 0u &&
                train.capacity() == bd::nrc::kMaxTrainRays &&
                usage.frame_bytes != 0ull && usage.other_resident_bytes != 0ull,
            "resident NRC training lost staged traversal or scheduler storage");
  }
  std::cout << "[PASS] resident NRC training stages=" << train.subroutine_count()
            << " capacity=" << train.capacity() << " frame=" << train.frame_bytes()
            << " storage=" << usage.frame_bytes << " other=" << usage.other_resident_bytes << '\n';
}

void test_runner_memory_quote(Device &device) {
  const bool is_cpu = psycles::platform::execution_policy(device).is_scalar_cpu();
  const auto scene = make_quote_replay_scene(!is_cpu);

  const b::EngineConfig replay_opts{
      .next_event_estimation = true,
      .scheduler = b::PathScheduler::wavefront_staged,
      .wavefront_frame_capacity = 1024u,
      .virtual_texture_cache = {.enabled = true,
                                .gpu_cache_budget_bytes = 256ull * 1024ull,
                                .physical_tile_size = 64u,
                                .enable_preflight = false},
      .ooc_accel_cache = {.enabled = !is_cpu,
                          .gpu_budget_bytes = 64ull * 1024ull,
                          .storage_mode = b::OocAccelStorageMode::memory,
                          .max_imports_per_step = 1u,
                          .initial_resident_limit = 0u,
                          .lru_pin_steps = 0u,
                          .pin_auxiliary_geometries = false},
      .ooc_instance_partition = {.enabled = !is_cpu, .max_resident_slots = 1u},
      // Inspect actual BDPT and MLT domains, including routed spill stages.
      .tuning = {.dump_coroutine_frame = true},
      // Each reset below submits exactly one sample. A progressive request
      // reserves the largest future batch, which need not be allocated yet.
      .batch_film = {.samples = 1u}};

  // 1. Verify may_have_holdout(&snapshot) resolves non-holdout snapshots before
  // object upload so MMLT does not reserve a spurious early holdout pool.
  auto mmlt_opaque_settings = make_render_settings("mmlt", 2u);
  mmlt_opaque_settings.transparent_background = false;
  auto mmlt_transparent_settings = mmlt_opaque_settings;
  mmlt_transparent_settings.transparent_background = true;

  b::Engine replay_engine{Device{device.impl_shared()}, replay_opts};
  const auto comp_opaque = replay_engine.compile_scene(scene, mmlt_opaque_settings);
  require(comp_opaque.ok(), "runner_memory_quote: opaque compile_scene failed");
  const auto *ds_opaque = dynamic_cast<const bd::DeviceScene *>(comp_opaque.scene.get());
  require(ds_opaque && ds_opaque->data(), "runner_memory_quote: missing opaque DeviceScene");

  const auto comp_trans = replay_engine.compile_scene(scene, mmlt_transparent_settings);
  require(comp_trans.ok(), "runner_memory_quote: transparent compile_scene failed");
  const auto *ds_trans = dynamic_cast<const bd::DeviceScene *>(comp_trans.scene.get());
  require(ds_trans && ds_trans->data(), "runner_memory_quote: missing transparent DeviceScene");

  require(!ds_opaque->data()->may_have_holdout(&scene),
          "runner_memory_quote: non-holdout snapshot must return may_have_holdout=false");
  auto inst_holdout_scene = scene;
  require(!inst_holdout_scene.instances.empty(), "runner_memory_quote: empty instances");
  inst_holdout_scene.instances.begin()->second.use_holdout = true;
  require(ds_opaque->data()->may_have_holdout(&inst_holdout_scene),
          "runner_memory_quote: instance use_holdout=true must return may_have_holdout=true");
  auto light_holdout_scene = scene;
  require(!light_holdout_scene.lights.empty(), "runner_memory_quote: empty lights");
  light_holdout_scene.lights.begin()->second.use_holdout = true;
  require(ds_opaque->data()->may_have_holdout(&light_holdout_scene),
          "runner_memory_quote: light use_holdout=true must return may_have_holdout=true");

  if (is_cpu) {
    // Scalar CPU backend compiles quickly; verify direct runner API across all 3 runners.
    using NullFnBuilder = luisa::shared_ptr<const luisa::compute::detail::FunctionBuilder>;
    auto init_stream = device.create_stream();
    b::SpectrumCache spectrum_cache{device, init_stream};
    const auto sampler = b::SamplerRegistry::instance().create(
        device, init_stream, {.plugin_name = "tabulated_sobol"});
    const auto spectrum = b::SpectrumRegistry::instance().create(
        spectrum_cache, {.plugin_name = "srgb"});
    init_stream << luisa::compute::synchronize();

    const auto sdata = ds_opaque->data();
    const bd::PathKernelConfig kcfg{
        .scene = sdata,
        .camera = {.projection = c::CameraProjection::perspective},
        .next_event_estimation = true,
        .sampler = sampler,
        .light_transport = bd::make_light_transport_callables(
            c::DirectLightSampling::multiple_importance_sampling),
        .light_distribution_sample = bd::make_light_distribution_sample_callable(sdata),
        .light_tree = bd::make_light_tree_callables(sdata, false),
        .surfaces = bd::make_surface_callables(sdata),
        .shade_shadow_surface = bd::EvaluateShadowSurfaceCallable{NullFnBuilder{}},
        .trace_shadow = bd::TraceShadowCallable{NullFnBuilder{}},
        .enable_virtual_texture_cache = sdata->virtual_texture_cache != nullptr,
        .enable_ooc_accel_cache = sdata->ooc_accel_cache != nullptr,
        .enable_ooc_instance_partition = sdata->ooc_instance_partition_cache != nullptr,
        .spectrum = spectrum,
        .transparent_background = false};
    const bd::PathKernelExecutorConfig exec_cfg{
        .scheduler = b::PathScheduler::wavefront_staged,
        .render_pixel_count = 1024u,
        .wavefront_frame_capacity = 1024u,
        .shader_option = {.enable_cache = true}};
    auto &reg = b::IntegratorRegistry::instance();
    for (const std::string_view key : {"bdpt", "mmlt", "veach_mlt"}) {
      const auto settings = make_render_settings(key, 3u);
      const auto &cfg = settings.integrator.integrator_config;
      auto runner = reg.create(cfg)->create_custom_runner(kcfg, exec_cfg);
      auto *depth = dynamic_cast<bd::DepthSpecializedKernels *>(runner.get());
      require((depth != nullptr) == (key == "veach_mlt"),
              std::string{key} + ": unexpected depth specialization");
      const b::RenderMemoryRequest req_d3{
          device, cfg, 1024u, b::PathScheduler::wavefront_staged, 4u, 3u,
          sdata->has_subsurface, sdata->kernel_shader_count()};
      const auto before = bd::plan_integrator_memory(req_d3, runner.get());
      if (depth) { depth->prepare_depth(3u); }
      const auto after = bd::plan_integrator_memory(req_d3, runner.get());
      log_plan(std::string{key} + " before", before);
      log_plan(std::string{key} + " after", after);
      require(before.retained == after.retained && before.peak() == after.peak(),
              std::string{key} + ": CPU pre-allocation quote mismatch");
    }
    std::cout << "[PASS] runner_memory_quote exact pre-allocation parity (CPU)\n";
    return;
  }

  require(ds_opaque->data()->virtual_texture_cache != nullptr &&
              ds_opaque->data()->virtual_texture_cache->has_virtual_images() &&
              ds_opaque->data()->ooc_accel_cache != nullptr &&
              ds_opaque->data()->ooc_accel_cache->has_ooc_geometries() &&
              ds_opaque->data()->ooc_instance_partition_cache != nullptr,
          "runner_memory_quote: all three replay stages (VT/OOC/Partition) must be active");
  const auto opaque_stage0 =
      ds_opaque->data()->vram_plan.stage_d_inputs.pass_memory.retained;
  const auto trans_stage0 =
      ds_trans->data()->vram_plan.stage_d_inputs.pass_memory.retained;
  std::cout << "  [mmlt stage0 pass_memory] opaque=" << opaque_stage0
            << " transparent=" << trans_stage0 << '\n';
  require(trans_stage0 > opaque_stage0,
          "runner_memory_quote: non-holdout opaque MMLT must not reserve early holdout pool");

  // 2. Production DeviceSession lifecycle across BDPT, MMLT, and Veach MLT:
  // verifies Stage-D pre-depth audit consumes exact pre-allocation scheduler
  // quotes before prepare_runner_depth on first_build, rebuild, and reuse
  // (including update_camera depth replacement & cold indirect growth) with
  // 0-byte retained mismatch and zero double-charging of live allocations.
  const auto at_kernel_depth = [](std::string_view plugin, std::uint32_t depth) {
    auto settings = make_render_settings(plugin, depth);
    // Count direct lighting in the requested depth. Adding it again at d1
    // would already enable the Veach indirect walk before update_camera.
    settings.integrator.maximum_bounces_include_direct = true;
    settings.transparent_background = false;
    return settings;
  };
  const auto bdpt_settings = at_kernel_depth("bdpt", 3u);
  const auto prod_comp = replay_engine.compile_scene(scene, bdpt_settings);
  require(prod_comp.ok(), "runner_memory_quote: prod compile_scene failed");
  const auto *prod_ds = dynamic_cast<const bd::DeviceScene *>(prod_comp.scene.get());
  require(prod_ds && prod_ds->data(), "runner_memory_quote: missing prod DeviceScene");
  const auto &audit = prod_ds->data()->vram_plan.last_runner_depth_audit;
  require(audit.count == 0u, "runner_memory_quote: unexpected audit before session creation");

  const auto cam = scene.cameras.at(*scene.active_camera);
  psycles::io::MemoryOutputSink sink;

  // 2a. All BDPT domains are live on first build. Only vertex and film buffers grow.
  auto sess = replay_engine.create_session(*prod_comp.scene, bdpt_settings);
  require(sess != nullptr, "runner_memory_quote: create_session failed");
  const auto a_bdpt_first = audit;
  log_audit("bdpt first_build", a_bdpt_first);
  require(a_bdpt_first.count == 1u &&
              a_bdpt_first.phase == bd::RunnerMemoryAuditPhase::first_build &&
              a_bdpt_first.runner_current_bytes > 0ull &&
              a_bdpt_first.runner_retained_bytes > a_bdpt_first.runner_current_bytes &&
              a_bdpt_first.upcoming_additional_bytes >=
                  (a_bdpt_first.runner_retained_bytes - a_bdpt_first.runner_current_bytes) &&
              a_bdpt_first.upcoming_additional_bytes < a_bdpt_first.runner_retained_bytes,
          "BDPT first_build must include the paired scheduler and only reserve upcoming buffers");

  require(sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink),
          "runner_memory_quote: bdpt render_samples failed");
  sess->reset(bdpt_settings);
  const auto a_bdpt_reuse = audit;
  log_audit("bdpt reuse", a_bdpt_reuse);
  require(a_bdpt_reuse.count == 2u &&
              a_bdpt_reuse.phase == bd::RunnerMemoryAuditPhase::reuse &&
              a_bdpt_reuse.runner_current_bytes == a_bdpt_first.runner_retained_bytes &&
              a_bdpt_reuse.runner_retained_bytes == a_bdpt_reuse.runner_current_bytes &&
              a_bdpt_reuse.upcoming_additional_bytes < a_bdpt_reuse.runner_current_bytes,
          "BDPT reuse audit must match first_build retained to the exact byte without double-charging");

  // 2b. Rebuild (switch to MMLT d1) + depth replacement via update_camera (d1 -> d3) + reuse.
  const auto mmlt_d1 = at_kernel_depth("mmlt", 1u);
  sess->reset(mmlt_d1);
  const auto a_mmlt_rebuild = audit;
  log_audit("mmlt_d1 rebuild", a_mmlt_rebuild);
  require(a_mmlt_rebuild.count == 3u &&
              a_mmlt_rebuild.phase == bd::RunnerMemoryAuditPhase::rebuild &&
              a_mmlt_rebuild.runner_current_bytes > 0ull &&
              a_mmlt_rebuild.runner_retained_bytes > a_mmlt_rebuild.runner_current_bytes &&
              a_mmlt_rebuild.upcoming_additional_bytes >=
                  (a_mmlt_rebuild.runner_retained_bytes - a_mmlt_rebuild.runner_current_bytes) &&
              a_mmlt_rebuild.upcoming_additional_bytes < a_mmlt_rebuild.runner_retained_bytes,
          "MMLT rebuild must reserve chain and vertex buffers without counting the live walk again");

  require(sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink),
          "runner_memory_quote: mmlt_d1 render_samples failed");
  const auto mmlt_d3 = at_kernel_depth("mmlt", 3u);
  require(sess->update_camera(cam, mmlt_d3), "runner_memory_quote: mmlt update_camera d1->d3 failed");
  const auto a_mmlt_grow = audit;
  log_audit("mmlt d1->d3 reuse", a_mmlt_grow);
  require(a_mmlt_grow.count == 4u &&
              a_mmlt_grow.phase == bd::RunnerMemoryAuditPhase::reuse &&
              a_mmlt_grow.runner_current_bytes == a_mmlt_rebuild.runner_retained_bytes &&
              a_mmlt_grow.runner_retained_bytes >= a_mmlt_grow.runner_current_bytes &&
              a_mmlt_grow.upcoming_additional_bytes < a_mmlt_grow.runner_retained_bytes,
          "MMLT update_camera d1->d3 replacement audit must match d1 retained and reserve replacement cleanly");

  require(sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink),
          "runner_memory_quote: mmlt_d3 render_samples failed");
  sess->reset(mmlt_d3);
  const auto a_mmlt_d3_reuse = audit;
  log_audit("mmlt_d3 reuse", a_mmlt_d3_reuse);
  require(a_mmlt_d3_reuse.count == 5u &&
              a_mmlt_d3_reuse.phase == bd::RunnerMemoryAuditPhase::reuse &&
              a_mmlt_d3_reuse.runner_current_bytes == a_mmlt_grow.runner_retained_bytes &&
              a_mmlt_d3_reuse.runner_retained_bytes == a_mmlt_d3_reuse.runner_current_bytes &&
              a_mmlt_d3_reuse.upcoming_additional_bytes < a_mmlt_d3_reuse.runner_current_bytes,
          "MMLT post-growth reuse audit must match d1->d3 retained to the exact byte without double-charging");

  // 2c. Rebuild (switch to Veach MLT d1) + cold indirect growth via update_camera (d1 -> d3) + reuse.
  const auto veach_d1 = at_kernel_depth("veach_mlt", 1u);
  sess->reset(veach_d1);
  const auto a_veach_rebuild = audit;
  log_audit("veach_d1 rebuild", a_veach_rebuild);
  require(a_veach_rebuild.count == 6u &&
              a_veach_rebuild.phase == bd::RunnerMemoryAuditPhase::rebuild &&
              a_veach_rebuild.runner_current_bytes == 0ull &&
              a_veach_rebuild.runner_retained_bytes > 0ull &&
              a_veach_rebuild.upcoming_additional_bytes >= a_veach_rebuild.runner_retained_bytes,
          "Veach rebuild audit must consume direct pre-allocation quote before prepare_depth");

  require(sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink),
          "runner_memory_quote: veach_d1 render_samples failed");
  const auto veach_d3 = at_kernel_depth("veach_mlt", 3u);
  require(sess->update_camera(cam, veach_d3), "runner_memory_quote: veach update_camera d1->d3 failed");
  const auto a_veach_grow = audit;
  log_audit("veach d1->d3 reuse", a_veach_grow);
  require(a_veach_grow.count == 7u &&
              a_veach_grow.phase == bd::RunnerMemoryAuditPhase::reuse &&
              a_veach_grow.runner_current_bytes == a_veach_rebuild.runner_retained_bytes &&
              a_veach_grow.runner_retained_bytes > a_veach_grow.runner_current_bytes &&
              a_veach_grow.upcoming_additional_bytes >=
                  (a_veach_grow.runner_retained_bytes - a_veach_grow.runner_current_bytes) &&
              a_veach_grow.upcoming_additional_bytes < a_veach_grow.runner_retained_bytes,
          "Veach update_camera reuse audit must consume indirect quotes without double-charging live direct");

  require(sess->render_samples({.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, sink),
          "runner_memory_quote: veach_d3 render_samples failed");
  sess->reset(veach_d3);
  const auto a_veach_d3_reuse = audit;
  log_audit("veach_d3 reuse", a_veach_d3_reuse);
  require(a_veach_d3_reuse.count == 8u &&
              a_veach_d3_reuse.phase == bd::RunnerMemoryAuditPhase::reuse &&
              a_veach_d3_reuse.runner_current_bytes == a_veach_grow.runner_retained_bytes &&
              a_veach_d3_reuse.runner_retained_bytes == a_veach_d3_reuse.runner_current_bytes &&
              a_veach_d3_reuse.upcoming_additional_bytes < a_veach_d3_reuse.runner_current_bytes,
          "Veach post-growth reuse audit must match d1->d3 retained to the exact byte without double-charging");

  std::cout << "[PASS] runner_memory_quote exact pre-allocation parity\n";
}

} // namespace psycles::test_support::custom_replay
