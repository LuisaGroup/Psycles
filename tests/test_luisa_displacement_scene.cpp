#include "../src/render/schedule/svm_compilation_policy.h"
#include <psycles/core/device/pack.h>
#include "../src/render/shaders/context/kernel_globals.h"
#include "../src/render/world/shader_scene.h"
#include "../src/render/shaders/context/shader_data.h"
#include "../src/render/world/displacement.h"
#include "../src/render/world/tangent_space.h"
#include "psycles_kernel_bench_support.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/render/sensors/projection.h>
#include <psycles/core/transform.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/compiler/lowering/translator.h>
#include <psycles/render/schedule/renderer.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <luisa/runtime/context.h>

namespace {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::scene;

[[nodiscard]] Mat4f translated(float x, float y, float z) noexcept {
  Mat4f result;
  result.elements[12u] = x;
  result.elements[13u] = y;
  result.elements[14u] = z;
  return result;
}

[[nodiscard]] ShaderGraph displaced_shader() {
  ShaderGraph graph;
  const auto geometry =
      graph.add_node(node_type::geometry, "Cycles displacement geometry");
  const auto normal_to_vector = graph.add_node(node_type::normal_to_vector,
                                               "Normal to displacement vector");
  const auto scale =
      graph.add_node(node_type::vector_math, "Scale displacement normal");
  const auto diffuse =
      graph.add_node(node_type::diffuse_bsdf, "Visible diffuse surface");
  static_cast<void>(
      graph.set_property(scale, "Operation", SocketValue::string("SCALE")));
  static_cast<void>(
      graph.set_input(scale, "Scale", SocketValue::floating(0.5f)));
  static_cast<void>(graph.connect({.node = geometry, .socket = "Normal"},
                                  normal_to_vector, "Normal"));
  static_cast<void>(graph.connect(
      {.node = normal_to_vector, .socket = "Vector"}, scale, "A"));
  graph.set_root(ShaderDomain::surface,
                 OutputRef{.node = diffuse, .socket = "Closure"});
  graph.set_root(ShaderDomain::displacement,
                 OutputRef{.node = scale, .socket = "Vector"});
  return graph;
}

[[nodiscard]] SceneSnapshot displacement_scene() {
  constexpr MaterialId material_id{1u};
  constexpr GeometryId geometry_id{2u};
  constexpr InstanceId instance_id{3u};
  constexpr CameraId camera_id{4u};

  SceneSnapshot scene;
  scene.revision = 1u;
  scene.materials.emplace(
      material_id,
      MaterialDesc{.name = "Cycles flat triangle displacement",
                   .shader = displaced_shader(),
                   .displacement_method = DisplacementMethod::displacement});

  TriangleMeshDesc mesh;
  mesh.name = "Flat-authored smooth displacement triangle";
  mesh.positions = {
      {-10.0f, -10.0f, 0.0f}, {10.0f, -10.0f, 0.0f}, {0.0f, 10.0f, 0.0f}};
  // Cycles evaluates true displacement at vertices with
  // SHADER_SMOOTH_NORMAL set even when the final triangle is flat. The
  // deliberately different point and face normals make that stage
  // contract observable in final acceleration geometry.
  mesh.normals.values.assign(mesh.positions.size(), Vec3f{0.0f, 0.6f, 0.8f});
  mesh.triangles = {{0u, 1u, 2u}};
  mesh.material_slots = {material_id};
  mesh.triangle_material_slots = {0u};
  mesh.triangle_smooth = {0u};
  mesh.triangle_random_per_island = {0.0f};
  scene.geometries.emplace(geometry_id, std::move(mesh));
  scene.instances.emplace(instance_id,
                          InstanceDesc{.name = "Displaced triangle",
                                       .geometry = geometry_id,
                                       .transform = {}});
  scene.cameras.emplace(camera_id,
                        CameraDesc{.name = "Displacement camera",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 1.0f,
                                   .near_clip = 0.1f,
                                   .far_clip = 100.0f});
  scene.active_camera = camera_id;
  scene.world_sampling = WorldSampling::none;
  return scene;
}

[[nodiscard]] RenderSettings render_settings() {
  return {.full_extent = {.width = 1u, .height = 1u},
          .window = {},
          .seed = 0u,
          .transparent_background = false,
          .pixel_filter = PixelFilter::box,
          .filter_width = 1.0f,
          .pass_alpha_threshold = 0.5f,
          .integrator = {.max_bounces = 1u,
                         .min_bounces = 0u,
                         .diffuse_bounces = 0u,
                         .glossy_bounces = 0u,
                         .transmission_bounces = 0u,
                         .volume_bounces = 0u,
                         .transparent_min_bounces = 0u,
                         .transparent_max_bounces = 0u,
                         .sample_clamp_direct = 0.0f,
                         .sample_clamp_indirect = 0.0f,
                         .filter_glossy = 0.0f,
                         .film_exposure = 1.0f,
                         .light_sampling_threshold = 0.01f,
                         .reflective_caustics = true,
                         .refractive_caustics = true,
                         .use_light_tree = false,
                         .direct_light_sampling =
                             DirectLightSampling::forward_path_tracing},
          .passes = {{.kind = PassKind::combined,
                      .name = "Combined",
                      .light_group = {},
                      .channels = 4u}}};
}

class CapturingPathTraceSink final
    : public psycles::render::PathTraceSink {

private:
  std::optional<psycles::render::PathTrace> _trace;

public:
  void write(const psycles::render::PathTrace &trace) override {
    _trace = trace;
  }

  [[nodiscard]] const auto &trace() const noexcept { return _trace; }
};

[[nodiscard]] SceneSnapshot displacement_grid_scene(std::uint32_t width,
                                                    std::uint32_t height) {
  constexpr MaterialId material_id{1u};
  constexpr GeometryId geometry_id{2u};
  constexpr InstanceId instance_id{3u};
  constexpr CameraId camera_id{4u};

  SceneSnapshot scene;
  scene.revision = 1u;
  scene.materials.emplace(
      material_id,
      MaterialDesc{.name = "Cycles grid displacement",
                   .shader = displaced_shader(),
                   .displacement_method = DisplacementMethod::displacement});

  TriangleMeshDesc mesh;
  mesh.name = "Smooth grid displacement benchmark";
  const auto vertex_count = static_cast<std::size_t>(width) * height;
  mesh.positions.resize(vertex_count);
  mesh.normals.values.assign(vertex_count, Vec3f{0.0f, 0.6f, 0.8f});
  for (std::uint32_t y = 0u; y < height; ++y) {
    for (std::uint32_t x = 0u; x < width; ++x) {
      mesh.positions[static_cast<std::size_t>(y) * width + x] = {
          static_cast<float>(x) / static_cast<float>(width - 1u),
          static_cast<float>(y) / static_cast<float>(height - 1u),
          0.0f};
    }
  }
  mesh.triangles.reserve(static_cast<std::size_t>(width - 1u) * (height - 1u) * 2u);
  for (std::uint32_t y = 0u; y + 1u < height; ++y) {
    for (std::uint32_t x = 0u; x + 1u < width; ++x) {
      const auto i00 = y * width + x;
      const auto i10 = i00 + 1u;
      const auto i01 = i00 + width;
      const auto i11 = i01 + 1u;
      mesh.triangles.push_back({i00, i10, i11});
      mesh.triangles.push_back({i00, i11, i01});
    }
  }
  mesh.material_slots = {material_id};
  mesh.triangle_material_slots.assign(mesh.triangles.size(), 0u);
  mesh.triangle_smooth.assign(mesh.triangles.size(), 1u);
  mesh.triangle_random_per_island.assign(mesh.triangles.size(), 0.0f);
  scene.geometries.emplace(geometry_id, std::move(mesh));
  scene.instances.emplace(instance_id,
                          InstanceDesc{.name = "Displaced grid",
                                       .geometry = geometry_id,
                                       .transform = {}});
  scene.cameras.emplace(camera_id,
                        CameraDesc{.name = "Displacement camera",
                                   .projection = CameraProjection::orthographic,
                                   .transform = translated(0.0f, 0.0f, 3.0f),
                                   .orthographic_scale = 1.0f,
                                   .near_clip = 0.1f,
                                   .far_clip = 100.0f});
  scene.active_camera = camera_id;
  scene.world_sampling = WorldSampling::none;
  return scene;
}

[[nodiscard]] luisa::compute::Float3 ensure_finite_device(
    luisa::compute::Float3 value) noexcept {
  return luisa::compute::make_float3(
      select(0.0f, value.x,
             !luisa::compute::dsl::isnan(value.x) &
                 !luisa::compute::dsl::isinf(value.x)),
      select(0.0f, value.y,
             !luisa::compute::dsl::isnan(value.y) &
                 !luisa::compute::dsl::isinf(value.y)),
      select(0.0f, value.z,
             !luisa::compute::dsl::isnan(value.z) &
                 !luisa::compute::dsl::isinf(value.z)));
}

[[nodiscard]] luisa::float3 expected_cycles_displacement_offset() noexcept {
  // Production evaluates displacement with Cycles' 16-bit unsigned octahedral
  // packed_normal (pack_geometry_normal): (0, 0.6, 0.8) encodes to
  // (32768, 46811). Unsigned UNORM zero (32768) decodes to +1/65535 rather
  // than 0, and decode_packed_normal normalizes to
  // (2.136272e-5, 0.6000239, 0.7999820). Multiplied by the shader's 0.5 scale,
  // the exact production offset is (1.068136e-5, 0.3000120, 0.3999910).
  return luisa::make_float3(1.068136e-5f, 0.3000120f, 0.3999910f);
}

[[nodiscard]] bool finite_displaced_vertex(luisa::float3 base,
                                           luisa::float3 displaced) noexcept {
  const auto expected = expected_cycles_displacement_offset();
  const auto offset = luisa::make_float3(displaced.x - base.x,
                                         displaced.y - base.y,
                                         displaced.z - base.z);
  return std::isfinite(displaced.x) && std::isfinite(displaced.y) &&
         std::isfinite(displaced.z) &&
         std::abs(offset.x - expected.x) <= 2.0e-6f &&
         std::abs(offset.y - expected.y) <= 2.0e-5f &&
         std::abs(offset.z - expected.z) <= 2.0e-5f;
}

// Matches the production evaluate kernel in
// src/render/world/displacement.cpp so the timed loop measures
// pure GPU vertex evaluation without host tangent recomputation or BLAS builds.
[[nodiscard]] auto make_bench_displacement_eval(
    const std::shared_ptr<psycles::render::detail::SceneData> &scene,
    std::span<const std::uint8_t> active_shader_mask,
    luisa::float4x4 camera_transform,
    luisa::float4x4 camera_inverse_transform,
    luisa::float4x4 camera_world_to_ndc,
    psycles::compiler::lowering::SvmBackendStrategy strategy) {
  namespace shaders = psycles::render::shaders;
  namespace svm_abi = psycles::compiler::svm;
  using namespace psycles::render::detail;
  return luisa::compute::Kernel1D{
      [scene, active_shader_mask, camera_transform, camera_inverse_transform,
       camera_world_to_ndc, strategy](
          luisa::compute::BufferVar<luisa::uint4> records,
          luisa::compute::BufferVar<luisa::float3> output_values,
          luisa::compute::UInt source_object_index,
          luisa::compute::UInt primitive_offset,
          luisa::compute::Float4x4 object_to_world) noexcept {
        set_block_size(64u, 1u, 1u);
        const auto record = records.read(dispatch_x());
        const auto primitive = record.y;
        const auto corner_index = record.z;
        const auto shader_index = record.w;

        Var<RenderKernelParameters> params;
        params.full_width = 1u;
        params.full_height = 1u;
        params.camera_transform = camera_transform;
        params.camera_inverse_transform = camera_inverse_transform;
        params.camera_world_to_ndc = camera_world_to_ndc;

        const SceneKernelGlobals kg{
            scene, params, scene->camera.projection, Bool{true}, Bool{true},
            PathShaderDomain::all_shaders, active_shader_mask, true};
        const auto world_to_object = inverse(object_to_world);
        const shaders::TransformState transforms{
            camera_transform, camera_inverse_transform, object_to_world,
            world_to_object};

        const UInt source_prim = primitive_offset + primitive;
        const UInt object_flags =
            scene->shader_runtime->objects->object_flag_buffer->read(
                source_object_index);
        const Expr<Buffer<svm_abi::KernelShader>> kernel_shaders{
            *scene->shader_runtime->kernel_shader_buffer};
        const UInt shader_flags =
            kernel_shaders->read(shader_index).flags.cast<std::uint32_t>();

        Float2 barycentric = make_float2(0.0f);
        barycentric = select(barycentric, make_float2(1.0f, 0.0f),
                             corner_index == 1u);
        barycentric = select(barycentric, make_float2(0.0f, 1.0f),
                             corner_index == 2u);

        const auto zero = make_float3(0.0f);
        const auto identity = make_float4x4(1.0f);
        shaders::ShaderData sd{
            zero, zero, zero, zero, shaders::primitive_triangle,
            shader_index | shaders::shader_smooth_normal, shader_flags,
            object_flags, source_prim, barycentric.x, barycentric.y,
            source_object_index, 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f,
            1.0f, zero, zero, identity, identity, 0u, nullptr};

        setup_triangle_shader_data(
            kg, transforms, kg.triangle_vertices(source_object_index, source_prim),
            sd);
        sd.wi = sd.N;
        sd.ray_P = sd.P;

        const Float3 initial_P = sd.P;
        const auto usage =
            scene->shader_runtime->compilation.table.usage_for(
                svm_abi::SHADER_TYPE_DISPLACEMENT);
        const shaders::PathState path_state{0u, 0u};
        psycles::compiler::lowering::translate_svm_nodes_assume_valid(
            psycles::compiler::lowering::SvmTranslationRequest{
                .kernel_globals = kg,
                .table = scene->shader_runtime->compilation.table,
                .words = *scene->shader_runtime->word_buffer,
                .shader_type = svm_abi::SHADER_TYPE_DISPLACEMENT,
                .kernel_features = scene->shader_runtime->kernel_features |
                                   shaders::kernel_feature_node_bump,
                .node_feature_mask = shaders::kernel_feature_node_mask_displacement,
                .node_types_used = usage.node_types_used,
                .transform_state = transforms,
                .shader_data = sd,
                .path_state = path_state,
                .stack_size = std::max<std::size_t>(1u, usage.peak_stack_usage),
                .noise_usage = usage.noise_usage,
                .active_shader_mask = active_shader_mask},
            strategy);

        const Float3 world_displacement = sd.P - initial_P;
        const Float3 object_displacement =
            (world_to_object * make_float4(world_displacement, 0.0f)).xyz();
        output_values.write(dispatch_x(),
                            ensure_finite_device(object_displacement));
      }};
}

[[nodiscard]] bool run_displacement_benchmark(
    luisa::compute::Device &device,
    luisa::compute::Stream &stream,
    std::string_view backend,
    std::string_view device_name,
    const psycles_bench::BenchOptions &bench_opt) {
  using namespace luisa::compute;
  using namespace psycles::render;
  using namespace psycles::render::detail;
  constexpr GeometryId geometry_id{2u};
  constexpr InstanceId instance_id{3u};
  constexpr CameraId camera_id{4u};

  const auto target_vertices = bench_opt.scale == 0u ? 262144u : bench_opt.scale;
  const auto grid_width =
      bench_opt.scale == 0u
          ? 512u
          : std::max(2u, static_cast<std::uint32_t>(
                             std::sqrt(static_cast<double>(target_vertices))));
  const auto grid_height =
      bench_opt.scale == 0u
          ? 512u
          : std::max(2u, (target_vertices + grid_width - 1u) / grid_width);

  const auto snapshot = displacement_grid_scene(grid_width, grid_height);
  auto scene = std::make_shared<SceneData>();
  scene->device = Device{device.impl_shared()};
  scene->camera = snapshot.cameras.find(camera_id)->second;
  scene->heap = device.create_bindless_array(16u);
  scene->texture_heap = device.create_bindless_array(1u);

  std::string diagnostic;
  scene->shader_runtime = build_shader_runtime(scene, snapshot, diagnostic);
  if (!scene->shader_runtime) {
    std::cerr << "Displacement benchmark SVM build failed on " << backend
              << ": " << diagnostic << '\n';
    return false;
  }
  upload_shader_runtime(stream, *scene->shader_runtime);

  std::vector<GeometryUpload> uploads(1u);
  const auto &mesh = snapshot.geometries.at(geometry_id);
  auto &upload = uploads[0u];
  upload.positions.reserve(mesh.positions.size());
  upload.normals.reserve(mesh.normals.values.size());
  for (const auto &p : mesh.positions) {
    upload.positions.emplace_back(psycles::core::device::pack(p));
  }
  for (const auto &n : mesh.normals.values) {
    upload.normals.emplace_back(psycles::core::device::pack(n));
  }
  upload.uv.assign(mesh.positions.size(), make_float2(0.0f));
  upload.uv_tangents.assign(mesh.positions.size(), make_float4(0.0f));
  upload.generated_transform = make_float4x4(1.0f);
  upload.triangles.reserve(mesh.triangles.size());
  for (const auto &t : mesh.triangles) {
    upload.triangles.emplace_back(Triangle{t[0u], t[1u], t[2u]});
  }
  upload.triangle_material_slots.assign(mesh.triangles.size(), 0u);
  upload.triangle_smooth.assign(mesh.triangles.size(), 1u);
  upload.triangle_random_per_island.assign(mesh.triangles.size(), 0.0f);
  recompute_tangent_space(upload);
  initialize_undisplaced_tangent_space(upload);
  const auto original_positions = upload.positions;
  const auto original_normals = upload.normals;

  auto &resource = scene->geometries.emplace_back();
  resource.positions = device.create_buffer<luisa::float3>(upload.positions.size());
  resource.triangles = device.create_buffer<Triangle>(upload.triangles.size());
  resource.triangle_material_slots =
      device.create_buffer<luisa::uint>(upload.triangle_material_slots.size());
  resource.triangle_smooth =
      device.create_buffer<luisa::uint>(upload.triangle_smooth.size());
  resource.mesh = device.create_mesh(resource.positions, resource.triangles,
                                     static_scene_accel_option());
  stream << resource.positions.copy_from(luisa::span{upload.positions})
         << resource.triangles.copy_from(luisa::span{upload.triangles})
         << resource.triangle_material_slots.copy_from(
                luisa::span{upload.triangle_material_slots})
         << resource.triangle_smooth.copy_from(luisa::span{upload.triangle_smooth})
         << synchronize();

  const auto plans = build_instance_intersection_plan(snapshot, {});
  const std::map<GeometryId, std::uint32_t> geometry_indices{{geometry_id, 0u}};
  const std::map<GeometryId, std::uint32_t> triangle_offsets{{geometry_id, 0u}};

  // Production component emits displacement_eval cost model and validates the
  // full scene displacement transaction.
  const auto built = MeshDisplacementSceneComponent{}.build(
      scene, stream, snapshot, plans, geometry_indices, triangle_offsets, {},
      uploads);
  if (!built.ok() || built.displaced_geometry_indices != std::vector<std::uint32_t>{0u}) {
    std::cerr << "Displacement benchmark production build failed on " << backend
              << ": " << built.diagnostic << '\n';
    return false;
  }
  if (!bench_opt.skip_verify) {
    for (std::size_t i = 0u; i < original_positions.size(); ++i) {
      if (!finite_displaced_vertex(original_positions[i], uploads[0u].positions[i])) {
        const auto &base = original_positions[i];
        const auto &actual = uploads[0u].positions[i];
        std::cerr << "Displacement production offset mismatch on " << backend
                  << " at vertex " << i << ": offset={"
                  << actual.x - base.x << ", " << actual.y - base.y << ", "
                  << actual.z - base.z << "}\n";
        return false;
      }
    }
  }

  // Re-finalize pre-displacement DeviceScene tables for pure GPU vertex timing.
  upload.positions = original_positions;
  upload.normals = original_normals;
  if (!finalize_shader_scene(
          scene, snapshot, plans, uploads, geometry_indices, triangle_offsets, {},
          diagnostic)) {
    std::cerr << "Displacement benchmark re-finalize failed on " << backend
              << ": " << diagnostic << '\n';
    return false;
  }
  upload_shader_scene(stream, *scene->shader_runtime);
  stream << synchronize();

  const auto plan = make_mesh_displacement_plan(mesh, snapshot.materials);
  luisa::vector<luisa::uint4> evaluations;
  evaluations.reserve(plan.evaluations.size());
  std::vector<std::uint8_t> active_shader_mask(
      scene->shader_runtime->compilation.table.shader_count, 0u);
  for (const auto &e : plan.evaluations) {
    const auto shader_index = scene->shader_runtime->material_shader_indices.at(e.material);
    active_shader_mask[shader_index] = 1u;
    evaluations.emplace_back(
        make_uint4(e.vertex_index, e.primitive_index, e.corner_index, shader_index));
  }

  const auto camera_transform = psycles::core::device::pack(scene->camera.transform);
  const auto camera_inverse_transform = psycles::core::device::pack(
      psycles::core::transform::inverse_affine(scene->camera.transform));
  const auto camera_world_to_ndc = psycles::core::device::pack(
      psycles::render::sensors::make_projection(scene->camera, 1u, 1u)
          .world_to_ndc);
  const auto strategy = svm_compilation_policy(scene->device).strategy;

  auto evaluation_buffer = device.create_buffer<luisa::uint4>(evaluations.size());
  auto output_buffer = device.create_buffer<luisa::float3>(evaluations.size());
  stream << evaluation_buffer.copy_from(luisa::span{evaluations}) << synchronize();

  auto bench_kernel = make_bench_displacement_eval(
      scene, active_shader_mask, camera_transform, camera_inverse_transform,
      camera_world_to_ndc, strategy);
#if defined(PSYCLES_COST_MODEL_ENABLE)
  bench_kernel.function()->set_name("displacement_eval");
#endif
  auto shader = psycles_bench::compile_bench_kernel(
      device, "displacement_eval", std::move(bench_kernel));
  const auto source_object_index =
      scene->shader_runtime->object_identities.instance_indices.find(instance_id)->second;
  auto dispatch_once = [&]() noexcept {
    stream << shader(evaluation_buffer, output_buffer, source_object_index, 0u,
                     make_float4x4(1.0f))
                  .dispatch(static_cast<std::uint32_t>(evaluations.size()));
  };

  psycles_bench::BenchCaseResult result;
  result.kernel = "displacement_eval";
  result.shape = std::to_string(evaluations.size());
  result.block_size = 64u;
  result.dispatch_size =
      luisa::make_uint3(static_cast<std::uint32_t>(evaluations.size()), 1u, 1u);
  result.timing = psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch_once);
  psycles_bench::run_profile_scope(device, stream, bench_opt, "displacement_eval",
                                   dispatch_once);

  auto ok = true;
  if (!bench_opt.skip_verify) {
    luisa::vector<luisa::float3> offsets(evaluations.size());
    stream << output_buffer.copy_to(luisa::span{offsets}) << synchronize();
    const auto expected_offset = expected_cycles_displacement_offset();
    for (std::size_t i = 0u; i < offsets.size(); ++i) {
      const auto &o = offsets[i];
      if (!std::isfinite(o.x) || !std::isfinite(o.y) || !std::isfinite(o.z) ||
          std::abs(o.x - expected_offset.x) > 2.0e-6f ||
          std::abs(o.y - expected_offset.y) > 2.0e-5f ||
          std::abs(o.z - expected_offset.z) > 2.0e-5f) {
        std::cerr << "displacement_eval offset mismatch on " << backend
                  << " at vertex " << i << ": {" << o.x << ", " << o.y
                  << ", " << o.z << "}\n";
        ok = false;
        break;
      }
    }
  }
  result.verified = !bench_opt.skip_verify && ok;
  result.correctness = ok ? "PASS" : "FAIL";
  const double ms = std::max(result.timing.median_ms, 1.0e-9);
  result.throughput =
      static_cast<double>(evaluations.size()) / (ms * 1.0e-3) / 1.0e6;
  result.unit = "Mverts/s";
  result.cost_model_path =
      psycles_bench::bench_cost_model_path(device, "displacement_eval");

  const std::vector<psycles_bench::BenchCaseResult> results{result};
  psycles_bench::print_bench_summary(results);
  bool json_ok = true;
  if (!bench_opt.json_path.empty()) {
    json_ok = psycles_bench::write_bench_json(
        bench_opt.json_path, backend, device_name,
        "psycles_luisa_displacement_scene_tests", results);
    if (!json_ok) {
      std::cerr << "Failed to write benchmark JSON to " << bench_opt.json_path << '\n';
    }
  }
  return ok && json_ok;
}

} // namespace

int main(int argc, char **argv) {
  const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
  if (bench_opt.list_only) {
    std::cout << "displacement_eval\n";
    return EXIT_SUCCESS;
  }
  const auto backend = std::string_view{argc > 1 ? argv[1] : "fallback"};
  if (bench_opt.enabled) {
    luisa::compute::Context context{argv[0]};
    const auto names = context.backend_device_names(backend);
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    const auto device_name =
        names.empty() ? std::string_view{"unknown"}
                      : std::string_view{names.front().c_str(), names.front().size()};
    return run_displacement_benchmark(device, stream, backend, device_name, bench_opt)
               ? EXIT_SUCCESS
               : EXIT_FAILURE;
  }
  luisa::compute::Context context{argv[0]};
  auto device = context.create_device(backend);
  auto trace_sink = std::make_shared<CapturingPathTraceSink>();
  psycles::render::Engine renderer{
      std::move(device),
      {.next_event_estimation = false,
       .path_trace = psycles::render::PathTraceRequest{
           .pixel_x = 0u, .pixel_y = 0u, .sample = 0u, .sink = trace_sink}}};

  auto compilation = renderer.compile_scene(displacement_scene());
  if (!compilation.ok()) {
    for (const auto &diagnostic : compilation.diagnostics) {
      std::cerr << diagnostic.message << '\n';
    }
    return EXIT_FAILURE;
  }
  auto session = renderer.create_session(*compilation.scene, render_settings());
  if (!session) {
    std::cerr << "could not create displacement session on " << backend << '\n';
    return EXIT_FAILURE;
  }
  psycles::io::MemoryOutputSink output;
  if (!session->render_samples(
          {.first = 0u, .count = 1u, .offset = 0u, .total = 1u}, output)) {
    std::cerr << "displacement render failed on " << backend << '\n';
    return EXIT_FAILURE;
  }
  if (!trace_sink->trace()) {
    std::cerr << "displacement trace was not delivered on " << backend << '\n';
    return EXIT_FAILURE;
  }

  using psycles::render::integrators::transport::trace::EventSlot;
  using psycles::render::integrators::transport::trace::index;
  const auto &surface =
      trace_sink->trace()->slots[index(0u, EventSlot::surface_p)];
  // Native Cycles SVM decodes 16-bit octahedral packed_normal from
  // attributes_normal, so (0, 0.6, 0.8) quantizes by ~1.8e-5 and yields
  // 0.5 * N.z ~= 0.399991 (whereas a flat-normal setup would give 0.5).
  if (surface[3u] != 1.0f || std::abs(surface[2u] - 0.4f) > 5.0e-5f) {
    std::cerr << "Cycles forced-smooth displacement regression on " << backend
              << ": surface z=" << surface[2u] << ", expected 0.4\n";
    return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
