#include "path_tracer_displacement_scene.h"
#include "detail/svm_compilation_policy.h"

#include "../render/shaders/context/evaluation.h"
#include "path_tracer_cycles_svm_kernel_globals.h"
#include "path_tracer_cycles_svm_scene.h"
#include "path_tracer_cycles_svm_shader_data.h"
#include "path_tracer_tangent_space.h"
#include "../render/schedule/memory/ooc/accel_cache.h"
#include "../render/schedule/memory/vt/cache.h"

#include <psycles/compiler/cycles_camera.h>
#include <psycles/compiler/cycles_transform.h>
#include <psycles/luisa/cost_model.h>
#include <psycles/luisa/cycles_fast_math.h>
#include <psycles/luisa/cycles_svm.h>
#include <psycles/luisa/cycles_svm_translator.h>
#include <psycles/luisa/device_features.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <utility>

#include <luisa/core/stl/format.h>
#include <luisa/core/stl/string.h>
#include <luisa/dsl/sugar.h>
#include <luisa/runtime/command_list.h>

namespace psycles::luisa_backend::detail {
namespace {

namespace svm = cycles_svm;
namespace abi = compiler::cycles_svm;

struct DisplacementObjectContext {
    contract::InstanceId instance_id{};
    const contract::InstanceDesc *instance{};
    std::uint32_t instance_index{};
};

[[nodiscard]] luisa::float3 host_add(
    luisa::float3 a,
    luisa::float3 b) noexcept {
    return luisa::make_float3(
        a.x + b.x,
        a.y + b.y,
        a.z + b.z);
}

[[nodiscard]] luisa::float3 host_subtract(
    luisa::float3 a,
    luisa::float3 b) noexcept {
    return luisa::make_float3(
        a.x - b.x,
        a.y - b.y,
        a.z - b.z);
}

[[nodiscard]] luisa::float3 host_cross(
    luisa::float3 a,
    luisa::float3 b) noexcept {
    return luisa::make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

[[nodiscard]] luisa::float3 host_safe_normalize(
    luisa::float3 value,
    luisa::float3 fallback = {}) noexcept {
    const auto length_squared =
        value.x * value.x +
        value.y * value.y +
        value.z * value.z;
    if (!(length_squared > 0.0f) ||
        !std::isfinite(length_squared)) {
        return fallback;
    }
    const auto inverse_length =
        1.0f / std::sqrt(length_squared);
    return luisa::make_float3(
        value.x * inverse_length,
        value.y * inverse_length,
        value.z * inverse_length);
}

[[nodiscard]] luisa::float3 host_face_normal(
    const GeometryUpload &upload,
    const Triangle &triangle) noexcept {
    return host_safe_normalize(
        host_cross(
            host_subtract(
                upload.positions[triangle.i1],
                upload.positions[triangle.i0]),
            host_subtract(
                upload.positions[triangle.i2],
                upload.positions[triangle.i0])),
        luisa::make_float3(1.0f, 0.0f, 0.0f));
}

[[nodiscard]] std::vector<luisa::float3>
compute_cycles_vertex_normals(
    const GeometryUpload &upload,
    const std::vector<bool> &triangles) {
    std::vector<luisa::float3> normals(
        upload.positions.size(), luisa::make_float3(0.0f));
    for (std::size_t primitive = 0u;
         primitive < upload.triangles.size();
         ++primitive) {
        if (primitive >= triangles.size() || !triangles[primitive]) {
            continue;
        }
        const auto &triangle = upload.triangles[primitive];
        const auto normal = host_face_normal(upload, triangle);
        normals[triangle.i0] = host_add(normals[triangle.i0], normal);
        normals[triangle.i1] = host_add(normals[triangle.i1], normal);
        normals[triangle.i2] = host_add(normals[triangle.i2], normal);
    }
    return normals;
}

void recompute_cycles_displaced_normals(
    GeometryUpload &upload,
    const CyclesMeshDisplacementPlan &plan,
    const std::vector<luisa::float3> &pre_displacement_vertex_normals) {
    const auto corner_normals =
        (upload.attribute_domains & geometry_normal_corner) != 0u;
    auto recompute = plan.true_displacement_triangles;
    if (corner_normals) {
        recompute.assign(upload.triangles.size(), true);
    }
    if (!std::any_of(recompute.begin(), recompute.end(),
                     [](bool value) noexcept { return value; })) {
        return;
    }
    const auto post = compute_cycles_vertex_normals(upload, recompute);
    if (!corner_normals) {
        std::vector<bool> done(upload.positions.size(), false);
        for (std::size_t primitive = 0u;
             primitive < upload.triangles.size();
             ++primitive) {
            if (primitive >= recompute.size() || !recompute[primitive]) {
                continue;
            }
            const auto &triangle = upload.triangles[primitive];
            const std::array vertices{
                triangle.i0, triangle.i1, triangle.i2};
            for (const auto vertex : vertices) {
                if (vertex >= upload.normals.size() || done[vertex]) {
                    continue;
                }
                upload.normals[vertex] =
                    host_safe_normalize(post[vertex]);
                done[vertex] = true;
            }
        }
        return;
    }

    for (std::size_t primitive = 0u;
         primitive < upload.triangles.size();
         ++primitive) {
        const auto &triangle = upload.triangles[primitive];
        const auto corner = primitive * 3u;
        const auto smooth =
            primitive < upload.triangle_smooth.size() &&
            upload.triangle_smooth[primitive] != 0u;
        if (!smooth) {
            const auto normal = host_face_normal(upload, triangle);
            for (std::size_t offset = 0u; offset < 3u; ++offset) {
                upload.normals[corner + offset] = normal;
            }
            continue;
        }
        const std::array vertices{
            triangle.i0, triangle.i1, triangle.i2};
        for (std::size_t offset = 0u; offset < 3u; ++offset) {
            const auto vertex = vertices[offset];
            const auto before = host_safe_normalize(
                pre_displacement_vertex_normals[vertex]);
            const auto after = host_safe_normalize(post[vertex]);
            const auto delta = host_subtract(after, before);
            upload.normals[corner + offset] = host_safe_normalize(
                host_add(upload.normals[corner + offset], delta));
        }
    }
}

[[nodiscard]] std::map<contract::GeometryId,
                       DisplacementObjectContext>
first_objects_by_geometry(
    const contract::SceneSnapshot &snapshot) {
    std::map<contract::GeometryId, DisplacementObjectContext> result;
    std::uint32_t index = 0u;
    for (const auto &[id, instance] : snapshot.instances) {
        result.try_emplace(
            instance.geometry,
            DisplacementObjectContext{
                .instance_id = id,
                .instance = &instance,
                .instance_index = index});
        ++index;
    }
    return result;
}

// Direct3D 12 caps compute dispatch groups per dimension at 65535, so the
// per-vertex displacement evaluation uses a grid-stride loop and clamps the
// 1D dispatch to these lanes (64 threads per group).
constexpr std::uint32_t k_block_size = 64u;
constexpr std::uint32_t k_max_dispatch_lanes = 65535u * k_block_size;

  using DisplacementEvalShader = luisa::compute::Shader1D<
      luisa::compute::Buffer<luisa::uint4>,
      luisa::compute::Buffer<float>,
      luisa::uint,
      luisa::uint,
      luisa::uint,
      luisa::float4x4,
      luisa::float4x4>;

[[nodiscard]] Float3 ensure_finite_device(
    Float3 value) noexcept {
    using namespace luisa::compute;
    return make_float3(
        select(0.0f, value.x, !luisa::compute::dsl::isnan(value.x) & !luisa::compute::dsl::isinf(value.x)),
        select(0.0f, value.y, !luisa::compute::dsl::isnan(value.y) & !luisa::compute::dsl::isinf(value.y)),
        select(0.0f, value.z, !luisa::compute::dsl::isnan(value.z) & !luisa::compute::dsl::isinf(value.z)));
}

}// namespace

MeshDisplacementSceneBuildResult
MeshDisplacementSceneComponent::build(
    const std::shared_ptr<LuisaSceneData> &scene,
    Stream &stream,
    const contract::SceneSnapshot &snapshot,
    std::span<const CyclesInstanceIntersectionPlan> intersection_plans,
    const std::map<contract::GeometryId, std::uint32_t> &geometry_indices,
    const std::map<contract::GeometryId, std::uint32_t> &triangle_primitive_offsets,
    const std::map<contract::GeometryId, std::uint32_t> &curve_primitive_offsets,
    std::vector<GeometryUpload> &uploads) const {
    MeshDisplacementSceneBuildResult result;
    if (!scene || !scene->cycles_svm) {
        result.diagnostic =
            "mesh displacement requires an active Cycles SVM scene runtime";
        return result;
    }

    struct DisplacedGeometryWork {
        contract::GeometryId geometry_id{};
        const contract::TriangleMeshDesc *geometry{};
        DisplacementObjectContext object;
        std::uint32_t geometry_index{};
        std::uint32_t primitive_offset{};
        std::uint32_t cycles_object_index{};
        CyclesMeshDisplacementPlan plan;
        std::vector<luisa::float3> pre_displacement_vertex_normals;
    };

    const auto objects = first_objects_by_geometry(snapshot);
    std::vector<DisplacedGeometryWork> work_items;
    for (const auto &[geometry_id, geometry] : snapshot.geometries) {
        const auto object_iter = objects.find(geometry_id);
        const auto overrides =
            object_iter != objects.end() &&
                    object_iter->second.instance != nullptr
                ? std::span<const contract::MaterialId>{
                      object_iter->second.instance->material_overrides}
                : std::span<const contract::MaterialId>{};
        auto plan = make_cycles_mesh_displacement_plan(
            geometry, snapshot.materials, overrides);
        if (plan.empty()) {
            continue;
        }
        const auto geometry_iter = geometry_indices.find(geometry_id);
        const auto prim_iter = triangle_primitive_offsets.find(geometry_id);
        if (geometry_iter == geometry_indices.end() ||
            prim_iter == triangle_primitive_offsets.end() ||
            object_iter == objects.end() ||
            object_iter->second.instance == nullptr) {
            result.diagnostic =
                "geometry '" + geometry.name +
                "' has displacement but no Cycles object context";
            return result;
        }
        const auto cycles_obj_iter =
            scene->cycles_svm->object_identities.instance_indices.find(
                object_iter->second.instance_id);
        if (cycles_obj_iter ==
            scene->cycles_svm->object_identities.instance_indices.end()) {
            result.diagnostic =
                "geometry '" + geometry.name +
                "' has displacement without a native Cycles object index";
            return result;
        }
        const auto geometry_index = geometry_iter->second;
        if (geometry_index >= uploads.size() ||
            geometry_index >= scene->geometries.size()) {
            result.diagnostic =
                "geometry '" + geometry.name +
                "' has an invalid displacement resource index";
            return result;
        }

        auto &upload = uploads[geometry_index];
        // Cycles Mesh::add_undisplaced snapshots these attributes before
        // any vertex is moved. BOTH's bump-eval state and Normal Map's
        // ORIGINAL base must read the immutable representation even when a
        // neighboring TRUE triangle later changes shared normals.
        upload.undisplaced_positions = upload.positions;
        upload.undisplaced_normals = upload.normals;
        upload.undisplaced_uv_tangents = upload.uv_tangents;

        std::vector<luisa::float3> pre_displacement_vertex_normals;
        if ((upload.attribute_domains & geometry_normal_corner) != 0u) {
            pre_displacement_vertex_normals = compute_cycles_vertex_normals(
                upload, std::vector<bool>(upload.triangles.size(), true));
        }

        work_items.emplace_back(DisplacedGeometryWork{
            .geometry_id = geometry_id,
            .geometry = &geometry,
            .object = object_iter->second,
            .geometry_index = geometry_index,
            .primitive_offset = prim_iter->second,
            .cycles_object_index = cycles_obj_iter->second,
            .plan = std::move(plan),
            .pre_displacement_vertex_normals =
                std::move(pre_displacement_vertex_normals)});
    }

    if (!work_items.empty()) {
        stream << scene->texture_heap.update() << scene->heap.update();
        if (!finalize_cycles_svm_scene_runtime(
                scene,
                snapshot,
                intersection_plans,
                uploads,
                geometry_indices,
                triangle_primitive_offsets,
                curve_primitive_offsets,
                result.diagnostic)) {
            return result;
        }
        upload_cycles_svm_scene_runtime(stream, *scene->cycles_svm);
        stream << synchronize();

        const auto shader_count = static_cast<std::size_t>(
            scene->cycles_svm->compilation.table.shader_count);
        const auto camera_transform = to_luisa(scene->camera.transform);
        const auto camera_inverse_transform = to_luisa(
            compiler::cycles_inverse_affine_transform(scene->camera.transform));
        const auto camera_setup = compiler::make_cycles_camera_projection(
            scene->camera, 1u, 1u);
        const auto camera_world_to_ndc = to_luisa(camera_setup.world_to_ndc);
        const auto strategy = svm_compilation_policy(scene->device).strategy;

        std::vector<std::uint32_t> displacement_shader_indices;
        if (scene->virtual_texture_cache) {
            for (const auto &work : work_items) {
                for (const auto &evaluation : work.plan.evaluations) {
                    if (const auto shader_iter =
                            scene->cycles_svm->material_shader_indices.find(
                                evaluation.material);
                        shader_iter !=
                            scene->cycles_svm->material_shader_indices.end() &&
                        shader_iter->second < shader_count) {
                        displacement_shader_indices.push_back(shader_iter->second);
                    }
                }
            }
        }
        TemporaryDirectTextureScope vt_temp_direct_textures{
            scene,
            stream,
            scene->virtual_texture_cache && !displacement_shader_indices.empty()
                ? collect_shader_routine_image_ids(
                      scene->cycles_svm->compilation,
                      displacement_shader_indices,
                      compiler::cycles_svm::SHADER_TYPE_DISPLACEMENT)
                : std::set<contract::ImageId>{}};

        // Cache compiled displacement shaders by their complete pass-time
        // specialization. The finalized scene runtime, camera transforms, SVM
        // compilation strategy, device features and fast-math guard are fixed
        // for this loop; the only compile-time input that varies per mesh is
        // `active_shader_mask`, so an exact mask key is complete.
        std::map<std::vector<std::uint8_t>, DisplacementEvalShader> shader_cache;

          struct DisplacementEvalJob {
              std::size_t work_index{};
              luisa::vector<luisa::uint4> evaluations;
              luisa::vector<float> output;
              luisa::compute::Buffer<luisa::uint4> evaluation_buffer;
              luisa::compute::Buffer<float> output_buffer;
            DisplacementEvalShader shader;
            std::uint32_t cycles_object_index{};
            std::uint32_t primitive_offset{};
            luisa::float4x4 object_to_world{};
            luisa::float4x4 world_to_object{};
            std::uint32_t dispatch_lanes{};
        };
        // Meshes are independent displacement evaluations (no mesh reads
        // another's displaced vertices), so all upload/dispatch/readback
        // commands can share one CommandList submission. Cap transient
        // staging memory so huge scenes flush in bounded batches.
        constexpr std::size_t kMaxDisplacementBatchBytes = 256ull << 20u;
        std::vector<DisplacementEvalJob> batch;
        batch.reserve(work_items.size());
        std::size_t batch_gpu_bytes = 0u;

        auto flush_batch = [&]() {
            if (batch.empty()) {
                return;
            }
            luisa::compute::CommandList command_list;
            for (auto &job : batch) {
                command_list
                    << job.evaluation_buffer.copy_from(
                           luisa::span{job.evaluations})
                    << job.shader(
                           job.evaluation_buffer,
                           job.output_buffer,
                           job.cycles_object_index,
                           job.primitive_offset,
                           static_cast<luisa::uint>(job.evaluations.size()),
                           job.object_to_world,
                           job.world_to_object)
                           .dispatch(job.dispatch_lanes)
                    << job.output_buffer.copy_to(luisa::span{job.output});
            }
            // Every host vector and GPU buffer referenced by the command list
            // stays alive in `batch` until this synchronization completes.
            stream << command_list.commit() << synchronize();
              for (auto &job : batch) {
                  auto &work = work_items[job.work_index];
                  auto &upload = uploads[work.geometry_index];
                  const auto evaluation_count = job.evaluations.size();
                  for (std::size_t index = 0u; index < evaluation_count; ++index) {
                      const auto vertex = job.evaluations[index].x;
                      const auto offset = luisa::make_float3(
                          job.output[index],
                          job.output[evaluation_count + index],
                          job.output[2u * evaluation_count + index]);
                      upload.positions[vertex] = host_add(
                          upload.positions[vertex], offset);
                  }
                recompute_cycles_displaced_normals(
                    upload, work.plan, work.pre_displacement_vertex_normals);
                // Cycles regenerates current MikkTSpace after positions and any
                // affected normals change. ORIGINAL-base bindings remain on the
                // immutable pre-displacement frames captured above.
                recompute_cycles_tangent_space(upload, !upload.uv_tangents.empty());
                result.displaced_geometry_indices.emplace_back(work.geometry_index);
            }
            batch.clear();
            batch_gpu_bytes = 0u;
        };

        for (std::size_t work_index = 0u; work_index < work_items.size(); ++work_index) {
            auto &work = work_items[work_index];
            luisa::vector<luisa::uint4> evaluations;
            evaluations.reserve(work.plan.evaluations.size());
            std::vector<std::uint8_t> active_shader_mask(shader_count, 0u);
            for (const auto &evaluation : work.plan.evaluations) {
                const auto shader_iter =
                    scene->cycles_svm->material_shader_indices.find(
                        evaluation.material);
                if (shader_iter ==
                        scene->cycles_svm->material_shader_indices.end() ||
                    shader_iter->second >= shader_count) {
                    result.diagnostic =
                        "geometry '" + work.geometry->name +
                        "' displacement references an unavailable material";
                    flush_batch();
                    reset_cycles_svm_scene_runtime(*scene->cycles_svm);
                    return result;
                }
                const auto shader_index = shader_iter->second;
                active_shader_mask[shader_index] = 1u;
                evaluations.emplace_back(luisa::make_uint4(
                    evaluation.vertex_index,
                    evaluation.primitive_index,
                    evaluation.corner_index,
                    shader_index));
            }

            auto shader_iter = shader_cache.find(active_shader_mask);
            if (shader_iter == shader_cache.end()) {
                const cycles_fast_math::ScopedNativeSfuFastMathGuard fast_math_guard{
                    scene->tuning.native_sfu_fast_math};
                const ScopedDeviceFeaturesGuard device_features_guard{
                    scene->device_features};
                Kernel1D evaluate =
                [scene,
                 &active_shader_mask,
                 camera_transform,
                 camera_inverse_transform,
                 camera_world_to_ndc,
                 strategy](
                      luisa::compute::BufferVar<luisa::uint4> records,
                      luisa::compute::BufferVar<float> output_values,
                    UInt cycles_object_index,
                    UInt primitive_offset,
                    UInt evaluation_count,
                    luisa::compute::Float4x4 object_to_world,
                    luisa::compute::Float4x4 world_to_object) noexcept {
                    set_block_size(k_block_size, 1u, 1u);
                    $for(eval_idx,
                         dispatch_x(),
                         evaluation_count,
                         luisa::compute::dispatch_size_x()) {
                        const auto record = records.read(eval_idx);
                        const auto primitive = record.y;
                        const auto corner_index = record.z;
                        const auto shader_index = record.w;

                        Var<RenderKernelParameters> params;
                        params.full_width = 1u;
                        params.full_height = 1u;
                        params.camera_transform = camera_transform;
                        params.camera_inverse_transform = camera_inverse_transform;
                        params.camera_world_to_ndc = camera_world_to_ndc;

                        const PathCyclesSvmKernelGlobals kg{
                            scene,
                            params,
                            scene->camera.projection,
                            Bool{true},
                            Bool{true},
                            PathCyclesSvmShaderDomain::all_shaders,
                            active_shader_mask,
                            true};
                        const svm::TransformState transforms{
                            camera_transform,
                            camera_inverse_transform,
                            object_to_world,
                            world_to_object};

                        const UInt cycles_prim = primitive_offset + primitive;
                        const UInt object_flags =
                            scene->cycles_svm->objects->object_flag_buffer->read(
                                cycles_object_index);
                        const Expr<Buffer<abi::KernelShader>> shaders{
                            *scene->cycles_svm->kernel_shader_buffer};
                        const UInt shader_flags =
                            shaders->read(shader_index).flags.cast<std::uint32_t>();

                        Float2 barycentric = make_float2(0.0f);
                        barycentric = select(
                            barycentric,
                            make_float2(1.0f, 0.0f),
                            corner_index == 1u);
                        barycentric = select(
                            barycentric,
                            make_float2(0.0f, 1.0f),
                            corner_index == 2u);

                        const auto zero = make_float3(0.0f);
                        const auto identity = make_float4x4(1.0f);
                        svm::ShaderData sd{
                            zero,
                            zero,
                            zero,
                            zero,
                            svm::primitive_triangle,
                            shader_index | svm::shader_smooth_normal,
                            shader_flags,
                            object_flags,
                            cycles_prim,
                            barycentric.x,
                            barycentric.y,
                            cycles_object_index,
                            0.5f,
                            0.0f,
                            0.0f,
                            0.0f,
                            1.0f,
                            0.0f,
                            0.0f,
                            1.0f,
                            zero,
                            zero,
                            identity,
                            identity,
                            0u,
                            nullptr};

                        cycles_svm_triangle_shader_setup(
                            kg,
                            transforms,
                            kg.triangle_vertices(cycles_object_index, cycles_prim),
                            sd);
                        sd.wi = sd.N;
                        sd.ray_P = sd.P;

                        const Float3 initial_P = sd.P;
                        const auto usage =
                            scene->cycles_svm->compilation.table.usage_for(
                                abi::SHADER_TYPE_DISPLACEMENT);
                        const svm::PathState path_state{0u, 0u};
                        svm::translate_svm_nodes_assume_valid(
                            svm::SvmTranslationRequest{
                                .kernel_globals = kg,
                                .table = scene->cycles_svm->compilation.table,
                                .words = *scene->cycles_svm->word_buffer,
                                .shader_type = abi::SHADER_TYPE_DISPLACEMENT,
                                .kernel_features =
                                    scene->cycles_svm->kernel_features |
                                    svm::kernel_feature_node_bump,
                                .node_feature_mask =
                                    svm::kernel_feature_node_mask_displacement,
                                .node_types_used = usage.node_types_used,
                                .transform_state = transforms,
                                .shader_data = sd,
                                .path_state = path_state,
                                .stack_size =
                                    std::max<std::size_t>(1u, usage.peak_stack_usage),
                                .noise_usage = usage.noise_usage,
                                .active_shader_mask = active_shader_mask},
                            strategy);

                        const Float3 world_displacement = sd.P - initial_P;
                        const Float3 object_displacement =
                            (world_to_object *
                             make_float4(world_displacement, 0.0f))
                                .xyz();
                          const Float3 finite_displacement =
                              ensure_finite_device(object_displacement);
                          output_values.write(eval_idx, finite_displacement.x);
                          output_values.write(evaluation_count + eval_idx,
                                              finite_displacement.y);
                          output_values.write(2u * evaluation_count + eval_idx,
                                              finite_displacement.z);
                    };
                };

                luisa::compute::ShaderOption shader_options;
                shader_options.enable_cache = true;
                // Cycles builds device displacement with the same fast-math
                // policy as its render kernels. Displacement has a structural
                // finite-value contract, but no cross-backend last-bit contract;
                // do not serialize arithmetic merely to freeze an oracle hash.
                shader_options.enable_fast_math = true;
#ifdef PSYCLES_COST_MODEL_ENABLE
                // Distinct specializations need distinct cost-model names;
                // meshes sharing a mask reuse this compiled shader.
                const auto cost_model_name =
                    work_items.size() == 1u
                        ? luisa::string{"displacement_eval"}
                        : luisa::format(
                              "displacement_eval_{}", work.geometry_index);
                evaluate.function()->set_name(cost_model_name);
                auto compiled = scene->device.compile(
                    evaluate,
                    with_cost_model_option(
                        scene->device, shader_options, cost_model_name));
#else
                auto compiled = scene->device.compile(evaluate, shader_options);
#endif
                shader_iter = shader_cache.emplace(
                    active_shader_mask, std::move(compiled)).first;
            }

              const auto evaluation_count = evaluations.size();
              const auto job_gpu_bytes =
                  evaluation_count *
                  (sizeof(luisa::uint4) + 3u * sizeof(float));
            if (!batch.empty() &&
                (batch_gpu_bytes >= kMaxDisplacementBatchBytes ||
                 job_gpu_bytes > kMaxDisplacementBatchBytes - batch_gpu_bytes)) {
                flush_batch();
            }

            DisplacementEvalJob job;
            job.work_index = work_index;
            job.evaluations = std::move(evaluations);
                          job.output.resize(job.evaluations.size() * 3u);
            job.shader = shader_iter->second;
            job.cycles_object_index = work.cycles_object_index;
            job.primitive_offset = work.primitive_offset;
            job.object_to_world = to_luisa(work.object.instance->transform);
            job.world_to_object = luisa::inverse(job.object_to_world);
            job.dispatch_lanes = static_cast<std::uint32_t>(
                std::min<std::size_t>(job.evaluations.size(), k_max_dispatch_lanes));
            job.evaluation_buffer =
                scene->device.create_buffer<luisa::uint4>(job.evaluations.size());
              job.output_buffer =
                  scene->device.create_buffer<float>(job.evaluations.size() * 3u);
            batch.emplace_back(std::move(job));
            batch_gpu_bytes += job_gpu_bytes;
        }
        flush_batch();

        // Clear the pre-displacement DeviceScene geometry/object upload so
        // the main finalize_cycles_svm_scene_runtime call packs the displaced
        // positions, recomputed normals/tangents, and undisplaced snapshots.
        reset_cycles_svm_scene_runtime(*scene->cycles_svm);
    }

    const std::set<std::uint32_t> displaced{
        result.displaced_geometry_indices.begin(),
        result.displaced_geometry_indices.end()};
    luisa::compute::CommandList mesh_build_list;
    for (std::size_t index = 0u;
         index < scene->geometries.size();
         ++index) {
        if (displaced.contains(static_cast<std::uint32_t>(index))) {
            auto &resource = scene->geometries[index];
            auto &upload = uploads[index];
            mesh_build_list << resource.positions.copy_from(
                luisa::span{upload.positions});
        }
    }
    if (!mesh_build_list.empty()) {
        stream << mesh_build_list.commit() << synchronize();
    }
    if (!scene->ooc_accel_cache || !scene->ooc_accel_cache->supported()) {
        constexpr std::uint64_t kMaxTrisPerBlasBatch = 4'000'000ull;
        for (std::size_t start = 0u; start < scene->geometries.size();) {
            luisa::compute::CommandList blas_batch;
            std::uint64_t batch_tris = 0u;
            std::size_t end = start;
            while (end < scene->geometries.size()) {
                const std::uint64_t geom_tris =
                    end < uploads.size()
                        ? static_cast<std::uint64_t>(uploads[end].triangles.size())
                        : 0u;
                if (end > start && batch_tris + geom_tris > kMaxTrisPerBlasBatch) {
                    break;
                }
                if (scene->geometries[end].mesh) {
                    blas_batch << scene->geometries[end].mesh.build();
                }
                batch_tris += geom_tris;
                ++end;
            }
            if (!blas_batch.empty()) { stream << blas_batch.commit() << synchronize(); }
            start = end;
        }
    }
    return result;
}

}// namespace psycles::luisa_backend::detail
