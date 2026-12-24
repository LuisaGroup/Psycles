#include <psycles/platform/recording.h>
#include "volume_majorant.h"
#include "../volumes/volume_density_bounds.h"

#include "../shaders/context/shader_identity.h"
#include "../shaders/context/evaluation.h"
#include "../schedule/svm_compilation_policy.h"
#include "../shaders/context/kernel_globals.h"
#include "../shaders/context/volume.h"

#include <luisa/core/logging.h>
#include <luisa/runtime/command_list.h>
#include <psycles/platform/cost_model.h>
#include <psycles/platform/fast_math.h>
#include <psycles/platform/lookup3.h>
#include <psycles/render/samplers/sobol_burley.h>
#include <psycles/compiler/lowering/translator.h>
#include <psycles/platform/device_features.h>
#include <psycles/render/volumes/volume_majorant_prepass.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <set>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace psycles::render::detail {
namespace {

// 128-thread groups balance block-launch overhead against register/LDS-free
// occupancy for the density bake (swept against 64 and 256).
inline constexpr std::uint32_t kVolumeMajorantEvalBlockSize = 128u;

namespace abi = compiler::svm;

// Bit-exact equivalent of
// samplers::sobol_burley_sample_3d(index, 0u, 0u, 0xffffffffu).
[[nodiscard]] Float3 majorant_sobol_sample_3d(UInt index) noexcept {
  return samplers::sobol_burley_sample_3d_lut_free(index);
}

[[nodiscard]] bool is_literal_u64(
    Expr<luisa::ulong> expr, std::uint64_t target) noexcept {
    const auto *raw = expr.expression();
    if (raw == nullptr || raw->tag() != luisa::compute::Expression::Tag::LITERAL) {
        return false;
    }
    const auto &val = static_cast<const luisa::compute::LiteralExpr *>(raw)->value();
    if (const auto *u = luisa::get_if<luisa::ulong>(&val)) {
        return *u == target;
    }
    if (const auto *s = luisa::get_if<luisa::slong>(&val)) {
        return *s == static_cast<luisa::slong>(target);
    }
    if (const auto *u32 = luisa::get_if<luisa::uint>(&val)) {
        return *u32 == target;
    }
    return false;
}

[[nodiscard]] Float3 apply_w2o_rows(
    Expr<luisa::float4> r0, Expr<luisa::float4> r1, Expr<luisa::float4> r2,
    Expr<luisa::float3> p) noexcept {
    return make_float3(
        dot(make_float3(r0.x, r0.y, r0.z), p) + r0.w,
        dot(make_float3(r1.x, r1.y, r1.z), p) + r1.w,
        dot(make_float3(r2.x, r2.y, r2.z), p) + r2.w);
}

// Per-cell cached KernelGlobals for the majorant density bake. On DXIL, the
// generic cycles_find_attribute / cycles_obj_inv_pos* Callables are inlined
// only after XIR LICM, leaving the attribute-map $while walk and 12 scalar
// object/attribute loads inside every one of the 16 density samples. Serving
// these loop-invariant values from registers removes all per-sample table
// walks and object/attribute reloads while preserving exact Cycles semantics.
class MajorantCellKernelGlobals final
    : public shaders::detail::DelegatingKernelGlobals {
  private:
    UInt _attribute_map_offset;
    UInt2 _generated_lookup;
    Float4 _w2o_r0, _w2o_r1, _w2o_r2;
    Float _volume_density;

  public:
    MajorantCellKernelGlobals(
        const shaders::KernelGlobals &inner,
        Expr<std::uint32_t> attribute_map_offset,
        Expr<luisa::uint2> generated_lookup,
        Expr<luisa::float4> w2o_r0,
        Expr<luisa::float4> w2o_r1,
        Expr<luisa::float4> w2o_r2,
        Expr<float> volume_density) noexcept
        : DelegatingKernelGlobals{inner},
          _attribute_map_offset{attribute_map_offset},
          _generated_lookup{generated_lookup},
          _w2o_r0{w2o_r0}, _w2o_r1{w2o_r1}, _w2o_r2{w2o_r2},
          _volume_density{volume_density} {}

    [[nodiscard]] std::optional<shaders::SurfaceAttributeBuffers>
    surface_attribute_buffers() const noexcept override {
        auto bufs = _inner.surface_attribute_buffers();
        if (bufs) {
            // Route find_attribute() / find_attribute_from_base_offset() onto
            // the generic path (which uses our register-cached
            // object_attribute_map_offset / find_attribute_map_offset instead
            // of the outlined $while-walk Callables), while keeping is_rec709
            // and all surface/voxel attribute buffers intact for
            // primitive_surface_attribute_impl().
            bufs->object_buffer = nullptr;
            bufs->attribute_map_buffer = nullptr;
        }
        return bufs;
    }

    [[nodiscard]] UInt object_attribute_map_offset(
        Expr<std::uint32_t> object) const noexcept override {
        static_cast<void>(object);
        return _attribute_map_offset;
    }

    [[nodiscard]] std::optional<luisa::compute::UInt2>
    find_attribute_map_offset(
        Expr<std::uint32_t> start_offset,
        Expr<luisa::ulong> id) const noexcept override {
        if (is_literal_u64(id, abi::ATTR_STD_GENERATED_TRANSFORM)) {
            return _generated_lookup;
        }
        return _inner.find_attribute_map_offset(start_offset, id);
    }

    [[nodiscard]] Float3 object_inverse_position_transform_if_object(
        const shaders::ShaderData &shader_data,
        Expr<luisa::float3> value) const noexcept override {
        Float3 out = value;
        $if(shader_data.object != shaders::object_none) {
            out = apply_w2o_rows(_w2o_r0, _w2o_r1, _w2o_r2, value);
        };
        return out;
    }

    [[nodiscard]] shaders::Dual3 object_inverse_position_transform_if_object_derivative(
        const shaders::ShaderData &shader_data,
        const shaders::Dual3 &value) const noexcept override {
        shaders::Dual3 out = value;
        $if(shader_data.object != shaders::object_none) {
            out.val = apply_w2o_rows(_w2o_r0, _w2o_r1, _w2o_r2, value.val);
            out.dx = make_float3(
                dot(_w2o_r0.xyz(), value.dx), dot(_w2o_r1.xyz(), value.dx),
                dot(_w2o_r2.xyz(), value.dx));
            out.dy = make_float3(
                dot(_w2o_r0.xyz(), value.dy), dot(_w2o_r1.xyz(), value.dy),
                dot(_w2o_r2.xyz(), value.dy));
        };
        return out;
    }

    [[nodiscard]] Float3 object_inverse_position_transform(
        const shaders::ShaderData &shader_data,
        Expr<luisa::float3> value) const noexcept override {
        static_cast<void>(shader_data);
        return apply_w2o_rows(_w2o_r0, _w2o_r1, _w2o_r2, value);
    }

    [[nodiscard]] std::optional<Float> object_volume_density(
        Expr<std::uint32_t> object) const noexcept override {
        return select(1.0f, _volume_density, object != shaders::object_none);
    }
};

[[nodiscard]] std::optional<VolumeMajorantBounds>
object_bounds(
    const scene::TriangleMeshDesc &geometry)
    noexcept {
    if (geometry.positions.empty()) {
        return std::nullopt;
    }
    auto minimum = geometry.positions.front();
    auto maximum = geometry.positions.front();
    for (const auto point : geometry.positions) {
        minimum.x = std::min(minimum.x, point.x);
        minimum.y = std::min(minimum.y, point.y);
        minimum.z = std::min(minimum.z, point.z);
        maximum.x = std::max(maximum.x, point.x);
        maximum.y = std::max(maximum.y, point.y);
        maximum.z = std::max(maximum.z, point.z);
    }
    if (minimum == maximum) {
        // Cycles skips only an entirely collapsed mesh bound. One or two
        // degenerate axes are retained and become the root-majorant path.
        return std::nullopt;
    }
    return VolumeMajorantBounds{
        .minimum =
            {minimum.x, minimum.y, minimum.z},
        .maximum =
            {maximum.x, maximum.y, maximum.z}};
}

[[nodiscard]] float cycles_volume_scale(
    const Mat4f &transform) noexcept {
    constexpr auto inverse_sqrt_three =
        0.57735026918962576451f;
    const auto &e = transform.elements;
    const Vec3f transformed{
        (e[0u] + e[4u] + e[8u]) *
            inverse_sqrt_three,
        (e[1u] + e[5u] + e[9u]) *
            inverse_sqrt_three,
        (e[2u] + e[6u] + e[10u]) *
            inverse_sqrt_three};
    return std::sqrt(
        transformed.x * transformed.x +
        transformed.y * transformed.y +
        transformed.z * transformed.z);
}

[[nodiscard]] std::set<scene::MaterialId>
effective_materials(
    const scene::TriangleMeshDesc &geometry,
    const scene::InstanceDesc &instance) {
    std::set<scene::MaterialId> result;
    const auto slot_count =
        std::max(
            geometry.material_slots.size(),
            instance.material_overrides.size());
    for (auto slot = std::size_t{0u};
         slot < slot_count;
         ++slot) {
        if (slot <
            instance.material_overrides.size()) {
            result.emplace(
                instance.material_overrides[slot]);
        } else if (
            !geometry.material_slots.empty()) {
            result.emplace(
                geometry.material_slots[
                    std::min(
                        slot,
                        geometry.material_slots.size() -
                            1u)]);
        }
    }
    return result;
}

[[nodiscard]] bool finite(
    const VolumeMajorantBounds &bounds) noexcept {
    return
        std::isfinite(bounds.minimum.x) &&
        std::isfinite(bounds.minimum.y) &&
        std::isfinite(bounds.minimum.z) &&
        std::isfinite(bounds.maximum.x) &&
        std::isfinite(bounds.maximum.y) &&
        std::isfinite(bounds.maximum.z);
}

[[nodiscard]] bool finite(
    const Mat4f &transform) noexcept {
    return std::all_of(
        transform.elements.begin(),
        transform.elements.end(),
        [](float value) noexcept {
            return std::isfinite(value);
        });
}

[[nodiscard]] std::string root_label(
    const VolumeMajorantSceneRoot &root) {
    return "volume majorant root for material " +
           std::to_string(root.material.value) +
           " and range " +
           std::to_string(root.range_index);
}

[[nodiscard]] std::optional<std::string>
validate_local_hierarchy(
    const VolumeMajorantSceneRoot &planned,
    const VolumeMajorantHierarchy &source) {
    const auto label = root_label(planned);
    if (source.nodes.empty() ||
        source.root.node >= source.nodes.size()) {
        return label +
               " has an invalid local root";
    }
    if (source.nodes[source.root.node].parent != -1) {
        return label +
               " root has a parent";
    }

    std::vector<std::uint8_t> visited(
        source.nodes.size(), 0u);
    std::vector<std::uint32_t> pending{
        source.root.node};
    auto visited_count = std::size_t{0u};
    while (!pending.empty()) {
        const auto index = pending.back();
        pending.pop_back();
        if (visited[index] != 0u) {
            return label +
                   " is cyclic or shares a child";
        }
        visited[index] = 1u;
        ++visited_count;

        const auto &node = source.nodes[index];
        if (!std::isfinite(node.sigma_minimum) ||
            !std::isfinite(node.sigma_maximum) ||
            node.sigma_minimum < 0.0f ||
            node.sigma_maximum <
                node.sigma_minimum) {
            return label +
                   " has invalid node extrema";
        }
        if (node.parent < -1 ||
            node.first_child < -1) {
            return label +
                   " uses a negative index other than the "
                   "tree sentinel";
        }
        if (node.first_child < 0) {
            continue;
        }

        const auto first_child =
            static_cast<std::size_t>(
                node.first_child);
        constexpr auto child_count =
            std::size_t{8u};
        if (first_child >
                source.nodes.size() ||
            source.nodes.size() -
                    first_child <
                child_count) {
            return label +
                   " has an incomplete octree child block";
        }
        for (auto child = std::size_t{0u};
             child < child_count;
             ++child) {
            const auto child_index =
                first_child + child;
            if (source.nodes[child_index].parent !=
                static_cast<std::int32_t>(
                    index)) {
                return label +
                       " has a child with a mismatched "
                       "parent";
            }
            pending.emplace_back(
                static_cast<std::uint32_t>(
                    child_index));
        }
    }
    if (visited_count != source.nodes.size()) {
        return label +
               " contains nodes unreachable from its root";
    }
    return std::nullopt;
}

}// namespace

std::uint32_t volume_majorant_eval_block_size() noexcept {
    return kVolumeMajorantEvalBlockSize;
}

VolumeMajorantCellExtrema evaluate_volume_majorant_cell_fast(
    const std::shared_ptr<SceneData> &scene,
    const Var<RenderKernelParameters> &parameters,
    const VolumeStackEntry &entry,
    const VolumeMajorantGrid &grid,
    luisa::compute::UInt3 coordinate,
    bool grid_in_object_space) noexcept {
    const auto resolution = grid.resolution;
    const auto cell_index =
        (coordinate.z * resolution + coordinate.y) * resolution + coordinate.x;
    const auto inv_res = 1.0f / cast<float>(resolution);
    const auto cell_size = (grid.maximum - grid.minimum) * inv_res;
    const auto cell_minimum = grid.minimum +
        make_float3(cast<float>(coordinate.x), cast<float>(coordinate.y),
                    cast<float>(coordinate.z)) * cell_size;
    const auto padding = cell_size * volume_majorant_voxel_padding;
    const auto sample_minimum = cell_minimum - padding;
    const auto sample_size = cell_size + 2.0f * padding;

    const Bool has_object = entry.object != shaders::object_none;
    const auto obj = scene->shader_runtime->objects->object_buffer->read(
        select(0u, entry.object, has_object));
    UInt shader_flags = def(0u);
    $if(entry.shader != ~0u) {
        shader_flags = (*scene->shader_runtime->kernel_shader_buffer)
                           ->read(entry.shader & shaders::shader_mask)
                           .flags.cast<unsigned>();
    };
    UInt object_flags = def(0u);
    $if(has_object) {
        object_flags =
            scene->shader_runtime->objects->object_flag_buffer->read(entry.object);
    };

    Bool homogeneous =
        (shader_flags & static_cast<unsigned>(abi::SD_HETEROGENEOUS_VOLUME)) == 0u;
    $if(homogeneous &
        ((shader_flags & static_cast<unsigned>(abi::SD_NEED_VOLUME_ATTRIBUTES)) != 0u) &
        has_object) {
        homogeneous =
            (object_flags & static_cast<unsigned>(abi::SD_OBJECT_HAS_VOLUME_ATTRIBUTES)) == 0u;
    };
    const auto samples = select(volume_majorant_samples_per_cell, 1u, homogeneous);

    Bool transform = false;
    $if(has_object) {
        if (grid_in_object_space) {
            transform = true;
        } else {
            transform = (object_flags &
                         static_cast<unsigned>(abi::SD_OBJECT_TRANSFORM_APPLIED)) == 0u;
        }
    };

    const auto unpack = [](Var<abi::PackedTransform> t) noexcept {
        return shaders::detail::transform_from_rows(
            make_float4(t.x.x, t.x.y, t.x.z, t.x.w),
            make_float4(t.y.x, t.y.y, t.y.z, t.y.w),
            make_float4(t.z.x, t.z.y, t.z.z, t.z.w));
    };
    const auto identity = make_float4x4(1.0f);
    luisa::compute::Float4x4 object_to_world = identity, world_to_object = identity;
    $if(has_object) {
        object_to_world = unpack(obj.tfm);
        world_to_object = unpack(obj.itfm);
    };

    PathCyclesSvmKernelGlobals kg{
        scene,
        parameters,
        scene->camera.projection,
        true,
        true,
        PathCyclesSvmShaderDomain::all_shaders,
        {},
        false,
        nullptr,
        nullptr,
        nullptr};
    // The analytic field is clamped to [0,1]. Evaluate both endpoints
    // through its linear coefficient graph instead of estimating a bound
    // from finitely many samples of procedural noise.
    const auto &geometry = scene->shader_runtime->geometry;
    const bool has_cloud = geometry && std::any_of(
        geometry->image.volume_grids.begin(), geometry->image.volume_grids.end(),
        [](const auto &v) { return v.dim_x == 0u; });
    Float endpoint = 1.0f;
    if (has_cloud) { kg.use_volume_range_endpoint(endpoint); }
    // Precompute the generated-transform attribute lookup once per cell instead
    // of walking attribute_map_buffer on every sample.
    UInt2 generated_lookup = def(make_uint2(0u, 0u));
    $if(has_object) {
        if (const auto res = kg.find_attribute_map_offset(
                obj.attribute_map_offset,
                static_cast<luisa::ulong>(abi::ATTR_STD_GENERATED_TRANSFORM))) {
            generated_lookup = *res;
        }
    };

    const MajorantCellKernelGlobals cached_kg{
        kg, obj.attribute_map_offset, generated_lookup,
        make_float4(obj.itfm.x.x, obj.itfm.x.y, obj.itfm.x.z, obj.itfm.x.w),
        make_float4(obj.itfm.y.x, obj.itfm.y.y, obj.itfm.y.z, obj.itfm.y.w),
        make_float4(obj.itfm.z.x, obj.itfm.z.y, obj.itfm.z.z, obj.itfm.z.w),
        obj.volume_density};

    const shaders::PathState state{shaders::path_ray_visibility_camera, 0u};
    const shaders::TransformState transforms{
        parameters.camera_transform, parameters.camera_inverse_transform,
        object_to_world, world_to_object};
    const auto usage =
        scene->shader_runtime->compilation.table.usage_for(abi::SHADER_TYPE_VOLUME);
    const auto strategy = svm_compilation_policy(scene->device).strategy;

    shaders::ClosurePool closures{0u};
    auto sd = setup_cycles_svm_volume_shader_data(
        sample_minimum, make_float3(0.0f), 0.0f, 0.5f, entry.object, &closures);
    sd.flag = shaders::shader_data_is_volume_shader_eval;
    sd.lcg_state = platform::lookup3::hash(cell_index ^ 0x15b4f88du, 0u, 0u);

    Float minimum = std::numeric_limits<float>::max();
    Float maximum = -std::numeric_limits<float>::max();
    UInt sample = 0u;
    const auto base_index = cell_index * samples;
    $while(sample < samples) {
        if (has_cloud) { endpoint = select(1.0f, 0.0f, (sample & 1u) != 0u); }
        const auto random = majorant_sobol_sample_3d(base_index + sample);
        Float3 position = sample_minimum + random * sample_size;
        $if(transform) {
            position = (object_to_world * make_float4(position, 1.0f)).xyz();
        };
        sd.P = position;
        closures.set_left(0u);
        sd.closure_transparent_extinction = make_float3(0.0f);
        sd.closure_emission_background = make_float3(0.0f);
        $if(entry.shader != ~0u) {
            sd.object = entry.object;
            sd.shader = entry.shader;
            sd.flag = (sd.flag & ~static_cast<unsigned>(abi::SD_SHADER_FLAGS)) |
                      shader_flags;
            sd.object_flag =
                (sd.object_flag & ~static_cast<unsigned>(abi::SD_OBJECT_FLAGS)) |
                select(0u, object_flags, has_object);
            compiler::lowering::translate_svm_nodes_assume_valid(
                with_cycles_svm_tuning(
                    *scene,
                    compiler::lowering::SvmTranslationRequest{
                        .kernel_globals = cached_kg,
                        .table = scene->shader_runtime->compilation.table,
                        .words = *scene->shader_runtime->word_buffer,
                        .shader_type = abi::SHADER_TYPE_VOLUME,
                        .kernel_features = scene->shader_runtime->kernel_features,
                        .node_feature_mask =
                            shaders::kernel_feature_node_mask_volume &
                            ~shaders::kernel_feature_node_light_path,
                        .node_types_used = usage.node_types_used,
                        .transform_state = transforms,
                        .shader_data = sd,
                        .path_state = state,
                        .stack_size = std::max<std::size_t>(
                            1u, usage.peak_stack_usage),
                        .noise_usage = usage.noise_usage,
                        .max_groups_per_outlined_chunk = std::size_t{0u}}),
                strategy);
        };
        const auto sigma = max(
            max(sd.closure_transparent_extinction.x,
                max(sd.closure_transparent_extinction.y,
                    sd.closure_transparent_extinction.z)),
            max(sd.closure_emission_background.x,
                max(sd.closure_emission_background.y,
                    sd.closure_emission_background.z)));
        minimum = min(minimum, sigma);
        maximum = max(maximum, sigma);
        sample += 1u;
    };
    const auto inv_density = 1.0f / select(1.0f, obj.volume_density, has_object);
    return {.minimum = minimum * inv_density, .maximum = maximum * inv_density};
}

VolumeMajorantScenePlan
VolumeMajorantSceneComponent::plan(
    const SceneSnapshot &snapshot,
    const std::map<
        scene::MaterialId,
        VolumeMajorantSceneMaterial>
        &materials) const {
    const auto start = std::chrono::steady_clock::now();
    const auto *fast = std::getenv("PSYCLES_FAST_SVM_GEOMETRY");
    // Share local bounds only. The world transform, scale and material
    // overrides below remain specific to each placement.
    const bool cache_bounds = fast ? std::string_view{fast} == "1"
                                   : snapshot.instances.size() > 1u;
    VolumeMajorantScenePlan result;
    const auto instance_count =
        snapshot.instances.size();
    if (instance_count >=
        static_cast<std::size_t>(
            invalid_volume_identity)) {
        result.diagnostic =
            "volume majorant instance range count exceeds "
            "the 32-bit device contract";
        return result;
    }
    result.world_range =
        static_cast<std::uint32_t>(
            instance_count);
    result.ranges.resize(instance_count + 1u);

    auto append_material =
        [&](scene::MaterialId material_id,
            std::uint32_t range_index,
            std::uint32_t object,
            std::uint32_t instance_id,
            const VolumeMajorantBounds &bounds,
            const Mat4f &object_to_world,
            float volume_scale) -> bool {
            const auto material =
                materials.find(material_id);
            if (material == materials.end() ||
                !material->second.has_volume) {
                return true;
            }
            if (result.roots.size() >=
                static_cast<std::size_t>(
                    invalid_volume_identity)) {
                result.diagnostic =
                    "volume majorant root count exceeds "
                    "the 32-bit device contract";
                return false;
            }
            result.roots.emplace_back(
                VolumeMajorantSceneRoot{
                    .material = material_id,
                    .range_index = range_index,
                    .object = object,
                    .shader =
                        material->second.shader &
                        shaders::identity::
                            shader_mask,
                    .surface_tag =
                        material->second.surface_tag,
                    .parameter_block =
                        material->second.parameter_block,
                    .instance_id = instance_id,
                    .bounds = bounds,
                    .object_to_world =
                        to_luisa(object_to_world),
                    .volume_scale = volume_scale,
                    .heterogeneous =
                        material->second
                            .heterogeneous});
            return true;
        };

    // Cache only this plan's local-space vertex reduction, including a
    // collapsed mesh's null result. The majorant's finite-value rules differ
    // from SVM object bounds, so use the original reduction in both modes.
    std::unordered_map<std::uint64_t, std::optional<VolumeMajorantBounds>> local_bounds;
    std::uint64_t saved_scans = 0, saved_vertices = 0;
    const auto bounds_for = [&](scene::GeometryId id,
                                const scene::TriangleMeshDesc &mesh) {
        if (!cache_bounds) return object_bounds(mesh);
        auto [it, inserted] = local_bounds.try_emplace(id.value);
        if (inserted) {
            it->second = object_bounds(mesh);
        } else {
            ++saved_scans;
            saved_vertices += mesh.positions.size();
        }
        return it->second;
    };
    std::map<std::pair<scene::GeometryId, scene::MaterialId>,
             std::shared_ptr<const std::vector<float>>> density_cache;
    auto instance_index = std::uint32_t{0u};
    for (const auto &[instance_id, instance] :
         snapshot.instances) {
        static_cast<void>(instance_id);
        auto &range = result.ranges[instance_index];
        range.offset =
            static_cast<std::uint32_t>(
                result.roots.size());
        const auto geometry =
            snapshot.geometries.find(
                instance.geometry);
        if (!instance.hidden_in_primary_tlas &&
            geometry !=
                snapshot.geometries.end()) {
            const auto bounds =
                bounds_for(instance.geometry, geometry->second);
            if (bounds) {
                const auto volume_scale =
                    cycles_volume_scale(
                        instance.transform);
                if (!finite(*bounds) ||
                    !finite(instance.transform) ||
                    !std::isfinite(volume_scale)) {
                    result.diagnostic =
                        "volume majorant object bounds, "
                        "transform, and scale must be finite";
                    return result;
                }
                const auto object =
                    scene::cycles_object_index_of(instance)
                        .value_or(instance_index);
                const bool geom_has_voxels =
                    !geometry->second.volume_grids.empty();
                for (const auto material :
                     effective_materials(
                         geometry->second,
                         instance)) {
                    const std::size_t prev_roots = result.roots.size();
                    if (!append_material(
                            material,
                            instance_index,
                            object,
                            instance_index,
                            *bounds,
                            instance.transform,
                            volume_scale)) {
                        return result;
                    }
                    if (result.roots.size() > prev_roots) {
                        auto &root = result.roots.back();
                        if (geom_has_voxels) { root.heterogeneous = true; }
                        const auto source = snapshot.materials.find(material);
                        if (source != snapshot.materials.end()) {
                            // Dense trilinear and procedural fields are exactly
                            // zero outside the grid's inclusive object-space
                            // bounds. The lookup rejects out-of-range UVW before
                            // filtering. Include every edge voxel, even when a
                            // user supplied a smaller or imprecise boundary.
                            bool finite_field = false;
                            const auto proof = density_bounds::extinction(source->second);
                            if (proof && proof->field) {
                                for (const auto &grid : geometry->second.volume_grids) {
                                    if (grid.name != "density") { continue; }
                                    const auto a = grid.bounds_min, b = grid.bounds_max;
                                    if (std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z) &&
                                        std::isfinite(b.x) && std::isfinite(b.y) && std::isfinite(b.z) &&
                                        b.x > a.x && b.y > a.y && b.z > a.z) {
                                        finite_field = true;
                                        auto &lo = root.bounds.minimum;
                                        auto &hi = root.bounds.maximum;
                                        lo.x = std::min(lo.x, a.x); hi.x = std::max(hi.x, b.x);
                                        lo.y = std::min(lo.y, a.y); hi.y = std::max(hi.y, b.y);
                                        lo.z = std::min(lo.z, a.z); hi.z = std::max(hi.z, b.z);
                                    }
                                }
                            }
                            auto [it, inserted] = density_cache.try_emplace(
                                std::make_pair(instance.geometry, material));
                            if (inserted) {
                                const auto lo = root.bounds.minimum, hi = root.bounds.maximum;
                                auto maxima = density_bounds::majorants(
                                    geometry->second, source->second,
                                    {lo.x, lo.y, lo.z}, {hi.x, hi.y, hi.z},
                                    root.heterogeneous ? volume_majorant_grid_resolution :
                                                         volume_majorant_homogeneous_resolution);
                                if (!maxima.empty()) {
                                    it->second = std::make_shared<const std::vector<float>>(
                                        std::move(maxima));
                                }
                            }
                            root.extinction_bounds = it->second;
                            root.finite_support = finite_field && bool(it->second);
                            if (!root.finite_support) { root.bounds = *bounds; }
                        }
                    }
                }
            }
        }
        range.count =
            static_cast<std::uint32_t>(
                result.roots.size()) -
            range.offset;
        ++instance_index;
    }

    auto &world =
        result.ranges[result.world_range];
    world.offset =
        static_cast<std::uint32_t>(
            result.roots.size());
    if (snapshot.world_shader) {
        constexpr VolumeMajorantBounds world_bounds{
            .minimum =
                {-10000.0f, -10000.0f, -10000.0f},
            .maximum =
                {10000.0f, 10000.0f, 10000.0f}};
        if (!append_material(
                *snapshot.world_shader,
                result.world_range,
                scene::cycles_background_object_index_of(snapshot)
                    .value_or(
                        invalid_volume_identity),
                invalid_volume_identity,
                world_bounds,
                Mat4f{},
                1.0f)) {
            return result;
        }
    }
    world.count =
        static_cast<std::uint32_t>(
            result.roots.size()) -
        world.offset;
    if (const auto *trace = std::getenv("PSYCLES_VRAM_TRACE");
        (fast && cache_bounds) || (trace && std::string_view{trace} == "1")) {
        const auto elapsed = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        LUISA_INFO("[SVM] fast={} volume_majorants_ms={:.2f} cached_bounds={} "
                   "saved_scans={} saved_vertices={} ranges={} roots={}",
                   cache_bounds, elapsed, local_bounds.size(), saved_scans,
                   saved_vertices, result.ranges.size(), result.roots.size());
    }
    return result;
}

VolumeMajorantSceneFlattened
VolumeMajorantSceneComponent::flatten(
    const VolumeMajorantScenePlan &plan,
    std::span<
        const VolumeMajorantHierarchy>
        hierarchies) const {
    VolumeMajorantSceneFlattened result;
    if (!plan.ok()) {
        result.diagnostic = plan.diagnostic;
        return result;
    }
    if (plan.roots.size() >
            static_cast<std::size_t>(
                invalid_volume_identity) ||
        plan.ranges.empty() ||
        plan.world_range !=
            plan.ranges.size() - 1u) {
        result.diagnostic =
            "volume majorant plan violates the root/range "
            "device contract";
        return result;
    }
    if (hierarchies.size() !=
        plan.roots.size()) {
        result.diagnostic =
            "volume majorant hierarchy count does not "
            "match the planned roots";
        return result;
    }
    result.ranges = plan.ranges;
    auto range_cursor = std::uint64_t{0u};
    for (auto range_index = std::size_t{0u};
         range_index < result.ranges.size();
         ++range_index) {
        const auto range =
            result.ranges[range_index];
        const auto end =
            static_cast<std::uint64_t>(
                range.offset) +
            range.count;
        if (range.offset != range_cursor ||
            end > plan.roots.size()) {
            result.diagnostic =
                "volume majorant root ranges do not form "
                "an ordered partition";
            return result;
        }
        for (auto root_index = range_cursor;
             root_index < end;
             ++root_index) {
            if (plan.roots[
                    static_cast<std::size_t>(
                        root_index)]
                    .range_index !=
                range_index) {
                result.diagnostic =
                    "volume majorant root identity does not "
                    "match its range partition";
                return result;
            }
        }
        range_cursor = end;
    }
    if (range_cursor != plan.roots.size()) {
        result.diagnostic =
            "volume majorant root ranges do not cover the "
            "planned root array";
        return result;
    }

    for (auto root_index = std::size_t{0u};
         root_index < hierarchies.size();
         ++root_index) {
        const auto &source =
            hierarchies[root_index];
        const auto node_offset =
            result.nodes.size();
        constexpr auto maximum_node_count =
            static_cast<std::size_t>(
                std::numeric_limits<
                    std::int32_t>::max());
        if (node_offset >
                maximum_node_count ||
            source.nodes.size() >
                maximum_node_count -
                    node_offset) {
            result.diagnostic =
                "flattened volume majorant nodes exceed "
                "the signed 32-bit Cycles index contract";
            return result;
        }
        const auto new_node_count =
            node_offset +
            source.nodes.size();
        if (const auto diagnostic =
                validate_local_hierarchy(
                    plan.roots[root_index],
                    source)) {
            result.diagnostic = *diagnostic;
            return result;
        }

        auto root = source.root;
        root.node +=
            static_cast<std::uint32_t>(
                node_offset);
        root.shader =
            plan.roots[root_index].shader;
        root.finite_support = plan.roots[root_index].finite_support ? 1u : 0u;
        result.roots.emplace_back(root);
        result.nodes.reserve(new_node_count);
        for (auto node : source.nodes) {
            const auto adjust =
                [&](std::int32_t index)
                -> std::optional<std::int32_t> {
                    if (index < 0) {
                        return -1;
                    }
                    if (static_cast<std::size_t>(
                            index) >=
                        source.nodes.size()) {
                        return std::nullopt;
                    }
                    return static_cast<std::int32_t>(
                        node_offset +
                        static_cast<std::size_t>(
                            index));
                };
            const auto parent =
                adjust(node.parent);
            const auto first_child =
                adjust(node.first_child);
            if (!parent || !first_child) {
                result.diagnostic =
                    root_label(
                        plan.roots[root_index]) +
                    " contains an out-of-range node link";
                return result;
            }
            node.parent = *parent;
            node.first_child = *first_child;
            result.nodes.emplace_back(node);
        }
    }
    return result;
}

VolumeMajorantSceneBuildResult
VolumeMajorantSceneComponent::build(
    const std::shared_ptr<SceneData> &scene,
    Stream &stream,
    const VolumeMajorantScenePlan &plan,
    const RenderKernelParameters &parameters) const {
    VolumeMajorantSceneBuildResult result;
    result.runtime = std::make_shared<VolumeMajorantRuntime>();
    auto &runtime = *result.runtime;
    if (!scene) {
        result.diagnostic =
            "volume majorant scene resource is null";
        return result;
    }
    if (!plan.ok()) {
        result.diagnostic = plan.diagnostic;
        return result;
    }
    runtime.world_range =
        plan.world_range;
    runtime.all_extinction_bounds = !plan.roots.empty() && std::all_of(
        plan.roots.begin(), plan.roots.end(), [](const auto &r) { return bool(r.extinction_bounds); });
    runtime.root_count = 0u;
    runtime.node_count = 0u;
    runtime.range_count = 0u;
    if (plan.roots.empty()) {
        return result;
    }

    const auto extrema_count =
        VolumeMajorantHierarchyBuilder::
            required_extrema_count();
    const platform::RecordingScope recording{
        scene->device_features, scene->tuning.native_sfu_fast_math,
        scene->tuning.recording};
    luisa::compute::Kernel3D evaluate = [scene](
            luisa::compute::BufferVar<luisa::float2> output,
            Var<RenderKernelParameters> parameters, UInt object, UInt shader,
            Float3 grid_minimum, Float3 grid_maximum, UInt grid_resolution) noexcept {
        set_block_size(8u, 4u, 4u);
        const auto coordinate = dispatch_id();
        $if((coordinate.x < grid_resolution) &
            (coordinate.y < grid_resolution) &
            (coordinate.z < grid_resolution)) {
            const VolumeStackEntry entry{
                .object = object, .shader = shader,
                .surface_tag = ~0u, .parameter_block = 0u, .instance_id = ~0u,
                .sample_method = volume_sample_distance, .valid = true};
            const VolumeMajorantGrid grid{
                .minimum = grid_minimum, .maximum = grid_maximum,
                .object_to_world = make_float4x4(1.0f), .resolution = grid_resolution};
            const auto extrema = evaluate_volume_majorant_cell_fast(
                scene, parameters, entry, grid, coordinate, true);
            const auto linear =
                (coordinate.z * grid_resolution + coordinate.y) *
                    grid_resolution +
                coordinate.x;
            output.write(linear, make_float2(extrema.minimum, extrema.maximum));
        };
    };
    luisa::compute::ShaderOption shader_options;
    shader_options.enable_cache = true;
    // Cycles compiles its density bake with fast math too. Sixteen samples
    // estimate the extrema; strict FP does not make them a conservative
    // bound. Keep the original estimator and runtime exceedance handling.
    shader_options.enable_fast_math = true;
#ifdef PSYCLES_COST_MODEL_ENABLE
    evaluate.function()->set_name("volume_majorant_eval");
#endif
    auto shader = scene->device.compile(
        evaluate,
        platform::with_cost_model_option(
            scene->device, shader_options, "volume_majorant_eval"));

    std::vector<VolumeMajorantHierarchy>
        hierarchies;
    hierarchies.reserve(plan.roots.size());
    std::vector<VolumeMajorantExtrema>
        extrema(extrema_count);
    const VolumeMajorantHierarchyBuilder builder;

    // Precompute per-root grid resolution and cell count. All roots only read
    // the immutable scene runtime and write disjoint slices of a per-batch
    // output buffer, so their dispatches and readbacks can be batched into
    // one CommandList submission.
    std::vector<std::uint32_t> root_resolutions(plan.roots.size());
    std::vector<std::size_t> root_extrema_counts(plan.roots.size());
    for (std::size_t root_index = 0u;
         root_index < plan.roots.size();
         ++root_index) {
        const auto &root = plan.roots[root_index];
        const auto resolution =
            root.heterogeneous
                ? volume_majorant_grid_resolution
                : volume_majorant_homogeneous_resolution;
        root_resolutions[root_index] = resolution;
        root_extrema_counts[root_index] =
            VolumeMajorantHierarchyBuilder::
                required_extrema_count(resolution);
    }

    // A heterogeneous root reads back 16 MiB of extrema. Bound the combined
    // per-submission output buffer (and its mirrored host readback) so scenes
    // with many volume roots stream through bounded batches instead of
    // allocating one huge transient pair.
    constexpr std::size_t kMaxVolumeMajorantBatchBytes = 128ull << 20u;
    for (std::size_t batch_begin = 0u;
         batch_begin < plan.roots.size();) {
        std::size_t batch_end = batch_begin;
        std::size_t batch_elements = 0u;
        while (batch_end < plan.roots.size()) {
            const auto root_elements = plan.roots[batch_end].extinction_bounds
                                           ? 0u : root_extrema_counts[batch_end];
            const auto current_bytes =
                batch_elements * sizeof(luisa::float2);
            const auto added_bytes =
                root_elements * sizeof(luisa::float2);
            if (batch_end > batch_begin &&
                (current_bytes >= kMaxVolumeMajorantBatchBytes ||
                 added_bytes >
                     kMaxVolumeMajorantBatchBytes - current_bytes)) {
                break;
            }
            batch_elements += root_elements;
            ++batch_end;
        }
        {
            auto extrema_buffer =
                scene->device.create_buffer<luisa::float2>(
                    std::max<std::size_t>(1u, batch_elements));
            luisa::vector<luisa::float2> readback(
                batch_elements);
            luisa::compute::CommandList command_list;
            std::size_t offset = 0u;
            for (std::size_t root_index = batch_begin;
                 root_index < batch_end;
                 ++root_index) {
                const auto &root = plan.roots[root_index];
                const auto resolution =
                    root_resolutions[root_index];
                const auto root_extrema_count =
                    root_extrema_counts[root_index];
                if (root.extinction_bounds) {
                    if (root.extinction_bounds->size() != root_extrema_count) {
                        result.diagnostic = "Inconsistent volume density resolution";
                        return result;
                    }
                    continue;
                }
                const auto slice =
                    extrema_buffer.view(offset, root_extrema_count);
                command_list
                    << shader(
                           slice,
                           parameters,
                           root.object,
                           root.shader,
                           root.bounds.minimum,
                           root.bounds.maximum,
                           resolution)
                           .dispatch(
                               static_cast<luisa::uint>(resolution),
                               static_cast<luisa::uint>(resolution),
                               static_cast<luisa::uint>(resolution))
                    << slice.copy_to(
                           luisa::span{
                               readback.data() + offset,
                               root_extrema_count});
                offset += root_extrema_count;
            }
            // Keep the combined GPU buffer and host readback alive until the
            // single batched submission has completed.
            if (batch_elements) { stream << command_list.commit() << synchronize(); }

            offset = 0u;
            for (std::size_t root_index = batch_begin;
                 root_index < batch_end;
                 ++root_index) {
                const auto &root = plan.roots[root_index];
                const auto resolution =
                    root_resolutions[root_index];
                const auto root_extrema_count =
                    root_extrema_counts[root_index];
                if (root.extinction_bounds) {
                    for (std::size_t i=0u; i<root_extrema_count; ++i) {
                        const float maximum = (*root.extinction_bounds)[i];
                        extrema[i] = {.minimum = root.heterogeneous ? 0.f : maximum, .maximum = maximum};
                    }
                } else {
                    for (auto index = std::size_t{0u};
                         index < root_extrema_count;
                         ++index) {
                        extrema[index] = {
                            .minimum =
                                readback[offset + index].x,
                            .maximum =
                                readback[offset + index].y};
                    }
                    offset += root_extrema_count;
                }
                auto built =
                    builder.build(
                        root.bounds,
                        std::span{
                            extrema.data(),
                            root_extrema_count},
                        root.volume_scale,
                        resolution);
                if (!built.ok()) {
                    result.diagnostic =
                        root_label(root) + ": " +
                        built.diagnostic;
                    return result;
                }
                if (const auto *trace = std::getenv("PSYCLES_VRAM_TRACE");
                    trace && std::string_view{trace} == "1") {
                    std::size_t positive = 0u;
                    float maximum = 0.0f;
                    for (std::size_t i = 0; i < root_extrema_count; ++i) {
                        positive += extrema[i].maximum > 0.0f;
                        maximum =
                            std::max(maximum, extrema[i].maximum);
                    }
                    LUISA_INFO("Certified extinction bounds={} ratio tracking={}",
                               bool(root.extinction_bounds), runtime.all_extinction_bounds);
                    LUISA_INFO("Certified finite volume support={}", root.finite_support);
                    LUISA_INFO("Volume density bake: resolution={} cells={} positive={} maximum={} nodes={}",
                               resolution, root_extrema_count, positive, maximum, built.hierarchy.nodes.size());
                }
                hierarchies.emplace_back(
                    std::move(built.hierarchy));
            }
        }
        batch_begin = batch_end;
    }

    auto flattened =
        flatten(plan, hierarchies);
    if (!flattened.ok()) {
        result.diagnostic =
            std::move(flattened.diagnostic);
        return result;
    }
    runtime.node_buffer =
        scene->device.create_buffer<
            VolumeMajorantNodeGpu>(
            flattened.nodes.size());
    runtime.root_buffer =
        scene->device.create_buffer<
            VolumeMajorantRootGpu>(
            flattened.roots.size());
    runtime.range_buffer =
        scene->device.create_buffer<
            VolumeMajorantRootRangeGpu>(
            flattened.ranges.size());
    stream
        << runtime.node_buffer
               .copy_from(
                   luisa::span{
                       flattened.nodes})
        << runtime.root_buffer
               .copy_from(
                   luisa::span{
                       flattened.roots})
        << runtime.range_buffer
               .copy_from(
                   luisa::span{
                       flattened.ranges})
        << synchronize();
    runtime.root_count =
        static_cast<std::uint32_t>(
            flattened.roots.size());
    runtime.node_count =
        static_cast<std::uint32_t>(
            flattened.nodes.size());
    runtime.range_count =
        static_cast<std::uint32_t>(
            flattened.ranges.size());
    result.root_count =
        runtime.root_count;
    result.node_count =
        runtime.node_count;
    result.range_count =
        runtime.range_count;
    return result;
}

VolumeMajorantScenePlan VolumeMajorantSceneComponent::plan(
    const std::shared_ptr<SceneData> &scene, const SceneSnapshot &snapshot) const {
    VolumeMajorantScenePlan result;
    if (!scene || !scene->shader_runtime) {
        result.diagnostic = "volume majorants require a native Cycles shader image";
        return result;
    }
    std::map<scene::MaterialId, VolumeMajorantSceneMaterial> materials;
    const auto &kernel_shaders = scene->shader_runtime->compilation.kernel_shaders;
    for (const auto &[id, binding] : scene->material_bindings) {
        const auto index = binding.cycles_shader_index;
        if (index >= kernel_shaders.size()) {
            result.diagnostic = "volume majorant material has no native shader identity";
            return result;
        }
        const auto flags = kernel_shaders[index].flags;
        materials.emplace(id, VolumeMajorantSceneMaterial{
            .surface_tag = binding.surface_tag,
            .parameter_block = binding.parameter_block,
            .shader = index,
            .has_volume = (flags & compiler::svm::SD_HAS_VOLUME) != 0,
            .heterogeneous = (flags & compiler::svm::SD_HETEROGENEOUS_VOLUME) != 0});
    }
    return plan(snapshot, materials);
}

}// namespace psycles::render::detail
