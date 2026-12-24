#include "cycles_svm_volume_scene_fixture.h"
#include <psycles/render/integrators/transport/dimensions.h>
#include "../src/render/shaders/context/shader_identity.h"
#include "../src/render/integrators/transport/volume/heterogeneous_volume.h"
#include "../src/render/integrators/transport/volume/majorant_provider.h"
#include "../src/render/world/generated_coordinates.h"
#include "../src/render/world/volume_majorant.h"
#include "psycles_kernel_bench_support.h"

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/compiler/graph/shader_program.h>
#include <psycles/render/samplers/address.h>
#include <psycles/render/samplers/sampler.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include <luisa/luisa-compute.h>

namespace psycles::render::detail {
[[nodiscard]] std::uint32_t volume_majorant_eval_block_size() noexcept;
[[nodiscard]] VolumeMajorantCellExtrema evaluate_volume_majorant_cell_fast(
    const std::shared_ptr<LuisaSceneData> &scene,
    const luisa::compute::Var<RenderKernelParameters> &parameters,
    const VolumeStackEntry &entry,
    const VolumeMajorantGrid &grid,
    luisa::compute::UInt3 coordinate,
    bool grid_in_object_space) noexcept;
} // namespace psycles::render::detail

namespace {

using namespace luisa::compute;
using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::scene;
using namespace psycles::render;
using namespace psycles::render::detail;

void expect(
    bool condition,
    const std::string &message) {
    if (!condition) {
        std::cerr
            << "Volume-majorant scene fixture failure: "
            << message << '\n';
        std::exit(EXIT_FAILURE);
    }
}

[[nodiscard]] bool close(
    float actual,
    float expected,
    float tolerance = 3.0e-6f) noexcept {
    return std::abs(actual - expected) <=
           tolerance *
               std::max(
                   1.0f,
                   std::max(
                       std::abs(actual),
                       std::abs(expected)));
}

[[nodiscard]] Mat4f transform(
    Vec3f translation,
    Vec3f scale = {1.0f, 1.0f, 1.0f})
    noexcept {
    Mat4f result;
    result.elements = {
        scale.x, 0.0f, 0.0f, 0.0f,
        0.0f, scale.y, 0.0f, 0.0f,
        0.0f, 0.0f, scale.z, 0.0f,
        translation.x,
        translation.y,
        translation.z,
        1.0f};
    return result;
}

[[nodiscard]] TriangleMeshDesc bounds_geometry(
    std::string name,
    Vec3f minimum,
    Vec3f maximum,
    std::vector<MaterialId> materials) {
    return {
        .name = std::move(name),
        .positions = {minimum, maximum},
        .material_slots = std::move(materials)};
}

void add_instance(
    SceneSnapshot &scene,
    std::uint64_t id,
    GeometryId geometry,
    Mat4f matrix,
    std::vector<MaterialId> overrides = {},
    std::optional<std::uint32_t> cycles_object =
        std::nullopt) {
    scene.instances.emplace(
        InstanceId{id},
        InstanceDesc{
            .name =
                "majorant-instance-" +
                std::to_string(id),
            .geometry = geometry,
            .transform = std::move(matrix),
            .material_overrides =
                std::move(overrides),
            .cycles_compat = ::psycles::scene::CyclesInstanceCompatMeta{.object_index =
                cycles_object}});
}

void test_scene_plan() {
    constexpr MaterialId heterogeneous_a{1u};
    constexpr MaterialId heterogeneous_b{2u};
    constexpr MaterialId homogeneous{3u};
    constexpr MaterialId surface_only{4u};
    constexpr MaterialId world{5u};
    constexpr GeometryId ordinary_geometry{10u};
    constexpr GeometryId partial_geometry{11u};
    constexpr GeometryId collapsed_geometry{12u};

    const std::map<MaterialId, VolumeMajorantSceneMaterial>
        materials{
            {heterogeneous_a,
             {.surface_tag = 101u,
              .parameter_block = 201u,
              .shader =
                  17u |
                  psycles::render::shaders::identity::
                      smooth_normal |
                  psycles::render::shaders::identity::
                      cast_shadow,
              .has_volume = true,
              .heterogeneous = true}},
            {heterogeneous_b,
             {.surface_tag = 102u,
              .parameter_block = 202u,
              .shader = 18u,
              .has_volume = true,
              .heterogeneous = true}},
            {homogeneous,
             {.surface_tag = 103u,
              .parameter_block = 203u,
              .shader = 19u,
              .has_volume = true,
              .heterogeneous = false}},
            {surface_only,
             {.surface_tag = 104u,
              .parameter_block = 204u,
              .shader = 20u,
              .has_volume = false,
              .heterogeneous = false}},
            {world,
             {.surface_tag = 105u,
              .parameter_block = 205u,
              .shader = 21u,
              .has_volume = true,
              .heterogeneous = true}}};

    SceneSnapshot scene;
    scene.geometries.emplace(
        ordinary_geometry,
        bounds_geometry(
            "ordinary bounds",
            {-2.0f, -1.0f, 0.0f},
            {4.0f, 5.0f, 6.0f},
            {heterogeneous_a,
             homogeneous,
             heterogeneous_b}));
    scene.geometries.emplace(
        partial_geometry,
        bounds_geometry(
            "partially degenerate bounds",
            {2.0f, -3.0f, -4.0f},
            {2.0f, 7.0f, 8.0f},
            {heterogeneous_a}));
    scene.geometries.emplace(
        collapsed_geometry,
        bounds_geometry(
            "fully collapsed bounds",
            {3.0f, 3.0f, 3.0f},
            {3.0f, 3.0f, 3.0f},
            {heterogeneous_a}));

    Mat4f sheared;
    sheared.elements = {
        2.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 3.0f, 0.0f, 0.0f,
        0.0f, 2.0f, 4.0f, 0.0f,
        7.0f, -8.0f, 9.0f, 1.0f};
    add_instance(
        scene,
        10u,
        ordinary_geometry,
        sheared,
        {},
        77u);
    add_instance(
        scene,
        20u,
        ordinary_geometry,
        transform({1.0f, 2.0f, 3.0f}),
        {surface_only, heterogeneous_b},
        88u);
    add_instance(
        scene,
        30u,
        partial_geometry,
        transform({4.0f, 5.0f, 6.0f}));
    add_instance(
        scene,
        40u,
        collapsed_geometry,
        transform({7.0f, 8.0f, 9.0f}));
    scene.world_shader = world;
    ::psycles::scene::ensure_cycles_compat(scene).background_object_index = 99u;

    const VolumeMajorantSceneComponent component;
    const auto plan =
        component.plan(scene, materials);
    expect(plan.ok(), plan.diagnostic);
    expect(
        plan.ranges.size() == 5u &&
            plan.world_range == 4u,
        "scene plan did not reserve one range per "
        "instance plus World");
    constexpr std::array expected_ranges{
        VolumeMajorantRootRangeGpu{0u, 3u},
        VolumeMajorantRootRangeGpu{3u, 1u},
        VolumeMajorantRootRangeGpu{4u, 1u},
        VolumeMajorantRootRangeGpu{5u, 0u},
        VolumeMajorantRootRangeGpu{5u, 1u}};
    for (auto index = std::size_t{0u};
         index < expected_ranges.size();
         ++index) {
        expect(
            plan.ranges[index].offset ==
                    expected_ranges[index].offset &&
                plan.ranges[index].count ==
                    expected_ranges[index].count,
            "scene plan changed the ordered root "
            "partition at range " +
                std::to_string(index));
    }
    expect(
        plan.roots.size() == 6u,
        "scene plan did not select every effective "
        "volume material");

    const auto &first = plan.roots[0u];
    expect(
        first.material == heterogeneous_a &&
            first.range_index == 0u &&
            first.object == 77u &&
            first.instance_id == 0u &&
            first.shader == 17u &&
            first.surface_tag == 101u &&
            first.parameter_block == 201u &&
            first.heterogeneous,
        "first object root lost Cycles object/shader "
        "identity");
    expect(
        first.bounds.minimum.x == -2.0f &&
            first.bounds.minimum.y == -1.0f &&
            first.bounds.minimum.z == 0.0f &&
            first.bounds.maximum.x == 4.0f &&
            first.bounds.maximum.y == 5.0f &&
            first.bounds.maximum.z == 6.0f,
        "object root did not retain mesh-space bounds");
    expect(
        close(
            first.volume_scale,
            std::sqrt(50.0f / 3.0f)),
        "object root did not use Cycles' diagonal "
        "transform-direction scale");
    expect(
        close(first.object_to_world[3u].x, 7.0f) &&
            close(
                first.object_to_world[3u].y,
                -8.0f) &&
            close(first.object_to_world[3u].z, 9.0f),
        "object root transform was not retained");

    expect(
        plan.roots[1u].material ==
                heterogeneous_b &&
            plan.roots[1u].heterogeneous &&
            plan.roots[2u].material ==
                homogeneous &&
            !plan.roots[2u].heterogeneous,
        "ordinary geometry lost its second "
        "heterogeneous shader or homogeneous root");
    expect(
        plan.roots[3u].material ==
                heterogeneous_b &&
            plan.roots[3u].range_index == 1u &&
            plan.roots[3u].object == 88u,
        "instance override did not replace the "
        "geometry material slots");
    expect(
        plan.roots[4u].range_index == 2u &&
            plan.roots[4u].bounds.minimum.x ==
                plan.roots[4u].bounds.maximum.x,
        "partially degenerate Cycles bounds were "
        "discarded");

    const auto &world_root = plan.roots[5u];
    expect(
        world_root.material == world &&
            world_root.range_index == 4u &&
            world_root.object == 99u &&
            world_root.instance_id ==
                invalid_volume_identity &&
            world_root.bounds.minimum.x ==
                -10000.0f &&
            world_root.bounds.maximum.z ==
                10000.0f,
        "World root did not match Cycles' finite "
        "majorant domain");

    SceneSnapshot invalid_transform;
    invalid_transform.geometries.emplace(
        ordinary_geometry,
        bounds_geometry(
            "invalid transform bounds",
            {-1.0f, -1.0f, -1.0f},
            {1.0f, 1.0f, 1.0f},
            {heterogeneous_a}));
    auto nonfinite = Mat4f{};
    nonfinite.elements[12u] =
        std::numeric_limits<float>::infinity();
    add_instance(
        invalid_transform,
        1u,
        ordinary_geometry,
        nonfinite);
    expect(
        !component
             .plan(invalid_transform, materials)
             .ok(),
        "non-finite scene transform entered the "
        "majorant prepass");
}

[[nodiscard]] VolumeMajorantHierarchy leaf_hierarchy(
    float minimum,
    float maximum) {
    VolumeMajorantHierarchy result;
    result.root = {
        .scale = {1.0f, 2.0f, 3.0f},
        .node = 0u,
        .translation = {4.0f, 5.0f, 6.0f},
        .shader = 999u};
    result.nodes.emplace_back(
        VolumeMajorantNodeGpu{
            .parent = -1,
            .first_child = -1,
            .sigma_minimum = minimum,
            .sigma_maximum = maximum});
    return result;
}

[[nodiscard]] VolumeMajorantHierarchy
one_level_hierarchy() {
    auto result = leaf_hierarchy(0.1f, 2.0f);
    result.nodes[0u].first_child = 1;
    result.nodes.resize(9u);
    for (auto child = std::size_t{1u};
         child < result.nodes.size();
         ++child) {
        result.nodes[child] = {
            .parent = 0,
            .first_child = -1,
            .sigma_minimum =
                0.1f *
                static_cast<float>(child),
            .sigma_maximum =
                0.1f *
                    static_cast<float>(child) +
                0.25f};
    }
    return result;
}

[[nodiscard]] VolumeMajorantScenePlan
flatten_plan() {
    VolumeMajorantScenePlan plan;
    plan.world_range = 1u;
    plan.ranges = {
        {0u, 1u},
        {1u, 1u}};
    plan.roots = {
        {.material = MaterialId{31u},
         .range_index = 0u,
         .shader = 41u},
        {.material = MaterialId{32u},
         .range_index = 1u,
         .shader = 42u}};
    return plan;
}

void test_flatten_contract() {
    const VolumeMajorantSceneComponent component;
    const auto plan = flatten_plan();
    const std::array hierarchies{
        leaf_hierarchy(0.25f, 0.5f),
        one_level_hierarchy()};
    const auto flattened =
        component.flatten(plan, hierarchies);
    expect(flattened.ok(), flattened.diagnostic);
    expect(
        flattened.nodes.size() == 10u &&
            flattened.roots.size() == 2u &&
            flattened.ranges.size() == 2u,
        "flattened scene resource counts changed");
    expect(
        flattened.roots[0u].node == 0u &&
            flattened.roots[0u].shader == 41u &&
            flattened.roots[1u].node == 1u &&
            flattened.roots[1u].shader == 42u,
        "flattening did not relocate roots or replace "
        "their shader identities");
    expect(
        flattened.nodes[1u].parent == -1 &&
            flattened.nodes[1u].first_child == 2,
        "flattening did not relocate the second "
        "hierarchy root");
    for (auto child = std::size_t{2u};
         child < flattened.nodes.size();
         ++child) {
        expect(
            flattened.nodes[child].parent == 1,
            "flattening did not relocate a child "
            "parent index");
    }

    auto partition_gap = plan;
    partition_gap.ranges[1u].offset = 2u;
    expect(
        !component
             .flatten(
                 partition_gap, hierarchies)
             .ok(),
        "a gapped root partition was accepted");

    auto wrong_identity = plan;
    wrong_identity.roots[1u].range_index = 0u;
    expect(
        !component
             .flatten(
                 wrong_identity, hierarchies)
             .ok(),
        "a root assigned to the wrong range was "
        "accepted");

    auto incomplete = one_level_hierarchy();
    incomplete.nodes.pop_back();
    std::array malformed{
        hierarchies[0u], incomplete};
    expect(
        !component.flatten(plan, malformed).ok(),
        "an incomplete eight-child block was accepted");

    auto wrong_parent = one_level_hierarchy();
    wrong_parent.nodes[8u].parent = 7;
    malformed = {hierarchies[0u], wrong_parent};
    expect(
        !component.flatten(plan, malformed).ok(),
        "a child with the wrong parent was accepted");

    auto unreachable = hierarchies[0u];
    unreachable.nodes.emplace_back(
        VolumeMajorantNodeGpu{
            .parent = -1,
            .first_child = -1,
            .sigma_minimum = 0.0f,
            .sigma_maximum = 0.0f});
    malformed = {unreachable, hierarchies[1u]};
    expect(
        !component.flatten(plan, malformed).ok(),
        "an unreachable local node was accepted");

    auto invalid_extrema = hierarchies[0u];
    invalid_extrema.nodes[0u].sigma_minimum =
        -1.0f;
    malformed = {
        invalid_extrema, hierarchies[1u]};
    expect(
        !component.flatten(plan, malformed).ok(),
        "negative local majorant extrema were "
        "accepted");
}

enum class VolumeGraphKind {
    spatial,
    homogeneous_light_path,
    spatial_light_path,
    surface_light_path,
};

[[nodiscard]] ShaderGraph
make_volume_graph(VolumeGraphKind kind) {
    ShaderGraph graph;
    const auto surface =
        graph.add_node(
            node_type::diffuse_bsdf,
            "Zero-contribution surface");
    expect(
        graph.set_input(
            surface,
            "Color",
            SocketValue::color(
                {0.0f, 0.0f, 0.0f})),
        "failed to construct companion surface root");
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = surface,
            .socket = "Closure"});
    if (kind ==
        VolumeGraphKind::surface_light_path) {
        const auto surface_path =
            graph.add_node(
                node_type::light_path,
                "Surface-only Light Path");
        expect(
            graph.connect(
                {.node = surface_path,
                 .socket = "RayDepth"},
                surface,
                "Roughness"),
            "failed to construct surface-only Light "
            "Path dependency");
    }

    if (kind ==
        VolumeGraphKind::homogeneous_light_path) {
        const auto absorption =
            graph.add_node(
                node_type::volume_absorption,
                "Light Path volume absorption");
        const auto path =
            graph.add_node(
                node_type::light_path,
                "Runtime majorant Light Path");
        expect(
            graph.set_input(
                absorption,
                "Color",
                SocketValue::color(
                    {0.0f, 0.0f, 0.0f})) &&
                graph.connect(
                    {.node = path,
                     .socket = "IsCameraRay"},
                    absorption,
                    "Density"),
            "failed to construct Light Path volume graph");
        graph.set_root(
            ShaderDomain::volume,
            OutputRef{
                .node = absorption,
                .socket = "Volume"});
        return graph;
    }

    if (kind ==
        VolumeGraphKind::spatial_light_path) {
        const auto absorption =
            graph.add_node(
                node_type::volume_absorption,
                "Spatial Light Path volume absorption");
        const auto coordinates =
            graph.add_node(
                node_type::texture_coordinate,
                "Spatial runtime coordinates");
        const auto point_to_vector =
            graph.add_node(
                node_type::point_to_vector,
                "Spatial runtime point to vector");
        const auto scalar =
            graph.add_node(
                node_type::vector_to_scalar,
                "Generated coordinate average");
        const auto path =
            graph.add_node(
                node_type::light_path,
                "Runtime majorant Light Path");
        const auto density =
            graph.add_node(
                node_type::multiply_float,
                "Spatial runtime density");
        expect(
            graph.set_input(
                absorption,
                "Color",
                SocketValue::color(
                    {0.0f, 0.0f, 0.0f})) &&
                graph.connect(
                    {.node = coordinates,
                     .socket = "Generated"},
                    point_to_vector,
                    "Point") &&
                graph.connect(
                    {.node = point_to_vector,
                     .socket = "Vector"},
                    scalar,
                    "Vector") &&
                graph.connect(
                    {.node = scalar,
                     .socket = "Value"},
                    density,
                    "A") &&
                graph.connect(
                    {.node = path,
                     .socket = "RayDepth"},
                    density,
                    "B") &&
                graph.connect(
                    {.node = density,
                     .socket = "Value"},
                    absorption,
                    "Density"),
            "failed to construct spatial Light Path "
            "volume graph");
        graph.set_root(
            ShaderDomain::volume,
            OutputRef{
                .node = absorption,
                .socket = "Volume"});
        return graph;
    }

    const auto coefficients =
        graph.add_node(
            node_type::volume_coefficients,
            "Raw volume coefficients");
    expect(
        graph.set_input(
            coefficients,
            "ScatterCoefficients",
            SocketValue::vector(
                {0.0f, 0.0f, 0.0f})) &&
            graph.set_input(
                coefficients,
                "AbsorptionCoefficients",
                SocketValue::vector(
                    {0.0f, 0.0f, 0.0f})),
        "failed to construct raw volume graph");
    if (kind == VolumeGraphKind::spatial) {
        const auto coordinates =
            graph.add_node(
                node_type::texture_coordinate,
                "Raw volume coordinates");
        const auto point_to_vector =
            graph.add_node(
                node_type::point_to_vector,
                "Raw volume point to vector");
        expect(
            graph.connect(
                {.node = coordinates,
                 .socket = "Generated"},
                point_to_vector,
                "Point") &&
                graph.connect(
                    {.node = point_to_vector,
                     .socket = "Vector"},
                    coefficients,
                    "EmissionCoefficients"),
            "failed to construct raw spatial volume graph");
    } else {
        expect(
            graph.set_input(
                coefficients,
                "EmissionCoefficients",
                SocketValue::vector(
                    {0.35f, 0.2f, 0.1f})),
            "failed to construct raw homogeneous "
            "volume graph");
    }
    graph.set_root(
        ShaderDomain::volume,
        OutputRef{
            .node = coefficients,
            .socket = "Volume"});
    return graph;
}

void run_scene_build(
    std::string_view backend,
    const char *program) {
    constexpr MaterialId spatial_material{61u};
    constexpr MaterialId homogeneous_material{62u};
    constexpr GeometryId geometry_id{71u};

    auto spatial_graph =
        make_volume_graph(
            VolumeGraphKind::spatial);
    auto homogeneous_graph =
        make_volume_graph(
            VolumeGraphKind::
                homogeneous_light_path);
    auto spatial_light_path_graph =
        make_volume_graph(
            VolumeGraphKind::spatial_light_path);
    ShaderCompiler compiler{
        make_core_node_registry()};
    const auto spatial_shader_program =
        compiler.compile(spatial_graph);
    expect(
        spatial_shader_program.ok(),
        "failed to compile raw spatial volume graph");
    const auto homogeneous_shader_program =
        compiler.compile(homogeneous_graph);
    expect(
        homogeneous_shader_program.ok(),
        "failed to compile raw homogeneous volume graph");
    const auto spatial_light_path_shader_program =
        compiler.compile(
            spatial_light_path_graph);
    expect(
        spatial_light_path_shader_program.ok(),
        "failed to compile raw spatial Light Path "
        "volume graph");

    SceneSnapshot snapshot;
    TriangleMeshDesc geometry{
        .name = "scene-majorant triangle",
        .positions = {
            {-1.0f, -1.0f, -1.0f},
            {1.0f, -1.0f, -1.0f},
            {0.0f, 1.0f, 1.0f}},
        .triangles = {{0u, 1u, 2u}},
        .material_slots = {
            spatial_material,
            homogeneous_material}};
    snapshot.geometries.emplace(
        geometry_id, geometry);
    add_instance(
        snapshot,
        81u,
        geometry_id,
        transform(
            {2.0f, -3.0f, 5.0f},
            {0.5f, 0.5f, 0.5f}),
        {},
        91u);

    Context context{program};
    auto device = context.create_device(backend);
    auto stream = device.create_stream();
    auto scene =
        std::make_shared<LuisaSceneData>();
    scene->device =
        Device{device.impl_shared()};

    namespace abi = psycles::compiler::cycles_svm;
    constexpr unsigned spatial_surface_tag = 0u, homogeneous_surface_tag = 1u;
    constexpr unsigned spatial_light_path_surface_tag = 2u;
    constexpr unsigned homogeneous_parameter_block = 0u, spatial_light_path_parameter_block = 0u;
    const std::array units{
        abi::ShaderTableCompileUnit{.shader_index = 37u, .shader = spatial_shader_program.program.get()},
        abi::ShaderTableCompileUnit{.shader_index = 38u, .shader = homogeneous_shader_program.program.get()},
        abi::ShaderTableCompileUnit{.shader_index = 39u, .shader = spatial_light_path_shader_program.program.get()}};
    std::vector<abi::KernelObject> objects(92u);
    objects[91].visibility = abi::PATH_RAY_VISIBILITY_ALL;
    objects[91].volume_density = 1.0f;
    objects[91].tfm = {{0.5f, 0, 0, 2}, {0, 0.5f, 0, -3}, {0, 0, 0.5f, 5}};
    objects[91].itfm = {{2, 0, 0, -4}, {0, 2, 0, 6}, {0, 0, 2, -10}};
    test_support::initialize_volume_fixture(scene, stream, abi::compile_shader_table(units),
                                            objects, std::vector<unsigned>(92u));
    test_support::volume_generated_fixture(scene, stream,
        {{{0.5f, 0, 0, 0.5f}, {0, 0.5f, 0, 0.5f}, {0, 0, 0.5f, 0.5f}}});

    const std::map<MaterialId, VolumeMajorantSceneMaterial>
        materials{
            {spatial_material,
             {.surface_tag = spatial_surface_tag,
              .parameter_block = 0u,
              .shader =
                  37u |
                  psycles::render::shaders::identity::
                      cast_shadow,
              .has_volume = true,
              .heterogeneous = true}},
            {homogeneous_material,
             {.surface_tag =
                  homogeneous_surface_tag,
              .parameter_block =
                  homogeneous_parameter_block,
              .shader =
                  38u |
                  psycles::render::shaders::identity::
                      smooth_normal,
              .has_volume = true,
              .heterogeneous = false}}};
    const VolumeMajorantSceneComponent component;
    const auto plan =
        component.plan(snapshot, materials);
    expect(plan.ok(), plan.diagnostic);
    expect(
        plan.roots.size() == 2u &&
            plan.roots[0u].heterogeneous &&
            !plan.roots[1u].heterogeneous,
        "backend scene fixture did not plan one root "
        "per Cycles volume class");

    const auto built =
        component.build(scene, stream, plan, RenderKernelParameters{});
    expect(
        built.ok(),
        "scene majorant build failed on " +
            std::string{backend} + ": " +
            built.diagnostic);
    expect(
        built.root_count == 2u &&
            built.range_count == 2u &&
            built.node_count == 10u,
        "scene majorant resource counts changed on " +
            std::string{backend});

    std::vector<VolumeMajorantRootGpu> roots(
        built.root_count);
    std::vector<VolumeMajorantNodeGpu> nodes(
        built.node_count);
    std::vector<VolumeMajorantRootRangeGpu> ranges(
        built.range_count);
    stream
        << built.runtime->root_buffer
               .copy_to(luisa::span{roots})
        << built.runtime->node_buffer
               .copy_to(luisa::span{nodes})
        << built.runtime->range_buffer
               .copy_to(luisa::span{ranges})
        << synchronize();

    expect(
        roots[0u].shader == 37u &&
            roots[0u].node == 0u &&
            close(roots[0u].scale.x, 0.5f) &&
            close(roots[0u].scale.y, 0.5f) &&
            close(roots[0u].scale.z, 0.5f) &&
            close(
                roots[0u].translation.x,
                1.5f) &&
            close(
                roots[0u].translation.y,
                1.5f) &&
            close(
                roots[0u].translation.z,
                1.5f),
        "uploaded root transform/identity changed on " +
            std::string{backend});
    expect(
        roots[1u].shader == 38u &&
            roots[1u].node == 9u &&
            close(roots[1u].scale.x, 0.5f) &&
            close(
                roots[1u].translation.x,
                1.5f),
        "uploaded homogeneous root transform/identity "
        "changed on " +
            std::string{backend});
    expect(
        ranges[0u].offset == 0u &&
            ranges[0u].count == 2u &&
            ranges[1u].offset == 2u &&
            ranges[1u].count == 0u &&
            built.runtime->world_range == 1u,
        "uploaded instance/World range partition "
        "changed on " +
            std::string{backend});
    expect(
        nodes[0u].parent == -1 &&
            nodes[0u].first_child == 1 &&
            nodes[0u].sigma_minimum >= 0.0f &&
            nodes[0u].sigma_minimum < 0.02f &&
            nodes[0u].sigma_maximum > 0.99f &&
            nodes[0u].sigma_maximum < 1.02f,
        "uploaded root extrema/topology changed on " +
            std::string{backend});
    for (auto child = std::size_t{1u};
         child < 9u;
         ++child) {
        expect(
            nodes[child].parent == 0 &&
                nodes[child].first_child == -1 &&
                nodes[child].sigma_minimum >= 0.0f &&
                nodes[child].sigma_maximum >=
                    nodes[child].sigma_minimum,
            "uploaded child topology/extrema changed "
            "on " +
                std::string{backend});
    }
    expect(
        nodes[9u].parent == -1 &&
            nodes[9u].first_child == -1 &&
            close(nodes[9u].sigma_minimum, 1.0f) &&
            close(nodes[9u].sigma_maximum, 1.0f),
        "Cycles 1^3 homogeneous root was not evaluated "
        "as a single raw-graph cell on " +
            std::string{backend});

    auto provider_output =
        device.create_buffer<luisa::float4>(7u);
    Kernel1D evaluate_provider =
        [scene,
         spatial_surface_tag,
         homogeneous_surface_tag,
         homogeneous_parameter_block,
         spatial_light_path_surface_tag,
         spatial_light_path_parameter_block](
            BufferVar<luisa::float4> output)
            noexcept {
            const auto world_origin =
                make_float3(
                    2.5f, -2.0f, 6.5f);
            const auto world_direction =
                make_float3(
                    1.0f, 0.0f, 0.0f);
            Var<RenderKernelParameters> parameters;
            parameters.camera_transform = parameters.camera_inverse_transform = make_float4x4(1.0f);
            const psycles::render::cycles_svm::PathState camera_state{
                psycles::render::cycles_svm::path_ray_visibility_camera, 0u};
            const psycles::render::cycles_svm::PathState indirect_state{
                psycles::render::cycles_svm::path_ray_visibility_diffuse, 0u, 1u, 0u, 1u};
            const PathCyclesSvmVolumeShader camera_shader{
                scene, parameters, world_origin, world_direction, 0.0f, 0.5f,
                91u, camera_state, 0u, false};
            const PathCyclesSvmVolumeShader indirect_shader{
                scene, parameters, world_origin, world_direction, 0.0f, 0.5f,
                91u, indirect_state, 0u, false};
            auto camera_provider = make_scene_volume_majorant_entry_provider(camera_shader);
            auto indirect_provider = make_scene_volume_majorant_entry_provider(indirect_shader);
            const VolumeStackEntry
                spatial_entry{
                    .object = 91u,
                    .shader = 37u,
                    .surface_tag =
                        spatial_surface_tag,
                    .parameter_block = 0u,
                    .instance_id = 0u,
                    .sample_method =
                        volume_sample_distance,
                    .valid = true};
            const VolumeStackEntry
                homogeneous_entry{
                    .object = 91u,
                    .shader = 38u,
                    .surface_tag =
                        homogeneous_surface_tag,
                    .parameter_block =
                        homogeneous_parameter_block,
                    .instance_id = 0u,
                    .sample_method =
                        volume_sample_distance,
                    .valid = true};
            const VolumeStackEntry
                spatial_light_path_entry{
                    .object = 91u,
                    .shader = 39u,
                    .surface_tag =
                        spatial_light_path_surface_tag,
                    .parameter_block =
                        spatial_light_path_parameter_block,
                    .instance_id = 0u,
                    .sample_method =
                        volume_sample_distance,
                    .valid = true};
            auto world_entry =
                homogeneous_entry;
            world_entry.object =
                invalid_volume_identity;
            world_entry.instance_id =
                invalid_volume_identity;
            const VolumeMajorantLeaf leaf{
                .minimum = 0.0f,
                .maximum = 2.0f,
                .sigma_minimum = 0.25f,
                .sigma_maximum = 0.75f,
                .node = 0u,
                .valid = true};
            const auto object_space =
                indirect_provider->entry_space(
                    spatial_entry,
                    world_origin,
                    world_direction);
            const auto world_space =
                indirect_provider->entry_space(
                    world_entry,
                    world_origin,
                    world_direction);
            const auto spatial_extrema =
                indirect_provider->extrema(
                    spatial_entry,
                    leaf,
                    object_space.object_density,
                    0.25f,
                    world_origin,
                    world_direction);
            const auto camera_extrema =
                camera_provider->extrema(
                    homogeneous_entry,
                    leaf,
                    object_space.object_density,
                    0.25f,
                    world_origin,
                    world_direction);
            const auto runtime_extrema =
                indirect_provider->extrema(
                    homogeneous_entry,
                    leaf,
                    object_space.object_density,
                    0.25f,
                    world_origin,
                    world_direction);
            const auto spatial_runtime_extrema =
                indirect_provider->extrema(
                    spatial_light_path_entry,
                    leaf,
                    object_space.object_density,
                    0.25f,
                    world_origin,
                    world_direction);
            const auto next_spatial_runtime_extrema =
                indirect_provider->extrema(
                    spatial_light_path_entry,
                    leaf,
                    object_space.object_density,
                    0.75f,
                    world_origin,
                    world_direction);
            output.write(
                0u,
                make_float4(
                    object_space.ray_origin,
                    object_space.object_density));
            output.write(
                1u,
                make_float4(
                    object_space.ray_direction,
                    spatial_extrema.minimum));
            output.write(
                2u,
                make_float4(
                    spatial_extrema.maximum,
                    camera_extrema.minimum,
                    camera_extrema.maximum,
                    runtime_extrema.minimum));
            output.write(
                3u,
                make_float4(
                    runtime_extrema.maximum,
                    world_space.ray_origin.x,
                    world_space.ray_origin.y,
                    world_space.ray_origin.z));
            output.write(
                4u,
                make_float4(
                    world_space.ray_direction,
                    world_space.object_density));
            output.write(
                5u,
                make_float4(
                    spatial_runtime_extrema.minimum,
                    spatial_runtime_extrema.maximum,
                    0.0f,
                    0.0f));
            output.write(
                6u,
                make_float4(
                    next_spatial_runtime_extrema
                        .minimum,
                    next_spatial_runtime_extrema
                        .maximum,
                    0.0f,
                    0.0f));
        };
    ShaderOption provider_options;
    provider_options.enable_cache = true;
    provider_options.enable_fast_math = true;
    auto provider_shader =
        device.compile(
            evaluate_provider,
            provider_options);
    std::array<luisa::float4, 7u>
        provider_values{};
    stream
        << provider_shader(provider_output)
               .dispatch(1u)
        << provider_output.copy_to(
               luisa::span{provider_values})
        << synchronize();
    expect(
        close(provider_values[0u].x, 1.0f) &&
            close(provider_values[0u].y, 2.0f) &&
            close(provider_values[0u].z, 3.0f) &&
            close(provider_values[0u].w, 1.0f) &&
            close(provider_values[1u].x, 2.0f) &&
            close(provider_values[1u].y, 0.0f) &&
            close(provider_values[1u].z, 0.0f),
        "scene majorant provider did not apply the "
        "inverse TLAS transform on " +
            std::string{backend});
    expect(
        close(provider_values[1u].w, 0.25f) &&
            close(provider_values[2u].x, 0.75f) &&
            close(provider_values[2u].y, 0.25f) &&
            close(provider_values[2u].z, 0.75f) &&
            close(provider_values[2u].w, 0.0f) &&
            close(provider_values[3u].x, 0.0f),
        "scene majorant provider did not preserve baked "
        "extrema or re-evaluate Light Path on " +
            std::string{backend});
    expect(
        close(provider_values[3u].y, 2.5f) &&
            close(provider_values[3u].z, -2.0f) &&
            close(provider_values[3u].w, 6.5f) &&
            close(provider_values[4u].x, 1.0f) &&
            close(provider_values[4u].y, 0.0f) &&
            close(provider_values[4u].z, 0.0f) &&
            close(provider_values[4u].w, 1.0f),
        "scene majorant provider transformed the World "
        "entry on " +
            std::string{backend});
    expect(
        close(
            provider_values[5u].x,
            1.54166667f) &&
            close(
                provider_values[5u].y,
                3.0625f),
        "scene majorant provider did not preserve "
        "Cycles heterogeneous four-sample offset and "
        "1.5x safety bound on " +
            std::string{backend});
    expect(
        close(
            provider_values[6u].x,
            1.625f) &&
            close(
                provider_values[6u].y,
                3.1875f),
        "scene majorant provider did not re-evaluate "
        "the next Cycles tracking shade offset on " +
            std::string{backend});

    const auto sampler =
        render::SamplerRegistry::instance().create(
            device, stream,
            {.plugin_name = "tabulated_sobol"});
    auto transport_output =
        device.create_buffer<luisa::float4>(
            6u);
    auto path_segment =
        make_path_heterogeneous_volume_component(
            scene, built.runtime);
    Kernel1D evaluate_transport =
        [scene,
         path_segment =
             path_segment.get(),
         sampler = sampler.get(),
         spatial_surface_tag](
            BufferFloat4 output) noexcept {
            const auto ray_origin =
                make_float3(
                    2.0f, -3.0f, 5.0f);
            const auto ray_direction =
                make_float3(
                    1.0f, 0.0f, 0.0f);
            Var<RenderKernelParameters> parameters;
            parameters.camera_transform = parameters.camera_inverse_transform = make_float4x4(1.0f);
            const psycles::render::cycles_svm::PathState state{
                psycles::render::cycles_svm::path_ray_visibility_camera, 0u};
            const PathCyclesSvmVolumeShader shader{
                scene, parameters, ray_origin, ray_direction, 0.0f, 0.5f,
                91u, state, 0u, false};
            const VolumeStackEntry entry{
                .object = 91u,
                .shader =
                    37u |
                    psycles::render::shaders::identity::
                        cast_shadow,
                .surface_tag =
                    spatial_surface_tag,
                .parameter_block = 0u,
                .instance_id = 0u,
                .sample_method =
                    volume_sample_distance,
                .valid = true};
            VolumeStack stack{2u};
            stack.initialize_background(
                entry, true);
            constexpr auto sample_index =
                std::uint32_t{63u};
            constexpr auto path_rng_offset =
                std::uint32_t{16u};
            const auto rng_hash =
                sampler->pixel_hash(
                    17u, 29u, 0u);
            const auto phase_random =
                sampler->sample_2d(
                    sample_index,
                    rng_hash,
                    psycles::render::samplers::
                        path_state_dimension(
                            path_rng_offset,
                            psycles::render::integrators::transport::volume_phase_dimension));
            const auto heterogeneous =
                path_segment
                    ->stack_is_heterogeneous(
                        stack);
            const auto result =
                path_segment->emit(
                    {.stack = stack,
                     .shader = shader,
                     .sampler = sampler,
                     .sample_index =
                         sample_index,
                     .rng_hash = rng_hash,
                     .path_rng_offset =
                         path_rng_offset,
                     .ray_origin =
                         ray_origin,
                     .ray_direction =
                         ray_direction,
                     .ray_minimum = 0.0f,
                     .ray_maximum = 0.5f,
                     .throughput =
                         make_float3(1.0f),
                     .reservoir_random =
                         0.01f,
                     .phase_random =
                         phase_random,
                     .guiding =
                         {.scattered_radiance =
                              make_float3(0.0f),
                          .transmitted_radiance =
                              make_float3(0.0f),
                          .majorant_optical_depth =
                              std::numeric_limits<
                                  float>::max(),
                          .enabled = false},
                     .direct =
                         {.requested_method =
                              volume_sample_none,
                          .light_position =
                              make_float3(0.0f),
                          .interval =
                              {.minimum = 0.0f,
                               .maximum = 0.0f},
                          .enabled = false},
                     .direct_light = nullptr,
                     .terminate = false});
            output.write(
                0u,
                make_float4(
                    result.transport
                        .throughput,
                    result.transport
                        .distance));
            output.write(
                1u,
                make_float4(
                    result.transport
                        .emission,
                    result.transport
                        .null_transmittance));
            output.write(
                2u,
                make_float4(
                    result.transport
                        .reservoir_random,
                    result.transport
                        .optical_depth,
                    cast<float>(
                        result.transport
                            .steps),
                    as<float>(
                        result.transport
                            .next_tracking_rng_offset)));
            output.write(
                3u,
                make_float4(
                    select(
                        0.0f,
                        1.0f,
                        heterogeneous),
                    select(
                        0.0f,
                        1.0f,
                        result.transport
                            .selected_scatter),
                    select(
                        0.0f,
                        1.0f,
                        result.transport
                            .traversal_exhausted),
                    select(
                        0.0f,
                        1.0f,
                        result.transport
                            .active)));
            output.write(
                4u,
                make_float4(
                    result.phase.direction,
                    result.phase.pdf));
            output.write(
                5u,
                make_float4(
                    phase_random,
                    select(
                        0.0f,
                        1.0f,
                        result.scattered),
                    select(
                        0.0f,
                        1.0f,
                        result.transport
                            .majorant_exceeded)));
        };
    ShaderOption transport_options;
    transport_options.enable_cache = true;
    transport_options.enable_fast_math = true;
    auto transport_shader =
        device.compile(
            evaluate_transport,
            transport_options);
    std::array<luisa::float4, 6u>
        transport_values{};
    stream
        << transport_shader(
               transport_output)
               .dispatch(1u)
        << transport_output.copy_to(
               luisa::span{
                   transport_values})
        << synchronize();
    for (const auto &value : transport_values) {
        expect(
            std::isfinite(value.x) &&
                std::isfinite(value.y) &&
                std::isfinite(value.z) &&
                std::isfinite(value.w),
            "production heterogeneous segment "
            "produced a non-finite value on " +
                std::string{backend});
    }
    // Pinned to current Cycles' absolute-ray octree interval, copied and
    // scrambled tracking RNG, weighted null recursion, and pure-emission
    // estimator. The original spatial GraphSurface is evaluated at the
    // candidate; the hierarchy contributes only its sampled majorant.
    expect(
        close(transport_values[0u].x, 1.0f) &&
            close(
                transport_values[0u].y,
                1.0f) &&
            close(
                transport_values[0u].z,
                1.0f) &&
            close(
                transport_values[0u].w,
                0.5f) &&
            close(
                transport_values[1u].x,
                0.5614846945f) &&
            close(
                transport_values[1u].y,
                0.4992200434f) &&
            close(
                transport_values[1u].z,
                0.4992200434f) &&
            close(
                transport_values[1u].w,
                1.0f) &&
            close(
                transport_values[2u].x,
                0.01f) &&
            close(
                transport_values[2u].y,
                0.5007811785f) &&
            close(
                transport_values[2u].z,
                2.0f) &&
            std::bit_cast<std::uint32_t>(
                transport_values[2u].w) ==
                362294328u &&
            close(
                transport_values[3u].x,
                1.0f) &&
            close(
                transport_values[3u].y,
                0.0f) &&
            close(
                transport_values[3u].z,
                1.0f) &&
            close(
                transport_values[3u].w,
                1.0f) &&
            close(
                transport_values[4u].x,
                1.0f) &&
            close(
                transport_values[4u].y,
                0.0f) &&
            close(
                transport_values[4u].z,
                0.0f) &&
            close(
                transport_values[4u].w,
                0.0f) &&
            close(
                transport_values[5u].x,
                0.099866651f) &&
            close(
                transport_values[5u].y,
                0.01901064254f) &&
            close(
                transport_values[5u].z,
                0.0f) &&
            close(
                transport_values[5u].w,
                0.0f),
        "production heterogeneous raw-graph segment "
        "changed on " +
            std::string{backend});
}

// Matches the production density-bake kernel in
// src/render/world/volume_majorant.cpp so pure GPU dispatch
// timing excludes the host octree reduction and readback inside build().
[[nodiscard]] auto make_bench_majorant_eval(
    const std::shared_ptr<LuisaSceneData> &scene) {
    return Kernel3D{[scene](
               BufferVar<luisa::float2> output,
               Var<RenderKernelParameters> parameters,
               UInt object,
               UInt shader,
               Float3 grid_minimum,
               Float3 grid_maximum,
               UInt grid_resolution) noexcept {
        set_block_size(8u, 4u, 4u);
        const auto coordinate = dispatch_id();
        $if((coordinate.x < grid_resolution) &
            (coordinate.y < grid_resolution) &
            (coordinate.z < grid_resolution)) {
            const VolumeStackEntry entry{
                .object = object,
                .shader = shader,
                .surface_tag = ~0u,
                .parameter_block = 0u,
                .instance_id = ~0u,
                .sample_method = volume_sample_distance,
                .valid = true};
            const VolumeMajorantGrid grid{
                .minimum = grid_minimum,
                .maximum = grid_maximum,
                .object_to_world = make_float4x4(1.0f),
                .resolution = grid_resolution};
            const auto extrema = evaluate_volume_majorant_cell_fast(
                scene, parameters, entry, grid, coordinate, true);
            const auto linear =
                (coordinate.z * grid_resolution + coordinate.y) *
                    grid_resolution +
                coordinate.x;
            output.write(
                linear,
                make_float2(extrema.minimum, extrema.maximum));
        };
    }};
}

[[nodiscard]] bool run_volume_majorant_benchmark(
    Device &device,
    Stream &stream,
    std::string_view backend,
    std::string_view device_name,
    const psycles_bench::BenchOptions &bench_opt) {
    namespace abi = psycles::compiler::cycles_svm;
    constexpr MaterialId spatial_material{61u};
    constexpr GeometryId geometry_id{71u};
    constexpr unsigned spatial_surface_tag = 0u;

    const auto spatial_graph =
        make_volume_graph(VolumeGraphKind::spatial);
    ShaderCompiler compiler{make_core_node_registry()};
    const auto spatial_program = compiler.compile(spatial_graph);
    if (!spatial_program.ok()) {
        std::cerr << "Failed to compile benchmark spatial volume graph on "
                  << backend << '\n';
        return false;
    }

    SceneSnapshot snapshot;
    snapshot.geometries.emplace(
        geometry_id,
        TriangleMeshDesc{
            .name = "scene-majorant benchmark volume",
            .positions = {{-1.0f, -1.0f, -1.0f},
                          {1.0f, -1.0f, -1.0f},
                          {0.0f, 1.0f, 1.0f}},
            .triangles = {{0u, 1u, 2u}},
            .material_slots = {spatial_material}});
    add_instance(
        snapshot,
        81u,
        geometry_id,
        transform({2.0f, -3.0f, 5.0f}, {0.5f, 0.5f, 0.5f}),
        {},
        91u);

    auto scene = std::make_shared<LuisaSceneData>();
    scene->device = Device{device.impl_shared()};
    const std::array units{
        abi::ShaderTableCompileUnit{
            .shader_index = 37u,
            .shader = spatial_program.program.get()}};
    std::vector<abi::KernelObject> objects(92u);
    objects[91].visibility = abi::PATH_RAY_VISIBILITY_ALL;
    objects[91].volume_density = 1.0f;
    objects[91].tfm = {{0.5f, 0, 0, 2}, {0, 0.5f, 0, -3}, {0, 0, 0.5f, 5}};
    objects[91].itfm = {{2, 0, 0, -4}, {0, 2, 0, 6}, {0, 0, 2, -10}};
    test_support::initialize_volume_fixture(
        scene, stream, abi::compile_shader_table(units),
        objects, std::vector<unsigned>(92u));
    test_support::volume_generated_fixture(
        scene, stream,
        {{{0.5f, 0, 0, 0.5f},
          {0, 0.5f, 0, 0.5f},
          {0, 0, 0.5f, 0.5f}}});

    const std::map<MaterialId, VolumeMajorantSceneMaterial> materials{
        {spatial_material,
         {.surface_tag = spatial_surface_tag,
          .parameter_block = 0u,
          .shader = 37u | psycles::render::shaders::identity::cast_shadow,
          .has_volume = true,
          .heterogeneous = true}}};
    const VolumeMajorantSceneComponent component;
    const auto plan = component.plan(snapshot, materials);
    if (!plan.ok() || plan.roots.size() != 1u) {
        std::cerr << "Benchmark majorant plan failed on " << backend
                  << ": " << plan.diagnostic << '\n';
        return false;
    }

    // Production build emits volume_majorant_eval cost model and validates
    // conservative hierarchy bounds end-to-end.
    RenderKernelParameters parameters{};
    parameters.camera_transform =
        parameters.camera_inverse_transform = make_float4x4(1.0f);
    const auto built =
        component.build(scene, stream, plan, parameters);
    if (!built.ok() || built.node_count == 0u) {
        std::cerr << "Benchmark majorant build failed on " << backend
                  << ": " << built.diagnostic << '\n';
        return false;
    }
    std::vector<VolumeMajorantNodeGpu> nodes(built.node_count);
    stream << built.runtime->node_buffer.copy_to(luisa::span{nodes})
           << synchronize();
    bool hierarchy_valid = nodes[0].sigma_maximum > 0.99f;
    for (const auto &node : nodes) {
        hierarchy_valid =
            hierarchy_valid && std::isfinite(node.sigma_minimum) &&
            std::isfinite(node.sigma_maximum) &&
            node.sigma_minimum >= 0.0f &&
            node.sigma_minimum <= node.sigma_maximum;
    }
    if (!hierarchy_valid) {
        std::cerr << "Production majorant hierarchy extrema invalid on "
                  << backend << '\n';
        return false;
    }

    const auto resolution =
        std::clamp(bench_opt.scale == 0u ? 64u : bench_opt.scale, 1u, 128u);
    const auto cells =
        static_cast<std::uint64_t>(resolution) * resolution * resolution;
    if (cells > std::numeric_limits<std::uint32_t>::max()) {
        std::cerr << "Benchmark majorant resolution too large: "
                  << resolution << '\n';
        return false;
    }
    const auto cell_count = static_cast<std::uint32_t>(cells);
    auto extrema_buffer = device.create_buffer<luisa::float2>(cell_count);
    auto bench_kernel = make_bench_majorant_eval(scene);
#if defined(PSYCLES_COST_MODEL_ENABLE)
    bench_kernel.function()->set_name("volume_majorant_eval");
#endif
    auto shader = psycles_bench::compile_bench_kernel(
        device, "volume_majorant_eval", std::move(bench_kernel));
    const auto &root = plan.roots[0u];
    auto dispatch_once = [&]() noexcept {
        stream << shader(extrema_buffer,
                         parameters,
                         root.object,
                         root.shader,
                         root.bounds.minimum,
                         root.bounds.maximum,
                         resolution)
                      .dispatch(resolution, resolution, resolution);
    };

    psycles_bench::BenchCaseResult result;
    result.kernel = "volume_majorant_eval";
    result.shape = std::to_string(resolution) + "x" +
                   std::to_string(resolution) + "x" +
                   std::to_string(resolution);
    result.block_size = volume_majorant_eval_block_size();
    result.dispatch_size = luisa::make_uint3(cell_count, 1u, 1u);
    result.timing =
        psycles_bench::measure_gpu_kernel(stream, bench_opt, dispatch_once);
    psycles_bench::run_profile_scope(
        device, stream, bench_opt, "volume_majorant_eval", dispatch_once);

    auto ok = true;
    if (!bench_opt.skip_verify) {
        luisa::vector<luisa::float2> readback(cell_count);
        stream << extrema_buffer.copy_to(luisa::span{readback})
               << synchronize();
        bool positive = false;
        for (const auto &e : readback) {
            if (!std::isfinite(e.x) || !std::isfinite(e.y) ||
                e.x < 0.0f || e.x > e.y) {
                ok = false;
                break;
            }
            positive = positive || e.y > 0.0f;
        }
        ok = ok && positive;
    }
    result.verified = !bench_opt.skip_verify && ok;
    result.correctness = ok ? "PASS" : "FAIL";
    const double ms = std::max(result.timing.median_ms, 1.0e-9);
    result.throughput = static_cast<double>(cell_count) / (ms * 1.0e-3) / 1.0e6;
    result.unit = "Mcells/s";
    result.cost_model_path =
        psycles_bench::bench_cost_model_path(device, "volume_majorant_eval");
    if (!ok) {
        std::cerr << "volume_majorant_eval verification failed on "
                  << backend << '\n';
    }

    const std::vector<psycles_bench::BenchCaseResult> results{result};
    psycles_bench::print_bench_summary(results);
    bool json_ok = true;
    if (!bench_opt.json_path.empty()) {
        json_ok = psycles_bench::write_bench_json(
            bench_opt.json_path, backend, device_name,
            "psycles_luisa_volume_majorant_scene_tests", results);
        if (!json_ok) {
            std::cerr << "Failed to write benchmark JSON to "
                      << bench_opt.json_path << '\n';
        }
    }
    return ok && json_ok;
}

}// namespace

int main(int argc, char **argv) {
    const auto bench_opt = psycles_bench::parse_bench_options(argc, argv);
    if (bench_opt.list_only) {
        std::cout << "volume_majorant_eval\n";
        return EXIT_SUCCESS;
    }
    const auto backend =
        std::string_view{
            argc > 1
                ? argv[1]
                : "fallback"};
    if (bench_opt.enabled) {
        Context context{argv[0]};
        const auto names = context.backend_device_names(backend);
        auto device = context.create_device(backend);
        auto stream = device.create_stream();
        const auto device_name =
            names.empty() ? std::string_view{"unknown"}
                          : std::string_view{names.front().c_str(), names.front().size()};
        return run_volume_majorant_benchmark(
                   device, stream, backend, device_name, bench_opt)
                   ? EXIT_SUCCESS
                   : EXIT_FAILURE;
    }
    test_scene_plan();
    test_flatten_contract();
    run_scene_build(backend, argv[0]);
    std::cout
        << "All current-Cycles volume-majorant "
           "scene resource fixtures passed on "
        << backend << ".\n";
    return EXIT_SUCCESS;
}
