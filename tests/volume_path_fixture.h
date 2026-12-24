#pragma once

#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>
#include <psycles/render/volumes/volume_guiding.h>

namespace volume_path_fixture {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::contract;

[[nodiscard]] inline Mat4f translated(
    float x,
    float y,
    float z) noexcept {
    auto result = Mat4f{};
    result.elements[12u] = x;
    result.elements[13u] = y;
    result.elements[14u] = z;
    return result;
}

[[nodiscard]] inline ShaderGraph volume_boundary_shader() {
    ShaderGraph graph;
    const auto transparent =
        graph.add_node(
            node_type::transparent_bsdf,
            "Transparent boundary");
    const auto absorption =
        graph.add_node(
            node_type::volume_absorption,
            "Homogeneous absorption");
    static_cast<void>(graph.set_input(
        transparent,
        "Color",
        SocketValue::color(
            {1.0f, 1.0f, 1.0f})));
    static_cast<void>(graph.set_input(
        absorption,
        "Color",
        SocketValue::color(
            {0.2f, 0.5f, 0.8f})));
    static_cast<void>(graph.set_input(
        absorption,
        "Density",
        SocketValue::floating(0.5f)));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = transparent,
            .socket = "Closure"});
    graph.set_root(
        ShaderDomain::volume,
        OutputRef{
            .node = absorption,
            .socket = "Volume"});
    return graph;
}

[[nodiscard]] inline ShaderGraph heterogeneous_volume_shader() {
    auto graph = ShaderGraph{};
    const auto transparent =
        graph.add_node(
            node_type::transparent_bsdf,
            "Transparent boundary");
    const auto coordinates =
        graph.add_node(
            node_type::texture_coordinate,
            "Texture Coordinate");
    const auto point_to_vector =
        graph.add_node(
            node_type::point_to_vector,
            "Generated point to vector");
    const auto scalar =
        graph.add_node(
            node_type::vector_to_scalar,
            "Generated to density");
    const auto scatter =
        graph.add_node(
            node_type::volume_scatter,
            "Generated-coordinate isotropic scatter");
    static_cast<void>(graph.connect(
        {.node = coordinates,
         .socket = "Generated"},
        point_to_vector,
        "Point"));
    static_cast<void>(graph.connect(
        {.node = point_to_vector,
         .socket = "Vector"},
        scalar,
        "Vector"));
    static_cast<void>(graph.connect(
        {.node = scalar,
         .socket = "Value"},
        scatter,
        "Density"));
    static_cast<void>(graph.set_input(
        scatter,
        "Color",
        SocketValue::color(
            {1.0f, 1.0f, 1.0f})));
    static_cast<void>(graph.set_input(
        scatter,
        "Anisotropy",
        SocketValue::floating(0.0f)));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = transparent,
            .socket = "Closure"});
    graph.set_root(
        ShaderDomain::volume,
        OutputRef{
            .node = scatter,
            .socket = "Volume"});
    return graph;
}

[[nodiscard]] inline ShaderGraph
shadow_ray_length_volume_shader() {
    ShaderGraph graph;
    const auto transparent =
        graph.add_node(
            node_type::transparent_bsdf,
            "Transparent boundary");
    const auto scatter =
        graph.add_node(
            node_type::volume_scatter,
            "Ray Length isotropic scatter");
    const auto path =
        graph.add_node(
            node_type::light_path,
            "Raw Light Path");
    const auto density =
        graph.add_node(
            node_type::add_float,
            "0.5 + Ray Length");
    static_cast<void>(graph.set_input(
        transparent,
        "Color",
        SocketValue::color(
            {1.0f, 1.0f, 1.0f})));
    static_cast<void>(graph.set_input(
        scatter,
        "Color",
        SocketValue::color(
            {1.0f, 1.0f, 1.0f})));
    static_cast<void>(graph.set_input(
        scatter,
        "Anisotropy",
        SocketValue::floating(0.0f)));
    static_cast<void>(graph.set_input(
        density,
        "B",
        SocketValue::floating(0.5f)));
    static_cast<void>(graph.connect(
        {.node = path,
         .socket = "RayLength"},
        density,
        "A"));
    static_cast<void>(graph.connect(
        {.node = density,
         .socket = "Value"},
        scatter,
        "Density"));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = transparent,
            .socket = "Closure"});
    graph.set_root(
        ShaderDomain::volume,
        OutputRef{
            .node = scatter,
            .socket = "Volume"});
    return graph;
}

[[nodiscard]] inline ShaderGraph
transparent_surface_shader(float transmission = 1.0f) {
    ShaderGraph graph;
    const auto transparent =
        graph.add_node(
            node_type::transparent_bsdf,
            transmission == 1.0f ? "White transparent shadow splitter" : "Attenuating shadow splitter");
    static_cast<void>(graph.set_input(
        transparent,
        "Color",
        SocketValue::color(
            {transmission, transmission, transmission})));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = transparent,
            .socket = "Closure"});
    return graph;
}

[[nodiscard]] inline ShaderGraph volume_scatter_shader() {
    ShaderGraph graph;
    const auto transparent =
        graph.add_node(
            node_type::transparent_bsdf,
            "Transparent boundary");
    const auto scatter =
        graph.add_node(
            node_type::volume_scatter,
            "Homogeneous isotropic scatter");
    static_cast<void>(graph.set_input(
        transparent,
        "Color",
        SocketValue::color(
            {1.0f, 1.0f, 1.0f})));
    static_cast<void>(graph.set_input(
        scatter,
        "Color",
        SocketValue::color(
            {1.0f, 1.0f, 1.0f})));
    static_cast<void>(graph.set_input(
        scatter,
        "Density",
        SocketValue::floating(0.5f)));
    static_cast<void>(graph.set_input(
        scatter,
        "Anisotropy",
        SocketValue::floating(0.0f)));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = transparent,
            .socket = "Closure"});
    graph.set_root(
        ShaderDomain::volume,
        OutputRef{
            .node = scatter,
            .socket = "Volume"});
    return graph;
}

[[nodiscard]] inline ShaderGraph world_shader() {
    ShaderGraph graph;
    const auto emission =
        graph.add_node(
            node_type::emission,
            "White world");
    static_cast<void>(graph.set_input(
        emission,
        "Color",
        SocketValue::color(
            {1.0f, 1.0f, 1.0f})));
    static_cast<void>(graph.set_input(
        emission,
        "Strength",
        SocketValue::floating(1.0f)));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = emission,
            .socket = "Closure"});
    return graph;
}

[[nodiscard]] inline ShaderGraph black_world_shader() {
    ShaderGraph graph;
    const auto emission =
        graph.add_node(
            node_type::emission,
            "Black world");
    static_cast<void>(graph.set_input(
        emission,
        "Color",
        SocketValue::color(
            {0.0f, 0.0f, 0.0f})));
    static_cast<void>(graph.set_input(
        emission,
        "Strength",
        SocketValue::floating(0.0f)));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = emission,
            .socket = "Closure"});
    return graph;
}

[[nodiscard]] inline TriangleMeshDesc volume_box(
    MaterialId material) {
    TriangleMeshDesc mesh;
    mesh.name = "Cycles homogeneous volume box";
    mesh.positions = {
        {-2.0f, -2.0f, -2.0f},
        {2.0f, -2.0f, -2.0f},
        {2.0f, 2.0f, -2.0f},
        {-2.0f, 2.0f, -2.0f},
        {-2.0f, -2.0f, 2.0f},
        {2.0f, -2.0f, 2.0f},
        {2.0f, 2.0f, 2.0f},
        {-2.0f, 2.0f, 2.0f}};
    mesh.triangles = {
        {0u, 3u, 2u},
        {0u, 2u, 1u},
        {4u, 5u, 6u},
        {4u, 6u, 7u},
        {0u, 1u, 5u},
        {0u, 5u, 4u},
        {3u, 7u, 6u},
        {3u, 6u, 2u},
        {0u, 4u, 7u},
        {0u, 7u, 3u},
        {1u, 2u, 6u},
        {1u, 6u, 5u}};
    mesh.material_slots = {material};
    mesh.triangle_material_slots.assign(
        mesh.triangles.size(), 0u);
    mesh.triangle_smooth.assign(
        mesh.triangles.size(), 0u);
    return mesh;
}

[[nodiscard]] inline TriangleMeshDesc
shadow_split_plane(
    MaterialId material) {
    TriangleMeshDesc mesh;
    mesh.name =
        "Shadow-only interval splitter";
    mesh.positions = {
        {-3.0f, -3.0f, 0.0f},
        {3.0f, -3.0f, 0.0f},
        {3.0f, 3.0f, 0.0f},
        {-3.0f, 3.0f, 0.0f}};
    mesh.triangles = {
        {0u, 1u, 2u},
        {0u, 2u, 3u}};
    mesh.material_slots = {material};
    mesh.triangle_material_slots = {
        0u, 0u};
    mesh.triangle_smooth = {
        0u, 0u};
    return mesh;
}

[[nodiscard]] inline SceneSnapshot make_scene() {
    constexpr MaterialId volume_material{1u};
    constexpr MaterialId world_material{2u};
    constexpr GeometryId geometry{3u};
    constexpr InstanceId instance{4u};
    constexpr CameraId camera{5u};

    SceneSnapshot scene;
    scene.revision = 1u;
    scene.materials.emplace(
        volume_material,
        MaterialDesc{
            .name =
                "Cycles homogeneous absorption boundary",
            .shader = volume_boundary_shader(),
            .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index = 0u}});
    scene.materials.emplace(
        world_material,
        MaterialDesc{
            .name = "Cycles white world",
            .shader = world_shader(),
            .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index = 1u}});
    scene.geometries.emplace(
        geometry,
        volume_box(volume_material));
    scene.instances.emplace(
        instance,
        InstanceDesc{
            .name = "Volume box",
            .geometry = geometry,
            .transform = {},
            .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{.object_index = 0u}});
    scene.cameras.emplace(
        camera,
        CameraDesc{
            .name = "Inside-volume orthographic camera",
            .projection =
                CameraProjection::orthographic,
            .transform = {},
            .sensor_fit =
                CameraSensorFit::automatic,
            .orthographic_scale = 1.0f,
            .near_clip = 0.1f,
            .far_clip = 100.0f});
    scene.active_camera = camera;
    scene.world_shader = world_material;
    ::psycles::contract::ensure_cycles_compat(scene).background_object_index = 1u;
    scene.world_sampling = WorldSampling::none;
    return scene;
}

[[nodiscard]] inline SceneSnapshot make_direct_scene() {
    auto scene = make_scene();
    scene.revision = 2u;
    scene.materials
        .at(MaterialId{1u})
        .name =
        "Cycles homogeneous isotropic volume boundary";
    scene.materials
        .at(MaterialId{1u})
        .shader = volume_scatter_shader();
    scene.materials
        .at(MaterialId{2u})
        .name = "Cycles black world";
    scene.materials
        .at(MaterialId{2u})
        .shader = black_world_shader();
    ::psycles::contract::ensure_cycles_compat(scene).background_object_index = 2u;
    scene.lights.emplace(
        LightId{6u},
        LightDesc{
            .name = "Cycles unit distant light",
            .type = LightType::distant,
            .transform = {},
            .color = {1.0f, 1.0f, 1.0f},
            .power = 1.0f,
            .angle = 0.0f,
            .normalize = true,
            .use_mis = true,
            .cast_shadow = true,
            .visibility_mask =
                all_ray_visibility,
            .cycles_compat = ::psycles::contract::CyclesLightCompatMeta{.shader_index = 2u, .object_index = 1u}});
    return scene;
}

[[nodiscard]] inline SceneSnapshot
make_heterogeneous_direct_scene() {
    auto scene = make_direct_scene();
    scene.revision = 7u;
    scene.materials
        .at(MaterialId{1u})
        .name =
        "Cycles Generated-coordinate volume boundary";
    scene.materials
        .at(MaterialId{1u})
        .shader =
        heterogeneous_volume_shader();
    scene.materials
        .at(MaterialId{1u})
        .volume_sampling =
        VolumeSampling::distance;
    return scene;
}

[[nodiscard]] inline SceneSnapshot
make_shadow_ray_length_scene() {
    constexpr MaterialId
        splitter_material{8u};
    constexpr GeometryId
        splitter_geometry{9u};
    constexpr InstanceId
        splitter_instance{10u};
    auto scene = make_direct_scene();
    scene.revision = 8u;
    scene.materials
        .at(MaterialId{1u})
        .name =
        "Cycles Ray Length volume boundary";
    scene.materials
        .at(MaterialId{1u})
        .shader =
        shadow_ray_length_volume_shader();
    scene.materials.emplace(
        splitter_material,
        MaterialDesc{
            .name =
                "White transparent shadow splitter",
            .shader =
                transparent_surface_shader(),
            .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index = 3u}});
    scene.geometries.emplace(
        splitter_geometry,
        shadow_split_plane(
            splitter_material));
    scene.instances.emplace(
        splitter_instance,
        InstanceDesc{
            .name =
                "Shadow-only interval splitter",
            .geometry =
                splitter_geometry,
            .transform = {},
            .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{.object_index = 3u}});
    return scene;
}

[[nodiscard]] inline SceneSnapshot make_layered_volume_shadow_scene() {
    auto scene = make_direct_scene();
    const MaterialId half{8u}, white{9u};
    scene.materials.emplace(half, MaterialDesc{.name = "Half-transmitting sheet",
        .shader = transparent_surface_shader(0.5f), .cycles_compat = CyclesMaterialCompatMeta{.shader_index = 3u}});
    scene.materials.emplace(white, MaterialDesc{.name = "White sheet",
        .shader = transparent_surface_shader(), .cycles_compat = CyclesMaterialCompatMeta{.shader_index = 4u}});

    // A real regular-image lookup on the last sheet crosses the VT wait edge
    // after the first batch of transparent hits. White leaves the independent
    // half-energy Cycles oracle unchanged.
    const ImageId white_image{1u};
    const std::string header = "P6\n128 128\n255\n";
    std::vector<std::uint8_t> ppm(header.begin(), header.end());
    ppm.resize(ppm.size() + 128u * 128u * 3u, 255u);
    scene.images.emplace(white_image, ImageDesc{.name = "white-shadow.ppm",
        .color_space = ImageColorSpace::data, .width = 128u, .height = 128u,
        .encoded_data = std::move(ppm)});
    const MaterialId sampled_white{16u};
    ShaderGraph sampled;
    const auto tex = sampled.add_node(node_type::image_texture, "Shadow transmission image");
    const auto bsdf = sampled.add_node(node_type::transparent_bsdf, "Sampled transparent sheet");
    static_cast<void>(sampled.set_property(tex, "Image", SocketValue::unsigned_integer(white_image.value)));
    static_cast<void>(sampled.set_property(tex, "ColorSpace", SocketValue::string("Non-Color")));
    static_cast<void>(sampled.set_input(tex, "Vector", SocketValue::vector({0.5f, 0.5f, 0.0f})));
    static_cast<void>(sampled.connect({tex, "Color"}, bsdf, "Color"));
    sampled.set_root(ShaderDomain::surface, OutputRef{bsdf, "Closure"});
    scene.materials.emplace(sampled_white, MaterialDesc{.name = "Sampled white sheet",
        .shader = std::move(sampled), .cycles_compat = CyclesMaterialCompatMeta{.shader_index = 5u}});

    // Every camera scatter point is at z < 0, and its distant-light ray runs
    // along +Z. All six sheets contribute, across two four-hit shadow batches.
    for (std::uint32_t layer = 0; layer < 6u; ++layer) {
        const float z = 0.125f + 0.25f * layer;
        const std::uint32_t n = layer < 4u ? 32u : 8u;
        TriangleMeshDesc sheet;
        sheet.material_slots = {layer == 0u ? half : (layer == 5u ? sampled_white : white)};
        for (std::uint32_t y = 0; y <= n; ++y) {
            for (std::uint32_t x = 0; x <= n; ++x) {
                sheet.positions.push_back({4.0f + 2.0f * x / n, 4.0f + 2.0f * y / n, z});
            }
        }
        for (std::uint32_t y = 0; y < n; ++y) {
            for (std::uint32_t x = 0; x < n; ++x) {
                const auto i = y * (n + 1u) + x;
                sheet.triangles.push_back({i, i + 1u, i + n + 2u});
                sheet.triangles.push_back({i, i + n + 2u, i + n + 1u});
            }
        }
        // A single triangle covers the entire illuminated aperture at each z,
        // avoiding shared-edge double hits in the shadow oracle. Offset one
        // corner of the off-screen grid to make the six proxy bounds overlap.
        sheet.positions.front().z = -2.0f;
        const auto end = static_cast<std::uint32_t>(sheet.positions.size());
        sheet.positions.insert(sheet.positions.end(), {{-3, -3, z}, {3, -3, z}, {0, 3, z}});
        sheet.triangles.push_back({end, end + 1u, end + 2u});
        sheet.triangle_material_slots.assign(sheet.triangles.size(), 0u);
        const GeometryId geometry{10u + layer};
        scene.geometries.emplace(geometry, std::move(sheet));
        scene.instances.emplace(InstanceId{10u + layer}, InstanceDesc{
            .name = "Shadow-only sheet", .geometry = geometry,
            .visibility_mask = visibility_bit(RayVisibility::shadow),
            .cycles_compat = CyclesInstanceCompatMeta{.object_index = 3u + layer}});
    }
    return scene;
}

[[nodiscard]] inline SceneSnapshot
make_shadow_invisible_volume_scene() {
    auto scene =
        make_heterogeneous_direct_scene();
    scene.revision = 10u;
    scene.instances
        .at(InstanceId{4u})
        .visibility_mask =
        all_ray_visibility &
        ~visibility_bit(
            RayVisibility::shadow);
    return scene;
}

[[nodiscard]] inline SceneSnapshot
make_point_direct_scene() {
    auto scene = make_direct_scene();
    scene.revision = 3u;
    scene.materials
        .at(MaterialId{1u})
        .volume_sampling =
        VolumeSampling::
            multiple_importance;
    scene.lights.clear();
    scene.lights.emplace(
        LightId{6u},
        LightDesc{
            .name =
                "Cycles finite-volume point light",
            .type = LightType::point,
            .transform = translated(
                0.6f, -0.25f, -0.8f),
            .color = {1.0f, 1.0f, 1.0f},
            .power = 10.0f,
            .size = 0.0f,
            .normalize = true,
            .is_sphere = true,
            .use_mis = true,
            .cast_shadow = true,
            .visibility_mask =
                all_ray_visibility,
            .cycles_compat = ::psycles::contract::CyclesLightCompatMeta{.shader_index = 2u, .object_index = 1u}});
    return scene;
}

[[nodiscard]] inline SceneSnapshot
make_spot_direct_scene() {
    auto scene = make_direct_scene();
    scene.revision = 4u;
    scene.materials
        .at(MaterialId{1u})
        .volume_sampling =
        VolumeSampling::
            multiple_importance;
    scene.lights.clear();
    scene.lights.emplace(
        LightId{6u},
        LightDesc{
            .name =
                "Cycles finite-volume spot light",
            .type = LightType::spot,
            .transform = translated(
                0.2f, -0.1f, -0.4f),
            .color = {1.0f, 1.0f, 1.0f},
            .power = 10.0f,
            .size = 0.0f,
            .spot_angle = 0.9f,
            .spot_smooth = 0.35f,
            .normalize = true,
            .is_sphere = true,
            .use_mis = true,
            .cast_shadow = true,
            .visibility_mask =
                all_ray_visibility,
            .cycles_compat = ::psycles::contract::CyclesLightCompatMeta{.shader_index = 2u, .object_index = 1u}});
    return scene;
}

[[nodiscard]] inline SceneSnapshot
make_area_direct_scene() {
    auto scene = make_direct_scene();
    scene.revision = 5u;
    scene.materials
        .at(MaterialId{1u})
        .volume_sampling =
        VolumeSampling::
            multiple_importance;
    scene.lights.clear();
    scene.lights.emplace(
        LightId{6u},
        LightDesc{
            .name =
                "Cycles finite-volume area light",
            .type = LightType::area,
            .transform = translated(
                0.2f, -0.1f, -0.4f),
            .color = {1.0f, 1.0f, 1.0f},
            .power = 10.0f,
            .size = 1.0f,
            .size_y = 0.6f,
            .spread = 3.1415926535897932f,
            .normalize = true,
            .ellipse = false,
            .use_mis = true,
            .cast_shadow = true,
            .visibility_mask =
                all_ray_visibility,
            .cycles_compat = ::psycles::contract::CyclesLightCompatMeta{.shader_index = 2u, .object_index = 1u}});
    return scene;
}

[[nodiscard]] inline SceneSnapshot
make_narrow_ellipse_area_direct_scene() {
    auto scene = make_area_direct_scene();
    scene.revision = 6u;
    auto &light =
        scene.lights.at(LightId{6u});
    light.name =
        "Cycles narrow-spread ellipse volume light";
    light.spread = 1.2f;
    light.ellipse = true;
    return scene;
}

[[nodiscard]] inline RenderSettings make_settings() {
    return {
        .full_extent = {
            .width = 4u,
            .height = 4u},
        .window = {},
        .seed = 11939u,
        .transparent_background = false,
        .pixel_filter = PixelFilter::box,
        .filter_width = 1.0f,
        .pass_alpha_threshold = 0.5f,
        .integrator = {
            .max_bounces = 1u,
            .min_bounces = 0u,
            .diffuse_bounces = 0u,
            .glossy_bounces = 0u,
            .transmission_bounces = 1u,
            .volume_bounces = 0u,
            .transparent_min_bounces = 0u,
            .transparent_max_bounces = 8u,
            .sample_clamp_direct = 0.0f,
            .sample_clamp_indirect = 0.0f,
            .filter_glossy = 0.0f,
            .film_exposure = 1.0f,
            .light_sampling_threshold = 0.01f,
            .reflective_caustics = true,
            .refractive_caustics = true,
            .use_light_tree = false,
            .direct_light_sampling =
                DirectLightSampling::
                    forward_path_tracing},
        .passes = {
            {.kind = PassKind::combined,
             .name = "Combined",
             .channels = 4u},
            {.kind = PassKind::volume_direct,
             .name = "Volume Direct",
             .channels = 3u},
            {.kind = PassKind::volume_indirect,
             .name = "Volume Indirect",
             .channels = 3u},
            {.kind = PassKind::environment,
             .name = "Environment",
             .channels = 3u}}};
}

[[nodiscard]] inline RenderSettings make_direct_settings() {
    auto settings = make_settings();
    settings.integrator
        .direct_light_sampling =
        DirectLightSampling::
            multiple_importance_sampling;
    return settings;
}

} // namespace volume_path_fixture
