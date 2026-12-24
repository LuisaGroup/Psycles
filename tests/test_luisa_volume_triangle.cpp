#include <psycles/compiler/graph/core_nodes.h>
#include <psycles/scene/scene.h>
#include <psycles/io/image.h>
#include <psycles/render/schedule/renderer.h>

#include "../src/render/schedule/session_internal.h"

#include <algorithm>
#include <array>
#include <numbers>
#include <luisa/core/mathematics.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <luisa/runtime/context.h>

namespace {

using namespace psycles;
using namespace psycles::compiler;
using namespace psycles::contract;

[[nodiscard]] ShaderGraph
volume_scatter_shader() {
    ShaderGraph graph;
    const auto transparent =
        graph.add_node(
            node_type::transparent_bsdf,
            "Transparent boundary");
    const auto scatter =
        graph.add_node(
            node_type::volume_scatter,
            "Homogeneous isotropic scatter");
    static_cast<void>(
        graph.set_input(
            transparent,
            "Color",
            SocketValue::color(
                {1.0f, 1.0f, 1.0f})));
    static_cast<void>(
        graph.set_input(
            scatter,
            "Color",
            SocketValue::color(
                {1.0f, 1.0f, 1.0f})));
    static_cast<void>(
        graph.set_input(
            scatter,
            "Density",
            SocketValue::floating(
                0.5f)));
    static_cast<void>(
        graph.set_input(
            scatter,
            "Anisotropy",
            SocketValue::floating(
                0.0f)));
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

[[nodiscard]] ShaderGraph
emission_shader(bool deferred = false) {
    ShaderGraph graph;
    const auto emission =
        graph.add_node(
            node_type::emission,
            "Raw mesh emission closure");
    static_cast<void>(
        graph.set_input(
            emission,
            "Color",
            SocketValue::color(
                {1.0f, 1.0f, 1.0f})));
    static_cast<void>(
        graph.set_input(
            emission,
            "Strength",
            SocketValue::floating(
                10.0f)));
    if (deferred) {
        // Object.pass_id is zero in this scene, so this has the same radiance
        // as the Cycles golden below. Unlike the literal 10, Object Index
        // requires native VM execution at the sampled mesh-light point.
        const auto info = graph.add_node(node_type::object_info, "Emitter object");
        const auto add = graph.add_node(node_type::math, "Object index plus ten");
        if (!graph.set_property(add, "Operation", SocketValue::string("ADD")) ||
            !graph.set_input(add, "B", SocketValue::floating(10.0f)) ||
            !graph.connect({info, "ObjectIndex"}, add, "A") ||
            !graph.connect({add, "Value"}, emission, "Strength")) {
            throw std::runtime_error{"cannot construct deferred volume emitter"};
        }
    }
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = emission,
            .socket = "Closure"});
    return graph;
}

[[nodiscard]] ShaderGraph
black_world_shader() {
    ShaderGraph graph;
    const auto emission =
        graph.add_node(
            node_type::emission,
            "Black world");
    static_cast<void>(
        graph.set_input(
            emission,
            "Color",
            SocketValue::color(
                {0.0f, 0.0f, 0.0f})));
    static_cast<void>(
        graph.set_input(
            emission,
            "Strength",
            SocketValue::floating(
                0.0f)));
    graph.set_root(
        ShaderDomain::surface,
        OutputRef{
            .node = emission,
            .socket = "Closure"});
    return graph;
}

[[nodiscard]] TriangleMeshDesc
volume_box(
    MaterialId material) {
    TriangleMeshDesc mesh;
    mesh.name =
        "Cycles homogeneous volume box";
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

[[nodiscard]] TriangleMeshDesc
emitter_triangle(
    MaterialId material) {
    TriangleMeshDesc mesh;
    mesh.name =
        "Cycles finite-volume triangle mesh";
    mesh.positions = {
        {0.6f, -0.6f, -0.8f},
        {1.4f, -0.6f, -0.8f},
        {1.0f, 0.2f, -0.8f}};
    mesh.triangles = {
        {0u, 1u, 2u}};
    mesh.material_slots = {material};
    mesh.triangle_material_slots = {0u};
    mesh.triangle_smooth = {0u};
    return mesh;
}

[[nodiscard]] Mat4f reflected_x() noexcept {
    Mat4f result;
    result.elements[0u] = -1.0f;
    return result;
}

[[nodiscard]] SceneSnapshot
make_scene(
    std::uint32_t emitter_visibility =
        all_ray_visibility) {
    constexpr MaterialId
        volume_material{1u};
    constexpr MaterialId
        world_material{2u};
    constexpr MaterialId
        emitter_material{3u};
    constexpr GeometryId
        volume_geometry{4u};
    constexpr GeometryId
        emitter_geometry{5u};
    constexpr InstanceId
        volume_instance{6u};
    constexpr InstanceId
        emitter_instance{7u};
    constexpr CameraId camera{8u};

    SceneSnapshot scene;
    scene.revision = 1u;
    scene.materials.emplace(
        volume_material,
        MaterialDesc{
            .name =
                "Cycles homogeneous isotropic volume boundary",
            .shader =
                volume_scatter_shader(),
            .volume_sampling =
                VolumeSampling::
                    multiple_importance,
            .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index =
                0u}});
    scene.materials.emplace(
        world_material,
        MaterialDesc{
            .name =
                "Cycles black world",
            .shader =
                black_world_shader(),
            .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{.shader_index =
                1u}});
    scene.materials.emplace(
        emitter_material,
        MaterialDesc{
            .name =
                "Cycles raw mesh emission closure",
            .shader =
                emission_shader(),
            .emission_sampling =
                EmissionSampling::front,
            .cycles_compat = ::psycles::contract::CyclesMaterialCompatMeta{
                .shader_index = 2u}});
    scene.geometries.emplace(
        volume_geometry,
        volume_box(
            volume_material));
    scene.geometries.emplace(
        emitter_geometry,
        emitter_triangle(
            emitter_material));
    scene.instances.emplace(
        volume_instance,
        InstanceDesc{
            .name = "Volume box",
            .geometry =
                volume_geometry,
            .transform = {},
            .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{.object_index =
                0u}});
    scene.instances.emplace(
        emitter_instance,
        InstanceDesc{
            .name =
                "Negative-scale mesh emitter",
            .geometry =
                emitter_geometry,
            .transform =
                reflected_x(),
            .visibility_mask =
                emitter_visibility,
            .cycles_compat = ::psycles::contract::CyclesInstanceCompatMeta{
                .object_index = 1u}});
    scene.cameras.emplace(
        camera,
        CameraDesc{
            .name =
                "Inside-volume orthographic camera",
            .projection =
                CameraProjection::
                    orthographic,
            .transform = {},
            .sensor_fit =
                CameraSensorFit::
                    automatic,
            .orthographic_scale =
                1.0f,
            .near_clip = 0.1f,
            .far_clip = 100.0f});
    scene.active_camera = camera;
    scene.world_shader =
        world_material;
    scene.world_sampling =
        WorldSampling::none;
    ::psycles::contract::ensure_cycles_compat(scene).background_object_index =
        2u;
    return scene;
}

[[nodiscard]] RenderSettings
make_settings() {
    return {
        .full_extent = {
            .width = 4u,
            .height = 4u},
        .window = {},
        .seed = 11939u,
        .transparent_background = false,
        .pixel_filter =
            PixelFilter::box,
        .filter_width = 1.0f,
        .pass_alpha_threshold =
            0.5f,
        .integrator = {
            .max_bounces = 1u,
            .min_bounces = 0u,
            .diffuse_bounces = 0u,
            .glossy_bounces = 0u,
            .transmission_bounces =
                1u,
            .volume_bounces = 0u,
            .transparent_min_bounces =
                0u,
            .transparent_max_bounces =
                8u,
            .sample_clamp_direct =
                0.0f,
            .sample_clamp_indirect =
                0.0f,
            .filter_glossy = 0.0f,
            .film_exposure = 1.0f,
            .light_sampling_threshold =
                0.01f,
            .reflective_caustics =
                true,
            .refractive_caustics =
                true,
            .use_light_tree = false,
            .direct_light_sampling =
                DirectLightSampling::
                    multiple_importance_sampling},
        .passes = {
            {.kind = PassKind::combined,
             .name = "Combined",
             .channels = 4u},
            {.kind =
                 PassKind::volume_direct,
             .name = "Volume Direct",
             .channels = 3u}}};
}

[[nodiscard]] bool approximately_equal(
    float actual,
    float expected,
    // Preserve native backend math; structural visibility and pass routing
    // remain separately asserted by this fixture.
    float tolerance = 1.0e-5f) noexcept {
    return std::abs(actual - expected) <=
           tolerance;
}

// The original Cycles one-sample oracle used dot(N, d) / |N|^2 for
// the plane test. That choice changes with scene units. Retain every
// historical value and separately evaluate the unit-normal strategy.
//
// These are the seed-11939 pre-light events (z of the volume vertex,
// the two light dimensions and incoming volume throughput). No sampled
// light directions, PDFs, shadow terms or pixel results are recorded here.
// Use double-precision spherical area inversion by bisection, independent
// of the renderer's closed-form spherical triangle sampler.
namespace triangle_oracle {

struct Vertex { double z, u, v, throughput; };

struct Result {
    float legacy;
    float normalized;
    bool changed_strategy;
};

[[nodiscard]] Result evaluate(std::size_t pixel) {
    constexpr std::array vertices{
        Vertex{-0.295992340, 0.050427437, 0.054961544, 0.291364800},
        Vertex{-0.139790330, 0.896779200, 0.808677140, 0.384118000},
        Vertex{-0.589620200, 0.140826540, 0.102651670, 0.292427660},
        Vertex{-0.153497310, 0.547327400, 0.538533150, 0.286616530},
        Vertex{-0.216564980, 0.630051430, 0.509043460, 0.279563800},
        Vertex{-0.334448160, 0.164557710, 0.241326270, 0.335374830},
        Vertex{-0.108201110, 0.374239830, 0.441000280, 0.402633500},
        Vertex{-0.707984270, 0.207950730, 0.627214500, 0.288619430},
        Vertex{-0.195444970, 0.110890955, 0.788591800, 0.256026480},
        Vertex{-0.437163080, 0.737388300, 0.484953340, 0.295292600},
        Vertex{-0.313940200, 0.817876500, 0.772788700, 0.293460370},
        Vertex{-0.450365870, 0.909540700, 0.660448130, 0.295264800},
        Vertex{-0.399184200, 0.462182880, 0.616045000, 0.323918100},
        Vertex{-0.423743300, 0.855497800, 0.838279800, 0.296504560},
        Vertex{-0.280851900, 0.705445100, 0.374230030, 0.339159100},
        Vertex{-0.173577310, 0.215360670, 0.968723650, 0.361971940},
    };
    const auto [z, u, v, throughput] = vertices.at(pixel);
    // Orthographic film, 1 scene unit wide. The box filter table has a
    // small fixed center offset on the first sample.
    const double x = -0.37487769 + 0.25 * static_cast<double>(pixel % 4u);
    const double y =  0.37512231 - 0.25 * static_cast<double>(pixel / 4u);
    using Vec = luisa::double3;
    const Vec p{x, y, z};
    const auto a = Vec{-0.6, -0.6, -0.8} - p;
    const auto b = Vec{-1.4, -0.6, -0.8} - p;
    const auto c = Vec{-1.0,  0.2, -0.8} - p;
    const auto unit = [](Vec q) { return q / std::sqrt(luisa::dot(q, q)); };
    const auto A = unit(a), B = unit(b), C = unit(c);
    const auto solid_angle = [&](Vec q) {
        return 2.0 * std::atan2(std::abs(luisa::dot(A, luisa::cross(B, q))),
                                1.0 + luisa::dot(A, B) + luisa::dot(B, q) + luisa::dot(q, A));
    };
    const double omega = solid_angle(C);
    double lo = 0.0, hi = 1.0;
    for (int step = 0; step < 48; ++step) {
        const double t = (lo + hi) * 0.5;
        const auto q = unit(A * (1.0 - t) + C * t);
        if (solid_angle(q) < u * omega) { lo = t; }
        else { hi = t; }
    }
    const auto edge = unit(A * (1.0 - lo) + C * lo);
    const auto cos_b = luisa::dot(B, edge);
    const auto cos_theta = 1.0 - v * (1.0 - cos_b);
    const auto direction = B * cos_theta +
        unit(edge - B * cos_b) * std::sqrt(1.0 - cos_theta * cos_theta);
    const auto height = std::abs(a.z);
    const auto solid_distance = height / std::abs(direction.z);

    const double s = u - std::min(u, v) * 0.5;
    const double t = v - std::min(u, v) * 0.5;
    const auto offset = a + (b - a) * s + (c - a) * t;
    const auto normal = luisa::cross(b - a, c - a);
    const auto twice_area = std::sqrt(luisa::dot(normal, normal));
    const auto area_distance = std::sqrt(luisa::dot(offset, offset));
    const auto area_pdf = 2.0 * std::pow(area_distance, 3) / (height * twice_area);
    const auto longest_edge = std::sqrt(luisa::dot(c - b, c - b));
    const auto contribution = [&](bool solid) {
        const auto pdf = solid ? 1.0 / omega : area_pdf;
        const auto distance = solid ? solid_distance : area_distance;
        constexpr auto phase = 1.0 / (4.0 * std::numbers::pi);
        const auto mis = pdf * pdf / (pdf * pdf + phase * phase);
        const auto unshadowed = 10.0 * phase * mis / pdf;
        // All sixteen events survive light roulette. One survivor gets
        // the reciprocal-probability weight for the 0.01 threshold.
        return static_cast<float>(throughput * std::max(0.01, unshadowed) *
                                  std::exp(-0.5 * distance));
    };
    const bool legacy = height / twice_area < longest_edge;
    const bool normalized = height < longest_edge;
    return {contribution(legacy), contribution(normalized), legacy != normalized};
}

} // namespace triangle_oracle

[[nodiscard]] bool render_scene(
    psycles::luisa_backend::
        LuisaPathTracerBackend &renderer,
    SceneSnapshot scene,
    const RenderSettings &settings,
    psycles::io::MemoryOutputSink
        &sink,
    bool require_deferred = false) {
    const auto compilation =
        renderer.compile_scene(scene);
    if (!compilation.ok()) {
        for (const auto &diagnostic :
             compilation.diagnostics) {
            std::cerr
                << diagnostic.message
                << '\n';
        }
        return false;
    }
    if (require_deferred) {
        namespace detail = psycles::luisa_backend::detail;
        namespace svm = psycles::compiler::cycles_svm;
        const auto *compiled = dynamic_cast<const detail::LuisaCompiledScene *>(
            compilation.scene.get());
        if (compiled == nullptr || !compiled->data()->cycles_svm) { return false; }
        const auto &native = *compiled->data()->cycles_svm;
        const auto shader = native.material_shader_indices.at(MaterialId{3u});
        if (!native.compilation.table.node_types_used[svm::NODE_INFO_OB_INDEX] ||
            (native.compilation.kernel_shaders.at(shader).flags &
             svm::SD_HAS_CONSTANT_EMISSION) != 0) {
            std::cerr << "deferred volume emitter bypassed native SVM\n";
            return false;
        }
    }
    auto session =
        renderer.create_session(
            *compilation.scene,
            settings);
    return session &&
           session->render_samples(
               {.first = 0u,
                .count = 1u,
                .offset = 0u,
                .total = 1u},
               sink);
}

}// namespace

int main(int argc, char **argv) {
    const auto backend =
        std::string_view{
            argc > 1
                ? argv[1]
                : "fallback"};
    luisa::compute::Context
        context{argv[0]};
    auto device =
        context.create_device(
            backend);
    psycles::luisa_backend::
        LuisaPathTracerBackend renderer{
            std::move(device),
            {.next_event_estimation =
                 true}};
    const auto settings =
        make_settings();
    psycles::io::MemoryOutputSink
        sink;
    if (!render_scene(
            renderer,
            make_scene(),
            settings,
            sink)) {
        std::cerr
            << "mesh-volume render failed on "
            << backend << '\n';
        return EXIT_FAILURE;
    }
    const auto *combined =
        sink.find(
            PassKind::combined);
    const auto *volume =
        sink.find(
            PassKind::volume_direct);
    if (combined == nullptr ||
        volume == nullptr) {
        std::cerr
            << "mesh-volume passes missing on "
            << backend << '\n';
        return EXIT_FAILURE;
    }

    // Official Cycles main b82c3f0, one Tabulated Sobol sample. This fixture
    // uses a raw Emission closure on one FRONT-sampled triangle under a
    // negative-determinant instance. It pins triangle_light_sample<true>,
    // plane-half-space clipping, triangle_light_sample<false>, raw shader
    // evaluation, phase/light MIS, and target-primitive shadow exclusion.
    constexpr std::array cycles{
        0.016576273f,
        0.012104260f,
        0.003122555f,
        0.004680551f,
        0.024927052f,
        0.017955169f,
        0.016594326f,
        0.001506036f,
        0.044854816f,
        0.019945480f,
        0.010872677f,
        0.004508528f,
        0.065161705f,
        0.022143248f,
        0.013146726f,
        0.006225511f};
    std::array<float, cycles.size()> expected{};
    std::size_t changed = 0u;
    for (std::size_t i = 0; i < cycles.size(); ++i) {
        const auto ref = triangle_oracle::evaluate(i);
        if (!approximately_equal(ref.legacy, cycles[i])) {
            std::cerr << "Scalar legacy strategy differs from Cycles at pixel " << i
                      << ": got " << ref.legacy << ", expected " << cycles[i] << '\n';
            return EXIT_FAILURE;
        }
        expected[i] = ref.changed_strategy ? ref.normalized : cycles[i];
        changed += ref.changed_strategy;
    }
    if (changed != 6u) {
        std::cerr << "Unexpected number of triangle proposal changes: " << changed << '\n';
        return EXIT_FAILURE;
    }
    auto passed = true;
    for (auto pixel = std::size_t{0u};
         pixel < cycles.size();
         ++pixel) {
        const auto combined_base =
            pixel *
            combined->channels;
        const auto volume_base =
            pixel *
            volume->channels;
        for (auto channel =
                 std::size_t{0u};
             channel < 3u;
             ++channel) {
            const auto combined_value =
                combined->pixels[
                    combined_base +
                    channel];
            const auto volume_value =
                volume->pixels[
                    volume_base +
                    channel];
            if (!approximately_equal(
                    combined_value,
                    expected[pixel]) ||
                !approximately_equal(
                    volume_value,
                    expected[pixel])) {
                std::cerr
                    << "Cycles mesh-volume regression failed on "
                    << backend << " pixel "
                    << pixel << " channel "
                    << channel << ": got "
                    << combined_value
                    << " (volume "
                    << volume_value
                    << "), expected "
                    << expected[pixel]
                    << '\n';
                passed = false;
            }
        }
        if (!approximately_equal(
                combined->pixels[
                    combined_base + 3u],
                1.0f)) {
            std::cerr
                << "mesh-volume alpha failed on "
                << backend << " pixel "
                << pixel << '\n';
            passed = false;
        }
    }

    auto deferred_scene = make_scene();
    deferred_scene.materials.at(MaterialId{3u}).shader = emission_shader(true);
    psycles::io::MemoryOutputSink deferred_sink;
    if (!render_scene(renderer, std::move(deferred_scene), settings,
                      deferred_sink, true)) {
        std::cerr << "deferred mesh-volume render failed on " << backend << '\n';
        return EXIT_FAILURE;
    }
    const auto *deferred_volume = deferred_sink.find(PassKind::volume_direct);
    if (deferred_volume == nullptr || deferred_volume->pixels.size() != volume->pixels.size()) {
        return EXIT_FAILURE;
    }
    for (auto i = std::size_t{0u}; i < deferred_volume->pixels.size(); ++i) {
        if (!approximately_equal(deferred_volume->pixels[i], expected[i / 3u]) ||
            !approximately_equal(deferred_volume->pixels[i], volume->pixels[i])) {
            std::cerr << "native deferred volume emission differs from the triangle oracle on "
                      << backend << " component " << i << ": got "
                      << deferred_volume->pixels[i] << ", expected "
                      << expected[i / 3u] << '\n';
            passed = false;
        }
    }

    psycles::io::MemoryOutputSink
        hidden_sink;
    const auto without_scatter =
        all_ray_visibility &
        ~visibility_bit(
            RayVisibility::
                volume_scatter);
    if (!render_scene(
            renderer,
            make_scene(
                without_scatter),
            settings,
            hidden_sink)) {
        std::cerr
            << "hidden mesh-volume render failed on "
            << backend << '\n';
        return EXIT_FAILURE;
    }
    const auto *hidden_volume =
        hidden_sink.find(
            PassKind::volume_direct);
    if (hidden_volume == nullptr) {
        return EXIT_FAILURE;
    }
    for (const auto value :
         hidden_volume->pixels) {
        if (value != 0.0f) {
            std::cerr
                << "volume-scatter visibility leak on "
                << backend << ": got "
                << value << '\n';
            passed = false;
            break;
        }
    }

#if defined(PSYCLES_WITH_OPENIMAGEIO)
    if (argc > 2) {
        std::string error;
        if (!psycles::io::
                write_multilayer_exr(
                    sink.images(),
                    argv[2],
                    "ViewLayer",
                    &error)) {
            std::cerr
                << "could not write mesh-volume EXR: "
                << error << '\n';
            return EXIT_FAILURE;
        }
    }
#endif
    return passed
               ? EXIT_SUCCESS
               : EXIT_FAILURE;
}
